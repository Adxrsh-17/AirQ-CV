"""
Jin et al. (2018): Unsupervised Hard Example Mining from Multi-Date S2 Image Sequences.

Implements:
  1. Spatial-temporal "detector flicker" mining across +/- window clear S2 overpasses (§3.2):
       - Candidates with score >= conf_thresh (0.8) verified with NCC (> 0.5) patch consistency
         to reject cloud/occlusion shifts; isolated detections with max neighbor IoU < 0.2
         become Hard Negatives (bright roofs, glint, steel/cement glare).
  2. Off-flicker Hard Positive mining (§3.4): persistent sites missed on an isolated date.
  3. Re-training (§4.1 & §4.4): weighted standard BCE mixing hard negatives + hard positives
     (explicitly avoiding Focal Loss per §4.4 finding that Focal Loss amplifies noisy labels).
  4. PR-AUC (`AP >= 0.25` target) & per-confounder hard-negative breakdown evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class DetectionBox:
    date_idx: int
    y0: float
    x0: float
    y1: float
    x1: float
    score: float
    feature_vec: np.ndarray | None = None


@dataclass
class MinedExamples:
    hard_negatives: list[DetectionBox]
    hard_positives: list[DetectionBox]
    pseudo_positives: list[DetectionBox]


def compute_iou(a: DetectionBox, b: DetectionBox) -> float:
    iy0 = max(a.y0, b.y0)
    ix0 = max(a.x0, b.x0)
    iy1 = min(a.y1, b.y1)
    ix1 = min(a.x1, b.x1)
    inter = max(0.0, iy1 - iy0) * max(0.0, ix1 - ix0)
    area_a = max(0.0, a.y1 - a.y0) * max(0.0, a.x1 - a.x0)
    area_b = max(0.0, b.y1 - b.y0) * max(0.0, b.x1 - b.x0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def normalized_cross_correlation(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """Normalized Cross-Correlation (NCC) checking appearance continuity across dates (cloud/glint filter)."""
    a = np.asarray(patch_a, dtype=np.float64).ravel()
    b = np.asarray(patch_b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 4:
        return 0.0
    a, b = a[ok] - np.mean(a[ok]), b[ok] - np.mean(b[ok])
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def _crop_patch(img: np.ndarray, box: DetectionBox, pad: int = 8) -> np.ndarray:
    h, w = img.shape[-2], img.shape[-1]
    y0 = max(0, int(np.floor(box.y0)) - pad)
    x0 = max(0, int(np.floor(box.x0)) - pad)
    y1 = min(h, int(np.ceil(box.y1)) + pad)
    x1 = min(w, int(np.ceil(box.x1)) + pad)
    return img[..., y0:y1, x0:x1]


def mine_temporal_flickers(
    detections_by_date: dict[int, list[DetectionBox]],
    image_sequence: np.ndarray | None = None,
    conf_thresh: float = 0.80,
    window: int = 5,
    ncc_thresh: float = 0.50,
    iou_thresh: float = 0.20,
    min_support_dates: int = 2,
) -> MinedExamples:
    """
    Jin et al. §3.2 & §3.4 unsupervised hard-example miner for multi-date S2 tiles:
      - `hard_negatives`: high-confidence isolated detections (`score >= conf_thresh`, neighbor IoU < 0.2)
        verified against cloud occlusion using `NCC > 0.5` when `image_sequence` is supplied.
      - `pseudo_positives`: high-confidence detections supported across >= `min_support_dates` neighbors.
      - `hard_positives`: date-box dropouts where a pseudo-positive exists on both earlier and later
        dates within +/- window, yet the detector dropped below threshold on `date_idx`.
    """
    all_dates = sorted(detections_by_date.keys())
    hard_negatives: list[DetectionBox] = []
    pseudo_positives: list[DetectionBox] = []
    hard_positives: list[DetectionBox] = []

    high_by_date = {
        d: [bx for bx in detections_by_date.get(d, []) if bx.score >= conf_thresh]
        for d in all_dates
    }

    for d in all_dates:
        neighbors = [nd for nd in all_dates if nd != d and abs(nd - d) <= window]
        for bx in high_by_date[d]:
            support = 0
            max_iou = 0.0
            valid_ncc_neighbors = 0
            for nd in neighbors:
                if image_sequence is not None:
                    p_cur = _crop_patch(image_sequence[d], bx)
                    p_nbr = _crop_patch(image_sequence[nd], bx)
                    if normalized_cross_correlation(p_cur, p_nbr) < ncc_thresh:
                        continue
                valid_ncc_neighbors += 1
                best_nd = max((compute_iou(bx, obx) for obx in high_by_date[nd]), default=0.0)
                max_iou = max(max_iou, best_nd)
                if best_nd >= iou_thresh:
                    support += 1

            # Require non-clouded appearance comparison when sequence imagery is available
            if image_sequence is not None and valid_ncc_neighbors == 0:
                continue

            if max_iou < iou_thresh:
                hard_negatives.append(bx)
            elif support >= min_support_dates:
                pseudo_positives.append(bx)

    # Off-flicker hard positive search (§3.4): site detected before AND after date d, missed on date d
    anchor_clusters: list[DetectionBox] = []
    for pp in pseudo_positives:
        if not any(compute_iou(pp, ac) >= 0.5 for ac in anchor_clusters):
            anchor_clusters.append(pp)

    for ac in anchor_clusters:
        for d in all_dates:
            before_hit = any(
                0 < d - nd <= window and any(compute_iou(ac, obx) >= iou_thresh for obx in high_by_date[nd])
                for nd in all_dates
            )
            after_hit = any(
                0 < nd - d <= window and any(compute_iou(ac, obx) >= iou_thresh for obx in high_by_date[nd])
                for nd in all_dates
            )
            cur_hit = any(compute_iou(ac, obx) >= iou_thresh for obx in high_by_date[d])
            if before_hit and after_hit and not cur_hit:
                # Harvest candidate dropout on date d (preserving raw box or low-score box if scored)
                low_cands = [
                    bx for bx in detections_by_date.get(d, []) if compute_iou(ac, bx) >= iou_thresh
                ]
                if low_cands:
                    hard_positives.append(max(low_cands, key=lambda b: b.score))
                else:
                    hard_positives.append(
                        DetectionBox(
                            date_idx=d,
                            y0=ac.y0,
                            x0=ac.x0,
                            y1=ac.y1,
                            x1=ac.x1,
                            score=0.0,
                            feature_vec=ac.feature_vec,
                        )
                    )

    return MinedExamples(
        hard_negatives=hard_negatives,
        hard_positives=hard_positives,
        pseudo_positives=pseudo_positives,
    )


def evaluate_plant_detection(
    y_true: Sequence[int],
    y_score: Sequence[float],
    categories: Sequence[str] | None = None,
    score_thresh: float = 0.50,
    ap_target: float = 0.25,
) -> dict:
    """
    Evaluate binary plant detector using PR-AUC (Average Precision), ROC-AUC, precision/recall,
    and false-positive rate per hard-negative confounder category (steel, cement, refinery, bright_roof).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    ap = float(average_precision_score(yt, ys)) if len(np.unique(yt)) > 1 else float("nan")
    auc = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) > 1 else float("nan")
    pred_pos = ys >= score_thresh
    tp = int(((yt == 1) & pred_pos).sum())
    fp = int(((yt == 0) & pred_pos).sum())
    fn = int(((yt == 1) & (~pred_pos)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)

    breakdown: dict[str, dict[str, float]] = {}
    if categories is not None:
        cats = np.asarray(categories, dtype=str)
        for cat in sorted(np.unique(cats)):
            mk = (cats == cat) & (yt == 0)
            if mk.any():
                breakdown[str(cat)] = {
                    "n_neg": int(mk.sum()),
                    "fp_count": int(pred_pos[mk].sum()),
                    "fp_rate": float(pred_pos[mk].mean()),
                    "mean_score": float(ys[mk].mean()),
                }

    return {
        "ap": ap,
        "roc_auc": auc,
        "precision_at_thresh": float(prec),
        "recall_at_thresh": float(rec),
        "meets_ap_gate_025": bool(np.isfinite(ap) and ap >= ap_target),
        "hard_negative_breakdown": breakdown,
    }


class PlantHead(nn.Module):
    """Lightweight plant detection classifier over spectral features."""

    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PlantPatchCNN(nn.Module):
    """Compact spatial encoder for 343 m (16x16) multi-band S2 plant patches."""

    def __init__(self, in_channels: int = 15, hidden: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).mean(dim=(-2, -1))
        return self.head(h).squeeze(-1)


def retrain_with_hard_examples(
    model: nn.Module,
    X_base: np.ndarray,
    y_base: np.ndarray,
    X_hard_neg: np.ndarray | None = None,
    X_hard_pos: np.ndarray | None = None,
    lr: float = 5e-4,
    epochs: int = 40,
    hard_neg_weight: float = 3.0,
    hard_pos_weight: float = 3.0,
    batch_size: int = 512,
    use_amp: bool = True,
    use_cosine_lr: bool = True,
    device_id: int | None = None,
    restore_device: bool = True,
    seed: int = 0,
) -> nn.Module:
    """
    Fine-tune plant head using Jin et al. §4.1 & §4.4 protocol:
      - Standard weighted BCE loss (NO Focal Loss, which amplifies mined-label noise per §4.4)
      - Balanced hard-negative + hard-positive mixture at lower fine-tuning learning rate.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    orig_dev = next(model.parameters()).device
    xs = [np.asarray(X_base, dtype=np.float32)]
    ys = [np.asarray(y_base, dtype=np.float32)]
    ws = [np.ones(len(X_base), dtype=np.float32)]

    if X_hard_neg is not None and len(X_hard_neg) > 0:
        xs.append(np.asarray(X_hard_neg, dtype=np.float32))
        ys.append(np.zeros(len(X_hard_neg), dtype=np.float32))
        ws.append(np.full(len(X_hard_neg), float(hard_neg_weight), dtype=np.float32))

    if X_hard_pos is not None and len(X_hard_pos) > 0:
        xs.append(np.asarray(X_hard_pos, dtype=np.float32))
        ys.append(np.ones(len(X_hard_pos), dtype=np.float32))
        ws.append(np.full(len(X_hard_pos), float(hard_pos_weight), dtype=np.float32))

    if torch.cuda.is_available():
        dev_idx = 0 if device_id is None else int(device_id) % torch.cuda.device_count()
        dev = torch.device(f"cuda:{dev_idx}")
        torch.backends.cudnn.benchmark = True
    else:
        dev = torch.device("cpu")
    model.to(dev)
    amp_on = bool(use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

    X_all = torch.from_numpy(np.concatenate(xs, axis=0)).pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else torch.from_numpy(np.concatenate(xs, axis=0)).to(dev)
    y_all = torch.from_numpy(np.concatenate(ys)).pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else torch.from_numpy(np.concatenate(ys)).to(dev)
    w_all = torch.from_numpy(np.concatenate(ws)).pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else torch.from_numpy(np.concatenate(ws)).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
        if use_cosine_lr
        else None
    )
    n_s = len(X_all)
    bs = min(max(batch_size, 32), n_s)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_s)
        stepped = False
        for start in range(0, n_s, bs):
            idx = perm[start : start + bs]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                logits = model(X_all[idx])
            loss = (F.binary_cross_entropy_with_logits(logits.float(), y_all[idx], reduction="none") * w_all[idx]).mean()
            opt.zero_grad(set_to_none=True)
            prev_scale = scaler.get_scale() if amp_on else None
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if (not amp_on) or scaler.get_scale() >= prev_scale:
                stepped = True
        if sched is not None and stepped:
            sched.step()
    model.eval()
    if restore_device and next(model.parameters()).device != orig_dev:
        model.to(orig_dev)
    return model


def predict_plant_scores(model: nn.Module, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Device-safe batched probability prediction for `PlantHead` or `PlantPatchCNN`."""
    dev = next(model.parameters()).device
    model.eval()
    X_arr = np.asarray(X, dtype=np.float32)
    probs = []
    with torch.no_grad():
        for s in range(0, len(X_arr), batch_size):
            xb = torch.from_numpy(X_arr[s : s + batch_size]).to(dev, non_blocking=(dev.type == "cuda"))
            probs.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(probs).astype(np.float32) if probs else np.empty((0,), dtype=np.float32)
