"""Shared physical-unit metrics and deterministic baselines."""

import numpy as np

from airq.data.generation.contracts import POLLUTANTS


def persistence(values, masks):
    """Most-recent valid value over the supplied history frames."""
    values, masks = np.asarray(values), np.asarray(masks, dtype=bool)
    prediction = np.full(values.shape[1:], np.nan, dtype=np.float64)
    valid = np.zeros_like(prediction, dtype=bool)
    for frame, mask in zip(values, masks, strict=True):
        accepted = mask & np.isfinite(frame)
        prediction[accepted] = frame[accepted]
        valid |= accepted
    return prediction, valid


def climatology(stats, shape):
    means = np.array([stats["pollutants"][p]["raw_mean"] for p in POLLUTANTS], dtype=np.float64)
    return np.broadcast_to(means[:, None, None], shape)


def metrics(prediction, target, mask, train_std):
    """NRMSE denominator is population std of raw TRAIN valid pixels."""
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    mask = np.asarray(mask, dtype=bool)
    empty = {
        "MAE": None,
        "RMSE": None,
        "NRMSE": None,
        "R2": None,
        "Pearson_r": None,
        "bias": None,
        "median_absolute_error": None,
        "valid_count": 0,
    }
    if not mask.any():
        return empty
    if not np.isfinite(target[mask]).all() or not np.isfinite(prediction[mask]).all():
        raise ValueError("Nonfinite prediction/target on the fixed evaluation support")

    y = target[mask].astype(np.float64)
    p = prediction[mask].astype(np.float64)
    error = p - y
    sst = np.square(y - y.mean()).sum()
    pss = np.square(p - p.mean()).sum()
    rmse = float(np.sqrt(np.mean(error**2)))
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": rmse,
        "NRMSE": rmse / train_std if train_std > 0 else None,
        "R2": float(1 - np.square(error).sum() / sst) if sst > 0 else None,
        "Pearson_r": (
            float(np.sum((y - y.mean()) * (p - p.mean())) / np.sqrt(sst * pss))
            if sst * pss > 0
            else None
        ),
        "bias": float(error.mean()),
        "median_absolute_error": float(np.median(np.abs(error))),
        "valid_count": len(y),
    }


def evaluate(dataset, predict):
    predictions, references, targets, masks, dates = [], [], [], [], []
    target_count = np.zeros(3, dtype=np.int64)
    for item in dataset:
        predictions.append(np.asarray(predict(item)))
        reference, _ = persistence(item["history_raw"][-2:], item["history_mask"][-2:])
        references.append(reference)
        targets.append(item["target_raw"])
        masks.append(item["eval_mask"])
        target_count += item["target_mask"].sum(axis=(1, 2))
        dates.append(item["target_start"])

    predictions, references, targets, masks = map(
        np.stack, (predictions, references, targets, masks)
    )
    result = {}
    for channel, gas in enumerate(POLLUTANTS):
        std = dataset.stats["pollutants"][gas]["raw_std"]
        model_metrics = metrics(predictions[:, channel], targets[:, channel], masks[:, channel], std)
        reference_metrics = metrics(
            references[:, channel], targets[:, channel], masks[:, channel], std
        )
        for name in ("MAE", "RMSE"):
            model_value = model_metrics[name]
            reference_value = reference_metrics[name]
            model_metrics[f"{name}_skill_vs_persistence"] = (
                1 - model_value / reference_value
                if model_value is not None and reference_value is not None and reference_value > 0
                else None
            )
        model_metrics["target_valid_count"] = int(target_count[channel])
        model_metrics["excluded_no_recent_history"] = (
            int(target_count[channel]) - model_metrics["valid_count"]
        )
        result[gas] = model_metrics

    dataset_source = dataset.index.get("dataset_source", "dataset_v2")
    if dataset_source == "audited_v1":
        units = (
            "audited stored V1 dataset units; historical physical-unit provenance "
            "not independently verified; dimensionless NRMSE/R2/Pearson/skill"
        )
    else:
        units = "mol/m^2; dimensionless NRMSE/R2/Pearson/skill"

    return {
        "pollutants": result,
        "target_dates": dates,
        "target_date_count": len(dates),
        "mask_policy": (
            "target_valid AND any_valid_in_last_2_history_frames; "
            "same for B0/B1/B2 and T2/T3/T4"
        ),
        "dataset_source": dataset_source,
        "scientific_label": dataset.index.get("scientific_label"),
        "units": units,
        "NRMSE_denominator": "raw_train_valid_population_std",
    }
