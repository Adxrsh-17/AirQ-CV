"""Standalone forensic figures, without reprojecting or resampling source rasters."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from airq.data.masks import validity_mask


def generate_plots(audit, output_root, raw_root):
    out = Path(output_root) / "plots" / "data_audit"
    out.mkdir(parents=True, exist_ok=True)
    pairing = pd.DataFrame(audit["manifest"]["rows"])
    pairing["date_plot"] = pd.to_datetime(pairing["date"])

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 3.5))
    for y, (name, group) in enumerate(pairing.groupby("classification")):
        ax.scatter(group.date_plot, np.full(len(group), y), s=13, label=f"{name} ({len(group)})")
    ax.set_yticks([])
    ax.set(
        title="Manifest dates: physical pairing (cloud-gap labels from manifest)",
        xlabel="Composite start date",
    )
    ax.legend(loc="upper center", ncols=2)
    save(fig, "paired_vs_unpaired_timeline.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    for name, dates in [
        ("S2 / paired", pairing.loc[pairing.s2_exists, "date_plot"]),
        ("S5P", pairing.loc[pairing.s5p_exists, "date_plot"]),
    ]:
        counts = dates.sort_values().diff().dt.days.dropna().value_counts().sort_index()
        ax.plot(counts.index, counts.values, marker="o", label=name)
    ax.set(
        xlabel="Actual delta days between consecutive physical observations",
        ylabel="Count",
        title="All temporal intervals, including regular cadence",
    )
    ax.legend()
    save(fig, "temporal_gap_distribution.png")

    monthly = (
        pairing.assign(month=pairing.date_plot.dt.month, missing=~pairing.s2_exists)
        .groupby("month")
        .missing.agg(["sum", "count"])
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(monthly.index, monthly["sum"] / monthly["count"] * 100)
    ax.set(
        xticks=range(1, 13),
        xlabel="Month",
        ylabel="Missing S2 (%)",
        title="S2 missingness by month (archive pooled)",
    )
    save(fig, "s2_missingness_by_month.png")

    channels = pd.DataFrame(audit["numeric"]["channels"])
    s5p = channels[channels.family == "s5p"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(s5p))
    ax.bar(x, s5p.valid_fraction * 100, label="Numerically valid, includes zero")
    ax.bar(x, s5p.valid_zero_fraction * 100, label="Exact zero (provisional validity)")
    ax.set(
        xticks=x,
        xticklabels=s5p.channel,
        ylabel="% of stored cells",
        ylim=(0, 100),
        title="S5P numeric validity; channel labels provisional",
    )
    ax.legend()
    save(fig, "pollutant_valid_fraction.png")

    maps = audit.get("zero_semantics", {}).get("maps", {})
    if maps:
        fig, axes = plt.subplots(1, len(maps), figsize=(13, 4), squeeze=False)
        for ax, (band, values) in zip(axes[0], maps.items()):
            counts, valid = np.array(values["zero"]), np.array(values["valid"])
            frequency = np.divide(counts, valid, out=np.full(counts.shape, np.nan), where=valid > 0)
            plot = ax.imshow(frequency, vmin=0, vmax=1, interpolation="nearest")
            ax.set(
                title=f"S5P band {band}: zero / valid", xlabel="Stored grid column", ylabel="Stored grid row"
            )
            fig.colorbar(plot, ax=ax, shrink=0.8)
        save(fig, "s5p_zero_occurrence.png")

    for family, filename in [("s5p", "pollutant_distributions.png"), ("s2", "s2_channel_distributions.png")]:
        hists = [h for h in audit["numeric"]["histograms"].values() if h["family"] == family]
        fig, axes = plt.subplots(len(hists), 2, figsize=(12, 2.6 * len(hists)), squeeze=False)
        for i, h in enumerate(hists):
            for j, mode in enumerate(["linear", "signed_log"]):
                edges = np.array(h[f"{mode}_edges"])
                axes[i, j].stairs(h[f"{mode}_counts"], edges, fill=True)
                axes[i, j].set_yscale("log")
                axes[i, j].set(title=f"{h['channel']} (provisional) — {mode}", ylabel="Pixel count (log)")
                axes[i, j].set_xlabel(
                    "Stored value; units unverified"
                    if j == 0
                    else f"sign(x) log10(1+abs(x)/{h['linthresh']:.3g})"
                )
        save(fig, filename)

    paired = pairing[pairing.classification == "paired_valid_candidate"]
    rng = np.random.default_rng(audit["config"]["seed"])
    selected = sorted(
        rng.choice(len(paired), size=min(audit["config"]["visual_sample_count"], len(paired)), replace=False)
    )
    sample_records = []
    if not selected:
        return sample_records
    first = paired.iloc[selected[0]]
    fig, ax = plt.subplots(figsize=(8, 7))
    for family, color in [("s2", "tab:green"), ("s5p", "tab:purple")]:
        with rasterio.open(Path(raw_root) / first[f"{family}_relative_path"]) as ds:
            left, bottom, right, top = ds.bounds
            ax.add_patch(
                Rectangle(
                    (left, bottom),
                    right - left,
                    top - bottom,
                    fill=False,
                    edgecolor=color,
                    linewidth=2,
                    label=f"{family} stored extent",
                )
            )
            for col in np.linspace(0, ds.width, min(ds.width + 1, 15)):
                px = ds.transform.c + col * ds.transform.a
                ax.plot([px, px], [bottom, top], color=color, alpha=0.2, linewidth=0.5)
            for row in np.linspace(0, ds.height, min(ds.height + 1, 15)):
                py = ds.transform.f + row * ds.transform.e
                ax.plot([left, right], [py, py], color=color, alpha=0.2, linewidth=0.5)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set(
        xlabel="Longitude (degrees)",
        ylabel="Latitude (degrees)",
        title=f"Stored extents and grid lines: {first['date']}\nS2 lines thinned for display; no raster resampling",
    )
    ax.legend()
    save(fig, "s2_s5p_extent_overlay.png")

    fig, axes = plt.subplots(len(selected), 2, figsize=(10, 3.2 * len(selected)), squeeze=False)
    for i, selected_index in enumerate(selected):
        row = paired.iloc[selected_index]
        for j, family in enumerate(["s2", "s5p"]):
            with rasterio.open(Path(raw_root) / row[f"{family}_relative_path"]) as ds:
                values = ds.read(1)
                mask = validity_mask(values, ds.nodatavals[0], ds.read_masks(1))
                plot = axes[i, j].imshow(
                    np.ma.array(values, mask=~mask),
                    interpolation="nearest",
                    extent=[ds.bounds.left, ds.bounds.right, ds.bounds.bottom, ds.bounds.top],
                    origin="upper",
                )
                axes[i, j].set_title(f"{row['date']} {family} band 1 ({mask.mean():.1%} valid)")
                axes[i, j].set(xlabel="Longitude", ylabel="Latitude")
                fig.colorbar(plot, ax=axes[i, j], shrink=0.8)
        sample_records.append(
            {
                "date": row["date"],
                "s2_file": row.s2_file,
                "s5p_file": row.s5p_file,
                "sampling_seed": audit["config"]["seed"],
            }
        )
    save(fig, "ten_paired_scene_diagnostics.png")
    return sample_records
