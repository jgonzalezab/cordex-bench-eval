#!/usr/bin/env python3
"""
CC-signal fidelity across periods (all models, all domains).

Scatter panels: y = domain area-mean climate-change signal; x = evaluation
setting (perfect/imperfect × mid/end century). Reference RCM signal shown as
horizontal lines; model dots are class-coloured with per-class violin summaries.

Generative ensembles: climate-change signal is computed per member (same-condition
historical → future), then averaged across members. Deterministic models and the
RCM reference use a single hist→future delta.

Requires the shared area-mean cache from analyses/ESD/cache/build_cache.py.

See README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Project / shared cache imports
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"  # analyses/ESD/cache
ROOT = HERE.parents[3]  # cordex-bench-eval repo root

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
DOMAINS_FILTER: tuple[str, ...] | None = None

FUTURE_PERIODS = cc.FUTURE_PERIODS
CONDITIONS = cc.CONDITIONS
METRICS = cc.METRICS
MetricSpec = cc.MetricSpec

COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"
COLOR_REF = "#111111"

X_POSITIONS = {
    ("mid_century", "perfect"): 0.0,
    ("mid_century", "imperfect"): 1.0,
    ("end_century", "perfect"): 3.0,
    ("end_century", "imperfect"): 4.0,
}
PERIOD_X_SPAN = {
    "mid_century": (-0.45, 1.45),
    "end_century": (2.55, 4.45),
}


def _panel_outlier_keys(
    grouped: dict[tuple[str, str], list[dict]],
    ref_by_period: dict[str, float],
    *,
    metric_key: str,
) -> tuple[set[tuple[str, str, str]], set[str]]:
    """Return outlier (model, period, condition) keys and affected model names."""
    all_signals = [
        entry["signal"]
        for entries in grouped.values()
        for entry in entries
    ]
    bounds = cc._robust_limits(all_signals)

    deviations = []
    for (period, _condition), entries in grouped.items():
        ref = ref_by_period.get(period, float("nan"))
        for entry in entries:
            signal = entry["signal"]
            if not np.isfinite(signal):
                continue
            deviations.append(abs(signal - ref) if np.isfinite(ref) else abs(signal))
    median_abs_dev = float(np.median(deviations)) if deviations else 0.0
    min_delta = cc.OUTLIER_MIN_DELTA[metric_key]

    outlier_keys: set[tuple[str, str, str]] = set()
    for (period, condition), entries in grouped.items():
        ref = ref_by_period.get(period, float("nan"))
        for entry in entries:
            signal = entry["signal"]
            if not np.isfinite(signal):
                continue
            dev = abs(signal - ref) if np.isfinite(ref) else abs(signal)
            tukey = bounds is not None and (signal < bounds[0] or signal > bounds[1])
            large_vs_ref = dev >= max(3.0 * median_abs_dev, min_delta)
            if tukey and large_vs_ref:
                outlier_keys.add((entry["model"], period, condition))

    omitted_models = sorted({model for model, _, _ in outlier_keys})
    return outlier_keys, omitted_models


def _panel_values(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    metric: MetricSpec,
) -> tuple[dict[tuple[str, str], list[dict]], dict[str, float]]:
    grouped: dict[tuple[str, str], list[dict]] = {(p, c): [] for p in FUTURE_PERIODS for c in CONDITIONS}
    for row in rows:
        if row["domain"] != domain or row["metric"] != metric.key:
            continue
        grouped[(row["period"], row["condition"])].append(row)

    ref_by_period = {
        period: references[(domain, metric.key, period)]
        for period in FUTURE_PERIODS
    }
    return grouped, ref_by_period


def _jitter_x(base_x: float, model: str, period: str, condition: str, *, width: float = 0.11) -> float:
    seed = hash((model, period, condition)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return base_x + rng.uniform(-width, width)


def plot_violin(ax: plt.Axes, values: list[float], x: float, color: str, *, width: float = 0.24) -> None:
    clean = [v for v in values if np.isfinite(v)]
    if len(clean) < 2:
        return
    parts = ax.violinplot(
        clean,
        positions=[x],
        widths=width,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.18)
        body.set_linewidth(0.8)
    if "cmedians" in parts:
        parts["cmedians"].set_color(color)
        parts["cmedians"].set_linewidth(1.0)


def plot_panel(
    ax: plt.Axes,
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    metric: MetricSpec,
    show_ylabel: bool,
    filter_outliers: bool = True,
) -> set[str]:
    grouped, ref_by_period = _panel_values(rows, references, domain=domain, metric=metric)

    outlier_keys: set[tuple[str, str, str]] = set()
    omitted_models: set[str] = set()
    if filter_outliers:
        outlier_keys, omitted_models_list = _panel_outlier_keys(
            grouped, ref_by_period, metric_key=metric.key,
        )
        omitted_models = set(omitted_models_list)

    for period in FUTURE_PERIODS:
        x0, x1 = PERIOD_X_SPAN[period]
        ref = ref_by_period[period]
        if np.isfinite(ref):
            ax.hlines(ref, x0, x1, colors=COLOR_REF, linewidth=1.4, zorder=1)

    for (period, condition), entries in grouped.items():
        base_x = X_POSITIONS[(period, condition)]
        by_class = {"generative": [], "deterministic": []}
        for entry in entries:
            key = (entry["model"], period, condition)
            if key in outlier_keys:
                continue
            by_class[entry["model_class"]].append(entry)

        for mclass, color, offset in (
            ("generative", COLOR_GEN, -0.17),
            ("deterministic", COLOR_DET, 0.17),
        ):
            values = [item["signal"] for item in by_class[mclass]]
            plot_violin(ax, values, base_x + offset, color)

            for item in by_class[mclass]:
                x = _jitter_x(base_x, item["model"], period, condition)
                ax.scatter(
                    x, item["signal"],
                    s=12 if item["uses_orography"] else 14,
                    c=color if not item["uses_orography"] else "none",
                    edgecolors=color,
                    linewidths=0.7 if item["uses_orography"] else 0.0,
                    alpha=0.85,
                    zorder=3,
                )

    if filter_outliers and outlier_keys:
        ax.autoscale(axis="y")
        ylo, yhi = ax.get_ylim()
        for (period, condition), entries in grouped.items():
            base_x = X_POSITIONS[(period, condition)]
            for entry in entries:
                key = (entry["model"], period, condition)
                if key not in outlier_keys:
                    continue
                signal = entry["signal"]
                if not np.isfinite(signal):
                    continue
                color = COLOR_GEN if entry["model_class"] == "generative" else COLOR_DET
                clip_y = yhi if signal > yhi else ylo
                marker = "^" if signal > yhi else "v"
                x = _jitter_x(base_x, entry["model"], period, condition, width=0.08)
                ax.scatter(
                    x, clip_y,
                    s=22,
                    marker=marker,
                    c="none",
                    edgecolors=color,
                    linewidths=0.9,
                    alpha=0.9,
                    zorder=4,
                )

    if omitted_models:
        label = "Omitted: " + ", ".join(sorted(omitted_models))
        if len(label) > 42:
            shown = sorted(omitted_models)[:2]
            label = f"Omitted: {', '.join(shown)}, +{len(omitted_models) - 2}"
        ax.text(
            0.98, 0.02, label,
            transform=ax.transAxes,
            ha="right", va="bottom",
            fontsize=5.5, color="#555555",
            clip_on=False,
        )

    ax.set_xlim(-0.7, 4.7)
    ax.set_xticks([0.0, 1.0, 3.0, 4.0])
    ax.set_xticklabels(["Perfect", "Imperfect", "Perfect", "Imperfect"], fontsize=7)
    ax.tick_params(axis="x", labelbottom=True)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    if show_ylabel:
        ax.set_ylabel(metric.ylabel, fontsize=9)
    else:
        ax.set_yticklabels([])

    # Period group labels along the top.
    ax.text(0.23, 1.03, "Mid-century", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    ax.text(0.77, 1.03, "End-century", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    return omitted_models


def generate_figure(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    filter_outliers: bool = True,
    grid: str = cc.GRID_ALL,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    ncols = len(domains)
    # Spacer row between temperature (rows 0–1) and precipitation (rows 2–3).
    metric_gs_rows = (0, 1, 3, 4)
    fig = plt.figure(figsize=(3.8 * ncols + 0.1, 11.0))
    gs = fig.add_gridspec(
        5, ncols,
        height_ratios=[1.0, 1.0, 0.28, 1.0, 1.0],
        hspace=0.28,
        wspace=0.08,
        left=0.08,
        right=0.98,
        top=0.96,
        bottom=0.08,
    )
    axes = np.empty((len(METRICS), ncols), dtype=object)
    for row_idx, gs_row in enumerate(metric_gs_rows):
        for col_idx in range(ncols):
            sharex = axes[0, 0] if (row_idx, col_idx) != (0, 0) else None
            axes[row_idx, col_idx] = fig.add_subplot(gs[gs_row, col_idx], sharex=sharex)

    all_omitted: set[str] = set()
    for row_idx, metric in enumerate(METRICS):
        for col_idx, domain in enumerate(domains):
            ax = axes[row_idx, col_idx]
            omitted = plot_panel(
                ax, rows, references,
                domain=domain,
                metric=metric,
                show_ylabel=(col_idx == 0),
                filter_outliers=filter_outliers,
            )
            all_omitted |= omitted
            if row_idx == 0:
                ax.set_title(domain, fontweight="bold", fontsize=10, pad=16)

    legend_handles = [
        plt.Line2D([0], [0], color=COLOR_REF, linewidth=1.4, label="RCM reference"),
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="none",
            markeredgecolor="#666666", markersize=6, label="With orography",
        ),
    ]
    if filter_outliers:
        legend_handles.append(
            plt.Line2D(
                [0], [0], marker="^", color="w", markerfacecolor="none",
                markeredgecolor="#666666", markersize=6, linestyle="None",
                label="Outlier omitted",
            ),
        )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
    )

    if filter_outliers and all_omitted:
        print(f"Omitted outlier models: {', '.join(sorted(all_omitted))}")

    stem = cc.pdf_stem(output_dir / "cc_signal", grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=SHARED_CACHE,
        help="Shared ESD cache (cc_signals.csv / cc_references.csv)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
        help="Domain subset (default: all domains present in cache)",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="Plot all signals including outliers (no panel clipping or omission notes)",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)

    print(f"Loading area-mean cache from {args.cache_dir} (grid={args.grid}) …", flush=True)
    rows, references = cc.read_area_mean_cache(args.cache_dir, grid=args.grid)
    rows = cc.filter_by_configured_models(rows)
    selected = cc.resolve_models(None)
    if selected is not None:
        print(f"Model filter (config.yaml): {len(selected)} model(s)", flush=True)

    if not rows:
        raise RuntimeError("No model signals in cache; run analyses/ESD/cache/build_cache.py first.")

    available_domains = set(row["domain"] for row in rows)
    if args.domains is not None:
        plot_domains = domains
        missing = [d for d in domains if d not in available_domains]
        if missing:
            print(
                f"Warning: no data for {', '.join(missing)} in cache; "
                f"re-run build_cache.py for missing domains.",
                flush=True,
            )
        rows = [r for r in rows if r["domain"] in plot_domains]
        references = {k: v for k, v in references.items() if k[0] in plot_domains}
    else:
        plot_domains = tuple(dict.fromkeys(row["domain"] for row in rows)) or domains

    generate_figure(
        rows,
        references,
        args.output_dir,
        domains=plot_domains,
        filter_outliers=not args.no_outlier_filter,
        grid=args.grid,
    )


if __name__ == "__main__":
    main()
