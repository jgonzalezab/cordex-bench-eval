#!/usr/bin/env python3
"""
Tail amplification of extremes vs the mean shift (end-century).

Scatter panels: y = area-mean extreme CC signal (TXx / Rx1day);
x = area-mean mean CC signal (tasmax / pr). Two PDFs (perfect | imperfect),
each two rows (temperature, precipitation) × three domain columns. Every
model is one point; the RCM is a single reference point (no condition
dimension). The 1:1 line is the locus where the extreme shifts with the
mean (no change in distribution shape).

Requires the shared area-mean cache from analyses/ESD/cache/build_cache.py.

See README.md.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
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

PERIOD = "end_century"
CONDITIONS = cc.CONDITIONS
MetricSpec = cc.MetricSpec

COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"
COLOR_REF = "#111111"

OUTPUT_STEMS = {
    "perfect": "tail_amplification_perfect",
    "imperfect": "tail_amplification_imperfect",
}


@dataclass(frozen=True)
class MetricPair:
    mean: MetricSpec
    extreme: MetricSpec


def _metric(key: str) -> MetricSpec:
    for metric in cc.METRICS:
        if metric.key == key:
            return metric
    raise KeyError(key)


PAIRS: tuple[MetricPair, ...] = (
    MetricPair(_metric("mean_tasmax"), _metric("txx")),
    MetricPair(_metric("mean_pr"), _metric("rx1day")),
)


def _class_color(model_class: str) -> str:
    return COLOR_GEN if model_class == "generative" else COLOR_DET


def _signal_lookup(rows: list[dict]) -> dict[tuple[str, str, str, str, str], dict]:
    """Key: (domain, metric, model, period, condition) -> row."""
    out: dict[tuple[str, str, str, str, str], dict] = {}
    for row in rows:
        key = (
            row["domain"],
            row["metric"],
            row["model"],
            row["period"],
            row["condition"],
        )
        out[key] = row
    return out


def _panel_points(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    pair: MetricPair,
    condition: str,
) -> list[dict]:
    """Join mean (x) and extreme (y) end-century signals for one condition."""
    models = sorted({
        key[2] for key in lookup
        if key[0] == domain and key[1] == pair.mean.key
    })
    points: list[dict] = []
    for model in models:
        x_row = lookup.get((domain, pair.mean.key, model, PERIOD, condition))
        y_row = lookup.get((domain, pair.extreme.key, model, PERIOD, condition))
        if x_row is None or y_row is None:
            continue
        x = float(x_row["signal"])
        y = float(y_row["signal"])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        points.append({
            "model": model,
            "model_class": x_row["model_class"],
            "uses_orography": bool(x_row["uses_orography"]),
            "x": x,
            "y": y,
        })
    return points


def _ref_xy(
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    pair: MetricPair,
) -> tuple[float, float]:
    x = float(references.get((domain, pair.mean.key, PERIOD), float("nan")))
    y = float(references.get((domain, pair.extreme.key, PERIOD), float("nan")))
    return x, y


def _is_flagged(
    value: float,
    bounds: tuple[float, float] | None,
    ref: float,
    median_abs_dev: float,
    min_delta: float,
) -> bool:
    if not np.isfinite(value):
        return False
    tukey = bounds is not None and (value < bounds[0] or value > bounds[1])
    dev = abs(value - ref) if np.isfinite(ref) else abs(value)
    large_vs_ref = dev >= max(3.0 * median_abs_dev, min_delta)
    return tukey and large_vs_ref


def _panel_outlier_models(
    points: list[dict],
    ref_x: float,
    ref_y: float,
    *,
    mean_key: str,
    extreme_key: str,
) -> set[str]:
    """Outlier model names; Tukey + min-delta vs RCM."""
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    bounds_x = cc._robust_limits(xs)
    bounds_y = cc._robust_limits(ys)

    def _deviations(coord: str, ref: float) -> list[float]:
        return [
            abs(point[coord] - ref) if np.isfinite(ref) else abs(point[coord])
            for point in points
        ]

    med_x = float(np.median(_deviations("x", ref_x))) if points else 0.0
    med_y = float(np.median(_deviations("y", ref_y))) if points else 0.0
    min_x = cc.OUTLIER_MIN_DELTA[mean_key]
    min_y = cc.OUTLIER_MIN_DELTA[extreme_key]

    omitted: set[str] = set()
    for point in points:
        if (
            _is_flagged(point["x"], bounds_x, ref_x, med_x, min_x)
            or _is_flagged(point["y"], bounds_y, ref_y, med_y, min_y)
        ):
            omitted.add(point["model"])
    return omitted


def _equal_limits(values: list[float], *, pad_frac: float = 0.08) -> tuple[float, float]:
    """Inclusive origin, equal x/y span, padded."""
    finite = [v for v in values if np.isfinite(v)]
    finite.append(0.0)
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    span = hi - lo
    if span <= 0.0:
        span = 1.0
    pad = span * pad_frac
    return lo - pad, hi + pad


def _paired_limits(
    lookup: dict[tuple[str, str, str, str, str], dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    pair: MetricPair,
    filter_outliers: bool,
) -> tuple[float, float]:
    """Shared axis limits for the perfect and imperfect PDFs of one panel."""
    ref_x, ref_y = _ref_xy(references, domain=domain, pair=pair)
    vals: list[float] = [ref_x, ref_y]
    for condition in CONDITIONS:
        points = _panel_points(lookup, domain=domain, pair=pair, condition=condition)
        omitted: set[str] = set()
        if filter_outliers:
            omitted = _panel_outlier_models(
                points, ref_x, ref_y,
                mean_key=pair.mean.key, extreme_key=pair.extreme.key,
            )
        for point in points:
            if point["model"] in omitted:
                continue
            vals.extend([point["x"], point["y"]])
    return _equal_limits(vals)


def _edge_marker(x: float, y: float, lo: float, hi: float) -> tuple[float, float, str]:
    """Clip an omitted outlier to the axis box; triangle points outward."""
    cx = float(np.clip(x, lo, hi))
    cy = float(np.clip(y, lo, hi))
    dy_hi = y - hi
    dy_lo = lo - y
    dx_hi = x - hi
    dx_lo = lo - x
    overflow = max(dy_hi, dy_lo, dx_hi, dx_lo)
    if overflow <= 0.0:
        dist = {
            "^": hi - y,
            "v": y - lo,
            ">": hi - x,
            "<": x - lo,
        }
        marker = min(dist, key=dist.get)
        if marker == "^":
            return cx, hi, marker
        if marker == "v":
            return cx, lo, marker
        if marker == ">":
            return hi, cy, marker
        return lo, cy, marker
    if overflow == dy_hi:
        return cx, hi, "^"
    if overflow == dy_lo:
        return cx, lo, "v"
    if overflow == dx_hi:
        return hi, cy, ">"
    return lo, cy, "<"


def _scatter_model(ax: plt.Axes, x: float, y: float, *, color: str, orog: bool) -> None:
    ax.scatter(
        [x], [y],
        s=22 if orog else 26,
        marker="o",
        facecolors="none" if orog else color,
        edgecolors=color,
        linewidths=0.7 if orog else 0.4,
        alpha=0.85,
        zorder=3,
    )


def _draw_diagonal(ax: plt.Axes) -> None:
    ax.axline(
        (0.0, 0.0),
        slope=1.0,
        color="black",
        linewidth=1.0,
        linestyle="-",
        zorder=1.5,
    )


def _ratio_label(x: float, y: float) -> str | None:
    if not np.isfinite(x) or not np.isfinite(y) or abs(x) < 0.2:
        return None
    if x * y <= 0.0:
        return None
    return f"{y / x:.1f}×"


def plot_panel(
    ax: plt.Axes,
    lookup: dict[tuple[str, str, str, str, str], dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    pair: MetricPair,
    condition: str,
    limits: tuple[float, float],
    show_ylabel: bool,
    filter_outliers: bool = True,
) -> set[str]:
    points = _panel_points(lookup, domain=domain, pair=pair, condition=condition)
    ref_x, ref_y = _ref_xy(references, domain=domain, pair=pair)
    lo, hi = limits

    omitted_models: set[str] = set()
    if filter_outliers:
        omitted_models = _panel_outlier_models(
            points, ref_x, ref_y,
            mean_key=pair.mean.key, extreme_key=pair.extreme.key,
        )

    ax.axhline(0.0, color="#bbbbbb", linewidth=0.5, zorder=1)
    ax.axvline(0.0, color="#bbbbbb", linewidth=0.5, zorder=1)
    _draw_diagonal(ax)

    for point in points:
        if point["model"] in omitted_models:
            continue
        _scatter_model(
            ax, point["x"], point["y"],
            color=_class_color(point["model_class"]),
            orog=point["uses_orography"],
        )

    if np.isfinite(ref_x) and np.isfinite(ref_y):
        ax.scatter(
            [ref_x], [ref_y],
            s=90,
            marker="*",
            c=COLOR_REF,
            edgecolors=COLOR_REF,
            linewidths=0.4,
            zorder=5,
        )
        label = _ratio_label(ref_x, ref_y)
        if label is not None:
            ax.annotate(
                label,
                xy=(ref_x, ref_y),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=7,
                color=COLOR_REF,
                ha="left",
                va="bottom",
                zorder=6,
            )

    if filter_outliers and omitted_models:
        for point in points:
            if point["model"] not in omitted_models:
                continue
            color = _class_color(point["model_class"])
            cx, cy, marker = _edge_marker(point["x"], point["y"], lo, hi)
            ax.scatter(
                [cx], [cy],
                s=22,
                marker=marker,
                c="none",
                edgecolors=color,
                linewidths=0.9,
                alpha=0.9,
                zorder=4,
            )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, pad=2)
    ax.set_xlabel(pair.mean.ylabel, fontsize=10)
    if show_ylabel:
        ax.set_ylabel(pair.extreme.ylabel, fontsize=10)

    if omitted_models:
        note = "Omitted: " + ", ".join(sorted(omitted_models))
        if len(note) > 42:
            shown = sorted(omitted_models)[:2]
            note = f"Omitted: {', '.join(shown)}, +{len(omitted_models) - 2}"
        ax.text(
            0.98, 0.02, note,
            transform=ax.transAxes,
            ha="right", va="bottom",
            fontsize=5.5, color="#555555",
            clip_on=False,
        )
    return omitted_models


def generate_figure(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    condition: str,
    filter_outliers: bool = True,
    grid: str = cc.GRID_ALL,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lookup = _signal_lookup(rows)

    ncols = len(domains)
    fig = plt.figure(figsize=(4.0 * ncols + 0.6, 8.2))
    gs = fig.add_gridspec(
        3, ncols,
        height_ratios=[1.0, 0.22, 1.0],
        hspace=0.38,
        wspace=0.28,
        left=0.09,
        right=0.98,
        top=0.93,
        bottom=0.12,
    )
    axes = np.empty((len(PAIRS), ncols), dtype=object)
    gs_rows = (0, 2)
    for row_idx, gs_row in enumerate(gs_rows):
        for col_idx in range(ncols):
            axes[row_idx, col_idx] = fig.add_subplot(gs[gs_row, col_idx])

    all_omitted: set[str] = set()
    for row_idx, pair in enumerate(PAIRS):
        for col_idx, domain in enumerate(domains):
            ax = axes[row_idx, col_idx]
            limits = _paired_limits(
                lookup, references,
                domain=domain, pair=pair, filter_outliers=filter_outliers,
            )
            omitted = plot_panel(
                ax, lookup, references,
                domain=domain,
                pair=pair,
                condition=condition,
                limits=limits,
                show_ylabel=(col_idx == 0),
                filter_outliers=filter_outliers,
            )
            all_omitted |= omitted
            if row_idx == 0:
                ax.set_title(domain, fontweight="bold", fontsize=10, pad=8)

    legend_handles = [
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="none", markeredgecolor="#666666",
            markersize=6, label="With orography",
        ),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="#666666", markeredgecolor="#666666",
            markersize=6, label="No orography",
        ),
        Line2D(
            [0], [0], marker="*", color="w",
            markerfacecolor=COLOR_REF, markeredgecolor=COLOR_REF,
            markersize=10, linestyle="None", label="RCM reference",
        ),
        Line2D(
            [0], [0], color="black", linestyle="-", linewidth=1.0,
            label="1:1",
        ),
    ]
    if filter_outliers:
        legend_handles.append(
            Line2D(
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
        print(
            f"Omitted outlier models ({condition}): {', '.join(sorted(all_omitted))}",
        )

    stem = cc.pdf_stem(output_dir / OUTPUT_STEMS[condition], grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")


def generate_combined_figure(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    filter_outliers: bool = True,
    grid: str = cc.GRID_ALL,
) -> None:
    """Perfect and imperfect blocks in one figure, with block titles and a single legend."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lookup = _signal_lookup(rows)
    ncols = len(domains)
    fig = plt.figure(figsize=(4.0 * ncols + 0.6, 15.0))
    gs = fig.add_gridspec(
        5, ncols,
        height_ratios=[1.0, 1.0, 0.30, 1.0, 1.0],
        hspace=0.42,
        wspace=0.34,
        left=0.09,
        right=0.98,
        top=0.95,
        bottom=0.07,
    )
    block_rows = {"perfect": (0, 1), "imperfect": (3, 4)}
    block_titles = {"perfect": "Perfect predictors", "imperfect": "Imperfect predictors"}
    all_omitted: set[str] = set()
    first_axes: dict[str, plt.Axes] = {}
    for condition in CONDITIONS:
        for row_idx, (gs_row, pair) in enumerate(zip(block_rows[condition], PAIRS)):
            for col_idx, domain in enumerate(domains):
                ax = fig.add_subplot(gs[gs_row, col_idx])
                limits = _paired_limits(
                    lookup, references,
                    domain=domain, pair=pair, filter_outliers=filter_outliers,
                )
                all_omitted |= plot_panel(
                    ax, lookup, references,
                    domain=domain, pair=pair, condition=condition, limits=limits,
                    show_ylabel=True, filter_outliers=filter_outliers,
                )
                if row_idx == 0:
                    ax.set_title(domain, fontweight="bold", fontsize=11, pad=8)
                    if col_idx == 0:
                        first_axes[condition] = ax

    fig.canvas.draw()
    for condition, ax in first_axes.items():
        y_top = ax.get_position().y1
        fig.text(
            0.5, y_top + 0.03, block_titles[condition],
            ha="center", va="bottom", fontsize=14, fontweight="bold",
        )

    legend_handles = [
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="#666666", markersize=7, label="With orography"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#666666",
               markeredgecolor="#666666", markersize=7, label="No orography"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=COLOR_REF,
               markeredgecolor=COLOR_REF, markersize=11, linestyle="None",
               label="RCM reference"),
    ]
    if filter_outliers:
        legend_handles.append(
            Line2D([0], [0], marker="^", color="w", markerfacecolor="none",
                   markeredgecolor="#666666", markersize=7, linestyle="None",
                   label="Outlier omitted"),
        )
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3, frameon=False,
        fontsize=11, bbox_to_anchor=(0.5, 0.0),
    )
    if filter_outliers and all_omitted:
        print(f"Omitted outlier models (combined): {', '.join(sorted(all_omitted))}")
    stem = cc.pdf_stem(output_dir / "tail_amplification", grid)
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
        "--settings",
        nargs="+",
        choices=CONDITIONS,
        default=list(CONDITIONS),
        help="Evaluation frameworks to write (default: perfect imperfect).",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="Plot all signals including outliers (no panel clipping or omission notes)",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Write one figure with perfect and imperfect blocks (paper figure)",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)

    print(f"Loading area-mean cache from {args.cache_dir} (grid={args.grid}) …", flush=True)
    print(f"Period: {PERIOD}; settings: {', '.join(args.settings)}", flush=True)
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

    if args.combined:
        generate_combined_figure(
            rows, references, args.output_dir, domains=plot_domains,
            filter_outliers=not args.no_outlier_filter, grid=args.grid,
        )
        return
    for condition in dict.fromkeys(args.settings):
        generate_figure(
            rows,
            references,
            args.output_dir,
            domains=plot_domains,
            condition=condition,
            filter_outliers=not args.no_outlier_filter,
            grid=args.grid,
        )


if __name__ == "__main__":
    main()
