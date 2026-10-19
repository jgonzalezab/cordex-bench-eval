#!/usr/bin/env python3
"""
Spatial CC-signal maps for representative DL models.

Two PDFs per domain (temperature and precipitation). Each PDF stacks the
mean block above the extreme:
  _tas = mean_tasmax, then txx
  _pr  = mean_pr, then rx1day
  each metric block = 2x5 panel grid
    columns = RCM | Best | P75 | P50 | P25
    rows    = perfect | imperfect

Model ranks are derived from the shared area-mean CC-signal cache, pooling
generative and deterministic models (no class split). Spatial fields come from
the shared spatial NetCDF cache (analyses/ESD/cache/spatial/).

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Paths / imports
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"  # analyses/ESD/cache
ROOT = HERE.parents[3]  # cordex-bench-eval repo root

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
CONDITIONS = ("perfect", "imperfect")
RANK_LABELS = ("Best", "P75", "P50", "P25")
PERCENTILES = {"P25": 25, "P50": 50, "P75": 75}

# Display order: mean then extreme within each variable PDF.
ALL_METRIC_KEYS = ("mean_tasmax", "txx", "mean_pr", "rx1day")
TEMP_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})
PRECIP_METRIC_KEYS = frozenset({"mean_pr", "rx1day"})
# (file suffix, metric keys belonging to that variable)
VARIABLE_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    ("tas", TEMP_METRIC_KEYS),
    ("pr", PRECIP_METRIC_KEYS),
)

# Smoke-test scope — CLI overrides these. None = all.
DOMAINS_FILTER: tuple[str, ...] | None = None

# Colourbar range overrides (temp: vmax from 0; precip: half-range ±limit).
COLORBAR_LIMIT_DEFAULT: float | None = None
COLORBAR_LIMITS: dict[tuple[str, str], float | None] = {
    ("ALPS", "txx"): 10.0,
    ("NZ", "txx"): 10.0,
}
DEFAULT_N_LEVELS = 18

# Same class colours as cc_signal (generative vs deterministic).
COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"

# Label sizes: structural headers / index labels larger than model names.
FONT_STRUCT = 11
FONT_MODEL = 8.0
FONT_YLABEL = FONT_STRUCT
FONT_CBAR = 6.5

# Metric labels (ylabel / colorbar).
METRIC_YLABELS: dict[str, str] = {
    "mean_tasmax": r"$\Delta$ Mean Tasmax [K]",
    "txx": r"$\Delta$ TXx [K]",
    "mean_pr": r"$\Delta$ Mean Pr. [%]",
    "rx1day": r"$\Delta$ Rx1day [%]",
}


@dataclass(frozen=True)
class SelectedModel:
    rank: str
    model: str
    signal: float
    reference: float
    target: float  # percentile target or reference for Best
    model_class: str


def _class_color(model_class: str) -> str:
    return COLOR_GEN if model_class == "generative" else COLOR_DET


# ---------------------------------------------------------------------------
# Area-mean cache I/O + model selection
# ---------------------------------------------------------------------------
def read_area_mean_cache(
    cache_dir: Path, grid: str = cc.GRID_ALL,
) -> tuple[list[dict], dict[tuple[str, str, str], float]]:
    return cc.read_area_mean_cache(cache_dir, grid=grid)


def select_signal_models(
    rows: list[dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    metric: str,
    period: str,
    condition: str,
) -> dict[str, SelectedModel]:
    """Pool all models (no gen/det split); pick Best and nearest percentile models."""
    subset = [
        r for r in rows
        if r["domain"] == domain
        and r["metric"] == metric
        and r["period"] == period
        and r["condition"] == condition
        and np.isfinite(r["signal"])
    ]
    if not subset:
        raise ValueError(
            f"No area-mean signals for {domain}/{metric}/{period}/{condition}",
        )

    ref_key = (domain, metric, period)
    if ref_key not in references:
        raise KeyError(f"Missing area-mean reference for {ref_key}")
    ref = float(references[ref_key])

    best_row = min(subset, key=lambda r: abs(r["signal"] - ref))
    signals = np.asarray([r["signal"] for r in subset], dtype=float)

    picked: dict[str, SelectedModel] = {
        "Best": SelectedModel(
            rank="Best",
            model=best_row["model"],
            signal=float(best_row["signal"]),
            reference=ref,
            target=ref,
            model_class=str(best_row["model_class"]),
        ),
    }
    for label, pct in PERCENTILES.items():
        target = float(np.percentile(signals, pct))
        nearest = min(subset, key=lambda r: abs(r["signal"] - target))
        picked[label] = SelectedModel(
            rank=label,
            model=nearest["model"],
            signal=float(nearest["signal"]),
            reference=ref,
            target=target,
            model_class=str(nearest["model_class"]),
        )
    return picked


def write_selection_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "domain", "metric", "period", "condition", "rank",
        "model", "signal", "reference", "target",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {path}", flush=True)


# ---------------------------------------------------------------------------
# Spatial cache resolution (shared ESD cache)
# ---------------------------------------------------------------------------
def resolve_metric_specs() -> tuple[cc.MetricSpec, ...]:
    return tuple(cc._metric_by_key(k) for k in ALL_METRIC_KEYS)


def _configured_limit(domain: str, metric_key: str) -> float | None:
    if (domain, metric_key) in COLORBAR_LIMITS:
        return COLORBAR_LIMITS[(domain, metric_key)]
    return COLORBAR_LIMIT_DEFAULT


def resolve_colorbar_limit(
    domain: str,
    metric_key: str,
    fields: list[np.ndarray],
    *,
    positive_only: bool,
) -> float:
    configured = _configured_limit(domain, metric_key)
    if configured is not None:
        return float(configured)
    if positive_only:
        values = []
        for arr in fields:
            clean = arr[np.isfinite(arr) & (arr > 0)]
            if clean.size:
                values.append(clean)
        if not values:
            return 1.0
        return max(float(np.nanpercentile(np.concatenate(values), 98.0)), 1e-6)
    return cc._symmetric_limit(fields, percentile=98.0)


def metric_color_scale(
    domain: str,
    metric_key: str,
    fields: list[np.ndarray],
    *,
    n_levels: int,
) -> tuple[mcolors.Colormap, mcolors.BoundaryNorm, float, float, float]:
    """
    Return (cmap, norm, vmin, vmax, limit_note).

    Temperature: positive-only Reds. Precipitation: diverging BrBG.
    """
    is_temp = metric_key in TEMP_METRIC_KEYS
    if is_temp:
        limit = resolve_colorbar_limit(domain, metric_key, fields, positive_only=True)
        vmin, vmax = 0.0, limit
        base = plt.get_cmap("Reds").resampled(n_levels)
        cmap = base.copy()
        cmap.set_under("white")
        cmap.set_bad("white")
    else:
        limit = resolve_colorbar_limit(domain, metric_key, fields, positive_only=False)
        vmin, vmax = -limit, limit
        cmap = plt.get_cmap("BrBG").resampled(n_levels)

    boundaries = np.linspace(vmin, vmax, n_levels + 1)
    norm = mcolors.BoundaryNorm(boundaries, ncolors=cmap.N, clip=False)
    return cmap, norm, vmin, vmax, limit


def _draw_map(
    ax,
    field,
    values: np.ndarray | None,
    *,
    cmap,
    norm,
    lon: np.ndarray,
    lat: np.ndarray,
    ccrs,
    cfeature,
    mask_nonpositive: bool = False,
) -> None:
    if values is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", fontsize=8)
        return

    plot_vals = np.asarray(values, dtype=float)
    if mask_nonpositive:
        plot_vals = np.where(np.isfinite(plot_vals) & (plot_vals > 0), plot_vals, np.nan)

    kwargs: dict = {
        "cmap": cmap,
        "norm": norm,
        "shading": "auto",
        "rasterized": True,
    }
    if ccrs is not None:
        kwargs["transform"] = ccrs.PlateCarree()
    ax.pcolormesh(lon, lat, plot_vals, **kwargs)
    cc._add_map_features(ax, cfeature)
    cc._set_map_extent(ax, lon, lat, ccrs)
    ax.set_xticks([])
    ax.set_yticks([])


def domain_map_aspect(entry: cc.DomainMetricCache) -> float:
    """Geographic width/height (lon span / lat span) for panel slot sizing."""
    lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    dlon = float(np.nanmax(lon) - np.nanmin(lon))
    dlat = float(np.nanmax(lat) - np.nanmin(lat))
    if not np.isfinite(dlon) or not np.isfinite(dlat) or dlat <= 0:
        return 1.0
    return float(np.clip(dlon / dlat, 0.6, 2.5))


def _pred_for_condition(entry: cc.DomainMetricCache, condition: str):
    if condition == "perfect":
        return entry.pred_perfect, entry.models_perfect
    if condition == "imperfect":
        return entry.pred_imperfect, entry.models_imperfect
    raise ValueError(f"Unknown condition {condition!r}")


def _model_field(pred, model_name: str) -> np.ndarray | None:
    names = set(np.asarray(pred["model"].values).astype(str))
    if model_name not in names:
        return None
    return np.asarray(pred.sel(model=model_name).values, dtype=float)


def load_spatial_entry(
    *,
    domain: str,
    metric_key: str,
    period: str,
    shared_cache_dir: Path,
) -> cc.DomainMetricCache:
    path = cc.spatial_cache_path(shared_cache_dir, domain, metric_key, period)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing spatial cache: {path}. "
            f"Run analyses/ESD/cache/build_cache.py first.",
        )
    return cc.read_domain_cache(path)


# ---------------------------------------------------------------------------
# Figure layout
# ---------------------------------------------------------------------------
def _short_model_label(name: str) -> str:
    return name.replace("_", "\n") if len(name) > 16 else name


def _metric_block_layout(metrics: tuple[cc.MetricSpec, ...]) -> tuple[list[int | None], list[float]]:
    """Return (slot_metric_index_or_None_for_spacer, height_ratios)."""
    slots: list[int | None] = []
    heights: list[float] = []
    for idx, _metric in enumerate(metrics):
        if idx:
            slots.append(None)
            heights.append(0.08)
        slots.append(idx)
        heights.append(1.0)
    return slots, heights


def split_metrics_by_variable(
    metrics: tuple[cc.MetricSpec, ...],
) -> list[tuple[str, tuple[cc.MetricSpec, ...]]]:
    """Group metrics into temperature / precipitation figure batches."""
    groups: list[tuple[str, tuple[cc.MetricSpec, ...]]] = []
    for suffix, keys in VARIABLE_GROUPS:
        subset = tuple(m for m in metrics if m.key in keys)
        if subset:
            groups.append((suffix, subset))
    return groups


def _colorbar_tick_values(boundaries: np.ndarray, *, max_labels: int = 5) -> np.ndarray:
    """Return a spaced subset of colourbar boundaries to avoid overlapping labels."""
    boundaries = np.asarray(boundaries, dtype=float)
    vmin, vmax = float(boundaries[0]), float(boundaries[-1])
    # Narrow horizontal bars: keep labels sparse; always include 0 for diverging scales.
    if vmin < 0 < vmax:
        if max_labels <= 3:
            return np.asarray([vmin, 0.0, vmax])
        return np.asarray([vmin, vmin / 2.0, 0.0, vmax / 2.0, vmax])
    n = min(max_labels, len(boundaries))
    if n <= 2:
        return np.asarray([vmin, vmax])
    return np.linspace(vmin, vmax, n)


def _format_cbar_tick(value: float) -> str:
    if abs(value) < 1e-8:
        return "0"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.0f}" if abs(value - round(value)) < 0.05 else f"{value:.1f}"
    # Prefer one decimal for compact horizontal colorbars
    rounded = round(value, 1)
    if abs(rounded - round(rounded)) < 1e-8:
        return f"{int(round(rounded))}"
    return f"{rounded:.1f}"


def _draw_metric_block(
    fig: plt.Figure,
    subplot_spec,
    *,
    entry: cc.DomainMetricCache,
    metric: cc.MetricSpec,
    selections: dict[str, dict[str, SelectedModel]],
    n_levels: int,
    ccrs,
    cfeature,
    projection,
) -> float:
    """
    Draw one metric block into subplot_spec.

    RCM is a same-size panel, vertically centred between perfect/imperfect.
    Rank headers on the perfect (first) row; model names under every DL panel.
    """
    truth = np.asarray(entry.truth_signal.values, dtype=float)
    arrays_for_scale: list[np.ndarray] = [truth]
    panel_fields: dict[tuple[str, str], np.ndarray | None] = {}

    for condition in CONDITIONS:
        pred, _ = _pred_for_condition(entry, condition)
        for rank in RANK_LABELS:
            sel = selections[condition][rank]
            values = _model_field(pred, sel.model)
            panel_fields[(condition, rank)] = values
            if values is not None:
                arrays_for_scale.append(values)

    is_temp = metric.key in TEMP_METRIC_KEYS
    cmap, norm, _vmin, _vmax, limit = metric_color_scale(
        entry.domain, metric.key, arrays_for_scale, n_levels=n_levels,
    )
    lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)
    ylabel = METRIC_YLABELS.get(metric.key, metric.cbar_label)

    # Columns: RCM | gutter | Best | P75 | P50 | P25
    # Perfect/Imperfect labels sit in the gutter (figure coords).
    n_grid = 6
    width_ratios = (1.0, 0.18, 1.0, 1.0, 1.0, 1.0)
    col_headers = ("RCM",) + RANK_LABELS

    block = gridspec.GridSpecFromSubplotSpec(
        2, n_grid,
        subplot_spec=subplot_spec,
        height_ratios=[1.0, 1.0],
        width_ratios=width_ratios,
        hspace=0.28,
        wspace=0.05,
    )

    def _add_map_ax(spec):
        if projection is not None:
            return fig.add_subplot(spec, projection=projection)
        return fig.add_subplot(spec)

    def _model_label(ax, sel: SelectedModel) -> None:
        ax.text(
            0.5, -0.07, _short_model_label(sel.model),
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FONT_MODEL, fontweight="bold",
            color=_class_color(sel.model_class),
            clip_on=False,
        )

    # Placeholder RCM axes in col 0 (recentred after DL panels settle)
    ax_rcm = _add_map_ax(block[0, 0])
    _draw_map(
        ax_rcm, entry.truth_signal, truth,
        cmap=cmap, norm=norm, lon=lon, lat=lat,
        ccrs=ccrs, cfeature=cfeature, mask_nonpositive=is_temp,
    )
    ax_rcm.set_title(col_headers[0], fontsize=FONT_STRUCT, fontweight="bold", pad=4)
    fig.add_subplot(block[1, 0]).set_axis_off()
    fig.add_subplot(block[0, 1]).set_axis_off()
    fig.add_subplot(block[1, 1]).set_axis_off()

    # Perfect DL maps — rank headers on top, model names below
    ax_perf_first = None
    for col_offset, rank in enumerate(RANK_LABELS):
        ax = _add_map_ax(block[0, 2 + col_offset])
        sel = selections["perfect"][rank]
        _draw_map(
            ax, entry.truth_signal, panel_fields[("perfect", rank)],
            cmap=cmap, norm=norm, lon=lon, lat=lat,
            ccrs=ccrs, cfeature=cfeature, mask_nonpositive=is_temp,
        )
        ax.set_title(col_headers[col_offset + 1], fontsize=FONT_STRUCT, fontweight="bold", pad=5)
        _model_label(ax, sel)
        if ax_perf_first is None:
            ax_perf_first = ax

    # Imperfect DL maps — model names below only
    ax_imp_first = None
    ax_imp_last = None
    for col_offset, rank in enumerate(RANK_LABELS):
        ax = _add_map_ax(block[1, 2 + col_offset])
        sel = selections["imperfect"][rank]
        _draw_map(
            ax, entry.truth_signal, panel_fields[("imperfect", rank)],
            cmap=cmap, norm=norm, lon=lon, lat=lat,
            ccrs=ccrs, cfeature=cfeature, mask_nonpositive=is_temp,
        )
        _model_label(ax, sel)
        if ax_imp_first is None:
            ax_imp_first = ax
        ax_imp_last = ax

    # Let cartopy settle natural geographic aspect, then pack labels to the maps
    fig.canvas.draw()
    if ax_perf_first is not None and ax_imp_first is not None:
        top = ax_perf_first.get_position()
        bot = ax_imp_first.get_position()
        rcm = ax_rcm.get_position()
        # Keep RCM geographic size; only recenter vertically between the two rows
        mid_y = 0.5 * (top.y0 + bot.y1)
        ax_rcm.set_position([
            rcm.x0,
            mid_y - 0.5 * rcm.height,
            rcm.width,
            rcm.height,
        ])

    # Colorbar + labels: attach to the actual map positions (aspect preserved)
    fig.canvas.draw()
    top_pos = ax_perf_first.get_position() if ax_perf_first is not None else ax_rcm.get_position()
    bot_pos = ax_imp_last.get_position() if ax_imp_last is not None else ax_rcm.get_position()
    rcm_pos = ax_rcm.get_position()
    best_pos = ax_perf_first.get_position() if ax_perf_first is not None else rcm_pos
    imp_pos = ax_imp_first.get_position() if ax_imp_first is not None else bot_pos

    # Colorbar just under RCM, same width as the map
    cbar_h = 0.016
    gap_below_rcm = max(rcm_pos.y0 - (imp_pos.y0 + imp_pos.height), 0.02)
    cax = fig.add_axes([
        rcm_pos.x0,
        max(0.01, rcm_pos.y0 - min(gap_below_rcm * 0.65, 0.04) - cbar_h),
        rcm_pos.width,
        cbar_h,
    ])
    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        spacing="proportional",
    )
    tick_vals = _colorbar_tick_values(norm.boundaries, max_labels=5)
    cbar.set_ticks(tick_vals)
    cbar.set_ticklabels([_format_cbar_tick(v) for v in tick_vals])
    cbar.ax.tick_params(labelsize=FONT_CBAR, pad=2, length=3)

    # Sit in the gutter between RCM and Best (no reserved spacer column)
    label_x = 0.5 * (rcm_pos.x1 + best_pos.x0)
    fig.text(
        label_x, top_pos.y0 + 0.5 * top_pos.height, "Perfect",
        rotation=90, va="center", ha="center",
        fontsize=FONT_STRUCT, fontweight="bold",
    )
    fig.text(
        label_x, imp_pos.y0 + 0.5 * imp_pos.height, "Imperfect",
        rotation=90, va="center", ha="center",
        fontsize=FONT_STRUCT, fontweight="bold",
    )
    fig.text(
        max(0.012, rcm_pos.x0 - 0.038),
        0.5 * (top_pos.y1 + bot_pos.y0),
        ylabel,
        rotation=90,
        va="center",
        ha="center",
        fontsize=FONT_YLABEL,
    )
    return limit


def generate_domain_figure(
    *,
    domain: str,
    metrics: tuple[cc.MetricSpec, ...],
    entries: dict[str, cc.DomainMetricCache],
    selections_by_metric: dict[str, dict[str, dict[str, SelectedModel]]],
    period: str,
    output_dir: Path,
    n_levels: int,
    variable: str,
    grid: str = cc.GRID_ALL,
) -> None:
    """One multi-metric figure per domain×variable (stacked metric blocks)."""
    if not metrics:
        return
    slots, height_ratios = _metric_block_layout(metrics)
    n_slots = len(slots)

    # Size panel slots to the domain's geographic aspect so equal-aspect
    # cartopy maps fill their cells (no map reshaping; no empty letterboxing).
    first_metric = next(m for m in metrics if m.key in entries)
    geo_aspect = domain_map_aspect(entries[first_metric.key])
    panel_h = 1.90
    panel_w = panel_h * geo_aspect
    # Map columns + small gutter between RCM and DL maps
    width_units = 5.18
    fig_w = 1.15 + panel_w * width_units
    n_blocks = sum(1 for s in slots if s is not None)
    n_spacers = sum(1 for s in slots if s is None)
    # Two map rows per metric + room for colorbar / model-name labels / legend
    block_h = panel_h * 2.0 + 0.75
    fig_h = 0.40 + n_blocks * block_h + n_spacers * 0.28

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(
        n_slots, 1,
        figure=fig,
        height_ratios=height_ratios,
        hspace=0.22,
        left=0.10,
        right=0.99,
        top=0.97,
        bottom=0.075,
    )

    ccrs, cfeature, has_cartopy = cc._try_import_cartopy()
    if not has_cartopy:
        warnings.warn("cartopy not available; maps render without coastlines.", stacklevel=2)
    projection = cc._map_projection(domain, ccrs) if ccrs is not None else None

    limits_note: list[str] = []
    for slot_idx, metric_idx in enumerate(slots):
        if metric_idx is None:
            ax_sp = fig.add_subplot(outer[slot_idx])
            ax_sp.set_axis_off()
            continue
        metric = metrics[metric_idx]
        entry = entries[metric.key]
        limit = _draw_metric_block(
            fig,
            outer[slot_idx],
            entry=entry,
            metric=metric,
            selections=selections_by_metric[metric.key],
            n_levels=n_levels,
            ccrs=ccrs,
            cfeature=cfeature,
            projection=projection,
        )
        if metric.key in TEMP_METRIC_KEYS:
            limits_note.append(f"{metric.key}[0,{limit:g}]")
        else:
            limits_note.append(f"{metric.key}±{limit:g}")

    # Model-name colours encode generative vs deterministic (same palette as corr).
    fig.legend(
        handles=[
            Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
            Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        ],
        loc="lower center",
        ncol=2,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"cc_signal_spatial_{domain}_{variable}"
    if period != "end_century":
        stem = output_dir / f"cc_signal_spatial_{domain}_{variable}_{period}"
    stem = cc.pdf_stem(stem, grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf  ({', '.join(limits_note)}; {n_levels} levels)", flush=True)



# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def resolve_domains(cli_domains: list[str] | None) -> tuple[str, ...]:
    if cli_domains is not None:
        selected = tuple(cli_domains)
    elif DOMAINS_FILTER is not None:
        selected = DOMAINS_FILTER
    else:
        return DOMAINS
    unknown = set(selected) - set(DOMAINS)
    if unknown:
        raise ValueError(f"Unknown domain(s): {sorted(unknown)}; choose from {DOMAINS}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=SHARED_CACHE,
        help="Shared ESD cache (area-mean CSVs + spatial/*.nc)",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=HERE,
        help="Local directory for selected_models.csv",
    )
    parser.add_argument(
        "--period",
        choices=("mid_century", "end_century"),
        default="end_century",
        help="Future period for ranking and maps (default: end_century)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--n-levels",
        type=int,
        default=DEFAULT_N_LEVELS,
        metavar="N",
        help=f"Number of discrete colourbar levels (default: {DEFAULT_N_LEVELS})",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = resolve_domains(args.domains)
    metrics = resolve_metric_specs()
    metric_keys = tuple(m.key for m in metrics)
    if args.n_levels < 2:
        raise ValueError("--n-levels must be >= 2")

    print(
        f"cc_signal_spatial: domains={domains} metrics={metric_keys} period={args.period} "
        f"n_levels={args.n_levels} grid={args.grid}",
        flush=True,
    )

    rows, references = read_area_mean_cache(args.cache_dir, grid=args.grid)
    rows = cc.filter_by_configured_models(rows)
    selected = cc.resolve_models(None)
    if selected is not None:
        print(f"Model filter (config.yaml): {len(selected)} model(s)", flush=True)

    selection_records: list[dict] = []
    selections_by_key: dict[tuple[str, str], dict[str, dict[str, SelectedModel]]] = {}

    for metric in metrics:
        for domain in domains:
            per_condition: dict[str, dict[str, SelectedModel]] = {}
            for condition in CONDITIONS:
                picked = select_signal_models(
                    rows,
                    references,
                    domain=domain,
                    metric=metric.key,
                    period=args.period,
                    condition=condition,
                )
                per_condition[condition] = picked
                for rank in RANK_LABELS:
                    sel = picked[rank]
                    selection_records.append({
                        "domain": domain,
                        "metric": metric.key,
                        "period": args.period,
                        "condition": condition,
                        "rank": sel.rank,
                        "model": sel.model,
                        "signal": f"{sel.signal:.6g}",
                        "reference": f"{sel.reference:.6g}",
                        "target": f"{sel.target:.6g}",
                    })
            selections_by_key[(domain, metric.key)] = per_condition

    selection_name = "selected_models_land.csv" if args.grid == cc.GRID_LAND else "selected_models.csv"
    write_selection_csv(args.local_dir / selection_name, selection_records)

    for domain in domains:
        entries: dict[str, cc.DomainMetricCache] = {}
        selections_by_metric: dict[str, dict[str, dict[str, SelectedModel]]] = {}
        for metric in metrics:
            entry = load_spatial_entry(
                domain=domain,
                metric_key=metric.key,
                period=args.period,
                shared_cache_dir=args.cache_dir,
            )
            entry.domain = domain
            entry.metric_key = metric.key
            entries[metric.key] = entry
            selections_by_metric[metric.key] = selections_by_key[(domain, metric.key)]

        for variable, var_metrics in split_metrics_by_variable(metrics):
            if args.grid == cc.GRID_LAND and variable == "pr":
                continue
            generate_domain_figure(
                domain=domain,
                metrics=var_metrics,
                entries=entries,
                selections_by_metric=selections_by_metric,
                period=args.period,
                output_dir=args.output_dir,
                n_levels=args.n_levels,
                variable=variable,
                grid=args.grid,
            )


if __name__ == "__main__":
    main()
