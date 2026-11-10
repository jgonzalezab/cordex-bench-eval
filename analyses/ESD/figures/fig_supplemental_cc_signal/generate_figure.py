#!/usr/bin/env python3
"""
Supplemental all-model climate-change signal maps.

One PDF per (domain × metric × period × mode). A single N-column grid starts
with an emphasized RCM reference panel (2-column span), then every DL model
(generative first, then deterministic). No figure-level title.

Plot-only: reads shared ESD spatial NetCDFs under analyses/ESD/cache/spatial/.
See README.md.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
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
METRIC_KEYS = ("mean_tasmax", "txx", "mean_pr", "rx1day")
PERIODS = ("mid_century", "end_century")
MODES = ("perfect", "imperfect")
TEMP_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})

COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"
RCM_EDGE = "#111111"

DEFAULT_N_COLS: int | None = None  # None: pick per domain to fill a portrait page
PAGE_ASPECT = 0.76  # usable width / height of a supplement page (6 in x ~7.9 in)
DEFAULT_N_LEVELS = 18
RCM_COLSPAN = 1  # RCM spans this many columns in row 0

COLORBAR_LIMIT_DEFAULT: float | None = None
COLORBAR_LIMITS: dict[tuple[str, str], float | None] = {
    ("ALPS", "txx"): 10.0,
    ("NZ", "txx"): 10.0,
}

FONT_PANEL = 8.5
FONT_RCM = 11.0
FONT_CBAR = 9.0
FONT_LEGEND = 10.0


def _class_color(model_class: str) -> str:
    return COLOR_GEN if model_class == "generative" else COLOR_DET


TITLE_WRAP = 21  # longer names are split onto two lines at a space


def _short_model_label(name: str) -> str:
    """Panel title; names longer than TITLE_WRAP break once at a space."""
    label = name.replace("_", " ")
    if len(label) > TITLE_WRAP and " " in label:
        head, _, tail = label.rpartition(" ")
        label = f"{head}\n{tail}"
    return label


def _fitted_fontsize(width_in: float, *, max_size: float = FONT_PANEL) -> float:
    """Largest bold font size (up to ``max_size``) that fits TITLE_WRAP characters in ``width_in``."""
    # Bold DejaVu Sans averages about 0.66 em per character.
    return min(max_size, 0.95 * width_in * 72.0 / (0.66 * TITLE_WRAP))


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
) -> tuple[mcolors.Colormap, mcolors.BoundaryNorm, float]:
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
    return cmap, norm, limit


def _colorbar_tick_values(boundaries: np.ndarray, *, max_labels: int = 5) -> np.ndarray:
    boundaries = np.asarray(boundaries, dtype=float)
    vmin, vmax = float(boundaries[0]), float(boundaries[-1])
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
    rounded = round(value, 1)
    if abs(rounded - round(rounded)) < 1e-8:
        return f"{int(round(rounded))}"
    return f"{rounded:.1f}"


def _draw_map(
    ax,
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


def _emphasize_rcm(ax) -> None:
    """Thicker frame so the RCM panel reads as the reference."""
    ax.set_title("RCM", fontsize=FONT_RCM, fontweight="bold", pad=4, color=RCM_EDGE)
    # Cartopy GeoAxes use outline_patch / geo spine; plain Axes use spines.
    outline = getattr(ax, "outline_patch", None)
    if outline is not None:
        outline.set_visible(True)
        outline.set_edgecolor(RCM_EDGE)
        outline.set_linewidth(2.4)
    geo = ax.spines.get("geo") if hasattr(ax, "spines") else None
    if geo is not None:
        geo.set_visible(True)
        geo.set_edgecolor(RCM_EDGE)
        geo.set_linewidth(2.4)
    for spine in getattr(ax, "spines", {}).values():
        spine.set_visible(True)
        spine.set_linewidth(2.2)
        spine.set_edgecolor(RCM_EDGE)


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
    entry = cc.read_domain_cache(path)
    entry.domain = domain
    entry.metric_key = metric_key
    return entry


def _pred_for_mode(entry: cc.DomainMetricCache, mode: str):
    if mode == "perfect":
        return entry.pred_perfect, entry.models_perfect
    if mode == "imperfect":
        return entry.pred_imperfect, entry.models_imperfect
    raise ValueError(f"Unknown mode {mode!r}")


def filter_model_names(
    names: list[str],
    *,
    cli_models: list[str] | None,
) -> list[str]:
    skip = cc.excluded_models()
    selected = cc.resolve_models(cli_models)
    selected_set = set(selected) if selected is not None else None
    out: list[str] = []
    for name in names:
        if name in skip:
            continue
        if selected_set is not None and name not in selected_set:
            continue
        out.append(name)
    return out


def sort_models(names: list[str]) -> list[tuple[str, str]]:
    """Return (name, class) sorted generative-then-deterministic, alpha within."""
    tagged = [(name, cc.model_class(name)) for name in names]
    tagged.sort(key=lambda item: (0 if item[1] == "generative" else 1, item[0].lower()))
    return tagged


def domain_map_aspect(entry: cc.DomainMetricCache) -> float:
    lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    dlon = float(np.nanmax(lon) - np.nanmin(lon))
    dlat = float(np.nanmax(lat) - np.nanmin(lat))
    if not np.isfinite(dlon) or not np.isfinite(dlat) or dlat <= 0:
        return 1.0
    return float(np.clip(dlon / dlat, 0.6, 2.5))


def auto_n_cols(n_models: int, geo_aspect: float, rcm_colspan: int) -> int:
    """Column count whose grid shape is closest to a portrait page."""
    def page_misfit(n_cols: int) -> float:
        rows = _n_map_rows(n_models, n_cols, min(rcm_colspan, n_cols))
        # 1.18: panel title height relative to the map height
        return abs(n_cols * geo_aspect / (rows * 1.18) - PAGE_ASPECT)
    return min(range(4, 9), key=page_misfit)


def _n_map_rows(n_models: int, n_cols: int, rcm_colspan: int) -> int:
    """Rows needed when RCM spans ``rcm_colspan`` cells in row 0."""
    span = min(max(1, rcm_colspan), n_cols)
    first_row_slots = n_cols - span
    if n_models <= first_row_slots:
        return 1
    return 1 + int(math.ceil((n_models - first_row_slots) / n_cols))


def generate_figure(
    *,
    entry: cc.DomainMetricCache,
    metric: cc.MetricSpec,
    period: str,
    mode: str,
    model_filter: list[str] | None,
    output_dir: Path,
    n_cols: int | None,
    n_levels: int,
) -> None:
    ccrs, cfeature, has_cartopy = cc._try_import_cartopy()
    if not has_cartopy:
        warnings.warn("cartopy not available; maps render without coastlines.", stacklevel=2)
    projection = cc._map_projection(entry.domain, ccrs) if ccrs is not None else None

    pred, model_names = _pred_for_mode(entry, mode)
    model_names = filter_model_names(model_names, cli_models=model_filter)
    ordered = sort_models(model_names)

    truth = np.asarray(entry.truth_signal.values, dtype=float)
    model_panels: list[tuple[str, np.ndarray | None, str]] = []
    pred_names = set(np.asarray(pred["model"].values).astype(str)) if pred is not None else set()
    for name, mclass in ordered:
        if name not in pred_names:
            model_panels.append((name, None, mclass))
            continue
        values = np.asarray(pred.sel(model=name).values, dtype=float)
        model_panels.append((name, values, mclass))

    # Colour scale from the RCM reference field only (shared across all panels).
    arrays_for_scale = [truth]
    cmap, norm, limit = metric_color_scale(
        entry.domain, metric.key, arrays_for_scale, n_levels=n_levels,
    )
    lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    is_temp = metric.key in TEMP_METRIC_KEYS

    n_models = len(model_panels)
    if n_cols is None:
        n_cols = auto_n_cols(n_models, domain_map_aspect(entry), RCM_COLSPAN)
    rcm_span = min(RCM_COLSPAN, n_cols)
    n_rows = _n_map_rows(n_models, n_cols, rcm_span)

    geo_aspect = domain_map_aspect(entry)
    panel_h = 1.25
    panel_w = panel_h * geo_aspect
    fig_w = 0.45 + panel_w * n_cols
    fig_h = 0.30 + panel_h * n_rows + 0.28

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[float(n_rows), 0.10],
        hspace=0.04,
        left=0.03,
        right=0.99,
        top=0.98,
        bottom=0.03,
    )
    gs_maps = gridspec.GridSpecFromSubplotSpec(
        n_rows,
        n_cols,
        subplot_spec=outer[0],
        wspace=0.02,
        hspace=0.24,
    )

    def _add_map_ax(spec):
        if projection is not None:
            return fig.add_subplot(spec, projection=projection)
        return fig.add_subplot(spec)

    # --- Emphasized RCM (row 0, spanning rcm_span columns) -------------------
    ax_rcm = _add_map_ax(gs_maps[0, 0:rcm_span])
    _draw_map(
        ax_rcm,
        truth,
        cmap=cmap,
        norm=norm,
        lon=lon,
        lat=lat,
        ccrs=ccrs,
        cfeature=cfeature,
        mask_nonpositive=is_temp,
    )
    _emphasize_rcm(ax_rcm)

    # --- Models: finish row 0, then fill subsequent rows --------------------
    first_row_slots = list(range(rcm_span, n_cols))
    slots: list[tuple[int, int]] = [(0, c) for c in first_row_slots]
    for row in range(1, n_rows):
        for col in range(n_cols):
            slots.append((row, col))

    for idx, (name, values, mclass) in enumerate(model_panels):
        row, col = slots[idx]
        ax = _add_map_ax(gs_maps[row, col])
        _draw_map(
            ax,
            values,
            cmap=cmap,
            norm=norm,
            lon=lon,
            lat=lat,
            ccrs=ccrs,
            cfeature=cfeature,
            mask_nonpositive=is_temp,
        )
        label = _short_model_label(name)
        ax.set_title(
            label,
            fontsize=_fitted_fontsize(panel_w),
            fontweight="bold",
            pad=2,
            color=_class_color(mclass),
        )

    empty_slots = slots[n_models:]
    legend_handles = [
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
    ]
    if empty_slots:
        # Place legend in the unused cells at the end of the last map row.
        last_row = max(r for r, _ in empty_slots)
        cols = sorted(c for r, c in empty_slots if r == last_row)
        ax_leg = fig.add_subplot(gs_maps[last_row, cols[0] : cols[-1] + 1])
        ax_leg.set_axis_off()
        ax_leg.legend(
            handles=legend_handles,
            loc="center",
            ncol=1 if len(cols) == 1 else 2,
            fontsize=FONT_LEGEND,
            frameon=False,
            handlelength=1.2,
            labelspacing=0.6,
            borderaxespad=0.0,
        )

    cax = fig.add_subplot(outer[1])
    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        spacing="proportional",
    )
    tick_vals = _colorbar_tick_values(norm.boundaries, max_labels=5)
    cbar.set_ticks(tick_vals)
    cbar.set_ticklabels([_format_cbar_tick(v) for v in tick_vals])
    cbar.set_label(metric.cbar_label, fontsize=FONT_CBAR, labelpad=2)
    cbar.ax.tick_params(labelsize=FONT_CBAR, pad=1, length=2)

    if not empty_slots:
        # Fallback if the grid is full: keep legend under the colourbar.
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=2,
            fontsize=FONT_LEGEND,
            frameon=False,
            bbox_to_anchor=(0.5, 0.0),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / (
        f"supplemental_cc_signal_{metric.key}_{period}_{mode}_{entry.domain}"
    )
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    if metric.key in TEMP_METRIC_KEYS:
        note = f"[0,{limit:g}]"
    else:
        note = f"±{limit:g}"
    print(f"Wrote {stem}.pdf  ({note})", flush=True)


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=SHARED_CACHE,
        help="Shared ESD cache (spatial/*.nc)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_KEYS,
        default=None,
        metavar="METRIC",
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        choices=PERIODS,
        default=None,
        metavar="PERIOD",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=None,
        metavar="MODE",
        help="Predictor conditions (perfect / imperfect)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="Optional model allow-list (overrides config.yaml models:)",
    )
    parser.add_argument(
        "--n-cols",
        type=int,
        default=DEFAULT_N_COLS,
        metavar="N",
        help="Model-grid columns (default: chosen per domain to fill a portrait page)",
    )
    parser.add_argument(
        "--n-levels",
        type=int,
        default=DEFAULT_N_LEVELS,
        metavar="N",
        help=f"Discrete colourbar levels (default: {DEFAULT_N_LEVELS})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)
    metric_keys = tuple(args.metrics) if args.metrics is not None else METRIC_KEYS
    periods = tuple(args.periods) if args.periods is not None else PERIODS
    modes = tuple(args.modes) if args.modes is not None else MODES
    metrics = tuple(cc._metric_by_key(k) for k in metric_keys)

    if args.n_cols is not None and args.n_cols < 1:
        raise ValueError("--n-cols must be >= 1")
    if args.n_levels < 2:
        raise ValueError("--n-levels must be >= 2")

    selected = cc.resolve_models(args.models)
    if selected is not None:
        print(f"Model filter: {len(selected)} model(s)", flush=True)
    excluded = sorted(cc.excluded_models())
    if excluded:
        print(f"Excluding: {', '.join(excluded)}", flush=True)

    n_pdfs = len(domains) * len(metrics) * len(periods) * len(modes)
    print(
        f"fig_supplemental_cc_signal: domains={domains} metrics={metric_keys} "
        f"periods={periods} modes={modes} n_cols={args.n_cols} n_levels={args.n_levels} "
        f"({n_pdfs} PDFs)",
        flush=True,
    )

    for metric in metrics:
        for period in periods:
            for domain in domains:
                entry = load_spatial_entry(
                    domain=domain,
                    metric_key=metric.key,
                    period=period,
                    shared_cache_dir=args.cache_dir,
                )
                for mode in modes:
                    generate_figure(
                        entry=entry,
                        metric=metric,
                        period=period,
                        mode=mode,
                        model_filter=args.models,
                        output_dir=args.output_dir,
                        n_cols=args.n_cols,
                        n_levels=args.n_levels,
                    )


if __name__ == "__main__":
    main()
