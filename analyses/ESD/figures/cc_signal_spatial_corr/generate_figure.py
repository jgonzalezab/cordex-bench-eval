#!/usr/bin/env python3
"""
Figure 2.2 — Spatial correlation vs MAE of CC-signal maps.

Two PDFs per domain (temperature and precipitation). Metrics within each
variable are stacked vertically (fig02-style):
  each metric block = Perfect | Imperfect
    each side = scatter (spatial corr vs spatial MAE) + RCM / Best1 / Best2 maps

Y = mean(|RCM − DL|) over finite pixels (best at 0, bottom).
X = Pearson spatial correlation (axis reversed: best/high corr on the left).
Best1/Best2 = two models closest to (corr=1, mae=0).

Spatial fields from the shared ESD cache (analyses/ESD/cache/spatial/).
Scatter metrics cached locally as spatial_metrics.csv.

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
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

DOMAINS = ("ALPS", "NZ", "SA")
CONDITIONS = ("perfect", "imperfect")

ALL_METRIC_KEYS = ("mean_tasmax", "txx", "mean_pr", "rx1day")
MEAN_METRIC_KEYS = ("mean_tasmax", "mean_pr")
TEMP_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})
PRECIP_METRIC_KEYS = frozenset({"mean_pr", "rx1day"})
# (file suffix, metric keys belonging to that variable)
VARIABLE_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    ("tas", TEMP_METRIC_KEYS),
    ("pr", PRECIP_METRIC_KEYS),
)

# Smoke-test scope — CLI overrides these. None = all.
DOMAINS_FILTER: tuple[str, ...] | None = None

COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"

COLORBAR_LIMIT_DEFAULT: float | None = None
COLORBAR_LIMITS: dict[tuple[str, str], float | None] = {
    ("ALPS", "txx"): 10.0,
    ("NZ", "txx"): 10.0,
}
DEFAULT_N_LEVELS = 18

FONT_STRUCT = 11
FONT_MODEL = 7.5
FONT_YLABEL = FONT_STRUCT
FONT_CBAR = 6.5
FONT_SCATTER = 8.0

METRIC_YLABELS: dict[str, str] = {
    "mean_tasmax": r"$\Delta$ Mean Tasmax [K]",
    "txx": r"$\Delta$ TXx [K]",
    "mean_pr": r"$\Delta$ Mean Pr. [%]",
    "rx1day": r"$\Delta$ Rx1day [%]",
}

MAE_UNITS: dict[str, str] = {
    "mean_tasmax": "K",
    "txx": "K",
    "mean_pr": "%",
    "rx1day": "%",
}


@dataclass(frozen=True)
class SelectedModel:
    rank: str
    model: str
    spatial_corr: float
    spatial_mae: float
    distance: float
    model_class: str


def _class_color(model_class: str) -> str:
    return COLOR_GEN if model_class == "generative" else COLOR_DET


# ---------------------------------------------------------------------------
# Metadata from fig02 / catalog
# ---------------------------------------------------------------------------
OUTLIER_IQR_FACTOR = 3.0
# Minimum |signal − reference| to treat a Tukey outlier as plottable exclusion.
OUTLIER_MIN_DELTA: dict[str, float] = {
    "mean_tasmax": 12.0,
    "txx": 12.0,
    "mean_pr": 40.0,
    "rx1day": 40.0,
}


def read_area_mean_cache(
    cache_dir: Path, grid: str = cc.GRID_ALL,
) -> tuple[list[dict], dict[tuple[str, str, str], float]]:
    """Return signal rows and references keyed by (domain, metric, period)."""
    try:
        return cc.read_area_mean_cache(cache_dir, grid=grid)
    except FileNotFoundError:
        return [], {}


def read_area_mean_model_meta(
    cache_dir: Path, grid: str = cc.GRID_ALL,
) -> dict[str, dict]:
    """model -> {model_class, uses_orography} from fig02 cache (any row)."""
    rows, _ = read_area_mean_cache(cache_dir, grid=grid)
    meta: dict[str, dict] = {}
    for row in rows:
        name = row["model"]
        if name in meta:
            continue
        meta[name] = {
            "model_class": row["model_class"],
            "uses_orography": bool(row["uses_orography"]),
        }
    return meta


def _robust_limits(values: list[float], *, iqr_factor: float = OUTLIER_IQR_FACTOR) -> tuple[float, float] | None:
    """Return (lo, hi) inlier bounds via IQR; MAD fallback when IQR is zero."""
    clean = [v for v in values if np.isfinite(v)]
    if len(clean) < 4:
        return None
    arr = np.asarray(clean, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    if iqr > 0:
        return (
            float(q1 - iqr_factor * iqr),
            float(q3 + iqr_factor * iqr),
        )
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    if mad == 0:
        return None
    spread = 3.0 * 1.4826 * mad
    return median - spread, median + spread


def area_mean_outlier_keys(
    area_mean_rows: list[dict],
    references: dict[tuple[str, str, str], float],
    *,
    domain: str,
    metric_key: str,
    period: str,
) -> tuple[set[tuple[str, str]], set[str]]:
    """
    fig02-style outliers for one domain×metric×period.

    Returns ((model, condition) keys, omitted model names). Detection pools
    Perfect/Imperfect area-mean CC signals, matching fig02's Tukey + large
    |signal − RCM| rule.
    """
    grouped: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    for row in area_mean_rows:
        if (
            row["domain"] == domain
            and row["metric"] == metric_key
            and row["period"] == period
            and row["condition"] in grouped
            and np.isfinite(row["signal"])
        ):
            grouped[row["condition"]].append(row)

    all_signals = [e["signal"] for entries in grouped.values() for e in entries]
    bounds = _robust_limits(all_signals)
    ref = references.get((domain, metric_key, period), float("nan"))

    deviations = []
    for entries in grouped.values():
        for entry in entries:
            signal = entry["signal"]
            deviations.append(abs(signal - ref) if np.isfinite(ref) else abs(signal))
    median_abs_dev = float(np.median(deviations)) if deviations else 0.0
    min_delta = OUTLIER_MIN_DELTA.get(metric_key, 12.0)

    outlier_keys: set[tuple[str, str]] = set()
    for condition, entries in grouped.items():
        for entry in entries:
            signal = entry["signal"]
            dev = abs(signal - ref) if np.isfinite(ref) else abs(signal)
            tukey = bounds is not None and (signal < bounds[0] or signal > bounds[1])
            large_vs_ref = dev >= max(3.0 * median_abs_dev, min_delta)
            if tukey and large_vs_ref:
                outlier_keys.add((entry["model"], condition))

    omitted_models = {model for model, _ in outlier_keys}
    return outlier_keys, omitted_models


def load_catalog_model_meta(catalog_path: Path) -> dict[str, dict]:
    raw = json.loads(catalog_path.read_text())
    meta: dict[str, dict] = {}
    for entry in raw.get("entries", []):
        name = entry["name"]
        if name in cc.excluded_models():
            continue
        extra = entry.get("extra", {})
        probabilistic = extra.get("probabilistic", "false") == "true"
        meta[name] = {
            "model_class": cc.model_class(name, probabilistic=probabilistic),
            "uses_orography": extra.get("uses_orography", "false") == "true",
        }
    return meta


def resolve_model_meta(
    model: str,
    area_mean_meta: dict[str, dict],
    catalog_meta: dict[str, dict],
) -> dict:
    if model in area_mean_meta:
        return area_mean_meta[model]
    if model in catalog_meta:
        return catalog_meta[model]
    return {"model_class": "deterministic", "uses_orography": False}


# ---------------------------------------------------------------------------
# Spatial metrics
# ---------------------------------------------------------------------------
def spatial_corr_and_mae(
    truth: np.ndarray,
    pred: np.ndarray,
    land_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Pearson corr and mean(|truth − pred|) over finite co-located pixels."""
    t = np.asarray(truth, dtype=float)
    p = np.asarray(pred, dtype=float)
    mask = np.isfinite(t) & np.isfinite(p)
    if land_mask is not None:
        mask = mask & np.broadcast_to(np.asarray(land_mask, dtype=bool), t.shape)
    t = t[mask]
    p = p[mask]
    if t.size < 2:
        return float("nan"), float("nan")
    mae = float(np.mean(np.abs(t - p)))
    if np.std(t) < 1e-12 or np.std(p) < 1e-12:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(t, p)[0, 1])
    return corr, mae


def metrics_cache_path(cache_dir: Path, grid: str = cc.GRID_ALL) -> Path:
    if grid == cc.GRID_LAND:
        return cache_dir / "spatial_metrics_land.csv"
    return cache_dir / "spatial_metrics.csv"


def write_metrics_cache(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model", "model_class", "uses_orography",
        "domain", "metric", "period", "condition",
        "spatial_corr", "spatial_mae",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["uses_orography"] = bool(out["uses_orography"])
            out["spatial_corr"] = f"{out['spatial_corr']:.8g}"
            out["spatial_mae"] = f"{out['spatial_mae']:.8g}"
            writer.writerow(out)
    print(f"Wrote {path} ({len(rows)} rows)", flush=True)


def read_metrics_cache(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing spatial metrics cache: {path}. "
            f"Run without --plot-only to compute.",
        )
    rows: list[dict] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["uses_orography"] = row["uses_orography"] in {"True", "true", "1"}
            row["spatial_corr"] = float(row["spatial_corr"])
            row["spatial_mae"] = float(row["spatial_mae"])
            rows.append(row)
    return rows


def resolve_metric_specs() -> tuple[cc.MetricSpec, ...]:
    return tuple(cc._metric_by_key(k) for k in ALL_METRIC_KEYS)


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


def collect_spatial_metrics(
    *,
    domains: tuple[str, ...],
    metrics: tuple[cc.MetricSpec, ...],
    period: str,
    entries: dict[tuple[str, str], cc.DomainMetricCache],
    area_mean_meta: dict[str, dict],
    catalog_meta: dict[str, dict],
    grid: str = cc.GRID_ALL,
) -> list[dict]:
    rows: list[dict] = []
    for metric in metrics:
        use_land = cc.metric_uses_land(metric.key, grid)
        for domain in domains:
            if (domain, metric.key) not in entries:
                continue
            entry = entries[(domain, metric.key)]
            truth = np.asarray(entry.truth_signal.values, dtype=float)
            land = (
                cc.land_mask_for_field(entry.truth_signal, domain)
                if use_land else None
            )
            for condition in CONDITIONS:
                pred, model_names = _pred_for_condition(entry, condition)
                for model in model_names:
                    values = _model_field(pred, model)
                    if values is None:
                        continue
                    corr, mae = spatial_corr_and_mae(truth, values, land_mask=land)
                    if not np.isfinite(corr) or not np.isfinite(mae):
                        continue
                    meta = resolve_model_meta(model, area_mean_meta, catalog_meta)
                    rows.append({
                        "model": model,
                        "model_class": meta["model_class"],
                        "uses_orography": meta["uses_orography"],
                        "domain": domain,
                        "metric": metric.key,
                        "period": period,
                        "condition": condition,
                        "spatial_corr": corr,
                        "spatial_mae": mae,
                    })
    return rows


# ---------------------------------------------------------------------------
# Best model selection
# ---------------------------------------------------------------------------
def select_best_models(rows: list[dict], *, n: int = 2) -> list[SelectedModel]:
    """Pick n models closest to ideal (corr=1, mae=0)."""
    valid = [
        r for r in rows
        if np.isfinite(r["spatial_corr"]) and np.isfinite(r["spatial_mae"])
    ]
    if not valid:
        return []
    mae_scale = max(float(r["spatial_mae"]) for r in valid)
    if mae_scale <= 0:
        mae_scale = 1.0

    scored: list[SelectedModel] = []
    for r in valid:
        d = float(np.sqrt((1.0 - r["spatial_corr"]) ** 2 + (r["spatial_mae"] / mae_scale) ** 2))
        scored.append(
            SelectedModel(
                rank="",
                model=r["model"],
                spatial_corr=float(r["spatial_corr"]),
                spatial_mae=float(r["spatial_mae"]),
                distance=d,
                model_class=str(r["model_class"]),
            ),
        )
    scored.sort(key=lambda s: (s.distance, -s.spatial_corr, s.spatial_mae, s.model))

    picked: list[SelectedModel] = []
    seen: set[str] = set()
    for item in scored:
        if item.model in seen:
            continue
        seen.add(item.model)
        rank = f"Best {len(picked) + 1}"
        picked.append(
            SelectedModel(
                rank=rank,
                model=item.model,
                spatial_corr=item.spatial_corr,
                spatial_mae=item.spatial_mae,
                distance=item.distance,
                model_class=item.model_class,
            ),
        )
        if len(picked) >= n:
            break
    return picked


def write_selection_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "domain", "metric", "period", "condition", "rank",
        "model", "spatial_corr", "spatial_mae", "distance",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {path}", flush=True)


# ---------------------------------------------------------------------------
# Map colour / drawing (fig021 style)
# ---------------------------------------------------------------------------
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
    lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    dlon = float(np.nanmax(lon) - np.nanmin(lon))
    dlat = float(np.nanmax(lat) - np.nanmin(lat))
    if not np.isfinite(dlon) or not np.isfinite(dlat) or dlat <= 0:
        return 1.0
    return float(np.clip(dlon / dlat, 0.6, 2.5))


def _short_model_label(name: str) -> str:
    """Single-line label; truncate long names instead of wrapping (avoids overlap)."""
    clean = name.replace("_", "-")
    if len(clean) <= 22:
        return clean
    return clean[:20] + "…"


def _metric_block_layout(metrics: tuple[cc.MetricSpec, ...]) -> tuple[list[int | None], list[float]]:
    slots: list[int | None] = []
    heights: list[float] = []
    for idx, _metric in enumerate(metrics):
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


# ---------------------------------------------------------------------------
# Scatter + maps panel
# ---------------------------------------------------------------------------
def _scatter_points(
    ax,
    rows: list[dict],
    best: list[SelectedModel],
    *,
    show_ylabel: bool,
    metric_key: str,
    omitted_models: set[str] | None = None,
    label_size: float = FONT_SCATTER,
    tick_size: float = 7.0,
    note_size: float = 6.5,
) -> None:
    for row in rows:
        color = COLOR_GEN if row["model_class"] == "generative" else COLOR_DET
        orog = bool(row["uses_orography"])
        ax.scatter(
            row["spatial_corr"],
            row["spatial_mae"],
            s=22 if orog else 26,
            c="none" if orog else color,
            edgecolors=color,
            linewidths=0.8 if orog else 0.0,
            zorder=3,
        )

    best_by_model = {b.model: b for b in best}
    for row in rows:
        if row["model"] not in best_by_model:
            continue
        sel = best_by_model[row["model"]]
        # Stagger Best 1 / Best 2 labels so nearby points don't collide.
        offset = (6, 8) if sel.rank.endswith("1") else (6, -12)
        ax.annotate(
            sel.rank,
            (row["spatial_corr"], row["spatial_mae"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=tick_size,
            fontweight="bold",
            color="#222222",
            zorder=4,
        )
        ax.scatter(
            row["spatial_corr"],
            row["spatial_mae"],
            s=70,
            facecolors="none",
            edgecolors="#222222",
            linewidths=1.2,
            zorder=4,
        )

    ax.set_xlabel("Spatial Corr.", fontsize=label_size)
    # Metric index name lives further left in the figure gutter.
    if show_ylabel:
        ax.set_ylabel(
            r"Abs. mean spatial diff. in $\Delta$",
            fontsize=label_size,
            labelpad=10,
        )
        ax.yaxis.set_label_coords(-0.16, 0.5)
    else:
        ax.set_ylabel("")
    ax.tick_params(labelsize=tick_size, pad=2)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.axhline(0.0, color="#888888", linewidth=0.6, zorder=1)

    if rows:
        corrs = [r["spatial_corr"] for r in rows]
        maes = [r["spatial_mae"] for r in rows]
        c0, c1 = min(corrs), max(corrs)
        pad = max(0.02, 0.05 * (c1 - c0 if c1 > c0 else 0.2))
        ax.set_xlim(c1 + pad, c0 - pad)  # reversed: high corr on the left
        ymax = max(maes)
        ax.set_ylim(0.0, ymax * 1.12 if ymax > 0 else 1.0)

    if omitted_models:
        names = sorted(omitted_models)
        if len(names) > 2:
            label = f"Omitted: {', '.join(names[:2])}, +{len(names) - 2}"
        else:
            label = "Omitted: " + ", ".join(names)
        ax.text(
            0.02, 0.98, label,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=note_size, color="#555555",
            clip_on=False,
        )


def _draw_condition_panel(
    fig: plt.Figure,
    subplot_spec,
    *,
    entry: cc.DomainMetricCache,
    metric: cc.MetricSpec,
    condition: str,
    rows: list[dict],
    best: list[SelectedModel],
    cmap,
    norm,
    lon: np.ndarray,
    lat: np.ndarray,
    ccrs,
    cfeature,
    projection,
    show_condition_title: bool,
    show_scatter_ylabel: bool,
    omitted_models: set[str] | None = None,
) -> list:
    """Draw one Perfect/Imperfect panel. Returns the three map axes (RCM, Best1, Best2)."""
    is_temp = metric.key in TEMP_METRIC_KEYS
    truth = np.asarray(entry.truth_signal.values, dtype=float)
    pred, _ = _pred_for_condition(entry, condition)

    # Width ratios are set by the caller via nested gridspec; keep a local
    # scatter:maps split that prefers maps.
    panel = gridspec.GridSpecFromSubplotSpec(
        1, 2,
        subplot_spec=subplot_spec,
        width_ratios=(0.70, 1.30),
        wspace=0.10,
    )
    ax_scatter = fig.add_subplot(panel[0, 0])
    _scatter_points(
        ax_scatter, rows, best,
        show_ylabel=show_scatter_ylabel,
        metric_key=metric.key,
        omitted_models=omitted_models,
    )
    if show_condition_title:
        ax_scatter.set_title(condition.capitalize(), fontsize=FONT_STRUCT, fontweight="bold", pad=4)

    maps = gridspec.GridSpecFromSubplotSpec(
        3, 1,
        subplot_spec=panel[0, 1],
        height_ratios=[1.0, 1.0, 1.0],
        hspace=0.42,
    )

    def _add_map_ax(spec):
        if projection is not None:
            return fig.add_subplot(spec, projection=projection)
        return fig.add_subplot(spec)

    map_specs: list[tuple[str, np.ndarray | None, SelectedModel | None]] = [
        ("RCM", truth, None),
    ]
    for sel in best:
        map_specs.append((sel.rank, _model_field(pred, sel.model), sel))
    while len(map_specs) < 3:
        map_specs.append(("—", None, None))

    map_axes = []
    for i, (title, values, sel) in enumerate(map_specs[:3]):
        ax = _add_map_ax(maps[i, 0])
        map_axes.append(ax)
        _draw_map(
            ax, values,
            cmap=cmap, norm=norm, lon=lon, lat=lat,
            ccrs=ccrs, cfeature=cfeature, mask_nonpositive=is_temp,
        )
        if sel is None:
            ax.set_title(title, fontsize=FONT_STRUCT, fontweight="bold", pad=3)
        else:
            ax.set_title(
                f"{title}: {_short_model_label(sel.model)}",
                fontsize=FONT_MODEL,
                fontweight="bold",
                color=_class_color(sel.model_class),
                pad=3,
            )
    return map_axes


def _draw_metric_block(
    fig: plt.Figure,
    subplot_spec,
    *,
    entry: cc.DomainMetricCache,
    metric: cc.MetricSpec,
    rows_by_condition: dict[str, list[dict]],
    best_by_condition: dict[str, list[SelectedModel]],
    n_levels: int,
    ccrs,
    cfeature,
    projection,
    show_titles: bool,
    omitted_by_condition: dict[str, set[str]] | None = None,
) -> tuple[float, list, object, object]:
    """
    Draw one metric block.

    Returns (colorbar_limit, best2_axes, cmap, norm) so the caller can place
    colorbars under Perfect and Imperfect map columns after layout settles.
    """
    truth = np.asarray(entry.truth_signal.values, dtype=float)
    arrays_for_scale: list[np.ndarray] = [truth]
    for condition in CONDITIONS:
        pred, _ = _pred_for_condition(entry, condition)
        for sel in best_by_condition.get(condition, []):
            values = _model_field(pred, sel.model)
            if values is not None:
                arrays_for_scale.append(values)

    cmap, norm, _vmin, _vmax, limit = metric_color_scale(
        entry.domain, metric.key, arrays_for_scale, n_levels=n_levels,
    )
    lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)
    ylabel = METRIC_YLABELS.get(metric.key, metric.cbar_label)
    omitted_by_condition = omitted_by_condition or {}

    block = gridspec.GridSpecFromSubplotSpec(
        1, 2,
        subplot_spec=subplot_spec,
        width_ratios=(1.0, 1.0),
        wspace=0.18,
    )

    cbar_anchors: list = []
    for col, condition in enumerate(CONDITIONS):
        map_axes = _draw_condition_panel(
            fig,
            block[0, col],
            entry=entry,
            metric=metric,
            condition=condition,
            rows=rows_by_condition.get(condition, []),
            best=best_by_condition.get(condition, []),
            cmap=cmap,
            norm=norm,
            lon=lon,
            lat=lat,
            ccrs=ccrs,
            cfeature=cfeature,
            projection=projection,
            show_condition_title=show_titles,
            show_scatter_ylabel=True,
            omitted_models=omitted_by_condition.get(condition),
        )
        if map_axes:
            cbar_anchors.append(map_axes[-1])

    bbox = block[0, 0].get_position(fig)
    # Keep clear separation from the scatter y-axis label ("Abs. mean …").
    fig.text(
        max(0.010, bbox.x0 - 0.058),
        bbox.y0 + 0.5 * bbox.height,
        ylabel,
        rotation=90,
        va="center",
        ha="center",
        fontsize=FONT_YLABEL,
    )
    return limit, cbar_anchors, cmap, norm


def generate_domain_figure(
    *,
    domain: str,
    metrics: tuple[cc.MetricSpec, ...],
    entries: dict[str, cc.DomainMetricCache],
    rows_by_metric: dict[str, dict[str, list[dict]]],
    best_by_metric: dict[str, dict[str, list[SelectedModel]]],
    omitted_by_metric: dict[str, dict[str, set[str]]] | None = None,
    period: str,
    output_dir: Path,
    n_levels: int,
    variable: str,
    filter_outliers: bool = True,
    grid: str = cc.GRID_ALL,
) -> None:
    if not metrics:
        return
    slots, height_ratios = _metric_block_layout(metrics)
    n_slots = len(slots)
    omitted_by_metric = omitted_by_metric or {}

    first_metric = next(m for m in metrics if m.key in entries)
    geo_aspect = domain_map_aspect(entries[first_metric.key])
    # Size each map cell to geographic aspect so cartopy fills it completely.
    map_h = 1.80
    map_w = map_h * geo_aspect
    scatter_w = 2.00
    cond_gap = 0.14
    cond_w = scatter_w + cond_gap + map_w
    fig_w = 1.05 + 2.0 * cond_w + 0.25
    n_blocks = sum(1 for s in slots if s is not None)
    n_spacers = sum(1 for s in slots if s is None)
    # Titles between maps + small gap under Best 2 for colorbar
    block_h = 3.0 * map_h + 0.75
    # Extra bottom room so the scatter legend sits clear of the last row / colorbars.
    fig_h = 0.55 + n_blocks * block_h + n_spacers * 0.18 + 0.35 * max(n_blocks - 1, 0)

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(
        n_slots, 1,
        figure=fig,
        height_ratios=height_ratios,
        hspace=0.28,
        left=0.085,
        right=0.995,
        top=0.978,
        bottom=0.075,
    )

    ccrs, cfeature, has_cartopy = cc._try_import_cartopy()
    if not has_cartopy:
        warnings.warn("cartopy not available; maps render without coastlines.", stacklevel=2)
    projection = cc._map_projection(domain, ccrs) if ccrs is not None else None

    limits_note: list[str] = []
    cbar_jobs: list[tuple[object, object, object]] = []
    for slot_idx, metric_idx in enumerate(slots):
        if metric_idx is None:
            ax_sp = fig.add_subplot(outer[slot_idx])
            ax_sp.set_axis_off()
            continue
        metric = metrics[metric_idx]
        entry = entries[metric.key]
        limit, cbar_anchors, cmap, norm = _draw_metric_block(
            fig,
            outer[slot_idx],
            entry=entry,
            metric=metric,
            rows_by_condition=rows_by_metric[metric.key],
            best_by_condition=best_by_metric[metric.key],
            n_levels=n_levels,
            ccrs=ccrs,
            cfeature=cfeature,
            projection=projection,
            show_titles=True,
            omitted_by_condition=omitted_by_metric.get(metric.key),
        )
        for cbar_anchor in cbar_anchors:
            cbar_jobs.append((cbar_anchor, cmap, norm))
        if metric.key in TEMP_METRIC_KEYS:
            limits_note.append(f"{metric.key}[0,{limit:g}]")
        else:
            limits_note.append(f"{metric.key}±{limit:g}")

    # Absolute colorbars after layout settles — do not use fraction/pad (that
    # shrinks map axes and creates large vertical gaps).
    fig.canvas.draw()
    for anchor, cmap, norm in cbar_jobs:
        pos = anchor.get_position()
        cbar_h = 0.009
        cax = fig.add_axes([pos.x0, max(0.004, pos.y0 - 0.016), pos.width, cbar_h])
        cbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap),
            cax=cax,
            orientation="horizontal",
            spacing="proportional",
        )
        tick_vals = _colorbar_tick_values(norm.boundaries, max_labels=5)
        cbar.set_ticks(tick_vals)
        cbar.set_ticklabels([_format_cbar_tick(v) for v in tick_vals])
        cbar.ax.tick_params(labelsize=FONT_CBAR, pad=1, length=2)

    legend_handles = [
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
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
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"cc_signal_spatial_corr_{domain}_{variable}"
    if period != "end_century":
        stem = output_dir / f"cc_signal_spatial_corr_{domain}_{variable}_{period}"
    stem = cc.pdf_stem(stem, grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf  ({', '.join(limits_note)}; {n_levels} levels)", flush=True)


# ---------------------------------------------------------------------------
# Perfect-only overview (all domains, temperature and precipitation)
# ---------------------------------------------------------------------------
# (variable, metric keys top to bottom, grid used for its metrics and outliers)
OVERVIEW_FONT_VARIABLE = 22.0
OVERVIEW_FONT_HEADER = 17.5
OVERVIEW_FONT_DOMAIN = 15.5
OVERVIEW_FONT_RCM = 14.0
OVERVIEW_FONT_MODEL = 11.0
OVERVIEW_FONT_LABEL = 12.5
OVERVIEW_FONT_TICK = 11.0
OVERVIEW_FONT_LEGEND = 15.0
OVERVIEW_NAME_WRAP = 20  # longer model names break once after a hyphen


def _overview_model_label(name: str) -> str:
    label = name.replace("_", "-")
    if len(label) <= OVERVIEW_NAME_WRAP or "-" not in label[1:OVERVIEW_NAME_WRAP + 1]:
        return label
    cut = label.rindex("-", 0, OVERVIEW_NAME_WRAP + 1) + 1
    return f"{label[:cut]}\n{label[cut:]}"

OVERVIEW_HALVES: tuple[tuple[str, tuple[str, str], str], ...] = (
    ("Maximum temperature", ("mean_tasmax", "txx"), cc.GRID_LAND),
    ("Precipitation", ("mean_pr", "rx1day"), cc.GRID_ALL),
)


def _perfect_selection(
    *,
    cache_dir: Path,
    local_dir: Path,
    grid: str,
    domains: tuple[str, ...],
    metric_keys: tuple[str, ...],
    period: str,
    filter_outliers: bool,
) -> tuple[dict[tuple[str, str], list[dict]], dict[tuple[str, str], list[SelectedModel]], dict[tuple[str, str], set[str]]]:
    """Perfect rows, Best 1/2 and omitted outliers per (domain, metric), as in main()."""
    rows = cc.filter_by_configured_models(read_metrics_cache(metrics_cache_path(local_dir, grid=grid)))
    area_rows, references = read_area_mean_cache(cache_dir, grid=grid)
    area_rows = cc.filter_by_configured_models(area_rows)
    rows_out: dict[tuple[str, str], list[dict]] = {}
    best_out: dict[tuple[str, str], list[SelectedModel]] = {}
    omitted_out: dict[tuple[str, str], set[str]] = {}
    for domain in domains:
        for key in metric_keys:
            outlier_keys: set[tuple[str, str]] = set()
            if filter_outliers and area_rows:
                outlier_keys, _ = area_mean_outlier_keys(
                    area_rows, references, domain=domain, metric_key=key, period=period,
                )
            subset = [
                r for r in rows
                if r["domain"] == domain and r["metric"] == key and r["period"] == period
                and r["condition"] == "perfect" and (r["model"], "perfect") not in outlier_keys
            ]
            rows_out[(domain, key)] = subset
            best_out[(domain, key)] = select_best_models(subset, n=2)
            omitted_out[(domain, key)] = {m for m, c in outlier_keys if c == "perfect"}
    return rows_out, best_out, omitted_out


def generate_perfect_overview(
    *,
    cache_dir: Path,
    local_dir: Path,
    output_dir: Path,
    domains: tuple[str, ...],
    period: str,
    n_levels: int,
    filter_outliers: bool,
) -> None:
    """One figure, perfect framework only: temperature (left) and precipitation (right).

    Each half has a mean block over an extreme block; each block has one column per
    domain with the scatter on top and the RCM, Best 1 and Best 2 maps below it.
    """
    entries: dict[tuple[str, str], cc.DomainMetricCache] = {}
    selection: dict[str, tuple] = {}
    for _label, keys, grid in OVERVIEW_HALVES:
        selection[keys[0]] = _perfect_selection(
            cache_dir=cache_dir, local_dir=local_dir, grid=grid, domains=domains,
            metric_keys=keys, period=period, filter_outliers=filter_outliers,
        )
        for domain in domains:
            for key in keys:
                entry = load_spatial_entry(
                    domain=domain, metric_key=key, period=period, shared_cache_dir=cache_dir,
                )
                entry.domain = domain
                entry.metric_key = key
                entries[(domain, key)] = entry

    aspects = [domain_map_aspect(entries[(d, "mean_tasmax")]) for d in domains]
    map_h = 1.6
    col_w = [map_h * a for a in aspects]
    half_w = sum(col_w) + 0.45 * len(domains)
    fig_w = 2.0 * half_w + 1.2
    block_h = 1.6 + 3.0 * map_h + 2.0
    fig_h = 2.0 * block_h + 2.1
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.20, wspace=0.14,
        left=0.05, right=0.995, top=0.925, bottom=0.075,
    )

    ccrs, cfeature, has_cartopy = cc._try_import_cartopy()
    if not has_cartopy:
        warnings.warn("cartopy not available; maps render without coastlines.", stacklevel=2)

    cbar_jobs: list[tuple[object, object, object]] = []
    for half, (_label, keys, _grid) in enumerate(OVERVIEW_HALVES):
        rows_sel, best_sel, omitted_sel = selection[keys[0]]
        for block, key in enumerate(keys):
            sub = gridspec.GridSpecFromSubplotSpec(
                5, len(domains), subplot_spec=outer[block, half],
                height_ratios=[1.25, 0.16, 1.0, 1.0, 1.0], width_ratios=aspects,
                hspace=0.64, wspace=0.32,
            )
            for col, domain in enumerate(domains):
                entry = entries[(domain, key)]
                pred, _ = _pred_for_condition(entry, "perfect")
                truth = np.asarray(entry.truth_signal.values, dtype=float)
                best = best_sel[(domain, key)]
                fields = [truth] + [
                    v for v in (_model_field(pred, b.model) for b in best) if v is not None
                ]
                cmap, norm, *_ = metric_color_scale(domain, key, fields, n_levels=n_levels)
                lon, lat, _, _ = cc._resolve_plot_coords(entry.truth_signal)

                ax_sc = fig.add_subplot(sub[0, col])
                _scatter_points(
                    ax_sc, rows_sel[(domain, key)], best,
                    show_ylabel=(col == 0), metric_key=key,
                    omitted_models=omitted_sel[(domain, key)],
                    label_size=OVERVIEW_FONT_LABEL, tick_size=OVERVIEW_FONT_TICK,
                    note_size=OVERVIEW_FONT_TICK,
                )
                ax_sc.set_title(domain, fontsize=OVERVIEW_FONT_DOMAIN, fontweight="bold", pad=5)

                projection = cc._map_projection(domain, ccrs) if ccrs is not None else None
                map_specs = [("RCM", truth, None)] + [
                    (b.rank, _model_field(pred, b.model), b) for b in best
                ]
                ax_map = None
                for row, (title, values, sel) in enumerate(map_specs[:3], start=2):
                    ax_map = (
                        fig.add_subplot(sub[row, col], projection=projection)
                        if projection is not None else fig.add_subplot(sub[row, col])
                    )
                    _draw_map(
                        ax_map, values, cmap=cmap, norm=norm, lon=lon, lat=lat,
                        ccrs=ccrs, cfeature=cfeature,
                        mask_nonpositive=key in TEMP_METRIC_KEYS,
                    )
                    if sel is None:
                        ax_map.set_title(title, fontsize=OVERVIEW_FONT_RCM, fontweight="bold", pad=4)
                    else:
                        # Rank and full model name on two lines, so long names keep their size.
                        ax_map.set_title(
                            f"{title}\n{_overview_model_label(sel.model)}",
                            fontsize=OVERVIEW_FONT_MODEL, fontweight="bold",
                            color=_class_color(sel.model_class), pad=4, linespacing=1.15,
                        )
                cbar_jobs.append((ax_map, cmap, norm))

    fig.canvas.draw()
    for anchor, cmap, norm in cbar_jobs:
        pos = anchor.get_position()
        cax = fig.add_axes([pos.x0, max(0.004, pos.y0 - 0.013), pos.width, 0.0055])
        cbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=cax,
            orientation="horizontal", spacing="proportional",
        )
        tick_vals = _colorbar_tick_values(norm.boundaries, max_labels=3)
        cbar.set_ticks(tick_vals)
        cbar.set_ticklabels([_format_cbar_tick(v) for v in tick_vals])
        cbar.ax.tick_params(labelsize=OVERVIEW_FONT_TICK, pad=1, length=2)

    # Variable headers on top; each block carries its signal label in the same font.
    for half, (label, keys, _grid) in enumerate(OVERVIEW_HALVES):
        for block, key in enumerate(keys):
            bbox = outer[block, half].get_position(fig)
            x_mid = bbox.x0 + 0.5 * bbox.width
            if block == 0:
                fig.text(
                    x_mid, bbox.y1 + 0.054, label, ha="center", va="bottom",
                    fontsize=OVERVIEW_FONT_VARIABLE, fontweight="bold",
                )
            fig.text(
                x_mid, bbox.y1 + 0.024, METRIC_YLABELS.get(key, cc._metric_by_key(key).cbar_label),
                ha="center", va="bottom", fontsize=OVERVIEW_FONT_HEADER, fontweight="bold",
            )

    legend_handles = [
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="#666666", markersize=8, label="With orography"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#666666",
               markeredgecolor="#666666", markersize=8, label="No orography"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=len(legend_handles),
        fontsize=OVERVIEW_FONT_LEGEND, frameon=False, bbox_to_anchor=(0.5, 0.0),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "cc_signal_spatial_corr_perfect"
    if period != "end_century":
        stem = output_dir / f"cc_signal_spatial_corr_perfect_{period}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    print(f"Wrote {stem}.pdf / .png", flush=True)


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
    _, _, catalog_path = cc.default_paths()
    parser.add_argument("--catalog-path", type=Path, default=catalog_path)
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
        help="Local directory for spatial_metrics.csv / selected_models.csv",
    )
    parser.add_argument(
        "--period",
        choices=("mid_century", "end_century"),
        default="end_century",
        help="Future period (default: end_century)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute local spatial_metrics.csv even if present",
    )
    parser.add_argument(
        "--n-levels",
        type=int,
        default=DEFAULT_N_LEVELS,
        metavar="N",
        help=f"Number of discrete colourbar levels (default: {DEFAULT_N_LEVELS})",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="Keep all models (disable area-mean CC-signal outlier removal)",
    )
    parser.add_argument(
        "--perfect-overview",
        action="store_true",
        help=(
            "Write one perfect-only figure with all domains, temperature (land) on the "
            "left and precipitation on the right, from the existing spatial_metrics*.csv"
        ),
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def _unique_metrics_in_order(
    domains: tuple[str, ...],
    available_metrics_by_domain: dict[str, list[cc.MetricSpec]],
) -> tuple[cc.MetricSpec, ...]:
    unique: list[cc.MetricSpec] = []
    seen: set[str] = set()
    for domain in domains:
        for metric in available_metrics_by_domain[domain]:
            if metric.key not in seen:
                unique.append(metric)
                seen.add(metric.key)
    return tuple(unique)


def load_or_compute_metrics_rows(
    *,
    cache_path: Path,
    domains: tuple[str, ...],
    metrics: tuple[cc.MetricSpec, ...],
    period: str,
    entries: dict[tuple[str, str], cc.DomainMetricCache],
    available_metrics_by_domain: dict[str, list[cc.MetricSpec]],
    area_mean_meta: dict[str, dict],
    catalog_meta: dict[str, dict],
    plot_only: bool,
    force: bool,
    grid: str = cc.GRID_ALL,
) -> list[dict]:
    if grid == cc.GRID_LAND:
        metrics = tuple(m for m in metrics if cc.metric_uses_land(m.key, grid))
        available_metrics_by_domain = {
            domain: [m for m in domain_metrics if cc.metric_uses_land(m.key, grid)]
            for domain, domain_metrics in available_metrics_by_domain.items()
        }
    metric_keys = {m.key for m in metrics}
    needed_keys = {
        (d, m.key, c)
        for d in domains
        for m in available_metrics_by_domain[d]
        for c in CONDITIONS
        if (d, m.key) in entries
    }

    if cache_path.is_file() and not force:
        cached = read_metrics_cache(cache_path)
        scoped = [
            r for r in cached
            if r["domain"] in domains
            and r["metric"] in metric_keys
            and r["period"] == period
        ]
        present = {(r["domain"], r["metric"], r["condition"]) for r in scoped}
        missing = needed_keys - present
        if not missing:
            return scoped
        # Metrics CSV can be rebuilt from already-loaded spatial NetCDFs even in
        # --plot-only mode (no staging I/O). Only spatial-cache loading is gated.

    print("Computing spatial corr / MAE metrics …", flush=True)
    unique_metrics = _unique_metrics_in_order(domains, available_metrics_by_domain)
    # Only compute for domain×metric pairs that have spatial entries
    compute_entries = {
        key: entry for key, entry in entries.items()
        if key[0] in domains and key[1] in {m.key for m in unique_metrics}
    }
    new_rows = collect_spatial_metrics(
        domains=domains,
        metrics=unique_metrics,
        period=period,
        entries=compute_entries,
        area_mean_meta=area_mean_meta,
        catalog_meta=catalog_meta,
        grid=grid,
    )

    keep: list[dict] = []
    if cache_path.is_file():
        previous = read_metrics_cache(cache_path)
        keep = [
            r for r in previous
            if not (
                r["domain"] in domains
                and r["metric"] in {m.key for m in unique_metrics}
                and r["period"] == period
            )
        ]
    write_metrics_cache(cache_path, keep + new_rows)
    return [
        r for r in new_rows
        if r["domain"] in domains
        and r["metric"] in metric_keys
        and r["period"] == period
    ]


def main() -> None:
    args = parse_args()
    domains = resolve_domains(args.domains)
    metrics = resolve_metric_specs()
    metric_keys = tuple(m.key for m in metrics)
    if args.n_levels < 2:
        raise ValueError("--n-levels must be >= 2")
    if args.perfect_overview:
        generate_perfect_overview(
            cache_dir=args.cache_dir,
            local_dir=args.local_dir,
            output_dir=args.output_dir,
            domains=domains,
            period=args.period,
            n_levels=args.n_levels,
            filter_outliers=not args.no_outlier_filter,
        )
        return

    print(
        f"cc_signal_spatial_corr: domains={domains} metrics={metric_keys} period={args.period} "
        f"n_levels={args.n_levels} grid={args.grid}",
        flush=True,
    )

    area_mean_rows, area_mean_references = read_area_mean_cache(args.cache_dir, grid=args.grid)
    area_mean_rows = cc.filter_by_configured_models(area_mean_rows)
    area_mean_meta = read_area_mean_model_meta(args.cache_dir, grid=args.grid)
    catalog_meta = load_catalog_model_meta(args.catalog_path)
    cache_path = metrics_cache_path(args.local_dir, grid=args.grid)
    selected = cc.resolve_models(None)
    if selected is not None:
        print(f"Model filter (config.yaml): {len(selected)} model(s)", flush=True)
        area_mean_meta = {
            name: meta for name, meta in area_mean_meta.items() if name in selected
        }
        catalog_meta = {
            name: meta for name, meta in catalog_meta.items() if name in selected
        }
    else:
        skip = cc.excluded_models()
        area_mean_meta = {
            name: meta for name, meta in area_mean_meta.items() if name not in skip
        }
        catalog_meta = {
            name: meta for name, meta in catalog_meta.items() if name not in skip
        }
    filter_outliers = not args.no_outlier_filter
    if filter_outliers and not area_mean_rows:
        warnings.warn(
            f"area-mean cache missing in {args.cache_dir}; outlier filter disabled.",
            stacklevel=1,
        )
        filter_outliers = False

    entries: dict[tuple[str, str], cc.DomainMetricCache] = {}
    available_metrics_by_domain: dict[str, list[cc.MetricSpec]] = {d: [] for d in domains}

    for domain in domains:
        for metric in metrics:
            try:
                entry = load_spatial_entry(
                    domain=domain,
                    metric_key=metric.key,
                    period=args.period,
                    shared_cache_dir=args.cache_dir,
                )
            except FileNotFoundError as exc:
                warnings.warn(str(exc), stacklevel=1)
                continue
            entry.domain = domain
            entry.metric_key = metric.key
            entries[(domain, metric.key)] = entry
            available_metrics_by_domain[domain].append(metric)

    all_rows = load_or_compute_metrics_rows(
        cache_path=cache_path,
        domains=domains,
        metrics=metrics,
        period=args.period,
        entries=entries,
        available_metrics_by_domain=available_metrics_by_domain,
        area_mean_meta=area_mean_meta,
        catalog_meta=catalog_meta,
        plot_only=True,
        force=args.force,
        grid=args.grid,
    )
    all_rows = cc.filter_by_configured_models(all_rows)

    selection_records: list[dict] = []
    all_omitted: set[str] = set()
    for domain in domains:
        domain_metrics = tuple(available_metrics_by_domain[domain])
        if not domain_metrics:
            warnings.warn(f"No metrics available for {domain}; skipping.", stacklevel=1)
            continue

        entries_d: dict[str, cc.DomainMetricCache] = {}
        rows_by_metric: dict[str, dict[str, list[dict]]] = {}
        best_by_metric: dict[str, dict[str, list[SelectedModel]]] = {}
        omitted_by_metric: dict[str, dict[str, set[str]]] = {}

        for metric in domain_metrics:
            entries_d[metric.key] = entries[(domain, metric.key)]
            outlier_keys: set[tuple[str, str]] = set()
            omitted_models: set[str] = set()
            if filter_outliers:
                outlier_keys, omitted_models = area_mean_outlier_keys(
                    area_mean_rows,
                    area_mean_references,
                    domain=domain,
                    metric_key=metric.key,
                    period=args.period,
                )
                all_omitted |= omitted_models

            per_cond_rows: dict[str, list[dict]] = {}
            per_cond_best: dict[str, list[SelectedModel]] = {}
            per_cond_omitted: dict[str, set[str]] = {}
            for condition in CONDITIONS:
                subset = [
                    r for r in all_rows
                    if r["domain"] == domain
                    and r["metric"] == metric.key
                    and r["condition"] == condition
                    and (r["model"], condition) not in outlier_keys
                ]
                per_cond_rows[condition] = subset
                per_cond_omitted[condition] = {
                    model for model, cond in outlier_keys if cond == condition
                }
                picked = select_best_models(subset, n=2)
                per_cond_best[condition] = picked
                for sel in picked:
                    selection_records.append({
                        "domain": domain,
                        "metric": metric.key,
                        "period": args.period,
                        "condition": condition,
                        "rank": sel.rank,
                        "model": sel.model,
                        "spatial_corr": f"{sel.spatial_corr:.6g}",
                        "spatial_mae": f"{sel.spatial_mae:.6g}",
                        "distance": f"{sel.distance:.6g}",
                    })
            rows_by_metric[metric.key] = per_cond_rows
            best_by_metric[metric.key] = per_cond_best
            omitted_by_metric[metric.key] = per_cond_omitted

        for variable, var_metrics in split_metrics_by_variable(domain_metrics):
            if args.grid == cc.GRID_LAND and variable == "pr":
                continue
            generate_domain_figure(
                domain=domain,
                metrics=var_metrics,
                entries=entries_d,
                rows_by_metric=rows_by_metric,
                best_by_metric=best_by_metric,
                omitted_by_metric=omitted_by_metric,
                period=args.period,
                output_dir=args.output_dir,
                n_levels=args.n_levels,
                variable=variable,
                filter_outliers=filter_outliers,
                grid=args.grid,
            )

    if filter_outliers and all_omitted:
        print(f"Omitted outlier models: {', '.join(sorted(all_omitted))}", flush=True)

    selection_name = (
        "selected_models_land.csv" if args.grid == cc.GRID_LAND else "selected_models.csv"
    )
    write_selection_csv(args.local_dir / selection_name, selection_records)


if __name__ == "__main__":
    main()
