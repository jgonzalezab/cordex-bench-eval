#!/usr/bin/env python3
"""
Spread–skill of generative ensembles under extrapolation.

Three domain rows × two variable columns (tasmax | pr). Each generative
model is a trajectory of four settings:

  Hist Perfect → Hist Imperfect → End Perfect → End Imperfect.

  x = RMS member std, times √((m+1)/m)
  y = RMSE of the ensemble mean vs the RCM
  1:1 line = calibrated (spread matches error)

RMSE and spread are RMS quantities. Corrected spread =
√⟨s²⟩ √((m+1)/m) (Fortin et al. 2014). Companion to the rank histograms
in cc_signal_error_spread.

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

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"
ROOT = HERE.parents[3]
LOCAL_CACHE = HERE / "cache"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
MEMBER_DIMS = cc.MEMBER_DIMS
VARIABLES = ("tasmax", "pr")
SPREAD_TIME_CHUNK = 365
CACHE_NAME = "spread_error.csv"

VAR_TITLE = {"tasmax": "Tasmax", "pr": "Pr"}
VAR_UNITS = {
    "tasmax": "K",
    "pr": "mm/day",
}

COLLAPSE_SPREAD_TASMAX = 0.05
HIGH_RMSE = {"tasmax": 6.0, "pr": 10.0}
IMPERFECT_SETTINGS = frozenset({"h_imp", "e_imp"})
MAX_CALLOUTS = 4

# Qualitative pool (Lab maximin); near-black and light yellows omitted.
_COLOR_CANDIDATES: tuple[str, ...] = (
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf",
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6761d",
    "#e69f00", "#56b4e9", "#009e73", "#0072b2", "#d55e00", "#cc79a7",
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#17becf", "#393b79", "#637939", "#8c6d31", "#843c39",
    "#7b4173", "#3182bd", "#e6550d", "#31a354", "#756bb1", "#ad494a",
    "#a55194", "#8ca252", "#bd9e39", "#6baed6", "#fd8d3c", "#74c476",
    "#9e9ac8", "#ce6dbd", "#c7e9c0", "#9ecae1",
)


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    period: str
    condition: str
    marker: str


SETTINGS: tuple[Setting, ...] = (
    Setting("h_perf", "Hist Perf.", "historical", "perfect", "o"),
    Setting("h_imp", "Hist Imperf.", "historical", "imperfect", "s"),
    Setting("e_perf", "End Perf.", "end_century", "perfect", "^"),
    Setting("e_imp", "End Imperf.", "end_century", "imperfect", "D"),
)
SETTING_BY_KEY = {s.key: s for s in SETTINGS}

CACHE_FIELDS = (
    "model", "model_class", "uses_orography", "domain", "variable",
    "setting", "n_members", "n_samples", "spread", "rmse", "spread_corrected",
)


# ---------------------------------------------------------------------------
# Paths / catalog
# ---------------------------------------------------------------------------
def default_paths() -> tuple[Path, Path, Path]:
    return cc.default_paths()


def truth_path(data_root: Path, domain: str, period: str) -> Path:
    return cc.truth_path(data_root, domain, period)


def prediction_path(
    staging_root: Path, model: str, domain: str, period: str, condition: str,
) -> Path:
    return cc.prediction_path(staging_root, model, domain, period, condition)


def load_generative_ensemble_models(
    catalog_path: Path,
    staging_root: Path,
    domains: tuple[str, ...],
    model_names: list[str] | None = None,
) -> list[dict]:
    """Catalog generative models that have an ensemble member dim in staging."""
    selected = cc.resolve_models(model_names)
    selected_set = set(selected) if selected is not None else None
    skip = cc.excluded_models()

    raw = json.loads(catalog_path.read_text())
    models: list[dict] = []
    for entry in raw.get("entries", []):
        name = entry["name"]
        if name in skip:
            continue
        if selected_set is not None and name not in selected_set:
            continue
        extra = entry.get("extra", {})
        probabilistic = extra.get("probabilistic", "false") == "true"
        mclass = cc.model_class(name, probabilistic=probabilistic)
        if mclass != "generative":
            continue
        if not _model_has_ensemble(staging_root, name, domains):
            continue
        models.append({
            "name": name,
            "model_class": mclass,
            "uses_orography": extra.get("uses_orography", "false") == "true",
        })
    return sorted(models, key=lambda item: item["name"].lower())


def _model_has_ensemble(
    staging_root: Path, model: str, domains: tuple[str, ...],
) -> bool:
    for domain in domains:
        path = prediction_path(
            staging_root, model, domain, "historical", "perfect",
        )
        if not path.is_file():
            continue
        ds = xr.open_dataset(path)
        try:
            for name in MEMBER_DIMS:
                if name in ds.dims and int(ds.sizes[name]) >= 2:
                    return True
        finally:
            ds.close()
    return False


def model_has_required_files(
    staging_root: Path, data_root: Path, model: str, domain: str,
) -> bool:
    for setting in SETTINGS:
        if not prediction_path(
            staging_root, model, domain, setting.period, setting.condition,
        ).is_file():
            return False
        if not truth_path(data_root, domain, setting.period).is_file():
            return False
    return True


# ---------------------------------------------------------------------------
# I/O (same alignment recipe as cc_signal_error_spread)
# ---------------------------------------------------------------------------
def _member_dim(da: xr.DataArray) -> str | None:
    for name in MEMBER_DIMS:
        if name in da.dims:
            return name
    return None


def _rename_member_dim(da: xr.DataArray) -> xr.DataArray:
    mdim = _member_dim(da)
    if mdim is None:
        return da
    if mdim != "member":
        return da.rename({mdim: "member"})
    return da


def _spatial_dims(da: xr.DataArray) -> tuple[str, str]:
    for y_name, x_name in (("y", "x"), ("lat", "lon"), ("latitude", "longitude")):
        if y_name in da.dims and x_name in da.dims:
            return y_name, x_name
    raise ValueError(f"Cannot infer spatial dims from {da.dims}")


def _normalise_units(
    da: xr.DataArray, variable: str, *, domain: str, is_truth: bool,
) -> xr.DataArray:
    if variable == "tasmax":
        try:
            sample = da.isel(time=0)
            mdim = _member_dim(sample)
            if mdim is not None:
                sample = sample.isel({mdim: 0})
            if float(sample.max(skipna=True)) > 150:
                da = da - 273.15
                da.attrs["units"] = "degC"
        except (ValueError, IndexError, KeyError):
            pass
    elif variable == "pr" and is_truth and domain == "SA":
        try:
            sample = da.isel(time=0)
            if float(sample.max(skipna=True)) < 1.0:
                da = da * 86400.0
                da.attrs["units"] = "mm day-1"
        except (ValueError, IndexError, KeyError):
            pass
    return da


def _to_day_token(value) -> str:
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="D")
    if hasattr(value, "strftime"):
        return str(value.strftime("%Y-%m-%d"))
    return str(value)[:10]


def align_pred_truth(
    pred: xr.DataArray, truth: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    pred = _rename_member_dim(pred)
    if "time" in pred.dims and "time" in truth.dims:
        pred_tokens = [_to_day_token(v) for v in pred["time"].values.tolist()]
        truth_tokens = [_to_day_token(v) for v in truth["time"].values.tolist()]
        truth_first: dict[str, int] = {}
        for idx, token in enumerate(truth_tokens):
            truth_first.setdefault(token, idx)
        pred_idx: list[int] = []
        truth_idx: list[int] = []
        seen: set[str] = set()
        for i, token in enumerate(pred_tokens):
            if token in truth_first and token not in seen:
                seen.add(token)
                pred_idx.append(i)
                truth_idx.append(truth_first[token])
        if pred_idx:
            canonical = np.array([pred_tokens[i] for i in pred_idx], dtype="datetime64[D]")
            pred = pred.isel(time=pred_idx).assign_coords(time=canonical)
            truth = truth.isel(time=truth_idx).assign_coords(time=canonical)
        elif pred.sizes.get("time", 0) == truth.sizes.get("time", 0) and pred.sizes.get("time", 0) > 0:
            canonical = np.array(truth_tokens, dtype="datetime64[D]")
            pred = pred.assign_coords(time=canonical)
            truth = truth.assign_coords(time=canonical)
        else:
            return pred.isel(time=slice(0, 0)), truth.isel(time=slice(0, 0))

    drop_coords = [
        c for c in ("lat", "lon", "latitude", "longitude")
        if c in pred.coords and c not in pred.dims
    ]
    if drop_coords:
        pred = pred.drop_vars(drop_coords, errors="ignore")
    drop_coords = [
        c for c in ("lat", "lon", "latitude", "longitude")
        if c in truth.coords and c not in truth.dims
    ]
    if drop_coords:
        truth = truth.drop_vars(drop_coords, errors="ignore")

    pred, truth = xr.align(pred, truth, join="inner")
    return pred, truth


def open_aligned_pair(
    pred_path: Path,
    truth_path_: Path,
    variable: str,
    *,
    domain: str,
) -> tuple[xr.DataArray, xr.DataArray, xr.Dataset, xr.Dataset]:
    pred_ds = xr.open_dataset(pred_path)
    truth_ds = xr.open_dataset(truth_path_)
    pred = _normalise_units(pred_ds[variable], variable, domain=domain, is_truth=False)
    truth = _normalise_units(truth_ds[variable], variable, domain=domain, is_truth=True)
    pred, truth = align_pred_truth(pred, truth)
    return pred, truth, pred_ds, truth_ds


# ---------------------------------------------------------------------------
# Spread / error
# ---------------------------------------------------------------------------
def compute_spread_error(
    pred: xr.DataArray,
    truth: xr.DataArray,
    *,
    chunk: int = SPREAD_TIME_CHUNK,
    land_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """RMS member std (spread) and ensemble-mean RMSE over time and space."""
    pred = _rename_member_dim(pred)
    empty = {
        "n_members": float("nan"),
        "spread": float("nan"),
        "rmse": float("nan"),
        "spread_corrected": float("nan"),
        "n_samples": 0.0,
    }
    if "member" not in pred.dims:
        return empty

    y_dim, x_dim = _spatial_dims(pred)
    m = int(pred.sizes["member"])
    pred, truth = xr.align(pred, truth, join="inner")
    n_time = int(pred.sizes.get("time", 0))
    if n_time == 0:
        return {**empty, "n_members": float(m)}

    sse = 0.0
    spread_sq_sum = 0.0
    n_valid = 0
    step = max(int(chunk), 1)

    for t0 in range(0, n_time, step):
        t1 = min(t0 + step, n_time)
        p = (
            pred.isel(time=slice(t0, t1))
            .transpose("member", "time", y_dim, x_dim)
            .values.astype(np.float64)
        )
        o = (
            truth.isel(time=slice(t0, t1))
            .transpose("time", y_dim, x_dim)
            .values.astype(np.float64)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ens_mean = np.nanmean(p, axis=0)
            ens_std = np.nanstd(p, axis=0, ddof=1)
            err2 = (ens_mean - o) ** 2
        valid = np.isfinite(err2) & np.isfinite(ens_std)
        if land_mask is not None:
            valid = valid & np.broadcast_to(np.asarray(land_mask, dtype=bool), err2.shape)
        if not np.any(valid):
            continue
        sse += float(np.sum(err2[valid]))
        spread_sq_sum += float(np.sum(ens_std[valid] ** 2))
        n_valid += int(valid.sum())

    if n_valid == 0:
        return {**empty, "n_members": float(m)}

    rmse = float(np.sqrt(sse / n_valid))
    spread = float(np.sqrt(spread_sq_sum / n_valid))
    spread_corrected = spread * float(np.sqrt((m + 1) / m))
    return {
        "n_members": float(m),
        "spread": spread,
        "rmse": rmse,
        "spread_corrected": spread_corrected,
        "n_samples": float(n_valid),
    }


def compute_one(
    staging_root: Path,
    data_root: Path,
    meta: dict,
    domain: str,
    setting: Setting,
    variable: str,
    grid: str = cc.GRID_ALL,
) -> dict | None:
    pred_path = prediction_path(
        staging_root, meta["name"], domain, setting.period, setting.condition,
    )
    truth_p = truth_path(data_root, domain, setting.period)
    pred, truth, pred_ds, truth_ds = open_aligned_pair(
        pred_path, truth_p, variable, domain=domain,
    )
    try:
        if pred.sizes.get("time", 0) == 0:
            return None
        land = None
        if cc.variable_uses_land(variable, grid):
            land = cc.land_mask_for_field(pred, domain)
        stats = compute_spread_error(pred, truth, land_mask=land)
        if not np.isfinite(stats["spread_corrected"]) or not np.isfinite(stats["rmse"]):
            return None
        return {
            "model": meta["name"],
            "model_class": meta["model_class"],
            "uses_orography": bool(meta["uses_orography"]),
            "domain": domain,
            "variable": variable,
            "setting": setting.key,
            "n_members": int(stats["n_members"]),
            "n_samples": int(stats["n_samples"]),
            "spread": stats["spread"],
            "rmse": stats["rmse"],
            "spread_corrected": stats["spread_corrected"],
        }
    finally:
        pred_ds.close()
        truth_ds.close()


def compute_all(
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    variables: tuple[str, ...],
    model_names: list[str] | None,
    grid: str = cc.GRID_ALL,
) -> list[dict]:
    models = load_generative_ensemble_models(
        catalog_path, staging_root, domains, model_names=model_names,
    )
    if not models:
        raise RuntimeError(
            "No generative ensemble models found; check catalog / staging / config.yaml.",
        )
    print(
        f"Generative ensemble models ({len(models)}): "
        f"{', '.join(m['name'] for m in models)}",
        flush=True,
    )

    rows: list[dict] = []
    for meta in models:
        for domain in domains:
            if not model_has_required_files(staging_root, data_root, meta["name"], domain):
                print(f"  skip {meta['name']}/{domain}: missing files", flush=True)
                continue
            for setting in SETTINGS:
                for variable in variables:
                    print(
                        f"  [{meta['name']}] {domain} {setting.key} {variable} …",
                        flush=True,
                    )
                    row = compute_one(
                        staging_root, data_root, meta, domain, setting, variable,
                        grid=grid,
                    )
                    if row is None:
                        print("    WARN empty align or no members", flush=True)
                        continue
                    rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def cache_path(cache_dir: Path) -> Path:
    return cache_dir / CACHE_NAME


def _row_key(row: dict) -> tuple[str, str, str, str]:
    return (row["model"], row["domain"], row["variable"], row["setting"])


def write_cache(path: Path, rows: list[dict], *, merge_existing: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_key: dict[tuple[str, str, str, str], dict] = {}
    if merge_existing and path.is_file():
        for row in read_cache(path):
            by_key[_row_key(row)] = row
    for row in rows:
        by_key[_row_key(row)] = row
    merged = sorted(
        by_key.values(),
        key=lambda r: (r["variable"], r["domain"], r["model"].lower(), r["setting"]),
    )
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CACHE_FIELDS)
        writer.writeheader()
        for row in merged:
            out = dict(row)
            out["uses_orography"] = bool(out["uses_orography"])
            for key in ("spread", "rmse", "spread_corrected"):
                val = out[key]
                out[key] = f"{val:.8g}" if isinstance(val, float) and np.isfinite(val) else val
            writer.writerow(out)
    print(f"Wrote {path} ({len(merged)} rows)", flush=True)


def read_cache(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing spread–error cache: {path}. Run without --plot-only first."
        )
    rows: list[dict] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "model": row["model"],
                "model_class": row["model_class"],
                "uses_orography": row["uses_orography"] in {"True", "true", "1"},
                "domain": row["domain"],
                "variable": row["variable"],
                "setting": row["setting"],
                "n_members": int(float(row["n_members"])),
                "n_samples": int(float(row["n_samples"])),
                "spread": float(row["spread"]),
                "rmse": float(row["rmse"]),
                "spread_corrected": float(row["spread_corrected"]),
            })
    return rows


# ---------------------------------------------------------------------------
# Model colours (family-interleaved Lab maximin, as in timeseries)
# ---------------------------------------------------------------------------
def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    def _lin(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (_lin(float(v)) for v in rgb)
    x = 0.4124564 * red + 0.3575761 * green + 0.1804375 * blue
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = 0.0193339 * red + 0.1191920 * green + 0.9503041 * blue
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x / xn), _f(y / yn), _f(z / zn)
    return np.array([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)])


def _hex_to_lab(color: str) -> np.ndarray:
    return _srgb_to_lab(np.asarray(mcolors.to_rgb(color), dtype=float))


def _rel_luminance(color: str) -> float:
    r, g, b = mcolors.to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _usable_candidates() -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for color in _COLOR_CANDIDATES:
        key = color.lower()
        if key in seen:
            continue
        lum = _rel_luminance(color)
        if lum < 0.14 or lum > 0.78:
            continue
        seen.add(key)
        out.append(color)
    return out


def _color_from_hue_sv(hue: float, sat: float, val: float) -> str:
    return mcolors.to_hex(mcolors.hsv_to_rgb((float(hue) % 1.0, sat, val)))


def _select_distinct_colors(n: int) -> list[str]:
    if n <= 0:
        return []
    pool = _usable_candidates()
    labs = {color: _hex_to_lab(color) for color in pool}
    chosen: list[str] = [pool[0]]
    remaining = pool[1:]
    while len(chosen) < n and remaining:
        def _min_dist(color: str) -> float:
            lab = labs[color]
            return min(float(np.linalg.norm(lab - labs[c])) for c in chosen)

        best = max(remaining, key=_min_dist)
        chosen.append(best)
        remaining.remove(best)

    extra = 0
    while len(chosen) < n:
        hue = (extra * 0.61803398875) % 1.0
        sat = 0.88 if extra % 2 == 0 else 0.62
        val = 0.68 if extra % 3 == 0 else 0.84
        chosen.append(_color_from_hue_sv(hue, sat, val))
        extra += 1
    return chosen[:n]


def _model_family(name: str) -> str:
    skip = {"orog", "v1", "v2", "linex", "bas", "mv"}
    parts = [
        part for part in name.lower().replace("_", "-").split("-")
        if part and part not in skip
    ]
    return "-".join(parts) or name.lower()


def _interleave_families(models: list[str]) -> list[str]:
    families: dict[str, list[str]] = {}
    for name in sorted(models, key=str.lower):
        families.setdefault(_model_family(name), []).append(name)
    grouped = [families[key] for key in sorted(families)]
    ordered: list[str] = []
    depth = max((len(group) for group in grouped), default=0)
    for slot in range(depth):
        for group in grouped:
            if slot < len(group):
                ordered.append(group[slot])
    return ordered


def assign_model_colors(models: list[str]) -> dict[str, str]:
    ordered = _interleave_families(list(dict.fromkeys(models)))
    palette = _select_distinct_colors(len(ordered))
    return {name: palette[i] for i, name in enumerate(ordered)}


# ---------------------------------------------------------------------------
# Notable trajectories / cc_signal overlap
# ---------------------------------------------------------------------------
def _finite_max(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if np.isfinite(r[key])]
    return float(max(vals)) if vals else float("nan")


def _finite_min(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if np.isfinite(r[key])]
    return float(min(vals)) if vals else float("nan")


def collapsed_models(panel: list[dict], *, variable: str) -> list[str]:
    if variable != "tasmax":
        return []
    by_model: dict[str, list[dict]] = {}
    for row in panel:
        by_model.setdefault(row["model"], []).append(row)
    names: list[str] = []
    for model, items in by_model.items():
        spread = _finite_min(items, "spread_corrected")
        if np.isfinite(spread) and spread < COLLAPSE_SPREAD_TASMAX:
            names.append(model)
    return sorted(names, key=str.lower)


def high_rmse_models(panel: list[dict], *, variable: str) -> list[str]:
    threshold = HIGH_RMSE[variable]
    by_model: dict[str, list[dict]] = {}
    for row in panel:
        if row["setting"] not in IMPERFECT_SETTINGS:
            continue
        by_model.setdefault(row["model"], []).append(row)
    names: list[str] = []
    for model, items in by_model.items():
        rmse = _finite_max(items, "rmse")
        if np.isfinite(rmse) and rmse > threshold:
            names.append(model)
    return sorted(names, key=str.lower)


def _cc_panel_outlier_keys(
    grouped: dict[tuple[str, str], list[dict]],
    ref_by_period: dict[str, float],
    *,
    metric_key: str,
) -> set[str]:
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
    min_delta = cc.OUTLIER_MIN_DELTA.get(metric_key, 12.0)

    omitted: set[str] = set()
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
                omitted.add(entry["model"])
    return omitted


def cc_signal_outlier_models(
    cache_dir: Path,
    *,
    grid: str,
    domains: tuple[str, ...],
) -> tuple[set[str], dict[tuple[str, str], list[str]]]:
    try:
        rows, references = cc.read_area_mean_cache(cache_dir, grid=grid)
    except FileNotFoundError as exc:
        print(f"cc_signal cache missing ({exc}); skip overlap.", flush=True)
        return set(), {}
    rows = cc.filter_by_configured_models(rows)

    by_panel: dict[tuple[str, str], list[str]] = {}
    all_omitted: set[str] = set()
    for domain in domains:
        for metric in cc.METRICS:
            grouped: dict[tuple[str, str], list[dict]] = {
                (period, condition): []
                for period in cc.FUTURE_PERIODS
                for condition in cc.CONDITIONS
            }
            for row in rows:
                if row["domain"] != domain or row["metric"] != metric.key:
                    continue
                grouped[(row["period"], row["condition"])].append(row)
            ref_by_period = {
                period: references.get((domain, metric.key, period), float("nan"))
                for period in cc.FUTURE_PERIODS
            }
            omitted = _cc_panel_outlier_keys(
                grouped, ref_by_period, metric_key=metric.key,
            )
            names = sorted(omitted, key=str.lower)
            by_panel[(domain, metric.key)] = names
            all_omitted.update(omitted)
    return all_omitted, by_panel


def _format_named_values(
    panel: list[dict],
    models: list[str],
    *,
    key: str,
    how: str,
    units: str,
) -> str:
    parts: list[str] = []
    for model in models:
        items = [r for r in panel if r["model"] == model]
        if key == "rmse":
            items = [r for r in items if r["setting"] in IMPERFECT_SETTINGS]
        value = _finite_max(items, key) if how == "max" else _finite_min(items, key)
        if np.isfinite(value):
            parts.append(f"{model} ({value:.3g} {units})")
        else:
            parts.append(model)
    return ", ".join(parts)


def print_diagnostics(
    rows: list[dict],
    *,
    domains: tuple[str, ...],
    variables: tuple[str, ...],
    grid: str,
    cc_cache_dir: Path,
) -> None:
    print(f"Notable trajectories (grid={grid}):", flush=True)
    collapsed_all: set[str] = set()
    high_all: set[str] = set()
    for variable in variables:
        units = VAR_UNITS[variable]
        if variable == "tasmax":
            print(
                f"  collapsed tasmax spread < {COLLAPSE_SPREAD_TASMAX:g} {units}:",
                flush=True,
            )
            any_hit = False
            for domain in domains:
                panel = [
                    r for r in rows
                    if r["domain"] == domain and r["variable"] == variable
                ]
                names = collapsed_models(panel, variable=variable)
                collapsed_all.update(names)
                if not names:
                    continue
                any_hit = True
                print(
                    f"    {domain}: {_format_named_values(panel, names, key='spread_corrected', how='min', units=units)}",
                    flush=True,
                )
            if not any_hit:
                print("    (none)", flush=True)

        threshold = HIGH_RMSE[variable]
        print(
            f"  {variable} imperfect RMSE > {threshold:g} {units}:",
            flush=True,
        )
        any_hit = False
        for domain in domains:
            panel = [
                r for r in rows
                if r["domain"] == domain and r["variable"] == variable
            ]
            names = high_rmse_models(panel, variable=variable)
            high_all.update(names)
            if not names:
                continue
            any_hit = True
            if len(names) > MAX_CALLOUTS:
                print(
                    f"    {domain}: {len(names)} models (see legend); "
                    f"{', '.join(names)}",
                    flush=True,
                )
            else:
                print(
                    f"    {domain}: {_format_named_values(panel, names, key='rmse', how='max', units=units)}",
                    flush=True,
                )
        if not any_hit:
            print("    (none)", flush=True)

    omitted, by_panel = cc_signal_outlier_models(
        cc_cache_dir, grid=grid, domains=domains,
    )
    if by_panel:
        print("cc_signal Tukey outliers:", flush=True)
        any_omitted = False
        for (domain, metric_key), names in by_panel.items():
            if not names:
                continue
            any_omitted = True
            print(f"  {domain}/{metric_key}: {', '.join(names)}", flush=True)
        if not any_omitted:
            print("  (none)", flush=True)
        notable = collapsed_all | high_all
        overlap_collapse = sorted(omitted & collapsed_all, key=str.lower)
        overlap_high = sorted(omitted & high_all, key=str.lower)
        overlap_any = sorted(omitted & notable, key=str.lower)
        print(
            f"Overlap with collapsed-spread: {', '.join(overlap_collapse) or '(none)'}",
            flush=True,
        )
        print(
            f"Overlap with high imperfect RMSE: {', '.join(overlap_high) or '(none)'}",
            flush=True,
        )
        print(
            f"Overlap with any notable trajectory: {', '.join(overlap_any) or '(none)'}",
            flush=True,
        )
    print(
        "Compare the same names on timeseries_SA "
        "(analyses/ESD/figures/timeseries).",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def _draw_diagonal(ax) -> None:
    ax.axline(
        (0.0, 0.0),
        slope=1.0,
        color="black",
        linewidth=1.0,
        linestyle="-",
        zorder=1.5,
    )


def _padded_limit(values: list[float], *, pad_frac: float = 0.08) -> float:
    finite = [v for v in values if np.isfinite(v) and v >= 0.0]
    if not finite:
        return 1.0
    hi = float(np.max(finite))
    if hi <= 0.0:
        return 1.0
    return hi * (1.0 + pad_frac)


def _sa_tasmax_outlier_keys(panel: list[dict]) -> set[tuple[str, str]]:
    """Tukey outliers on SA tasmax so UiBCorrDiff-scale RMSE cannot set the axes."""
    rmse_bounds = cc._robust_limits([r["rmse"] for r in panel])
    spread_bounds = cc._robust_limits([r["spread_corrected"] for r in panel])
    omitted: set[tuple[str, str]] = set()
    for row in panel:
        rmse = row["rmse"]
        spread = row["spread_corrected"]
        rmse_out = (
            rmse_bounds is not None
            and np.isfinite(rmse)
            and (rmse < rmse_bounds[0] or rmse > rmse_bounds[1])
        )
        spread_out = (
            spread_bounds is not None
            and np.isfinite(spread)
            and (spread < spread_bounds[0] or spread > spread_bounds[1])
        )
        if rmse_out or spread_out:
            omitted.add((row["model"], row["setting"]))
    return omitted


def _edge_marker(x: float, y: float, hi: float) -> tuple[float, float, str]:
    """Clip an off-scale point to the [0, hi] box; triangle points outward."""
    cx = float(np.clip(x, 0.0, hi))
    cy = float(np.clip(y, 0.0, hi))
    overflow = max(y - hi, -y, x - hi, -x)
    if overflow <= 0.0:
        dist = {"^": hi - y, "v": y, ">": hi - x, "<": x}
        return cx, cy, min(dist, key=dist.get)
    if overflow == y - hi:
        return cx, hi, "^"
    if overflow == -y:
        return cx, 0.0, "v"
    if overflow == x - hi:
        return hi, cy, ">"
    return 0.0, cy, "<"


def plot_panel(
    ax,
    panel: list[dict],
    *,
    domain: str,
    variable: str,
    colors: dict[str, str],
    show_xlabel: bool,
    show_ylabel: bool,
) -> set[tuple[str, str]]:
    models = sorted({r["model"] for r in panel}, key=str.lower)
    units = VAR_UNITS[variable]
    omitted = (
        _sa_tasmax_outlier_keys(panel)
        if domain == "SA" and variable == "tasmax"
        else set()
    )

    vals = [
        v
        for r in panel
        if (r["model"], r["setting"]) not in omitted
        for v in (r["spread_corrected"], r["rmse"])
        if np.isfinite(v)
    ]
    hi = _padded_limit(vals)
    ax.set_xlim(0.0, hi)
    ax.set_ylim(0.0, hi)
    ax.set_aspect("equal", adjustable="box")
    _draw_diagonal(ax)

    for model in models:
        mrows = {r["setting"]: r for r in panel if r["model"] == model}
        ordered = [mrows[s.key] for s in SETTINGS if s.key in mrows]
        if not ordered:
            continue
        color = colors.get(model, "#444444")
        orog = bool(ordered[0]["uses_orography"])
        xs = [r["spread_corrected"] for r in ordered]
        ys = [r["rmse"] for r in ordered]
        if len(ordered) >= 2:
            ax.plot(xs, ys, color=color, linewidth=0.7, alpha=0.55, zorder=2)
        for r in ordered:
            key = (r["model"], r["setting"])
            if key in omitted:
                cx, cy, marker = _edge_marker(
                    r["spread_corrected"], r["rmse"], hi,
                )
                ax.scatter(
                    [cx], [cy],
                    s=36,
                    marker=marker,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=0.9,
                    zorder=4,
                    alpha=0.95,
                )
                continue
            setting = SETTING_BY_KEY[r["setting"]]
            ax.scatter(
                [r["spread_corrected"]], [r["rmse"]],
                s=28 if not orog else 24,
                marker=setting.marker,
                facecolors="none" if orog else color,
                edgecolors=color,
                linewidths=0.8 if orog else 0.4,
                zorder=3,
                alpha=0.9,
            )

    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, pad=2)
    if show_xlabel:
        ax.set_xlabel(f"Corrected RMS spread [{units}]", fontsize=9)
    if show_ylabel:
        ax.set_ylabel(f"Ensemble-mean RMSE [{units}]", fontsize=9)
    return omitted


def generate_figure(
    rows: list[dict],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    variables: tuple[str, ...],
    grid: str = cc.GRID_ALL,
    cc_cache_dir: Path = SHARED_CACHE,
) -> None:
    filtered = [
        r for r in rows
        if r["domain"] in domains and r["variable"] in variables
    ]
    if not filtered:
        raise RuntimeError("No spread–error rows to plot after domain filter.")

    print_diagnostics(
        filtered,
        domains=domains,
        variables=variables,
        grid=grid,
        cc_cache_dir=cc_cache_dir,
    )

    models = sorted({r["model"] for r in filtered}, key=str.lower)
    colors = assign_model_colors(models)

    nrows = len(domains)
    ncols = len(variables)
    fig = plt.figure(figsize=(3.55 * ncols + 0.45, 3.7 * nrows + 2.1))
    gs = fig.add_gridspec(
        nrows, ncols,
        hspace=0.48,
        wspace=0.10,
        left=0.12,
        right=0.98,
        top=0.94,
        bottom=0.18,
    )
    axes = np.empty((nrows, ncols), dtype=object)
    for row_idx in range(nrows):
        for col_idx in range(ncols):
            axes[row_idx, col_idx] = fig.add_subplot(gs[row_idx, col_idx])

    clipped: list[dict] = []
    for row_idx, domain in enumerate(domains):
        for col_idx, variable in enumerate(variables):
            ax = axes[row_idx, col_idx]
            panel = [
                r for r in filtered
                if r["domain"] == domain and r["variable"] == variable
            ]
            omitted = plot_panel(
                ax, panel,
                domain=domain,
                variable=variable,
                colors=colors,
                show_xlabel=True,
                show_ylabel=True,
            )
            for row in panel:
                if (row["model"], row["setting"]) in omitted:
                    clipped.append(row)
            if row_idx == 0:
                ax.set_title(
                    VAR_TITLE[variable], fontweight="bold", fontsize=12, pad=8,
                )

        left_ax = axes[row_idx, 0]
        left_ax.annotate(
            domain,
            xy=(0.0, 0.5),
            xycoords="axes fraction",
            xytext=(-58, 0),
            textcoords="offset points",
            rotation=90,
            va="center",
            ha="center",
            fontsize=12,
            fontweight="bold",
            annotation_clip=False,
        )

    if clipped:
        print("SA tasmax off-scale (Tukey; clipped to panel edge):", flush=True)
        for row in sorted(clipped, key=lambda r: (-r["rmse"], r["model"].lower())):
            print(
                f"  {row['model']} {row['setting']}: "
                f"RMSE={row['rmse']:.3g} {VAR_UNITS['tasmax']}, "
                f"spread={row['spread_corrected']:.3g} {VAR_UNITS['tasmax']}",
                flush=True,
            )

    setting_handles = [
        Line2D(
            [0], [0], marker=s.marker, color="w",
            markerfacecolor="#444444", markeredgecolor="#444444",
            markersize=6, linestyle="None", label=s.label,
        )
        for s in SETTINGS
    ] + [
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="none", markeredgecolor="#666666",
            markersize=6, label="With orography",
        ),
    ]
    model_handles = [
        Line2D(
            [0], [0], color=colors[name], marker="o",
            markerfacecolor=colors[name], markeredgecolor=colors[name],
            markersize=5, linewidth=1.0, label=name,
        )
        for name in models
    ]
    legend_settings = fig.legend(
        handles=setting_handles,
        loc="lower center",
        ncol=len(setting_handles),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.55, 0.085),
        columnspacing=1.1,
        handletextpad=0.4,
    )
    fig.add_artist(legend_settings)
    fig.legend(
        handles=model_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.55, 0.01),
        columnspacing=1.0,
        handletextpad=0.35,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = cc.pdf_stem(output_dir / "ensemble_calibration", grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=LOCAL_CACHE,
        help="Figure-local cache (spread_error.csv)",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--staging-root", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="Restrict to these catalog names (default: config.yaml / all generative)",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        choices=VARIABLES,
        default=None,
        metavar="VAR",
        help="Variables to compute/plot (default: tasmax pr)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute spread–error even if local cache exists",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot from local cache only (do not read staging NetCDFs)",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)
    variables = tuple(args.variables) if args.variables else VARIABLES
    data_root, staging_root, catalog_path = default_paths()
    data_root = args.data_root or data_root
    staging_root = args.staging_root or staging_root
    catalog_path = args.catalog_path or catalog_path
    if args.grid == cc.GRID_LAND and args.cache_dir == LOCAL_CACHE:
        args.cache_dir = HERE / "cache_land"
    local_csv = cache_path(args.cache_dir)

    if args.plot_only:
        print(f"Loading spread–error cache from {local_csv} …", flush=True)
        rows = read_cache(local_csv)
    elif local_csv.is_file() and not args.force:
        print(
            f"Using existing spread–error cache {local_csv} "
            f"(pass --force to recompute)",
            flush=True,
        )
        rows = read_cache(local_csv)
    else:
        if not data_root.exists():
            raise FileNotFoundError(f"Data root not found: {data_root}")
        if not staging_root.exists():
            raise FileNotFoundError(f"Staging root not found: {staging_root}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            compute_vars = variables
            if args.grid == cc.GRID_LAND:
                compute_vars = tuple(v for v in variables if cc.variable_uses_land(v, args.grid))
                if not compute_vars:
                    compute_vars = variables
            rows = compute_all(
                data_root,
                staging_root,
                catalog_path,
                domains=domains,
                variables=compute_vars,
                model_names=args.models,
                grid=args.grid,
            )
            if args.grid == cc.GRID_LAND and "pr" in variables:
                all_csv = cache_path(LOCAL_CACHE)
                if all_csv.is_file():
                    pr_rows = [r for r in read_cache(all_csv) if r["variable"] == "pr"]
                    rows.extend(pr_rows)
        write_cache(local_csv, rows, merge_existing=False)

    rows = [r for r in rows if r["domain"] in domains and r["variable"] in variables]
    if args.models is not None:
        model_set = set(args.models)
        rows = [r for r in rows if r["model"] in model_set]
    if not rows:
        raise RuntimeError("No spread–error rows to plot after filters.")

    generate_figure(
        rows,
        args.output_dir,
        domains=domains,
        variables=variables,
        grid=args.grid,
        cc_cache_dir=SHARED_CACHE,
    )


if __name__ == "__main__":
    main()
