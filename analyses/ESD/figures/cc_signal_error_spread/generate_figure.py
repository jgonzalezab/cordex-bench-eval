#!/usr/bin/env python3
"""
Rank histograms for the best-calibrated generative ensembles.

Select the N models with the best (most uniform) rank histogram in Historical
Perfect, then plot rank histograms for those models across:

  Hist Perf. | Hist Imperf. | End Perf. | End Imperf.

Computed independently per domain over **all days and grid points** (no
subsampling). Layout: domain blocks stacked in rows; within each block,
rows = models and columns = settings.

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
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"
ROOT = HERE.parents[3]
LOCAL_CACHE = HERE / "cache"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
MEMBER_DIMS = cc.MEMBER_DIMS

# Chunk time when accumulating ranks so full-domain cubes fit in memory.
RANK_TIME_CHUNK = 365
DEFAULT_N_MODELS = 4
VARIABLES = ("tasmax", "pr")

CACHE_RANK = "rank_hist.csv"
CACHE_FLATNESS = "flatness.csv"


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    period: str
    condition: str
    color: str


SETTINGS: tuple[Setting, ...] = (
    Setting("h_perf", "Hist Perf.", "historical", "perfect", "#2166ac"),
    Setting("h_imp", "Hist Imperf.", "historical", "imperfect", "#67a9cf"),
    Setting("e_perf", "End Perf.", "end_century", "perfect", "#1a9850"),
    Setting("e_imp", "End Imperf.", "end_century", "imperfect", "#b2182b"),
)
SETTING_BY_KEY = {s.key: s for s in SETTINGS}
SELECT_SETTING = "h_perf"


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
) -> list[dict]:
    """Catalog generative models that have an ensemble member dim in staging."""
    selected = cc.resolve_models(None)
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
# I/O + rank histogram (fig10 recipe)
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


def _verification_ranks(
    members: np.ndarray, obs: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    m, n = members.shape
    below = np.sum(members < obs[None, :], axis=0)
    equal = np.sum(members == obs[None, :], axis=0)
    ranks = below.astype(np.int64)
    tie_mask = equal > 0
    if np.any(tie_mask):
        offsets = np.zeros(n, dtype=np.int64)
        for i in np.flatnonzero(tie_mask):
            offsets[i] = int(rng.integers(0, int(equal[i]) + 1))
        ranks = ranks + offsets
    return np.clip(ranks, 0, m)


def compute_rank_histogram(
    pred: xr.DataArray,
    truth: xr.DataArray,
    *,
    time_chunk: int = RANK_TIME_CHUNK,
    seed: int = 0,
    land_mask: np.ndarray | None = None,
) -> dict:
    """Rank histogram over **all** days and grid points (no spatial/time stride).

    Time is processed in chunks only for memory; every timestep and cell is used.
    """
    pred = _rename_member_dim(pred)
    if "member" not in pred.dims:
        return {
            "n_members": 0, "counts": [], "n_samples": 0,
            "chi2": float("nan"), "chi2_dof": float("nan"),
        }

    y_dim, x_dim = _spatial_dims(pred)
    m = int(pred.sizes["member"])
    pred, truth = xr.align(pred, truth, join="inner")
    n_time = int(pred.sizes.get("time", 0))
    if n_time == 0:
        return {
            "n_members": m, "counts": [0] * (m + 1), "n_samples": 0,
            "chi2": float("nan"), "chi2_dof": float("nan"),
        }

    rng = np.random.default_rng(seed)
    counts = np.zeros(m + 1, dtype=np.int64)
    n_samples = 0
    chunk = max(int(time_chunk), 1)

    for t0 in range(0, n_time, chunk):
        t1 = min(t0 + chunk, n_time)
        pred_c = pred.isel(time=slice(t0, t1))
        truth_c = truth.isel(time=slice(t0, t1))
        p = pred_c.transpose("member", "time", y_dim, x_dim).values.astype(np.float64)
        o = truth_c.transpose("time", y_dim, x_dim).values.astype(np.float64)
        p_flat = p.reshape(m, -1)
        o_flat = o.reshape(-1)
        valid = np.isfinite(o_flat) & np.all(np.isfinite(p_flat), axis=0)
        if land_mask is not None:
            land_flat = np.broadcast_to(
                np.asarray(land_mask, dtype=bool), o.shape,
            ).reshape(-1)
            valid = valid & land_flat
        if not np.any(valid):
            continue
        ranks = _verification_ranks(p_flat[:, valid], o_flat[valid], rng)
        counts += np.bincount(ranks, minlength=m + 1).astype(np.int64)
        n_samples += int(valid.sum())

    if n_samples == 0:
        return {
            "n_members": m, "counts": [0] * (m + 1), "n_samples": 0,
            "chi2": float("nan"), "chi2_dof": float("nan"),
        }

    expected = n_samples / (m + 1)
    chi2 = float(np.sum((counts - expected) ** 2 / expected)) if expected > 0 else float("nan")
    return {
        "n_members": m,
        "counts": counts.tolist(),
        "n_samples": n_samples,
        "chi2": chi2,
        "chi2_dof": float(m),
    }


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------
def write_caches(
    cache_dir: Path,
    rank_rows: list[dict],
    flatness_rows: list[dict],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rank_fields = [
        "model", "model_class", "domain", "variable", "setting",
        "n_members", "rank", "count", "n_samples", "fraction",
    ]
    with (cache_dir / CACHE_RANK).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rank_fields)
        writer.writeheader()
        for row in rank_rows:
            out = dict(row)
            out["fraction"] = f"{out['fraction']:.8g}" if np.isfinite(out["fraction"]) else ""
            writer.writerow(out)
    print(f"Wrote {cache_dir / CACHE_RANK} ({len(rank_rows)} rows)", flush=True)

    flat_fields = [
        "model", "model_class", "uses_orography", "domain", "variable",
        "setting", "n_members", "n_samples", "chi2", "chi2_dof", "chi2_norm",
    ]
    with (cache_dir / CACHE_FLATNESS).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=flat_fields)
        writer.writeheader()
        for row in flatness_rows:
            out = dict(row)
            out["uses_orography"] = bool(out["uses_orography"])
            for key in ("chi2", "chi2_dof", "chi2_norm"):
                val = out[key]
                out[key] = f"{val:.8g}" if isinstance(val, float) and np.isfinite(val) else val
            writer.writerow(out)
    print(f"Wrote {cache_dir / CACHE_FLATNESS} ({len(flatness_rows)} rows)", flush=True)


def read_caches(cache_dir: Path) -> tuple[list[dict], list[dict]]:
    rank_path = cache_dir / CACHE_RANK
    flat_path = cache_dir / CACHE_FLATNESS
    if not rank_path.is_file() or not flat_path.is_file():
        raise FileNotFoundError(
            f"Missing rank-hist cache in {cache_dir}. "
            f"Run without --plot-only to compute.",
        )
    rank_rows: list[dict] = []
    with rank_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["n_members"] = int(row["n_members"])
            row["rank"] = int(row["rank"])
            row["count"] = int(float(row["count"]))
            row["n_samples"] = int(float(row["n_samples"]))
            row["fraction"] = float(row["fraction"]) if row["fraction"] else float("nan")
            rank_rows.append(row)

    flatness_rows: list[dict] = []
    with flat_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["uses_orography"] = row["uses_orography"] in {"True", "true", "1"}
            row["n_members"] = int(row["n_members"])
            row["n_samples"] = int(float(row["n_samples"]))
            for key in ("chi2", "chi2_dof", "chi2_norm"):
                row[key] = float(row[key]) if row[key] not in ("", None) else float("nan")
            flatness_rows.append(row)
    return rank_rows, flatness_rows


def cache_is_complete(cache_dir: Path) -> bool:
    rank_path = cache_dir / CACHE_RANK
    flat_path = cache_dir / CACHE_FLATNESS
    return (
        rank_path.is_file() and rank_path.stat().st_size > 0
        and flat_path.is_file() and flat_path.stat().st_size > 0
    )


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
def _hist_to_rows(
    hist: dict,
    *,
    model: str,
    model_class: str,
    uses_orography: bool,
    domain: str,
    variable: str,
    setting_key: str,
) -> tuple[list[dict], dict]:
    chi2_norm = (
        hist["chi2"] / hist["chi2_dof"]
        if hist["chi2_dof"] and np.isfinite(hist["chi2"])
        else float("nan")
    )
    flat = {
        "model": model,
        "model_class": model_class,
        "uses_orography": uses_orography,
        "domain": domain,
        "variable": variable,
        "setting": setting_key,
        "n_members": hist["n_members"],
        "n_samples": hist["n_samples"],
        "chi2": hist["chi2"],
        "chi2_dof": hist["chi2_dof"],
        "chi2_norm": chi2_norm,
    }
    rank_rows: list[dict] = []
    if hist["counts"] and hist["n_samples"]:
        for rank_idx, count in enumerate(hist["counts"]):
            rank_rows.append({
                "model": model,
                "model_class": model_class,
                "domain": domain,
                "variable": variable,
                "setting": setting_key,
                "n_members": hist["n_members"],
                "rank": rank_idx,
                "count": count,
                "n_samples": hist["n_samples"],
                "fraction": count / hist["n_samples"],
            })
    return rank_rows, flat


def compute_rank_for_setting(
    staging_root: Path,
    data_root: Path,
    meta: dict,
    domain: str,
    setting: Setting,
    variable: str,
    grid: str = cc.GRID_ALL,
) -> tuple[list[dict], dict] | None:
    pred_path = prediction_path(
        staging_root, meta["name"], domain, setting.period, setting.condition,
    )
    truth_p = truth_path(data_root, domain, setting.period)
    pred_ds = truth_ds = None
    try:
        pred, truth, pred_ds, truth_ds = open_aligned_pair(
            pred_path, truth_p, variable, domain=domain,
        )
        if pred.sizes.get("time", 0) == 0 or "member" not in pred.dims:
            return None
        seed = hash((meta["name"], domain, variable, setting.key)) & 0xFFFFFFFF
        land = None
        if cc.variable_uses_land(variable, grid):
            land = cc.land_mask_for_field(pred, domain)
        hist = compute_rank_histogram(pred, truth, seed=seed, land_mask=land)
        return _hist_to_rows(
            hist,
            model=meta["name"],
            model_class=meta["model_class"],
            uses_orography=meta["uses_orography"],
            domain=domain,
            variable=variable,
            setting_key=setting.key,
        )
    finally:
        if pred_ds is not None:
            pred_ds.close()
        if truth_ds is not None:
            truth_ds.close()


def select_best_models(
    flatness_rows: list[dict],
    *,
    variable: str,
    domains: tuple[str, ...],
    n_models: int,
) -> list[str]:
    """Lowest mean chi2_norm on Hist Perf. across domains (best = most uniform)."""
    scores: dict[str, list[float]] = {}
    for row in flatness_rows:
        if row["variable"] != variable:
            continue
        if row["setting"] != SELECT_SETTING:
            continue
        if row["domain"] not in domains:
            continue
        if not np.isfinite(row["chi2_norm"]):
            continue
        scores.setdefault(row["model"], []).append(float(row["chi2_norm"]))

    ranked = sorted(
        (
            (model, float(np.mean(vals)))
            for model, vals in scores.items()
            if vals
        ),
        key=lambda item: item[1],
    )
    chosen = [model for model, _score in ranked[:n_models]]
    print(
        f"Best {len(chosen)} model(s) on {SELECT_SETTING}/{variable} "
        f"(by mean χ²/dof): "
        + ", ".join(
            f"{m} ({np.mean(scores[m]):.3g})" for m in chosen
        ),
        flush=True,
    )
    return chosen


def compute_all(
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    variables: tuple[str, ...],
    n_models: int,
    grid: str = cc.GRID_ALL,
) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    models = load_generative_ensemble_models(catalog_path, staging_root, domains)
    if not models:
        raise RuntimeError(
            "No generative ensemble models found; check catalog / staging / config.yaml.",
        )
    print(
        f"Generative ensemble models ({len(models)}): "
        f"{', '.join(m['name'] for m in models)}",
        flush=True,
    )

    # Phase 1: Hist Perf. for all models (selection + plot counts).
    flatness_rows: list[dict] = []
    rank_rows: list[dict] = []
    h_perf = SETTING_BY_KEY[SELECT_SETTING]

    for meta in models:
        for domain in domains:
            if not model_has_required_files(staging_root, data_root, meta["name"], domain):
                print(f"  skip {meta['name']}/{domain}: missing files", flush=True)
                continue
            for variable in variables:
                print(
                    f"  [{meta['name']}] {domain} {h_perf.key} {variable} …",
                    flush=True,
                )
                result = compute_rank_for_setting(
                    staging_root, data_root, meta, domain, h_perf, variable,
                    grid=grid,
                )
                if result is None:
                    print("    WARN empty align or no members", flush=True)
                    continue
                ranks, flat = result
                rank_rows.extend(ranks)
                flatness_rows.append(flat)

    selected_by_var: dict[str, list[str]] = {}
    for variable in variables:
        selected_by_var[variable] = select_best_models(
            flatness_rows, variable=variable, domains=domains, n_models=n_models,
        )

    selected_union = sorted({m for ms in selected_by_var.values() for m in ms})
    selected_meta = [m for m in models if m["name"] in selected_union]
    other_settings = [s for s in SETTINGS if s.key != SELECT_SETTING]

    # Phase 2: remaining settings only for selected models.
    for meta in selected_meta:
        for domain in domains:
            if not model_has_required_files(staging_root, data_root, meta["name"], domain):
                continue
            for setting in other_settings:
                for variable in variables:
                    if meta["name"] not in selected_by_var.get(variable, []):
                        continue
                    print(
                        f"  [{meta['name']}] {domain} {setting.key} {variable} …",
                        flush=True,
                    )
                    result = compute_rank_for_setting(
                        staging_root, data_root, meta, domain, setting, variable,
                        grid=grid,
                    )
                    if result is None:
                        print("    WARN empty align or no members", flush=True)
                        continue
                    ranks, flat = result
                    rank_rows.extend(ranks)
                    flatness_rows.append(flat)

    return rank_rows, flatness_rows, selected_by_var


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def _domain_rank_fractions(
    rank_rows: list[dict],
    *,
    model: str,
    variable: str,
    setting: str,
    domain: str,
) -> tuple[np.ndarray, int]:
    """Rank fractions for one domain (no pooling across domains)."""
    subset = [
        r for r in rank_rows
        if r["model"] == model and r["variable"] == variable
        and r["setting"] == setting and r["domain"] == domain
    ]
    if not subset:
        return np.array([]), 0
    m = max(r["n_members"] for r in subset)
    counts = np.zeros(m + 1, dtype=float)
    for r in subset:
        if r["n_members"] != m:
            continue
        if 0 <= r["rank"] <= m:
            counts[r["rank"]] += r["count"]
    total = counts.sum()
    if total <= 0:
        return np.zeros(m + 1), m
    return counts / total, m


FONT_TITLE = 12.0
FONT_LABEL = 10.5
FONT_TICK = 9.0
NAME_WRAP = 15  # model names longer than this break once after a hyphen


def _model_row_label(model: str) -> str:
    """Horizontal row label; long names break once after a hyphen."""
    name = model.replace("_", "-")
    if len(name) <= NAME_WRAP or "-" not in name[1:NAME_WRAP + 1]:
        return name
    cut = name.rindex("-", 0, NAME_WRAP + 1) + 1
    return f"{name[:cut]}\n{name[cut:]}"


def plot_rank_hist_grid(
    rank_rows: list[dict],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    variable: str,
    models: list[str],
    stem_name: str,
) -> None:
    """Domain blocks stacked vertically; within each block rows=models, cols=settings."""
    if not models:
        print(f"No models to plot for {variable}.", flush=True)
        return

    n_models = len(models)
    n_domains = len(domains)
    n_set = len(SETTINGS)
    # One gridspec row per (domain, model); short spacer rows between domains
    # hold the domain header.
    spacer = 0.42
    height_ratios: list[float] = []
    row_map: list[tuple[str, str] | None] = []  # (domain, model) or None spacer
    for d_idx, domain in enumerate(domains):
        if d_idx > 0:
            height_ratios.append(spacer)
            row_map.append(None)
        for model in models:
            height_ratios.append(1.0)
            row_map.append((domain, model))

    n_rows = len(row_map)
    panel_h = 0.72
    fig_h = panel_h * n_models * n_domains + spacer * panel_h * max(n_domains - 1, 0) + 2.0
    fig = plt.figure(figsize=(1.55 * n_set + 1.55, fig_h))
    gs = fig.add_gridspec(
        n_rows, n_set,
        height_ratios=height_ratios,
        hspace=0.18,
        wspace=0.10,
        left=0.21, right=0.99, top=1.0 - 0.55 / fig_h, bottom=1.25 / fig_h,
    )

    # Rank fractions per panel, and one y-limit per domain block.
    panels: dict[tuple[int, int], tuple[np.ndarray, int, float]] = {}
    ymax_by_domain: dict[str, float] = {d: 0.0 for d in domains}
    for gs_row, key in enumerate(row_map):
        if key is None:
            continue
        domain, model = key
        for col_idx, setting in enumerate(SETTINGS):
            fracs, m = _domain_rank_fractions(
                rank_rows, model=model, variable=variable,
                setting=setting.key, domain=domain,
            )
            if m == 0 or fracs.size == 0:
                continue
            expected = 1.0 / (m + 1)
            panels[(gs_row, col_idx)] = (fracs, m, expected)
            ymax_by_domain[domain] = max(
                ymax_by_domain[domain], float(np.max(fracs)), 1.5 * expected,
            )

    axes: dict[tuple[int, int], object] = {}
    last_data_row = max(i for i, k in enumerate(row_map) if k is not None)

    for gs_row, key in enumerate(row_map):
        if key is None:
            continue
        domain, model = key
        ymax = 1.12 * ymax_by_domain[domain] if ymax_by_domain[domain] > 0 else 1.0
        for col_idx, setting in enumerate(SETTINGS):
            ax = fig.add_subplot(gs[gs_row, col_idx])
            axes[(gs_row, col_idx)] = ax
            panel = panels.get((gs_row, col_idx))
            if panel is None:
                ax.set_axis_off()
                ax.text(
                    0.5, 0.5, "n/a", ha="center", va="center",
                    transform=ax.transAxes, fontsize=FONT_LABEL,
                )
                continue
            fracs, m, expected = panel
            x = np.arange(m + 1) / m
            ax.bar(
                x, fracs, width=0.8 / m, color=setting.color,
                edgecolor="white", linewidth=0.3, align="center",
            )
            ax.axhline(expected, color="#333333", linewidth=1.0, linestyle="--", zorder=3)
            ax.set_xlim(-0.08, 1.08)
            ax.set_ylim(0.0, ymax)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            ax.tick_params(labelsize=FONT_TICK, length=2, pad=1.5)
            if col_idx > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(
                    _model_row_label(model), rotation=0, ha="right", va="center",
                    fontsize=FONT_LABEL, labelpad=6,
                )
            if gs_row == 0:
                ax.set_title(setting.label, fontweight="bold", fontsize=FONT_TITLE, pad=6)
            if gs_row < last_data_row:
                ax.set_xticks([0.0, 0.5, 1.0])
                ax.set_xticklabels([])
            else:
                ax.set_xticks([0.0, 0.5, 1.0])
                ax.set_xlabel("Normalised rank", fontsize=FONT_LABEL)
            ax.grid(axis="y", color="#eeeeee", linewidth=0.5)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

    # Domain names, rotated, left of the widest model-name label of each block.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_x0 = min(
        ax.yaxis.label.get_window_extent(renderer).x0
        for (row, col), ax in axes.items() if col == 0
    )
    domain_x = fig.transFigure.inverted().transform((label_x0, 0.0))[0] - 0.035
    for domain in domains:
        block_rows = [i for i, k in enumerate(row_map) if k is not None and k[0] == domain]
        if not block_rows:
            continue
        top = axes[(block_rows[0], 0)].get_position()
        bot = axes[(block_rows[-1], 0)].get_position()
        fig.text(
            domain_x, 0.5 * (top.y1 + bot.y0), domain, rotation=90,
            va="center", ha="center", fontsize=FONT_TITLE + 2, fontweight="bold",
        )

    legend_handles = [
        Patch(facecolor=s.color, edgecolor=s.color, label=s.label)
        for s in SETTINGS
    ] + [
        plt.Line2D(
            [0], [0], color="#333333", linestyle="--", linewidth=1.0,
            label="Uniform (calibrated)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=FONT_LABEL,
        bbox_to_anchor=(0.6, 0.0),
        columnspacing=1.2,
        handletextpad=0.4,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / stem_name
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}.pdf")


def generate_figures(
    rank_rows: list[dict],
    flatness_rows: list[dict],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    n_models: int,
    selected_by_var: dict[str, list[str]] | None = None,
    grid: str = cc.GRID_ALL,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for variable in VARIABLES:
        if grid == cc.GRID_LAND and variable != "tasmax":
            continue
        if selected_by_var is not None and variable in selected_by_var:
            models = selected_by_var[variable]
        else:
            models = select_best_models(
                flatness_rows,
                variable=variable,
                domains=domains,
                n_models=n_models,
            )
        # Keep only models that have rank rows for this variable.
        models = [
            m for m in models
            if any(r["model"] == m and r["variable"] == variable for r in rank_rows)
        ]
        stem = "cc_signal_error_spread" if variable == "tasmax" else "cc_signal_error_spread_pr"
        if grid == cc.GRID_LAND:
            stem = f"{stem}_land"
        plot_rank_hist_grid(
            rank_rows,
            output_dir,
            domains=domains,
            variable=variable,
            models=models,
            stem_name=stem,
        )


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
        help="Local figure cache for rank_hist.csv / flatness.csv",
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
        "--n-models",
        type=int,
        default=DEFAULT_N_MODELS,
        help=f"Number of best Hist Perf. models to show (default: {DEFAULT_N_MODELS})",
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
        help="Recompute rank histograms even if local cache exists",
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
    if args.n_models < 1:
        raise ValueError("--n-models must be >= 1")

    domains = cc.resolve_domains(args.domains)
    variables = tuple(args.variables) if args.variables else VARIABLES
    if args.grid == cc.GRID_LAND:
        variables = tuple(v for v in variables if v == "tasmax") or ("tasmax",)
        if args.cache_dir == LOCAL_CACHE:
            args.cache_dir = HERE / "cache_land"
    data_root, staging_root, catalog_path = default_paths()
    data_root = args.data_root or data_root
    staging_root = args.staging_root or staging_root
    catalog_path = args.catalog_path or catalog_path

    selected_by_var: dict[str, list[str]] | None = None

    if args.plot_only:
        print(f"Loading rank-hist cache from {args.cache_dir} …", flush=True)
        rank_rows, flatness_rows = read_caches(args.cache_dir)
    elif not args.force and cache_is_complete(args.cache_dir):
        print(
            f"Cache present in {args.cache_dir}; loading "
            f"(--force to recompute).",
            flush=True,
        )
        rank_rows, flatness_rows = read_caches(args.cache_dir)
    else:
        if not data_root.exists():
            raise FileNotFoundError(f"Data root not found: {data_root}")
        if not staging_root.exists():
            raise FileNotFoundError(f"Staging root not found: {staging_root}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            rank_rows, flatness_rows, selected_by_var = compute_all(
                data_root,
                staging_root,
                catalog_path,
                domains=domains,
                variables=variables,
                n_models=args.n_models,
                grid=args.grid,
            )
        write_caches(args.cache_dir, rank_rows, flatness_rows)

    generate_figures(
        rank_rows,
        flatness_rows,
        args.output_dir,
        domains=domains,
        n_models=args.n_models,
        selected_by_var=selected_by_var,
        grid=args.grid,
    )


if __name__ == "__main__":
    main()
