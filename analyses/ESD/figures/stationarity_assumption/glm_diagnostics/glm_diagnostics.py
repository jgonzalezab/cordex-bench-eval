#!/usr/bin/env python3
"""
Why does the Bernoulli–Gamma GLM overestimate the precipitation signal?

Refits the precipitation GLM of ``../generate_figure.py`` (4 nearest predictor
nodes, perfect predictors 1961–1980) on a regular subsample of target cells,
and reports, per domain:

1. Signal decomposition: Δmean, ΔRx1day, Δwet-day frequency and Δwet-day
   intensity (end-century minus 1981–2000) for the GLM and the RCM, under
   perfect and imperfect predictors.
2. Attribution: change of the occurrence (logit) and amount (log) linear
   predictors, split by predictor group (t, q, z, u, v), and how often the
   future amount linear predictor leaves its training range.
3. Sensitivity: the same signals for variants of the GLM (ridge penalty,
   predictor subsets, a pooled 1961–1980 + 2080–2099 fit).

Signals are domain means of grid-point % changes over cells with a historical
index above a small floor (as ``cc.cc_signal_field``).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
SA_DIR = HERE.parent
SHARED_CACHE = SA_DIR.parents[1] / "cache"
sys.path.insert(0, str(SHARED_CACHE))
sys.path.insert(0, str(SA_DIR))

import cc_lib as cc  # noqa: E402
import pr_glm  # noqa: E402


def _load_sa():
    spec = importlib.util.spec_from_file_location("sa_figure", SA_DIR / "generate_figure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sa = _load_sa()

K = 4
GROUPS = ("t", "q", "z", "u", "v")
FLOOR = {"mean": 0.1, "rx1day": 0.1, "wetfreq": 0.005, "intensity": 0.1}


@dataclass(frozen=True)
class Variant:
    name: str
    lambda_scale: float = sa.LAMBDA_SCALE
    groups: tuple[str, ...] = GROUPS
    n_nodes: int = K
    pooled: bool = False


VARIANTS = (
    Variant("baseline"),
    Variant("lambda_1e-1", lambda_scale=1e-1),
    Variant("lambda_1", lambda_scale=1.0),
    Variant("lambda_10", lambda_scale=10.0),
    Variant("no_t", groups=("q", "z", "u", "v")),
    Variant("no_q", groups=("t", "z", "u", "v")),
    Variant("dyn_only", groups=("z", "u", "v")),
    Variant("nearest_node", n_nodes=1),
    Variant("pooled_hist_end", pooled=True),
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _group(var: str) -> str:
    return var.split("_", 1)[0]


def feature_columns(var_names: tuple[str, ...], variant: Variant) -> np.ndarray:
    cols = [
        i * K + k
        for i, var in enumerate(var_names)
        if _group(var) in variant.groups
        for k in range(variant.n_nodes)
    ]
    return np.asarray(cols, dtype=int)


def load_predictor_block(path: Path, var_names: tuple[str, ...]) -> tuple[xr.Dataset, dict[str, np.ndarray]]:
    ds = sa.load_predictor(path)
    y_dim, x_dim = sa._spatial_dims(ds)
    arrays = {
        name: np.asarray(ds[name].transpose("time", y_dim, x_dim).values, dtype=np.float32)
        for name in var_names
    }
    return ds, arrays


def design(arrays: dict[str, np.ndarray], var_names, iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """(T, L, P*K) for flattened cells with neighbour indices iy/ix (L, K)."""
    parts = [arrays[name][:, iy, ix] for name in var_names]  # each (T, L, K)
    stacked = np.stack(parts, axis=2)  # (T, L, P, K)
    t_len, n_loc = stacked.shape[:2]
    return stacked.reshape(t_len, n_loc, len(var_names) * K)


def period_data(pred_path: Path, tgt_path: Path | None, var_names, spatial, sel, domain):
    """Aligned (X, y, years) on the subsampled cells for one period."""
    pred_ds = sa.load_predictor(pred_path)
    target = None
    if tgt_path is not None:
        target = sa.open_target(tgt_path, "pr", domain)
        pred_ds, target = sa.align_time(pred_ds, target)
    neighbours, _ = sa._build_neighbours(pred_ds, spatial, K)
    iy = neighbours[0][sel].reshape(-1, K)
    ix = neighbours[1][sel].reshape(-1, K)
    y_dim, x_dim = sa._spatial_dims(pred_ds)
    arrays = {
        name: np.asarray(pred_ds[name].transpose("time", y_dim, x_dim).values, dtype=np.float32)
        for name in var_names
    }
    x = design(arrays, var_names, iy, ix)
    years = pred_ds["time"].dt.year.values
    y = None
    if target is not None:
        t_y, t_x = sa._spatial_dims(target)
        y = np.asarray(target.transpose("time", t_y, t_x).values, dtype=np.float32)[(slice(None), *sel)]
        y = y.reshape(y.shape[0], -1)
    pred_ds.close()
    return x, y, years


# ---------------------------------------------------------------------------
# Indices and signals
# ---------------------------------------------------------------------------
def indices(series: np.ndarray, years: np.ndarray, *, wet_threshold: float) -> dict[str, np.ndarray]:
    """Per-cell mean, Rx1day, wet-day frequency and wet-day intensity."""
    out = {"mean": np.nanmean(series, axis=0)}
    maxima = [np.nanmax(series[years == yr], axis=0) for yr in np.unique(years)]
    out["rx1day"] = np.nanmean(np.stack(maxima), axis=0)
    wet = series >= wet_threshold
    out["wetfreq"] = np.mean(wet, axis=0)
    with np.errstate(invalid="ignore"):
        out["intensity"] = np.nansum(np.where(wet, series, 0.0), axis=0) / wet.sum(axis=0)
    return out


def rel_change(hist: np.ndarray, fut: np.ndarray, floor: float) -> float:
    ok = np.isfinite(hist) & np.isfinite(fut) & (hist > floor)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(100.0 * (fut[ok] - hist[ok]) / hist[ok]))


# ---------------------------------------------------------------------------
# Fit / predict in cell batches
# ---------------------------------------------------------------------------
def fit_batches(x: np.ndarray, y: np.ndarray, cols: np.ndarray, lambda_scale: float, batch: int):
    n_loc = x.shape[1]
    keys = ("occ_intercept", "occ_beta", "amt_intercept", "amt_beta", "phi", "cutoff")
    out = {k: [] for k in keys}
    for start in range(0, n_loc, batch):
        sl = slice(start, min(start + batch, n_loc))
        res = pr_glm.fit_glm_batch(
            x[:, sl][:, :, cols], y[:, sl],
            lambda_scale=lambda_scale, min_samples_pad=sa.MIN_SAMPLES_PAD,
            collect_cond_every=0,
        )
        for k in keys:
            out[k].append(getattr(res, k))
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def predict(
    x: np.ndarray, cols: np.ndarray, fit: dict, batch: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(precipitation, occurrence linear predictor, amount linear predictor)."""
    t_len, n_loc = x.shape[:2]
    yhat = np.empty((t_len, n_loc))
    eta_o = np.empty((t_len, n_loc))
    eta_a = np.empty((t_len, n_loc))
    for start in range(0, n_loc, batch):
        sl = slice(start, min(start + batch, n_loc))
        xc = np.asarray(x[:, sl][:, :, cols], dtype=np.float64)
        y_b, _ = pr_glm.predict_glm_batch(
            xc, fit["occ_intercept"][sl], fit["occ_beta"][sl], fit["amt_intercept"][sl],
            fit["amt_beta"][sl], fit["cutoff"][sl], fit["phi"][sl],
        )
        yhat[:, sl] = y_b
        eta_o[:, sl] = fit["occ_intercept"][sl] + np.einsum("tlp,lp->tl", xc, fit["occ_beta"][sl])
        eta_a[:, sl] = fit["amt_intercept"][sl] + np.einsum("tlp,lp->tl", xc, fit["amt_beta"][sl])
    return yhat, eta_o, eta_a


# ---------------------------------------------------------------------------
# Main per domain
# ---------------------------------------------------------------------------
def run_domain(domain: str, data_root: Path, mlbench: Path, stride: int, batch: int,
               variants: tuple[Variant, ...]) -> tuple[list[dict], list[dict]]:
    t0 = time.time()
    train_pred, train_tgt, _src = sa.resolve_train_predictors(data_root, mlbench, domain, "perfect")
    spatial = sa.open_target(train_tgt, "pr", domain)
    y_dim, x_dim = sa._spatial_dims(spatial)
    sel = (slice(None, None, stride), slice(None, None, stride))
    spatial_template = spatial.isel(time=0, drop=True)

    probe = sa.load_predictor(train_pred)
    p_y, p_x = sa._spatial_dims(probe)
    var_names = sa.select_predictor_vars(probe, p_y, p_x)
    probe.close()
    print(f"[{domain}] predictors: {var_names}", flush=True)

    data = {}
    data["train"] = period_data(train_pred, train_tgt, var_names, spatial_template, sel, domain)
    for period in ("historical", "end_century"):
        tgt = cc.truth_path(data_root, domain, period)
        for cond in ("perfect", "imperfect"):
            pred = sa.test_predictor_path(data_root, domain, period, cond)
            data[(period, cond)] = period_data(pred, tgt, var_names, spatial_template, sel, domain)
    print(f"[{domain}] data loaded ({time.time() - t0:.0f}s), "
          f"cells={data['train'][0].shape[1]}", flush=True)

    rows: list[dict] = []
    attrib: list[dict] = []

    # RCM reference on the same cells.
    rcm = {}
    for period in ("historical", "end_century"):
        _x, y, years = data[(period, "perfect")]
        rcm[period] = indices(y.astype(np.float64), years, wet_threshold=pr_glm.WET_THRESHOLD_MM)
    for metric in FLOOR:
        rows.append({
            "domain": domain, "variant": "RCM", "condition": "", "metric": metric,
            "signal_pct": rel_change(rcm["historical"][metric], rcm["end_century"][metric], FLOOR[metric]),
            "hist_bias_pct": 0.0,
        })

    for variant in variants:
        cols = feature_columns(var_names, variant)
        x_tr, y_tr, _ = data["train"]
        if variant.pooled:
            x_end, y_end, _ = data[("end_century", "perfect")]
            x_tr = np.concatenate([x_tr, x_end], axis=0)
            y_tr = np.concatenate([y_tr, y_end], axis=0)
        fit = fit_batches(x_tr, y_tr, cols, variant.lambda_scale, batch)
        n_ok = int(np.sum(np.isfinite(fit["amt_intercept"]) & np.isfinite(fit["occ_intercept"])))
        print(f"[{domain}] {variant.name}: fitted {n_ok}/{x_tr.shape[1]} cells "
              f"({time.time() - t0:.0f}s)", flush=True)
        eta_a_train = predict(data["train"][0], cols, fit)[2]
        train_max = np.nanmax(eta_a_train, axis=0)

        for cond in ("perfect", "imperfect"):
            preds = {}
            for period in ("historical", "end_century"):
                x, _y, years = data[(period, cond)]
                yhat, eta_o, eta_a = predict(x, cols, fit)
                preds[period] = (yhat, eta_o, eta_a, years, x)
            idx = {
                p: indices(preds[p][0], preds[p][3], wet_threshold=1e-9)
                for p in preds
            }
            for metric in FLOOR:
                rows.append({
                    "domain": domain, "variant": variant.name, "condition": cond,
                    "metric": metric,
                    "signal_pct": rel_change(idx["historical"][metric], idx["end_century"][metric], FLOOR[metric]),
                    "hist_bias_pct": rel_change(rcm["historical"][metric], idx["historical"][metric], FLOOR[metric]),
                })

            if variant.name != "baseline":
                continue
            # Attribution of the linear-predictor change by predictor group.
            x_h = preds["historical"][4][:, :, cols].astype(np.float64)
            x_e = preds["end_century"][4][:, :, cols].astype(np.float64)
            dx = np.nanmean(x_e, axis=0) - np.nanmean(x_h, axis=0)  # (L, P)
            feat_groups = np.asarray([_group(var_names[c // K]) for c in cols])
            for model, beta in (("occurrence_logit", fit["occ_beta"]), ("amount_log", fit["amt_beta"])):
                total = np.nansum(beta * dx, axis=1)
                attrib.append({
                    "domain": domain, "condition": cond, "model": model, "group": "all",
                    "delta_eta": float(np.nanmean(total)),
                })
                for g in GROUPS:
                    m = feat_groups == g
                    attrib.append({
                        "domain": domain, "condition": cond, "model": model, "group": g,
                        "delta_eta": float(np.nanmean(np.nansum(beta[:, m] * dx[:, m], axis=1))),
                    })
            # Extrapolation of the amount linear predictor.
            yhat_e, _eo, eta_e, years_e, _ = preds["end_century"]
            wet_e = yhat_e > 0
            beyond = (eta_e > train_max[None, :]) & wet_e
            frac_wet = float(beyond.sum() / max(wet_e.sum(), 1))
            ann_beyond = []
            for yr in np.unique(years_e):
                block = np.where(years_e[:, None] == yr, yhat_e, -np.inf)
                arg = np.argmax(block, axis=0)
                cells = np.arange(yhat_e.shape[1])
                ann_beyond.append(eta_e[arg, cells] > train_max)
            attrib.append({
                "domain": domain, "condition": cond, "model": "amount_log",
                "group": "frac_wet_days_beyond_train_max", "delta_eta": frac_wet,
            })
            attrib.append({
                "domain": domain, "condition": cond, "model": "amount_log",
                "group": "frac_annual_max_beyond_train_max",
                "delta_eta": float(np.mean(np.stack(ann_beyond))),
            })
    print(f"[{domain}] done ({time.time() - t0:.0f}s)", flush=True)
    return rows, attrib


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", choices=cc.DOMAINS, default=list(cc.DOMAINS))
    parser.add_argument("--stride", type=int, default=4, help="Target-cell subsampling stride")
    parser.add_argument("--batch", type=int, default=128, help="Cells per GLM fit batch")
    parser.add_argument("--variants", nargs="+", default=[v.name for v in VARIANTS])
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()

    data_root, _staging, _catalog = cc.default_paths()
    mlbench = cc.default_mlbenchmark_path()
    variants = tuple(v for v in VARIANTS if v.name in set(args.variants))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for domain in args.domains:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            rows, attrib = run_domain(domain, data_root, mlbench, args.stride, args.batch, variants)
        write_csv(args.out_dir / f"signals_{domain.lower()}.csv", rows)
        write_csv(args.out_dir / f"attribution_{domain.lower()}.csv", attrib)
        print(f"Wrote results for {domain}", flush=True)


if __name__ == "__main__":
    main()
