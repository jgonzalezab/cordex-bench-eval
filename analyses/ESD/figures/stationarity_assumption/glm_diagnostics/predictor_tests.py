#!/usr/bin/env python3
"""
Predictor treatment tests for the linear reference models.

Precipitation (Bernoulli–Gamma GLM) and tasmax (ridge) are refitted on the
stride subsample of ``glm_diagnostics.py`` with predictor configurations taken
from downscaleR / VALUE practice:

- local nearest nodes (M3/M4) vs spatial PCs of the grid-box-standardised
  predictor fields, combined or per variable, 95 % explained variance
  (M1/M2), and PCs + nearest node;
- specific vs relative humidity;
- imperfect predictors raw (benchmark protocol) or harmonised to the perfect
  1981–2000 predictors (monthly centring + variance scaling, as downscaleR
  ``scaleGrid`` with the reanalysis as reference);
- tasmax ridge on raw (current oracle) or standardised features.

Training is always 1961–1980 with perfect predictors. See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import glm_diagnostics as gd  # noqa: E402

cc, sa, pr_glm = gd.cc, gd.sa, gd.pr_glm

K = 4
GROUPS = ("t", "q", "rh", "z", "u", "v")
PR_METRICS = ("mean", "rx1day", "wetfreq", "intensity")
TAS_METRICS = ("mean", "txx")
CONDITIONS = ("perfect", "imperfect_raw", "imperfect_harm")
V_EXP = 0.95


@dataclass(frozen=True)
class Variant:
    name: str
    target: str  # pr | tasmax
    features: str  # local4 | local1 | pcs_combined | pcs_separate | pcs_combined+local1
    humidity: str = "q"  # q | rh
    standardise: bool = True  # ridge only; the GLM always standardises inside the fit


VARIANTS = (
    Variant("G1_local4_q", "pr", "local4"),
    Variant("G2_local4_rh", "pr", "local4", humidity="rh"),
    Variant("G3_pcs_combined_q", "pr", "pcs_combined"),
    Variant("G4_pcs_separate_q", "pr", "pcs_separate"),
    Variant("G5_pcs_combined_rh", "pr", "pcs_combined", humidity="rh"),
    Variant("G6_pcs_combined+local1_q", "pr", "pcs_combined+local1"),
    Variant("R1_local4_raw", "tasmax", "local4", standardise=False),
    Variant("R2_local4_std", "tasmax", "local4"),
    Variant("R3_pcs_combined", "tasmax", "pcs_combined"),
)


def group_of(var: str) -> str:
    return var.split("_", 1)[0]


# ---------------------------------------------------------------------------
# Predictor fields
# ---------------------------------------------------------------------------
@dataclass
class Fields:
    arrays: dict[str, np.ndarray]  # var -> (T, py, px) float32 on the perfect grid
    months: np.ndarray  # (T,)
    years: np.ndarray  # (T,)
    pr: np.ndarray | None  # (T, L) RCM target on the subsample
    tasmax: np.ndarray | None


def relative_humidity(q: np.ndarray, t: np.ndarray, p_hpa: float) -> np.ndarray:
    """RH (fraction) from specific humidity (kg/kg) and temperature (K)."""
    p = p_hpa * 100.0
    e = q * p / (0.622 + 0.378 * q)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return (e / es).astype(np.float32)


def with_humidity(arrays: dict[str, np.ndarray], humidity: str) -> dict[str, np.ndarray]:
    if humidity == "q":
        return arrays
    out = {k: v for k, v in arrays.items() if group_of(k) != "q"}
    for name in [k for k in arrays if group_of(k) == "q"]:
        level = name.split("_", 1)[1]
        out[f"rh_{level}"] = relative_humidity(arrays[name], arrays[f"t_{level}"], float(level))
    return out


def load_fields(pred_path: Path, tgt_path: Path, var_names, ref_grid, sel, domain) -> Fields:
    pred_ds = sa.load_predictor(pred_path)
    y_dim, x_dim = sa._spatial_dims(pred_ds)
    lat, lon = sa._latlon_grid(pred_ds)
    if not sa._same_latlon(lat, lon, *ref_grid["latlon"]):
        # Put the predictors on the perfect training grid (bilinear on 1-D axes).
        pred_ds = pred_ds.interp(
            {y_dim: ref_grid["y"], x_dim: ref_grid["x"]}, method="linear",
            kwargs={"fill_value": "extrapolate"},
        )
        print(f"    regridded {pred_path.name} onto the training predictor grid", flush=True)
    target_pr = sa.open_target(tgt_path, "pr", domain)
    target_tas = sa.open_target(tgt_path, "tasmax", domain)
    pred_ds, target_pr = sa.align_time(pred_ds, target_pr)
    pred_ds, target_tas = sa.align_time(pred_ds, target_tas)
    pred_ds, target_pr = sa.align_time(pred_ds, target_pr)
    arrays = {
        n: np.asarray(pred_ds[n].transpose("time", y_dim, x_dim).values, dtype=np.float32)
        for n in var_names
    }
    # A few GCM values are missing at 850 hPa over high SA terrain (level below
    # ground). Fill them with the grid point's monthly mean of the same period,
    # so one gap does not blank every PC score or a whole harmonised grid point.
    months = pred_ds["time"].dt.month.values
    for n, arr in arrays.items():
        bad = ~np.isfinite(arr)
        if np.any(bad):
            clim = np.stack([np.nanmean(arr[months == m], axis=0) for m in range(1, 13)])
            arr[bad] = clim[months - 1][bad]
            print(f"    {pred_path.name} {n}: filled {int(bad.sum())} missing values", flush=True)

    def _sub(da: xr.DataArray) -> np.ndarray:
        t_y, t_x = sa._spatial_dims(da)
        vals = np.asarray(da.transpose("time", t_y, t_x).values, dtype=np.float32)[(slice(None), *sel)]
        return vals.reshape(vals.shape[0], -1)

    out = Fields(
        arrays=arrays,
        months=pred_ds["time"].dt.month.values,
        years=pred_ds["time"].dt.year.values,
        pr=_sub(target_pr),
        tasmax=_sub(target_tas),
    )
    pred_ds.close()
    return out


def harmonise(fields: Fields, gcm_hist: Fields, ref_hist: Fields) -> Fields:
    """Map GCM predictors onto the reference (perfect 1981–2000) climatology.

    Per grid point and variable: remove the GCM 1981–2000 monthly means, scale
    the anomalies by σ_ref / σ_gcm (std of monthly-centred 1981–2000 anomalies)
    and add the reference monthly means. The GCM change relative to its own
    1981–2000 climate is kept.
    """
    def monthly(f: Fields, name: str):
        arr = f.arrays[name]
        means = np.stack([arr[f.months == m].mean(axis=0) for m in range(1, 13)])
        anom = arr - means[f.months - 1]
        return means, anom.std(axis=0)

    out = {}
    for name, arr in fields.arrays.items():
        m_gcm, s_gcm = monthly(gcm_hist, name)
        m_ref, s_ref = monthly(ref_hist, name)
        scale = np.where(s_gcm > 0, s_ref / np.where(s_gcm > 0, s_gcm, 1.0), 1.0)
        out[name] = ((arr - m_gcm[fields.months - 1]) * scale + m_ref[fields.months - 1]).astype(np.float32)
    return Fields(out, fields.months, fields.years, fields.pr, fields.tasmax)


# ---------------------------------------------------------------------------
# PCA (training only, as transformeR::prinComp + prepareNewData)
# ---------------------------------------------------------------------------
@dataclass
class PCAModel:
    names: list[str]
    mean: dict[str, np.ndarray]  # (py, px)
    std: dict[str, np.ndarray]
    blocks: list[tuple[list[str], np.ndarray]]  # (variables, EOFs (V*G, k))

    def scores(self, arrays: dict[str, np.ndarray]) -> np.ndarray:
        cols = []
        for names, eofs in self.blocks:
            z = np.concatenate(
                [((arrays[n] - self.mean[n]) / self.std[n]).reshape(arrays[n].shape[0], -1) for n in names],
                axis=1,
            )
            cols.append(z.astype(np.float64) @ eofs)
        return np.concatenate(cols, axis=1)

    def feature_groups(self) -> list[str]:
        out = []
        for names, eofs in self.blocks:
            out.extend([group_of(names[0]) if len(names) == 1 else "pc"] * eofs.shape[1])
        return out


def fit_pca(arrays: dict[str, np.ndarray], names: list[str], combined: bool) -> PCAModel:
    mean = {n: arrays[n].mean(axis=0) for n in names}
    std = {n: np.where(arrays[n].std(axis=0) > 0, arrays[n].std(axis=0), 1.0) for n in names}
    groups = [names] if combined else [[n] for n in names]
    blocks = []
    for block in groups:
        z = np.concatenate(
            [((arrays[n] - mean[n]) / std[n]).reshape(arrays[n].shape[0], -1) for n in block], axis=1,
        ).astype(np.float64)
        cov = z.T @ z / z.shape[0]
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        frac = np.cumsum(evals) / evals.sum()
        k = int(np.searchsorted(frac, V_EXP) + 1)
        blocks.append((block, evecs[:, :k]))
    return PCAModel(names, mean, std, blocks)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def local_design(arrays, names, iy, ix, n_nodes) -> np.ndarray:
    parts = [arrays[n][:, iy[:, :n_nodes], ix[:, :n_nodes]] for n in names]  # (T, L, k)
    stacked = np.stack(parts, axis=2)
    return stacked.reshape(stacked.shape[0], stacked.shape[1], -1)


def build(variant: Variant, arrays, names, iy, ix, pca: PCAModel | None, n_loc: int) -> np.ndarray:
    if variant.features == "local4":
        return local_design(arrays, names, iy, ix, 4)
    if variant.features == "local1":
        return local_design(arrays, names, iy, ix, 1)
    pcs = pca.scores(arrays).astype(np.float32)  # (T, k)
    pcs = np.broadcast_to(pcs[:, None, :], (pcs.shape[0], n_loc, pcs.shape[1]))
    if variant.features in ("pcs_combined", "pcs_separate"):
        return pcs
    if variant.features == "pcs_combined+local1":
        return np.concatenate([pcs, local_design(arrays, names, iy, ix, 1)], axis=2)
    raise ValueError(variant.features)


def feature_labels(variant: Variant, names, pca: PCAModel | None) -> list[str]:
    local4 = [group_of(n) for n in names for _ in range(4)]
    local1 = [group_of(n) for n in names]
    if variant.features == "local4":
        return local4
    if variant.features == "local1":
        return local1
    if variant.features == "pcs_combined+local1":
        return pca.feature_groups() + local1
    return pca.feature_groups()


def delta_by_group(variant, names, pca, iy, ix, hist: dict, fut: dict, n_loc: int) -> dict[str, np.ndarray]:
    """Change of every feature (fut − hist mean), split into predictor groups.

    Returns group -> (L, n_features). For PCs, ΔPC_k = Σ_j E_jk Δz_j is split
    by the group of variable j, so the groups add up to the full change.
    """
    groups = sorted({group_of(n) for n in names})
    mean_h = {n: hist[n].mean(axis=0) for n in names}
    mean_f = {n: fut[n].mean(axis=0) for n in names}
    out = {}
    for g in groups:
        parts = []
        if variant.features.startswith("pcs"):
            for block, eofs in pca.blocks:
                dz = np.concatenate([
                    ((mean_f[n] - mean_h[n]) / pca.std[n]).ravel() if group_of(n) == g
                    else np.zeros(mean_h[n].size)
                    for n in block
                ])
                parts.append(np.broadcast_to(dz @ eofs, (n_loc, eofs.shape[1])))
        if variant.features in ("local4", "local1", "pcs_combined+local1"):
            k = 4 if variant.features == "local4" else 1
            d = []
            for n in names:
                dn = (mean_f[n] - mean_h[n])[iy[:, :k], ix[:, :k]]
                d.append(dn if group_of(n) == g else np.zeros_like(dn))
            parts.append(np.concatenate(d, axis=1))
        out[g] = np.concatenate(parts, axis=1)
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def standardiser(x_train: np.ndarray):
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return lambda x: ((x - mean) / std).astype(np.float32)


def ridge_fit_predict(variant, x_train, y_train, x_apply: dict) -> dict:
    if variant.standardise:
        scale = standardiser(x_train)
        x_train = scale(x_train)
        x_apply = {k: scale(v) for k, v in x_apply.items()}
    icept, beta = sa.fit_ridge_batch(np.asarray(x_train), np.asarray(y_train, dtype=np.float32))
    return {
        k: icept[None, :] + np.einsum("tlp,lp->tl", np.asarray(v, dtype=np.float64), beta)
        for k, v in x_apply.items()
    }, beta


def spearman_mean(pred: np.ndarray, obs: np.ndarray) -> float:
    ok = np.all(np.isfinite(pred), axis=0) & np.all(np.isfinite(obs), axis=0)
    if not np.any(ok):
        return float("nan")
    rp = rankdata(pred[:, ok], axis=0)
    ro = rankdata(obs[:, ok], axis=0)
    rp -= rp.mean(axis=0)
    ro -= ro.mean(axis=0)
    r = (rp * ro).sum(axis=0) / np.sqrt((rp ** 2).sum(axis=0) * (ro ** 2).sum(axis=0))
    return float(np.nanmean(r))


def tas_indices(series: np.ndarray, years: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "mean": np.nanmean(series, axis=0),
        "txx": np.nanmean(np.stack([np.nanmax(series[years == y], axis=0) for y in np.unique(years)]), axis=0),
    }


# ---------------------------------------------------------------------------
# Domain run
# ---------------------------------------------------------------------------
def run_domain(domain, data_root, mlbench, stride, batch, variants):
    t0 = time.time()
    train_pred, train_tgt, _ = sa.resolve_train_predictors(data_root, mlbench, domain, "perfect")
    spatial = sa.open_target(train_tgt, "pr", domain).isel(time=0, drop=True)
    sel = (slice(None, None, stride), slice(None, None, stride))
    land = cc.land_mask_for_field(spatial, domain)[sel].ravel()

    probe = sa.load_predictor(train_pred)
    p_y, p_x = sa._spatial_dims(probe)
    names = list(sa.select_predictor_vars(probe, p_y, p_x))
    ref_grid = {"latlon": sa._latlon_grid(probe), "y": probe[p_y], "x": probe[p_x]}
    neighbours, _ = sa._build_neighbours(probe, spatial, K)
    probe.close()
    iy = neighbours[0][sel].reshape(-1, K)
    ix = neighbours[1][sel].reshape(-1, K)
    n_loc = iy.shape[0]

    raw = {"train": load_fields(train_pred, train_tgt, names, ref_grid, sel, domain)}
    for period in ("historical", "end_century"):
        tgt = cc.truth_path(data_root, domain, period)
        for cond in ("perfect", "imperfect"):
            path = sa.test_predictor_path(data_root, domain, period, cond)
            raw[(period, cond)] = load_fields(path, tgt, names, ref_grid, sel, domain)
    print(f"[{domain}] fields loaded ({time.time() - t0:.0f}s), cells={n_loc}", flush=True)

    rows, attrib = [], []
    # RCM reference.
    rcm = {}
    for period in ("historical", "end_century"):
        f = raw[(period, "perfect")]
        rcm[("pr", period)] = gd.indices(f.pr.astype(np.float64), f.years, wet_threshold=pr_glm.WET_THRESHOLD_MM)
        rcm[("tasmax", period)] = tas_indices(f.tasmax.astype(np.float64), f.years)
    for m in PR_METRICS:
        rows.append(dict(domain=domain, variant="RCM", target="pr", condition="", metric=m,
                         signal=gd.rel_change(rcm[("pr", "historical")][m], rcm[("pr", "end_century")][m], gd.FLOOR[m]),
                         hist_bias=0.0, skill_hist=1.0, n_features=0))
    for m in TAS_METRICS:
        d = rcm[("tasmax", "end_century")][m] - rcm[("tasmax", "historical")][m]
        rows.append(dict(domain=domain, variant="RCM", target="tasmax", condition="", metric=m,
                         signal=float(np.nanmean(d[land])), hist_bias=0.0, skill_hist=1.0, n_features=0))

    by_humidity = {}
    for humidity in sorted({v.humidity for v in variants}):
        conv = {k: with_humidity(f.arrays, humidity) for k, f in raw.items()}
        fields = {k: Fields(conv[k], f.months, f.years, f.pr, f.tasmax) for k, f in raw.items()}
        hum_names = list(conv["train"])
        for period in ("historical", "end_century"):
            fields[(period, "imperfect_harm")] = harmonise(
                fields[(period, "imperfect")], fields[("historical", "imperfect")],
                fields[("historical", "perfect")],
            )
        check = max(
            float(np.max(np.abs(
                np.stack([fields[("historical", "imperfect_harm")].arrays[n][fields[("historical", "imperfect_harm")].months == m].mean(axis=0) for m in range(1, 13)])
                - np.stack([fields[("historical", "perfect")].arrays[n][fields[("historical", "perfect")].months == m].mean(axis=0) for m in range(1, 13)])
            ) / (fields[("historical", "perfect")].arrays[n].std() + 1e-12)))
            for n in hum_names
        )
        print(f"[{domain}] humidity={humidity}: harmonised monthly-mean check max |Δ|/σ = {check:.2e}", flush=True)
        if humidity == "rh":
            rh = np.concatenate([fields["train"].arrays[n].ravel() for n in hum_names if n.startswith("rh")])
            print(f"[{domain}] RH train: p01={np.percentile(rh, 1):.3f} p50={np.median(rh):.3f} "
                  f"p99={np.percentile(rh, 99):.3f}", flush=True)
        pcas = {}
        for combined in (True, False):
            pca = fit_pca(fields["train"].arrays, hum_names, combined)
            pcas[combined] = pca
            print(f"[{domain}] humidity={humidity} PCA {'combined' if combined else 'separate'}: "
                  f"{sum(e.shape[1] for _, e in pca.blocks)} PCs ({V_EXP:.0%} variance per block)", flush=True)
        by_humidity[humidity] = (fields, hum_names, pcas)

    for variant in variants:
        fields, hum_names, pcas = by_humidity[variant.humidity]
        pca = pcas[variant.features != "pcs_separate"] if variant.features.startswith("pcs") else None
        design = lambda key: build(variant, fields[key].arrays, hum_names, iy, ix, pca, n_loc)  # noqa: E731
        x_train = design("train")
        n_feat = x_train.shape[2]
        keys = [(p, c) for p in ("historical", "end_century") for c in ("perfect", "imperfect", "imperfect_harm")]
        cond_name = {"perfect": "perfect", "imperfect": "imperfect_raw", "imperfect_harm": "imperfect_harm"}

        if variant.target == "pr":
            fit = gd.fit_batches(x_train, fields["train"].pr, np.arange(n_feat), sa.LAMBDA_SCALE, batch)
            preds = {k: gd.predict(design(k), np.arange(n_feat), fit, batch) for k in keys}
            for c in ("perfect", "imperfect", "imperfect_harm"):
                h = preds[("historical", c)][0]
                e = preds[("end_century", c)][0]
                ih = gd.indices(h, fields[("historical", c)].years, wet_threshold=1e-9)
                ie = gd.indices(e, fields[("end_century", c)].years, wet_threshold=1e-9)
                skill = spearman_mean(h, fields[("historical", c)].pr)
                for m in PR_METRICS:
                    rows.append(dict(
                        domain=domain, variant=variant.name, target="pr", condition=cond_name[c], metric=m,
                        signal=gd.rel_change(ih[m], ie[m], gd.FLOOR[m]),
                        hist_bias=gd.rel_change(rcm[("pr", "historical")][m], ih[m], gd.FLOOR[m]),
                        skill_hist=skill, n_features=n_feat,
                    ))
            betas = {"occurrence_logit": fit["occ_beta"], "amount_log": fit["amt_beta"]}
        else:
            preds_t, beta = ridge_fit_predict(variant, x_train, fields["train"].tasmax,
                                              {k: design(k) for k in keys})
            for c in ("perfect", "imperfect", "imperfect_harm"):
                h = preds_t[("historical", c)]
                e = preds_t[("end_century", c)]
                ih = tas_indices(h, fields[("historical", c)].years)
                ie = tas_indices(e, fields[("end_century", c)].years)
                obs = fields[("historical", c)].tasmax
                r = np.nanmean([np.corrcoef(h[:, i], obs[:, i])[0, 1] for i in np.flatnonzero(land)])
                for m in TAS_METRICS:
                    rows.append(dict(
                        domain=domain, variant=variant.name, target="tasmax", condition=cond_name[c], metric=m,
                        signal=float(np.nanmean((ie[m] - ih[m])[land])),
                        hist_bias=float(np.nanmean((ih[m] - rcm[("tasmax", "historical")][m])[land])),
                        skill_hist=float(r), n_features=n_feat,
                    ))
            betas = None  # ridge coefficients are on standardised features when standardise=True

        if betas is not None:
            for c in ("perfect", "imperfect", "imperfect_harm"):
                deltas = delta_by_group(variant, hum_names, pca, iy, ix,
                                        fields[("historical", c)].arrays, fields[("end_century", c)].arrays, n_loc)
                for model, beta in betas.items():
                    for g, dx in deltas.items():
                        attrib.append(dict(domain=domain, variant=variant.name, condition=cond_name[c],
                                           model=model, group=g,
                                           delta_eta=float(np.nanmean(np.nansum(beta * dx, axis=1)))))
        print(f"[{domain}] {variant.name}: {n_feat} features ({time.time() - t0:.0f}s)", flush=True)
    return rows, attrib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", choices=cc.DOMAINS, default=list(cc.DOMAINS))
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--variants", nargs="+", default=[v.name for v in VARIANTS])
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_predictors")
    args = parser.parse_args()
    data_root, _s, _c = cc.default_paths()
    mlbench = cc.default_mlbenchmark_path()
    variants = tuple(v for v in VARIANTS if v.name in set(args.variants))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for domain in args.domains:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            rows, attrib = run_domain(domain, data_root, mlbench, args.stride, args.batch, variants)
        gd.write_csv(args.out_dir / f"signals_{domain.lower()}.csv", rows)
        gd.write_csv(args.out_dir / f"attribution_{domain.lower()}.csv", attrib)
        print(f"Wrote {domain}", flush=True)


if __name__ == "__main__":
    main()
