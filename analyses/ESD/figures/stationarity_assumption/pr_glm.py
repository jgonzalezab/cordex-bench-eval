#!/usr/bin/env python3
"""Bernoulli–Gamma GLM for daily precipitation (VALUE / downscaleR style).

Two penalised GLMs per grid cell:

- occurrence: Bernoulli, logit link, wet day = precipitation >= 1 mm/day
- amount: Gamma, log link, fitted on wet days only

Deterministic prediction follows downscaleR ``simulate=FALSE`` (the VALUE
GLM-DET implementation in that package): the occurrence probability is turned
into 0/1 with a climatological cutoff, and the amount is the Gamma mean.
``METHODS.md`` records the formulae.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

WET_THRESHOLD_MM = 1.0
MAX_IRLS = 50
IRLS_TOL = 1e-6
# Numerical guard inside IRLS only. Predictions are not clipped.
ETA_CLIP = 30.0
MIN_WEIGHT = 1e-12


@dataclass
class GlmBatchResult:
    """Native-unit coefficients. Failed cells are NaN."""

    occ_intercept: np.ndarray  # (L,)
    occ_beta: np.ndarray  # (L, P)
    amt_intercept: np.ndarray
    amt_beta: np.ndarray
    phi: np.ndarray  # (L,) Pearson dispersion of the amount model
    cutoff: np.ndarray  # (L,) occurrence probability cutoff
    n_occ_skipped: int
    n_amt_skipped: int
    n_occ_unconverged: int
    n_amt_unconverged: int
    median_cond_occ: float
    median_cond_amt: float
    median_abs_wet_freq_error: float


def expit(eta: np.ndarray) -> np.ndarray:
    """Stable logistic sigmoid."""
    eta = np.asarray(eta, dtype=np.float64)
    out = np.empty(eta.shape, dtype=np.float64)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_eta = np.exp(eta[~pos])
    out[~pos] = exp_eta / (1.0 + exp_eta)
    return out


def _standardise(xv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-standardise rows. Constant columns become zeros."""
    x_mean = xv.mean(axis=0)
    x_std = xv.std(axis=0)
    degenerate = ~np.isfinite(x_std) | (x_std < 1e-8)
    x_std_safe = np.where(degenerate, 1.0, x_std)
    xs = (xv - x_mean) / x_std_safe
    xs[:, degenerate] = 0.0
    return xs, x_mean, x_std_safe, degenerate


def _native_coefficients(
    beta_std: np.ndarray,
    x_mean: np.ndarray,
    x_std_safe: np.ndarray,
    degenerate: np.ndarray,
) -> tuple[float, np.ndarray]:
    slopes = beta_std[1:] / x_std_safe
    slopes = np.where(degenerate, 0.0, slopes)
    intercept = float(beta_std[0] - x_mean @ slopes)
    return intercept, slopes


def _solve_irls(
    xs: np.ndarray,
    y: np.ndarray,
    kind: str,
    lam: float,
) -> tuple[np.ndarray, bool, float]:
    """Penalised IRLS. Returns standardised coefficients (intercept first)."""
    n_obs, n_pred = xs.shape
    design = np.column_stack([np.ones(n_obs), xs])
    beta = np.zeros(n_pred + 1, dtype=np.float64)
    if kind == "binomial":
        rate = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        beta[0] = np.log(rate / (1.0 - rate))
    else:
        beta[0] = np.log(max(float(y.mean()), 1e-6))

    penalty = np.ones(n_pred + 1, dtype=np.float64)
    penalty[0] = 0.0
    diag = np.arange(n_pred + 1)
    converged = False
    gram = None
    for _ in range(MAX_IRLS):
        eta = design @ beta
        if kind == "binomial":
            mu = expit(eta)
            w = np.maximum(mu * (1.0 - mu), MIN_WEIGHT)
            z = eta + (y - mu) / w
        else:
            eta_c = np.clip(eta, -ETA_CLIP, ETA_CLIP)
            mu = np.exp(eta_c)
            w = np.ones(n_obs, dtype=np.float64)
            z = eta_c + (y - mu) / mu
        sw = np.sqrt(w)
        weighted = design * sw[:, None]
        gram = weighted.T @ weighted
        gram[diag, diag] += lam * penalty
        rhs = weighted.T @ (sw * z)
        try:
            new_beta = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            new_beta, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
        delta = float(np.max(np.abs(new_beta - beta)))
        scale = max(1.0, float(np.max(np.abs(new_beta))))
        beta = new_beta
        if delta / scale < IRLS_TOL:
            converged = True
            break
    cond = float(np.linalg.cond(gram)) if gram is not None else float("nan")
    return beta, converged, cond


def _lambda_from_standardised(xs: np.ndarray, lambda_scale: float) -> float:
    if xs.shape[1] == 0:
        return float(lambda_scale)
    diag_mean = float(np.mean(np.sum(xs * xs, axis=0)))
    if np.isfinite(diag_mean) and diag_mean > 0:
        return float(lambda_scale) * diag_mean
    return float(lambda_scale)


def _fit_one(
    xi: np.ndarray,
    yi: np.ndarray,
    *,
    lambda_scale: float,
    min_samples: int,
    collect_cond: bool,
) -> dict:
    """Fit one cell. ``xi`` is (T, P), ``yi`` is (T,) in mm/day."""
    n_pred = xi.shape[1]
    empty = {
        "occ_intercept": np.nan,
        "occ_beta": np.full(n_pred, np.nan),
        "amt_intercept": np.nan,
        "amt_beta": np.full(n_pred, np.nan),
        "phi": np.nan,
        "cutoff": np.nan,
        "occ_skipped": 1,
        "amt_skipped": 1,
        "occ_unconverged": 0,
        "amt_unconverged": 0,
        "cond_occ": np.nan,
        "cond_amt": np.nan,
        "wet_freq_error": np.nan,
    }
    finite = np.isfinite(yi) & np.all(np.isfinite(xi), axis=1)
    if int(finite.sum()) < min_samples:
        return empty
    xv = np.asarray(xi[finite], dtype=np.float64)
    yv = np.asarray(yi[finite], dtype=np.float64)
    y_bin = (yv >= WET_THRESHOLD_MM).astype(np.float64)

    xs, x_mean, x_std, degenerate = _standardise(xv)
    lam = _lambda_from_standardised(xs, lambda_scale)
    beta_std, converged, cond_occ = _solve_irls(xs, y_bin, "binomial", lam)
    occ_intercept, occ_beta = _native_coefficients(beta_std, x_mean, x_std, degenerate)
    p_hat = expit(occ_intercept + xv @ occ_beta)
    obs_wet = float(np.mean(y_bin))
    dry_frac = 1.0 - obs_wet
    cutoff = float(np.quantile(p_hat, dry_frac, method="linear"))
    pred_wet = float(np.mean(p_hat >= cutoff))

    result = dict(empty)
    result.update(
        occ_intercept=occ_intercept,
        occ_beta=occ_beta,
        cutoff=cutoff,
        occ_skipped=0,
        occ_unconverged=0 if converged else 1,
        cond_occ=cond_occ if collect_cond else np.nan,
        wet_freq_error=abs(pred_wet - obs_wet),
    )

    wet = yv >= WET_THRESHOLD_MM
    if int(wet.sum()) < min_samples:
        return result
    xw = xv[wet]
    yw = yv[wet]
    xs_w, mean_w, std_w, deg_w = _standardise(xw)
    lam_w = _lambda_from_standardised(xs_w, lambda_scale)
    beta_w, conv_w, cond_amt = _solve_irls(xs_w, yw, "gamma", lam_w)
    amt_intercept, amt_beta = _native_coefficients(beta_w, mean_w, std_w, deg_w)
    eta = amt_intercept + xw @ amt_beta
    with np.errstate(over="ignore"):
        mu = np.exp(eta)
    df = int(yw.size - (n_pred + 1))
    if df > 0 and np.all(np.isfinite(mu)) and np.all(mu > 0):
        phi = float(np.sum(((yw - mu) / mu) ** 2) / df)
    else:
        phi = float("nan")
    result.update(
        amt_intercept=amt_intercept,
        amt_beta=amt_beta,
        phi=phi,
        amt_skipped=0,
        amt_unconverged=0 if conv_w else 1,
        cond_amt=cond_amt if collect_cond else np.nan,
    )
    return result


def _median(values: list[float]) -> float:
    clean = [v for v in values if np.isfinite(v)]
    if not clean:
        return float("nan")
    return float(np.median(clean))


def _lambda_columns(xs: np.ndarray, row_weight: np.ndarray, lambda_scale: float) -> np.ndarray:
    """``xs`` is (n, L, P); ``row_weight`` is (n, L) and selects the rows in the penalty."""
    weighted_sq = (xs * xs) * row_weight[:, :, None]
    diag_mean = np.mean(np.sum(weighted_sq, axis=0), axis=1)
    lam = np.full(xs.shape[1], float(lambda_scale), dtype=np.float64)
    ok = np.isfinite(diag_mean) & (diag_mean > 0)
    lam[ok] = float(lambda_scale) * diag_mean[ok]
    return lam


def _solve_systems(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a batch of linear systems, splitting if one matrix is singular."""
    try:
        # rhs is (L, m); solve wants (..., m, n).
        return np.linalg.solve(gram, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        if gram.shape[0] == 1:
            coef, *_ = np.linalg.lstsq(gram[0], rhs[0], rcond=None)
            return np.asarray(coef, dtype=np.float64)[None, :]
        mid = gram.shape[0] // 2
        left = _solve_systems(gram[:mid], rhs[:mid])
        right = _solve_systems(gram[mid:], rhs[mid:])
        return np.concatenate([left, right], axis=0)


def _irls_batch(
    xs: np.ndarray,
    y: np.ndarray,
    row_weight: np.ndarray,
    kind: str,
    lam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched penalised IRLS.

    ``xs`` is (n, L, P), ``y`` and ``row_weight`` are (n, L). Rows with
    ``row_weight`` 0 are ignored, which is how the amount model drops dry days
    after standardising on wet days only. Returns standardised coefficients
    (L, P+1), a converged flag (L,), and the final weighted Gram (L, P+1, P+1).
    """
    n_obs, n_loc, n_pred = xs.shape
    design = np.concatenate([np.ones((n_obs, n_loc, 1)), xs], axis=2)
    beta = np.zeros((n_loc, n_pred + 1), dtype=np.float64)
    active = row_weight.sum(axis=0) > 0
    if kind == "binomial":
        rate = np.clip(y.mean(axis=0), 1e-4, 1.0 - 1e-4)
        beta[:, 0] = np.log(rate / (1.0 - rate))
    else:
        weight_sum = np.maximum(row_weight.sum(axis=0), 1.0)
        y_mean = (y * row_weight).sum(axis=0) / weight_sum
        beta[:, 0] = np.log(np.maximum(y_mean, 1e-6))

    penalty_idx = np.arange(1, n_pred + 1)
    gram = np.zeros((n_loc, n_pred + 1, n_pred + 1), dtype=np.float64)
    converged = np.zeros(n_loc, dtype=bool)
    for _ in range(MAX_IRLS):
        if not np.any(active):
            break
        eta = np.einsum("nlp,lp->nl", design, beta, optimize=True)
        if kind == "binomial":
            mu = expit(eta)
            w = np.maximum(mu * (1.0 - mu), MIN_WEIGHT) * row_weight
            z = eta + (y - mu) / np.maximum(w, MIN_WEIGHT)
        else:
            eta_c = np.clip(eta, -ETA_CLIP, ETA_CLIP)
            mu = np.exp(eta_c)
            w = row_weight
            z = np.zeros_like(eta_c)
            wet = row_weight > 0
            z[wet] = eta_c[wet] + (y[wet] - mu[wet]) / mu[wet]
        sw = np.sqrt(np.maximum(w, 0.0))
        weighted = design * sw[:, :, None]
        gram = np.einsum("nli,nlj->lij", weighted, weighted, optimize=True)
        gram[:, penalty_idx, penalty_idx] += lam[:, None]
        rhs = np.einsum("nli,nl->li", weighted, sw * z, optimize=True)
        new_beta = _solve_systems(gram, rhs)
        delta = np.max(np.abs(new_beta - beta), axis=1)
        scale = np.maximum(1.0, np.max(np.abs(new_beta), axis=1))
        step = active & np.isfinite(delta) & np.isfinite(scale) & (scale > 0)
        beta[step] = new_beta[step]
        newly_done = np.zeros(n_loc, dtype=bool)
        newly_done[step] = (delta[step] / scale[step]) < IRLS_TOL
        converged[newly_done] = True
        active = step & ~newly_done
    return beta, converged, gram


def _native_batch(
    beta_std: np.ndarray,
    x_mean: np.ndarray,
    x_std_safe: np.ndarray,
    degenerate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    slopes = beta_std[:, 1:] / x_std_safe
    slopes = np.where(degenerate, 0.0, slopes)
    intercept = beta_std[:, 0] - np.sum(x_mean * slopes, axis=1)
    return intercept, slopes


def _standardise_weighted(
    xv: np.ndarray,
    row_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardise columns using rows with positive weight. ``xv`` is (n, L, P)."""
    weight = row_weight[:, :, None]
    count = np.maximum(row_weight.sum(axis=0), 1.0)
    x_mean = np.sum(xv * weight, axis=0) / count[:, None]
    centered = xv - x_mean
    var = np.sum((centered * centered) * weight, axis=0) / count[:, None]
    x_std = np.sqrt(np.maximum(var, 0.0))
    degenerate = ~np.isfinite(x_std) | (x_std < 1e-8) | (row_weight.sum(axis=0)[:, None] <= 0)
    x_std_safe = np.where(degenerate, 1.0, x_std)
    xs = centered / x_std_safe
    xs = np.where(degenerate[None, :, :], 0.0, xs)
    return xs, x_mean, x_std_safe, degenerate


def _fit_complete_batch(
    x: np.ndarray,
    y: np.ndarray,
    *,
    lambda_scale: float,
    min_samples: int,
    cond_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit cells whose rows are all finite. ``x`` is (n, L, P), ``y`` is (n, L)."""
    n_obs, n_loc, n_pred = x.shape
    y64 = np.asarray(y, dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    y_bin = (y64 >= WET_THRESHOLD_MM).astype(np.float64)
    ones = np.ones((n_obs, n_loc), dtype=np.float64)
    occ_intercept = np.full(n_loc, np.nan, dtype=np.float64)
    occ_beta = np.full((n_loc, n_pred), np.nan, dtype=np.float64)
    amt_intercept = np.full(n_loc, np.nan, dtype=np.float64)
    amt_beta = np.full((n_loc, n_pred), np.nan, dtype=np.float64)
    phi = np.full(n_loc, np.nan, dtype=np.float64)
    cutoff = np.full(n_loc, np.nan, dtype=np.float64)
    occ_skipped = np.ones(n_loc, dtype=np.int64)
    amt_skipped = np.ones(n_loc, dtype=np.int64)
    occ_unconverged = np.zeros(n_loc, dtype=np.int64)
    amt_unconverged = np.zeros(n_loc, dtype=np.int64)
    cond_occ = np.full(n_loc, np.nan, dtype=np.float64)
    cond_amt = np.full(n_loc, np.nan, dtype=np.float64)
    wet_err = np.full(n_loc, np.nan, dtype=np.float64)

    if n_obs >= min_samples and n_loc:
        xs, x_mean, x_std, degenerate = _standardise_weighted(x64, ones)
        lam = _lambda_columns(xs, ones, lambda_scale)
        beta_std, converged, gram = _irls_batch(xs, y_bin, ones, "binomial", lam)
        occ_intercept, occ_beta = _native_batch(beta_std, x_mean, x_std, degenerate)
        p_hat = expit(occ_intercept + np.einsum("nlp,lp->nl", x64, occ_beta, optimize=True))
        obs_wet = y_bin.mean(axis=0)
        for loc in range(n_loc):
            cutoff[loc] = float(np.quantile(p_hat[:, loc], 1.0 - obs_wet[loc], method="linear"))
        pred_wet = np.mean(p_hat >= cutoff, axis=0)
        wet_err = np.abs(pred_wet - obs_wet)
        occ_skipped[:] = 0
        occ_unconverged = (~converged).astype(np.int64)
        if np.any(cond_mask):
            cond_occ[cond_mask] = [float(np.linalg.cond(gram[i])) for i in np.flatnonzero(cond_mask)]

    wet = y64 >= WET_THRESHOLD_MM
    n_wet = wet.sum(axis=0)
    enough = n_wet >= min_samples
    if np.any(enough):
        idx = np.flatnonzero(enough)
        wet_i = wet[:, idx]
        wet_weight = wet_i.astype(np.float64)
        x_i = x64[:, idx, :]
        y_i = y64[:, idx]
        # Standardise on wet days, then give dry days zero weight in the IRLS.
        xs_w, mean_w, std_w, deg_w = _standardise_weighted(x_i, wet_weight)
        lam_w = _lambda_columns(xs_w, wet_weight, lambda_scale)
        beta_w, conv_w, gram_w = _irls_batch(xs_w, y_i, wet_weight, "gamma", lam_w)
        icept_i, beta_i = _native_batch(beta_w, mean_w, std_w, deg_w)
        eta = icept_i + np.einsum("nlp,lp->nl", x_i, beta_i, optimize=True)
        with np.errstate(over="ignore", invalid="ignore"):
            mu = np.exp(eta)
        df = n_wet[idx].astype(np.float64) - (n_pred + 1)
        resid = np.zeros_like(y_i)
        usable = wet_i & np.isfinite(mu) & (mu > 0)
        resid[usable] = ((y_i[usable] - mu[usable]) / mu[usable]) ** 2
        phi_hat = resid.sum(axis=0) / df
        phi_ok = (df > 0) & np.all(usable == wet_i, axis=0) & np.isfinite(phi_hat)
        phi[idx] = np.where(phi_ok, phi_hat, np.nan)
        finite_fit = np.isfinite(icept_i) & np.all(np.isfinite(beta_i), axis=1)
        amt_intercept[idx[finite_fit]] = icept_i[finite_fit]
        amt_beta[idx[finite_fit]] = beta_i[finite_fit]
        amt_skipped[idx[finite_fit]] = 0
        amt_unconverged[idx[finite_fit & ~conv_w]] = 1
        cond_i = cond_mask[idx]
        if np.any(cond_i & finite_fit):
            picked = np.flatnonzero(cond_i & finite_fit)
            cond_amt[idx[picked]] = [float(np.linalg.cond(gram_w[i])) for i in picked]

    return {
        "occ_intercept": occ_intercept,
        "occ_beta": occ_beta,
        "amt_intercept": amt_intercept,
        "amt_beta": amt_beta,
        "phi": phi,
        "cutoff": cutoff,
        "occ_skipped": occ_skipped,
        "amt_skipped": amt_skipped,
        "occ_unconverged": occ_unconverged,
        "amt_unconverged": amt_unconverged,
        "cond_occ": cond_occ,
        "cond_amt": cond_amt,
        "wet_freq_error": wet_err,
    }


def _store_fit(loc: int, item: dict, into: dict) -> None:
    into["occ_intercept"][loc] = item["occ_intercept"]
    into["occ_beta"][loc] = item["occ_beta"]
    into["amt_intercept"][loc] = item["amt_intercept"]
    into["amt_beta"][loc] = item["amt_beta"]
    into["phi"][loc] = item["phi"]
    into["cutoff"][loc] = item["cutoff"]
    into["occ_skipped"][loc] = item["occ_skipped"]
    into["amt_skipped"][loc] = item["amt_skipped"]
    into["occ_unconverged"][loc] = item["occ_unconverged"]
    into["amt_unconverged"][loc] = item["amt_unconverged"]
    into["cond_occ"][loc] = item["cond_occ"]
    into["cond_amt"][loc] = item["cond_amt"]
    into["wet_freq_error"][loc] = item["wet_freq_error"]


def fit_glm_batch(
    x: np.ndarray,
    y: np.ndarray,
    *,
    lambda_scale: float,
    min_samples_pad: int,
    n_jobs: int = 1,
    collect_cond_every: int = 20,
) -> GlmBatchResult:
    """Fit every location.

    ``x`` is (T, L, P) and ``y`` is (T, L), precipitation in mm/day.
    Cells with no missing rows are solved together. Cells with gaps fall
    back to the same per-cell IRLS.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    usable = np.isfinite(y) & np.all(np.isfinite(x), axis=2)
    drop_time = ~usable.any(axis=1)
    if np.any(drop_time) and not np.all(drop_time):
        x = x[~drop_time]
        y = y[~drop_time]
        usable = usable[~drop_time]
    _, n_loc, n_pred = x.shape
    min_samples = n_pred + min_samples_pad
    into = {
        "occ_intercept": np.full(n_loc, np.nan, dtype=np.float64),
        "occ_beta": np.full((n_loc, n_pred), np.nan, dtype=np.float64),
        "amt_intercept": np.full(n_loc, np.nan, dtype=np.float64),
        "amt_beta": np.full((n_loc, n_pred), np.nan, dtype=np.float64),
        "phi": np.full(n_loc, np.nan, dtype=np.float64),
        "cutoff": np.full(n_loc, np.nan, dtype=np.float64),
        "occ_skipped": np.ones(n_loc, dtype=np.int64),
        "amt_skipped": np.ones(n_loc, dtype=np.int64),
        "occ_unconverged": np.zeros(n_loc, dtype=np.int64),
        "amt_unconverged": np.zeros(n_loc, dtype=np.int64),
        "cond_occ": np.full(n_loc, np.nan, dtype=np.float64),
        "cond_amt": np.full(n_loc, np.nan, dtype=np.float64),
        "wet_freq_error": np.full(n_loc, np.nan, dtype=np.float64),
    }
    complete = usable.all(axis=0) if n_loc else np.zeros(0, dtype=bool)
    if np.any(complete):
        idx = np.flatnonzero(complete)
        cond_mask = np.zeros(idx.size, dtype=bool)
        if collect_cond_every > 0:
            cond_mask = (idx % collect_cond_every) == 0
        batched = _fit_complete_batch(
            x[:, idx, :], y[:, idx],
            lambda_scale=lambda_scale,
            min_samples=min_samples,
            cond_mask=cond_mask,
        )
        for key, values in batched.items():
            into[key][idx] = values

    dirty = np.flatnonzero(~complete)

    def solve_loc(loc: int) -> tuple[int, dict]:
        item = _fit_one(
            x[:, loc, :], y[:, loc],
            lambda_scale=lambda_scale,
            min_samples=min_samples,
            collect_cond=(collect_cond_every > 0 and loc % collect_cond_every == 0),
        )
        return loc, item

    if dirty.size:
        if n_jobs <= 1 or dirty.size == 1:
            solved = [solve_loc(int(loc)) for loc in dirty]
        else:
            workers = min(int(n_jobs), int(dirty.size))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                solved = list(pool.map(solve_loc, [int(loc) for loc in dirty]))
        for loc, item in solved:
            _store_fit(loc, item, into)

    return GlmBatchResult(
        occ_intercept=into["occ_intercept"],
        occ_beta=into["occ_beta"],
        amt_intercept=into["amt_intercept"],
        amt_beta=into["amt_beta"],
        phi=into["phi"],
        cutoff=into["cutoff"],
        n_occ_skipped=int(into["occ_skipped"].sum()),
        n_amt_skipped=int(into["amt_skipped"].sum()),
        n_occ_unconverged=int(into["occ_unconverged"].sum()),
        n_amt_unconverged=int(into["amt_unconverged"].sum()),
        median_cond_occ=_median(into["cond_occ"].tolist()),
        median_cond_amt=_median(into["cond_amt"].tolist()),
        median_abs_wet_freq_error=_median(into["wet_freq_error"].tolist()),
    )


def predict_glm_batch(
    x: np.ndarray,
    occ_intercept: np.ndarray,
    occ_beta: np.ndarray,
    amt_intercept: np.ndarray,
    amt_beta: np.ndarray,
    cutoff: np.ndarray,
    phi: np.ndarray,
    *,
    simulate: bool = False,
    seed: int = 0,
    loc_ids: np.ndarray | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray, int]:
    """Predict precipitation in mm/day.

    Returns ``(yhat, n_nonfinite)`` with ``yhat`` shaped (T, L).
    ``n_nonfinite`` counts non-finite values on days whose predictors were
    finite and whose cell had a complete coefficient set. Nothing is clipped.
    """
    x64 = np.asarray(x, dtype=np.float64)
    t_len, n_loc, _ = x64.shape
    if loc_ids is None:
        loc_ids = np.arange(n_loc)
    finite_x = np.all(np.isfinite(x64), axis=2)
    eta_p = occ_intercept + np.einsum("tlp,lp->tl", x64, occ_beta, optimize=True)
    eta_a = amt_intercept + np.einsum("tlp,lp->tl", x64, amt_beta, optimize=True)
    p_hat = expit(eta_p)
    with np.errstate(over="ignore"):
        mu = np.exp(eta_a)

    coef_ok = (
        np.isfinite(occ_intercept)
        & np.isfinite(amt_intercept)
        & np.isfinite(cutoff)
        & np.all(np.isfinite(occ_beta), axis=1)
        & np.all(np.isfinite(amt_beta), axis=1)
    )

    if not simulate:
        # mu is allowed to be non-finite under extrapolation; it is not clipped.
        valid = finite_x & coef_ok & np.isfinite(p_hat)
        wet = p_hat >= cutoff
        yhat = np.where(valid, np.where(wet, mu, 0.0), np.nan)
    else:
        yhat = np.full((t_len, n_loc), np.nan, dtype=np.float64)

        def draw_loc(loc: int) -> np.ndarray:
            column = np.full(t_len, np.nan, dtype=np.float64)
            if not coef_ok[loc] or not np.isfinite(phi[loc]) or phi[loc] <= 0:
                return column
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), int(loc_ids[loc])]),
            )
            ok = finite_x[:, loc] & np.isfinite(p_hat[:, loc]) & np.isfinite(mu[:, loc])
            if not np.any(ok):
                return column
            uniforms = rng.random(t_len)
            column = np.where(ok, 0.0, np.nan)
            wet = ok & (uniforms < p_hat[:, loc])
            if np.any(wet):
                shape = 1.0 / float(phi[loc])
                scale = float(phi[loc]) * mu[wet, loc]
                good = np.isfinite(scale) & (scale > 0) & np.isfinite(shape) & (shape > 0)
                draws = np.full(int(wet.sum()), np.nan, dtype=np.float64)
                if np.any(good):
                    draws[good] = rng.gamma(shape, scale[good])
                column[wet] = draws
            return column

        if n_jobs <= 1 or n_loc <= 1:
            columns = [draw_loc(loc) for loc in range(n_loc)]
        else:
            workers = min(int(n_jobs), n_loc)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                columns = list(pool.map(draw_loc, range(n_loc)))
        for loc, column in enumerate(columns):
            yhat[:, loc] = column

    attempted = finite_x & coef_ok
    n_nonfinite = int(np.sum(attempted & ~np.isfinite(yhat)))
    return yhat.astype(np.float32), n_nonfinite


def lambda_sensitivity(
    x: np.ndarray,
    y: np.ndarray,
    *,
    lambda_scale: float,
    min_samples_pad: int,
    factor: float = 10.0,
    n_cells: int = 16,
) -> tuple[float, float]:
    """Median relative slope change when the penalty is multiplied by ``factor``.

    Returns ``(occurrence, amount)``. Used as a collinearity diagnostic; it does
    not enter the oracle.
    """
    n_loc = x.shape[1]
    take = min(n_cells, n_loc)
    base = fit_glm_batch(
        x[:, :take, :], y[:, :take],
        lambda_scale=lambda_scale,
        min_samples_pad=min_samples_pad,
        n_jobs=1,
        collect_cond_every=0,
    )
    alt = fit_glm_batch(
        x[:, :take, :], y[:, :take],
        lambda_scale=lambda_scale * factor,
        min_samples_pad=min_samples_pad,
        n_jobs=1,
        collect_cond_every=0,
    )

    def _rel(a: np.ndarray, b: np.ndarray) -> float:
        mask = np.isfinite(a) & np.isfinite(b)
        if not np.any(mask):
            return float("nan")
        denom = float(np.linalg.norm(a[mask]))
        if denom == 0:
            return float("nan")
        return float(np.linalg.norm(a[mask] - b[mask]) / denom)

    return _rel(base.occ_beta, alt.occ_beta), _rel(base.amt_beta, alt.amt_beta)


def self_check() -> None:
    """Synthetic recovery check. Does not read project data."""
    rng = np.random.default_rng(0)
    t_len, n_loc, n_pred = 900, 6, 3
    x = rng.normal(size=(t_len, n_loc, n_pred))
    eta = -0.4 + 1.3 * x[:, :, 0]
    wet_prob = 1.0 / (1.0 + np.exp(-eta))
    wet = rng.random((t_len, n_loc)) < wet_prob
    mu = np.exp(0.8 + 0.5 * x[:, :, 1])
    amount = rng.gamma(2.0, mu / 2.0)
    y = np.where(wet, np.maximum(amount, WET_THRESHOLD_MM), 0.0)

    fit = fit_glm_batch(
        x, y, lambda_scale=1e-4, min_samples_pad=2, n_jobs=2, collect_cond_every=1,
    )
    if fit.n_occ_skipped or fit.n_amt_skipped:
        raise AssertionError(f"skipped cells: occ={fit.n_occ_skipped} amt={fit.n_amt_skipped}")
    if not np.all(np.isfinite(fit.occ_intercept)) or not np.all(np.isfinite(fit.amt_intercept)):
        raise AssertionError("non-finite intercepts on a well-posed synthetic sample")
    reference = _fit_one(
        x[:, 0, :], y[:, 0], lambda_scale=1e-4, min_samples=n_pred + 2, collect_cond=False,
    )
    if abs(fit.occ_intercept[0] - reference["occ_intercept"]) > 1e-5:
        raise AssertionError(
            f"batched occurrence intercept {fit.occ_intercept[0]} != {reference['occ_intercept']}",
        )
    if np.max(np.abs(fit.occ_beta[0] - reference["occ_beta"])) > 1e-5:
        raise AssertionError("batched occurrence slopes differ from the per-cell fit")
    if abs(fit.amt_intercept[0] - reference["amt_intercept"]) > 1e-5:
        raise AssertionError(
            f"batched amount intercept {fit.amt_intercept[0]} != {reference['amt_intercept']}",
        )
    if np.max(np.abs(fit.amt_beta[0] - reference["amt_beta"])) > 1e-5:
        raise AssertionError("batched amount slopes differ from the per-cell fit")
    if float(np.median(fit.occ_beta[:, 0])) <= 0:
        raise AssertionError("occurrence slope on x0 should be positive")
    if float(np.median(fit.amt_beta[:, 1])) <= 0:
        raise AssertionError("amount slope on x1 should be positive")
    if not np.isfinite(fit.median_abs_wet_freq_error) or fit.median_abs_wet_freq_error > 0.05:
        raise AssertionError(
            f"wet-frequency error {fit.median_abs_wet_freq_error} exceeds 0.05",
        )

    yhat, n_bad = predict_glm_batch(
        x, fit.occ_intercept, fit.occ_beta, fit.amt_intercept, fit.amt_beta,
        fit.cutoff, fit.phi, simulate=False, loc_ids=np.arange(n_loc),
    )
    if n_bad:
        raise AssertionError(f"deterministic predictions have {n_bad} non-finite values")
    if np.nanmin(yhat) < 0:
        raise AssertionError("deterministic precipitation went negative")

    ids = np.arange(n_loc) + 10
    a, _ = predict_glm_batch(
        x, fit.occ_intercept, fit.occ_beta, fit.amt_intercept, fit.amt_beta,
        fit.cutoff, fit.phi, simulate=True, seed=7, loc_ids=ids,
    )
    b, _ = predict_glm_batch(
        x, fit.occ_intercept, fit.occ_beta, fit.amt_intercept, fit.amt_beta,
        fit.cutoff, fit.phi, simulate=True, seed=7, loc_ids=ids,
    )
    if not np.allclose(a, b, equal_nan=True):
        raise AssertionError("stochastic predictions are not reproducible at a fixed seed")
    print(
        "pr_glm self_check OK"
        f"  wet_freq_err={fit.median_abs_wet_freq_error:.4f}"
        f"  cond_occ={fit.median_cond_occ:.2e}"
        f"  cond_amt={fit.median_cond_amt:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    self_check()
