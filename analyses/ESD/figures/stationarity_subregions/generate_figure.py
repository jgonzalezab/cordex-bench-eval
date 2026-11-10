#!/usr/bin/env python3
"""
Precipitation climate-change signal by drying / wetting sub-domain.

Same panels as the precipitation rows of ``stationarity_assumption`` (models,
RCM reference, linear-model diamond; Perfect / Imperfect at mid- and
end-century), but averaged separately over the two sides of a dividing line
per domain (``subregions.py``), so that drying and wetting regions do not
compensate in the domain mean. A top row of maps shows the RCM end-century
Δmean pr and the division.

Inputs:
  - Shared spatial CC caches: ../../cache/spatial/, ../../cache/spatial_members/
  - Linear model: perfect-predictor training fit in
    ../stationarity_assumption/cache/coefficients_{dom}_perfect_<suffix>.nc,
    applied to the perfect and imperfect predictors (no refit).

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"  # analyses/ESD/cache
ROOT = HERE.parents[3]  # cordex-bench-eval repo root
LOCAL_CACHE = HERE / "cache"
SA_DIR = HERE.parent / "stationarity_assumption"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))
sys.path.insert(0, str(HERE))

import cc_lib as cc  # noqa: E402
import subregions as sr  # noqa: E402


def _load_stationarity_module():
    """Import ../stationarity_assumption/generate_figure.py under another name."""
    sys.path.insert(0, str(SA_DIR))  # for its pr_glm import
    spec = importlib.util.spec_from_file_location(
        "stationarity_assumption_figure", SA_DIR / "generate_figure.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sa = _load_stationarity_module()

DOMAINS = cc.DOMAINS
FUTURE_PERIODS = cc.FUTURE_PERIODS
CONDITIONS = cc.CONDITIONS
PR_METRICS = tuple(m for m in cc.METRICS if m.variable == "pr")
APPLY_PERIODS = ("historical",) + FUTURE_PERIODS

SIGNAL_FIELDS = (
    "model", "model_class", "uses_orography", "domain", "subregion",
    "metric", "period", "condition", "signal",
)
REFERENCE_FIELDS = ("domain", "subregion", "metric", "period", "reference")
ORACLE_FIELDS = ("domain", "subregion", "metric", "period", "condition", "signal")
CHECK_FIELDS = ("source", "domain", "metric", "period", "condition", "model",
                "cached", "recomputed", "recomputed_unmasked")


# ---------------------------------------------------------------------------
# Linear model (perfect-predictor fit applied to both predictor sets)
# ---------------------------------------------------------------------------
def oracle_index_path(local_cache: Path, domain: str, condition: str, suffix: str) -> Path:
    return local_cache / f"oracle_pr_index_{domain.lower()}_{condition}_{suffix}.nc"


def compute_oracle_indices(
    data_root: Path,
    domain: str,
    condition: str,
    *,
    suffix: str,
    pr_model: str,
    n_neighbours: int,
    n_jobs: int,
) -> xr.Dataset:
    """pr mean and Rx1day fields for the three periods, one predictor set.

    Mirrors ``apply_perfect_model_domain`` in stationarity_assumption, for
    either condition, and keeps the index fields instead of only area means.
    """
    coef_file = sa.coef_path(sa.LOCAL_CACHE, domain, "perfect", suffix)
    intercepts, betas, phi, cutoff, var_names, spatial = sa.load_perfect_train_fit(
        coef_file, pr_model=pr_model, n_neighbours=n_neighbours, simulate=False,
    )
    y_dim, x_dim = sa._spatial_dims(spatial)
    chunk = sa.chunk_size_for(n_neighbours)
    neighbours = None
    fields: dict[str, xr.DataArray] = {}
    for period in APPLY_PERIODS:
        path = sa.test_predictor_path(data_root, domain, period, condition)
        print(f"  {domain} {condition} {period}: {path.name}", flush=True)
        pred_ds = sa._open_predictors(path, spatial, n_neighbours)
        if int(n_neighbours) == 4 and neighbours is None:
            neighbours, _ref = sa._build_neighbours(pred_ds, spatial, 4)
        yhat = sa.predict_fields(
            pred_ds, intercepts, betas, var_names, y_dim, x_dim, spatial,
            pr_model=pr_model, n_jobs=n_jobs, neighbours=neighbours, chunk=chunk,
            simulate=False, phi=phi, cutoff=cutoff,
        )
        pair = sa._index_pair(yhat["pr"])
        fields[f"{period}_mean"] = pair["mean"]
        fields[f"{period}_extreme"] = pair["extreme"]
        pred_ds.close()
        del yhat
    ds = xr.Dataset(fields)
    ds.attrs.update(domain=domain, condition=condition, suffix=suffix)
    return ds


def ensure_oracle_cache(
    data_root: Path,
    domains: tuple[str, ...],
    local_cache: Path,
    *,
    suffix: str,
    pr_model: str,
    n_neighbours: int,
    n_jobs: int,
    force: bool,
) -> None:
    local_cache.mkdir(parents=True, exist_ok=True)
    for domain in domains:
        for condition in CONDITIONS:
            path = oracle_index_path(local_cache, domain, condition, suffix)
            if path.is_file() and not force:
                print(f"Oracle index cache present: {path.name}", flush=True)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                ds = compute_oracle_indices(
                    data_root, domain, condition, suffix=suffix,
                    pr_model=pr_model, n_neighbours=n_neighbours, n_jobs=n_jobs,
                )
            ds.to_netcdf(path)
            print(f"Wrote {path}", flush=True)


def oracle_signal_fields(
    local_cache: Path, domain: str, condition: str, suffix: str,
) -> dict[tuple[str, str], tuple[xr.DataArray, xr.DataArray]]:
    """(metric, period) -> (hist index, future index) for the linear model."""
    with xr.open_dataset(oracle_index_path(local_cache, domain, condition, suffix)) as ds:
        ds = ds.load()
    out = {}
    for metric in PR_METRICS:
        for period in FUTURE_PERIODS:
            out[(metric.key, period)] = (
                ds[f"historical_{metric.index_kind}"],
                ds[f"{period}_{metric.index_kind}"],
            )
    return out


# ---------------------------------------------------------------------------
# Sub-domain signals
# ---------------------------------------------------------------------------
def _member_region_mean(member_fields: xr.DataArray, mask: np.ndarray) -> float:
    """Mean over members of the sub-domain mean (members padded with NaN skip)."""
    values = [
        sr.region_mean(member_fields.isel(member=i).values, mask)
        for i in range(member_fields.sizes["member"])
    ]
    clean = [v for v in values if np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def collect_signals(
    domains: tuple[str, ...],
    model_meta: dict[str, dict],
    local_cache: Path,
    *,
    suffix: str,
) -> tuple[
    list[dict], list[dict], list[dict], list[dict], dict[tuple[str, str], xr.DataArray],
]:
    """Return (model rows, reference rows, oracle rows, check rows, RCM maps).

    RCM maps are the Δmean pr fields keyed by (domain, period).

    Sub-domain value = mean over the sub-domain cells of the grid-point signal
    field (``cc.cc_signal_field``: cells with historical index ≤ 0.1 are NaN).
    Generative ensembles: per member, then averaged, as ``cc.cc_signal_delta``.
    """
    models = set(model_meta)
    signal_rows: list[dict] = []
    ref_rows: list[dict] = []
    oracle_rows: list[dict] = []
    check_rows: list[dict] = []
    rcm_maps: dict[tuple[str, str], xr.DataArray] = {}

    for domain in domains:
        for metric in PR_METRICS:
            for period in FUTURE_PERIODS:
                entry = cc.read_domain_cache(
                    cc.spatial_cache_path(SHARED_CACHE, domain, metric.key, period),
                )
                members = cc.read_spatial_member_cache(
                    cc.spatial_member_cache_path(SHARED_CACHE, domain, metric.key, period),
                )
                truth = cc._canonicalize_spatial(entry.truth_signal)
                masks = sr.subregion_masks(truth, domain)
                whole = np.ones(truth.shape, dtype=bool)
                if metric.key == "mean_pr":
                    rcm_maps[(domain, period)] = truth
                for name, mask in (*masks.items(), ("domain", whole)):
                    value = sr.region_mean(truth.values, mask)
                    if name == "domain":
                        check_rows.append({
                            "source": "rcm", "domain": domain, "metric": metric.key,
                            "period": period, "condition": "", "model": "RCM",
                            "recomputed": value,
                        })
                        continue
                    ref_rows.append({
                        "domain": domain, "subregion": name, "metric": metric.key,
                        "period": period, "reference": value,
                    })

                for condition in CONDITIONS:
                    pred = entry.pred_perfect if condition == "perfect" else entry.pred_imperfect
                    mem = members[f"pred_{condition}"]
                    mem_models = set(members[f"models_{condition}"])
                    for model in sorted(models):
                        if model in mem_models:
                            field = cc._canonicalize_spatial(mem.sel(model=model, drop=True))
                            region = lambda m: _member_region_mean(field, m)  # noqa: E731
                        elif model in set(str(v) for v in pred["model"].values):
                            field = cc._canonicalize_spatial(pred.sel(model=model, drop=True))
                            region = lambda m: sr.region_mean(field.values, m)  # noqa: E731
                        else:
                            continue
                        meta = model_meta[model]
                        for name, mask in (*masks.items(), ("domain", whole)):
                            value = region(mask)
                            if name == "domain":
                                check_rows.append({
                                    "source": "model", "domain": domain,
                                    "metric": metric.key, "period": period,
                                    "condition": condition, "model": model,
                                    "recomputed": value,
                                })
                                continue
                            signal_rows.append({
                                "model": model,
                                "model_class": meta["model_class"],
                                "uses_orography": meta["uses_orography"],
                                "domain": domain, "subregion": name,
                                "metric": metric.key, "period": period,
                                "condition": condition, "signal": value,
                            })

        for condition in CONDITIONS:
            oracle = oracle_signal_fields(local_cache, domain, condition, suffix)
            for (metric_key, period), (hist, fut) in oracle.items():
                field = cc.cc_signal_field(hist, fut, relative=True)
                masks = sr.subregion_masks(field, domain)
                for name, mask in masks.items():
                    oracle_rows.append({
                        "domain": domain, "subregion": name, "metric": metric_key,
                        "period": period, "condition": condition,
                        "signal": sr.region_mean(field.values, mask),
                    })
                check_rows.append({
                    "source": "oracle", "domain": domain, "metric": metric_key,
                    "period": period, "condition": condition, "model": "linear",
                    "recomputed": sr.region_mean(field.values, np.ones(field.shape, bool)),
                    "recomputed_unmasked": cc.cc_signal_delta(hist, fut, relative=True),
                })
    return signal_rows, ref_rows, oracle_rows, check_rows, rcm_maps


def attach_cached_values(
    check_rows: list[dict],
    area_rows: list[dict],
    references: dict[tuple[str, str, str], float],
    oracle_cached: dict[tuple[str, str, str, str], float],
) -> None:
    area = {
        (r["domain"], r["metric"], r["period"], r["condition"], r["model"]): r["signal"]
        for r in area_rows
    }
    for row in check_rows:
        key3 = (row["domain"], row["metric"], row["period"])
        if row["source"] == "rcm":
            row["cached"] = references.get(key3, float("nan"))
        elif row["source"] == "oracle":
            row["cached"] = oracle_cached.get((*key3, row["condition"]), float("nan"))
        else:
            row["cached"] = area.get((*key3, row["condition"], row["model"]), float("nan"))


def print_checks(check_rows: list[dict]) -> None:
    print("\nWhole-domain consistency (cached Figure 2 value vs recomputed here):")
    for source in ("rcm", "oracle", "model"):
        rows = [r for r in check_rows if r["source"] == source]
        diffs = np.asarray(
            [float(r["recomputed"]) - float(r["cached"]) for r in rows], dtype=float,
        )
        finite = diffs[np.isfinite(diffs)]
        if finite.size == 0:
            print(f"  {source}: no comparable rows")
            continue
        print(
            f"  {source:6s} n={finite.size:3d}  median |Δ|={np.median(np.abs(finite)):.3g} %  "
            f"max |Δ|={np.max(np.abs(finite)):.3g} %",
        )
        if source == "oracle":
            unmasked = np.asarray(
                [float(r["recomputed_unmasked"]) - float(r["cached"]) for r in rows],
                dtype=float,
            )
            print(
                f"         unmasked recomputation max |Δ|={np.nanmax(np.abs(unmasked)):.3g} % "
                "(should be ~0)",
            )
        worst = sorted(
            (r for r in rows if np.isfinite(float(r["recomputed"]) - float(r["cached"]))),
            key=lambda r: -abs(float(r["recomputed"]) - float(r["cached"])),
        )[:3]
        for r in worst:
            print(
                f"         {r['domain']} {r['metric']} {r['period']} {r['condition']} "
                f"{r['model']}: cached {float(r['cached']):.2f} vs {float(r['recomputed']):.2f}",
            )


def print_sanity(ref_rows: list[dict]) -> None:
    print("\nRCM end-century Δmean pr by sub-domain (drying < 0 < wetting expected):")
    for row in ref_rows:
        if row["metric"] == "mean_pr" and row["period"] == "end_century":
            print(f"  {row['domain']:4s} {row['subregion']:7s} {row['reference']:+.1f} %")


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_division_map(
    ax, field: xr.DataArray, domain: str, *, norm, cmap, ccrs, cfeature,
) -> None:
    lon, lat = sr.latlon_2d(field)
    transform = ccrs.PlateCarree() if ccrs is not None else None
    kwargs = {"transform": transform} if transform is not None else {}
    ax.pcolormesh(lon, lat, field.values, cmap=cmap, norm=norm, shading="auto",
                  rasterized=True, **kwargs)
    masks = sr.subregion_masks(field, domain)
    with plt.rc_context({"hatch.color": "#555555", "hatch.linewidth": 0.4}):
        ax.contourf(lon, lat, masks["drying"].astype(float), levels=[0.5, 1.5],
                    colors="none", hatches=["////"], **kwargs)
    line = sr.LINES[domain]
    ax.plot([line.start[0], line.end[0]], [line.start[1], line.end[1]],
            color="black", linewidth=2.0, **kwargs)
    cc._add_map_features(ax, cfeature)
    cc._set_map_extent(ax, lon, lat, ccrs)
    for name, mask in masks.items():
        ax.text(
            float(np.mean(lon[mask])), float(np.mean(lat[mask])),
            sr.SUBREGION_LETTERS[name],
            ha="center", va="center", fontsize=11, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                  "edgecolor": "#333333", "linewidth": 0.6, "alpha": 0.9},
            **kwargs,
        )


def _block_rows(rows: list[dict], subregion: str) -> list[dict]:
    return [r for r in rows if r["subregion"] == subregion]


def generate_figure(
    signal_rows: list[dict],
    ref_rows: list[dict],
    oracle_rows: list[dict],
    rcm_maps: dict[tuple[str, str], xr.DataArray],
    output_dir: Path,
    *,
    domains: tuple[str, ...],
    suffix: str,
    oracle_label: str,
    filter_outliers: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ccrs, cfeature, has_cartopy = cc._try_import_cartopy()
    ncols = len(domains)

    fig = plt.figure(figsize=(4.2 * ncols + 0.4, 13.6))
    # maps (mid | end) | gap | A mean | A rx1day | gap | B mean | B rx1day
    gs = fig.add_gridspec(
        7, ncols,
        height_ratios=[1.05, 0.14, 1.0, 1.0, 0.42, 1.0, 1.0],
        hspace=0.30, wspace=0.28,
        left=0.08, right=0.98, top=0.965, bottom=0.06,
    )

    limit = cc._symmetric_limit(
        [rcm_maps[(d, p)].values for d in domains for p in FUTURE_PERIODS],
        percentile=98.0,
    )
    cmap = plt.get_cmap("BrBG")
    norm = mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    map_axes = []
    period_titles = {"mid_century": "Mid-century", "end_century": "End-century"}
    for col, domain in enumerate(domains):
        # Mid- and end-century side by side in the cell of one domain column.
        sub = gs[0, col].subgridspec(1, len(FUTURE_PERIODS), wspace=0.06)
        pair_axes = []
        for idx, period in enumerate(FUTURE_PERIODS):
            proj = cc._map_projection(domain, ccrs) if has_cartopy else None
            ax = fig.add_subplot(sub[0, idx], projection=proj) if proj else fig.add_subplot(sub[0, idx])
            plot_division_map(ax, rcm_maps[(domain, period)], domain, norm=norm, cmap=cmap,
                              ccrs=ccrs, cfeature=cfeature)
            ax.set_title(period_titles[period], fontsize=8, pad=3)
            pair_axes.append(ax)
        map_axes.extend(pair_axes)
        title_ax = fig.add_subplot(gs[0, col])
        title_ax.axis("off")
        title_ax.set_title(domain, fontsize=11, fontweight="bold", pad=14)
    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=map_axes, orientation="vertical",
        fraction=0.012, pad=0.01, extend="both",
    )
    cbar.set_label("RCM Δmean pr [%]", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    all_omitted: set[str] = set()
    block_axes: dict[str, list] = {}
    for subregion, gs_rows in (("drying", (2, 3)), ("wetting", (5, 6))):
        rows = _block_rows(signal_rows, subregion)
        references = {
            (r["domain"], r["metric"], r["period"]): float(r["reference"])
            for r in ref_rows if r["subregion"] == subregion
        }
        oracle = {
            (r["domain"], r["metric"], r["period"], r["condition"]): float(r["signal"])
            for r in oracle_rows if r["subregion"] == subregion
        }
        axes_here = []
        for row_idx, (metric, gs_row) in enumerate(zip(PR_METRICS, gs_rows)):
            for col, domain in enumerate(domains):
                ax = fig.add_subplot(gs[gs_row, col])
                omitted = sa.plot_signal_panel(
                    ax, rows, references, oracle,
                    domain=domain, metric=metric, show_ylabel=(col == 0),
                    filter_outliers=filter_outliers,
                )
                all_omitted |= omitted
                if row_idx == 0:
                    ax.set_title(domain, fontweight="bold", fontsize=11, pad=16)
                axes_here.append(ax)
        block_axes[subregion] = axes_here

    for subregion, axes_here in block_axes.items():
        top = max(ax.get_position().y1 for ax in axes_here)
        letter = sr.SUBREGION_LETTERS[subregion]
        middle = axes_here[len(domains) // 2].get_position()
        fig.text(
            0.5 * (middle.x0 + middle.x1), top + 0.038,
            f"{letter}  {sr.SUBREGION_TITLES[subregion]}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    legend_handles = [
        plt.Line2D([0], [0], color=sa.COLOR_REF, linewidth=1.4, label="RCM reference"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=sa.COLOR_ORACLE,
                   markeredgecolor="#111111", markersize=7, linestyle="None",
                   label=oracle_label),
        Patch(facecolor=sa.COLOR_DET, edgecolor=sa.COLOR_DET, label="Deterministic"),
        Patch(facecolor=sa.COLOR_GEN, edgecolor=sa.COLOR_GEN, label="Generative"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                   markeredgecolor="#666666", markersize=6, label="With orography"),
    ]
    if filter_outliers:
        legend_handles.append(
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="none",
                       markeredgecolor="#666666", markersize=6, linestyle="None",
                       label="Outlier omitted"),
        )
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.01))
    if all_omitted:
        print(f"Omitted outlier models: {', '.join(sorted(all_omitted))}")

    stem = output_dir / f"stationarity_subregions_pr_{suffix}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Wrote {stem}.pdf / .png")
    return stem


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument("--local-cache-dir", type=Path, default=LOCAL_CACHE)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=None)
    parser.add_argument("--pr-model", choices=("linear", "glm"), default="glm")
    parser.add_argument("--n-neighbours", type=int, choices=(1, 4), default=4)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--humidity", choices=sa.HUMIDITY_CHOICES, default="q",
                        help="Humidity predictors of the linear-model fit (q or rh)")
    parser.add_argument("--force", action="store_true",
                        help="Re-predict the linear-model index fields")
    parser.add_argument("--plot-only", action="store_true",
                        help="Do not predict; require the oracle index cache")
    parser.add_argument("--no-plot", action="store_true",
                        help="Only build the oracle index cache (for per-domain jobs)")
    parser.add_argument("--no-outlier-filter", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)
    sa.configure_predictors(args.humidity)
    suffix = sa.variant_suffix(args.pr_model, args.n_neighbours, False, humidity=args.humidity)
    oracle_label = sa.oracle_legend_label(
        args.pr_model, args.n_neighbours, False, humidity=args.humidity,
    )
    data_root, _staging, _catalog = cc.default_paths()
    data_root = args.data_root or data_root

    if args.plot_only:
        missing = [
            oracle_index_path(args.local_cache_dir, d, c, suffix)
            for d in domains for c in CONDITIONS
            if not oracle_index_path(args.local_cache_dir, d, c, suffix).is_file()
        ]
        if missing:
            raise RuntimeError(f"Missing oracle index cache: {[p.name for p in missing]}")
    else:
        ensure_oracle_cache(
            data_root, domains, args.local_cache_dir, suffix=suffix,
            pr_model=args.pr_model, n_neighbours=args.n_neighbours,
            n_jobs=args.n_jobs, force=args.force,
        )
    if args.no_plot:
        return

    area_rows, references = cc.read_area_mean_cache(SHARED_CACHE, grid=cc.GRID_LAND)
    area_rows = cc.filter_by_configured_models(area_rows)
    area_rows = [r for r in area_rows if r["domain"] in domains]
    model_meta = {
        r["model"]: {"model_class": r["model_class"], "uses_orography": r["uses_orography"]}
        for r in area_rows
    }
    print(f"{len(model_meta)} configured models", flush=True)

    signal_rows, ref_rows, oracle_rows, check_rows, rcm_maps = collect_signals(
        domains, model_meta, args.local_cache_dir, suffix=suffix,
    )
    missing_models = {
        (d, m) for d in domains for m in model_meta
    } - {(r["domain"], r["model"]) for r in signal_rows}
    if missing_models:
        print(f"WARNING models without spatial fields: {sorted(missing_models)}")

    oracle_cached = sa.oracle_dict(
        sa.read_oracle_csv(sa.oracle_csv_path(sa.LOCAL_CACHE, cc.GRID_LAND, suffix)),
    )
    attach_cached_values(check_rows, area_rows, references, oracle_cached)
    print_sanity(ref_rows)
    print_checks(check_rows)

    write_csv(args.local_cache_dir / f"subregion_signals_{suffix}.csv", signal_rows, SIGNAL_FIELDS)
    write_csv(args.local_cache_dir / f"subregion_references_{suffix}.csv", ref_rows, REFERENCE_FIELDS)
    write_csv(args.local_cache_dir / f"subregion_oracle_{suffix}.csv", oracle_rows, ORACLE_FIELDS)
    write_csv(args.local_cache_dir / f"domain_consistency_{suffix}.csv", check_rows, CHECK_FIELDS)

    generate_figure(
        signal_rows, ref_rows, oracle_rows, rcm_maps, args.output_dir,
        domains=domains, suffix=suffix, oracle_label=oracle_label,
        filter_outliers=not args.no_outlier_filter,
    )


if __name__ == "__main__":
    main()
