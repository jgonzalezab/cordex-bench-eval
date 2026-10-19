#!/usr/bin/env python3
"""Build the shared ESD climate-change signal and period-bias caches.

Writes:
  - cc_signals_{domain}.csv / cc_references_{domain}.csv  (area-mean shards)
  - cc_signals.csv / cc_references.csv   (combined, when all domains in one job)
  - cc_signals_members_{domain}.csv / cc_signals_members.csv
    (per-member area-mean CC signals for generative ensembles)
  - spatial/{domain}_{metric}_{period}.nc (spatial CC fields)
  - spatial_members/{domain}_{metric}_{period}.nc
    (per-member spatial CC fields for generative ensembles)
  - bias_abs_mean_{domain}.csv / bias_abs_mean.csv  (period abs-mean bias)
  - bias/{domain}_{metric}_{period}.nc (spatial bias fields)

Run once before generating figures:

  cd analyses/ESD/cache && python build_cache.py

Or compute domains in parallel (safe: per-domain shards + NetCDFs):

  python build_cache.py --domain ALPS &
  python build_cache.py --domain NZ &
  python build_cache.py --domain SA &
  wait

Per-member generative CC signals only (also domain-parallel safe):

  python build_cache.py --members-only --domain ALPS &
  python build_cache.py --members-only --domain NZ &
  python build_cache.py --members-only --domain SA &
  wait

Tasmax land-only area-mean + land bias from spatial maps
(never overwrites all-point CSVs):

  python build_cache.py --land-only --domain ALPS &
  python build_cache.py --land-only --domain NZ &
  python build_cache.py --land-only --domain SA &
  wait
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cc_lib as cc  # noqa: E402


def _land_mask_if_needed(
    field: xr.DataArray, domain: str, grid: str, metric_key: str,
) -> np.ndarray | None:
    if not cc.metric_uses_land(metric_key, grid):
        return None
    return cc.land_mask_for_field(field, domain)


def compute_area_mean_references(
    data_root: Path,
    domains: tuple[str, ...],
    *,
    metrics: tuple[cc.MetricSpec, ...] | None = None,
    grid: str = cc.GRID_ALL,
) -> dict[tuple[str, str, str], float]:
    metrics = metrics or cc.METRICS
    refs: dict[tuple[str, str, str], float] = {}
    for domain in domains:
        hist_path = cc.truth_path(data_root, domain, "historical")
        hist_fields = {
            metric.key: cc.spatial_index(
                cc.open_variable(hist_path, metric.variable, domain=domain, is_truth=True),
                index_kind=metric.index_kind,
            )
            for metric in metrics
        }
        for period in cc.FUTURE_PERIODS:
            fut_path = cc.truth_path(data_root, domain, period)
            for metric in metrics:
                fut_field = cc.spatial_index(
                    cc.open_variable(fut_path, metric.variable, domain=domain, is_truth=True),
                    index_kind=metric.index_kind,
                )
                refs[(domain, metric.key, period)] = cc.cc_signal_delta(
                    hist_fields[metric.key],
                    fut_field,
                    relative=metric.relative,
                    land_mask=_land_mask_if_needed(
                        fut_field, domain, grid, metric.key,
                    ),
                )
    return refs


def model_has_complete_area_mean_data(staging_root: Path, model: str, domain: str) -> bool:
    for period in ("historical", *cc.FUTURE_PERIODS):
        for condition in cc.CONDITIONS:
            if not cc.prediction_path(staging_root, model, domain, period, condition).exists():
                return False
    return True


def compute_model_area_mean_signals(
    staging_root: Path,
    model: str,
    domain: str,
    *,
    metrics: tuple[cc.MetricSpec, ...] | None = None,
    grid: str = cc.GRID_ALL,
) -> list[dict] | None:
    metrics = metrics or cc.METRICS
    if not model_has_complete_area_mean_data(staging_root, model, domain):
        return None

    hist_fields: dict[str, dict[str, xr.DataArray]] = {}
    for condition in cc.CONDITIONS:
        hist_path = cc.prediction_path(staging_root, model, domain, "historical", condition)
        hist_fields[condition] = {}
        for metric in metrics:
            da = cc.open_variable(hist_path, metric.variable, domain=domain, is_truth=False)
            hist_fields[condition][metric.key] = cc.spatial_index(da, index_kind=metric.index_kind)

    rows: list[dict] = []
    for period in cc.FUTURE_PERIODS:
        for condition in cc.CONDITIONS:
            fut_path = cc.prediction_path(staging_root, model, domain, period, condition)
            for metric in metrics:
                fut_da = cc.open_variable(fut_path, metric.variable, domain=domain, is_truth=False)
                fut_field = cc.spatial_index(fut_da, index_kind=metric.index_kind)
                hist_field = hist_fields[condition][metric.key]
                signal = cc.cc_signal_delta(
                    hist_field,
                    fut_field,
                    relative=metric.relative,
                    land_mask=_land_mask_if_needed(
                        fut_field, domain, grid, metric.key,
                    ),
                )
                rows.append({
                    "domain": domain,
                    "metric": metric.key,
                    "period": period,
                    "condition": condition,
                    "signal": signal,
                })
    return rows


def build_area_mean_cache(
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    model_names: list[str] | None,
    cache_dir: Path,
    metrics: tuple[cc.MetricSpec, ...] | None = None,
    grid: str = cc.GRID_ALL,
) -> None:
    metrics = metrics or cc.METRICS
    label = "land tasmax " if grid == cc.GRID_LAND else ""
    print(
        f"Computing {label}area-mean reference (RCM) signals for {', '.join(domains)} …",
        flush=True,
    )
    references = compute_area_mean_references(
        data_root, domains, metrics=metrics, grid=grid,
    )

    catalog_models = cc.load_catalog_models(catalog_path)
    if model_names is not None:
        catalog_by_name = {meta["name"]: meta for meta in catalog_models}
        unknown = sorted(set(model_names) - catalog_by_name.keys())
        if unknown:
            raise ValueError(
                f"Unknown or excluded model(s): {unknown}. "
                f"Check catalog/catalog.json and analyses/ESD/config.yaml.",
            )
        models = [catalog_by_name[name] for name in model_names]
    else:
        models = catalog_models

    rows: list[dict] = []
    skipped: list[dict] = []
    print(f"Processing {len(models)} model(s) for {label}area-mean signals …", flush=True)
    for meta in models:
        model = meta["name"]
        mclass = cc.model_class(model, probabilistic=meta["probabilistic"])
        complete_domains = []
        for domain in domains:
            model_rows = compute_model_area_mean_signals(
                staging_root, model, domain, metrics=metrics, grid=grid,
            )
            if model_rows is None:
                continue
            complete_domains.append(domain)
            for row in model_rows:
                rows.append({
                    "model": model,
                    "model_class": mclass,
                    "uses_orography": meta["uses_orography"],
                    **row,
                })
        if len(complete_domains) < len(domains):
            skipped.append({"model": model, "domains_ok": ",".join(complete_domains)})
        else:
            print(f"  done {model} ({', '.join(complete_domains)})", flush=True)

    if skipped:
        print(f"Skipped or partial models ({len(skipped)}):")
        for item in skipped[:8]:
            print(f"  {item['model']}: domains={item['domains_ok'] or 'none'}")
        if len(skipped) > 8:
            print(f"  … and {len(skipped) - 8} more")

    if not rows:
        raise RuntimeError("No model area-mean signals collected; check staging paths and catalog.")
    cc.write_area_mean_cache(cache_dir, rows, references, domains=domains, grid=grid)


def compute_spatial_reference(
    data_root: Path,
    domain: str,
    metric: cc.MetricSpec,
    period: str,
) -> xr.DataArray:
    hist_path = cc.truth_path(data_root, domain, "historical")
    fut_path = cc.truth_path(data_root, domain, period)
    hist_field = cc.spatial_index_field(
        cc.open_variable(hist_path, metric.variable, domain=domain, is_truth=True),
        index_kind=metric.index_kind,
    )
    fut_field = cc.spatial_index_field(
        cc.open_variable(fut_path, metric.variable, domain=domain, is_truth=True),
        index_kind=metric.index_kind,
    )
    return cc.cc_signal_field(hist_field, fut_field, relative=metric.relative)


def model_has_period_data(
    staging_root: Path,
    model: str,
    domain: str,
    *,
    period: str,
    condition: str,
) -> bool:
    for p in ("historical", period):
        if not cc.prediction_path(staging_root, model, domain, p, condition).exists():
            return False
    return True


def compute_model_spatial_signal(
    staging_root: Path,
    model: str,
    domain: str,
    metric: cc.MetricSpec,
    *,
    period: str,
    condition: str,
    reference: xr.DataArray,
) -> xr.DataArray | None:
    hist_path = cc.prediction_path(staging_root, model, domain, "historical", condition)
    fut_path = cc.prediction_path(staging_root, model, domain, period, condition)
    if not hist_path.is_file() or not fut_path.is_file():
        return None

    hist_field = cc.spatial_index_field(
        cc.open_variable(hist_path, metric.variable, domain=domain, is_truth=False),
        index_kind=metric.index_kind,
    )
    fut_field = cc.spatial_index_field(
        cc.open_variable(fut_path, metric.variable, domain=domain, is_truth=False),
        index_kind=metric.index_kind,
    )
    signal = cc.cc_signal_field(hist_field, fut_field, relative=metric.relative)
    return cc.align_to_reference(signal, reference, domain=domain)


def build_spatial_cache(
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    model_names: list[str] | None,
    cache_dir: Path,
    periods: tuple[str, ...] = cc.FUTURE_PERIODS,
) -> None:
    catalog_models = cc.load_catalog_models(catalog_path)
    if model_names is not None:
        catalog_by_name = {meta["name"]: meta for meta in catalog_models}
        unknown = sorted(set(model_names) - catalog_by_name.keys())
        if unknown:
            raise ValueError(
                f"Unknown or excluded model(s): {unknown}. "
                f"Check catalog/catalog.json and analyses/ESD/config.yaml.",
            )
        models = [catalog_by_name[name] for name in model_names]
    else:
        models = catalog_models

    print(
        f"Processing spatial CC signals: {len(models)} model(s) × "
        f"{len(domains)} domain(s) × {len(cc.METRICS)} metric(s) × {len(periods)} period(s) …",
        flush=True,
    )

    for period in periods:
        print(f"Period {period}:", flush=True)
        for metric in cc.METRICS:
            print(f"  Metric {metric.key}:", flush=True)
            for domain in domains:
                truth_signal = compute_spatial_reference(data_root, domain, metric, period)
                pred_perfect: dict[str, xr.DataArray] = {}
                pred_imperfect: dict[str, xr.DataArray] = {}

                for meta in models:
                    model = meta["name"]
                    if model_has_period_data(
                        staging_root, model, domain, period=period, condition="perfect",
                    ):
                        field = compute_model_spatial_signal(
                            staging_root, model, domain, metric,
                            period=period, condition="perfect", reference=truth_signal,
                        )
                        if field is not None:
                            pred_perfect[model] = field.load()
                    if model_has_period_data(
                        staging_root, model, domain, period=period, condition="imperfect",
                    ):
                        field = compute_model_spatial_signal(
                            staging_root, model, domain, metric,
                            period=period, condition="imperfect", reference=truth_signal,
                        )
                        if field is not None:
                            pred_imperfect[model] = field.load()

                cc.write_domain_cache(
                    cache_dir, domain, metric, period,
                    truth_signal=truth_signal,
                    pred_perfect=pred_perfect,
                    pred_imperfect=pred_imperfect,
                )


def compute_model_area_mean_member_signals(
    staging_root: Path,
    model: str,
    domain: str,
) -> list[dict] | None:
    """Per-member area-mean CC signals for one generative model.

    Returns None when staging is incomplete, or [] when the model has no
    ensemble member dimension.
    """
    if not model_has_complete_area_mean_data(staging_root, model, domain):
        return None

    hist_fields: dict[str, dict[str, xr.DataArray]] = {}
    for condition in cc.CONDITIONS:
        hist_path = cc.prediction_path(staging_root, model, domain, "historical", condition)
        hist_fields[condition] = {}
        for metric in cc.METRICS:
            da = cc.open_variable(hist_path, metric.variable, domain=domain, is_truth=False)
            hist_fields[condition][metric.key] = cc.spatial_index(da, index_kind=metric.index_kind)

    rows: list[dict] = []
    for period in cc.FUTURE_PERIODS:
        for condition in cc.CONDITIONS:
            fut_path = cc.prediction_path(staging_root, model, domain, period, condition)
            for metric in cc.METRICS:
                fut_da = cc.open_variable(fut_path, metric.variable, domain=domain, is_truth=False)
                fut_field = cc.spatial_index(fut_da, index_kind=metric.index_kind)
                hist_field = hist_fields[condition][metric.key]
                for member_idx, signal in cc.cc_signal_deltas_by_member(
                    hist_field, fut_field, relative=metric.relative,
                ):
                    rows.append({
                        "domain": domain,
                        "metric": metric.key,
                        "period": period,
                        "condition": condition,
                        "member": member_idx,
                        "signal": signal,
                    })
    return rows


def compute_model_spatial_member_signals(
    staging_root: Path,
    model: str,
    domain: str,
    metric: cc.MetricSpec,
    *,
    period: str,
    condition: str,
    reference: xr.DataArray,
) -> xr.DataArray | None:
    """Per-member spatial CC signal (dims: member, y, x), aligned to reference."""
    hist_path = cc.prediction_path(staging_root, model, domain, "historical", condition)
    fut_path = cc.prediction_path(staging_root, model, domain, period, condition)
    if not hist_path.is_file() or not fut_path.is_file():
        return None

    hist_field = cc.spatial_index_field_by_member(
        cc.open_variable(hist_path, metric.variable, domain=domain, is_truth=False),
        index_kind=metric.index_kind,
    )
    fut_field = cc.spatial_index_field_by_member(
        cc.open_variable(fut_path, metric.variable, domain=domain, is_truth=False),
        index_kind=metric.index_kind,
    )
    if hist_field is None or fut_field is None:
        return None

    signal = cc.cc_signal_fields_by_member(
        hist_field, fut_field, relative=metric.relative,
    )
    if signal is None:
        return None

    aligned_members = []
    for idx in range(signal.sizes["member"]):
        aligned = cc.align_to_reference(
            signal.isel(member=idx, drop=True), reference, domain=domain,
        )
        aligned_members.append(aligned.expand_dims(member=[int(signal["member"].values[idx])]))
    return xr.concat(aligned_members, dim="member")


def build_member_signal_cache(
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    model_names: list[str] | None,
    cache_dir: Path,
    periods: tuple[str, ...] = cc.FUTURE_PERIODS,
) -> None:
    """Build per-member area-mean + spatial CC caches for generative models."""
    catalog_models = cc.load_catalog_models(catalog_path)
    if model_names is not None:
        catalog_by_name = {meta["name"]: meta for meta in catalog_models}
        unknown = sorted(set(model_names) - catalog_by_name.keys())
        if unknown:
            raise ValueError(
                f"Unknown or excluded model(s): {unknown}. "
                f"Check catalog/catalog.json and analyses/ESD/config.yaml.",
            )
        models = [catalog_by_name[name] for name in model_names]
    else:
        models = catalog_models

    generative = [
        meta for meta in models
        if cc.model_class(meta["name"], probabilistic=meta["probabilistic"]) == "generative"
    ]
    print(
        f"Processing per-member CC signals: {len(generative)} generative model(s) × "
        f"{len(domains)} domain(s) …",
        flush=True,
    )

    # --- Area-mean per-member CSV ---
    area_rows: list[dict] = []
    for meta in generative:
        model = meta["name"]
        mclass = "generative"
        for domain in domains:
            model_rows = compute_model_area_mean_member_signals(staging_root, model, domain)
            if model_rows is None:
                print(f"  skip area-mean members {model}/{domain}: incomplete staging", flush=True)
                continue
            if not model_rows:
                print(f"  skip area-mean members {model}/{domain}: no member dimension", flush=True)
                continue
            for row in model_rows:
                area_rows.append({
                    "model": model,
                    "model_class": mclass,
                    "uses_orography": meta["uses_orography"],
                    **row,
                })
        print(f"  area-mean members done {model}", flush=True)

    if not area_rows:
        print("Warning: no per-member area-mean signals collected.", flush=True)
    else:
        cc.write_area_mean_member_cache(cache_dir, area_rows, domains=domains)

    # --- Spatial per-member NetCDF ---
    print(
        f"Processing per-member spatial CC signals: {len(generative)} generative model(s) × "
        f"{len(domains)} domain(s) × {len(cc.METRICS)} metric(s) × {len(periods)} period(s) …",
        flush=True,
    )
    for period in periods:
        print(f"Member spatial period {period}:", flush=True)
        for metric in cc.METRICS:
            print(f"  Metric {metric.key}:", flush=True)
            for domain in domains:
                # Align to the same RCM reference grid as the aggregate spatial cache.
                truth_signal = compute_spatial_reference(data_root, domain, metric, period)
                pred_perfect: dict[str, xr.DataArray] = {}
                pred_imperfect: dict[str, xr.DataArray] = {}

                for meta in generative:
                    model = meta["name"]
                    for condition, store in (
                        ("perfect", pred_perfect),
                        ("imperfect", pred_imperfect),
                    ):
                        if not model_has_period_data(
                            staging_root, model, domain, period=period, condition=condition,
                        ):
                            continue
                        field = compute_model_spatial_member_signals(
                            staging_root, model, domain, metric,
                            period=period, condition=condition, reference=truth_signal,
                        )
                        if field is not None:
                            store[model] = field.load()

                cc.write_spatial_member_cache(
                    cache_dir, domain, metric, period,
                    pred_perfect=pred_perfect,
                    pred_imperfect=pred_imperfect,
                )


def build_bias_cache(
    data_root: Path,
    staging_root: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    model_names: list[str] | None,
    cache_dir: Path,
    periods: tuple[str, ...] = cc.BIAS_PERIODS,
) -> None:
    """Build period abs-mean bias CSVs and spatial bias NetCDFs via evaluation."""
    cc.setup_ml_benchmark()

    catalog_models = cc.load_catalog_models(catalog_path)
    if model_names is not None:
        catalog_by_name = {meta["name"]: meta for meta in catalog_models}
        unknown = sorted(set(model_names) - catalog_by_name.keys())
        if unknown:
            raise ValueError(
                f"Unknown or excluded model(s): {unknown}. "
                f"Check catalog/catalog.json and analyses/ESD/config.yaml.",
            )
        models = [catalog_by_name[name] for name in model_names]
    else:
        models = catalog_models

    print(
        f"Processing period bias: {len(models)} model(s) × "
        f"{len(domains)} domain(s) × {len(cc.BIAS_METRICS)} metric(s) × "
        f"{len(periods)} period(s) …",
        flush=True,
    )

    rows: list[dict] = []
    for period in periods:
        print(f"Bias period {period}:", flush=True)
        for metric in cc.BIAS_METRICS:
            print(f"  Metric {metric.key}:", flush=True)
            for domain in domains:
                truth_path = cc.truth_path(data_root, domain, period)
                if not truth_path.exists():
                    print(f"    Skip {domain}: missing truth {truth_path}", flush=True)
                    continue

                bias_perfect: dict[str, xr.DataArray] = {}
                bias_imperfect: dict[str, xr.DataArray] = {}

                for meta in models:
                    model = meta["name"]
                    if not cc.model_has_bias_period_data(staging_root, model, domain, period):
                        continue
                    mclass = cc.model_class(model, probabilistic=meta["probabilistic"])
                    for condition in cc.CONDITIONS:
                        pred_path = cc.prediction_path(
                            staging_root, model, domain, period, condition,
                        )
                        try:
                            pred_ds, truth_ds = cc.open_pair(
                                pred_path, truth_path, metric.variable, domain=domain,
                            )
                            bias_field, abs_mean = cc.compute_bias_field_and_abs_mean(
                                pred_ds,
                                truth_ds,
                                metric,
                                context=f"{model}|{domain}|{metric.key}|{period}|{condition}",
                            )
                        except Exception as exc:
                            print(
                                f"    Warn {model}/{domain}/{condition}: {exc}",
                                flush=True,
                            )
                            continue

                        rows.append({
                            "model": model,
                            "model_class": mclass,
                            "uses_orography": meta["uses_orography"],
                            "domain": domain,
                            "metric": metric.key,
                            "period": period,
                            "condition": condition,
                            "abs_mean_bias": abs_mean,
                        })
                        if condition == "perfect":
                            bias_perfect[model] = bias_field.load()
                        else:
                            bias_imperfect[model] = bias_field.load()

                cc.write_bias_spatial_cache(
                    cache_dir, domain, metric, period,
                    bias_perfect=bias_perfect,
                    bias_imperfect=bias_imperfect,
                )

    cc.write_bias_abs_mean_cache(cache_dir, rows, domains=domains)


def build_bias_land_from_spatial(
    cache_dir: Path,
    catalog_path: Path,
    *,
    domains: tuple[str, ...],
    model_names: list[str] | None,
    periods: tuple[str, ...] = cc.BIAS_PERIODS,
) -> None:
    """Land tasmax abs-mean bias from existing spatial bias NetCDFs."""
    catalog_models = cc.load_catalog_models(catalog_path)
    if model_names is not None:
        catalog_by_name = {meta["name"]: meta for meta in catalog_models}
        unknown = sorted(set(model_names) - catalog_by_name.keys())
        if unknown:
            raise ValueError(
                f"Unknown or excluded model(s): {unknown}. "
                f"Check catalog/catalog.json and analyses/ESD/config.yaml.",
            )
        models = [catalog_by_name[name] for name in model_names]
    else:
        models = catalog_models
    meta_by_name = {meta["name"]: meta for meta in models}
    metrics = cc.tasmax_bias_metrics()

    print(
        f"Computing land tasmax abs-mean bias from spatial maps: "
        f"{len(domains)} domain(s) × {len(metrics)} metric(s) × {len(periods)} period(s) …",
        flush=True,
    )
    rows: list[dict] = []
    for period in periods:
        for metric in metrics:
            for domain in domains:
                cached = cc.read_bias_spatial_cache(cache_dir, domain, metric.key, period)
                for condition, store in (
                    ("perfect", cached["bias_perfect"]),
                    ("imperfect", cached["bias_imperfect"]),
                ):
                    for model, field in store.items():
                        if model not in meta_by_name:
                            continue
                        meta = meta_by_name[model]
                        land = cc.land_mask_for_field(field, domain)
                        rows.append({
                            "model": model,
                            "model_class": cc.model_class(
                                model, probabilistic=meta["probabilistic"],
                            ),
                            "uses_orography": meta["uses_orography"],
                            "domain": domain,
                            "metric": metric.key,
                            "period": period,
                            "condition": condition,
                            "abs_mean_bias": cc.abs_mean_field(field, land_mask=land),
                        })
                print(f"  {domain}/{metric.key}/{period}", flush=True)

    if not rows:
        raise RuntimeError(
            "No land bias rows collected; check spatial bias cache "
            "(analyses/ESD/cache/bias/) and catalog.",
        )
    cc.write_bias_abs_mean_cache(cache_dir, rows, domains=domains, grid=cc.GRID_LAND)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--staging-root", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=HERE)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if cache files already exist",
    )
    parser.add_argument(
        "--domain",
        choices=cc.DOMAINS,
        default=None,
        metavar="DOMAIN",
        help="Compute cache for a single domain (safe for parallel jobs across domains)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=cc.DOMAINS,
        default=None,
        metavar="DOMAIN",
        help="Compute cache for one or more domains (default: all). Mutually exclusive with --domain",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        choices=cc.FUTURE_PERIODS,
        default=None,
        metavar="PERIOD",
        help="Future periods for spatial CC cache (default: mid_century end_century)",
    )
    parser.add_argument(
        "--bias-periods",
        nargs="+",
        choices=cc.BIAS_PERIODS,
        default=None,
        metavar="PERIOD",
        help="Periods for bias cache (default: historical mid_century end_century)",
    )
    parser.add_argument(
        "--skip-area-mean",
        action="store_true",
        help="Skip area-mean CC CSV cache",
    )
    parser.add_argument(
        "--skip-spatial",
        action="store_true",
        help="Skip spatial CC NetCDF cache",
    )
    parser.add_argument(
        "--skip-bias",
        action="store_true",
        help="Skip period bias CSV / NetCDF cache",
    )
    parser.add_argument(
        "--skip-members",
        action="store_true",
        help="Skip per-member generative CC signal cache (area-mean CSV + spatial NetCDF)",
    )
    parser.add_argument(
        "--bias-only",
        action="store_true",
        help="Only build period bias products (implies skip area-mean, spatial CC, members)",
    )
    parser.add_argument(
        "--members-only",
        action="store_true",
        help=(
            "Only build per-member generative CC signals "
            "(implies skip area-mean aggregate, spatial aggregate, and bias)"
        ),
    )
    parser.add_argument(
        "--land-only",
        action="store_true",
        help=(
            "Write tasmax land area-mean CC CSVs (from daily files) and "
            "tasmax land abs-mean bias (from existing spatial bias maps). "
            "Does not overwrite all-point caches."
        ),
    )
    return parser.parse_args()


def resolve_cli_domains(args: argparse.Namespace) -> tuple[str, ...]:
    if args.domain is not None and args.domains is not None:
        raise ValueError("Use either --domain or --domains, not both.")
    if args.domain is not None:
        return (args.domain,)
    return cc.resolve_domains(args.domains)


def main() -> None:
    args = parse_args()
    data_root, staging_root, catalog_path = cc.default_paths()
    data_root = args.data_root or data_root
    staging_root = args.staging_root or staging_root
    catalog_path = args.catalog_path or catalog_path
    domains = resolve_cli_domains(args)
    model_names = cc.resolve_models(args.models)
    periods = tuple(args.periods) if args.periods else cc.FUTURE_PERIODS
    bias_periods = tuple(args.bias_periods) if args.bias_periods else cc.BIAS_PERIODS
    cache_dir = args.cache_dir

    exclusive = [args.bias_only, args.members_only, args.land_only]
    if sum(bool(flag) for flag in exclusive) > 1:
        raise ValueError("Use only one of --bias-only, --members-only, --land-only.")

    if args.land_only:
        if model_names is None and not cc.load_esd_config()["models"]:
            print(
                f"Model filter: all catalog models "
                f"(exclude={sorted(cc.excluded_models())}; see {cc.CONFIG_PATH.name})",
                flush=True,
            )
        elif args.models is None and model_names is not None:
            print(
                f"Model filter from {cc.CONFIG_PATH.name}: {len(model_names)} model(s)",
                flush=True,
            )
        scope = f"domains={','.join(domains)}"
        if model_names is not None:
            scope += f", models={','.join(model_names)}"
        print(f"Building ESD land tasmax cache → {cache_dir}", flush=True)
        print(f"Scope: {scope}", flush=True)

        need_area_land = args.force or not cc.area_mean_cache_is_complete(
            cache_dir, domains, grid=cc.GRID_LAND,
        )
        need_bias_land = args.force or not cc.bias_abs_mean_cache_is_complete(
            cache_dir, domains, grid=cc.GRID_LAND,
        )
        if not need_area_land and not need_bias_land:
            print(
                f"Land tasmax cache already complete for {', '.join(domains)} "
                f"in {cache_dir} (--force to recompute).",
                flush=True,
            )
            return
        if need_area_land:
            if not data_root.exists():
                raise FileNotFoundError(f"Data root not found: {data_root}")
            if not staging_root.exists():
                raise FileNotFoundError(f"Staging root not found: {staging_root}")
            build_area_mean_cache(
                data_root, staging_root, catalog_path,
                domains=domains, model_names=model_names, cache_dir=cache_dir,
                metrics=cc.tasmax_metrics(), grid=cc.GRID_LAND,
            )
        else:
            print(
                f"Land area-mean cache already present for {', '.join(domains)}; skipping.",
                flush=True,
            )
        if need_bias_land:
            build_bias_land_from_spatial(
                cache_dir, catalog_path,
                domains=domains, model_names=model_names, periods=bias_periods,
            )
        else:
            print(
                f"Land bias cache already present for {', '.join(domains)}; skipping.",
                flush=True,
            )
        print("Done.", flush=True)
        return

    skip_area_mean = args.skip_area_mean or args.bias_only or args.members_only
    skip_spatial = args.skip_spatial or args.bias_only or args.members_only
    skip_bias = args.skip_bias or args.members_only
    skip_members = args.skip_members or args.bias_only

    if model_names is None and not cc.load_esd_config()["models"]:
        print(
            f"Model filter: all catalog models "
            f"(exclude={sorted(cc.excluded_models())}; see {cc.CONFIG_PATH.name})",
            flush=True,
        )
    elif args.models is None and model_names is not None:
        print(
            f"Model filter from {cc.CONFIG_PATH.name}: {len(model_names)} model(s)",
            flush=True,
        )

    bias_metric_keys = tuple(m.key for m in cc.BIAS_METRICS)
    metric_keys = tuple(m.key for m in cc.METRICS)
    need_area = (not skip_area_mean) and (
        args.force or not cc.area_mean_cache_is_complete(cache_dir, domains)
    )
    need_spatial = (not skip_spatial) and (
        args.force
        or not cc.spatial_cache_is_complete(
            cache_dir, domains, metric_keys, periods,
        )
    )
    need_bias = (not skip_bias) and (
        args.force
        or not (
            cc.bias_abs_mean_cache_is_complete(cache_dir, domains)
            and cc.bias_spatial_cache_is_complete(
                cache_dir, domains, bias_metric_keys, bias_periods,
            )
        )
    )
    need_members = (not skip_members) and (
        args.force
        or not (
            cc.area_mean_member_cache_is_complete(cache_dir, domains)
            and cc.spatial_member_cache_is_complete(
                cache_dir, domains, metric_keys, periods,
            )
        )
    )

    if not need_area and not need_spatial and not need_bias and not need_members:
        print(
            f"Cache already complete for {', '.join(domains)} in {cache_dir} "
            f"(--force to recompute).",
            flush=True,
        )
        return

    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    if not staging_root.exists():
        raise FileNotFoundError(f"Staging root not found: {staging_root}")

    scope = f"domains={','.join(domains)}"
    if model_names is not None:
        scope += f", models={','.join(model_names)}"
    print(f"Building ESD shared cache → {cache_dir}", flush=True)
    print(f"Scope: {scope}", flush=True)

    if need_area:
        build_area_mean_cache(
            data_root, staging_root, catalog_path,
            domains=domains, model_names=model_names, cache_dir=cache_dir,
        )
    elif not skip_area_mean:
        print(
            f"Area-mean CSV cache already present for {', '.join(domains)}; skipping.",
            flush=True,
        )

    if need_spatial:
        build_spatial_cache(
            data_root, staging_root, catalog_path,
            domains=domains, model_names=model_names,
            cache_dir=cache_dir, periods=periods,
        )
    elif not skip_spatial:
        print(
            f"Spatial NetCDF cache already present for {', '.join(domains)}; skipping.",
            flush=True,
        )

    if need_members:
        build_member_signal_cache(
            data_root, staging_root, catalog_path,
            domains=domains, model_names=model_names,
            cache_dir=cache_dir, periods=periods,
        )
    elif not skip_members:
        print(
            f"Per-member CC signal cache already present for {', '.join(domains)}; skipping.",
            flush=True,
        )

    if need_bias:
        build_bias_cache(
            data_root, staging_root, catalog_path,
            domains=domains, model_names=model_names,
            cache_dir=cache_dir, periods=bias_periods,
        )
    elif not skip_bias:
        print(
            f"Bias cache already present for {', '.join(domains)}; skipping.",
            flush=True,
        )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
