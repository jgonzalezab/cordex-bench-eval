#!/usr/bin/env python3
"""
Inter-model spread vs Historical Perfect bias percentile.

Same domain × metric grid as hist_future_metrics. Each panel plots the
inter-model std of mid- and end-century annual area-mean series (from the
timeseries cache) against the percentile of Historical Perfect abs-mean bias
on that same panel — Perfect and Imperfect curves for each period.

Models at percentile P are those with Hist Perfect bias ≤ the P-th percentile
of the (outlier-filtered) panel, matching the x-axis of hist_future_metrics.
The same model set is used for all period × condition curves.

Requires:
  - analyses/ESD/cache bias_abs_mean_*.csv
  - analyses/ESD/figures/timeseries/cache/*_annual_{mid,end}_century_{perfect,imperfect}.nc

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"
LOCAL_CACHE = HERE / "cache"
ROOT = HERE.parents[3]
DEFAULT_TS_CACHE = HERE.parent / "timeseries" / "cache"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
BIAS_METRICS = cc.BIAS_METRICS

COLOR_P25 = "#444444"
P25_HIST_PERF = 0.25
OUTLIER_IQR_K = 1.5

# Same imperfect y-settings as hist_future_metrics --settings imperfect
# (used only for Tukey outlier extent: Hist P + Mid I + End I).
X_SETTING = ("historical", "perfect")
YSetting = tuple[str, str, str, str]
Y_SETTINGS_IMPERFECT: tuple[YSetting, ...] = (
    ("mid_century", "imperfect", "Mid Imperf.", "D"),
    ("end_century", "imperfect", "End Imperf.", "v"),
)

FREQ = "annual"

# Period colours + solid/dashed Perfect/Imperfect match experimental_design
# (and the ESD period palette: mid = green, end = red).
# (period, condition, legend label, color, linestyle)
SeriesSpec = tuple[str, str, str, str, str]
SERIES: tuple[SeriesSpec, ...] = (
    ("mid_century", "perfect", "Mid Perfect", "#1a9850", "-"),
    ("mid_century", "imperfect", "Mid Imperfect", "#1a9850", "--"),
    ("end_century", "perfect", "End Perfect", "#b2182b", "-"),
    ("end_century", "imperfect", "End Imperfect", "#b2182b", "--"),
)

DEFAULT_PERCENTILES = tuple(range(10, 101, 5))  # 10, 15, …, 100 (includes 25)
MIN_MODELS = 2

TEMP_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})
ROW_LABELS = {
    "mean_tasmax": "Mean",
    "txx": "TXx",
    "sdii": "SDII",
    "rx1day": "Rx1day",
}
YLABELS = {
    "mean_tasmax": r"Inter-model std [°C]",
    "txx": r"Inter-model std [°C]",
    "sdii": r"Inter-model std [mm d$^{-1}$]",
    "rx1day": r"Inter-model std [mm d$^{-1}$]",
}
VAR_GUTTER = {
    "tasmax": r"Tasmax [K]",
    "pr": r"Pr [mm/day]",
}

SPREAD_CACHE_NAME = "spread_vs_percentile.csv"
SPREAD_CACHE_FIELDS = (
    "domain", "metric", "period", "condition", "percentile", "n_models", "std",
)


# ---------------------------------------------------------------------------
# Bias lookup / outliers (copied from hist_future_metrics, imperfect mode)
# ---------------------------------------------------------------------------
def _bias_lookup(rows: list[dict]) -> dict[tuple[str, str, str, str, str], dict]:
    out: dict[tuple[str, str, str, str, str], dict] = {}
    for row in rows:
        key = (
            row["domain"],
            row["metric"],
            row["model"],
            row["period"],
            row["condition"],
        )
        out[key] = row
    return out


def _plotted_bias_values(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    model: str,
    y_settings: tuple[YSetting, ...],
) -> list[float]:
    x_row = lookup.get((domain, metric_key, model, *X_SETTING))
    if x_row is None or not np.isfinite(x_row["abs_mean_bias"]):
        return []
    vals = [float(x_row["abs_mean_bias"])]
    for period, condition, _label, _marker in y_settings:
        y_row = lookup.get((domain, metric_key, model, period, condition))
        if y_row is None or not np.isfinite(y_row["abs_mean_bias"]):
            continue
        vals.append(float(y_row["abs_mean_bias"]))
    if len(vals) < 2:
        return []
    return vals


def _model_extent(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    model: str,
    y_settings: tuple[YSetting, ...],
) -> float | None:
    vals = _plotted_bias_values(
        lookup, domain=domain, metric_key=metric_key, model=model,
        y_settings=y_settings,
    )
    if not vals:
        return None
    return float(np.max(vals))


def _panel_model_extents(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    y_settings: tuple[YSetting, ...] = Y_SETTINGS_IMPERFECT,
) -> dict[str, float]:
    models = sorted({
        key[2] for key in lookup
        if key[0] == domain and key[1] == metric_key
    })
    out: dict[str, float] = {}
    for model in models:
        extent = _model_extent(
            lookup, domain=domain, metric_key=metric_key, model=model,
            y_settings=y_settings,
        )
        if extent is not None:
            out[model] = extent
    return out


def _outlier_models(
    extents: dict[str, float],
    *,
    k: float = OUTLIER_IQR_K,
) -> tuple[set[str], float]:
    if len(extents) < 4:
        return set(), float("inf")
    arr = np.asarray(list(extents.values()), dtype=float)
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    fence = float(q3 + k * (q3 - q1))
    removed = {m for m, v in extents.items() if v > fence}
    return removed, fence


def _hist_perfect_biases(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    exclude: set[str],
    available_models: set[str],
) -> dict[str, float]:
    """Hist Perfect abs-mean bias for non-outlier models present in timeseries."""
    out: dict[str, float] = {}
    models = sorted({
        key[2] for key in lookup
        if key[0] == domain
        and key[1] == metric_key
        and key[2] not in exclude
        and key[2] in available_models
    })
    for model in models:
        x_row = lookup.get((domain, metric_key, model, *X_SETTING))
        if x_row is None or not np.isfinite(x_row["abs_mean_bias"]):
            continue
        out[model] = float(x_row["abs_mean_bias"])
    return out


# ---------------------------------------------------------------------------
# Timeseries cache
# ---------------------------------------------------------------------------
def timeseries_shard_path(
    cache_dir: Path,
    *,
    domain: str,
    metric: str,
    period: str,
    condition: str,
    grid: str = cc.GRID_ALL,
) -> Path:
    """Annual shard. ``grid='land'`` uses the ``_land`` tasmax series."""
    suffix = "_land" if cc.metric_uses_land(metric, grid) else ""
    return (
        cache_dir
        / f"{domain.lower()}_{metric}_{FREQ}_{period}_{condition}{suffix}.nc"
    )


def load_model_annual_series(
    ts_cache_dir: Path,
    *,
    domain: str,
    metric: str,
    period: str,
    condition: str,
    grid: str = cc.GRID_ALL,
) -> dict[str, np.ndarray]:
    """Ensemble-mean annual series per model for one period × condition."""
    path = timeseries_shard_path(
        ts_cache_dir,
        domain=domain,
        metric=metric,
        period=period,
        condition=condition,
        grid=grid,
    )
    if not path.is_file():
        land_flag = " --grid land" if grid == cc.GRID_LAND else ""
        raise FileNotFoundError(
            f"Missing timeseries cache shard: {path}\n"
            f"Rebuild with:\n"
            f"  cd analyses/ESD/figures/timeseries\n"
            f"  python generate_figure.py --freq annual --force{land_flag}"
        )
    ds = xr.open_dataset(path)
    try:
        pred = ds["pred"]
        if "member" in pred.dims:
            pred = pred.mean(dim="member", skipna=True)
        pred = pred.transpose("model", "time")
        out: dict[str, np.ndarray] = {}
        for model in pred["model"].values:
            name = str(model)
            vals = np.asarray(pred.sel(model=model).values, dtype=float).ravel()
            out[name] = vals
        return out
    finally:
        ds.close()


def intermodel_std(
    series_by_model: dict[str, np.ndarray],
    models: list[str],
) -> float | None:
    """Mean over years of year-wise nanstd across models (ddof=1)."""
    if len(models) < MIN_MODELS:
        return None
    arrays = []
    for m in models:
        arr = series_by_model.get(m)
        if arr is None:
            continue
        arrays.append(arr)
    if len(arrays) < MIN_MODELS:
        return None
    lengths = {a.size for a in arrays}
    if len(lengths) != 1:
        n = min(lengths)
        arrays = [a[:n] for a in arrays]
    stacked = np.vstack(arrays)  # (n_models, n_time)
    std_t = np.nanstd(stacked, axis=0, ddof=1)
    if not np.any(np.isfinite(std_t)):
        return None
    return float(np.nanmean(std_t))


# ---------------------------------------------------------------------------
# Spread vs percentile
# ---------------------------------------------------------------------------
def panel_spread_curves(
    lookup: dict[tuple[str, str, str, str, str], dict],
    series_by_setting: dict[tuple[str, str], dict[str, np.ndarray]],
    *,
    domain: str,
    metric_key: str,
    percentiles: tuple[float, ...],
) -> tuple[list[dict], set[str], float]:
    """Return (rows for all settings, outliers, fence) for one panel.

    Model ranking uses Hist Perfect bias; the same cumulative sets are scored
    on every mid/end × perfect/imperfect series.
    """
    extents = _panel_model_extents(
        lookup, domain=domain, metric_key=metric_key,
    )
    exclude, fence = _outlier_models(extents)

    available = set.intersection(
        *(set(series) for series in series_by_setting.values())
    )
    biases = _hist_perfect_biases(
        lookup,
        domain=domain,
        metric_key=metric_key,
        exclude=exclude,
        available_models=available,
    )
    rows: list[dict] = []
    if not biases:
        return rows, exclude, fence

    xs = np.asarray(list(biases.values()), dtype=float)
    for p in percentiles:
        if p < 0 or p > 100:
            continue
        threshold = float(np.quantile(xs, p / 100.0))
        selected = sorted(m for m, b in biases.items() if b <= threshold)
        if len(selected) < MIN_MODELS:
            continue
        for period, condition, _label, _color, _ls in SERIES:
            std = intermodel_std(
                series_by_setting[(period, condition)], selected,
            )
            if std is None:
                continue
            rows.append({
                "domain": domain,
                "metric": metric_key,
                "period": period,
                "condition": condition,
                "percentile": float(p),
                "n_models": len(selected),
                "std": std,
            })
    return rows, exclude, fence


def spread_cache_path(cache_dir: Path, grid: str = cc.GRID_ALL) -> Path:
    if grid == cc.GRID_LAND:
        return cache_dir / "spread_vs_percentile_land.csv"
    return cache_dir / SPREAD_CACHE_NAME


def write_spread_cache(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPREAD_CACHE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in SPREAD_CACHE_FIELDS})
    print(f"Wrote {path} ({len(rows)} row(s))", flush=True)


def read_spread_cache(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing spread cache: {path}. Run without --plot-only first."
        )
    rows: list[dict] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "period" not in fields or "condition" not in fields:
            raise RuntimeError(
                f"Spread cache {path} is missing 'period'/'condition'. "
                f"Recompute with --force."
            )
        for row in reader:
            rows.append({
                "domain": row["domain"],
                "metric": row["metric"],
                "period": row["period"],
                "condition": row["condition"],
                "percentile": float(row["percentile"]),
                "n_models": int(row["n_models"]),
                "std": float(row["std"]),
            })
    return rows


def compute_spread_rows(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domains: tuple[str, ...],
    percentiles: tuple[float, ...],
    ts_cache_dir: Path,
    grid: str = cc.GRID_ALL,
) -> list[dict]:
    all_rows: list[dict] = []
    for metric in BIAS_METRICS:
        for domain in domains:
            series_by_setting = {
                (period, condition): load_model_annual_series(
                    ts_cache_dir,
                    domain=domain,
                    metric=metric.key,
                    period=period,
                    condition=condition,
                    grid=grid,
                )
                for period, condition, _label, _color, _ls in SERIES
            }
            rows, exclude, fence = panel_spread_curves(
                lookup,
                series_by_setting,
                domain=domain,
                metric_key=metric.key,
                percentiles=percentiles,
            )
            if exclude:
                details = ", ".join(sorted(exclude))
                print(
                    f"  {domain}/{metric.key}: fence={fence:.2f}; "
                    f"removed {len(exclude)}: {details}",
                    flush=True,
                )
            else:
                print(
                    f"  {domain}/{metric.key}: fence={fence:.2f}; removed 0",
                    flush=True,
                )
            n_p = len({r["percentile"] for r in rows})
            n100 = next(
                (
                    r["n_models"] for r in rows
                    if r["period"] == "end_century"
                    and r["condition"] == "imperfect"
                    and r["percentile"] == 100.0
                ),
                None,
            )
            if rows:
                print(
                    f"  {domain}/{metric.key}: {n_p} percentile point(s); "
                    f"n_models @P100={n100}",
                    flush=True,
                )
            all_rows.extend(rows)
    return all_rows


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def generate_figure(
    rows: list[dict],
    output_dir: Path,
    *,
    domains: tuple[str, ...] = DOMAINS,
    grid: str = cc.GRID_ALL,
) -> None:
    metrics = BIAS_METRICS
    ncols = len(domains)

    by_panel: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in rows:
        if row["domain"] not in domains:
            continue
        key = (row["domain"], row["metric"], row["period"], row["condition"])
        by_panel.setdefault(key, []).append(row)
    for key in by_panel:
        by_panel[key].sort(key=lambda r: r["percentile"])

    fig = plt.figure(figsize=(3.8 * ncols + 0.8, 12.0))
    gs = fig.add_gridspec(
        5, ncols,
        height_ratios=[1.0, 1.0, 0.12, 1.0, 1.0],
        hspace=0.55,
        wspace=0.35,
        left=0.10,
        right=0.90,
        top=0.94,
        bottom=0.10,
    )
    metric_gs_rows = (0, 1, 3, 4)
    axes = np.empty((len(metrics), ncols), dtype=object)

    for row_idx, gs_row in enumerate(metric_gs_rows):
        for col_idx in range(ncols):
            axes[row_idx, col_idx] = fig.add_subplot(gs[gs_row, col_idx])

    row_ymax: list[float] = []
    for row_idx, metric in enumerate(metrics):
        vals: list[float] = []
        for domain in domains:
            for period, condition, _label, _color, _ls in SERIES:
                for r in by_panel.get(
                    (domain, metric.key, period, condition), [],
                ):
                    if np.isfinite(r["std"]):
                        vals.append(float(r["std"]))
        if vals:
            hi = float(np.max(vals)) * 1.08
            if hi <= 0.0:
                hi = 1.0
        else:
            hi = 1.0
        row_ymax.append(hi)

    for row_idx, metric in enumerate(metrics):
        for col_idx, domain in enumerate(domains):
            ax = axes[row_idx, col_idx]
            for period, condition, label, color, linestyle in SERIES:
                panel_rows = by_panel.get(
                    (domain, metric.key, period, condition), [],
                )
                if not panel_rows:
                    continue
                xs = [r["percentile"] for r in panel_rows]
                ys = [r["std"] for r in panel_rows]
                ax.plot(
                    xs, ys,
                    color=color,
                    linewidth=1.6,
                    linestyle=linestyle,
                    zorder=3,
                    label=label,
                )
            ax.axvline(
                100.0 * P25_HIST_PERF,
                color=COLOR_P25,
                linestyle=":",
                linewidth=1.2,
                zorder=2,
            )
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(0.0, row_ymax[row_idx])
            ax.set_xlabel("Hist Perfect bias percentile", fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(YLABELS[metric.key], fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, linestyle=":", linewidth=0.6, color="#dddddd", zorder=0)
            for spine in ax.spines.values():
                spine.set_color("#333333")
            if row_idx == 0:
                ax.set_title(domain, fontweight="bold", fontsize=13, pad=10)

        ax_right = axes[row_idx, -1]
        bbox = ax_right.get_position()
        fig.text(
            min(0.985, bbox.x1 + 0.02),
            bbox.y0 + 0.5 * bbox.height,
            ROW_LABELS.get(metric.key, metric.title),
            rotation=270,
            va="center",
            ha="left",
            fontsize=12,
            fontweight="bold",
        )

    for var_key, metric_keys, row_indices in (
        ("tasmax", TEMP_METRIC_KEYS, (0, 1)),
        ("pr", frozenset({"sdii", "rx1day"}), (2, 3)),
    ):
        top = axes[row_indices[0], 0].get_position()
        bot = axes[row_indices[1], 0].get_position()
        y_mid = 0.5 * (top.y1 + bot.y0)
        fig.text(
            0.015,
            y_mid,
            VAR_GUTTER[var_key],
            rotation=90,
            va="center",
            ha="center",
            fontsize=13,
            fontweight="bold",
        )

    legend_handles = [
        Line2D(
            [0], [0],
            color=color,
            linewidth=1.6, linestyle=linestyle,
            label=label,
        )
        for _period, _condition, label, color, linestyle in SERIES
    ] + [
        Line2D(
            [0], [0],
            color=COLOR_P25, linestyle=":", linewidth=1.2,
            label="Lowest 25% (Hist Perf.)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.005),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = cc.pdf_stem(output_dir / "spread_evolution", grid)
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
        default=SHARED_CACHE,
        help="Shared ESD cache (bias_abs_mean.csv / shards)",
    )
    parser.add_argument(
        "--local-cache-dir",
        type=Path,
        default=LOCAL_CACHE,
        help="Figure-local cache (spread_vs_percentile.csv)",
    )
    parser.add_argument(
        "--timeseries-cache",
        type=Path,
        default=DEFAULT_TS_CACHE,
        help="timeseries annual NetCDF cache directory",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--percentiles",
        nargs="+",
        type=float,
        default=None,
        metavar="P",
        help="Percentile grid (default: 10 15 … 100)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot from local CSV cache only",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute local CSV even if it exists",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)
    percentiles = (
        tuple(args.percentiles)
        if args.percentiles is not None
        else DEFAULT_PERCENTILES
    )

    local_csv = spread_cache_path(args.local_cache_dir, grid=args.grid)

    if args.plot_only:
        print(f"Loading spread cache from {local_csv} …", flush=True)
        rows = read_spread_cache(local_csv)
        available = {r["domain"] for r in rows}
        plot_domains = tuple(d for d in domains if d in available)
        if not plot_domains:
            raise RuntimeError("No spread rows to plot after domain filter.")
        generate_figure(rows, args.output_dir, domains=plot_domains, grid=args.grid)
        return

    if local_csv.is_file() and not args.force:
        print(
            f"Using existing spread cache {local_csv} "
            f"(pass --force to recompute)",
            flush=True,
        )
        rows = read_spread_cache(local_csv)
    else:
        print(f"Loading bias abs-mean cache from {args.cache_dir} (grid={args.grid}) …", flush=True)
        bias_rows = cc.read_bias_abs_mean_cache(args.cache_dir, grid=args.grid)
        bias_rows = cc.filter_by_configured_models(bias_rows)
        selected = cc.resolve_models(None)
        if selected is not None:
            print(
                f"Model filter (config.yaml): {len(selected)} model(s)",
                flush=True,
            )

        available = {r["domain"] for r in bias_rows}
        plot_domains = tuple(d for d in domains if d in available)
        missing = [d for d in domains if d not in available]
        if missing:
            print(
                f"Warning: no bias data for {', '.join(missing)}; "
                f"run build_cache.py --bias-only for missing domains.",
                flush=True,
            )
        if not plot_domains:
            raise RuntimeError("No bias rows after domain filter.")

        print(
            f"Outlier rule: imperfect Tukey fence "
            f"(extent > Q3 + {OUTLIER_IQR_K:g}·IQR on Hist P / Mid I / End I)",
            flush=True,
        )
        print(
            f"Timeseries: mid+end × perfect+imperfect annual from "
            f"{args.timeseries_cache}",
            flush=True,
        )
        lookup = _bias_lookup(bias_rows)
        rows = compute_spread_rows(
            lookup,
            domains=plot_domains,
            percentiles=percentiles,
            ts_cache_dir=args.timeseries_cache,
            grid=args.grid,
        )
        write_spread_cache(local_csv, rows)

    available = {r["domain"] for r in rows}
    plot_domains = tuple(d for d in domains if d in available)
    if not plot_domains:
        raise RuntimeError("No spread rows to plot after domain filter.")
    generate_figure(rows, args.output_dir, domains=plot_domains, grid=args.grid)


if __name__ == "__main__":
    main()
