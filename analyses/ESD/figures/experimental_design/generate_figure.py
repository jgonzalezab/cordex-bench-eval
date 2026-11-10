#!/usr/bin/env python3
"""
Experimental design + predictor-space shift.

Panel (a): ESD chain schematic and six evaluation settings (degradation ladder).
Panel (b): Per-domain predictor distributions (5–95% quantile bands of standardized
grid-point temporal means) with novelty-fraction insets.

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ---------------------------------------------------------------------------
# Project imports (minimal: mappings + config path only)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[4]  # cordex-bench-eval repo root
sys.path.insert(0, str(ROOT / "src"))

from cordex_bench_eval.mappings import GCM_TRAIN, PERIOD_DATES, TRAIN_PERIODS  # noqa: E402

DOMAINS = ("ALPS", "NZ", "SA")
SPATIAL_DIMS = ("lat", "lon")
FILL_THRESHOLD = 1e19
MISSING_FRAC_FOR_T700 = 0.01

# Evaluation settings for panel (b); train is handled separately.
@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    period: str | None  # None => training file
    condition: str | None
    color: str
    linestyle: str
    alpha: float = 0.35

SETTINGS: tuple[Setting, ...] = (
    Setting("train", "Train 1961–1980", None, None, "#222222", "-", alpha=0.5),
    Setting("hist_perfect", "Hist. (perfect)", "historical", "perfect", "#2166ac", "-"),
    Setting("hist_imperfect", "Hist. (imperfect)", "historical", "imperfect", "#2166ac", "--"),
    Setting("mid_perfect", "Mid-c. (perfect)", "mid_century", "perfect", "#1a9850", "-"),
    Setting("mid_imperfect", "Mid-c. (imperfect)", "mid_century", "imperfect", "#1a9850", "--"),
    Setting("end_perfect", "End-c. (perfect)", "end_century", "perfect", "#b2182b", "-"),
    Setting("end_imperfect", "End-c. (imperfect)", "end_century", "imperfect", "#b2182b", "--"),
)

# Rows of the degradation ladder shown in panel (a) (matches Figure 3 ordering).
# Colors match panel (b): blue = historical, green = mid-century, red = end-century.
LADDER_ROWS = (
    ("Historical (Perfect)", "historical", "perfect", "#2166ac"),
    ("Historical (Imperfect)", "historical", "imperfect", "#2166ac"),
    ("Mid Century (Perfect)", "mid_century", "perfect", "#1a9850"),
    ("Mid Century (Imperfect)", "mid_century", "imperfect", "#1a9850"),
    ("End Century (Perfect)", "end_century", "perfect", "#b2182b"),
    ("End Century (Imperfect)", "end_century", "imperfect", "#b2182b"),
)

NOVELTY_SHORT_LABELS = {
    "hist_perfect": "Hist P",
    "hist_imperfect": "Hist I",
    "mid_perfect": "Mid P",
    "mid_imperfect": "Mid I",
    "end_perfect": "End P",
    "end_imperfect": "End I",
}


def default_data_root() -> Path:
    config_path = ROOT / "configs" / "config.json"
    with config_path.open() as fh:
        cfg = json.load(fh)
    return Path(cfg["groundtruth_path"])


def predictor_path(data_root: Path, domain: str, period: str | None, condition: str | None) -> Path:
    gcm = GCM_TRAIN[domain]
    base = data_root / f"{domain}_domain"
    if period is None:
        train_tag = TRAIN_PERIODS["ESD_pseudo_reality"]
        return base / "train/ESD_pseudo_reality/predictors" / f"{gcm}_{train_tag}.nc"
    dates = PERIOD_DATES[period]
    return base / f"test/{period}/predictors/{condition}" / f"{gcm}_{dates}.nc"


def load_predictor(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path)
    ds = ds.drop_vars("time_bnds", errors="ignore")
    for var in ds.data_vars:
        da = ds[var]
        if np.issubdtype(da.dtype, np.floating):
            ds[var] = da.where(da < FILL_THRESHOLD)
    return ds


def pick_temperature_var(train_ds: xr.Dataset) -> str:
    for candidate in ("t_850", "t_700"):
        if candidate not in train_ds:
            continue
        frac = float(train_ds[candidate].isnull().mean())
        if frac <= MISSING_FRAC_FOR_T700:
            return candidate
    return "t_700"


def get_var_da(ds: xr.Dataset, var_name: str) -> xr.DataArray:
    return ds[var_name].transpose("time", *SPATIAL_DIMS)


def training_stats(train_da: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    mean = train_da.mean("time")
    std = train_da.std("time")
    std = std.where(std > 0)
    train_min = train_da.min("time")
    train_max = train_da.max("time")
    return mean, std, train_min, train_max


def standardize(da: xr.DataArray, mean: xr.DataArray, std: xr.DataArray) -> xr.DataArray:
    return (da - mean) / std


def temporal_mean_per_gridpoint(da: xr.DataArray) -> np.ndarray:
    """Mean over time at each grid cell; return flattened values for all cells."""
    tmean = da.mean("time", skipna=True)
    return tmean.values.ravel().astype(float)


def novelty_fraction(test_da: xr.DataArray, train_min: xr.DataArray, train_max: xr.DataArray) -> float:
    below = test_da < train_min
    above = test_da > train_max
    novel = below | above
    valid = test_da.notnull()
    mask = novel & valid
    n_valid = int(valid.sum())
    if n_valid == 0:
        return float("nan")
    return 100.0 * float(mask.sum()) / n_valid


def distribution_stats(daily: np.ndarray) -> dict[str, float]:
    clean = daily[np.isfinite(daily)]
    if clean.size == 0:
        return {"median": np.nan, "std": np.nan, "p5": np.nan, "p95": np.nan}
    return {
        "median": float(np.median(clean)),
        "std": float(np.std(clean)),
        "p5": float(np.percentile(clean, 5)),
        "p95": float(np.percentile(clean, 95)),
    }


def collect_domain_data(data_root: Path, domain: str) -> dict:
    train_path = predictor_path(data_root, domain, None, None)
    train_ds = load_predictor(train_path)
    temp_var = pick_temperature_var(train_ds)
    variables = (temp_var, "q_850")

    train_arrays = {v: get_var_da(train_ds, v) for v in variables}
    stats = {v: training_stats(train_arrays[v]) for v in variables}

    result: dict = {
        "temp_var": temp_var,
        "variables": variables,
        "settings": {},
    }

    for setting in SETTINGS:
        path = predictor_path(data_root, domain, setting.period, setting.condition)
        ds = load_predictor(path)
        per_var = {}
        for var in variables:
            raw = get_var_da(ds, var)
            mean, std, tmin, tmax = stats[var]
            standardized = standardize(raw, mean, std)
            gridpoint_means = temporal_mean_per_gridpoint(standardized)
            dist = distribution_stats(gridpoint_means)
            dist["novelty_fraction"] = novelty_fraction(raw, tmin, tmax)
            per_var[var] = {"gridpoint_means": gridpoint_means, **dist}
        result["settings"][setting.key] = per_var
        ds.close()

    train_ds.close()
    return result


def plot_panel_a(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) ESD experimental design", loc="left", fontweight="bold", fontsize=16, pad=0)

    ax.text(
        0.5, 0.9, "Six evaluation settings",
        ha="center", va="center", fontsize=15, fontweight="bold", transform=ax.transAxes,
    )

    y_start = 0.76
    row_gap = 0.11
    line_x0, line_x1 = 0.40, 0.64

    for i, (label, period, condition, color) in enumerate(LADDER_ROWS):
        y = y_start - i * row_gap
        ls = "-" if condition == "perfect" else "--"
        ax.plot(
            [line_x0, line_x1], [y, y],
            color=color, linestyle=ls, linewidth=2.4,
            transform=ax.transAxes, clip_on=False, solid_capstyle="round",
        )
        ax.text(
            0.03, y, f"{i + 1}. {label}",
            va="center", ha="left", fontsize=13, transform=ax.transAxes,
        )
        ax.text(
            0.66, y, PERIOD_DATES[period],
            va="center", ha="left", fontsize=12.5, color="#555555", transform=ax.transAxes,
        )

    ax.text(
        0.5, 0.0,
        "Perfect = coarsened-RCM predictors  |  Imperfect = raw GCM predictors",
        ha="center", fontsize=12.5, color="#444444", transform=ax.transAxes,
    )


def plot_quantile_band(
    ax: plt.Axes,
    setting_data: dict[str, dict],
    y_idx: int,
    setting: Setting,
) -> None:
    stats = setting_data
    p5, p95, median = stats["p5"], stats["p95"], stats["median"]
    if not np.isfinite(p5):
        return
    y_base = y_idx
    half_h = 0.27
    ax.fill_betweenx(
        [y_base - half_h, y_base + half_h],
        p5, p95,
        color=setting.color,
        alpha=setting.alpha,
        linewidth=0,
    )
    ax.plot(
        [p5, p95],
        [y_base, y_base],
        color=setting.color,
        linestyle=setting.linestyle,
        linewidth=1.5,
    )
    ax.plot(
        [median, median],
        [y_base - half_h, y_base + half_h],
        color=setting.color,
        linewidth=1.2,
        linestyle=setting.linestyle,
        zorder=3,
    )


def plot_novelty_inset(ax: plt.Axes, setting_data: dict[str, dict], setting_keys: tuple[str, ...]) -> None:
    inset = inset_axes(
        ax, width="34%", height="30%", loc="center",
        bbox_to_anchor=(0.3, -0.15, 1, 1), bbox_transform=ax.transAxes, borderpad=0.8,
    )
    labels = []
    values = []
    colors = []
    key_to_setting = {s.key: s for s in SETTINGS}
    for key in setting_keys:
        if key == "train":
            continue
        val = setting_data[key]["novelty_fraction"]
        if np.isfinite(val):
            labels.append(NOVELTY_SHORT_LABELS.get(key, key))
            values.append(val)
            colors.append(key_to_setting[key].color)
    if not values:
        inset.axis("off")
        return
    xpos = np.arange(len(values))
    inset.bar(xpos, values, color=colors, alpha=0.8, width=0.62, edgecolor="white", linewidth=0.4)
    inset.set_xticks(xpos)
    inset.set_xticklabels(labels, fontsize=8, rotation=60, ha="right", rotation_mode="anchor")
    inset.set_ylabel("Novelty %", fontsize=9, labelpad=1)
    inset.tick_params(axis="y", labelsize=8, pad=1)
    inset.tick_params(axis="x", pad=1)
    inset.set_title("Outside train range", fontsize=9.5, pad=3)
    inset.patch.set_alpha(0.92)
    inset.patch.set_facecolor("white")
    for spine in inset.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#bbbbbb")


def variable_label(var: str) -> str:
    if var == "t_850":
        return "Temperature (850 hPa)"
    if var == "t_700":
        return "Temperature (700 hPa)"
    return "Specific humidity (850 hPa)"


def x_axis_label(var: str) -> str:
    return "Standardized grid-point temporal mean"


def plot_panel_b(
    fig: plt.Figure,
    axes: np.ndarray,
    all_data: dict[str, dict],
) -> None:
    test_keys = tuple(s.key for s in SETTINGS if s.key != "train")
    ylabels = [s.label for s in SETTINGS]

    row_vars: list[str] = []
    for domain in DOMAINS:
        temp_var, _ = all_data[domain]["variables"]
        if not row_vars:
            row_vars = [temp_var, "q_850"]

    # Shared x-axis extent from the top row (temperature) for both rows.
    top_lim: list[float] = []
    for domain in DOMAINS:
        var = all_data[domain]["variables"][0]
        for setting in SETTINGS:
            stats = all_data[domain]["settings"][setting.key][var]
            if np.isfinite(stats["p5"]):
                top_lim.extend([stats["p5"], stats["p95"]])
    if top_lim:
        pad = 0.15 * (max(top_lim) - min(top_lim) + 1e-6)
        xlim = (min(top_lim) - pad, max(top_lim) + pad)
    else:
        xlim = (-1.5, 3.2)

    for row in range(2):
        for col, domain in enumerate(DOMAINS):
            data = all_data[domain]
            var = data["variables"][row]
            ax = axes[row, col]
            setting_data = {s.key: data["settings"][s.key][var] for s in SETTINGS}

            for y_idx, setting in enumerate(SETTINGS):
                plot_quantile_band(ax, setting_data[setting.key], y_idx, setting)

            ax.set_yticks(range(len(SETTINGS)))
            if col == 0:
                ax.set_yticklabels(ylabels, fontsize=10.5)
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", left=False)

            ax.set_ylim(-0.6, len(SETTINGS) - 0.4)
            ax.set_xlim(xlim)
            ax.axvline(0.0, color="#888888", linewidth=0.8, linestyle=":", zorder=0)
            ax.tick_params(axis="x", labelsize=12)

            if row == 0:
                ax.set_title(domain, fontweight="bold", fontsize=15, pad=8)
            if row == 1:
                ax.set_xlabel(x_axis_label(var), fontsize=12)

            plot_novelty_inset(ax, setting_data, test_keys)

        axes[row, 0].annotate(
            variable_label(row_vars[row]),
            xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-0.62, 0.5), textcoords="axes fraction",
            va="center", ha="center", rotation=90, fontsize=13,
        )


def write_cache(cache_path: Path, all_data: dict[str, dict]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "domain", "variable", "setting", "median", "std", "p5", "p95", "novelty_fraction",
    ]
    with cache_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for domain in DOMAINS:
            data = all_data[domain]
            for var in data["variables"]:
                for setting in SETTINGS:
                    stats = data["settings"][setting.key][var]
                    writer.writerow({
                        "domain": domain,
                        "variable": var,
                        "setting": setting.key,
                        "median": stats["median"],
                        "std": stats["std"],
                        "p5": stats["p5"],
                        "p95": stats["p95"],
                        "novelty_fraction": stats["novelty_fraction"],
                    })


def generate_figure(data_root: Path, output_dir: Path, cache_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Loading predictor data …")
    all_data = {domain: collect_domain_data(data_root, domain) for domain in DOMAINS}

    write_cache(cache_dir / "experimental_design_domain_stats.csv", all_data)

    fig = plt.figure(figsize=(13.5, 11.0))
    gs = fig.add_gridspec(
        3, 3,
        height_ratios=[0.72, 1.05, 1.05],
        hspace=0.36,
        wspace=0.22,
        left=0.20,
        right=0.98,
        top=0.97,
        bottom=0.07,
    )

    ax_a = fig.add_subplot(gs[0, :])
    plot_panel_a(ax_a)


    axes_b = np.empty((2, 3), dtype=object)
    for row in range(2):
        for col in range(3):
            axes_b[row, col] = fig.add_subplot(gs[row + 1, col])

    plot_panel_b(fig, axes_b, all_data)

    # Panel (b) title just above the domain titles, aligned with panel (a)'s title.
    top = axes_b[0, 0].get_position()
    fig.text(
        ax_a.get_position().x0, top.y1 + 0.045, "(b) Predictor-space shift",
        ha="left", va="bottom", fontweight="bold", fontsize=16,
    )

    stem = output_dir / "experimental_design"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    shared_cache = here.parents[1] / "cache"  # analyses/ESD/cache
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None, help="Predictor data root (default: config.json)")
    parser.add_argument("--output-dir", type=Path, default=here / "figs")
    parser.add_argument("--cache-dir", type=Path, default=shared_cache)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root or default_data_root()
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    generate_figure(data_root, args.output_dir, args.cache_dir)


if __name__ == "__main__":
    main()
