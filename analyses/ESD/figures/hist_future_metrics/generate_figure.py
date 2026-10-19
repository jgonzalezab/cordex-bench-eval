#!/usr/bin/env python3
"""
Historical vs future period abs-mean bias profiles.

One PDF with columns = domains (ALPS, NZ, SA) and rows = Bias Mean / Bias TXx /
Bias SDII / Bias Rx1day (spacer between temperature and precipitation).

For each model:
  x = abs-mean bias in historical perfect
  y = abs-mean bias in the selected experiments
  vertical line at x joining those experiments

``--settings all`` (default): Hist I / Mid P / Mid I / End P / End I
``--settings perfect``: Mid P / End P
``--settings imperfect``: Mid I / End I

Requires the shared bias cache from analyses/ESD/cache/build_cache.py
(``bias_abs_mean_*.csv``). See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"
LOCAL_CACHE = HERE / "cache"
ROOT = HERE.parents[3]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
BIAS_METRICS = cc.BIAS_METRICS

COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"
P25_HIST_PERF = 0.25
COLOR_P25 = "#444444"
N_SHORT_LINE = 3

SETTINGS_ALL = "all"
SETTINGS_PERFECT = "perfect"
SETTINGS_IMPERFECT = "imperfect"
SETTING_CHOICES = (SETTINGS_ALL, SETTINGS_PERFECT, SETTINGS_IMPERFECT)

# (period, condition) for x-axis; y-axis settings depend on ``--settings``.
X_SETTING = ("historical", "perfect")
YSetting = tuple[str, str, str, str]  # period, condition, legend label, marker
Y_SETTINGS_ALL: tuple[YSetting, ...] = (
    ("historical", "imperfect", "Hist Imperf.", "o"),
    ("mid_century", "perfect", "Mid Perf.", "s"),
    ("mid_century", "imperfect", "Mid Imperf.", "D"),
    ("end_century", "perfect", "End Perf.", "^"),
    ("end_century", "imperfect", "End Imperf.", "v"),
)
Y_SETTINGS_BY_MODE: dict[str, tuple[YSetting, ...]] = {
    SETTINGS_ALL: Y_SETTINGS_ALL,
    SETTINGS_PERFECT: tuple(
        s for s in Y_SETTINGS_ALL if s[1] == "perfect"
    ),
    SETTINGS_IMPERFECT: tuple(
        s for s in Y_SETTINGS_ALL
        if s[1] == "imperfect" and s[0] != "historical"
    ),
}
Y_AXIS_LABELS = {
    SETTINGS_ALL: "Bias in Other Settings",
    SETTINGS_PERFECT: "Bias in Perfect",
    SETTINGS_IMPERFECT: "Bias in Imperfect",
}
OUTPUT_STEMS = {
    SETTINGS_ALL: "hist_future_metrics",
    SETTINGS_PERFECT: "hist_future_metrics_perfect",
    SETTINGS_IMPERFECT: "hist_future_metrics_imperfect",
}

TEMP_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})
ROW_LABELS = {
    "mean_tasmax": "Bias Mean",
    "txx": "Bias TXx",
    "sdii": "Bias SDII",
    "rx1day": "Bias Rx1day",
}
VAR_GUTTER = {
    "tasmax": r"Tasmax [K]",
    "pr": r"Pr [mm/day]",
}


def _class_color(model_class: str) -> str:
    return COLOR_GEN if model_class == "generative" else COLOR_DET


def _bias_lookup(rows: list[dict]) -> dict[tuple[str, str, str, str, str], dict]:
    """Key: (domain, metric, model, period, condition) -> row."""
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


# Tukey fence multiplier for per-panel outlier removal.
# For each subplot, a model's extent = max abs-mean bias over Hist Perf. and the
# five future settings; models with extent > Q3 + OUTLIER_IQR_K·IQR are omitted.
#
# Models removed with the current cache (recomputed at runtime; listed here for
# reference — exact set can change if the bias cache changes):
#
#   Temperature (mean_tasmax / txx)
#     ALPS/mean_tasmax: ANN, CorrDiff-TW1_NTNU-CWA, CorrDiff-TW1_NTNU-CWA-orog,
#                       DeepESD_IDL, spaGAN
#     NZ/mean_tasmax:   ANN, DeepESD_IDL
#     SA/mean_tasmax:   DeepESD-IFCAv1, DeepESD-IFCAv1-orog, DeepESD_IDL, ViT-IFCAv1
#     ALPS/txx:         ANN, DeepESD_IDL
#     NZ/txx:           ANN
#     SA/txx:           DeepESD-IFCAv1, DeepESD_IDL, ViT-IFCAv1
#
#   Precipitation (sdii / rx1day)
#     ALPS/sdii:        (none)
#     NZ/sdii:          (none)
#     SA/sdii:          deepsensor_bas
#     ALPS/rx1day:      DeepESD_IDL
#     NZ/rx1day:        (none)
#     SA/rx1day:        (none)
OUTLIER_IQR_K = 1.5


def _plotted_bias_values(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    model: str,
    y_settings: tuple[YSetting, ...],
) -> list[float]:
    """Abs-mean bias values that appear as plotted coordinates for a model."""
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
    """Max abs-mean bias of a model over Hist Perf. and the plotted y-settings."""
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
    y_settings: tuple[YSetting, ...],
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
    """Models with extent > Q3 + k·IQR (Tukey upper fence)."""
    if len(extents) < 4:
        return set(), float("inf")
    arr = np.asarray(list(extents.values()), dtype=float)
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    fence = float(q3 + k * (q3 - q1))
    removed = {m for m, v in extents.items() if v > fence}
    return removed, fence


def _panel_values(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    y_settings: tuple[YSetting, ...],
    exclude: set[str] | None = None,
) -> tuple[list[float], list[float]]:
    """Return (xs, ys) of plotted points for axis-limit calculation."""
    exclude = exclude or set()
    xs: list[float] = []
    ys: list[float] = []
    models = sorted({
        key[2] for key in lookup
        if key[0] == domain and key[1] == metric_key and key[2] not in exclude
    })
    for model in models:
        x_row = lookup.get((domain, metric_key, model, *X_SETTING))
        if x_row is None or not np.isfinite(x_row["abs_mean_bias"]):
            continue
        x = float(x_row["abs_mean_bias"])
        have_y = False
        for period, condition, _label, _marker in y_settings:
            y_row = lookup.get((domain, metric_key, model, period, condition))
            if y_row is None or not np.isfinite(y_row["abs_mean_bias"]):
                continue
            ys.append(float(y_row["abs_mean_bias"]))
            have_y = True
        if have_y:
            xs.append(x)
    return xs, ys


def _padded_limit(values: list[float], *, pad_frac: float = 0.08) -> float:
    """Upper axis limit from non-negative values, with padding."""
    finite = [v for v in values if np.isfinite(v)]
    if not finite:
        return 1.0
    hi = float(np.max(finite))
    if hi <= 0.0:
        return 1.0
    return hi * (1.0 + pad_frac)


def _panel_axis_hi(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    y_settings: tuple[YSetting, ...],
    exclude: set[str] | None = None,
) -> float:
    xs, ys = _panel_values(
        lookup, domain=domain, metric_key=metric_key,
        y_settings=y_settings, exclude=exclude,
    )
    return max(_padded_limit(xs), _padded_limit(ys))


def _paired_axis_hi(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
) -> float:
    """Shared upper limit for the matching Perfect / Imperfect panels."""
    his: list[float] = []
    for mode in (SETTINGS_PERFECT, SETTINGS_IMPERFECT):
        y_settings = Y_SETTINGS_BY_MODE[mode]
        extents = _panel_model_extents(
            lookup, domain=domain, metric_key=metric_key, y_settings=y_settings,
        )
        exclude, _fence = _outlier_models(extents)
        his.append(
            _panel_axis_hi(
                lookup, domain=domain, metric_key=metric_key,
                y_settings=y_settings, exclude=exclude,
            )
        )
    return max(his)


def _hist_perfect_p25(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
) -> float | None:
    """X-value below which 25% of DL models lie (historical perfect bias)."""
    xs: list[float] = []
    models = {
        key[2] for key in lookup
        if key[0] == domain and key[1] == metric_key
    }
    for model in models:
        x_row = lookup.get((domain, metric_key, model, *X_SETTING))
        if x_row is None or not np.isfinite(x_row["abs_mean_bias"]):
            continue
        xs.append(float(x_row["abs_mean_bias"]))
    if not xs:
        return None
    return float(np.quantile(xs, P25_HIST_PERF))


def _model_hist_and_ys(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    model: str,
    y_settings: tuple[YSetting, ...],
) -> tuple[float, list[float], dict] | None:
    """Return (hist-perfect x, y-setting values, x-row) if the model can be plotted."""
    x_row = lookup.get((domain, metric_key, model, *X_SETTING))
    if x_row is None or not np.isfinite(x_row["abs_mean_bias"]):
        return None
    ys: list[float] = []
    for period, condition, _label, _marker in y_settings:
        y_row = lookup.get((domain, metric_key, model, period, condition))
        if y_row is None or not np.isfinite(y_row["abs_mean_bias"]):
            continue
        ys.append(float(y_row["abs_mean_bias"]))
    if not ys:
        return None
    return float(x_row["abs_mean_bias"]), ys, x_row


def _line_length(ys: list[float]) -> float:
    """Length of the vertical line joining the plotted evaluation settings."""
    return float(max(ys) - min(ys))


def _select_short_line_models(
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    y_settings: tuple[YSetting, ...],
    exclude: set[str] | None = None,
    n_keep: int = N_SHORT_LINE,
) -> tuple[float | None, list[dict]]:
    """Top ``n_keep`` models at/left of P25 with the shortest evaluation lines."""
    exclude = exclude or set()
    p25 = _hist_perfect_p25(lookup, domain=domain, metric_key=metric_key)
    if p25 is None:
        return None, []

    models = sorted({
        key[2] for key in lookup
        if key[0] == domain and key[1] == metric_key and key[2] not in exclude
    })
    candidates: list[dict] = []
    for model in models:
        parsed = _model_hist_and_ys(
            lookup, domain=domain, metric_key=metric_key, model=model,
            y_settings=y_settings,
        )
        if parsed is None:
            continue
        x, ys, x_row = parsed
        if x > p25:
            continue
        candidates.append({
            "model": model,
            "model_class": str(x_row["model_class"]),
            "uses_orography": bool(x_row["uses_orography"]),
            "hist_perfect_bias": x,
            "line_length": _line_length(ys),
            "y_min": float(min(ys)),
            "y_max": float(max(ys)),
        })

    candidates.sort(
        key=lambda row: (row["line_length"], row["hist_perfect_bias"], row["model"]),
    )
    selected = []
    for rank, row in enumerate(candidates[:n_keep], start=1):
        selected.append({**row, "rank": rank, "p25": p25, "n_below_p25": len(candidates)})
    return p25, selected


SHORT_LINE_FIELDS = (
    "settings", "domain", "metric", "rank", "model", "model_class",
    "uses_orography", "hist_perfect_bias", "line_length", "y_min", "y_max",
    "p25", "n_below_p25",
)


def short_line_cache_path(cache_dir: Path, grid: str = cc.GRID_ALL) -> Path:
    if grid == cc.GRID_LAND:
        return cache_dir / "short_line_models_land.csv"
    return cache_dir / "short_line_models.csv"


def _load_short_line_cache(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_short_line_cache(
    path: Path,
    rows: list[dict],
    *,
    settings: str,
) -> None:
    """Replace rows for ``settings`` and keep rows from other settings modes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = [
        row for row in _load_short_line_cache(path)
        if row.get("settings") != settings
    ]
    merged = kept + [
        {field: row[field] for field in SHORT_LINE_FIELDS}
        for row in rows
    ]
    domain_order = {name: idx for idx, name in enumerate(DOMAINS)}
    merged.sort(
        key=lambda row: (
            str(row["settings"]),
            domain_order.get(str(row["domain"]), 99),
            str(row["metric"]),
            int(row["rank"]),
        ),
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHORT_LINE_FIELDS)
        writer.writeheader()
        writer.writerows(merged)
    print(f"Wrote {path} ({len(rows)} row(s) for settings={settings})", flush=True)


def _scatter_point(ax, x: float, y: float, *, color: str, marker: str, orog: bool) -> None:
    ax.scatter(
        [x], [y],
        s=8 if orog else 10,
        marker=marker,
        facecolors="none" if orog else color,
        edgecolors=color,
        linewidths=0.6 if orog else 0.35,
        zorder=3,
    )


def plot_panel(
    ax,
    lookup: dict[tuple[str, str, str, str, str], dict],
    *,
    domain: str,
    metric_key: str,
    y_settings: tuple[YSetting, ...],
    ylabel: str,
    exclude: set[str] | None = None,
) -> None:
    exclude = exclude or set()
    models = sorted({
        key[2] for key in lookup
        if key[0] == domain and key[1] == metric_key and key[2] not in exclude
    })

    for model in models:
        x_key = (domain, metric_key, model, *X_SETTING)
        x_row = lookup.get(x_key)
        if x_row is None or not np.isfinite(x_row["abs_mean_bias"]):
            continue
        x = float(x_row["abs_mean_bias"])
        color = _class_color(str(x_row["model_class"]))
        orog = bool(x_row["uses_orography"])

        ys: list[float] = []
        markers: list[str] = []
        for period, condition, _label, marker in y_settings:
            y_row = lookup.get((domain, metric_key, model, period, condition))
            if y_row is None or not np.isfinite(y_row["abs_mean_bias"]):
                continue
            ys.append(float(y_row["abs_mean_bias"]))
            markers.append(marker)

        if not ys:
            continue

        ax.plot(
            [x] * len(ys), ys,
            color=color, linewidth=0.7, alpha=0.55, zorder=2,
        )
        for y, marker in zip(ys, markers):
            _scatter_point(ax, x, y, color=color, marker=marker, orog=orog)

    ax.axhline(0.0, color="#bbbbbb", linewidth=0.5, zorder=1)
    ax.axvline(0.0, color="#bbbbbb", linewidth=0.5, zorder=1)
    x_p25 = _hist_perfect_p25(lookup, domain=domain, metric_key=metric_key)
    if x_p25 is not None:
        ax.axvline(
            x_p25,
            color=COLOR_P25,
            linewidth=1.0,
            linestyle="--",
            zorder=1.6,
        )
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=9, pad=2)
    ax.set_xlabel("Bias in Hist Perf.", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)


def _draw_diagonal(ax) -> None:
    """Black y=x reference line (assumes matching x/y limits)."""
    ax.axline(
        (0.0, 0.0),
        slope=1.0,
        color="black",
        linewidth=1.0,
        linestyle="-",
        zorder=1.5,
    )


def generate_figure(
    rows: list[dict],
    output_dir: Path,
    *,
    domains: tuple[str, ...] = DOMAINS,
    settings: str = SETTINGS_ALL,
    local_cache_dir: Path = LOCAL_CACHE,
    grid: str = cc.GRID_ALL,
) -> None:
    lookup = _bias_lookup(rows)
    metrics = BIAS_METRICS
    ncols = len(domains)
    y_settings = Y_SETTINGS_BY_MODE[settings]
    ylabel = Y_AXIS_LABELS[settings]

    # rows: mean, txx, spacer, sdii, rx1day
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

    print(
        f"Outlier rule: per-panel Tukey fence "
        f"(extent > Q3 + {OUTLIER_IQR_K:g}·IQR on max bias over plotted settings; "
        f"settings={settings})",
        flush=True,
    )
    short_line_rows: list[dict] = []
    for row_idx, metric in enumerate(metrics):
        for col_idx, domain in enumerate(domains):
            ax = axes[row_idx, col_idx]
            extents = _panel_model_extents(
                lookup, domain=domain, metric_key=metric.key,
                y_settings=y_settings,
            )
            exclude, fence = _outlier_models(extents)
            if exclude:
                details = ", ".join(
                    f"{m} (max={extents[m]:.2f})"
                    for m in sorted(exclude)
                )
                print(
                    f"  {domain}/{metric.key}: fence={fence:.2f}; "
                    f"removed {len(exclude)}: {details}",
                    flush=True,
                )
            else:
                print(
                    f"  {domain}/{metric.key}: fence={fence:.2f}; "
                    f"removed 0",
                    flush=True,
                )

            plot_panel(
                ax, lookup,
                domain=domain,
                metric_key=metric.key,
                y_settings=y_settings,
                ylabel=ylabel,
                exclude=exclude,
            )
            _p25, selected = _select_short_line_models(
                lookup,
                domain=domain,
                metric_key=metric.key,
                y_settings=y_settings,
                exclude=exclude,
            )
            if selected:
                detail = ", ".join(
                    f"{row['rank']}.{row['model']} (L={row['line_length']:.3g})"
                    for row in selected
                )
                print(
                    f"  {domain}/{metric.key}: P25={_p25:.3g}; "
                    f"{selected[0]['n_below_p25']} below; shortest {detail}",
                    flush=True,
                )
            else:
                print(
                    f"  {domain}/{metric.key}: no models at/left of P25",
                    flush=True,
                )
            for row in selected:
                short_line_rows.append({
                    "settings": settings,
                    "domain": domain,
                    "metric": metric.key,
                    **row,
                })
            if settings in (SETTINGS_PERFECT, SETTINGS_IMPERFECT):
                # Same (x, y) limits as the matching panel in the other figure.
                hi = _paired_axis_hi(
                    lookup, domain=domain, metric_key=metric.key,
                )
            else:
                hi = _panel_axis_hi(
                    lookup, domain=domain, metric_key=metric.key,
                    y_settings=y_settings, exclude=exclude,
                )
            ax.set_xlim(0.0, hi)
            ax.set_ylim(0.0, hi)
            _draw_diagonal(ax)
            if row_idx == 0:
                ax.set_title(domain, fontweight="bold", fontsize=13, pad=10)

        # Right-side row label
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

    # Left variable gutters (tasmax / pr)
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

    legend_row1 = [
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="none", markeredgecolor="#666666",
            markersize=5, label="With orography",
        ),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="#666666", markeredgecolor="#666666",
            markersize=5, label="No orography",
        ),
        Line2D(
            [0], [0], color=COLOR_P25, linestyle="--", linewidth=1.2,
            label="Lowest 25% (Hist Perf.)",
        ),
    ]
    legend_row2 = [
        Line2D(
            [0], [0], marker=marker, color="w",
            markerfacecolor="#666666", markeredgecolor="#666666",
            markersize=5, linestyle="None", label=label,
        )
        for _period, _condition, label, marker in y_settings
    ]

    # Two-row legend: class/orography on top, setting markers below.
    legend1 = fig.legend(
        handles=legend_row1,
        loc="lower center",
        ncol=len(legend_row1),
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.035),
    )
    fig.add_artist(legend1)
    fig.legend(
        handles=legend_row2,
        loc="lower center",
        ncol=len(legend_row2),
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.005),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = cc.pdf_stem(output_dir / OUTPUT_STEMS[settings], grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")
    save_short_line_cache(
        short_line_cache_path(local_cache_dir, grid=grid),
        short_line_rows,
        settings=settings,
    )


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
        help="Figure-local cache (short_line_models.csv)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=SETTING_CHOICES,
        default=[SETTINGS_ALL],
        help=(
            "Y-axis experiments. all: Hist I / Mid P / Mid I / End P / End I "
            "(default). perfect: Mid P / End P. imperfect: Mid I / End I. "
            "Pass several names to write one PDF per choice."
        ),
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)

    print(f"Loading bias abs-mean cache from {args.cache_dir} (grid={args.grid}) …", flush=True)
    print(f"Settings: {', '.join(args.settings)}", flush=True)
    rows = cc.read_bias_abs_mean_cache(args.cache_dir, grid=args.grid)
    rows = cc.filter_by_configured_models(rows)
    selected = cc.resolve_models(None)
    if selected is not None:
        print(f"Model filter (config.yaml): {len(selected)} model(s)", flush=True)

    available = {r["domain"] for r in rows}
    plot_domains = tuple(d for d in domains if d in available)
    missing = [d for d in domains if d not in available]
    if missing:
        print(
            f"Warning: no bias data for {', '.join(missing)}; "
            f"run build_cache.py --bias-only for missing domains.",
            flush=True,
        )
    if not plot_domains:
        raise RuntimeError("No bias rows to plot after domain filter.")

    for settings in dict.fromkeys(args.settings):
        generate_figure(
            rows, args.output_dir, domains=plot_domains, settings=settings,
            local_cache_dir=args.local_cache_dir, grid=args.grid,
        )


if __name__ == "__main__":
    main()
