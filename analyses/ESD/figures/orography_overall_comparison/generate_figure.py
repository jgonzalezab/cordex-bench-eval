#!/usr/bin/env python3
"""
Paired orography comparison (no-orog → with-orog) of period abs-mean bias.

One PDF with columns = Mid Imperfect / End Perfect / End Imperfect and
rows = Bias Mean / Bias TXx / Bias SDII / Bias Rx1day (spacer between
temperature and precipitation). Each panel is a horizontal dumbbell per
architecture family; values are the domain-mean of abs-mean |bias|.

Optional ``--per-domain`` also writes one PDF per domain with the same grid.

Requires the shared bias cache from analyses/ESD/cache/build_cache.py
(``bias_abs_mean_*.csv``). See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import wilcoxon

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
COLOR_IMPROVE = "#2166ac"
COLOR_WORSEN = "#b2182b"
COLOR_NEUTRAL = "#888888"

FONT_TITLE = 13.0
FONT_LABEL = 11.0
FONT_TICK = 10.0

OVERALL_DOMAIN = "overall"
CACHE_PAIRS = "pairs.csv"
CACHE_SUMMARY = "pairs_summary.csv"
OUTPUT_STEM = "orography_overall_comparison"

TEMP_METRIC_KEYS = frozenset({"mean_tasmax", "txx"})
# Same quantity names as hist_future_metrics / agreement_biases / cc.BIAS_METRICS.
ROW_LABELS = {
    "mean_tasmax": "Bias Mean",
    "txx": "Bias TXx",
    "sdii": "Bias SDII",
    "rx1day": "Bias Rx1day",
}
XLABELS = {m.key: m.ylabel for m in BIAS_METRICS}
VAR_GUTTER = {
    "tasmax": r"Tasmax [K]",
    "pr": r"Pr [mm/day]",
}

# Omit these families from the named tasmax rows only. They have high abs-mean
# bias in some evaluation settings, which stretches the shared x-limit and
# hides the other pairs. Precipitation rows are left untouched.
HIDDEN_PAIRS: dict[str, frozenset[str]] = {
    "mean_tasmax": frozenset({"DeepESD-IFCAv1"}),
    "txx": frozenset({"ANN"}),
}

PAIR_FIELDS = (
    "base", "model_class", "no_orog", "with_orog",
    "setting", "metric", "domain",
    "no_orog_value", "with_orog_value", "delta", "improvement_pct",
)
SUMMARY_FIELDS = (
    "metric", "setting", "domain", "n_pairs",
    "mean_improvement_pct", "wilcoxon_p",
)


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    period: str
    condition: str


SETTINGS: tuple[Setting, ...] = (
    Setting("mid_imperfect", "Mid Imperf.", "mid_century", "imperfect"),
    Setting("end_perfect", "End Perf.", "end_century", "perfect"),
    Setting("end_imperfect", "End Imperf.", "end_century", "imperfect"),
)
SETTING_BY_KEY = {s.key: s for s in SETTINGS}


@dataclass(frozen=True)
class OroPair:
    base: str
    no_orog: str
    with_orog: str
    model_class: str


def default_paths() -> tuple[Path, Path, Path]:
    return cc.default_paths()


def pair_family(name: str) -> str:
    """Architecture family used to match no-orog / with-orog siblings."""
    base = cc.base_model_name(name)
    if base.endswith("-orog"):
        return base[:-5]
    if base.endswith("_orog"):
        return base[:-5]
    return base


def _class_sort_key(model_class: str) -> int:
    return 0 if model_class == "deterministic" else 1


def discover_orog_pairs(catalog_models: list[dict]) -> list[OroPair]:
    """Complete no-orog / with-orog pairs keyed by architecture family."""
    by_family: dict[str, dict[str, dict]] = {}
    for meta in catalog_models:
        family = pair_family(meta["name"])
        by_family.setdefault(family, {})[meta["name"]] = meta

    pairs: list[OroPair] = []
    for family, variants in by_family.items():
        no_orog = [name for name, meta in variants.items() if not meta["uses_orography"]]
        with_orog = [name for name, meta in variants.items() if meta["uses_orography"]]
        if len(no_orog) != 1 or len(with_orog) != 1:
            continue
        no_meta = variants[no_orog[0]]
        mclass = cc.model_class(no_orog[0], probabilistic=no_meta["probabilistic"])
        pairs.append(OroPair(
            base=family,
            no_orog=no_orog[0],
            with_orog=with_orog[0],
            model_class=mclass,
        ))
    pairs.sort(key=lambda p: (_class_sort_key(p.model_class), p.base.lower()))
    return pairs


def selected_catalog_models(
    catalog_path: Path,
    cli_models: list[str] | None,
) -> list[dict]:
    models = cc.load_catalog_models(catalog_path)
    selected = cc.resolve_models(cli_models)
    if selected is not None:
        selected_set = set(selected)
        models = [m for m in models if m["name"] in selected_set]
    return models


def _bias_lookup(rows: list[dict]) -> dict[tuple[str, str, str, str, str], float]:
    """Key: (domain, metric, model, period, condition) -> abs_mean_bias."""
    out: dict[tuple[str, str, str, str, str], float] = {}
    for row in rows:
        key = (
            row["domain"],
            row["metric"],
            row["model"],
            row["period"],
            row["condition"],
        )
        out[key] = float(row["abs_mean_bias"])
    return out


def _pair_values(
    pair: OroPair,
    lookup: dict[tuple[str, str, str, str, str], float],
    *,
    metric_key: str,
    setting: Setting,
    domains: tuple[str, ...],
) -> tuple[float, float] | None:
    """Domain-mean abs-mean |bias| for both siblings, or None if incomplete."""
    no_vals: list[float] = []
    orog_vals: list[float] = []
    for domain in domains:
        no_v = lookup.get(
            (domain, metric_key, pair.no_orog, setting.period, setting.condition),
        )
        orog_v = lookup.get(
            (domain, metric_key, pair.with_orog, setting.period, setting.condition),
        )
        if (
            no_v is None or orog_v is None
            or not np.isfinite(no_v) or not np.isfinite(orog_v)
        ):
            return None
        no_vals.append(no_v)
        orog_vals.append(orog_v)
    return float(np.mean(no_vals)), float(np.mean(orog_vals))


def _wilcoxon_p(deltas: list[float]) -> float:
    if len(deltas) < 5:
        return float("nan")
    try:
        result = wilcoxon(
            np.asarray(deltas, dtype=float),
            alternative="less",
            zero_method="wilcox",
        )
        return float(result.pvalue)
    except ValueError:
        return float("nan")


def build_pair_tables(
    pairs: list[OroPair],
    lookup: dict[tuple[str, str, str, str, str], float],
    *,
    domains: tuple[str, ...],
) -> tuple[list[dict], list[dict]]:
    """Overall (domain-mean) and per-domain paired rows + Wilcoxon summaries."""
    pair_rows: list[dict] = []
    summary_rows: list[dict] = []

    domain_groups: list[tuple[str, tuple[str, ...]]] = [
        (OVERALL_DOMAIN, domains),
        *[(d, (d,)) for d in domains],
    ]

    for domain_key, group in domain_groups:
        for metric in BIAS_METRICS:
            for setting in SETTINGS:
                deltas: list[float] = []
                improvements: list[float] = []
                n_pairs = 0
                for pair in pairs:
                    values = _pair_values(
                        pair, lookup,
                        metric_key=metric.key,
                        setting=setting,
                        domains=group,
                    )
                    if values is None:
                        continue
                    no_val, orog_val = values
                    delta = orog_val - no_val
                    improvement = (
                        (no_val - orog_val) / no_val * 100.0
                        if no_val > 0 else float("nan")
                    )
                    pair_rows.append({
                        "base": pair.base,
                        "model_class": pair.model_class,
                        "no_orog": pair.no_orog,
                        "with_orog": pair.with_orog,
                        "setting": setting.key,
                        "metric": metric.key,
                        "domain": domain_key,
                        "no_orog_value": no_val,
                        "with_orog_value": orog_val,
                        "delta": delta,
                        "improvement_pct": improvement,
                    })
                    n_pairs += 1
                    if np.isfinite(delta):
                        deltas.append(delta)
                    if np.isfinite(improvement):
                        improvements.append(improvement)

                summary_rows.append({
                    "metric": metric.key,
                    "setting": setting.key,
                    "domain": domain_key,
                    "n_pairs": n_pairs,
                    "mean_improvement_pct": (
                        float(np.mean(improvements)) if improvements else float("nan")
                    ),
                    "wilcoxon_p": _wilcoxon_p(deltas),
                })

    return pair_rows, summary_rows


def cache_paths(cache_dir: Path, grid: str = cc.GRID_ALL) -> tuple[Path, Path]:
    if grid == cc.GRID_LAND:
        return cache_dir / "pairs_land.csv", cache_dir / "pairs_summary_land.csv"
    return cache_dir / CACHE_PAIRS, cache_dir / CACHE_SUMMARY


def write_cache(
    cache_dir: Path,
    pair_rows: list[dict],
    summary_rows: list[dict],
    grid: str = cc.GRID_ALL,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs_path, summary_path = cache_paths(cache_dir, grid=grid)

    with pairs_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PAIR_FIELDS))
        writer.writeheader()
        writer.writerows(pair_rows)
    print(f"Wrote {pairs_path} ({len(pair_rows)} rows)", flush=True)

    with summary_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote {summary_path} ({len(summary_rows)} rows)", flush=True)


def read_cache(cache_dir: Path, grid: str = cc.GRID_ALL) -> tuple[list[dict], list[dict]]:
    pairs_path, summary_path = cache_paths(cache_dir, grid=grid)
    if not pairs_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"Incomplete local cache in {cache_dir}. "
            "Run without --plot-only to build it from bias_abs_mean_*.csv.",
        )

    pair_rows: list[dict] = []
    with pairs_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            for col in ("no_orog_value", "with_orog_value", "delta", "improvement_pct"):
                row[col] = (
                    float(row[col]) if row[col] not in {"", "nan"} else float("nan")
                )
            pair_rows.append(row)

    summary_rows: list[dict] = []
    with summary_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            row["n_pairs"] = int(row["n_pairs"])
            row["mean_improvement_pct"] = (
                float(row["mean_improvement_pct"])
                if row["mean_improvement_pct"] not in {"", "nan"}
                else float("nan")
            )
            row["wilcoxon_p"] = (
                float(row["wilcoxon_p"])
                if row["wilcoxon_p"] not in {"", "nan"}
                else float("nan")
            )
            summary_rows.append(row)

    return pair_rows, summary_rows


def _pair_order(pair_rows: list[dict], *, domain: str) -> list[OroPair]:
    """Stable y-axis order: deterministic then generative, then name."""
    seen: dict[str, OroPair] = {}
    for row in pair_rows:
        if row["domain"] != domain:
            continue
        if row["base"] in seen:
            continue
        seen[row["base"]] = OroPair(
            base=row["base"],
            no_orog=row["no_orog"],
            with_orog=row["with_orog"],
            model_class=row["model_class"],
        )
    return sorted(
        seen.values(),
        key=lambda p: (_class_sort_key(p.model_class), p.base.lower()),
    )


def plot_dumbbell_panel(
    ax: plt.Axes,
    pair_rows: list[dict],
    *,
    metric_key: str,
    setting_key: str,
    domain: str,
    pair_order: list[OroPair],
    show_yticklabels: bool,
) -> list[float]:
    by_base = {
        row["base"]: row
        for row in pair_rows
        if (
            row["metric"] == metric_key
            and row["setting"] == setting_key
            and row["domain"] == domain
        )
    }
    xs: list[float] = []
    n = len(pair_order)
    if n == 0:
        ax.set_axis_off()
        ax.text(
            0.5, 0.5, "no pairs",
            transform=ax.transAxes, ha="center", va="center", fontsize=8,
        )
        return xs

    for y_idx, pair in enumerate(pair_order):
        row = by_base.get(pair.base)
        if row is None:
            continue
        no_v = row["no_orog_value"]
        orog_v = row["with_orog_value"]
        if not np.isfinite(no_v) or not np.isfinite(orog_v):
            continue
        xs.extend([no_v, orog_v])
        color = COLOR_GEN if pair.model_class == "generative" else COLOR_DET
        if orog_v < no_v:
            line_color = COLOR_IMPROVE
        elif orog_v > no_v:
            line_color = COLOR_WORSEN
        else:
            line_color = COLOR_NEUTRAL
        ax.plot(
            [no_v, orog_v], [y_idx, y_idx],
            color=line_color, linewidth=1.8, zorder=1, alpha=0.85,
        )
        ax.scatter(
            [no_v], [y_idx],
            s=46, color=color, marker="o",
            edgecolors="white", linewidths=0.4, zorder=2,
        )
        ax.scatter(
            [orog_v], [y_idx],
            s=46, facecolors="none", edgecolors=color, marker="o",
            linewidths=1.3, zorder=3,
        )

    ax.set_yticks(np.arange(n))
    if show_yticklabels:
        ax.set_yticklabels([p.base.replace("_", "-") for p in pair_order], fontsize=FONT_LABEL)
    else:
        ax.set_yticklabels([])
    ax.set_ylim(n - 0.5, -0.5)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6, color="#dddddd", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=FONT_TICK)
    for spine in ax.spines.values():
        spine.set_color("#333333")
    return xs


def _visible_pairs(pair_order: list[OroPair], metric_key: str) -> list[OroPair]:
    hidden = HIDDEN_PAIRS.get(metric_key, frozenset())
    return [p for p in pair_order if p.base not in hidden]


def generate_figure(
    pair_rows: list[dict],
    summary_rows: list[dict],
    output_dir: Path,
    *,
    domain: str,
    stem: str,
    grid: str = cc.GRID_ALL,
) -> None:
    metrics = BIAS_METRICS
    ncols = len(SETTINGS)
    pair_order = _pair_order(pair_rows, domain=domain)
    _ = summary_rows

    n_pairs = max(len(pair_order), 8)
    # Compact canvas with large fonts, so the figure fills a page at readable size.
    fig = plt.figure(figsize=(2.15 * ncols + 2.0, 0.17 * n_pairs * 4 + 2.6))
    gs = fig.add_gridspec(
        4, ncols,
        hspace=0.25,
        wspace=0.12,
        left=0.25,
        right=0.93,
        top=0.955,
        bottom=0.10,
    )
    axes = np.empty((len(metrics), ncols), dtype=object)
    for row_idx in range(len(metrics)):
        for col_idx in range(ncols):
            axes[row_idx, col_idx] = fig.add_subplot(gs[row_idx, col_idx])

    for row_idx, metric in enumerate(metrics):
        row_pairs = _visible_pairs(pair_order, metric.key)
        hidden = HIDDEN_PAIRS.get(metric.key, frozenset())
        if hidden:
            print(
                f"  {metric.key}: omitting {', '.join(sorted(hidden))} "
                f"(high bias in some settings; would hide other pairs)",
                flush=True,
            )
        collected: list[float] = []
        for col_idx, setting in enumerate(SETTINGS):
            ax = axes[row_idx, col_idx]
            xs = plot_dumbbell_panel(
                ax, pair_rows,
                metric_key=metric.key,
                setting_key=setting.key,
                domain=domain,
                pair_order=row_pairs,
                show_yticklabels=(col_idx == 0),
            )
            collected.extend(xs)
            if row_idx == 0:
                ax.set_title(setting.label, fontweight="bold", fontsize=FONT_TITLE, pad=8)
        if collected:
            hi = float(np.max(collected)) * 1.08
            if hi <= 0.0:
                hi = 1.0
        else:
            hi = 1.0
        for col_idx in range(ncols):
            axes[row_idx, col_idx].set_xlim(0.0, hi)

    # Extra blank band between tasmax and pr (gridspec hspace is the same
    # between every row; nudge the two blocks apart without a spacer row).
    block_gap = 0.03
    fig.canvas.draw()
    for ax in axes[0:2].ravel():
        bbox = ax.get_position()
        ax.set_position([bbox.x0, bbox.y0 + block_gap / 2, bbox.width, bbox.height])
    for ax in axes[2:4].ravel():
        bbox = ax.get_position()
        ax.set_position([bbox.x0, bbox.y0 - block_gap / 2, bbox.width, bbox.height])

    # Index names on the right of each row, as in the historical-future bias figures.
    for row_idx, metric in enumerate(metrics):
        bbox = axes[row_idx, -1].get_position()
        fig.text(
            bbox.x1 + 0.015,
            bbox.y0 + 0.5 * bbox.height,
            ROW_LABELS.get(metric.key, metric.title),
            rotation=270,
            va="center",
            ha="left",
            fontsize=FONT_TITLE,
            fontweight="bold",
        )

    for var_key, _metric_keys, row_indices in (
        ("tasmax", TEMP_METRIC_KEYS, (0, 1)),
        ("pr", frozenset({"sdii", "rx1day"}), (2, 3)),
    ):
        top = axes[row_indices[0], 0].get_position()
        bot = axes[row_indices[1], 0].get_position()
        y_mid = 0.5 * (top.y1 + bot.y0)
        fig.text(
            0.012,
            y_mid,
            VAR_GUTTER[var_key],
            rotation=90,
            va="center",
            ha="center",
            fontsize=FONT_TITLE,
            fontweight="bold",
        )

    legend_handles = [
        Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
        Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="#666666", markeredgecolor="#666666",
            markersize=7, label="No orography",
        ),
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="none", markeredgecolor="#666666",
            markersize=7, label="With orography",
        ),
        Line2D([0], [0], color=COLOR_IMPROVE, linewidth=2.0, label="Orography improves"),
        Line2D([0], [0], color=COLOR_WORSEN, linewidth=2.0, label="Orography worsens"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=FONT_LABEL,
        bbox_to_anchor=(0.55, 0.0),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out = cc.pdf_stem(output_dir / stem, grid)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}.pdf", flush=True)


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
        help="Figure-local cache (pairs.csv, pairs_summary.csv)",
    )
    parser.add_argument(
        "--catalog-path",
        type=Path,
        default=None,
        help="Override catalog.json path",
    )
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
        help="Restrict to these catalog names (default: config.yaml / all)",
    )
    parser.add_argument(
        "--per-domain",
        action="store_true",
        help="Also write one PDF per domain with the same 4×3 grid",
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
    pairs_path, summary_path = cache_paths(args.local_cache_dir, grid=args.grid)

    if args.plot_only:
        print(f"Loading pair cache from {args.local_cache_dir} …", flush=True)
        pair_rows, summary_rows = read_cache(args.local_cache_dir, grid=args.grid)
    elif pairs_path.is_file() and summary_path.is_file() and not args.force:
        print(
            f"Using existing pair cache {pairs_path} "
            f"(pass --force to recompute)",
            flush=True,
        )
        pair_rows, summary_rows = read_cache(args.local_cache_dir, grid=args.grid)
    else:
        _, _, catalog_path = default_paths()
        catalog_path = args.catalog_path or catalog_path
        catalog_models = selected_catalog_models(catalog_path, args.models)
        pairs = discover_orog_pairs(catalog_models)
        print(
            f"Orography pairs: {len(pairs)} "
            f"({', '.join(p.base for p in pairs) or 'none'})",
            flush=True,
        )

        print(f"Loading bias abs-mean cache from {args.cache_dir} (grid={args.grid}) …", flush=True)
        bias_rows = cc.read_bias_abs_mean_cache(args.cache_dir, grid=args.grid)
        bias_rows = cc.filter_by_configured_models(bias_rows, cli_models=args.models)
        selected = cc.resolve_models(args.models)
        if selected is not None:
            print(f"Model filter: {len(selected)} model(s)", flush=True)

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

        lookup = _bias_lookup(bias_rows)
        pair_rows, summary_rows = build_pair_tables(
            pairs, lookup, domains=plot_domains,
        )
        write_cache(args.local_cache_dir, pair_rows, summary_rows, grid=args.grid)
        overall_bases = {
            r["base"] for r in pair_rows if r["domain"] == OVERALL_DOMAIN
        }
        dropped = [p.base for p in pairs if p.base not in overall_bases]
        if dropped:
            print(
                f"Dropped incomplete pairs (missing a sibling in the bias "
                f"cache for every selected domain): {', '.join(dropped)}",
                flush=True,
            )

    overall_rows = [r for r in pair_rows if r["domain"] == OVERALL_DOMAIN]
    if not overall_rows:
        raise RuntimeError("No overall pair rows to plot.")

    n_overall = len({r["base"] for r in overall_rows})
    print(f"Plotting overall comparison ({n_overall} families)", flush=True)
    generate_figure(
        pair_rows, summary_rows, args.output_dir,
        domain=OVERALL_DOMAIN, stem=OUTPUT_STEM, grid=args.grid,
    )

    if args.per_domain:
        cached_domains = sorted({
            r["domain"] for r in pair_rows if r["domain"] != OVERALL_DOMAIN
        })
        plot_domains = tuple(d for d in domains if d in cached_domains)
        for domain in plot_domains:
            print(f"Plotting per-domain comparison ({domain})", flush=True)
            generate_figure(
                pair_rows, summary_rows, args.output_dir,
                domain=domain, stem=f"{OUTPUT_STEM}_{domain}", grid=args.grid,
            )


if __name__ == "__main__":
    main()
