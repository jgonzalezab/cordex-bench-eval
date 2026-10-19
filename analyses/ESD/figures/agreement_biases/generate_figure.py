#!/usr/bin/env python3
"""
Cross-domain agreement of the hist_future_metrics short-list models.

One PDF, four columns (Bias Mean / Bias TXx / Bias SDII / Bias Rx1day), grouped
as Tasmax | Pr. Each tile is a model that appears in
``hist_future_metrics/cache/short_line_models.csv`` for that metric.

The square is split on the bottom-left → top-right diagonal:
  upper-left  P = Perfect
  lower-right I = Imperfect

Fill = number of domains (ALPS, NZ, SA) in which the model is in that
setting's short list (top-3 shortest evaluation-setting lines at/left of the
historical-Perfect P25). White = not selected in that setting.

See README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
SHARED_CACHE = HERE.parents[1] / "cache"
ROOT = HERE.parents[3]
LOCAL_CACHE = HERE / "cache"
DEFAULT_SELECTION = (
    HERE.parent / "hist_future_metrics" / "cache" / "short_line_models.csv"
)

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARED_CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
BIAS_METRICS = cc.BIAS_METRICS

SETTINGS_KEEP = ("perfect", "imperfect")

COLOR_SPINE = "#333333"
COLOR_GEN = "#1b7837"
COLOR_DET = "#d95f0e"
COLOR_ZERO = "#ffffff"
# ColorBrewer Blues; 1 / 2 / 3 domains. Chosen so 1 is distinct from white on print.
COLOR_AGREEMENT = ("#9ecae1", "#4292c6", "#084594")
COLOR_LETTER_DARK = "#1a1a1a"
COLOR_LETTER_LIGHT = "#f7f7f7"
COLOR_LETTER_ZERO = "#888888"

FONT_GUTTER = 12
FONT_COL = 11
FONT_MODEL = 8
FONT_LETTER = 8
FONT_LEGEND = 9

SQUARE_IN = 0.64
TITLE_IN = 0.48
SIDE_IN = 0.55
COL_IN = 2.50
SPACER_IN = 0.70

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

AGREEMENT_FIELDS = (
    "metric",
    "model",
    "model_class",
    "uses_orography",
    "n_perfect",
    "n_imperfect",
    "n_total",
    "domains_perfect",
    "domains_imperfect",
)


@dataclass(frozen=True)
class ModelTile:
    model: str
    model_class: str
    uses_orography: bool
    n_perfect: int
    n_imperfect: int
    domains_perfect: tuple[str, ...]
    domains_imperfect: tuple[str, ...]

    @property
    def n_total(self) -> int:
        return self.n_perfect + self.n_imperfect


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value) in {"True", "true", "1"}


def load_selection(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing short-list cache: {path}\n"
            "Generate it with:\n"
            "  cd analyses/ESD/figures/hist_future_metrics\n"
            "  python generate_figure.py --settings perfect imperfect",
        )
    rows: list[dict] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("settings") not in SETTINGS_KEEP:
                continue
            row["rank"] = int(row["rank"])
            row["uses_orography"] = _as_bool(row.get("uses_orography", False))
            rows.append(row)
    if not rows:
        raise RuntimeError(
            f"No perfect/imperfect rows in {path}. "
            "Re-run hist_future_metrics with --settings perfect imperfect.",
        )
    return rows


def _agreement_color(n: int) -> str:
    if n <= 0:
        return COLOR_ZERO
    return COLOR_AGREEMENT[min(n, len(COLOR_AGREEMENT)) - 1]


def _letter_color(n: int) -> str:
    if n <= 0:
        return COLOR_LETTER_ZERO
    if n >= 2:
        return COLOR_LETTER_LIGHT
    return COLOR_LETTER_DARK


def _class_color(model_class: str) -> str:
    return COLOR_GEN if model_class == "generative" else COLOR_DET


def tiles_for_metric(
    rows: list[dict],
    *,
    metric_key: str,
    domains: tuple[str, ...],
) -> list[ModelTile]:
    """Unique short-listed models for one metric, with per-setting domain counts."""
    domain_set = set(domains)
    selected: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"perfect": set(), "imperfect": set()},
    )
    meta: dict[str, dict] = {}
    for row in rows:
        if row["metric"] != metric_key or row["domain"] not in domain_set:
            continue
        model = row["model"]
        selected[model][row["settings"]].add(row["domain"])
        meta[model] = {
            "model_class": cc.model_class(model),
            "uses_orography": bool(row["uses_orography"]),
        }

    tiles: list[ModelTile] = []
    for model in selected:
        dom_p = tuple(d for d in domains if d in selected[model]["perfect"])
        dom_i = tuple(d for d in domains if d in selected[model]["imperfect"])
        tiles.append(
            ModelTile(
                model=model,
                model_class=str(meta[model]["model_class"]),
                uses_orography=bool(meta[model]["uses_orography"]),
                n_perfect=len(dom_p),
                n_imperfect=len(dom_i),
                domains_perfect=dom_p,
                domains_imperfect=dom_i,
            ),
        )

    tiles.sort(key=lambda tile: (-tile.n_total, tile.model.lower()))
    return tiles


def draw_split_square(
    ax,
    *,
    x0: float,
    y0: float,
    size: float,
    n_perfect: int,
    n_imperfect: int,
    edgecolor: str = COLOR_SPINE,
) -> None:
    """Square split by the bottom-left → top-right diagonal (P upper-left, I lower-right)."""
    x1 = x0 + size
    y1 = y0 + size
    # Upper-left (P): top-left, top-right, bottom-left.
    p_verts = [(x0, y1), (x1, y1), (x0, y0)]
    # Lower-right (I): bottom-left, bottom-right, top-right.
    i_verts = [(x0, y0), (x1, y0), (x1, y1)]

    ax.add_patch(
        Polygon(
            p_verts,
            closed=True,
            facecolor=_agreement_color(n_perfect),
            edgecolor="none",
            zorder=2,
        ),
    )
    ax.add_patch(
        Polygon(
            i_verts,
            closed=True,
            facecolor=_agreement_color(n_imperfect),
            edgecolor="none",
            zorder=2,
        ),
    )
    ax.plot(
        [x0, x1], [y0, y1],
        color=edgecolor, linewidth=0.8, solid_capstyle="butt", zorder=4,
    )
    ax.add_patch(
        Rectangle(
            (x0, y0), size, size,
            fill=False,
            edgecolor=edgecolor,
            linewidth=1.15,
            zorder=5,
        ),
    )

    # Centroids of the two right triangles.
    ax.text(
        x0 + 0.33 * size,
        y0 + 0.67 * size,
        "P",
        ha="center",
        va="center",
        fontsize=FONT_LETTER,
        fontweight="bold",
        color=_letter_color(n_perfect),
        zorder=6,
    )
    ax.text(
        x0 + 0.67 * size,
        y0 + 0.33 * size,
        "I",
        ha="center",
        va="center",
        fontsize=FONT_LETTER,
        fontweight="bold",
        color=_letter_color(n_imperfect),
        zorder=6,
    )


def plot_column(ax, tiles: list[ModelTile], *, n_max: int, title: str) -> None:
    pad = 0.08
    for idx, tile in enumerate(tiles):
        # Top-aligned: first model at the top of [0, n_max].
        y0 = n_max - idx - 1
        color = _class_color(tile.model_class)
        draw_split_square(
            ax,
            x0=pad,
            y0=y0 + pad,
            size=1.0 - 2.0 * pad,
            n_perfect=tile.n_perfect,
            n_imperfect=tile.n_imperfect,
            edgecolor=color,
        )
        ax.annotate(
            tile.model,
            xy=(1.0, y0 + 0.5),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=FONT_MODEL,
            color=color,
            clip_on=False,
            annotation_clip=False,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, float(n_max))
    ax.set_aspect("equal", adjustable="box", anchor="NW")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontweight="bold", fontsize=FONT_COL, pad=8, loc="left")


def save_agreement_cache(path: Path, tiles_by_metric: dict[str, list[ModelTile]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for metric in BIAS_METRICS:
        for tile in tiles_by_metric.get(metric.key, []):
            rows.append({
                "metric": metric.key,
                "model": tile.model,
                "model_class": tile.model_class,
                "uses_orography": tile.uses_orography,
                "n_perfect": tile.n_perfect,
                "n_imperfect": tile.n_imperfect,
                "n_total": tile.n_total,
                "domains_perfect": "|".join(tile.domains_perfect),
                "domains_imperfect": "|".join(tile.domains_imperfect),
            })
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AGREEMENT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} model-metric row(s))", flush=True)


def generate_figure(
    rows: list[dict],
    output_dir: Path,
    *,
    domains: tuple[str, ...] = DOMAINS,
    local_cache_dir: Path = LOCAL_CACHE,
    grid: str = cc.GRID_ALL,
) -> dict[str, list[ModelTile]]:
    tiles_by_metric: dict[str, list[ModelTile]] = {}
    for metric in BIAS_METRICS:
        tiles = tiles_for_metric(rows, metric_key=metric.key, domains=domains)
        tiles_by_metric[metric.key] = tiles
        detail = ", ".join(
            f"{t.model} (P={t.n_perfect}+I={t.n_imperfect}={t.n_total})"
            for t in tiles
        ) or "none"
        print(f"  {metric.key}: {len(tiles)} model(s): {detail}", flush=True)

    n_max = max((len(tiles_by_metric[m.key]) for m in BIAS_METRICS), default=1)
    n_max = max(n_max, 1)
    n_domains = len(domains)

    fig_w = SIDE_IN + 2 * COL_IN + SPACER_IN + 2 * COL_IN + SIDE_IN
    fig_h = TITLE_IN + n_max * SQUARE_IN + 0.55
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[1.0, 1.0, 0.42, 1.0, 1.0],
        wspace=0.02,
        left=0.055,
        right=0.995,
        top=0.92,
        bottom=0.11,
    )

    col_slots = (0, 1, 3, 4)
    axes = []
    for metric, slot in zip(BIAS_METRICS, col_slots):
        ax = fig.add_subplot(gs[0, slot])
        plot_column(
            ax,
            tiles_by_metric[metric.key],
            n_max=n_max,
            title=ROW_LABELS.get(metric.key, metric.title),
        )
        axes.append(ax)

    fig.canvas.draw()
    for label, pair in (
        (VAR_GUTTER["tasmax"], (axes[0], axes[1])),
        (VAR_GUTTER["pr"], (axes[2], axes[3])),
    ):
        left, right = pair
        b0 = left.get_position()
        b1 = right.get_position()
        y_mid = 0.5 * (max(b0.y1, b1.y1) + min(b0.y0, b1.y0))
        fig.text(
            b0.x0 - 0.018,
            y_mid,
            label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=FONT_GUTTER,
            fontweight="bold",
        )

    legend_agreement = fig.legend(
        handles=[
            Patch(
                facecolor=_agreement_color(n),
                edgecolor=COLOR_SPINE,
                label=f"{n} domain" if n == 1 else f"{n} domains",
            )
            for n in range(n_domains + 1)
        ],
        loc="lower center",
        ncol=n_domains + 1,
        frameon=False,
        fontsize=FONT_LEGEND,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.add_artist(legend_agreement)
    fig.legend(
        handles=[
            Patch(facecolor=COLOR_DET, edgecolor=COLOR_DET, label="Deterministic"),
            Patch(facecolor=COLOR_GEN, edgecolor=COLOR_GEN, label="Generative"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=FONT_LEGEND,
        bbox_to_anchor=(0.5, 0.005),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = cc.pdf_stem(output_dir / "agreement_biases", grid)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf")

    counts_name = (
        "agreement_counts_land.csv" if grid == cc.GRID_LAND else "agreement_counts.csv"
    )
    save_agreement_cache(
        local_cache_dir / counts_name,
        tiles_by_metric,
    )
    return tiles_by_metric


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument(
        "--selection-cache",
        type=Path,
        default=DEFAULT_SELECTION,
        help="hist_future_metrics short_line_models.csv",
    )
    parser.add_argument(
        "--local-cache-dir",
        type=Path,
        default=LOCAL_CACHE,
        help="Figure-local cache (agreement_counts.csv)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=DOMAINS,
        default=None,
        metavar="DOMAIN",
    )
    cc.add_grid_argument(parser)
    return parser.parse_args()


def resolve_selection_cache(args: argparse.Namespace) -> Path:
    if args.selection_cache != DEFAULT_SELECTION:
        return args.selection_cache
    if args.grid == cc.GRID_LAND:
        return DEFAULT_SELECTION.with_name("short_line_models_land.csv")
    return DEFAULT_SELECTION


def main() -> None:
    args = parse_args()
    domains = cc.resolve_domains(args.domains)
    selection_cache = resolve_selection_cache(args)

    print(f"Loading short-list cache from {selection_cache} …", flush=True)
    rows = load_selection(selection_cache)
    available = {row["domain"] for row in rows}
    plot_domains = tuple(d for d in domains if d in available)
    missing = [d for d in domains if d not in available]
    if missing:
        print(
            f"Warning: no short-list rows for {', '.join(missing)}",
            flush=True,
        )
    if not plot_domains:
        raise RuntimeError("No short-list rows to plot after domain filter.")

    have_settings = sorted({row["settings"] for row in rows})
    print(f"Settings in cache: {', '.join(have_settings)}", flush=True)
    print(f"Domains: {', '.join(plot_domains)}", flush=True)

    generate_figure(
        rows,
        args.output_dir,
        domains=plot_domains,
        local_cache_dir=args.local_cache_dir,
        grid=args.grid,
    )


if __name__ == "__main__":
    main()
