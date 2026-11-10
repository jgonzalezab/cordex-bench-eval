#!/usr/bin/env python3
"""Summary figure for predictor_tests.py (results_predictors/signals_*.csv)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DOMAINS = ("ALPS", "NZ", "SA")
CONDITIONS = (
    ("perfect", "o", "Perfect"),
    ("imperfect_raw", "s", "Imperfect (raw GCM)"),
    ("imperfect_harm", "D", "Imperfect (harmonised GCM)"),
)
COND_COLORS = {"perfect": "#2166ac", "imperfect_raw": "#e66101", "imperfect_harm": "#1b7837"}
ROWS = (
    ("pr", "mean", r"$\Delta$ mean pr [%]"),
    ("pr", "rx1day", r"$\Delta$ Rx1day [%]"),
    ("pr", "wetfreq", r"$\Delta$ wet-day freq. [%]"),
    ("pr", "intensity", r"$\Delta$ wet-day intensity [%]"),
    ("tasmax", "mean", r"$\Delta$ mean tasmax [K]"),
    ("tasmax", "txx", r"$\Delta$ TXx [K]"),
)
LABELS = {
    "G1_local4_q": "local4, q\n(current)",
    "G2_local4_rh": "local4, RH",
    "G3_pcs_combined_q": "PCs comb., q\n(VALUE M1)",
    "G4_pcs_separate_q": "PCs sep., q\n(M2)",
    "G5_pcs_combined_rh": "PCs comb., RH",
    "G6_pcs_combined+local1_q": "PCs + local1, q",
    "R1_local4_raw": "local4 raw\n(current)",
    "R2_local4_std": "local4 std.",
    "R3_pcs_combined": "PCs comb. std.",
}


def load(results: Path) -> list[dict]:
    rows = []
    for dom in DOMAINS:
        path = results / f"signals_{dom.lower()}.csv"
        if path.is_file():
            with path.open() as fh:
                rows.extend(csv.DictReader(fh))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results_predictors")
    args = parser.parse_args()
    rows = load(args.results)
    fig, axes = plt.subplots(len(ROWS), len(DOMAINS), figsize=(15, 3.0 * len(ROWS)), squeeze=False)
    for r, (target, metric, ylabel) in enumerate(ROWS):
        variants = [v for v in LABELS if any(x["variant"] == v and x["target"] == target for x in rows)]
        for c, dom in enumerate(DOMAINS):
            ax = axes[r, c]
            sub = [x for x in rows if x["domain"] == dom and x["target"] == target and x["metric"] == metric]
            ref = [float(x["signal"]) for x in sub if x["variant"] == "RCM"]
            if ref:
                ax.axhline(ref[0], color="black", lw=1.4, zorder=1)
            for i, v in enumerate(variants):
                for j, (cond, marker, _) in enumerate(CONDITIONS):
                    vals = [float(x["signal"]) for x in sub if x["variant"] == v and x["condition"] == cond]
                    if vals and np.isfinite(vals[0]):
                        ax.scatter(i + (j - 1) * 0.22, vals[0], marker=marker, s=34,
                                   color=COND_COLORS[cond], edgecolor="black", linewidth=0.4, zorder=3)
            ax.set_xticks(range(len(variants)))
            ax.set_xticklabels([LABELS[v] for v in variants], fontsize=6.5)
            ax.grid(axis="y", color="#dddddd", lw=0.6)
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if r == 0:
                ax.set_title(dom, fontsize=11, fontweight="bold")
    handles = [plt.Line2D([0], [0], color="black", lw=1.4, label="RCM")] + [
        plt.Line2D([0], [0], marker=m, color="w", markerfacecolor=COND_COLORS[k],
                   markeredgecolor="black", markersize=7, label=lab)
        for k, m, lab in CONDITIONS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = args.results / "summary.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
