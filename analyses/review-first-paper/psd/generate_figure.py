#!/usr/bin/env python3
"""
One-panel radial power spectrum for a chosen domain and evaluation experiment.

The spectrum is ``evaluation.diagnostics.psd`` from ml-benchmark: NaNs become
0, each time slice is ``|FFT2|²``, the field is averaged in rings around the
grid centre, and those rings are averaged in time. Fields keep their native
units and variance.

Generative files contribute one member. The member index is the same stable
hash the evaluator uses for the PSD metric. Deterministic files are used as
stored. Colour identifies the model. Linestyle identifies the class:
generative solid, deterministic dashed. The target is black dash-dot.

Run inside the cluster screen, from the repository root or from this folder:

    python generate_figure.py \\
        --domain ALPS \\
        --variable pr \\
        --evaluation-experiment Perfect_cross_validation \\
        --models ResGAN DeepESD-IFCAv1 ViT-IFCAv1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # psd -> review-first-paper -> analyses -> repo
ESD_CACHE = ROOT / "analyses" / "ESD" / "cache"

sys.path.insert(0, str(ESD_CACHE))
sys.path.insert(0, str(ROOT / "src"))

import cc_lib as cc  # noqa: E402
from cordex_bench_eval.catalog import SubmissionCatalog  # noqa: E402
from cordex_bench_eval.config import load_config_file  # noqa: E402
from cordex_bench_eval.evaluator import Evaluator  # noqa: E402
from cordex_bench_eval.mappings import EVAL_SETTINGS  # noqa: E402

DOMAINS = ("ALPS", "NZ", "SA")
VARIABLES = ("pr", "tasmax")
DEFAULT_TRAINING = "ESD_pseudo_reality"
MEMBER_ALIASES = ("members", "realization", "ensemble")

# Qualitative colours shared with the ESD time-series figures.
MODEL_COLORS = (
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
    "#1b9e77",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#56b4e9",
    "#009e73",
    "#0072b2",
    "#d55e00",
    "#cc79a7",
    "#9467bd",
    "#8c564b",
    "#17becf",
)
CLASS_LINESTYLE = {"generative": "-", "deterministic": "--"}

TARGET_COLOR = "#111111"
TARGET_LINESTYLE = "-."
TARGET_LINEWIDTH = 2.2
MODEL_LINEWIDTH = 1.3
COLOR_SPINE = "#333333"
COLOR_GRID = "#dddddd"


def domain_folder(domain: str) -> str:
    return f"{domain}_Domain"


def cache_path(
    cache_dir: Path,
    *,
    training: str,
    domain: str,
    variable: str,
    evaluation: str,
    model: str,
) -> Path:
    name = f"{training}__{domain}__{variable}__{evaluation}__{model}.npz"
    return cache_dir / name


def load_cached(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as stored:
            spectrum = {
                "frequency": np.asarray(stored["frequency"], dtype=float),
                "power": np.asarray(stored["power"], dtype=float),
                "target_power": np.asarray(stored["target_power"], dtype=float),
                "member_index": int(stored["member_index"]),
            }
    except (OSError, KeyError, ValueError) as exc:
        print(f"Ignoring unreadable cache {path.name}: {exc}", flush=True)
        return None
    if spectrum["frequency"].shape != spectrum["power"].shape:
        print(f"Ignoring cache {path.name}: frequency and power differ in length", flush=True)
        return None
    if spectrum["frequency"].shape != spectrum["target_power"].shape:
        print(f"Ignoring cache {path.name}: frequency and target differ in length", flush=True)
        return None
    return spectrum


def save_cached(path: Path, spectrum: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        frequency=np.asarray(spectrum["frequency"], dtype=float),
        power=np.asarray(spectrum["power"], dtype=float),
        target_power=np.asarray(spectrum["target_power"], dtype=float),
        member_index=np.int32(spectrum["member_index"]),
    )


def rename_member_dim(ds: xr.Dataset) -> xr.Dataset:
    for name in MEMBER_ALIASES:
        if name in ds.dims:
            return ds.rename({name: "member"})
    return ds


def time_first(ds: xr.Dataset, variable: str) -> xr.Dataset:
    """Put time on axis 0 and the two spatial axes last, as diagnostics.psd expects."""
    da = ds[variable]
    if "time" not in da.dims:
        raise ValueError(f"{variable} has no time dimension (dims={da.dims})")
    spatial = [dim for dim in da.dims if dim != "time"]
    if len(spatial) != 2:
        raise ValueError(
            f"{variable} must have time plus two spatial dimensions, got {da.dims}"
        )
    ordered = da.transpose("time", *spatial)
    return ds.assign({variable: ordered})


def longer_side(ds: xr.Dataset, variable: str) -> int:
    da = ds[variable]
    spatial = [int(da.sizes[dim]) for dim in da.dims if dim != "time"]
    if len(spatial) != 2:
        raise ValueError(f"Cannot read the grid size from dims {da.dims}")
    return max(spatial)


def selection_context(
    model: str,
    domain_name: str,
    training: str,
    evaluation: str,
    variable: str,
) -> str:
    """Same label the evaluator hashes when it computes the PSD metric."""
    return "|".join([model, domain_name, training, evaluation, variable, "psd"])


def compute_spectrum(
    evaluator: Evaluator,
    *,
    model: str,
    domain_name: str,
    training: str,
    evaluation: str,
    variable: str,
) -> dict:
    pred_ds = gt_ds = None
    try:
        print(f"{model}: reading fields", flush=True)
        pred_ds, gt_ds = evaluator._load_and_align_datasets(
            submission_name=model,
            domain=domain_name,
            training_experiment=training,
            evaluation_experiment=evaluation,
            context_variable=variable,
            load_variable=variable,
        )
        pred_ds = rename_member_dim(pred_ds)
        gt_ds = rename_member_dim(gt_ds)
        context = selection_context(model, domain_name, training, evaluation, variable)
        if "member" in pred_ds.dims:
            member_index = evaluator._deterministic_member_index(
                pred_ds.sizes["member"],
                f"{context}|pred",
            )
            n_members = int(pred_ds.sizes["member"])
        else:
            member_index = -1
            n_members = 0
        pred_ds, gt_ds = evaluator._apply_member_handling_to_datasets(
            pred_ds=pred_ds,
            gt_ds=gt_ds,
            member_handling="random",
            selection_context=context,
        )
        pred_ds = time_first(pred_ds, variable)
        gt_ds = time_first(gt_ds, variable)
        if int(pred_ds.sizes.get("time", 0)) == 0 or int(gt_ds.sizes.get("time", 0)) == 0:
            raise ValueError(f"No overlapping days between {model} and the target")
        n_long = longer_side(pred_ds, variable)

        import evaluation.diagnostics as diagnostics

        psd_target, psd_model = diagnostics.psd(
            x0=gt_ds,
            x1=pred_ds,
            var=variable,
            season=None,
        )
        frequency = np.arange(psd_model.size, dtype=float) / float(n_long)
        if n_members:
            print(
                f"{model}: member {member_index} of {n_members}, "
                f"{int(pred_ds.sizes['time'])} days",
                flush=True,
            )
        else:
            print(
                f"{model}: single field, {int(pred_ds.sizes['time'])} days",
                flush=True,
            )
        return {
            "frequency": frequency,
            "power": np.asarray(psd_model.values, dtype=float),
            "target_power": np.asarray(psd_target.values, dtype=float),
            "member_index": member_index,
        }
    finally:
        for ds in (pred_ds, gt_ds):
            if ds is not None:
                ds.close()


def positive_mask(frequency: np.ndarray, power: np.ndarray) -> np.ndarray:
    return (frequency > 0) & np.isfinite(power) & (power > 0)


def plot_spectra(
    spectra: list[tuple[str, dict]],
    *,
    output_path: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "axes.edgecolor": COLOR_SPINE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    target_frequency, target_power = spectra[0][1]["frequency"], spectra[0][1]["target_power"]
    for _model, spectrum in spectra[1:]:
        same_grid = (
            spectrum["frequency"].shape == target_frequency.shape
            and np.allclose(spectrum["frequency"], target_frequency, equal_nan=True)
            and np.allclose(spectrum["target_power"], target_power, equal_nan=True)
        )
        if not same_grid:
            print(
                "Target spectra differ across models; drawing the target "
                "from the first model.",
                flush=True,
            )
            break

    target_mask = positive_mask(target_frequency, target_power)
    target_line, = ax.plot(
        target_frequency[target_mask],
        target_power[target_mask],
        color=TARGET_COLOR,
        linestyle=TARGET_LINESTYLE,
        linewidth=TARGET_LINEWIDTH,
        zorder=5,
    )

    model_lines = []
    model_names = []
    for index, (model, spectrum) in enumerate(spectra):
        model_class = cc.model_class(model)
        linestyle = CLASS_LINESTYLE.get(model_class, "-")
        if model_class not in CLASS_LINESTYLE:
            print(f"{model}: unknown class {model_class!r}; drawing a solid line", flush=True)
        mask = positive_mask(spectrum["frequency"], spectrum["power"])
        line, = ax.plot(
            spectrum["frequency"][mask],
            spectrum["power"][mask],
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
            linestyle=linestyle,
            linewidth=MODEL_LINEWIDTH,
            zorder=3,
        )
        model_lines.append(line)
        model_names.append(model)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Spatial wavenumber")
    ax.set_ylabel("Power")
    ax.grid(True, which="major", linewidth=0.4, color=COLOR_GRID)
    ax.grid(True, which="minor", linewidth=0.25, color=COLOR_GRID, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(COLOR_SPINE)
    ax.legend(
        [target_line, *model_lines],
        ["Target", *model_names],
        loc="upper right",
        frameon=True,
        handlelength=2.4,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", required=True, choices=DOMAINS)
    parser.add_argument("--variable", required=True, choices=VARIABLES)
    parser.add_argument(
        "--evaluation-experiment",
        required=True,
        help="Name from EVAL_SETTINGS for the chosen training experiment",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        metavar="MODEL",
        help="Catalog names to draw, in legend order",
    )
    parser.add_argument(
        "--training-experiment",
        default=DEFAULT_TRAINING,
        help=f"Training experiment (default: {DEFAULT_TRAINING})",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "figs")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "cache")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute spectra even when a cache file exists",
    )
    return parser.parse_args()


def resolve_evaluation(training: str, evaluation: str) -> None:
    if training not in EVAL_SETTINGS:
        known = ", ".join(sorted(EVAL_SETTINGS))
        raise SystemExit(f"Unknown training experiment {training!r}. Known: {known}")
    if evaluation not in EVAL_SETTINGS[training]:
        known = ", ".join(sorted(EVAL_SETTINGS[training]))
        raise SystemExit(
            f"Unknown evaluation experiment {evaluation!r} for {training}. Known: {known}"
        )


def build_evaluator() -> Evaluator:
    config = load_config_file(ROOT / "configs" / "config.json")
    catalog = SubmissionCatalog(config.catalog_path)
    return Evaluator(
        config,
        catalog,
        ROOT / "configs" / "metrics.json",
        config.mlbenchmark_path,
    )


def main() -> None:
    args = parse_args()
    resolve_evaluation(args.training_experiment, args.evaluation_experiment)
    models = list(dict.fromkeys(args.models))
    domain_name = domain_folder(args.domain)

    spectra: list[tuple[str, dict]] = []
    missing: list[str] = []
    evaluator: Evaluator | None = None

    for model in models:
        path = cache_path(
            args.cache_dir,
            training=args.training_experiment,
            domain=args.domain,
            variable=args.variable,
            evaluation=args.evaluation_experiment,
            model=model,
        )
        cached = None if args.force else load_cached(path)
        if cached is not None:
            print(f"{model}: loaded cached spectrum", flush=True)
            spectra.append((model, cached))
            continue
        if evaluator is None:
            cc.setup_ml_benchmark()
            evaluator = build_evaluator()
        try:
            spectrum = compute_spectrum(
                evaluator,
                model=model,
                domain_name=domain_name,
                training=args.training_experiment,
                evaluation=args.evaluation_experiment,
                variable=args.variable,
            )
        except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
            print(f"{model}: skipped ({exc})", flush=True)
            missing.append(model)
            continue
        save_cached(path, spectrum)
        spectra.append((model, spectrum))

    if not spectra:
        skipped = ", ".join(missing) if missing else ", ".join(models)
        raise SystemExit(f"No spectra to plot. Skipped: {skipped}")

    output_path = (
        args.output_dir
        / f"psd_{args.domain}_{args.variable}_{args.evaluation_experiment}.pdf"
    )
    plot_spectra(spectra, output_path=output_path)


if __name__ == "__main__":
    main()
