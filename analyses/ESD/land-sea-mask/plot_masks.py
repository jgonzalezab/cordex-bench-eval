#!/usr/bin/env python3
"""Cartopy maps of the ESD land–sea masks.

Reads masks/{alps,nz,sa}_landsea.nc and writes one PDF per domain (plus a
combined overview) in this folder.

Run after generate_mask.py:

  python plot_masks.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache"
sys.path.insert(0, str(CACHE))

import cc_lib as cc  # noqa: E402

DOMAINS = cc.DOMAINS
COLOR_SEA = "#6baed6"
COLOR_LAND = "#c4a484"


def _require_cartopy():
    ccrs, cfeature, ok = cc._try_import_cartopy()
    if not ok:
        raise ImportError(
            "cartopy is required for plot_masks.py. "
            "Install it in this environment and retry.",
        )
    return ccrs, cfeature


def mask_path(mask_dir: Path, domain: str) -> Path:
    return mask_dir / f"{domain.lower()}_landsea.nc"


def load_mask(path: Path) -> xr.Dataset:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run generate_mask.py first.",
        )
    return xr.open_dataset(path).load()


def _land_percent(ds: xr.Dataset) -> str:
    if "land_fraction_percent" in ds.attrs:
        return str(ds.attrs["land_fraction_percent"])
    land = np.asarray(ds["landsea"].values)
    n = int(np.isfinite(land.astype(float)).sum())
    if n == 0:
        return "?"
    return f"{100.0 * float(np.nansum(land)) / n:.2f}"


def _draw_field(ax, lon, lat, values, *, cmap, norm, ccrs, cfeature) -> None:
    kwargs: dict = {"cmap": cmap, "norm": norm, "shading": "auto", "rasterized": True}
    if ccrs is not None:
        kwargs["transform"] = ccrs.PlateCarree()
    ax.pcolormesh(lon, lat, values, **kwargs)
    cc._add_map_features(ax, cfeature)
    cc._set_map_extent(ax, lon, lat, ccrs)
    try:
        gl = ax.gridlines(
            draw_labels=True, linewidth=0.35, color="#666666", alpha=0.45,
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 8}
        gl.ylabel_style = {"size": 8}
    except Exception:
        pass


def _mask_cmap():
    cmap = ListedColormap([COLOR_SEA, COLOR_LAND])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    return cmap, norm


def _orog_norm(orog: np.ndarray):
    clean = orog[np.isfinite(orog)]
    vmax = float(np.nanpercentile(clean, 99)) if clean.size else 1.0
    vmax = max(vmax, 1.0)
    return plt.get_cmap("terrain"), plt.Normalize(vmin=0.0, vmax=vmax)


def plot_domain(
    domain: str,
    ds: xr.Dataset,
    output_path: Path,
    *,
    ccrs,
    cfeature,
) -> None:
    field = ds["landsea"]
    lon, lat, _, _ = cc._resolve_plot_coords(field)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    land = np.asarray(field.values, dtype=float)
    has_orog = "orog" in ds
    n_cols = 2 if has_orog else 1

    projection = cc._map_projection(domain, ccrs)
    fig, axes = plt.subplots(
        1, n_cols,
        figsize=(6.2 * n_cols, 5.4),
        subplot_kw={"projection": projection},
        squeeze=False,
    )

    mask_cmap, mask_norm = _mask_cmap()
    _draw_field(
        axes[0, 0], lon, lat, land,
        cmap=mask_cmap, norm=mask_norm, ccrs=ccrs, cfeature=cfeature,
    )
    axes[0, 0].set_title("Land–sea mask", fontsize=11)
    axes[0, 0].legend(
        handles=[
            Patch(facecolor=COLOR_LAND, edgecolor="none", label="Land"),
            Patch(facecolor=COLOR_SEA, edgecolor="none", label="Sea"),
        ],
        loc="lower left", fontsize=8, framealpha=0.9,
    )

    if has_orog:
        orog = np.asarray(ds["orog"].values, dtype=float)
        orog_cmap, orog_norm = _orog_norm(orog)
        _draw_field(
            axes[0, 1], lon, lat, orog,
            cmap=orog_cmap, norm=orog_norm, ccrs=ccrs, cfeature=cfeature,
        )
        axes[0, 1].contour(
            lon, lat, land, levels=[0.5], colors="k", linewidths=0.6,
            transform=ccrs.PlateCarree(),
        )
        axes[0, 1].set_title("Orography", fontsize=11)
        mesh = plt.cm.ScalarMappable(norm=orog_norm, cmap=orog_cmap)
        fig.colorbar(
            mesh, ax=axes[0, 1], fraction=0.046, pad=0.04, label="orog [m]",
        )

    rule = ds.attrs.get("rule", "")
    fig.suptitle(
        f"{domain}  ({_land_percent(ds)}% land)"
        + (f"   {rule}" if rule else ""),
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}", flush=True)


def plot_overview(
    datasets: dict[str, xr.Dataset],
    output_path: Path,
    *,
    ccrs,
    cfeature,
) -> None:
    n = len(datasets)
    fig, axes = plt.subplots(
        1, n,
        figsize=(5.2 * n, 5.0),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
    )
    mask_cmap, mask_norm = _mask_cmap()
    for ax, (domain, ds) in zip(axes[0], datasets.items()):
        field = ds["landsea"]
        lon, lat, _, _ = cc._resolve_plot_coords(field)
        _draw_field(
            ax, np.asarray(lon, dtype=float), np.asarray(lat, dtype=float),
            np.asarray(field.values, dtype=float),
            cmap=mask_cmap, norm=mask_norm, ccrs=ccrs, cfeature=cfeature,
        )
        ax.set_title(f"{domain}  ({_land_percent(ds)}% land)", fontsize=11)

    fig.legend(
        handles=[
            Patch(facecolor=COLOR_LAND, edgecolor="none", label="Land"),
            Patch(facecolor=COLOR_SEA, edgecolor="none", label="Sea"),
        ],
        loc="lower center", ncol=2, fontsize=9, frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("ESD land–sea masks (Cartopy coastlines)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mask-dir", type=Path, default=HERE / "masks",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=HERE,
        help="PDF output directory (default: this folder)",
    )
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ccrs, cfeature = _require_cartopy()
    domains = tuple(args.domains) if args.domains else DOMAINS
    args.output_dir.mkdir(parents=True, exist_ok=True)

    datasets: dict[str, xr.Dataset] = {}
    for domain in domains:
        ds = load_mask(mask_path(args.mask_dir, domain))
        datasets[domain] = ds
        plot_domain(
            domain, ds,
            args.output_dir / f"land_sea_mask_{domain}.pdf",
            ccrs=ccrs, cfeature=cfeature,
        )

    plot_overview(
        datasets,
        args.output_dir / "land_sea_mask_all.pdf",
        ccrs=ccrs, cfeature=cfeature,
    )
    print("Done.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
