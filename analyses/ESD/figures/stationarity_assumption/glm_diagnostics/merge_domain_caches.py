#!/usr/bin/env python3
"""Merge per-domain oracle caches (run_baselines.sh) into stationarity_assumption/cache.

Each domain was fitted in parallel into its own --local-cache-dir so that the
oracle CSVs were not written concurrently. This copies the coefficient files
and upserts the signal and meta rows into the shared local cache.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import glm_diagnostics as gd

sa = gd.sa
cc = gd.cc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, required=True, help="Holds one sub-folder per domain")
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--domains", nargs="+", default=list(cc.DOMAINS))
    args = parser.parse_args()
    target = sa.LOCAL_CACHE
    for grid in (cc.GRID_ALL, cc.GRID_LAND):
        dest = sa.oracle_csv_path(target, grid, args.suffix)
        rows = sa.read_oracle_csv(dest)
        for dom in args.domains:
            new = sa.read_oracle_csv(sa.oracle_csv_path(args.from_dir / dom, grid, args.suffix))
            if not new:
                raise RuntimeError(f"No {grid} oracle rows for {dom} in {args.from_dir / dom}")
            rows = sa.upsert_rows(rows, new, (dom,))
        sa.write_csv(dest, rows, sa.ORACLE_FIELDS)
        print(f"Wrote {dest} ({len(rows)} rows)")
    meta = sa.read_csv_rows(target / sa.CACHE_META)
    for dom in args.domains:
        meta = sa.upsert_meta(meta, sa.read_csv_rows(args.from_dir / dom / sa.CACHE_META))
        for src in (args.from_dir / dom).glob(f"coefficients_{dom.lower()}_*_{args.suffix}.nc"):
            shutil.copy2(src, target / src.name)
            print(f"Copied {src.name}")
    sa.write_csv(target / sa.CACHE_META, meta, sa.META_FIELDS)


if __name__ == "__main__":
    main()
