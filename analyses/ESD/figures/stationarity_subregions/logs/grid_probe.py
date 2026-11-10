import sys
from pathlib import Path
import numpy as np
import xarray as xr
ESD = Path(__file__).resolve().parents[3]
for dom in ("alps", "nz", "sa"):
    p = ESD / "cache" / "spatial" / f"{dom}_mean_pr_end_century.nc"
    with xr.open_dataset(p) as ds:
        print(p.name, dict(ds.sizes), list(ds.coords), list(ds.data_vars))
        t = ds["truth_signal"]
        print("  truth dims", t.dims)
        for c in ("lat", "lon"):
            if c in ds.coords:
                v = ds[c].values
                print(f"  {c} shape {v.shape} min {np.nanmin(v):.3f} max {np.nanmax(v):.3f}")
                if v.ndim == 2:
                    print(f"   corners {c}: {v[0,0]:.2f} {v[0,-1]:.2f} {v[-1,0]:.2f} {v[-1,-1]:.2f}")
                else:
                    print(f"   first/last {v[0]:.2f} {v[-1]:.2f}")
        print("  n models perfect", ds.sizes.get("model"))
    pm = ESD / "cache" / "spatial_members" / f"{dom}_mean_pr_end_century.nc"
    with xr.open_dataset(pm) as ds:
        print(" members", dict(ds.sizes), list(ds.coords))
        print("  models", [str(m) for m in ds["model"].values])
    pc = ESD / "figures/stationarity_assumption/cache" / f"coefficients_{dom}_perfect_glm_nn4.nc"
    with xr.open_dataset(pc) as ds:
        print(" coef", dict(ds.sizes), list(ds.coords))
