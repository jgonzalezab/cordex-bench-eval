"""Per-variable temporal variance of the training predictors, and the share
of the ridge penalty each would carry (tasmax ridge on unscaled predictors)."""
import importlib.util, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "cache")); sys.path.insert(0, str(HERE.parent))
import cc_lib as cc
spec = importlib.util.spec_from_file_location("sa_fig", HERE.parent / "generate_figure.py")
sa = importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
data_root, _, _ = cc.default_paths(); mlb = cc.default_mlbenchmark_path()
for dom in cc.DOMAINS:
    p, _t, _ = sa.resolve_train_predictors(data_root, mlb, dom, "perfect")
    ds = sa.load_predictor(p); y, x = sa._spatial_dims(ds)
    names = sa.select_predictor_vars(ds, y, x)
    var = {n: float(ds[n].var("time").mean()) for n in names}
    units = {n: ds[n].attrs.get("units", "?") for n in names}
    lam_per_n = 1e-3 * np.mean([var[n] for n in names])  # λ / n_days (4 NN repeats each var)
    print(f"== {dom}: lambda/n = {lam_per_n:.4g}")
    for n in sorted(names):
        print(f"  {n:6s} units={units[n]:10s} var={var[n]:.4g}  penalty/var={lam_per_n/var[n]:.3g}")
