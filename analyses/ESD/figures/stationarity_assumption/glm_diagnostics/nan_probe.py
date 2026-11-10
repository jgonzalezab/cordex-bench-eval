"""Count missing values in each predictor file used by predictor_tests.py."""
import numpy as np
import predictor_tests as pt
cc, sa = pt.cc, pt.sa
data_root, _, _ = cc.default_paths()
for dom in cc.DOMAINS:
    paths = {"train": sa.resolve_train_predictors(data_root, cc.default_mlbenchmark_path(), dom, "perfect")[0]}
    for p in ("historical", "end_century"):
        for c in ("perfect", "imperfect"):
            paths[f"{p}/{c}"] = sa.test_predictor_path(data_root, dom, p, c)
    for key, path in paths.items():
        ds = sa.load_predictor(path)
        y, x = sa._spatial_dims(ds)
        bad = {n: float(ds[n].isnull().mean()) for n in sa.select_predictor_vars(ds, y, x)}
        bad = {n: v for n, v in bad.items() if v > 0}
        lat, lon = sa._latlon_grid(ds)
        print(dom, key, dict(ds.sizes), f"lat {lat.min():.1f}..{lat.max():.1f} lon {lon.min():.1f}..{lon.max():.1f}", bad or "no NaN")
