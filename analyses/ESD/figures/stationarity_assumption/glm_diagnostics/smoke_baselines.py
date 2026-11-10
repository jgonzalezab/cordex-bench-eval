"""Quick check of --humidity rh and --standardise-ridge in ../generate_figure.py."""
import numpy as np
import glm_diagnostics as gd

sa, cc = gd.sa, gd.cc
data_root, _s, _c = cc.default_paths()
path = sa.test_predictor_path(data_root, "NZ", "historical", "perfect")
sa.configure_predictors("rh")
ds = sa.load_predictor(path)
print("vars:", list(ds.data_vars))
print("listed:", sa.list_predictor_var_names(path))
for n in ("rh_850", "rh_700", "rh_500"):
    v = ds[n].values
    print(n, "p1/p50/p99/max", np.nanpercentile(v, [1, 50, 99]).round(3), float(np.nanmax(v)))
rng = np.random.default_rng(0)
x = rng.normal(size=(500, 3, 4)) * np.array([1e-3, 1.0, 50.0, 5.0])
y = x @ np.array([300.0, 1.0, 0.02, 0.1]) + rng.normal(size=(500, 3)) * 0.1
i0, b0 = sa.fit_ridge_batch(x, y)
i1, b1 = sa.fit_ridge_batch(x, y, standardise=True)
print("raw beta", b0[0].round(3), "std beta", b1[0].round(3), "true [300 1 0.02 0.1]")
print("suffix", sa.variant_suffix("glm", 4, False, humidity="rh"), sa.variant_suffix("linear", 4, False, standardise_ridge=True))
print("labels", sa.oracle_legend_label("glm", 4, False, humidity="rh"), "|", sa.oracle_legend_label("linear", 4, False, standardise_ridge=True))
