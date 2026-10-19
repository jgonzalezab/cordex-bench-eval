# Regression methods for the stationarity oracle

Technical note for the stationarity figures in this folder. The oracle is a
per-grid-cell transfer function from the benchmark predictors to daily RCM
`tasmax` and `pr`. It is not one of the contributed deep-learning models.
`tasmax` is always a ridge regression. Precipitation is either the same ridge
regression (the default) or a Bernoulli–Gamma generalised linear model.

The implementation is `generate_figure.py` and `pr_glm.py`. Re-run commands
are at the end.

## Common experimental setup

Each target grid cell has its own model. Cells are independent. There is no
spatial penalty and no sharing of coefficients.

Training and application follow the perfect-prognosis split used by the
benchmark:

| Setting | Training predictors | Training target | Applied to |
|---------|---------------------|-----------------|------------|
| Perfect | coarsened RCM, 1961–1980 | RCM, 1961–1980 | perfect predictors, 1981–2000, mid-century, end-century |
| Imperfect | GCM, 1961–1980 if that file exists, otherwise the historical GCM for 1981–2000 | the RCM target on the same dates | imperfect predictors, 1981–2000 and both future periods |

The historically trained map is applied to the historical and future
predictors. That is the extrapolation oracle. The same specification is then
refit on the end-century RCM, and the two sets of intercepts are compared.

`--apply-perfect-model` changes only the climate-change signals (Figure A).
Both the perfect and the imperfect predictor settings are then predicted with
the model fitted on perfect predictors (coarsened RCM, 1961–1980, the same
training period as the ESD deep-learning models). The imperfect GCM files are
the evaluation predictors, not a second training sample. The occurrence cutoff
and the Gamma dispersion travel with that perfect fit. Neighbour ranks are
rebuilt on the imperfect grid, and the design-matrix columns follow the
perfect coefficient file rather than the variable order in the imperfect file.
Coefficient files and Figure B are left as two separate fits, one on each
predictor type. The previous imperfect-fitted signals are copied to
`oracle_signals[_land]_<suffix>_imperfectfit.csv` before the imperfect rows
are replaced.
Predictors are the numeric time-varying fields in the predictor file (static
fields and `time_bnds` are dropped; a variable is dropped if more than 1% of
its values are missing). A day is used at a cell only when the predictand and
every predictor feature are finite.

Climate-change indices match the rest of this analysis. The historical
baseline is always 1981–2000. `mean_tasmax` and `TXx` are absolute changes
(K). `mean_pr` and `Rx1day` are relative changes (%). `TXx` and `Rx1day` are
the mean over years of the annual maximum.

## Predictor neighbourhood

Two settings, selected with `--n-neighbours {1,4}`. The default is 1, which
is the historical oracle.

**One value per predictor variable.** Predictors are placed on the target
grid before the regression. If the two grids have the same shape, each
predictor cell is the co-located cell (dimensions are only renamed). If the
shapes differ, each predictor field is bilinearly interpolated onto the
target lat/lon. Bilinear interpolation does use the surrounding predictor
nodes, but it collapses them with fixed geometric weights. The regression
then sees one number per variable. The run log prints both grid sizes, and
it prints an interpolation line only when the grids differ.

**Four nearest predictor nodes (`--n-neighbours 4`).** The predictor fields
are not interpolated. For every target cell the four nearest predictor-grid
nodes are found with a KD-tree on 3-D unit-sphere coordinates, so the
distance is great-circle distance. Neighbours are ordered by distance.
Nodes at the same distance (within 1e-8 on the chord length) are ordered by
their flat index, so the choice is stable. On a coincident grid the first
neighbour is the co-located node and the other three are the next nearest
nodes, not a bilinear stencil.

Each predictor variable then contributes four features, named `<variable>@k`
with `k = 1` the nearest. With the 15 benchmark predictors this is 60
features. The regression learns the weights on those four nodes. This is the
local-predictor configuration M4 of Bedia et al. (2020): a GLM using the four
nearest predictor grid boxes and every predictor variable. Bilinear
interpolation is the special case in which those four weights are fixed by
geometry instead of being estimated. The same four nodes are used for the
`tasmax` ridge, the precipitation ridge, and the precipitation GLM, so the
comparison across models is not confounded by the predictor set.

The four-neighbour index is built once per domain and per perfect/imperfect
condition. Every predictor file in that condition (training, historical,
mid-century, end-century) must lie on the same grid. Perfect and imperfect
predictors may differ from each other and are indexed separately. Because
the design matrix is four times wider, spatial chunks are 8×8 target cells
instead of 20×20.

Neighbour values from nearby nodes are strongly collinear. Both estimators
below are L2-penalised. On this setting the run prints, for a 16-cell
sample, the relative change in the slope vector when the penalty is
multiplied by 10. That number is a diagnostic only. It is not used to choose
the penalty, and the predictions are not modified.

## Ridge regression (tasmax, and precipitation by default)

For a cell with centred predictors \(X_c\) and centred predictand \(y_c\),

\[
\hat\beta = (X_c^\top X_c + \lambda I)^{-1} X_c^\top y_c,
\qquad
\lambda = 10^{-3}\,\overline{\mathrm{diag}(X_c^\top X_c)}.
\]

Predictors are centred but not standardised. The penalty is proportional to
the mean predictor sum of squares, so it is invariant to a uniform rescaling
of a cell's sample and does not penalise the intercept. The intercept is
recovered as \(\hat\alpha = \bar y - \bar x^\top\hat\beta\). A cell is left
missing when fewer than \(P+2\) days are finite, where \(P\) is the number
of features (15, or 60 with four neighbours).

`tasmax` predictions are used as they are. Precipitation predictions from
this ridge are clipped at 0 after the linear combination. The clip is a
post-hoc constraint, not a model of the point mass at zero: the Gaussian
loss still penalises negative predictions during fitting, wet-day occurrence
is not separated from intensity, and the variance is assumed constant. Those
are the reasons the GLM below exists. The ridge remains available
(`--pr-model linear`, the default) so the two precipitation oracles can be
compared.

## Bernoulli–Gamma GLM (precipitation, `--pr-model glm`)

This is the two-part precipitation GLM used in statistical downscaling
(Coe and Stern, 1982; Chandler and Wheater, 2002) and in the VALUE
intercomparison (Gutiérrez et al., 2019), in the deterministic form
implemented by `downscaleR` (Bedia et al., 2020). Occurrence and amount are
separate linear models. They do not share coefficients.

A day is wet when observed precipitation is at least 1 mm day\(^{-1}\), the
VALUE wet-day threshold. Amounts below that threshold are not drizzle to be
fitted: they are dry days for the occurrence model and they are omitted from
the amount model.

**Occurrence.** \(Y^{\mathrm{occ}}\in\{0,1\}\) with

\[
\mathrm{logit}\,\Pr(Y^{\mathrm{occ}}=1\mid x) = \alpha_o + x^\top\beta_o.
\]

**Amount.** On wet days only, \(Y^{\mathrm{amt}}>0\) is Gamma with a log
link and variance \(\phi\mu^2\):

\[
\log\mu(x) = \alpha_a + x^\top\beta_a.
\]

Both models are fit by penalised iteratively reweighted least squares. The
intercept is not penalised. Predictors are standardised inside the fit
(constant columns are dropped) and the coefficients are transformed back to
the original predictor units, so the stored intercept is the linear predictor
at \(x=0\) on the link scale. On the standardised predictors the penalty
matches the ridge rule,

\[
\lambda = 10^{-3}\,\overline{\mathrm{diag}(X_s^\top X_s)},
\]

added to the slope block of the weighted normal equations. For the Gamma
model the working weights equal 1, so this is the same penalty as a ridge on
standardised predictors. For the logistic model the weights are
\(p(1-p)\), which are smaller than 1, so the same \(\lambda\) regularises
the occurrence model somewhat more strongly. That is intentional: dry cells
and correlated predictors (especially the four-neighbour features) otherwise
separate or inflate.

A cell is left missing for a part when that part has fewer than \(P+2\)
usable days. The amount model therefore fails on cells with too few wet
days even if occurrence can be fit. Predictions at those cells are missing,
and the climate-change area mean skips them. The run log reports how many
cells were skipped and how many IRLS fits stopped at 50 iterations without
meeting the tolerance.

The dispersion \(\phi\) is the Pearson estimate from the amount model,

\[
\hat\phi = \frac{1}{n_w-P-1}\sum_{t\,\mathrm{wet}}\left(\frac{y_t-\mu_t}{\mu_t}\right)^2,
\]

with \(n_w\) the number of wet training days. It is used only by the
stochastic predictor.

### Deterministic prediction (default)

This follows `downscaleR` with `simulate=FALSE`, which is the software
behind the VALUE GLM and GLM-DET entries (Gutiérrez et al., 2019, describe
GLM-DET as using the expected value of the fitted binomial and gamma
distributions; the occurrence expectation is turned into a 0/1 series by the
climatological rule below, and the amount expectation is used directly).

On the training days, let \(\hat p_t\) be the fitted occurrence probability
and let \(f_{\mathrm{dry}}\) be the observed dry-day fraction. The cutoff is
the empirical quantile

\[
c = q_{f_{\mathrm{dry}}}(\hat p),
\]

the same construction as `transformeR::binaryGrid` (`ref.obs` = observed
occurrence, `ref.pred` = training probabilities, condition \(\ge\)). The
quantile is the linear (R type-7) definition. A new day is wet when
\(\hat p(x) \ge c\), which matches the observed wet-day frequency on the
training sample up to ties. The amount on a wet day is the Gamma mean
\(\hat\mu(x)=\exp(\alpha_a+x^\top\beta_a)\), and a dry day is 0:

\[
\hat y(x) = \mathbf{1}\{\hat p(x)\ge c\}\,\hat\mu(x).
\]

This is not \(\hat p\,\hat\mu\). The 0/1 occurrence series is what VALUE's
deterministic GLM writes out before multiplying by the amount. The run log
includes the median absolute difference between the predicted and observed
training wet-day fractions. It should be near zero. It is a check on the
cutoff, not a tuning parameter.

### Stochastic prediction (`--glm-simulate`)

Occurrence is a Bernoulli draw, \(U<\hat p(x)\) with \(U\sim\mathrm{Uniform}(0,1)\).
The amount on a drawn wet day is

\[
\mathrm{Gamma}\!\left(\mathrm{shape}=1/\hat\phi,\;\mathrm{scale}=\hat\phi\,\hat\mu(x)\right),
\]

which has mean \(\hat\mu\) and variance \(\hat\phi\hat\mu^2\). Dry days are
0. The seed is fixed (`GLM_SIM_SEED = 0`) and depends on the target-cell
index, so the draws do not depend on chunking or thread order. This is the
`downscaleR` `simulate=TRUE` branch. It is off by default because a single
draw is a noisy estimate of the climate-change signal; the deterministic
series is the comparable oracle. Stochastic output is cached separately and
does not overwrite the deterministic GLM.

### What is deliberately not done

Future predictors are not clipped, winsorised, or shrunk back toward the
training range. With a log link, a predictor that moves outside the training
range changes the amount multiplicatively, and there is no guard against a
very large \(\hat\mu\). Non-finite predictions are counted in the log and
left as non-finite. The linear precipitation model is different: it still
clips predictions at 0, because that is the existing ridge.

Inside IRLS only, the Gamma linear predictor is clipped to \([-30, 30]\)
while the working response is formed, so that an early iteration cannot
overflow. That clip is not applied to the stored coefficients or to
predictions.

## What the two precipitation models imply for the indices

The ridge can predict negative precipitation and then clips it, so the mean
is pulled up on dry days and the loss function does not match the skewness
or the variance-mean relationship. The GLM puts a point mass at zero and a
skewed distribution on wet days, at the cost of treating every amount below
1 mm day\(^{-1}\) as a dry day. That lowers the absolute mean relative to a
series that keeps drizzle. In a relative climate-change ratio the common
threshold is present in both periods, so most of that shift cancels, but it
does not cancel exactly if the drizzle fraction itself changes.

The deterministic GLM replaces each wet day by the conditional mean amount.
Day-to-day variability and, especially, `Rx1day` are therefore damped: the
annual maximum of a series of conditional means is not the annual maximum of
precipitation. The ridge has the same limitation for a different reason (a
linear mean cannot produce a heavy tail). The stochastic GLM restores a
Gamma tail, but one draw is not an ensemble. Neither oracle is a fair
upper bound on how well a generative model can represent `Rx1day`; both are
statements about the conditional mean structure that is linearly available
from these predictors.

## Intercept figure

For the ridge, Figure B plots the intercept in physical units: K for
`tasmax`, mm day\(^{-1}\) for precipitation.

For the GLM, `tasmax` is unchanged. Precipitation is two intercepts, both on
the link scale: the occurrence intercept in logit units, and the amount
intercept in log mm day\(^{-1}\). They are not the wet-day probability or
the wet-day mean. A logit intercept of 0 is a wet-day probability of 1/2 at
\(x=0\), and a log intercept of 0 is a wet-day mean of 1 mm day\(^{-1}\) at
\(x=0\). Because predictors are not centred in the stored coefficients
(standardisation is undone), the intercepts are large when the raw
predictors are far from zero. The comparison that matters is the
end-century refit against the training fit, against the 1:1 line. The
dispersion and the occurrence cutoff are stored in the coefficient file but
are not plotted.

## Outputs and how to choose a model

The default (`--pr-model linear --n-neighbours 1`) reads and writes the
original cache and figure names. Every other combination adds a suffix, so
it cannot overwrite that cache:

| Flags | Suffix | Signal file (all-grid) | Figure A |
|-------|--------|------------------------|----------|
| linear, 1 neighbour | *(none)* | `cache/oracle_signals.csv` | `figs/stationarity_assumption.pdf` |
| glm, deterministic, 1 | `_glm` | `cache/oracle_signals_glm.csv` | `figs/stationarity_assumption_glm.pdf` |
| linear, 4 neighbours | `_nn4` | `cache/oracle_signals_nn4.csv` | `figs/stationarity_assumption_nn4.pdf` |
| glm, deterministic, 4 | `_glm_nn4` | `cache/oracle_signals_glm_nn4.csv` | `figs/stationarity_assumption_glm_nn4.pdf` |
| glm, stochastic | `_glm_sim` or `_glm_nn4_sim` | same pattern | same pattern |

Land-only figures insert `_land` before `.pdf`, and the land signal file is
`oracle_signals_land_<suffix>.csv`. `--grid land` restricts `tasmax` to land
points and leaves precipitation on the full grid, as in the other figures.
Coefficient files are `cache/coefficients_<domain>_<condition>[_<suffix>].nc`
with dimensions `fit` (train, end-century), `variable`, and `predictor`.
GLM files add `phi` and `cutoff`. `cache/oracle_meta.csv` gains columns
`pr_model`, `n_neighbours`, and `glm_simulate`; rows are matched on those
columns, so a GLM run does not replace the linear rows.

`--plot-only` must be given the same `--pr-model`, `--n-neighbours`, and
`--glm-simulate` values as the run that wrote the cache.

## References

- Bedia, J., Baño-Medina, J., Legasa, M. N., Iturbide, M., Manzanas, R., Herrera, S., Cofiño, A. S., and Gutiérrez, J. M. (2020). Statistical downscaling with the downscaleR package (v3.1.0): contribution to the VALUE intercomparison experiment. *Geoscientific Model Development*, 13, 1711–1735. https://doi.org/10.5194/gmd-13-1711-2020
- Chandler, R. E., and Wheater, H. S. (2002). Analysis of rainfall variability using generalized linear models: a case study from the west of Ireland. *Water Resources Research*, 38, 1192. https://doi.org/10.1029/2001WR000906
- Coe, R., and Stern, R. D. (1982). Fitting models to daily rainfall data. *Journal of Applied Meteorology*, 21, 1024–1031. https://doi.org/10.1175/1520-0450(1982)021%3C1024:FMTDRD%3E2.0.CO;2
- Gutiérrez, J. M., Maraun, D., Widmann, M., Huth, R., Hertig, E., Benestad, R., Roessler, O., Wibig, J., Wilcke, R., Kotlarski, S., San Martín, D., Herrera, S., Bedia, J., Casanueva, A., Manzanas, R., Iturbide, M., Vrac, M., Dubrovsky, M., Ribalaygua, J., Pórtoles, J., Räty, O., Räisänen, J., Hingray, B., Raynaud, D., Casado, M. J., Ramos, P., Zerenner, T., Turco, M., Bosshard, T., Štěpánek, P., Bartholy, J., Pongracz, R., Keller, D. E., Fischer, A. M., Cardoso, R. M., Soares, P. M. M., Czernecki, B., and Pagé, C. (2019). An intercomparison of a large ensemble of statistical downscaling methods over Europe: Results from the VALUE perfect predictor cross-validation experiment. *International Journal of Climatology*, 39, 3750–3785. https://doi.org/10.1002/joc.5462

The four-neighbour predictor set is M4 in Bedia et al. (2020), not the
predictor set used by GLM-DET inside Gutiérrez et al. (2019), which used
principal components of the full fields. The occurrence threshold and the
deterministic 0/1 rule follow `downscaleR` / `transformeR` (`binaryGrid`,
wet-day threshold 1 mm day\(^{-1}\), climatological probability cutoff).

## Reproduction

From this directory, on the cluster (the Mac mount does not run the fits):

```bash
# Historical oracle: ridge for tasmax and precipitation, one predictor value.
python generate_figure.py

# Bernoulli–Gamma precipitation, deterministic, one predictor value.
python generate_figure.py --pr-model glm --n-jobs 8

# Four nearest predictor nodes, ridge precipitation.
python generate_figure.py --n-neighbours 4 --n-jobs 8

# Four nearest predictor nodes, deterministic GLM.
python generate_figure.py --pr-model glm --n-neighbours 4 --n-jobs 8

# Figure A: apply the perfect-trained GLM (4 neighbours) to imperfect predictors.
# Does not refit. Rewrites imperfect signal rows only, then the land figure.
python generate_figure.py --pr-model glm --n-neighbours 4 --apply-perfect-model --grid land
python generate_figure.py --pr-model glm --n-neighbours 4 --grid all --plot-only

# Stochastic GLM (separate cache; one draw).
python generate_figure.py --pr-model glm --glm-simulate --n-jobs 8

# Replot without refitting. Repeat the same model flags.
python generate_figure.py --pr-model glm --n-neighbours 4 --plot-only
```

The GLM solves complete cells in one batched IRLS, so it should be left on
the default BLAS thread count. `--n-jobs` only parallelises cells that have
missing days. `--grid land`
writes the land-only PDFs and can be combined with any of the flags above.
