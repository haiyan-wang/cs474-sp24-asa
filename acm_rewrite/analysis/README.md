# Phase B: MALTS analysis

Estimates the effect of four foot-traffic structures ('L' stations, libraries, public
schools, bars) on non-domestic violent crime in Chicago census tracts, 2023–25, by
matching tracts with MALTS on 30 pre-period (2018–22) covariates. Inputs are the processed
files from `../preprocessing/` (run Phase A first; see `../README.md`).

## Run order

Run each notebook from its own folder (paths are relative to the notebook). Environment:
`../requirements.txt` (conda env `cs474`, Python 3.9).

| Step | Notebook | Run time | Writes |
|---|---|---|---|
| 1 | `01_tract_table.ipynb` | under 1 min | `tables/`, `figures/` |
| 2 | `stations/stations_analysis.ipynb` | about 17 min | `stations/tables/`, `stations/figures/` |
| 2 | `libraries/libraries_analysis.ipynb` | about 35 min | `libraries/tables/`, `libraries/figures/` |
| 2 | `schools/schools_analysis.ipynb` | about 25 min | `schools/tables/`, `schools/figures/` |
| 2 | `bars/bars_analysis.ipynb` | about 23 min | `bars/tables/`, `bars/figures/` |
| 3 | `comparison/compare_structure_types.ipynb` | seconds | `comparison/tables/`, `comparison/figures/` |

The four step-2 notebooks are independent and can run in parallel. The times above were
measured that way on 2026-12-31 on an 8-core Mac, each notebook fitting 2 of its 20 MALTS
folds at a time (`N_JOBS = 2` at the top of each notebook; raise it when running one notebook
alone). The whole run takes about 35 minutes. In a terminal,
from the repository root:

```
cd acm_rewrite/analysis
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_tract_table.ipynb
for t in stations libraries schools bars; do
  (cd $t && python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ${t}_analysis.ipynb) &
done; wait
(cd comparison && python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 compare_structure_types.ipynb)
```

Every table folder has a `README.md` describing each file and column.

The saved outputs are from the 2026-12-31 run, which includes the 2026-12-31 bar-location
and ring-area changes and the new matching design and variance estimator.

## Layout

```
analysis/
  01_tract_table.ipynb         one table of covariates, outcome and treatment for the 789 study tracts
  tables/, figures/            its outputs
  <type>/<type>_analysis.ipynb one notebook per structure type (same code, different settings at the top)
  <type>/tables/, figures/     its outputs, every file prefixed <type>_
  comparison/                  the four types side by side (ATEs, rings, weights, summary table)
  malts_analysis_tools.py      functions the notebooks call: cross-fitting, CATEs, variance, rings, plots
  malts_src.py                 MALTS (pymalts), vendored from ../../scripts/malts_src.py with fixes
```

The structure notebooks share code through `malts_analysis_tools.py` instead of repeating
about 400 lines four times; each function is documented where it is defined.

## Method

1. **Sample.** The 789 study tracts. Treated = contains a structure of the type present in
   both 2023 and 2025. Control tracts where a structure of the type stood for only part of
   2023–25 are dropped from that type's analysis (stations 2, libraries 0, schools 3, bars 14).
2. **Covariates.** 30, listed in `tables/matching_covariates.csv`: 20 ACS 2018–22
   demographics, the 2018–22 violent crime rate, 4 street-layout measures, 4 land-use
   shares and daytime population. Population density and daytime population are logged
   (both have extreme right tails: one Edgewater tract has 2.4 times the next-highest
   density). Min-max scaled on each analysis sample. Median household income is
   suppressed by the ACS in 11 tracts; `01_tract_table` imputes it from a linear regression
   of log income on 11 socioeconomic covariates (poverty, college, no_highschool, in_labor,
   unemployed, black_pop, hispanic_pop, asian_pop, num_households, m_eld, f_eld), fit on
   the other 778 tracts (5-fold cross-validated R² 0.805). Flag `median_income_imputed`;
   tracts, values and fit in `tables/median_income_imputation.csv`.
3. **Outcome.** Non-domestic violent incidents per resident per year, 2023–25. MALTS
   learns its metric on the standardized (z-scored) rate; effects are reported per 1,000
   residents per year and in outcome SDs.
4. **MALTS.** C = 1, k_train = 15, k_estimation = 15, no reweighting. Repeated stratified
   K-fold, 2 splits × 10 repeats, random_state = 42: in each fold the metric is learned on
   one half of the tracts and every tract of the other half is matched to its 15 nearest
   treated and 15 nearest control tracts in that half. Each tract is matched 10 times, and
   a pair of tracts shares the matching half about 5 times. The **match share** of j for i
   = folds in which j was among i's matches ÷ folds in which both were in the matching
   half. Tract j is in tract i's match group if its share is at least 75%; each notebook
   also reports the ATE at 50% (`<type>_match_share_threshold_sensitivity.csv`). Folds run
   two at a time in separate processes (`N_JOBS`); the results do not depend on it.
5. **CATE and ATE.** CATE_i = mean outcome of the treated members of i's group − mean of
   its control members, for every tract (treated and control). Match groups whose radius
   (largest stretched distance to a member) exceeds mean + 2 SD are pruned. ATE = mean CATE
   over the retained tracts.
6. **Variance**, conditional on the tracts and their match groups.
   - *Model.* Y_j = μ(X_j, T_j) + ε_j, with independent ε_j of variance σ²_j = Var(Y | X_j, T_j):
     the noise left once the covariates are accounted for.
   - *Expansion.* With T_i, C_i the treated and control members of i's group and R the n
     retained tracts, Var(ATE) = (1/n²)[Σ_i Var(CATE_i) + Σ_{i≠k} Cov(CATE_i, CATE_k)], where
     Var(CATE_i) = Σ_{j∈T_i} σ²_j/|T_i|² + Σ_{j∈C_i} σ²_j/|C_i|² and
     Cov(CATE_i, CATE_k) = Σ_{j∈T_i∩T_k} σ²_j/(|T_i||T_k|) + Σ_{j∈C_i∩C_k} σ²_j/(|C_i||C_k|).
     With one constant σ² this is the Parikh et al. (2022) formula.
   - *Collapsed form.* The ATE is a weighted sum of outcomes, Σ_treated w_j Y_j − Σ_control
     w_j Y_j, with w_j = (1/n) Σ_{i∈R} 1[j∈T_i]/|T_i| (controls: C_i). Summing the
     expansion over i and k gives **Var(ATE) = Σ_j w_j² σ²_j**, the conditional variance of a
     matching estimator in Abadie and Imbens (2006, Econometrica 74(1)). Each notebook checks
     that Σ ± w_j Y_j reproduces the ATE and saves w_j (`<type>_ate_weight_by_tract.csv`).
   - *Estimate of σ²_j (headline).* Abadie–Imbens: σ²_j = J/(J+1)·(Y_j − mean of its J = 4
     nearest same-arm tracts)², nearest in the learned metric (fold-mean weights). It lets
     the noise differ across tracts. 95% CI = ATE ± 1.96 SE.
   - *Reported alternatives* (`<type>_variance_estimator_comparison.csv`): one σ² for all
     tracts (5-fold cross-validated residual variance of a linear regression of the outcome
     on the 30 covariates and treatment); that with correlated errors between adjacent
     tracts (residual correlation across queen-contiguous pairs; `<type>_spatial_residual_check.csv`);
     the population ATE (adds (1/n²) Σ_i (CATE_i − ATE)², an upper bound); and the draft's
     σ² = total outcome variance, which overstates the SE.
   - *Not included:* fit noise. Refitting MALTS with another seed gives other groups; the
     SEs treat the learned metrics and groups as fixed. Averaging over 10 repeats reduces
     that noise but does not measure it. The standard bootstrap is not a valid substitute:
     it is inconsistent for nearest-neighbour matching with a fixed number of matches
     (Abadie and Imbens 2008, Econometrica 76(6)).
7. **Rings.** Violent incidents per km² per year in 50 m rings out to 400 m, ring area
   clipped to the city limits ∩ the 792 city tracts (the area the incident data cover:
   CPD records nothing past the city limits, and `04_crime` keeps only incidents in the
   city tracts). Treated tracts: around each included structure (averaged within the
   tract). Control tracts: around 20 random points on counted OSM streets inside the tract,
   at least 400 m from any structure of the type. Ring CATEs and ATEs reuse the tract-level
   match groups and pruning. Each ring's variance uses σ²_j from that ring's outcomes
   (same neighbours rule, same learned metric).

## Changes from the draft code (`../../scripts/`)

- **Variance, noise level:** the draft used σ² = s², the outcome's variance across all
  tracts (73.6 for the tract rate per 1,000). That includes the differences between tracts
  that the covariates explain (cross-validated R² about 0.9), which matching holds fixed;
  the noise given the covariates is about 7.4. The draft's SEs were about 3 times too
  large. Replaced by the Abadie–Imbens σ²_j (Method, step 6).
- **Variance, CATE term:** the draft's Var(CATE_i) = ((q.975 − q.025)/4)² from
  gradient-boosting quantile fits of the CATEs on the covariates measured how CATEs spread
  across similar tracts (heterogeneity), not sampling variance. Replaced by the model's
  Var(CATE_i), which makes the estimator collapse exactly to Σ_j w_j² σ²_j.
- **Variance, matrix product:** the draft multiplied the overlap matrices (`np.matmul`)
  where the formula needs elementwise products.
- **Cross-fitting and group sizes:** the draft used 5 splits × 2 repeats (libraries 4),
  k_train = 15, k_estimation = 20 and "matched in at least 2 folds". Three problems: (1)
  the metric was learned on a fifth of the tracts (about 158, of which 19 treated for
  stations), and the weights changed with the training sample; in a stations test, learning
  on half the tracts raised the correlation of weights across training samples from 0.88
  to 0.99. (2) With k_train = 15, each treated training tract's prediction averaged about
  80% of the other treated training tracts for stations and libraries, whatever the
  metric, so the treated half of the objective carried almost no information. (3) Groups
  were coarse and the 2-fold count rule loose: a station tract's group held a median of 33
  of the 95 treated tracts. Now 2 splits × 10 repeats, k_train = 15, k_estimation = 15 and
  a 75% match-share threshold. Learning on half the tracts fixes (2): 15 neighbours are
  about a third of the treated training tracts (stations 15 of about 47, libraries 15 of
  about 39). Fifteen nearest tracts within a half-sample correspond to about the 30 nearest
  in the full sample, so the share threshold, not k_estimation alone, sets the group size.
  A run with k_train = 8 and k_estimation = 12 was tried and dropped: on 8 stations folds
  the median correlation of covariate shares between folds fell from 0.96 (k_train = 15)
  to 0.90.
- **Outcome scale:** the draft fit MALTS on the raw rate (about 0.01), where the
  regularizer swamps the loss and the weights stayed at 1 (no metric learned). Fit on the
  standardized rate instead.
- **Convergence:** COBYLA's default 1,000 function evaluations stop before convergence with
  30 covariates (37 of the 38 folds needed more: 881 to 26,258 evaluations, median about
  11,000). The cap is now 100,000, and each
  notebook reports how many folds converged.
- **Reproducibility:** pymalts built its covariate list with `list(set(...))`, whose order
  changes between Python processes, so the same seed gave different fits. The vendored copy
  keeps data column order. It also no longer silences all warnings, and its unused
  `malts_mf` uses scikit-learn's current loss name.

## Caveats

- **The SEs are conditional** on the learned metrics and match groups (fit noise is not in
  them; see Method, step 6).
- **Abadie–Imbens σ²_j assumes close same-arm neighbours.** For the tract outcome the
  covariates explain about 90% of the variance. For the ring outcomes they explain far less
  (cross-validated R² 0.13–0.60), so neighbours' expected ring densities differ more
  and σ²_j is biased upward there (conservative ring intervals).
- **The learned metric still varies between folds.** MALTS's objective has many
  near-equivalent optima, and COBYLA stops in different ones. Across the 20 folds, the
  median correlation between two folds' covariate shares (weight² ÷ sum) is 0.95–0.98
  (lowest pair 0.81–0.89), against 0.83–0.92 in the draft's design and 0.89–0.96 with
  k_train = 8 on half the tracts. Match groups average over 20 fits;
  the variation that remains between seeds (fit noise) is not in the SEs. A rerun with the
  same package versions reproduces the results bit for bit: CSVs are read exactly
  (`float_precision="round_trip"`; a last-bit difference once moved a fold's optimum), and
  a fold's result does not depend on `N_JOBS`.
- **Balance:** MALTS stretches the covariates that predict the outcome, chiefly past violent
  crime, and balances those. Covariates with small weights can stay unbalanced or get worse
  (see each `<type>_covariate_balance.csv`).
- **Ring analysis:** CPD shifts each incident within its block for privacy, so the 0–50 m
  ring is the least precise. Control street points sit on counted streets; treated
  structures sit wherever they are (often on major roads), so part of the near-ring
  difference reflects street type.
