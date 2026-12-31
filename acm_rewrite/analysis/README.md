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
| 2 | `stations/stations_analysis.ipynb` | about 4.5 min | `stations/tables/`, `stations/figures/` |
| 2 | `libraries/libraries_analysis.ipynb` | about 5 min | `libraries/tables/`, `libraries/figures/` |
| 2 | `schools/schools_analysis.ipynb` | about 3.5 min | `schools/tables/`, `schools/figures/` |
| 2 | `bars/bars_analysis.ipynb` | about 4 min | `bars/tables/`, `bars/figures/` |
| 3 | `comparison/compare_structure_types.ipynb` | seconds | `comparison/tables/`, `comparison/figures/` |

The four step-2 notebooks are independent and can run in parallel (the times above were
measured that way on 2026-12-30; the whole run takes about 5 minutes). In a terminal,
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

**The saved outputs are from the 2026-12-30 run.** Two code changes on 2026-12-31 are not
yet reflected in them: bar locations are no longer merged within 20 m (`05_structures`,
already rerun: bars treated 350 → 351) and ring areas are clipped to the city limits ∩ the
792 city tracts. Rerun this folder before using its numbers.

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
4. **MALTS.** C = 1, k_train = 15, k_estimation = 20, no reweighting. Repeated stratified
   K-fold, 5 splits × 2 repeats (libraries: 4 splits, because only 80 tracts are treated),
   random_state = 42. In each fold the metric is learned on one part and the other parts
   are matched. Tract j is in tract i's match group if they matched in at least 2 folds.
5. **CATE and ATE.** CATE_i = mean outcome of the treated members of i's group − mean of
   its control members, for every tract (treated and control). Match groups whose radius
   (largest stretched distance to a member) exceeds mean + 2 SD are pruned. ATE = mean CATE
   over the retained tracts.
6. **Variance.** Parikh et al. (2022): Var(ATE) = (1/n²)[Σ Var(CATE_i) + Σ_{i≠k} s²
   (|T_i∩T_k|/(|T_i||T_k|) + |C_i∩C_k|/(|C_i||C_k|))], where T and C are treated and
   control group members, s² is the outcome variance and Var(CATE_i) is the draft's
   heuristic ((q.975 − q.025)/4)² from gradient-boosting quantile fits. 95% CI = ATE ±
   1.96 SE.
7. **Rings.** Violent incidents per km² per year in 50 m rings out to 400 m, ring area
   clipped to the city limits ∩ the 792 city tracts (the area the incident data cover:
   CPD records nothing past the city limits, and `04_crime` keeps only incidents in the
   city tracts). Treated tracts: around each included structure (averaged within the
   tract). Control tracts: around 20 random points on counted OSM streets inside the tract,
   at least 400 m from any structure of the type. Ring CATEs and ATEs reuse the tract-level
   match groups and pruning.

## Changes from the draft code (`../../scripts/`)

- **Variance:** the draft multiplied the overlap matrices (`np.matmul`) where the formula
  needs elementwise products, so its SEs were not the estimator's. Fixed in
  `ate_and_variance`.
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

- **The variance estimator** treats every shared group member as contributing the full
  outcome variance s², so the covariance term is about 99.9% of the total. It is likely
  conservative. The paper needs a section on this (Phase C).
- **Var(CATE_i)** is a heuristic, not a derived variance.
- **The learned metric is unstable.** MALTS's objective has many local optima, and COBYLA
  lands in a different one after tiny input changes. In one schools fold, inputs differing by
  4×10⁻¹⁶ (pandas' fast vs exact CSV parser) gave objectives of 83.3 vs 76.1 and shared only
  65% of matched pairs. Past violent crime dominated the metric in both (59% vs 72% of it).
  The notebooks read CSVs exactly (`float_precision="round_trip"`), so a rerun with the same
  package versions reproduces the results bit for bit. The ATEs are still one draw over these
  optima: a stability check over fold seeds is not done yet.
- **Balance:** MALTS stretches the covariates that predict the outcome, chiefly past violent
  crime, and balances those. Covariates with small weights can stay unbalanced or get worse
  (see each `<type>_covariate_balance.csv`).
- **Ring analysis:** CPD shifts each incident within its block for privacy, so the 0–50 m
  ring is the least precise. Control street points sit on counted streets; treated
  structures sit wherever they are (often on major roads), so part of the near-ring
  difference reflects street type.
