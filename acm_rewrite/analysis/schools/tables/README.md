# Tables: Public schools

Written by `schools_analysis.ipynb` (the folder above). Every file is one CSV; `GEOID` is
the 11-digit 2020 census tract ID. Outcome units: **incidents per 1,000 residents per year**
(non-domestic violent crime, FBI definition, 2023–25) unless a column says otherwise.
Rings: **incidents per km² per year**. "Analysis sample" = the 789 study tracts minus control
tracts with partial exposure to public schools.

## Matching inputs and the MALTS fit

| File | What it stores |
|---|---|
| `schools_matching_data_scaled.csv` | The exact matrix MALTS was fit on, one row per analysis tract: `GEOID`; the 30 matching covariates min-max scaled to [0, 1] on the analysis sample (definitions in `analysis/tables/matching_covariates.csv`); `outcome_standardized` (2023–25 rate as a z-score on the analysis sample); `treated` (1/0). |
| `schools_malts_weights_by_fold.csv` | Learned MALTS weights: one row per cross-fitting fold (`fold`; 20 folds = 2 splits × 10 repeats), one column per covariate. A weight is the stretch applied to the scaled covariate; the metric is weight². All weights start at 1. |
| `schools_malts_weights_summary.csv` | Per covariate: `mean_weight` (over folds, used for radii), `sd_weight`, `min_weight`, `max_weight`, `share_of_metric` (mean_weight² ÷ sum of mean_weight²), `rank`. |
| `schools_malts_fold_fit_summary.csv` | Per fold: `fold`, `repeat`, `training_tracts` and `training_treated` (half the metric was learned on), `estimation_tracts` and `estimation_treated` (half that was matched), `optimizer_success`, `optimizer_message`, `objective_value`, `function_evaluations` (COBYLA), `fit_seconds`. |

## Match groups and CATEs

| File | What it stores |
|---|---|
| `schools_match_pairs.csv` | Every pair of tracts matched in at least one fold: `GEOID` (the tract being matched), `matched_GEOID`, `matched_is_treated`, `times_matched` (folds in which `matched_GEOID` was among the tract's 15 nearest treated or 15 nearest control tracts), `folds_both_in_matching_part` (folds in which both tracts were in the matching half: the chances to match), `match_share` (`times_matched` ÷ `folds_both_in_matching_part`), `in_match_group` (`match_share` ≥ 0.75, the match-share threshold). The match group of a tract = its rows with `in_match_group` true; it includes the tract itself. |
| `schools_cate_by_tract.csv` | One row per analysis tract: `treated`; `outcome_per_1000` and `outcome_standardized`; `estimation_appearances` (folds in which the tract was matched); `n_treated_in_group`, `n_control_in_group`; `mean_outcome_treated_members`, `mean_outcome_control_members`; `cate` (their difference, per 1,000 residents per year) and `cate_sd_units` (÷ outcome SD); `match_group_radius` (largest stretched distance from the tract to a member, with the fold-mean weights; the draft called it "diameter"); `pruned` (radius > mean + 2 SD); `has_both_arms`; `retained` (not pruned and has both arms: enters the ATE); `cate_variance` (sampling variance of the CATE given its match group: Σ σ²_j / \|T_i\|² over treated members + the same over control members, with the Abadie–Imbens σ²_j; see `analysis/README.md`, "Variance"). |
| `schools_ate_estimate.csv` | One row: `structure_type`; `ate_per_1000`, `se_per_1000` (Abadie–Imbens conditional variance, the headline), `ci95_low_per_1000`, `ci95_high_per_1000` (ATE ± 1.96 SE); the same in outcome SDs (`ate_sd_units`, `se_sd_units`); `variance_estimator`; `se_homoskedastic_per_1000` (one σ² for all tracts: the cross-validated residual variance) and `se_population_per_1000` (adds the CATE spread ÷ n, for generalizing beyond these tracts); `effective_n_treated`, `effective_n_control` (1 ÷ Σ w_j² per arm, w_j = weight of tract j's outcome in the ATE); `sigma2_homoskedastic`, `cv_r2_covariates` (5-fold cross-validated R² of a linear regression of the outcome on the 30 covariates and treatment); `outcome_mean_per_1000`, `outcome_sd_per_1000` (analysis sample); `tracts_retained`, `treated_retained`, `control_retained`; `pruning_threshold_radius`; the design settings `match_share_threshold`, `k_train`, `k_estimation`, `n_splits`, `n_repeats`. The ATE averages the CATEs of all retained tracts, treated and control: an ATE, not an ATT. |
| `schools_ate_weight_by_tract.csv` | One row per analysis tract: `treated`; `ate_weight` (w_j: the ATE = Σ treated w_j Y_j − Σ control w_j Y_j; each arm's weights sum to 1; 0 if the tract is in no retained group); `signed_ate_weight` (+w_j treated, −w_j control); `retained_groups_containing` (retained match groups the tract belongs to); `outcome_per_1000`; `sigma2_abadie_imbens` (σ²_j = 4/5 × (outcome − mean outcome of the 4 nearest same-arm tracts in the learned metric)²); `cv_residual` (out-of-fold residual of the linear regression above); `share_of_ate_variance` (w_j² σ²_j ÷ Var(ATE)). |
| `schools_variance_estimator_comparison.csv` | One row per variance estimator: `estimator`; `sigma2` (the σ² used; for rows with a σ²_j per tract, the w_j²-weighted mean); `ate_per_1000`; `se_per_1000`; `ci95_low_per_1000`, `ci95_high_per_1000`; `note`. Rows: the headline (Abadie–Imbens); constant σ² = residual variance; the same with correlated errors between adjacent tracts; the population ATE; the draft's choice (σ² = total outcome variance, which overstates the SE). |
| `schools_spatial_residual_check.csv` | `quantity`, `value`: tracts and adjacent (queen-contiguity) tract pairs; Moran's I of the cross-validated residuals; the residual correlation between adjacent tracts; the constant-σ² SE with independent errors and with that correlation between adjacent tracts, and their ratio. |
| `schools_match_share_threshold_sensitivity.csv` | One row per match-share threshold (0.5, 0.75): `main_estimate` (true for the threshold used); median treated and control members per retained group; `tracts_lacking_an_arm`; `treated_pruned`; `tracts_retained`; ATE, SE (Abadie–Imbens) and 95% CI; effective sample sizes; `covariates_smd_above_0_1_after`. Same learned metrics and σ²_j; only group membership changes. |

## Diagnostics

| File | What it stores |
|---|---|
| `schools_covariate_balance.csv` | Per covariate (scaled values): `mean_treated_before`, `mean_control_before`, `smd_before` (treated vs all controls); `mean_treated_members_after`, `mean_control_members_after`, `smd_after` (mean over retained tracts of treated-member mean − control-member mean, the comparison the ATE averages); `pooled_sd` (from the sample before matching; denominator of both SMDs). |
| `schools_control_reuse_by_tract.csv` | One row per control tract: `groups_of_retained_treated_tracts` (how many retained treated tracts have it in their match group) and `groups_of_all_retained_tracts`. |
| `schools_sample_sizes_and_diagnostics.csv` | `quantity`, `value`, `note`: study and analysis sample sizes, controls dropped for partial exposure, tracts pruned (treated pruning = lack of overlap), tracts retained, the pruning threshold, median match-group sizes, effective sample sizes of the ATE, control reuse, optimizer convergence, number of covariates with \|SMD\| > 0.1 before and after matching. |

## Ring analysis

| File | What it stores |
|---|---|
| `schools_ring_crime_density_by_center.csv` | One row per ring center: `GEOID`; `center_type` (`structure` = an included school in a treated tract; `control street point` = a random point on a counted OSM street inside a control tract, ≥ 400 m from any school); `center_id`; `x`, `y` (EPSG:26916, m); one column per ring (`0–50 m` … `350–400 m`): 2023–25 violent incidents per km² of ring area inside the city limits and the 792 city tracts, per year. 20 points per control tract, drawn with seed 42. |
| `schools_ring_crime_density_by_tract.csv` | One row per analysis tract: `treated`, `n_centers`, and the mean ring density over the tract's centers (empty for a control tract with no eligible street). |
| `schools_ring_cate_by_tract.csv` | One row per tract and ring: `ring`; `n_treated_in_group`, `n_control_in_group` (members that have a ring outcome); `mean_density_treated_members`, `mean_density_control_members`; `cate` (their difference); `sigma2_abadie_imbens` (σ²_j from this ring's outcomes of the 4 nearest same-arm tracts); `cate_variance` (from those σ²_j, as at tract level); `retained` (retained at tract level and ring CATE defined). Match groups and pruning are the tract-level ones. |
| `schools_ring_ate_by_distance.csv` | One row per ring: `ring`, `ring_index`, `ring_midpoint_m`; `ate`, `se` (Abadie–Imbens), `ci95_low`, `ci95_high`; `se_homoskedastic`, `se_population`, `se_total_outcome_variance` (alternatives, as in the variance comparison table); `n_tracts`; `effective_n_treated`, `effective_n_control`; `mean_density_treated_members`, `mean_density_control_members` (means over retained tracts); `sigma2_homoskedastic`, `cv_r2` (residual variance and cross-validated R² of a linear regression of the ring outcome on the covariates and treatment); `outcome_variance`. |
