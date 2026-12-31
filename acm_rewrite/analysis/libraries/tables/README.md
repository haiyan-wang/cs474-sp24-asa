# Tables: Libraries

Written by `libraries_analysis.ipynb` (the folder above). Every file is one CSV; `GEOID` is
the 11-digit 2020 census tract ID. Outcome units: **incidents per 1,000 residents per year**
(non-domestic violent crime, FBI definition, 2023–25) unless a column says otherwise.
Rings: **incidents per km² per year**. "Analysis sample" = the 789 study tracts minus control
tracts with partial exposure to libraries.

## Matching inputs and the MALTS fit

| File | What it stores |
|---|---|
| `libraries_matching_data_scaled.csv` | The exact matrix MALTS was fit on, one row per analysis tract: `GEOID`; the 30 matching covariates min-max scaled to [0, 1] on the analysis sample (definitions in `analysis/tables/matching_covariates.csv`); `outcome_standardized` (2023–25 rate as a z-score on the analysis sample); `treated` (1/0). |
| `libraries_malts_weights_by_fold.csv` | Learned MALTS weights: one row per cross-fitting fold (`fold`), one column per covariate. A weight is the stretch applied to the scaled covariate; the metric is weight². All weights start at 1. |
| `libraries_malts_weights_summary.csv` | Per covariate: `mean_weight` (over folds, used for radii), `sd_weight`, `min_weight`, `max_weight`, `share_of_metric` (mean_weight² ÷ sum of mean_weight²), `rank`. |
| `libraries_malts_fold_fit_summary.csv` | Per fold: `fold`, `repeat`, `training_tracts` and `training_treated` (part the metric was learned on), `estimation_tracts` and `estimation_treated` (part that was matched), `optimizer_success`, `optimizer_message`, `objective_value`, `function_evaluations` (COBYLA). |

## Match groups and CATEs

| File | What it stores |
|---|---|
| `libraries_match_pairs.csv` | Every pair of tracts matched in at least one fold: `GEOID` (the tract being matched), `matched_GEOID`, `matched_is_treated`, `times_matched` (folds in which they matched), `in_match_group` (`times_matched` ≥ 2, the match threshold). The match group of a tract = its rows with `in_match_group` true; it includes the tract itself. |
| `libraries_cate_by_tract.csv` | One row per analysis tract: `treated`; `outcome_per_1000` and `outcome_standardized`; `estimation_appearances` (folds in which the tract was matched); `n_treated_in_group`, `n_control_in_group`; `mean_outcome_treated_members`, `mean_outcome_control_members`; `cate` (their difference, per 1,000 residents per year) and `cate_sd_units` (÷ outcome SD); `match_group_radius` (largest stretched distance from the tract to a member, with the fold-mean weights; the draft called it "diameter"); `pruned` (radius > mean + 2 SD); `has_both_arms`; `retained` (not pruned and has both arms: enters the ATE); `cate_variance` (heuristic Var(CATE), see `analysis/README.md`). |
| `libraries_ate_estimate.csv` | One row: `ate_per_1000`, `se_per_1000`, `ci95_low_per_1000`, `ci95_high_per_1000` (ATE ± 1.96 SE); the same in outcome SDs (`ate_sd_units`, `se_sd_units`); `outcome_mean_per_1000`, `outcome_sd_per_1000` (analysis sample); `tracts_retained`, `treated_retained`, `control_retained`; `pruning_threshold_radius`; the two variance terms `sum_cate_variances` and `sum_covariances` and `share_of_variance_from_covariances`. The ATE averages the CATEs of all retained tracts, treated and control: an ATE, not an ATT. |

## Diagnostics

| File | What it stores |
|---|---|
| `libraries_covariate_balance.csv` | Per covariate (scaled values): `mean_treated_before`, `mean_control_before`, `smd_before` (treated vs all controls); `mean_treated_members_after`, `mean_control_members_after`, `smd_after` (mean over retained tracts of treated-member mean − control-member mean, the comparison the ATE averages); `pooled_sd` (from the sample before matching; denominator of both SMDs). |
| `libraries_control_reuse_by_tract.csv` | One row per control tract: `groups_of_retained_treated_tracts` (how many retained treated tracts have it in their match group) and `groups_of_all_retained_tracts`. |
| `libraries_sample_sizes_and_diagnostics.csv` | `quantity`, `value`, `note`: study and analysis sample sizes, controls dropped for partial exposure, tracts pruned (treated pruning = lack of overlap), tracts retained, the pruning threshold, median match-group sizes, control reuse, optimizer convergence, number of covariates with \|SMD\| > 0.1 before and after matching. |

## Ring analysis

| File | What it stores |
|---|---|
| `libraries_ring_crime_density_by_center.csv` | One row per ring center: `GEOID`; `center_type` (`structure` = an included library in a treated tract; `control street point` = a random point on a counted OSM street inside a control tract, ≥ 400 m from any library); `center_id`; `x`, `y` (EPSG:26916, m); one column per ring (`0–50 m` … `350–400 m`): 2023–25 violent incidents per km² of ring area inside the city limits and the 792 city tracts, per year. 20 points per control tract, drawn with seed 42. |
| `libraries_ring_crime_density_by_tract.csv` | One row per analysis tract: `treated`, `n_centers`, and the mean ring density over the tract's centers (empty for a control tract with no eligible street). |
| `libraries_ring_cate_by_tract.csv` | One row per tract and ring: `ring`; `n_treated_in_group`, `n_control_in_group` (members that have a ring outcome); `mean_density_treated_members`, `mean_density_control_members`; `cate` (their difference); `cate_variance`; `retained` (retained at tract level and ring CATE defined). Match groups and pruning are the tract-level ones. |
| `libraries_ring_ate_by_distance.csv` | One row per ring: `ring`, `ring_index`, `ring_midpoint_m`; `ate`, `se`, `ci95_low`, `ci95_high`; `n_tracts`; `mean_density_treated_members`, `mean_density_control_members` (means over retained tracts); `sum_cate_variances`, `sum_covariances`, `outcome_variance` (variance terms). |
