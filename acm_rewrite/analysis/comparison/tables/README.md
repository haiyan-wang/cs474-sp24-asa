# Tables: the four structure types side by side

Written by `compare_structure_types.ipynb` (the folder above) from the structure notebooks'
tables. Rows follow the H2 anonymity ranking (most to least anonymous): 'L' stations,
libraries, bars, public schools. Units: incidents per 1,000 residents per year (tract
level) and incidents per km² per year (rings).

| File | What it stores |
|---|---|
| `ate_by_structure_type.csv` | One row per type: `h2_anonymity_rank`, `structure_type`, `structure_label`; the tract-level ATE, SE and 95% CI per 1,000 residents per year (`*_per_1000`) and in outcome SDs (`*_sd_units`, the scale comparable across types); `tracts_retained`, `treated_retained`, `control_retained`; `outcome_mean_per_1000`, `outcome_sd_per_1000`; `pruning_threshold_radius`; `share_of_variance_from_covariances`. Copied from each `<type>_ate_estimate.csv`. |
| `summary_sample_sizes_thresholds_effects.csv` | The summary table for the paper: treated and control tracts analyzed, controls dropped for partial exposure, treated and control tracts pruned, tracts retained, pruning threshold, number of covariates with \|SMD\| > 0.1 before and after matching, ATE with its 95% CI, ATE in outcome SDs. |
| `ring_ate_by_structure_type.csv` | Every type's `<type>_ring_ate_by_distance.csv` stacked, with `structure_type` and `structure_label` (columns described in any structure folder's `tables/README.md`). |
| `malts_weight_shares_by_structure_type.csv` | Share of the MALTS metric (weight² ÷ sum of weight², fold-mean weights) per covariate (rows, sorted by mean share) and type (columns). |

Figures (`../figures/`): `ate_by_structure_type.png` (tract-level ATEs with 95% CIs, in
outcome SDs and per 1,000 residents), `ring_ate_by_structure_type.png` (ring ATEs by
distance, one panel per type), `malts_weight_shares_by_structure_type.png` (heat map of
the 15 covariates with the largest mean share).
