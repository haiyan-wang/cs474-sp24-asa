# Tables: tract table (shared by every structure analysis)

Written by `01_tract_table.ipynb`. `GEOID` = 11-digit 2020 census tract ID.

| File | What it stores |
|---|---|
| `tract_table_covariates_outcome_treatment.csv` | One row per study tract (789: Chicago tracts with at least 500 residents). Identifiers (`GEOID`, `tract_name`, `community_area_number`, `community_area_name`), `land_area_km2`, `water_area_km2`; the 30 matching covariates **unscaled** (each notebook scales them on its own sample); the outcome `violent_rate_2023_25` (non-domestic violent incidents per resident per year, 2023–25) with `violent_count_2018_22`, `violent_count_2023_25`; untransformed versions of the logged covariates (`pop_density`, `daytime_pop`) and their parts (`wac_jobs`, `rac_jobs`); `median_income_imputed` (true for the 11 tracts whose income was imputed); per structure type `n_<type>` (included structures in the tract), `treated_<type>`, `n_excluded_<type>`, `partial_<type>` (a structure of the type stood in the tract for part of 2023–25; such control tracts are dropped from that type's analysis). |
| `matching_covariates.csv` | The 30 covariates MALTS matches on: `covariate`, `group` (demographics, past crime, street layout, land use, daytime population), `transform` (none or natural log), `definition`, `source`. |
| `matching_covariate_summary_statistics.csv` | Per matching covariate over the 789 tracts: count, mean, SD, min, 1st/25th/50th/75th/99th percentiles, max, and `max_over_median` (flags long right tails). |
| `median_income_imputation.csv` | The 11 tracts with suppressed ACS median income: their predictors, `imputed_median_income` (linear regression of log income on poverty, education, labor force, race/ethnicity, households and elderly shares, fit on the other 778 tracts) and the regression's 5-fold `cross_validated_r2`. |

Figures (`../figures/`): `violent_crime_rate_2023_25_map.png` (the outcome by tract) and
`matching_covariate_correlations.png` (correlations among the 30 covariates).
