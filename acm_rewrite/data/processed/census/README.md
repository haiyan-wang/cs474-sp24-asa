# Processed data: census

Produced by `preprocessing/01_census.ipynb` from the NHGIS files in `data/raw/census/`
(ACS 2018–22 5-year estimates; U.S. Census Bureau via IPUMS NHGIS, https://www.nhgis.org).

## `acs_demographic_covariates_cook_tracts_2018_22.csv`

One row per 2020 census tract in Cook County, Illinois (1,332 tracts; the city sample is
selected in `02_geography`). Values are **unscaled**; min-max scaling happens when the
analysis table is assembled (Phase B).

| Variable | Definition | NHGIS source columns |
|---|---|---|
| `GEOID` | 11-digit 2020 tract GEOID, string | `STATEFP` + `COUNTYFP` + `TRACTA` |
| `total_pop` | Total population | `AV0AA225` |
| `num_households` | Households ÷ total population | `AR5AA225` |
| `m_juv`, `m_ad`, `m_eld` | Males aged 0–19, 20–64, 65+ ÷ total population | `B58AA225`–`B58AR225` |
| `f_juv`, `f_eld` | Females aged 0–19, 65+ ÷ total population (`f_ad` omitted: the six age × sex shares sum to 1) | `B58AS225`–`B58BJ225` |
| `black_pop` | Black or African American alone ÷ total population | `AA0AB225` |
| `asian_pop` | Asian and Pacific Islander alone ÷ total population | `AA0AD225` |
| `hispanic_pop` | Hispanic or Latino (any race) ÷ total population | `A35AA225` |
| `no_highschool` | Persons 25+ with less than 9th grade or 9th–12th grade without diploma ÷ total population | `B85AA225` + `B85AB225` |
| `college` | Persons 25+ with an associate's, bachelor's or graduate/professional degree ÷ total population | `B85AE225` + `B85AF225` + `B85AG225` |
| `in_labor` | Persons 16+ in the labor force ÷ total population | `B84AA225` |
| `unemployed` | Unemployment rate: civilian unemployed ÷ labor force | `B84AE225` ÷ `B84AA225` |
| `median_income` | Median household income, 2022 dollars (ACS top code 250,001) | `B79AA225` |
| `poverty` | Persons below the poverty level ÷ total population | `CL6AA225` |
| `male_never_married`, `male_married`, `male_divorced` | Males 15+ never married / now married (incl. separated) / divorced ÷ total population | `BL1AA225`, `BL1AB225`, `BL1AF225` |

Missing values: shares are empty for the 4 Cook County tracts with no residents;
`median_income` is empty for 16 tracts where the ACS suppresses it. The 20th demographic
covariate, `pop_density`, is in `data/processed/geography/chicago_city_tracts_2020.csv`.
