# Processed data: crime

Produced by `preprocessing/04_crime.ipynb` from CPD's Crimes – 2001 to Present
(Chicago Police Department, https://data.cityofchicago.org/d/ijzp-q8t2), saved in
`data/raw/crime/`.

**Violent crime** = FBI definition via `fbi_code`: `01A` murder and nonnegligent
manslaughter, `02` criminal sexual assault, `03` robbery, `04A` aggravated assault, `04B`
aggravated battery. **Domestic incidents are excluded.** Records without coordinates are
dropped (about 11% of criminal sexual assaults, under 1% of the other offenses), as are
the 450 located records that fall outside every city tract.

## `nondomestic_violent_crime_rates_by_tract.csv`

One row per city tract (792).

| Variable | Definition |
|---|---|
| `GEOID` | 11-digit 2020 tract GEOID |
| `violent_count_2018_22` | Non-domestic violent incidents in the tract, 2018-01-01 to 2022-12-31 |
| `violent_count_2023_25` | Same, 2023-01-01 to 2025-12-31 |
| `violent_rate_2018_22` | `violent_count_2018_22` ÷ 5 ÷ `total_pop` (ACS 2018–22): incidents per resident per year; the past-crime matching covariate |
| `violent_rate_2023_25` | `violent_count_2023_25` ÷ 3 ÷ `total_pop`: the tract-level outcome |

Rates are empty for the 3 tracts with no residents.

## `nondomestic_violent_crime_incidents_2018_2025.gpkg`

Every non-domestic violent incident with coordinates inside a city tract (156,554 points),
for the ring analysis. Geometry: points in EPSG:26916 (meters), positions shifted within
the block by CPD.

| Variable | Definition |
|---|---|
| `id`, `case_number` | CPD record ID and case number |
| `date`, `year` | Incident date and time (ISO text), year |
| `window` | `2018_22` or `2023_25` |
| `fbi_code`, `primary_type`, `description` | Offense codes and labels |
| `location_description` | Type of place |
| `GEOID` | City tract containing the point |
