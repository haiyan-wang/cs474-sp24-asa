# Raw data: census

Used by `preprocessing/01_census.ipynb`. These files are **not downloaded automatically**:
NHGIS requires a free login. Recreate them with the recipe below.

| File | Dataset | Creator | URL | Description |
|---|---|---|---|---|
| `nhgis_acs5_us_tracts_2018_22_demographics.csv` (+ `_codebook.txt`) | NHGIS time series tables, ACS 2018–22 5-year, census tracts | U.S. Census Bureau, via IPUMS NHGIS (University of Minnesota) | https://www.nhgis.org | Counts for every U.S. 2020 census tract. Tables: AV0 total population, AV1 sex, B58 sex × age, AA0 race, AR5 households, BL1 marital status by sex, B85 educational attainment (25+), B84 labor force (16+), B79 median household income, CL6 persons below poverty. Columns end in `225` (2018–22); `...M` columns are margins of error. |
| `nhgis_acs5_us_tracts_2008_22_hispanic_origin.csv` (+ `_codebook.txt`) | NHGIS time series tables, ACS 5-year, census tracts | U.S. Census Bureau, via IPUMS NHGIS | https://www.nhgis.org | Same tracts, three periods side by side. Only table A35 (persons of Hispanic or Latino origin, source ACS table B03001), column `A35AA225` (2018–22), is used. Row 2 holds long labels. |

## Variables used

| Column | Meaning |
|---|---|
| `STATEFP`, `COUNTYFP`, `TRACTA` | State, county and tract codes; GEOID = their concatenation (2 + 3 + 6 digits) |
| `NHGISCODE` (Hispanic-origin file) | GISJOIN code `G` + state + `0` + county + `0` + tract; GEOID = characters [1:3] + [4:7] + [8:14] |
| `AV0AA225` | Total population |
| `AV1AA225`, `AV1AB225` | Male, female (consistency check only) |
| `B58AA225`–`B58AR225`, `B58AS225`–`B58BJ225` | Male and female counts in 18 age bins (under 5 … 85+) |
| `AA0AA225`–`AA0AF225` | Race (single race): white, Black, American Indian/Alaska Native, Asian and Pacific Islander, other, two or more |
| `AR5AA225` | Households |
| `BL1AA225`, `BL1AB225`, `BL1AF225` | Males 15+: never married, now married, divorced |
| `B85AA225`–`B85AG225` | Persons 25+ by educational attainment (7 levels) |
| `B84AA225`, `B84AE225` | Persons 16+ in the labor force; civilian unemployed |
| `B79AA225` | Median household income (2022 dollars; top-coded at 250,001) |
| `CL6AA225` | Persons below the poverty level |
| `A35AA225` (Hispanic-origin file) | Persons of Hispanic or Latino origin |

## Recipe

1. Sign in at https://data2.nhgis.org/main → *Select Data* → *Time Series Tables*.
2. Geographic level: Census Tract (by State–County); geographic integration: Nominal.
3. Extract 1 (demographics): tables AV0, AV1, B58, AA0, AR5, BL1, B85, B84, B79, CL6; years
   2008–2012, 2013–2017, 2018–2022; layout "Time varies by file". Keep the 2018–2022 file.
4. Extract 2 (Hispanic origin): table A35 (other tables in the file are ignored); years 2008–2012,
   2013–2017, 2018–2022; layout "Time varies by column".
5. NHGIS names files after the extract number (ours were `nhgis0006_ts_nominal_20225_tract.csv`
   and `nhgis0005_ts_nominal_tract.csv`). Rename each CSV to the name above, and its codebook
   to the same name ending in `_codebook.txt`, and save them here.

These files are not in git (`acm_rewrite/data/` is gitignored; the same extracts sit under
their original names in `Census_and_GSS/Second_census/` and
`Chicago/raw_data/demographics/nhgis0006_csv/`, tracked with Git LFS). NHGIS terms forbid
redistributing the data without permission, so don't publish these files.

Citation: Steven Manson, Jonathan Schroeder, David Van Riper, Katherine Knowles, Tracy
Kugler, Finn Roberts, and Steven Ruggles. IPUMS National Historical Geographic Information
System: Version 19.0 [dataset]. Minneapolis, MN: IPUMS. 2024. http://doi.org/10.18128/D050.V19.0
