# Raw data: crime

Used by `preprocessing/04_crime.ipynb`, which downloads these files if they are missing.
The portal is updated daily and old records can be reclassified, so a fresh download will
differ slightly from the saved one. The saved files are the ones the results use; the
download date and exact query are in `cpd_violent_crime_incidents_2018_2025_download_info.json`.

| File | Dataset | Creator | URL | Description |
|---|---|---|---|---|
| `cpd_violent_crime_incidents_2018_2025.csv` | Crimes – 2001 to Present | Chicago Police Department | https://data.cityofchicago.org/d/ijzp-q8t2 (API: https://data.cityofchicago.org/resource/ijzp-q8t2.json) | Every reported incident with `date` from 2018-01-01 through 2025-12-31 and `fbi_code` in (01A, 02, 03, 04A, 04B), domestic and non-domestic (the notebook drops domestic ones). |
| `cpd_violent_crime_incidents_2018_2025_download_info.json` | — | — | — | Download time (UTC), API URL, SoQL `$where`, selected columns, row count. |
| `cpd_incident_counts_by_fbi_code_2018_2025.csv` | Crimes – 2001 to Present (aggregated) | Chicago Police Department | same API, `$group` by `fbi_code, primary_type, domestic, year` | Incident counts for **all** FBI codes, 2018–2025, to document the codes left out of the definition. |

## Variables (in `cpd_violent_crime_incidents_2018_2025.csv`)

| Column | Meaning |
|---|---|
| `id` | Unique record ID |
| `case_number` | CPD records division number |
| `date` | Date and time of the incident (sometimes an estimate) |
| `iucr` | Illinois Uniform Crime Reporting code |
| `primary_type`, `description` | IUCR primary category and subcategory |
| `location_description` | Type of place (street, apartment, ...) |
| `arrest`, `domestic` | Whether an arrest was made; whether the incident was domestic under the Illinois Domestic Violence Act |
| `beat`, `district`, `community_area` | Police beat, police district, community area number |
| `fbi_code` | FBI National Incident-Based Reporting System offense code |
| `year`, `updated_on` | Year of the incident; last update of the record |
| `latitude`, `longitude` | Location shifted within its block for privacy (WGS84); missing for some records |
