# Raw data: structures

Used by `preprocessing/05_structures.ipynb`, which downloads any missing file. Each `.json`
file is the raw Socrata API response (a list of records, all pages concatenated); its
`_download_info.json` records the download time (UTC), the dataset page, the API URL, the
SoQL query and the row count. Portal datasets change over time: the saved files are the
ones the results use. Delete a file to download it again.

All datasets are on the City of Chicago Data Portal; API `https://data.cityofchicago.org/resource/<id>.json`.

| File | Dataset | Creator | URL | Description |
|---|---|---|---|---|
| `cta_L_stop_locations.json` | CTA – System Information – List of 'L' Stops | Chicago Transit Authority | https://data.cityofchicago.org/d/8pix-ypme | Current list, one row per platform direction (302 rows, 144 stations). |
| `cta_L_station_daily_entries_2023_2025.json` | CTA – Ridership – 'L' Station Entries – Daily Totals | Chicago Transit Authority | https://data.cityofchicago.org/d/5neh-572f | Daily entries per station, `date` 2023-01-01 to 2025-12-31. |
| `cpl_library_branch_locations.json` | Libraries – Locations, Contact Information, and Usual Hours of Operation | Chicago Public Library | https://data.cityofchicago.org/d/x8fc-8rcq | 82 branches with address and location. |
| `cpl_library_monthly_visitors_2023.json` | Libraries – 2023 Visitors by Location | Chicago Public Library | https://data.cityofchicago.org/d/74j2-zzz4 | Monthly door counts per branch. |
| `cpl_library_monthly_visitors_2025.json` | Libraries – 2025 Visitors by Location | Chicago Public Library | https://data.cityofchicago.org/d/5bkj-pkcq | Monthly door counts per branch. |
| `cpl_library_monthly_checkouts_2023.json` | Libraries – 2023 Circulation by Location | Chicago Public Library | https://data.cityofchicago.org/d/6v4c-vqh3 | Monthly checkouts per branch (evidence for manual review only). |
| `cpl_library_monthly_checkouts_2025.json` | Libraries – 2025 Circulation by Location | Chicago Public Library | https://data.cityofchicago.org/d/pa96-hr6s | Monthly checkouts per branch (evidence for manual review only). |
| `cps_school_locations_SY2223.json` | Chicago Public Schools – School Locations SY2223 | Chicago Public Schools | https://data.cityofchicago.org/d/gqgn-ekwj | Every CPS school (district, charter, contract, options) in school year 2022–23. |
| `cps_school_locations_SY2324.json` | … SY2324 | Chicago Public Schools | https://data.cityofchicago.org/d/mv87-m4mi | 2023–24. |
| `cps_school_locations_SY2425.json` | … SY2425 | Chicago Public Schools | https://data.cityofchicago.org/d/hexd-c4gn | 2024–25. |
| `cps_school_locations_SY2526.json` | … SY2526 | Chicago Public Schools | https://data.cityofchicago.org/d/pb6d-zzuh | 2025–26. |
| `tavern_license_terms_2023_2025.json` | Business Licenses | City of Chicago, Dept. of Business Affairs and Consumer Protection | https://data.cityofchicago.org/d/r5kz-chrr | License terms with `license_description = 'Tavern'`, `expiration_date >= 2023-01-01` and `license_start_date <= 2025-12-31`. |
| `manual_review_decisions.csv` | — | Hand-entered | — | Manual include/exclude decisions that override the presence rule (see below). |

## Variables used

| File | Column | Meaning |
|---|---|---|
| 'L' stops | `map_id` | Station ID (several platform rows per station) |
| | `station_name` | Station name |
| | `red`, `blue`, `g`, `brn`, `p`, `y`, `pnk`, `o` | Lines serving the platform |
| | `location` | Platform position (latitude, longitude) |
| Station entries | `station_id` | Station ID, equal to `map_id` |
| | `date`, `rides` | Service date; entries that day |
| Library locations | `branch_`, `address`, `location` | Branch name, address, position |
| Visitors / circulation | `branch` | Branch name (matched to `branch_` after normalizing case and punctuation) |
| | `january` … `december` | Monthly door count / checkouts |
| School lists | `school_id`, `short_name`, `address`, `grade_cat` | CPS school ID, name, address, ES/HS |
| | `lat`, `long` | Position |
| Tavern licenses | `license_number` | License (constant across renewals of the same business) |
| | `doing_business_as_name`, `address` | Business name and address |
| | `license_start_date`, `expiration_date` | Term of this license row |
| | `license_status`, `license_status_change_date` | AAI issued, AAC cancelled, REV revoked, REA revocation appealed; date of the change |
| | `latitude`, `longitude` | Geocoded position (missing for 2 addresses) |

## `manual_review_decisions.csv`

One row per decision that overrides the rule, for structures listed in
`data/processed/structures/manual_review_list.csv`:

| Column | Meaning |
|---|---|
| `structure_type` | `station`, `library`, `school` or `bar` |
| `structure_id` | As in `structure_locations_and_decisions.csv` (station `map_id`, library branch name, CPS `school_id`, `bar_####`) |
| `decision` | `include` or `exclude` |
| `note` | Reason and source (e.g. a news item or CPL notice) |

Holds the 2026-12-30 review: Water Works included (reopened), Galewood-Mont Clare excluded
(closed), and three schools flagged as moved included because only their address changed
(Belmont-Cragin, Carver G, Mason). Spaces around values are ignored. Rerun
`05_structures.ipynb` after editing it.
