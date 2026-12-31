# Processed data: structures

Produced by `preprocessing/05_structures.ipynb` from the City of Chicago Data Portal files
in `data/raw/structures/` (sources and URLs listed there), plus the hand-entered
`data/raw/structures/manual_review_decisions.csv`.

**Presence rule:** a structure counts if it was present at some point in 2023 and at some
point in 2025. A school also fails if its listed position moved more than 100 m across the
four school-year lists (a relocation leaves the treated location ambiguous).

| Type | Present in year Y if ... |
|---|---|
| 'L' station (`map_id`) | rides > 0 on some day of Y (CTA daily station entries) |
| Library branch | visitors > 0 in some month of Y (CPL visitors by location) |
| Public school (`school_id`) | 2023: on the SY2223 or SY2324 list; 2025: on the SY2425 or SY2526 list |
| Bar location | a Tavern license there has a term overlapping Y (cut short when cancelled or revoked); one location per normalized address (renewals and owner changes there share it; neighboring addresses stay separate, as they are usually different bars) |

## `structure_locations_and_decisions.gpkg` / `structure_locations_and_decisions.csv`

One row per structure (1,717: 144 stations, 82 libraries, 651 schools, 840 bar locations).
Geometry: points in EPSG:26916; the CSV has the coordinates as `x`, `y`.

| Variable | Definition |
|---|---|
| `structure_type` | `station`, `library`, `school`, `bar` |
| `structure_id` | Station `map_id`; library branch name; CPS `school_id`; bar location `bar_####` (assigned by the notebook; stable only for the saved raw files) |
| `name`, `address` | Station / branch / school short name / latest doing-business-as name; address (none for stations) |
| `present_2023`, `present_2025` | Presence in each year |
| `moved` | Schools only: listed position moved more than 100 m across the four lists (`False` for other types) |
| `passes_rule` | Present in both years and not `moved` |
| `decision` | `include` or `exclude`: the rule, unless overridden by hand |
| `decision_source` | `rule` or `manual` |
| `GEOID` | City tract containing the structure; empty outside the 792 city tracts (e.g. suburban 'L' stations) |
| `details` | Evidence: lines and yearly rides; visitors and circulation; school lists and addresses; license counts and addresses |

Positions: a station is the mean of its platform positions; a school uses its most recent
list; a bar location is the median of its licenses' positions. Two tavern addresses have no
coordinates and are left out (`1649 W DIVISION ST`, `3169 N BROADWAY`).

## `structure_counts_and_treatment_by_tract.csv`

One row per city tract (792). Filter to `in_study_sample` (in `chicago_city_tracts_2020.csv`)
before analysis.

| Variable | Definition |
|---|---|
| `GEOID` | 11-digit 2020 tract GEOID |
| `n_station`, `n_library`, `n_school`, `n_bar` | Included structures of that type in the tract |
| `treated_station`, `treated_library`, `treated_school`, `treated_bar` | True if `n_<type> >= 1` |
| `n_excluded_station`, `n_excluded_library`, `n_excluded_school`, `n_excluded_bar` | Excluded structures of that type in the tract (failed the rule or excluded by hand) |
| `partial_station`, `partial_library`, `partial_school`, `partial_bar` | True if a structure of that type stood in the tract for only **part** of 2023–25 without being included: an excluded structure present in 2023 or in 2025 (opened, closed or reopened), or any listed site of an excluded moved school. Phase B drops control tracts with this flag from that type's analysis. Structures absent for the whole window (e.g. a branch closed before 2023) don't set it |

## `partial_exposure_sites.csv`

One row per structure and tract behind a `partial_<type>` flag: `structure_type`,
`structure_id`, `name`, `GEOID`, `site` (`current` position, or `earlier school site` for
the pre-move address of an excluded moved school).

## `manual_review_list.csv`

Stations, libraries and schools that fail the rule (moved schools included), with the
final decision. Columns: `structure_type`, `structure_id`,
`name`, `address`, `reason`, `decision`, `decision_source`, `in_city_tract`, `GEOID`,
`details`. Record any decision that differs from the rule in
`data/raw/structures/manual_review_decisions.csv` and rerun the notebook.
