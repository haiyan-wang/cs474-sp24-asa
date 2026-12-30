# Processed data: covariates

Produced by `preprocessing/03_covariates.ipynb` from the files in `data/raw/covariates/`
(OpenStreetMap via Overpass as of 2022-12-31; CMAP Land Use Inventory 2020; LODES 8, 2022;
IDOT functional class for the OSM check), the city tracts from `02_geography` and
`total_pop` from `01_census`. Sources and URLs are in `data/raw/covariates/README.md`.

## `built_environment_covariates_by_tract.csv`

One row per city tract (792). Densities are per km² of TIGER land area (`ALAND`).

| Variable | Definition |
|---|---|
| `GEOID` | 11-digit 2020 tract GEOID |
| `intersection_density` | Intersections within 15 m of the tract per km² of tract land: nodes where 3+ counted streets meet, after OSMnx `consolidate_intersections` with a 10 m tolerance (nodes whose 10 m buffers overlap are merged, so divided roads meet a cross street once) |
| `street_length_density` | Kilometers of counted street within 15 m of the tract per km² of tract land (undirected; each carriageway of a divided road counts) |
| `major_road_share` | Share of the counted street length within 15 m of the tract on trunk, primary or secondary roads (their `_link` ramps included) |
| `alley_density` | Kilometers of `highway=service` + `service=alley` ways within 15 m of the tract per km² of tract land |

**15 m boundary band (2026-12-30):** Chicago tracts are bounded by arterials (57% of
major-road length lies within 15 m of a tract boundary), so the four street measures count
every street within 15 m of a tract: a boundary road counts for the tracts on both sides.
Cutting at the exact boundary had assigned each boundary road to one side arbitrarily and
left tract 17031030702 (0.022 km²) with no street.
| `share_residential` | Share of the tract's CMAP land in codes 11xx (1111, 1112, 1130, 1140, 1151) |
| `share_commercial` | Share in codes 12xx (1211, 1212, 1214, 1215, 1216, 1220, 1240, 1250; includes urban mixed use) |
| `share_industrial` | Share in codes 14xx (1410, 1420, 1431, 1432, 1433, 1450) |
| `share_open_space` | Share in codes 3xxx (3100 recreation, 3200 golf, 3300 conservation, 3400 private open space, 3500 trail) |
| `wac_jobs` | LODES 2022 jobs located in the tract (`C000`) |
| `rac_jobs` | LODES 2022 jobs held by residents of the tract (`C000`) |
| `daytime_pop` | `total_pop` (ACS 2018–22) − `rac_jobs` + `wac_jobs`. Negative (−9) for one zero-resident tract outside the study sample |

Counted streets: `highway` = trunk, primary, secondary, tertiary, unclassified, residential,
living_street and their `_link` ramps. Motorways, service roads, footways, paths and
cycleways are excluded. CMAP land = all CMAP polygons in the tract except water (code
5000); it matches `ALAND` to within 0.1% in the median tract and keeps lakefront parks
from pushing shares above 1. Institutional land (13xx) is not a covariate because
schools and libraries sit on it.

## Supporting files

| File | Contents |
|---|---|
| `osm_counted_street_segments_by_tract_2022.gpkg` | Counted street segments (undirected) cut at the exact tract boundaries (no band): `GEOID`, `highway`, `osmid`, `length_m`; lines in EPSG:26916. Phase B draws ring-analysis control points on these |
| `osm_street_intersections_2022.gpkg` | Consolidated intersections (3+ streets): `street_count`, `GEOID`; points in EPSG:26916 |
| `osm_vs_fhwa_road_class_check.csv` | 1,000 random points along counted streets: OSM class (`osm_highway`, `osm_major`), nearest IDOT functional class within 15 m (`FC`, `distance_m`), groups (`osm_group`, `fhwa_group`), position `x`, `y` |

OSM vs FHWA check (1,000 points): 62% of OSM-major points lie on FHWA arterials (classes
1–4) and 35% on collectors (mostly OSM `secondary` roads that FHWA calls major collectors);
86% of FHWA-arterial points are tagged major in OSM.
