# Raw data: geography

Used by `preprocessing/02_geography.ipynb`, which downloads any missing file from the URLs
below.

| File | Dataset | Creator | URL | Description |
|---|---|---|---|---|
| `tiger_2020_illinois_tracts/` (shapefile; its parts are `tl_2020_17_tract.*` in the source zip, renamed on download) | TIGER/Line Shapefiles 2020, census tracts, Illinois | U.S. Census Bureau | https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_17_tract.zip | Polygons of all 3,265 Illinois 2020 census tracts (NAD83, EPSG:4269). Lakefront tracts include their Lake Michigan water. |
| `chicago_city_limits.geojson` | Boundaries – City | City of Chicago | https://data.cityofchicago.org/d/qqq8-j68g (export: https://data.cityofchicago.org/api/geospatial/qqq8-j68g?method=export&format=GeoJSON) | Chicago city limits (follows the lakeshore; no lake water). |
| `chicago_community_areas.geojson` | Boundaries – Community Areas | City of Chicago | https://data.cityofchicago.org/d/igwz-8jzy (export: https://data.cityofchicago.org/api/geospatial/igwz-8jzy?method=export&format=GeoJSON) | The 77 Chicago community areas. |

## Variables used

| File | Column | Meaning |
|---|---|---|
| TIGER tracts | `GEOID` | 11-digit tract GEOID (state + county + tract) |
| | `COUNTYFP` | County FIPS; Cook County = `031` |
| | `NAMELSAD` | Tract name, e.g. "Census Tract 101" |
| | `ALAND`, `AWATER` | Land and water area, m² |
| City boundary | geometry | City limits polygon(s) |
| Community areas | `area_numbe`, `community` | Community area number (1–77) and name |

The copies here were exported before 2026-12-30; a fresh export of both boundary files had
identical geometry on 2026-12-30 (the community-area export has fewer attribute columns,
which are not used).
