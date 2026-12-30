# Processed data: geography

Produced by `preprocessing/02_geography.ipynb` from TIGER/Line 2020 tracts (U.S. Census
Bureau, https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_17_tract.zip), Chicago's
city and community-area boundaries (City of Chicago, https://data.cityofchicago.org/d/qqq8-j68g
and https://data.cityofchicago.org/d/igwz-8jzy), and `total_pop` from `01_census`.

All geometry is in **EPSG:26916** (NAD83 / UTM zone 16N, meters), the project CRS.

| File | Contents |
|---|---|
| `chicago_city_tracts_2020.gpkg` | The 792 city tracts: Cook County tracts with more than half of their land area inside city limits. Full TIGER polygons (lakefront tracts keep their Lake Michigan water). |
| `chicago_city_tracts_2020.csv` | Same table without geometry. |
| `chicago_city_boundary.gpkg` | City limits dissolved to one polygon. |

## Variables (`chicago_city_tracts_2020`)

| Variable | Definition |
|---|---|
| `GEOID` | 11-digit 2020 tract GEOID, string |
| `tract_name` | TIGER `NAMELSAD`, e.g. "Census Tract 101" |
| `land_area_km2`, `water_area_km2` | TIGER `ALAND`, `AWATER` ÷ 10⁶ |
| `share_of_land_in_city` | Tract area inside city limits ÷ `ALAND`; above 0.96 for every tract kept, below 0.17 for every Cook County tract left out. Can slightly exceed 1 where TIGER and city shorelines differ |
| `interior_x`, `interior_y` | A point inside the tract's in-city part (EPSG:26916 meters) |
| `community_area_number`, `community_area_name` | Community area (1–77) containing that point |
| `total_pop` | ACS 2018–22 total population |
| `pop_density` | `total_pop` ÷ `land_area_km2`: residents per km² of land (the 20th demographic covariate) |
| `in_study_sample` | True for tracts with at least 500 residents (789 of 792; the 3 others have no residents) |

Why "more than half of the land" rather than "interior point inside the city": TIGER tract
polygons extend into Lake Michigan, so for 11 lakefront tracts the interior point falls in
the lake, outside the city polygon. Otherwise the two rules agree.
