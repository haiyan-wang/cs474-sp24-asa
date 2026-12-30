# Raw data: covariates

Used by `preprocessing/03_covariates.ipynb`, which downloads any missing file. OSM and the
ArcGIS layers are queried live, so a fresh download can differ slightly from the saved
files (the OSM query is pinned to a date, the ArcGIS layers are not).

| File | Dataset | Creator | URL | Description |
|---|---|---|---|---|
| `osm_chicago_street_network_2022-12-31.graphml` | OpenStreetMap street network as of 2022-12-31T23:59:59Z | OpenStreetMap contributors (ODbL 1.0) | Overpass API https://overpass-api.de/api/interpreter, via OSMnx 1.9.4 `graph_from_polygon` with `[date:"2022-12-31T23:59:59Z"]` | Unsimplified directed graph of ways with `highway` = trunk, primary, secondary, tertiary, unclassified, residential, living_street and their `_link` ramps (`area` not yes), inside the city tracts buffered by 200 m (plus OSMnx's 500 m edge buffer for street counts). |
| `osm_chicago_alley_network_2022-12-31.graphml` | OpenStreetMap alleys as of 2022-12-31T23:59:59Z | OpenStreetMap contributors (ODbL 1.0) | same | Unsimplified graph of ways tagged `highway=service` + `service=alley`. |
| `idot_road_functional_class_chicago_bbox.gpkg` | Roadway Functional Class | Illinois Department of Transportation | https://gis1.dot.illinois.gov/arcgis/rest/services/AdministrativeData/FunctionalClass/MapServer/0 | Road segments with FHWA functional class 1–6 intersecting the city's bounding box (current edition, downloaded 2026-12-30). Used only to check OSM road classes. |
| `cmap_land_use_inventory_2020_chicago_bbox.gpkg` | Land Use Inventory for Northeastern Illinois, 2020 | Chicago Metropolitan Agency for Planning (CMAP) | https://datahub.cmap.illinois.gov/datasets/CMAPGIS::2020-land-use-inventory-for-northeastern-illinois (service: https://services5.arcgis.com/LcMXE3TFhi1BSaCY/arcgis/rest/services/LUI20_geodatabase_v1_CMAP/FeatureServer/0) | Land-use polygons intersecting the city's bounding box (249,524 polygons, EPSG:4326). |
| `lodes8_illinois_jobs_by_work_block_2022.csv.gz` | LODES 8 Workplace Area Characteristics, Illinois, 2022, all jobs | U.S. Census Bureau, LEHD | https://lehd.ces.census.gov/data/lodes/LODES8/il/wac/il_wac_S000_JT00_2022.csv.gz | Jobs by 2020 census block of the workplace. |
| `lodes8_illinois_jobs_by_home_block_2022.csv.gz` | LODES 8 Residence Area Characteristics, Illinois, 2022, all jobs | U.S. Census Bureau, LEHD | https://lehd.ces.census.gov/data/lodes/LODES8/il/rac/il_rac_S000_JT00_2022.csv.gz | Jobs by 2020 census block of the worker's home. |

## Variables used

| File | Column | Meaning |
|---|---|---|
| OSM graphs | `highway` (edge) | OSM road class; one value per edge in the unsimplified graph |
| | `osmid` (edge) | OSM way ID |
| | `street_count` (node) | Number of physical streets meeting at the node (computed by OSMnx) |
| | `x`, `y` (node) | Longitude, latitude |
| IDOT functional class | `FC` | FHWA functional class: 1 interstate, 2 freeway/expressway, 3 other principal arterial, 4 minor arterial, 5 major collector, 6 minor collector, 7 local |
| | `INVENTORY`, `KEY_RT_APP` | IDOT inventory key; route appendage (mainline, ramp, ...) |
| CMAP land use | `LANDUSE` | 4-digit 2020 land-use code (code list printed in the notebook). Groups used: 11xx residential, 12xx commercial, 14xx industrial, 3xxx open space; 5000 water defines non-land |
| | `LANDUSE2` | Secondary code (not used) |
| LODES WAC | `w_geocode` | 15-digit 2020 block of the workplace; first 11 digits = tract |
| LODES RAC | `h_geocode` | 15-digit 2020 block of the residence; first 11 digits = tract |
| LODES WAC/RAC | `C000` | Total number of jobs |
