# acm_rewrite: foot-traffic structures and violent crime in Chicago

Pipeline for the resubmission. Everything runs in Jupyter notebooks; each notebook opens
with a table of its data sources (dataset, creator, URL, description) and of the variables
it produces. Each data folder has a `README.md` with the same record.

## Layout

```
acm_rewrite/
  preprocessing/   Phase A notebooks, run in order 01 → 05
  analysis/        Phase B notebooks: tract table, one MALTS analysis per structure type,
                   comparison; tables/ and figures/ beside each (see analysis/README.md)
  data/                    gitignored except the READMEs and manual_review_decisions.csv
    raw/<category>/        downloads, never edited (README in each folder)
    processed/<category>/  notebook outputs (README in each folder)
  requirements.txt
```

## Reproduce Phase A

1. Create the environment: Python 3.9 with the packages in `requirements.txt` (the
   geospatial stack installs most reliably from conda-forge).
2. Put the two NHGIS census files in `data/raw/census/`. NHGIS needs a free login, so this
   is the one manual download; the recipe is in `data/raw/census/README.md`.
3. Run the notebooks in order from `preprocessing/` (each downloads its own raw data into
   `data/raw/<category>/` when the files are missing):

   ```
   cd acm_rewrite/preprocessing
   for nb in 01_census 02_geography 03_covariates 04_crime 05_structures; do
     python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
   done
   ```

| Notebook | Builds | Needs | Run time |
|---|---|---|---|
| `01_census` | 19 ACS 2018–22 demographic covariates, Cook County tracts | NHGIS files | 5 s |
| `02_geography` | The 792 city tracts, land area, `pop_density`, community areas, the 789-tract study sample | 01 | 10 s |
| `03_covariates` | Street layout (OSM as of 2022-12-31), land use (CMAP 2020), daytime population (LODES 2022), OSM vs FHWA check | 01, 02 | about 6 min with downloads, 4 min without |
| `04_crime` | Violent-crime counts and rates (2018–22, 2023–25), incident points | 02 | about 1.5 min |
| `05_structures` | Stations, libraries, schools, bars: presence checks, manual-review list, counts and treatment flags | 02 | about 20 s |

A clean run from an empty `data/` folder (NHGIS files only) reproduced every processed
table exactly on 2026-12-30. Raw files are downloaded once and then reused. The Chicago portal, Overpass and the
ArcGIS services are live sources, so a fresh download can differ slightly from the saved
files; the download date and query are saved next to each portal download.

## Reproduce Phase B

After Phase A, run the analysis notebooks; the run order and method are in
`analysis/README.md`. About 35 minutes with the four structure notebooks in parallel on 8 cores.

Conventions: tract key `GEOID` = 11-digit 2020 tract GEOID as a string; projected CRS
EPSG:26916 (NAD83 / UTM 16N, meters) for every area and distance; covariates stay unscaled
until the analysis table is assembled.
