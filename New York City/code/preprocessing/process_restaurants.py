import pandas as pd
import numpy as np
import geopandas as gpd

DATA_PATH = '../../'
census_2010 = gpd.read_file(f'{DATA_PATH}processed_data/census_boundaries/census_tract_boundaries_2010.json').to_crs("EPSG:4326")
data = pd.read_csv(f'{DATA_PATH}raw_data/features/NYC_restaurant_inspections.csv')


data = data[data['INSPECTION DATE'] != '01/01/1900'].reset_index(drop=True)

grouped_data = data.groupby('CAMIS').agg({
    'INSPECTION DATE': ['min','max'],
    'Latitude': [np.mean],
    'Longitude': [np.mean],
}).reset_index()
grouped_data.columns = ["_".join(col).strip() if isinstance(col, tuple) else col for col in grouped_data.columns]
# print(grouped_data.columns)
grouped_data.columns = ['CAMIS', 'first_inspection_date', 'last_inspection_date', 'latitude', 'longitude']

geo_data = gpd.GeoDataFrame(grouped_data, geometry=gpd.points_from_xy(grouped_data['longitude'], grouped_data['latitude']), crs="EPSG:4326")

geo_data = gpd.sjoin(geo_data, census_2010, how='left', predicate = 'within')
grouped_data['census_tract'] = geo_data.tract_id
grouped_data.dropna(subset = 'census_tract', inplace=True)

grouped_data.to_csv(f'{DATA_PATH}processed_data/features/nyc_restaurants.csv', index=False)

