"""
This file takes the data on many of the features 
we consider to be treatments and joins them into a 'panel' of census tracts by year

Some of these treatments are transformed using building data from pluto

This file produces '../../processed_data/features/combined_features.csv'
"""

import pandas as pd
import numpy as np
from functools import reduce

DATA_PATH = '../../processed_data/features'
treatment_names = ['libraries', 'bus_stops', 'affordable_housing', 'subway_stations', 'vacant_buildings', 'public_schools']
# paths = ['nyc_libraries.csv', 'NYC_bus_stops.csv', 'NYC_affordable_housing.csv', 'NYC_subway_stations.csv','nyc_abandoned_buildings.csv','NYC_public_schools.csv','NYC_public_universities.csv','nyc_retail_food_stores.csv', 'NYC_restaurant_inspections.csv']
paths = ['nyc_libraries.csv', 'NYC_bus_stops.csv', 'NYC_affordable_housing.csv', 'NYC_subway_stations.csv','nyc_abandoned_buildings.csv','NYC_public_schools.csv']
years = [2012, 2017, 2022]
datasets = []
for treatment, path in zip(treatment_names, paths):
    #Make ct label by year table with treatment dosage for each treatment, then merge on CT and year across all treatments
    new_data = pd.read_csv(f'{DATA_PATH}/{path}')
    new_data['date'] = pd.to_datetime(new_data['date'])
    yearly_data = []
    for year in years:
        data_filtered = new_data[new_data['date'].dt.year <= year]
        
        # if year == 2022:
        #     data_grouped = data_filtered.groupby('tract_id_20').size().reset_index(name=treatment)
        # else:
        data_grouped = data_filtered.groupby('tract_id_10').size().reset_index(name=treatment)
        
        data_grouped['year'] = year
        
        yearly_data.append(data_grouped)
    new_set = pd.concat(yearly_data, ignore_index=True)
    new_set['census_tract'] = new_set['tract_id_10']
    # new_set['census_tract'] = new_set['tract_id_10'].combine_first(new_set['tract_id_20'])

    # new_set.drop(['tract_id_10', 'tract_id_20'], axis=1, inplace=True)
    new_set.drop(['tract_id_10'], axis=1, inplace=True)
    datasets.append(new_set)

full_panel = reduce(lambda x, y: pd.merge(x, y, how = 'outer', on =['census_tract', 'year']).fillna(0), datasets)
full_panel.to_csv(f'{DATA_PATH}/combined_features.csv', index=False)