import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import math

from sklearn.neighbors import NearestNeighbors

import geopandas as gpd
import shapely
from shapely.geometry import Point, Polygon

from utils import utils



class Correlation:

    def __init__(self, feature, feature_type):
        '''
        Params:
            - feature: feature name
            - year: 5Y survey end year (2012, 2017, 2022)
            - cluster: demographic cluster label (0-3)
            - feature_type: 'geographic' or 'tract-level'
        '''

        # File paths
        self._data_path = '../../../processed_data/'
        self._cluster_path = '../region_clustering/clusters/'

        # Feature filenames
        ### ADD NEW FEATURES AND THEIR ASSOCIATED DATA FILES HERE
        self._feature_filenames = {
            'abandoned_buildings': 'nyc_abandoned_buildings.csv',
            'affordable_housing': 'nyc_affordable_housing.csv',
            'bus_stops': 'nyc_bus_stops.csv',
            'libraries': 'nyc_libraries.csv',
            'liquor_stores': 'nyc_active_liquor_licenses.csv',
            'public_schools': 'nyc_public_schools.csv',
            'subway_stations': 'nyc_subway_stations.csv'
        }

        # Data
        self._initialize_data(feature)

        self._year_cluster_key = {
            2012: 'cluster_2012',
            2017: 'cluster_2017',
            2022: 'cluster_2022'
        }

        # Thresholding parameters
        self.feature = feature 
        self.year = None # set later in set_data_params()
        self.cluster = None

    def __repr__(self):
        msg = f'''Correlation:
    Feature = {self.feature}
    Year = {self.year}
    Cluster = {self.cluster}'''
        
        return msg

    def __str__(self):
        msg = f'''Correlation:
    Feature = {self.feature}
    Year = {self.year}
    Cluster = {self.cluster}'''
        
        return msg
    
    def set_data_params(self, year, cluster):
        '''
        Separate initialization of data parameters (to avoid long reinitialization of crime dataset each time)
        '''

        self.year = year
        self.cluster = cluster

        # return self

    def _initialize_data(self, feature):
        '''
        Read Data
        '''
        
        # Feature
        self._feature_df = pd.read_csv(self._data_path + f'features/{self._feature_filenames[feature]}')
        self._feature_df.dropna(inplace = True)
        if 'date' in self._feature_df.columns:
            self._feature_df['date'] = pd.to_datetime(self._feature_df['date'], format = '%Y-%m-%d')
            self._feature_mask12 = self._feature_df['date'] < pd.Timestamp(2013, 1, 1)
            self._feature_mask17 = self._feature_df['date'] < pd.Timestamp(2018, 1, 1)
            self._feature_mask22 = self._feature_df['date'] < pd.Timestamp(2023, 1, 1)
        


        # Crime
        self._crime_tractlevel_12 = pd.read_csv(self._data_path + 'crime/crime12_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
        self._crime_tractlevel_17 = pd.read_csv(self._data_path + 'crime/crime17_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
        self._crime_tractlevel_22 = pd.read_csv(self._data_path + 'crime/crime22_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])

        # Demographic clusters
        self._clusters12 = pd.read_csv(self._cluster_path + 'clusters_2012.csv', usecols = ['tract_id', 'dbscan'])
        self._clusters17 = pd.read_csv(self._cluster_path + 'clusters_2017.csv', usecols = ['tract_id', 'dbscan'])
        self._clusters22 = pd.read_csv(self._cluster_path + 'clusters_2022.csv', usecols = ['tract_id', 'dbscan'])

        # Census tracts
        self._tracts_20 = gpd.read_file(self._data_path + 'census_boundaries/census_tract_boundaries_2020.json') 
        self._tracts_20['tract_id'] = '1400000US' + self._tracts_20['GEOID'].astype(str)
        self._tracts_20.drop('GEOID', axis = 1, inplace = True)
        self._tracts_20 = self._tracts_20[['tract_id', 'Shape__Area', 'geometry']]
        self._tracts_20.rename({'Shape__Area': 'area'}, axis = 1, inplace = True)
        self._tracts_20['centroid'] = self._tracts_20['geometry'].to_crs('+proj=cea').centroid.to_crs(self._tracts_20.crs)

        # Label each feature with its cluster in a given year
        self._feature_df = self._feature_df.merge(self._clusters12, how = 'left', on = 'tract_id')
        self._feature_df.rename({'dbscan': 'cluster_2012'}, axis = 1, inplace = True)
        self._feature_df = self._feature_df.merge(self._clusters17, how = 'left', on = 'tract_id')
        self._feature_df.rename({'dbscan': 'cluster_2017'}, axis = 1, inplace = True)
        self._feature_df = self._feature_df.merge(self._clusters22, how = 'left', on = 'tract_id')
        self._feature_df.rename({'dbscan': 'cluster_2022'}, axis = 1, inplace = True)

        # Label each tract with its cluster in a given year
        # NOTE: There are NaNs in the resulting dataframe, presumably due to some tracts being dropped during clustering due to missing data 
        self._tracts_20 = self._tracts_20.merge(self._clusters12, how = 'left', on = 'tract_id')
        self._tracts_20.rename({'dbscan': 'cluster_2012'}, axis = 1, inplace = True)
        self._tracts_20 = self._tracts_20.merge(self._clusters17, how = 'left', on = 'tract_id')
        self._tracts_20.rename({'dbscan': 'cluster_2017'}, axis = 1, inplace = True)
        self._tracts_20 = self._tracts_20.merge(self._clusters22, how = 'left', on = 'tract_id')
        self._tracts_20.rename({'dbscan': 'cluster_2022'}, axis = 1, inplace = True)
        # self._tracts_20.dropna(inplace = True)