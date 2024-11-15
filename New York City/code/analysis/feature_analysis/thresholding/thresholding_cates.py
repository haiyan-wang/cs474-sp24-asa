import pandas as pd 
import geopandas as gpd
import numpy as np 
import math
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns 
import shapely
from shapely.geometry import Point, Polygon

import pymalts

from sklearn.neighbors import NearestNeighbors

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from utils import utils



global DATA_PATH, CLUSTER_PATH
DATA_PATH = '../../../../processed_data/'
CLUSTER_PATH = '../../region_clustering/untuned_embeddings/'

global EARTH_RADIUS
EARTH_RADIUS = 6.371e6



class malts_thresholder: 

    def __init__(
        self, 
        structure:str, 
        year:int, 
        threshold_start:int, 
        threshold_step:float, 
        n_thresholds:int, 
        control_sample_radius:float, 
        n_control_samples:int
        ) -> None:

        self._structure_filenames = {
            'abandoned_buildings': 'nyc_abandoned_buildings.csv',
            'affordable_housing': 'nyc_affordable_housing.csv',
            'bus_stops': 'nyc_bus_stops.csv',
            'libraries': 'nyc_libraries.csv',
            'liquor_stores': 'nyc_active_liquor_licenses.csv',
            'public_schools': 'nyc_public_schools.csv',
            'subway_stations': 'nyc_subway_stations.csv'
        }

        # Feature parameters
        self._structure = structure
        self._year = year 

        # Dataframe for fitting MALTS
        self.malts_df = None 
        self._demographic_features = None 
        self._malts_target = 'crime_rate'
        self._malts_treatment = 'treatment'
        self._initialize_malts_data()

        # Dataframe for individual crimes 
        self.crime_df = None 
        self._crime_coords = ['lat', 'lon']
        self._initialize_crime_data()
        self._crime_nn = NearestNeighbors(metric = 'haversine').fit(X = self.crime_df[self._crime_coords])

        # Dataframe for feature locations 
        self.structure_df = None # Initialized in _initialize_malts_data()
        self._structure_coords = ['lat', 'lon'] 

        # Dataframe for census tract geographies
        self.tract_df = None 
        self._tract_centroids = 'centroid' 
        self._initialize_tract_data()

        self.malts_obj = None # MALTS object containing match groups 

        # Radius parameters
        self._radius_start = threshold_start
        self._radius_step = threshold_step
        self._n_thresholds = n_thresholds
        self._thresholds = None # set later in calculate()
        self._control_sample_radius = control_sample_radius
        self._n_control_samples = n_control_samples

        self.cate_ests = None # Dataframe for CATE estimates

    def _initialize_malts_data(self) -> None:
        '''
        Construct dataframe for MALTS with demographic data, crime rate, and structure count by tract. Also initializes structure dataframe with structure date and coordinates
        '''

        f = pd.read_csv(DATA_PATH + f'features/{self._structure_filenames[self._structure]}', usecols = ['date', 'tract_id', 'lat', 'lon'])
        f['date'] = pd.to_datetime(f['date'])
        if self._year == 2012: 
            f = f[f['date'] < pd.Timestamp(2013, 1, 1)]
            self.structure_df = f
            ftc = f.drop(['lat', 'lon'], axis = 1).groupby(by = 'tract_id').count() # Structure counts by tract
            df = pd.read_csv(DATA_PATH + 'demographics/demographics_2012p_scaled.csv') # Demographic data (mms proportions)
            cr = pd.read_csv(DATA_PATH + 'crime/crime12_tractlevel.csv', usecols = ['tract_id', 'crime_rate']) # Tract-level crime rate
        elif self._year == 2017: 
            f = f[f['date'] < pd.Timestamp(2018, 1, 1)]
            self.structure_df = f
            ftc = f.drop(['lat', 'lon'], axis = 1).groupby(by = 'tract_id').count()
            df = pd.read_csv(DATA_PATH + 'demographics/demographics_2017p_scaled.csv')
            cr = pd.read_csv(DATA_PATH + 'crime/crime17_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
        elif self._year == 2022: 
            f = f[f['date'] < pd.Timestamp(2023, 1, 1)]
            self.structure_df = f
            ftc = f.drop(['lat', 'lon'], axis = 1).groupby(by = 'tract_id').count()
            df = pd.read_csv(DATA_PATH + 'demographics/demographics_2022p_scaled.csv')
            cr = pd.read_csv(DATA_PATH + 'crime/crime22_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
        else: 
            print('Year must be 2012, 2017, or 2022')
            return

        df = df.merge(cr, on = 'tract_id')
        df = df.merge(ftc, on = 'tract_id', how = 'left')
        df.fillna(value = 0, inplace = True)
        df.rename({'date': 'structure_count'}, axis = 1, inplace = True)
        df.reset_index(drop = True, inplace = True)

        self.malts_df = df 
        self.default_threshold = self.malts_df['structure_count'].median()
        self._demographic_features = df.columns.drop(('tract_id', 'structure_count', self._malts_target, self._malts_treatment), errors = 'ignore')

    def _initialize_crime_data(self) -> None: 
        '''
        Construct crime dataframe with date, coordinates, and corresponding tract
        '''

        c = pd.read_csv(DATA_PATH + 'crime/nypd_complaints.csv', usecols = ['date', 'lat', 'lon', 'tract_id_10', 'tract_id_20'])
        c['date'] = pd.to_datetime(c['date'], format = '%m/%d/%Y')
        c['lat'] = utils.deg_to_rad(c['lat'])
        c['lon'] = utils.deg_to_rad(c['lon'])

        # Masks for 5Y survey periods (crime is masked to exact period, feature is masked by all features existing during or before period)
        crime_mask12 = (c['date'] >= pd.Timestamp(2008, 1, 1)) & (c['date'] < pd.Timestamp(2013, 1, 1))
        crime_mask17 = (c['date'] >= pd.Timestamp(2013, 1, 1)) & (c['date'] < pd.Timestamp(2018, 1, 1))
        crime_mask22 = (c['date'] >= pd.Timestamp(2018, 1, 1)) & (c['date'] < pd.Timestamp(2023, 1, 1))

        if self._year == 2012: 
            self.crime_df = c[crime_mask12]
        elif self._year == 2017: 
            self.crime_df = c[crime_mask17]
        elif self._year == 2022: 
            self.crime_df = c[crime_mask22]
        else: 
            print('Year must be 2012, 2017, or 2022')
            return

    def _initialize_tract_data(self) -> None: 
        '''
        Construct crime dataframe with date, coordinates, and corresponding tract
        '''

        tracts_10 = gpd.read_file(self._data_path + 'census_boundaries/census_tract_boundaries_2010.json') 
        tracts_10 = tracts_10[['tract_id', 'geometry']]
        tracts_10.rename({'tract_id': 'tract_id_10'}, axis = 1, inplace = True)
        tracts_10['centroid'] = tracts_10['geometry'].to_crs('+proj=cea').centroid.to_crs(tracts_10.crs)
        tracts_20 = gpd.read_file(self._data_path + 'census_boundaries/census_tract_boundaries_2020.json') 
        tracts_20['tract_id'] = '1400000US' + tracts_20['GEOID'].astype(str)
        tracts_20 = tracts_20[['tract_id', 'geometry']]
        tracts_20.rename({'tract_id': 'tract_id_20'}, axis = 1, inplace = True)
        tracts_20['centroid'] = tracts_20['geometry'].to_crs('+proj=cea').centroid.to_crs(tracts_20.crs)

        if self._year == 2012 or self._year == 2017: 
            self.tract_df = tracts_10
        elif self._year == 2022: 
            self.tract_df = tracts_20
        else: 
            print('Year must be 2012, 2017, or 2022')
            return

    def set_treatment(self, threshold:int = None) -> None: 
        '''
        Label tracts as treated/untreated by structure count threshold 
        '''

        if not threshold:
            threshold = max(1, self.default_threshold)

        self.malts_df[self._malts_treatment] = (self.malts_df['structure_count'] >= threshold).astype(int)

    def fit_malts(self) -> None:
        '''
        Fit MALTS model 
        '''

        self.malts_obj = pymalts.malts_mf(outcome = self._malts_target, treatment = self._malts_treatment, data = self.malts_df[self._demographic_features])

    def _set_radii(self) -> None:
        '''
        Convert meters to degrees of latitude/longitude and return set of evenly spaced radii
        '''

        self._thresholds = np.linspace(
            start = self._radius_start, 
            stop = self._radius_start + self._radius_step*(self._n_thresholds-1), 
            num = self._n_thresholds) / EARTH_RADIUS
        
    def _random_sample(self, center:tuple, radius:float) -> pd.DataFrame:
        '''
        Randomly sample n_samples points within radius of center
            - Center is (lat, lon) coordinate pair
            - Radius should be in meters
        '''

        if type(center) == shapely.geometry.point.Point: # Allows Point input type for ease of use later
            center = (center.y, center.x) # Note that coords get switched - we use (lat, lon) format but lon is technically the x coord and lat the y coord

        center = (utils.deg_to_rad(center[0]), utils.deg_to_rad(center[1])) # Convert to radians

        r = np.random.random(size = self._n_control_samples)*radius / EARTH_RADIUS
        theta = np.random.random(size = self._n_control_samples)*2*math.pi
        origin_lat, origin_lon = center

        random_coords = pd.DataFrame()
        random_coords['lat'] = r*np.sin(theta) + origin_lat
        random_coords['lon'] = r*np.cos(theta) + origin_lon

        return random_coords
        
    def _intervaled_crime_density(self, coords:pd.DataFrame) -> pd.Series:
        '''
        Get crime density at fixed radii centered at coords 
            - coords should be a dataframe of shape (n points, 2) where each row is a (lat, lon) coordinate
        '''

        res = pd.DataFrame()

        for i, r in enumerate(self._thresholds):
            area = math.pi * (r*EARTH_RADIUS)**2 / 1e6
            _, idxs = self._crime_nn.radius_neighbors(X = coords[['lat', 'lon']], radius = r)

            crime_densities = []
            for nn_list in idxs:
                crime_densities.append(len(nn_list)/area)
            
            res[i] = crime_densities

        return res.mean()
    
    def _create_cate_df(self, mg:list): 
        '''
        Create dataframe with thresholding results for CATE estimation. Number of rows is the size of match groups. Columns are:
            - Demographic data 
            - Treatment indicator
            - Average crime density at each radius (around features for treated tracts or around control points for untreated tracts)
        '''

        # Get all instances of structure in treated tracts of mg, call _intervaled_crime_density() on their coordinates 
        # Sample random points from control tracts of mg, call _intervaled_crime_density() on their coordinates 
        # Return combined dataframe along with treatment label 

        pass
    
    def CATE(self, model:str = 'linear') -> None: 
        '''
        Calculate CATE for all treated tracts
        '''

        cate = {}

        for idx in []: # This is where MALTS match groups will go: TODO
        
            t = self.df.loc[[idx]] # Treated unit: TODO 
            
            # Match group: TODO 
            # mgT, mgC = mg[mg[self._treatment] == 1], mg[mg[self._treatment] == 0]
            # mgT_X, mgT_Y = mgT[self.features], mgT[self.target]
            # mgC_X, mgC_Y = mgC[self.features], mgC[self.target]

            if model == 'mean': 
                yt = np.mean(mgT_Y)
                yc = np.mean(mgC_Y)
                cate[idx] = {'CATE': yt - yc, 
                             'tract_id': t.iloc[0].at['tract_id'],
                             'diameter': f(idx, mg)}
            if model == 'linear': 
                yt = Ridge().fit(X = mgT_X, y = mgT_Y)
                yc = Ridge().fit(X = mgC_X, y = mgC_Y)
                cate[idx] = {'CATE': yt.predict(t[self.features])[0] - yc.predict(t[self.features])[0], 
                             'tract_id': t.iloc[0].at['tract_id'],
                             'diameter': f(idx, mg)}
            if model == 'rf': 
                yt = RandomForestRegressor().fit(X = mgT_X, y = mgT_Y)
                yc = RandomForestRegressor().fit(X = mgC_X, y = mgC_Y)
                cate[idx] = {'CATE': yt.predict(t[self.features])[0] - yc.predict(t[self.features])[0], 
                             'tract_id': t.iloc[0].at['tract_id'],
                             'diameter': f(idx, mg)}

        self.cate_ests = pd.DataFrame.from_dict(cate).transpose()
        self.default_max_diameter = self.cate_ests['diameter'].mean() + self.cate_ests['diameter'].std()

        return self.cate_ests
    
    def visualize_match_groups(self, ax:matplotlib.axes = None) -> matplotlib.axes:
        '''
        Plot match group vs CATE for visualization of pruning 
        '''

        ax = ax or plt.gca()
        fig = ax.scatter(x = self.cate_ests['diameter'], y = self.cate_ests['CATE'], s = 5)
        ax.set_xlabel('Match Group Diameter')
        ax.set_ylabel('CATE Estimate')
        ax.set_title(f'Match Groups, {self._structure} {self._year}')

        return fig

    def prune(self, max_diameter:float = None, verbose = False) -> None: 
        '''
        Remove match groups if their diameter exceeds given threshold 
        '''

        if not max_diameter: 
            max_diameter = self.default_max_diameter

        if verbose: 
            n_rows = (self.cate_ests['diameter'] > max_diameter).sum()
            print(f'Dropping {n_rows} groups at threshold {round(max_diameter, 3)}')

        self.cate_ests.drop(self.cate_ests[self.cate_ests['diameter'] > max_diameter].index, inplace = True)

    def plot_cates(self, ax:matplotlib.axes = None) -> matplotlib.axes:
        '''
        Plot distribution of CATE estimates and ATE value 
        '''

        ax = ax or plt.gca()
        fig = sns.kdeplot(data = self.cate_ests['CATE'], fill = True, ax = ax)
        ate = self.cate_ests['CATE'].mean()
        ax.axvline(self.cate_ests['CATE'].mean(), c = 'black')
        ax.set_title(f'ATE = {round(ate, 3)}, {self._structure} {self._year}')

        return fig