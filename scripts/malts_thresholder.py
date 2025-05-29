import pandas as pd 
import geopandas as gpd
import numpy as np 
import math
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns 
import shapely

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from custom_utils import utils
import malts_src as pymalts


global DATA_PATH
DATA_PATH = '../../../../processed_data/'

global EARTH_RADIUS
EARTH_RADIUS = 6.371e6

global STRUCTURES, COVARIATES
STRUCTURES = set(['abandoned_buildings_count', 
              'bus_stops_count', 'subway_stations_count', 'rail_stations_count',
              'libraries_count', 'public_schools_count', 
              'restaurants_count', 'grocery_stores_count'])
COVARIATES = ['total_pop', 'male_pop', 'female_pop', 'pop_density', 'num_households', 
                'white_pop', 'black_pop', 'nat_pop', 'asian_pop', 'mixed_pop', 'other_pop', 
                'no_highschool', 'highschool', 'undergrad', 'postgrad', 
                'in_labor', 'unemployed', 'median_income', 'poverty', 
                'male_never_married', 'male_married', 'male_divorced', 'female_never_married', 'female_married', 'female_divorced', 
                'm_juv', 'm_ad', 'm_eld', 'f_juv', 'f_ad', 'f_eld'] # Matched covariates

class malts_thresholder: 

    def __init__(self, 
                 city:str,
                 structure:str, 
                 year:int, 
                 radius_start:int, 
                 radius_step:float, 
                 n_radii:int, 
                 control_sample_radius:float, 
                 n_control_samples:int) -> None:
        '''
        Settings: 
            city: 
                'chi', 'nyc'
            structure: 
                'abandoned_buildings', 'rail_stations' (chi only), 'subway_stations' (nyc only), 
                'bus_stops', 'public_schools', 'libraries', 'grocery_stores', 'restaurants'
            year: 
                2012, 2017, 2022
        '''

        # Data
        self.city = city
        if city == 'chi':
            self._structure_filenames = {
                'abandoned_buildings': 'chicago_vacant_buildings.csv',
                'affordable_housing': 'chicago_affordable_housing.csv',
                'bus_stops': 'chicago_bus_stops.csv',
                'libraries': 'chicago_libraries.csv',
                'liquor_stores': 'chicago_liquor_licenses.csv',
                'public_schools': 'chicago_public_schools.csv',
                'rail_stations': 'chicago_rail_stations.csv',
                'restaurants': 'chicago_restaurants.csv',
                'grocery_stores': 'chicago_grocery_stores.csv'
            }
        elif city == 'nyc':
            self._structure_filenames = {
                'abandoned_buildings': 'nyc_abandoned_buildings.csv',
                'affordable_housing': 'nyc_affordable_housing.csv',
                'bus_stops': 'nyc_bus_stops.csv',
                'libraries': 'nyc_libraries.csv',
                'liquor_stores': 'nyc_active_liquor_licenses.csv',
                'public_schools': 'nyc_public_schools.csv',
                'subway_stations': 'nyc_subway_stations.csv',
                'restaurants': 'nyc_restaurant_inspections.csv',
                'grocery_stores': 'nyc_retail_food_stores.csv'
            }
        else: 
            print('City required: Chicago (chi) or New York City (nyc)')

        # Structures 
        self._structure = structure
        self._year = year 

        # Data
        self.malts_df = None # Dataframe with everything needed for MALTS plus tract information (centroid)
        self.structure_df = None # Dataframe with structure coordinates
        self.crime_df = None # Dataframe for individual crimes 

        # Treatment
        self.default_treatment_threshold = None # Default treatment threshold
        self.treatment_threshold = None # Treatment threshold, either default or manually set
        self.quantile_cut_proportion = None # Ratio to cut left and right of median

        # MALTS parameters
        self._malts_columns = None # Demographic features, treatment indicator, and outcome columns
        self._demographic_features = None # Demographic feature columns only

        # Match groups
        self.malts_mg_matrix = None # Match group matrix from cross validation 
        self.m_opt = None # Distance metric weights from cross validation 

        # Pruning
        self.default_max_diameter = None # Default maximum match group diameter for pruning 
        self.max_diamater = None # Max diameter for pruning, either default or manually set 

        # Radius settings
        self._radius_start = radius_start # Min radius
        self._radius_step = radius_step # Gap between radii
        self._n_radii = n_radii # Number of radii
        self._radii = None # Array with all radii (converted to radians)

        # Control point sampling settings
        self._control_sample_radius = control_sample_radius # Radius of control sample area 
        self._n_control_samples = n_control_samples # Number of randomly sampled control points per tract

        # Results
        self.tract_level_results = None # Store thresholding results
        self.cate_ests = None # Dataframe for CATE estimates
        self.pruned_cate_ests = None # Dataframe for pruned CATE estimates
        self.treatment_results = None # Dataframe for estimated outcome under treatment
        self.pruned_treatment_results = None
        self.control_results = None # Dataframe for estimated outcome under control
        self.pruned_control_results = None

        self._initialize_data()
        self._crime_nn = NearestNeighbors(metric = 'haversine').fit(X = self.crime_df[['lat', 'lon']]) # NearestNeighbor object for counting crimes 
        self._set_radii()

    def _initialize_data(self) -> None:
        '''
        Construct dataframes
            - malts_df: demographic data, crime rate, structure count, tract centroid
            - structure_df: structure date, coordinates, tract ID
            - crime_df: crime dates and coordinates
            - tract_df: tract geometries, IDs, centroids
        '''

        if self.city == 'chi':
            self.crime_df = pd.read_csv(DATA_PATH + 'crime/chicago_violent_crime.csv', usecols = ['date', 'lat', 'lon'])
            self.crime_df['date'] = pd.to_datetime(self.crime_df['date'], format = '%Y')
        else:
            self.crime_df = pd.read_csv(DATA_PATH + 'crime/nypd_complaints.csv', usecols = ['date', 'lat', 'lon'])
            self.crime_df['date'] = pd.to_datetime(self.crime_df['date'], format = '%m/%d/%Y')

        self.crime_df['lat'] = utils.deg_to_rad(self.crime_df['lat'])
        self.crime_df['lon'] = utils.deg_to_rad(self.crime_df['lon'])

        # Masks for 5Y survey periods (crime is masked to exact period, feature is masked by all features existing during or before period)
        crime_mask12 = (self.crime_df['date'] >= pd.Timestamp(2008, 1, 1)) & (self.crime_df['date'] < pd.Timestamp(2013, 1, 1))
        crime_mask17 = (self.crime_df['date'] >= pd.Timestamp(2013, 1, 1)) & (self.crime_df['date'] < pd.Timestamp(2018, 1, 1))
        crime_mask22 = (self.crime_df['date'] >= pd.Timestamp(2018, 1, 1)) & (self.crime_df['date'] < pd.Timestamp(2023, 1, 1))

        self.structure_df = pd.read_csv(DATA_PATH + f'features/{self._structure_filenames[self._structure]}', 
                        usecols = ['date', 'tract_id_10', 'tract_id_20', 'lat', 'lon'])
        self.structure_df['date'] = pd.to_datetime(self.structure_df['date'])

        if self._year == 2012: 
            self.crime_df = self.crime_df[crime_mask12] # Crimes in respective time period

            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2013, 1, 1)] # Structures in respective time period
            self.structure_df = self.structure_df.drop('tract_id_20', axis = 1).rename({'tract_id_10': 'tract_id'}, axis = 1)

            self.malts_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2012p_scaled.csv') # Demographic data (mms proportions)

            crime_rate_df = pd.read_csv(DATA_PATH + 'crime/crime12_tractlevel.csv', usecols = ['tract_id', 'crime_rate']) # Tract-level crime rate data

            tract_df = gpd.read_file(DATA_PATH + 'census_boundaries/census_tract_boundaries_2010.json') # Tract geographic information
        
        elif self._year == 2017: 
            self.crime_df = self.crime_df[crime_mask17]

            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2018, 1, 1)]
            self.structure_df = self.structure_df.drop('tract_id_20', axis = 1).rename({'tract_id_10': 'tract_id'}, axis = 1)

            self.malts_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2017p_scaled.csv')

            crime_rate_df = pd.read_csv(DATA_PATH + 'crime/crime17_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])

            tract_df = gpd.read_file(DATA_PATH + 'census_boundaries/census_tract_boundaries_2010.json') 
        
        elif self._year == 2022: 
            self.crime_df = self.crime_df[crime_mask22] 
            
            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2023, 1, 1)] 
            self.structure_df = self.structure_df.drop('tract_id_10', axis = 1).rename({'tract_id_20': 'tract_id'}, axis = 1)

            self.malts_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2022p_scaled.csv') 

            crime_rate_df = pd.read_csv(DATA_PATH + 'crime/crime22_tractlevel.csv', usecols = ['tract_id', 'crime_rate']) 

            tract_df = gpd.read_file(DATA_PATH + 'census_boundaries/census_tract_boundaries_2020.json') 
            if self.city == 'nyc':
                tract_df['tract_id'] = '1400000US' + tract_df['GEOID'].astype(str)

        else: 
            print('Year must be 2012, 2017, or 2022')
            return
        
        self.structure_df['lat'] = utils.deg_to_rad(self.structure_df['lat']) # Convert geographic coordinates to radians
        self.structure_df['lon'] = utils.deg_to_rad(self.structure_df['lon'])
        self.structure_df.reset_index(drop = True, inplace = True)

        tract_df['centroid'] = tract_df['geometry'].to_crs('+proj=cea').centroid.to_crs(tract_df.crs) # Calculate centroids
        tract_df = tract_df[['tract_id', 'centroid']] 

        ftc = self.structure_df.drop(['lat', 'lon'], axis = 1).groupby(by = 'tract_id').count() # Structure counts by tract
        self.malts_df = self.malts_df.merge(ftc, on = 'tract_id', how = 'left')
        self.malts_df.fillna(value = 0, inplace = True) # Marking tracts without structure
        self.malts_df = self.malts_df.merge(crime_rate_df, on = 'tract_id', how = 'left')
        self.malts_df = self.malts_df.merge(tract_df, on = 'tract_id', how = 'left')
        self.malts_df.dropna(inplace = True) # Drop tracts without crime rate or centroid
        self.malts_df.rename({'date': 'structure_count'}, axis = 1, inplace = True)
        
        self.malts_df.reset_index(drop = True, inplace = True)

        self.default_treatment_threshold = self.malts_df['structure_count'].median() # Set default treatment threshold as median (50-50)
        self._demographic_features = self.malts_df.columns.drop(['tract_id', 'structure_count', 'crime_rate', 'centroid'], errors = 'ignore')

    def set_treatment(self, threshold:int = None, quantile_cut:float = None) -> None: 
        '''
        Label tracts as treated/untreated by structure count threshold
            - Option to cut middle quantiles included for dense features: abandoned_buildings, affordable_housing, liquor_stores, restaurants, grocery_stores
        '''

        if not threshold:
            threshold = max(1, self.default_treatment_threshold)

        self.treatment_threshold = threshold
        self.malts_df['treatment'] = (self.malts_df['structure_count'] >= self.treatment_threshold).astype(int)
        if quantile_cut is not None and self._structure in ['abandoned_buildings', 'affordable_housing', 'liquor_stores', 'restaurants', 'grocery_stores']:
            self.quantile_cut_proportion = quantile_cut
            lower_quantile = self.malts_df['structure_count'].quantile(0.5 - self.quantile_cut_proportion, interpolation = 'lower')
            upper_quantile = self.malts_df['structure_count'].quantile(0.5 + self.quantile_cut_proportion, interpolation = 'higher')
            self.malts_df = self.malts_df[(self.malts_df['structure_count'] <= lower_quantile) | (self.malts_df['structure_count'] >= upper_quantile)]
            self.malts_df.reset_index(drop = True, inplace = True)
        self._malts_columns = self.malts_df.columns.drop(['tract_id', 'structure_count', 'centroid'], errors = 'ignore') 

    def _set_radii(self) -> None:
        '''
        Convert meters to degrees of latitude/longitude and return set of evenly spaced radii
        '''

        self._radii = np.linspace(
            start = self._radius_start, 
            stop = self._radius_start + self._radius_step*(self._n_radii-1), 
            num = self._n_radii) / EARTH_RADIUS
        
    def _random_sample(self, center:tuple, radius:float) -> pd.DataFrame:
        '''
        Randomly sample n_samples points within radius of center
            - Center is (lat, lon) coordinate pair
            - Radius should be in meters
        '''

        if type(center) == shapely.geometry.point.Point:
            center = (center.y, center.x) # Coords are switched 

        center = (utils.deg_to_rad(center[0]), utils.deg_to_rad(center[1]))

        # This isn't technically uniform sampling because we're doing it over a circular region 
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

        for i, r in enumerate(self._radii):
            area = math.pi * (r*EARTH_RADIUS)**2 / 1e6
            _, idxs = self._crime_nn.radius_neighbors(X = coords[['lat', 'lon']], radius = r)
            
            crime_densities = []
            for nn_list in idxs:
                crime_densities.append(len(nn_list)/area)
            
            res[i] = crime_densities

        return res.mean()
    
    def _create_cate_df(self) -> None: 
        '''
        Create dataframe with thresholding results for CATE estimation. Returns thresholding result for each tract. Columns are:
            - Demographic data 
            - Treatment indicator
            - Average crime density at each radius (around features for treated tracts or around control points for untreated tracts)
        '''

        control_tracts = set(self.malts_df[self.malts_df['treatment'] == 0]['tract_id'])
        control_res = pd.DataFrame() # Dataframe of all control tracts and average crime density at each radius for each tract
        for tract_id in control_tracts: # Get tract_id and centroids of all control tracts
            point = self.malts_df.loc[self.malts_df['tract_id'] == tract_id]
            sampled_points = self._random_sample(center = point, radius = self._control_sample_radius) # Random sample of points in each control tract
            tract_res = self._intervaled_crime_density(sampled_points) # Thresholding treatment, averaged over all sampled points in a tract
            tract_res['tract_id'] = tract_id # Adding tract_id
            tract_res = pd.DataFrame(tract_res).transpose()
            control_res = pd.concat(objs = [control_res, tract_res], ignore_index = True)

        treated_tracts = set(self.malts_df[self.malts_df['treatment'] == 1]['tract_id'])
        treatment_res = pd.DataFrame() # Dataframe of all treated tracts and average crime density around all structures at each radius for each tract
        for tract_id in treated_tracts: 
            structure_coords = self.structure_df[self.structure_df['tract_id'] == tract_id][['lat', 'lon']] # Dataframe of coordinates of structures in a given treated tract
            tract_res = self._intervaled_crime_density(structure_coords) # Thresholding treatment, averaged over all structures in a tract
            tract_res['tract_id'] = tract_id
            tract_res = pd.DataFrame(tract_res).transpose()
            treatment_res = pd.concat(objs = [treatment_res, tract_res], ignore_index = True)

        res_df = pd.concat(objs = [control_res, treatment_res], ignore_index = True)

        self.tract_level_results = self.malts_df[['tract_id'] + list(self._demographic_features) + ['treatment']].merge(res_df, on = 'tract_id')
    
    def fit_malts(self, 
                  discrete = [], 
                  C = 1, 
                  k_tr = 15, 
                  k_est = 20, 
                  reweight = False,
                  n_splits = 5,
                  n_repeats = 1) -> None:
        '''
        Fit MALTS model and get match groups with cross validation (from malts_mf class in pymalts source)
        '''
        
        # Stratified cross validation to get match groups (weighted by number of times matched) and distance metric weights (averaged over folds)
        malts_skf = RepeatedStratifiedKFold(n_splits = n_splits, n_repeats = n_repeats, random_state = 42)
        gen_skf = malts_skf.split(X = self.malts_df, y = self.malts_df['treatment'])

        mg_list = []
        self.m_opt = np.zeros(len(self._demographic_features))
        # Match group matrix
        self.malts_mg_matrix = pd.DataFrame(np.zeros((self.malts_df.shape[0], self.malts_df.shape[0])), 
                                     columns = self.malts_df.index, 
                                     index = self.malts_df.index)
        
        for est_idx, train_idx in gen_skf:
            df_train = self.malts_df.iloc[train_idx][self._malts_columns]
            df_est = self.malts_df.iloc[est_idx][self._malts_columns]
            m = pymalts.malts(outcome = 'crime_rate', 
                              treatment = 'treatment', 
                              data = df_train, 
                              discrete = discrete, 
                              C = C, 
                              k = k_tr, 
                              reweight = reweight)
            m.fit()
            mg = m.get_matched_groups(df_est, k_est)
            mg_list.append(mg)
            self.m_opt = np.add(self.m_opt, m.M_opt.to_numpy().flatten())

        for i in range(n_splits*n_repeats):
            # Contruct match group matrix 
            mg_i = mg_list[i]
            for a in mg_i.index:
                if a[1]!=-1:
                    self.malts_mg_matrix.loc[a[0], a[1]] = self.malts_mg_matrix.loc[a[0], a[1]] + 1

        self.m_opt /= (n_splits*n_repeats) # Calculate average metric weights 

    def _mg_diameter(self, unit, mg): 
        '''
            Get diameter of match group
        '''

        s = ((mg.to_numpy() - unit.to_numpy()) * self.m_opt)**2
        dists = np.sum(s, axis = 1)
        return np.max(np.sqrt(dists))
    
    @staticmethod
    def ridge_variance(ridge_estimator, X_train, y_train, x_test) -> float:
        '''
        Variance of ridge estimator
        '''
        
        X = np.asarray(X_train)
        y = np.asarray(y_train)
        x_test = np.atleast_2d(x_test)

        l = ridge_estimator.alpha # regularization coefficient
        n, p = X.shape

        XtX = X.T @ X # X^TX
        XtX_l_inv = np.linalg.inv(XtX + l*np.eye(p)) # (X^TX + lI)^{-1}
        y_pred_train = ridge_estimator.predict(X)
        residuals = y - y_pred_train
        df = n - np.trace(X @ XtX_l_inv @ X.T)  # effective degrees of freedom
        sigma2_est = (residuals @ residuals) / df # squared residuals / n - df

        A = XtX_l_inv @ XtX @ XtX_l_inv
        var_pred = sigma2_est * (x_test @ A @ x_test.T)

        return var_pred.item()
    
    @staticmethod
    def rf_variance(rf_estimator, x_test) -> float:
        '''
        Variance of random forest estimator (approximated by variance of estimators in ensemble)
        '''
        
        y_pred = np.array([tree.predict(x_test) for tree in rf_estimator.estimators_])

        return np.var(y_pred, axis = 0)

    def CATE(self, model:str = 'linear') -> None: 
        '''
        Calculate CATE for all treated tracts
        '''

        self._create_cate_df() 
        res_cols = ['tract_id'] + [*range(self._radii.shape[0])] + [f'var_{i}' for i in range(self._radii.shape[0])] + ['diameter']
        self.cate_ests = pd.DataFrame(np.zeros((self.malts_df.shape[0], len(res_cols))), 
                                     columns = res_cols, 
                                     index = self.malts_df.index)
        self.treatment_results = pd.DataFrame(np.zeros((self.malts_df.shape[0], len(res_cols))), 
                                     columns = res_cols, 
                                     index = self.malts_df.index)
        self.control_results = pd.DataFrame(np.zeros((self.malts_df.shape[0], len(res_cols))), 
                                     columns = res_cols, 
                                     index = self.malts_df.index)

        for idx in self.malts_mg_matrix.index: 
        
            t = self.tract_level_results.loc[[idx]]
            x = t[self._demographic_features]
            xid = t['tract_id']
            
            # Match group
            matched_idxs = np.nonzero(self.malts_mg_matrix.loc[idx])
            mg = self.tract_level_results.loc[matched_idxs]
            mgT, mgC = mg[mg['treatment'] == 1], mg[mg['treatment'] == 0]
            mgT_X, mgC_X = mgT[self._demographic_features], mgC[self._demographic_features]
            diameter = self._mg_diameter(x, mg[self._demographic_features])

            if model == 'mean': 
                for i in range(self._radii.shape[0]):
                    mgT_Y, mgC_Y = mgT[i], mgC[i]
                    yt = np.mean(mgT_Y)
                    yc = np.mean(mgC_Y)
                    yt_var = np.var(mgT_Y)
                    yc_var = np.var(mgC_Y)
                    self.cate_ests.loc[idx, 'tract_id'] = xid
                    self.cate_ests.loc[idx, i] = yt - yc
                    self.cate_ests.loc[idx, f'var_{i}'] = yt_var + yc_var
                    self.treatment_results.loc[idx, i] = yt
                    self.treatment_results.loc[idx, f'var_{i}'] = yt_var
                    self.control_results.loc[idx, i] = yc
                    self.control_results.loc[idx, f'var_{i}'] = yc_var
            
            if model == 'linear': 
                for i in range(self._radii.shape[0]):
                    mgT_Y, mgC_Y = mgT[i], mgC[i]
                    yt = Ridge().fit(X = mgT_X, y = mgT_Y)
                    yc = Ridge().fit(X = mgC_X, y = mgC_Y)
                    yt_var = malts_thresholder.ridge_variance(yt, mgT_X, mgT_Y, x)
                    yc_var = malts_thresholder.ridge_variance(yc, mgC_X, mgC_Y, x)
                    self.cate_ests.loc[idx, 'tract_id'] = xid
                    self.cate_ests.loc[idx, i] = yt.predict(x)[0] - yc.predict(x)[0]
                    self.cate_ests.loc[idx, f'var_{i}'] = yt_var + yc_var
                    self.treatment_results.loc[idx, i] = yt.predict(x)[0]
                    self.treatment_results.loc[idx, f'var_{i}'] = yt_var
                    self.control_results.loc[idx, i] = yc.predict(x)[0]
                    self.control_results.loc[idx, f'var_{i}'] = yc_var

            if model == 'rf': 
                for i in range(self._radii.shape[0]):
                    mgT_Y, mgC_Y = mgT[i], mgC[i]
                    yt = RandomForestRegressor().fit(X = mgT_X, y = mgT_Y)
                    yc = RandomForestRegressor().fit(X = mgC_X, y = mgC_Y)
                    yt_var = malts_thresholder.rf_variance(yt, x)
                    yc_var = malts_thresholder.rf_variance(yc, x)
                    self.cate_ests.loc[idx, 'tract_id'] = xid
                    self.cate_ests.loc[idx, i] = yt.predict(x)[0] - yc.predict(x)[0]
                    self.cate_ests.loc[idx, 'var'] = yt_var + yc_var
                    self.treatment_results.loc[idx, i] = yt.predict(x)[0]
                    self.treatment_results.loc[idx, 'var'] = yt_var
                    self.control_results.loc[idx, i] = yc.predict(x)[0]
                    self.control_results.loc[idx, 'var'] = yc_var

            self.cate_ests.loc[idx, 'diameter'] = diameter
            self.treatment_results.loc[idx, 'diameter'] = diameter
            self.control_results.loc[idx, 'diameter'] = diameter

        self.default_max_diameter = self.cate_ests['diameter'].mean() + 2*self.cate_ests['diameter'].std()
    
    def prune(self, max_diameter:float = None, verbose = False) -> None: 
        '''
        Remove match groups if their diameter exceeds given threshold 
        '''

        self.max_diamater = max_diameter

        if not self.max_diamater: 
            self.max_diamater = self.default_max_diameter

        if verbose: 
            n_rows = (self.cate_ests['diameter'] > self.max_diamater).sum()
            print(f'Dropping {n_rows} groups at threshold {round(self.max_diamater, 3)}')

        self.pruned_cate_ests = self.cate_ests.drop(self.cate_ests[self.cate_ests['diameter'] > self.max_diamater].index)
        self.pruned_treatment_results = self.treatment_results.drop(self.cate_ests[self.cate_ests['diameter'] > self.max_diamater].index)
        self.pruned_control_results = self.control_results.drop(self.cate_ests[self.cate_ests['diameter'] > self.max_diamater].index)
    
    def visualize_match_groups(self, r, ax:matplotlib.axes = None, prune = False) -> matplotlib.axes:
        '''
        Plot match group vs CATE for visualization of pruning 
        '''

        ax = ax or plt.gca()
        ax.set_xlabel('Match Group Diameter')
        ax.set_ylabel('CATE Estimate')

        if prune: 
            if self.pruned_cate_ests is not None:    
                fig = ax.scatter(x = self.cate_ests['diameter'], y = self.cate_ests[r], s = 5)
                ax.axvline(self.max_diamater, c = 'black')
                ax.set_title(f'Pruned R{r} Match Groups, {self._structure} {self._year}')
            else:
                print('Call prune() function to prune match groups')
                return 
        else:
            fig = ax.scatter(x = self.cate_ests['diameter'], y = self.cate_ests[r], s = 5)
            ax.set_title(f'Unpruned R{r} Match Groups, {self._structure} {self._year}')

        return fig

    def plot_cates(self, r, ax:matplotlib.axes = None, prune = False) -> matplotlib.axes:
        '''
        Plot distribution of CATE estimates and ATE value 
        '''

        ax = ax or plt.gca()

        if prune: 
            if self.pruned_cate_ests is not None:
                fig = sns.kdeplot(data = self.pruned_cate_ests[r], fill = True, ax = ax)
                ate = self.pruned_cate_ests[r].mean()
                ax.axvline(ate.mean(), c = 'black')
                ax.set_title(f'Pruned R{r} ATE = {round(ate, 3)}, {self._structure} {self._year}')
            else:
                print('Call prune() function to prune match groups')
                return 
            
        else:
            fig = sns.kdeplot(data = self.cate_ests[r], fill = True, ax = ax)
            ate = self.cate_ests[r].mean()
            ax.axvline(ate.mean(), c = 'black')
            ax.set_title(f'Unpruned R{r} ATE = {round(ate, 3)}, {self._structure} {self._year}')

        return fig
    
    def get_densities(self, prune = False) -> tuple:
        '''
        Return ATE at each radius 
        '''

        r_idxs = [*range(self._radii.shape[0])]

        if prune: 
            if self.pruned_cate_ests is not None:    
                ate = self.pruned_cate_ests[r_idxs].mean()
                ate_sem = self.pruned_cate_ests[r_idxs].sem()
            else:
                print('Call prune() function to prune match groups')
                return 
        else:
            ate = self.cate_ests[r_idxs].mean()
            ate_sem = self.cate_ests[r_idxs].sem()

        return (ate, ate_sem)
    
    def plot_densities(self, ax:matplotlib.axes = None, prune = False) -> matplotlib.axes:
        '''
        Plot result of thresholding (CATE on density at each radius)
        '''

        r_idxs = [*range(self._radii.shape[0])]

        ax = ax or plt.gca()
        ax.set_xlabel('Radius Index')
        ax.set_ylabel('CATE Estimate')

        if prune: 
            if self.pruned_cate_ests is not None:    
                ate = self.pruned_cate_ests[r_idxs].mean()
                ate_sem = self.pruned_cate_ests[r_idxs].sem()
                fig = ax.scatter(x = r_idxs, y = ate)
                ax.errorbar(x = r_idxs, y = ate, yerr = ate_sem, fmt='o')
                ax.set_title(f'Pruned Radial Crime Density, {self._structure} {self._year}')
            else:
                print('Call prune() function to prune match groups')
                return 
        else:
            ate = self.cate_ests[r_idxs].mean()
            ate_sem = self.cate_ests[r_idxs].sem()
            fig = ax.scatter(x = r_idxs, y = ate)
            ax.errorbar(x = r_idxs, y = ate, yerr = ate_sem, fmt='o')
            ax.set_title(f'Unpruned Radial Crime Density, {self._structure} {self._year}')

        return fig
    
    def save_tables(self, path = '', prune = False) -> None: 
        '''
        Save dataframes with CATE estimates
        '''

        fpath = path + f'{self._structure}_{self._year}'

        if prune: 
            self.pruned_cate_ests.to_csv(fpath + '_cate.csv', index = False)
            self.pruned_treatment_results.to_csv(fpath + '_treatment.csv', index = False)
            self.pruned_control_results.to_csv(fpath + '_control.csv', index = False)

        else: 
            self.cate_ests.to_csv(fpath + '_cate.csv', index = False)
            self.treatment_results.to_csv(fpath + '_treatment.csv', index = False)
            self.control_results.to_csv(fpath + '_control.csv', index = False)