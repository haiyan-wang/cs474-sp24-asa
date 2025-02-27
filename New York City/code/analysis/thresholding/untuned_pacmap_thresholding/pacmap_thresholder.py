import pandas as pd 
import geopandas as gpd
import numpy as np 
import math
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns 
import shapely
from shapely.geometry import Point, Polygon

from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from utils import utils

global DATA_PATH, CLUSTER_PATH
DATA_PATH = '../../../../processed_data/'
CLUSTER_PATH = '../../../clustering/untuned_embeddings/'

global EARTH_RADIUS
EARTH_RADIUS = 6.371e6

class pacmap_thresholder: 

    def __init__(self, 
                 structure:str, 
                 year:int, 
                 radius_start:int, 
                 radius_step:float, 
                 n_radii:int, 
                 control_sample_radius:float, 
                 n_control_samples:int,
                 n_neighbors:int = 20
                 ) -> None:

        # Add structure codes and filenames as we go 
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

        # Structures 
        self._structure = structure
        self._year = year 

        # Data
        self.crime_df = None # Dataframe with crime dates and coordinates
        self.tract_df = None # Dataframe with tract IDs, centroids, structure counts, demographic data, embedding coordinates
        self.structure_df = None # Dataframe with structure dates, tract IDs, coordinates
        self._demographic_features = None # Demographic feature columns

        # Treatment
        self.default_treatment_threshold = None # Default treatment threshold
        self.treatment_threshold = None # Treatment threshold, either default or manually set 
        self.quantile_cut_proportion = None # ratio to cut left and right of median
        self._dfT = None
        self._dfC = None

        # Match groups
        self._n_neighbors = n_neighbors # Number of treatment and control points in match group
        self.mg_matrix = None # Match groups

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
        self.tract_level_results = None # Dataframe for thresholding results in each tract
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
            - tract_df: tract IDs, centroids, structure counts, demographic data, embedding coordinates
            - crime_df: crime dates and coordinates
            - structure_df: structure date, tract ID, coordinates
        '''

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
            
            self.tract_df = gpd.read_file(DATA_PATH + 'census_boundaries/census_tract_boundaries_2010.json') # Tract geographic information
            
            embedding_df = pd.read_csv(CLUSTER_PATH + 'embedding_2012.csv') # PaCMAP embeddings

            demographic_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2012p_scaled.csv') # Demographic data (mms proportions)
        
        elif self._year == 2017: 
            self.crime_df = self.crime_df[crime_mask17]
            
            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2018, 1, 1)]
            self.structure_df = self.structure_df.drop('tract_id_20', axis = 1).rename({'tract_id_10': 'tract_id'}, axis = 1)
            
            self.tract_df = gpd.read_file(DATA_PATH + 'census_boundaries/census_tract_boundaries_2010.json') 
            
            embedding_df = pd.read_csv(CLUSTER_PATH + 'embedding_2017.csv')

            demographic_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2017p_scaled.csv') # Demographic data (mms proportions)
        
        elif self._year == 2022: 
            self.crime_df = self.crime_df[crime_mask22]
            
            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2023, 1, 1)]
            self.structure_df = self.structure_df.drop('tract_id_10', axis = 1).rename({'tract_id_20': 'tract_id'}, axis = 1)
            
            self.tract_df = gpd.read_file(DATA_PATH + 'census_boundaries/census_tract_boundaries_2020.json') 
            self.tract_df['tract_id'] = '1400000US' + self.tract_df['GEOID'].astype(str)
            
            embedding_df = pd.read_csv(CLUSTER_PATH + 'embedding_2022.csv')

            demographic_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2022p_scaled.csv') # Demographic data (mms proportions)
        
        else: 
            print('Year must be 2012, 2017, or 2022')
            return
        
        self.crime_df.reset_index(drop = True, inplace = True)
        
        self.structure_df['lat'] = utils.deg_to_rad(self.structure_df['lat']) # Convert geographic coordinates to radians
        self.structure_df['lon'] = utils.deg_to_rad(self.structure_df['lon'])
        self.structure_df.reset_index(drop = True, inplace = True)
        
        self.tract_df['centroid'] = self.tract_df['geometry'].to_crs('+proj=cea').centroid.to_crs(self.tract_df.crs) # Calculate centroids
        self.tract_df = self.tract_df[['tract_id', 'centroid']]
        
        ftc = self.structure_df.groupby(by = 'tract_id').count() # Structure counts by tract
        ftc.reset_index(inplace = True)
        ftc = ftc[['tract_id', 'date']]
        ftc.rename({'date': 'structure_count'}, axis = 1, inplace = True)
        self.tract_df = self.tract_df.merge(ftc, on = 'tract_id', how = 'left')
        self.tract_df.fillna(value = 0, inplace = True) # Marking tracts without structure
        self.tract_df = self.tract_df.merge(demographic_df, on = 'tract_id', how = 'left') # Merging with tract demographic data and embedding coordinates
        self.tract_df = self.tract_df.merge(embedding_df, on = 'tract_id', how = 'left')
        self.tract_df.dropna(inplace = True) # Drop tracts without demographic data or embedding coordinates 
        self.tract_df.reset_index(drop = True, inplace = True)

        self.default_treatment_threshold = self.tract_df['structure_count'].median() # Set default treatment threshold as median (50-50)
        self._demographic_features = demographic_df.columns.drop(['tract_id'])

    def set_treatment(self, threshold:int = None, quantile_cut:float = None) -> None: 
        '''
        Label tracts as treated/untreated by structure count threshold 
            - Option to cut middle quantiles included for dense features: abandoned_buildings, affordable_housing, liquor_stores, restaurants, grocery_stores
            - TODO: Cut quantiles around any threshold
        '''

        if not threshold:
            threshold = max(1, self.default_treatment_threshold)

        self.treatment_threshold = threshold
        self.tract_df['treatment'] = (self.tract_df['structure_count'] >= self.treatment_threshold).astype(int)
        if quantile_cut is not None and self._structure in ['abandoned_buildings', 'affordable_housing', 'liquor_stores', 'restaurants', 'grocery_stores']:
            self.quantile_cut_proportion = quantile_cut
            lower_quantile = self.tract_df['structure_count'].quantile(0.5 - self.quantile_cut_proportion, interpolation = 'lower')
            upper_quantile = self.tract_df['structure_count'].quantile(0.5 + self.quantile_cut_proportion, interpolation = 'higher')
            self.tract_df = self.tract_df[(self.tract_df['structure_count'] <= lower_quantile) | (self.tract_df['structure_count'] >= upper_quantile)]
            self.tract_df.reset_index(drop = True, inplace = True)
        self._dfT = self.tract_df[self.tract_df['treatment'] == 1]
        self._dfC = self.tract_df[self.tract_df['treatment'] == 0]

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

        control_res = pd.DataFrame() # Dataframe of all control tracts and average crime density at each radius for each tract
        for _, row in self.tract_df[self.tract_df['treatment'] == 0][['tract_id', 'centroid']].iterrows(): # Get tract_id and centroids of all control tracts
            tract_id, point = row['tract_id'], row['centroid']
            sampled_points = self._random_sample(center = point, radius = self._control_sample_radius) # Random sample of points in each control tract
            tract_res = self._intervaled_crime_density(sampled_points) # Thresholding treatment, averaged over all sampled points in a tract
            tract_res['tract_id'] = tract_id # Adding tract_id
            tract_res = pd.DataFrame(tract_res).transpose()
            control_res = pd.concat(objs = [control_res, tract_res], ignore_index = True)

        treated_tracts = set(self.tract_df[self.tract_df['treatment'] == 1]['tract_id'])
        structures = self.structure_df[self.structure_df['tract_id'].isin(treated_tracts)] # All structures in treated tracts
        treatment_res = pd.DataFrame() # Dataframe of all treated tracts and average crime density around all structures at each radius for each tract
        for tract_id in treated_tracts: 
            structure_coords = structures[structures['tract_id'] == tract_id][['lat', 'lon']] # Dataframe of coordinates of structures in a given treated tract
            tract_res = self._intervaled_crime_density(structure_coords) # Thresholding treatment, averaged over all structures in a tract
            tract_res['tract_id'] = tract_id
            tract_res = pd.DataFrame(tract_res).transpose()
            treatment_res = pd.concat(objs = [treatment_res, tract_res], ignore_index = True)

        res_df = pd.concat(objs = [control_res, treatment_res], ignore_index = True)

        self.tract_level_results = self.tract_df[['tract_id'] + list(self._demographic_features) + ['treatment']].merge(res_df, on = 'tract_id')

    def _get_match_groups(self) -> None:
        '''
        Match group generation for single tract
        '''

        self.mg_matrix = pd.DataFrame(np.zeros((self.tract_df.shape[0], self.tract_df.shape[0])), 
                                      columns = self.tract_df.index, 
                                      index = self.tract_df.index)

        for idx in self.tract_df.index: 
            nnT = NearestNeighbors(n_neighbors = self._n_neighbors).fit(X = self._dfT[['pacmap_x', 'pacmap_y']].drop(labels = idx, errors = 'ignore'))
            nnC = NearestNeighbors(n_neighbors = self._n_neighbors).fit(X = self._dfC[['pacmap_x', 'pacmap_y']].drop(labels = idx, errors = 'ignore'))
            mgT_idxs = nnT.kneighbors(X = self.tract_df[['pacmap_x', 'pacmap_y']].loc[[idx]], return_distance = False)
            mgC_idxs = nnC.kneighbors(X = self.tract_df[['pacmap_x', 'pacmap_y']].loc[[idx]], return_distance = False)

            for matched_idx in np.concatenate([self._dfT.iloc[mgT_idxs.flatten()].index, self._dfC.iloc[mgC_idxs.flatten()].index]):
                self.mg_matrix.loc[idx, matched_idx] = self.mg_matrix.loc[idx, matched_idx] + 1
    
    def _mg_diameter(self, unit:pd.Series, match_group:pd.DataFrame, metric:str = 'mahalanobis') -> float: 
        '''
        Maximum distance from unit to member of match group
        '''

        t = unit.to_numpy()
        mg = match_group.to_numpy()
        
        if metric == 'lp': # Lp-norm 
            dists = np.linalg.norm(mg - t, ord = len(self._demographic_features), axis = 1)

        elif metric == 'mahalanobis': # Mahalanobis metric (I_p, assuming independent covariates)
            S = np.identity(n = len(self._demographic_features))
            dists = np.matmul(np.matmul(mg - t, S), np.transpose(mg - t)) # (mg - t) S (mg - t)^T

        elif metric == 'euclidean': # L2-norm
            dists = np.linalg.norm(mg - t, ord = 2, axis = 1)

        else: 
            print('Metric must be one of lp, mahalanobis, or euclidean')
            return -1
        
        return np.max(dists)
    
    def CATE(self, model:str = 'linear', diameter_metric:str = 'mahalanobis') -> None: 
        '''
        Calculate CATE for all treated tracts
        '''

        self._create_cate_df()
        self._get_match_groups()

        self.cate_ests = pd.DataFrame(np.zeros((self.tract_df.shape[0], self._radii.shape[0] + 1)), 
                                     columns = [*range(self._radii.shape[0])] + ['diameter'], 
                                     index = self.tract_df.index)
        self.treatment_results = pd.DataFrame(np.zeros((self.tract_df.shape[0], self._radii.shape[0] + 1)), 
                                     columns = [*range(self._radii.shape[0])] + ['diameter'], 
                                     index = self.tract_df.index)
        self.control_results = pd.DataFrame(np.zeros((self.tract_df.shape[0], self._radii.shape[0] + 1)), 
                                     columns = [*range(self._radii.shape[0])] + ['diameter'], 
                                     index = self.tract_df.index)

        for idx in self.tract_df.index: 
        
            t = self.tract_level_results.loc[[idx]] # Treated unit: TODO 
            
            # Match group
            matched_idxs = np.nonzero(self.mg_matrix.loc[idx])
            mg = self.tract_level_results.loc[matched_idxs]
            mgT, mgC = mg[mg['treatment'] == 1], mg[mg['treatment'] == 0]
            mgT_X, mgC_X = mgT[self._demographic_features], mgC[self._demographic_features]
            diameter = self._mg_diameter(unit = t[self._demographic_features], match_group = mg[self._demographic_features], metric = diameter_metric)

            if model == 'mean': 
                for i in range(self._radii.shape[0]):
                    mgT_Y, mgC_Y = mgT[i], mgC[i]
                    yt = np.mean(mgT_Y)
                    yc = np.mean(mgC_Y)
                    self.cate_ests.loc[idx, i] = yt - yc
                    self.treatment_results.loc[idx, i] = yt
                    self.control_results.loc[idx, i] = yc
            
            if model == 'linear': 
                for i in range(self._radii.shape[0]):
                    mgT_Y, mgC_Y = mgT[i], mgC[i]
                    yt = Ridge().fit(X = mgT_X, y = mgT_Y)
                    yc = Ridge().fit(X = mgC_X, y = mgC_Y)
                    self.cate_ests.loc[idx, i] = yt.predict(t[self._demographic_features])[0] - yc.predict(t[self._demographic_features])[0]
                    self.treatment_results.loc[idx, i] = yt.predict(t[self._demographic_features])[0]
                    self.control_results.loc[idx, i] = yc.predict(t[self._demographic_features])[0]

            if model == 'rf': 
                for i in range(self._radii.shape[0]):
                    mgT_Y, mgC_Y = mgT[i], mgC[i]
                    yt = RandomForestRegressor().fit(X = mgT_X, y = mgT_Y)
                    yc = RandomForestRegressor().fit(X = mgC_X, y = mgC_Y)
                    self.cate_ests.loc[idx, i] = yt.predict(t[self._demographic_features])[0] - yc.predict(t[self._demographic_features])[0]
                    self.treatment_results.loc[idx, i] = yt.predict(t[self._demographic_features])[0]
                    self.control_results.loc[idx, i] = yc.predict(t[self._demographic_features])[0]
                    
            self.cate_ests.loc[idx, 'diameter'] = diameter
            self.treatment_results.loc[idx, 'diameter'] = diameter
            self.control_results.loc[idx, 'diameter'] = diameter

        self.default_max_diameter = self.cate_ests['diameter'].mean() + 2*self.cate_ests['diameter'].std()
    
    def prune(self, max_diameter:float = None, verbose:bool = False) -> None: 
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
    
    def visualize_match_groups(self, r:int, ax:matplotlib.axes = None, prune:bool = False) -> matplotlib.axes:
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
                ax.set_title(f'Match Groups with Prune Threshold, {self._structure} {self._year}')
            else:
                print('Call prune() function to prune match groups')
                return 
        else:
            fig = ax.scatter(x = self.cate_ests['diameter'], y = self.cate_ests[r], s = 5)
            ax.set_title(f'Unpruned R{r} Match Groups, {self._structure} {self._year}')

        return fig

    def plot_cates(self, r:int, ax:matplotlib.axes = None, prune:bool = False) -> matplotlib.axes:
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
    
    def get_densities(self, prune:bool = False) -> tuple:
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
    
    def plot_densities(self, ax:matplotlib.axes = None, prune:bool = False) -> matplotlib.axes:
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

