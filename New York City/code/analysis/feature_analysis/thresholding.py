import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import math

from sklearn.neighbors import NearestNeighbors

import geopandas as gpd
import shapely
from shapely.geometry import Point, Polygon



# Constants
global EARTH_RADIUS
EARTH_RADIUS = 6.371e6



class utils:

    def __init__(self):
        pass

    @staticmethod
    def deg_to_rad(deg):
        '''
        Convert degrees to radians
        '''

        return (deg*math.pi)/180
    
    @staticmethod
    def rad_to_deg(rad):
        '''
        Convert radians to degrees
        '''

        return (rad/math.pi)*180

    @staticmethod
    def plot(thresholder_obj, year, crime_metric):
        '''
        Plot thresholding results for all clusters in a given year
        '''

        feature_arr, control_arr = [], []
        for cluster in range(4):
            thresholder_obj.set_data_params(year, cluster)
            feature_res, control_res = thresholder_obj.calculate(crime_metric = crime_metric)
            feature_arr.append(feature_res)
            control_arr.append(control_res)

        thresholds = thresholder_obj.thresholds

        fig, axs = plt.subplots(2, 2, figsize = (12, 10))
        r, c = 0, 0 
        for cluster in range(4):
            axs[r][c].set_title(f'{thresholder_obj.feature}: {year}, Cluster {cluster}')
            axs[r][c].scatter(thresholds*EARTH_RADIUS, feature_arr[cluster], c = 'blue', label = 'Treatment')
            axs[r][c].scatter(thresholds*EARTH_RADIUS, control_arr[cluster], c = 'red', label = 'Control')
            axs[r][c].set_xlabel('Radius')
            axs[r][c].set_ylabel(f'{crime_metric}')

            if c == 0:
                c += 1
            else:
                c = 0
                r += 1

        return fig
    
    @staticmethod
    def label_tract(point, shapefile, radians = True):
        '''
        Return tract label of single point, given as (lat, lon) coordinate pair
            - Important that shapefile columns are labeled correctly: 'tract_id' and 'geometry'
            - Make sure to specify if point is given in degrees or radians - it must be converted to degrees before calling sjoin
        '''

        if radians:
            point = Point(utils.rad_to_deg(point[1]), utils.rad_to_deg(point[0]))
        else:
            point = Point(point[1], point[0])
        
        gdf = gpd.GeoDataFrame(geometry = [point])
        gdf.crs = 'EPSG:4326'
        gdf = gdf.to_crs('EPSG:4326')
        labeled_gdf = gdf.sjoin(shapefile[['tract_id', 'geometry']], how = 'left', predicate = 'intersects')

        return labeled_gdf['tract_id'].loc[0]
    


class thresholder:
    '''
        Parent class
    '''

    def __init__(self, feature, threshold_start, threshold_step, n_thresholds, control_sample_radius, n_control_samples):
        '''
        Params:
            - feature: feature name
            - year: 5Y survey end year (2012, 2017, 2022)
            - cluster: demographic cluster label (0-3)
            - threshold_start: radius of smallest treshold, see get_radii: start
            - threshold_step: distance between thresholds, see get_radii: stepsize
            - n_thresholds: number of thresholds, see get_radii: n_thresholds
            - control_sample_radius: radius of region to sample control centers, see _random_sample: radius
            - n_control_samples: number of sampled control centers: see _random_sample: n_samples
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
            'subway_stations': 'nyc_subway_stations.csv'
        }

        # Data/models
        self._initialize_data(feature)
        self._initialize_models()

        # Keys
        self._year_crime_nn_key = {
            2012: self._crime_nn_12,
            2017: self._crime_nn_17,
            2022: self._crime_nn_22
        }
        self._year_crime_data_key = {
            2012: self._crime12_tractlevel,
            2017: self._crime17_tractlevel,
            2022: self._crime22_tractlevel
        }
        self._year_cluster_key = {
            2012: 'cluster_2012',
            2017: 'cluster_2017',
            2022: 'cluster_2022'
        }

        # Thresholding parameters
        self.feature = feature 
        self.year = None # set later in set_data_params()
        self.cluster = None
        self.threshold_start = threshold_start
        self.threshold_step = threshold_step
        self.n_thresholds = n_thresholds
        self.thresholds = None # set later in calculate()
        self.control_sample_radius = control_sample_radius
        self.n_control_samples = n_control_samples

    def __repr__(self):
        msg = f'''Thresholder:
    Feature = {self.feature}
    Year = {self.year}
    Cluster = {self.cluster}
    Threshold Start = {self.threshold_start}
    Threshold Stepsize = {self.threshold_step}
    Threshold Count = {self.n_thresholds}
    Control Sample Radius = {self.control_sample_radius}
    Control Sample Count = {self.n_control_samples}'''
        
        return msg

    def __str__(self):
        msg = f'''Thresholder:
    Feature = {self.feature}
    Year = {self.year}
    Cluster = {self.cluster}
    Threshold Start = {self.threshold_start}
    Threshold Stepsize = {self.threshold_step}
    Threshold Count = {self.n_thresholds}
    Control Sample Radius = {self.control_sample_radius}
    Control Sample Count = {self.n_control_samples}'''
        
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
        self._feature_df['lat'] = utils.deg_to_rad(self._feature_df['lat'])
        self._feature_df['lon'] = utils.deg_to_rad(self._feature_df['lon'])

        # Crime
        self._crime_df = pd.read_csv(self._data_path + 'crime/nypd_complaints.csv', usecols = ['id', 'date', 'lat', 'lon', 'tract_id'])
        self._crime_df['date'] = pd.to_datetime(self._crime_df['date'], format = '%m/%d/%Y')
        self._crime_df['lat'] = utils.deg_to_rad(self._crime_df['lat'])
        self._crime_df['lon'] = utils.deg_to_rad(self._crime_df['lon'])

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

        # Crime data pregrouped by census tract for crime rate calculations
        self._crime12_tractlevel = pd.read_csv(self._data_path + 'crime/crime12_tractlevel.csv')
        self._crime17_tractlevel = pd.read_csv(self._data_path + 'crime/crime17_tractlevel.csv')
        self._crime22_tractlevel = pd.read_csv(self._data_path + 'crime/crime22_tractlevel.csv')
        self._crime12_tractlevel = self._crime12_tractlevel.merge(self._tracts_20.drop(['geometry', 'centroid'], axis = 1), how = 'left', on = 'tract_id')
        self._crime17_tractlevel = self._crime17_tractlevel.merge(self._tracts_20.drop(['geometry', 'centroid'], axis = 1), how = 'left', on = 'tract_id')
        self._crime22_tractlevel = self._crime22_tractlevel.merge(self._tracts_20.drop(['geometry', 'centroid'], axis = 1), how = 'left', on = 'tract_id')

    def _initialize_models(self):
        '''
        Fit nearest neighbor models for radius thresholding
        '''

        # Mask for 5Y survey periods 
        mask12 = (self._crime_df['date'] >= pd.Timestamp(2008, 1, 1)) & (self._crime_df['date'] < pd.Timestamp(2013, 1, 1))
        mask17 = (self._crime_df['date'] >= pd.Timestamp(2013, 1, 1)) & (self._crime_df['date'] < pd.Timestamp(2018, 1, 1))
        mask22 = (self._crime_df['date'] >= pd.Timestamp(2018, 1, 1)) & (self._crime_df['date'] < pd.Timestamp(2023, 1, 1))

        self._crime_nn_12 = NearestNeighbors(metric = 'haversine').fit(X = self._crime_df[mask12][['lat', 'lon']])
        self._crime_nn_17 = NearestNeighbors(metric = 'haversine').fit(X = self._crime_df[mask17][['lat', 'lon']])
        self._crime_nn_22 = NearestNeighbors(metric = 'haversine').fit(X = self._crime_df[mask22][['lat', 'lon']])
    
    '''
        1. Group features by cluster id
        2. For each feature, measure crime density at each interval
        3. Average crime density by interval for each cluster
        4. Repeat for each year
    '''

    def _get_radii(self, start, stepsize, n_thresholds):
        '''
        Convert meters to degrees of latitude/longitude and return set of evenly spaced radii
        '''

        r = np.linspace(start = start, stop = start + stepsize*(n_thresholds-1), num = n_thresholds)

        return r / EARTH_RADIUS
    
    def _intervaled_crime_density(self, year, radii, coords, crime_metric):
        '''
        Get crime density at fixed radii centered at coords 
            - coords should be a dataframe of shape (n points, 3) where each row is a (lat, lon) coordinate and its tract_id label 
        '''

        crime_nn = self._year_crime_nn_key[year] # NN model fit on crime
        crime_data = self._year_crime_data_key[year] # Crime rate and total population data
        rate_df = coords.merge(crime_data[['tract_id', 'total_pop']], how = 'left', on = 'tract_id') # Merge coordinate list with total population data
        rate_df = rate_df.merge(self._tracts_20[['tract_id', 'area']], how = 'left', on = 'tract_id') # Merge coordinate list with tract areas
        # Note that rate_df.shape[0] = coords.shape[0]

        res = pd.DataFrame()
        for r in radii:

            # Count crimes within threshold for each point
            _, idxs = crime_nn.radius_neighbors(X = coords[['lat', 'lon']], radius = r) # Indexes of crimes within threshold for each point
            crime_counts = [] 
            for nn_list in idxs:
                crime_counts.append(len(nn_list)) # Number of crimes within threshold for each point
                # Note that len(crime_counts) = coords.shape[0]
            crime_counts = np.asarray(crime_counts)
            
            area = math.pi * (r*EARTH_RADIUS)**2
            if crime_metric == 'density':
                crime_measurements = crime_counts / area
            if crime_metric == 'rate':
                rate_df['crime_count'] = crime_counts # Add earlier crime counts to column
                rate_df['pop_proportion'] = (area / rate_df['area']) * rate_df['total_pop'] # Calculate total population in threshold (assuming uniform distribution)
                crime_measurements = rate_df['crime_count'] / rate_df['pop_proportion'] # Crime rate inside threshold
                rate_df.drop(['crime_count', 'pop_proportion'], axis = 1, inplace = True) # Drop created rows for simplicity
            
            res[f'{r*EARTH_RADIUS}m'] = crime_measurements

        return res.mean()
    
    def _random_sample(self, n_samples, center, radius):
        '''
        Randomly sample n_samples-1 points within radius of center (final list of n_samples points includes center)
            - Center is (lat, lon) coordinate pair
            - Radius should be in meters
        '''

        if type(center) == shapely.geometry.point.Point: # Allows Point input type for ease of use later
            center = (center.y, center.x) # Note that coords get switched - we use (lat, lon) format but lon is technically the x coord and lat the y coord

        # Parameters for point sampling - all points are in radians
        center = (utils.deg_to_rad(center[0]), utils.deg_to_rad(center[1])) # Convert to radians
        r = np.random.random(size = n_samples - 1)*radius / EARTH_RADIUS
        theta = np.random.random(size = n_samples - 1)*2*math.pi

        origin_lat, origin_lon = center
        lat_coords = [origin_lat]
        lon_coords = [origin_lon]
        lat_coords += list(r*np.sin(theta) + origin_lat)
        lon_coords += list(r*np.cos(theta) + origin_lon)

        tract_id_labels = []
        for i in range(n_samples):
            coord = (lat_coords[i], lon_coords[i])
            tract_id_labels.append(utils.label_tract(point = coord, shapefile = self._tracts_20, radians = True))

        random_coords = pd.DataFrame()
        random_coords['lat'] = lat_coords
        random_coords['lon'] = lon_coords
        random_coords['tract_id'] = tract_id_labels

        return random_coords



class sparse_thresholder(thresholder):
    '''
        Use only for sparse features (<=1 per cluster)
            - See dense_thresholder for dense features
    '''

    def _feature_treatment(self, year, cluster, radii, crime_metric):
        '''
        TREATMENT
            
        Run intervaled_crime_density on feature locations for a set cluster
        '''
        
        cluster_col = self._year_cluster_key[year]
        cluster_mask = (self._feature_df[cluster_col] == cluster) # Select features in cluster
        df = self._feature_df[cluster_mask][['lat', 'lon', 'tract_id']].reset_index(drop = True) # df containing only features in tracts belonging to a specific cluster

        res = self._intervaled_crime_density(year = year, radii = radii, coords = df, crime_metric = crime_metric)

        return res
    
    '''
        1. Group tracts by cluster and select tracts without feature
        2. Randomly select n points within each such tract within a certain radius of the centroid
        3. Measure crime density at each interval out from points selected above
        4. Average crime density by interval for each cluster
        5. Repeat for each year
    '''
    
    def _control_treatment(self, year, cluster, radii, control_sample_radius, n_samples, crime_metric):
        '''
        CONTROL 

        Run intervaled_crime_density on n_samples randomly selected points from tracts without feature
            - Points selected randomly from a region within 200m of tract centroid
        '''
        
        cluster_col = self._year_cluster_key[year]
        cluster_mask = (self._tracts_20[cluster_col] == cluster) # Select tracts in cluster
        cluster_tracts = set(self._tracts_20[cluster_mask]['tract_id'])
        feature_tracts = set(self._feature_df[self._feature_df[cluster_col] == cluster]['tract_id']) # Tracts in cluster containing feature
        control_tracts = cluster_tracts.difference(feature_tracts)

        control_mask = (self._tracts_20['tract_id'].isin(control_tracts)) # Select tracts without feature

        centroids = list(self._tracts_20[cluster_mask & control_mask]['centroid']) # Centroids of untreated tracts in cluster

        sampled_points = pd.DataFrame() # Aggregated dataframe of randomly sampled points from each control tract
        for point in centroids: 
            sampled_points = pd.concat(objs = [sampled_points, self._random_sample(n_samples = n_samples, center = point, radius = control_sample_radius)], ignore_index = True)

        res = self._intervaled_crime_density(year = year, radii = radii, coords = sampled_points, crime_metric = crime_metric)

        return res
    
    def calculate(self, crime_metric):
        '''
        Wrapper function containing entire process, returns treatment and control results
        '''

        self.thresholds = self._get_radii(
            start = self.threshold_start, 
            stepsize = self.threshold_step, 
            n_thresholds = self.n_thresholds)
        
        treatment_res = self._feature_treatment(
            year = self.year, 
            cluster = self.cluster, 
            radii = self.thresholds,
            crime_metric = crime_metric)
        
        control_res = self._control_treatment(
            year = self.year, 
            cluster = self.cluster, 
            radii = self.thresholds, 
            control_sample_radius = self.control_sample_radius, 
            n_samples = self.n_control_samples,
            crime_metric = crime_metric)

        return treatment_res, control_res



class dense_thresholder(thresholder):
    '''
        Use only for dense features (>1 per cluster)
            - See sparse_thresholder for sparse features
    '''

    def __init__(self, feature, threshold_start, threshold_step, n_thresholds, control_sample_radius, n_control_samples):
        super().__init__(feature, threshold_start, threshold_step, n_thresholds, control_sample_radius, n_control_samples)
        self._get_nearest_neighbors(self._feature_df)
        self._set_radii_params()
        
    def _initialize_models(self):
        super()._initialize_models()
        self._feature_nn = NearestNeighbors(metric = 'haversine').fit(X = self._feature_df[['lat', 'lon']])

    def _get_nearest_neighbors(self, feature_coords):
        '''
        Get distance to nearest neighbor for each feature occurence
        '''

        self._dists, _ = self._feature_nn.kneighbors(X = feature_coords, n_neighbors = 1, return_distance = True)

    def _set_radii_params(self):
        '''
        Get parameters for radii calculation
        '''

        self._dists = self._dists / 2 # Halve distance to nearest neighbor to make overlapping thresholds impossible
        min_dist, max_dist = np.min(self._dists)*EARTH_RADIUS, np.max(self._dists)*EARTH_RADIUS
        stepsize = (max_dist - min_dist) / self.n_thresholds
        
        self.threshold_start = min(self.threshold_start, min_dist)
        self.threshold_step = min(self.threshold_step, stepsize)
        self.n_thresholds = ((max_dist - self.threshold_start) / self.threshold_step) + 1

    def _intervaled_crime_density_old(self, year, radii, coords):
        '''
            Get crime density at fixed radii centered at coords 
                - coords should be a dataframe of shape (n points, 2) where each row is a (lat, lon) coordinate
        '''

        crime_nn = self._year_crime_key[year]

        res = pd.DataFrame()

        for r in radii:
            area = math.pi * (r*EARTH_RADIUS)**2
            _, idxs = crime_nn.radius_neighbors(X = coords, radius = r)

            crime_densities = []
            for nn_list in idxs:
                crime_densities.append(len(nn_list) / area)
            
            res[f'{r*EARTH_RADIUS}m'] = crime_densities

        return res.mean()
    
    def _random_sample_old(self, n_samples, center, radius):
        '''
            Randomly sample n_samples points within radius of center
                - Center is (lat, lon) coordinate pair
                - Radius should be in meters
        '''

        if type(center) == shapely.geometry.point.Point: # Allows Point input type for ease of use later
            center = (center.y, center.x) # Note that coords get switched - we use (lat, lon) format but lon is technically the x coord and lat the y coord

        center = (utils.deg_to_rad(center[0]), utils.deg_to_rad(center[1])) # Convert to radians

        r = np.random.random(size = n_samples)*radius / EARTH_RADIUS
        theta = np.random.random(size = n_samples)*2*math.pi
        origin_lat, origin_lon = center

        random_coords = pd.DataFrame()
        random_coords['lat'] = r*np.sin(theta) + origin_lat
        random_coords['lon'] = r*np.cos(theta) + origin_lon

        return random_coords
    
    def _control_treatment_old(self, year, cluster, radii, control_sample_radius, n_samples):
        '''
            CONTROL 

            Run intervaled_crime_density on n_samples randomly selected points from tracts without feature
                - Points selected randomly from a region within 200m of tract centroid
        '''
        
        cluster_col = self._year_cluster_key[year]
        cluster_mask = (self._tracts_20[cluster_col] == cluster) # Select tracts in cluster
        cluster_tracts = set(self._tracts_20[cluster_mask]['tract_id'])
        feature_tracts = set(self._feature_df[self._feature_df[cluster_col] == cluster]['tract_id']) # Tracts in cluster containing feature
        control_tracts = cluster_tracts.difference(feature_tracts)

        control_mask = (self._tracts_20['tract_id'].isin(control_tracts)) # Select tracts without feature

        centroids = list(self._tracts_20[cluster_mask & control_mask]['centroid']) # Centroids of untreated tracts in cluster

        sampled_points = pd.DataFrame() # Aggregated dataframe of randomly sampled points from each control tract
        for point in centroids: 
            sampled_points = pd.concat(objs = [sampled_points, self._random_sample(n_samples = n_samples, center = point, radius = control_sample_radius)], ignore_index = True)

        res = self._intervaled_crime_density(year = year, radii = radii, coords = sampled_points)

        return res
    
    def calculate(self):
        '''
        Wrapper function containing entire process, returns treatment and control results
        '''
        
        self.thresholds = self._get_radii(
            start = self.threshold_start, 
            stepsize = self.threshold_step, 
            n_thresholds = self.n_thresholds)
        
        treatment_res = self._feature_treatment(
            year = self.year, 
            cluster = self.cluster, 
            radii = self.thresholds)
        
        control_res = self._control_treatment(
            year = self.year, 
            cluster = self.cluster, 
            radii = self.thresholds, 
            control_sample_radius = self.control_sample_radius, 
            n_samples = self.n_control_samples)

        return treatment_res, control_res
    

'''
# Calculate average crime rate across treatment and control tracts


crime12_tractlevel['crime_density'] = crime12_tractlevel['crime_count'] / crime12_tractlevel['area']
crime17_tractlevel['crime_density'] = crime17_tractlevel['crime_count'] / crime17_tractlevel['area']
crime22_tractlevel['crime_density'] = crime22_tractlevel['crime_count'] / crime22_tractlevel['area']

def average_crime_rate(year, cluster):
    Calculate average crime rate across treatment and control tracts

    crime_year_map = {
        2012: crime12_tractlevel,
        2017: crime17_tractlevel,
        2022: crime22_tractlevel
    }

    cluster_col = YEAR_KEY[year]
    crime_df = crime_year_map[year]

    feature_cluster_mask = (libraries[cluster_col] == cluster) # Select libraries in cluster
    treatment_tracts = set(libraries[feature_cluster_mask]['tract_id']) # Get tracts in cluster containing libraries
    
    tract_cluster_mask = (tracts_20[cluster_col] == cluster) # Select tracts in cluster
    cluster_tracts = set(tracts_20[tract_cluster_mask]['tract_id']) 
    control_tracts = cluster_tracts.difference(treatment_tracts) # Get tracts in cluster that don't contain libraries

    treatment_mask = crime_df['tract_id'].isin(treatment_tracts)
    control_mask = crime_df['tract_id'].isin(control_tracts)

    treatment_crime_density = crime_df[treatment_mask]['crime_density'].mean()
    control_crime_density = crime_df[control_mask]['crime_density'].mean()

    return treatment_crime_density, control_crime_density

treatment_crime_density_12_0, control_crime_density_12_0 = average_crime_rate(2012, 0)
treatment_crime_density_12_1, control_crime_density_12_1 = average_crime_rate(2012, 1)
treatment_crime_density_12_2, control_crime_density_12_2 = average_crime_rate(2012, 2)
treatment_crime_density_12_3, control_crime_density_12_3 = average_crime_rate(2012, 3)

treatment_crime_density_17_0, control_crime_density_17_0 = average_crime_rate(2017, 0)
treatment_crime_density_17_1, control_crime_density_17_1 = average_crime_rate(2017, 1)
treatment_crime_density_17_2, control_crime_density_17_2 = average_crime_rate(2017, 2)
treatment_crime_density_17_3, control_crime_density_17_3 = average_crime_rate(2017, 3)

treatment_crime_density_22_0, control_crime_density_22_0 = average_crime_rate(2022, 0)
treatment_crime_density_22_1, control_crime_density_22_1 = average_crime_rate(2022, 1)
treatment_crime_density_22_2, control_crime_density_22_2 = average_crime_rate(2022, 2)
treatment_crime_density_22_3, control_crime_density_22_3 = average_crime_rate(2022, 3)
'''