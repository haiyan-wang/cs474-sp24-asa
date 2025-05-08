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

class malts_tract_level:

    def __init__(self, 
                 city:str,
                 structure:str, 
                 year:int) -> None:

        # Add structure codes and filenames as we go 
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
        self.malts_df = None # Dataframe with everything needed for MALTS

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

        # Results
        self.cate_ests = None # Dataframe for CATE estimates
        self.pruned_cate_ests = None # Dataframe for pruned CATE estimates
        self.treatment_results = None # Dataframe for estimated outcome under treatment
        self.pruned_treatment_results = None
        self.control_results = None # Dataframe for estimated outcome under control
        self.pruned_control_results = None

        self._initialize_data()

    def _initialize_data(self) -> None:
        '''
        Construct dataframes
            - malts_df: demographic data, crime rate, and structure count
            - structure_df: structure date, tract ID
        '''

        self.structure_df = pd.read_csv(DATA_PATH + f'features/{self._structure_filenames[self._structure]}', 
                        usecols = ['date', 'tract_id_10', 'tract_id_20'])
        self.structure_df['date'] = pd.to_datetime(self.structure_df['date'])

        if self._year == 2012: 
            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2013, 1, 1)] # Structures in respective time period
            self.structure_df = self.structure_df.drop('tract_id_20', axis = 1).rename({'tract_id_10': 'tract_id'}, axis = 1)

            self.malts_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2012p_scaled.csv') # Demographic data (mms proportions)

            crime_rate_df = pd.read_csv(DATA_PATH + 'crime/crime12_tractlevel.csv', usecols = ['tract_id', 'crime_rate']) # Tract-level crime rate data
        
        elif self._year == 2017: 
            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2018, 1, 1)]
            self.structure_df = self.structure_df.drop('tract_id_20', axis = 1).rename({'tract_id_10': 'tract_id'}, axis = 1)

            self.malts_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2017p_scaled.csv')

            crime_rate_df = pd.read_csv(DATA_PATH + 'crime/crime17_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
        
        elif self._year == 2022: 
            self.structure_df = self.structure_df[self.structure_df['date'] < pd.Timestamp(2023, 1, 1)] 
            self.structure_df = self.structure_df.drop('tract_id_10', axis = 1).rename({'tract_id_20': 'tract_id'}, axis = 1)

            self.malts_df = pd.read_csv(DATA_PATH + 'demographics/demographics_2022p_scaled.csv') 

            crime_rate_df = pd.read_csv(DATA_PATH + 'crime/crime22_tractlevel.csv', usecols = ['tract_id', 'crime_rate']) 

        else: 
            print('Year must be 2012, 2017, or 2022')
            return
        
        self.structure_df.reset_index(drop = True, inplace = True)

        ftc = self.structure_df.groupby(by = 'tract_id').count() # Structure counts by tract
        self.malts_df = self.malts_df.merge(ftc, on = 'tract_id', how = 'left')
        self.malts_df.fillna(value = 0, inplace = True) # Marking tracts without structure
        self.malts_df = self.malts_df.merge(crime_rate_df, on = 'tract_id', how = 'left')
        self.malts_df.dropna(inplace = True) # Drop tracts without crime rate
        self.malts_df.rename({'date': 'structure_count'}, axis = 1, inplace = True)
        
        self.malts_df.reset_index(drop = True, inplace = True)

        self.default_treatment_threshold = self.malts_df['structure_count'].median() # Set default treatment threshold as median (50-50)
        self._demographic_features = self.malts_df.columns.drop(['tract_id', 'structure_count', 'crime_rate'], errors = 'ignore')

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

    def _mg_diameter(self, unit, mg) -> float: 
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

        self.cate_ests = pd.DataFrame(
            np.zeros((self.malts_df.shape[0], 5)), 
            columns = ['yt', 'yc', 'CATE', 'var', 'diameter'], 
            index = self.malts_df.index)

        for idx in self.malts_mg_matrix.index: 
        
            t = self.malts_df.loc[[idx]]
            x = t[self._demographic_features]
            
            # Match group
            matched_idxs = np.nonzero(self.malts_mg_matrix.loc[idx])
            mg = self.malts_df.loc[matched_idxs]
            mgT, mgC = mg[mg['treatment'] == 1], mg[mg['treatment'] == 0]
            mgT_X, mgC_X = mgT[self._demographic_features], mgC[self._demographic_features]
            diameter = self._mg_diameter(x, mg[self._demographic_features])

            if model == 'mean': 
                mgT_Y, mgC_Y = mgT['crime_rate'], mgC['crime_rate']
                yt = np.mean(mgT_Y)
                yc = np.mean(mgC_Y)
                self.cate_ests.loc[idx, 'yt'] = yt
                self.cate_ests.loc[idx, 'yc'] = yc
                self.cate_ests.loc[idx, 'CATE'] = yt - yc
                self.cate_ests.loc[idx, 'var'] = np.var(mgT_Y) + np.var(mgC_Y)
            
            if model == 'linear': 
                mgT_Y, mgC_Y = mgT['crime_rate'], mgC['crime_rate']
                yt = Ridge().fit(X = mgT_X, y = mgT_Y)
                yc = Ridge().fit(X = mgC_X, y = mgC_Y)
                yt_pred = yt.predict(x)[0]
                yc_pred = yc.predict(x)[0]
                self.cate_ests.loc[idx, 'yt'] = yt_pred
                self.cate_ests.loc[idx, 'yc'] = yc_pred
                self.cate_ests.loc[idx, 'CATE'] = yt_pred - yc_pred
                self.cate_ests.loc[idx, 'var'] = malts_tract_level.ridge_variance(yt, mgT_X, mgT_Y, x) + malts_tract_level.ridge_variance(yc, mgC_X, mgC_Y, x)

            if model == 'rf': 
                mgT_Y, mgC_Y = mgT['crime_rate'], mgC['crime_rate']
                yt = RandomForestRegressor().fit(X = mgT_X, y = mgT_Y)
                yc = RandomForestRegressor().fit(X = mgC_X, y = mgC_Y)
                yt_pred = yt.predict(t[self._demographic_features])[0]
                yc_pred = yc.predict(t[self._demographic_features])[0]
                self.cate_ests.loc[idx, 'yt'] = yt_pred
                self.cate_ests.loc[idx, 'yc'] = yc_pred
                self.cate_ests.loc[idx, 'CATE'] = yt_pred - yc_pred
                self.cate_ests.loc[idx, 'var'] = malts_tract_level.rf_variance(yt, x) + malts_tract_level.rf_variance(yc, x)

            self.cate_ests.loc[idx, 'diameter'] = diameter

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
    
    def visualize_match_groups(self, ax:matplotlib.axes = None, prune = False) -> matplotlib.axes:
        '''
        Plot match group vs CATE for visualization of pruning 
        '''

        ax = ax or plt.gca()
        ax.set_xlabel('Match Group Diameter')
        ax.set_ylabel('CATE Estimate')

        if prune: 
            if self.pruned_cate_ests is not None:    
                fig = ax.scatter(x = self.cate_ests['diameter'], y = self.cate_ests['CATE'], s = 5)
                ax.axvline(self.max_diamater, c = 'black')
                ax.set_title(f'Pruned Match Groups, {self._structure} {self._year}')
            else:
                print('Call prune() function to prune match groups')
                return 
        else:
            fig = ax.scatter(x = self.cate_ests['diameter'], y = self.cate_ests['CATE'], s = 5)
            ax.set_title(f'Unpruned Match Groups, {self._structure} {self._year}')

        return fig

    def plot_cates(self, ax:matplotlib.axes = None, prune = False) -> matplotlib.axes:
        '''
        Plot distribution of CATE estimates and ATE value 
        '''

        ax = ax or plt.gca()

        if prune: 
            if self.pruned_cate_ests is not None:
                fig = sns.kdeplot(data = self.pruned_cate_ests['CATE'], fill = True, ax = ax)
                ate = self.pruned_cate_ests['CATE'].mean()
                ax.axvline(ate.mean(), c = 'black')
                ax.set_title(f'Pruned ATE = {round(ate, 3)}, {self._structure} {self._year}')
            else:
                print('Call prune() function to prune match groups')
                return 
            
        else:
            fig = sns.kdeplot(data = self.cate_ests['CATE'], fill = True, ax = ax)
            ate = self.cate_ests['CATE'].mean()
            ax.axvline(ate.mean(), c = 'black')
            ax.set_title(f'Unpruned ATE = {round(ate, 3)}, {self._structure} {self._year}')

        return fig
    
    def save_tables(self, path = '', prune = False) -> None: 
        '''
        Save dataframes with CATE estimates
        '''

        fpath = path + f'{self._structure}_{self._year}'

        if prune: 
            self.pruned_cate_ests.to_csv(fpath + '_cate.csv', index = False)
        else: 
            self.cate_ests.to_csv(fpath + '_cate.csv', index = False)