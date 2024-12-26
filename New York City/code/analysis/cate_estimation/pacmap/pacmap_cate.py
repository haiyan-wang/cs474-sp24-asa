import pandas as pd 
import numpy as np 
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns 

from sklearn.neighbors import NearestNeighbors

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor



global DATA_PATH, CLUSTER_PATH
DATA_PATH = '../../../../processed_data_relabeled_tracts/'
CLUSTER_PATH = '../../../clustering/untuned_embeddings/'



class CATE_estimator: 

    def __init__(self, structure:str, year:int, n_neighbors:int = 10) -> None:

        self._structure_filenames = {
            'abandoned_buildings': 'nyc_abandoned_buildings.csv',
            'affordable_housing': 'nyc_affordable_housing.csv',
            'bus_stops': 'nyc_bus_stops.csv',
            'libraries': 'nyc_libraries.csv',
            'liquor_stores': 'nyc_active_liquor_licenses.csv',
            'public_schools': 'nyc_public_schools.csv',
            'subway_stations': 'nyc_subway_stations.csv'
        }

        self._structure = structure
        self._year = year 
        self._n_neighbors = n_neighbors 

        self.df = None 
        self.features = None 
        self.target = 'crime_rate'
        self._treatment = 'treatment'
        self._embedding_coords = ['embedding_x', 'embedding_y']

        self.default_threshold = None
        self.default_max_diameter = None

        self.cate_ests = None

        self._initialize_data()

    def _initialize_data(self) -> None:
        '''
        Construct combined dataframe with demographic data (features), crime rate (target), coordinates in embedding space (for match group construction)
        '''

        f = pd.read_csv(DATA_PATH + f'features/{self._structure_filenames[self._structure]}', usecols = ['date', 'tract_id_10', 'tract_id_20'])
        f['date'] = pd.to_datetime(f['date'])
        if self._year == 2012: 
            f = f[f['date'] < pd.Timestamp(2013, 1, 1)]
            ftc = f.groupby(by = 'tract_id_10').count() # Structure counts by tract
            ftc['tract_id'] = ftc.index
            ftc = ftc[['tract_id', 'date']]
            df = pd.read_csv(DATA_PATH + 'demographics/demographics_2012p_scaled.csv') # Demographic data (mms proportions)
            cr = pd.read_csv(DATA_PATH + 'crime/crime12_tractlevel.csv', usecols = ['tract_id', 'crime_rate']) # Tract-level crime rate
            dr = pd.read_csv(CLUSTER_PATH + 'embedding_2012.csv', usecols = ['tract_id', 'pacmap_x', 'pacmap_y']) # Untuned PaCMAP embeddings
        elif self._year == 2017: 
            f = f[f['date'] < pd.Timestamp(2018, 1, 1)]
            ftc = f.groupby(by = 'tract_id_10').count()
            ftc['tract_id'] = ftc.index
            ftc = ftc[['tract_id', 'date']]
            df = pd.read_csv(DATA_PATH + 'demographics/demographics_2017p_scaled.csv')
            cr = pd.read_csv(DATA_PATH + 'crime/crime17_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
            dr = pd.read_csv(CLUSTER_PATH + 'embedding_2017.csv', usecols = ['tract_id', 'pacmap_x', 'pacmap_y'])
        elif self._year == 2022: 
            f = f[f['date'] < pd.Timestamp(2023, 1, 1)]
            ftc = f.groupby(by = 'tract_id_20').count()
            ftc['tract_id'] = ftc.index
            ftc = ftc[['tract_id', 'date']]
            df = pd.read_csv(DATA_PATH + 'demographics/demographics_2022p_scaled.csv')
            cr = pd.read_csv(DATA_PATH + 'crime/crime22_tractlevel.csv', usecols = ['tract_id', 'crime_rate'])
            dr = pd.read_csv(CLUSTER_PATH + 'embedding_2022.csv', usecols = ['tract_id', 'pacmap_x', 'pacmap_y'])
        else: 
            print('Year must be 2012, 2017, or 2022')
            return

        df = df.merge(cr, on = 'tract_id')
        df = df.merge(dr, on = 'tract_id')
        df = df.merge(ftc, on = 'tract_id', how = 'left')
        df.fillna(value = 0, inplace = True)
        df.rename({'date': 'structure_count'}, axis = 1, inplace = True)
        df.rename({'pacmap_x': 'embedding_x', 'pacmap_y': 'embedding_y'}, axis = 1, inplace = True)
        df.reset_index(drop = True, inplace = True)

        self.df = df 
        self.default_threshold = self.df['structure_count'].median()
        self.features = df.columns.drop(['tract_id', 'crime_rate', 'embedding_x', 'embedding_y', 'structure_count', 'treatment'], errors = 'ignore')

    def set_treatment(self, threshold:int = None) -> None: 
        '''
        Label tracts as treated/untreated by structure count threshold 
        '''

        if not threshold:
            threshold = max(1, self.default_threshold)

        self.df['treatment'] = (self.df['structure_count'] >= threshold).astype(int)
        self._dfT = self.df[self.df[self._treatment] == 1]
        self._dfC = self.df[self.df[self._treatment] == 0]

    def _get_match_group(self, idx:int) -> tuple[pd.DataFrame]:
        '''
        Match group generation for single tract
        '''

        nnT = NearestNeighbors(n_neighbors = self._n_neighbors).fit(X = self._dfT[self._embedding_coords].drop(labels = idx, errors = 'ignore'))
        nnC = NearestNeighbors(n_neighbors = self._n_neighbors).fit(X = self._dfC[self._embedding_coords].drop(labels = idx, errors = 'ignore'))
        # mgT = nnT.kneighbors(X = self._dfT[self._embedding_coords].loc[[idx]], return_distance = False)
        mgT = nnT.kneighbors(X = self.df[self._embedding_coords].loc[[idx]], return_distance = False)
        # mgC = nnC.kneighbors(X = self._dfT[self._embedding_coords].loc[[idx]], return_distance = False)
        mgC = nnC.kneighbors(X = self.df[self._embedding_coords].loc[[idx]], return_distance = False)

        return pd.concat([self._dfT.iloc[mgT.flatten()], self._dfC.iloc[mgC.flatten()]])
    
    def _lp_diameter(self, idx:int, mg) -> float:
        '''
        Maximum Lp-norm from unit to member of match group
        '''

        t = self.df.loc[idx][self.features].to_numpy()
        mg = mg[self.features].to_numpy()

        dists = np.linalg.norm(mg - t, ord = len(self.features), axis = 1)

        return np.max(dists)
    
    def _mahalanobis_diameter(self, idx:int, mg) -> float:
        '''
        Maximum Mahalanobis distance from unit to member of match group (assuming independent covariates)
        '''

        S = np.identity(n = len(self.features))
        t = self.df.loc[idx][self.features].to_numpy()
        mg = mg[self.features].to_numpy()

        dists = np.matmul(np.matmul(mg - t, S), np.transpose(mg - t)) # (mg - t) S (mg - t)^T

        return np.max(dists)
    
    def _euclidean_diameter(self, idx:int, mg) -> float:
        '''
        Maximum Euclidean distance from unit to member of match group (assuming independent covariates)
        '''

        t = self.df.loc[idx][self.features].to_numpy()
        mg = mg[self.features].to_numpy()

        dists = np.linalg.norm(mg - t, ord = 2, axis = 1)

        return np.max(dists)
    
    def CATE(self, model:str = 'linear', dist_metric = 'mahalanobis') -> None: 
        '''
        Calculate CATE for all treated tracts
        '''

        if dist_metric == 'lp': 
            f = self._lp_diameter
        elif dist_metric == 'mahalanobis': 
            f = self._mahalanobis_diameter
        elif dist_metric == 'euclidean': 
            f = self._euclidean_diameter
        
        cate = {}

        for idx in self.df.index: # self.df.loc[self.df[self._treatment] == 1].index
        
            t = self.df.loc[[idx]] # Treated unit 
            
            # Match group
            mg = self._get_match_group(idx)
            mgT, mgC = mg[mg[self._treatment] == 1], mg[mg[self._treatment] == 0]
            mgT_X, mgT_Y = mgT[self.features], mgT[self.target]
            mgC_X, mgC_Y = mgC[self.features], mgC[self.target]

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
