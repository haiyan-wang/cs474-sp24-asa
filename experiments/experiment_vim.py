"""
Experiment using variable importance matching to get CATEs

@author: Nicholas Sortisio
"""
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import sys

sys.path.append('../other_methods')
from vim import VIM_CF

seed = 42

from functools import reduce
sns.set_theme()
np.random.seed(42)

years = [2012, 2017, 2022]
DATA_PATH = '../New York City/processed_data/'

# Will have one DF for each year
datasets = []

# List of treatment names
treatments = ['numfloors_nanmean','vacant_buildings']

treatment_data = pd.read_csv(f'{DATA_PATH}features/combined_features.csv')
for i, year in zip(range(3), years):
    new_crime = pd.read_csv(f'{DATA_PATH}crime/crime{year-2000}_tractlevel.csv', usecols=['crime_rate', 'tract_id'])
    new_crime = new_crime.rename({'tract_id': 'census_tract'}, axis=1)
    
    new_demographics = pd.read_csv(f'{DATA_PATH}/demographics/demographics_{year}p_scaled.csv')
    new_demographics = new_demographics.rename({'tract_id': 'census_tract'}, axis=1)
    
    new_buildings = pd.read_csv(f'{DATA_PATH}/features/pluto_{year}.csv', usecols = ['census_tract', 'landuse_mix', 'numfloors_nanmean', 'bldgarea_nansum', 'yearbuilt_nanmedian', 'builtfar_nanmedian'])
    
    new_treatments = treatment_data[treatment_data['year'] == year]

    data_list = [new_crime, new_demographics, new_buildings, new_treatments]
    
    new_data = reduce(lambda x, y: pd.merge(x, y, how = 'inner', on =['census_tract']).fillna(0), data_list)
    new_data.drop(['year'], axis=1, inplace=True)
    datasets.append(new_data)

def vim_estimator(datasets, years, treatment_names, outcome_col, n_splits=5, n_repeats=1, match_other_treatments = False, excluded_quantiles = 0.0, diameter_thresholds = None, output_path = None):
    output_df = pd.DataFrame(columns = ['year', 'treatment', 'ate', 'ci'])
    for df, year in zip(datasets, years):
        for treatment in treatment_names:
            ## Preprocessing and running MALTS
            print(f'performing estimation for {treatment} in {year}')
            treatment_df = df.copy(deep=True)
            if not match_other_treatments:
                drop_columns = [col for col in treatment_names if col != treatment]
                treatment_df.drop(columns=drop_columns, inplace=True)
            
            # Binarize treatment
            if np.max(treatment_df[treatment])==np.min(treatment_df[treatment]): #Do not estimate if no units are treated for this period
                new_df = pd.DataFrame([[year, treatment, np.nan, np.nan]], columns=output_df.columns)
                output_df = pd.concat([output_df, new_df], ignore_index=True)
                if output_path is not None:
                    output_df.to_csv(output_path, index=False)
                break
            else:
                treatment_df['treated'] =  (treatment_df[treatment]> np.median(treatment_df[treatment])).astype(int)
            print(treatment_df['treated'].value_counts())
            if excluded_quantiles > 0:
                quantile_lower = np.quantile(treatment_df[treatment], .5-excluded_quantiles)
                quantile_upper = np.quantile(treatment_df[treatment], .5+excluded_quantiles)
                treatment_df = treatment_df[(treatment_df[treatment]<=quantile_lower)|(treatment_df[treatment]>=quantile_upper)]
            treatment_df.drop(columns = [treatment, 'census_tract'], inplace=True)

            model_fitted = VIM_CF(outcome = outcome_col, treatment='treated', data=treatment_df, random_state=seed)
            model_fitted.fit(model='linear')
            print(model_fitted.M_list)
            print(model_fitted.model_scores)
            model_fitted.create_mgs(k=5)
            model_fitted.est_cate(cate_methods=['mean'], diameter_prune=None)

            print(model_fitted)
            model_df = model_fitted.cate_df
            model_cates = model_fitted.cate_df['CATE_mean']
            model_ates = [model_cates.iloc[:, i*n_splits:(i+1)*n_splits].mean().mean() for i in range(n_repeats)]

            model_ate = np.mean(model_ates)
            model_std = np.std(model_ates)
            ci = (model_ate - (1.96*model_std), model_ate + (1.96*model_std))
            # print(model_df)
            # print(model_df.columns)

            print(f'Finished estimation for treatment: {treatment} in year: {year}')
            print([year, treatment, model_ate, ci])
            print(output_df.columns)
            new_df = pd.DataFrame([[year, treatment, model_ate, ci]], columns=output_df.columns)
            output_df = pd.concat([output_df, new_df], ignore_index=True)
            if output_path is not None:
                output_df.to_csv(output_path, index=False)
    return output_df

est = vim_estimator(datasets=datasets, years=years, treatment_names=treatments, outcome_col = 'crime_rate', output_path='vim_no_ci.csv')
print(est)

