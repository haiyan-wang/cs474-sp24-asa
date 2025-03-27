import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pymalts
from sklearn.cluster import DBSCAN
import math
# import pacmap
# from collections import Counter, OrderedDict
# from econml.dml import CausalForestDML

from functools import reduce
sns.set_theme()
np.random.seed(42)

def malts_estimator(datasets, years, treatment_names, outcome_col, match_other_treatments = False, excluded_quantiles = 0.0, diameter_thresholds = None, bootstrap_samples = 200, confidence_level=0.95, output_path = None, pickle_models_path = None):
    """
    Generates ATEs and confidence intervals for each treatment in each dataset. 

    datasets: list of dataframes to run MALTS on
    years: list of years corresponding to datasets
    treatment_names: list of treatment column names
    outcome_col: Name of column containing the outcome
    match_other_treatments: Whether to use other treatments as covariates to match on -- can potentially help control for correlated treatments
    excluded_quantiles: float in [0,1). Units are considered treated 
                        if they have a level of treatment above the .5+EQ quantile and control below the .5-EQ quantile
                        Other units are excluded.
    diameter_thresholds: dict or float in [0,1)
                        If a dict is passed, this is interpretated as maximum match group diameters for each treatment. 
                        If a float is passed, the widest diameter_thresholds share of all match groups are dropped.
                        If not specified, no pruning is applied
    output_path: File path to sace results dataframe. Recommended for large runs.

    Returns:
    ate_df: dataframe of ATEs for each treatment in each year, indexed by year
    ci_df: dataframe of confidence intervals for each treatment in each year, indexed by treatment
    """
    output_df = pd.DataFrame(columns = ['year', 'treatment', 'ate', 'ci'])
    for df, year in zip(datasets, years):
        for treatment in treatment_names:
            ## Preprocessing and running MALTS
            treatment_df = df.copy(deep=True)
            if not match_other_treatments:
                drop_columns = [col for col in treatment_names if col != treatment]
                treatment_df.drop(columns=drop_columns, inplace=True)
            
            # Binarize treatment
            treatment_df['treated'] = (treatment_df[treatment]> np.median(treatment_df[treatment]))
            if excluded_quantiles > 0:
                quantile_lower = np.quantile(treatment_df[treatment], .5-excluded_quantiles)
                quantile_upper = np.quantile(treatment_df[treatment], .5+excluded_quantiles)
                treatment_df = treatment_df[(treatment_df[treatment]<=quantile_lower)|(treatment_df[treatment]>=quantile_upper)]
            treatment_df.drop(columns = [treatment, 'census_tract'], inplace=True)
            # print(treatment_df['treated'].value_counts())
            # print(treatment_df)
            malts_fitted = pymalts.malts_mf(outcome=outcome_col, treatment='treated', k_tr=15, k_est = 25, data=treatment_df, output_format='full')
            malts_df = malts_fitted.CATE_df
            print(malts_df)
            print(malts_fitted.MG_matrix)

            # Grabbing useful columns
            cate_df = malts_df[['CATE', 'avg.CATE', 'std.CATE', 'avg.Diameter']]
            cate_df.rename(columns={'avg.Diameter': 'avg.Diam'}, inplace=True)

            # Cutting data based on diameter threshold
            if diameter_thresholds is not None:
                if isinstance(diameter_thresholds, dict):
                    diameter_threshold = diameter_thresholds[treatment]        
                else:
                    diameter_threshold = np.quantile(boot_cate_df['avg.Diam'], q=diameter_thresholds)
                cate_df = cate_df.loc[cate_df['avg.Diam']<diameter_threshold]

            # computing ATE and confidence interval
            ATE = cate_df['avg.CATE'].mean()

            if bootstrap_samples > 0:
                bootstrap_ates = np.zeros(bootstrap_samples)
                for _ in range(bootstrap_samples):
                    boot_set = treatment_df.sample(n=len(treatment_df), replace=True)
                    boot_malts = pymalts.malts_mf(outcome=outcome_col, treatment='treated', data=boot_set, output_format='full')

                    boot_cate_df = boot_malts.CATE_df[['CATE', 'avg.CATE', 'std.CATE', 'avg.Diameter']]
                    boot_cate_df.rename(columns={'avg.Diameter': 'avg.Diam'}, inplace=True)

                    # Cutting data based on diameter threshold
                    if diameter_thresholds is not None:
                        if isinstance(diameter_thresholds, dict):
                            diameter_threshold = diameter_thresholds[treatment]
                            
                        else:
                            diameter_threshold = np.quantile(boot_cate_df['avg.Diam'], q=diameter_thresholds)
                        
                        boot_cate_df = boot_cate_df.loc[boot_cate_df['avg.Diam']<diameter_threshold]

                    # computing ATE and confidence interval
                    bootstrap_ates[_] = boot_cate_df['avg.CATE'].mean()
                ci = np.quantile(bootstrap_ates, q = [(1-confidence_level)/2,(1+confidence_level)/2])
            else: 
                ci=np.nan
            print(f'Finished estimation for treatment: {treatment} in year: {year}')
            print([year, treatment, ATE, ci])
            print(output_df.columns)
            new_df = pd.DataFrame([year, treatment, ATE, ci], columns=output_df.columns)
            output_df = pd.concat([output_df, new_df], ignore_index=True)
            if output_path is not None:
                output_df.to_csv(output_path, index=False)
    return output_df

years = [2012, 2017, 2022]
DATA_PATH = '../New York City/processed_data/'

# Will have one DF for each year
datasets = []

# List of treatment names
treatments = ['numfloors_nanmean', 'bus_stops', 'affordable_housing', 'subway_stations', 'vacant_buildings' , 'public_schools']

treatment_data = pd.read_csv(f'{DATA_PATH}features/combined_features.csv')
for i, year in zip(range(3), years):
    new_crime = pd.read_csv(f'{DATA_PATH}crime/crime{year-2000}_tractlevel.csv', usecols=['crime_rate', 'tract_id'])
    new_crime = new_crime.rename({'tract_id': 'census_tract'}, axis=1)
    
    new_demographics = pd.read_csv(f'{DATA_PATH}/demographics/demographics_{year}p_scaled.csv')
    new_demographics = new_demographics.rename({'tract_id': 'census_tract'}, axis=1)
    
    new_buildings = pd.read_csv(f'{DATA_PATH}/features/pluto_{year}.csv')
    
    new_treatments = treatment_data[treatment_data['year'] == year]

    data_list = [new_crime, new_demographics, new_buildings, new_treatments]
    
    new_data = reduce(lambda x, y: pd.merge(x, y, how = 'inner', on =['census_tract']).fillna(0), data_list)
    new_data.drop('year', axis=1, inplace=True)
    datasets.append(new_data)

malts_estimator(datasets=datasets, years=years, treatment_names = treatments, bootstrap_samples=0, outcome_col = 'crime_rate').to_csv()

