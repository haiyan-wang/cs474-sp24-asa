import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shapely
import fiona
import pyproj
import os
import geopandas as gpd
from geopandas.tools import sjoin

# Function to read data from a csv file
def read_data(file_path):
    data = pd.read_csv(file_path)
    return data

# Function to read data from a geojson file
def read_GeoData(file_path):
    gdf = gpd.read_file(file_path)
    return gdf

# Function to label coordinates with regions
def map_coords_to_regions(coords_path, regions_path, regions_labels_col):
    #Read input data
    coords_df = read_GeoData(coords_path)
    regions_gdf = read_GeoData(regions_path)

    print(coords_df.head())

    ### reference https://gis.stackexchange.com/questions/208546/check-if-a-point-falls-within-a-multipolygon-with-python
    # point = geopandas.GeoDataFrame.from_file('points.shp') 
    # poly  = geopandas.GeoDataFrame.from_file('multipol.shp')
    # from geopandas.tools import sjoin
    # pointInPolys = sjoin(point, poly, how='left')
    # grouped = pointInPolys.groupby('index_right')
    # list(grouped)
    # [(0.0,      geometry                               id_left  index_right id_right  

    # 1  POINT (-0.58898847631242 0.17797695262484)       None      0.0        1.0 
    # 3  POINT (0.4993597951344431 -0.06017925736235585)  None      0.0        1.0
    # 5  POINT (-0.3764404609475033 -0.4750320102432779)  None      0.0        1.0 
    # 6  POINT (-0.3098591549295775 -0.6312419974391805)  None      0.0        1.0 ]
    # print grouped.groups
    # {0.0: [1, 3, 5, 6]} 

    ### reference https://stackoverflow.com/questions/76814787/how-can-i-classify-points-under-sub-regions-on-a-map-in-geopandas
    # region = gpd.read_file(r"/home/bera/Desktop/GIStest/regions.geojson")
    # # region.head(1)
    # #    id Region                                           geometry
    # # 0  15      A  POLYGON ((481571.645 7195961.743, 487345.148 7..

    # point = gpd.read_file(r"/home/bera/Desktop/GIStest/regionpoints.geojson")

    # # point.head()
    # #    id                        geometry
    # # 0   0  POINT (529586.940 7163711.300)
    # # 1   1  POINT (505472.742 7192060.117)
    # # 2   2  POINT (493737.417 7209323.959)
    # # 3   3  POINT (489694.110 7172779.451)
    # # 4   4  POINT (540742.212 7170046.145)

    # #I only want to join the Region column to the points
    # sj = gpd.sjoin(left_df=point, right_df=region[["Region", "geometry"]], how="left", predicate="intersects")
    # sj = sj.drop(columns=["index_right"])

    # #sj.head()
    # #    id                        geometry Region
    # # 0   0  POINT (529586.940 7163711.300)    NaN
    # # 1   1  POINT (505472.742 7192060.117)      D
    # # 2   2  POINT (493737.417 7209323.959)    NaN
    # # 3   3  POINT (489694.110 7172779.451)      B
    # # 4   4  POINT (540742.212 7170046.145)    NaN

    # #Not all points are within a Region, they get NaN:



def main():
    # for dirname, _, filenames in os.walk('./data/Chicago/City Shapefiles'):
    #     for filename in filenames:
    #         print(os.path.join(dirname, filename).replace("\\","/"))

    #Chicago file paths
    chicago_pol_dists_path = './data/Chicago/City Shapefiles/Boundaries - Police Districts.geojson'
    chicago_pol_sentiment_path = './data/Chicago/Targets/PoliceSentiment.csv'
    chicago_crime_data_path = './data/Chicago/Targets/Chicago_Crime_Data_2001_pres.csv'
    chicago_bus_stops_path= './data/Chicago/Transportation/BusStation_loc/CTA_BusStops.shp'

    #Preprocessing sentiment districts
    chicago_pol_sentiment_df = read_data(chicago_pol_sentiment_path)
    chicago_pol_sentiment_df = chicago_pol_sentiment_df.dropna(subset=['DISTRICT'])
    chicago_pol_sentiment_df = chicago_pol_sentiment_df.astype({'DISTRICT': 'int32'})


    map_coords_to_regions(chicago_bus_stops_path, chicago_pol_dists_path, 'dist_num')

    chicago_pol_dists_gdf = read_GeoData(chicago_pol_dists_path)


if __name__ == "__main__":
    main()

