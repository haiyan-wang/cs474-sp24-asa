import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shapely
import fiona
import pyproj
import os
import geopandas as gpd
from geopandas.tools import sjoin
from shapely.geometry import Point
from collections import Counter, OrderedDict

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

    #TODO: Rewrite this function to use actual police district numbers, maybe use geopandas sjoin
    # Assign an ID to each region
    regions_gdf['region_id'] = range(len(regions_gdf))

    # Create a new column in the points dataframe to store the polygon ID
    coords_df['region_id'] = None

    # Iterate over each point and check which polygon it belongs to
    for idx, point in coords_df.iterrows():
        for poly_idx, polygon in regions_gdf.iterrows():
            if point.geometry.within(polygon.geometry):
                coords_df.at[idx, 'region_id'] = polygon.region_id
                break
    # TODO: Look into why so many bus stops assigned to NONE

    return coords_df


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

    
    mapped_df = map_coords_to_regions(chicago_bus_stops_path, chicago_pol_dists_path, 'dist_num')

    chicago_pol_dists_gdf = read_GeoData(chicago_pol_dists_path)

    bus_stop_dict = dict(list(OrderedDict(Counter(mapped_df['region_id']).items()).items()))
    sentiment_dict = dict(chicago_pol_sentiment_df.groupby('DISTRICT')['SAFETY'].mean())

    bus_sentiment_dict = []
    for i in range(26):
        n_bus = 0
        sentiment = 0
        if i in bus_stop_dict:
            n_bus = bus_stop_dict[i]
        if i in sentiment_dict:
            sentiment = sentiment_dict[i]
        bus_sentiment_dict.append((i, n_bus, sentiment))

    bus_sentiment_df = pd.DataFrame(bus_sentiment_dict, columns=['District', 'Num Bus Stop', 'Police Sentiment'])

    # Plot scatter plot
    plt.scatter(bus_sentiment_df['Num Bus Stop'], bus_sentiment_df['Police Sentiment'])
    plt.xlabel('Num Bus Stop')
    plt.ylabel('Police Sentiment')
    plt.title('Scatter Plot of Num Bus Stop vs Police Sentiment')
    plt.grid(True)
    plt.show()

    # Compute correlation
    correlation = bus_sentiment_df['Num Bus Stop'].corr(bus_sentiment_df['Police Sentiment'])
    print(f"Correlation between Num Bus Stop and Police Sentiment: {correlation}")

if __name__ == "__main__":
    main()

