# 加载路网信息
import networkx as nx
import numpy as np
import pandas as pd
import json
from shapely.geometry import Point, Polygon, MultiPolygon
import matplotlib.pyplot as plt
import random
import csv
import collections
import re
from collections import Counter
import math
from _collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder


def load_poi_feature(root):
    with open(root + 'grid_pois.json', 'r', encoding='utf-8') as file:
        grid_poi_features = json.load(file)

    poi_dict = {}
    for pois in grid_poi_features.values():
        for poi in pois:
            if poi not in poi_dict.keys():
                poi_dict[poi] = len(poi_dict)  # 从0开始

    region_features = np.zeros((len(grid_poi_features), len(poi_dict)))
    # 遍历每个区域的POI特征计数
    for region_id, poi_lists in grid_poi_features.items():
        # 遍历每个POI特征计数
        pois = poi_lists
        for poi in pois:
            region_features[int(region_id)][poi_dict[poi]] = 1

    return region_features


def load_poi_feature2(root):
    with open(root + 'grid_pois.json', 'r', encoding='utf-8') as file:
        grid_poi_features=json.load(file)

    poi_dict={}
    for pois in grid_poi_features.values():
        for poi in pois:
            if poi not in poi_dict.keys():
                poi_dict[poi]=len(poi_dict)+1 #从1开始

    region_features = {}
    max_len=0
    # 遍历每个区域的POI特征计数
    for region_id, poi_lists in grid_poi_features.items():
        region_feature = []  # 创建全零向量作为初始特征向量
        # 遍历每个POI特征计数
        pois=set(poi_lists)
        for poi in pois:
            region_feature.append(poi_dict[poi])
        region_features[int(region_id)] = region_feature
        max_len=max(max_len,len(region_feature))

    region_features_array = np.zeros(shape=[len(grid_poi_features.keys()), max_len])
    for id,feats in region_features.items():
        for fid,f in enumerate(feats):
            region_features_array[id][fid]=f
    return region_features_array,max_len


# 计算区域之间的相似度
def cal_grid_sim(region_features_array, dist_mat,num_clusters):
    scaler = StandardScaler()

    combined_features = np.hstack((dist_mat, region_features_array))
    combined_features_norm = scaler.fit_transform(combined_features)

    # 使用K均值聚类算法
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(combined_features_norm)


    # 边关系
    n = region_features_array.shape[0]
    ori = []
    dest = []
    pos_dest = []

    for i in range(n):
        for j in range(n):
            if i != j:
                ori.append(i)
                dest.append(j)

    # 遍历所有样本，为每个样本选择同一个类中的一个随机区域作为正例
    for i in dest:
        # 获取当前区域所属的聚类
        current_cluster = cluster_labels[i]

        # 找到与当前聚类相同的所有区域
        same_cluster_regions = np.where(cluster_labels == current_cluster)[0]

        # 从相同聚类的区域中选择一个随机区域
        random_region_in_cluster = np.random.choice(same_cluster_regions)
        # 将正例添加到列表中
        pos_dest.append(random_region_in_cluster)

    return ori, dest, pos_dest


def generate_G_from_H(H, variable_weight=False):
    """
    calculate G from hypgraph incidence matrix H
    :param H: hypergraph incidence matrix H
    :param variable_weight: whether the weight of hyperedge is variable
    :return: G
    """
    H = np.array(H)
    DV = np.sum(H, axis=1) + 1e-5
    DE = np.sum(H, axis=0) + 1e-5

    invDE = np.mat(np.diag(np.power(DE, -1)))
    DV2 = np.mat(np.diag(np.power(DV, -1)))
    H = np.mat(H)
    HT = H.T

    G = DV2 * H * invDE * HT * DV2
    return G


def load_poi_feature1(root):
    # 构建category-grid关系
    with open(root + 'grid_pois.json', 'r', encoding='utf-8') as file:
        grid_poi_features = json.load(file)

    poi_dict = {}
    for pois in grid_poi_features.values():
        for poi in pois:
            if poi not in poi_dict.keys():
                poi_dict[poi] = len(poi_dict) + 1  # 从1开始

    poi_gird_adj = np.zeros(shape=(len(poi_dict) + 1, len(grid_poi_features)))

    for grid, pois in grid_poi_features.items():
        grid = int(grid)
        select_poi = Counter(pois).items()

        for poi, num in select_poi:
            poi = poi_dict[poi]
            poi_gird_adj[poi][grid] += 1


    h_poi_grid = generate_G_from_H(poi_gird_adj)

    return h_poi_grid, h_poi_grid.shape[0]

def build_adj_matrix(pop_matrix):
    num_regions = len(pop_matrix)
    adj_matrix = np.zeros((num_regions, num_regions), dtype=int)

    for i in range(num_regions):
        for j in range(i+1, num_regions):
            if pop_matrix[i] == pop_matrix[j] and pop_matrix[i]!=-1 and pop_matrix[j]!=-1:
                adj_matrix[i][j] = 1
                adj_matrix[j][i] = 1  # 无向图，对称
    adj_matrix=adj_matrix+ np.eye(num_regions)
    return adj_matrix
# load_poi_feature('nyc/combined/')
# load_poi_feature1('nyc/combined/')