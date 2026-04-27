# 划分数据train valid test
# 前70天训练 10天验证 10天验证
import time
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import torch
import os
from scipy.spatial import distance
import datetime


class Input(object):
    def __init__(self, root_dir):
        self.root_dir = root_dir  # 文件目录
        self.train_day = 70  # 2019-01-01T00:00:00Z
        self.val_day = 10
        self.test_day = 10
        self.day_cycle = 86400  # 一天86400s
        self.obs_len = 5  # 前5个时刻的信息预测下一个时刻的信息
        self.pred_len = 1

    def get_feats(self, data, date, hour, weekday, weekend, is_weekday):
        x, y, xd, yd = [], [], [], []
        for i in range(self.obs_len, data.shape[0] - self.pred_len):
            """
            close_data = data[i - self.obs_len: i] 
            if is_weekday[i]:
                his_data = weekday[hour[i]]
            else:
                his_data = weekend[hour[i]]

            his_data = np.expand_dims(his_data, axis=0)
            xdata = np.concatenate((close_data, his_data), axis=0)
            # xdata = np.concatenate((his_data,close_data), axis=0)
            """
            x.append(data[i - self.obs_len: i])#xdata
            y.append(data[i: i + self.pred_len])
            xd.append(date[i - self.obs_len: i])
            yd.append(date[i: i + self.pred_len])
        return x, y, xd, yd

    def split_train_val_test(self):
        dataset = self.load_data()  # 读取所有数据
        time_dividing_point =np.load(self.root_dir+"/time_points.npy")

        # 根据位置id匹配时间戳，并计算日期、月份和小时
        def get_datetime_from_id(data, time_dividing_point):
            datetime_info = []
            all_hour = []
            is_weekday = []
            for id, d in enumerate(data):
                timestamp = time_dividing_point[id]
                dt = datetime.datetime.fromtimestamp(timestamp)
                month = dt.month
                day = dt.day
                hour = dt.hour
                #datetime_info.append([month - 1, day - 1, hour])
                all_hour.append(hour)
                w = dt.weekday()
                if w < 5:
                    datetime_info.append([1, day - 1, hour])
                    is_weekday.append(1)
                else:
                    datetime_info.append([0, day - 1, hour])
                    is_weekday.append(0)
            return datetime_info, all_hour, is_weekday

        def calculate_hourly_mean(data):
            hourly_mean = []
            for hour_data in data:
                if len(hour_data) == 0:
                    hourly_mean.append(0)
                else:
                    hour_mean = np.mean(np.array(hour_data), axis=0)
                    hourly_mean.append(hour_mean)
            return hourly_mean

        # 根据位置id匹配时间戳，并计算日期、月份和小时
        def get_datetime_from_id1(data, time_dividing_point, train_end_id):
            weekday = [[] for i in range(24)]
            weekend = [[] for i in range(24)]
            for id, d in enumerate(data):
                timestamp = time_dividing_point[id]
                dt = datetime.datetime.fromtimestamp(timestamp)
                month = dt.month
                day = dt.day
                hour = dt.hour
                w = dt.weekday()
                if w < 5:
                    weekday[hour].append(d)
                else:
                    weekend[hour].append(d)
                if id >= train_end_id:
                    break
            weekend = calculate_hourly_mean(weekend)
            weekday = calculate_hourly_mean(weekday)
            return weekday, weekend

        datetime_info, all_hour, is_weekday = get_datetime_from_id(dataset['od'], time_dividing_point)

        # 划分train_valid_test
        train_end_id = int(self.day_cycle * self.train_day / 3600) + 1  # [0,train_end_id] 0-1680
        val_end_id = train_end_id + int(self.day_cycle * self.val_day / 3600)  # [train_end_id+1,val_end_id] 1681-1920

        train_data = dataset['od'][:train_end_id]
        train_date = datetime_info[:train_end_id]
        train_hour = all_hour[:train_end_id]
        train_is_weekday = is_weekday[:train_end_id]

        val_data = dataset['od'][train_end_id:val_end_id]
        val_date = datetime_info[train_end_id:val_end_id]
        val_hour = all_hour[train_end_id:val_end_id]
        val_is_weekday = is_weekday[train_end_id:val_end_id]

        test_data = dataset['od'][val_end_id:]
        test_date = datetime_info[val_end_id:]
        test_hour = all_hour[val_end_id:]
        test_is_weekday = is_weekday[val_end_id:]

        weekday, weekend = get_datetime_from_id1(dataset['od'], time_dividing_point, train_end_id)

        x_train, y_train, xd_train, yd_train = self.get_feats(train_data, train_date, train_hour, weekday, weekend,
                                                              train_is_weekday)
        x_val, y_val, xd_val, yd_val = self.get_feats(val_data, val_date, val_hour, weekday, weekend, val_is_weekday)
        x_test, y_test, xd_test, yd_test = self.get_feats(test_data, test_date, test_hour, weekday, weekend,
                                                          test_is_weekday)

        return x_train, y_train, xd_train, yd_train, x_val, y_val, xd_val, yd_val, x_test, y_test, xd_test, yd_test, dataset['adj'],dataset['rel'],dataset['pop']

    def load_data(self):
        # 读取文件
        rel_matrix = self.load_rel_matrix(self.root_dir + "/rel_matrix.npy")
        adj_matrix = self.load_adj_matrix(self.root_dir + "/adj_matrix.npy")
        od_matrix = self.load_od_matrix(self.root_dir + "/od_matrix.npy")
        pop_matrix = self.load_pop_matrix(self.root_dir + "/nyc_population_label_5.npy")

        dataset = dict()
        dataset['od'] = od_matrix
        dataset['adj'] = adj_matrix
        dataset['rel'] = rel_matrix
        dataset['pop'] = pop_matrix

        return dataset

    def load_adj_matrix(self, file):
        # 加载邻接矩阵文件 是否归一化
        adj_matrix = np.load(file)
        self.num_nodes = adj_matrix.shape[0]  # 69
        adj_matrix = adj_matrix + np.eye(self.num_nodes)
        return adj_matrix

    def load_rel_matrix(self, file):
        # 加载距离矩阵文件
        rel_matrix = np.load(file)
        return rel_matrix

    def load_od_matrix(self, file):
        # 加载od_matrix文件 #(time,num_nodes,num_nodes)
        od_matrix = np.load(file)
        return od_matrix

    def load_pop_matrix(self, file):
        # 加载pop_matrix文件 #[label]
        pop_matrix = np.load(file)
        return pop_matrix

class OD_Dataset(Dataset):
    def __init__(self, input, output, date, ydate, mode):
        self.input = input
        self.output = output
        self.date = date
        self.ydate = ydate
        self.obs_len = 5
        self.mode = mode
        self.train_day = 70  # 2019-01-01T00:00:00Z
        self.val_day = 10
        self.test_day = 10
        self.day_cycle = 86400  # 一天86400s
        self.train_len = int(self.day_cycle * self.train_day / 3600)  # [0,train_end_id] 0-1680
        self.train_valid_len = self.train_len + int(
            self.day_cycle * self.val_day / 3600)  # [train_end_id+1,val_end_id] 1681-1920

    def __getitem__(self, index):
        x = torch.tensor(self.input[index], dtype=torch.float)
        y = torch.tensor(self.output[index], dtype=torch.float)
        date = torch.tensor(self.date[index], dtype=torch.long)
        ydate = torch.tensor(self.ydate[index], dtype=torch.long)
        return x, y, date, ydate

    def __len__(self):
        return len(self.input) - self.obs_len

#Input("final_nyc19").split_train_val_test()