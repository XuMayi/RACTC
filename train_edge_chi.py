from load_data_chi import Input, OD_Dataset
from torch.utils.data import DataLoader
import argparse
import torch
from torch import nn
import numpy as np
import random
from model_edge import model_final
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time
import sys
from loguru import logger
from utils_edge import load_poi_feature1, load_poi_feature, cal_grid_sim,build_adj_matrix,load_poi_feature2
import itertools


# 3090_2 卡1
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="A seed for reproducible training.")
    parser.add_argument("--batch_sz", type=int, default=32, help="Batch size.")
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Initial learning rate to use.")
    parser.add_argument("--num_train_epochs", type=int, default=200, help="Total number of training epochs to perform.")
    parser.add_argument("--hidden_sz", type=int, default=128, help='Dimensions of the messages')
    parser.add_argument("--num_nodes", type=int, default=61, help='Numbers of the grid')
    parser.add_argument("--num_clusters", type=int, default=10, help='Numbers of the clusters')
    parser.add_argument("--a", type=float, default=1, help='Weight factor')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    print(args)
    config = vars(args)

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    local_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    logger.remove()
    logger.add(sys.stderr)
    logger.add(f'res/chi/edge/para_k/my_{local_time}.log')
    #logger.add(f'res/chi/bbpg/para/25/my_{local_time}.log') #参数实验
    logger.info(config)

    x_train, y_train, xd_train, yd_train, \
    x_val, y_val, xd_val, yd_val, \
    x_test, y_test, xd_test, yd_test, \
    adj_mat, rel_mat,pop_mat = Input("final_chi20").split_train_val_test()

    train_od_dataset = OD_Dataset(x_train, y_train, xd_train, yd_train, mode="train")
    train_dataloader = DataLoader(train_od_dataset, batch_size=args.batch_sz, shuffle=True, drop_last=True)

    val_od_dataset = OD_Dataset(x_val, y_val, xd_val, yd_val, mode="valid")
    val_dataloader = DataLoader(val_od_dataset, batch_size=args.batch_sz, drop_last=True)

    test_od_dataset = OD_Dataset(x_test, y_test, xd_test, yd_test, mode="test")
    test_dataloader = DataLoader(test_od_dataset, batch_size=args.batch_sz, drop_last=True)

    h_poi_grid, poi_size = load_poi_feature1('final_chi20/combined/')
    region_features = load_poi_feature('final_chi20/combined/')
    pop_mat = build_adj_matrix(pop_mat)
    region_array,poi_maxlen=load_poi_feature2('final_chi20/combined/')

    ori, dest, pos_dest = cal_grid_sim(region_features, rel_mat, args.num_clusters)  # 边关系
    #input_region, output_region= cal_grid_sim(region_features,rel_mat,args.num_clusters)  #点关系


    model = model_final(n_nodes=args.num_nodes, batch_size=args.batch_sz, dropout=args.dropout,
                     lstm_hidden_dim=args.hidden_sz, lstm_num_layers=1, hidden_dim=args.hidden_sz,num_clusters=args.num_clusters,
                     h_poi_grid=h_poi_grid, poi_size=poi_size,pop_mat=pop_mat,region_array=region_array,poi_maxlen=poi_maxlen,
                     device=device).to(device)

    loss_func = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    # train loop
    best_epoch = 0.
    best_mae = 999
    best_loss = 999
    for epoch in range(args.num_train_epochs):
        print('#' * 80)
        logger.info('#' * 80)
        epoch_loss = []
        model.train()

        for batch_idx, (x_batch, y_batch, date_batch, ydate_batch) in enumerate(train_dataloader):
            optimizer.zero_grad()
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            date_batch = date_batch.to(device)
            ydate_batch = ydate_batch.to(device)

            predict, loss_re = model(x_batch, date_batch, ydate_batch, ori, dest,
                                     pos_dest)  # input_region, output_region)#
            loss = loss_func(predict, y_batch) + args.a * loss_re
            # print(loss-loss_re,loss_re)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        print("Epoch: {:04d}, Loss: {:02.4f} ".format(epoch, np.mean(epoch_loss)))
        logger.info("Epoch: {:04d}, Loss: {:02.4f} ".format(epoch, np.mean(epoch_loss)))

        # valid
        val_epoch_loss = []
        model.eval()
        val_label, val_prediction = [], []
        with torch.no_grad():
            for batch_idx, (x_batch, y_batch, date_batch, ydate_batch) in enumerate(val_dataloader):
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                date_batch = date_batch.to(device)
                ydate_batch = ydate_batch.to(device)

                val_predict, loss_re = model(x_batch, date_batch, ydate_batch, ori, dest,
                                             pos_dest)  # input_region, output_region)#
                val_loss = loss_func(val_predict, y_batch) + args.a * loss_re
                val_prediction.append(val_predict.cpu().numpy())
                val_label.append(y_batch.cpu().numpy())
                val_epoch_loss.append(val_loss.item())

            val_stacked_prediction = np.stack(val_prediction)
            val_stacked_prediction[val_stacked_prediction < 0] = 0
            val_stacked_label = np.stack(val_label)
            val_reshaped_prediction = val_stacked_prediction.reshape(-1)
            val_reshaped_label = val_stacked_label.reshape(-1)
            val_mse = mean_squared_error(val_reshaped_prediction, val_reshaped_label)
            val_rmse = np.sqrt(val_mse)
            val_mae = mean_absolute_error(val_reshaped_prediction, val_reshaped_label)
            val_pcc = np.corrcoef(val_reshaped_prediction, val_reshaped_label)[0][1]
            val_smape = np.mean(2 * np.abs(val_reshaped_prediction - val_reshaped_label) / (
                    np.abs(val_reshaped_prediction) + np.abs(val_reshaped_label) + 1))
        print(
            "Valid Epoch: {:04d}, Loss: {:02.4f}, rmse: {:02.4f}, mae: {:02.4f}, pcc: {:02.4f}, smape: {:02.4f},".format(
                epoch, np.mean(val_epoch_loss), val_rmse, val_mae, val_pcc, val_smape))
        logger.info(
            "Valid Epoch: {:04d}, Loss: {:02.4f}, rmse: {:02.4f}, mae: {:02.4f}, pcc: {:02.4f}, smape: {:02.4f},".format(
                epoch, np.mean(val_epoch_loss), val_rmse, val_mae, val_pcc, val_smape))

        if np.mean(val_epoch_loss) < best_loss:
            best_epoch = epoch
            best_loss = np.mean(val_epoch_loss)
            print("new best model with loss")
            logger.info("new best model with loss")

        # test
        test_epoch_loss = []
        model.eval()
        test_label, test_prediction = [], []
        with torch.no_grad():
            for batch_idx, (x_batch, y_batch, date_batch, ydate_batch) in enumerate(test_dataloader):
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                date_batch = date_batch.to(device)
                ydate_batch = ydate_batch.to(device)

                test_predict, loss_re = model(x_batch, date_batch, ydate_batch, ori, dest,
                                              pos_dest)  # input_region, output_region)#
                test_loss = loss_func(test_predict, y_batch) + args.a * loss_re

                test_prediction.append(test_predict.cpu().numpy())
                test_label.append(y_batch.cpu().numpy())
                test_epoch_loss.append(test_loss.item())

            test_stacked_prediction = np.stack(test_prediction)
            test_stacked_prediction[test_stacked_prediction < 0] = 0
            test_stacked_label = np.stack(test_label)
            test_reshaped_prediction = test_stacked_prediction.reshape(-1)
            test_reshaped_label = test_stacked_label.reshape(-1)
            test_mse = mean_squared_error(test_reshaped_prediction, test_reshaped_label)
            test_rmse = np.sqrt(test_mse)
            test_mae = mean_absolute_error(test_reshaped_prediction, test_reshaped_label)
            test_pcc = np.corrcoef(test_reshaped_prediction, test_reshaped_label)[0][1]
            test_smape = np.mean(2 * np.abs(test_reshaped_prediction - test_reshaped_label) / (
                    np.abs(test_reshaped_prediction) + np.abs(test_reshaped_label) + 1))
        print(
            "Test Epoch: {:04d}, Loss: {:02.4f}, rmse: {:02.4f}, mae: {:02.4f}, pcc: {:02.4f}, smape: {:02.4f},".format(
                epoch, np.mean(test_epoch_loss), test_rmse, test_mae, test_pcc, test_smape))
        logger.info(
            "Test Epoch: {:04d}, Loss: {:02.4f}, rmse: {:02.4f}, mae: {:02.4f}, pcc: {:02.4f}, smape: {:02.4f},".format(
                epoch, np.mean(test_epoch_loss), test_rmse, test_mae, test_pcc, test_smape))

    print("best epoch: ", best_epoch)
    logger.info("best epoch: {:04d}".format(best_epoch))
