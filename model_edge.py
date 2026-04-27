# 超图
import logging
import math
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F

class PredictionLayer3(nn.Module):
    def __init__(self, embedding_dim, n_nodes):
        super(PredictionLayer3, self).__init__()
        self.n_nodes = n_nodes
        self.w = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, int(embedding_dim / 2)),
            nn.ReLU(),
            nn.Linear(int(embedding_dim / 2), n_nodes),
        )
        self.w1 = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, int(embedding_dim / 2)),
            nn.ReLU(),
            nn.Linear(int(embedding_dim / 2), n_nodes),
        )
        self.w2 = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, int(embedding_dim / 2)),
            nn.ReLU(),
            nn.Linear(int(embedding_dim / 2), 1),
        )
        self.relu = nn.ReLU()

    def forward(self, ori, dest):
        """
        return self.w(torch.cat(
            [ori.repeat([1, 1, self.n_nodes]).reshape([-1, self.n_nodes * self.n_nodes, ori.shape[-1]]),
             ori.repeat([1, self.n_nodes, 1])],
            dim=-1)).reshape([-1, self.n_nodes, self.n_nodes]) + self.w1(torch.cat(
            [dest.repeat([1, 1, self.n_nodes]).reshape([-1, self.n_nodes * self.n_nodes, dest.shape[-1]]),
             dest.repeat([1, self.n_nodes, 1])],
            dim=-1)).reshape([-1, self.n_nodes, self.n_nodes])+ self.w2(torch.cat(
            [ori.repeat([1, 1, self.n_nodes]).reshape([-1, self.n_nodes * self.n_nodes, ori.shape[-1]]),
             dest.repeat([1, self.n_nodes, 1])],
            dim=-1)).reshape([-1, self.n_nodes, self.n_nodes])

        return self.w2(torch.cat(
            [ori.repeat([1,1, self.n_nodes]).reshape([ori.shape[0],self.n_nodes * self.n_nodes,-1]),dest.repeat([1, self.n_nodes, 1])],
            dim=-1)).reshape([-1, self.n_nodes, self.n_nodes])+self.w(ori.repeat([1, self.n_nodes, 1])).reshape([-1, self.n_nodes , self.n_nodes])+ \
            self.w1(dest.repeat([1, self.n_nodes, 1])).reshape([-1, self.n_nodes, self.n_nodes]).transpose(2,1)

        """

        tmp = self.w2(torch.cat(
            [ori.repeat([1, 1, self.n_nodes]).reshape([ori.shape[0], self.n_nodes * self.n_nodes, -1]),
             dest.repeat([1, self.n_nodes, 1])],
            dim=-1)).reshape([-1, self.n_nodes, self.n_nodes]) + self.w(ori) + self.w1(dest).transpose(2, 1)

        final_tmp=self.relu(tmp)

        return final_tmp



class GradientReversalLayer(nn.Module):
    def __init__(self, weight=-1.0):
        super(GradientReversalLayer, self).__init__()
        self.weight = weight

    def forward(self, x):
        return x.view_as(x) * self.weight


class model_final(nn.Module):
    def __init__(self, n_nodes, batch_size, dropout,
                 lstm_hidden_dim, lstm_num_layers, hidden_dim,num_clusters,
                 h_poi_grid, poi_size, pop_mat,region_array,poi_maxlen,
                 device):
        super(model_final, self).__init__()

        self.n_nodes = n_nodes
        self.batch_size = batch_size
        self.device = device
        self.dropout = dropout
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.poi_embedding = nn.Embedding(num_embeddings=poi_size, embedding_dim=hidden_dim)
        nn.init.zeros_(self.poi_embedding.weight[0])

        self.h_poi_grid = torch.FloatTensor(h_poi_grid).to(device)  # 超图
        self.hg_w1 = nn.Parameter(torch.randn(hidden_dim, hidden_dim))

        self.pop_mat = self.symmetric_normalize(torch.FloatTensor(pop_mat).to(device))
        self.pg_w1 = nn.Parameter(torch.randn(hidden_dim, hidden_dim))

        self.region_array=region_array

        self.hour_emb = nn.Embedding(num_embeddings=24, embedding_dim=hidden_dim)

        self.origin_embedding = nn.Embedding(num_embeddings=n_nodes, embedding_dim=hidden_dim)
        self.destination_embedding = nn.Embedding(num_embeddings=n_nodes, embedding_dim=hidden_dim)
        self.grid_embedding = nn.Embedding(num_embeddings=n_nodes, embedding_dim=hidden_dim)

        self.w_linear11 = nn.Linear(self.hidden_dim, self.hidden_dim * self.hidden_dim)
        self.w_linear12 = nn.Linear(self.hidden_dim, self.hidden_dim * self.hidden_dim)
        self.w_linear21 = nn.Linear(self.hidden_dim, self.hidden_dim * self.hidden_dim)
        self.w_linear22 = nn.Linear(self.hidden_dim, self.hidden_dim * self.hidden_dim)

        self.w1 = nn.Parameter(torch.randn(5, hidden_dim, hidden_dim))
        self.w2 = nn.Parameter(torch.randn(5, hidden_dim, hidden_dim))

        self.fc = nn.Linear(hidden_dim, num_clusters)
        self.grl = GradientReversalLayer()

        self.dest_h_init = nn.Parameter(torch.randn(lstm_num_layers, batch_size * self.n_nodes, self.hidden_dim)).to(device)
        self.dest_c_init = nn.Parameter(torch.randn(lstm_num_layers, batch_size * self.n_nodes, self.hidden_dim)).to(device)
        self.dest_lstm = nn.LSTM(hidden_dim, lstm_hidden_dim, lstm_num_layers, batch_first=True)

        self.ori_h_init = nn.Parameter(torch.randn(lstm_num_layers, batch_size * self.n_nodes, self.hidden_dim)).to(device)
        self.ori_c_init = nn.Parameter(torch.randn(lstm_num_layers, batch_size * self.n_nodes, self.hidden_dim)).to(device)
        self.ori_lstm = nn.LSTM(hidden_dim, lstm_hidden_dim, lstm_num_layers, batch_first=True)

        self.predict_od_three = PredictionLayer3(hidden_dim, n_nodes).to(device)

        self.prelu = nn.PReLU()

        self.fuse=nn.Linear(poi_maxlen*hidden_dim,hidden_dim)
        self.w3 = nn.Linear(hidden_dim,1)
        self.w4 = nn.Linear(hidden_dim, hidden_dim)

        self.trans = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.bilinear_w1 = nn.Parameter(torch.randn(2 *hidden_dim, hidden_dim))
        self.bilinear_b1 = nn.Parameter(torch.zeros([1]))

    def symmetric_normalize(self, A):
        row_sum = torch.sum(A, dim=1)
        D = torch.diag(torch.where(row_sum > 0, torch.pow(row_sum, -0.5), torch.ones_like(row_sum)))
        A_norm = torch.mm(torch.mm(D, A), D)
        return A_norm

    def symmetric_normalize2(self, A):
        row_sum = torch.sum(A, dim=-1)
        epsilon = 1e-8  # 添加一个小的偏置值
        D = torch.diag_embed(torch.where(row_sum > 0, torch.pow(row_sum + epsilon, -0.5), torch.ones_like(row_sum)))
        A_norm = torch.matmul(torch.matmul(D, A), D.transpose(-1, -2))
        return A_norm

    def make_discriminator_bilinear1(self, _lo_emb, _gl_emb):
        emb_d1 = torch.matmul(_lo_emb, self.bilinear_w1)
        emb_d2 = torch.mul(emb_d1, _gl_emb)
        emb_d3 = torch.sum(emb_d2, 1, keepdim=True) + self.bilinear_b1
        return emb_d3

    def forward(self, x_batch, date_batch, ydate_batch,ori, dest, pos_dest):#input_region, output_region):#
        batch_size, seq_len, _, _, = x_batch.shape  # torch.Size([32, 5, 69, 69])

        poi_emb = F.normalize(self.poi_embedding.weight)
        poi_emb = torch.matmul(self.h_poi_grid, poi_emb)
        poi_emb = torch.matmul(poi_emb, self.hg_w1)

        # 根据区域属性信息计算时间周期模式
        hour_embed = self.hour_emb(date_batch[:, :, 2])
        yhour_embed = self.hour_emb(ydate_batch[:, :, 2])
        poi_emb_all = poi_emb.unsqueeze(0).repeat(batch_size, 1, 1)
        poi_attn = nn.Softmax(dim=-1)(torch.bmm(hour_embed, poi_emb_all.transpose(2, 1)))  # (batch_size,num_topics)
        grid_poi_embed = torch.bmm(poi_attn, poi_emb_all)  # (bs,s,hiddens_size)

        w1 = self.prelu(self.w_linear11(grid_poi_embed)).view(-1, seq_len, self.hidden_dim,
                                                              self.hidden_dim)  # self.meta_decoder1(grid_poi_embed).view(-1,seq_len,self.hidden_dim, self.hidden_dim)
        w_choose = nn.Sigmoid()(self.w_linear12(grid_poi_embed)).reshape(-1, seq_len, self.hidden_dim, self.hidden_dim)
        w1 = w_choose * w1 + (1 - w_choose) * self.w1  # .unsqueeze(0).unsqueeze(1).repeat(batch_size, seq_len, 1, 1)

        w2 = self.prelu(self.w_linear21(grid_poi_embed)).view(-1, seq_len, self.hidden_dim,
                                                              self.hidden_dim)  # self.meta_decoder2(grid_poi_embed).view(-1,seq_len,self.hidden_dim, self.hidden_dim)
        w_choose1 = nn.Sigmoid()(self.w_linear22(grid_poi_embed)).reshape(-1, seq_len, self.hidden_dim, self.hidden_dim)
        w2 = w_choose1 * w2 + (1 - w_choose1) * self.w2  # .unsqueeze(0).unsqueeze(1).repeat(batch_size, seq_len, 1, 1)

        pop_emb = F.normalize(self.grid_embedding.weight)
        pop_emb = torch.matmul(self.pop_mat, pop_emb)
        pop_emb = torch.matmul(pop_emb, self.pg_w1)

        ori_rep = F.normalize(self.origin_embedding.weight)
        dest_rep = F.normalize(self.destination_embedding.weight)

        same_dest_adj = torch.matmul(x_batch, x_batch.transpose(3, 2))  # 计算同终点矩阵
        eye_mat = torch.eye(self.n_nodes).to(self.device).unsqueeze(0).unsqueeze(1).repeat(batch_size, seq_len, 1, 1)
        same_dest_adj_norm = self.symmetric_normalize2(torch.mul(same_dest_adj, (1 - eye_mat))) + eye_mat

        # 得到起点表示
        ori_gcn_out1 = torch.einsum('bsnc,ch->bsnh', same_dest_adj_norm, ori_rep)
        ori_gcn_out2 = torch.einsum('bsnh,bshk->bsnk', ori_gcn_out1, w1)
        # ori_gcn_out2 = torch.einsum('bsnh,shk->bsnk', ori_gcn_out1, self.w1)

        # 终点之间的关联
        same_ori_adj = torch.matmul(x_batch.transpose(3, 2), x_batch)
        same_ori_adj_norm = self.symmetric_normalize2(torch.mul(same_ori_adj, (1 - eye_mat))) + eye_mat

        # 得到终点表示
        dest_gcn_out1 = torch.einsum('bsnc,ch->bsnh', same_ori_adj_norm, dest_rep)
        dest_gcn_out2 = torch.einsum('bsnh,bshk->bsnk', dest_gcn_out1, w2)
        # dest_gcn_out2 = torch.einsum('bsnh,shk->bsnk', dest_gcn_out1, self.w2)

        # 送入lstm [32,5,69,128] 得到每个批次的表示
        ori_lstm_input = ori_gcn_out2.permute(0, 2, 1, 3).reshape(batch_size * self.n_nodes, seq_len, self.hidden_dim)
        ori_lstm_out, _ = self.ori_lstm(ori_lstm_input, (self.ori_h_init, self.ori_c_init))
        ori_out = ori_lstm_out[:, -1, :].reshape(batch_size, self.n_nodes, self.lstm_hidden_dim)

        dest_lstm_input = dest_gcn_out2.permute(0, 2, 1, 3).reshape(batch_size * self.n_nodes, seq_len, self.hidden_dim)
        dest_lstm_out, _ = self.dest_lstm(dest_lstm_input, (self.dest_h_init, self.dest_c_init))
        dest_out = dest_lstm_out[:, -1, :].reshape(batch_size, self.n_nodes, self.lstm_hidden_dim)  # [bs,n,hs]


        #预测边无关0.008
        edge1 = torch.cat([torch.sigmoid(ori_out[:, ori]), torch.sigmoid(dest_out[:, dest])],dim=-1)
        edge2 = torch.cat([torch.sigmoid(ori_out[:, ori]), torch.sigmoid(dest_out[:, pos_dest])], dim=-1)
        origin= pop_emb[ori].unsqueeze(0).repeat(batch_size, 1, 1)
        real_predict = self.make_discriminator_bilinear1(edge1, origin)
        pos_predict = self.make_discriminator_bilinear1(edge2, origin)
        re_loss = nn.MSELoss()(real_predict,pos_predict)#(edge1+edge2,origin)

        reversed_dest_out = self.grl(dest_out)

        ori_attn = nn.Sigmoid()(self.w3(pop_emb))  # self.prelu(self.w3(pop_emb))
        ori_out = ori_attn * ori_out * self.prelu(self.w4(pop_emb)).unsqueeze(0) + (1 - ori_attn) * ori_out

        # pred = self.predict_od_three(ori_out,dest_out)
        pred = self.predict_od_three(ori_out, reversed_dest_out)

        return pred.squeeze(-1).unsqueeze(dim=1), re_loss.mean()
