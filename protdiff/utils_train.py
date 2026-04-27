import numpy as np
import pandas as pd
import os

from torch.utils.data import Dataset

import torch
import joblib
import datetime


class TabularDataset(Dataset):
    def __init__(self, X_num, X_cat):
        self.X_num = X_num
        self.X_cat = X_cat

    def __getitem__(self, index):
        this_num = self.X_num[index]
        this_cat = self.X_cat[index]

        sample = (this_num, this_cat)

        return sample

    def __len__(self):
        return self.X_num.shape[0]
    
class ProtDiffDataset(Dataset):
    def __init__(self, data_dir, isTrain=True):
        self.data_dir = data_dir
        self.isTrain = isTrain

        df_prot_train = pd.read_csv(os.path.join(data_dir, 'prot_train.csv'), header=0)
        df_prot_test = pd.read_csv(os.path.join(data_dir, 'prot_test.csv'), header=0)
        df_cond_train = pd.read_csv(os.path.join(data_dir, 'clin_train.csv'), header=0)
        df_cond_test = pd.read_csv(os.path.join(data_dir, 'clin_test.csv'), header=0)

        X_prot_train = df_prot_train.drop(columns=['eid']).to_numpy()
        X_prot_test = df_prot_test.drop(columns=['eid']).to_numpy()
        X_cond_train = df_cond_train.drop(columns=['eid']).to_numpy()
        X_cond_test = df_cond_test.drop(columns=['eid']).to_numpy()

        self.prot_names = df_prot_train.columns.difference(['eid'])
        self.cond_names = df_cond_train.columns.difference(['eid'])
        self.prot_test = df_prot_test.drop(columns=['eid'])
        self.d_target = len(self.prot_names)
        self.d_cond = len(self.cond_names)
        self.prot_scaler = joblib.load(os.path.join(data_dir, 'scaler', 'prot_scaler.pkl'))
        self.cond_scaler = joblib.load(os.path.join(data_dir, 'scaler', 'clin_scaler.pkl'))

        if isTrain:
            self.X_target = torch.tensor(X_prot_train).float()
            self.Cond = torch.tensor(X_cond_train).float()
        else:
            self.X_target = torch.tensor(X_prot_test).float()
            self.Cond = torch.tensor(X_cond_test).float()

    def __getitem__(self, index):
        return self.X_target[index], self.Cond[index]

    def __len__(self):
        return self.X_target.shape[0]


def update_ema(target_params, source_params, rate=0.999):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.
    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for target, source in zip(target_params, source_params):
        target.detach().mul_(rate).add_(source.detach(), alpha=1 - rate)

