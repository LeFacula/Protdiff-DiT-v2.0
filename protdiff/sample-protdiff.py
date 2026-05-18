import glob
import json
import os
import pickle
import random

import os
import pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = '6'
import torch
import sys
project_root = os.path.dirname(os.getcwd())  # 因为 notebook 在 protdiff/ 目录下
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import argparse

import numpy as np
# from protdiff.modules.main_modules import UniModMLP_CFG
# from protdiff.modules.main_modules import Model
from protdiff.modules.main_modules_dit_3 import ProteinDiT_CFG
from protdiff.modules.main_modules_dit_3 import Model
from protdiff.models.unified_ctime_diffusion import ConditionalProtDiff
from protdiff.trainer import Trainer
import src

from tqdm import tqdm

from torch.utils.data import DataLoader
import warnings

import wandb
import datetime

from copy import deepcopy

from utils_train import ProtDiffDataset

fold_ = 'fold-5'

parser = argparse.ArgumentParser(description='Sampling of ProtDiff')
parser.add_argument('--method', type=str, default='protdiff', help='Currently we only release our model TabDiff. Baselines will be released soon.')
parser.add_argument('--gpu', type=int, default=0, help='GPU index')
parser.add_argument('--exp_name', type=str, default='train-fold-5-20260111-1733', help='Experiment name, used to name log directories and the wandb run name')
parser.add_argument('--deterministic', action='store_true', help='Whether to make the entire process deterministic, i.e., fix global random seeds')
parser.add_argument('--ema_model', type=bool, default=True, help='use ema model or not')

args = parser.parse_args([])

if args.gpu != -1 and torch.cuda.is_available():
    args.device = f'cuda:{args.gpu}'
else:
    args.device = 'cpu'


device = args.device

## Disable scientific numerical format
np.set_printoptions(suppress=True)
torch.set_printoptions(sci_mode=False)

## Set experiment name
exp_name = args.exp_name

## Load configs
# curr_dir = os.path.dirname(os.path.abspath(__file__))
curr_dir = os.getcwd()
config_path = f'../ckpt/{exp_name}/config.pkl'
ckpt_path_ema = glob.glob(os.path.join(f"../ckpt/{exp_name}", f"best_ema_model_*"))[0]
ckpt_path_non_ema = glob.glob(os.path.join(f"../ckpt/{exp_name}", f"best_model_*"))[0]
ckpt_path = ckpt_path_ema if args.ema_model else ckpt_path_non_ema

with open(config_path, 'rb') as f:
    config = pickle.load(f)

d_target = config['unimodmlp_params']['d_target']
d_cond = config['unimodmlp_params']['d_cond']
result_save_path = config['result_save_path']
batch_size = 5000 # config['sample']['batch_size']
config['diffusion_params']['num_timesteps'] = 50

data_dir = f"../data/{fold_}"
test_data = ProtDiffDataset(data_dir, isTrain=False)
test_loader = DataLoader(
    test_data,
    batch_size = batch_size,
    shuffle = False,
    num_workers = 4,
)

backbone = ProteinDiT_CFG(**config['unimodmlp_params'])
model = Model(
    denoise_fn=backbone,
    **config['diffusion_params']['edm_params']
)
model.to(device)

diffusion = ConditionalProtDiff(
    num_prot=d_target,
    num_cond=d_cond,
    denoise_fn=model,
    **config['diffusion_params'],
    device=device,
)

print(f"Loading checkpoint from {ckpt_path}...")
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
diffusion._denoise_fn.load_state_dict(checkpoint['denoise_fn'])
diffusion.schedule.load_state_dict(checkpoint['schedule'])

diffusion.to(device)
diffusion.eval()
print(f"Starting sampling with guidance_scale={config['diffusion_params']['sampler_params']['guidance_scale']}, steps={config['diffusion_params']['num_timesteps']}...")

pbar = tqdm(test_loader, total=len(test_loader), desc="Sampling")

all_samples = []
with torch.no_grad():
    for batch in pbar:
        _, cond = batch 
        cond = cond.to(device)
        
        x_gen = diffusion.sample_cfg(
            cond, 
            guidance_scale= 1.8 # config['diffusion_params']['sampler_params']['guidance_scale'], 
        )
        all_samples.append(x_gen.cpu().numpy())
x_gen_simple = np.concatenate(all_samples, axis=0)

inverse_transform = test_data.prot_scaler.inverse_transform
prot_names = test_data.prot_names
test_prot_names = test_data.prot_test.columns.tolist()
real_prot = test_data.prot_test
df_gen_simple = pd.DataFrame(x_gen_simple, columns=test_prot_names)
df_prot_test = pd.read_csv(os.path.join(data_dir, 'prot_test.csv'), header=0)
df_gen_simple.insert(0, 'eid', df_prot_test['eid'])
df_gen_simple.to_csv(os.path.join(result_save_path, 'diffusion_simple.csv'), index=False)

pbar = tqdm(test_loader, total=len(test_loader), desc="Sampling")

num_repeats = 50
all_x_gen = []

for i in range(num_repeats):
    print(f"Sampling iteration {i + 1}/{num_repeats}...")
    all_samples = []
    with torch.no_grad():
        for batch in pbar:
            _, cond = batch 
            cond = cond.to(device)
            
            x_gen = diffusion.sample_cfg(
                cond, 
                guidance_scale= 2.0 # config['diffusion_params']['sampler_params']['guidance_scale'], 
            )
            all_samples.append(x_gen.cpu().numpy())
    all_x_gen.append(np.concatenate(all_samples, axis=0))
            
x_gen = np.stack(all_x_gen, axis=0)  # Shape: (10, num_samples, num_features)
print(f"Generated samples shape: {x_gen.shape}")
x_gen_average = x_gen.mean(axis=0)  # Shape: (num_samples, num_features)

df_gen_average = pd.DataFrame(x_gen_average, columns=test_prot_names)
df_gen_average.insert(0, 'eid', df_prot_test['eid'])
df_gen_average.to_csv(os.path.join(result_save_path, 'diffusion_average.csv'), index=False)
