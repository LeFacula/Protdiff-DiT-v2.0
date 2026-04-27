import glob
import json
import os
import pickle
import random

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import torch
import sys
project_root = os.path.dirname(os.getcwd())  # 因为 notebook 在 protdiff/ 目录下
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import argparse

import numpy as np
# from protdiff.modules.main_modules import UniModMLP_CFG
# from protdiff.modules.main_modules import Model
# from protdiff.modules.main_modules_antioverfitting import UniModMLP_CFG, ProteinDiT_CFG
# from protdiff.modules.main_modules_antioverfitting import Model
from protdiff.modules.main_modules_dit_3 import ProteinDiT_CFG
from protdiff.modules.main_modules_dit_3 import Model
from protdiff.models.unified_ctime_diffusion import ConditionalProtDiff
from protdiff.trainer import Trainer
import src

from torch.utils.data import DataLoader
import warnings

import wandb
import datetime

from copy import deepcopy

from utils_train import ProtDiffDataset

parser = argparse.ArgumentParser(description='Training of ProtDiff')

# General configs
parser.add_argument('--dataname', type=str, default='../', help='Name dataset, one of those in data/ dir')
parser.add_argument('--mode', type=str, default='train', help='train or test')
parser.add_argument('--method', type=str, default='protdiff', help='Currently we only release our model TabDiff. Baselines will be released soon.')
parser.add_argument('--gpu', type=int, default=0, help='GPU index')
parser.add_argument('--debug', default=False, action='store_true', help='Enable debug mode')
parser.add_argument('--no_wandb', default=False, action='store_true', help='disable wandb')
parser.add_argument('--exp_name', type=str, default=f'train-{datetime.datetime.now().strftime("%Y%m%d-%H%M")}', help='Experiment name, used to name log directories and the wandb run name')
parser.add_argument('--deterministic', action='store_true', help='Whether to make the entire process deterministic, i.e., fix global random seeds')

# Configs for protdiff
parser.add_argument('--non_learnable_schedule', default=False, action='store_true', help='disable learnable noise schedule')

# Configs for testing protdiff
parser.add_argument('--ckpt_path', type=str, default=None, help='Path to the model checkpoint to be tested')
parser.add_argument('--report', action='store_true', help="Report testing mode: this mode sequentially runs <num_runs> test runs and report the avg and std")
parser.add_argument('--num_runs', type=int, default=20, help="Number of runs to be averaged in the report testing mode")

args = parser.parse_args([])

if args.gpu != -1 and torch.cuda.is_available():
    args.device = f'cuda:{args.gpu}'
else:
    args.device = 'cpu'


device = args.device

## Disable scientific numerical format
np.set_printoptions(suppress=True)
torch.set_printoptions(sci_mode=False)

## Get data info
data_dir = f'../data/disease'

## Set experiment name
exp_name = args.exp_name
if args.exp_name is None:
    exp_name = 'non_learnable_schedule' if args.non_learnable_schedule else 'learnable_schedule'

## Load configs
# curr_dir = os.path.dirname(os.path.abspath(__file__))
curr_dir = os.getcwd()
config_path = f'{curr_dir}/configs/protdiff_configs.toml'
raw_config = src.load_config(config_path)

print(f"{args.mode.capitalize()} Mode is Enabled")
num_samples_to_generate = None
ckpt_path = None

model_save_path, result_save_path = None, None
model_save_path = '../debug/ckpt' if args.debug else f'../ckpt/{exp_name}'
result_save_path = model_save_path.replace('ckpt', 'result')  #i.e., f'../results/{exp_name}'
raw_config['model_save_path'] = model_save_path
raw_config['result_save_path'] = result_save_path
if model_save_path is not None:
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)
if result_save_path is not None:
    if not os.path.exists(result_save_path):
        os.makedirs(result_save_path)

## Make everything determinstic if needed
raw_config['deterministic'] = args.deterministic
if args.deterministic:
    print("DETERMINISTIC MODE is enabled!!!")
    ## Set global random seeds
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    ## Ensure deterministic CUDA operations
    os.environ['PYTHONHASHSEED'] = '0'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # or ':16:8'
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

## Set debug mode parameters
if args.debug:  # fast eval for DEBUG mode
    raw_config['train']['main']['check_val_every'] = 2
    raw_config['diffusion_params']['num_timesteps'] = 4
    raw_config['train']['main']['batch_size'] = 4096
    raw_config['sample']['batch_size'] = 10000

## Load training data
batch_size = raw_config['train']['main']['batch_size']

train_data = ProtDiffDataset(data_dir, isTrain=True)
train_loader = DataLoader(
    train_data,
    batch_size = batch_size,
    shuffle = True,
    num_workers = 4,
)
test_data = ProtDiffDataset(data_dir, isTrain=False)
test_loader = DataLoader(
    test_data,
    batch_size = batch_size,
    shuffle = False,
    num_workers = 4,
)
d_target = train_data.d_target
d_cond = train_data.d_cond

## Load the module and models
raw_config['unimodmlp_params']['d_numerical'] = d_target
raw_config['unimodmlp_params']['d_cond'] = d_cond
        
backbone = ProteinDiT_CFG(
    **raw_config['unimodmlp_params']
)
model = Model(backbone, **raw_config['diffusion_params']['edm_params'])
model.to(device)


if not args.non_learnable_schedule:
    raw_config['diffusion_params']['scheduler'] = 'power_mean_per_column'
diffusion = ConditionalProtDiff(
    num_prot=d_target,
    num_cond=d_cond,
    denoise_fn=model,
    **raw_config['diffusion_params'],
    device=device,
)
num_params = sum(p.numel() for p in diffusion.parameters())
print("The number of parameters = ", num_params)
diffusion.to(device)
diffusion.train()

## Print the configs
printed_configs = json.dumps(raw_config, default=lambda x: int(x) if isinstance(x, np.int64) else x, indent=4)
print(f"The config of the current run is : \n {printed_configs}")

## Enable Wandb
project_name = f"protdiff"
raw_config['project_name'] = project_name
logger = wandb.init(
    project=raw_config['project_name'], 
    name=exp_name,
    config=raw_config,
    mode='disabled' if args.debug or args.no_wandb else 'online',
    dir='../wandb'
)

## Load Trainer
sample_batch_size = raw_config['sample']['batch_size']
trainer = Trainer(
    diffusion,
    train_loader,
    test_loader,
    logger,
    **raw_config['train']['main'],
    sample_batch_size=sample_batch_size,
    num_samples_to_generate=num_samples_to_generate,
    model_save_path=raw_config['model_save_path'],
    result_save_path=raw_config['result_save_path'],
    device=device,
    ckpt_path=ckpt_path
)

config_save_path = raw_config['model_save_path']
with open (os.path.join(config_save_path, 'config.pkl'), 'wb') as f:
    pickle.dump(raw_config, f)
trainer.run_loop()

logger.finish()
