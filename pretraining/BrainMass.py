parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BrainMass2.ddp_byol import train 
import torch
from utility_functions.utils import BrainMassDataset
import numpy as np
import os
import pickle
import argparse


def main(config):

    path = config['path_data']

    names_train = []
    with open(os.path.join(path,'names_train_all.txt'), 'r') as f:
        for line in f:
            names_train.append(line.strip())
            
    data = np.load(os.path.join(path,'train_data_HCP_' + config['atlas'] + '_resampled_all.npz'))
    train_data = []
    for key in data:
        train_data.append(data[key])

    config['roi_num'] = train_data[0].shape[-1]    
    time_len = int(config['time_len'])
    mask_len = int(config['time_mask'])
    mask_way = str(config['mask_way'])
    dataset = BrainMassDataset(train_data, mask_way=mask_way,mask_len=mask_len, time_len=time_len)
    final_epoch_state_dict,best_epoch_state_dict, losses = train(config,
                                                                 dataset)

    
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'BrainMass')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'BrainMass'), exist_ok=True)        
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'BrainMass','final_epoch_model.pth'))
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'BrainMass','best_epoch_model.pth'))
    
    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_BrainMass_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain BrainMass on HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--resume', type=bool, default=False)
    parser.add_argument('--atlas', type=str, choices=['SCH','AAL','AAL3','BN','AICHA','A424'], default='SCH')
    parser.add_argument('--mm', type=str, default='byol+clf+mse')
    parser.add_argument('--feature_dim', type=int, default=1024)
    parser.add_argument('--depth', type=int, default=16)
    parser.add_argument('--dim_feedforward', type=int, default=2048)
    parser.add_argument('--clf_mask', type=int, default=10)
    parser.add_argument('--mse_mask', type=int, default=5)
    parser.add_argument('--m', type=float, default=0.996)
    parser.add_argument('--acc_lambda', type=float, default=0.1)
    parser.add_argument('--mse_lambda', type=float, default=2.0)
    parser.add_argument('--mask_way', type=str, default='mask_per')
    parser.add_argument('--time_mask', type=int, default=20)
    parser.add_argument('--time_len', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--weight_decay', type=float, default=0.00005)
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--n_epochs', type=int, default=100)
    parser.add_argument('--max_epochs', type=int, default=2000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda:0',)
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'resume': args.resume,
        'atlas': args.atlas,
        'mm': args.mm,
        'feature_dim': args.feature_dim,
        'depth': args.depth,
        'dim_feedforward': args.dim_feedforward,
        'clf_mask': args.clf_mask,
        'mse_mask': args.mse_mask,
        'mask_way': args.mask_way,
        'time_mask': args.time_mask,
        'time_len': args.time_len,
        'm': args.m,
        'acc_lambda': args.acc_lambda,
        'mse_lambda': args.mse_lambda,
        'lr': args.time_len,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'n_epochs': args.n_epochs,
        'max_epochs': args.max_epochs,
        'batch_size': args.batch_size,
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    if config['atlas'] == 'AAL':
        config['heads'] = 4 
    elif config['atlas'] == 'AAL3':
        config['heads'] = 2
    elif config['atlas'] == 'AICHA':
        config['heads'] = 12
    elif config['atlas'] == 'BN':
        config['heads'] = 6
    elif config['atlas'] == 'SCH':
        config['heads'] = 10
    elif config['atlas'] == 'A424':
        config['heads'] = 8
    results = main(config)

