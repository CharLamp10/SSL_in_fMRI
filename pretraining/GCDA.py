parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from GCDA_code.pretraining import train_new
import torch
from torch.utils.data import DataLoader
from utility_functions.utils import GCDADataset, BatchSampler, GCDA_dims
import numpy as np
import os
import pickle
import argparse
import json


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
    
    labels = np.zeros((len(train_data),))
    dataset = GCDADataset(train_data, labels, names_train)
    batch_sampler = BatchSampler(names_train, batch_size=config['batch_size'])
    train_loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=3)
    
    X,E,y = GCDA_dims(config['atlas'])
    config['X'] = X
    config['E'] = E
    
    final_epoch_state_dict,best_epoch_state_dict,losses = train_new(config,
                                                                    train_loader)
    
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'GCDA')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'GCDA'), exist_ok=True)        
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'GCDA','final_epoch_model.pth'))
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'GCDA','best_epoch_model.pth'))
    
    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_GCDA_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain GCDA on HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--T', type=int, default=1000)
    parser.add_argument('--diffusion_hidden_mlp_dims', type=json.loads, default='{"X": 64, "E": 4, "y": 16}')
    parser.add_argument('--diffusion_hidden_dims', type=json.loads, 
                        default='{"dx":64,"de":8,"dy":8,"n_head":2,"dim_ffX":128,"dim_ffE":16,"dim_ffy":16}')
    parser.add_argument("--diffusion_num_layers", type=int, default=1)
    parser.add_argument("--GIN_hidden_dim", type=int, default=64)
    parser.add_argument("--GIN_num_layers", type=int, default=2)
    parser.add_argument("--projector_input_dim", type=int, default=64)
    parser.add_argument("--projector_hidden_dim", type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--start_epoch', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'lr': args.lr,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'T': args.T,
        'diffusion_hidden_mlp_dims': args.diffusion_hidden_mlp_dims,
        'diffusion_hidden_dims': args.diffusion_hidden_dims,
        'diffusion_num_layers': args.diffusion_num_layers,
        'GIN_hidden_dim': args.GIN_hidden_dim,
        'GIN_num_layers': args.GIN_num_layers,
        'projector_input_dim': args.projector_input_dim,
        'projector_hidden_dim': args.projector_hidden_dim,
        'epochs': args.epochs,
        'start_epoch': args.start_epoch,
        'batch_size': args.batch_size,
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        if config['atlas'] == 'AICHA':
            config['GIN_input_dim'] = 384
        elif config['atlas'] == 'AAL3':
            config['GIN_input_dim'] = 166
        elif config['atlas'] == 'BN':
            config['GIN_input_dim'] = 246
        elif config['atlas'] == 'SCH':
            config['GIN_input_dim'] = 100
        elif config['atlas'] == 'AAL':
            config['GIN_input_dim'] = 116
        elif config['atlas'] == 'A424':
            config['GIN_input_dim'] = 424
        results = main(config)

