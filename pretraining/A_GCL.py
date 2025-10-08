parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
import torch
from torch_geometric.transforms import Compose
from torch_geometric.loader import DataLoader
from A_GCL2.agcl_ABIDE_queue import run
from A_GCL2.unsupervised.utils import set_tu_dataset_y_shape
from utility_functions.utils import BatchSampler, AGCLDataset
import numpy as np
import os
import pickle
import argparse


def main(config):
    
    path = config['path_data']

    names = []
    with open(os.path.join(path,'names_train_all.txt'), 'r') as f:
        for line in f:
            names.append(line.strip())
    config['names_train'] = names
            
    data = np.load(os.path.join(path,'train_data_HCP_' + config['atlas'] + '_resampled_all.npz'))
    train_data = []
    for key in data:
        train_data.append(data[key])
    
    my_transforms = Compose([set_tu_dataset_y_shape]) 
    dataset = AGCLDataset(os.path.join(config['path_data'],'A_GCL'), train_data, config['atlas'], transform=my_transforms)   
    dataset.data.y = dataset.data.y.squeeze()
    batch_sampler = BatchSampler(config['names_train'], batch_size=config['batch_size'],shuffle=True,drop_last=True)
    dataloader = DataLoader(dataset, batch_sampler=batch_sampler)
    final_epoch_state_dict,best_epoch_state_dict,model_losses,view_losses = run(config,
                                                                                dataloader)
        
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'A_GCL')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'A_GCL'), exist_ok=True)        
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'A_GCL','final_epoch_model.pth'))
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'A_GCL','best_epoch_model.pth'))

    
    results = {}
    results['model_losses'] = model_losses
    results['view_losses'] = view_losses

    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_A_GCL_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain A-GCL on HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--model_lr', type=float, default=0.0005)
    parser.add_argument('--view_lr', type=float, default=0.0005)
    parser.add_argument('--num_gc_layers', type=int, default=2)
    parser.add_argument('--pooling_type', type=str, default='standard')
    parser.add_argument('--emb_dim', type=int, default=32)
    parser.add_argument('--mlp_edge_model_dim', type=int, default=64)
    parser.add_argument('--drop_ratio', type=float, default=0.3)
    parser.add_argument('--reg_lambda', type=float, default=2.0)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--cr_lambda', type=float, default=0.4)
    parser.add_argument('--memory_type', type=str, default='queue')
    parser.add_argument('--feature_type', type=str, default='instance')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'model_lr': args.model_lr,
        'view_lr': args.view_lr,
        'num_gc_layers': args.num_gc_layers,
        'pooling_type': args.pooling_type,
        'emb_dim': args.emb_dim,
        'mlp_edge_model_dim': args.mlp_edge_model_dim,
        'drop_ratio': args.drop_ratio,
        'reg_lambda': args.reg_lambda,
        'max_length': args.max_length,
        'cr_lambda': args.cr_lambda,
        'memory_type': args.memory_type,
        'feature_type': args.feature_type,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'device': args.device,
        'seed': args.seed,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        results = main(config)


