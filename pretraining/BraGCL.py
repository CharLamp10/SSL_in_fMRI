parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BraGCL_framework.main import gridtrain_new
import torch
from torch_geometric.loader import DataLoader
from utility_functions.utils import BraGCLDataset, BatchSampler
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

    config['num_features'] = train_data[0].shape[1]
    labels = np.zeros((len(train_data),))
    dataset = BraGCLDataset(train_data, labels, names_train)
    batch_sampler = BatchSampler(names_train, batch_size=config['batch_size'],shuffle=True,drop_last=True)
    train_loader = DataLoader(dataset, batch_sampler=batch_sampler)
    
    final_epoch_state_dict, best_epoch_state_dict, losses = gridtrain_new(config,
                                                                          train_loader)
    
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'BraGCL')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'BraGCL'), exist_ok=True)        
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'BraGCL','final_epoch_model.pth'))
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'BraGCL','best_epoch_model.pth'))
        
    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_BraGCL_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain BraGCL on HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--learning_rate_gnn', type=float, default=0.001)
    parser.add_argument('--learning_rate_aul', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.00001)
    parser.add_argument('--num_hidden', type=int, default=256)
    parser.add_argument('--num_mid_hidden', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--tau', type=float, default=0.4)
    parser.add_argument('--lambda_edge', type=int, default=1)
    parser.add_argument('--lambda_node', type=int, default=2)
    parser.add_argument('--edge_p', type=float, default=0.2)
    parser.add_argument('--node_p', type=float, default=0.3)
    parser.add_argument('--k_near', type=int, default=5)
    parser.add_argument('--start_e', type=float, default=0.3)
    parser.add_argument('--start_w', type=float, default=0.3)
    parser.add_argument('--reward', type=float, default=1.0)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda:0',)
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'learning_rate_gnn': args.learning_rate_gnn,
        'learning_rate_aul': args.learning_rate_aul,
        'weight_decay': args.weight_decay,
        'num_hidden': args.num_hidden,
        'num_mid_hidden': args.num_mid_hidden,
        'num_layers': args.num_layers,
        'tau': args.tau,
        'lambda_edge': args.lambda_edge,
        'lambda_node': args.lambda_node,
        'edge_p': args.edge_p,
        'node_p': args.node_p,
        'k_near': args.k_near,
        'start_e': args.start_e,
        'start_w': args.start_w,
        'reward': args.reward,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        results = main(config)

