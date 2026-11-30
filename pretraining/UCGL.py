parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from pretext_code.pre_training import train_new
from pretext_code.model import Pretext
import torch
from torch.utils.data import DataLoader
from utility_functions.utils import UCGLDataset, BatchSampler, LoadAllUCGL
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
        train_data.append(data[key] - np.mean(data[key], axis=0, keepdims=True))
    
    labels = np.zeros((len(train_data),))
    dataset = UCGLDataset(train_data, labels, names_train)
    batch_sampler = BatchSampler(names_train, batch_size=config['batch_size'])
    train_loader = DataLoader(dataset, batch_sampler=batch_sampler)
    
    data_alla1, data_alla2 = LoadAllUCGL(train_data)
    Model = Pretext(config['dim'], config['pred_dim'], data_alla1,data_alla2)
    A = Model.first_extractor.A
    config['A'] = A
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    config['device'] = device
    
    total_params = sum(p.numel() for p in Model.parameters())

    trainable_params = sum(
        p.numel() for p in Model.parameters() if p.requires_grad
    )
    
    print(f"Total parameters: {total_params:,}")
    print(f"Total parameters (M): {total_params / 1e6:.3f}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    final_epoch_state_dict,best_epoch_state_dict,losses = train_new(config,
                                                                    Model,
                                                                    train_loader)
    
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'UGCL')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'UGCL'), exist_ok=True)        
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'UGCL','final_epoch_model.pth'))
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'UGCL','best_epoch_model.pth'))
        torch.save(A, os.path.join(config['path_save'],'models',config['atlas'],'UGCL','A.pt'))
    
    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_UGCL_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain UCGL HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--pred_dim', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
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
        'dim': args.dim,
        'pred_dim': args.pred_dim,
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
        results = main(config)
    

