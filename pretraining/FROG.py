parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
import torch
from torch_geometric.loader import DataLoader
from FROG2.TrainTest_FROG_Autoencoder import Train_FROG
from utility_functions.utils import BatchSampler, FROGDataset
import os
import pickle
import argparse


def main(config):
    files = os.listdir(os.path.join(config['path_data'], 'FROG','FROG_' + config['atlas'], 'augment'))
    file_paths = []
    for file in files:
        file_paths.append(os.path.join(config['path_data'], 'FROG', 'FROG_' + config['atlas'], 'augment', file))
    dataset = FROGDataset(file_paths, adj_type=config['adjType'], adj_thr=config['adjThr'], adj_norm=True, bold_pad=True)   
    batch_sampler = BatchSampler(files, batch_size=config['BATCHSIZE'], shuffle=True, drop_last=True)
    dataloader = DataLoader(dataset, batch_sampler=batch_sampler)
    final_epoch_state_dict,best_epoch_state_dict,losses = Train_FROG(config,
                                                                      dataloader)
        
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'FROG')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'FROG'), exist_ok=True)        
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'FROG','final_epoch_model.pth'))
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'FROG','best_epoch_model.pth'))

    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_FROG_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain FROG on HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--adjType', type=str, default='pearson')
    parser.add_argument('--adjThr', type=str, default='pos')
    parser.add_argument('--LR', type=float, default=0.00001)
    parser.add_argument('--L2', type=float, default=0.0001)
    parser.add_argument('--BATCHSIZE', type=int, default=32)
    parser.add_argument('--EPOCHS', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'adjType': args.adjType,
        'adjThr': args.adjThr,
        'LR': args.LR,
        'L2': args.L2,
        'BATCHSIZE': args.BATCHSIZE,
        'EPOCHS': args.EPOCHS,
        'seed': args.seed,
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        if config['atlas'] == 'SCH':
            config['roi_num'] = 100
        elif config['atlas'] == 'AAL':
            config['roi_num'] = 116
        elif config['atlas'] == 'AAL3':
            config['roi_num'] = 166
        elif config['atlas'] == 'BN':
            config['roi_num'] = 246
        elif config['atlas'] == 'AICHA':
            config['roi_num'] = 384
        elif config['atlas'] == 'A424':
            config['roi_num'] = 424
        results = main(config)

