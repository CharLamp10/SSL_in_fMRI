parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BrainNetworkCL2.adni_brain_topology.train_and_test_v2 import train
import torch
import os
import pickle
import argparse


def main(config):
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    config['device'] = device
    final_epoch_state_dict, best_epoch_state_dict,losses = train(config,
                                                            config['dataset_config'],
                                                            config['model_config'])
    
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'ST_HACL')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'ST_HACL'), exist_ok=True)        
        torch.save(best_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'ST_HACL','best_epoch_model.pth'))
        torch.save(final_epoch_state_dict, os.path.join(config['path_save'],'models',config['atlas'],'ST_HACL','final_epoch_model.pth'))
    
    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_ST_HACL_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain ST-HACL HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--ss_n_epoch', type=int, default=200)
    parser.add_argument('--nt_xent_loss_temperature', type=int, default=1)
    parser.add_argument('--ss_lr', type=float, default=1e-4)
    parser.add_argument('--train1_loader_type', type=str, default='Aug_RatioSample')
    parser.add_argument('--train2_loader_type', type=str, default='Aug_RatioSample')
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--n_mlp_layers', type=int, default=3)
    parser.add_argument('--n_hidden', type=int, default=1024)
    parser.add_argument('--final_dropout', type=float, default=0.5)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--learn_eps', type=bool, default=True)
    parser.add_argument('--graph_pooling_type', type=str, default='sum')
    parser.add_argument('--neighbor_pooling_type', type=str, default='sum')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'ss_n_epoch': args.ss_n_epoch,
        'nt_xent_loss_temperature': args.nt_xent_loss_temperature,
        'ss_lr': args.ss_lr,
        'dataset_config': {
            'train1_loader_type': args.train1_loader_type,
            'train2_loader_type': args.train2_loader_type
            },
        'model_config': {
            'n_layers': args.n_layers,
            'n_mlp_layers': args.n_mlp_layers,
            'n_hidden': args.n_hidden,
            'final_dropout': args.final_dropout,
            'dropout': args.dropout,
            'learn_eps': args.learn_eps,
            'graph_pooling_type': args.graph_pooling_type,
            'neighbor_pooling_type': args.neighbor_pooling_type
            },
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        config['dataset_config']['dataloader_dir1'] = os.path.join(config['path_data'],'dataloader1', config['atlas'])
        config['dataset_config']['dataloader_dir2'] = os.path.join(config['path_data'],'dataloader2', config['atlas'])
        if config['atlas'] == 'SCH':
            config['model_config']['in_feats'] = 100
        elif config['atlas'] == 'AAL':
            config['model_config']['in_feats'] = 116
        elif config['atlas'] == 'AAL3':
            config['model_config']['in_feats'] = 166
        elif config['atlas'] == 'BN':
            config['model_config']['in_feats'] = 246
        elif config['atlas'] == 'AICHA':
            config['model_config']['in_feats'] = 384
        elif config['atlas'] == 'A424':
            config['model_config']['in_feats'] = 424
        config['model_config']['node_each_graph'] = config['model_config']['in_feats']
        results = main(config)

