parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BrainNetworkCL2.adni_brain_topology.model_v_gin_3 import Model_v3
from dgl.dataloading import GraphDataLoader
import numpy as np
import torch
from utility_functions.utils import BrainNetworkCLDataset, stratified_group_train_test_split
import os
from utility_functions.classifier import LREvaluator
import pickle
from sklearn.model_selection import train_test_split, StratifiedKFold
import argparse
import time


def forward_pass(encoder_model, loader, roi_num, device):
    encoder_model.eval()
    with torch.no_grad():
        outputs = []
        y = []
        for data,label in loader:
            y.append(label)
            data = data.to(device)
            batch_size = data.num_nodes() // roi_num
            out = encoder_model.get_embedding(data, batch_size)
            outputs.append(out)
        outputs = torch.cat(outputs, dim=0).clone().detach()
        y = torch.cat(y,dim=0).to(device)
    return outputs,y


def main(config):

    dataset_name = config['dataset']
    preprocessing = config['preprocessing']
    path = os.path.join(config['path_data'], dataset_name, preprocessing)
    
    names = []
    with open(os.path.join(path, dataset_name + '_nilearn_names.txt'), 'r') as f:
        for line in f:
            names.append(line.strip())
    
    y = np.load(os.path.join(path, dataset_name + '_nilearn_classes.npy'))   
    data_list = np.load(os.path.join(path, dataset_name + '_nilearn_' + config['atlas'] + '.npz'))
    data = []
    for key in data_list:
        data.append(data_list[key])
    
    if dataset_name == 'ADHD200':
        pos_nan = np.where(np.isnan(y))[0]
        data = [data[i] for i in range(len(data)) if i not in pos_nan]
        names = [names[i] for i in range(len(names)) if i not in pos_nan]
        y = np.delete(y, pos_nan)
        y[y==2] = 1
        y[y==3] = 1
    y = y.astype('int')
    
    names_unique, counts = np.unique(names, return_counts=True)
    names_dupl = names_unique[counts > 1]
    pos_duplicates = []
    names_duplicate = []
    for name in names_dupl:
        temp = np.where(np.array(names) == name)[0]
        for t in temp:
            pos_duplicates.append(t)
            names_duplicate.append(name)
    names_unique = names_unique[counts == 1]
    pos_unique = []
    for name in names_unique:
        pos_unique.append(np.where(np.array(names) == name)[0][0])
    data_duplicate = [data[i] for i in pos_duplicates]
    data = [data[i] for i in pos_unique]

    y_duplicate = y[pos_duplicates]
    y = y[pos_unique]
    
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    model = Model_v3(config['model_config']).to(device)
    if config['model'] == 'finalEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'ST_HACL','final_epoch_model.pth'))
    elif config['model'] == 'bestEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'ST_HACL','best_epoch_model.pth'))
    model.load_state_dict(state_dict)
    
    dataset = BrainNetworkCLDataset(data, y)
    loader = GraphDataLoader(dataset, batch_size=config['batch_size'])
    dataset_duplicate = BrainNetworkCLDataset(data_duplicate,y_duplicate)
    loader_duplicate = GraphDataLoader(dataset_duplicate, batch_size=config['batch_size'])
    roi_num = data[0].shape[1]
    tic = time.perf_counter()
    data, y = forward_pass(model, loader, roi_num, device)
    data_duplicate, y_duplicate = forward_pass(model, loader_duplicate, roi_num, device)
    toc = time.perf_counter()
    print(f"Elapsed time: {toc - tic:.3f} seconds")
    data = data.cpu().numpy()
    y = y.cpu().numpy()
    if dataset_name == 'ADNI':
        y_duplicate = y_duplicate.cpu().numpy()
        data_duplicate = data_duplicate.cpu().numpy()
        y = np.concatenate((y,y_duplicate))
        data = np.concatenate((data, data_duplicate), axis=0)
    
    '''------------------------------------KFold CV------------------------------------'''
    names_train_all = []
    names_val_all = []
    names_test_all = []
    result = []
    for i in range(10):
        skf = StratifiedKFold(n_splits=10, shuffle = True, random_state=42+i)
        for j, (train_index, test_index) in enumerate(skf.split(data, y)):
            train_data = data[train_index]
            test_data = data[test_index]
            y_train = y[train_index]
            y_test = y[test_index]
            names_train = [names[n] for n in train_index]
            names_test = [names[n] for n in test_index]
            if dataset_name != 'ADNI':
                train_data, val_data, y_train, y_val, train_idx, val_idx = train_test_split(train_data, y_train, np.arange(len(train_data)), test_size=0.15, random_state=42, stratify=y_train)
            else:
                train_data, val_data, y_train, y_val, train_idx, val_idx = stratified_group_train_test_split(train_data, y_train, names_train, test_size=0.15, random_state=42)
            names_val = [names_train[n] for n in val_idx]
            names_train = [names_train[n] for n in train_idx]
            train_data = torch.tensor(train_data).to(device)
            y_train = torch.tensor(y_train).to(device)
            val_data = torch.tensor(val_data).to(device)
            y_val = torch.tensor(y_val).to(device)
            test_data = torch.tensor(test_data).to(device)
            y_test = torch.tensor(y_test).to(device)
            if dataset_name != 'ADNI':
                train_data = torch.cat((data_duplicate, train_data), dim=0)
                y_train = torch.cat((y_duplicate, y_train))
            names_train = names_duplicate + names_train
            names_train_all.append(names_train)
            names_val_all.append(names_val)
            names_test_all.append(names_test)
            
            if config['test_mode']:
                linear_state_dict = torch.load(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'ST_HACL_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
                res,linear_state_dict = LREvaluator(num_epochs=config['epochs_cls'],learning_rate=config['lr_cls']).evaluate(model, train_data, y_train, val_data, y_val, test_data, y_test, config['num_classes'], device, config['layers'], linear_state_dict)
            else:
                res,linear_state_dict = LREvaluator(num_epochs=config['epochs_cls'],learning_rate=config['lr_cls']).evaluate(model, train_data, y_train, val_data, y_val, test_data, y_test, config['num_classes'], device, config['layers'], None)
            result.append(res)
            if config['save_models'] and not config['test_mode']:
                if not os.path.exists(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'ST_HACL_' + config['model'])):
                    os.makedirs(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'ST_HACL_' + config['model']),exist_ok=True)
                torch.save(linear_state_dict, os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'ST_HACL_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
            print('Seed: ' + str(i) + ' Fold: ' + str(j))
    
    results = {}
    results['results'] = result
    results['names_train'] = names_train_all
    results['names_val'] = names_val_all
    results['names_test'] = names_test_all
    
    if config['save_results']:          
        if not os.path.exists(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers'])):
            os.makedirs(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers']),exist_ok=True)
        with open(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers'],'ST_HACL_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test ST-HACL on disorder data')
    
    parser.add_argument('--dataset', type=str,choices=['ABIDEI','ADHD200','ADNI'],
                        help='Choice of disorder specific dataset')
    parser.add_argument('--preprocessing', type=str, default='fmriprep',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--n_mlp_layers', type=int, default=3)
    parser.add_argument('--n_hidden', type=int, default=1024)
    parser.add_argument('--final_dropout', type=float, default=0.5)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--learn_eps', type=bool, default=True)
    parser.add_argument('--graph_pooling_type', type=str, default='sum')
    parser.add_argument('--neighbor_pooling_type', type=str, default='sum')
    parser.add_argument('--epochs_cls', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr_cls', type=float, default=1e-3)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--test_mode', type=bool, default=False)
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'dataset': args.dataset,
        'preprocessing': args.preprocessing,
        'path_data': args.path_data,
        'path_save': args.path_save,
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
        'epochs_cls': args.epochs_cls,
        'batch_size': args.batch_size,
        'lr_cls': args.lr_cls,
        'num_classes': args.num_classes,
        'device': args.device,
        'test_mode': args.test_mode,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    models = ['bestEpoch', 'finalEpoch']
    models = ['finalEpoch']
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    atlases = ['A424']
    layers = ['single','multi']
    layers = ['multi']
    for atlas in atlases:
        for model in models:
            for layer in layers:
                config['model'] = model
                config['atlas'] = atlas
                config['layers'] = layer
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
