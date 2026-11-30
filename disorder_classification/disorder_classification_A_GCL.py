parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from A_GCL2.unsupervised.encoder.tu_encoder import TUEncoder
from A_GCL2.unsupervised.learning.ginfominmax import GInfoMinMax
from torch_geometric.loader import DataLoader
import numpy as np
import torch
from utility_functions.utils import AGCLDataset2, stratified_group_train_test_split
import os
from utility_functions.classifier import LREvaluator
import pickle
from sklearn.model_selection import train_test_split, StratifiedKFold
import argparse
import time


def forward_pass(encoder_model, loader, device):
    encoder_model.eval()
    with torch.no_grad():
        outputs = []
        y = []
        for data in loader:
            y.append(data.y)
            data = data.to(device)
            out,_ = encoder_model(data.batch, data.x, data.edge_index, None, data.edge_weight)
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
    model = GInfoMinMax(
        TUEncoder(num_dataset_features=3, emb_dim=config['emb_dim'], num_gc_layers=config['num_gc_layers'],
                  drop_ratio=config['drop_ratio'], pooling_type=config['pooling_type']),
        config['emb_dim']).to(device)
    if config['model'] == 'finalEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'A_GCL','final_epoch_model.pth'))
    elif config['model'] == 'bestEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'A_GCL','best_epoch_model.pth'))
    model.load_state_dict(state_dict)
    
    dataset = AGCLDataset2(data, y)
    loader = DataLoader(dataset, batch_size=config['batch_size'])
    dataset_duplicate = AGCLDataset2(data_duplicate,y_duplicate)
    loader_duplicate = DataLoader(dataset_duplicate, batch_size=config['batch_size'])
    tic = time.perf_counter()
    data, y = forward_pass(model, loader, device)
    data_duplicate, y_duplicate = forward_pass(model, loader_duplicate, device)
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
                linear_state_dict = torch.load(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'], 'A_GCL_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
                res,linear_state_dict = LREvaluator(num_epochs=config['epochs_cls'],learning_rate=config['lr_cls']).evaluate(model, train_data, y_train, val_data, y_val, test_data, y_test, config['num_classes'], device, config['layers'], linear_state_dict)
            else:
                res,linear_state_dict = LREvaluator(num_epochs=config['epochs_cls'],learning_rate=config['lr_cls']).evaluate(model, train_data, y_train, val_data, y_val, test_data, y_test, config['num_classes'], device, config['layers'], None)
            result.append(res)
            if config['save_models'] and not config['test_mode']:
                if not os.path.exists(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'A_GCL_' + config['model'])):
                    os.makedirs(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'A_GCL_' + config['model']),exist_ok=True)
                torch.save(linear_state_dict, os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'A_GCL_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
            print('Seed: ' + str(i) + ' Fold: ' + str(j))
    
    results = {}
    results['results'] = result
    results['names_train'] = names_train_all
    results['names_val'] = names_val_all
    results['names_test'] = names_test_all
    
    if config['save_results']:          
        if not os.path.exists(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers'])):
            os.makedirs(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers']),exist_ok=True)
        with open(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers'],'A_GCL_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test A-GCL on disorder data')

    parser.add_argument('--dataset', type=str,choices=['ABIDEI','ADHD200','ADNI'],
                        help='Choice of disorder specific dataset')
    parser.add_argument('--preprocessing', type=str, default='fmriprep',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--num_gc_layers', type=int, default=2)
    parser.add_argument('--pooling_type', type=str, default='standard')
    parser.add_argument('--emb_dim', type=int, default=32)
    parser.add_argument('--mlp_edge_model_dim', type=int, default=64)
    parser.add_argument('--drop_ratio', type=float, default=0.3)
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
        'num_gc_layers': args.num_gc_layers,
        'pooling_type': args.pooling_type,
        'emb_dim': args.emb_dim,
        'mlp_edge_model_dim': args.mlp_edge_model_dim,
        'drop_ratio': args.drop_ratio,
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
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    layers = ['single','multi']
    for atlas in atlases:
        for model in models:
            for layer in layers:
                config['model'] = model
                config['atlas'] = atlas
                config['layers'] = layer
                results = main(config)
