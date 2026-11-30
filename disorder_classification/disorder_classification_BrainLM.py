parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BrainLM2.brainlm_mae.modeling_brainlm import BrainLMForPretraining
from utility_functions.utils import BrainLMDataset, stratified_group_train_test_split
import numpy as np
import torch
import os
from utility_functions.classifier import LREvaluator
import pickle
from sklearn.model_selection import train_test_split, StratifiedKFold
from datasets import load_from_disk
import math
import argparse
import time


def preprocess_fmri(examples, coords_ds, device):
    """
    Preprocessing function for dataset samples. This function is passed into Trainer as
    a preprocessor which takes in one row of the loaded dataset and constructs a model
    input sample according to the arguments which model.forward() expects.

    The reason this function is defined inside on main() function is because we need
    access to arguments such as cell_expression_vector_col_name.
    """
    label = examples['class'][0]
    if math.isnan(label):
        label = -1  # replace nans with -1
    else:
        label = int(label)
    label = torch.tensor(label, dtype=torch.int64)
    signal_vector = examples['Voxelwise_RobustScaler_Normalized_Recording'][0]
    signal_vector = torch.tensor(signal_vector, dtype=torch.float32)
    
    n = signal_vector.shape[0]
    new_n = (n // 20) * 20  # largest multiple of `multiple` less than or equal to n
    signal_window = signal_vector[:new_n,:]  # [moving_window_len, num_voxels]
    signal_window = torch.movedim(signal_window, 0, 1)  # --> [num_voxels, moving_window_len]

    # Append signal values and coords
    window_xyz_list = []
    for brain_region_idx in range(signal_window.shape[0]):
        # window_timepoint_list = torch.arange(0.0, 1.0, 1.0 / num_timepoints_per_voxel)

        # Append voxel coordinates
        xyz = torch.tensor([
            coords_ds[brain_region_idx]["X"],
            coords_ds[brain_region_idx]["Y"],
            coords_ds[brain_region_idx]["Z"]
        ], dtype=torch.float32)
        window_xyz_list.append(xyz)
    window_xyz_list = torch.stack(window_xyz_list)

    # Add in key-value pairs for model inputs which CellLM is expecting in forward() function:
    #  signal_vectors and xyz_vectors
    #  These lists will be stacked into torch Tensors by collate() function (defined above).
    examples["signal_vectors"] = signal_window.unsqueeze(0).to(device)
    examples["xyz_vectors"] = window_xyz_list.unsqueeze(0).to(device)
    examples["label"] = label.to(device)
    return examples


def forward_pass(encoder_model, dataset, coords_ds, device):
    encoder_model.eval()
    with torch.no_grad():
        outputs = []
        y = []
        for data in dataset:
            data = preprocess_fmri(data,coords_ds,device)
            y.append(data['label'])
            out = encoder_model.vit(
                signal_vectors=data["signal_vectors"],
                xyz_vectors=data["xyz_vectors"],
                output_attentions=True,
                output_hidden_states=True
            )
            outputs.append(out.last_hidden_state[:, 0, :])
        outputs = torch.cat(outputs, dim=0).clone().detach()
        y = torch.stack(y)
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
        dat = data_list[key]
        mask = ~np.all(dat == 0, axis=1)
        dat_non_zero = dat[mask]
        dat_non_zero = dat_non_zero - np.mean(dat_non_zero, axis=0, keepdims=True)
        dat[mask] = dat_non_zero
        data.append(dat)
     
    data_all = np.concatenate(data)
    mask = ~np.all(data_all == 0, axis=1)
    data_all = data_all[mask]
    data_median_per_voxel = np.median(data_all,axis=0)
    quartiles = np.nanpercentile(data_all, [25, 75], axis=0)
    IQR = quartiles[1,:]-quartiles[0,:]  
            
        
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
    
    coords_ds = load_from_disk(os.path.join(config['path_coords'], 'BrainLM', config['atlas'], 'Brain_Region_Coordinates'))
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    
    if config['model'] == 'finalEpoch':
        model = BrainLMForPretraining.from_pretrained(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM','final_epoch_model')).to(device)
    elif config['model'] == 'bestEpoch':
        model = BrainLMForPretraining.from_pretrained(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM','best_epoch_model')).to(device)
    elif config['model'] == 'givenWeights':
        model = BrainLMForPretraining.from_pretrained(config['path_pretrained']).to(device)
    
    dataset = BrainLMDataset(data,y,names,data_median_per_voxel,IQR)
    dataset_duplicate = BrainLMDataset(data_duplicate,y_duplicate,names_duplicate,data_median_per_voxel,IQR)
    tic = time.perf_counter()
    data, y = forward_pass(model, dataset, coords_ds, device)
    data_duplicate, y_duplicate = forward_pass(model, dataset_duplicate, coords_ds, device)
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
                linear_state_dict = torch.load(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'BrainLM_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
                res,linear_state_dict = LREvaluator(num_epochs=config['epochs_cls'],learning_rate=config['lr_cls']).evaluate(model, train_data, y_train, val_data, y_val, test_data, y_test, config['num_classes'], device, config['layers'], linear_state_dict)
            else:
                res,linear_state_dict = LREvaluator(num_epochs=config['epochs_cls'],learning_rate=config['lr_cls']).evaluate(model, train_data, y_train, val_data, y_val, test_data, y_test, config['num_classes'], device, config['layers'], None)
            result.append(res)
            if config['save_models'] and not config['test_mode']:
                if not os.path.exists(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'BrainLM_' + config['model'])):
                    os.makedirs(os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'BrainLM_' + config['model']),exist_ok=True)
                torch.save(linear_state_dict, os.path.join(config['path_save'],'models_' + dataset_name, config['atlas'], config['layers'],'BrainLM_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
            print('Seed: ' + str(i) + ' Fold: ' + str(j))
    
    results = {}
    results['results'] = result
    results['names_train'] = names_train_all
    results['names_val'] = names_val_all
    results['names_test'] = names_test_all
    
    if config['save_results']:          
        if not os.path.exists(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers'])):
            os.makedirs(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers']),exist_ok=True)
        with open(os.path.join(config['path_save'],'results_' + dataset_name, config['atlas'], config['layers'],'BrainLM_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test BrainLM on disorder data')
    
    parser.add_argument('--dataset', type=str,choices=['ABIDEI','ADHD200','ADNI'],
                        help='Choice of disorder specific dataset')
    parser.add_argument('--preprocessing', type=str, default='fmriprep',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--path_pretrained', type=str,
                        help='Path where pretrained models from running BrainLM are saved')
    parser.add_argument('--path_coords', type=str,
                        help='Path where ROI coordinates of each atlas are saved')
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
        'path_pretrained': args.path_pretrained,
        'path_coords': args.path_coords,
        'epochs_cls': args.epochs_cls,
        'batch_size': args.batch_size,
        'lr_cls': args.lr_cls,
        'num_classes': args.num_classes,
        'device': args.device,
        'test_mode': args.test_mode,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL','AAL3', 'BN', 'AICHA', 'A424']
    models = ['bestEpoch', 'finalEpoch']
    layers = ['single','multi']
    for layer in layers:
        config['layers'] = layer
        for atlas in atlases:
            for model in models:
                config['model'] = model
                config['atlas'] = atlas
                results = main(config)
        config['model'] = 'givenWeights'
        config['atlas'] = 'A424'
        results = main(config)