parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BrainLM2.brainlm_mae.modeling_brainlm import BrainLMForPretraining
from datasets import load_from_disk
import torch
import numpy as np
import os
import torch.nn.functional as F
from torch import nn
from utility_functions.utils import BrainLMDataset
from sklearn.metrics import roc_auc_score
import math
import pickle
import argparse


class LinearCLS(nn.Module):
    def __init__(self, num_features, num_classes):
        super(MLP, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(num_features, num_classes),
            nn.Softmax(dim=1))

    def forward(self, x):
        z = self.fc(x)
        return z

class MLP(nn.Module):
    def __init__(self, num_features, num_classes):
        super(MLP, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32,2),
            nn.Softmax(dim=1))

    def forward(self, x):
        z = self.fc(x)
        return z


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


def test(outputs_test, y_test, classifier, device):
    classifier.eval()
    with torch.no_grad():        
        logits = classifier(outputs_test)
    loss_func = nn.BCELoss()
    loss = loss_func(logits, F.one_hot(y_test, num_classes=2).float())
    z = logits[:,-1].cpu().numpy()
    y = y_test.cpu().numpy()
    auc_score = roc_auc_score(y, z)
    return loss.item(), auc_score, z, y


def main(config):
    path = config['path_data']
    dataset_name = config['dataset']
    preprocessing = config['preprocessing']
    path = os.path.join(path, dataset_name, preprocessing)
    
    data_list = np.load(os.path.join(path, dataset_name + '_nilearn_' + config['atlas'] + '.npz'))
    test_data = []
    for key in data_list:
        dat = data_list[key]
        mask = ~np.all(dat == 0, axis=1)
        dat_non_zero = dat[mask]
        dat_non_zero = dat_non_zero - np.mean(dat_non_zero, axis=0, keepdims=True)
        dat[mask] = dat_non_zero
        test_data.append(dat)
     
    data_all = np.concatenate(test_data)
    mask = ~np.all(data_all == 0, axis=1)
    data_all = data_all[mask]
    data_median_per_voxel = np.median(data_all,axis=0)
    quartiles = np.nanpercentile(data_all, [25, 75], axis=0)
    IQR = quartiles[1,:]-quartiles[0,:]  
        
    names = []
    with open(os.path.join(path, dataset_name + '_nilearn_names.txt'), 'r') as f:
        for line in f:
            names.append(line.strip())
    
    y = np.load(os.path.join(path, dataset_name + '_nilearn_classes.npy'))  
    
    coords_ds = load_from_disk(os.path.join(config['path_coords'], 'BrainLM', config['atlas'], 'Brain_Region_Coordinates'))
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    
    test_dataset = BrainLMDataset(test_data,y,names,data_median_per_voxel,IQR)
    if config['model'] == 'finalEpoch':
        model = BrainLMForPretraining.from_pretrained(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM','final_epoch_model')).to(device)
    elif config['model'] == 'bestEpoch':
        model = BrainLMForPretraining.from_pretrained(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM','best_epoch_model')).to(device)
    elif config['model'] == 'givenWeights':
        model = BrainLMForPretraining.from_pretrained(config['path_pretrained']).to(device)
    data, y = forward_pass(model, test_dataset, coords_ds, device)
    
    test_losses = []
    test_aucs = []
    test_probs = []
    for i in range(10):
        for j in range(10):   
            if config['model'] == 'givenWeights':
                if config['layers'] == "single":
                    classifier = LinearCLS(256 ,config['num_classes']).to(device)
                elif config['layers'] == "multi":
                    classifier = MLP(256 ,config['num_classes']).to(device)
            else:
                if config['layers'] == "single":
                    classifier = LinearCLS(128 ,config['num_classes']).to(device)
                elif config['layers'] == "multi":
                    classifier = MLP(128 ,config['num_classes']).to(device)
            state_dict_cls = torch.load(os.path.join(config['path_save'],'models_ABIDEI',config['atlas'], config['layers'],'BrainLM_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
            classifier.load_state_dict(state_dict_cls)
            test_loss,test_auc,test_prob,y_test = test(data, y, classifier, device)
            test_losses.append(test_loss)
            test_aucs.append(test_auc)
            test_probs.append(test_prob)
            print('Seed: ' + str(i) + 'fold: ' + str(j))
        
    results = {}
    results['test_losses'] = test_losses
    results['test_aucs'] = test_aucs
    results['test_probs'] = test_probs
    results['y_test'] = y.cpu().numpy()
    
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_ABIDEII', config['atlas'], config['layers'])):
            os.makedirs(os.path.join(config['path_save'],'results_ABIDEII', config['atlas'], config['layers']),exist_ok=True)
        with open(os.path.join(config['path_save'],'results_ABIDEII', config['atlas'], config['layers'],'BrainLM_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test BrainLM on ABIDE II data')
    
    parser.add_argument('--dataset', type=str,default='ABIDEII',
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
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'dataset': args.dataset,
        'preprocessing': args.preprocessing,
        'path_data': args.path_data,
        'path_save': args.path_save,
        'path_pretrained': args.path_pretrained,
        'path_coords': args.path_coords,
        'batch_size': args.batch_size,
        'num_classes': args.num_classes,
        'device': args.device,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    models = ['bestEpoch', 'finalEpoch']
    layers = ['multi'] #single, multi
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