parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BrainMass2.byol_trainer import BYOLTrainer
from torch_geometric.loader import DataLoader
import torch
import numpy as np
import os
import torch.nn.functional as F
from torch import nn
from utility_functions.utils import BrainMassDataset2
from sklearn.metrics import roc_auc_score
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


def forward_pass(encoder_model, loader, device):
    encoder_model.eval()
    with torch.no_grad():
        outputs = []
        y = []
        for data,label in loader:
            y.append(label)
            data = data.to(device)
            outputs.append(encoder_model.target_network(data))
        outputs = torch.cat(outputs, dim=0).clone().detach()
        y = torch.cat(y,dim=0).to(device)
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
        test_data.append(data_list[key])
        
    names = []
    with open(os.path.join(path, dataset_name + '_nilearn_names.txt'), 'r') as f:
        for line in f:
            names.append(line.strip())
    y = np.load(os.path.join(path, dataset_name + '_nilearn_classes.npy'))  
    
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    batch_size = config['batch_size']
    
    test_dataset = BrainMassDataset2(test_data, y)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    config['roi_num'] = test_data[0].shape[1]
    model = BYOLTrainer(config['roi_num'],
                        config['depth'],
                        config['heads'],
                        config['m'],
                        config['feature_dim'],
                        config['dim_feedforward'],
                        mm=config['mm'],
                        clf_mask = config['clf_mask'],
                        mse_mask = config['mse_mask']).to(device)
    if config['model'] == 'finalEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'BrainMass','final_epoch_model.pth'))
        model.target_network.load_state_dict(state_dict)
    elif config['model'] == 'bestEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'BrainMass','best_epoch_model.pth'))
        model.target_network.load_state_dict(state_dict)
    elif config['model']  == 'givenWeights':
        state_dict = torch.load(config['path_pretrained'])
        model.target_network.load_state_dict(state_dict['target_network_state_dict'])
    data, y = forward_pass(model, test_loader, device)
    
    test_losses = []
    test_aucs = []
    test_probs = []
    for i in range(10):
        for j in range(10):  
            if config['layers'] == "single":
                classifier = LinearCLS(config['feature_dim'] ,config['num_classes']).to(device)
            elif config['layers'] == "multi":
                classifier = MLP(config['feature_dim'] ,config['num_classes']).to(device)
            state_dict_cls = torch.load(os.path.join(config['path_save'],'models_ABIDEI',config['atlas'], config['layers'],'BrainMass_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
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
        with open(os.path.join(config['path_save'],'results_ABIDEII', config['atlas'], config['layers'],'BrainMass_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test BrainMass on ABIDE II data')
    
    parser.add_argument('--dataset', type=str,default='ABIDEII',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--preprocessing', type=str, default='fmriprep',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--path_pretrained', type=str,
                        help='Path where pretrained models from running BrainMass are saved')
    parser.add_argument('--mm', type=str, default='byol+clf+mse')
    parser.add_argument('--feature_dim', type=int, default=1024)
    parser.add_argument('--depth', type=int, default=16)
    parser.add_argument('--dim_feedforward', type=int, default=2048)
    parser.add_argument('--clf_mask', type=int, default=10)
    parser.add_argument('--mse_mask', type=int, default=5)
    parser.add_argument('--m', type=float, default=0.996)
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
        'mm': args.mm,
        'feature_dim': args.feature_dim,
        'depth': args.depth,
        'dim_feedforward': args.dim_feedforward,
        'clf_mask': args.clf_mask,
        'mse_mask': args.mse_mask,
        'm': args.m,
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
                if config['atlas'] == 'AAL':
                    config['heads'] = 4 
                elif config['atlas'] == 'AAL3':
                    config['heads'] = 2
                elif config['atlas'] == 'AICHA':
                    config['heads'] = 12
                elif config['atlas'] == 'BN':
                    config['heads'] = 6
                elif config['atlas'] == 'SCH':
                    config['heads'] = 10
                elif config['atlas'] == 'A424':
                    config['heads'] = 8
                results = main(config)
        config['model'] = 'givenWeights'
        config['atlas'] = 'SCH'
        config['heads'] = 10
        results = main(config)