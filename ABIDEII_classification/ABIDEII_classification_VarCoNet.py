from torch.utils.data import DataLoader
import torch
import numpy as np
import os
import torch.nn.functional as F
from torch import nn
from utility_functions.utils import ABIDEDataset
from sklearn.metrics import roc_auc_score
from utility_functions.model import VarCoNet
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
        for (data,label) in loader:
            y.append(label)
            outputs.append(encoder_model(data.to(device)))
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
    y = np.load(os.path.join(path, dataset_name + '_nilearn_classes.npy'))  
    
    roi_num = test_data[0].shape[1]
    
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    batch_size = config['batch_size']
    model_config = config['model_config'] 
    model_config['max_length'] = config['max_length']
    
    test_dataset = ABIDEDataset(test_data, y)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)   
    model = VarCoNet(model_config, roi_num).to(device)
    if config['model'] == 'finalEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'VarCoNet','final_epoch_model.pth'))
    elif config['model'] == 'bestEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'VarCoNet','best_epoch_model.pth'))
    model.load_state_dict(state_dict)
    data, y = forward_pass(model, test_loader, device)
    
    test_losses = []
    test_aucs = []
    test_probs = []
    for i in range(10):
        for j in range(10):  
            if config['layers'] == "single":
                classifier = LinearCLS(int(roi_num*(roi_num-1)/2),config['num_classes']).to(device)
            elif config['layers'] == "multi":
                classifier = MLP(int(roi_num*(roi_num-1)/2),config['num_classes']).to(device)
            state_dict_cls = torch.load(os.path.join(config['path_save'],'models_ABIDEI',config['atlas'], config['layers'],'VarCoNet_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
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
        with open(os.path.join(config['path_save'],'results_ABIDEII', config['atlas'], config['layers'],'VarCoNet_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test VarCoNet on ABIDE II data')
    
    parser.add_argument('--dataset', type=str,default='ABIDEII',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--preprocessing', type=str, default='fmriprep',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--max_length', type=int, default=440)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--dim_feedforward', type=int, default=1024)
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
        'max_length': args.max_length,
        'model_config': {
            'layers': args.layers,
            'dim_feedforward': args.dim_feedforward
            },
        'batch_size': args.batch_size,
        'num_classes': args.num_classes,
        'device': args.device,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    models = ['bestEpoch', 'finalEpoch']
    layers = ['multi'] #single, multi
    for atlas in atlases:
        for model in models:
            for layer in layers:
                config['model'] = model
                config['atlas'] = atlas
                config['layers'] = layer
                if config['atlas'] == 'SCH':
                    config['model_config']['n_heads'] = 1
                elif config['atlas'] == 'AAL':
                    config['model_config']['n_heads'] = 1
                elif config['atlas'] == 'AAL3':
                    config['model_config']['n_heads'] = 1
                elif config['atlas'] == 'BN':
                    config['model_config']['n_heads'] = 2
                elif config['atlas'] == 'AICHA':
                    config['model_config']['n_heads'] = 2
                elif config['atlas'] == 'A424':
                    config['model_config']['n_heads'] = 2
                results = main(config)