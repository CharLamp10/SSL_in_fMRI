parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from GCDA_code import fine_tune_model
from torch.utils.data import DataLoader
import torch
import numpy as np
import os
import torch.nn.functional as F
from torch import nn
from utility_functions.utils import GCDADataset2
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
        for X1_batch, E1_batch, label in loader:
            y.append(label)
            X1_batch = X1_batch.float().to(device)
            E1_batch = E1_batch.float().to(device)
            feature,z = encoder_model(X1_batch, E1_batch)
            outputs.append(z)
        outputs = torch.cat(outputs, dim=0).clone().detach()
        y= torch.cat(y,dim=0).to(device)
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
    
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    batch_size = config['batch_size']
    
    test_dataset = GCDADataset2(test_data, y)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    model = fine_tune_model.Task_specific_model(GIN_input_dim=config['GIN_input_dim'],
                                                GIN_hidden_dim=config['GIN_hidden_dim'],
                                                GIN_num_layers=config['GIN_num_layers']).to(device)
    if config['model'] == 'finalEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'GCDA','final_epoch_model.pth'))
    elif config['model'] == 'bestEpoch':
        state_dict = torch.load(os.path.join(config['path_save'],'models',config['atlas'],'GCDA','best_epoch_model.pth'))
    
    for k in list(state_dict.keys()):
        # retain only encoder up to before the embedding layer  
        if k.startswith('base_encoder'):
            # remove prefix
            state_dict[k[len("base_"):]] = state_dict[k]
            # delete renamed or unused k   
        del state_dict[k]
    model.load_state_dict(state_dict)
    data, y = forward_pass(model, test_loader, device)
    
    test_losses = []
    test_aucs = []
    test_probs = []
    for i in range(10):
        for j in range(10):  
            if config['layers'] == "single":
                classifier = LinearCLS(config['GIN_hidden_dim'],config['num_classes']).to(device)
            elif config['layers'] == "multi":
                classifier = MLP(config['GIN_hidden_dim'],config['num_classes']).to(device)
            state_dict_cls = torch.load(os.path.join(config['path_save'],'models_ABIDEI',config['atlas'], config['layers'],'GCDA_' + config['model'],'min_val_loss_classifier_rs' + str(i) + '_fold' + str(j) + '.pth'))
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
        with open(os.path.join(config['path_save'],'results_ABIDEII', config['atlas'], config['layers'],'GCDA_' + config['model'] + '_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test GCDA on ABIDE II data')
    
    parser.add_argument('--dataset', type=str,default='ABIDEII',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--preprocessing', type=str, default='fmriprep',
                        help='Choice of disorder specific dataset')
    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument("--GIN_hidden_dim", type=int, default=64)
    parser.add_argument("--GIN_num_layers", type=int, default=2)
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
        'GIN_hidden_dim': args.GIN_hidden_dim,
        'GIN_num_layers': args.GIN_num_layers,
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
                if config['atlas'] == 'AICHA':
                    config['GIN_input_dim'] = 384
                elif config['atlas'] == 'AAL3':
                    config['GIN_input_dim'] = 166
                elif config['atlas'] == 'BN':
                    config['GIN_input_dim'] = 246
                elif config['atlas'] == 'SCH':
                    config['GIN_input_dim'] = 100
                elif config['atlas'] == 'AAL':
                    config['GIN_input_dim'] = 116
                elif config['atlas'] == 'A424':
                    config['GIN_input_dim'] = 424
                results = main(config)