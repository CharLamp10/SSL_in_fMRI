from torch.utils.data import DataLoader
import numpy as np
import torch
from utility_functions.model import VarCoNet
from utility_functions.utils import InfoNCE, DualBranchContrast, augment, removeDuplicates
from tqdm import tqdm
from torch.optim import Adam
from pl_bolts.optimizers import LinearWarmupCosineAnnealingLR
import os
import pickle
import copy
import argparse
import time


def train(x, encoder_model, contrast_model, optimizer):
    encoder_model.train()
    optimizer.zero_grad()
    z1 = encoder_model(x[0])
    z2 = encoder_model(x[1])
    loss = contrast_model(z1, z2)
    loss.backward()
    optimizer.step()
    return loss.item(), z1.shape[1]

def main(config):

    path = config['path_data']

    names = []
    with open(os.path.join(path,'names_train_all.txt'), 'r') as f:
        for line in f:
            name = line.strip()
            pos = name.find('_')
            names.append(name[:pos])
            
    data = np.load(os.path.join(path,'train_data_HCP_' + config['atlas'] + '_resampled_all.npz'))
    train_data = []
    for key in data:
        train_data.append(data[key])
    roi_num = train_data[0].shape[1]
    
    device = torch.device(config['device']) if torch.cuda.is_available() else torch.device("cpu")
    batch_size = config['batch_size']
    epochs = config['epochs']
    lr = config['lr']
    tau = config['tau']
    train_length_limits = config['train_length_limits']
    max_length = train_length_limits[-1]
    save_models = config['save_models']

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    
    model_config = config['model_config']
    model_config['max_length'] = max_length
  
    encoder_model = VarCoNet(model_config, roi_num).to(device)
    contrast_model = DualBranchContrast(loss=InfoNCE(tau=tau),mode='L2L').to(device)   
    optimizer = Adam(encoder_model.parameters(), lr=lr)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer=optimizer,
        warmup_start_lr = 1e-5,
        warmup_epochs=config['warm_up_epochs'],
        max_epochs=epochs)
    
    total_params = sum(p.numel() for p in encoder_model.parameters())

    trainable_params = sum(
        p.numel() for p in encoder_model.parameters() if p.requires_grad
    )
    
    print(f"Total parameters: {total_params:,}")
    print(f"Total parameters (M): {total_params / 1e6:.3f}")
    print(f"Trainable parameters: {trainable_params:,}")
              
    losses = []
    min_loss = 1e5
    with tqdm(total=epochs, desc='(T)') as pbar:
        for epoch in range(1,epochs+1):
            tic = time.perf_counter()
            total_loss = 0.0
            batch_count = 0                              
            for batch_idx, sample_inds in enumerate(train_loader.batch_sampler):
                sample_inds = removeDuplicates(names,sample_inds)
                batch_list = [train_data[i] for i in sample_inds]
                batch_loader = DataLoader(batch_list, batch_size=len(batch_list))
                batch_data = next(iter(batch_loader))
                batch_data = augment(batch_data,train_length_limits,device)
                loss,input_dim = train(batch_data,encoder_model,contrast_model,optimizer)
                total_loss += loss
                batch_count += 1
            scheduler.step()
            average_loss = total_loss / batch_count if batch_count > 0 else float('nan')
            losses.append(average_loss)
            pbar.set_postfix({'loss': average_loss})
            pbar.update() 
            toc = time.perf_counter()
            if epoch == 1:
                print(f"Elapsed time: {toc - tic:.3f} seconds")
            
            if average_loss < min_loss:
                min_loss = average_loss
                best_epoch_model = copy.deepcopy(encoder_model.state_dict())
            
        final_epoch_model = copy.deepcopy(encoder_model.state_dict())
        if save_models:        
            if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'VarCoNet')):
                os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'VarCoNet'), exist_ok=True)        
            torch.save(final_epoch_model, os.path.join(config['path_save'],'models',config['atlas'],'VarCoNet','final_epoch_model.pth'))
            torch.save(best_epoch_model, os.path.join(config['path_save'],'models',config['atlas'],'VarCoNet','best_epoch_model.pth'))
        
        results = {}
        results['losses'] = losses
        if config['save_results']:
            if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
                os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
            with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_VarCoNet_results.pkl'), 'wb') as f:
                pickle.dump(results,f)
        return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain VarCoNet HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--train_length_limits', type=int, nargs='+', default=[80,440])
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--tau', type=float, default=0.054)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--dim_feedforward', type=int, default=1024)
    parser.add_argument('--warm_up_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'train_length_limits': args.train_length_limits,
        'lr': args.lr,
        'tau': args.tau,
        'model_config': {
            'layers': args.layers,
            'dim_feedforward': args.dim_feedforward
            },
        'warm_up_epochs': args.warm_up_epochs,
        'batch_size': args.batch_size,
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        if config['atlas'] == 'SCH':
            config['model_config']['n_heads'] = 1
            config['epochs'] = 30
        elif config['atlas'] == 'AAL':
            config['model_config']['n_heads'] = 1
            config['epochs'] = 30
        elif config['atlas'] == 'AAL3':
            config['model_config']['n_heads'] = 1
            config['epochs'] = 30
        elif config['atlas'] == 'BN':
            config['model_config']['n_heads'] = 2
            config['epochs'] = 50
        elif config['atlas'] == 'AICHA':
            config['model_config']['n_heads'] = 2
            config['epochs'] = 50
        elif config['atlas'] == 'A424':
            config['model_config']['n_heads'] = 2
            config['epochs'] = 50
        results = main(config)

