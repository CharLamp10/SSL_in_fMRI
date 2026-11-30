import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from utility_functions.utils import ASDDiagNetDataset, get_corr_data, get_regs
from utility_functions.model import MTAutoEncoder
import numpy as np
import os
import pickle
import argparse
from tqdm import tqdm
import copy
import time


def train(model, epoch, train_loader, batch_size, device, optimizer, criterion_ae, p_bernoulli=None, mode='both', lam_factor=1.0):
    model.train()
    train_losses = []
    for i,batch_x in enumerate(train_loader):
        if len(batch_x) != batch_size:
            continue
        if p_bernoulli is not None:
            if i == 0:
                p_tensor = torch.ones_like(batch_x).to(device)*p_bernoulli
            rand_bernoulli = torch.bernoulli(p_tensor).to(device)

        data = batch_x.to(device)
        optimizer.zero_grad()

        if mode in ['both', 'ae']:
            if p_bernoulli is not None:
                rec_noisy,_,_ = model(data*rand_bernoulli, False)
                loss_ae = criterion_ae(rec_noisy, data) / len(batch_x)
            else:
                rec,_,_ = model(data, False)
                loss_ae = criterion_ae(rec, data) / len(batch_x)

        train_losses.append(loss_ae.detach().cpu().numpy())

        loss_ae.backward()
        optimizer.step()

    return np.mean(train_losses)      



def main(config):
    
    path = config['path_data']
    device = torch.device(config['device'])

    names = []
    with open(os.path.join(path,'names_train_all.txt'), 'r') as f:
        for line in f:
            names.append(line.strip())
    config['names_train'] = names
            
    data = np.load(os.path.join(path,'train_data_HCP_' + config['atlas'] + '_resampled_all.npz'))
    train_data = []
    for key in data:
        train_data.append(data[key])
    
    
    all_corr = []
    for data in train_data:
        all_corr.append(get_corr_data(data.T))
    num_corr = len(all_corr[0])
    regions_inds = get_regs(all_corr, int(num_corr/4))
    num_inpp = len(regions_inds)
    n_lat = int(num_inpp/2)
    if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'ASD_DiagNet')):
        os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'ASD_DiagNet'), exist_ok=True) 
    
    model_info = {
        "num_corr": num_corr,
        "regions_inds": regions_inds,
        "num_inpp": num_inpp,
        "n_lat": n_lat,
    }
    
    if config['save_models']: 
        with open(os.path.join(config['path_save'],'models',config['atlas'],'ASD_DiagNet','model_info.pkl'), "wb") as file:
            pickle.dump(model_info, file)
    
    model = MTAutoEncoder(tied=True, num_inputs=num_inpp, num_latent=n_lat, use_dropout=False).to(device)
    criterion_ae = nn.MSELoss(reduction='mean')
    optimizer = optim.SGD(model.fc_encoder.parameters(), lr=config['lr_ae'], momentum=0.9)
    
    dataset = ASDDiagNetDataset(train_data, regions_inds)
    dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, drop_last=True)
    
    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    
    print(f"Total parameters: {total_params:,}")
    print(f"Total parameters (M): {total_params / 1e6:.3f}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    losses = []
    min_loss = 1e5
    with tqdm(total=config['epochs'], desc='(T)') as pbar:
        for epoch in range(1,config['epochs']+1):    
            tic = time.perf_counter()                         
            loss = train(model,epoch,dataloader,config['batch_size'],device,optimizer,criterion_ae)
            losses.append(loss)
            pbar.set_postfix({'loss': loss})
            pbar.update() 
            toc = time.perf_counter()
            if epoch == 1:
                print(f"Elapsed time: {toc - tic:.3f} seconds")
            
            if loss < min_loss:
                min_loss = loss
                best_epoch_model = copy.deepcopy(model.state_dict())
            
        final_epoch_model = copy.deepcopy(model.state_dict())
        if config['save_models']:        
            torch.save(final_epoch_model, os.path.join(config['path_save'],'models',config['atlas'],'ASD_DiagNet','final_epoch_model.pth'))
            torch.save(best_epoch_model, os.path.join(config['path_save'],'models',config['atlas'],'ASD_DiagNet','best_epoch_model.pth'))
        
        results = {}
        results['losses'] = losses
        if config['save_results']:
            if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
                os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
            with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_ASD_DiagNet_results.pkl'), 'wb') as f:
                pickle.dump(results,f)
        return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain ASD_DiagNet on HCP data')

    parser.add_argument('--path_data', type=str,
                        help='Path to the dataset')
    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--lr_ae', type=float, default=0.001)   
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_data': args.path_data,
        'path_save': args.path_save,
        'lr_ae': args.lr_ae,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'device': args.device,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN','AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        results = main(config)


