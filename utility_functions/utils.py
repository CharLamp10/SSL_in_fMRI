parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
from BraGCL_framework.utils import Adjacency_KNN, Binary_adjacency,getEdgeIdxAttr
from BrainMass2.network_dataset import mask_timeseries, mask_timeseries_per, random_timeseries
import torch
import torch.nn.functional as F
from abc import ABC, abstractmethod
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Data,InMemoryDataset
from torch_geometric.data import Dataset as Dataset_geo
from torch_geometric.loader import DataLoader 
import numpy as np
import random
import os
from collections import defaultdict
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.signal import detrend
import scipy.sparse as sp
from nilearn.connectome import ConnectivityMeasure
from datasets import Dataset as arrowDataset
from sklearn.preprocessing import MinMaxScaler
from scipy import sparse
import dgl
import math


class Loss(ABC):
    @abstractmethod
    def compute(self, anchor, sample, pos_mask, neg_mask, *args, **kwargs) -> torch.FloatTensor:
        pass

    def __call__(self, anchor, sample, pos_mask=None, neg_mask=None, *args, **kwargs) -> torch.FloatTensor:
        loss = self.compute(anchor, sample, pos_mask, neg_mask, *args, **kwargs)
        return loss

def _similarity(h1: torch.Tensor, h2: torch.Tensor):
    h1 = F.normalize(h1)
    h2 = F.normalize(h2)
    return h1 @ h2.t()

class InfoNCE(Loss):
    def __init__(self, tau):
        super(InfoNCE, self).__init__()
        self.tau = tau

    def compute(self, anchor, sample, pos_mask, neg_mask, *args, **kwargs):
        sim = _similarity(anchor, sample) / self.tau
        exp_sim = torch.exp(sim) * (pos_mask + neg_mask)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
        loss = log_prob * pos_mask
        loss = loss.sum(dim=1) / pos_mask.sum(dim=1)
        return -loss.mean()

class CustomSampler(ABC):
    def __init__(self, intraview_negs=False):
        self.intraview_negs = intraview_negs

    def __call__(self, anchor, sample, *args, **kwargs):
        ret = self.sample(anchor, sample, *args, **kwargs)
        if self.intraview_negs:
            ret = self.add_intraview_negs(*ret)
        return ret

def get_sampler(mode: str, intraview_negs: bool) -> CustomSampler:
    if mode in {'L2L', 'G2G'}:
        return SameScaleSampler(intraview_negs=intraview_negs)
    else:
        raise RuntimeError(f'unsupported mode: {mode}')

class SameScaleSampler(CustomSampler):
    def __init__(self, *args, **kwargs):
        super(SameScaleSampler, self).__init__(*args, **kwargs)

    def sample(self, anchor, sample, *args, **kwargs):
        assert anchor.size(0) == sample.size(0)
        num_nodes = anchor.size(0)
        device = anchor.device
        pos_mask = torch.eye(num_nodes, dtype=torch.float32, device=device)
        neg_mask = 1. - pos_mask
        return anchor, sample, pos_mask, neg_mask


def add_extra_mask(pos_mask, neg_mask=None, extra_pos_mask=None, extra_neg_mask=None):
    if extra_pos_mask is not None:
        pos_mask = torch.bitwise_or(pos_mask.bool(), extra_pos_mask.bool()).float()
    if extra_neg_mask is not None:
        neg_mask = torch.bitwise_and(neg_mask.bool(), extra_neg_mask.bool()).float()
    else:
        neg_mask = 1. - pos_mask
    return pos_mask, neg_mask

    
class DualBranchContrast(torch.nn.Module):
    def __init__(self, loss: Loss, mode: str, intraview_negs: bool = False, **kwargs):
        super(DualBranchContrast, self).__init__()
        self.loss = loss
        self.mode = mode
        self.sampler = get_sampler(mode, intraview_negs=intraview_negs)
        self.kwargs = kwargs

    def forward(self, h1=None, h2=None, g1=None, g2=None, batch=None, h3=None, h4=None,
                extra_pos_mask=None, extra_neg_mask=None):
        if self.mode == 'L2L':
            assert h1 is not None and h2 is not None
            anchor1, sample1, pos_mask1, neg_mask1 = self.sampler(anchor=h1, sample=h2)
            anchor2, sample2, pos_mask2, neg_mask2 = self.sampler(anchor=h2, sample=h1)
        elif self.mode == 'G2G':
            assert g1 is not None and g2 is not None
            anchor1, sample1, pos_mask1, neg_mask1 = self.sampler(anchor=g1, sample=g2)
            anchor2, sample2, pos_mask2, neg_mask2 = self.sampler(anchor=g2, sample=g1)

        pos_mask1, neg_mask1 = add_extra_mask(pos_mask1, neg_mask1, extra_pos_mask, extra_neg_mask)
        pos_mask2, neg_mask2 = add_extra_mask(pos_mask2, neg_mask2, extra_pos_mask, extra_neg_mask)
        l1 = self.loss(anchor=anchor1, sample=sample1, pos_mask=pos_mask1, neg_mask=neg_mask1, **self.kwargs)
        l2 = self.loss(anchor=anchor2, sample=sample2, pos_mask=pos_mask2, neg_mask=neg_mask2, **self.kwargs)

        return (l1 + l2) * 0.5
    
class ABIDEDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y
    
    
class ABIDEDataset_BAnD(Dataset):
    def __init__(self, data, labels, path, max_length, mode):
        self.data = data
        self.labels = labels
        self.path = path
        self.max_length = max_length
        self.mode = mode

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = np.load(os.path.join(self.path,self.data[idx]))
        if self.mode == 'train':
            if x.shape[-1] < self.max_length:
                repeats = (self.max_length // x.shape[-1]) + 1
                x = np.tile(x, repeats)
                x = x[:,:,:,:self.max_length]
            else:
                start_idx = np.random.randint(0, x.shape[-1] - self.max_length + 1)
                x = x[:, :, :, start_idx:start_idx + self.max_length]
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y
    
class ABIDEDatasetPFN(Dataset):
    def __init__(self, data_paths, transform=None):
        self.data_paths = data_paths

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        data = torch.load(self.data_paths[idx])      
        return data
    
    
def upper_triangular_cosine_similarity(x):
    N, M, D = x.shape
    x_norm = F.normalize(x, p=2, dim=-1)
    cosine_similarity = torch.matmul(x_norm, x_norm.transpose(1, 2))
    triu_indices = torch.triu_indices(M, M, offset=1)
    upper_triangular_values = cosine_similarity[:, triu_indices[0], triu_indices[1]]
    return upper_triangular_values    

def removeDuplicates(names,inds):
    names_batch = []
    for ind in inds:
        names_batch.append(names[ind])
    names_unique,counts = np.unique(names_batch,return_counts=True)
    if len(names_unique) == len(names_batch):
        return inds
    else:
        non_common = list(set(names).symmetric_difference(set(names_batch)))
        positions = np.where(counts>1)[0]
        for pos in positions:
            name_dupl = names_unique[pos]
            pos_name = np.where(np.array(names_batch) == name_dupl)[0][1]
            names_batch[pos_name] = non_common[random.randint(0, len(non_common)-1)]
            possible_pos = np.where(np.array(names) == names_batch[pos_name])[0]
            inds[pos_name] = possible_pos[random.randint(0,len(possible_pos)-1)]
            non_common = list(set(non_common).symmetric_difference(set(names_batch)))
        return inds

def test_augment(data,wind_sizes,num_winds,max_length):
    windows_all = []
    for wind_size in wind_sizes:
        windows = []
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = torch.zeros(max_length,data.shape[1])
            temp[:wind_size] = data[i:i+wind_size]
            windows.append(temp)
        windows_all.append(torch.stack(windows))
    return torch.cat(windows_all,dim=0)



def test_augment_AE(data,wind_sizes,num_winds,max_length):
    for wind_size in wind_sizes:
        windows = []
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = torch.zeros(max_length,data.shape[1])
            temp[:wind_size] = data[i:i+wind_size]
            windows.append(temp)
    return torch.stack(windows)

def test_augment_PFN(data,wind_sizes,num_winds,max_length):
    windows_all = []
    for wind_size in wind_sizes:
        windows = []
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            windows.append(data[i:i+wind_size])
        windows_all.append(torch.stack(windows).squeeze().permute(0,2,3,4,1))
    return windows_all


def augment(data, train_length_limits, device):
    data = data.to(device)  
    max_length = train_length_limits[-1]
    batch_size, _, feat_dim = data.shape
    data1 = torch.zeros((batch_size, max_length, feat_dim), device=device)
    data2 = torch.zeros((batch_size, max_length, feat_dim), device=device)

    for i, dat in enumerate(data):
        zero_rows = torch.all(dat == 0, dim=1)
        zero_row_indices = torch.where(zero_rows)[0]
        if len(zero_row_indices) > 0:
            dat = dat[:torch.min(zero_row_indices), :]

        low_limit = train_length_limits[0]
        up_limit = min(dat.shape[0], train_length_limits[1])

        length1 = torch.randint(low_limit, up_limit, (1,), device=device).item()
        length2 = torch.randint(low_limit, up_limit, (1,), device=device).item()

        a11, a12 = length1 // 2 + 1, dat.shape[0] - length1 // 2 - 2
        a21, a22 = length2 // 2 + 1, dat.shape[0] - length2 // 2 - 2

        # Compute 100 alternative distances on GPU
        c1_candidates = torch.randint(a11, max(a12, a11 + 1), (100,), device=device)
        c2_candidates = torch.randint(a21, max(a22, a21 + 1), (100,), device=device)
        dists = torch.abs(c1_candidates - c2_candidates)

        # Select the maximum distance
        max_pos = torch.argmax(dists).item()
        c1, c2 = c1_candidates[max_pos].item(), c2_candidates[max_pos].item()

        # Slice & store in preallocated tensors
        if length1 % 2 == 0:
            data1[i, :length1, :] = dat[c1 - length1 // 2 : c1 + length1 // 2, :]
        else:
            data1[i, :length1, :] = dat[c1 - length1 // 2 : c1 + length1 // 2 + 1, :]

        if length2 % 2 == 0:
            data2[i, :length2, :] = dat[c2 - length2 // 2 : c2 + length2 // 2, :]
        else:
            data2[i, :length2, :] = dat[c2 - length2 // 2 : c2 + length2 // 2 + 1, :]

    return [data1, data2]

'''
def augment_hcp(data, train_length_limits, device):
    max_length = train_length_limits[-1]   
    data1 = []
    data2 = []
    
    for dat in data:
        dat = dat.to(device)
        length1 = torch.randint(train_length_limits[0], train_length_limits[-1], (1,), device=device).item()
        length2 = torch.randint(train_length_limits[0], train_length_limits[-1], (1,), device=device).item()
        
        a11 = length1 // 2 + 1
        a12 = dat.shape[0] - (length1 // 2 + 2)
        a21 = length2 // 2 + 1
        a22 = dat.shape[0] - (length2 // 2 + 2)
        
        c1 = torch.randint(a11, a12 + 1, (1,), device=device).item() if a12 > a11 else a11
        c2 = torch.randint(a21, a22 + 1, (1,), device=device).item() if a22 > a21 else a21  
        
        c1s = torch.zeros(100, device=device, dtype=torch.int64)
        c2s = torch.zeros(100, device=device, dtype=torch.int64)
        dists = torch.zeros(100, device=device, dtype=torch.int64)
        
        for i in range(100):
            c1 = torch.randint(a11, a12 + 1, (1,), device=device).item() if a12 > a11 else a11
            c2 = torch.randint(a21, a22 + 1, (1,), device=device).item() if a22 > a21 else a21
            c1s[i] = c1
            c2s[i] = c2
            dists[i] = abs(c1 - c2)
        
        max_pos = torch.argmax(dists)
        c1 = c1s[max_pos].item()
        c2 = c2s[max_pos].item()
        
        temp = torch.zeros((max_length, dat.shape[1]), device=device)
        if length1 % 2 == 0:
            temp[:length1, :] = dat[c1 - length1 // 2:c1 + length1 // 2, :]
        else:
            temp[:length1, :] = dat[c1 - length1 // 2:c1 + length1 // 2 + 1, :]
        data1.append(temp)
        
        temp = torch.zeros((max_length, dat.shape[1]), device=device)
        if length2 % 2 == 0:
            temp[:length2, :] = dat[c2 - length2 // 2:c2 + length2 // 2, :]
        else:
            temp[:length2, :] = dat[c2 - length2 // 2:c2 + length2 // 2 + 1, :]
        data2.append(temp)
        
    data1 = torch.stack(data1, dim=0)
    data2 = torch.stack(data2, dim=0)
    
    return [data1, data2]


def augment_hcp_old(data, train_length_limits, device):
    max_length = train_length_limits[-1]   
    data1 = []
    data2 = []
    for dat in data:
        length1 = random.randint(train_length_limits[0],train_length_limits[-1]-1)
        length2 = random.randint(train_length_limits[0],train_length_limits[-1]-1)

        a11 = int(length1/2+1)
        a12 = dat.shape[0]-int(length1/2+2)
        a21 = int(length2/2+1)
        a22 = dat.shape[0]-int(length2/2+2)
        if a12 > a11:
            c1 = random.randint(a11,a12)
        else:
            c1 = a11
        if a22 > a21:
            c2 = random.randint(a21,a22)   
        else:
            c2 = a21  
        counter = 0            
        c1s = [c1]
        c2s = [c2]
        dists = [abs(c1 - c2)]
        while counter < 100:
            if a12 > a11:
                c1 = random.randint(a11,a12)
            else:
                c1 = a11
            if a22 > a21:
                c2 = random.randint(a21,a22)   
            else:
                c2 = a21
            c1s.append(c1)
            c2s.append(c2)
            dists.append(abs(c1 - c2))
            counter = counter + 1
        max_dist = max(dists)
        max_pos = dists.index(max_dist)
        c1 = c1s[max_pos]
        c2 = c2s[max_pos]
        temp = torch.zeros(max_length,dat.shape[1])
        if length1 % 2 == 0:
            temp[:length1,:] = dat[c1-int(length1/2):c1+int(length1/2),:]
        else:
            temp[:length1,:] = dat[c1-int(length1/2):c1+int(length1/2)+1,:]
        data1.append(temp) 
        temp = torch.zeros(max_length,dat.shape[1])
        if length2 % 2 == 0:
            temp[:length2,:] = dat[c2-int(length2/2):c2+int(length2/2),:]
        else:
            temp[:length2,:] = dat[c2-int(length2/2):c2+int(length2/2)+1,:]
        data2.append(temp)
    data1 = torch.stack(data1).to(device)
    data2 = torch.stack(data2).to(device)
    return [data1,data2]


def augment_hcp_BO(data, train_length_limits, cat, device):
    max_length = train_length_limits[-1]
    min_length = train_length_limits[0]
    if cat == 'DCSL' or cat == 'both':
        data1 = []
        data2 = []
        for dat in data:
            length = random.randint(min_length,max_length-1)
            a1 = int(length/2+1)
            a2 = dat.shape[0]-int(length/2+2)
            if a2 > a1:
                c1 = random.randint(a1,a2)
                c2 = random.randint(a1,a2)
            else:
                c1 = a1
                c2 = a2
            counter = 0            
            c1s = [c1]
            c2s = [c2]
            dists = [abs(c1 - c2)]
            while counter < 100:
                if a2 > a1:
                    c1 = random.randint(a1,a2)
                    c2 = random.randint(a1,a2)
                else:
                    c1 = a1
                    c2 = a2
                c1s.append(c1)
                c2s.append(c2)
                dists.append(abs(c1 - c2))
                counter = counter + 1
            max_dist = max(dists)
            max_pos = dists.index(max_dist)
            c1 = c1s[max_pos]
            c2 = c2s[max_pos]
            temp = torch.zeros(max_length,dat.shape[1])
            if length % 2 == 0:
                temp[:length,:] = dat[c1-int(length/2):c1+int(length/2),:]
            else:
                temp[:length,:] = dat[c1-int(length/2):c1+int(length/2)+1,:]
            data1.append(temp) 
            temp = torch.zeros(max_length,dat.shape[1])
            if length % 2 == 0:
                temp[:length,:] = dat[c2-int(length/2):c2+int(length/2),:]
            else:
                temp[:length,:] = dat[c2-int(length/2):c2+int(length/2)+1,:]
            data2.append(temp)
        data1 = torch.stack(data1).to(device)
        data2 = torch.stack(data2).to(device)
            
    if cat == 'SCDL' or cat == 'both':
        data3 = []
        data4 = []
        for dat in data:
            length1 = random.randint(train_length_limits[0],train_length_limits[-1]-1)
            length2 = random.randint(train_length_limits[0],train_length_limits[-1]-1)       
            length = max([length1,length2])
            a1 = int(length/2+1)
            a2 = dat.shape[0]-int(length/2+1)
            c = random.randint(a1,a2)
            temp = torch.zeros(max_length,dat.shape[1])
            if length1 % 2 == 0:
                temp[:length1,:] = dat[c-int(length1/2):c+int(length1/2),:]
            else:
                temp[:length1,:] = dat[c-int(length1/2):c+int(length1/2)+1,:]
            data3.append(temp) 
            temp = torch.zeros(max_length,dat.shape[1])
            if length2 % 2 == 0:
                temp[:length2,:] = dat[c-int(length2/2):c+int(length2/2),:]
            else:
                temp[:length2,:] = dat[c-int(length2/2):c+int(length2/2)+1,:]
            data4.append(temp)
        data3 = torch.stack(data3).to(device)
        data4 = torch.stack(data4).to(device)
        
    if cat == 'DCDL':
        data1 = []
        data2 = []
        for dat in data:
            length1 = random.randint(train_length_limits[0],train_length_limits[-1]-1)
            length2 = random.randint(train_length_limits[0],train_length_limits[-1]-1)
            
            a11 = int(length1/2+1)
            a12 = dat.shape[0]-int(length1/2+2)
            a21 = int(length2/2+1)
            a22 = dat.shape[0]-int(length2/2+2)
            if a12 > a11:
                c1 = random.randint(a11,a12)
            else:
                c1 = a11
            if a22 > a21:
                c2 = random.randint(a21,a22)   
            else:
                c2 = a21  
            counter = 0            
            c1s = [c1]
            c2s = [c2]
            dists = [abs(c1 - c2)]
            while counter < 100:
                if a12 > a11:
                    c1 = random.randint(a11,a12)
                else:
                    c1 = a11
                if a22 > a21:
                    c2 = random.randint(a21,a22)   
                else:
                    c2 = a21
                c1s.append(c1)
                c2s.append(c2)
                dists.append(abs(c1 - c2))
                counter = counter + 1
            max_dist = max(dists)
            max_pos = dists.index(max_dist)
            c1 = c1s[max_pos]
            c2 = c2s[max_pos]
            temp = torch.zeros(max_length,dat.shape[1])
            if length1 % 2 == 0:
                temp[:length1,:] = dat[c1-int(length1/2):c1+int(length1/2),:]
            else:
                temp[:length1,:] = dat[c1-int(length1/2):c1+int(length1/2)+1,:]
            data1.append(temp) 
            temp = torch.zeros(max_length,dat.shape[1])
            if length2 % 2 == 0:
                temp[:length2,:] = dat[c2-int(length2/2):c2+int(length2/2),:]
            else:
                temp[:length2,:] = dat[c2-int(length2/2):c2+int(length2/2)+1,:]
            data2.append(temp)
        data1 = torch.stack(data1).to(device)
        data2 = torch.stack(data2).to(device)
    return [data1,data2]



def augment_old(data, train_length_limits, max_length, device):      
    data1 = []
    data2 = []
    for dat in data:
        zero_rows = torch.all(dat == 0, dim=1)
        zero_row_indices = torch.where(zero_rows)[0]
        if len(zero_row_indices) > 0:
            dat = dat[:torch.min(zero_row_indices),:]
        low_limit = train_length_limits[0]
        up_limit = np.min([dat.shape[0], train_length_limits[1]])
        length1 = random.randint(low_limit, up_limit-1)
        length2 = random.randint(low_limit, up_limit-1)

        a11 = int(length1/2+1)
        a12 = dat.shape[0]-int(length1/2+2)
        a21 = int(length2/2+1)
        a22 = dat.shape[0]-int(length2/2+2)
        if a12 > a11:
            c1 = random.randint(a11,a12)
        else:
            c1 = a11
        if a22 > a21:
            c2 = random.randint(a21,a22)   
        else:
            c2 = a21
        counter = 0            
        c1s = [c1]
        c2s = [c2]
        dists = [abs(c1 - c2)]
        while counter < 100:
            if a12 > a11:
                c1 = random.randint(a11,a12)
            else:
                c1 = a11
            if a22 > a21:
                c2 = random.randint(a21,a22)   
            else:
                c2 = a21
            c1s.append(c1)
            c2s.append(c2)
            dists.append(abs(c1 - c2))
            counter = counter + 1
        max_dist = max(dists)
        max_pos = dists.index(max_dist)
        c1 = c1s[max_pos]
        c2 = c2s[max_pos]
        temp = torch.zeros(max_length,dat.shape[1])
        if length1 % 2 == 0:
            temp[:length1,:] = dat[c1-int(length1/2):c1+int(length1/2),:]
        else:
            temp[:length1,:] = dat[c1-int(length1/2):c1+int(length1/2)+1,:]
        data1.append(temp) 
        temp = torch.zeros(max_length,dat.shape[1])
        if length2 % 2 == 0:
            temp[:length2,:] = dat[c2-int(length2/2):c2+int(length2/2),:]
        else:
            temp[:length2,:] = dat[c2-int(length2/2):c2+int(length2/2)+1,:]
        data2.append(temp)
    data1 = torch.stack(data1).to(device)
    data2 = torch.stack(data2).to(device)
    return [data1,data2]


def augment(data, train_length_limits, max_length, device):
    data = data.to(device)  

    batch_size, _, feat_dim = data.shape  # Extract batch size & feature dimension
    data1 = torch.zeros((batch_size, max_length, feat_dim), device=device)
    data2 = torch.zeros((batch_size, max_length, feat_dim), device=device)

    for i, dat in enumerate(data):
        zero_rows = torch.all(dat == 0, dim=1)
        zero_row_indices = torch.where(zero_rows)[0]
        if len(zero_row_indices) > 0:
            dat = dat[:torch.min(zero_row_indices), :]

        low_limit = train_length_limits[0]
        up_limit = min(dat.shape[0], train_length_limits[1])

        length1 = torch.randint(low_limit, up_limit, (1,), device=device).item()
        length2 = torch.randint(low_limit, up_limit, (1,), device=device).item()

        a11, a12 = length1 // 2 + 1, dat.shape[0] - length1 // 2 - 2
        a21, a22 = length2 // 2 + 1, dat.shape[0] - length2 // 2 - 2

        # Compute 100 alternative distances on GPU
        c1_candidates = torch.randint(a11, max(a12, a11 + 1), (100,), device=device)
        c2_candidates = torch.randint(a21, max(a22, a21 + 1), (100,), device=device)
        dists = torch.abs(c1_candidates - c2_candidates)

        # Select the maximum distance
        max_pos = torch.argmax(dists).item()
        c1, c2 = c1_candidates[max_pos].item(), c2_candidates[max_pos].item()

        # Slice & store in preallocated tensors
        if length1 % 2 == 0:
            data1[i, :length1, :] = dat[c1 - length1 // 2 : c1 + length1 // 2, :]
        else:
            data1[i, :length1, :] = dat[c1 - length1 // 2 : c1 + length1 // 2 + 1, :]

        if length2 % 2 == 0:
            data2[i, :length2, :] = dat[c2 - length2 // 2 : c2 + length2 // 2, :]
        else:
            data2[i, :length2, :] = dat[c2 - length2 // 2 : c2 + length2 // 2 + 1, :]

    return [data1, data2]


def test_augment_overlap_old(data, wind_sizes, overlap, min_length, max_length):
    zero_rows = torch.all(data == 0, dim=1)
    zero_row_indices = torch.where(zero_rows)[0]
    if len(zero_row_indices) > 0:
        data = data[:torch.min(zero_row_indices),:]
    windows_all = []
    for i in range(len(wind_sizes)-1):
        if int(data.shape[0]/wind_sizes[i+1]) >= min_length:
            if wind_sizes[i] < min_length:
                wind_size = random.randint(min_length,int(data.shape[0]/wind_sizes[i+1]))  
            else:
                wind_size = random.randint(int(data.shape[0]/wind_sizes[i]),int(data.shape[0]/wind_sizes[i+1]))  
            windows = []
            step_size = int(wind_size * (1 - overlap))
            for i in range(0, data.shape[0] - wind_size + 1, step_size):
                temp = torch.zeros(max_length, data.shape[1])
                temp[:wind_size] = data[i:i + wind_size]
                windows.append(temp)
            windows_all.append(torch.stack(windows))
        else:
            continue
                
    return torch.cat(windows_all, dim=0)


def test_augment_overlap(data, wind_sizes, overlap, min_length, max_length, device):
    data = data.to(device)  

    zero_rows = torch.all(data == 0, dim=1)
    zero_row_indices = torch.where(zero_rows)[0]
    if len(zero_row_indices) > 0:
        data = data[:torch.min(zero_row_indices), :]

    windows_all = []
    data_len = data.shape[0]

    for i in range(len(wind_sizes) - 1):
        if data_len // wind_sizes[i+1] >= min_length:
            wind_size_min = max(min_length, wind_sizes[i])
            wind_size_max = min(data_len // wind_sizes[i+1], data_len)
            wind_size = torch.randint(wind_size_min, wind_size_max + 1, (1,), device=device).item()

            step_size = int(wind_size * (1 - overlap))
            num_windows = max(1, (data_len - wind_size) // step_size + 1)

            indices = torch.arange(0, num_windows * step_size, step_size, device=device).unsqueeze(1)
            range_indices = torch.arange(wind_size, device=device).unsqueeze(0)
            window_indices = indices + range_indices  # Shape: (num_windows, wind_size)

            windows = data[window_indices]  # Gather windows using tensor indexing

            # Pad windows to max_length (if needed)
            pad_size = max_length - wind_size
            if pad_size > 0:
                pad_tensor = torch.zeros((windows.shape[0], pad_size, data.shape[1]), device=device)
                windows = torch.cat((windows, pad_tensor), dim=1)

            windows_all.append(windows)

    return torch.cat(windows_all, dim=0) if windows_all else torch.empty(0, max_length, data.shape[1], device=device)
'''

def custom_train_test_split(X, y, test_size=0.15, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)

    class_0_indices = np.where(y == 0)[0]
    class_1_indices = np.where(y == 1)[0]
    
    n_val_samples_per_class = min(len(class_0_indices), len(class_1_indices), int(test_size * len(X) / 2))

    val_class_0_indices = np.random.choice(class_0_indices, n_val_samples_per_class, replace=False)
    val_class_1_indices = np.random.choice(class_1_indices, n_val_samples_per_class, replace=False)

    val_indices = np.concatenate([val_class_0_indices, val_class_1_indices])

    train_indices = np.setdiff1d(np.arange(len(X)), val_indices)

    X_train = [X[i] for i in train_indices]
    X_val = [X[i] for i in val_indices]
    y_train, y_val = y[train_indices], y[val_indices]

    return X_train, X_val, y_train, y_val, train_indices, val_indices


def repeat_to_fill(x):
    batch_size, seq_len, num_channels = x.shape
    new_x = torch.zeros_like(x)
    for i in range(batch_size):
        nonzero_rows = (x[i] != 0).any(dim=1)
        N = nonzero_rows.sum().item()
        if N == 0:
            continue
        signal = x[i, :N,:]
        if seq_len // N > 1:
            for i in range(seq_len // N):
                if i == 0:
                    new_signal = torch.concat((signal,signal),dim=0)
                elif i < seq_len // N - 1:
                    new_signal = torch.concat((new_signal,signal),dim=0)
                else:
                    new_signal = torch.concat((new_signal,signal[:seq_len-new_signal.shape[0],:]),dim=0)
        elif seq_len // N == 1: 
            new_signal = torch.concat((signal,signal[:seq_len-signal.shape[0],:]),dim=0)
        else:
            new_signal = signal
        new_x[i] = new_signal
    return new_x


def PCC(X):
    M, N = X.shape
    mean = X.mean(dim=1, keepdim=True)
    X_centered = X - mean
    std = X_centered.std(dim=1, unbiased=True, keepdim=True)
    std[std == 0] = 1
    Z = X_centered / std
    corr_matrix = torch.matmul(Z, Z.T) / (N - 1)
    return corr_matrix

def augment_VAE(data,a,b,device):
    x = []
    for dat in data:
        length = random.randint(a, b)  # Random length in [a, b]
        max_start = dat.shape[0] - length  # Ensure it fits within the tensor
        start = random.randint(0, max_start)  # Random start index
        dat = dat[start:start + length,:]
        corr = PCC(dat.T)
        triu_indices = torch.triu_indices(corr.shape[0], corr.shape[0], offset=1)
        upper_triangular_values = corr[triu_indices[0], triu_indices[1]]
        x.append(upper_triangular_values)
    return torch.stack(x).float().to(device)


def test_augment_PCC(data,wind_sizes,num_winds):
    new_data = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            segment = data[i:i+wind_size]
            corr = np.corrcoef(segment.T)
            triu_indices = np.triu_indices(corr.shape[0], k=1)
            upper_triangular_values = corr[triu_indices[0], triu_indices[1]]
            new_data.append(upper_triangular_values)
    return np.stack(new_data)


def test_augment_dFC(data,wind_sizes,num_winds):
    new_data = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            segment = data[i:i+wind_size]
            G = np.corrcoef(segment.T)
            G_inv = np.linalg.pinv(G)
            I = np.eye(G.shape[0])
            G_minus_I = G - I
            diag_term = np.diag((G_minus_I @ G))
            S = (G_minus_I + np.diag(diag_term)) @ G_inv
            triu_indices = np.triu_indices(S.shape[0], k=1)
            upper_triangular_values = S[triu_indices[0], triu_indices[1]]
            new_data.append(upper_triangular_values)
    return np.stack(new_data)

def stratified_group_train_test_split(X, y, groups, test_size, random_state=None):
    group_to_indices = defaultdict(list)
    group_to_label = {}
    
    for i,g in enumerate(groups):
        group_to_indices[g].append(i)
        if g not in group_to_label:
            group_to_label[g] = y[i]
        
    unique_groups = np.array(list(group_to_indices.keys()))
    group_labels = np.array([group_to_label[g] for g in unique_groups])
    
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    group_train_idx, group_test_idx = next(splitter.split(unique_groups, group_labels))
    
    train_indices = []
    test_indices = []
    
    for g in unique_groups[group_train_idx]:
        train_indices.extend(group_to_indices[g])
    for g in unique_groups[group_test_idx]:
        test_indices.extend(group_to_indices[g])
    
    return (
        np.array(X)[train_indices],
        np.array(X)[test_indices],
        np.array(y)[train_indices],
        np.array(y)[test_indices],
        train_indices,
        test_indices
        )
    
class BraGCLDataset(Dataset_geo):
    def __init__(self, signals, labels, names):
        self.signals = signals
        self.labels = labels
        self.names = names

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        name = self.names[idx]
        min_indexes = np.where(np.all(signal == 0, axis=1))
        if min_indexes[0].shape[0] != 0:
            min_index = np.min(min_indexes)
            signal = signal[:min_index,:] 
        pcc = np.corrcoef(signal.T)
        cor_adj = Adjacency_KNN(np.expand_dims(pcc, axis=0))
        bi_adj = Binary_adjacency(cor_adj)
        cor_adj = torch.squeeze(torch.Tensor(cor_adj))
        bi_adj = torch.squeeze(torch.Tensor(bi_adj))
        label = torch.squeeze(torch.tensor(label, dtype=torch.long))
        edge_index, edge_attr = getEdgeIdxAttr(bi_adj)
        data = Data(num_nodes=cor_adj.shape[1],x=bi_adj, y=label, edge_index=edge_index, edge_attr=edge_attr)
        return data,name


class RelativeLossImprovement:
    def __init__(self, patience=5, min_improvement=0.005):  # 0.5%
        self.patience = patience
        self.min_improvement = min_improvement
        self.last_loss = None
        self.counter = 0

    def step(self, loss):
        if self.last_loss is None:
            self.last_loss = loss
            return False
        rel_change = (self.last_loss - loss) / max(abs(self.last_loss), 1e-8)
        if rel_change < self.min_improvement:
            self.counter += 1
        else:
            self.counter = 0
            self.last_loss = loss
        return self.counter >= self.patience


class BatchSampler(Sampler):
    def __init__(self, names, batch_size, shuffle=True, drop_last=True):
        for i,name in enumerate(names):
            pos = name.find('_')
            if pos != -1:
                name = name[:pos]
                names[i] = name
        self.names = names
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.name_to_indices = defaultdict(list)
        for idx, name in enumerate(names):
            self.name_to_indices[name].append(idx)

        self.unique_names = list(np.unique(names))

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.unique_names)

        # Flatten name-grouped indices into batches
        batch = []
        name_in_batch = set()

        for name in self.unique_names:
            indices = self.name_to_indices[name]
            random.shuffle(indices)

            if name in name_in_batch:
                continue

            batch.append(indices[0])
            name_in_batch.add(name)

            if len(batch) == self.batch_size:
                yield batch
                batch = []
                name_in_batch = set()
                
        if not self.drop_last and len(batch) > 0:
            yield batch
            batch = []
            name_in_batch = set()

    def __len__(self):
        return (len(self.unique_names) + self.batch_size - 1) // self.batch_size
    

def test_augment_BraGCL(data,wind_sizes,num_winds):
    windows = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size]
            pcc = np.corrcoef(temp.T)
            cor_adj = torch.Tensor(Adjacency_KNN(np.expand_dims(pcc, axis=0)))
            bi_adj = torch.Tensor(Binary_adjacency(cor_adj))
            edge_index, edge_attr = getEdgeIdxAttr(bi_adj[0])
            g = Data(num_nodes=cor_adj.shape[1],x=bi_adj[0], edge_index=edge_index, edge_attr=edge_attr)
            windows.append(g)
    data_loader = DataLoader(windows, batch_size=len(windows))
    windows = next(iter(data_loader))
    return windows


class GCDADataset(Dataset):
    def __init__(self, signals, labels, names):
        self.signals = signals
        self.labels = labels
        self.names = names

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        name = self.names[idx]
        pc = np.corrcoef(signal.T)
        pc = np.nan_to_num(pc)
        pc = abs(pc)              
        E = torch.from_numpy(pc)
        E = torch.where(E >= 0.3, torch.tensor(1.0), torch.tensor(0.0)).long()
        E = F.one_hot(E, num_classes=2)  
        X = torch.from_numpy(pc)
        y_0 = torch.zeros([0]).float()
        y = torch.from_numpy(y_0.numpy())
        label = torch.squeeze(torch.tensor(label, dtype=torch.long))
        return X, E, y, label, name
    
class GCDADataset2(Dataset):
    def __init__(self, signals, labels):
        self.signals = signals
        self.labels = labels

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        min_index = np.min(np.where(np.all(signal == 0, axis=1)))
        signal = signal[:min_index,:] 
        pc = np.corrcoef(signal.T)
        pc = np.nan_to_num(pc)
        pc = abs(pc)              
        E = torch.from_numpy(pc)
        E = torch.where(E >= 0.3, torch.tensor(1.0), torch.tensor(0.0)).long()
        X = torch.from_numpy(pc)
        E = E.unsqueeze(0)
        X = X.unsqueeze(0)
        label = torch.squeeze(torch.tensor(label, dtype=torch.long))
        return X, E, label


def test_augment_GCDA(data,wind_sizes,num_winds):
    windows = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size]
            pc = np.corrcoef(temp.T)
            pc = np.nan_to_num(pc)
            pc = abs(pc)              
            E=pc.copy()
            E=np.where(E >= 0.3, 1,0)
            E = torch.from_numpy(E)
            X = torch.from_numpy(pc)
            E = E.unsqueeze(0)
            X = X.unsqueeze(0)
            windows.append((X,E))
    windows = list(zip(*windows))
    windows = [torch.stack(group, dim=0) for group in windows]
    return windows


def GCDA_dims(atlas):
    if atlas == 'AAL3':
        roi_num = 166
    elif atlas == 'AICHA':
        roi_num = 384
    elif atlas == 'BN': 
        roi_num = 246
    elif atlas == 'AAL':
        roi_num = 116
    elif atlas == 'SCH':
        roi_num = 100
    elif atlas == 'A424':
        roi_num = 424
    A20 = np.random.rand(10, 320, roi_num)
    pc_l = []
    y_list = []      
    for i in range(len(A20)): 
        pc = np.corrcoef(A20[i].T)
        pc = np.nan_to_num(pc)
        pc = abs(pc)         
        pc_l.append(pc)
        y_0 = torch.zeros([0]).float()
        y_np = y_0.numpy()
        y_list.append(y_np)
    X = np.array(pc_l) 
    E = torch.from_numpy(X)
    E = torch.where(E >= 0.3, torch.tensor(1.0), torch.tensor(0.0)).long()
    E = F.one_hot(E, num_classes=2)
    y = np.array(y_list) 
    X = torch.from_numpy(X)
    y = torch.from_numpy(y)
    return  X,E,y
    
class UCGLDataset(Dataset):
    def __init__(self, signals, labels, names):
        self.signals = signals
        self.labels = labels
        self.names = names

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        name = self.names[idx]
        T = signal.shape[0]
        S = int(0.9*T)
        data1 = signal[:S,:]
        data2 = signal[-S:,:]
        data1 = torch.from_numpy(data1).unsqueeze(0).unsqueeze(-1)
        data2 = torch.from_numpy(data2).unsqueeze(0).unsqueeze(-1)
        y = torch.squeeze(torch.tensor(label, dtype=torch.long))
        return data1, data2, y, name
    
class UCGLDataset2(Dataset):
    def __init__(self, signals, labels, names):
        for i,signal in enumerate(signals):
            min_index = np.min(np.where(np.all(signal == 0, axis=1)))
            signals[i] = signal[:min_index,:] 
        self.signals = signals
        self.labels = labels

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        data = torch.from_numpy(signal).unsqueeze(0).unsqueeze(-1)
        y = torch.squeeze(torch.tensor(label, dtype=torch.long))
        return data, y


def test_augment_UCGL(data,wind_sizes,num_winds):
    windows_all = []
    for wind_size in wind_sizes:
        windows = []
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size]
            windows.append(torch.from_numpy(temp).float().unsqueeze(0).unsqueeze(-1))
        windows_all.append(torch.stack(windows))
    return windows_all    

def LoadAllUCGL(signals):
    data_alla1 = None
    data_alla2 = None
    
    for i in range(len(signals)): #subjects
        signal = signals[i]
        T = signal.shape[0]
        S = int(0.9*T)
        X1=signal[:S,:]
        X2=signal[-S:,:]
        
        if data_alla1 is None:              
           data_alla1 = X1
        else:
           data_alla1 = np.concatenate((data_alla1, X1), axis=0)
           
        if data_alla2 is None:              
           data_alla2 = X2
        else:
           data_alla2 = np.concatenate((data_alla2, X2), axis=0) 
    return data_alla1, data_alla2
    

class GroupedBatchSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.batch_size = batch_size
        self.groups = defaultdict(list)

        # Group indices by T
        for idx in range(len(dataset)):
            T = dataset.signals[idx].shape[0]
            self.groups[T].append(idx)

        # Store ordered list of groups
        self.group_keys = sorted(self.groups.keys())

    def __iter__(self):
        for T in self.group_keys:
            indices = self.groups[T]
            # full batches
            for i in range(0, len(indices), self.batch_size):
                yield indices[i:i+self.batch_size]

    def __len__(self):
        return sum(math.ceil(len(v) / self.batch_size) for v in self.groups.values())


def compute_alff_falff(AllVolume, ASamplePeriod, HighCutoff, LowCutoff):

    sampleFreq = 1.0 / ASamplePeriod
    sampleLength = AllVolume.shape[0]
    paddedLength = 2**int(np.ceil(np.log2(sampleLength)))

    if LowCutoff >= sampleFreq / 2:
        idx_LowCutoff = paddedLength // 2 + 1
    else:
        idx_LowCutoff = int(np.ceil(LowCutoff * paddedLength * ASamplePeriod + 1))

    if (HighCutoff >= sampleFreq / 2) or (HighCutoff == 0):
        idx_HighCutoff = paddedLength // 2 + 1
    else:
        idx_HighCutoff = int(np.fix(HighCutoff * paddedLength * ASamplePeriod + 1))
        
    AllVolume = detrend(AllVolume, axis=0)


    # Zero padding
    padding = paddedLength - sampleLength
    if padding > 0:
        AllVolume = np.vstack([AllVolume, np.zeros((padding, AllVolume.shape[1]))])

    AllVolume = 2 * np.abs(np.fft.fft(AllVolume, axis=0)) / sampleLength

    ALFF_2D = AllVolume[idx_LowCutoff:idx_HighCutoff, :].mean(axis=0)

    return ALFF_2D

class AGCLDataset(InMemoryDataset):
    def __init__(self, root, data, atlas, transform=None, pre_transform=None):
        self.root = root
        self.data = data
        self.atlas = atlas

        super(AGCLDataset, self).__init__(root,transform, pre_transform)
        path = os.path.join(self.processed_dir, 'data_' + atlas + '.pt')
        self.data, self.slices = torch.load(path)

    @property
    def processed_dir(self):
        return os.path.join(self.root, 'processed')
    
    @property
    def processed_file_names(self):
        return  'data_' + self.atlas + '.pt'


    def process(self):
        atlas = self.atlas
        data_list = []
        for data in self.data:  
            pcc = np.corrcoef(data.T)
            alff_s5 = compute_alff_falff(data, 1.5, 0.027, 0.01)
            alff_s4 = compute_alff_falff(data, 1.5, 0.073, 0.027)
            alff_classic = compute_alff_falff(data, 1.5, 0.08, 0.01)
            alffs = np.stack([alff_s5, alff_s4, alff_classic])
            alffs = (alffs - np.min(alffs))/(np.max(alffs) - np.min(alffs))
            alffs = alffs.T
            pcc -= np.eye(pcc.shape[0])
            pcc /= np.max(np.abs(pcc))
            pcc += np.eye(pcc.shape[0])  
            x = np.nan_to_num(alffs)
            x = torch.Tensor(x)

            edge_index = pcc

            edge_index = np.nan_to_num(edge_index)
            edge_index_temp = sp.coo_matrix(edge_index)
            edge_weight = torch.Tensor(edge_index_temp.data)

            edge_index = torch.Tensor(edge_index)  
            edge_index = edge_index.nonzero(as_tuple=False).t().contiguous()
            num_nodes = int(edge_index.max()) + 1

            data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight,y=0)

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)
            data_list.append(data)
        
        torch.save(self.collate(data_list),
                os.path.join(self.processed_dir, 'data_' + atlas + '.pt'))

    def __repr__(self):
        return '{}({})'.format(self.name, len(self))

class AGCLDataset2(Dataset_geo):
    def __init__(self, signals, labels):
        self.signals = signals
        self.labels = labels

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        label = torch.squeeze(torch.tensor(label, dtype=torch.long))
        min_index = np.min(np.where(np.all(signal == 0, axis=1)))
        signal = signal[:min_index,:]
        pcc = np.corrcoef(signal.T)
        alff_s5 = compute_alff_falff(signal, 1.5, 0.027, 0.01)
        alff_s4 = compute_alff_falff(signal, 1.5, 0.073, 0.027)
        alff_classic = compute_alff_falff(signal, 1.5, 0.08, 0.01)
        alffs = np.stack([alff_s5, alff_s4, alff_classic])
        alffs = (alffs - np.min(alffs))/(np.max(alffs) - np.min(alffs))
        alffs = alffs.T
        pcc -= np.eye(pcc.shape[0])
        pcc /= np.max(np.abs(pcc))
        pcc += np.eye(pcc.shape[0])  
        x = np.nan_to_num(alffs)
        x = torch.Tensor(x)
        edge_index = pcc
        edge_index = np.nan_to_num(edge_index)
        edge_index_temp = sp.coo_matrix(edge_index)
        edge_weight = torch.Tensor(edge_index_temp.data)
        edge_index = torch.Tensor(edge_index)  
        edge_index = edge_index.nonzero(as_tuple=False).t().contiguous()
        data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight,y=label)
        return data


def test_augment_A_GCL(data,wind_sizes,num_winds):
    windows = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size]
            pcc = np.corrcoef(temp.T)
            alff_s5 = compute_alff_falff(temp, 1.5, 0.027, 0.01)
            alff_s4 = compute_alff_falff(temp, 1.5, 0.073, 0.027)
            alff_classic = compute_alff_falff(temp, 1.5, 0.08, 0.01)
            alffs = np.stack([alff_s5, alff_s4, alff_classic])
            alffs = (alffs - np.min(alffs))/(np.max(alffs) - np.min(alffs))
            alffs = alffs.T
            pcc -= np.eye(pcc.shape[0])
            pcc /= np.max(np.abs(pcc))
            pcc += np.eye(pcc.shape[0])  
            x = np.nan_to_num(alffs)
            x = torch.Tensor(x)
            edge_index = pcc
            edge_index = np.nan_to_num(edge_index)
            edge_index_temp = sp.coo_matrix(edge_index)
            edge_weight = torch.Tensor(edge_index_temp.data)

            edge_index = torch.Tensor(edge_index)  
            edge_index = edge_index.nonzero(as_tuple=False).t().contiguous()
            g = Data(x=x, edge_index=edge_index, edge_weight=edge_weight,y=0)
            windows.append(g)
    data_loader = DataLoader(windows, batch_size=len(windows))
    windows = next(iter(data_loader))
    return windows

class BrainMassDataset(Dataset):

    def __init__(self, signals = None, mask_way='mask',mask_len=10, time_len=30):
        self.signals = signals
        self.mask_way = mask_way
        self.mask_len = mask_len
        self.time_len = time_len
        self.correlation_measure = ConnectivityMeasure(kind='correlation')

    def __getitem__(self,index):
        img = self.signals[index].T
        if self.mask_way == 'mask':
            slices = [mask_timeseries(img,mask=self.mask_len).T, mask_timeseries(img,mask=self.mask_len).T]
        elif self.mask_way == 'mask_per':
            slices = [mask_timeseries_per(img,mask=self.mask_len).T, mask_timeseries_per(img,mask=self.mask_len).T]
        elif self.mask_way == 'random':
            slices = [random_timeseries(img,sample_len=self.time_len).T, random_timeseries(img,sample_len=self.time_len).T]
        else:
            raise KeyError(f"mask way error, your input is {self.mask_way}")
        correlation_matrix = self.correlation_measure.fit_transform(slices)
        correlation_matrix[correlation_matrix!=correlation_matrix]=0
        return correlation_matrix[0], correlation_matrix[1]

    def __len__(self):
        return len(self.signals)
    

class BrainMassDataset2(Dataset):

    def __init__(self, signals = None, labels = None):
        self.signals = signals
        self.labels = labels
        self.correlation_measure = ConnectivityMeasure(kind='correlation')

    def __getitem__(self,index):
        img = self.signals[index]
        label = self.labels[index]
        min_index = np.min(np.where(np.all(img == 0, axis=1)))
        img = img[:min_index,:]
        label = torch.squeeze(torch.tensor(label, dtype=torch.long))
        correlation_matrix = self.correlation_measure.fit_transform(np.expand_dims(img,axis=0))
        correlation_matrix[correlation_matrix!=correlation_matrix]=0
        return torch.from_numpy(correlation_matrix[0]).float(), label

    def __len__(self):
        return len(self.signals)


def test_augment_BrainMass(data,wind_sizes,num_winds):
    correlation_measure = ConnectivityMeasure(kind='correlation')
    windows = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size]
            correlation_matrix = correlation_measure.fit_transform(np.expand_dims(temp,axis=0))
            correlation_matrix[correlation_matrix!=correlation_matrix]=0
            windows.append(correlation_matrix[0])
    windows = torch.from_numpy(np.stack(windows))
    return windows


class FROGDataset(Dataset):
    def __init__(self, file_paths, adj_type='pearson', adj_thr='pos', adj_norm=True, bold_pad=True):
        self.file_paths = file_paths
        self.adj_type = adj_type
        self.adj_thr = adj_thr
        self.adj_norm = adj_norm
        self.bold_pad = bold_pad
        
        self.sampleTrans = []
        self.sampleMask = []
        self.sampleRec = []
        self.sampleAdj = []
        self.sampleSubId = []
        
        for i in range(len(self.file_paths)):
            subDirPath = self.file_paths[i]
            sampleName = [] 
            for subFileName in os.listdir(subDirPath):
                #subFileName = subFileName.decode('utf-8')
                if 'aug' in subFileName:
                    if subFileName.split('-')[0] not in sampleName:
                        sampleName.append(subFileName.split('-')[0])

            if self.bold_pad:
                for samplestr in sampleName:
                    self.sampleTrans.append(os.path.join(subDirPath, samplestr + '-trans.npy'))
                    self.sampleMask.append(os.path.join(subDirPath, samplestr + '-mask.npy'))
                    self.sampleRec.append(os.path.join(subDirPath, samplestr + '-rec.npy'))
                    self.sampleSubId.append(os.path.join(subDirPath, samplestr))
                    if adj_type=='pearson':
                        self.sampleAdj.append(os.path.join(subDirPath, 'pearson_mat_raw.npy'))

    def __getitem__(self,index):
        trans = self.sampleTrans[index]
        mask = self.sampleMask[index]
        rec = self.sampleRec[index]
        adj_coef = self.sampleAdj[index]
        idd = self.sampleSubId[index]

        trans = np.load(trans)
        mask = np.load(mask)
        rec = np.load(rec)
        adj_coef = np.load(adj_coef)
        
        if self.adj_thr != 'pos' and self.adj_norm == True: # GCN
            vec_coef = adj_coef[np.triu_indices(n=90, k=1)] 
            thr_value = np.percentile(vec_coef, 100-self.adj_thr)
            adj_coef[adj_coef<thr_value] = 0.0
            I = np.eye(adj_coef.shape[0])
            adj_coef = adj_coef + I
            d = adj_coef.sum(1)
            D = np.diag(np.power(d, -0.5))
            adj_coef = np.matmul(np.matmul(D, adj_coef), D)

        elif self.adj_thr != 'pos' and self.adj_norm == False: # GAT
            vec_coef = adj_coef[np.triu_indices(n=90, k=1)] 
            thr_value = np.percentile(adj_coef, 100-self.adj_thr)
            adj_coef[adj_coef<thr_value] = 0.0
            I = np.eye(adj_coef.shape[0])
            adj_coef = adj_coef + I

        elif self.adj_thr == 'pos' and self.adj_norm == True: # GCN
            adj_coef[adj_coef<0.0] = 0.0
            I = np.eye(adj_coef.shape[0])
            adj_coef = adj_coef + I
            d = adj_coef.sum(1)
            D = np.diag(np.power(d, -0.5))
            adj_coef = np.matmul(np.matmul(D, adj_coef), D)

        elif self.adj_thr == 'pos' and self.adj_norm == False: # GAT
            adj_coef[adj_coef<0.0] = 0.0
            I = np.eye(adj_coef.shape[0])
            adj_coef = adj_coef + I

        return idd, torch.from_numpy(trans), torch.from_numpy(mask), torch.from_numpy(rec), torch.from_numpy(adj_coef) # [V T], [V T], [V V], [1,]


def test_augment_FROG(data,wind_sizes,num_winds):
    time_windows = []
    adj_windows = []
    for wind_size in wind_sizes:
        time_wind = []
        adj_wind = []
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size].T
            adj_coef = np.corrcoef(temp)
            adj_coef[adj_coef<0.0] = 0.0
            I = np.eye(adj_coef.shape[0])
            adj_coef = adj_coef + I
            d = adj_coef.sum(1)
            D = np.diag(np.power(d, -0.5))
            adj_coef = np.matmul(np.matmul(D, adj_coef), D)
            temp = (temp - np.mean(temp)) / np.std(temp)
            time_wind.append(temp)
            adj_wind.append(adj_coef)
        time_windows.append(torch.from_numpy(np.stack(time_wind)).type('torch.FloatTensor'))
        adj_windows.append(torch.from_numpy(np.stack(adj_wind)).type('torch.FloatTensor'))
    return time_windows, adj_windows


class FROGDataset2(Dataset):

    def __init__(self, signals = None, labels = None):
        self.signals = signals
        self.labels = labels

    def __getitem__(self,index):
        signal = self.signals[index].T
        signal = signal[:,:200]
        adj_coef = np.corrcoef(signal)
        adj_coef[adj_coef<0.0] = 0.0
        I = np.eye(adj_coef.shape[0])
        adj_coef = adj_coef + I
        d = adj_coef.sum(1)
        D = np.diag(np.power(d, -0.5))
        adj_coef = np.matmul(np.matmul(D, adj_coef), D)
        signal = (signal - np.mean(signal)) / np.std(signal)
        label = self.labels[index]
        label = torch.squeeze(torch.tensor(label, dtype=torch.long))
        signal = torch.from_numpy(signal).type('torch.FloatTensor')
        adj_coef = torch.from_numpy(adj_coef).type('torch.FloatTensor')
        return signal, adj_coef, label

    def __len__(self):
        return len(self.signals)
    
def test_augment_BrainLM(data,wind_sizes,num_winds,data_median_per_voxel,IQR,filename,ID):
    test_dataset_dict = {
        "Raw_Recording": [],
        "Voxelwise_RobustScaler_Normalized_Recording": [],
        "Filename": [],
        "Patient ID": [],
        "temp": []
    }
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            wind = data[i:i+wind_size]
            wind_norm = wind - np.mean(wind, axis=0, keepdims=True)
            wind_norm = (wind_norm - data_median_per_voxel)/IQR
            test_dataset_dict["Raw_Recording"].append(wind)
            test_dataset_dict["Voxelwise_RobustScaler_Normalized_Recording"].append(wind_norm)
            test_dataset_dict["Filename"].append(filename)
            test_dataset_dict["Patient ID"].append(ID)
            test_dataset_dict["temp"].append(0)
    arrow_test_dataset = arrowDataset.from_dict(test_dataset_dict)
    return arrow_test_dataset

class BrainLMDataset(Dataset):

    def __init__(self, signals, labels, ids, data_median_per_voxel,IQR):
        self.signals = signals
        self.labels = labels
        self.data_median_per_voxel = data_median_per_voxel
        self.IQR = IQR
        self.ids = ids
        
    def __getitem__(self,index):
        signal = self.signals[index]
        label = self.labels[index]
        min_index = np.min(np.where(np.all(signal == 0, axis=1)))
        signal = signal[:min_index, :]
        data_median_per_voxel = self.data_median_per_voxel
        IQR = self.IQR
        ID = self.ids[index]
        dataset_dict = {
            "Raw_Recording": [],
            "Voxelwise_RobustScaler_Normalized_Recording": [],
            "Filename": [],
            "Patient ID": [],
            "class": []
        }
        #signal_norm = signal - np.mean(signal, axis=0, keepdims=True)
        signal_norm = (signal - data_median_per_voxel)/IQR
        dataset_dict["Raw_Recording"].append(signal)
        dataset_dict["Voxelwise_RobustScaler_Normalized_Recording"].append(signal_norm)
        dataset_dict["Filename"].append(ID)
        dataset_dict["Patient ID"].append(ID)
        dataset_dict["class"].append(label)
        return dataset_dict

    def __len__(self):
        return len(self.signals)
    
    
def test_augment_BrainNetworkCL(data,wind_sizes,num_winds):
    graphs = []
    for wind_size in wind_sizes:
        step_size = (data.shape[0] - wind_size) // (num_winds - 1)
        for i in range(0, step_size*num_winds,step_size):
            temp = data[i:i+wind_size].T
            correlation = np.corrcoef(temp)
            min_max_scaler = MinMaxScaler()
            scaled_txt_array = min_max_scaler.fit_transform(correlation.T)
            array = scaled_txt_array.T
            abs_array = abs(array)
            baseline = np.quantile(abs_array, 1 - 0.15)
            abs_array[abs_array < baseline] = 0
            arr_sparse = sparse.csr_matrix(abs_array)
            graph = dgl.from_scipy(arr_sparse)
            #DGL
            min_max_scaler = MinMaxScaler()
            scaled_array = min_max_scaler.fit_transform(array.T)
            array = scaled_array.T
            graph.ndata['feat'] = torch.from_numpy(array)
            graphs.append(graph)
    return dgl.batch(graphs)


class BrainNetworkCLDataset(Dataset):

    def __init__(self, signals, labels):
        self.signals = signals
        self.labels = labels
        
    def __getitem__(self,index):
        signal = self.signals[index].T
        label = self.labels[index]
        min_index = np.min(np.where(np.all(signal == 0, axis=0)))
        signal = signal[:, :min_index]
        correlation = np.corrcoef(signal)
        min_max_scaler = MinMaxScaler()
        scaled_txt_array = min_max_scaler.fit_transform(correlation.T)
        array = scaled_txt_array.T
        abs_array = abs(array)
        baseline = np.quantile(abs_array, 1 - 0.15)
        abs_array[abs_array < baseline] = 0
        arr_sparse = sparse.csr_matrix(abs_array)
        graph = dgl.from_scipy(arr_sparse)
        #DGL
        min_max_scaler = MinMaxScaler()
        scaled_array = min_max_scaler.fit_transform(array.T)
        array = scaled_array.T
        graph.ndata['feat'] = torch.from_numpy(array)
        
        return graph,label

    def __len__(self):
        return len(self.signals)

