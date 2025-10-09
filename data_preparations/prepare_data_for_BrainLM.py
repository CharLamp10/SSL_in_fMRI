import numpy as np
import os
import pandas as pd
from datasets import Dataset
from tqdm import tqdm


atlas = 'SCH'
if atlas == 'AICHA':
    num_roi = 384
elif atlas == 'A424':
    num_roi = 424
elif atlas == 'AAL3':
    num_roi = 166
elif atlas == 'BN':
    num_roi = 246
elif atlas == 'AAL':
    num_roi = 116
elif atlas == 'SCH':
    num_roi = 100
path = r'.../HCP/'
save_path = r'.../HCP/BrainLM/' + atlas
path_coords = r'.../data_preparations/coords'

if not os.path.exists(save_path):
    os.makedirs(save_path, exist_ok=True)
names_train = []
with open(os.path.join(path,'names_train_all.txt'), 'r') as f:
    for line in f:
        names_train.append(line.strip())
             
data = np.load(os.path.join(path,'train_data_HCP_' + atlas + '_resampled_all.npz'))
train_data = []
for key in data:
    train_data.append(data[key])

train_split_idx = len(train_data)
train_files = train_data[:train_split_idx]
sh_35 = 0
sh_less_576 = 0
for idx,file in enumerate(tqdm(train_files)):
    try:
        sample = train_data[idx]
        if sample.shape[0] < 576:
            print(sample.shape, idx, "ommitted due to insufficient data")
            sh_less_576 += 1
        else:
            sh_35 += 1
    except UnicodeDecodeError:
        print(file)
    

print(f"Not processing {sh_less_576} files due to insufficient fMRI data")
compute_Stats=True
if compute_Stats: 
    num_files = sh_35 
    all_stds = np.zeros([num_files, sample.shape[1]]) 
    all_data = np.empty([num_files*576, sample.shape[1]])
    for idx,file in enumerate(tqdm(train_files)):
        if idx == num_files:
            break
        try:
            sample = train_files[idx] 
        except UnicodeDecodeError:
            print(file)
        sample_mean = sample.mean(axis=0, keepdims=True)
        sample_mean = sample_mean[None,:].repeat(sample.shape[0],1).squeeze()
        sample = sample - sample_mean

        idx_sample=idx


        if sample.shape[0] < 576:
            continue
        try:
            all_data[idx*576:(idx+1)*576,:] = sample
        except ValueError:
            print(sample.shape)
            print('idx: {}, idx_sample: {}'.format(idx,idx_sample))

    global_std = np.std(all_data, axis=0) 
    data_median_per_voxel = np.median(all_data,axis=0)
    data_mean_per_voxel = np.mean(all_data,axis=0)

    all_data_nonzeros = np.copy(all_data)
    all_data_nonzeros[all_data_nonzeros == 0] = 'nan'
    quartiles = np.nanpercentile(all_data_nonzeros, [25, 75], axis=0)
    IQR = quartiles[1,:]-quartiles[0,:]


# --- Convert All .dat Files to Arrow Datasets ---#
# Training set
train_dataset_dict = {
    "Raw_Recording": [],
    "Voxelwise_RobustScaler_Normalized_Recording": [],
    "Filename": [],
    "Patient ID": [],
}

for dat_arr,name in tqdm(zip(train_files,names_train), desc="Normalizing Data"):
    dat_arr = dat_arr.astype(
        np.float32
    )

    if dat_arr.shape[0] < 576:
        continue

    recording_mean_subtracted = np.copy(dat_arr)
    
    #Voxelwise Robust Scaler Normalization
    recording_mean_subtracted = recording_mean_subtracted - recording_mean_subtracted.mean(axis=0)
    recording_mean_subtracted = (recording_mean_subtracted - data_median_per_voxel) / IQR


    train_dataset_dict["Raw_Recording"].append(dat_arr)
    train_dataset_dict["Voxelwise_RobustScaler_Normalized_Recording"].append(recording_mean_subtracted)
    train_dataset_dict["Filename"].append(name)
    train_dataset_dict["Patient ID"].append(name[:6])

arrow_train_dataset = Dataset.from_dict(train_dataset_dict)
arrow_train_dataset.save_to_disk(
    dataset_path=os.path.join(save_path, "train")
)

# --- Save Brain Region Coordinates Into Another Arrow Dataset ---#
coords_dat = np.loadtxt(os.path.join(path_coords, atlas + "_Coordinates.dat")).astype(np.float32)
coords_pd = pd.DataFrame(coords_dat, columns=["Index", "X", "Y", "Z"])
coords_dataset = Dataset.from_pandas(coords_pd)
coords_dataset.save_to_disk(
    dataset_path=os.path.join(save_path, "Brain_Region_Coordinates")
)
print("Done.")
