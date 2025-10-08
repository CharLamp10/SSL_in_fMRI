import os
from nilearn.input_data import  NiftiLabelsMasker
import numpy as np

#FIX IF CONFOUNDS IS MISSING
atlas = 'BN' #AAL3 val_data1 and val_data2, BN train_data and test_data1

if atlas == "AAL3":
    path_atlas = r'C:\Users\100063082\Desktop\atlases\AAL3v1.nii'
elif atlas == "AICHA":
    path_atlas = r'C:\Users\100063082\Desktop\atlases\AICHA.nii'
elif atlas == "BN":
    path_atlas = r'C:\Users\100063082\Desktop\atlases\BN_Atlas_246_2mm.nii'
elif atlas == "SCH":
    path_atlas = r'C:\Users\100063082\Desktop\atlases\Schaefer2018_100Parcels_17Networks_order_FSLMNI152_2mm.nii'
elif atlas == "A424":
    path_atlas = r'C:\Users\100063082\Desktop\atlases\A424+2mm.nii'
elif atlas == "AAL":
    path_atlas = r'C:\Users\100063082\Desktop\atlases\ROI_MNI_V4.nii'
    


path1 = r'E:\REST1'
path2 = r'D:\REST2'

names_train = []
with open('HCP_recordings_train_all.txt', 'r') as f:
    for line in f:
        names_train.append(line.strip())
    

path_save = r'E:\HCP_nilearn\ROIsignals_train_' + atlas
if not os.path.exists(path_save):
    os.makedirs(path_save,exist_ok=True)

for i,name in enumerate(names_train):
    name_path1 = os.path.join(path1, name[:6], 'MNINonLinear', 'Results')
    name_path2 = os.path.join(path2, name[:6], 'MNINonLinear', 'Results')
    if 'LR' in name and 'rest1' in name:
        fmri_path = os.path.join(name_path1, 'rfMRI_REST1_LR', 'rfMRI_REST1_LR.nii.gz') 
    elif 'RL' in name and 'rest1' in name:
        fmri_path = os.path.join(name_path1, 'rfMRI_REST1_RL', 'rfMRI_REST1_RL.nii.gz') 
    elif 'LR' in name and 'rest2' in name:
        fmri_path = os.path.join(name_path2, 'rfMRI_REST2_LR', 'rfMRI_REST2_LR.nii.gz') 
    elif 'RL' in name and 'rest2' in name:
        fmri_path = os.path.join(name_path2, 'rfMRI_REST2_RL', 'rfMRI_REST2_RL.nii.gz') 
    
    path_save_new = os.path.join(path_save,name)
    if not os.path.exists(os.path.join(path_save_new,'ROISignals.npy')):
        try:
            masker = NiftiLabelsMasker(
                    labels_img=path_atlas,
                    memory="nilearn_cache",
                    low_pass=0.1,
                    high_pass=0.01,
                    t_r=0.72,
                    verbose=0,
                )
            time_series = masker.fit_transform(fmri_path)
            if not os.path.exists(path_save_new):
                os.mkdir(path_save_new)
            np.save(os.path.join(path_save_new,'ROISignals.npy'), time_series)
        except:
            continue
        print(i)

