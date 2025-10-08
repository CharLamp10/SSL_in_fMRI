import numpy as np
import os
from scipy.signal import resample
import pandas as pd


def resample_signal(signal,TR):
    if TR > 1.5:
        ratio = TR/1.5
        new_len = int(np.round(signal.shape[0]*ratio))
        signal = resample(signal,new_len)
    return signal

max_size = 440
path_data_AICHA = r'E:\ADHD200_nilearn\fmriprep\ROIsignals_AICHA'
path_data_AAL3 = r'E:\ADHD200_nilearn\fmriprep\ROIsignals_AAL3'
path_data_BN = r'E:\ADHD200_nilearn\fmriprep\ROIsignals_BN'
path_data_SCH = r'E:\ADHD200_nilearn\fmriprep\ROIsignals_SCH'
path_data_AAL = r'E:\ADHD200_nilearn\fmriprep\ROIsignals_AAL'
path_data_A424 = r'E:\ADHD200_nilearn\fmriprep\ROIsignals_A424'
save_path = r'C:\Users\100063082\Desktop\SSL_FC_matrix_GNN_data\ADHD200\fmriprep'
path_phenotypic = r'C:\Users\100063082\Desktop\prepare_ADHD200_ABIDE_phenotypics\adhd200_preprocessed_phenotypics.csv'


data_dir = os.listdir(path_data_AICHA)


phenotypic = pd.read_csv(path_phenotypic)
sub_id = phenotypic['ScanDirID'].values
group = phenotypic['DX'].values
sites = phenotypic['Site'].values
age = phenotypic['Age'].values
gender = phenotypic['Gender'].values

names = []
Times_AICHA = []
Times_AAL3 = []
Times_BN = []
Times_SCH = []
Times_AAL = []
Times_A424 = []
classes = []
ages = []
genders = []
for data in data_dir:
    pos_ = data.find('_')
    ID = data[4:pos_]
    pos_id = np.where(sub_id == int(ID))[0]
    if len(pos_id) != 1:
        continue
    feature_dir_aicha = os.path.join(path_data_AICHA, data,'ROIsignals.npy')
    feature_dir_aal3 = os.path.join(path_data_AAL3, data,'ROIsignals.npy')
    feature_dir_bn = os.path.join(path_data_BN, data,'ROIsignals.npy')
    feature_dir_sch = os.path.join(path_data_SCH, data,'ROIsignals.npy')
    feature_dir_aal = os.path.join(path_data_AAL, data,'ROIsignals.npy')
    feature_dir_a424 = os.path.join(path_data_A424, data,'ROIsignals.npy')
    feature_aicha = np.load(feature_dir_aicha)
    feature_aal3 = np.load(feature_dir_aal3)
    feature_bn = np.load(feature_dir_bn)
    feature_sch = np.load(feature_dir_sch)
    feature_aal = np.load(feature_dir_aal)
    feature_a424 = np.load(feature_dir_a424)
    TR = np.load(os.path.join(path_data_AAL3, data,'TR.npy'))
    if not np.any(np.all(feature_aicha == 0, axis=0)) and not np.any(np.all(feature_aal3 == 0, axis=0)) and not np.any(np.all(feature_bn == 0, axis=0)) and not np.any(np.all(feature_sch == 0, axis=0)) and not np.any(np.all(feature_aal == 0, axis=0)) and not np.any(np.all(feature_a424 == 0, axis=0)):
        site = sites[pos_id[0]]
        if site == 'no_filename':
            continue
        if np.isnan(group[pos_id[0]]):
            continue
        file_id = sub_id[pos_id[0]]
        site = sites[pos_id[0]]
        classes.append(group[pos_id[0]])
        ages.append(age[pos_id[0]])
        genders.append(gender[pos_id[0]])
        feature_aicha = resample_signal(feature_aicha, TR)          
        feature_aal3 = resample_signal(feature_aal3, TR)
        feature_bn = resample_signal(feature_bn, TR)          
        feature_sch = resample_signal(feature_sch, TR)   
        feature_aal = resample_signal(feature_aal, TR)          
        feature_a424 = resample_signal(feature_a424, TR)   
        if feature_aicha.shape[0] > max_size:
            feature_aicha = feature_aicha[:max_size,:]
            feature_aal3 = feature_aal3[:max_size,:]
            feature_bn = feature_bn[:max_size,:]
            feature_sch = feature_sch[:max_size,:]
            feature_aal = feature_aal[:max_size,:]
            feature_a424 = feature_a424[:max_size,:]
        elif feature_aicha.shape[0] < max_size:
            feature_aicha = np.concatenate((feature_aicha,np.zeros((max_size-feature_aicha.shape[0],feature_aicha.shape[1]))),axis=0)
            feature_aal3 = np.concatenate((feature_aal3,np.zeros((max_size-feature_aal3.shape[0],feature_aal3.shape[1]))),axis=0)
            feature_bn = np.concatenate((feature_bn,np.zeros((max_size-feature_bn.shape[0],feature_bn.shape[1]))),axis=0)
            feature_sch = np.concatenate((feature_sch,np.zeros((max_size-feature_sch.shape[0],feature_sch.shape[1]))),axis=0)
            feature_aal = np.concatenate((feature_aal,np.zeros((max_size-feature_aal.shape[0],feature_aal.shape[1]))),axis=0)
            feature_a424 = np.concatenate((feature_a424,np.zeros((max_size-feature_a424.shape[0],feature_a424.shape[1]))),axis=0)
        Times_AICHA.append(feature_aicha)
        Times_AAL3.append(feature_aal3)
        Times_BN.append(feature_bn)
        Times_SCH.append(feature_sch)
        Times_AAL.append(feature_aal)
        Times_A424.append(feature_a424)
        names.append(data)



classes = np.array(classes) 
np.save(os.path.join(save_path,'ADHD200_nilearn_classes.npy'),classes) 
np.savez(os.path.join(save_path,'ADHD200_nilearn_AICHA'),*Times_AICHA)
np.savez(os.path.join(save_path,'ADHD200_nilearn_AAL3'),*Times_AAL3) 
np.savez(os.path.join(save_path,'ADHD200_nilearn_BN'),*Times_BN)
np.savez(os.path.join(save_path,'ADHD200_nilearn_SCH'),*Times_SCH) 
np.savez(os.path.join(save_path,'ADHD200_nilearn_AAL'),*Times_AAL)
np.savez(os.path.join(save_path,'ADHD200_nilearn_A424'),*Times_A424) 
for i,name in enumerate(names):
    names[i] = name[:11]
with open(os.path.join(save_path,'ADHD200_nilearn_names.txt'), 'w') as f:
    for item in names:
        f.write("%s\n" % item)
