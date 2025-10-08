import numpy as np
import os
from scipy.signal import resample
import pandas as pd


def resample_signal(signal,site):
    if 'EMC' in site or 'ETH' in site or 'GU' in site or 'NYU' in site or 'SDSU' in site or 'SU' in site or 'TCD' in site or 'UCD' in site or 'USM' in site or 'MIA' in site:
        TR = 2.0
    elif 'BNI' in site or 'UCLA' in site:
        TR = 3.0
    elif 'OHSU' in site or 'KUL' in site or 'KKI' in site:
        TR = 2.5
    elif 'IU':
        TR = 0.813
    elif 'OILH' in site:
        TR = 0.475
    elif 'IP' in site:
        TR = 2.7
    else:
        raise Exception('Did not find correspondance')
    samples = signal.shape[0]
    duration = samples*TR/60
    if TR > 1.5:
        ratio = TR/1.5
        new_len = int(np.round(signal.shape[0]*ratio))
        signal = resample(signal,new_len)
    return signal, duration

max_size = 440
path_data_AICHA = r'E:\ABIDEII_nilearn\fmriprep\ROISignals_AICHA'
path_data_AAL3 = r'E:\ABIDEII_nilearn\fmriprep\ROISignals_AAL3'
path_data_BN = r'E:\ABIDEII_nilearn\fmriprep\ROISignals_BN'
path_data_SCH = r'E:\ABIDEII_nilearn\fmriprep\ROISignals_SCH'
path_data_AAL = r'E:\ABIDEII_nilearn\fmriprep\ROISignals_AAL'
path_data_A424 = r'E:\ABIDEII_nilearn\fmriprep\ROISignals_A424'
save_path = r'C:\Users\100063082\Desktop\SSL_FC_matrix_GNN_data\ABIDEII\fmriprep'
if not os.path.exists(save_path):
    os.makedirs(save_path, exist_ok=True)
path_phenotypic = r'C:\Users\100063082\Desktop\prepare_ADHD200_ABIDE_phenotypics\ABIDEII_Composite_Phenotypic.csv'


data_dir = os.listdir(path_data_AICHA)


phenotypic = pd.read_csv(path_phenotypic,encoding="latin-1")
sub_id = phenotypic["SUB_ID"].values
sites = phenotypic["SITE_ID"].values
group = phenotypic['DX_GROUP'].values
age = phenotypic.iloc[:,6].values
gender = phenotypic['SEX'].values
group[group == 2] = 0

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
durations = []
for data in data_dir:
    if len(os.listdir(os.path.join(path_data_AICHA,data))) > 0:
        pos_ses = data.find('_ses')
        ID = data[4:pos_ses]
        pos_id = np.where(sub_id == int(ID))[0]
        if len(pos_id) != 1:
            raise TypeError("ID false identification")
        feature_dir_aicha = os.path.join(path_data_AICHA, data,'ROISignals.npy')
        feature_dir_aal3 = os.path.join(path_data_AAL3, data,'ROISignals.npy')
        feature_dir_bn = os.path.join(path_data_BN, data,'ROISignals.npy')
        feature_dir_sch = os.path.join(path_data_SCH, data,'ROISignals.npy')
        feature_dir_aal = os.path.join(path_data_AAL, data,'ROISignals.npy')
        feature_dir_a424 = os.path.join(path_data_A424, data,'ROISignals.npy')
        feature_aicha = np.load(feature_dir_aicha)
        feature_aal3 = np.load(feature_dir_aal3)
        feature_bn = np.load(feature_dir_bn)
        feature_sch = np.load(feature_dir_sch)
        feature_aal = np.load(feature_dir_aal)
        feature_a424 = np.load(feature_dir_a424)
        if not np.any(np.all(feature_aicha == 0, axis=0)) and not np.any(np.all(feature_aal3 == 0, axis=0)) and not np.any(np.all(feature_bn == 0, axis=0)) and not np.any(np.all(feature_sch == 0, axis=0)) and not np.any(np.all(feature_aal == 0, axis=0)) and not np.any(np.all(feature_a424 == 0, axis=0)):
            site = sites[pos_id[0]]
            classes.append(group[pos_id[0]])
            ages.append(age[pos_id[0]])
            genders.append(gender[pos_id[0]])
            feature_aicha,duration = resample_signal(feature_aicha, site)          
            feature_aal3,_ = resample_signal(feature_aal3, site)
            feature_bn,_ = resample_signal(feature_bn, site)
            feature_sch,_ = resample_signal(feature_sch, site)
            feature_aal,_ = resample_signal(feature_aal, site)
            feature_a424,_ = resample_signal(feature_a424, site)
            durations.append(duration)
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
        else:
            print(data)



classes = np.array(classes) 
np.save(os.path.join(save_path,'ABIDEII_nilearn_classes.npy'),classes) 
np.savez(os.path.join(save_path,'ABIDEII_nilearn_AICHA'),*Times_AICHA)
np.savez(os.path.join(save_path,'ABIDEII_nilearn_AAL3'),*Times_AAL3)
np.savez(os.path.join(save_path,'ABIDEII_nilearn_BN'),*Times_BN)
np.savez(os.path.join(save_path,'ABIDEII_nilearn_SCH'),*Times_SCH) 
np.savez(os.path.join(save_path,'ABIDEII_nilearn_AAL'),*Times_AAL)
np.savez(os.path.join(save_path,'ABIDEII_nilearn_A424'),*Times_A424)  
for i,name in enumerate(names):
    names[i] = name[:9]
with open(os.path.join(save_path,'ABIDEII_nilearn_names.txt'), 'w') as f:
    for item in names:
        f.write("%s\n" % item)
