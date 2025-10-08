import numpy as np
import os


save_path = r'C:\Users\100063082\Desktop\SSL_FC_matrix_GNN_data\HCP'


path_data_AICHA = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_AICHA'
path_data_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_AAL3'
path_data_BN = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_BN'
path_data_SCH = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_SCH'
path_data_AAL = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_AAL'
path_data_A424 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_A424'

data_dir = os.listdir(path_data_AICHA)
Times_AICHA = []
Times_AAL3 = []
Times_BN = []
Times_SCH = []
Times_AAL = []
Times_A424 = []
names_train = []
for data in data_dir:
    feature_dir_aicha = os.path.join(path_data_AICHA, data)
    feature_dir_aal3 = os.path.join(path_data_AAL3, data)
    feature_dir_bn = os.path.join(path_data_BN, data)
    feature_dir_sch = os.path.join(path_data_SCH, data)
    feature_dir_aal = os.path.join(path_data_AAL, data)
    feature_dir_a424 = os.path.join(path_data_A424, data)
    feature_aicha = np.load(feature_dir_aicha)
    feature_aal3 = np.load(feature_dir_aal3) 
    feature_bn = np.load(feature_dir_bn)
    feature_sch = np.load(feature_dir_sch)
    feature_aal = np.load(feature_dir_aal) 
    feature_a424 = np.load(feature_dir_a424)
    Times_AICHA.append(feature_aicha)
    Times_AAL3.append(feature_aal3)
    Times_BN.append(feature_bn)
    Times_SCH.append(feature_sch)
    Times_AAL.append(feature_aal)
    Times_A424.append(feature_a424)
    names_train.append(data)

np.savez(os.path.join(save_path,'train_data_HCP_AICHA_resampled_all'),*Times_AICHA)
np.savez(os.path.join(save_path,'train_data_HCP_AAL3_resampled_all'),*Times_AAL3) 
np.savez(os.path.join(save_path,'train_data_HCP_BN_resampled_all'),*Times_BN)
np.savez(os.path.join(save_path,'train_data_HCP_SCH_resampled_all'),*Times_SCH)
np.savez(os.path.join(save_path,'train_data_HCP_AAL_resampled_all'),*Times_AAL) 
np.savez(os.path.join(save_path,'train_data_HCP_A424_resampled_all'),*Times_A424)
with open(os.path.join(save_path,'names_train.txt'), 'w') as f:
    for item in names_train:
        f.write("%s\n" % item)    
