import os
from scipy.signal import resample
import numpy as np

length = 1200
TR = 0.72
ratio = TR/1.5
new_length = int(np.round(length*ratio))


path_data_AICHA = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_train_AICHA'
path_save_AICHA = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_AICHA'
path_data_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_train_AAL3'
path_save_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_AAL3'
path_data_BN = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_train_BN'
path_save_BN = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_BN'
path_data_SCH = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_train_SCH'
path_save_SCH = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_SCH'
path_data_A424 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_train_A424'
path_save_A424 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_A424'
path_data_AAL = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_train_AAL'
path_save_AAL = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_train_AAL'

if not os.path.exists(path_save_AICHA):
    os.makedirs(path_save_AICHA, exist_ok=True)
if not os.path.exists(path_save_AAL3):
    os.makedirs(path_save_AAL3, exist_ok=True)
if not os.path.exists(path_save_BN):
    os.makedirs(path_save_BN, exist_ok=True)
if not os.path.exists(path_save_SCH):
    os.makedirs(path_save_SCH, exist_ok=True)
if not os.path.exists(path_save_A424):
    os.makedirs(path_save_A424, exist_ok=True)
if not os.path.exists(path_save_AAL):
    os.makedirs(path_save_AAL, exist_ok=True)

data_dir = os.listdir(path_data_AICHA)

for data in data_dir:
    data_dir_aicha = os.path.join(path_data_AICHA, data,'ROISignals.npy')
    data_dir_aal3 = os.path.join(path_data_AAL3, data,'ROISignals.npy')
    data_dir_bn = os.path.join(path_data_BN, data,'ROISignals.npy')
    data_dir_sch = os.path.join(path_data_SCH, data,'ROISignals.npy')
    data_dir_a424 = os.path.join(path_data_A424, data,'ROISignals.npy')
    data_dir_aal = os.path.join(path_data_AAL, data,'ROISignals.npy')
    data_aicha = np.load(data_dir_aicha)
    data_aal3 = np.load(data_dir_aal3) 
    data_bn = np.load(data_dir_bn)
    data_sch = np.load(data_dir_sch)
    data_a424 = np.load(data_dir_a424) 
    data_aal = np.load(data_dir_aal)
    data_aicha = resample(data_aicha, new_length)
    data_aal3 = resample(data_aal3, new_length)
    data_bn = resample(data_bn, new_length)
    data_sch = resample(data_sch, new_length)
    data_a424 = resample(data_a424, new_length)
    data_aal = resample(data_aal, new_length)
    np.save(os.path.join(path_save_AICHA, data + '.npy'), data_aicha)
    np.save(os.path.join(path_save_AAL3, data + '.npy'), data_aal3)
    np.save(os.path.join(path_save_BN, data + '.npy'), data_bn)
    np.save(os.path.join(path_save_SCH, data + '.npy'), data_sch)
    np.save(os.path.join(path_save_A424, data + '.npy'), data_a424)
    np.save(os.path.join(path_save_AAL, data + '.npy'), data_aal)



path_data_AICHA = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val1_AICHA'
path_save_AICHA = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val1_AICHA'
path_data_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val1_AAL3'
path_save_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val1_AAL3'
path_data_BN = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val1_BN'
path_save_BN = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val1_BN'
path_data_SCH = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val1_SCH'
path_save_SCH = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val1_SCH'
path_data_A424 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val1_A424'
path_save_A424 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val1_A424'
path_data_AAL = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val1_AAL'
path_save_AAL = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val1_AAL'


if not os.path.exists(path_save_AICHA):
    os.makedirs(path_save_AICHA, exist_ok=True)
if not os.path.exists(path_save_AAL3):
    os.makedirs(path_save_AAL3, exist_ok=True)
if not os.path.exists(path_save_BN):
    os.makedirs(path_save_BN, exist_ok=True)
if not os.path.exists(path_save_SCH):
    os.makedirs(path_save_SCH, exist_ok=True)
if not os.path.exists(path_save_A424):
    os.makedirs(path_save_A424, exist_ok=True)
if not os.path.exists(path_save_AAL):
    os.makedirs(path_save_AAL, exist_ok=True)

data_dir = os.listdir(path_data_AICHA)

for data in data_dir:
    data_dir_aicha = os.path.join(path_data_AICHA, data,'ROISignals.npy')
    data_dir_aal3 = os.path.join(path_data_AAL3, data,'ROISignals.npy')
    data_dir_bn = os.path.join(path_data_BN, data,'ROISignals.npy')
    data_dir_sch = os.path.join(path_data_SCH, data,'ROISignals.npy')
    data_dir_a424 = os.path.join(path_data_A424, data,'ROISignals.npy')
    data_dir_aal = os.path.join(path_data_AAL, data,'ROISignals.npy')
    data_aicha = np.load(data_dir_aicha)
    data_aal3 = np.load(data_dir_aal3) 
    data_bn = np.load(data_dir_bn)
    data_sch = np.load(data_dir_sch)
    data_a424 = np.load(data_dir_a424) 
    data_aal = np.load(data_dir_aal)
    data_aicha = resample(data_aicha, new_length)
    data_aal3 = resample(data_aal3, new_length)
    data_bn = resample(data_bn, new_length)
    data_sch = resample(data_sch, new_length)
    data_a424 = resample(data_a424, new_length)
    data_aal = resample(data_aal, new_length)
    np.save(os.path.join(path_save_AICHA, data + '.npy'), data_aicha)
    np.save(os.path.join(path_save_AAL3, data + '.npy'), data_aal3)
    np.save(os.path.join(path_save_BN, data + '.npy'), data_bn)
    np.save(os.path.join(path_save_SCH, data + '.npy'), data_sch)
    np.save(os.path.join(path_save_A424, data + '.npy'), data_a424)
    np.save(os.path.join(path_save_AAL, data + '.npy'), data_aal)

    
path_data_AICHA = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val2_AICHA'
path_save_AICHA = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val2_AICHA'
path_data_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val2_AAL3'
path_save_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val2_AAL3'
path_data_BN = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val2_BN'
path_save_BN = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val2_BN'
path_data_SCH = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val2_SCH'
path_save_SCH = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val2_SCH'
path_data_A424 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val2_A424'
path_save_A424 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val2_A424'
path_data_AAL = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_val2_AAL'
path_save_AAL = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_val2_AAL'

if not os.path.exists(path_save_AICHA):
    os.makedirs(path_save_AICHA, exist_ok=True)
if not os.path.exists(path_save_AAL3):
    os.makedirs(path_save_AAL3, exist_ok=True)
if not os.path.exists(path_save_BN):
    os.makedirs(path_save_BN, exist_ok=True)
if not os.path.exists(path_save_SCH):
    os.makedirs(path_save_SCH, exist_ok=True)
if not os.path.exists(path_save_A424):
    os.makedirs(path_save_A424, exist_ok=True)
if not os.path.exists(path_save_AAL):
    os.makedirs(path_save_AAL, exist_ok=True)

data_dir = os.listdir(path_data_AICHA)

for data in data_dir:
    data_dir_aicha = os.path.join(path_data_AICHA, data,'ROISignals.npy')
    data_dir_aal3 = os.path.join(path_data_AAL3, data,'ROISignals.npy')
    data_dir_bn = os.path.join(path_data_BN, data,'ROISignals.npy')
    data_dir_sch = os.path.join(path_data_SCH, data,'ROISignals.npy')
    data_dir_a424 = os.path.join(path_data_A424, data,'ROISignals.npy')
    data_dir_aal = os.path.join(path_data_AAL, data,'ROISignals.npy')
    data_aicha = np.load(data_dir_aicha)
    data_aal3 = np.load(data_dir_aal3) 
    data_bn = np.load(data_dir_bn)
    data_sch = np.load(data_dir_sch)
    data_a424 = np.load(data_dir_a424) 
    data_aal = np.load(data_dir_aal)
    data_aicha = resample(data_aicha, new_length)
    data_aal3 = resample(data_aal3, new_length)
    data_bn = resample(data_bn, new_length)
    data_sch = resample(data_sch, new_length)
    data_a424 = resample(data_a424, new_length)
    data_aal = resample(data_aal, new_length)
    np.save(os.path.join(path_save_AICHA, data + '.npy'), data_aicha)
    np.save(os.path.join(path_save_AAL3, data + '.npy'), data_aal3)
    np.save(os.path.join(path_save_BN, data + '.npy'), data_bn)
    np.save(os.path.join(path_save_SCH, data + '.npy'), data_sch)
    np.save(os.path.join(path_save_A424, data + '.npy'), data_a424)
    np.save(os.path.join(path_save_AAL, data + '.npy'), data_aal)


path_data_AICHA = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test1_AICHA'
path_save_AICHA = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test1_AICHA'
path_data_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test1_AAL3'
path_save_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test1_AAL3'
path_data_BN = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test1_BN'
path_save_BN = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test1_BN'
path_data_SCH = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test1_SCH'
path_save_SCH = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test1_SCH'
path_data_A424 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test1_A424'
path_save_A424 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test1_A424'
path_data_AAL = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test1_AAL'
path_save_AAL = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test1_AAL'


if not os.path.exists(path_save_AICHA):
    os.makedirs(path_save_AICHA, exist_ok=True)
if not os.path.exists(path_save_AAL3):
    os.makedirs(path_save_AAL3, exist_ok=True)
if not os.path.exists(path_save_BN):
    os.makedirs(path_save_BN, exist_ok=True)
if not os.path.exists(path_save_SCH):
    os.makedirs(path_save_SCH, exist_ok=True)
if not os.path.exists(path_save_A424):
    os.makedirs(path_save_A424, exist_ok=True)
if not os.path.exists(path_save_AAL):
    os.makedirs(path_save_AAL, exist_ok=True)

data_dir = os.listdir(path_data_AICHA)

for data in data_dir:
    data_dir_aicha = os.path.join(path_data_AICHA, data,'ROISignals.npy')
    data_dir_aal3 = os.path.join(path_data_AAL3, data,'ROISignals.npy')
    data_dir_bn = os.path.join(path_data_BN, data,'ROISignals.npy')
    data_dir_sch = os.path.join(path_data_SCH, data,'ROISignals.npy')
    data_dir_a424 = os.path.join(path_data_A424, data,'ROISignals.npy')
    data_dir_aal = os.path.join(path_data_AAL, data,'ROISignals.npy')
    data_aicha = np.load(data_dir_aicha)
    data_aal3 = np.load(data_dir_aal3) 
    data_bn = np.load(data_dir_bn)
    data_sch = np.load(data_dir_sch)
    data_a424 = np.load(data_dir_a424) 
    data_aal = np.load(data_dir_aal)
    data_aicha = resample(data_aicha, new_length)
    data_aal3 = resample(data_aal3, new_length)
    data_bn = resample(data_bn, new_length)
    data_sch = resample(data_sch, new_length)
    data_a424 = resample(data_a424, new_length)
    data_aal = resample(data_aal, new_length)
    np.save(os.path.join(path_save_AICHA, data + '.npy'), data_aicha)
    np.save(os.path.join(path_save_AAL3, data + '.npy'), data_aal3)
    np.save(os.path.join(path_save_BN, data + '.npy'), data_bn)
    np.save(os.path.join(path_save_SCH, data + '.npy'), data_sch)
    np.save(os.path.join(path_save_A424, data + '.npy'), data_a424)
    np.save(os.path.join(path_save_AAL, data + '.npy'), data_aal)

 
path_data_AICHA = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test2_AICHA'
path_save_AICHA = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test2_AICHA'
path_data_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test2_AAL3'
path_save_AAL3 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test2_AAL3'
path_data_BN = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test2_BN'
path_save_BN = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test2_BN'
path_data_SCH = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test2_SCH'
path_save_SCH = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test2_SCH'
path_data_A424 = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test2_A424'
path_save_A424 = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test2_A424'
path_data_AAL = r'E:\HCP_AICHA_AAL_nilearn\ROISignals_test2_AAL'
path_save_AAL = r'E:\HCP_AICHA_AAL_nilearn\resampled\ROISignals_test2_AAL'

if not os.path.exists(path_save_AICHA):
    os.makedirs(path_save_AICHA, exist_ok=True)
if not os.path.exists(path_save_AAL3):
    os.makedirs(path_save_AAL3, exist_ok=True)
if not os.path.exists(path_save_BN):
    os.makedirs(path_save_BN, exist_ok=True)
if not os.path.exists(path_save_SCH):
    os.makedirs(path_save_SCH, exist_ok=True)
if not os.path.exists(path_save_A424):
    os.makedirs(path_save_A424, exist_ok=True)
if not os.path.exists(path_save_AAL):
    os.makedirs(path_save_AAL, exist_ok=True)

data_dir = os.listdir(path_data_AICHA)

for data in data_dir:
    data_dir_aicha = os.path.join(path_data_AICHA, data,'ROISignals.npy')
    data_dir_aal3 = os.path.join(path_data_AAL3, data,'ROISignals.npy')
    data_dir_bn = os.path.join(path_data_BN, data,'ROISignals.npy')
    data_dir_sch = os.path.join(path_data_SCH, data,'ROISignals.npy')
    data_dir_a424 = os.path.join(path_data_A424, data,'ROISignals.npy')
    data_dir_aal = os.path.join(path_data_AAL, data,'ROISignals.npy')
    data_aicha = np.load(data_dir_aicha)
    data_aal3 = np.load(data_dir_aal3) 
    data_bn = np.load(data_dir_bn)
    data_sch = np.load(data_dir_sch)
    data_a424 = np.load(data_dir_a424) 
    data_aal = np.load(data_dir_aal)
    data_aicha = resample(data_aicha, new_length)
    data_aal3 = resample(data_aal3, new_length)
    data_bn = resample(data_bn, new_length)
    data_sch = resample(data_sch, new_length)
    data_a424 = resample(data_a424, new_length)
    data_aal = resample(data_aal, new_length)
    np.save(os.path.join(path_save_AICHA, data + '.npy'), data_aicha)
    np.save(os.path.join(path_save_AAL3, data + '.npy'), data_aal3)
    np.save(os.path.join(path_save_BN, data + '.npy'), data_bn)
    np.save(os.path.join(path_save_SCH, data + '.npy'), data_sch)
    np.save(os.path.join(path_save_A424, data + '.npy'), data_a424)
    np.save(os.path.join(path_save_AAL, data + '.npy'), data_aal)
