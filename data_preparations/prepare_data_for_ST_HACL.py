import random, os, pickle
import numpy as np
import nibabel as nib
from scipy import sparse
import torch
import dgl
from sklearn.preprocessing import MinMaxScaler
from scipy.signal import resample


def load_nifti(filepath):
    nifti = nib.load(filepath)
    nifti = np.array(nifti.get_fdata())
    return nifti


def load_pkl(filepath):
    voxel_array = pickle.load(open(filepath, 'rb'))
    return voxel_array


def voxel_to_bold(file_name, original_data, mask, roi_ratio, file_store=False, file_path=''):
    max_value = int(mask.max())
    min_value = int(mask.min())
    bold = []
    for i in range(min_value, max_value):
        temp_mask = mask == i + 1
        roi_number = np.sum(mask == i + 1)
        if 0 < roi_ratio < 1:
            chosen_number = int(roi_number * roi_ratio)
            available_index = np.arange(0, roi_number-1).tolist()
            chosen_index = random.sample(available_index, chosen_number)
            temp_data = original_data[temp_mask]
            temp_data = temp_data[chosen_index]
        elif roi_ratio == 1:
            temp_data = original_data[temp_mask]
        else:
            raise Exception('ROI Ratio')
        temp_data = temp_data.mean(0)
        length = len(temp_data)
        TR = 0.72
        ratio = TR/1.5
        new_length = int(np.round(length*ratio))
        bold.append(resample(temp_data, new_length))
    return np.mat(bold)


#slide_window bold->fc
def bold_to_fc_augmented_slide_window(file_name, bold_array, win_size, file_store=False, file_path=''):
    length = bold_array.shape[1]
    if win_size > length:
        win_size = length
        start_pos = 0
    else:
        # raise Exception('index')
        start_pos = np.random.randint(length - win_size)
    timestamp_array = np.arange(start_pos, start_pos + win_size)
    chosen_bold_array = bold_array[:, timestamp_array]

    correlation = np.corrcoef(chosen_bold_array)
    correlation[np.isnan(correlation)] = 0
    row, col = np.diag_indices_from(correlation)
    correlation[row, col] = 0

    if file_store:
        if file_path == '':
            file_path = os.getcwd()+os.sep+ file_name +'-FC_slide_window.txt'
        else:
            file_path = os.getcwd() + os.sep + file_path + os.sep + file_name + '-FC_slide_window.txt'
        np.savetxt(file_path, correlation, delimiter='\t')
    return correlation


#ratio sample bold->fc
def bold_to_fc_augmented_ratio_sample(file_name, bold_array, ratio, file_store=False, file_path='', timestamp_array=''):
    length = bold_array.shape[1]
    if ratio >= 1:
        raise Exception('ratio')
    if timestamp_array == '':
        chosen_length = int(length * ratio)
        if chosen_length == 0:
            chosen_length = length
        timestamp_array = np.array(random.sample(range(0, length), chosen_length))
    chosen_bold_array = bold_array[:, timestamp_array]
    correlation = np.corrcoef(chosen_bold_array)
    correlation[np.isnan(correlation)] = 0
    row, col = np.diag_indices_from(correlation)
    correlation[row, col] = 0
    if file_store:
        if file_path == '':
            file_path = os.getcwd()+os.sep + file_name + '-FC_ratio_sample.txt'
        else:
            file_path = os.getcwd() + os.sep + file_path + os.sep + file_name + '-FC_ratio_sample.txt'
        np.savetxt(file_path, correlation, delimiter='\t')
    return correlation, timestamp_array


#bold>fc
def bold_to_fc(file_name, bold_array, file_store=False, file_path=''):
    correlation = np.corrcoef(bold_array)
    correlation[np.isnan(correlation)] = 0
    row, col = np.diag_indices_from(correlation)
    correlation[row, col] = 0
    if file_store:
        if file_path == '':
            file_path = os.getcwd()+os.sep + file_name + '-FC.txt'
        else:
            file_path = os.getcwd() + os.sep + file_path + os.sep + file_name + '-FC.txt'
        np.savetxt(file_path, correlation, delimiter='\t')
    return correlation


def data_augmentation(file_id, original_data, voxel_to_bold_type, bold_to_fc_type, mask, percent):
    bold_matrices = []
    fc_arrays = []
    graphs = []
    if voxel_to_bold_type == 'NoAug':
        for m in mask:
            bold_matrix = voxel_to_bold(file_name=file_id, original_data=original_data, mask=m, roi_ratio=1)
            bold_matrices.append(bold_matrix)
    else:
        for m in mask:
            bold_matrix = voxel_to_bold(file_name=file_id, original_data=original_data, mask=m, roi_ratio=0.3)
            bold_matrices.append(bold_matrix)
    if bold_to_fc_type == 'NoAug':
        for bold_matrix in bold_matrices:
            fc_array = bold_to_fc(file_name=file_id, bold_array=bold_matrix)
            fc_array[np.isnan(fc_array)] = 0
            fc_arrays.append(fc_array)
    elif bold_to_fc_type == 'SlideWindow':
        for bold_matrix in bold_matrices:
            fc_array = bold_to_fc_augmented_slide_window(file_name=file_id, bold_array=bold_matrix, win_size=80)
            fc_array[np.isnan(fc_array)] = 0
            fc_arrays.append(fc_array)
    else:
        for bold_matrix in bold_matrices:
            fc_array, timestamp_array = bold_to_fc_augmented_ratio_sample(file_name=file_id, bold_array=bold_matrix, ratio=0.3)
            fc_array[np.isnan(fc_array)] = 0
            fc_arrays.append(fc_array)
    for fc_array in fc_arrays:
        graph = generate_graph(fc_array, percent)
        graphs.append(graph)
    return graphs


#txt DGL
def generate_graph(txt_array, percent):
    min_max_scaler = MinMaxScaler()
    scaled_txt_array = min_max_scaler.fit_transform(txt_array.T)
    array = scaled_txt_array.T
    abs_array = abs(array)
    baseline = np.quantile(abs_array, 1 - percent)
    abs_array[abs_array < baseline] = 0
    arr_sparse = sparse.csr_matrix(abs_array)
    graph = dgl.from_scipy(arr_sparse)
    #DGL
    min_max_scaler = MinMaxScaler()
    scaled_array = min_max_scaler.fit_transform(array.T)
    array = scaled_array.T
    graph.ndata['feat'] = torch.from_numpy(array)
    return graph


#entry
def main(mode, data_preprocess_config, num_data, atlases):
    assert mode in ['preprocess', 'dataloader']
    if mode == 'preprocess':
        voxel_dir = data_preprocess_config['voxel_dir']
        graph_dir = data_preprocess_config['graph_dir']
        augmentation_method = data_preprocess_config['augmentation_method']
        n_epoch = data_preprocess_config['n_epoch']
        if type(data_preprocess_config['mask_file_path']) == list:
            mask1 = load_nifti(data_preprocess_config['mask_file_path'][0])
            mask2 = load_nifti(data_preprocess_config['mask_file_path'][1])
            mask3 = load_nifti(data_preprocess_config['mask_file_path'][2])
            mask4 = load_nifti(data_preprocess_config['mask_file_path'][3])
            mask5 = load_nifti(data_preprocess_config['mask_file_path'][4])
            mask6 = load_nifti(data_preprocess_config['mask_file_path'][5])
            flat_mask2 = mask2.flatten()
            unique_labels = np.unique(flat_mask2)
            nonzero_labels = unique_labels[unique_labels != 0]
            new_labels = np.arange(1, len(nonzero_labels) + 1)
            label_map = dict(zip(nonzero_labels, new_labels))
            reindexed_flat = np.vectorize(lambda x: label_map.get(x, 0))(flat_mask2)
            mask2 = reindexed_flat.reshape(mask2.shape)
            flat_mask5 = mask5.flatten()
            unique_labels = np.unique(flat_mask5)
            nonzero_labels = unique_labels[unique_labels != 0]
            new_labels = np.arange(1, len(nonzero_labels) + 1)
            label_map = dict(zip(nonzero_labels, new_labels))
            reindexed_flat = np.vectorize(lambda x: label_map.get(x, 0))(flat_mask5)
            mask5 = reindexed_flat.reshape(mask5.shape)
            mask = [mask1,mask2,mask3,mask4,mask5,mask6]
        voxel_to_bold_type = augmentation_method.split('_')[0]
        bold_to_fc_type = augmentation_method.split('_')[1]
        percent = data_preprocess_config['percent']
        file_id_list = data_preprocess_config['file_id_list']
        if not os.path.exists(os.path.join(graph_dir, augmentation_method)):
            os.mkdir(os.path.join(graph_dir, augmentation_method))
            # each_voxel_file_list = os.listdir(voxel_dir)
        for i in range(len(file_id_list)):
            each_voxel_file = file_id_list[i]
            file_id = each_voxel_file.split('.')[0]
            pos_ = file_id.find('_')
            ID = file_id[:pos_]
            if 'LR' in file_id:
                pe = 'LR'
            elif 'RL' in file_id:
                pe = 'RL'
            if 'rest1' in file_id:     
                voxel_filepath = os.path.join(os.path.join(voxel_dir[0], ID, 'MNINonLinear', 'Results', 'rfMRI_REST1_' + pe, 'rfMRI_REST1_' + pe + '.nii.gz'))
            elif 'rest2' in file_id:     
                voxel_filepath = os.path.join(os.path.join(voxel_dir[1], ID, 'MNINonLinear', 'Results', 'rfMRI_REST2_' + pe, 'rfMRI_REST2_' + pe + '.nii.gz'))
            original_data = np.array(nib.load(voxel_filepath).dataobj)
            for each_epoch in range(0,n_epoch):
                if not os.path.exists(os.path.join(graph_dir, 'A424', augmentation_method, str(each_epoch), file_id+'.pkl')):
                    augmented_graphs = data_augmentation(file_id, original_data, voxel_to_bold_type, bold_to_fc_type, mask, percent)
                    for augmented_graph,atlas in zip(augmented_graphs,atlases):
                        if not os.path.exists(os.path.join(graph_dir, atlas, augmentation_method, str(each_epoch))):
                            os.makedirs(os.path.join(graph_dir, atlas, augmentation_method, str(each_epoch)), exist_ok=True)
                        with open(os.path.join(graph_dir, atlas, augmentation_method, str(each_epoch), file_id+'.pkl'), 'wb') as pickle_file:
                            pickle.dump(augmented_graph, pickle_file)
                print('EPOCH FINISH: ' + str(each_epoch) + ':' + str(n_epoch))
            print('AUGMENT GRAPH FINISH: ' + str(i) + ':' + str(len(file_id_list)))
    else:
        graph_dir = data_preprocess_config['graph_dir']
        dataloader_dir = data_preprocess_config['dataloader_dir']
        augmentation_method = data_preprocess_config['augmentation_method']
        n_epoch = data_preprocess_config['n_epoch']
        batch_size = data_preprocess_config['batch_size']
        for atlas in atlases:
            if not os.path.exists(os.path.join(dataloader_dir, atlas, augmentation_method)):
                os.makedirs(os.path.join(dataloader_dir, atlas, augmentation_method), exist_ok=True)
            for each_epoch in range(n_epoch*8):
                print(str(each_epoch) + 'epoch generation start')
                dire = os.listdir(os.path.join(graph_dir, atlas, augmentation_method, str(each_epoch % n_epoch)))
                each_train_epoch_list = []
                if each_epoch < 25:
                    train_index = utils_cut_list(list(range(num_data)),batch_size)
                else:
                    train_index = []
                    for batch in generate_batches(n=num_data-1,batch_size=batch_size, seed=each_epoch):
                        train_index.append(batch)
                for each_batch in train_index:
                    each_train_batch_list = []
                    for each_graph in each_batch:
                        each_dgl_graph = load_pkl(os.path.join(graph_dir, atlas, augmentation_method, str(each_epoch % n_epoch), dire[each_graph]))
                        each_train_batch_list.append(each_dgl_graph)
                    each_train_epoch_list.append(each_train_batch_list)

                with open(os.path.join(dataloader_dir, atlas, augmentation_method, str(each_epoch) + '_train.pkl'), 'wb') as pickle_file:  
                    pickle.dump(each_train_epoch_list, pickle_file)


def utils_cut_list(lists, cut_len):
    res_data = []
    if len(lists) > cut_len:
        for i in range(int(len(lists) / cut_len)):
            cut_a = lists[cut_len * i:cut_len * (i + 1)]
            res_data.append(cut_a)

        last_data = lists[int(len(lists) / cut_len) * cut_len:]
        if last_data:
            res_data.append(last_data)
    else:
        res_data.append(lists)
    return res_data


def generate_batches(n=2116, batch_size=8, seed=42):
    numbers = list(range(n+1))  # 0 .. n inclusive
    random.seed(seed)
    random.shuffle(numbers)
    for i in range(0, len(numbers), batch_size):
        yield numbers[i:i+batch_size]  # last batch may be shorter


#file_id list
def generate_chosen_index(subject_label_dict, train_test_split_ratio):
    #id list
    label_0_file_id_list = []
    label_1_file_id_list = []
    label_2_file_id_list = []
    for k, v in subject_label_dict.items():
        if v == 0: label_0_file_id_list.append(k)
        if v == 1: label_1_file_id_list.append(k)
        if v == 2: label_2_file_id_list.append(k)
    label_0_file_id_list = random.sample(label_0_file_id_list, 60)
    label_1_file_id_list = random.sample(label_1_file_id_list, 60)
    file_id_list = label_0_file_id_list + label_1_file_id_list + label_2_file_id_list

    chosen_index = {}
    random.shuffle(file_id_list)
    chosen_index = {
        'train': file_id_list
    }
    return chosen_index, file_id_list




if __name__ == '__main__':
    random.seed(1024)
    import warnings
    warnings.filterwarnings('ignore')
    names_train = []
    with open(r'...\HCP_recordings_train_all.txt', 'r') as f:
        for line in f:
            names_train.append(line.strip())

    mode = 'dataloader'
    data_preprocess_config = {
        'voxel_dir': [r'.../REST1', r'.../REST2'],
        'graph_dir': r'.../HCP_BrainNetworkCL/graph1',
        'dataloader_dir': r'.../HCP_BrainNetworkCL/dataloader1',
        'mask_file_path': [r'.../atlases/AICHA.nii',
                           r'.../atlases/AAL3v1.nii',
                           r'.../atlases/BN_Atlas_246_2mm.nii',
                           r'.../atlases/Schaefer2018_100Parcels_17Networks_order_FSLMNI152_2mm.nii',
                           r'.../atlases/ROI_MNI_V4.nii',
                           r'.../atlases/A424+2mm.nii'],
        'n_epoch': 25,
        'percent': 0.15,
        'file_id_list': names_train,
        'batch_size': 8,
    }

    print('Aug_RatioSample Start')
    data_preprocess_config['augmentation_method'] = 'Aug_RatioSample'
    main(mode, data_preprocess_config, len(names_train), ['AICHA','AAL3', 'BN', 'SCH', 'AAL', 'A424'])
    print('Aug_RatioSample Finish')

