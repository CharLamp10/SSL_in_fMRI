# SSL_in_fMRI
This repository includes all code related to our paper: Generalizability of Self-Supervised Learning Methods for Brain Disorder Classification Using Resting-State fMRI datasets. The paper is currently under review. Code developed and tested in Python 3.11.8 using PyTorch 2.1.2. Below are some necessary requirements.
```python
numpy == 1.26.4
scikit-learn == 0.25.0
pytorch-lightning == 1.9.5
nibabel == 5.2.1
nilearn == 0.10.4
lightning-bolts == 0.7.0
pandas == 2.2.3
datasets == 3.6.0
torch-geometric == 2.5.2
torch-scatter == 2.1.2
torch-sparse == 0.6.18
templateflow == 24.2.2
transformers == 4.48.1
arrow == 1.3.0
```

# Supervised Learning vs semi-supervised learning vs internal self-supervised learning vs external self-supervised learning
![Architecture Diagram](paper_plots/main_plot.png)

# Examined methods
![Architecture Diagram](paper_plots/methods_plot.png)

# Download preprocessed fMRI data
- Preprocessed HCP data can be downloaded from the official webiste of the HCP: https://db.humanconnectome.org . One need to create an account to download the data. Once logged in, one can click the "Subjects with 3T MR session data" option at the "WU-Minn HCP Data - 1200 Subjects" panel and then select the following packages to download: Resting State fMRI 1 Preprocessed and Resting State fMRI 2 Preprocessed. These packages have size 6492.25 GB and 6112.31 GB, respectively. Phenotypic information can also be downloaded from the same site. Click the "WU-Minn HCP Data - 1200 Subjects" and then download "Behavioral Data" from Quick downloads
- Preprocessed ABIDE I data can be downloaded following the instructions in https://preprocessed-connectomes-project.org/abide/download.html . Specifically, one can download for free the cyberduck software (https://cyberduck.io/). Following, one can open cyberduck -> Open Connection -> FTP (choose Amazon S3) -> Access Key ID (anonymous) -> Path -> /fcp-indi/data/Projects/ABIDE/Outputs/fmriprep. One should see two folders, one named "fmriprep" and one named "freesurfer". One can proceed with downloading the "fmriprep" folder. Phenotypic information can also be downloaded from the cyberduck application (full path: /fcp-indi/data/Projects/ABIDE/Phenotypic_V1_0B_preprocessed1.csv)
- Preprocessed ABIDE II data can be downloaded following the exact same procedure as above but change the path to /fcp-indi/data/Projects/ABIDE2/Outputs/fmriprep . Phenotypic information can be downloaded from https://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html ("ABIDE II Composite Phenotypic File" under phenotypic data, under ABIDE II downloads). Phenotypic information can also be downloaded from the cyberduck application.
- Preprocessed ADHD-200 data can be downloaded following the exact same procedure as above but change the path to /fcp-indi/data/Projects/ADHD200/Outputs/fmriprep . Phenotypic information can be downloaded from https://fcon_1000.projects.nitrc.org/indi/adhd200/. Phenotypic information can also be downloaded from the cyberduck application (full path: /fcp-indi/data/Projects/ABIDE/Phenotypic_V1_0B_preprocessed1.csv).
- Preprocessed ADNI data do not exist. However, we can provide our preprocessed and parcellated ADNI data uppon request.

# Download atlases
The six atlases (SCH, AAL, AAL3, BN, AICHA and A424) can be downloaded from (https://github.com/ThomasYeoLab/CBIG/tree/v0.14.3-Update_Yeo2011_Schaefer2018_labelname/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI, https://www.gin.cnrs.fr/en/tools/aal/, https://www.oxcns.org/aal3.html, https://atlas.brainnetome.org/download.html, https://www.gin.cnrs.fr/en/tools/aicha/ and https://github.com/emergelab/hierarchical-brain-atlas).

# Parcellate and filter fMRI data
- HCP. Considering that there are two folders REST1 and REST2 at certain locations containing the downloaded files, one can run the data_preparations/parcellate_HCP.py script to extract the time-series from the ROIs of the selected atlas, giving as input the path to these folders, the path to the atlas and the output directory. Following, one should run the data_preparations/subsampling_HCP.py script to downsample data to a TR of 1.5 s, giving as input the path to the output directory from the previous script.
- ABIDE I. Considering there is a folder named fmriprep (downloaded from cyberduck) at a certain location and a .csv phenotypic file, one can run the data_preparations/parcellate_ABIDEI.py script to extract the time-series from the ROIs of the selected atlas, giving as input the path to the fmriprep folder, the path to the atlas, the path to the phenotypic file and the output directory.
- ABIDE II. Considering there is a folder named fmriprep (downloaded from cyberduck) at a certain location and a .csv phenotypic file, one can run the data_preparations/parcellate_ABIDEII.py script to extract the time-series from the ROIs of the selected atlas, giving as input the path to the fmriprep folder, the path to the atlas, the path to the phenotypic file and the output directory.
- ADHD-200. Considering there is a folder named fmriprep (downloaded from cyberduck) at a certain location and a .csv phenotypic file, one can run the data_preparations/parcellate_ADHD200.py script to extract the time-series from the ROIs of the selected atlas, giving as input the path to the fmriprep folder, the path to the atlas, the path to the phenotypic file and the output directory.
- ADNI. Considering there is a folder named fmriprep (preprocessed via fMRIPrep) at a certain location and a .csv phenotypic file, one can run the data_preparations/parcellate_ADNI.py script to extract the time-series from the ROIs of the selected atlas, giving as input the path to the fmriprep folder, the path to the atlas, the path to the phenotypic file and the output directory.

# Prepare data to be fed to the DL models
- HCP. Run the script data_preparations/prepare_HCP_data.py using as inputs the path of the output directory from the data_preparations/parcellate_HCP.py and an output directory
- ABIDE I. Run the script data_preparations/prepare_ABIDEI_data.py using as inputs the path of the output directory from the data_preparations/parcellate_ABIDEI.py and an output directory
- ABIDE II. Run the script data_preparations/prepare_ABIDEII_data.py using as inputs the path of the output directory from the data_preparations/parcellate_ABIDEII.py and an output directory
- ADHD-200. Run the script data_preparations/prepare_ADHD200_data.py using as inputs the path of the output directory from the data_preparations/parcellate_ADHD200.py and an output directory
- ADNI. Run the script data_preparations/prepare_ADNI_data.py using as inputs the path of the output directory from the data_preparations/parcellate_ADNI.py and an output directory

# Prepare data for ST-HACL, BrainLM and FROG
To prepare the data for the ST-HACL, one needs to run the script prepare_data_for_ST_HACL.py twice, once setting mode = "preprocess" and once setting mode = "dataloader". To prepare data for BrainLM, one needs to run the script prepare_data_for_BrainLM.py 6 times (corresponding to the six atlases), changing the variable atlas. To prepare data for FROG, one needs to run the scripts: DataPreprocessing2_Similarity.py, DataPreprocessing3_Norm.py, DataPreprocessing4_Padding.py and DataPreprocessing5_Augment.py located at .../source_code/FROG2/DataPreprocessing. More details about where to download the folder source_code see below.

For exact replication of our results, one can request our already preprocessed and parcellated data by contacting me at xaralabos10@hotmail.gr or charalampos.lamprou@ku.ac.ae.  

**For all following scripts, it is important to use the same --path_save!!!**

# Pretraining
To train the different methods, please download the folder "source_code" from the following link: https://drive.google.com/drive/folders/1YCL49ZZv4GRTT-5kVw39ZzI9y-4NHlVJ?usp=sharing and place it anywhere in your pc. This folder contains the original implementations of all the examined methods. Their scripts have been slightly modified to enable consistency across evaluation settings (K-fold CV), output structure etc. The important parts of the scripts e.g. model archtecture, training details etc have not been altered.

To pretrain A-GCL, BraGCL, FROG, GCDA, ST-HACL, UCGL, VarCoNet navigate to the parent folder (SSL_in_fMRI) and run:
```python
python -m pretraining.A_GCL \ 
  --path_data .../HCP \
  --path_save .../FOLDER \
  --save_models \
  --save_results
```
There are additional input arguments that one can set. For more information check the script. To run BraGCL, FROG, GCDA, ST-HACL, UCGL, VarCoNet you can use the exact same format but change A_GCL to: BraGCL, FROG, GCDA, ST_HACL, VarCoNet, respectively. Although the basic input arguments are the same, each method has different architecture and training arguments. If you want to alter them and not proceed with the defaults please check the scripts and the original papers for more information. Note that for ST-HACL the input data are not the same as for the other methods, because, according to the original implementation, augmentation is performed in the MNI space as well. Make sure when run it to set path_data to the correct path (the one defined in the ... script for saving the dataloaders)!!!


To pretrain BrainMass navigate to the parent folder (SSL_in_fMRI) run:
```python
PYTHONPATH=$(pwd) torchrun --nproc_per_node=4 pretraining/BrainMass.py --path_data .../HCP --path_save .../FOLDER --atlas SCH
```
Note that to pretrain BrainMass for all atlases, the above code must be run 6 times (corresponding to the six atlases), changing the atlas name.

To pretrain BrainLM navigate to the folder source_code/BrainLM and run:
```python
python train.py \
  --output_dir training-runs/SCH \
  --train_dataset_path .../HCP/BrainLM/SCH/train \
  --val_dataset_path .../HCP/BrainLM/SCH/train \
  --coords_dataset_path .../HCP/BrainLM/SCH/Brain_Region_Coordinates \
  --hidden_size 128 \
  --num_hidden_layers 4 \
  --num_attention_heads 4  \
  --intermediate_size 512 \
  --decoder_hidden_size 128 \
  --decoder_num_hidden_layers 2 \
  --decoder_num_attention_heads 4 \
  --decoder_intermediate_size 512 \
  --attention_probs_dropout_prob 0.1 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 16 \
  --save_total_limit 1000 \
  --dataloader_num_workers 3 \
  --dataloader_pin_memory True \
  --eval_steps 4 \
  --save_steps 4
```
Note that to pretrain BrainLM for all atlases, the above code must be run 6 times (corresponding to the six atlases), changing the atlas name at the output_dir, train_dataset_path, val_dataset_path and coords_dataset_path. Once all 6 runs are completed, run the following script:
To pretrain A-GCL, BraGCL, FROG, GCDA, ST-HACL, UCGL, VarCoNet navigate to the parent folder (SSL_in_fMRI) run:
```python
python -m pretraining.BrainLM \ 
  --path_pretrained .../training-runs \
  --path_save .../FOLDER \
  --save_models \
  --save_results
```

# Transfer to ABIDE I, ADHD-200 and ADNI datasets.
To test the pretrained encoders on downstream disorder classification tasks navigate to the parent folder (SSL_in_fMRI) and run:
```python
python -m disorder_classification.disorder_classification_A_GCL \
  --dataset ABIDEI \
  --preprocessing fmriprep \
  --path_data .../data \
  --path_save .../FOLDER \
  --save_models \
  --save_results
```
To run BraGCL, FROG, GCDA, ST-HACL, UCGL, VarCoNet you can use the exact same format but change A_GCL to: BraGCL, FROG, GCDA, ST_HACL, VarCoNet, respectively. To test on ADHD-200 and ADNI, you can use the exact same format but change ABIDEI to ADHD200 or ADNI. The preprocessing variable is not necessary as it will default to fmriprep if not specified. However, we included it to enable users easily apply the same scripts to data preprocessed with other pipelines. If you changed any model architecture related hyperparameters when running the pretraining scripts, you should apply the same changes here to avoid errors. 

To test the pretrained encoders of BrainLM and BrainMass on downstream disorder classification tasks navigate to the parent folder (SSL_in_fMRI) and run: 
```python
python -m disorder_classification.disorder_classification_BrainLM \
  --dataset ABIDEI \
  --preprocessing fmriprep \
  --path_data .../data \
  --path_pretrained .../source_code/BrainLM/pretrained_models/2023-06-06-22_15_00-checkpoint-1400 \
  --path_coords .../SSL_in_fMRI/data_preparations/coords \
  --path_save .../FOLDER \
  --save_models \
  --save_results
```

```python
python -m disorder_classification.disorder_classification_BrainMass \
  --dataset ABIDEI \
  --preprocessing fmriprep \
  --path_data .../data \
  --path_pretrained .../source_code/BrainMass2/checkpoints/checkpoints_test/test.pth \
  --path_save .../FOLDER \
  --save_models \
  --save_results
```
The main addition is the path_pretrained parameter. BrainMass and BrainLM have shared the weights from their original implementation. So, we use for inference, together with our own trained models.

# Test on ABIDE II using the classification heads from ABIDE I.
To test the pretrained encoders on ABIDE II navigate to the parent folder (SSL_in_fMRI) and run:
```python
python -m ABIDEII_classification.ABIDEII_classification_A_GCL \
  --dataset ABIDEII \
  --preprocessing fmriprep \
  --path_data .../data \
  --path_save .../FOLDER \
  --save_results
```
To run BraGCL, FROG, GCDA, ST-HACL, UCGL, VarCoNet you can use the exact same format but change A_GCL to: BraGCL, FROG, GCDA, ST_HACL, VarCoNet, respectively. The preprocessing variable is not necessary as it will default to fmriprep if not specified. However, we included it to enable users easily apply the same scripts to data preprocessed with other pipelines. If you changed any model architecture related hyperparameters when running the pretraining scripts, you should apply the same changes here to avoid errors. 

To test the pretrained encoders of BrainLM and BrainMass on ABIDE II navigate to the parent folder (SSL_in_fMRI) and run: 
```python
python -m ABIDEII_classification.ABIDEII_classification_BrainLM \
  --dataset ABIDEII \
  --preprocessing fmriprep \
  --path_data .../data \
  --path_pretrained .../source_code/BrainLM/pretrained_models/2023-06-06-22_15_00-checkpoint-1400 \
  --path_coords .../SSL_in_fMRI/data_preparations/coords \
  --path_save .../FOLDER \
  --save_results
```

```python
python -m disorder_classification.disorder_classification_BrainMass \
  --dataset ABIDEII \
  --preprocessing fmriprep \
  --path_data .../data \
  --path_pretrained .../source_code/BrainMass2/checkpoints/checkpoints_test/test.pth \
  --path_save .../FOLDER \
  --save_results
```
The main addition is the path_pretrained parameter. BrainMass and BrainLM have shared the weights from their original implementation. So, we use for inference, together with our own trained models.

# Extracting and plotting results
Scripts to extract and plot results exist in the result_scripts folder. Running them is quite straightforward. All of them require the path_save were all previous scripts saved their results. 
- display_results.py: takes as input the path where results are saved, the dataset name and the atlas and plots the results for all methods.
- plot_results.py: takes as input the path where results are saved and plots the results.

# Replicating our results
All results (models, predictions etc) produced by the abovementioned scripts can be downloaded from the following link: https://drive.google.com/drive/folders/1Yy6tSpcGLAl0i3JxTrqqqXQKqcuPHyBL?usp=sharing. The .pkl files that inlude the results of disorder classification also include the IDs of the subjects used for training, validation and testing, at each fold of the 10-fold CV. In this way we enable future studies to directly compare their models to ours (by using the same subjects for training, validation and testing), thus eliminating the need to run our code from scratch. In contrast, one can directly use the results extracted from the abovementioned scripts, when applied to the files downloaded from the aforementioned link. 

If you have any inquiry, encouter an error or need help understanding how to use this repository don't hesitate to contact us at: xaralabos10@hotmail.gr or charalampos.lamprou@ku.ac.ae
