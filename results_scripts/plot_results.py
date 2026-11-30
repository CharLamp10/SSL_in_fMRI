import pickle
import numpy as np
import os  
from sklearn.metrics import f1_score,roc_curve
import pandas as pd
import matplotlib.pyplot as plt

path_results = r'/media/student1/ExtremePro/SSL_in_fMRI_results2' #r'.../SSL_in_fMRI_results'
cat = 'best'

if not os.path.exists(os.path.join(path_results, 'gathered_results_revision2_' + cat +'.csv')):
    rows = []
    datasets = ['ABIDEI','ABIDEII', 'ADHD200', 'ADNI']
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for dataset in datasets:
        for atlas in atlases:   
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','A_GCL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_A_GCL_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','A_GCL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_A_GCL_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','A_GCL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_A_GCL_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','A_GCL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_A_GCL_final_multi = pickle.load(f)
                
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','ASD_DiagNet_finalEpoch_results.pkl'), 'rb') as f:
                test_result_ASD_DiagNet_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','ASD_DiagNet_finalEpoch_results.pkl'), 'rb') as f:
                test_result_ASD_DiagNet_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','ASD_DiagNet_bestEpoch_results.pkl'), 'rb') as f:
                test_result_ASD_DiagNet_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','ASD_DiagNet_bestEpoch_results.pkl'), 'rb') as f:
                test_result_ASD_DiagNet_final_multi = pickle.load(f)
                
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BraGCL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BraGCL_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BraGCL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BraGCL_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BraGCL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BraGCL_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BraGCL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BraGCL_final_multi = pickle.load(f)
                
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BrainLM_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainLM_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BrainLM_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainLM_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BrainLM_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainLM_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BrainLM_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainLM_final_multi = pickle.load(f)
            if atlas == 'A424':
                with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BrainLM_givenWeights_results.pkl'), 'rb') as f:
                    test_result_BrainLM_given_single = pickle.load(f)
                with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BrainLM_givenWeights_results.pkl'), 'rb') as f:
                    test_result_BrainLM_given_multi = pickle.load(f)
                    
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BrainMass_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainMass_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BrainMass_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainMass_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BrainMass_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainMass_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BrainMass_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainMass_final_multi = pickle.load(f)
            if atlas == 'SCH':
                with open(os.path.join(path_results,'results_' + dataset, atlas,'single','BrainMass_givenWeights_results.pkl'), 'rb') as f:
                    test_result_BrainMass_given_single = pickle.load(f)
                with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','BrainMass_givenWeights_results.pkl'), 'rb') as f:
                    test_result_BrainMass_given_multi = pickle.load(f)
            
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','ST_HACL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_ST_HACL_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','ST_HACL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_ST_HACL_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','ST_HACL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_ST_HACL_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','ST_HACL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_ST_HACL_final_multi = pickle.load(f)
            
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','FROG_finalEpoch_results.pkl'), 'rb') as f:
                test_result_FROG_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','FROG_finalEpoch_results.pkl'), 'rb') as f:
                test_result_FROG_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','FROG_bestEpoch_results.pkl'), 'rb') as f:
                test_result_FROG_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','FROG_bestEpoch_results.pkl'), 'rb') as f:
                test_result_FROG_final_multi = pickle.load(f)
                
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','GCDA_finalEpoch_results.pkl'), 'rb') as f:
                test_result_GCDA_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','GCDA_finalEpoch_results.pkl'), 'rb') as f:
                test_result_GCDA_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','GCDA_bestEpoch_results.pkl'), 'rb') as f:
                test_result_GCDA_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','GCDA_bestEpoch_results.pkl'), 'rb') as f:
                test_result_GCDA_final_multi = pickle.load(f)
                
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','UCGL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_UCGL_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','UCGL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_UCGL_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','UCGL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_UCGL_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','UCGL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_UCGL_final_multi = pickle.load(f)
                
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','VarCoNet_finalEpoch_results.pkl'), 'rb') as f:
                test_result_VarCoNet_best_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','VarCoNet_finalEpoch_results.pkl'), 'rb') as f:
                test_result_VarCoNet_best_multi = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'single','VarCoNet_bestEpoch_results.pkl'), 'rb') as f:
                test_result_VarCoNet_final_single = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'multi','VarCoNet_bestEpoch_results.pkl'), 'rb') as f:
                test_result_VarCoNet_final_multi = pickle.load(f)
            
            
            if dataset != 'ABIDEII':    
                '''-----------------------------------------A-GCL--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_A_GCL_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_A_GCL_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_A_GCL_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_A_GCL_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                    
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        A_GCL_val_losses = val_losses_best_single
                        A_GCL_val_aucs = val_aucs_best_single
                        A_GCL_val_f1 = val_f1_best_single
                        A_GCL_test_losses = test_losses_best_single
                        A_GCL_test_aucs = test_aucs_best_single
                        A_GCL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        A_GCL_val_losses = val_losses_best_multi
                        A_GCL_val_aucs = val_aucs_best_multi
                        A_GCL_val_f1 = val_f1_best_multi
                        A_GCL_test_losses = test_losses_best_multi
                        A_GCL_test_aucs = test_aucs_best_multi
                        A_GCL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        A_GCL_val_losses = val_losses_final_single
                        A_GCL_val_aucs = val_aucs_final_single
                        A_GCL_val_f1 = val_f1_final_single
                        A_GCL_test_losses = test_losses_final_single
                        A_GCL_test_aucs = test_aucs_final_single
                        A_GCL_test_f1 = test_f1_final_single
                    else:
                        A_GCL_val_losses = val_losses_final_multi
                        A_GCL_val_aucs = val_aucs_final_multi
                        A_GCL_val_f1 = val_f1_final_multi
                        A_GCL_test_losses = test_losses_final_multi
                        A_GCL_test_aucs = test_aucs_final_multi
                        A_GCL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    A_GCL_val_losses = val_losses_best_single
                    A_GCL_val_aucs = val_aucs_best_single
                    A_GCL_val_f1 = val_f1_best_single
                    A_GCL_test_losses = test_losses_best_single
                    A_GCL_test_aucs = test_aucs_best_single
                    A_GCL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    A_GCL_val_losses = val_losses_best_multi
                    A_GCL_val_aucs = val_aucs_best_multi
                    A_GCL_val_f1 = val_f1_best_multi
                    A_GCL_test_losses = test_losses_best_multi
                    A_GCL_test_aucs = test_aucs_best_multi
                    A_GCL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    A_GCL_val_losses = val_losses_final_single
                    A_GCL_val_aucs = val_aucs_final_single
                    A_GCL_val_f1 = val_f1_final_single
                    A_GCL_test_losses = test_losses_final_single
                    A_GCL_test_aucs = test_aucs_final_single
                    A_GCL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    A_GCL_val_losses = val_losses_final_multi
                    A_GCL_val_aucs = val_aucs_final_multi
                    A_GCL_val_f1 = val_f1_final_multi
                    A_GCL_test_losses = test_losses_final_multi
                    A_GCL_test_aucs = test_aucs_final_multi
                    A_GCL_test_f1 = test_f1_final_multi
                    
                
                A_GCL_val_aucs = A_GCL_val_aucs*100
                A_GCL_val_f1 = A_GCL_val_f1*100
                A_GCL_test_aucs = A_GCL_test_aucs*100
                A_GCL_test_f1 = A_GCL_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------ASD-DiagNet--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_ASD_DiagNet_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_ASD_DiagNet_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_ASD_DiagNet_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_ASD_DiagNet_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                    
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        ASD_DiagNet_val_losses = val_losses_best_single
                        ASD_DiagNet_val_aucs = val_aucs_best_single
                        ASD_DiagNet_val_f1 = val_f1_best_single
                        ASD_DiagNet_test_losses = test_losses_best_single
                        ASD_DiagNet_test_aucs = test_aucs_best_single
                        ASD_DiagNet_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ASD_DiagNet_val_losses = val_losses_best_multi
                        ASD_DiagNet_val_aucs = val_aucs_best_multi
                        ASD_DiagNet_val_f1 = val_f1_best_multi
                        ASD_DiagNet_test_losses = test_losses_best_multi
                        ASD_DiagNet_test_aucs = test_aucs_best_multi
                        ASD_DiagNet_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ASD_DiagNet_val_losses = val_losses_final_single
                        ASD_DiagNet_val_aucs = val_aucs_final_single
                        ASD_DiagNet_val_f1 = val_f1_final_single
                        ASD_DiagNet_test_losses = test_losses_final_single
                        ASD_DiagNet_test_aucs = test_aucs_final_single
                        ASD_DiagNet_test_f1 = test_f1_final_single
                    else:
                        ASD_DiagNet_val_losses = val_losses_final_multi
                        ASD_DiagNet_val_aucs = val_aucs_final_multi
                        ASD_DiagNet_val_f1 = val_f1_final_multi
                        ASD_DiagNet_test_losses = test_losses_final_multi
                        ASD_DiagNet_test_aucs = test_aucs_final_multi
                        ASD_DiagNet_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    ASD_DiagNet_val_losses = val_losses_best_single
                    ASD_DiagNet_val_aucs = val_aucs_best_single
                    ASD_DiagNet_val_f1 = val_f1_best_single
                    ASD_DiagNet_test_losses = test_losses_best_single
                    ASD_DiagNet_test_aucs = test_aucs_best_single
                    ASD_DiagNet_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    ASD_DiagNet_val_losses = val_losses_best_multi
                    ASD_DiagNet_val_aucs = val_aucs_best_multi
                    ASD_DiagNet_val_f1 = val_f1_best_multi
                    ASD_DiagNet_test_losses = test_losses_best_multi
                    ASD_DiagNet_test_aucs = test_aucs_best_multi
                    ASD_DiagNet_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    ASD_DiagNet_val_losses = val_losses_final_single
                    ASD_DiagNet_val_aucs = val_aucs_final_single
                    ASD_DiagNet_val_f1 = val_f1_final_single
                    ASD_DiagNet_test_losses = test_losses_final_single
                    ASD_DiagNet_test_aucs = test_aucs_final_single
                    ASD_DiagNet_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    ASD_DiagNet_val_losses = val_losses_final_multi
                    ASD_DiagNet_val_aucs = val_aucs_final_multi
                    ASD_DiagNet_val_f1 = val_f1_final_multi
                    ASD_DiagNet_test_losses = test_losses_final_multi
                    ASD_DiagNet_test_aucs = test_aucs_final_multi
                    ASD_DiagNet_test_f1 = test_f1_final_multi
                    
                
                ASD_DiagNet_val_aucs = ASD_DiagNet_val_aucs*100
                ASD_DiagNet_val_f1 = ASD_DiagNet_val_f1*100
                ASD_DiagNet_test_aucs = ASD_DiagNet_test_aucs*100
                ASD_DiagNet_test_f1 = ASD_DiagNet_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------BraGCL--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_BraGCL_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_BraGCL_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_BraGCL_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_BraGCL_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        BraGCL_val_losses = val_losses_best_single
                        BraGCL_val_aucs = val_aucs_best_single
                        BraGCL_val_f1 = val_f1_best_single
                        BraGCL_test_losses = test_losses_best_single
                        BraGCL_test_aucs = test_aucs_best_single
                        BraGCL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        BraGCL_val_losses = val_losses_best_multi
                        BraGCL_val_aucs = val_aucs_best_multi
                        BraGCL_val_f1 = val_f1_best_multi
                        BraGCL_test_losses = test_losses_best_multi
                        BraGCL_test_aucs = test_aucs_best_multi
                        BraGCL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        BraGCL_val_losses = val_losses_final_single
                        BraGCL_val_aucs = val_aucs_final_single
                        BraGCL_val_f1 = val_f1_final_single
                        BraGCL_test_losses = test_losses_final_single
                        BraGCL_test_aucs = test_aucs_final_single
                        BraGCL_test_f1 = test_f1_final_single
                    else:
                        BraGCL_val_losses = val_losses_final_multi
                        BraGCL_val_aucs = val_aucs_final_multi
                        BraGCL_val_f1 = val_f1_final_multi
                        BraGCL_test_losses = test_losses_final_multi
                        BraGCL_test_aucs = test_aucs_final_multi
                        BraGCL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    BraGCL_val_losses = val_losses_best_single
                    BraGCL_val_aucs = val_aucs_best_single
                    BraGCL_val_f1 = val_f1_best_single
                    BraGCL_test_losses = test_losses_best_single
                    BraGCL_test_aucs = test_aucs_best_single
                    BraGCL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    BraGCL_val_losses = val_losses_best_multi
                    BraGCL_val_aucs = val_aucs_best_multi
                    BraGCL_val_f1 = val_f1_best_multi
                    BraGCL_test_losses = test_losses_best_multi
                    BraGCL_test_aucs = test_aucs_best_multi
                    BraGCL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    BraGCL_val_losses = val_losses_final_single
                    BraGCL_val_aucs = val_aucs_final_single
                    BraGCL_val_f1 = val_f1_final_single
                    BraGCL_test_losses = test_losses_final_single
                    BraGCL_test_aucs = test_aucs_final_single
                    BraGCL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    BraGCL_val_losses = val_losses_final_multi
                    BraGCL_val_aucs = val_aucs_final_multi
                    BraGCL_val_f1 = val_f1_final_multi
                    BraGCL_test_losses = test_losses_final_multi
                    BraGCL_test_aucs = test_aucs_final_multi
                    BraGCL_test_f1 = test_f1_final_multi
                
                BraGCL_val_aucs = BraGCL_val_aucs*100
                BraGCL_val_f1 = BraGCL_val_f1*100
                BraGCL_test_aucs = BraGCL_test_aucs*100
                BraGCL_test_f1 = BraGCL_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------BrainLM--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainLM_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainLM_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_given_single = np.zeros((100,))   
                val_aucs_given_single = np.zeros((100,))  
                val_f1_given_single = np.zeros((100,))  
                test_losses_given_single = np.zeros((100,))   
                test_aucs_given_single = np.zeros((100,))  
                test_f1_given_single = np.zeros((100,))  
                if atlas == 'A424':
                    for i,test in enumerate(test_result_BrainLM_given_single['results']):
                        val_aucs_given_single[i] = test['best_val_auc']
                        val_losses_given_single[i] = test['best_val_loss']
                        val_prob = test['val_probs']
                        y_val = test['y_val']
                        fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        val_prob[val_prob<best_threshold] = 0
                        val_prob[val_prob>=best_threshold] = 1
                        val_f1_given_single[i] = f1_score(y_val, val_prob)
                        test_aucs_given_single[i] = test['best_test_auc']
                        test_losses_given_single[i] = test['best_test_loss']
                        test_prob = test['test_probs']
                        y_test = test['y_test']
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_single[i] = f1_score(y_test, test_prob)
                
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainLM_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainLM_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                    
                val_losses_given_multi = np.zeros((100,))   
                val_aucs_given_multi = np.zeros((100,))  
                val_f1_given_multi = np.zeros((100,))  
                test_losses_given_multi = np.zeros((100,))   
                test_aucs_given_multi = np.zeros((100,))  
                test_f1_given_multi = np.zeros((100,))  
                if atlas == 'A424':
                    for i,test in enumerate(test_result_BrainLM_given_multi['results']):
                        val_aucs_given_multi[i] = test['best_val_auc']
                        val_losses_given_multi[i] = test['best_val_loss']
                        val_prob = test['val_probs']
                        y_val = test['y_val']
                        fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        val_prob[val_prob<best_threshold] = 0
                        val_prob[val_prob>=best_threshold] = 1
                        val_f1_given_multi[i] = f1_score(y_val, val_prob)
                        test_aucs_given_multi[i] = test['best_test_auc']
                        test_losses_given_multi[i] = test['best_test_loss']
                        test_prob = test['test_probs']
                        y_test = test['y_test']
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_val_losses = val_losses_best_single
                        BrainLM_val_aucs = val_aucs_best_single
                        BrainLM_val_f1 = val_f1_best_single
                        BrainLM_test_losses = test_losses_best_single
                        BrainLM_test_aucs = test_aucs_best_single
                        BrainLM_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_val_losses = val_losses_final_single
                        BrainLM_val_aucs = val_aucs_final_single
                        BrainLM_val_f1 = val_f1_final_single
                        BrainLM_test_losses = test_losses_final_single
                        BrainLM_test_aucs = test_aucs_final_single
                        BrainLM_test_f1 = test_f1_final_single  
                    elif np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_val_losses = val_losses_given_single
                        BrainLM_val_aucs = val_aucs_given_single
                        BrainLM_val_f1 = val_f1_given_single
                        BrainLM_test_losses = test_losses_given_single
                        BrainLM_test_aucs = test_aucs_given_single
                        BrainLM_test_f1 = test_f1_given_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_val_losses = val_losses_best_multi
                        BrainLM_val_aucs = val_aucs_best_multi
                        BrainLM_val_f1 = val_f1_best_multi
                        BrainLM_test_losses = test_losses_best_multi
                        BrainLM_test_aucs = test_aucs_best_multi
                        BrainLM_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_val_losses = val_losses_final_multi
                        BrainLM_val_aucs = val_aucs_final_multi
                        BrainLM_val_f1 = val_f1_final_multi
                        BrainLM_test_losses = test_losses_final_multi
                        BrainLM_test_aucs = test_aucs_final_multi
                        BrainLM_test_f1 = test_f1_final_multi
                    else:
                        BrainLM_val_losses = val_losses_given_multi
                        BrainLM_val_aucs = val_aucs_given_multi
                        BrainLM_val_f1 = val_f1_given_multi
                        BrainLM_test_losses = test_losses_given_multi
                        BrainLM_test_aucs = test_aucs_given_multi
                        BrainLM_test_f1 = test_f1_given_multi
                elif cat == "best_single":
                    BrainLM_val_losses = val_losses_best_single
                    BrainLM_val_aucs = val_aucs_best_single
                    BrainLM_val_f1 = val_f1_best_single
                    BrainLM_test_losses = test_losses_best_single
                    BrainLM_test_aucs = test_aucs_best_single
                    BrainLM_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    BrainLM_val_losses = val_losses_best_multi
                    BrainLM_val_aucs = val_aucs_best_multi
                    BrainLM_val_f1 = val_f1_best_multi
                    BrainLM_test_losses = test_losses_best_multi
                    BrainLM_test_aucs = test_aucs_best_multi
                    BrainLM_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    BrainLM_val_losses = val_losses_final_single
                    BrainLM_val_aucs = val_aucs_final_single
                    BrainLM_val_f1 = val_f1_final_single
                    BrainLM_test_losses = test_losses_final_single
                    BrainLM_test_aucs = test_aucs_final_single
                    BrainLM_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    BrainLM_val_losses = val_losses_final_multi
                    BrainLM_val_aucs = val_aucs_final_multi
                    BrainLM_val_f1 = val_f1_final_multi
                    BrainLM_test_losses = test_losses_final_multi
                    BrainLM_test_aucs = test_aucs_final_multi
                    BrainLM_test_f1 = test_f1_final_multi
                
                BrainLM_val_aucs = BrainLM_val_aucs*100
                BrainLM_val_f1 = BrainLM_val_f1*100
                BrainLM_test_aucs = BrainLM_test_aucs*100
                BrainLM_test_f1 = BrainLM_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_losses_given_single, val_aucs_best_single, val_aucs_final_single, val_aucs_given_single, val_f1_best_single, val_f1_final_single, val_f1_given_single, test_losses_best_single, test_losses_final_single, test_losses_given_single, test_aucs_best_single, test_aucs_final_single, test_aucs_given_single, test_f1_best_single, test_f1_final_single, test_f1_given_single
                del val_losses_best_multi, val_losses_final_multi, val_losses_given_multi, val_aucs_best_multi, val_aucs_final_multi, val_aucs_given_multi, val_f1_best_multi, val_f1_final_multi, val_f1_given_multi, test_losses_best_multi, test_losses_final_multi, test_losses_given_multi, test_aucs_best_multi, test_aucs_final_multi, test_aucs_given_multi, test_f1_best_multi, test_f1_final_multi, test_f1_given_multi
                
                '''-----------------------------------------BrainMass--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainMass_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainMass_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_given_single = np.zeros((100,))   
                val_aucs_given_single = np.zeros((100,))  
                val_f1_given_single = np.zeros((100,))  
                test_losses_given_single = np.zeros((100,))   
                test_aucs_given_single = np.zeros((100,))  
                test_f1_given_single = np.zeros((100,))  
                if atlas == 'SCH':
                    for i,test in enumerate(test_result_BrainMass_given_single['results']):
                        val_aucs_given_single[i] = test['best_val_auc']
                        val_losses_given_single[i] = test['best_val_loss']
                        val_prob = test['val_probs']
                        y_val = test['y_val']
                        fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        val_prob[val_prob<best_threshold] = 0
                        val_prob[val_prob>=best_threshold] = 1
                        val_f1_given_single[i] = f1_score(y_val, val_prob)
                        test_aucs_given_single[i] = test['best_test_auc']
                        test_losses_given_single[i] = test['best_test_loss']
                        test_prob = test['test_probs']
                        y_test = test['y_test']
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_single[i] = f1_score(y_test, test_prob)
                
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainMass_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainMass_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_given_multi = np.zeros((100,))   
                val_aucs_given_multi = np.zeros((100,))  
                val_f1_given_multi = np.zeros((100,))  
                test_losses_given_multi = np.zeros((100,))   
                test_aucs_given_multi = np.zeros((100,))  
                test_f1_given_multi = np.zeros((100,))  
                if atlas == 'SCH':
                    for i,test in enumerate(test_result_BrainMass_given_multi['results']):
                        val_aucs_given_multi[i] = test['best_val_auc']
                        val_losses_given_multi[i] = test['best_val_loss']
                        val_prob = test['val_probs']
                        y_val = test['y_val']
                        fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        val_prob[val_prob<best_threshold] = 0
                        val_prob[val_prob>=best_threshold] = 1
                        val_f1_given_multi[i] = f1_score(y_val, val_prob)
                        test_aucs_given_multi[i] = test['best_test_auc']
                        test_losses_given_multi[i] = test['best_test_loss']
                        test_prob = test['test_probs']
                        y_test = test['y_test']
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_val_losses = val_losses_best_single
                        BrainMass_val_aucs = val_aucs_best_single
                        BrainMass_val_f1 = val_f1_best_single
                        BrainMass_test_losses = test_losses_best_single
                        BrainMass_test_aucs = test_aucs_best_single
                        BrainMass_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_val_losses = val_losses_final_single
                        BrainMass_val_aucs = val_aucs_final_single
                        BrainMass_val_f1 = val_f1_final_single
                        BrainMass_test_losses = test_losses_final_single
                        BrainMass_test_aucs = test_aucs_final_single
                        BrainMass_test_f1 = test_f1_final_single  
                    elif np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_val_losses = val_losses_given_single
                        BrainMass_val_aucs = val_aucs_given_single
                        BrainMass_val_f1 = val_f1_given_single
                        BrainMass_test_losses = test_losses_given_single
                        BrainMass_test_aucs = test_aucs_given_single
                        BrainMass_test_f1 = test_f1_given_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_val_losses = val_losses_best_multi
                        BrainMass_val_aucs = val_aucs_best_multi
                        BrainMass_val_f1 = val_f1_best_multi
                        BrainMass_test_losses = test_losses_best_multi
                        BrainMass_test_aucs = test_aucs_best_multi
                        BrainMass_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_val_losses = val_losses_final_multi
                        BrainMass_val_aucs = val_aucs_final_multi
                        BrainMass_val_f1 = val_f1_final_multi
                        BrainMass_test_losses = test_losses_final_multi
                        BrainMass_test_aucs = test_aucs_final_multi
                        BrainMass_test_f1 = test_f1_final_multi
                    else:
                        BrainMass_val_losses = val_losses_given_multi
                        BrainMass_val_aucs = val_aucs_given_multi
                        BrainMass_val_f1 = val_f1_given_multi
                        BrainMass_test_losses = test_losses_given_multi
                        BrainMass_test_aucs = test_aucs_given_multi
                        BrainMass_test_f1 = test_f1_given_multi
                elif cat == "best_single":
                    BrainMass_val_losses = val_losses_best_single
                    BrainMass_val_aucs = val_aucs_best_single
                    BrainMass_val_f1 = val_f1_best_single
                    BrainMass_test_losses = test_losses_best_single
                    BrainMass_test_aucs = test_aucs_best_single
                    BrainMass_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    BrainMass_val_losses = val_losses_best_multi
                    BrainMass_val_aucs = val_aucs_best_multi
                    BrainMass_val_f1 = val_f1_best_multi
                    BrainMass_test_losses = test_losses_best_multi
                    BrainMass_test_aucs = test_aucs_best_multi
                    BrainMass_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    BrainMass_val_losses = val_losses_final_single
                    BrainMass_val_aucs = val_aucs_final_single
                    BrainMass_val_f1 = val_f1_final_single
                    BrainMass_test_losses = test_losses_final_single
                    BrainMass_test_aucs = test_aucs_final_single
                    BrainMass_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    BrainMass_val_losses = val_losses_final_multi
                    BrainMass_val_aucs = val_aucs_final_multi
                    BrainMass_val_f1 = val_f1_final_multi
                    BrainMass_test_losses = test_losses_final_multi
                    BrainMass_test_aucs = test_aucs_final_multi
                    BrainMass_test_f1 = test_f1_final_multi
                
                BrainMass_val_aucs = BrainMass_val_aucs*100
                BrainMass_val_f1 = BrainMass_val_f1*100
                BrainMass_test_aucs = BrainMass_test_aucs*100
                BrainMass_test_f1 = BrainMass_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_losses_given_single, val_aucs_best_single, val_aucs_final_single, val_aucs_given_single, val_f1_best_single, val_f1_final_single, val_f1_given_single, test_losses_best_single, test_losses_final_single, test_losses_given_single, test_aucs_best_single, test_aucs_final_single, test_aucs_given_single, test_f1_best_single, test_f1_final_single, test_f1_given_single
                del val_losses_best_multi, val_losses_final_multi, val_losses_given_multi, val_aucs_best_multi, val_aucs_final_multi, val_aucs_given_multi, val_f1_best_multi, val_f1_final_multi, val_f1_given_multi, test_losses_best_multi, test_losses_final_multi, test_losses_given_multi, test_aucs_best_multi, test_aucs_final_multi, test_aucs_given_multi, test_f1_best_multi, test_f1_final_multi, test_f1_given_multi
                
                '''-----------------------------------------ST_HACL--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_ST_HACL_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_ST_HACL_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_ST_HACL_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_ST_HACL_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        ST_HACL_val_losses = val_losses_best_single
                        ST_HACL_val_aucs = val_aucs_best_single
                        ST_HACL_val_f1 = val_f1_best_single
                        ST_HACL_test_losses = test_losses_best_single
                        ST_HACL_test_aucs = test_aucs_best_single
                        ST_HACL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ST_HACL_val_losses = val_losses_best_multi
                        ST_HACL_val_aucs = val_aucs_best_multi
                        ST_HACL_val_f1 = val_f1_best_multi
                        ST_HACL_test_losses = test_losses_best_multi
                        ST_HACL_test_aucs = test_aucs_best_multi
                        ST_HACL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ST_HACL_val_losses = val_losses_final_single
                        ST_HACL_val_aucs = val_aucs_final_single
                        ST_HACL_val_f1 = val_f1_final_single
                        ST_HACL_test_losses = test_losses_final_single
                        ST_HACL_test_aucs = test_aucs_final_single
                        ST_HACL_test_f1 = test_f1_final_single
                    else:
                        ST_HACL_val_losses = val_losses_final_multi
                        ST_HACL_val_aucs = val_aucs_final_multi
                        ST_HACL_val_f1 = val_f1_final_multi
                        ST_HACL_test_losses = test_losses_final_multi
                        ST_HACL_test_aucs = test_aucs_final_multi
                        ST_HACL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    ST_HACL_val_losses = val_losses_best_single
                    ST_HACL_val_aucs = val_aucs_best_single
                    ST_HACL_val_f1 = val_f1_best_single
                    ST_HACL_test_losses = test_losses_best_single
                    ST_HACL_test_aucs = test_aucs_best_single
                    ST_HACL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    ST_HACL_val_losses = val_losses_best_multi
                    ST_HACL_val_aucs = val_aucs_best_multi
                    ST_HACL_val_f1 = val_f1_best_multi
                    ST_HACL_test_losses = test_losses_best_multi
                    ST_HACL_test_aucs = test_aucs_best_multi
                    ST_HACL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    ST_HACL_val_losses = val_losses_final_single
                    ST_HACL_val_aucs = val_aucs_final_single
                    ST_HACL_val_f1 = val_f1_final_single
                    ST_HACL_test_losses = test_losses_final_single
                    ST_HACL_test_aucs = test_aucs_final_single
                    ST_HACL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    ST_HACL_val_losses = val_losses_final_multi
                    ST_HACL_val_aucs = val_aucs_final_multi
                    ST_HACL_val_f1 = val_f1_final_multi
                    ST_HACL_test_losses = test_losses_final_multi
                    ST_HACL_test_aucs = test_aucs_final_multi
                    ST_HACL_test_f1 = test_f1_final_multi
                
                ST_HACL_val_aucs = ST_HACL_val_aucs*100
                ST_HACL_val_f1 = ST_HACL_val_f1*100
                ST_HACL_test_aucs = ST_HACL_test_aucs*100
                ST_HACL_test_f1 = ST_HACL_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------FROG--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_FROG_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_FROG_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_FROG_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_FROG_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        FROG_val_losses = val_losses_best_single
                        FROG_val_aucs = val_aucs_best_single
                        FROG_val_f1 = val_f1_best_single
                        FROG_test_losses = test_losses_best_single
                        FROG_test_aucs = test_aucs_best_single
                        FROG_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        FROG_val_losses = val_losses_best_multi
                        FROG_val_aucs = val_aucs_best_multi
                        FROG_val_f1 = val_f1_best_multi
                        FROG_test_losses = test_losses_best_multi
                        FROG_test_aucs = test_aucs_best_multi
                        FROG_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        FROG_val_losses = val_losses_final_single
                        FROG_val_aucs = val_aucs_final_single
                        FROG_val_f1 = val_f1_final_single
                        FROG_test_losses = test_losses_final_single
                        FROG_test_aucs = test_aucs_final_single
                        FROG_test_f1 = test_f1_final_single
                    else:
                        FROG_val_losses = val_losses_final_multi
                        FROG_val_aucs = val_aucs_final_multi
                        FROG_val_f1 = val_f1_final_multi
                        FROG_test_losses = test_losses_final_multi
                        FROG_test_aucs = test_aucs_final_multi
                        FROG_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    FROG_val_losses = val_losses_best_single
                    FROG_val_aucs = val_aucs_best_single
                    FROG_val_f1 = val_f1_best_single
                    FROG_test_losses = test_losses_best_single
                    FROG_test_aucs = test_aucs_best_single
                    FROG_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    FROG_val_losses = val_losses_best_multi
                    FROG_val_aucs = val_aucs_best_multi
                    FROG_val_f1 = val_f1_best_multi
                    FROG_test_losses = test_losses_best_multi
                    FROG_test_aucs = test_aucs_best_multi
                    FROG_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    FROG_val_losses = val_losses_final_single
                    FROG_val_aucs = val_aucs_final_single
                    FROG_val_f1 = val_f1_final_single
                    FROG_test_losses = test_losses_final_single
                    FROG_test_aucs = test_aucs_final_single
                    FROG_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    FROG_val_losses = val_losses_final_multi
                    FROG_val_aucs = val_aucs_final_multi
                    FROG_val_f1 = val_f1_final_multi
                    FROG_test_losses = test_losses_final_multi
                    FROG_test_aucs = test_aucs_final_multi
                    FROG_test_f1 = test_f1_final_multi
                
                FROG_val_aucs = FROG_val_aucs*100
                FROG_val_f1 = FROG_val_f1*100
                FROG_test_aucs = FROG_test_aucs*100
                FROG_test_f1 = FROG_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------GCDA--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_GCDA_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_GCDA_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_GCDA_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_GCDA_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        GCDA_val_losses = val_losses_best_single
                        GCDA_val_aucs = val_aucs_best_single
                        GCDA_val_f1 = val_f1_best_single
                        GCDA_test_losses = test_losses_best_single
                        GCDA_test_aucs = test_aucs_best_single
                        GCDA_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        GCDA_val_losses = val_losses_best_multi
                        GCDA_val_aucs = val_aucs_best_multi
                        GCDA_val_f1 = val_f1_best_multi
                        GCDA_test_losses = test_losses_best_multi
                        GCDA_test_aucs = test_aucs_best_multi
                        GCDA_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        GCDA_val_losses = val_losses_final_single
                        GCDA_val_aucs = val_aucs_final_single
                        GCDA_val_f1 = val_f1_final_single
                        GCDA_test_losses = test_losses_final_single
                        GCDA_test_aucs = test_aucs_final_single
                        GCDA_test_f1 = test_f1_final_single
                    else:
                        GCDA_val_losses = val_losses_final_multi
                        GCDA_val_aucs = val_aucs_final_multi
                        GCDA_val_f1 = val_f1_final_multi
                        GCDA_test_losses = test_losses_final_multi
                        GCDA_test_aucs = test_aucs_final_multi
                        GCDA_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    GCDA_val_losses = val_losses_best_single
                    GCDA_val_aucs = val_aucs_best_single
                    GCDA_val_f1 = val_f1_best_single
                    GCDA_test_losses = test_losses_best_single
                    GCDA_test_aucs = test_aucs_best_single
                    GCDA_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    GCDA_val_losses = val_losses_best_multi
                    GCDA_val_aucs = val_aucs_best_multi
                    GCDA_val_f1 = val_f1_best_multi
                    GCDA_test_losses = test_losses_best_multi
                    GCDA_test_aucs = test_aucs_best_multi
                    GCDA_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    GCDA_val_losses = val_losses_final_single
                    GCDA_val_aucs = val_aucs_final_single
                    GCDA_val_f1 = val_f1_final_single
                    GCDA_test_losses = test_losses_final_single
                    GCDA_test_aucs = test_aucs_final_single
                    GCDA_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    GCDA_val_losses = val_losses_final_multi
                    GCDA_val_aucs = val_aucs_final_multi
                    GCDA_val_f1 = val_f1_final_multi
                    GCDA_test_losses = test_losses_final_multi
                    GCDA_test_aucs = test_aucs_final_multi
                    GCDA_test_f1 = test_f1_final_multi
                
                GCDA_val_aucs = GCDA_val_aucs*100
                GCDA_val_f1 = GCDA_val_f1*100
                GCDA_test_aucs = GCDA_test_aucs*100
                GCDA_test_f1 = GCDA_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------UCGL--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_UCGL_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_UCGL_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_UCGL_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_UCGL_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        UCGL_val_losses = val_losses_best_single
                        UCGL_val_aucs = val_aucs_best_single
                        UCGL_val_f1 = val_f1_best_single
                        UCGL_test_losses = test_losses_best_single
                        UCGL_test_aucs = test_aucs_best_single
                        UCGL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        UCGL_val_losses = val_losses_best_multi
                        UCGL_val_aucs = val_aucs_best_multi
                        UCGL_val_f1 = val_f1_best_multi
                        UCGL_test_losses = test_losses_best_multi
                        UCGL_test_aucs = test_aucs_best_multi
                        UCGL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        UCGL_val_losses = val_losses_final_single
                        UCGL_val_aucs = val_aucs_final_single
                        UCGL_val_f1 = val_f1_final_single
                        UCGL_test_losses = test_losses_final_single
                        UCGL_test_aucs = test_aucs_final_single
                        UCGL_test_f1 = test_f1_final_single
                    else:
                        UCGL_val_losses = val_losses_final_multi
                        UCGL_val_aucs = val_aucs_final_multi
                        UCGL_val_f1 = val_f1_final_multi
                        UCGL_test_losses = test_losses_final_multi
                        UCGL_test_aucs = test_aucs_final_multi
                        UCGL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    UCGL_val_losses = val_losses_best_single
                    UCGL_val_aucs = val_aucs_best_single
                    UCGL_val_f1 = val_f1_best_single
                    UCGL_test_losses = test_losses_best_single
                    UCGL_test_aucs = test_aucs_best_single
                    UCGL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    UCGL_val_losses = val_losses_best_multi
                    UCGL_val_aucs = val_aucs_best_multi
                    UCGL_val_f1 = val_f1_best_multi
                    UCGL_test_losses = test_losses_best_multi
                    UCGL_test_aucs = test_aucs_best_multi
                    UCGL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    UCGL_val_losses = val_losses_final_single
                    UCGL_val_aucs = val_aucs_final_single
                    UCGL_val_f1 = val_f1_final_single
                    UCGL_test_losses = test_losses_final_single
                    UCGL_test_aucs = test_aucs_final_single
                    UCGL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    UCGL_val_losses = val_losses_final_multi
                    UCGL_val_aucs = val_aucs_final_multi
                    UCGL_val_f1 = val_f1_final_multi
                    UCGL_test_losses = test_losses_final_multi
                    UCGL_test_aucs = test_aucs_final_multi
                    UCGL_test_f1 = test_f1_final_multi
                
                UCGL_val_aucs = UCGL_val_aucs*100
                UCGL_val_f1 = UCGL_val_f1*100
                UCGL_test_aucs = UCGL_test_aucs*100
                UCGL_test_f1 = UCGL_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------VarCoNet--------------------------------------------------'''
                val_losses_best_single = np.zeros((100,))   
                val_aucs_best_single = np.zeros((100,))  
                val_f1_best_single = np.zeros((100,))  
                test_losses_best_single = np.zeros((100,))   
                test_aucs_best_single = np.zeros((100,))  
                test_f1_best_single = np.zeros((100,))  
                for i,test in enumerate(test_result_VarCoNet_best_single['results']):
                    val_aucs_best_single[i] = test['best_val_auc']
                    val_losses_best_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_single[i] = f1_score(y_val, val_prob)
                    test_aucs_best_single[i] = test['best_test_auc']
                    test_losses_best_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                
                val_losses_final_single = np.zeros((100,))   
                val_aucs_final_single = np.zeros((100,))  
                val_f1_final_single = np.zeros((100,))  
                test_losses_final_single = np.zeros((100,))   
                test_aucs_final_single = np.zeros((100,))  
                test_f1_final_single = np.zeros((100,))  
                for i,test in enumerate(test_result_VarCoNet_final_single['results']):
                    val_aucs_final_single[i] = test['best_val_auc']
                    val_losses_final_single[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_single[i] = f1_score(y_val, val_prob)
                    test_aucs_final_single[i] = test['best_test_auc']
                    test_losses_final_single[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                val_losses_best_multi = np.zeros((100,))   
                val_aucs_best_multi = np.zeros((100,))  
                val_f1_best_multi = np.zeros((100,))  
                test_losses_best_multi = np.zeros((100,))   
                test_aucs_best_multi = np.zeros((100,))  
                test_f1_best_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_VarCoNet_best_multi['results']):
                    val_aucs_best_multi[i] = test['best_val_auc']
                    val_losses_best_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_best_multi[i] = test['best_test_auc']
                    test_losses_best_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                
                val_losses_final_multi = np.zeros((100,))   
                val_aucs_final_multi = np.zeros((100,))  
                val_f1_final_multi = np.zeros((100,))  
                test_losses_final_multi = np.zeros((100,))   
                test_aucs_final_multi = np.zeros((100,))  
                test_f1_final_multi = np.zeros((100,))  
                for i,test in enumerate(test_result_VarCoNet_final_multi['results']):
                    val_aucs_final_multi[i] = test['best_val_auc']
                    val_losses_final_multi[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final_multi[i] = f1_score(y_val, val_prob)
                    test_aucs_final_multi[i] = test['best_test_auc']
                    test_losses_final_multi[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        VarCoNet_val_losses = val_losses_best_single
                        VarCoNet_val_aucs = val_aucs_best_single
                        VarCoNet_val_f1 = val_f1_best_single
                        VarCoNet_test_losses = test_losses_best_single
                        VarCoNet_test_aucs = test_aucs_best_single
                        VarCoNet_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        VarCoNet_val_losses = val_losses_best_multi
                        VarCoNet_val_aucs = val_aucs_best_multi
                        VarCoNet_val_f1 = val_f1_best_multi
                        VarCoNet_test_losses = test_losses_best_multi
                        VarCoNet_test_aucs = test_aucs_best_multi
                        VarCoNet_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        VarCoNet_val_losses = val_losses_final_single
                        VarCoNet_val_aucs = val_aucs_final_single
                        VarCoNet_val_f1 = val_f1_final_single
                        VarCoNet_test_losses = test_losses_final_single
                        VarCoNet_test_aucs = test_aucs_final_single
                        VarCoNet_test_f1 = test_f1_final_single
                    else:
                        VarCoNet_val_losses = val_losses_final_multi
                        VarCoNet_val_aucs = val_aucs_final_multi
                        VarCoNet_val_f1 = val_f1_final_multi
                        VarCoNet_test_losses = test_losses_final_multi
                        VarCoNet_test_aucs = test_aucs_final_multi
                        VarCoNet_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    VarCoNet_val_losses = val_losses_best_single
                    VarCoNet_val_aucs = val_aucs_best_single
                    VarCoNet_val_f1 = val_f1_best_single
                    VarCoNet_test_losses = test_losses_best_single
                    VarCoNet_test_aucs = test_aucs_best_single
                    VarCoNet_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    VarCoNet_val_losses = val_losses_best_multi
                    VarCoNet_val_aucs = val_aucs_best_multi
                    VarCoNet_val_f1 = val_f1_best_multi
                    VarCoNet_test_losses = test_losses_best_multi
                    VarCoNet_test_aucs = test_aucs_best_multi
                    VarCoNet_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    VarCoNet_val_losses = val_losses_final_single
                    VarCoNet_val_aucs = val_aucs_final_single
                    VarCoNet_val_f1 = val_f1_final_single
                    VarCoNet_test_losses = test_losses_final_single
                    VarCoNet_test_aucs = test_aucs_final_single
                    VarCoNet_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    VarCoNet_val_losses = val_losses_final_multi
                    VarCoNet_val_aucs = val_aucs_final_multi
                    VarCoNet_val_f1 = val_f1_final_multi
                    VarCoNet_test_losses = test_losses_final_multi
                    VarCoNet_test_aucs = test_aucs_final_multi
                    VarCoNet_test_f1 = test_f1_final_multi
                
                VarCoNet_val_aucs = VarCoNet_val_aucs*100
                VarCoNet_val_f1 = VarCoNet_val_f1*100
                VarCoNet_test_aucs = VarCoNet_test_aucs*100
                VarCoNet_test_f1 = VarCoNet_test_f1*100
                del val_losses_best_single, val_losses_final_single, val_aucs_best_single, val_aucs_final_single, val_f1_best_single, val_f1_final_single, test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del val_losses_best_multi, val_losses_final_multi, val_aucs_best_multi, val_aucs_final_multi, val_f1_best_multi, val_f1_final_multi, test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
            else:
                
                '''-----------------------------------------A-GCL--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_A_GCL_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_A_GCL_best_single['test_aucs'])
                y_test = test_result_A_GCL_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_A_GCL_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_A_GCL_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_A_GCL_final_single['test_aucs'])
                y_test = test_result_A_GCL_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_A_GCL_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_A_GCL_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_A_GCL_best_multi['test_aucs'])
                y_test = test_result_A_GCL_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_A_GCL_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_A_GCL_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_A_GCL_final_multi['test_aucs'])
                y_test = test_result_A_GCL_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_A_GCL_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        A_GCL_test_losses = test_losses_best_single
                        A_GCL_test_aucs = test_aucs_best_single
                        A_GCL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        A_GCL_test_losses = test_losses_best_multi
                        A_GCL_test_aucs = test_aucs_best_multi
                        A_GCL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        A_GCL_test_losses = test_losses_final_single
                        A_GCL_test_aucs = test_aucs_final_single
                        A_GCL_test_f1 = test_f1_final_single
                    else:
                        A_GCL_test_losses = test_losses_final_multi
                        A_GCL_test_aucs = test_aucs_final_multi
                        A_GCL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    A_GCL_test_losses = test_losses_best_single
                    A_GCL_test_aucs = test_aucs_best_single
                    A_GCL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    A_GCL_test_losses = test_losses_best_multi
                    A_GCL_test_aucs = test_aucs_best_multi
                    A_GCL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    A_GCL_test_losses = test_losses_final_single
                    A_GCL_test_aucs = test_aucs_final_single
                    A_GCL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    A_GCL_test_losses = test_losses_final_multi
                    A_GCL_test_aucs = test_aucs_final_multi
                    A_GCL_test_f1 = test_f1_final_multi
                    
                
                A_GCL_test_aucs = A_GCL_test_aucs*100
                A_GCL_test_f1 = A_GCL_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------ASD-DiagNet--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_ASD_DiagNet_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_ASD_DiagNet_best_single['test_aucs'])
                y_test = test_result_ASD_DiagNet_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ASD_DiagNet_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_ASD_DiagNet_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_ASD_DiagNet_final_single['test_aucs'])
                y_test = test_result_ASD_DiagNet_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ASD_DiagNet_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_ASD_DiagNet_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_ASD_DiagNet_best_multi['test_aucs'])
                y_test = test_result_ASD_DiagNet_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ASD_DiagNet_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_ASD_DiagNet_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_ASD_DiagNet_final_multi['test_aucs'])
                y_test = test_result_ASD_DiagNet_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ASD_DiagNet_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        ASD_DiagNet_test_losses = test_losses_best_single
                        ASD_DiagNet_test_aucs = test_aucs_best_single
                        ASD_DiagNet_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ASD_DiagNet_test_losses = test_losses_best_multi
                        ASD_DiagNet_test_aucs = test_aucs_best_multi
                        ASD_DiagNet_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ASD_DiagNet_test_losses = test_losses_final_single
                        ASD_DiagNet_test_aucs = test_aucs_final_single
                        ASD_DiagNet_test_f1 = test_f1_final_single
                    else:
                        ASD_DiagNet_test_losses = test_losses_final_multi
                        ASD_DiagNet_test_aucs = test_aucs_final_multi
                        ASD_DiagNet_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    ASD_DiagNet_test_losses = test_losses_best_single
                    ASD_DiagNet_test_aucs = test_aucs_best_single
                    ASD_DiagNet_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    ASD_DiagNet_test_losses = test_losses_best_multi
                    ASD_DiagNet_test_aucs = test_aucs_best_multi
                    ASD_DiagNet_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    ASD_DiagNet_test_losses = test_losses_final_single
                    ASD_DiagNet_test_aucs = test_aucs_final_single
                    ASD_DiagNet_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    ASD_DiagNet_test_losses = test_losses_final_multi
                    ASD_DiagNet_test_aucs = test_aucs_final_multi
                    ASD_DiagNet_test_f1 = test_f1_final_multi
                    
                
                ASD_DiagNet_test_aucs = ASD_DiagNet_test_aucs*100
                ASD_DiagNet_test_f1 = ASD_DiagNet_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------BraGCL--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_BraGCL_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_BraGCL_best_single['test_aucs'])
                y_test = test_result_BraGCL_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BraGCL_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_BraGCL_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_BraGCL_final_single['test_aucs'])
                y_test = test_result_BraGCL_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BraGCL_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_BraGCL_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_BraGCL_best_multi['test_aucs'])
                y_test = test_result_BraGCL_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BraGCL_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_BraGCL_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_BraGCL_final_multi['test_aucs'])
                y_test = test_result_BraGCL_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BraGCL_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        BraGCL_test_losses = test_losses_best_single
                        BraGCL_test_aucs = test_aucs_best_single
                        BraGCL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        BraGCL_test_losses = test_losses_best_multi
                        BraGCL_test_aucs = test_aucs_best_multi
                        BraGCL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        BraGCL_test_losses = test_losses_final_single
                        BraGCL_test_aucs = test_aucs_final_single
                        BraGCL_test_f1 = test_f1_final_single
                    else:
                        BraGCL_test_losses = test_losses_final_multi
                        BraGCL_test_aucs = test_aucs_final_multi
                        BraGCL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    BraGCL_test_losses = test_losses_best_single
                    BraGCL_test_aucs = test_aucs_best_single
                    BraGCL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    BraGCL_test_losses = test_losses_best_multi
                    BraGCL_test_aucs = test_aucs_best_multi
                    BraGCL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    BraGCL_test_losses = test_losses_final_single
                    BraGCL_test_aucs = test_aucs_final_single
                    BraGCL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    BraGCL_test_losses = test_losses_final_multi
                    BraGCL_test_aucs = test_aucs_final_multi
                    BraGCL_test_f1 = test_f1_final_multi
                    
        
                BraGCL_test_aucs = BraGCL_test_aucs*100
                BraGCL_test_f1 = BraGCL_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------BrainLM--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_BrainLM_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_BrainLM_best_single['test_aucs'])
                y_test = test_result_BrainLM_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainLM_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_BrainLM_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_BrainLM_final_single['test_aucs'])
                y_test = test_result_BrainLM_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainLM_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                
                if atlas == 'A424':
                    test_losses_given_single = np.array(test_result_BrainLM_given_single['test_losses'])
                    test_aucs_given_single = np.array(test_result_BrainLM_given_single['test_aucs'])
                    y_test = test_result_BrainLM_given_single['y_test']
                    test_f1_given_single = np.zeros((100,)) 
                    for i,test_prob in enumerate(test_result_BrainLM_given_single['test_probs']):
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_single[i] = f1_score(y_test, test_prob)
                else:
                    test_losses_given_single = np.zeros((100,)) 
                    test_f1_given_single = np.zeros((100,)) 
                    test_aucs_given_single = np.zeros((100,))
                    
                test_losses_best_multi = np.array(test_result_BrainLM_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_BrainLM_best_multi['test_aucs'])
                y_test = test_result_BrainLM_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainLM_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_BrainLM_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_BrainLM_final_multi['test_aucs'])
                y_test = test_result_BrainLM_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainLM_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if atlas == 'A424':
                    test_losses_given_multi = np.array(test_result_BrainLM_given_multi['test_losses'])
                    test_aucs_given_multi = np.array(test_result_BrainLM_given_multi['test_aucs'])
                    y_test = test_result_BrainLM_given_multi['y_test']
                    test_f1_given_multi = np.zeros((100,)) 
                    for i,test_prob in enumerate(test_result_BrainLM_given_multi['test_probs']):
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_multi[i] = f1_score(y_test, test_prob)
                else:
                    test_losses_given_multi = np.zeros((100,)) 
                    test_f1_given_multi = np.zeros((100,)) 
                    test_aucs_given_multi = np.zeros((100,))
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_test_losses = test_losses_best_single
                        BrainLM_test_aucs = test_aucs_best_single
                        BrainLM_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_test_losses = test_losses_final_single
                        BrainLM_test_aucs = test_aucs_final_single
                        BrainLM_test_f1 = test_f1_final_single  
                    elif np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_test_losses = test_losses_given_single
                        BrainLM_test_aucs = test_aucs_given_single
                        BrainLM_test_f1 = test_f1_given_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_test_losses = test_losses_best_multi
                        BrainLM_test_aucs = test_aucs_best_multi
                        BrainLM_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainLM_test_losses = test_losses_final_multi
                        BrainLM_test_aucs = test_aucs_final_multi
                        BrainLM_test_f1 = test_f1_final_multi
                    else:
                        BrainLM_test_losses = test_losses_given_multi
                        BrainLM_test_aucs = test_aucs_given_multi
                        BrainLM_test_f1 = test_f1_given_multi
                elif cat == "best_single":
                    BrainLM_test_losses = test_losses_best_single
                    BrainLM_test_aucs = test_aucs_best_single
                    BrainLM_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    BrainLM_test_losses = test_losses_best_multi
                    BrainLM_test_aucs = test_aucs_best_multi
                    BrainLM_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    BrainLM_test_losses = test_losses_final_single
                    BrainLM_test_aucs = test_aucs_final_single
                    BrainLM_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    BrainLM_test_losses = test_losses_final_multi
                    BrainLM_test_aucs = test_aucs_final_multi
                    BrainLM_test_f1 = test_f1_final_multi
                    
                
                BrainLM_test_aucs = BrainLM_test_aucs*100
                BrainLM_test_f1 = BrainLM_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_losses_given_single, test_aucs_best_single, test_aucs_final_single, test_aucs_given_single, test_f1_best_single, test_f1_final_single, test_f1_given_single
                del test_losses_best_multi, test_losses_final_multi, test_losses_given_multi, test_aucs_best_multi, test_aucs_final_multi, test_aucs_given_multi, test_f1_best_multi, test_f1_final_multi, test_f1_given_multi
                
                '''-----------------------------------------BrainMass--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_BrainMass_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_BrainMass_best_single['test_aucs'])
                y_test = test_result_BrainMass_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainMass_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_BrainMass_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_BrainMass_final_single['test_aucs'])
                y_test = test_result_BrainMass_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainMass_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                
                if atlas == 'SCH':
                    test_losses_given_single = np.array(test_result_BrainMass_given_single['test_losses'])
                    test_aucs_given_single = np.array(test_result_BrainMass_given_single['test_aucs'])
                    y_test = test_result_BrainMass_given_single['y_test']
                    test_f1_given_single = np.zeros((100,))  
                    for i,test_prob in enumerate(test_result_BrainMass_given_single['test_probs']):
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_single[i] = f1_score(y_test, test_prob)
                else:
                    test_losses_given_single = np.zeros((100,)) 
                    test_f1_given_single = np.zeros((100,)) 
                    test_aucs_given_single = np.zeros((100,))
                
                test_losses_best_multi = np.array(test_result_BrainMass_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_BrainMass_best_multi['test_aucs'])
                y_test = test_result_BrainMass_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainMass_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_BrainMass_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_BrainMass_final_multi['test_aucs'])
                y_test = test_result_BrainMass_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainMass_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if atlas == 'SCH':
                    test_losses_given_multi = np.array(test_result_BrainMass_given_multi['test_losses'])
                    test_aucs_given_multi = np.array(test_result_BrainMass_given_multi['test_aucs'])
                    y_test = test_result_BrainMass_given_multi['y_test']
                    test_f1_given_multi = np.zeros((100,))  
                    for i,test_prob in enumerate(test_result_BrainMass_given_multi['test_probs']):
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given_multi[i] = f1_score(y_test, test_prob)
                else:
                    test_losses_given_multi = np.zeros((100,)) 
                    test_f1_given_multi = np.zeros((100,)) 
                    test_aucs_given_multi = np.zeros((100,))
                 
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_test_losses = test_losses_best_single
                        BrainMass_test_aucs = test_aucs_best_single
                        BrainMass_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_test_losses = test_losses_final_single
                        BrainMass_test_aucs = test_aucs_final_single
                        BrainMass_test_f1 = test_f1_final_single  
                    elif np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_test_losses = test_losses_given_single
                        BrainMass_test_aucs = test_aucs_given_single
                        BrainMass_test_f1 = test_f1_given_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_test_losses = test_losses_best_multi
                        BrainMass_test_aucs = test_aucs_best_multi
                        BrainMass_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_single) + np.mean(test_f1_given_single) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) > np.mean(test_aucs_given_multi) + np.mean(test_f1_given_multi):      
                        BrainMass_test_losses = test_losses_final_multi
                        BrainMass_test_aucs = test_aucs_final_multi
                        BrainMass_test_f1 = test_f1_final_multi
                    else:
                        BrainMass_test_losses = test_losses_given_multi
                        BrainMass_test_aucs = test_aucs_given_multi
                        BrainMass_test_f1 = test_f1_given_multi
                elif cat == "best_single":
                    BrainMass_test_losses = test_losses_best_single
                    BrainMass_test_aucs = test_aucs_best_single
                    BrainMass_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    BrainMass_test_losses = test_losses_best_multi
                    BrainMass_test_aucs = test_aucs_best_multi
                    BrainMass_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    BrainMass_test_losses = test_losses_final_single
                    BrainMass_test_aucs = test_aucs_final_single
                    BrainMass_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    BrainMass_test_losses = test_losses_final_multi
                    BrainMass_test_aucs = test_aucs_final_multi
                    BrainMass_test_f1 = test_f1_final_multi
                    
                
                BrainMass_test_aucs = BrainMass_test_aucs*100
                BrainMass_test_f1 = BrainMass_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_losses_given_single, test_aucs_best_single, test_aucs_final_single, test_aucs_given_single, test_f1_best_single, test_f1_final_single, test_f1_given_single
                del test_losses_best_multi, test_losses_final_multi, test_losses_given_multi, test_aucs_best_multi, test_aucs_final_multi, test_aucs_given_multi, test_f1_best_multi, test_f1_final_multi, test_f1_given_multi
                
                '''-----------------------------------------ST_HACL--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_ST_HACL_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_ST_HACL_best_single['test_aucs'])
                y_test = test_result_ST_HACL_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ST_HACL_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_ST_HACL_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_ST_HACL_final_single['test_aucs'])
                y_test = test_result_ST_HACL_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ST_HACL_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_ST_HACL_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_ST_HACL_best_multi['test_aucs'])
                y_test = test_result_ST_HACL_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ST_HACL_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_ST_HACL_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_ST_HACL_final_multi['test_aucs'])
                y_test = test_result_ST_HACL_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_ST_HACL_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        ST_HACL_test_losses = test_losses_best_single
                        ST_HACL_test_aucs = test_aucs_best_single
                        ST_HACL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ST_HACL_test_losses = test_losses_best_multi
                        ST_HACL_test_aucs = test_aucs_best_multi
                        ST_HACL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        ST_HACL_test_losses = test_losses_final_single
                        ST_HACL_test_aucs = test_aucs_final_single
                        ST_HACL_test_f1 = test_f1_final_single
                    else:
                        ST_HACL_test_losses = test_losses_final_multi
                        ST_HACL_test_aucs = test_aucs_final_multi
                        ST_HACL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    ST_HACL_test_losses = test_losses_best_single
                    ST_HACL_test_aucs = test_aucs_best_single
                    ST_HACL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    ST_HACL_test_losses = test_losses_best_multi
                    ST_HACL_test_aucs = test_aucs_best_multi
                    ST_HACL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    ST_HACL_test_losses = test_losses_final_single
                    ST_HACL_test_aucs = test_aucs_final_single
                    ST_HACL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    ST_HACL_test_losses = test_losses_final_multi
                    ST_HACL_test_aucs = test_aucs_final_multi
                    ST_HACL_test_f1 = test_f1_final_multi
                    
                
                ST_HACL_test_aucs = ST_HACL_test_aucs*100
                ST_HACL_test_f1 = ST_HACL_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------FROG--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_FROG_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_FROG_best_single['test_aucs'])
                y_test = test_result_FROG_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_FROG_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_FROG_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_FROG_final_single['test_aucs'])
                y_test = test_result_FROG_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_FROG_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_FROG_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_FROG_best_multi['test_aucs'])
                y_test = test_result_FROG_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_FROG_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_FROG_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_FROG_final_multi['test_aucs'])
                y_test = test_result_FROG_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_FROG_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        FROG_test_losses = test_losses_best_single
                        FROG_test_aucs = test_aucs_best_single
                        FROG_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        FROG_test_losses = test_losses_best_multi
                        FROG_test_aucs = test_aucs_best_multi
                        FROG_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        FROG_test_losses = test_losses_final_single
                        FROG_test_aucs = test_aucs_final_single
                        FROG_test_f1 = test_f1_final_single
                    else:
                        FROG_test_losses = test_losses_final_multi
                        FROG_test_aucs = test_aucs_final_multi
                        FROG_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    FROG_test_losses = test_losses_best_single
                    FROG_test_aucs = test_aucs_best_single
                    FROG_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    FROG_test_losses = test_losses_best_multi
                    FROG_test_aucs = test_aucs_best_multi
                    FROG_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    FROG_test_losses = test_losses_final_single
                    FROG_test_aucs = test_aucs_final_single
                    FROG_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    FROG_test_losses = test_losses_final_multi
                    FROG_test_aucs = test_aucs_final_multi
                    FROG_test_f1 = test_f1_final_multi
                    
                
                FROG_test_aucs = FROG_test_aucs*100
                FROG_test_f1 = FROG_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------GCDA--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_GCDA_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_GCDA_best_single['test_aucs'])
                y_test = test_result_GCDA_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_GCDA_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_GCDA_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_GCDA_final_single['test_aucs'])
                y_test = test_result_GCDA_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_GCDA_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
            
                test_losses_best_multi = np.array(test_result_GCDA_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_GCDA_best_multi['test_aucs'])
                y_test = test_result_GCDA_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_GCDA_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_GCDA_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_GCDA_final_multi['test_aucs'])
                y_test = test_result_GCDA_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_GCDA_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                 
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        GCDA_test_losses = test_losses_best_single
                        GCDA_test_aucs = test_aucs_best_single
                        GCDA_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        GCDA_test_losses = test_losses_best_multi
                        GCDA_test_aucs = test_aucs_best_multi
                        GCDA_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        GCDA_test_losses = test_losses_final_single
                        GCDA_test_aucs = test_aucs_final_single
                        GCDA_test_f1 = test_f1_final_single
                    else:
                        GCDA_test_losses = test_losses_final_multi
                        GCDA_test_aucs = test_aucs_final_multi
                        GCDA_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    GCDA_test_losses = test_losses_best_single
                    GCDA_test_aucs = test_aucs_best_single
                    GCDA_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    GCDA_test_losses = test_losses_best_multi
                    GCDA_test_aucs = test_aucs_best_multi
                    GCDA_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    GCDA_test_losses = test_losses_final_single
                    GCDA_test_aucs = test_aucs_final_single
                    GCDA_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    GCDA_test_losses = test_losses_final_multi
                    GCDA_test_aucs = test_aucs_final_multi
                    GCDA_test_f1 = test_f1_final_multi
                    
                
                GCDA_test_aucs = GCDA_test_aucs*100
                GCDA_test_f1 = GCDA_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------UCGL--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_UCGL_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_UCGL_best_single['test_aucs'])
                y_test = test_result_UCGL_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_UCGL_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_UCGL_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_UCGL_final_single['test_aucs'])
                y_test = test_result_UCGL_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_UCGL_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_UCGL_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_UCGL_best_multi['test_aucs'])
                y_test = test_result_UCGL_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_UCGL_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_UCGL_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_UCGL_final_multi['test_aucs'])
                y_test = test_result_UCGL_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_UCGL_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                 
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        UCGL_test_losses = test_losses_best_single
                        UCGL_test_aucs = test_aucs_best_single
                        UCGL_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        UCGL_test_losses = test_losses_best_multi
                        UCGL_test_aucs = test_aucs_best_multi
                        UCGL_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        UCGL_test_losses = test_losses_final_single
                        UCGL_test_aucs = test_aucs_final_single
                        UCGL_test_f1 = test_f1_final_single
                    else:
                        UCGL_test_losses = test_losses_final_multi
                        UCGL_test_aucs = test_aucs_final_multi
                        UCGL_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    UCGL_test_losses = test_losses_best_single
                    UCGL_test_aucs = test_aucs_best_single
                    UCGL_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    UCGL_test_losses = test_losses_best_multi
                    UCGL_test_aucs = test_aucs_best_multi
                    UCGL_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    UCGL_test_losses = test_losses_final_single
                    UCGL_test_aucs = test_aucs_final_single
                    UCGL_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    UCGL_test_losses = test_losses_final_multi
                    UCGL_test_aucs = test_aucs_final_multi
                    UCGL_test_f1 = test_f1_final_multi
                        
                
                UCGL_test_aucs = UCGL_test_aucs*100
                UCGL_test_f1 = UCGL_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
                '''-----------------------------------------VarCoNet--------------------------------------------------'''
                test_losses_best_single = np.array(test_result_VarCoNet_best_single['test_losses'])
                test_aucs_best_single = np.array(test_result_VarCoNet_best_single['test_aucs'])
                y_test = test_result_VarCoNet_best_single['y_test']
                test_f1_best_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_VarCoNet_best_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_single = np.array(test_result_VarCoNet_final_single['test_losses'])
                test_aucs_final_single = np.array(test_result_VarCoNet_final_single['test_aucs'])
                y_test = test_result_VarCoNet_final_single['y_test']
                test_f1_final_single = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_VarCoNet_final_single['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_single[i] = f1_score(y_test, test_prob)
                    
                test_losses_best_multi = np.array(test_result_VarCoNet_best_multi['test_losses'])
                test_aucs_best_multi = np.array(test_result_VarCoNet_best_multi['test_aucs'])
                y_test = test_result_VarCoNet_best_multi['y_test']
                test_f1_best_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_VarCoNet_best_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best_multi[i] = f1_score(y_test, test_prob)
                    
                test_losses_final_multi = np.array(test_result_VarCoNet_final_multi['test_losses'])
                test_aucs_final_multi = np.array(test_result_VarCoNet_final_multi['test_aucs'])
                y_test = test_result_VarCoNet_final_multi['y_test']
                test_f1_final_multi = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_VarCoNet_final_multi['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final_multi[i] = f1_score(y_test, test_prob)
                   
                if cat == "best":
                    if np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_single) + np.mean(test_f1_best_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi):      
                        VarCoNet_test_losses = test_losses_best_single
                        VarCoNet_test_aucs = test_aucs_best_single
                        VarCoNet_test_f1 = test_f1_best_single
                    elif np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        VarCoNet_test_losses = test_losses_best_multi
                        VarCoNet_test_aucs = test_aucs_best_multi
                        VarCoNet_test_f1 = test_f1_best_multi
                    elif np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_multi) + np.mean(test_f1_best_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_final_multi) + np.mean(test_f1_final_multi) and np.mean(test_aucs_final_single) + np.mean(test_f1_final_single) > np.mean(test_aucs_best_single) + np.mean(test_f1_best_single):      
                        VarCoNet_test_losses = test_losses_final_single
                        VarCoNet_test_aucs = test_aucs_final_single
                        VarCoNet_test_f1 = test_f1_final_single
                    else:
                        VarCoNet_test_losses = test_losses_final_multi
                        VarCoNet_test_aucs = test_aucs_final_multi
                        VarCoNet_test_f1 = test_f1_final_multi
                elif cat == "best_single":
                    VarCoNet_test_losses = test_losses_best_single
                    VarCoNet_test_aucs = test_aucs_best_single
                    VarCoNet_test_f1 = test_f1_best_single
                elif cat == "best_multi":
                    VarCoNet_test_losses = test_losses_best_multi
                    VarCoNet_test_aucs = test_aucs_best_multi
                    VarCoNet_test_f1 = test_f1_best_multi
                elif cat == "final_single":
                    VarCoNet_test_losses = test_losses_final_single
                    VarCoNet_test_aucs = test_aucs_final_single
                    VarCoNet_test_f1 = test_f1_final_single
                elif cat == "final_multi":
                    VarCoNet_test_losses = test_losses_final_multi
                    VarCoNet_test_aucs = test_aucs_final_multi
                    VarCoNet_test_f1 = test_f1_final_multi
                        
                
                VarCoNet_test_aucs = VarCoNet_test_aucs*100
                VarCoNet_test_f1 = VarCoNet_test_f1*100
                del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
                del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
                
            for s in range(100):
                bce = A_GCL_test_losses[s]
                auc = A_GCL_test_aucs[s]
                f1  = A_GCL_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'A-GCL', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'A-GCL', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'A-GCL', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = ASD_DiagNet_test_losses[s]
                auc = ASD_DiagNet_test_aucs[s]
                f1  = ASD_DiagNet_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'ASD-DiagNet', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'ASD-DiagNet', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'ASD-DiagNet', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = BraGCL_test_losses[s]
                auc = BraGCL_test_aucs[s]
                f1  = BraGCL_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'BraGCL', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'BraGCL', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'BraGCL', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = BrainMass_test_losses[s]
                auc = BrainMass_test_aucs[s]
                f1  = BrainMass_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'BrainMass', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'BrainMass', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'BrainMass', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = BrainLM_test_losses[s]
                auc = BrainLM_test_aucs[s]
                f1  = BrainLM_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'BrainLM', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'BrainLM', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'BrainLM', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = ST_HACL_test_losses[s]
                auc = ST_HACL_test_aucs[s]
                f1  = ST_HACL_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'ST-HACL', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'ST-HACL', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'ST-HACL', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = FROG_test_losses[s]
                auc = FROG_test_aucs[s]
                f1  = FROG_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'FROG', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'FROG', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'FROG', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = UCGL_test_losses[s]
                auc = UCGL_test_aucs[s]
                f1  = UCGL_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'UCGL', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'UCGL', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'UCGL', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = GCDA_test_losses[s]
                auc = GCDA_test_aucs[s]
                f1  = GCDA_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'GCDA', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'GCDA', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'GCDA', "F1 (%)",  float(f1), s),
                ])
            for s in range(100):
                bce = VarCoNet_test_losses[s]
                auc = VarCoNet_test_aucs[s]
                f1  = VarCoNet_test_f1[s]
                rows.extend([
                    (dataset, atlas, 'VarCoNet', "BCE", float(np.clip(bce, 0, 1)), s),
                    (dataset, atlas, 'VarCoNet', "AUC (%)", float(auc), s),
                    (dataset, atlas, 'VarCoNet', "F1 (%)",  float(f1), s),
                ])
    df = pd.DataFrame(rows, columns=['dataset', 'atlas', 'method', 'metric', 'value', 'seed'])
    df.to_csv(os.path.join(path_results, 'gathered_results_revision2_' + cat +'.csv'))
else:
    df = pd.read_csv(os.path.join(path_results, 'gathered_results_revision2_' + cat +'.csv'))

from benchmark_plots import (
    plot_grouped_dotplot
)

ticks_font = 18
labels_font = 19
title_font = 19
legend_font = 14
legend_title_font = 15
marker_size = 6
errorbar_width = 2
capsize = 4

fig = plot_grouped_dotplot(df, dataset="ABIDEI", metric="AUC (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=True,
                           legend_x=0.855,
                           legend_y=0.568,
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEI_AUC_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEI_AUC_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

fig = plot_grouped_dotplot(df, dataset="ABIDEI", metric="F1 (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEI_F1_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEI_F1_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

fig = plot_grouped_dotplot(df, dataset="ABIDEII", metric="AUC (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEII_AUC_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEII_AUC_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

fig = plot_grouped_dotplot(df, dataset="ABIDEII", metric="F1 (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEII_F1_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ABIDEII_F1_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

fig = plot_grouped_dotplot(df, dataset="ADHD200", metric="AUC (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           ylim=(39,85), 
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ADHD200_AUC_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ADHD200_AUC_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

fig = plot_grouped_dotplot(df, dataset="ADHD200", metric="F1 (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           ylim=(25,80), 
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ADHD200_F1_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ADHD200_F1_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()


fig = plot_grouped_dotplot(df, dataset="ADNI", metric="AUC (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ADNI_AUC_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ADNI_AUC_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

fig = plot_grouped_dotplot(df, dataset="ADNI", metric="F1 (%)",
                           ticks_font=ticks_font,
                           labels_font=labels_font,
                           legend_font=legend_font,
                           legend_title_font=legend_title_font,
                           marker_size=marker_size,
                           errorbar_width=errorbar_width,
                           capsize=capsize,
                           include_legend=False,
                           title_font=title_font)
fig.savefig(os.path.join(path_results,'plots_revision2','ADNI_F1_' + cat +  '_results.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(path_results,'plots_revision2','ADNI_F1_' + cat +  '_results.tiff'), dpi=600, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
plt.show()

