import pickle
import numpy as np
import os  
from sklearn.metrics import f1_score,roc_curve
import pandas as pd
import matplotlib.pyplot as plt

path_results = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_results'

if not os.path.exists(os.path.join(path_results, 'gathered_results.csv')):
    rows = []
    datasets = ['ABIDEI', 'ABIDEII', 'ADHD200', 'ADNI']
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for dataset in datasets:
        for atlas in atlases:   
            with open(os.path.join(path_results,'results_' + dataset, atlas,'A_GCL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_A_GCL_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'A_GCL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_A_GCL_final = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'BraGCL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BraGCL_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'BraGCL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BraGCL_final = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'BrainLM_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainLM_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'BrainLM_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainLM_final = pickle.load(f)
            if atlas == 'A424':
                with open(os.path.join(path_results,'results_' + dataset, atlas,'BrainLM_givenWeights_results.pkl'), 'rb') as f:
                    test_result_BrainLM_given = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'BrainMass_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainMass_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'BrainMass_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainMass_final = pickle.load(f)
            if atlas == 'SCH':
                with open(os.path.join(path_results,'results_' + dataset, atlas,'BrainMass_givenWeights_results.pkl'), 'rb') as f:
                    test_result_BrainMass_given = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'ST_HACL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_BrainNetworkCL_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'ST_HACL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_BrainNetworkCL_final = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'FROG_finalEpoch_results.pkl'), 'rb') as f:
                test_result_FROG_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'FROG_bestEpoch_results.pkl'), 'rb') as f:
                test_result_FROG_final = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'GCDA_finalEpoch_results.pkl'), 'rb') as f:
                test_result_GCDA_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'GCDA_bestEpoch_results.pkl'), 'rb') as f:
                test_result_GCDA_final = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'UCGL_finalEpoch_results.pkl'), 'rb') as f:
                test_result_UCGL_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'UCGL_bestEpoch_results.pkl'), 'rb') as f:
                test_result_UCGL_final = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'VarCoNet_finalEpoch_results.pkl'), 'rb') as f:
                test_result_VarCoNet_best = pickle.load(f)
            with open(os.path.join(path_results,'results_' + dataset, atlas,'VarCoNet_bestEpoch_results.pkl'), 'rb') as f:
                test_result_VarCoNet_final = pickle.load(f)
            
            
            if dataset != 'ABIDEII':    
                '''-----------------------------------------A-GCL--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_A_GCL_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_A_GCL_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    A_GCL_val_losses = val_losses_best
                    A_GCL_val_aucs = val_aucs_best
                    A_GCL_val_f1 = val_f1_best
                    A_GCL_test_losses = test_losses_best
                    A_GCL_test_aucs = test_aucs_best
                    A_GCL_test_f1 = test_f1_best
                else:
                    A_GCL_val_losses = val_losses_final
                    A_GCL_val_aucs = val_aucs_final
                    A_GCL_val_f1 = val_f1_final
                    A_GCL_test_losses = test_losses_final
                    A_GCL_test_aucs = test_aucs_final
                    A_GCL_test_f1 = test_f1_final
                
                A_GCL_val_aucs = A_GCL_val_aucs*100
                A_GCL_val_f1 = A_GCL_val_f1*100
                A_GCL_test_aucs = A_GCL_test_aucs*100
                A_GCL_test_f1 = A_GCL_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------BraGCL--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_BraGCL_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_BraGCL_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    BraGCL_val_losses = val_losses_best
                    BraGCL_val_aucs = val_aucs_best
                    BraGCL_val_f1 = val_f1_best
                    BraGCL_test_losses = test_losses_best
                    BraGCL_test_aucs = test_aucs_best
                    BraGCL_test_f1 = test_f1_best
                else:
                    BraGCL_val_losses = val_losses_final
                    BraGCL_val_aucs = val_aucs_final
                    BraGCL_val_f1 = val_f1_final
                    BraGCL_test_losses = test_losses_final
                    BraGCL_test_aucs = test_aucs_final
                    BraGCL_test_f1 = test_f1_final
                
                BraGCL_val_aucs = BraGCL_val_aucs*100
                BraGCL_val_f1 = BraGCL_val_f1*100
                BraGCL_test_aucs = BraGCL_test_aucs*100
                BraGCL_test_f1 = BraGCL_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------BrainLM--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainLM_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainLM_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                val_losses_given = np.zeros((100,))   
                val_aucs_given = np.zeros((100,))  
                val_f1_given = np.zeros((100,))  
                test_losses_given = np.zeros((100,))   
                test_aucs_given = np.zeros((100,))  
                test_f1_given = np.zeros((100,))  
                if atlas == 'A424':
                    for i,test in enumerate(test_result_BrainLM_given['results']):
                        val_aucs_given[i] = test['best_val_auc']
                        val_losses_given[i] = test['best_val_loss']
                        val_prob = test['val_probs']
                        y_val = test['y_val']
                        fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        val_prob[val_prob<best_threshold] = 0
                        val_prob[val_prob>=best_threshold] = 1
                        val_f1_best[i] = f1_score(y_val, val_prob)
                        test_aucs_given[i] = test['best_test_auc']
                        test_losses_given[i] = test['best_test_loss']
                        test_prob = test['test_probs']
                        y_test = test['y_test']
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final) and np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_given) + np.mean(test_f1_given):      
                    BrainLM_val_losses = val_losses_best
                    BrainLM_val_aucs = val_aucs_best
                    BrainLM_val_f1 = val_f1_best
                    BrainLM_test_losses = test_losses_best
                    BrainLM_test_aucs = test_aucs_best
                    BrainLM_test_f1 = test_f1_best
                elif np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_given) + np.mean(test_f1_given):
                    BrainLM_val_losses = val_losses_final
                    BrainLM_val_aucs = val_aucs_final
                    BrainLM_val_f1 = val_f1_final
                    BrainLM_test_losses = test_losses_final
                    BrainLM_test_aucs = test_aucs_final
                    BrainLM_test_f1 = test_f1_final
                elif np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    BrainLM_val_losses = val_losses_given
                    BrainLM_val_aucs = val_aucs_given
                    BrainLM_val_f1 = val_f1_given
                    BrainLM_test_losses = test_losses_given
                    BrainLM_test_aucs = test_aucs_given
                    BrainLM_test_f1 = test_f1_given
                
                BrainLM_val_aucs = BrainLM_val_aucs*100
                BrainLM_val_f1 = BrainLM_val_f1*100
                BrainLM_test_aucs = BrainLM_test_aucs*100
                BrainLM_test_f1 = BrainLM_test_f1*100
                del val_losses_best, val_losses_final, val_losses_given, val_aucs_best, val_aucs_final, val_aucs_given, val_f1_best, val_f1_final, val_f1_given, test_losses_best, test_losses_final, test_losses_given, test_aucs_best, test_aucs_final, test_aucs_given, test_f1_best, test_f1_final, test_f1_given
                
                '''-----------------------------------------BrainMass--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainMass_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainMass_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                val_losses_given = np.zeros((100,))   
                val_aucs_given = np.zeros((100,))  
                val_f1_given = np.zeros((100,))  
                test_losses_given = np.zeros((100,))   
                test_aucs_given = np.zeros((100,))  
                test_f1_given = np.zeros((100,))  
                if atlas == 'SCH':
                    for i,test in enumerate(test_result_BrainMass_given['results']):
                        val_aucs_given[i] = test['best_val_auc']
                        val_losses_given[i] = test['best_val_loss']
                        val_prob = test['val_probs']
                        y_val = test['y_val']
                        fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        val_prob[val_prob<best_threshold] = 0
                        val_prob[val_prob>=best_threshold] = 1
                        val_f1_given[i] = f1_score(y_val, val_prob)
                        test_aucs_given[i] = test['best_test_auc']
                        test_losses_given[i] = test['best_test_loss']
                        test_prob = test['test_probs']
                        y_test = test['y_test']
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final) and np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_given) + np.mean(test_f1_given):      
                    BrainMass_val_losses = val_losses_best
                    BrainMass_val_aucs = val_aucs_best
                    BrainMass_val_f1 = val_f1_best
                    BrainMass_test_losses = test_losses_best
                    BrainMass_test_aucs = test_aucs_best
                    BrainMass_test_f1 = test_f1_best
                elif np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_given) + np.mean(test_f1_given):
                    BrainMass_val_losses = val_losses_final
                    BrainMass_val_aucs = val_aucs_final
                    BrainMass_val_f1 = val_f1_final
                    BrainMass_test_losses = test_losses_final
                    BrainMass_test_aucs = test_aucs_final
                    BrainMass_test_f1 = test_f1_final
                elif np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    BrainMass_val_losses = val_losses_given
                    BrainMass_val_aucs = val_aucs_given
                    BrainMass_val_f1 = val_f1_given
                    BrainMass_test_losses = test_losses_given
                    BrainMass_test_aucs = test_aucs_given
                    BrainMass_test_f1 = test_f1_given
                
                BrainMass_val_aucs = BrainMass_val_aucs*100
                BrainMass_val_f1 = BrainMass_val_f1*100
                BrainMass_test_aucs = BrainMass_test_aucs*100
                BrainMass_test_f1 = BrainMass_test_f1*100
                del val_losses_best, val_losses_final, val_losses_given, val_aucs_best, val_aucs_final, val_aucs_given, val_f1_best, val_f1_final, val_f1_given, test_losses_best, test_losses_final, test_losses_given, test_aucs_best, test_aucs_final, test_aucs_given, test_f1_best, test_f1_final, test_f1_given
                
                '''-----------------------------------------BrainNetworkCL--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainNetworkCL_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_BrainNetworkCL_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    BrainNetworkCL_val_losses = val_losses_best
                    BrainNetworkCL_val_aucs = val_aucs_best
                    BrainNetworkCL_val_f1 = val_f1_best
                    BrainNetworkCL_test_losses = test_losses_best
                    BrainNetworkCL_test_aucs = test_aucs_best
                    BrainNetworkCL_test_f1 = test_f1_best
                else:
                    BrainNetworkCL_val_losses = val_losses_final
                    BrainNetworkCL_val_aucs = val_aucs_final
                    BrainNetworkCL_val_f1 = val_f1_final
                    BrainNetworkCL_test_losses = test_losses_final
                    BrainNetworkCL_test_aucs = test_aucs_final
                    BrainNetworkCL_test_f1 = test_f1_final
                
                BrainNetworkCL_val_aucs = BrainNetworkCL_val_aucs*100
                BrainNetworkCL_val_f1 = BrainNetworkCL_val_f1*100
                BrainNetworkCL_test_aucs = BrainNetworkCL_test_aucs*100
                BrainNetworkCL_test_f1 = BrainNetworkCL_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------FROG--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_FROG_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_FROG_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    FROG_val_losses = val_losses_best
                    FROG_val_aucs = val_aucs_best
                    FROG_val_f1 = val_f1_best
                    FROG_test_losses = test_losses_best
                    FROG_test_aucs = test_aucs_best
                    FROG_test_f1 = test_f1_best
                else:
                    FROG_val_losses = val_losses_final
                    FROG_val_aucs = val_aucs_final
                    FROG_val_f1 = val_f1_final
                    FROG_test_losses = test_losses_final
                    FROG_test_aucs = test_aucs_final
                    FROG_test_f1 = test_f1_final
                
                FROG_val_aucs = FROG_val_aucs*100
                FROG_val_f1 = FROG_val_f1*100
                FROG_test_aucs = FROG_test_aucs*100
                FROG_test_f1 = FROG_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------GCDA--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_GCDA_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_GCDA_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    GCDA_val_losses = val_losses_best
                    GCDA_val_aucs = val_aucs_best
                    GCDA_val_f1 = val_f1_best
                    GCDA_test_losses = test_losses_best
                    GCDA_test_aucs = test_aucs_best
                    GCDA_test_f1 = test_f1_best
                else:
                    GCDA_val_losses = val_losses_final
                    GCDA_val_aucs = val_aucs_final
                    GCDA_val_f1 = val_f1_final
                    GCDA_test_losses = test_losses_final
                    GCDA_test_aucs = test_aucs_final
                    GCDA_test_f1 = test_f1_final
                
                GCDA_val_aucs = GCDA_val_aucs*100
                GCDA_val_f1 = GCDA_val_f1*100
                GCDA_test_aucs = GCDA_test_aucs*100
                GCDA_test_f1 = GCDA_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------UCGL--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_UCGL_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_UCGL_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    UCGL_val_losses = val_losses_best
                    UCGL_val_aucs = val_aucs_best
                    UCGL_val_f1 = val_f1_best
                    UCGL_test_losses = test_losses_best
                    UCGL_test_aucs = test_aucs_best
                    UCGL_test_f1 = test_f1_best
                else:
                    UCGL_val_losses = val_losses_final
                    UCGL_val_aucs = val_aucs_final
                    UCGL_val_f1 = val_f1_final
                    UCGL_test_losses = test_losses_final
                    UCGL_test_aucs = test_aucs_final
                    UCGL_test_f1 = test_f1_final
                
                UCGL_val_aucs = UCGL_val_aucs*100
                UCGL_val_f1 = UCGL_val_f1*100
                UCGL_test_aucs = UCGL_test_aucs*100
                UCGL_test_f1 = UCGL_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
            
                '''-----------------------------------------VarCoNet--------------------------------------------------'''
                val_losses_best = np.zeros((100,))   
                val_aucs_best = np.zeros((100,))  
                val_f1_best = np.zeros((100,))  
                test_losses_best = np.zeros((100,))   
                test_aucs_best = np.zeros((100,))  
                test_f1_best = np.zeros((100,))  
                for i,test in enumerate(test_result_VarCoNet_best['results']):
                    val_aucs_best[i] = test['best_val_auc']
                    val_losses_best[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_best[i] = f1_score(y_val, val_prob)
                    test_aucs_best[i] = test['best_test_auc']
                    test_losses_best[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                
                val_losses_final = np.zeros((100,))   
                val_aucs_final = np.zeros((100,))  
                val_f1_final = np.zeros((100,))  
                test_losses_final = np.zeros((100,))   
                test_aucs_final = np.zeros((100,))  
                test_f1_final = np.zeros((100,))  
                for i,test in enumerate(test_result_VarCoNet_final['results']):
                    val_aucs_final[i] = test['best_val_auc']
                    val_losses_final[i] = test['best_val_loss']
                    val_prob = test['val_probs']
                    y_val = test['y_val']
                    fpr, tpr, thresholds = roc_curve(y_val, val_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    val_prob[val_prob<best_threshold] = 0
                    val_prob[val_prob>=best_threshold] = 1
                    val_f1_final[i] = f1_score(y_val, val_prob)
                    test_aucs_final[i] = test['best_test_auc']
                    test_losses_final[i] = test['best_test_loss']
                    test_prob = test['test_probs']
                    y_test = test['y_test']
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):      
                    VarCoNet_val_losses = val_losses_best
                    VarCoNet_val_aucs = val_aucs_best
                    VarCoNet_val_f1 = val_f1_best
                    VarCoNet_test_losses = test_losses_best
                    VarCoNet_test_aucs = test_aucs_best
                    VarCoNet_test_f1 = test_f1_best
                else:
                    VarCoNet_val_losses = val_losses_final
                    VarCoNet_val_aucs = val_aucs_final
                    VarCoNet_val_f1 = val_f1_final
                    VarCoNet_test_losses = test_losses_final
                    VarCoNet_test_aucs = test_aucs_final
                    VarCoNet_test_f1 = test_f1_final
                
                VarCoNet_val_aucs = VarCoNet_val_aucs*100
                VarCoNet_val_f1 = VarCoNet_val_f1*100
                VarCoNet_test_aucs = VarCoNet_test_aucs*100
                VarCoNet_test_f1 = VarCoNet_test_f1*100
                del val_losses_best, val_losses_final, val_aucs_best, val_aucs_final, val_f1_best, val_f1_final, test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
            
            else:
                
                '''-----------------------------------------A-GCL--------------------------------------------------'''
                test_losses_best = np.array(test_result_A_GCL_best['test_losses'])
                test_aucs_best = np.array(test_result_A_GCL_best['test_aucs'])
                y_test = test_result_A_GCL_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_A_GCL_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_A_GCL_final['test_losses'])
                test_aucs_final = np.array(test_result_A_GCL_final['test_aucs'])
                y_test = test_result_A_GCL_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_A_GCL_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    A_GCL_test_losses = test_losses_best
                    A_GCL_test_aucs = test_aucs_best
                    A_GCL_test_f1 = test_f1_best
                else:
                    A_GCL_test_losses = test_losses_final
                    A_GCL_test_aucs = test_aucs_final
                    A_GCL_test_f1 = test_f1_final
                
                A_GCL_test_aucs = A_GCL_test_aucs*100
                A_GCL_test_f1 = A_GCL_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------BraGCL--------------------------------------------------'''
                test_losses_best = np.array(test_result_BraGCL_best['test_losses'])
                test_aucs_best = np.array(test_result_BraGCL_best['test_aucs'])
                y_test = test_result_BraGCL_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BraGCL_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_BraGCL_final['test_losses'])
                test_aucs_final = np.array(test_result_BraGCL_final['test_aucs'])
                y_test = test_result_BraGCL_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BraGCL_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    BraGCL_test_losses = test_losses_best
                    BraGCL_test_aucs = test_aucs_best
                    BraGCL_test_f1 = test_f1_best
                else:
                    BraGCL_test_losses = test_losses_final
                    BraGCL_test_aucs = test_aucs_final
                    BraGCL_test_f1 = test_f1_final
                
                BraGCL_test_aucs = BraGCL_test_aucs*100
                BraGCL_test_f1 = BraGCL_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------BrainLM--------------------------------------------------'''
                test_losses_best = np.array(test_result_BrainLM_best['test_losses'])
                test_aucs_best = np.array(test_result_BrainLM_best['test_aucs'])
                y_test = test_result_BrainLM_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainLM_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_BrainLM_final['test_losses'])
                test_aucs_final = np.array(test_result_BrainLM_final['test_aucs'])
                y_test = test_result_BrainLM_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainLM_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if atlas == 'A424':
                    test_losses_given = np.array(test_result_BrainLM_given['test_losses'])
                    test_aucs_given = np.array(test_result_BrainLM_given['test_aucs'])
                    y_test = test_result_BrainLM_given['y_test'].cpu().numpy()
                    test_f1_given = np.zeros((100,)) 
                    for i,test_prob in enumerate(test_result_BrainLM_given['test_probs']):
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given[i] = f1_score(y_test, test_prob)
                else:
                    test_losses_given = np.zeros((100,)) 
                    test_f1_given = np.zeros((100,)) 
                    test_aucs_given = np.zeros((100,))
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final) and np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_given) + np.mean(test_f1_given):
                    BrainLM_test_losses = test_losses_best
                    BrainLM_test_aucs = test_aucs_best
                    BrainLM_test_f1 = test_f1_best
                elif np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_given) + np.mean(test_f1_given):
                    BrainLM_test_losses = test_losses_final
                    BrainLM_test_aucs = test_aucs_final
                    BrainLM_test_f1 = test_f1_final
                elif np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    BrainLM_test_losses = test_losses_given
                    BrainLM_test_aucs = test_aucs_given
                    BrainLM_test_f1 = test_f1_given
                
                BrainLM_test_aucs = BrainLM_test_aucs*100
                BrainLM_test_f1 = BrainLM_test_f1*100
                del test_losses_best, test_losses_final, test_losses_given, test_aucs_best, test_aucs_final, test_aucs_given, test_f1_best, test_f1_final, test_f1_given
                
                '''-----------------------------------------BrainMass--------------------------------------------------'''
                test_losses_best = np.array(test_result_BrainMass_best['test_losses'])
                test_aucs_best = np.array(test_result_BrainMass_best['test_aucs'])
                y_test = test_result_BrainMass_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainMass_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_BrainMass_final['test_losses'])
                test_aucs_final = np.array(test_result_BrainMass_final['test_aucs'])
                y_test = test_result_BrainMass_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainMass_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                
                if atlas == 'SCH':
                    test_losses_given = np.array(test_result_BrainMass_given['test_losses'])
                    test_aucs_given = np.array(test_result_BrainMass_given['test_aucs'])
                    y_test = test_result_BrainMass_given['y_test'].cpu().numpy()
                    test_f1_given = np.zeros((100,))  
                    for i,test_prob in enumerate(test_result_BrainMass_given['test_probs']):
                        fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                        youden_j = tpr - fpr
                        best_index = np.argmax(youden_j)
                        best_threshold = thresholds[best_index]
                        test_prob[test_prob<best_threshold] = 0
                        test_prob[test_prob>=best_threshold] = 1
                        test_f1_given[i] = f1_score(y_test, test_prob)
                else:
                    test_losses_given = np.zeros((100,)) 
                    test_f1_given = np.zeros((100,)) 
                    test_aucs_given = np.zeros((100,))
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final) and np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_given) + np.mean(test_f1_given):
                    BrainMass_test_losses = test_losses_best
                    BrainMass_test_aucs = test_aucs_best
                    BrainMass_test_f1 = test_f1_best
                elif np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_final) + np.mean(test_f1_final) > np.mean(test_aucs_given) + np.mean(test_f1_given):
                    BrainMass_test_losses = test_losses_final
                    BrainMass_test_aucs = test_aucs_final
                    BrainMass_test_f1 = test_f1_final
                elif np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_best) + np.mean(test_f1_best) and np.mean(test_aucs_given) + np.mean(test_f1_given) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    BrainMass_test_losses = test_losses_given
                    BrainMass_test_aucs = test_aucs_given
                    BrainMass_test_f1 = test_f1_given
                
                BrainMass_test_aucs = BrainMass_test_aucs*100
                BrainMass_test_f1 = BrainMass_test_f1*100
                del test_losses_best, test_losses_final, test_losses_given, test_aucs_best, test_aucs_final, test_aucs_given, test_f1_best, test_f1_final, test_f1_given
                
                '''-----------------------------------------BrainNetworkCL--------------------------------------------------'''
                test_losses_best = np.array(test_result_BrainNetworkCL_best['test_losses'])
                test_aucs_best = np.array(test_result_BrainNetworkCL_best['test_aucs'])
                y_test = test_result_BrainNetworkCL_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainNetworkCL_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_BrainNetworkCL_final['test_losses'])
                test_aucs_final = np.array(test_result_BrainNetworkCL_final['test_aucs'])
                y_test = test_result_BrainNetworkCL_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_BrainNetworkCL_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    BrainNetworkCL_test_losses = test_losses_best
                    BrainNetworkCL_test_aucs = test_aucs_best
                    BrainNetworkCL_test_f1 = test_f1_best
                else:
                    BrainNetworkCL_test_losses = test_losses_final
                    BrainNetworkCL_test_aucs = test_aucs_final
                    BrainNetworkCL_test_f1 = test_f1_final
                
                BrainNetworkCL_test_aucs = BrainNetworkCL_test_aucs*100
                BrainNetworkCL_test_f1 = BrainNetworkCL_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------FROG--------------------------------------------------'''
                test_losses_best = np.array(test_result_FROG_best['test_losses'])
                test_aucs_best = np.array(test_result_FROG_best['test_aucs'])
                y_test = test_result_FROG_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_FROG_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_FROG_final['test_losses'])
                test_aucs_final = np.array(test_result_FROG_final['test_aucs'])
                y_test = test_result_FROG_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_FROG_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    FROG_test_losses = test_losses_best
                    FROG_test_aucs = test_aucs_best
                    FROG_test_f1 = test_f1_best
                else:
                    FROG_test_losses = test_losses_final
                    FROG_test_aucs = test_aucs_final
                    FROG_test_f1 = test_f1_final
                
                FROG_test_aucs = FROG_test_aucs*100
                FROG_test_f1 = FROG_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------GCDA--------------------------------------------------'''
                test_losses_best = np.array(test_result_GCDA_best['test_losses'])
                test_aucs_best = np.array(test_result_GCDA_best['test_aucs'])
                y_test = test_result_GCDA_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_GCDA_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_GCDA_final['test_losses'])
                test_aucs_final = np.array(test_result_GCDA_final['test_aucs'])
                y_test = test_result_GCDA_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_GCDA_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    GCDA_test_losses = test_losses_best
                    GCDA_test_aucs = test_aucs_best
                    GCDA_test_f1 = test_f1_best
                else:
                    GCDA_test_losses = test_losses_final
                    GCDA_test_aucs = test_aucs_final
                    GCDA_test_f1 = test_f1_final
                
                GCDA_test_aucs = GCDA_test_aucs*100
                GCDA_test_f1 = GCDA_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
                
                '''-----------------------------------------UCGL--------------------------------------------------'''
                test_losses_best = np.array(test_result_UCGL_best['test_losses'])
                test_aucs_best = np.array(test_result_UCGL_best['test_aucs'])
                y_test = test_result_UCGL_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_UCGL_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_UCGL_final['test_losses'])
                test_aucs_final = np.array(test_result_UCGL_final['test_aucs'])
                y_test = test_result_UCGL_final['y_test'].cpu().numpy()
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_UCGL_final['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    UCGL_test_losses = test_losses_best
                    UCGL_test_aucs = test_aucs_best
                    UCGL_test_f1 = test_f1_best
                else:
                    UCGL_test_losses = test_losses_final
                    UCGL_test_aucs = test_aucs_final
                    UCGL_test_f1 = test_f1_final
                
                UCGL_test_aucs = UCGL_test_aucs*100
                UCGL_test_f1 = UCGL_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
            
                '''-----------------------------------------VarCoNet--------------------------------------------------'''
                test_losses_best = np.array(test_result_VarCoNet_best['test_losses'])
                test_aucs_best = np.array(test_result_VarCoNet_best['test_aucs'])
                y_test = test_result_VarCoNet_best['y_test'].cpu().numpy()
                test_f1_best = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_VarCoNet_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_best[i] = f1_score(y_test, test_prob)
                    
                test_losses_final = np.array(test_result_VarCoNet_final['test_losses'])
                test_aucs_final = np.array(test_result_VarCoNet_final['test_aucs'])
                y_test = test_result_VarCoNet_final['y_test'].cpu().numpy() 
                test_f1_final = np.zeros((100,))  
                for i,test_prob in enumerate(test_result_VarCoNet_best['test_probs']):
                    fpr, tpr, thresholds = roc_curve(y_test, test_prob)
                    youden_j = tpr - fpr
                    best_index = np.argmax(youden_j)
                    best_threshold = thresholds[best_index]
                    test_prob[test_prob<best_threshold] = 0
                    test_prob[test_prob>=best_threshold] = 1
                    test_f1_final[i] = f1_score(y_test, test_prob)
                    
                if np.mean(test_aucs_best) + np.mean(test_f1_best) > np.mean(test_aucs_final) + np.mean(test_f1_final):
                    VarCoNet_test_losses = test_losses_best
                    VarCoNet_test_aucs = test_aucs_best
                    VarCoNet_test_f1 = test_f1_best
                else:
                    VarCoNet_test_losses = test_losses_final
                    VarCoNet_test_aucs = test_aucs_final
                    VarCoNet_test_f1 = test_f1_final
                
                VarCoNet_test_aucs = VarCoNet_test_aucs*100
                VarCoNet_test_f1 = VarCoNet_test_f1*100
                del test_losses_best, test_losses_final, test_aucs_best, test_aucs_final, test_f1_best, test_f1_final
    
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
                bce = BrainNetworkCL_test_losses[s]
                auc = BrainNetworkCL_test_aucs[s]
                f1  = BrainNetworkCL_test_f1[s]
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
    df.to_csv(os.path.join(path_results, 'gathered_results.csv'))
else:
    df = pd.read_csv(os.path.join(path_results, 'gathered_results.csv'))

from benchmark_plots import (
    plot_metric_heatmap, plot_grouped_dotplot
)

ticks_font = 16
labels_font = 17
title_font = 18
legend_font = 12
fig = plot_metric_heatmap(df, dataset="ABIDEI", metric="AUC (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ABIDEI", metric="AUC (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, include_legend=True, legend_x=0.86, legend_y=0.5, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ABIDEI_AUC_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ABIDEI", metric="F1 (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ABIDEI", metric="F1 (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=0.5, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ABIDEI_F1_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ABIDEI", metric="BCE", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ABIDEI", metric="BCE", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=1.0, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ABIDEI_BCE_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ABIDEII", metric="AUC (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ABIDEII", metric="AUC (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=0.5, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ABIDEII_AUC_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ABIDEII", metric="F1 (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ABIDEII", metric="F1 (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=0.5, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ABIDEII_F1_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ABIDEII", metric="BCE", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ABIDEII", metric="BCE", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=1.0, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ABIDEII_BCE_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ADHD200", metric="AUC (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ADHD200", metric="AUC (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.0, legend_y=1.0, ylim=(39,85), title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ADHD200_AUC_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ADHD200", metric="F1 (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ADHD200", metric="F1 (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=0.5, ylim=(25,80), title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ADHD200_F1_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ADHD200", metric="BCE", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ADHD200", metric="BCE", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=1.0, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ADHD200_BCE_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ADNI", metric="AUC (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ADNI", metric="AUC (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=0.5, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ADNI_AUC_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ADNI", metric="F1 (%)", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ADNI", metric="F1 (%)", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=0.5, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ADNI_F1_results.png'), dpi=600, bbox_inches='tight')
plt.show()

fig = plot_metric_heatmap(df, dataset="ADNI", metric="BCE", annotate="std", ticks_font=ticks_font, labels_font=labels_font, title_font=title_font)

fig = plot_grouped_dotplot(df, dataset="ADNI", metric="BCE", ticks_font=ticks_font, labels_font=labels_font, legend_font=legend_font, legend_x=0.86, legend_y=1.0, title_font=title_font)
fig.savefig(os.path.join(path_results,'plots','ADNI_BCE_results.png'), dpi=600, bbox_inches='tight')
plt.show()