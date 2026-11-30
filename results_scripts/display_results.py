import pickle
import numpy as np
import os  
from sklearn.metrics import f1_score,roc_curve

path_results = r'/media/student1/ExtremePro/SSL_in_fMRI_results2' #r'.../SSL_in_fMRI_results'
dataset = 'ABIDEI'
atlas = 'SCH'
    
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
            
    
    VarCoNet_test_aucs = VarCoNet_test_aucs*100
    VarCoNet_test_f1 = VarCoNet_test_f1*100
    del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
    del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
    
if dataset != 'ABIDEII':
    print('-----------------------' + atlas + '-----------------------' )
    print(f"UCGL: mean validation AUC=  {np.mean(UCGL_val_aucs):.2f}, std={np.std(UCGL_val_aucs):.2f}")
    print(f"UCGL: mean validation Loss= {np.mean(UCGL_val_losses):.3f}, std={np.std(UCGL_val_losses):.3f}")
    print(f"UCGL: mean validation f1=   {np.mean(UCGL_val_f1):.2f}, std={np.std(UCGL_val_f1):.2f}")
    print(f"UCGL: mean test       AUC=  {np.mean(UCGL_test_aucs):.2f}, std={np.std(UCGL_test_aucs):.2f}")
    print(f"UCGL: mean test       Loss= {np.mean(UCGL_test_losses):.3f}, std={np.std(UCGL_test_losses):.3f}")
    print(f"UCGL: mean test       f1=   {np.mean(UCGL_test_f1):.2f}, std={np.std(UCGL_test_f1):.2f}")
    print('')
    print(f"A-GCL: mean validation AUC=  {np.mean(A_GCL_val_aucs):.2f}, std={np.std(A_GCL_val_aucs):.2f}")
    print(f"A-GCL: mean validation Loss= {np.mean(A_GCL_val_losses):.3f}, std={np.std(A_GCL_val_losses):.3f}")
    print(f"A-GCL: mean validation f1=   {np.mean(A_GCL_val_f1):.2f}, std={np.std(A_GCL_val_f1):.2f}")
    print(f"A-GCL: mean test       AUC=  {np.mean(A_GCL_test_aucs):.2f}, std={np.std(A_GCL_test_aucs):.2f}")
    print(f"A-GCL: mean test       Loss= {np.mean(A_GCL_test_losses):.3f}, std={np.std(A_GCL_test_losses):.3f}")
    print(f"A-GCL: mean test       f1=   {np.mean(A_GCL_test_f1):.2f}, std={np.std(A_GCL_test_f1):.2f}")
    print('')
    print(f"ASD-DiagNet: mean validation AUC=  {np.mean(ASD_DiagNet_val_aucs):.2f}, std={np.std(ASD_DiagNet_val_aucs):.2f}")
    print(f"ASD-DiagNet: mean validation Loss= {np.mean(ASD_DiagNet_val_losses):.3f}, std={np.std(ASD_DiagNet_val_losses):.3f}")
    print(f"ASD-DiagNet: mean validation f1=   {np.mean(ASD_DiagNet_val_f1):.2f}, std={np.std(ASD_DiagNet_val_f1):.2f}")
    print(f"ASD-DiagNet: mean test       AUC=  {np.mean(ASD_DiagNet_test_aucs):.2f}, std={np.std(ASD_DiagNet_test_aucs):.2f}")
    print(f"ASD-DiagNet: mean test       Loss= {np.mean(ASD_DiagNet_test_losses):.3f}, std={np.std(ASD_DiagNet_test_losses):.3f}")
    print(f"ASD-DiagNet: mean test       f1=   {np.mean(ASD_DiagNet_test_f1):.2f}, std={np.std(ASD_DiagNet_test_f1):.2f}")
    print('')
    print(f"ST-HACL: mean validation AUC=  {np.mean(ST_HACL_val_aucs):.2f}, std={np.std(ST_HACL_val_aucs):.2f}")
    print(f"ST-HACL: mean validation Loss= {np.mean(ST_HACL_val_losses):.3f}, std={np.std(ST_HACL_val_losses):.3f}")
    print(f"ST-HACL: mean validation f1=   {np.mean(ST_HACL_val_f1):.2f}, std={np.std(ST_HACL_val_f1):.2f}")
    print(f"ST-HACL: mean test       AUC=  {np.mean(ST_HACL_test_aucs):.2f}, std={np.std(ST_HACL_test_aucs):.2f}")
    print(f"ST-HACL: mean test       Loss= {np.mean(ST_HACL_test_losses):.3f}, std={np.std(ST_HACL_test_losses):.3f}")
    print(f"ST-HACL: mean test       f1=   {np.mean(ST_HACL_test_f1):.2f}, std={np.std(ST_HACL_test_f1):.2f}")
    print('')
    print(f"BrainMass: mean validation AUC=  {np.mean(BrainMass_val_aucs):.2f}, std={np.std(BrainMass_val_aucs):.2f}")
    print(f"BrainMass: mean validation Loss= {np.mean(BrainMass_val_losses):.3f}, std={np.std(BrainMass_val_losses):.3f}")
    print(f"BrainMass: mean validation f1=   {np.mean(BrainMass_val_f1):.2f}, std={np.std(BrainMass_val_f1):.2f}")
    print(f"BrainMass: mean test       AUC=  {np.mean(BrainMass_test_aucs):.2f}, std={np.std(BrainMass_test_aucs):.2f}")
    print(f"BrainMass: mean test       Loss= {np.mean(BrainMass_test_losses):.3f}, std={np.std(BrainMass_test_losses):.3f}")
    print(f"BrainMass: mean test       f1=   {np.mean(BrainMass_test_f1):.2f}, std={np.std(BrainMass_test_f1):.2f}")
    print('')
    print(f"BrainLM: mean validation AUC=  {np.mean(BrainLM_val_aucs):.2f}, std={np.std(BrainLM_val_aucs):.2f}")
    print(f"BrainLM: mean validation Loss= {np.mean(BrainLM_val_losses):.3f}, std={np.std(BrainLM_val_losses):.3f}")
    print(f"BrainLM: mean validation f1=   {np.mean(BrainLM_val_f1):.2f}, std={np.std(BrainLM_val_f1):.2f}")
    print(f"BrainLM: mean test       AUC=  {np.mean(BrainLM_test_aucs):.2f}, std={np.std(BrainLM_test_aucs):.2f}")
    print(f"BrainLM: mean test       Loss= {np.mean(BrainLM_test_losses):.3f}, std={np.std(BrainLM_test_losses):.3f}")
    print(f"BrainLM: mean test       f1=   {np.mean(BrainLM_test_f1):.2f}, std={np.std(BrainLM_test_f1):.2f}")
    print('')
    print(f"BraGCL: mean validation AUC=  {np.mean(BraGCL_val_aucs):.2f}, std={np.std(BraGCL_val_aucs):.2f}")
    print(f"BraGCL: mean validation Loss= {np.mean(BraGCL_val_losses):.3f}, std={np.std(BraGCL_val_losses):.3f}")
    print(f"BraGCL: mean validation f1=   {np.mean(BraGCL_val_f1):.2f}, std={np.std(BraGCL_val_f1):.2f}")
    print(f"BraGCL: mean test       AUC=  {np.mean(BraGCL_test_aucs):.2f}, std={np.std(BraGCL_test_aucs):.2f}")
    print(f"BraGCL: mean test       Loss= {np.mean(BraGCL_test_losses):.3f}, std={np.std(BraGCL_test_losses):.3f}")
    print(f"BraGCL: mean test       f1=   {np.mean(BraGCL_test_f1):.2f}, std={np.std(BraGCL_test_f1):.2f}")
    print('')
    print(f"FROG: mean validation AUC=  {np.mean(FROG_val_aucs):.2f}, std={np.std(FROG_val_aucs):.2f}")
    print(f"FROG: mean validation Loss= {np.mean(FROG_val_losses):.3f}, std={np.std(FROG_val_losses):.3f}")
    print(f"FROG: mean validation f1=   {np.mean(FROG_val_f1):.2f}, std={np.std(FROG_val_f1):.2f}")
    print(f"FROG: mean test       AUC=  {np.mean(FROG_test_aucs):.2f}, std={np.std(FROG_test_aucs):.2f}")
    print(f"FROG: mean test       Loss= {np.mean(FROG_test_losses):.3f}, std={np.std(FROG_test_losses):.3f}")
    print(f"FROG: mean test       f1=   {np.mean(FROG_test_f1):.2f}, std={np.std(FROG_test_f1):.2f}")
    print('')
    print(f"GCDA: mean validation AUC=  {np.mean(GCDA_val_aucs):.2f}, std={np.std(GCDA_val_aucs):.2f}")
    print(f"GCDA: mean validation Loss= {np.mean(GCDA_val_losses):.3f}, std={np.std(GCDA_val_losses):.3f}")
    print(f"GCDA: mean validation f1=   {np.mean(GCDA_val_f1):.2f}, std={np.std(GCDA_val_f1):.2f}")
    print(f"GCDA: mean test       AUC=  {np.mean(GCDA_test_aucs):.2f}, std={np.std(GCDA_test_aucs):.2f}")
    print(f"GCDA: mean test       Loss= {np.mean(GCDA_test_losses):.3f}, std={np.std(GCDA_test_losses):.3f}")
    print(f"GCDA: mean test       f1=   {np.mean(GCDA_test_f1):.2f}, std={np.std(GCDA_test_f1):.2f}")
    print('')
    print(f"VarCoNet: mean validation AUC=  {np.mean(VarCoNet_val_aucs):.2f}, std={np.std(VarCoNet_val_aucs):.2f}")
    print(f"VarCoNet: mean validation Loss= {np.mean(VarCoNet_val_losses):.3f}, std={np.std(VarCoNet_val_losses):.3f}")
    print(f"VarCoNet: mean validation f1=   {np.mean(VarCoNet_val_f1):.2f}, std={np.std(VarCoNet_val_f1):.2f}")
    print(f"VarCoNet: mean test       AUC=  {np.mean(VarCoNet_test_aucs):.2f}, std={np.std(VarCoNet_test_aucs):.2f}")
    print(f"VarCoNet: mean test       Loss= {np.mean(VarCoNet_test_losses):.3f}, std={np.std(VarCoNet_test_losses):.3f}")
    print(f"VarCoNet: mean test       f1=   {np.mean(VarCoNet_test_f1):.2f}, std={np.std(VarCoNet_test_f1):.2f}")
    print('')
else:
    print('-----------------------' + atlas + '-----------------------' )
    print(f"UCGL: mean test       AUC=  {np.mean(UCGL_test_aucs):.2f}, std={np.std(UCGL_test_aucs):.2f}")
    print(f"UCGL: mean test       Loss= {np.mean(UCGL_test_losses):.3f}, std={np.std(UCGL_test_losses):.3f}")
    print(f"UCGL: mean test       f1=   {np.mean(UCGL_test_f1):.2f}, std={np.std(UCGL_test_f1):.2f}")
    print('')
    print(f"A-GCL: mean test       AUC=  {np.mean(A_GCL_test_aucs):.2f}, std={np.std(A_GCL_test_aucs):.2f}")
    print(f"A-GCL: mean test       Loss= {np.mean(A_GCL_test_losses):.3f}, std={np.std(A_GCL_test_losses):.3f}")
    print(f"A-GCL: mean test       f1=   {np.mean(A_GCL_test_f1):.2f}, std={np.std(A_GCL_test_f1):.2f}")
    print('')
    print(f"ASD-DiagNet: mean test       AUC=  {np.mean(ASD_DiagNet_test_aucs):.2f}, std={np.std(ASD_DiagNet_test_aucs):.2f}")
    print(f"ASD-DiagNet: mean test       Loss= {np.mean(ASD_DiagNet_test_losses):.3f}, std={np.std(ASD_DiagNet_test_losses):.3f}")
    print(f"ASD-DiagNet: mean test       f1=   {np.mean(ASD_DiagNet_test_f1):.2f}, std={np.std(ASD_DiagNet_test_f1):.2f}")
    print('')
    print(f"ST-HACL: mean test       AUC=  {np.mean(ST_HACL_test_aucs):.2f}, std={np.std(ST_HACL_test_aucs):.2f}")
    print(f"ST-HACL: mean test       Loss= {np.mean(ST_HACL_test_losses):.3f}, std={np.std(ST_HACL_test_losses):.3f}")
    print(f"ST-HACL: mean test       f1=   {np.mean(ST_HACL_test_f1):.2f}, std={np.std(ST_HACL_test_f1):.2f}")
    print('')
    print(f"BrainMass: mean test       AUC=  {np.mean(BrainMass_test_aucs):.2f}, std={np.std(BrainMass_test_aucs):.2f}")
    print(f"BrainMass: mean test       Loss= {np.mean(BrainMass_test_losses):.3f}, std={np.std(BrainMass_test_losses):.3f}")
    print(f"BrainMass: mean test       f1=   {np.mean(BrainMass_test_f1):.2f}, std={np.std(BrainMass_test_f1):.2f}")
    print('')
    print(f"BrainLM: mean test       AUC=  {np.mean(BrainLM_test_aucs):.2f}, std={np.std(BrainLM_test_aucs):.2f}")
    print(f"BrainLM: mean test       Loss= {np.mean(BrainLM_test_losses):.3f}, std={np.std(BrainLM_test_losses):.3f}")
    print(f"BrainLM: mean test       f1=   {np.mean(BrainLM_test_f1):.2f}, std={np.std(BrainLM_test_f1):.2f}")
    print('')
    print(f"BraGCL: mean test       AUC=  {np.mean(BraGCL_test_aucs):.2f}, std={np.std(BraGCL_test_aucs):.2f}")
    print(f"BraGCL: mean test       Loss= {np.mean(BraGCL_test_losses):.3f}, std={np.std(BraGCL_test_losses):.3f}")
    print(f"BraGCL: mean test       f1=   {np.mean(BraGCL_test_f1):.2f}, std={np.std(BraGCL_test_f1):.2f}")
    print('')
    print(f"FROG: mean test       AUC=  {np.mean(FROG_test_aucs):.2f}, std={np.std(FROG_test_aucs):.2f}")
    print(f"FROG: mean test       Loss= {np.mean(FROG_test_losses):.3f}, std={np.std(FROG_test_losses):.3f}")
    print(f"FROG: mean test       f1=   {np.mean(FROG_test_f1):.2f}, std={np.std(FROG_test_f1):.2f}")
    print('')
    print(f"GCDA: mean test       AUC=  {np.mean(GCDA_test_aucs):.2f}, std={np.std(GCDA_test_aucs):.2f}")
    print(f"GCDA: mean test       Loss= {np.mean(GCDA_test_losses):.3f}, std={np.std(GCDA_test_losses):.3f}")
    print(f"GCDA: mean test       f1=   {np.mean(GCDA_test_f1):.2f}, std={np.std(GCDA_test_f1):.2f}")
    print('')
    print(f"VarCoNet: mean test       AUC=  {np.mean(VarCoNet_test_aucs):.2f}, std={np.std(VarCoNet_test_aucs):.2f}")
    print(f"VarCoNet: mean test       Loss= {np.mean(VarCoNet_test_losses):.3f}, std={np.std(VarCoNet_test_losses):.3f}")
    print(f"VarCoNet: mean test       f1=   {np.mean(VarCoNet_test_f1):.2f}, std={np.std(VarCoNet_test_f1):.2f}")
    print('')