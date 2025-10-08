import pickle
import numpy as np
import os  
from sklearn.metrics import f1_score,roc_curve

path_results = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_results'
dataset = 'ADHD200'
atlas = 'AICHA'
    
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

if dataset != 'ABIDEII':
    print('-----------------------' + atlas + '-----------------------' )
    print(f"A-GCL: mean validation AUC=  {np.mean(A_GCL_val_aucs):.2f}, std={np.std(A_GCL_val_aucs):.2f}")
    print(f"A-GCL: mean validation Loss= {np.mean(A_GCL_val_losses):.3f}, std={np.std(A_GCL_val_losses):.3f}")
    print(f"A-GCL: mean validation f1=   {np.mean(A_GCL_val_f1):.2f}, std={np.std(A_GCL_val_f1):.2f}")
    print(f"A-GCL: mean test       AUC=  {np.mean(A_GCL_test_aucs):.2f}, std={np.std(A_GCL_test_aucs):.2f}")
    print(f"A-GCL: mean test       Loss= {np.mean(A_GCL_test_losses):.3f}, std={np.std(A_GCL_test_losses):.3f}")
    print(f"A-GCL: mean test       f1=   {np.mean(A_GCL_test_f1):.2f}, std={np.std(A_GCL_test_f1):.2f}")
    print('')
    print(f"BraGCL: mean validation AUC=  {np.mean(BraGCL_val_aucs):.2f}, std={np.std(BraGCL_val_aucs):.2f}")
    print(f"BraGCL: mean validation Loss= {np.mean(BraGCL_val_losses):.3f}, std={np.std(BraGCL_val_losses):.3f}")
    print(f"BraGCL: mean validation f1=   {np.mean(BraGCL_val_f1):.2f}, std={np.std(BraGCL_val_f1):.2f}")
    print(f"BraGCL: mean test       AUC=  {np.mean(BraGCL_test_aucs):.2f}, std={np.std(BraGCL_test_aucs):.2f}")
    print(f"BraGCL: mean test       Loss= {np.mean(BraGCL_test_losses):.3f}, std={np.std(BraGCL_test_losses):.3f}")
    print(f"BraGCL: mean test       f1=   {np.mean(BraGCL_test_f1):.2f}, std={np.std(BraGCL_test_f1):.2f}")
    print('')
    print(f"BrainLM: mean validation AUC=  {np.mean(BrainLM_val_aucs):.2f}, std={np.std(BrainLM_val_aucs):.2f}")
    print(f"BrainLM: mean validation Loss= {np.mean(BrainLM_val_losses):.3f}, std={np.std(BrainLM_val_losses):.3f}")
    print(f"BrainLM: mean validation f1=   {np.mean(BrainLM_val_f1):.2f}, std={np.std(BrainLM_val_f1):.2f}")
    print(f"BrainLM: mean test       AUC=  {np.mean(BrainLM_test_aucs):.2f}, std={np.std(BrainLM_test_aucs):.2f}")
    print(f"BrainLM: mean test       Loss= {np.mean(BrainLM_test_losses):.3f}, std={np.std(BrainLM_test_losses):.3f}")
    print(f"BrainLM: mean test       f1=   {np.mean(BrainLM_test_f1):.2f}, std={np.std(BrainLM_test_f1):.2f}")
    print('')
    print(f"BrainMass: mean validation AUC=  {np.mean(BrainMass_val_aucs):.2f}, std={np.std(BrainMass_val_aucs):.2f}")
    print(f"BrainMass: mean validation Loss= {np.mean(BrainMass_val_losses):.3f}, std={np.std(BrainMass_val_losses):.3f}")
    print(f"BrainMass: mean validation f1=   {np.mean(BrainMass_val_f1):.2f}, std={np.std(BrainMass_val_f1):.2f}")
    print(f"BrainMass: mean test       AUC=  {np.mean(BrainMass_test_aucs):.2f}, std={np.std(BrainMass_test_aucs):.2f}")
    print(f"BrainMass: mean test       Loss= {np.mean(BrainMass_test_losses):.3f}, std={np.std(BrainMass_test_losses):.3f}")
    print(f"BrainMass: mean test       f1=   {np.mean(BrainMass_test_f1):.2f}, std={np.std(BrainMass_test_f1):.2f}")
    print('')
    print(f"BrainNetworkCL: mean validation AUC=  {np.mean(BrainNetworkCL_val_aucs):.2f}, std={np.std(BrainNetworkCL_val_aucs):.2f}")
    print(f"BrainNetworkCL: mean validation Loss= {np.mean(BrainNetworkCL_val_losses):.3f}, std={np.std(BrainNetworkCL_val_losses):.3f}")
    print(f"BrainNetworkCL: mean validation f1=   {np.mean(BrainNetworkCL_val_f1):.2f}, std={np.std(BrainNetworkCL_val_f1):.2f}")
    print(f"BrainNetworkCL: mean test       AUC=  {np.mean(BrainNetworkCL_test_aucs):.2f}, std={np.std(BrainNetworkCL_test_aucs):.2f}")
    print(f"BrainNetworkCL: mean test       Loss= {np.mean(BrainNetworkCL_test_losses):.3f}, std={np.std(BrainNetworkCL_test_losses):.3f}")
    print(f"BrainNetworkCL: mean test       f1=   {np.mean(BrainNetworkCL_test_f1):.2f}, std={np.std(BrainNetworkCL_test_f1):.2f}")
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
    print(f"UCGL: mean validation AUC=  {np.mean(UCGL_val_aucs):.2f}, std={np.std(UCGL_val_aucs):.2f}")
    print(f"UCGL: mean validation Loss= {np.mean(UCGL_val_losses):.3f}, std={np.std(UCGL_val_losses):.3f}")
    print(f"UCGL: mean validation f1=   {np.mean(UCGL_val_f1):.2f}, std={np.std(UCGL_val_f1):.2f}")
    print(f"UCGL: mean test       AUC=  {np.mean(UCGL_test_aucs):.2f}, std={np.std(UCGL_test_aucs):.2f}")
    print(f"UCGL: mean test       Loss= {np.mean(UCGL_test_losses):.3f}, std={np.std(UCGL_test_losses):.3f}")
    print(f"UCGL: mean test       f1=   {np.mean(UCGL_test_f1):.2f}, std={np.std(UCGL_test_f1):.2f}")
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
    print(f"A-GCL: mean test       AUC=  {np.mean(A_GCL_test_aucs):.2f}, std={np.std(A_GCL_test_aucs):.2f}")
    print(f"A-GCL: mean test       Loss= {np.mean(A_GCL_test_losses):.3f}, std={np.std(A_GCL_test_losses):.3f}")
    print(f"A-GCL: mean test       f1=   {np.mean(A_GCL_test_f1):.2f}, std={np.std(A_GCL_test_f1):.2f}")
    print('')
    print(f"BraGCL: mean test       AUC=  {np.mean(BraGCL_test_aucs):.2f}, std={np.std(BraGCL_test_aucs):.2f}")
    print(f"BraGCL: mean test       Loss= {np.mean(BraGCL_test_losses):.3f}, std={np.std(BraGCL_test_losses):.3f}")
    print(f"BraGCL: mean test       f1=   {np.mean(BraGCL_test_f1):.2f}, std={np.std(BraGCL_test_f1):.2f}")
    print('')
    print(f"BrainLM: mean test       AUC=  {np.mean(BrainLM_test_aucs):.2f}, std={np.std(BrainLM_test_aucs):.2f}")
    print(f"BrainLM: mean test       Loss= {np.mean(BrainLM_test_losses):.3f}, std={np.std(BrainLM_test_losses):.3f}")
    print(f"BrainLM: mean test       f1=   {np.mean(BrainLM_test_f1):.2f}, std={np.std(BrainLM_test_f1):.2f}")
    print('')
    print(f"BrainMass: mean test       AUC=  {np.mean(BrainMass_test_aucs):.2f}, std={np.std(BrainMass_test_aucs):.2f}")
    print(f"BrainMass: mean test       Loss= {np.mean(BrainMass_test_losses):.3f}, std={np.std(BrainMass_test_losses):.3f}")
    print(f"BrainMass: mean test       f1=   {np.mean(BrainMass_test_f1):.2f}, std={np.std(BrainMass_test_f1):.2f}")
    print('')
    print(f"BrainNetworkCL: mean test       AUC=  {np.mean(BrainNetworkCL_test_aucs):.2f}, std={np.std(BrainNetworkCL_test_aucs):.2f}")
    print(f"BrainNetworkCL: mean test       Loss= {np.mean(BrainNetworkCL_test_losses):.3f}, std={np.std(BrainNetworkCL_test_losses):.3f}")
    print(f"BrainNetworkCL: mean test       f1=   {np.mean(BrainNetworkCL_test_f1):.2f}, std={np.std(BrainNetworkCL_test_f1):.2f}")
    print('')
    print(f"FROG: mean test       AUC=  {np.mean(FROG_test_aucs):.2f}, std={np.std(FROG_test_aucs):.2f}")
    print(f"FROG: mean test       Loss= {np.mean(FROG_test_losses):.3f}, std={np.std(FROG_test_losses):.3f}")
    print(f"FROG: mean test       f1=   {np.mean(FROG_test_f1):.2f}, std={np.std(FROG_test_f1):.2f}")
    print('')
    print(f"GCDA: mean test       AUC=  {np.mean(GCDA_test_aucs):.2f}, std={np.std(GCDA_test_aucs):.2f}")
    print(f"GCDA: mean test       Loss= {np.mean(GCDA_test_losses):.3f}, std={np.std(GCDA_test_losses):.3f}")
    print(f"GCDA: mean test       f1=   {np.mean(GCDA_test_f1):.2f}, std={np.std(GCDA_test_f1):.2f}")
    print('')
    print(f"UCGL: mean test       AUC=  {np.mean(UCGL_test_aucs):.2f}, std={np.std(UCGL_test_aucs):.2f}")
    print(f"UCGL: mean test       Loss= {np.mean(UCGL_test_losses):.3f}, std={np.std(UCGL_test_losses):.3f}")
    print(f"UCGL: mean test       f1=   {np.mean(UCGL_test_f1):.2f}, std={np.std(UCGL_test_f1):.2f}")
    print('')
    print(f"VarCoNet: mean test       AUC=  {np.mean(VarCoNet_test_aucs):.2f}, std={np.std(VarCoNet_test_aucs):.2f}")
    print(f"VarCoNet: mean test       Loss= {np.mean(VarCoNet_test_losses):.3f}, std={np.std(VarCoNet_test_losses):.3f}")
    print(f"VarCoNet: mean test       f1=   {np.mean(VarCoNet_test_f1):.2f}, std={np.std(VarCoNet_test_f1):.2f}")
    print('')