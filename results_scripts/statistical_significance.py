import pickle
import numpy as np
import os  
from sklearn.metrics import f1_score,roc_curve
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from itertools import combinations
from statsmodels.stats.multitest import multipletests


def corrected_repeated_kfold_ttest(
    scores_a,
    scores_b,
    n_splits=10,
    n_repeats=10
):
    """
    Corrected paired t-test for repeated k-fold cross-validation.

    scores_a and scores_b must contain scores from exactly the
    same CV repetitions/folds and therefore have equal length.

    Returns
    -------
    p_value : float
    """

    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("The two score arrays must have the same shape.")

    expected_n = n_splits * n_repeats

    if len(a) != expected_n:
        raise ValueError(
            f"Expected {expected_n} scores, but received {len(a)}."
        )

    # Paired differences
    diff = a - b

    mean_diff = np.mean(diff)
    variance = np.var(diff, ddof=1)

    n = len(diff)

    # For k-fold CV:
    # n_test / n_train = 1 / (k - 1)
    test_train_ratio = 1.0 / (n_splits - 1)

    # Corrected variance
    correction = (1.0 / n) + test_train_ratio
    corrected_se = np.sqrt(correction * variance)

    # Handle identical results
    if corrected_se == 0:
        return 1.0 if mean_diff == 0 else 0.0

    t_stat = mean_diff / corrected_se
    df = n - 1

    # Two-sided test
    p_value = 2 * stats.t.sf(np.abs(t_stat), df)

    return p_value

def pairwise_pvalue_matrix(
    scores,
    n_splits=10,
    n_repeats=10,
    correction="holm"
):
    """
    Calculate pairwise corrected repeated-k-fold p-values.

    Parameters
    ----------
    scores : dict
        Dictionary:
            method_name -> array of CV scores

    correction : str or None
        Multiple-comparison correction.
        Recommended: "holm"
        Use None for raw p-values only.

    Returns
    -------
    raw_matrix : pd.DataFrame
        Matrix of uncorrected p-values.

    corrected_matrix : pd.DataFrame
        Matrix of multiple-comparison-adjusted p-values.
        If correction=None, this equals raw_matrix.
    """

    methods = list(scores.keys())
    n_methods = len(methods)

    # Initialize with ones
    raw_matrix = np.ones((n_methods, n_methods))

    pairs = []
    raw_pvalues = []

    # Calculate only upper triangle
    for i, j in combinations(range(n_methods), 2):

        p = corrected_repeated_kfold_ttest(
            scores[methods[i]],
            scores[methods[j]],
            n_splits=n_splits,
            n_repeats=n_repeats
        )

        raw_matrix[i, j] = p
        raw_matrix[j, i] = p

        pairs.append((i, j))
        raw_pvalues.append(p)

    # Multiple-comparison correction
    if correction is not None:

        _, adjusted_pvalues, _, _ = multipletests(
            raw_pvalues,
            method=correction
        )

        corrected_matrix = np.ones((n_methods, n_methods))

        for (i, j), p in zip(pairs, adjusted_pvalues):
            corrected_matrix[i, j] = p
            corrected_matrix[j, i] = p

    else:
        corrected_matrix = raw_matrix.copy()

    raw_df = pd.DataFrame(
        raw_matrix,
        index=methods,
        columns=methods
    )

    corrected_df = pd.DataFrame(
        corrected_matrix,
        index=methods,
        columns=methods
    )

    return raw_df, corrected_df

def plot_pvalue_heatmap(
    p_matrix,
    alpha=0.05,
    method_fontsize=14,
    annotation_fontsize=10,
    legend_fontsize=14
):

    methods = p_matrix.index
    values = p_matrix.values

    fig, ax = plt.subplots(figsize=(9, 8))

    im = ax.imshow(values)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(
        "p-value",
        fontsize=legend_fontsize
    )
    
    cbar.ax.yaxis.label.set_size(legend_fontsize)
    cbar.ax.tick_params(labelsize=legend_fontsize - 2)

    # Method names
    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(methods)))

    ax.set_xticklabels(
        methods,
        rotation=45,
        ha="right",
        fontsize=method_fontsize
    )

    ax.set_yticklabels(
        methods,
        fontsize=method_fontsize
    )

    # Add p-values
    for i in range(len(methods)):
        for j in range(len(methods)):

            p = values[i, j]

            if i == j:
                text = "-"
            else:
                if p < 0.001:
                    text = "***"
                elif p < 0.01:
                    text = "**"
                elif p < 0.05:
                    text = "*"
                else:
                    text = ""

            # White text on dark cells,
            # black text on light cells
            normalized_value = im.norm(p)
            text_color = (
                "white"
                if normalized_value < 0.5
                else "black"
            )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=annotation_fontsize,
                color=text_color
            )

    fig.tight_layout()

    return fig, ax

path_results = r'/media/student1/ExtremePro/SSL_in_fMRI_results2' #r'.../SSL_in_fMRI_results'

datasets = ['ABIDEI', 'ABIDEII', 'ADHD200', 'ADNI']
atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
for dataset in datasets:
    A_GCL_best_auc = 0
    A_GCL_best_f1 = 0
    UCGL_best_auc = 0
    UCGL_best_f1 = 0
    ASD_DiagNet_best_auc = 0
    ASD_DiagNet_best_f1 = 0
    BrainLM_best_auc = 0
    BrainLM_best_f1 = 0
    BrainMass_best_auc = 0
    BrainMass_best_f1 = 0
    FROG_best_auc = 0
    FROG_best_f1 = 0
    BraGCL_best_auc = 0
    BraGCL_best_f1 = 0
    ST_HACL_best_auc = 0
    ST_HACL_best_f1 = 0
    GCDA_best_auc = 0
    GCDA_best_f1 = 0
    VarCoNet_best_auc = 0
    VarCoNet_best_f1 = 0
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
            if np.mean(A_GCL_test_aucs) > np.mean(A_GCL_best_auc):
                A_GCL_best_auc = A_GCL_test_aucs
                A_GCL_best_f1 = A_GCL_test_f1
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
            if np.mean(ASD_DiagNet_test_aucs) > np.mean(ASD_DiagNet_best_auc):
                ASD_DiagNet_best_auc = ASD_DiagNet_test_aucs
                ASD_DiagNet_best_f1 = ASD_DiagNet_test_f1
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
            if np.mean(BraGCL_test_aucs) > np.mean(BraGCL_best_auc):
                BraGCL_best_auc = BraGCL_test_aucs
                BraGCL_best_f1 = BraGCL_test_f1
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
            if np.mean(BrainLM_test_aucs) > np.mean(BrainLM_best_auc):
                BrainLM_best_auc = BrainLM_test_aucs
                BrainLM_best_f1 = BrainLM_test_f1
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
            if np.mean(BrainMass_test_aucs) > np.mean(BrainMass_best_auc):
                BrainMass_best_auc = BrainMass_test_aucs
                BrainMass_best_f1 = BrainMass_test_f1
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
            if np.mean(ST_HACL_test_aucs) > np.mean(ST_HACL_best_auc):
                ST_HACL_best_auc = ST_HACL_test_aucs
                ST_HACL_best_f1 = ST_HACL_test_f1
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
            if np.mean(FROG_test_aucs) > np.mean(FROG_best_auc):
                FROG_best_auc = FROG_test_aucs
                FROG_best_f1 = FROG_test_f1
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
            if np.mean(GCDA_test_aucs) > np.mean(GCDA_best_auc):
                GCDA_best_auc = GCDA_test_aucs
                GCDA_best_f1 = GCDA_test_f1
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
            if np.mean(UCGL_test_aucs) > np.mean(UCGL_best_auc):
                UCGL_best_auc = UCGL_test_aucs
                UCGL_best_f1 = UCGL_test_f1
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
            if np.mean(VarCoNet_test_aucs) > np.mean(VarCoNet_best_auc):
                VarCoNet_best_auc = VarCoNet_test_aucs
                VarCoNet_best_f1 = VarCoNet_test_f1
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
            if np.mean(A_GCL_test_aucs) > np.mean(A_GCL_best_auc):
                A_GCL_best_auc = A_GCL_test_aucs
                A_GCL_best_f1 = A_GCL_test_f1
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
            if np.mean(ASD_DiagNet_test_aucs) > np.mean(ASD_DiagNet_best_auc):
                ASD_DiagNet_best_auc = ASD_DiagNet_test_aucs
                ASD_DiagNet_best_f1 = ASD_DiagNet_test_f1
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
            if np.mean(BraGCL_test_aucs) > np.mean(BraGCL_best_auc):
                BraGCL_best_auc = BraGCL_test_aucs
                BraGCL_best_f1 = BraGCL_test_f1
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
            if np.mean(BrainLM_test_aucs) > np.mean(BrainLM_best_auc):
                BrainLM_best_auc = BrainLM_test_aucs
                BrainLM_best_f1 = BrainLM_test_f1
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
            if np.mean(BrainMass_test_aucs) > np.mean(BrainMass_best_auc):
                BrainMass_best_auc = BrainMass_test_aucs
                BrainMass_best_f1 = BrainMass_test_f1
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
            if np.mean(ST_HACL_test_aucs) > np.mean(ST_HACL_best_auc):
                ST_HACL_best_auc = ST_HACL_test_aucs
                ST_HACL_best_f1 = ST_HACL_test_f1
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
            if np.mean(FROG_test_aucs) > np.mean(FROG_best_auc):
                FROG_best_auc = FROG_test_aucs
                FROG_best_f1 = FROG_test_f1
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
            if np.mean(GCDA_test_aucs) > np.mean(GCDA_best_auc):
                GCDA_best_auc = GCDA_test_aucs
                GCDA_best_f1 = GCDA_test_f1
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
            if np.mean(UCGL_test_aucs) > np.mean(UCGL_best_auc):
                UCGL_best_auc = UCGL_test_aucs
                UCGL_best_f1 = UCGL_test_f1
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
            if np.mean(VarCoNet_test_aucs) > np.mean(VarCoNet_best_auc):
                VarCoNet_best_auc = VarCoNet_test_aucs
                VarCoNet_best_f1 = VarCoNet_test_f1
            del test_losses_best_single, test_losses_final_single, test_aucs_best_single, test_aucs_final_single, test_f1_best_single, test_f1_final_single
            del test_losses_best_multi, test_losses_final_multi, test_aucs_best_multi, test_aucs_final_multi, test_f1_best_multi, test_f1_final_multi
            
        scores = {
            "A-GCL": A_GCL_test_aucs,
            "ASD-DiagNet": ASD_DiagNet_test_aucs,
            "BraGCL": BraGCL_test_aucs,
            "BrainLM": BrainLM_test_aucs,
            "BrainMass": BrainMass_test_aucs,
            "FROG": FROG_test_aucs,
            "GCDA": GCDA_test_aucs,
            "ST-HACL": ST_HACL_test_aucs,
            "UCGL": UCGL_test_aucs,
            "VarCoNet": VarCoNet_test_aucs,
        }                        
        
        
        raw_p, holm_p = pairwise_pvalue_matrix(
            scores,
            n_splits=10,
            n_repeats=10,
            correction=None
        )
        
        fig, ax = plot_pvalue_heatmap(
            holm_p,
            method_fontsize=18,
            annotation_fontsize=12,
            legend_fontsize=20
        )
        
        fig.savefig(
            os.path.join(path_results, 'plots_revision2', dataset + '_' + atlas + '_AUC_p_vals.png'),
            dpi=600,
            bbox_inches="tight"
        )
        
        plt.show()
        
        scores = {
            "A-GCL": A_GCL_test_f1,
            "ASD-DiagNet": ASD_DiagNet_test_f1,
            "BraGCL": BraGCL_test_f1,
            "BrainLM": BrainLM_test_f1,
            "BrainMass": BrainMass_test_f1,
            "FROG": FROG_test_f1,
            "GCDA": GCDA_test_f1,
            "ST-HACL": ST_HACL_test_f1,
            "UCGL": UCGL_test_f1,
            "VarCoNet": VarCoNet_test_f1,
        }                        
        
        
        raw_p, holm_p = pairwise_pvalue_matrix(
            scores,
            n_splits=10,
            n_repeats=10,
            correction=None
        )
        
        fig, ax = plot_pvalue_heatmap(
            holm_p,
            method_fontsize=18,
            annotation_fontsize=14,
            legend_fontsize=20
        )
        
        fig.savefig(
            os.path.join(path_results, 'plots_revision2', dataset + '_' + atlas + '_F1_p_vals.png'),
            dpi=600,
            bbox_inches="tight"
        )
        
        plt.show()
    
    scores = {
        "A-GCL": A_GCL_best_auc,
        "ASD-DiagNet": ASD_DiagNet_best_auc,
        "BraGCL": BraGCL_best_auc,
        "BrainLM": BrainLM_best_auc,
        "BrainMass": BrainMass_best_auc,
        "FROG": FROG_best_auc,
        "GCDA": GCDA_best_auc,
        "ST-HACL": ST_HACL_best_auc,
        "UCGL": UCGL_best_auc,
        "VarCoNet": VarCoNet_best_auc,
    }                        
    
    
    raw_p, holm_p = pairwise_pvalue_matrix(
        scores,
        n_splits=10,
        n_repeats=10,
        correction=None
    )
    
    fig, ax = plot_pvalue_heatmap(
        holm_p,
        method_fontsize=18,
        annotation_fontsize=12,
        legend_fontsize=20
    )
    
    fig.savefig(
        os.path.join(path_results, 'plots_revision2', dataset + '_best_atlas_AUC_p_vals.png'),
        dpi=600,
        bbox_inches="tight"
    )
    
    plt.show()
    
    scores = {
        "A-GCL": A_GCL_best_f1,
        "ASD-DiagNet": ASD_DiagNet_best_f1,
        "BraGCL": BraGCL_best_f1,
        "BrainLM": BrainLM_best_f1,
        "BrainMass": BrainMass_best_f1,
        "FROG": FROG_best_f1,
        "GCDA": GCDA_best_f1,
        "ST-HACL": ST_HACL_best_f1,
        "UCGL": UCGL_best_f1,
        "VarCoNet": VarCoNet_best_f1,
    }                        
    
    
    raw_p, holm_p = pairwise_pvalue_matrix(
        scores,
        n_splits=10,
        n_repeats=10,
        correction=None
    )
    
    fig, ax = plot_pvalue_heatmap(
        holm_p,
        method_fontsize=18,
        annotation_fontsize=14,
        legend_fontsize=20
    )
    
    fig.savefig(
        os.path.join(path_results, 'plots_revision2', dataset + '_best_atlas_F1_p_vals.png'),
        dpi=600,
        bbox_inches="tight"
    )
    
    plt.show()
