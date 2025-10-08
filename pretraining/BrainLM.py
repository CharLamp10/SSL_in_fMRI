parent_path = r'/home/student1/Desktop/Charalampos_Lamprou/VarCoNet_extTest_extras'
import sys
sys.path.append(parent_path)
import os
import pickle
import shutil
import json
import argparse




def main(config):
    min_loss = 100000
    losses = []
    for epoch in range(1,config['epochs']+1):
        with open(os.path.join(config['path_pretrained'],config['atlas'],"checkpoint-"+str(epoch), 'trainer_state.json'), 'r') as f:
            trainer_state = json.load(f)
        loss = trainer_state['log_history'][-1]['eval_loss']
        losses.append(loss)
        if loss < min_loss:
            min_loss = loss
            best_epoch = epoch
            
    final_epoch = config['epochs']
    
    if config['save_models']:        
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM'), exist_ok=True)  
        if not os.path.exists(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM')):
            os.makedirs(os.path.join(config['path_save'],'models',config['atlas'],'BrainLM'), exist_ok=True) 
        source_folder = os.path.join(config['path_pretrained'],config['atlas'],"checkpoint-"+str(final_epoch))
        destination_folder = os.path.join(config['path_save'],'models',config['atlas'],'BrainLM','final_epoch_model')
        shutil.copytree(source_folder, destination_folder)
        source_folder = os.path.join(config['path_pretrained'],config['atlas'],"checkpoint-"+str(best_epoch))
        destination_folder = os.path.join(config['path_save'],'models',config['atlas'],'BrainLM','best_epoch_model')
        shutil.copytree(source_folder, destination_folder)
    
    results = {}
    results['losses'] = losses
    if config['save_results']:
        if not os.path.exists(os.path.join(config['path_save'],'results_HCP',config['atlas'])):
            os.makedirs(os.path.join(config['path_save'],'results_HCP',config['atlas']),exist_ok=True)   
        with open(os.path.join(config['path_save'],'results_HCP',config['atlas'],'HCP_BrainLM_results.pkl'), 'wb') as f:
            pickle.dump(results,f)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretrain BrainLM on HCP data')

    parser.add_argument('--path_save', type=str,
                        help='Path to save results')
    parser.add_argument('--path_pretrained', type=str,
                        help='Path where pretrained models from running BrainLM are saved')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--save_models', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    args = parser.parse_args()
    
    config = {
        'path_save': args.path_save,
        'path_pretrained': args.path_pretrained,
        'epochs': args.epochs,
        'save_models': args.save_models,
        'save_results': args.save_results
        }
    atlases = ['SCH', 'AAL', 'AAL3', 'BN', 'AICHA', 'A424']
    for atlas in atlases:
        config['atlas'] = atlas
        results = main(config)

