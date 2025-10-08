import pandas as pd
import os
import numpy as np
import nibabel as nib


path = r'E:\ADNI'

ages_ad = []
ages_nc = []
genders_ad = []
genders_nc = []
durs_ad = []
durs_nc = []
ad_subjects = 0
nc_subjects = 0
ad_recs = 0
nc_recs = 0
for cat in ['AD', 'NC']:
    subj_info = pd.read_csv(os.path.join(path,cat,'participants.tsv'), sep="\t")
    ids = subj_info['participant_id'].values
    genders = subj_info['sex'].values
    dire = os.listdir(os.path.join(path, cat))
    for i in range(len(dire)):
        if 'sub' in dire[i] and os.path.isdir(os.path.join(path,cat,dire[i])):
            ID = dire[i]
            pos_id = np.where(ids == ID)[0]
            if cat == 'AD':
                clas = 1
            elif cat == 'NC':
                clas = 0
            ses_info = pd.read_csv(os.path.join(path,cat,dire[i],dire[i]+'_sessions.tsv'), sep="\t")
            genger = genders[pos_id[0]]
            path_subject = os.path.join(path,cat,dire[i])
            dir_sucject = os.listdir(path_subject)
            for n, ses in enumerate(dir_sucject):
                if 'ses' in ses and '.tsv' not in ses:
                    ses_ids = ses_info['session_id'].values
                    ages = ses_info['age'].values
                    pos_ses_id = np.where(ses_ids == ses)[0]
                    age = ages[pos_ses_id[0]]
                    dir_session = os.listdir(os.path.join(path_subject, ses))
                    path_func = os.path.join(path_subject, ses, 'func')
                    if os.path.exists(path_func):
                        dir_func = os.listdir(path_func)
                        count = 0
                        for j in range(len(dir_func)):
                            file = dir_func[j]
                            if 'bold' in file and '.gz' in file:
                                img = nib.load(os.path.join(path_func, file))
                                samples = img.dataobj.shape[-1]
                                TR = img.header.get_zooms()[-1]
                                dur = samples*TR/60
                                count += 1
                                if clas == 1:
                                    ad_recs += 1
                                else:
                                    nc_recs += 1
                        
                        if n == 0:
                            if clas == 1:
                                ages_ad.append(age)
                                genders_ad.append(genger)
                                durs_ad.append(dur)
                                ad_subjects += 1
                            else:
                                ages_nc.append(age)
                                genders_nc.append(genger)
                                durs_nc.append(dur)
                                nc_subjects += 1
