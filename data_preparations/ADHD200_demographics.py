import pandas as pd
import os
import numpy as np


path = r'D:\ADHD200-fmriprep\fmriprep'
path_phenotypic = r'C:\Users\100063082\Desktop\prepare_ADHD200_ABIDE_phenotypics\phenotypic_ADHD200_fmriprep.csv'
phenotypic = pd.read_csv(path_phenotypic,encoding="latin-1")
phenotypic = pd.read_csv(path_phenotypic)
sub_id = phenotypic['ScanDirID'].values
group = phenotypic['DX'].values
sites = phenotypic['Site'].values
ages = phenotypic['Age'].values
genders = phenotypic['Gender'].values

ages_adhd = []
ages_nc = []
genders_adhd = []
genders_nc = []
durs_adhd = []
durs_nc = []
adhd_subjects = 0
nc_subjects = 0
adhd_recs = 0
nc_recs = 0
dire = os.listdir(path);
for i in range(len(dire)):
    if 'sub' in dire[i] and os.path.isdir(os.path.join(path,dire[i])):
        ID = dire[i][4:]
        pos_id = np.where(sub_id == int(ID))[0]
        if len(pos_id) != 1:
            continue
        clas = group[pos_id[0]]
        if np.isnan(clas):
            continue
        age = ages[pos_id[0]]
        genger = genders[pos_id[0]]
        site = sites[pos_id[0]]
        if site == 1:
            dur = 8.06
        elif site == 2:
            dur = 8.36
        elif site == 3:
            dur = 6.4
        elif site == 4:
            dur = 8.47
        elif site == 5:
            dur = 6
        elif site == 6:
            dur = 3.32
        elif site == 7:
            dur = 5.06
        elif site == 8:
            dur = 3
        path_subject = os.path.join(path,dire[i])
        dir_sucject = os.listdir(path_subject)
        for n, ses in enumerate(dir_sucject):
            if 'ses' in ses:
                dir_session = os.listdir(os.path.join(path_subject, ses))
                path_func = os.path.join(path_subject, ses, 'func')
                if os.path.exists(path_func):
                    dir_func = os.listdir(path_func)
                    count = 0
                    for j in range(len(dir_func)):
                        file = dir_func[j]
                        if 'smoothAROMAnonaggr' in file and '.gz' in file:
                            count += 1
                            if clas >= 1:
                                adhd_recs += 1
                            else:
                                nc_recs += 1
                    
                    if n == len(dir_sucject)-1 and j == len(dir_func)-1:
                        if clas >= 1:
                            ages_adhd.append(age)
                            genders_adhd.append(genger)
                            durs_adhd.append(dur)
                            adhd_subjects += 1
                        else:
                            ages_nc.append(age)
                            genders_nc.append(genger)
                            durs_nc.append(dur)
                            nc_subjects += 1
