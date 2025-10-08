import pandas as pd
import os
import numpy as np


path = r'D:\ABIDEII\fmriprep'
path_phenotypic = r'C:\Users\100063082\Desktop\prepare_ADHD200_ABIDE_phenotypics\ABIDEII_Composite_Phenotypic.csv'
phenotypic = pd.read_csv(path_phenotypic,encoding="latin-1")
sub_id = phenotypic['SUB_ID'].values
group = phenotypic['DX_GROUP'].values
sites = phenotypic['SITE_ID'].values
ages = phenotypic['AGE_AT_SCAN '].values
genders = phenotypic['SEX'].values

ages_asd = []
ages_nc = []
genders_asd = []
genders_nc = []
durs_asd = []
durs_nc = []
asd_subjects = 0
nc_subjects = 0
asd_recs = 0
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
        if 'BNI' in site:
            dur = 6.09
        elif 'EMC' in site:
            dur = 5.33
        elif 'ETH' in site:
            dur = 7.06
        elif 'GU' in site:
            dur = 5.14
        elif 'IP' in site:
            dur = 7.55
        elif 'IU' in site:
            dur = 16.21
        elif 'KKI' in site:
            dur = 6.4
        elif 'KUL' in site:
            dur = 6.59
        elif 'NYU' in site:
            dur = 6
        elif 'OHSU' in site:
            dur = 5.07
        elif 'OILH' in site:
            dur = 7.37
        elif 'SDSU' in site:
            dur = 6.1
        elif 'TDC' in site:
            dur = 7.06
        elif 'UCD' in site:
            dur = 15.24
        elif 'UCLA' in site:
            dur = 6.06
        elif 'USM' in site:
            dur = 8.06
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
                            if clas == 1:
                                asd_recs += 1
                            else:
                                nc_recs += 1
                    
                    if n == len(dir_sucject)-1 and j == len(dir_func)-1:
                        if clas == 1:
                            ages_asd.append(age)
                            genders_asd.append(genger)
                            durs_asd.append(dur)
                            asd_subjects += 1
                        else:
                            ages_nc.append(age)
                            genders_nc.append(genger)
                            durs_nc.append(dur)
                            nc_subjects += 1
