# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 08:41:13 2024

@author: aawad
"""

import pandas as pd
from tqdm import tqdm
import pickle
import supervision as sv
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



save_dir = "/restored-data/aawad/Desktop/Detecction Enhancement Corrolation/Combined enhancement"

with open(fr'{save_dir}/ALL_gt_train_val.pickle', 'rb') as f:
    ALL_gt = pickle.load(f)

imageNames = []
bbxoes_count = []
for key in ALL_gt["Original"].keys():
    
    imageName = ''.join(os.path.splitext(os.path.basename(key)))
    imageNames.append(imageName)
    target = ALL_gt["Original"][f'{key}']
    bbxoes_count.append(len(target.xyxy))
    
pdDict = {'Name': imageNames, 'Bbxoes': bbxoes_count}
df = pd.DataFrame(pdDict).set_index('Name')

x = df.le(20) #get images with less than 20 bboxes
df = df.loc[x['Bbxoes']==True]

yticks = np.arange(0, 2500, step=50)
sns.set_style("darkgrid")
g = sns.histplot(df, bins = 20, binwidth = 0.5)
g.set(xlabel='# of Bboxes', ylabel='# of Images', title='Bboxes Histograms')
g.set_xticks(range(21))
g.set_yticks(yticks)
#g.set_xlim(0, 30)

df = df.sample(5500)
df.to_csv(f'{save_dir}/filtered_images.csv')    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    