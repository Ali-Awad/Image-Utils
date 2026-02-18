#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 11 14:44:15 2024

@author: aawad
"""

import os
#import glob
#import random
import shutil
from tqdm import tqdm
import pandas as pd
#image names must be unique with no duplicates!
#soruce extension doesn't have to match with search extension!
 
#parameters
csv_path= '/restored-data/aawad/Desktop/Detecction Enhancement Corrolation/Combined enhancement/filtered_images'
image_path = '/restored-data/aawad/Desktop/Models Implemented/autoEnhancer-main/results'
destination_path = '/restored-data/aawad/Desktop/Models Implemented/autoEnhancer-main/results/Anno_selected'
df_images = pd.read_csv(f'{csv_path}.csv', dtype=str)#



os.makedirs(destination_path) 
for imagename in tqdm(df_images['Name'].dropna()):
    image_dir = os.path.join(image_path, imagename)
    shutil.move(image_dir, os.path.join(destination_path, imagename))
    #image_org_dir = os.path.join(image_path, imagename+'.jpg')
    #shutil.move(image_org_dir, os.path.join(destination_path, f'{imagename}Org_.jpg'))