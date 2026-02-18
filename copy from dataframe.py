# -*- coding: utf-8 -*-
"""
Created on Sat Aug 17 21:58:12 2024

@author: aawad
"""

import os
import glob
import random
import shutil
from tqdm import tqdm
import pandas as pd
#image names must be unique with no duplicates!
#soruce extension doesn't have to match with search extension!
 
#parameters
#csv_files = 'images_lesser'#,'images_equal_unanimous','images_lesser_unanimous', 'images_greater_unanimous'
#csv_files = 'images_ge'#,'images_ge' images_lesser
#csv_files = 'images_lesser_unani_mAP50'#, images_equal_unani_mAP50, images_lesser_unani_mAP50, images_greater_unani_mAP50
csv_files = 'images_lesser_mAP50'#, images_lesser_mAP50
csv_path= r'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap'
image_path = r'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\inference_Dataset'
destination_path = rf'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\Two_groups_inference\mAP50'
models = ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
df_images = pd.read_csv(f'{csv_path}\{csv_files}.csv', dtype=str)#

models.remove("Original")
for model in models:
    dest_full_path = fr'{destination_path}\{csv_files}\{model}'
    os.makedirs(dest_full_path) 
    for imagename in tqdm(df_images[f'{model}'].dropna()):  #change "model" to 'images for uninanomous. f'{model}'
        image_dir = os.path.join(image_path, model, imagename+'.jpg')
        shutil.copyfile(image_dir, os.path.join(dest_full_path, imagename))
        image_org_dir = os.path.join(image_path, "Original", imagename+'.jpg')
        shutil.copyfile(image_org_dir, os.path.join(dest_full_path, f'{imagename}Org_.jpg'))