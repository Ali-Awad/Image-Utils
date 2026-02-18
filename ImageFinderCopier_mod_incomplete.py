# -*- coding: utf-8 -*-
"""
Created on Mon Sep 23 10:19:46 2024

@author: aawad
"""

import os
import glob
import random
import shutil
from tqdm import tqdm

#image names must be unique with no duplicates!
#soruce extension doesn't have to match with search extension!
 
#parameters
source_path= r'C:\Users\aawad\Desktop\Annotation\Original'
search_path = r'C:\Users\aawad\Desktop\Annotation\Ann'
destination_path = r'C:\Users\aawad\Desktop\Oman\Org_set'
source_extension = 'jpg'
destination_extension = 'jpg'

dirs = glob.glob(rf'{source_path}\*.{source_extension}', recursive=True)
filenames = [os.path.splitext(os.path.basename(name))[0] for name in dirs]
filenames = [f'{name}.{destination_extension}' for name in filenames]

for imagename in tqdm(filenames):
    for root, dirs, files in os.walk(search_path):
        filename = imagename.split('.')[0] + '.json'
        if filename in files:     
            image_dir = os.path.join(root, imagename)
            shutil.copyfile(image_dir, os.path.join(destination_path, imagename))

        
        
        