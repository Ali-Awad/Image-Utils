# -*- coding: utf-8 -*-
"""
Created on Wed Oct  4 09:54:51 2023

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
source_path= r'D:\Oman\All\Original'
search_path = r'C:\Users\aawad\Desktop\Oman\Originals'
destination_path = r'C:\Users\aawad\Desktop\Oman\Original'
source_extension = 'png'
destination_extension = 'jpg'

dirs = glob.glob(rf'{source_path}\*.{source_extension}', recursive=True)
filenames = [os.path.splitext(os.path.basename(name))[0] for name in dirs]
filenames = [f'{name}.{destination_extension}' for name in filenames]

for imagename in tqdm(filenames):
    for root, dirs, files in os.walk(search_path):
            if imagename in files:     
                image_dir = os.path.join(root, imagename)
                shutil.copyfile(image_dir, os.path.join(destination_path, imagename))

        
        
        