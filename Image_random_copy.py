# -*- coding: utf-8 -*-
"""
Created on Wed Oct  4 09:54:51 2023

@author: aawad
"""
import os
import glob
import random
import shutil

#this code copies a set of random images from each folder in the source path to similalrly named folders in the detsination folder
#note random sets are different for each folder
#parameters
source_path = r'C:\Users\aawad\Desktop\ATTF\LSUI'
destination_path = r'C:\Users\aawad\Desktop\ATTF\LSUI\test'
extension = '*.*g'
images_per_folder = 856
extf = set((f'{source_path}\$RECYCLE.BIN\\', f'{source_path}\System Volume Information\\'))

split_paths = glob.glob(f'{source_path}\\*\\', recursive=True)
split_paths = [d for d in split_paths if d not in extf]
for path in split_paths:
    baseName =  os.path.basename(os.path.split(path)[0])
    images_names = random.sample(glob.glob(f"{path}{extension}"), images_per_folder)
    #create split directories
    os.mkdir(os.path.join(destination_path, baseName))
    #extract split file names:
    for image in images_names:
        imageName = os.path.basename(image)
        #shutil.copyfile(os.path.join(source_path, baseName, imageName), os.path.join(destination_path, baseName, imageName)) #for copy
        shutil.move(os.path.join(source_path, baseName, imageName), os.path.join(destination_path, baseName, imageName)) #for cut