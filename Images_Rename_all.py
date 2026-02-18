# -*- coding: utf-8 -*-
"""
Created on Wed Jun 21 04:52:08 2023

@author: Ali
"""

from pathlib import Path
import os


#Please use the following expression to replace the file names in the annotation file as well:
# _jpg.rf.?................................

#parameters
Dataset_dir = 'C:/Users/aawad/Desktop/Oman/ROP'
extension = '*.jpg'
suffix_to_delete = '-rank1plus'


#get split file names
images_dir = Path(Dataset_dir).glob(extension)
images_paths = [str(p) for p in images_dir]
images_names = [os.path.basename(image) for image in images_paths]

#create split directories
#os.mkdir(os.path.join(destination_path, os.path.basename(path)))
#extract split file names:
for image in images_names:
    new_image_name = image.split(suffix_to_delete)[0] + '.jpg'
    os.rename(os.path.join(Dataset_dir,image), os.path.join(Dataset_dir,new_image_name))