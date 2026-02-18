# -*- coding: utf-8 -*-
"""
Created on Wed Jun 21 04:52:08 2023

@author: Ali
"""

from pathlib import Path
import os

#parameters
train_path = 'C:/Users/Ali/Desktop/x/train'
validation_path = 'C:/Users/Ali/Desktop/x/valid'
test_path = 'C:/Users/Ali/Desktop/x/test'
destination_path = 'C:/Users/Ali/Desktop/Ours800_coco_split'
extension = '*.jpg'

split_paths = [train_path, validation_path, test_path]
for path in split_paths:
    #get split file names
    images_dir = Path(path).glob(extension)
    images_paths = [str(p) for p in images_dir]
    images_names = [os.path.basename(image) for image in images_paths]
    #create split directories
    os.mkdir(os.path.join(destination_path, os.path.basename(path)))
    #extract split file names:
    for image in images_names:
        os.rename(os.path.join(destination_path,image), os.path.join(destination_path, os.path.basename(path), image))