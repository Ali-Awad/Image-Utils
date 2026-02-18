# -*- coding: utf-8 -*-
"""
Created on Wed Jun 21 04:52:08 2023

@author: Ali
"""
#this code maps an annotated YOLO dataset to a non annotated once-folder same-image-names dataset
from pathlib import Path
import os
import shutil

#parameters
source_path = r'C:\Users\aawad\Desktop\RUOD800_yolo_split'
destination_path = r'C:\Users\aawad\Desktop\Enhanced_RUOD'
extension = '*.jpg'
models = os.listdir(destination_path)
train_path = source_path + r"\train"
validation_path = source_path + r"\val"
test_path = source_path + r"\test"

for model in models:
    model_path = os.path.join(destination_path, model)
    split_paths = [train_path, validation_path, test_path]
    for path in split_paths:
        #get split file names
        images_dir = Path(os.path.join(path,"images")).glob(extension)
        images_paths = [str(p) for p in images_dir]
        images_names = [os.path.basename(image) for image in images_paths]
        #create split directories
        os.makedirs(os.path.join(model_path, os.path.basename(path), "images"))
        shutil.copytree(os.path.join(path,"labels"), os.path.join(model_path, os.path.basename(path), "labels"))
        #extract split file names:
        for image in images_names:
            os.rename(os.path.join(model_path, image), os.path.join(model_path, os.path.basename(path), "images", image))
            #os.rename(os.path.join(path,"labels"), os.path.join(destination_path, os.path.basename(path), "labels"))
        