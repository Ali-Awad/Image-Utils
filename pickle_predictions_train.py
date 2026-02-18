#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 10 10:38:06 2024

@author: aawad
"""

import torch
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
import random
random.seed(10)

from PIL import Image
import os
import pandas as pd
from tqdm import tqdm
import pickle

#SUPERVISION DOES NOT LOAD A MATCHING IMAGE AND IMAGE_NAME 
dataset = "RUOD"
DATA_DIRS = [f'../Models Implemented/yolo-nas/super-gradients/data/{dataset}_Files']
model = "Original"
save_dir = "./Combined enhancement"
extension = '.jpg'
group = "All" #test #All


CLASS = {}
#CLASS[DATA_DIRS[0]] = ["Bushy", "Leafy", "Tapey"]
CLASS[DATA_DIRS[0]] = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]



ALL_gt = {}
for data_dir in DATA_DIRS:
    CLASSES = CLASS[data_dir]
    experiment = Path(data_dir).stem
    EXPERIMENT_NAME = f"{dataset}/{model}"
    LOCATION = os.path.join(data_dir, model)

    ds = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{LOCATION}/{group}/images",
        annotations_directory_path=f"{LOCATION}/{group}/labels",
        data_yaml_path=f"{LOCATION}/data.yaml",
        force_masks=False
    )

    
    gt = {}
    for image_name in tqdm(ds.image_paths):
        
        base_image_name = os.path.splitext(os.path.basename(image_name))[0]+extension
        
        #if image_name in selected:
        #image = np.float32(image) # * 255).astype(np.uint8)

        gt_per_image = sv.Detections(
            xyxy=ds.annotations[image_name].xyxy,
            class_id= ds.annotations[image_name].class_id
        )

        gt[image_name] = gt_per_image
   
    ALL_gt[model] = gt
        
with open(fr'{save_dir}/ALL_gt_{group}.pickle', 'wb') as handle:
    pickle.dump(ALL_gt, handle, protocol=pickle.HIGHEST_PROTOCOL)
"""    
with open(fr'{save_dir}/All_predictions.pickle', 'rb') as f:
    All_predictions = pickle.load(f)
with open(fr'{save_dir}/ALL_gt.pickle', 'rb') as f:
    ALL_gt = pickle.load(f)
"""