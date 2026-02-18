# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 01:36:36 2024

@author: aawad
"""
import torch
from super_gradients.training import models
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
import random
random.seed(10)
from super_gradients import setup_device
from PIL import Image
import os
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

#SUPERVISION DOES NOT LOAD A MATCHING IMAGE AND IMAGE_NAME 
models_names = ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
dataset = "RUOD"
DATA_DIRS = [rf'C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data/{dataset}_Files'.replace("\\", "/")]
CHECKPOINT_DIR = r'C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\checkpoints'.replace("\\", "/")
save_dir = r"C:\Users\aawad\Desktop\Detecction Enhancement Corrolation".replace("\\", "/")
MODEL_ARCH = 'yolo_nas_l'
BATCH_SIZE = 16
NUM_WORKERS = 0
extension = '.jpg'
conf = 0.5 #confidence
iou = 0.7

CLASS = {}
#CLASS[DATA_DIRS[0]] = ["Bushy", "Leafy", "Tapey"]
CLASS[DATA_DIRS[0]] = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]

#setup_device(device= 'cuda', multi_gpu='DDP', num_gpus=2)
setup_device(device= 'cuda')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

#csv_files = 'images_lesser_unanimous'#,'images_equal_unanimous','images_lesser_unanimous', 'images_greater_unanimous'
csv_files = 'images_ge'#,'images_ge' images_lesser
source_csv= rf'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\{csv_files}.csv'
destination_path = rf'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\Two_groups_inference'
df_images = pd.read_csv(f'{source_csv}', dtype=str) #

for data_dir in DATA_DIRS:
    CLASSES = CLASS[data_dir]
    for model in models_names:
        os.mkdir(fr'{destination_path}/{csv_files}/{model}')
        experiment = Path(data_dir).stem
        EXPERIMENT_NAME = f"{dataset}/{model}"
        print(data_dir, EXPERIMENT_NAME)
        LOCATION = os.path.join(data_dir, model)
        best_model = models.get(
            MODEL_ARCH,
            num_classes=len(CLASSES),
            checkpoint_path=f"{CHECKPOINT_DIR}/{EXPERIMENT_NAME}/ckpt_best.pth").cuda()

        for image_name in tqdm(df_images[f'{model}'].dropna()):
            image_dir = os.path.join(data_dir, model, 'test', 'images', image_name)

            label_path = f"{data_dir}/Original/test/labels/{image_name}".split(".")[
                0] + ".txt"
            f = pd.read_csv(label_path, sep=" ", header=None)
            target_class_ids = f.iloc[:, 0].values.tolist()
            target_bboxes = np.array(f.drop(f.columns[0], axis=1).values.tolist())        
            gt_img = Image.fromarray(best_model.predict(image_dir, iou=0.7, conf=0.5, nms_top_k=1000, max_predictions=300).draw(
                target_bboxes_format='normalized_cxcywh', target_bboxes=target_bboxes, target_class_ids=target_class_ids, class_names=CLASSES))
            gt_img.save(f'{destination_path}/{csv_files}/{model}/{image_name}.jpg')