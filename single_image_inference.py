# -*- coding: utf-8 -*-
"""
Created on Tue Jun 18 19:54:46 2024

@author: aawad
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
import glob
import os
import random
from PIL import Image, ImageDraw, ImageFont
import cv2
from super_gradients import setup_device
from combine_img import *
from generate_labels import generate_label
import cmasher as cmr
from super_gradients.common.object_names import Models
from super_gradients.training import models as mod
from colorbar import colbar
from tqdm import tqdm


mAP_CSV_dir = r"C:\Users\aawad\Desktop\Detecction Enhancement Corrolation".replace('\\', '/')
#cmap = cmr.get_sub_cmap('hsv', 0.2, 0.8)

root_dir = r'C:\Users\aawad\Desktop\IEEE Trans Sets'.replace("\\","/") #RUOD #CUPDD
Qindex_CSV_dir = r'C:\Users\aawad\Desktop\IEEE Trans Sets\Q-index'.replace("\\","/")
extension = r'jpg'
save_dir = r"C:\Users\aawad\Desktop\Detecction Enhancement Corrolation".replace("\\","/")
model_rand_images = "Original"
dataset = "RUOD"#RUOD #CUPDD




########################################################################################################################
#to filter out non testing images later
testing_images_dir = r"C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\Enhanced_RUOD_yolo - Copy\Original\test\images".replace("\\","/")
test_images_paths = glob.glob(rf'{testing_images_dir}/*.{extension}', recursive=True)
test_img_names = [os.path.basename(name) for name in test_images_paths]
##########################################################################################################################

pretrained_checkpoint = r"C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\checkpoints".replace("\\","/")

Q_step = 0.1
Q_bins = np.arange(0, Q_step+1, Q_step)
n_samples = 9

classes = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]
models = ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
extracted_field_Qindex = 'Q-index'
extracted_field_mAP = 'mAP'
index_field = 'images'

#cmap = mpl.colormaps['hsv']
cmap = cmr.get_sub_cmap('gist_rainbow', 0.05, 0.35)

df_metric = pd.DataFrame()
df_Q_all = pd.DataFrame()
images = []
labels = []
legends = []


image = '005762.jpg'

    
label_path = f"{root_dir}/{dataset}/Original/{image}".split(".")[0] +".txt"#000094
nas = mod.get(Models.YOLO_NAS_L, checkpoint_path= f"{pretrained_checkpoint}/{dataset}/Original/ckpt_best.pth", num_classes=10).cuda()

f = pd.read_csv(label_path, sep=" ", header= None)
target_class_ids = f.iloc[:, 0].values.tolist()
target_bboxes = np.array(f.drop(f.columns[0], axis=1).values.tolist())

gt_img = Image.fromarray(nas.predict(f"{root_dir}/{dataset}/Original/{image}", iou=0.7, conf=0.5, nms_top_k=1000, max_predictions = 300).draw(target_bboxes_format = 'normalized_cxcywh', target_bboxes= target_bboxes, target_class_ids= target_class_ids, class_names = classes))
images.append(gt_img)

      

nas = mod.get(Models.YOLO_NAS_L, checkpoint_path= f"{pretrained_checkpoint}/{dataset}/TEBCF/ckpt_best.pth", num_classes=10).cuda()
  
gt_img = Image.fromarray(nas.predict(f"{root_dir}/{dataset}/TEBCF/{image}", iou=0.7, conf=0.5, nms_top_k=1000, max_predictions = 300).draw(target_bboxes_format = 'normalized_cxcywh', target_bboxes= target_bboxes, target_class_ids= target_class_ids, class_names = classes))
images.append(gt_img)

images[0].show()
#images[1].show()