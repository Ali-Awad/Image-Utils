# -*- coding: utf-8 -*-
"""
Created on Tue May 28 12:23:04 2024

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
import os
from PIL import Image

#you have to put this file in Yolo root folder

MODEL_ARCH = 'yolo_nas_l'
BATCH_SIZE = 16
NUM_WORKERS = 0
modelx = ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
image_path = r"C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\Enhanced_RUOD_yolo\ACDC\test\images\000001\000001.jpg".replace("\\","/")

def infer_image(image_path, gt=False):
    model = [model for model in modelx if model in image_path][0]
    if "RUOD" in image_path:
        dataset = "RUOD"
        classes = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]
    else:
        dataset = "Ours"
        classes = ["Bushy", "Leafy", "Tapey"]
        
    ds = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{os.path.dirname(image_path)}",
        annotations_directory_path=f"{os.path.dirname(image_path)}".replace("images", "labels"),
        data_yaml_path=f"./data/Enhanced_{dataset}_yolo/{model}/data.yaml",
        force_masks=False
    )
    
    best_model = models.get(
        MODEL_ARCH,
        num_classes=len(classes),
        checkpoint_path=f"./checkpoints/Enhanced_{dataset}_yolo/{model}/ckpt_best.pth"
        )
    
    conf_thres = 0.1
    predictions = {}
    
    for image_name, image in ds.images.items():
    
        image = np.float32(image)
        result = best_model.predict(image, iou=0.7, conf=conf_thres)
        detections = sv.Detections(
            xyxy=result.prediction.bboxes_xyxy,
            confidence=result.prediction.confidence,
            class_id=result.prediction.labels.astype(int)
        )
        predictions[image_name] = detections
        
    
    keys = list(ds.images.keys())

    
    images = []
    titles = []
    
    for key in keys:
        box_annotator = sv.BoxAnnotator(
         #color=sv.ColorPalette.default().by_idx(classes),
         thickness=1,
         text_color=sv.Color.WHITE,
         text_scale=1,
         text_thickness=1,
         text_padding=1,
         )
        labels = [f"{result.class_names[class_id]}" for _, _, _, class_id, _, _ in ds.annotations[key]]
        frame_with_annotations = box_annotator.annotate(
            scene=ds.images[key].copy(),
            detections=ds.annotations[key],
            labels=labels
        )
        images.append(frame_with_annotations)
        titles.append('annotations')
        labels = [
            f"{result.class_names[class_id]} {confidence:0.2f}"
            for _, _, confidence, class_id,_, _ in predictions[key]]
     
        frame_with_predictions = box_annotator.annotate(
            scene=ds.images[key].copy(),
            detections=predictions[key],
            labels=labels
        )
        images.append(frame_with_predictions)
        titles.append('predictions')
        #sv.plot_image(frame_with_predictions, (8,6))
        #Path(f"{data_dir}/{model}/selected").mkdir(parents=True, exist_ok=True)
        #cv2.imwrite(f"{data_dir}/{model}/selected/{key}",frame_with_predictions)
        
        #if model == 'Original':
            #Path(f"{data_dir}/{model}/selected/gt").mkdir(parents=True, exist_ok=True)
            #cv2.imwrite(f"{data_dir}/{model}/selected/gt/{key}",frame_with_annotations)
            
        return Image.fromarray(frame_with_annotations, mode='RGB') if gt else Image.fromarray(frame_with_predictions, mode='RGB')
if __name__=="__main__": 
    infer_image(image_path) 
  