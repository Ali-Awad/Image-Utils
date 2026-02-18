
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
import pickle

#SUPERVISION DOES NOT LOAD A MATCHING IMAGE AND IMAGE_NAME 
models_names = ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
dataset = "RUOD"
DATA_DIRS = [f"../Models_Implemented/yolo-nas/super-gradients/data/{dataset}_Files"]
CHECKPOINT_DIR = "../Models_Implemented/yolo-nas/super-gradients/checkpoints"
save_dir = "./"
MODEL_ARCH = 'yolo_nas_l'
BATCH_SIZE = 16
NUM_WORKERS = 0
extension = '.jpg'
conf = 0.5 #confidence
iou = 0.7

anno = "newAnno_dropEchinus_map_10classes" #oldAnno

CLASS = {}
#CLASS[DATA_DIRS[0]] = ["Bushy", "Leafy", "Tapey"]
CLASS[DATA_DIRS[0]] = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]
#if anno == "newAnno_dropEchinus":
#    CLASS[DATA_DIRS[0]] = ["corals", "cuttlefish", "diver", "echinus", "fish", "holothurian", "jellyfish", "scallop", "starfish", "turtle"]

#setup_device(device= 'cuda', multi_gpu='DDP', num_gpus=2)
setup_device(device= 'cuda')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

All_predictions = {}
ALL_gt = {}
for data_dir in DATA_DIRS:
    CLASSES = CLASS[data_dir]
    for model in models_names:
        experiment = Path(data_dir).stem
        EXPERIMENT_NAME = f"{dataset}/{model}"
        print(data_dir, EXPERIMENT_NAME)
        LOCATION = os.path.join(data_dir, model)

        ds = sv.DetectionDataset.from_yolo(
            images_directory_path=f"{LOCATION}/test/images",
            annotations_directory_path=f"{LOCATION}/test/labels",
            data_yaml_path=f"{LOCATION}/data.yaml",
            force_masks=False
        )

        best_model = models.get(
            MODEL_ARCH,
            num_classes=len(CLASSES),
            #checkpoint_path=f"{CHECKPOINT_DIR}/Enhanced_SISR/Original/ckpt_best.pth")
            checkpoint_path=f"{CHECKPOINT_DIR}/{EXPERIMENT_NAME}/ckpt_best.pth").cuda()
        
        predictions = {}
        gt = {}
        for image_name in tqdm(ds.image_paths):
            
            base_image_name = os.path.splitext(os.path.basename(image_name))[0]+extension
            
            #if image_name in selected:
            #image = np.float32(image) # * 255).astype(np.uint8)
            result = best_model.predict(image_name, iou=iou, conf=conf, nms_top_k=1000, max_predictions=300)[0]
            detections = sv.Detections(
                xyxy=result.prediction.bboxes_xyxy,
                confidence=result.prediction.confidence,
                class_id=result.prediction.labels.astype(int)
            )
            gt_per_image = sv.Detections(
                xyxy=ds.annotations[image_name].xyxy,
                class_id= ds.annotations[image_name].class_id
            )
            predictions[image_name] = detections
            gt[image_name] = gt_per_image
        All_predictions[model] = predictions      
        ALL_gt[model] = gt
        
with open(fr'{save_dir}/test_{anno}_predictions.pickle', 'wb') as handle:
    pickle.dump(All_predictions, handle, protocol=pickle.HIGHEST_PROTOCOL)
with open(fr'{save_dir}/test_{anno}_gt.pickle', 'wb') as handle:
    pickle.dump(ALL_gt, handle, protocol=pickle.HIGHEST_PROTOCOL)
"""    
with open(fr'{save_dir}/All_predictions.pickle', 'rb') as f:
    All_predictions = pickle.load(f)
with open(fr'{save_dir}/ALL_gt.pickle', 'rb') as f:
    ALL_gt = pickle.load(f)
"""
