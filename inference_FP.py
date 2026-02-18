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

#SUPERVISION DO NOT LOAD A MATCHING IMAGE AND IMAGE_NAME 


models_names = ["BayesRet", "ICSP", "PCDE", "Semi-UIR", "TEBCF", "TUDA", "USUIR"]#["Original", "ACDC", "AutoEnh", 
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
        
        
        filenames = [os.path.splitext(os.path.basename(name))[0]+extension for name in ds.image_paths]
        #define a dataframe where results for each model will be stored
        columns = ['images'] + ['TP'] + ['FP'] + ['FN']
        df = pd.DataFrame(columns=columns)
        df['images'] = filenames
        df.set_index('images', inplace=True)
            
        for image_name in tqdm(ds.image_paths):
            
            base_image_name = os.path.splitext(os.path.basename(image_name))[0]+extension
            
            #if image_name in selected:
            #image = np.float32(image) # * 255).astype(np.uint8)
            result = best_model.predict(image_name, iou=iou, conf=conf, nms_top_k=1000, max_predictions=300)
            detections = sv.Detections(
                xyxy=result.prediction.bboxes_xyxy,
                confidence=result.prediction.confidence,
                class_id=result.prediction.labels.astype(int)
            )
            predictions[image_name] = detections   
            pred = np.vstack((predictions[image_name].xyxy.T, predictions[image_name].class_id, predictions[image_name].confidence)).T
            targ = np.vstack((ds.annotations[image_name].xyxy.T, ds.annotations[image_name].class_id)).T
            
            confusion_matrix = sv.ConfusionMatrix.evaluate_detection_batch(
            predictions=pred,
            targets=targ,
            num_classes=len(CLASSES),
            conf_threshold = conf,
            iou_threshold = iou
            )
            #gt_img = Image.fromarray(best_model.predict(image_name, iou=0.7, conf=conf, nms_top_k=1000, max_predictions=300).draw(
            #    target_bboxes_format='xyxy', target_bboxes=ds.annotations[image_name].xyxy, \
            #        target_class_ids=ds.annotations[image_name].class_id, class_names=CLASSES))
            #sv.ConfusionMatrix.plot(confusion_matrix, classes = CLASSES)
            df.loc[base_image_name]['TP'] = confusion_matrix.diagonal().sum()
            df.loc[base_image_name]['FP'] = confusion_matrix[10,:].sum()
            df.loc[base_image_name]['FN'] = confusion_matrix[:,10].sum()
        df = df.astype(int)
        df = df.reset_index()
        df.replace(np.nan, 0)
        df.to_csv(f'{save_dir}/rates/{dataset}_Conf{conf}/{model}_rates.csv', index=False)
        df = df*0 #reinitialize for next model
            
 