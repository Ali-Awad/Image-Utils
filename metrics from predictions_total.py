# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 08:41:13 2024

@author: aawad
"""

import pandas as pd
from tqdm import tqdm
import pickle
import supervision as sv
import os
import numpy as np

models = ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
#models = ["Original"]
classes = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]

#classes = ["corals", "cuttlefish", "diver", "echinus", "fish", "holothurian", "jellyfish", "scallop", "starfish", "turtle"]
save_dir = "./old_pickles"

#csv_files = 'images_ge'#,'images_ge' images_lesser
#csv_files = 'images_ge_mAP50'#,'images_ge_mAP50' images_lesser_mAP50
source_csv= r'../reg/RUOD_mAX_mAP_auto.csv'
df_images = pd.read_csv(f'{source_csv}', dtype=str) #
image_names = df_images['filename']

conf = 0.5
iou = 0.7

with open(fr'{save_dir}/test_org_gt.pickle', 'rb') as f:#test_predictions
    All_predictions = pickle.load(f)
with open(fr'{save_dir}/test_new_gt.pickle', 'rb') as f:#test_org_gt #test_new_gt
    ALL_gt = pickle.load(f)

#find an index in a series:
#b = (image_names == x)
#image_names.index[b]

df_eval = pd.DataFrame(index = models, columns = ['TP', 'FP', 'FN', 'Pr', 'Rc', 'mAP'])
#models.remove("Original")
for model in models:
    #keys_dir = f'../Models_Implemented/yolo-nas/super-gradients/data/RUOD_Files/{model}/test/images'

    #image_keys = [key for key in All_predictions[f'{model}'].keys()]    
    #image_keys = [''.join(os.path.splitext(os.path.basename(name))) for name in image_keys]
    
    
    
    #filtered_dict_pred = {key: All_predictions[f'{model}'][key] for key in image_names}
    #filtered_dict_gt = {key: ALL_gt[f'{model}'][key] for key in image_names}
    keys_dir = fr"C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\RUOD_Files\{model}\test\images"
    #keys_dir = f'../Models_Implemented/yolo-nas/super-gradients/data/RUOD_Files/{model}/test/images'
    predictions = []
    targets = []
    bboxes_count = 0
    
    for image_name in image_names:
        NoBboxes = len(ALL_gt['Original'][image_name].xyxy)
        if  NoBboxes <= 10000:
            targets.append(ALL_gt['Original'][image_name])
            
            pred_image_name = keys_dir + '\\' + image_name
            predictions.append(All_predictions[f'{model}'][pred_image_name])
            
            #All_predictions[f'{model}'][image_name].confidence = [1] * len(All_predictions[f'{model}'][image_name].xyxy)
            #predictions.append(All_predictions[f'{model}'][image_name])
            bboxes_count = bboxes_count + NoBboxes

    
    #predictions = [value for value in All_predictions[f'{model}'].values()] ##THIS IS SUPER BAD!!!!!
    #targets = [value for value in ALL_gt['Original'].values()] #THIS IS EXTREMELY BAD! NO ALIGNED
    
    df_eval.loc[model]['mAP'] = sv.MeanAveragePrecision.from_detections(
        predictions=predictions,
        targets=targets,
    ).map50 #map50_95 map50
    
    confusion_matrix = sv.ConfusionMatrix.from_detections(
    conf_threshold = conf,
    iou_threshold = iou,
    predictions=predictions,
    targets=targets,
    classes=classes
)
    #sv.ConfusionMatrix.plot(confusion_matrix.matrix, classes = classes, title = model)
    df_eval.loc[model]['TP'] = confusion_matrix.matrix.diagonal().sum()
    df_eval.loc[model]['FP'] = confusion_matrix.matrix[10,:].sum()
    df_eval.loc[model]['FN'] = confusion_matrix.matrix[:,10].sum()
    df_eval.loc[model]['Pr'] = np.sum(df_eval.loc[model]['TP'] / (df_eval.loc[model]['TP'] + df_eval.loc[model]['FP']))
    df_eval.loc[model]['Rc'] = np.sum(df_eval.loc[model]['TP'] / (df_eval.loc[model]['TP'] + df_eval.loc[model]['FN']))
    #pred = np.vstack((predictions[image_name].xyxy.T, predictions[image_name].class_id, predictions[image_name].confidence)).T
    #targ = np.vstack((ds.annotations[image_name].xyxy.T, ds.annotations[image_name].class_id)).T
    
df_eval = df_eval.astype(float) 
df_eval = df_eval.round(2)
df_eval_sub = df_eval.sub(df_eval.iloc[0], axis=1)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    