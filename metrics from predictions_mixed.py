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
classes = ["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]
save_dir = r"C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\Combined enhancement".replace("\\", "/")

#csv_files = 'images_ge'#,'images_ge' images_lesser
csv_files = 'images_ge_mAP50'#,'images_ge_mAP50' images_lesser_mAP50
source_csv= rf'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\{csv_files}.csv'
df_images_ge = pd.read_csv(f'{source_csv}', dtype=str) #
csv_files = 'images_lesser_mAP50'#,'images_ge_mAP50' images_lesser_mAP50
source_csv= rf'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\{csv_files}.csv'
df_images_l = pd.read_csv(f'{source_csv}', dtype=str) #

conf = 0.5
iou = 0.7

with open(fr'{save_dir}/All_predictions.pickle', 'rb') as f:
    All_predictions = pickle.load(f)
with open(fr'{save_dir}/ALL_gt.pickle', 'rb') as f:
    ALL_gt = pickle.load(f)

df_eval = pd.DataFrame(index = models, columns = ['size', 'TP', 'FP', 'FN', 'Pr', 'Rc', 'mAP'])

for model in models:
    
    if model == 'Original':
        predictions = [value for value in All_predictions[f'{model}'].values()]
        targets = [value for value in ALL_gt[f'{model}'].values()]
    else:
        keys_dir_org = fr'C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\RUOD_Files\Original\test\images'
        image_names_org = keys_dir_org + '\\' + df_images_l[f'{model}'].dropna()
        filtered_dict_pred = {key: All_predictions['Original'][key] for key in image_names_org}
        filtered_dict_gt = {key: ALL_gt['Original'][key] for key in image_names_org}
        predictions_org = [value for value in filtered_dict_pred.values()]
        targets_org = [value for value in filtered_dict_gt.values()]
    
        keys_dir = fr'C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\RUOD_Files\{model}\test\images'
        image_names = keys_dir + '\\' + df_images_ge[f'{model}'].dropna()     
        filtered_dict_pred = {key: All_predictions[f'{model}'][key] for key in image_names}
        filtered_dict_gt = {key: ALL_gt[f'{model}'][key] for key in image_names}
        predictions = [value for value in filtered_dict_pred.values()]
        targets = [value for value in filtered_dict_gt.values()]
        predictions.extend(predictions_org) #HERE you GO!
        targets.extend(targets_org)

    
    df_eval.loc[model]['mAP'] = sv.MeanAveragePrecision.from_detections(
        predictions=predictions,
        targets=targets,
    ).map50
    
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
    if model != 'Original':
        x = df_images_ge[f'{model}'].dropna()
        df_eval.loc[model]['size'] = f'{int(round((len(x)/len(predictions)), 2) * 100)}%'

#df_eval = df_eval.astype(float) 
#pred = np.vstack((predictions[image_name].xyxy.T, predictions[image_name].class_id, predictions[image_name].confidence)).T
#targ = np.vstack((ds.annotations[image_name].xyxy.T, ds.annotations[image_name].class_id)).T

size = df_eval['size']
df_eval = df_eval.drop(['size'],  axis=1).astype(float)
df_eval = df_eval.loc[models].round(2)
df_eval_sub = df_eval.sub(df_eval.iloc[0], axis=1)
df_eval_sub['size'] = size
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    