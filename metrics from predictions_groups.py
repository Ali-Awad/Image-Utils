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

#csv_files = ['images_ge', 'images_lesser'] #'images_ge' images_lesser
csv_files = ['images_ge_mAP50', 'images_lesser_mAP50']#,'images_ge_mAP50' images_lesser_mAP50
conf = 0.5
iou = 0.7

with open(fr'{save_dir}/All_predictions.pickle', 'rb') as f:
    All_predictions = pickle.load(f)
with open(fr'{save_dir}/ALL_gt.pickle', 'rb') as f:
    ALL_gt = pickle.load(f)

#find an index in a series:
#b = (image_names == x)
#image_names.index[b]
models.remove("Original")
change = False
df_list = []
for csv in csv_files:
    df_eval = pd.DataFrame(index = models, columns = ['TP', 'FP', 'FN', 'Pr', 'Rc', 'mAP'])
    source_csv= rf'C:\Users\aawad\Desktop\Detecction Enhancement Corrolation\reg\overlap\{csv}.csv'
    df_images = pd.read_csv(f'{source_csv}', dtype=str)#
    for model in models:
        mAP = []
        FP = []
        FN = []
        TP = []
        Pr = []
        Rc = []
        listofmodels = [model]
        if change == True:
            listofmodels = [model, "Original"]
        for modelvsOrg in listofmodels:
            if modelvsOrg == "Original":
                keys_dir = fr'C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\RUOD_Files\Original\test\images'
                image_names = keys_dir + '\\' + df_images[f'{model}'].dropna()
            else:
                keys_dir = fr'C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\RUOD_Files\{modelvsOrg}\test\images'
                image_names = keys_dir + '\\' + df_images[f'{modelvsOrg}'].dropna()
            filtered_dict_pred = {key: All_predictions[f'{modelvsOrg}'][key] for key in image_names}
            filtered_dict_gt = {key: ALL_gt[f'{modelvsOrg}'][key] for key in image_names}
            
            predictions = [value for value in filtered_dict_pred.values()]
            targets = [value for value in filtered_dict_gt.values()]
            
            mAP.append(sv.MeanAveragePrecision.from_detections(
                predictions=predictions,
                targets=targets,
            ).map50)
            
            confusion_matrix = sv.ConfusionMatrix.from_detections(
            conf_threshold = conf,
            iou_threshold = iou,
            predictions=predictions,
            targets=targets,
            classes=classes
        )
            #sv.ConfusionMatrix.plot(confusion_matrix.matrix, classes = classes, title = model)
            TP.append(confusion_matrix.matrix.diagonal().sum())
            FP.append(confusion_matrix.matrix[10,:].sum())
            FN.append(confusion_matrix.matrix[:,10].sum())
            Pr.append(np.sum(TP[-1] / (TP[-1] + FP[-1]))) #[-1] to get the latest item in the TP, FP lists
            Rc.append(np.sum(TP[-1] / (TP[-1] + FN[-1])))
        if change == True:
            df_eval.loc[model]['mAP'] = mAP[0] - mAP[1]
            df_eval.loc[model]['TP'] = TP[0] - TP[1]
            df_eval.loc[model]['FP'] = FP[0] - FP[1]
            df_eval.loc[model]['FN'] = FN[0] - FN[1]
            df_eval.loc[model]['Pr'] = Pr[0] - Pr[1]
            df_eval.loc[model]['Rc'] = Rc[0] - Rc[1]
        else:
            df_eval.loc[model]['mAP'] = mAP[0]
            df_eval.loc[model]['TP'] = TP[0]
            df_eval.loc[model]['FP'] = FP[0]
            df_eval.loc[model]['FN'] = FN[0]
            df_eval.loc[model]['Pr'] = Pr[0]
            df_eval.loc[model]['Rc'] = Rc[0]
    df_eval = df_eval.astype(float) 
    df_list.append(df_eval)
    #pred = np.vstack((predictions[image_name].xyxy.T, predictions[image_name].class_id, predictions[image_name].confidence)).T
    #targ = np.vstack((ds.annotations[image_name].xyxy.T, ds.annotations[image_name].class_id)).T
results = pd.concat([df_list[0], df_list[1]]).sort_index(kind='merge')  
results_sorted = results.loc[models].round(2)