# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 19:04:43 2024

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


for count in range(1,100):
    mAP_CSV_dir = r"C:\Users\aawad\Desktop\Detecction Enhancement Corrolation".replace(
        '\\', '/')
    # cmap = cmr.get_sub_cmap('hsv', 0.2, 0.8)
    
    root_dir = r'C:\Users\aawad\Desktop\IEEE Trans Sets'.replace(
        "\\", "/")  # RUOD #CUPDD
    Qindex_CSV_dir = r'C:\Users\aawad\Desktop\IEEE Trans Sets\Q-index'.replace(
        "\\", "/")
    extension = r'jpg'
    save_dir = r"C:\Users\aawad\Desktop\Detecction Enhancement Corrolation".replace(
        "\\", "/")
    model_rand_images = "Original"
    dataset = "CUPDD"  # RUOD #CUPDD
    
    
    ########################################################################################################################
    # to filter out non testing images later
    testing_images_dir = r"C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\data\Enhanced_Ours_yolo - Copy\Original\test\images".replace(
        "\\", "/")
    test_images_paths = glob.glob(
        rf'{testing_images_dir}/*.{extension}', recursive=True)
    test_img_names = [os.path.basename(name) for name in test_images_paths]
    ##########################################################################################################################
    
    pretrained_checkpoint = r"C:\Users\aawad\Desktop\Models Implemented\yolo-nas\super-gradients\checkpoints".replace(
        "\\", "/")
    
    Q_step = 0.1
    Q_bins = np.arange(0, Q_step+1, Q_step)
    n_samples = 9
    
    #classes = ["holothurian", "echinus", "scallop", "starfish",
    #           "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]
    classes = ["Bushy", "Leafy", "Tapey"]
    models = ["Original", "ACDC", "TEBCF", "BayesRet", "PCDE",
              "ICSP", "AutoEnh", "Semi-UIR", "USUIR", "TUDA"]
    extracted_field_Qindex = 'Q-index'
    extracted_field_mAP = 'mAP'
    index_field = 'images'
    
    # cmap = mpl.colormaps['hsv']
    cmap = cmr.get_sub_cmap('gist_rainbow', 0.05, 0.35)
    
    df_metric = pd.DataFrame()
    df_Q_all = pd.DataFrame()
    images = []
    labels = []
    legends = []
    
    
    for model in models:
        df_model = pd.read_csv(
            f'{mAP_CSV_dir}/{dataset}_conf0.5/{model}_mAP.csv', dtype=str)
        df_metric[f'{model}'] = df_model[f'{extracted_field_mAP}'.split(' ')[0]]
        df_Q = pd.read_csv(f'{Qindex_CSV_dir}/{dataset}/{model}.csv', index_col=0)
        df_Q_all[f'{model}'] = df_Q[f'{extracted_field_Qindex}'.split(' ')[
            0]].round(2)
    
    ##################################################################################################################
    # post processing to add the index field with the propoer prefix and convert other columns to the right data type
    # because I saved those CSV wrong
    df_metric[index_field] = df_model[index_field]
    df_metric[index_field] = df_metric[index_field] + '.jpg'
    df_metric.set_index(index_field, inplace=True)
    df_metric = df_metric.astype(float)
    ###################################################################################################################
    
    df_Q_all = df_Q_all.loc[test_img_names]
    
    df_max = pd.DataFrame(index=df_metric.index)
    df_max['Max mAP'] = df_metric.max(axis=1)
    df_max['Model'] = df_metric.idxmax(axis=1)
    
    Q_values = []
    for i in range(len(df_Q_all)):
        Q_values.append(df_Q_all[df_max["Model"].iloc[i]].iloc[i])
    df_max["Q-index"] = Q_values
    df_max_map_index = df_max[df_max["Model"] != "Original"]
    
    df_max_map_index["bucket"] = pd.cut(df_max_map_index["Q-index"], Q_bins)
    df_max_map_index["bucket"] = df_max_map_index["bucket"].apply(
        lambda x: (x.right))  # deal with pandas interval datatype
    df_max_map_index["bucket"] = df_max_map_index["bucket"].astype(float)
    
    selected_mAP_Q = df_max_map_index.groupby('bucket', group_keys=False).apply(
        lambda x: x.sample(1))  # sample unique values based on 'bucket' column
    selected_mAP_Q = selected_mAP_Q.sort_values('Q-index', ascending=True)
    
    bins = selected_mAP_Q["bucket"]
    selected_mAP_Q = selected_mAP_Q.drop("bucket", axis=1)
    
    
    df_Q_all["bucket"] = pd.cut(df_Q_all[f"{model_rand_images}"], Q_bins)
    df_Q_all["bucket"] = df_Q_all["bucket"].apply(
        lambda x: (x.right))  # deal with pandas interval datatype
    df_Q_all["bucket"] = df_Q_all["bucket"].astype(float)
    
    # get the Q-index indecies that match the indecies in the mAP dataframe
    df_Q_all = df_Q_all[df_Q_all.index.isin(df_max_map_index.index)]
    
    # selected = df_Q_all.drop_duplicates("bucket").sample(n=n_samples)#, replace=True) #pick random samples
    selected = df_Q_all.groupby('bucket', group_keys=False).apply(
        lambda x: x.sample(1))  # sample unique values based on 'bucket' column
    selected = selected.sort_values('Original', ascending=True)
    
    bins = selected["bucket"]
    selected = selected.drop("bucket", axis=1)
    
    
    # selected = selected.apply(lambda x: '{:,.2f}'.format(x))
    # selected_melt = selected.melt()
    # selected_melt = selected_melt.reindex(selected_melt['variable'].map(dict(zip(models, range(len(models))))).sort_values().index) #reorder based on models var
    
    for model in tqdm(models):
        nas = mod.get(Models.YOLO_NAS_L,
                      checkpoint_path=f"{pretrained_checkpoint}/{dataset}/{model}/ckpt_best.pth", num_classes=len(classes)).cuda()
    
        if model == False:  # "Original":
            images.append(generate_label(["GT"], label_size=(
                600, 200), fontSize=130, rotation=90)[0])
            for image in selected.index:
                # 000094
                label_path = f"{root_dir}/{dataset}/{model}/{image}".split(".")[
                    0] + ".txt"
                # with open(label_path, 'r') as file:
                # lines = file.readlines()
                # data_array = [line.strip().split(' ') for line in lines]
                f = pd.read_csv(label_path, sep=" ", header=None)
                target_class_ids = f.iloc[:, 0].values.tolist()
                target_bboxes = np.array(
                    f.drop(f.columns[0], axis=1).values.tolist())
                gt_img = Image.fromarray(nas.predict(f"{root_dir}/{dataset}/{model}/{image}").draw(
                    target_bboxes_format='normalized_cxcywh', target_bboxes=target_bboxes, target_class_ids=target_class_ids))
                images.append(gt_img)
        images.append(generate_label([model], label_size=(
            600, 200), fontSize=130, rotation=90)[0])
        for image in selected.index:
            # 000094
            label_path = f"{root_dir}/{dataset}/Original/{image}".split(".")[
                0] + ".txt"
    
            f = pd.read_csv(label_path, sep=" ", header=None)
            target_class_ids = f.iloc[:, 0].values.tolist()
            target_bboxes = np.array(f.drop(f.columns[0], axis=1).values.tolist())
            infered_img = Image.fromarray(nas.predict(f"{root_dir}/{dataset}/{model}/{image}", iou=0.7, conf=0.5, nms_top_k=1000, max_predictions=300).draw(
                target_bboxes_format='normalized_cxcywh', target_bboxes=target_bboxes, target_class_ids=target_class_ids, class_names=classes))  # box_thickness=2, max_predictions, nms_top_k
            images.append(infered_img)
            # images.append(Image.open(f"{root_dir}/{dataset}/{model}/{image}"))
        images.append(generate_label([""], label_size=(
            130, 200), fontSize=130, rotation=90)[0])  # empty filler before the label
        for image in selected.index:
    
            Qvalue = selected.loc[image][model]
            color = cmap(Qvalue)
            colorHex = mpl.colors.rgb2hex(color, keep_alpha=True)
            Qvalue = str(Qvalue)
            if len(Qvalue.split(".")[1]) < 2:
                Qvalue = Qvalue + "0"
            images.append(generate_label([image], label_size=(
                800, 130), fontSize=100, background=colorHex, offset=-20)[0])
        if model == "Original":
            images.append(generate_label([""], label_size=(
                130, 200), fontSize=130, rotation=90)[0])  # empty filler before the label
            for image in selected.index:
                images.append(generate_label(
                    ["--------------------------------"], label_size=(800, 130), fontSize=100, offset=-50)[0])
    
    
    # w, h = images[0].size
    
    # titles  = generate_label(models, label_size = (800, 200), fontSize = 150)
    # images[:0]=titles
    
    # legends.append(generate_label(["Legend\nQ-index"], label_size = (800, 400), fontSize= 100)[0])
    # for binn in reversed(bins):
    #    color = cmap(binn)
    #    colorHex = mpl.colors.rgb2hex(color, keep_alpha=True)
    #    legends.append(generate_label([f"{binn}"], label_size = (800, 400), color = colorHex, fontSize= 100, line = True, text_offset=60)[0])
    
    legend_label = generate_label(
        ["Q-index"], label_size=(500, 200), fontSize=125, offset=-50)[0]
    legend_cbar = colbar(size=(2000, 200))
    legends = get_concat_h(legend_label, legend_cbar)
    
    
    # images.extend(legends)
    
    figure = combine_images(columns=len(selected)+1, space=10, images=images) #+1 for the label
    
    figure = get_concat_v(legends, figure, space=100)
    # figure = np.asarray()
    # for image, label in zip(images, labels):
    #    figure = combine_images(columns=10, space=10, images = [figure, image, label])
    
    
    figure = np.asarray(figure)
    # Save without a cmap, to preserve the ones you saved earlier
    plt.imsave(f'{save_dir}/{dataset}_{count}.jpeg', figure, cmap=None, format='jpeg')
