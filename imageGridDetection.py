# -*- coding: utf-8 -*-
"""
Created on Thu Sep  7 00:36:54 2023

@author: aawad
#Please make sure the vertical axes of the images and labels matches
"""
from PIL import Image
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

#root_dir = r"C:\Users\aawad\Desktop\yolo-nas\super-gradients\data\Enhanced_Ours_yolo"
root_dir = r"C:\Users\aawad\Desktop\yolo-nas\super-gradients\data\Enhanced_RUOD_yolo"
extension = r'*.jpg'
#save_dir = r"C:\Users\aawad\Desktop\CUPDD.png"
save_dir = r"C:\Users\aawad\Desktop\RUOD.png"
test_path = r"selected"
ground_truth_folder = r"gt"
label_folder = r"Labels"
#selected = ["11_2_141.jpg", "14_2_1537.jpg", "17_4_618.jpg", "18_2_1112.jpg", "18_1_5503.jpg"] #CUPDD
selected = ["000106.jpg", "003145.jpg", "013948.jpg", "010582.jpg", "003852.jpg"] #RUOD

def combine_images(columns, space, images):
    rows = len(images) // columns
    if len(images) % columns:
        rows += 1
    width_max = max([Image.open(image).width for image in images])
    height_max = max([Image.open(image).height for image in images])
    background_width = width_max*columns + (space*columns)-space
    background_height = height_max*rows + (space*rows)-space
    background = Image.new('RGBA', (background_width, background_height), (255, 255, 255, 255))
    x = 0
    y = 0
    for i, image in enumerate(images):
        img = Image.open(image)
        x_offset = int((width_max-img.width)/2)
        y_offset = int((height_max-img.height)/2)
        background.paste(img, (x+x_offset, y+y_offset))
        x += width_max + space
        if (i+1) % columns == 0:
            y += height_max + space
            x = 0
    #background.save(save_dir)
    return background

models = ["GT", "Original", "ACDC","TEBCF", "BayesianRetinex", "PCDE", "ICSP", "AutoEnhancer", "Semi_UIR", "USUIR", "TUDA"]
images_dir = []
for model in models:
    model_path = os.path.join(root_dir, model, test_path)
    #images_dir.append( os.path.join(root_dir, label_folder, f"{model}.jpg"))
    for image in selected:
        images_dir.append( os.path.join(root_dir, model, test_path, image))

images = combine_images(columns=5, space=20, images = images_dir)
#images = cv2.imread(save_dir)
save_dir = r"C:\Users\aawad\Desktop\labels.jpg"
images_dir = []
for model in models:
    model_path = os.path.join(root_dir, model, test_path)
    images_dir.append( os.path.join(root_dir, label_folder, f"{model}.jpg"))
labels = combine_images(columns=1, space=20, images = images_dir)

figure=np.concatenate((labels,images),axis=1)

# Save without a cmap, to preserve the ones you saved earlier
plt.imsave('RUOD.png',figure,cmap=None)
#figure = cv2.hconcat([images, labels])
#figure.save(save_dir)