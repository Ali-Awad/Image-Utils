"""
Created on Thu Sep  7 00:36:54 2023
@author: aawad
#Please make sure the vertical axes of the images and labels matches
#the selected images have to correspond to the split in the original folder only and not necessarily to the splits of other models
#Please place the labels inside the 'labels' folder in the root directory. the labels must have the same vertical resolution as the images.
"""
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
import cv2
root_dir = 'C:/Users/aawad/Desktop/Enhanced_Splits/CUPDD_Q-index_no_outliers' #RUOD #CUPDD
extension = r'*.jpg'
save_dir = r"C:\Users\aawad\Desktop"

dataset = os.path.basename(root_dir)
label_folder = r"Labels"



def combine_images(columns, space, images):
    rows = len(images) // columns
    if len(images) % columns:
        rows += 1
    width_max = max([cv2.imread(image).shape[1] for image in images])
    height_max = max([cv2.imread(image).shape[0] for image in images])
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
    return background
models = ["Original", "ACDC","TEBCF", "BayesianRetinex", "PCDE", "ICSP", "AutoEnhancer", "Semi_UIR", "USUIR", "TUDA"]
test_path = ["lowQ", "midQ", "highQ"]
#figure = {i:[]for i in range(1, len(test_path))}
figure = {q:[]for q in test_path}

selectedL = ['17_7_6012.jpg', '14_5_3.jpg', '15_3_696.jpg', '15_3_1501.jpg', '18_4_2129.jpg'] #CUPDD_lowQ
selectedM = ["11_3_2625.jpg", "15_1_2970.jpg", "17_11_1594.jpg", "17_11_4314.jpg", "18_1_6428.jpg"] #CUPDD_midQ
selectedH = ['11_4_350.jpg', '14_4_946.jpg','14_4_1108.jpg','17_11_1152.jpg', '18_1_5159.jpg'] #CUPDD_highQ

#selectedL = ['013349.jpg', '001817.jpg', '001350.jpg', '013235.jpg', '013779.jpg'] #RUOD_lowQ
#selectedM = ['002802.jpg', '010937.jpg', '013990.jpg', '009977.jpg', '004995.jpg'] #RUOD_midQ
#selectedH = ['010153.jpg', '011303.jpg', '006475.jpg', '006429.jpg', '006387.jpg'] #RUOD_highQ
selected_all = {"lowQ": selectedL, "midQ": selectedM, "highQ": selectedH}
for quality_Set in test_path:
    selected = selected_all[quality_Set]
    images_dir = []
    for image in selected:
        for model in models:
            if model == "Original":
                images_dir.append(glob.glob(f'{root_dir}/{model}/{quality_Set}/{image}', recursive=True)[0])
            else:        
                images_dir.append(glob.glob(f'{root_dir}/{model}/**/{image}', recursive=True)[0])
    images = combine_images(columns=10, space=20, images = images_dir)
    images_dir = []
    for model in models: 
        images_dir.append(glob.glob(f'{root_dir}/{label_folder}/{model}.jpg', recursive=True)[0])
    labels = combine_images(columns=10, space=20, images = images_dir)
    quality = Image.open(f'{root_dir}/{label_folder}/{quality_Set}.jpg')
    quality = quality.convert('RGBA')
    figure[quality_Set].append(np.concatenate((quality,images,labels),axis=0))
figure_all = [];
for quality_Set in test_path:
    figure_all.append(figure[quality_Set])
figure_all = np.concatenate((figure_all[0],figure_all[1],figure_all[2]),axis=1)[0]
#Save without a cmap, to preserve the ones you saved earlier
plt.imsave(f'{save_dir}/{dataset}_all.png',figure_all,cmap=None)