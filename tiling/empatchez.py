# -*- coding: utf-8 -*-
"""
Created on Sat Mar 23 15:09:18 2024

@author: learn
"""

from empatches import EMPatches
import cv2
import imgviz # just for plotting
import numpy as np
import matplotlib.pyplot as plt 
import glob


path = r'C:\Users\learn\OneDrive\Desktop\slices\slices'
extension = 'jpg'
emp = EMPatches()
img = cv2.imread(r'C:\Users\learn\OneDrive\Desktop\slices\cc.jpg')
img_patches, indices = emp.extract_patches(img, patchsize=250, stride=100)
tiled= imgviz.tile(list(map(np.uint8, img_patches)),border=(255,0,0))
#plt.figure()
#plt.imshow(tiled)

for index, image in enumerate(img_patches):
    image = image[10:240, 10:240]
    image = cv2.copyMakeBorder(src=image, top=10, bottom=10, left=10, right=10, borderType=cv2.BORDER_CONSTANT, value = 255)   
    cv2.imwrite(rf'C:\Users\learn\OneDrive\Desktop\slices\slices\{index}.jpg',image)

img_patches_mod = []
num_files = len(glob.glob (r'C:\Users\learn\OneDrive\Desktop\slices\slices\*.jpg'))

files = [path + rf'\{n}.{extension}' for n in range(num_files)]


for myFile in files:
    image = cv2.imread(myFile)
    img_patches_mod.append(image)

merged_img = emp.merge_patches(img_patches_mod, indices, mode='avg') # or
# display
plt.figure()
plt.imshow(merged_img.astype(np.uint8))

"""
n = 100
stride = 10
size: 20
k

max(0, 1 + min(k, n - size) / stride - max(0, k - size + stride) / stride)
"""