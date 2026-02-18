# -*- coding: utf-8 -*-
"""
Created on Sat Mar 23 12:36:08 2024

@author: learn
"""

import numpy as np
from skimage.util.shape import view_as_windows
import cv2

window_shape = (50, 50)
image_path = r'C:\Users\learn\OneDrive\Desktop\slices\x.png'
img = cv2.imread(image_path)

b = view_as_windows(img, window_shape)

s = (100, 100)
x = np.zeros(s)

cv2.imwrite(r'C:\Users\learn\OneDrive\Desktop\slices\y.png', img)

