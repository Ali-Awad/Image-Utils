# -*- coding: utf-8 -*-
"""
Created on Tue Oct  3 21:47:50 2023

@author: aawad
"""


import os
import moviepy.video.io.ImageSequenceClip
import glob
from natsort import natsorted
image_folder='C:/Users/aawad/Desktop/demo-tebcf'
fps=30

#image_files = [os.path.join(image_folder,img)
#               for img in os.listdir(image_folder)
#               if img.endswith(".jpg")]
image_files = natsorted(glob.glob(os.path.join(image_folder,"*.jpg"))) #assuming jpg
clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(image_files, fps=fps)
clip.write_videofile('C:/Users/aawad/Desktop/Enhanced/1.mp4')