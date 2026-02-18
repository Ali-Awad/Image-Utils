# -*- coding: utf-8 -*-
"""
Created on Wed Sep 18 11:24:42 2024

@author: aawad
"""

#this code resizes images only if they have 3000 hight resolution!!
from PIL import Image
import glob
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

########################################################
#Parallel functionality still not working!
########################################################
workers = 36

w = 4096
h = 3000
Quality = 90# max shouldn't go beyond 95%
file_extension = '*g' #jpeg and png

source_path = r"C:\Users\aawad\Desktop\Models Implemented\autoEnhancer-main\data\Inp\images".replace('\\', '/')
models = ['AutoEnh']

sizes = []

def image_Resize(image):
    model = image.split('/')[-2]
    basename = os.path.basename(image)
    image_name= os.path.splitext(basename)[0]
    sizes.append(Image.open(image).size)
        
def main():
    for model in models:
        #os.mkdir(f"{output_path}/{model}")
        image_list = glob.glob(f'{source_path}/{model}/*.{file_extension}')
        image_list = [name.replace('\\', '/') for name in image_list]
        with ProcessPoolExecutor(workers) as executor:
            for image in tqdm(image_list):
                image_Resize(image)
                #executor.submit(image_Resize, image)
        
if __name__ == '__main__':
    main()
    df = pd.DataFrame(sizes)
    y = df.value_counts().to_frame().reset_index()
    y["%"] = round((y["count"]/len(sizes)), 2) * 100
    y.to_csv(f'{source_path}/all.csv', index=False)