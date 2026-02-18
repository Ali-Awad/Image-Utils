# -*- coding: utf-8 -*-
"""
Created on Thu Sep 21 22:23:23 2023

@author: aawad
"""

from PIL import Image, ImageDraw, ImageFont
width = 8180#800
height = 300

text_offset = 30

#labels= ["Original", "ACDC","TEBCF", "BayesRet", "PCDE", "ICSP", "AutoEnh", "Semi UIR", "USUIR", "TUDA"]
#save_names = ["Original", "ACDC","TEBCF", "BayesianRetinex", "PCDE", "ICSP", "AutoEnhancer", "Semi_UIR", "USUIR", "TUDA"]

labels = ["Low Quality (Q-index* < 0.33)", "Medium Quality (0.33 < Q-index* < 0.66)", "High Quality (Q-index* > 0.66)"]
save_names = ["lowQ", "midQ", "highQ"]
i = 0

for label in labels:
    font = ImageFont.truetype("arial.ttf", size=150)
    img = Image.new('RGB', (width, height), color='white')
    
    imgDraw = ImageDraw.Draw(img)
    
    textWidth, textHeight = imgDraw.textsize(label, font=font)
    xText = (width - textWidth) / 2
    yText = ((height - textHeight) / 2) + text_offset #to shift the text up and down

    imgDraw.line((0,0, 8189,0), fill=(100, 100, 100), width=20) #please comment this when generating titles (lowQ, etc)
    imgDraw.text((xText, yText), label, font=font, fill=(0, 0, 0))
    
    
    
    # Save image
    img.convert("RGBA")
    img.save(rf"C:\Users\aawad\Desktop\{save_names[i]}.jpg")
    i = i + 1