

#this code resizes images only if they have 3000 hight resolution!!
from PIL import Image
import glob
import os
from tqdm import tqdm
import pandas as pd


file_extension = 'txt' #jpeg and png

source_path = "../Models_Implemented/yolo-nas/super-gradients/data/RUOD_Files/Original/test/labels"

#["holothurian", "echinus", "scallop", "starfish", "fish", "corals", "diver", "cuttlefish", "turtle", "jellyfish"]
#["corals", "cuttlefish", "diver", "echinus", "fish", "holothurian", "jellyfish", "scallop", "starfish", "turtle"]
mapping = ["5", "7", "6", "1", "4", "0", "9", "2", "3", "8"] #class mapping between old and new anno.



#os.mkdir(f"{output_path}/{model}")
txt_list = glob.glob(f'{source_path}/*.{file_extension}')
#txt_list = [name.replace('\\', '/') for name in image_list]
for txt_file in txt_list:
    with open(txt_file) as txt:
        lines = txt.readlines()
    newlines = []
    for line in lines:
        flag_neglect = False
        items = line.split(" ")
        index = 0

        for item in items:
            if index == 0 and float(item) == 10:
                #items[0] = str(3) #merge unsure echinus with echinus class
                flag_neglect = True #drop unsure echinus
            elif index != 0 and float(item) > 1:
                items[index] = str(1)
                if index == 4:
                    items[index] = "1\n" #for some reason replacing the last item in the line will cause the next line to merge
            index = index + 1
        items[0] = mapping[int(items[0])] #change the order of the classes
        if not flag_neglect:
            new_line = " ".join(items)
            newlines.append(new_line) 
        flag_neglect = False
    with open(txt_file, 'w') as txt:
        txt.writelines(newlines)        
        
