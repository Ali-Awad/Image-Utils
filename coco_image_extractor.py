import json
import os
import shutil

#parameters
json_path = r"C:\Users\Ali\Desktop\Resized_RUOD\val2017.json"
source_path = r"C:\Users\Ali\Desktop\Resized_RUOD\train_val"
destination_path = r"C:\Users\Ali\Desktop\Resized_RUOD\val2017"

#extract images' names from the json
with open(json_path) as json_file:
    json_data = json.loads(json_file.read())
    json_file.close()

images = json_data['images']
images_names = []
for image in images:
    images_names.append(image['file_name'])

#create split directories
os.mkdir(destination_path)

#extract split file names:
for image in images_names:
    shutil.copy(os.path.join(source_path, image), os.path.join(destination_path, image))