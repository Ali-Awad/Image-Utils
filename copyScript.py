# simple script to compare filenames with a list in a csv and copy over files if they are present
# evan lucas, jan 2024


import pandas as pd 
import os
import shutil
import random

# set the path to the csv files
alden_file = './Known Usability.csv'
wordsmith_file = './WordsmithLabels.csv'

# set the path to the search directory
search_dir = './searchFolder'

# set the path to the copy directory - make sure it exists first!
copy_dir = './copyFolder'

# index the files in the search directory
search_files = os.listdir(search_dir)

# load the csv files into dataframes
alden_df = pd.read_csv(alden_file)
wordsmith_df = pd.read_csv(wordsmith_file)

# make a new dataframe for the search files
search_df = pd.DataFrame(columns=['filename', 'alden_usability', 'wordsmith_usability'])

fileCounter = 0
nFiles = 100

# shuffle the search files
random.shuffle(search_files)

# loop through the files in the search directory
for file in search_files:
    # look for the file in the alden dataframe
    alden_match = alden_df[alden_df['Unnamed: 0'] == file]
    # look for the file in the wordsmith dataframe
    wordsmith_match = wordsmith_df[wordsmith_df['Image Path'] == file]
    # if the file is in the alden dataframe, get the usability value
    if alden_match.empty == False:
        alden_usability = alden_match['Usability'].values[0]


        # if the file is in the wordsmith dataframe, get the usability value to store later
        if wordsmith_match.empty == False:
            wordsmith_usability = wordsmith_match['Usability'].values[0]
        else:
            wordsmith_usability = 'NaN'

        if fileCounter < nFiles:
            fileCounter += 1
            # copy the file to the copy directory
            shutil.copy2(search_dir + '/' + file, copy_dir + '/' + file)

            # make a new row for the search dataframe
            new_row = {'filename': file, 'alden_usability': alden_usability, 'source_folder': search_dir, 'wordsmith_usability': 'NaN'}
            # concatenate the new row to the search dataframe
            search_df = pd.concat([search_df, pd.DataFrame([new_row])], ignore_index=True)

    else:
        alden_usability = 'NaN'


    
    
# save the search dataframe to a csv file
search_df.to_csv('copy_results.csv')

# concatenate the search dataframe to a csv file

