# simple script to search for a string in a csv file and determine first if it is present and if so, what value is associated with it
# evan lucas, jan 2024

import csv
import pandas as pd 
import os

# set the path to the csv files
alden_file = r'C:\Users\aawad\Desktop\USGS\Known Usability.csv'
wordsmith_file = r'C:\Users\aawad\Desktop\USGS\WordsmithLabels.csv'

# set the path to the search directory
search_dir = r'D:\GLRC_all\TEBCF'

# index the files in the search directory
search_files = os.listdir(search_dir)

# load the csv files into dataframes
alden_df = pd.read_csv(alden_file)
wordsmith_df = pd.read_csv(wordsmith_file)

# make a new dataframe for the search files
search_df = pd.DataFrame(columns=['filename', 'alden_usability', 'wordsmith_usability'])

count_both = 0
# loop through the files in the search directory
for file in search_files:
    # look for the file in the alden dataframe
    alden_match = alden_df[alden_df['Unnamed: 0'] == file]
    # look for the file in the wordsmith dataframe
    wordsmith_match = wordsmith_df[wordsmith_df['Image Path'] == file]
    # if the file is in the alden dataframe, get the usability value
    if alden_match.empty == False:
        alden_usability = alden_match['Usability'].values[0]
    else:
        alden_usability = 'NaN'
    # if the file is in the wordsmith dataframe, get the usability value
    if wordsmith_match.empty == False:
        wordsmith_usability = wordsmith_match['Usability'].values[0]
    else:
        wordsmith_usability = 'NaN'
    if alden_usability != 'NaN' and wordsmith_usability != 'NaN':
        count_both += 1
    # make a new row for the search dataframe
    new_row = {'filename': file, 'alden_usability': alden_usability, 'wordsmith_usability': wordsmith_usability}
    # concatenate the new row to the search dataframe
    search_df = pd.concat([search_df, pd.DataFrame([new_row])], ignore_index=True)
    
# save the search dataframe to a csv file
search_df.to_csv(r'C:\Users\aawad\Desktop\USGS\search_results.csv')

