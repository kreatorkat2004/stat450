import os
# change this data_dir for personal path
if os.environ['HOME'] == '/home/neil':
    data_dir = '/home/neil/projects/nba-movement-data'
elif os.environ['HOME'] == '/Users/aaronwu':
    data_dir = '/Users/aaronwu/Desktop/stat450'
else:
    raise Exception("Unspecified data_dir, unknown environment")