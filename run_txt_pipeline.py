import os 
import numpy as np
import argparse 
import time

# This script automates the conversion of DC2 data into text format
# using another Python script (root_to_txt_seb.py). It iterates through
# subfolders of a given directory, finds specific files, and calls the
# conversion script for each dataset.

# Set up command-line arguments
# The user must provide the root directory containing all simulation folders.
parser = argparse.ArgumentParser(description='Run the DC2 to txt conversion script with the correct parameters.')
parser.add_argument('-root', type=str, required=True, help='Path to the folder containing the root files.')
args = parser.parse_args()

# Start a timer to measure total runtime
t0 = time.time()

# List all folders in the given root directory that start with "sim"
second_folder = os.listdir(args.root)
second_folder = [f for f in second_folder if f.startswith('sim')]

# Loop through each simulation folder
for folder in second_folder:
    # List all files in the current simulation folder
    files_in_folder = os.listdir(os.path.join(args.root, folder))

    # Define the label for selecting files (here, only "L0" files)
    L_number = 'L0' 

    # Identify the main files needed for conversion, based on naming patterns
    efield_file = [f for f in files_in_folder if f.startswith('efield_') and L_number in f][0]
    run_file = [f for f in files_in_folder if f.startswith('run_') and L_number in f][0]
    shower_file = [f for f in files_in_folder if f.startswith('shower_')][0]
    run_efield_file = [f for f in files_in_folder if f.startswith('runefieldsim_') and L_number in f][0]

    # Display which folder is being processed
    print(f"Processing {folder} files:")

    # Set output directory for the converted text files
    global_out = "/sps/grand/scastroisern/output_txt/ZHAireS_AN/"

    # Run the external conversion script with all required file paths
    os.system(f"python /sps/grand/scastroisern/DC2_root_to_txt/compute_root_to_txt.py "
              f"{os.path.join(args.root, folder, efield_file)} "
              f"{os.path.join(args.root, folder, run_file)} "
              f"{os.path.join(args.root, folder, shower_file)} "
              f"{os.path.join(args.root, folder, run_efield_file)} "
              f"{global_out}")

# Compute and print total runtime in hours, minutes, and seconds
t1 = time.time()
print(f"Total processing time: {int((t1 - t0)//3600)}h {(int(t1 - t0)%3600//60)}m {int((t1 - t0)%60)}s.")
print("Done!")
