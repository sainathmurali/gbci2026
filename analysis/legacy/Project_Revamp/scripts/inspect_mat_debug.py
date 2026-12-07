
import scipy.io
import numpy as np
import os

mat_path = '/home/aryansudeep/Documents/MI-BCI Dataset/dataset/s01.mat'

if not os.path.exists(mat_path):
    print(f"File not found: {mat_path}")
    exit(1)

print(f"Loading {mat_path}...")
mat = scipy.io.loadmat(mat_path)

print("Keys in .mat file:", mat.keys())

# Check specific keys mentioned in utils.py

# Check 'eeg' struct if present
if 'eeg' in mat:
    print("\n'eeg' key found. Checking its fields...")
    eeg = mat['eeg'][0,0]
    print(f"eeg dtype names: {eeg.dtype.names}")
    
    sub_keys = ['imagery_left', 'imagery_right', 'rest']
    for k in sub_keys:
        if k in eeg.dtype.names:
            val = eeg[k]
            print(f"\nField: {k}")
            print(f"Type: {type(val)}")
            print(f"Shape: {val.shape}")
            if isinstance(val, np.ndarray) and val.size > 0:
                 # Check if it's 2D or 3D
                 pass

