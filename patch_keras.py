import h5py
import shutil

shutil.copy('outputs/best_model.keras', 'outputs/best_model.keras.bak')

import zipfile
import os

os.makedirs('patch_dir', exist_ok=True)
with zipfile.ZipFile('outputs/best_model.keras', 'r') as z:
    z.extractall('patch_dir')

f = h5py.File('patch_dir/model.weights.h5', 'r+')

# The error says: Layer 'normalization' expected 3 variables, but received 0. Expected: ['mean:0', 'variance:0', 'count:0']
# Let's find the normalization group
norm_group = f['layers']['functional']['layers']['normalization']['vars']

import numpy as np

if '0' not in norm_group:
    norm_group.create_dataset('0', data=np.zeros((3,), dtype=np.float32)) # mean
if '1' not in norm_group:
    norm_group.create_dataset('1', data=np.ones((3,), dtype=np.float32)) # variance
if '2' not in norm_group:
    norm_group.create_dataset('2', data=np.array(0, dtype=np.int64)) # count

f.close()

# Re-zip
with zipfile.ZipFile('outputs/patched_model.keras', 'w') as z:
    for root, _, files in os.walk('patch_dir'):
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, 'patch_dir')
            z.write(file_path, arcname)

import tensorflow as tf
try:
    model = tf.keras.models.load_model('outputs/patched_model.keras', compile=False)
    print("Patched loaded successfully!")
except Exception as e:
    print("Still failed:", e)

