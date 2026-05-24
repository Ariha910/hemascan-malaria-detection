import h5py
import zipfile
import os

os.makedirs('fix_dir', exist_ok=True)
with zipfile.ZipFile('outputs/best_model.keras', 'r') as z:
    z.extractall('fix_dir')

old_h5 = h5py.File('fix_dir/model.weights.h5', 'r')
new_h5 = h5py.File('fix_dir/model.weights_fixed.h5', 'w')

def copy_and_fix_keys(in_group, out_group):
    for key, item in in_group.items():
        new_key = key.replace('\\', '/')
        if isinstance(item, h5py.Dataset):
            out_group.create_dataset(new_key, data=item[...])
        elif isinstance(item, h5py.Group):
            new_subgroup = out_group.require_group(new_key)
            # Copy attributes
            for k, v in item.attrs.items():
                new_subgroup.attrs[k] = v
            copy_and_fix_keys(item, new_subgroup)

# Copy all attributes of the root
for k, v in old_h5.attrs.items():
    new_h5.attrs[k] = v

copy_and_fix_keys(old_h5, new_h5)
old_h5.close()
new_h5.close()

os.remove('fix_dir/model.weights.h5')
os.rename('fix_dir/model.weights_fixed.h5', 'fix_dir/model.weights.h5')

with zipfile.ZipFile('outputs/best_model_mac.keras', 'w') as z:
    for root, _, files in os.walk('fix_dir'):
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, 'fix_dir')
            z.write(file_path, arcname)

import tensorflow as tf
model = tf.keras.models.load_model('outputs/best_model_mac.keras', compile=False)
print("SUCCESSFULLY LOADED MODEL ON MAC!")
