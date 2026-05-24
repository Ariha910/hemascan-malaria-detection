import h5py
f = h5py.File('keras_unzip/model.weights.h5', 'r')
def print_keys(obj, prefix=''):
    if isinstance(obj, h5py.Dataset):
        print(prefix, obj.name)
    elif hasattr(obj, 'keys'):
        for k in obj.keys():
            print_keys(obj[k], prefix + '  ')
print_keys(f)
