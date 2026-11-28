"""Write lossless numerical observation archives with fast DEFLATE compression."""
import zipfile

import numpy as np


def write_npz(path, **arrays):
    """Preserve NumPy names, shapes, dtypes and values in a standard NPZ file."""
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        for name, value in arrays.items():
            with archive.open(name + '.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=True)
