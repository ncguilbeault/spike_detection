import io
import torch
import leb128
import numpy as np

def _elem_type(t):
    dt = t.dtype

    if dt == torch.uint8:
        return 0
    elif dt == torch.int8:
        return 1
    elif dt == torch.int16:
        return 2
    elif dt == torch.int32:
        return 3
    elif dt == torch.int64:
        return 4
    elif dt == torch.float16:
        return 5
    elif dt == torch.float32:
        return 6
    elif dt == torch.float64:
        return 7
    elif dt == torch.bool:
        return 11
    elif dt == torch.bfloat16:
        return 15
    else:
        return 4711

def _write(arr, stream):
    t = torch.from_numpy(arr) 
    stream.write(leb128.u.encode(_elem_type(t)))
    stream.write(leb128.u.encode(len(t.shape)))
    for s in t.shape:
        stream.write(leb128.u.encode(s))
    stream.write(arr.tobytes())

def save(arr: np.ndarray, file_name: str) -> None:
    '''
    Save a numpy array to a file in a custom format compatible with TorchSharp.
    Parameters:
    arr (np.ndarray): The numpy array to be saved.
    file_name (str): The name of the file where the array will be saved.
    '''
    with open(file_name, 'wb') as f:
        _write(arr, f)
