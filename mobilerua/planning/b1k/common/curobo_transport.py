"""Stable ndarray IPC between BEHAVIOR's NumPy 1.x and cuRobo's NumPy 2.x.

NumPy 2 pickles refer to numpy._core, unavailable in the simulator environment.
The private authenticated connection carries plain dtype/shape/bytes instead.
"""
import numpy as np

_ARRAY = '__harness_curobo_ndarray_v1__'


def encode(value):
    if isinstance(value,np.ndarray):
        if value.dtype.hasobject:raise ValueError('Object arrays are unsupported in cuRobo IPC')
        return {_ARRAY:(value.dtype.str,value.shape,value.tobytes(order='C'))}
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:encode(item) for key,item in value.items()}
    if isinstance(value,list):return [encode(item) for item in value]
    if isinstance(value,tuple):return tuple(encode(item) for item in value)
    return value


def decode(value):
    if isinstance(value,dict):
        if set(value)=={_ARRAY}:
            dtype,shape,data=value[_ARRAY];dtype=np.dtype(dtype)
            if dtype.hasobject:raise ValueError('Object arrays are unsupported in cuRobo IPC')
            return np.frombuffer(data,dtype=dtype).reshape(shape).copy()
        return {key:decode(item) for key,item in value.items()}
    if isinstance(value,list):return [decode(item) for item in value]
    if isinstance(value,tuple):return tuple(decode(item) for item in value)
    return value
