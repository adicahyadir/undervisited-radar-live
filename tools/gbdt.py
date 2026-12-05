"""Small binding to the official XGBoost C API, avoiding heavy scipy imports.
The shared library is a training-only dependency in ignored .local-deps.
"""
import ctypes as C
import json
from pathlib import Path

import numpy as np

LIB = C.CDLL(str(Path(__file__).resolve().parents[1] /
                '.local-deps/xgboost/lib/libxgboost.so'))
LIB.XGBGetLastError.restype = C.c_char_p
U64 = C.c_uint64
HANDLE = C.c_void_p


def checked(name, *args):
    status = getattr(LIB, name)(*args)
    if status:
        raise RuntimeError(LIB.XGBGetLastError().decode())


class DMatrix:
    def __init__(self, X, label, nthread=1):
        self.handle = HANDLE()
        X = np.ascontiguousarray(X, dtype=np.float32)
        checked('XGDMatrixCreateFromMat_omp', X.ctypes.data_as(C.POINTER(C.c_float)),
                U64(X.shape[0]), U64(X.shape[1]), C.c_float(float('nan')),
                C.byref(self.handle), C.c_int(nthread))
        labels = np.ascontiguousarray(label, dtype=np.float32)
        checked('XGDMatrixSetFloatInfo', self.handle, b'label',
                labels.ctypes.data_as(C.POINTER(C.c_float)), U64(len(labels)))

    def __del__(self):
        if getattr(self, 'handle', None):
            LIB.XGDMatrixFree(self.handle)


class Booster:
    def __init__(self, params, data, rounds):
        self.handle = HANDLE()
        cache = (HANDLE * 1)(data.handle)
        checked('XGBoosterCreate', cache, U64(1), C.byref(self.handle))
        for key, value in params.items():
            checked('XGBoosterSetParam', self.handle, key.encode(), str(value).encode())
        for iteration in range(rounds):
            checked('XGBoosterUpdateOneIter', self.handle, C.c_int(iteration), data.handle)
        self.trees = None

    def get_dump(self, dump_format='json'):
        length = U64()
        result = C.POINTER(C.c_char_p)()
        checked('XGBoosterDumpModelEx', self.handle, b'', C.c_int(0),
                dump_format.encode(), C.byref(length), C.byref(result))
        return [result[i].decode() for i in range(length.value)]

    def inplace_predict(self, X):
        data = DMatrix(X, np.zeros(len(X), dtype=np.float32))
        length = U64()
        result = C.POINTER(C.c_float)()
        checked('XGBoosterPredict', self.handle, data.handle, C.c_int(1),
                C.c_uint(0), C.c_int(0), C.byref(length), C.byref(result))
        return np.ctypeslib.as_array(result, shape=(length.value,)).copy()

    def __del__(self):
        if getattr(self, 'handle', None):
            LIB.XGBoosterFree(self.handle)


def train(params, data, num_boost_round):
    return Booster(params, data, num_boost_round)
