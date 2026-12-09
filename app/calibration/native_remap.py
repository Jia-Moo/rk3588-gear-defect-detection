"""板端可选的定点去畸变桥接；不改变映射、插值、输出尺寸或边界规则。"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import cv2
import numpy as np


@lru_cache(maxsize=1)
def _function():
    if cv2.__version__!='4.11.0':return None
    try:
        library=ctypes.CDLL(str(Path(__file__).with_name('native_apriltag')/'libexact_remap.so'))
        if library.gearvision_remap_abi()!=1:return None
        function=library.gearvision_remap_bgr
        function.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        function.restype=ctypes.c_int
        function._library=library
        return function
    except (OSError,AttributeError):return None


def remap_current(image,maps):
    if os.environ.get('GEARVISION_NATIVE_REMAP')!='1':return None
    if (image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or not image.flags.c_contiguous
            or image.shape[0]>=32768 or image.shape[1]>=32768):return None
    xy,frac=maps
    if (xy.dtype!=np.int16 or frac.dtype!=np.uint16 or xy.shape!=(*image.shape[:2],2)
            or frac.shape!=image.shape[:2] or not xy.flags.c_contiguous or not frac.flags.c_contiguous):return None
    function=_function()
    if function is None:return None
    output=np.empty_like(image)
    status=function(image.ctypes.data,image.shape[1],image.shape[0],xy.ctypes.data,frac.ctypes.data,output.ctypes.data)
    return output if status==0 else None
