"""有限浮点向量的精确线性分位数；保留 NumPy 的插值求值次序。"""
import numpy as np
try:
    from numba import njit
except ImportError:
    njit=None


def _linear_percentile(values,q):
    position=(q/100.)*(values.size-1)
    low=int(np.floor(position));high=min(low+1,values.size-1)
    work=np.partition(values,np.array([low,high,values.size-1]))
    a,b=work[low],work[high]
    if not np.isfinite(a) or not np.isfinite(b) or not np.isfinite(work[-1]):return np.nan
    difference=b-a
    fraction=position-low
    if fraction>=.5:return np.float64(b)-np.float64(difference)*(1.-fraction)
    return np.float64(a)+np.float64(difference)*fraction


_compiled=njit(cache=True,nogil=True,fastmath=False)(_linear_percentile) if njit else None


def linear_percentile(values,q):
    values=np.asarray(values)
    if (_compiled is None or values.size==0 or values.dtype not in (np.dtype('float32'),np.dtype('float64'))
            or not np.isscalar(q) or not 0<=q<=100):return np.percentile(values,q)
    result=_compiled(values.ravel(),float(q))
    return result if np.isfinite(result) else np.percentile(values,q)
