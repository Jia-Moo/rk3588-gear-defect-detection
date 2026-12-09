"""融合逐像素运算，保留float32求值次序与全部测量门槛。"""
import numpy as np
try:
    from numba import njit
except ImportError:
    njit=None


def _signals(smooth,left,right,top,bottom,corners,xs,ys):
    h,w=smooth.shape[:2]
    background=np.empty_like(smooth)
    photo=np.empty((h,w),np.float32)
    color=np.empty((h,w),np.float32)
    one=np.float32(1);three=np.float32(3);floor=np.float32(24)
    for y in range(h):
        v=ys[y];iv=one-v
        for x in range(w):
            u=xs[x];iu=one-u
            a=iu*iv;b=u*iv;c=iu*v;d=u*v
            total_s=np.float32(0);total_b=np.float32(0);squared=np.float32(0)
            for k in range(3):
                value=((left[y,k]*iu+right[y,k]*u)+top[x,k]*iv)+bottom[x,k]*v
                corner=((a*corners[0,k]+b*corners[1,k])+c*corners[2,k])+d*corners[3,k]
                bg=min(np.float32(255),max(np.float32(0),value-corner))
                background[y,x,k]=bg
                total_s+=smooth[y,x,k];total_b+=bg
                q=(smooth[y,x,k]-bg)/max(bg,floor)
                squared+=q*q
            photo[y,x]=np.sqrt(squared/three)
            total_s=max(total_s,floor);total_b=max(total_b,floor)
            squared=np.float32(0)
            for k in range(3):
                q=smooth[y,x,k]/total_s-background[y,x,k]/total_b
                squared+=q*q
            color[y,x]=np.sqrt(squared/three)
    return background,photo,color


signals=njit(cache=True,nogil=True,fastmath=False)(_signals) if njit else None
