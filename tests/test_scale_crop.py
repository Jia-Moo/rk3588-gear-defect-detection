from types import SimpleNamespace
import numpy as np
from app.common.types import Box
from app.inference.scale_crop import crop_bounds,ScaleCropBackend


def test_crop_keeps_complete_current_contour_and_padding():
    image=np.zeros((444,444,3),np.uint8)
    contour=np.array([[[170,130]],[[390,130]],[[390,350]],[[170,350]]],np.int32)
    fg=SimpleNamespace(image=image,error='',contour=contour)
    x0,y0,x1,y1=crop_bounds(image,fg)
    assert x1-x0==y1-y0==296
    assert x0<=170-24 and x1>=391+24 and y0<=130-24 and y1>=351+24
    assert x0>=0 and y0>=0 and x1<=444 and y1<=444
    fg.error='多个显著工件'
    assert crop_bounds(image,fg)==(0,0,444,444)
    fg.error='';fg.image=image.copy()
    assert crop_bounds(image,fg)==(0,0,444,444)


def test_crop_maps_model_boxes_to_full_roi_without_modifying_pixels():
    class Raw:
        geometry_profile='flank_v6';version='npu';imgsz=640
        def _predict_raw(self,image,confidence):self.input=image.copy();return [Box(1,10,20,30,40,confidence=.6)]
        def runtime_info(self):return {}
        def close(self):pass
    raw=Raw();backend=ScaleCropBackend(raw)
    image=np.arange(444*444*3,dtype=np.uint32).astype(np.uint8).reshape(444,444,3);old=image.copy()
    fg=SimpleNamespace(image=image,error='',contour=np.array([[[100,100]],[[320,320]]],np.int32))
    backend.foreground=fg;x0,y0,x1,y1=crop_bounds(image,fg)
    box=backend._predict_raw(image,.25)[0]
    assert (box.x1,box.y1,box.x2,box.y2)==(10+x0,20+y0,30+x0,40+y0)
    assert np.array_equal(raw.input,image[y0:y1,x0:x1]) and np.array_equal(image,old)
