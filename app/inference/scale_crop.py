"""用当前完整轮廓裁出模型输入，保持训练时目标像素尺度；测量仍用完整识别区。"""
from dataclasses import replace
import cv2
from app.inference.backend import PyTorchYOLOBackend
from app.measurement.diameter import ForegroundFrame


def crop_bounds(image,foreground,ratio=2/3,padding=24):
    h,w=image.shape[:2]
    if foreground.image is not image or foreground.error or foreground.contour is None:return 0,0,w,h
    x,y,bw,bh=cv2.boundingRect(foreground.contour)
    side=max(round(min(h,w)*ratio),bw+2*padding,bh+2*padding)
    if side>=min(h,w):return 0,0,w,h
    x0=max(0,min(w-side,round(x+bw/2-side/2)));y0=max(0,min(h-side,round(y+bh/2-side/2)))
    return x0,y0,x0+side,y0+side


class ScaleCropBackend(PyTorchYOLOBackend):
    def __init__(self,backend,ratio=2/3):
        self.backend=backend;self.ratio=ratio;self.geometry_profile=backend.geometry_profile
        self.version=backend.version+':complete-contour-crop';self.imgsz=backend.imgsz
        self.rotation_review_enabled=getattr(backend,'rotation_review_enabled',True)
        self.foreground=None;self.last_crop=None

    @property
    def supports_preparation_overlap(self):return getattr(self.backend,'supports_preparation_overlap',False)

    def predict(self,image,confidence=.25,defect_threshold=.4,foreground_frame=None,prepare=None):
        self.foreground=foreground_frame if foreground_frame is not None else ForegroundFrame.build(image)
        try:return super().predict(image,confidence,defect_threshold,self.foreground,prepare)
        finally:self.foreground=None

    def _predict_raw(self,image,confidence):
        return self._predict_raw_with_callback(image,confidence,None)

    def _predict_raw_with_callback(self,image,confidence,callback):
        fg=self.foreground if self.foreground is not None and self.foreground.image is image else ForegroundFrame.build(image)
        x0,y0,x1,y1=crop_bounds(image,fg,self.ratio)
        self.last_crop=[x0,y0,x1,y1]
        if callback is not None and self.supports_preparation_overlap:
            boxes=self.backend._predict_raw_with_callback(image[y0:y1,x0:x1],confidence,callback)
        else:
            boxes=self.backend._predict_raw(image[y0:y1,x0:x1],confidence)
            if callback is not None:callback()
        return [replace(b,x1=b.x1+x0,x2=b.x2+x0,y1=b.y1+y0,y2=b.y2+y0,model_version=self.version) for b in boxes]

    def runtime_info(self):return {**self.backend.runtime_info(),'model_crop_xyxy':self.last_crop,'measurement_uses_full_roi':True}

    def close(self):self.backend.close()
