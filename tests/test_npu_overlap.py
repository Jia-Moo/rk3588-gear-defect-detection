from types import SimpleNamespace
import numpy as np
import pytest
from app.common.types import Box
from app.inference.rknn_process import RKNNProcessBackend
from app.inference.scale_crop import ScaleCropBackend,crop_bounds


def process_stub(events):
    backend=RKNNProcessBackend.__new__(RKNNProcessBackend)
    backend.connection=SimpleNamespace(send=lambda request:events.append('send'))
    def receive(timeout):
        events.append('receive')
        return 'result',[Box(0,1,2,3,4,.9)],{'npu_calls':1}
    backend._receive=receive
    return backend


def test_cpu_preparation_runs_after_current_request_before_current_response():
    events=[];backend=process_stub(events)
    boxes=backend._predict_raw_with_callback(np.zeros((4,4,3),np.uint8),.25,lambda:events.append('prepare'))
    assert events==['send','prepare','receive']
    assert len(boxes)==1 and backend._runtime['npu_calls']==1


def test_preparation_error_drains_response_before_next_request():
    events=[];backend=process_stub(events)
    def fail():raise ValueError('preparation failed')
    with pytest.raises(ValueError,match='preparation failed'):
        backend._predict_raw_with_callback(np.zeros((4,4,3),np.uint8),.25,fail)
    assert events==['send','receive']
    backend._predict_raw(np.zeros((4,4,3),np.uint8),.25)
    assert events==['send','receive','send','receive']


def test_crop_overlap_preserves_current_pixels_and_restores_identical_boxes():
    events=[]
    class Raw:
        geometry_profile='flank_v6';version='npu';imgsz=640;supports_preparation_overlap=True
        def _predict_raw(self,image,confidence):self.image=image.copy();return [Box(1,10,20,30,40,.6)]
        def _predict_raw_with_callback(self,image,confidence,callback):
            boxes=self._predict_raw(image,confidence);events.append('request');callback();return boxes
    raw=Raw();backend=ScaleCropBackend(raw)
    image=np.arange(444*444*3,dtype=np.uint32).astype(np.uint8).reshape(444,444,3)
    fg=SimpleNamespace(image=image,error='',contour=np.array([[[100,100]],[[320,320]]],np.int32))
    backend.foreground=fg;expected=backend._predict_raw(image,.25)
    actual=backend._predict_raw_with_callback(image,.25,lambda:events.append('prepare'))
    x0,y0,x1,y1=crop_bounds(image,fg)
    assert actual==expected and events==['request','prepare']
    assert np.array_equal(raw.image,image[y0:y1,x0:x1])
