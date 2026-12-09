import numpy as np
import pytest
from app.inference.rknn_backend import letterbox,decode_heads,RKNNBackend


def heads(score=.39):
    result=[]
    for stride in (8,16,32):
        side=32//stride
        result.extend([np.zeros((1,64,side,side),np.float32),np.zeros((1,4,side,side),np.float32)])
    result[1][0,2,1,1]=score
    return result


def test_letterbox_preserves_rgb_padding_and_geometry():
    image=np.zeros((40,80,3),np.uint8);image[:]=[10,20,30]
    x,ratio,left,top=letterbox(image,96)
    assert (ratio,left,top)==(1.2,0,24)
    assert x.shape==(1,96,96,3)
    assert x[0,24,0].tolist()==[30,20,10]
    assert x[0,0,0].tolist()==[114,114,114]


def test_dfl_coordinates_and_classwise_nms():
    output=heads(.9);output[1][0,2,1,2]=.8
    decoded=decode_heads(output,32)
    assert len(decoded)==1
    assert decoded[0][0]==2
    np.testing.assert_allclose(decoded[0][1],[-48,-48,72,72])
    output[1][0,2,1,2]=0;output[1][0,3,1,2]=.8
    assert len(decode_heads(output,32))==2


def test_fp32_guard_recomputes_borderline_and_normal_without_changing_scores():
    class NPU:
        def inference(self,**kwargs):return heads(.39)
    class FP32:
        calls=0
        def run(self,*args):self.calls+=1;return heads(.43)
    b=RKNNBackend.__new__(RKNNBackend);b.meta={};b.imgsz=32;b.version='test';b.rknn=NPU();b.verifier=FP32();b.npu_calls=b.guard_calls=0
    boxes=b._predict_raw(np.zeros((32,32,3),np.uint8),.25)
    assert b.verifier.calls==b.guard_calls==1
    assert boxes[0].confidence==pytest.approx(.43)
    assert boxes[0].source=='yolo_suggestion'


def test_rknn_rejects_wrong_output_layout():
    with pytest.raises(ValueError,match='形状'):
        decode_heads([np.zeros((1,32,4,4))]*6,32)


def test_npu_only_metadata_never_imports_or_runs_cpu_verifier(tmp_path,monkeypatch):
    import hashlib,json,sys
    from types import SimpleNamespace
    from app.common.types import CLASSES
    class Lite:
        NPU_CORE_0_1_2=7
        def __init__(self,**kwargs):pass
        def load_rknn(self,path):return 0
        def init_runtime(self,**kwargs):return 0
        def inference(self,**kwargs):return heads(.39)
        def release(self):pass
    monkeypatch.setitem(sys.modules,'rknnlite',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'rknnlite.api',SimpleNamespace(RKNNLite=Lite))
    monkeypatch.setitem(sys.modules,'onnxruntime',None)
    p=tmp_path/'npu.rknn';p.write_bytes(b'model')
    p.with_suffix('.json').write_text(json.dumps({'schema':'gearvision-rknn-heads-v1','classes':list(CLASSES),
        'rknn_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'imgsz':32,'precision':'FP16'}))
    b=RKNNBackend(p)
    assert b._predict_raw(np.zeros((32,32,3),np.uint8),.25)[0].confidence==pytest.approx(.39)
    assert b.guard_calls==0 and b.verifier is None
    b.close()


def test_fast_mode_runs_one_prediction_and_keeps_weak_gap_for_review(monkeypatch):
    from types import SimpleNamespace
    from app.inference import backend as module
    from app.common.types import Box
    from app.inference.fusion import fuse
    from app.measurement.diameter import Measurement
    b=module.PyTorchYOLOBackend.__new__(module.PyTorchYOLOBackend)
    b.rotation_review_enabled=False;b.geometry_profile='flank_v6';b.version='npu-fast'
    calls=[]
    boxes=[Box(0,1,1,30,30,confidence=.9),Box(1,2,3,7,8,confidence=.28)]
    b._predict_raw=lambda *args:(calls.append(1) or boxes)
    b.runtime_info=lambda:{}
    monkeypatch.setattr(module,'constrain',lambda *a,**k:(boxes,True,{'gaps':1}))
    monkeypatch.setattr(module,'verify_rotations',lambda *a,**k:pytest.fail('快速模式不应再次旋转推理'))
    p=b.predict(np.zeros((32,32,3),np.uint8),foreground_frame=SimpleNamespace(elapsed_ms=0))
    assert len(calls)==1 and p.boxes[1].confidence==.28
    assert fuse(p,Measurement(status='PASS'),.3)=='REVIEW'
