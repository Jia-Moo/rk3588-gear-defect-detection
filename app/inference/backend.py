import hashlib
import time
from pathlib import Path
from app.common.types import Box, CLASSES, Prediction
from app.inference.constraints import constrain
from app.inference.rotation_review import verify_rotations
from app.measurement.diameter import ForegroundFrame


class PyTorchYOLOBackend:
    def __init__(self, weights, device="cpu",geometry_profile='legacy'):
        path = Path(weights)
        if not path.is_file():
            raise ValueError("请选择真实存在的自定义权重文件")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("尚未安装训练依赖，请运行 scripts/install_training.ps1") from exc
        self.model = YOLO(str(path), task="detect")
        names = self.model.names
        names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
        if names != list(CLASSES):
            raise ValueError("模型类别不匹配；需要 gear、missing_tooth、surface_pit、contamination。旧划痕模型或 COCO 通用模型不能用于当前齿轮缺陷推理")
        self.device = device
        if geometry_profile not in ('legacy','flank_v6'):raise ValueError('未知缺齿几何复核版本')
        self.geometry_profile=geometry_profile
        self.version = f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}:contour-v5"
        if geometry_profile=='flank_v6':self.version=self.version.replace('contour-v5','contour-v6')
        self.imgsz = int(self.model.overrides.get("imgsz", 960))

    def _predict_raw(self,image,confidence):
        result = self.model.predict(source=image, device=self.device, conf=confidence, imgsz=self.imgsz, iou=.7, verbose=False)[0]
        boxes = []
        for xyxy, category, conf in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            boxes.append(Box(int(category), *xyxy, confidence=float(conf), source="yolo_suggestion", model_version=self.version))
        return boxes

    def predict(self, image, confidence=.25, defect_threshold=.4, foreground_frame=None,prepare=None):
        start = time.perf_counter()
        prepared=[None];preparation_ms=0.
        def during_inference():
            nonlocal preparation_ms
            began=time.perf_counter();prepared[0]=prepare();preparation_ms=(time.perf_counter()-began)*1000
        overlapping=getattr(self,'_predict_raw_with_callback',None)
        if prepare is not None and overlapping is not None:
            boxes=overlapping(image,confidence,during_inference)
        else:
            boxes=self._predict_raw(image,confidence)
            if prepare is not None:during_inference()
        raw_done=time.perf_counter()
        shared=foreground_frame is not None
        foreground_frame=foreground_frame if shared else ForegroundFrame.build(image)
        geometry_start=time.perf_counter()
        if prepared[0] is None:
            boxes,reliable,diagnostics=constrain(image,boxes,foreground_frame,enhanced=self.geometry_profile=='flank_v6')
        else:
            boxes,reliable,diagnostics=constrain(image,boxes,foreground_frame,enhanced=self.geometry_profile=='flank_v6',prepared_geometry=prepared[0])
        geometry_done=time.perf_counter()
        if getattr(self,'rotation_review_enabled',True):
            boxes,diagnostics=verify_rotations(image,boxes,reliable,diagnostics,
                lambda rotated:self._predict_raw(rotated,confidence),defect_threshold,
                constrain_fn=lambda im,bs:constrain(im,bs,enhanced=self.geometry_profile=='flank_v6'))
        else:
            diagnostics={**diagnostics,'rotation_review':{'enabled':False,'reason':'单次NPU推理；保留当前帧轮廓复核，弱证据待复核'}}
        done=time.perf_counter()
        runtime=self.runtime_info()
        import cv2
        from app.measurement.numeric_kernels import signals
        runtime.update(opencv_threads=cv2.getNumThreads(),cpu_geometry='numba_float32_strict' if signals is not None else 'numpy')
        diagnostics={**diagnostics,'runtime':runtime,'timings_ms':{'model':(raw_done-start)*1000,
            'foreground':foreground_frame.elapsed_ms,'tooth_geometry':(geometry_done-geometry_start)*1000+(prepared[0].elapsed_ms if prepared[0] is not None else 0.),
            'cpu_npu_overlap':preparation_ms if getattr(self,'supports_preparation_overlap',False) else 0.,
            'rotation_review':(done-geometry_done)*1000}}
        elapsed=(done-start)*1000+(foreground_frame.elapsed_ms if shared else 0)
        return Prediction(boxes, elapsed, self.version, reliable, diagnostics)

    def runtime_info(self):
        import torch
        actual_device=self.model.predictor.device
        return {'device':str(actual_device),'name':torch.cuda.get_device_name(actual_device) if actual_device.type=='cuda' else 'CPU','imgsz':self.imgsz,
            'precision':'FP16' if self.model.predictor.model.fp16 else 'FP32','backend':'PyTorch'}


def load_backend(weights,device='cpu',geometry_profile='legacy'):
    if Path(weights).suffix.lower()=='.rknn':
        import json
        meta=json.loads(Path(weights).with_suffix('.json').read_text(encoding='utf-8'))
        if device=='npu-process':
            from app.inference.rknn_process import RKNNProcessBackend
            backend=RKNNProcessBackend(weights,device,geometry_profile)
        else:
            from app.inference.rknn_backend import RKNNBackend
            backend=RKNNBackend(weights,device,geometry_profile)
        if meta.get('complete_contour_crop_ratio'):
            from app.inference.scale_crop import ScaleCropBackend
            return ScaleCropBackend(backend,float(meta['complete_contour_crop_ratio']))
        return backend
    return PyTorchYOLOBackend(weights,device,geometry_profile)
