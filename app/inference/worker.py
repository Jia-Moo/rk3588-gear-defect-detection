import queue
import time
from PySide6.QtCore import QThread, Signal
from app.inference.backend import PyTorchYOLOBackend
from app.measurement.diameter import measure_on_board,ForegroundFrame
from app.common.regions import ROI_SPACE


class InferenceWorker(QThread):
    result = Signal(object, object, object, dict)
    info = Signal(str)

    def __init__(self, weights, device="cpu",geometry_profile='legacy'):
        super().__init__()
        self.weights, self.device = weights, device
        self.geometry_profile=geometry_profile
        self.frames = queue.Queue(maxsize=1)

    def discard_pending(self):
        """校正失效时丢弃尚未执行的旧任务；正在执行的结果由界面帧检查拒绝。"""
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                return

    def submit(self, image, calibration, nominal, tolerance, confidence, metadata, plane=None):
        if not metadata.get("fiducial_enabled") or plane is None or not plane.valid or plane.rectified is None:
            return False
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait((image.copy(), calibration, nominal, tolerance, confidence, metadata, plane))
        return True

    def run(self):
        try:
            if str(self.weights).lower().endswith('.rknn'):
                import os
                from app.inference.backend import load_backend
                backend=load_backend(self.weights,'npu-process' if os.environ.get('GEARVISION_NPU_PROCESS')=='1' else self.device,self.geometry_profile)
            else:
                backend = PyTorchYOLOBackend(self.weights,self.device) if self.geometry_profile=='legacy' else PyTorchYOLOBackend(self.weights,self.device,geometry_profile=self.geometry_profile)
            self.info.emit(f"已加载：{backend.version}")
            while not self.isInterruptionRequested():
                try:
                    image, cal, nominal, tolerance, conf, metadata, plane = self.frames.get(timeout=.2)
                except queue.Empty:
                    continue
                if not metadata.get("fiducial_enabled") or plane is None or not plane.valid or plane.rectified is None:
                    continue
                region = plane.rectified
                started=time.perf_counter()
                foreground_frame=ForegroundFrame.build(region)
                measurement=None;fit_ms=0.
                def prepare():
                    nonlocal measurement,fit_ms
                    from app.inference.constraints import prepare_geometry
                    prepared=prepare_geometry(region,foreground_frame,self.geometry_profile=='flank_v6')
                    measure_start=time.perf_counter()
                    measurement=measure_on_board(plane,nominal,tolerance,foreground_frame)
                    fit_ms=(time.perf_counter()-measure_start)*1000
                    return prepared
                import os
                if os.environ.get('GEARVISION_OVERLAP_CPU_NPU')=='1' and getattr(backend,'supports_preparation_overlap',False):
                    prediction=backend.predict(region,conf,defect_threshold=metadata['defect_threshold'],foreground_frame=foreground_frame,prepare=prepare)
                else:
                    prediction=backend.predict(region,conf,defect_threshold=metadata['defect_threshold'],foreground_frame=foreground_frame)
                if measurement is None:
                    measure_start=time.perf_counter()
                    measurement=measure_on_board(plane,nominal,tolerance,foreground_frame)
                    fit_ms=(time.perf_counter()-measure_start)*1000
                metadata = {**metadata, "_raw": image, "image_space": ROI_SPACE,
                    'detection_processing_ms':(time.perf_counter()-started)*1000,
                    'diameter_fit_ms':fit_ms}
                self.result.emit(region, prediction, measurement, metadata)
        except Exception as exc:
            self.info.emit(f"推理不可用：{exc}")
        finally:
            if 'backend' in locals() and hasattr(backend,'close'):backend.close()
