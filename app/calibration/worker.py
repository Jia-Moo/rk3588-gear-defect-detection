import queue
import threading
import time
from PySide6.QtCore import QThread, Signal
from app.calibration.plane import PlaneEstimator, PlaneResult
from app.calibration.charuco import calibrate_charuco


class PlaneWorker(QThread):
    result = Signal(object, object, dict)

    def __init__(self):
        super().__init__()
        self.frames = queue.Queue(maxsize=1)
        self.captures = queue.Queue(maxsize=1)
        self.delivered = threading.Event()
        self.delivered.set()
        self.processing=threading.Event()

    def acknowledge(self):
        self.processing.clear()
        self.delivered.set()

    def submit(self, image, calibration, options, metadata):
        if metadata.get('one_plane_at_a_time') and not metadata.get('capture_token') and self.processing.is_set():
            return
        target = self.captures if metadata.get("capture_token") else self.frames
        if target.full():
            try:
                target.get_nowait()
            except queue.Empty:
                pass
        target.put_nowait((image.copy(), calibration, options, metadata.copy()))

    def run(self):
        import os
        estimator = PlaneEstimator(proposal_scale=float(os.environ.get('GEARVISION_MARKER_PROPOSAL_SCALE','1')))
        while not self.isInterruptionRequested():
            if not self.delivered.wait(.1):
                continue
            try:
                item = self.captures.get_nowait() if not self.captures.empty() else self.frames.get(timeout=.15)
                image, cal, options, metadata = item
            except queue.Empty:
                continue
            block = metadata.get("calibration_block_reason")
            self.processing.set()
            started=time.perf_counter()
            if block:
                result=PlaneResult(reason=block,overlay=image.copy())
            elif metadata.get('render_plane_overlay',True):
                result=estimator.process(image,cal,options)
            else:
                result=estimator.process(image,cal,options,render_overlay=False)
            metadata={**metadata,'plane_processing_ms':(time.perf_counter()-started)*1000}
            self.delivered.clear()
            self.result.emit(image, result, metadata)


class CharucoJob(QThread):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, paths, spec, scale_xy):
        super().__init__()
        self.paths, self.spec, self.scale_xy = list(paths), spec, scale_xy

    def run(self):
        try:
            cal = calibrate_charuco(self.paths, self.spec, self.scale_xy, self.progress.emit)
            self.done.emit(cal)
        except Exception as exc:
            self.failed.emit(str(exc))
