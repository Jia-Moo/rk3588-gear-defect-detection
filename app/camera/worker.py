import queue
import threading
import time
from datetime import datetime
from uuid import uuid4
import cv2
from PySide6.QtCore import QThread, Signal
from app.camera.sources import OpenCVCameraSource
from app.camera.devices import dshow_devices


class CameraProbe(QThread):
    found = Signal(list)
    error = Signal(str)

    def run(self):
        found = []
        try:
            devices = dshow_devices()
            for index in [d['index'] for d in devices] if devices else (range(6) if __import__('os').name=='nt' else []):
                if self.isInterruptionRequested():
                    break
                cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if __import__("os").name == "nt" else cv2.CAP_ANY)
                try:
                    if cap.isOpened():
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            match=next((d for d in devices if d['index']==index),None)
                            found.append(match.copy() if match
                                         else {"index": index, "name": "", "device_id": ""})
                finally:
                    cap.release()
            self.found.emit(found)
        except Exception as exc:
            self.error.emit(str(exc))


class CameraWorker(QThread):
    frame = Signal(object, dict)
    info = Signal(str)
    controls = Signal(dict)
    feedback = Signal(dict)

    def __init__(self, source, fps=30):
        super().__init__()
        self.source, self.target_fps = source, max(1, fps)
        self.commands = queue.Queue()
        self.pending = threading.Event()
        self.stream_id = uuid4().hex

    def acknowledge(self):
        self.pending.clear()

    def command(self, key, value=None):
        self.commands.put((key, value))

    def run(self):
        failures, attempts = 0, 0
        try:
            self.source.open()
            self.info.emit("输入已连接")
            settings = self.source.settings() if isinstance(self.source, OpenCVCameraSource) else {}
            self.controls.emit(settings)
            last, average = time.perf_counter(), 0.0
            while not self.isInterruptionRequested():
                start = time.perf_counter()
                while not self.commands.empty():
                    key, value = self.commands.get_nowait()
                    if isinstance(self.source, OpenCVCameraSource):
                        if key == "driver":
                            self.info.emit("驱动属性窗口已请求" if self.source.driver_dialog() else "驱动不提供属性窗口")
                        else:
                            result = self.source.apply(key, value)
                            self.feedback.emit(result)
                        settings = self.source.settings()
                        self.controls.emit(settings)
                ok, image = self.source.read()
                if not ok or image is None:
                    failures += 1
                    if failures >= 8:
                        if attempts >= 2 or not isinstance(self.source, OpenCVCameraSource):
                            raise RuntimeError("输入连续读取失败；请关闭后重新连接")
                        attempts += 1
                        self.info.emit(f"摄像头断流，重新连接 {attempts}/2")
                        self.source.close()
                        self.msleep(300)
                        self.source.open()
                        settings = self.source.settings()
                        self.controls.emit(settings)
                        failures = 0
                    self.msleep(80)
                    continue
                failures = 0
                now = time.perf_counter()
                dt = now-last
                if dt > 0:
                    average = 1/dt if average == 0 else average*.9 + .1/dt
                last = now
                if not self.pending.is_set():
                    if isinstance(self.source, OpenCVCameraSource):
                        settings = self.source.settings()
                    self.pending.set()
                    self.frame.emit(image.copy(), {"actual_fps": round(average, 1), "settings": settings.copy(),
                                                   "stream_id": self.stream_id,
                                                   "timestamp": datetime.now().astimezone().isoformat(),
                                                   "monotonic": now})
                delay = max(0, 1/self.target_fps - (time.perf_counter()-start))
                self.msleep(int(delay*1000))
        except Exception as exc:
            self.info.emit(f"输入错误：{exc}")
        finally:
            self.source.close()
            self.info.emit("输入已关闭，设备已释放")
