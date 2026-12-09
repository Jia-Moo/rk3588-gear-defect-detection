"""DCXIN 的具名 YUY2 采集；不以其他后端的编号冒充同一物理设备。"""
import queue
import shutil
import subprocess
import threading
import time
from uuid import uuid4
import cv2
import numpy as np
from app.camera.devices import dshow_devices
from app.camera.native_control import NamedCameraControl
from app.common.io import ROOT


class NamedDShowCapture:
    def __init__(self, device, width, height, fps):
        self.device, self.width, self.height, self.fps = device, int(width), int(height), float(fps)
        self.control = self.process = self.log = self.reader = None
        self.frames = queue.Queue(maxsize=1)
        self.stopping = threading.Event()

    def open(self):
        self.close()
        self.stopping.clear()
        devices = dshow_devices()
        matching = [d for d in devices if d["device_id"] == self.device["device_id"]]
        if len(matching) != 1 or matching[0]["name"] != self.device["name"] or sum(
                d["name"] == self.device["name"] for d in devices) != 1:
            raise RuntimeError("摄像头身份或同名设备有歧义，请重新搜索；没有切换到其他摄像头")
        executable = shutil.which("ffmpeg")
        if not executable:
            raise RuntimeError("DCXIN 具名采集需要 FFmpeg；未找到程序，没有改用其他摄像头")
        try:
            self.control = NamedCameraControl(self.device["device_id"])
            folder = ROOT / "runs/camera"
            folder.mkdir(parents=True, exist_ok=True)
            self.log_path = folder / f"dshow_{uuid4().hex}.log"
            self.log = self.log_path.open("wb")
            command = [executable, "-hide_banner", "-nostdin", "-rtbufsize", "256M", "-f", "dshow",
                "-video_size", f"{self.width}x{self.height}", "-framerate", f"{self.fps:g}",
                "-pixel_format", "yuyv422", "-i", "video="+self.device["name"],
                "-an", "-c:v", "copy", "-f", "rawvideo", "pipe:1"]
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.log,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
            self.reader = threading.Thread(target=self._read_frames, daemon=True)
            self.reader.start()
            ok, image = self.read(timeout=5.)
            if not ok:
                raise RuntimeError(f"DCXIN 未返回请求的 {self.width}×{self.height} YUY2 图像；详情：{self.log_path}")
            self.first_frame = image
        except Exception:
            self.close()
            raise

    def _read_frames(self):
        size = self.width*self.height*2
        try:
            while not self.stopping.is_set():
                data = self.process.stdout.read(size)
                if len(data) != size:
                    break
                image = cv2.cvtColor(np.frombuffer(data, np.uint8).reshape(self.height, self.width, 2), cv2.COLOR_YUV2BGR_YUY2)
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                self.frames.put_nowait(image)
        finally:
            self.stopping.set()

    def read(self, timeout=.5):
        if getattr(self, "first_frame", None) is not None:
            image, self.first_frame = self.first_frame, None
            return True, image
        try:
            return True, self.frames.get(timeout=timeout)
        except queue.Empty:
            return False, None

    def settings(self):
        native = self.control.settings()
        exposure, focus = native["exposure"], native["focus"]
        result = {k: v.get("value", -1) for k, v in native["video"].items()}
        result.update(exposure=exposure.get("value", -1), auto_exposure=0. if exposure.get("flags") == 2 else 1.,
            focus=focus.get("value", -1), autofocus=focus.get("flags", -1),
            auto_wb=1. if native["video"]["white_balance"].get("flags") == 1 else 0.,
            backend="DSHOW", device_id=self.device["device_id"], device_name=self.device["name"],
            width=self.width, height=self.height, fps=self.fps, fourcc="YUY2",
            capture_method="named_ffmpeg_dshow_yuy2_cv2_decode", native_controls=native,
            capture_log=str(self.log_path))
        return result

    def apply(self, key, value):
        video_properties = {"brightness": 0, "contrast": 1, "saturation": 3, "sharpness": 4,
                            "gamma": 5, "white_balance": 7, "gain": 9}
        before = self.settings()[key]
        if key in video_properties:
            self.control.set(video_properties[key], value, video=True)
        elif key in ("focus", "exposure"):
            self.control.set(6 if key == "focus" else 4, value)
        elif key in ("autofocus", "auto_exposure", "auto_wb"):
            if value not in (0, 1):
                raise ValueError("具名采集的自动设置仅接受 0（手动）或 1（自动）")
            prop = {"autofocus": 6, "auto_exposure": 4, "auto_wb": 7}[key]
            native = self.control.get(prop, video=key == "auto_wb")
            if "value" not in native:
                raise ValueError("相机不支持此控制")
            self.control.set(prop, native["value"], flags=1 if value else 2, video=key == "auto_wb")
        else:
            raise ValueError("相机不支持此控制")
        time.sleep(.08)
        actual = self.settings()[key]
        expected = (1 if value else 2) if key == "autofocus" else value
        matched = abs(actual-expected) <= .01
        return {"key": key, "before": before, "requested": value, "actual": actual,
                "accepted": True, "matched": matched, "verified": matched and before != actual}

    def close(self):
        self.stopping.set()
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
            if self.reader:
                self.reader.join(timeout=1)
            if self.process.stdout:
                self.process.stdout.close()
            self.process = None
        if self.control:
            self.control.close()
            self.control = None
        if self.log:
            self.log.close()
            self.log = None
        self.first_frame = None
        while not self.frames.empty():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break
