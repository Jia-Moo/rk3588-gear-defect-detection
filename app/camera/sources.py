"""所有 VideoCapture 访问均在拥有它的工作线程中进行。"""
import time
from pathlib import Path
from typing import Protocol
import cv2
from app.common.io import read_image
from app.camera.devices import dshow_device_id, dshow_devices

CONTROLS = {
    "brightness": ("亮度", cv2.CAP_PROP_BRIGHTNESS),
    "contrast": ("对比度", cv2.CAP_PROP_CONTRAST),
    "saturation": ("饱和度", cv2.CAP_PROP_SATURATION),
    "gamma": ("Gamma", cv2.CAP_PROP_GAMMA),
    "exposure": ("曝光", cv2.CAP_PROP_EXPOSURE),
    "auto_exposure": ("自动曝光（后端原始值）", cv2.CAP_PROP_AUTO_EXPOSURE),
    "gain": ("增益", cv2.CAP_PROP_GAIN),
    "white_balance": ("白平衡色温", cv2.CAP_PROP_WB_TEMPERATURE),
    "auto_wb": ("自动白平衡", cv2.CAP_PROP_AUTO_WB),
    "sharpness": ("清晰度", cv2.CAP_PROP_SHARPNESS),
    "autofocus": ("自动对焦", cv2.CAP_PROP_AUTOFOCUS),
    "focus": ("手动对焦", cv2.CAP_PROP_FOCUS),
}


class FrameSource(Protocol):
    def open(self): ...
    def read(self): ...
    def close(self): ...


class OpenCVCameraSource:
    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.cap = None
        self.backend = ""
        self.device_id = ""
        self.named = None

    def open(self):
        self.close()
        if __import__("os").name == "nt":
            devices = dshow_devices()
            if 0 <= self.index < len(devices) and devices[self.index]["name"] == "DCXIN Camera":
                from app.camera.named_dshow import NamedDShowCapture
                self.named = NamedDShowCapture(devices[self.index], self.width, self.height, self.fps)
                self.named.open()
                self.backend, self.device_id = "DSHOW", devices[self.index]["device_id"]
                return
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if __import__("os").name == "nt" else [cv2.CAP_V4L2, cv2.CAP_ANY]
        for backend in backends:
            identity = dshow_device_id(self.index) if backend == cv2.CAP_DSHOW else ""
            if backend==cv2.CAP_V4L2:
                candidates=[d for d in dshow_devices() if d['index']==self.index]
                identity=candidates[0]['device_id'] if len(candidates)==1 else ''
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                if backend==cv2.CAP_V4L2:
                    cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'YUYV'))
                    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                # 确认可读，不能仅凭 isOpened 宣称设备可用。
                for _ in range(8):
                    ok, image = cap.read()
                    if ok and image is not None:
                        self.cap = cap
                        self.backend = cap.getBackendName()
                        # 枚举顺序在打开过程中改变时，不自动认领设备身份。
                        if backend==cv2.CAP_V4L2:
                            self.device_id=next((d['device_id'] for d in dshow_devices() if d['index']==self.index and d['device_id']==identity),'')
                        else:
                            self.device_id = identity if identity and self.backend == "DSHOW" and identity == dshow_device_id(self.index) else ""
                        return
                    time.sleep(.05)
            cap.release()
        raise RuntimeError(f"摄像头 {self.index} 无法出图；请检查隐私权限、设备占用和 USB 连接")

    def read(self):
        if self.named is not None:
            return self.named.read()
        return self.cap.read() if self.cap else (False, None)

    def close(self):
        if self.named is not None:
            self.named.close()
            self.named = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def settings(self):
        if self.named is not None:
            return self.named.settings()
        if self.cap is None:
            return {}
        result = {key: self.cap.get(prop) for key, (_, prop) in CONTROLS.items()}
        result.update(backend=self.backend, width=self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                      height=self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT), fps=self.cap.get(cv2.CAP_PROP_FPS),
                      device_id=self.device_id)
        return result

    def apply(self, key, value):
        if self.named is not None:
            return self.named.apply(key, value)
        prop = CONTROLS[key][1]
        before = self.cap.get(prop)
        accepted = bool(self.cap.set(prop, value))
        time.sleep(.08)
        actual = self.cap.get(prop)
        matched = accepted and abs(actual-value) <= max(.01, abs(value)*.01)
        # 同值回读不证明硬件可调，保留 unknown 状态。
        verified = matched and abs(actual-before) > .001
        return {"key": key, "before": before, "requested": value, "actual": actual,
                "accepted": accepted, "matched": matched, "verified": verified}

    def driver_dialog(self):
        if self.named is not None:
            return False
        return bool(self.cap.set(cv2.CAP_PROP_SETTINGS, 1))


class VideoFileSource:
    def __init__(self, path, loop=True):
        self.path, self.loop, self.cap = str(path), loop, None

    def open(self):
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            self.close()
            raise ValueError("无法打开视频文件")

    def read(self):
        ok, image = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = self.cap.read()
        return ok, image

    def close(self):
        if self.cap:
            self.cap.release()
            self.cap = None


class ImageSequenceSource:
    def __init__(self, paths):
        self.paths, self.index = [Path(p) for p in paths], 0

    def open(self):
        if not self.paths:
            raise ValueError("图片序列为空")
        self.index = 0

    def read(self):
        path = self.paths[self.index % len(self.paths)]
        self.index += 1
        return True, read_image(path)

    def close(self):
        pass


class FutureHDMISource:
    def open(self):
        raise NotImplementedError("HDMI 输入待采集卡接入后实现；当前可使用 USB UVC 采集卡作为摄像头")

    def read(self):
        raise RuntimeError("HDMI 输入未实现")

    def close(self):
        pass
