"""保存上次的内参与操作设置；新输入必须重新核对设备和镜头条件。"""
from dataclasses import asdict
import json
import math
from PySide6.QtCore import QSignalBlocker
from app.calibration.service import Calibration
from app.calibration.targets import TARGETS
from app.camera.sources import OpenCVCameraSource
from app.common.io import write_json


class CalibrationSession:
    def __init__(self, host):
        self.host = host
        self.path = host.data_root / "calibration/last_session.json"

    def save(self):
        h, f = self.host, self.host.fiducial
        calibration = asdict(h.calibration)
        # 输入会话 ID 只在本次进程内有效，绝不直接恢复旧会话的绑定。
        calibration["camera_stream_id"] = ""
        try:
            index = str(h.capture.camera_index())
        except (ValueError, TypeError):
            index = h.calibration.camera_id if h.calibration.camera_id.isdigit() else "0"
        write_json(self.path, {
            "version": 1, "calibration": calibration,
            "camera": {"index": index,
                       "resolution": h.capture.resolution.currentText(), "fps": h.capture.fps.value()},
            "fiducial": {"paper": f.paper.currentText(), "measured_x": f.measured_x.value(),
                         "measured_y": f.measured_y.value(), "print_confirmed": f.print_confirmed.isChecked(),
                         "plane_mode": f.mode.currentData(), "height_mm": f.height.value(),
                         "diameter_mode": f.diameter_mode.currentData(),
                         "enabled": f.enabled.isChecked()},
            "measurement": {"nominal": h.measurement.nominal.value(), "tolerance": h.measurement.tolerance.value()},
        })

    def restore(self):
        h, f = self.host, self.host.fiducial
        try:
            if not self.path.is_file():
                # 兼容升级前常用的手动保存位置；旧文件只读，保留用户的导出副本。
                legacy = self.path.with_name("calibration.json")
                if legacy.is_file():
                    cal = Calibration.load(legacy)
                    cal.camera_stream_id = ""
                    h.calibration = cal
                    if cal.image_size:
                        h.capture.resolution.setCurrentText("×".join(map(str, cal.image_size)))
                    h.calibration_updated()
                    h.statusBar().showMessage("已自动载入原有内参；首次使用请连接相机并确认绑定一次")
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1:
                raise ValueError("不支持的会话版本")
            cal = Calibration.from_dict(data["calibration"])
            camera, options, measurement = data["camera"], data["fiducial"], data["measurement"]
            # 整份验证通过后才修改界面，避免损坏文件造成部分恢复。
            if (not isinstance(camera["index"], str) or not camera["index"].isdigit()
                    or camera["resolution"] not in [h.capture.resolution.itemText(i) for i in range(h.capture.resolution.count())]
                    or options["paper"] not in TARGETS or f.mode.findData(options["plane_mode"]) < 0
                    or f.diameter_mode.findData(options.get("diameter_mode", "max_span")) < 0
                    or type(options["enabled"]) is not bool or type(options["print_confirmed"]) is not bool):
                raise ValueError("相机或校正设置无效")
            for value, low, high in ((camera["fps"], 1, 120), (options["measured_x"], 50, 150),
                                     (options["measured_y"], 50, 150), (options["height_mm"], 0, 100),
                                     (measurement["nominal"], .1, 1000), (measurement["tolerance"], 0, 100)):
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                    raise ValueError("保存的设置超出有效范围")
            cal.camera_stream_id = ""
            h.calibration = cal
            blockers = [QSignalBlocker(control) for control in (f.paper, f.measured_x, f.measured_y,
                        f.print_confirmed, f.mode, f.height, f.enabled, f.diameter_mode)]
            f.paper.setCurrentText(options["paper"])
            f.measured_x.setValue(options["measured_x"])
            f.measured_y.setValue(options["measured_y"])
            f.print_confirmed.setChecked(options["print_confirmed"])
            f.mode.setCurrentIndex(f.mode.findData(options["plane_mode"]))
            f.diameter_mode.setCurrentIndex(f.diameter_mode.findData(options.get("diameter_mode", "max_span")))
            f.height.setValue(options["height_mm"])
            f.enabled.setChecked(options["enabled"])
            del blockers
            h.capture.select_camera(camera["index"])
            h.capture.resolution.setCurrentText(camera["resolution"])
            h.capture.fps.setValue(camera["fps"])
            h.measurement.nominal.setValue(measurement["nominal"])
            h.measurement.tolerance.setValue(measurement["tolerance"])
            h.calibration_updated()
            h.statusBar().showMessage("已恢复上次内参与校正设置；连接相机后自动核对设备和镜头条件")
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            f.log.append(f"未能自动恢复上次设置：{exc}；可手动载入内参。")
            h.statusBar().showMessage("上次设置无法读取，可手动载入内参")

    def try_bind(self, image, metadata):
        """只有同一物理设备、同分辨率和同镜头读数，才建立新的会话绑定。"""
        h, cal = self.host, self.host.calibration
        worker = h.capture.worker
        if (cal.camera_matrix is None or not cal.camera_device_id or not worker
                or not isinstance(worker.source, OpenCVCameraSource)
                or cal.camera_stream_id == metadata.get("stream_id")):
            return
        current, previous = metadata.get("settings", {}), cal.lens_settings or {}
        if (current.get("device_id") != cal.camera_device_id or list(image.shape[1::-1]) != cal.image_size
                or current.get("backend") != previous.get("backend") or current.get("autofocus") == 1
                or any(key not in previous or key not in current or not math.isfinite(current[key])
                       or current[key] != previous[key] for key in ("focus", "autofocus"))):
            return
        cal.camera_id = h.capture.current_source_id
        cal.camera_stream_id = metadata["stream_id"]
        h.calibration_updated()
        h.statusBar().showMessage("已匹配同一摄像头、分辨率和镜头设置，内参自动恢复使用", 8000)
