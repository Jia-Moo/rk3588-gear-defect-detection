import json
import math
import time
from pathlib import Path
from uuid import uuid4
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget, QVBoxLayout, QFormLayout, QComboBox, QLineEdit, QLabel, QFileDialog, QScrollArea
from app.camera.sources import OpenCVCameraSource, VideoFileSource, ImageSequenceSource, CONTROLS
from app.camera.worker import CameraWorker, CameraProbe
from app.common.io import ROOT, write_json
from app.common.regions import ROI_SPACE
from app.gui.widgets import Preview, button, number, row
from app.gui.capture_identity import CaptureIdentity
from app.augmentation.transforms import Settings, enhance


class CapturePage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.worker, self.probe = host, None, None
        self.remaining, self.saved = 0, 0
        self.saved_ids = set()
        self.pending_capture = None
        self.capture_timeout = QTimer(self)
        self.capture_timeout.setSingleShot(True)
        self.capture_timeout.timeout.connect(lambda: self.cancel_pending("当前帧校正超时，本次未保存"))
        self.folder = ROOT / "data/raw"
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("摄像头与图像采集   ·   同帧保存全景原图和干净校正识别区；标注与训练只使用识别区"))
        self.camera = QComboBox()
        self.camera.setEditable(True)
        self.camera.setMinimumWidth(300)
        self.camera.setMinimumContentsLength(24)
        self.camera.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.camera.view().setMinimumWidth(350)
        self.camera.addItem("摄像头（编号 0，待搜索）", 0)
        self.resolution = QComboBox()
        self.resolution.addItems(["1280×720", "1920×1080", "640×480"])
        self.fps = number(1, 120, 30, 0)
        self.scan_button = button("搜索摄像头", self.scan)
        layout.addWidget(row(self.scan_button, QLabel("摄像头"), self.camera, self.resolution, QLabel("目标 FPS"), self.fps,
                             button("打开 / 重连", self.open_camera), button("关闭输入", self.stop)))
        layout.addWidget(row(button("打开视频文件", self.video), button("打开图片序列", self.sequence),
                             button("生成并打开合成演示", host.demo), button("选择保存目录", self.choose_folder)))
        self.folder_label = QLabel(str(self.folder))
        self.folder_label.setWordWrap(True)
        layout.addWidget(self.folder_label)
        self.preview = Preview("待采集 · 请打开摄像头，或选择视频 / 图片序列")
        layout.addWidget(self.preview, 1)
        self.identity = CaptureIdentity(host.store, host.data_root / "capture_identity.json")
        self.specimen, self.session = self.identity.specimen, self.identity.session
        layout.addWidget(self.identity)
        self.condition = QComboBox()
        for text, value in (("正常", "normal"), ("缺齿 / 崩齿", "missing_tooth"), ("表面凹坑", "surface_pit"), ("污渍", "contamination"), ("混合缺陷", "mixed")):
            self.condition.addItem(text, value)
        saved_condition = self.condition.findData(self.identity.preferences.get("condition", "normal"))
        self.condition.setCurrentIndex(max(0, saved_condition))
        layout.addWidget(row(QLabel("缺陷种类（与零件尺寸独立）"), self.condition))
        self.interval = number(.1, 3600, 2., 1, .1)
        self.count = number(1, 100000, 10, 0)
        layout.addWidget(row(button("单张拍照", self.take), QLabel("间隔 / 秒"), self.interval, QLabel("数量"), self.count,
                             button("定时连续（直到停止）", lambda: self.begin(0)), button("批量采集", lambda: self.begin(int(self.count.value()))),
                             button("停止采集", self.stop_capture)))
        self.status = QLabel("待采集 · 本次已保存 0 张")
        layout.addWidget(self.status)
        self.recent = QLabel("最近采集：无")
        self.recent.setWordWrap(True)
        layout.addWidget(self.recent)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.scheduled_take)
        self.current_source_id = ""
        self.source_kind = "Hardware Capture"

    def scan(self):
        if self.worker and self.worker.isRunning():
            self.host.notify("搜索前请先关闭当前输入，避免与采集线程争用摄像头")
            return
        if self.probe and self.probe.isRunning():
            return
        self.scan_button.setEnabled(False)
        self.status.setText("正在后台搜索摄像头名称并检查是否可出图…")
        self.probe = CameraProbe()
        self.probe.found.connect(self.scanned)
        self.probe.error.connect(self.host.notify)
        self.probe.finished.connect(lambda: self.scan_button.setEnabled(True))
        self.probe.start()

    def camera_index(self):
        """名称仅用于显示；实际打开、保存与恢复均使用独立的设备编号。"""
        current = self.camera.currentIndex()
        if current >= 0 and self.camera.currentText() == self.camera.itemText(current):
            value = self.camera.currentData()
        else:
            value = self.camera.currentText().strip()
        index = int(value)
        if index < 0:
            raise ValueError("摄像头编号必须为非负整数")
        return index

    def select_camera(self, index):
        position = self.camera.findData(int(index))
        if position >= 0:
            self.camera.setCurrentIndex(position)
        else:
            self.camera.setCurrentText(str(index))

    def scanned(self, devices):
        try:
            selected = self.camera_index()
        except (ValueError, TypeError):
            selected = None
        self.camera.clear()
        for device in devices:
            index = device["index"]
            name = device.get("name") or "摄像头（名称未提供）"
            self.camera.addItem(f"{name}（编号 {index}）", index)
        if selected is not None and self.camera.findData(selected) >= 0:
            self.select_camera(selected)
        self.status.setText(f"找到 {len(devices)} 个可出图摄像头，请按名称选择；也可手动输入编号" if devices else "未找到可出图摄像头；可使用视频或图片序列")

    def start_source(self, source, source_id, kind):
        if self.probe and self.probe.isRunning():
            self.host.notify("设备搜索进行中，请等待搜索完成")
            return
        if not self.stop():
            return
        self.current_source_id, self.source_kind = source_id, kind
        self.host.latest = None
        self.host.hardware.reset()
        self.worker = CameraWorker(source, self.fps.value())
        self.worker.frame.connect(self.host.on_frame)
        self.worker.info.connect(self.status.setText)
        self.worker.controls.connect(self.host.hardware.values)
        self.worker.feedback.connect(self.host.hardware.feedback)
        self.worker.finished.connect(self.input_finished)
        self.worker.start()

    def input_finished(self):
        if self.sender() is not self.worker:
            return
        self.stop_capture()
        self.host.latest = None
        self.host.hardware.disable()
        self.host.detection.state.setText("UNKNOWN · 输入已关闭")
        if hasattr(self.host, "fiducial"):
            self.host.fiducial.invalidate()

    def open_camera(self):
        try:
            index = self.camera_index()
            w, h = map(int, self.resolution.currentText().split("×"))
            self.start_source(OpenCVCameraSource(index, w, h, self.fps.value()), str(index), "Hardware Capture")
        except (ValueError, TypeError):
            self.host.notify("请从列表选择摄像头，或手动输入非负整数编号")

    def video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.avi *.mkv *.mov);;全部 (*)")
        if path:
            self.start_source(VideoFileSource(path), path, "Video File")

    def sequence(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择图片序列", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if paths:
            self.start_source(ImageSequenceSource(paths), "image-sequence", "Image Sequence")

    def stop(self):
        self.stop_capture()
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            if not self.worker.wait(2500):
                self.host.notify("设备仍在退出，已请求停止；请等待设备驱动返回后再重连")
                return False
        self.host.latest = None
        self.host.detection.state.setText("UNKNOWN · 输入已关闭")
        if hasattr(self.host, "fiducial"):
            self.host.fiducial.invalidate()
        return True

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "图像保存目录", str(self.folder))
        if path:
            self.folder = Path(path)
            self.folder_label.setText(path)

    def take(self, on_saved=None):
        try:
            if self.pending_capture:
                return {"pending": True}
            if self.host.latest is None or time.perf_counter()-self.host.metadata.get("monotonic", 0) > 2:
                raise ValueError("没有新鲜输入帧，请先连接输入")
            if not self.host.fiducial.enabled.isChecked():
                raise ValueError("请先在“11 标记校准与打印”启用校正；采集只接受校正识别区")
            identity = self.identity.values()
            self.identity.refresh_names()
            image = self.host.latest.copy()
            token = uuid4().hex
            self.pending_capture = {"token": token, "specimen": identity["specimen_id"], "session": identity["session_id"],
                "identity": identity,
                "folder": self.folder, "camera": self.current_source_id, "condition": self.condition.currentData(),
                "provenance": self.source_kind, "callback": on_saved if callable(on_saved) else None}
            self.capture_timeout.start(3000)
            self.host.fiducial.submit(image, {**self.host.metadata, "capture_token": token})
            self.recent.setText("已锁定当前帧，等待校正成功后成对保存…")
            return {"pending": True}
        except Exception as exc:
            self.stop_capture()
            self.host.notify(f"保存失败：{exc}")
            return None

    def complete_region(self, raw, plane, metadata):
        request = self.pending_capture
        if not request or metadata.get("capture_token") != request["token"]:
            return
        self.pending_capture = None
        self.capture_timeout.stop()
        try:
            if not plane.valid or plane.rectified is None:
                raise ValueError("当前帧校正失败，本次未保存："+plane.reason)
            settings = {**metadata.get("settings", {}), "frame_timestamp": metadata.get("timestamp"),
                "capture_identity": request["identity"],
                "frame_monotonic": metadata.get("monotonic"), "stream_id": metadata.get("stream_id"),
                "fiducial": {"status": "valid", "generation": metadata["fiducial_generation"],
                    "details": plane.details, **metadata.get("roi_context", {})}}
            row_data = self.host.store.capture(plane.rectified, request["folder"], request["specimen"], request["session"],
                request["camera"], settings=settings, condition=request["condition"], provenance=request["provenance"],
                image_space=ROI_SPACE, raw_image=raw)
            self.saved += 1
            self.saved_ids.add(row_data["image_id"])
            self.recent.setText(f"识别区：{row_data['image_path']}\n全景原图：{row_data['raw_image_path']} · 本次已保存 {self.saved} 对")
            self.host.last_capture = row_data
            self.host.statusBar().showMessage(f"已保存同帧原图与干净识别区：{row_data['specimen_id']}", 3500)
            if self.remaining > 0:
                self.remaining -= 1
                if self.remaining == 0:
                    self.stop_capture()
            if request["callback"]:
                request["callback"](row_data)
        except Exception as exc:
            self.stop_capture()
            self.host.notify(f"保存失败：{exc}")

    def forget_capture(self, image_id):
        if image_id in self.saved_ids:
            self.saved_ids.remove(image_id)
            self.saved = max(0, self.saved-1)
        if self.host.last_capture and self.host.last_capture["image_id"] == image_id:
            self.host.last_capture = None
            self.recent.setText("最近一次采集已删除，可重新拍照")

    def cancel_pending(self, reason=""):
        self.capture_timeout.stop()
        if self.pending_capture:
            self.pending_capture = None
            self.recent.setText(reason or "本次待保存帧已取消")
            if reason:
                self.timer.stop()
                self.remaining = 0

    def begin(self, count):
        if self.host.latest is None:
            self.host.notify("请先连接图像输入")
            return
        self.remaining = count if count else -1
        self.timer.start(int(self.interval.value()*1000))
        self.status.setText("定时采集已启动；新实体工件请更改工件编号")

    def scheduled_take(self):
        if not self.pending_capture:
            self.take()

    def stop_capture(self):
        self.timer.stop()
        self.remaining = 0
        self.cancel_pending()


class HardwarePage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.initial, self.actual, self.verified = host, {}, {}, {}
        layout = QVBoxLayout(self)
        note = QLabel("Hardware Capture · 真实相机参数\n数值框仅输入驱动原始值，不代表设备真实范围。回读 0 可能是合法值，也可能是不支持，默认标为未验证。只有发生有效数值变化并匹配回读，才记录为已验证；这仍不能代替观察实际画面。自动曝光值因后端而异，推荐使用驱动属性窗口。")
        note.setWordWrap(True)
        layout.addWidget(note)
        container = QWidget()
        form = QFormLayout(container)
        self.entries, self.labels, self.buttons = {}, {}, []
        for key, (label, _) in CONTROLS.items():
            edit = number(-1e9, 1e9, 0, 4, 1)
            state = QLabel("未连接 / 能力未知")
            apply_button = button("应用并回读", lambda checked=False, k=key: self.apply(k))
            form.addRow(label, row(edit, apply_button, state))
            self.entries[key], self.labels[key] = edit, state
            self.buttons.append(apply_button)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)
        layout.addWidget(row(button("打开驱动属性窗口", lambda: self.command("driver")),
                             button("恢复连接时读数", self.restore), button("启用自动白平衡 / 对焦（须回读）", self.automatic)))
        self.preset_name = QLineEdit("正常曝光")
        self.presets = QComboBox()
        layout.addWidget(row(QLabel("预设名称"), self.preset_name, button("保存已验证设置", self.save_preset),
                             self.presets, button("载入并再次验证", self.load_preset)))
        self.refresh_presets()
        self.disable()

    def reset(self):
        self.initial, self.actual, self.verified = {}, {}, {}
        self.disable()

    def disable(self):
        for control in self.buttons:
            control.setEnabled(False)
        for label in self.labels.values():
            label.setText("未连接 / 能力未知")

    def values(self, values):
        if not values:
            self.disable()
            return
        self.actual = values
        if not self.initial:
            self.initial = values.copy()
        for index, (key, edit) in enumerate(self.entries.items()):
            if key in values and isinstance(values[key], (int, float)) and math.isfinite(values[key]):
                edit.setValue(values[key])
                self.buttons[index].setEnabled(True)
                if key not in self.verified:
                    self.labels[key].setText(f"回读 {values[key]:g} · 可调能力未验证")
            else:
                self.buttons[index].setEnabled(False)
                self.labels[key].setText("不可用：没有有限数值回读")

    def command(self, key, value=None):
        worker = self.host.capture.worker
        if worker and worker.isRunning() and isinstance(worker.source, OpenCVCameraSource):
            worker.command(key, value)
        else:
            self.host.notify("请先打开真实摄像头")

    def apply(self, key):
        self.command(key, self.entries[key].value())

    def feedback(self, result):
        key = result["key"]
        if result["verified"]:
            self.verified[key] = result["actual"]
            self.labels[key].setText(f"已验证回读：{result['actual']:g}")
        elif result["matched"]:
            self.labels[key].setText("回读匹配但无变化，能力未确认")
        else:
            self.labels[key].setText(f"未生效 / 不支持 · 回读 {result['actual']:g}")
            self.host.statusBar().showMessage(f"{CONTROLS[key][0]} 请求 {result['requested']}，回读 {result['actual']}；驱动可能不支持或限制了该值", 8000)

    def restore(self):
        for key in self.verified:
            if key in self.initial:
                self.command(key, self.initial[key])

    def automatic(self):
        self.command("auto_wb", 1)
        self.command("autofocus", 1)

    def refresh_presets(self):
        self.presets.clear()
        self.presets.addItems(self.host.store.presets())

    def save_preset(self):
        if not self.verified:
            self.host.notify("当前没有经过变化及回读验证的参数")
            return
        name = self.preset_name.text().strip()
        if name:
            self.host.store.save_preset(name, {"camera_id": self.host.capture.current_source_id,
                "backend": self.actual.get("backend"), "values": self.verified})
            self.refresh_presets()

    def load_preset(self):
        preset = self.host.store.presets().get(self.presets.currentText())
        if preset:
            if preset["camera_id"] != self.host.capture.current_source_id or preset["backend"] != self.actual.get("backend"):
                self.host.notify("预设与当前摄像头编号 / 后端不匹配；请手动核实设备身份后重新设置")
                return
            for key, value in preset["values"].items():
                self.command(key, value)


class EnhancementPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        layout = QVBoxLayout(self)
        note = QLabel("Digital Augmentation · 校正识别区的软件数字增强\n软件变换不等于真实环境光照变化。保存时先保存同帧全景和干净识别区，再保存识别区增强副本；沿用同一实体工件编号与批次，非几何变换可继承标签。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.controls = {}
        for key, text, low, high, value, step in (
            ("brightness", "亮度", -100, 100, 0, 1), ("contrast", "对比度", .1, 3, 1, .1),
            ("gamma", "Gamma", .1, 4, 1, .1), ("saturation", "饱和度", 0, 3, 1, .1),
            ("noise", "高斯噪声标准差", 0, 50, 0, 1), ("blur", "模糊半径", 0, 5, 0, 1),
            ("temperature", "近似色温偏移", -50, 50, 0, 1), ("seed", "随机种子", 0, 2147483647, 42, 1)):
            edit = number(low, high, value, 0 if key in ("blur", "seed") else 2, step)
            edit.valueChanged.connect(self.update_static)
            form.addRow(text, edit)
            self.controls[key] = edit
        layout.addLayout(form)
        self.original, self.enhanced = Preview("原图"), Preview("增强图")
        layout.addWidget(row(self.original, self.enhanced), 1)
        layout.addWidget(row(button("保存当前帧增强副本及原图", self.save), button("重置增强", self.reset)))

    def settings(self):
        values = {k: edit.value() for k, edit in self.controls.items()}
        values["blur"], values["seed"] = int(values["blur"]), int(values["seed"])
        return Settings(**values)

    def display(self, image):
        self.current_image = image
        self.original.display(image)
        self.enhanced.display(enhance(image, self.settings()))

    def update_static(self):
        if getattr(self, "current_image", None) is not None:
            self.display(self.current_image)

    def unavailable(self):
        self.current_image = None
        self.original.unavailable("等待当前帧有效识别区")
        self.enhanced.unavailable("等待当前帧有效识别区")

    def reset(self):
        for key, value in Settings().dict().items():
            self.controls[key].setValue(value)

    def save(self):
        def save_augmented(parent):
            try:
                from app.common.io import read_image
                settings = self.settings()
                augmented = enhance(read_image(parent["image_path"]), settings)
                result = self.host.store.capture(augmented, self.host.data_root / "augmented", parent["specimen_id"], parent["session_id"],
                    parent["camera_id"], settings=json.loads(parent["actual_camera_settings"]), augmentation=settings.dict(), original_id=parent["image_id"])
                self.host.statusBar().showMessage(f"增强副本已保存，来源关联：{result['original_image_id']}", 6000)
            except Exception as exc:
                self.host.notify(str(exc))
        self.host.capture.take(on_saved=save_augmented)
