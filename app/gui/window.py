from copy import deepcopy
import time
from pathlib import Path
import yaml
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QListWidget, QStackedWidget, QMessageBox
from app.common.io import ROOT
from app.database.store import Store
from app.calibration.service import Calibration
from app.camera.sources import ImageSequenceSource
from app.dataset.synthetic import populate
from app.gui.capture import CapturePage, HardwarePage, EnhancementPage
from app.gui.dataset import DatasetPage, AutoAnnotationPage
from app.gui.annotation import AnnotationPage
from app.gui.measurement import MeasurementPage
from app.gui.training import TrainingPage
from app.gui.detection import DetectionPage, ReportsPage
from app.gui.fiducial import FiducialPage
from app.gui.session import CalibrationSession


class MainWindow(QMainWindow):
    def __init__(self, data_root=None, auto_probe=True, config_path=None):
        super().__init__()
        self.setWindowTitle("GearVision · 齿轮视觉检测实验平台")
        self.resize(1500, 1000)
        self.setMinimumSize(1100, 780)
        self.data_root = Path(data_root or ROOT / "data").resolve()
        self.store = Store(self.data_root / "gearvision.sqlite3")
        self.calibration = Calibration()
        self.latest, self.metadata, self.last_capture = None, {}, None
        self.closing = False
        self.setStyleSheet('''
            QMainWindow,QWidget {font-family: 'Microsoft YaHei UI'; font-size:13px; color:#23334a; background:#f4f7fb;}
            QPushButton {background:#e6edf7; border:1px solid #c8d6e8; padding:8px 10px; border-radius:5px;}
            QPushButton:hover {background:#d2e4fc; border-color:#5b91d4;}
            QPushButton:disabled {color:#98a6b9;}
            QLineEdit,QComboBox,QDoubleSpinBox,QTextEdit,QListWidget {background:white; border:1px solid #d1dce9; border-radius:4px; padding:5px;}
            QListWidget::item {padding:8px;}
            QListWidget::item:selected {background:#dceaff; color:#184a87;}
            QProgressBar {border:1px solid #cfdae8; border-radius:4px; text-align:center;}
            QProgressBar::chunk {background:#3b82f6;}
        ''')
        center = QWidget()
        horizontal = QHBoxLayout(center)
        self.setCentralWidget(center)
        sidebar = QWidget()
        sidebar.setFixedWidth(205)
        left = QVBoxLayout(sidebar)
        title = QLabel("GEARVISION")
        title.setStyleSheet("font-size:23px; font-weight:700; color:#1d4f91; padding:16px 0;")
        left.addWidget(title)
        self.navigation = QListWidget()
        self.navigation.addItems(["01  摄像头与采集", "02  硬件参数", "03  数字图像增强", "04  数据集管理", "05  检测框标注", "06  自动建议标注", "07  YOLO 训练", "08  实时检测", "09  外径测量与标定", "10  实验结果与报告", "11  标记校准与打印"])
        left.addWidget(self.navigation, 1)
        import platform
        edition='RK3588 部署版' if platform.machine()=='aarch64' else 'Windows 开发版 0.1'
        footer = QLabel(f"先进检测技术与仪表\n{edition}\n\n无数据时请先采集\n合成演示不代表真实精度")
        footer.setStyleSheet("color:#748397; padding:10px 0;")
        left.addWidget(footer)
        horizontal.addWidget(sidebar)
        self.stack = QStackedWidget()
        horizontal.addWidget(self.stack, 1)
        self.hardware = HardwarePage(self)
        self.enhancement = EnhancementPage(self)
        self.capture = CapturePage(self)
        self.capture.folder = self.data_root / "raw"
        self.capture.folder_label.setText(str(self.capture.folder))
        self.dataset = DatasetPage(self)
        self.annotation = AnnotationPage(self.store, self.notify)
        self.auto_annotation = AutoAnnotationPage(self)
        self.training = TrainingPage(self)
        self.detection = DetectionPage(self)
        self.measurement = MeasurementPage(self)
        self.reports = ReportsPage(self)
        self.fiducial = FiducialPage(self)
        for page in (self.capture, self.hardware, self.enhancement, self.dataset, self.annotation,
                     self.auto_annotation, self.training, self.detection, self.measurement, self.reports, self.fiducial):
            self.stack.addWidget(page)
        self.apply_defaults(config_path)
        self.navigation.currentRowChanged.connect(self.navigate)
        self.navigation.setCurrentRow(0)
        self.statusBar().showMessage("待采集 · 模型未加载 · 平面比例未标定")
        self.watchdog = QTimer(self)
        self.watchdog.setInterval(1000)
        self.watchdog.timeout.connect(self.check_stale)
        self.watchdog.start()
        self.session = CalibrationSession(self)
        self.session.restore()
        if auto_probe:
            QTimer.singleShot(500, self.capture.scan)

    def apply_defaults(self, config_path=None):
        path = Path(config_path) if config_path else ROOT / "configs/default.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
        camera, measurement = cfg.get("camera", {}), cfg.get("measurement", {})
        self.capture.select_camera(camera.get("index", 0))
        self.capture.resolution.setCurrentText(camera.get("resolution", "1280×720"))
        self.capture.fps.setValue(camera.get("fps", 30))
        self.measurement.nominal.setValue(measurement.get("nominal_diameter_mm", 60))
        self.measurement.tolerance.setValue(measurement.get("tolerance_mm", .5))
        inference, training = cfg.get("inference", {}), cfg.get("training", {})
        self.detection.confidence.setValue(inference.get("confidence", .25))
        self.detection.defect.setValue(inference.get("defect_threshold", .4))
        self.detection.device.setCurrentText(str(inference.get("device", "0")))
        self.detection.geometry_profile=inference.get('geometry_profile','legacy')
        if inference.get('weights'):
            weights=Path(inference['weights']);self.detection.weights.setText(str(weights if weights.is_absolute() else ROOT/weights))
        self.training.model.setCurrentText(training.get("model", "yolo11n.pt"))
        for key in ("epochs", "batch", "imgsz"):
            if key in training:
                getattr(self.training, key).setValue(training[key])
        self.training.lr.setValue(training.get("lr0", .01))
        self.training.device.setCurrentText(str(training.get("device", "0")))

    def notify(self, text):
        if not self.closing:
            QMessageBox.information(self, "GearVision", text)

    def navigate(self, index):
        self.stack.setCurrentIndex(index)
        if index == 3:
            self.dataset.refresh()
        elif index == 4:
            self.annotation.refresh()
        elif index == 8:
            self.measurement.refresh()
        elif index == 9:
            self.reports.refresh()
        elif index == 10:
            self.fiducial.refresh()

    def calibration_updated(self):
        self.fiducial.changed()
        self.fiducial.refresh()
        self.measurement.refresh()

    def on_frame(self, image, metadata):
        worker = self.capture.worker
        if worker is None or not worker.isRunning() or metadata.get("stream_id") != worker.stream_id:
            return  # 丢弃关闭或重连前已排队的旧帧，避免原图与相机元数据错配。
        self.latest, self.metadata = image, metadata
        try:
            self.session.try_bind(image, metadata)
            # 开启校正后由异步校正结果独占采集预览，避免原图与去畸变图交替覆盖。
            if self.navigation.currentRow() == 0 and not self.fiducial.enabled.isChecked():
                self.capture.preview.display(image)
            if self.navigation.currentRow() == 2 and not self.fiducial.enabled.isChecked():
                self.enhancement.unavailable()
            if self.navigation.currentRow() == 10 and not self.fiducial.enabled.isChecked():
                self.fiducial.raw_preview.display(image)
            self.capture.status.setText(f"{image.shape[1]} × {image.shape[0]} · 实际预览 {metadata['actual_fps']} FPS · {self.capture.source_kind} · 本次已保存 {self.capture.saved} 对")
            inference = self.detection.worker
            if self.navigation.currentRow()==7 and self.detection.preview_unverified:
                # 仅更新当前相机像素；不将全景交给识别、保存或毫米测量。
                self.detection.preview.display(image)
                self.detection.preview.set_notice('当前帧不可靠 · 等待有效识别区')
            if self.fiducial.enabled.isChecked():
                self.fiducial.submit(image, metadata)
            elif self.navigation.currentRow() == 7:
                self.detection.invalidate("请启用标记校正，等待有效识别区", metadata.get('monotonic',0), display_image=image)
        finally:
            if worker:
                worker.acknowledge()

    def check_stale(self):
        if self.latest is not None and time.perf_counter()-self.metadata.get("monotonic", 0) > 3:
            self.latest = None
            self.capture.stop_capture()
            self.detection.state.setText("UNKNOWN · 输入断流")
            self.fiducial.invalidate("输入断流")
        if self.fiducial.enabled.isChecked() and self.fiducial.last and time.perf_counter()-self.fiducial.last[3].get("monotonic", 0) > 2:
            self.fiducial.invalidate("标记解算结果已过期")

    def effective_calibration(self):
        cal = self.calibration
        if cal.camera_id and cal.camera_id != self.capture.current_source_id:
            return Calibration()  # 文件参考图比例不得直接套到不同真实相机。
        if cal.camera_stream_id and cal.camera_stream_id != self.metadata.get("stream_id"):
            return Calibration()  # 相机重连后需显式核实内参与设备，不能仅靠可能变化的编号。
        current = self.metadata.get("settings", {})
        if cal.camera_device_id and current.get("device_id") != cal.camera_device_id:
            return Calibration()
        if cal.image_size and self.latest is not None and list(self.latest.shape[1::-1]) != cal.image_size:
            return Calibration()
        # 对焦和变焦会改变尺度；已知设置改变后不沿用毫米比例。
        for key in ("focus", "autofocus"):
            if key in (cal.lens_settings or {}) and current.get(key) != cal.lens_settings[key]:
                return Calibration()
        return cal

    def demo(self):
        try:
            rows = populate(self.store, self.data_root / "synthetic")
            self.capture.start_source(ImageSequenceSource([r["image_path"] for r in rows]), "synthetic", "SYNTHETIC TEST DATA")
            self.statusBar().showMessage("SYNTHETIC TEST DATA · 仅用于软件流程测试；没有加载 YOLO 模型", 10000)
        except Exception as exc:
            self.notify(str(exc))

    def closeEvent(self, event):
        if self.annotation.canvas.dirty:
            self.annotation.save("manual_pending")
            if self.annotation.canvas.dirty:
                event.ignore()
                return
        from PySide6.QtCore import QProcess
        if self.training.process.state() != QProcess.ProcessState.NotRunning:
            self.training.stop()
            self.notify("已请求训练安全停止。请等待当前 epoch 完成、断点保存后再关闭窗口。")
            event.ignore()
            return
        if self.auto_annotation.job and self.auto_annotation.job.isRunning():
            self.auto_annotation.stop()
            if not self.auto_annotation.job.wait(2500):
                self.notify("自动建议任务仍在退出，请稍后关闭")
                event.ignore()
                return
        if self.capture.probe and self.capture.probe.isRunning():
            self.capture.probe.requestInterruption()
            if not self.capture.probe.wait(2500):
                self.notify("摄像头搜索正在退出，请等待设备驱动返回后关闭")
                event.ignore()
                return
        try:
            self.session.save()
            self.capture.identity.save(self.capture.condition.currentData())
        except (OSError, ValueError, TypeError) as exc:
            self.notify(f"退出前自动保存内参与设置失败：{exc}；请检查数据目录后重新关闭")
            event.ignore()
            return
        if not self.capture.stop() or not self.detection.stop() or not self.fiducial.shutdown():
            event.ignore()
            return
        self.closing = True
        if self.detection.trace:self.detection.trace.close()
        event.accept()
