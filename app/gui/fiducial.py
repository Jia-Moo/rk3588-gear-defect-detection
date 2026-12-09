"""可打印标定板、镜头标定、逐帧坐标解算工作区。"""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import hashlib
import json
import time
from uuid import uuid4
import cv2
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QFormLayout, QComboBox, QLabel,
    QCheckBox, QFileDialog, QTextEdit, QScrollArea)
from app.calibration.targets import TARGETS
from app.calibration.plane import PlaneOptions, PlaneResult
from app.calibration.worker import PlaneWorker, CharucoJob
from app.common.io import ROOT, read_image, write_image_new, write_json
from app.measurement.diameter import measure_on_board
from app.gui.widgets import row, button, number, Preview
from app.gui.stability import CirclePreviewFilter


class FiducialPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.worker, self.calibration_job = None, None
        self.generation, self.last = 0, None
        self.circle_filter = CirclePreviewFilter()
        self.paths, self.capture_context = [], None
        self.capture_session = datetime.now().strftime("%Y%m%d_%H%M%S")
        layout = QVBoxLayout(self)
        note = QLabel("标记校准与标准纸张打印\n内参与本页设置在退出时自动保存，下次启动自动恢复。第 1 页标定镜头，第 2 页作为日常测量底板。按 PDF 的原纸型 100% 打印，不使用适合页面。测量仍需保证平整、对焦固定和正确的工件高度；重采样不能提高真实光学分辨率。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.paper = QComboBox()
        self.paper.addItems(TARGETS)
        self.measured_x, self.measured_y = number(50, 150, 100, 3, .01), number(50, 150, 100, 3, .01)
        self.print_confirmed = QCheckBox("已用尺核验本纸型横、纵 100 mm 参考线，读数填写在左侧")
        layout.addWidget(row(QLabel("纸型"), self.paper, button("打开两页打印 PDF", self.open_pdf),
            QLabel("横线实测 mm"), self.measured_x, QLabel("纵线实测 mm"), self.measured_y))
        layout.addWidget(row(self.print_confirmed, button("打开黑底打印版", self.open_black_pdf)))
        layout.addWidget(row(button("保存当前原始标定帧", self.capture_calibration),
            button("导入 ChArUco 照片", self.import_calibration), button("清空本次照片列表", self.clear_paths),
            button("开始多视角内参标定", self.start_calibration), button("导入其他内参", host.measurement.load_calibration)))
        self.frames_label = QLabel("标定照片 0 张；建议 20 张，至少 12 张有效且有不同倾角，覆盖画面四周")
        layout.addWidget(self.frames_label)
        self.lens_state = QLabel("内参尚未标定")
        layout.addWidget(row(self.lens_state, button("确认内参与当前相机一致并绑定", self.bind_current),
            button("导出镜头内参", host.measurement.save_calibration)))
        self.mode = QComboBox()
        self.mode.addItem("尚未确认测量平面（禁止毫米判定）", "unconfirmed")
        self.mode.addItem("标记平面与齿顶等高（已实际确认）", "coplanar")
        self.mode.addItem("齿顶高于标记平面：使用实测高度补偿", "height_compensated")
        self.height = number(0, 100, 5, 3, .1)
        self.enabled = QCheckBox("启用逐帧标记校正与外径测量")
        layout.addWidget(row(self.mode, QLabel("实测高度 mm"), self.height, self.enabled))
        self.diameter_mode = QComboBox()
        self.diameter_mode.addItem("齿顶最大跨距（与卡尺对比）", "max_span")
        self.diameter_mode.addItem("拟合齿顶圆（平均圆径）", "fitted_circle")
        layout.addWidget(row(QLabel("外径定义"), self.diameter_mode))
        self.state = QLabel("未启用 · 模型未加载时仍可独立测量外径")
        self.state.setStyleSheet("font-size:17px; font-weight:600; color:#1d4f91;")
        self.state.setWordWrap(True)
        layout.addWidget(self.state)
        self.raw_preview = Preview("原始视角与识别标记（预览去畸变，磁盘仍保留原始帧）")
        self.rectified_preview = Preview("校正后的中央测量区")
        layout.addWidget(row(self.raw_preview, self.rectified_preview), 1)
        self.measurement_label = QLabel("外径：不可用")
        self.measurement_label.setWordWrap(True)
        layout.addWidget(self.measurement_label)
        layout.addWidget(QLabel("最大跨距模式：橙圈为可信齿顶外包圆，绿线为最大跨距；平均圆模式：橙圈为平均拟合圆。数值与判定均为当前帧实测。"))
        layout.addWidget(row(button("保存当前校正图、原图与测量记录", self.save_current),
            button("前往硬件参数 / 关闭自动对焦", lambda: host.navigation.setCurrentRow(1))))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(115)
        self.log.document().setMaximumBlockCount(250)
        layout.addWidget(self.log)
        self.paper.currentTextChanged.connect(self.paper_changed)
        self.enabled.toggled.connect(self.changed)
        for control in (self.measured_x, self.measured_y, self.height):
            control.valueChanged.connect(self.changed)
        self.mode.currentIndexChanged.connect(self.changed)
        self.diameter_mode.currentIndexChanged.connect(self.changed)
        self.print_confirmed.toggled.connect(self.changed)

    def options(self):
        return PlaneOptions(paper=self.paper.currentText(), scale_xy=(self.measured_x.value()/100, self.measured_y.value()/100),
            print_confirmed=self.print_confirmed.isChecked(), plane_mode=self.mode.currentData(), height_mm=self.height.value(),
            diameter_mode=self.diameter_mode.currentData())

    def changed(self, *_):
        self.host.capture.cancel_pending("校正设置已变化，本次待保存帧已取消")
        self.host.detection.invalidate("校正设置已变化，等待新的识别区")
        self.host.enhancement.unavailable()
        self.circle_filter.reset()
        self.generation += 1
        self.last = None
        self.rectified_preview.unavailable("校正设置已变化，等待有效识别区" if self.enabled.isChecked() else "校正已关闭")
        self.measurement_label.setText("外径：等待当前设置下的新帧")
        if self.enabled.isChecked():
            if self.worker is None:
                self.worker = PlaneWorker()
                self.worker.result.connect(self.on_result)
                self.worker.start()
            self.state.setText("等待有效镜头内参、测量板标记和打印 / 平面确认")
        else:
            self.state.setText("标记校正已关闭 · 原有固定比例测量仍可单独使用")

    def paper_changed(self, *_):
        self.print_confirmed.setChecked(False)
        self.clear_paths()
        self.changed()

    def open_pdf(self):
        path = ROOT / "output/pdf" / f"gearvision_targets_{self.paper.currentText()}.pdf"
        if not path.is_file():
            self.host.notify("未找到打印 PDF，请先运行 scripts/generate_targets.py")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_black_pdf(self):
        path = ROOT / "output/pdf/black_background" / f"gearvision_targets_{self.paper.currentText()}_black.pdf"
        if not path.is_file():
            self.host.notify("未找到黑底打印版，请先生成对应文件")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def refresh(self):
        cal = self.host.calibration
        bound = self.host.latest is not None and cal.camera_stream_id and cal.camera_stream_id == self.host.metadata.get("stream_id")
        self.lens_state.setText(f"内参：{cal.method} · RMS {cal.rms:.3f}px · {cal.accepted_views} 张 · 相机 {cal.camera_id or '未绑定'}" if cal.rms is not None
            else "内参已载入，需确认相机和光学条件" if cal.camera_matrix is not None else "内参尚未标定：需先采集 ChArUco 多视角照片")
        if cal.camera_matrix is not None:
            self.lens_state.setText(self.lens_state.text()+(" · 已绑定当前输入" if bound else " · 需绑定当前输入"))

    def capture_calibration(self):
        try:
            if self.host.latest is None or time.perf_counter()-self.host.metadata.get("monotonic", 0) > 2:
                raise ValueError("请先打开相机并获得新鲜原始帧")
            if self.host.metadata.get("settings", {}).get("autofocus") == 1:
                raise ValueError("请先关闭自动对焦并固定焦距，再采集标定照片")
            _, charuco_ids, _, _ = cv2.aruco.CharucoDetector(TARGETS[self.paper.currentText()].charuco()).detectBoard(self.host.latest)
            if charuco_ids is None or len(charuco_ids) < 12:
                raise ValueError("当前帧没有足够的本纸型 ChArUco 角点；请使用 PDF 第 1 页并调整距离与清晰度")
            context = {"camera_id": self.host.capture.current_source_id,
                "settings": self.host.metadata.get("settings", {}).copy(), "paper": self.paper.currentText(),
                "stream_id": self.host.metadata.get("stream_id", "")}
            if self.capture_context and (context["camera_id"] != self.capture_context["camera_id"] or context["stream_id"] != self.capture_context.get("stream_id") or any(
                context["settings"].get(k) != self.capture_context["settings"].get(k) for k in ("focus", "autofocus", "width", "height"))):
                raise ValueError("相机或镜头设置发生变化，请清空本次列表后重新采集")
            self.capture_context = context
            folder = self.host.data_root / "calibration/charuco" / self.capture_session
            uid = uuid4().hex
            path = folder / f"{uid}.png"
            write_image_new(path, self.host.latest)
            write_json(path.with_suffix(".json"), context)
            self.paths.append(path)
            self.frames_label.setText(f"标定照片 {len(self.paths)} 张 · 保存的是原始帧，请移动、倾斜标定板后再拍下一张")
        except Exception as exc:
            self.host.notify(str(exc))

    def import_calibration(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "导入同一镜头设置、同分辨率的本纸型 ChArUco 照片", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if paths:
            self.paths.extend(Path(p) for p in paths)
            self.capture_context = None
            self.frames_label.setText(f"标定照片 {len(self.paths)} 张 · 导入照片完成后须确认与当前相机一致再绑定")

    def clear_paths(self):
        self.paths, self.capture_context = [], None
        self.capture_session = datetime.now().strftime("%Y%m%d_%H%M%S")
        if hasattr(self, "frames_label"):
            self.frames_label.setText("标定照片 0 张 · 建议 20 张不同位置和倾角")

    def start_calibration(self):
        if self.calibration_job and self.calibration_job.isRunning():
            return
        if not self.print_confirmed.isChecked():
            self.host.notify("请先实测本纸型的横、纵 100 mm 参考线并确认")
            return
        self.calibration_job = CharucoJob(self.paths, TARGETS[self.paper.currentText()], self.options().scale_xy)
        self.job_context = deepcopy(self.capture_context)
        self.calibration_job.progress.connect(self.log.append)
        self.calibration_job.failed.connect(lambda message: self.log.append("标定未通过："+message))
        self.calibration_job.done.connect(self.calibrated)
        self.log.append("开始多视角标定；照片不足、覆盖不足或误差过大时会拒绝结果。")
        self.calibration_job.start()

    def calibrated(self, calibration):
        if self.job_context:
            calibration.camera_id = self.job_context["camera_id"]
            calibration.lens_settings = self.job_context["settings"]
            calibration.camera_stream_id = self.job_context.get("stream_id", "")
            calibration.camera_device_id = self.job_context["settings"].get("device_id", "")
        self.host.calibration = calibration
        self.host.calibration_updated()
        self.log.append(f"内参标定通过，RMS={calibration.rms:.3f}px，有效照片 {calibration.accepted_views} 张。请保存内参。")

    def bind_current(self):
        if self.host.latest is None or self.host.calibration.camera_matrix is None:
            self.host.notify("需要有效镜头内参和已连接的输入")
            return
        if list(self.host.latest.shape[1::-1]) != self.host.calibration.image_size:
            self.host.notify("当前相机分辨率与标定不一致，请重设分辨率或重新标定")
            return
        self.host.calibration.camera_id = self.host.capture.current_source_id
        self.host.calibration.lens_settings = self.host.metadata.get("settings", {}).copy()
        self.host.calibration.camera_stream_id = self.host.metadata.get("stream_id", "")
        self.host.calibration.camera_device_id = self.host.metadata.get("settings", {}).get("device_id", "")
        self.host.calibration_updated()

    def submit(self, image, metadata):
        if not self.enabled.isChecked() or self.worker is None:
            return
        metadata={**metadata,'render_plane_overlay':self.host.navigation.currentRow() in (0,10)}
        import os
        inference=self.host.detection.worker
        demand=(os.environ.get('GEARVISION_PLANE_BACKPRESSURE')=='1' and self.host.navigation.currentRow()==7
                and inference is not None and inference.isRunning() and not metadata.get('capture_token'))
        if demand and inference.frames.full():return
        if demand:metadata={**metadata,'one_plane_at_a_time':True}
        cal = deepcopy(self.host.effective_calibration())
        options = self.options()
        block = ""
        original = self.host.calibration
        if original.camera_matrix is None:
            block = "尚无有效镜头内参；请先进行 ChArUco 标定或载入内参"
        elif metadata.get("settings", {}).get("autofocus") == 1:
            block = "请关闭自动对焦，固定焦距并核实内参后重新绑定"
        elif original.camera_id != self.host.capture.current_source_id or original.camera_stream_id != metadata.get("stream_id"):
            block = "当前相机尚未绑定，或已重新连接；核实后点击“确认内参与当前相机一致并绑定”"
        elif cal.camera_matrix is None:
            block = "当前镜头设置与内参不一致，请核实对焦等设置并重新标定 / 绑定"
        self.worker.submit(image, cal, options, {**metadata, "fiducial_generation": self.generation, "fiducial_enabled": True,
            "roi_context": {"options": asdict(options), "calibration": asdict(cal)},
            "calibration_block_reason": block,
            "specimen_id": self.host.capture.specimen.text(), "nominal": self.host.measurement.nominal.value(),
            "tolerance": self.host.measurement.tolerance.value(), "confidence": self.host.detection.confidence.value(),
            "defect_threshold": self.host.detection.defect.value(), "provenance": self.host.capture.source_kind})

    def on_result(self, raw, plane, metadata):
        try:
            self.accept_result(raw, plane, metadata)
        finally:
            if self.worker:
                self.worker.acknowledge()

    def accept_result(self, raw, plane, metadata):
        current = self.host.capture.worker
        if not self.enabled.isChecked() or current is None or not current.isRunning() or self.host.latest is None or metadata.get("stream_id") != current.stream_id or metadata.get("fiducial_generation") != self.generation or time.perf_counter()-metadata.get("monotonic", 0) > 2:
            return
        self.host.capture.complete_region(raw, plane, metadata)
        # 拍照锁定帧可能较早；保存它自己的配对图，但不倒退实时结果。
        if self.last and metadata.get("monotonic", 0) < self.last[3].get("monotonic", 0):
            return
        inference=self.host.detection.worker
        if self.host.navigation.currentRow()==7 and inference and inference.isRunning():
            from app.measurement.diameter import Measurement
            measured=Measurement(reason='当前帧直径由实时检测线程计算',coordinate_space='rectified_board_roi')
        else:
            measured = measure_on_board(plane, metadata["nominal"], metadata["tolerance"])
        circle_center,circle_diameter,circle_label=measured.preview_circle()
        circle = self.circle_filter.update(circle_center, circle_diameter,
            (metadata.get("stream_id"), self.generation, plane.details.get("board_id")), metadata.get("monotonic", 0))
        self.refresh()
        self.last = (raw, plane, measured, metadata)
        self.state.setText(("校正有效 · " if plane.valid else "毫米测量不可用 · ")+plane.reason)
        if measured.diameter_mm is not None:
            definition = "齿顶最大跨距" if measured.diameter_method == "max_span" else "拟合圆直径"
            self.measurement_label.setText(f"{definition} {measured.diameter_mm:.3f} mm · 尺寸 {measured.status} · {circle_label} {measured.preview_circle_mm():.3f} mm · 原始采样 {plane.details['native_pixels_per_mm']:.2f}px/mm · 倾角 {plane.details['tilt_deg']:.1f}° · 重投影 {plane.details['reprojection_rms_px']:.3f}px")
        else:
            self.measurement_label.setText("外径不可用："+measured.reason)
        if self.host.navigation.currentRow() in (0, 10):
            self.raw_preview.display(plane.ensure_overlay())
            if self.host.navigation.currentRow() == 0:
                self.host.capture.preview.display(plane.ensure_overlay())
            if plane.valid and plane.rectified is not None:
                preview = plane.rectified.copy()
                if circle:
                    center, radius = circle
                    cv2.circle(preview, tuple(round(v) for v in center), round(radius), (0, 180, 255), 2)
                if measured.span_endpoints and measured.diameter_method == "max_span":
                    start, end = measured.span_endpoints
                    cv2.line(preview, tuple(round(v) for v in start), tuple(round(v) for v in end), (0, 210, 0), 1)
                self.rectified_preview.display(preview)
                if measured.diameter_mm is None:
                    self.rectified_preview.set_notice("当前帧外径不可用："+measured.reason)
        if not plane.valid or plane.rectified is None:
            self.rectified_preview.display(raw)
            self.rectified_preview.set_notice("当前帧不可靠 · 无法校正："+plane.reason)
            self.host.detection.invalidate("校正不可用："+plane.reason, metadata.get("monotonic", 0), display_image=raw)
            self.host.enhancement.unavailable()
            return
        if self.host.detection.preview_unverified:
            self.host.detection.preview.display(plane.rectified)
            self.host.detection.preview_unverified=False
        if self.host.navigation.currentRow() == 2:
            self.host.enhancement.display(plane.rectified)
        inference = self.host.detection.worker
        if inference and inference.isRunning():
            if metadata["confidence"] <= metadata["defect_threshold"]:
                inference.submit(raw, deepcopy(self.host.effective_calibration()), metadata["nominal"], metadata["tolerance"],
                                 metadata["confidence"], metadata, plane)
            else:
                self.host.detection.invalidate("预测阈值高于缺陷判定阈值", metadata.get("monotonic", 0))
        elif self.host.navigation.currentRow() == 7:
            self.host.detection.preview.display(plane.rectified)
            self.host.detection.state.setText("UNKNOWN · 识别区有效，模型未加载")

    def invalidate(self, reason="输入已关闭 / 基准已过期"):
        self.host.capture.cancel_pending(reason+"，本次待保存帧已取消")
        self.host.detection.invalidate(reason)
        self.host.enhancement.unavailable()
        self.circle_filter.reset()
        self.last = None
        self.generation += 1
        self.rectified_preview.unavailable(reason)
        if self.enabled.isChecked():
            self.state.setText("毫米测量不可用 · "+reason)
            self.measurement_label.setText("外径不可用")
        self.refresh()

    def save_current(self):
        if self.last is None or time.perf_counter()-self.last[3].get("monotonic", 0) > 2:
            self.host.notify("没有新鲜的当前帧校正结果")
            return
        try:
            raw, plane, measured, metadata = self.last
            folder = ROOT / "runs/plane_results" / uuid4().hex
            write_image_new(folder / "raw.png", raw)
            write_image_new(folder / "markers.png", plane.ensure_overlay())
            if plane.rectified is not None:
                write_image_new(folder / "rectified.png", plane.rectified)
            record = {"工件编号": metadata["specimen_id"], "时间": metadata["timestamp"],
                "外径测量值": measured.diameter_mm, "像素外径": measured.diameter_px, "尺寸判定": measured.status,
                "外径定义": measured.diameter_method, "拟合圆直径": measured.fitted_diameter_mm,
                "可信齿顶外包圆直径":measured.enclosing_diameter_mm,"显示圆定义":measured.preview_circle()[2],
                "齿顶最大跨距": measured.maximum_span_mm, "轮廓质量": measured.quality,
                "标称外径": metadata["nominal"], "尺寸偏差": measured.diameter_mm-metadata["nominal"] if measured.diameter_mm is not None else None,
                "综合判定": "UNKNOWN", "原因": measured.reason, "标记校正": plane.details,
                "原始图像": str(folder / "raw.png"), "坐标空间": measured.coordinate_space,
                "相机参数": metadata.get("settings"), "来源": metadata["provenance"]}
            write_json(folder / "result.json", record)
            self.host.store.add_record(record)
            self.host.statusBar().showMessage(f"原图、校正图与测量记录已保存：{folder}", 6000)
        except Exception as exc:
            self.host.notify(str(exc))

    def shutdown(self):
        if self.calibration_job and self.calibration_job.isRunning() and not self.calibration_job.wait(2500):
            self.host.notify("内参标定仍在计算，请完成后再关闭窗口")
            return False
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            if not self.worker.wait(2500):
                self.host.notify("平面解算正在退出，请稍后关闭")
                return False
        return True
