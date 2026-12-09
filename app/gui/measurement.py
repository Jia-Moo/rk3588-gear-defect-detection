from dataclasses import asdict
import json
from pathlib import Path
import cv2
from PySide6.QtWidgets import QWidget, QVBoxLayout, QFormLayout, QLabel, QLineEdit, QTextEdit, QFileDialog
from app.common.io import ROOT, read_image
from app.calibration.service import Calibration, calibrate_chessboard
from app.measurement.diameter import measure, measure_on_board
from app.gui.widgets import Preview, row, button, number


class MeasurementPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.image, self.image_path = host, None, ""
        layout = QVBoxLayout(self)
        note = QLabel("齿顶圆外径测量与标定\n固定俯视相机、工作距离、测量平面和焦距。参考物须放在齿轮顶面对应的高度；变更相机、分辨率、对焦或工件高度后需重新标定。透视倾斜、杂乱背景、多工件或轮廓截断会使结果不可用。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.state = QLabel("未标定：只提供像素直径，不能给出尺寸 PASS")
        layout.addWidget(self.state)
        form = QFormLayout()
        self.nominal = number(.1, 1000, 60, 3, .1)
        self.tolerance = number(0, 100, .5, 3, .1)
        self.truth = number(0, 1000, 0, 3, .01)
        form.addRow("标称 / 公差 / 卡尺真值（0=未录入）mm", row(self.nominal, self.tolerance, self.truth))
        self.reference_mm = number(.001, 10000, 60, 4)
        self.reference_px = number(.001, 100000, 400, 4)
        self.reference_note = QLineEdit()
        self.reference_note.setPlaceholderText("输入参考物实测尺寸、测量平面、工作距离等说明；禁止直接把 CAD 标称值当真值")
        form.addRow("参考物实测 mm / 去畸变图上像素长度", row(self.reference_mm, self.reference_px))
        form.addRow("参考条件说明", self.reference_note)
        layout.addLayout(form)
        layout.addWidget(row(button("读取图片", self.load_image), button("使用当前原始帧", self.use_frame),
                             button("设置当前平面比例", self.scale), button("保存标定", self.save_calibration),
                             button("载入标定", self.load_calibration), button("清除标定", self.clear)))
        self.columns, self.rows = number(3, 30, 9, 0), number(3, 30, 6, 0)
        self.square = number(.1, 100, 10, 3)
        layout.addWidget(row(QLabel("棋盘内角点 列 / 行 / 方格 mm"), self.columns, self.rows, self.square,
                             button("棋盘格图像标定内参（≥8张）", self.chessboard)))
        self.preview = Preview("加载原始图像或使用当前帧后测量")
        layout.addWidget(self.preview, 1)
        layout.addWidget(row(button("测量外径", self.run), button("保存本次测量记录", self.save_record)))
        self.summary = QLabel("尚未测量 · 未标定时只显示像素值")
        self.summary.setStyleSheet("font-size:19px; font-weight:600; color:#1d4f91;")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.result = QTextEdit()
        self.result.setReadOnly(True)
        self.result.setMaximumHeight(160)
        layout.addWidget(self.result)
        self.last_result = None

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择原始图像", str(ROOT / "data"), "图片 (*.png *.jpg *.jpeg *.bmp)")
        if path:
            try:
                self.image = read_image(path)
                self.image_path = path
                self.last_result = None
                self.summary.setText("待测量 · 已载入新图像")
                self.preview.display(self.host.calibration.correct(self.image))
            except Exception as exc:
                self.host.notify(str(exc))

    def use_frame(self):
        if self.host.latest is not None:
            self.image = self.host.latest.copy()
            self.image_path = "live:"+self.host.capture.current_source_id
            self.last_result = None
            self.summary.setText("待测量 · 已使用当前原始帧")
            self.preview.display(self.image)
        else:
            self.host.notify("当前没有输入帧")

    def scale(self):
        try:
            if self.image is None:
                raise ValueError("请先载入参考图像 / 当前原始帧")
            if not self.reference_note.text().strip():
                raise ValueError("请填写参考条件说明，确认参考物与齿轮顶面处于同一测量平面")
            self.host.calibration.set_scale(self.reference_mm.value(), self.reference_px.value(), self.image.shape[1::-1], self.reference_note.text())
            self.host.calibration.camera_id = self.host.capture.current_source_id if self.image_path.startswith("live:") else "file-reference"
            self.host.calibration.lens_settings = self.host.metadata.get("settings", {}).copy() if self.image_path.startswith("live:") else {}
            self.refresh()
            self.host.calibration_updated()
        except Exception as exc:
            self.host.notify(str(exc))

    def refresh(self):
        cal = self.host.calibration
        if hasattr(self.host, "fiducial") and self.host.fiducial.enabled.isChecked():
            self.state.setText("已启用标记板模式：每帧解算测量坐标；缺少本帧有效基准时不使用旧的固定比例")
            return
        self.state.setText(f"平面比例 {cal.mm_per_pixel:.6f} mm/px · {cal.image_size} · {cal.reference_note}" if cal.mm_per_pixel else "平面比例未标定：毫米值不可用" + (f"；已有内参 RMS={cal.rms:.4f}px" if cal.rms is not None else ""))

    def save_calibration(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存标定", str(ROOT / "data/calibration/calibration.json"), "JSON (*.json)")
        if path:
            self.host.calibration.save(path)

    def load_calibration(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入标定（请核实相机和几何条件一致）", str(ROOT / "data/calibration"), "JSON (*.json)")
        if path:
            try:
                self.host.calibration = Calibration.load(path)
                self.host.calibration_updated()
            except Exception as exc:
                self.host.notify(str(exc))

    def clear(self):
        self.host.calibration = Calibration()
        self.host.calibration_updated()

    def chessboard(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择不同姿态棋盘格照片", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if paths:
            try:
                self.host.calibration = calibrate_chessboard(paths, int(self.columns.value()), int(self.rows.value()), self.square.value())
                self.host.calibration_updated()
                self.host.notify("内参标定完成；仍需在去畸变参考图上设置固定平面比例")
            except Exception as exc:
                self.host.notify(str(exc))

    def run(self):
        if self.image is None:
            self.host.notify("请先载入图片或使用当前帧")
            return
        cal = self.host.effective_calibration() if self.image_path.startswith("live:") else self.host.calibration
        plane = None
        if self.host.fiducial.enabled.isChecked():
            from app.calibration.plane import PlaneEstimator
            plane = PlaneEstimator().process(self.image, cal, self.host.fiducial.options())
            result = measure_on_board(plane, self.nominal.value(), self.tolerance.value())
        else:
            result = measure(self.image, cal, self.nominal.value(), self.tolerance.value())
        self.last_result = result
        self.last_context = {"工件编号": self.host.capture.specimen.text(), "图像": self.image_path,
            "标称外径": self.nominal.value(), "公差": self.tolerance.value(), "卡尺真值": self.truth.value() or None}
        self.last_context["标定记录"] = asdict(cal)
        self.last_context.update(外径定义=result.diameter_method, 拟合圆直径=result.fitted_diameter_mm,
                                 可信齿顶外包圆直径=result.enclosing_diameter_mm,显示圆定义=result.preview_circle()[2],
                                 齿顶最大跨距=result.maximum_span_mm, 轮廓质量=result.quality)
        self.last_context["标记校正"] = result.calibration_details
        pixel_text = f"{result.diameter_px:.3f} px" if result.diameter_px is not None else "不可用"
        mm_text = f"{result.diameter_mm:.3f} mm" if result.diameter_mm is not None else "不可用（未标定或测量失败）"
        self.summary.setText(f"尺寸判定：{result.status}  ·  外径：{mm_text}  ·  像素直径：{pixel_text}")
        lines = [f"说明：{result.reason}"]
        if result.residual_px is not None:
            lines.append(f"圆拟合残差：{result.residual_px:.3f} px（不等同于真实测量误差）")
        if result.diameter_mm is not None:
            lines.append(f"相对标称 {self.nominal.value():.3f} mm 的偏差：{result.diameter_mm-self.nominal.value():+.3f} mm；允许公差 ±{self.tolerance.value():.3f} mm")
            if self.truth.value() > 0:
                lines.append(f"卡尺真值：{self.truth.value():.3f} mm；视觉测量误差：{result.diameter_mm-self.truth.value():+.3f} mm")
            else:
                lines.append("尚未录入卡尺真值，不能据此计算真实测量误差。")
        self.result.setPlainText("\n".join(lines))
        try:
            display = (plane.rectified if plane and plane.valid else plane.overlay if plane else cal.correct(self.image)).copy()
        except ValueError:
            display = self.image.copy()
        circle_center,circle_diameter,circle_label=result.preview_circle()
        if circle_center is not None and circle_diameter is not None:
            cv2.circle(display, tuple(round(v) for v in circle_center), round(circle_diameter/2), (0, 200, 255), 2)
            if result.span_endpoints and result.diameter_method == "max_span":
                start, end = result.span_endpoints
                cv2.line(display, tuple(round(v) for v in start), tuple(round(v) for v in end), (0, 210, 0), 1)
        self.preview.display(display)

    def save_record(self):
        if self.last_result is None:
            self.host.notify("请先测量")
            return
        from datetime import datetime
        r, c = self.last_result, self.last_context
        self.host.store.add_record({**c, "时间": datetime.now().astimezone().isoformat(), "外径测量值": r.diameter_mm,
            "像素外径": r.diameter_px, "尺寸偏差": r.diameter_mm-c["标称外径"] if r.diameter_mm else None,
            "视觉误差": r.diameter_mm-c["卡尺真值"] if r.diameter_mm and c["卡尺真值"] else None,
            "尺寸判定": r.status, "综合判定": "UNKNOWN", "原因": r.reason})
        self.host.statusBar().showMessage("测量记录已保存；未进行模型检测，因此综合判定为 UNKNOWN", 5000)
