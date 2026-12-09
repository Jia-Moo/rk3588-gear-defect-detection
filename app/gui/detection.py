from collections import Counter,deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import json
import time
import cv2
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QFileDialog
from app.common.io import ROOT, write_image_new, write_json
from app.common.types import CLASSES
from app.common.regions import ROI_SPACE
from app.inference.worker import InferenceWorker
from app.inference.fusion import fuse
from app.measurement.size_status import size_status
from app.dataset.service import export_csv
from app.gui.widgets import row, button, number, Preview


class DetectionPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.worker, self.last = host, None, None
        self.minimum_frame_time, self.result_frame_time = 0., 0.
        self.result_arrivals=deque(maxlen=30)
        self.trace=None
        self.geometry_profile='legacy'
        self.preview_unverified=False
        layout = QVBoxLayout(self)
        note = QLabel("实时检测 · 使用与“11 标记校准与打印”共用的干净校正识别区\n不可靠帧继续显示并提示；校正失败时仅显示当前相机画面，不沿用旧结果。PASS 仅表示当前模型、阈值及测量条件下通过。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.weights = QLineEdit()
        self.weights.setPlaceholderText("选择正式模型（.pt / .rknn）")
        self.device = QComboBox()
        self.device.addItems(["0", "cpu", "npu"])
        layout.addWidget(row(self.weights, button("选择权重", self.choose), self.device, button("加载模型并开始", self.start), button("停止推理", self.stop)))
        self.confidence, self.defect = number(.01, .99, .25, 2, .05), number(.01, .99, .4, 2, .05)
        layout.addWidget(row(QLabel("预测阈值"), self.confidence, QLabel("缺陷 NG 阈值"), self.defect))
        self.state = QLabel("UNKNOWN · 模型未加载")
        self.state.setStyleSheet("font-size:22px; font-weight:600; color:#b45309;")
        layout.addWidget(self.state)
        self.measurement_summary=QLabel('外径：等待当前帧有效测量')
        self.measurement_summary.setWordWrap(True)
        self.measurement_summary.setStyleSheet('font-size:18px; font-weight:600; color:#1d4f91;')
        layout.addWidget(self.measurement_summary)
        self.size_summary=QLabel('尺寸：待测量')
        self.size_summary.setWordWrap(True)
        self.size_summary.setStyleSheet('font-size:22px; font-weight:700; color:#64748b;')
        layout.addWidget(self.size_summary)
        self.performance=QLabel('运行设备与耗时：等待检测结果')
        self.performance.setWordWrap(True)
        layout.addWidget(self.performance)
        self.preview = Preview("模型未加载 · UNKNOWN")
        layout.addWidget(self.preview, 1)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(150)
        layout.addWidget(self.details)
        layout.addWidget(button("保存当前检测结果（原图 + 叠加图 + 元数据 + 记录）", self.save))

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择可信自定义权重", str(ROOT / "models"), "权重 (*.pt *.rknn)")
        if path:
            self.weights.setText(path)

    def start(self):
        if not self.host.fiducial.enabled.isChecked():
            self.host.notify("请先在“11 标记校准与打印”启用校正；模型只接收有效识别区")
            return
        if self.confidence.value() > self.defect.value():
            self.host.notify("预测阈值不能高于缺陷 NG 阈值，否则会丢弃本应判 NG 的缺陷")
            return
        if not self.stop():
            return
        self.last = None
        self.state.setText("UNKNOWN · 正在加载模型")
        self.worker = InferenceWorker(self.weights.text(),self.device.currentText()) if self.geometry_profile=='legacy' else InferenceWorker(self.weights.text(),self.device.currentText(),geometry_profile=self.geometry_profile)
        self.worker.info.connect(self.on_info)
        self.worker.result.connect(self.on_result)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def on_finished(self):
        self.invalidate("推理已停止 / 模型未加载")

    def on_info(self, message):
        self.state.setText("UNKNOWN · "+message)
        self.details.appendPlainText(message)

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            if not self.worker.wait(2500):
                self.host.notify("推理仍在退出，请稍后操作")
                return False
        self.invalidate("推理已停止 / 模型未加载")
        return True

    def invalidate(self, reason, frame_time=None, display_image=None):
        if self.trace:self.trace.write({'event':'invalid','reason':reason})
        self.minimum_frame_time = max(self.minimum_frame_time, time.perf_counter() if frame_time is None else frame_time)
        if self.worker and hasattr(self.worker, "discard_pending"):
            self.worker.discard_pending()
        self.last = None
        self.preview_unverified=True
        if display_image is None:
            metadata=self.host.metadata
            current=self.host.capture.worker
            if (self.host.latest is not None and current is not None
                    and metadata.get('stream_id')==current.stream_id
                    and time.perf_counter()-metadata.get('monotonic',0)<=1):
                display_image=self.host.latest
        if display_image is not None:
            self.preview.display(display_image)
            self.preview.set_notice('当前帧不可靠 · '+reason)
        else:
            self.preview.unavailable(reason)
        self.state.setText("UNKNOWN · "+reason)
        self.details.clear()
        self.measurement_summary.setText('外径不可用：'+reason)
        self.size_summary.setText('尺寸：待测量')
        self.size_summary.setStyleSheet('font-size:22px; font-weight:700; color:#64748b;')
        self.performance.setText('运行设备与耗时：等待新的有效结果')
        self.result_arrivals.clear()

    def on_result(self, image, prediction, measurement, metadata):
        frame_time = metadata.get("monotonic", 0)
        if frame_time < max(self.minimum_frame_time, self.result_frame_time):
            return
        if metadata.get("image_space") != ROI_SPACE or not metadata.get("fiducial_enabled"):
            self.invalidate("模型结果不属于校正识别区")
            return
        current = self.host.capture.worker
        if time.perf_counter()-metadata.get("monotonic", 0) > 3 or self.host.latest is None or current is None or metadata.get("stream_id") != current.stream_id:
            return  # 丢弃迟到事件，不能用它清空较新的当前画面。
        if metadata.get("fiducial_enabled", False) != self.host.fiducial.enabled.isChecked() or (metadata.get("fiducial_enabled") and metadata.get("fiducial_generation") != self.host.fiducial.generation):
            return
        self.result_frame_time = frame_time
        threshold = metadata["defect_threshold"]
        state = fuse(prediction, measurement, threshold)
        nominal=metadata['nominal'];tolerance=metadata.get('tolerance',self.host.measurement.tolerance.value())
        category=size_status(measurement.diameter_mm if measurement.status in ('PASS','NG') else None,nominal,tolerance)
        self.size_summary.setText(f'尺寸：{category}　｜　标称 {nominal:g} ± {tolerance:g} mm　｜　允许 {nominal-tolerance:g}～{nominal+tolerance:g} mm')
        color='#15803d' if category=='刚好' else '#dc2626' if category in ('偏大','偏小') else '#64748b'
        self.size_summary.setStyleSheet(f'font-size:22px; font-weight:700; color:{color};')
        display = image.copy()
        circle_center,circle_diameter,circle_label=measurement.preview_circle()
        if circle_center is not None and circle_diameter is not None:
            cv2.circle(display,tuple(round(v) for v in circle_center),round(circle_diameter/2),(0,220,255),1,cv2.LINE_AA)
        if measurement.span_endpoints and measurement.diameter_method=='max_span':
            a,b=measurement.span_endpoints
            cv2.line(display,tuple(round(v) for v in a),tuple(round(v) for v in b),(255,220,60),1,cv2.LINE_AA)
        if measurement.diameter_mm is not None and measurement.fitted_diameter_mm is not None:
            definition='齿顶最大跨距' if measurement.diameter_method=='max_span' else '拟合齿顶圆'
            self.measurement_summary.setText(f'外径（{definition}）{measurement.diameter_mm:.3f} mm　·　{circle_label}直径 {measurement.preview_circle_mm():.3f} mm　·　尺寸 {measurement.status}')
        else:
            self.measurement_summary.setText('外径不可用：'+measurement.reason)
        for b in prediction.boxes:
            cv2.rectangle(display, (round(b.x1), round(b.y1)), (round(b.x2), round(b.y2)), (30, 210, 50) if b.class_id == 0 else (20, 60, 255), 2)
            label = f"{CLASSES[b.class_id]} {b.confidence:.2f}" if b.confidence is not None else f"{CLASSES[b.class_id]} [review]"
            if b.source=='yolo_rotation_verified':label+=' [rot2]'
            label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .55, 2)[0][0]
            label_x = max(0, min(round(b.x1), display.shape[1]-label_width-2))
            cv2.putText(display, label, (label_x, max(18, round(b.y1)-5)), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 140, 255), 2)
        self.preview.display(display)
        self.preview_unverified=False
        review=""
        if not prediction.reliable:
            self.preview.set_notice('当前帧不可靠')
            if prediction.diagnostics.get('geometry')=='single_gear_required':
                review=' · 齿轮候选框冲突，尚未确认工件数量'
            elif prediction.diagnostics.get('geometry')=='unavailable':
                reason=prediction.diagnostics.get('reason','')
                if '多个显著工件' in reason:reason='前景分割出现多个显著区域，无法确认单工件'
                review=' · 当前轮廓不可核验：'+reason
            else:
                review=' · 缺齿候选尚未获轮廓证实'
        if prediction.diagnostics.get('rotation_review',{}).get('confirmed'):
            review+=' · 双向旋转与轮廓共同确认缺齿'
        if any(b.source=='contour_review' for b in prediction.boxes):
            review += " · 轮廓发现疑似缺齿，模型漏报待复核"
        elif any(b.class_id==1 and (b.confidence or 0)<threshold for b in prediction.boxes) and prediction.diagnostics.get('gaps',0):
            review += " · 轮廓提示缺齿，模型置信度不足待复核"
        self.state.setText(state if not prediction.reliable else f"{state}{review}")
        now=time.perf_counter()
        if self.result_arrivals and now-self.result_arrivals[-1]>3:self.result_arrivals.clear()
        self.result_arrivals.append(now)
        fps=(len(self.result_arrivals)-1)/(now-self.result_arrivals[0]) if len(self.result_arrivals)>1 else None
        timing=prediction.diagnostics.get('timings_ms',{})
        runtime=prediction.diagnostics.get('runtime',{})
        device=runtime.get('name','未记录').replace('NVIDIA GeForce ','')
        age_ms=(now-frame_time)*1000
        fps_text=f'{fps:.1f}' if fps is not None else '统计中'
        self.performance.setText(f'实际更新 {fps_text} FPS　·　{device}　·　模型 {timing.get("model",prediction.elapsed_ms):.1f} ms　·　校正 {metadata.get("plane_processing_ms",0):.1f} ms\n几何 {timing.get("foreground",0)+timing.get("tooth_geometry",0):.1f} ms　·　旋转复核 {timing.get("rotation_review",0):.1f} ms　·　拟合 {metadata.get("diameter_fit_ms",0):.1f} ms　·　帧龄 {age_ms:.0f} ms')
        counts = Counter(CLASSES[b.class_id] for b in prediction.boxes)
        self.details.setPlainText(json.dumps({"检测数量": dict(counts), "框校核": prediction.diagnostics, "测量": asdict(measurement), "模型": prediction.model_version}, ensure_ascii=False, indent=2))
        record = {"工件编号": metadata["specimen_id"], "时间": metadata["timestamp"],
            "缺陷类别": [CLASSES[b.class_id] for b in prediction.boxes if b.class_id > 0],
            "缺陷数量": sum(b.class_id > 0 for b in prediction.boxes), "各类数量": dict(counts),
            "模型版本": prediction.model_version, "框校核": prediction.diagnostics, "框可靠": prediction.reliable,
            "检测框": [asdict(b) for b in prediction.boxes],
            "检测置信度": [b.confidence for b in prediction.boxes],
            "外径测量值": measurement.diameter_mm, "标称外径": metadata["nominal"],
            "外径定义": measurement.diameter_method, "拟合圆直径": measurement.fitted_diameter_mm,
            "可信齿顶外包圆直径":measurement.enclosing_diameter_mm,"显示圆定义":circle_label,
            "齿顶最大跨距": measurement.maximum_span_mm, "轮廓质量": measurement.quality,
            "尺寸偏差": measurement.diameter_mm-metadata["nominal"] if measurement.diameter_mm is not None else None,
            "缺陷判定": "NG" if any(b.class_id > 0 and (b.confidence or 0) >= threshold for b in prediction.boxes) else "待复核：轮廓疑似缺齿" if prediction.diagnostics.get("gaps", 0) else "未检出超过阈值的缺陷",
            "轮廓复核候选": [asdict(b) for b in prediction.boxes if b.source == "contour_review"],
            "尺寸判定": measurement.status, "综合判定": state, "推理耗时": prediction.elapsed_ms,
            "尺寸分类":category,"尺寸公差":tolerance,"允许外径范围":[nominal-tolerance,nominal+tolerance],
            '运行设备':runtime,'实际更新FPS':fps,'结果帧龄ms':age_ms,
            '耗时统计ms':{**timing,'diameter_fit':metadata.get('diameter_fit_ms'),
                'plane':metadata.get('plane_processing_ms'),
                'detection_processing':metadata.get('detection_processing_ms')},
            "相机参数": metadata.get("settings"), "来源": metadata["provenance"], "预测阈值": metadata["confidence"], "缺陷阈值": threshold,
            "尺寸坐标空间": measurement.coordinate_space, "标记校正": measurement.calibration_details,
            "检测框坐标空间": ROI_SPACE, "图像校正参数": metadata.get("roi_context"),
            "输入帧时间": metadata["timestamp"]}
        self.last = (metadata["_raw"], display, record, image, metadata)
        if self.trace:
            self.trace.write({'event':'result','frame_monotonic':frame_time,'timestamp':metadata['timestamp'],
                'state':state,'counts':dict(counts),'reliable':prediction.reliable,
                'diameter_mm':measurement.diameter_mm,'circle_mm':measurement.fitted_diameter_mm,
                'enclosing_circle_mm':measurement.enclosing_diameter_mm,'display_circle':circle_label,
                'quality':measurement.quality,'timings_ms':record['耗时统计ms'],
                'fps':fps,'age_ms':age_ms,'device':runtime,'diagnostics':prediction.diagnostics,
                'stream_id':metadata.get('stream_id')})

    def save(self):
        if self.last is None:
            self.host.notify("尚无真实模型检测结果可保存")
            return
        try:
            from uuid import uuid4
            raw, overlay, record, rectified, metadata = self.last
            if (time.perf_counter()-metadata.get("monotonic", 0) > 2 or not self.host.fiducial.enabled.isChecked()
                    or metadata.get("fiducial_generation") != self.host.fiducial.generation
                    or metadata.get("stream_id") != self.host.metadata.get("stream_id")):
                self.invalidate("当前检测结果已过期")
                raise ValueError("当前检测结果已过期，请等待新的有效识别区")
            folder = ROOT / "runs/results" / uuid4().hex
            write_image_new(folder / "raw.png", raw)
            write_image_new(folder / "overlay.png", overlay)
            if rectified is not None:
                write_image_new(folder / "rectified.png", rectified)
            record = {**record, "原始图像": str(folder / "raw.png"), "识别区图像": str(folder / "rectified.png"),
                      "结果图像": str(folder / "overlay.png")}
            write_json(folder / "result.json", record)
            self.host.store.add_record(record)
            self.host.statusBar().showMessage(f"检测记录已保存：{folder}", 5000)
        except Exception as exc:
            self.host.notify(str(exc))


class ReportsPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("检测结果与实验记录   ·   CSV 使用 UTF-8 BOM，可直接用 Excel 打开"))
        layout.addWidget(row(button("刷新记录", self.refresh), button("导出 CSV（新文件）", self.export)))
        self.stats = QLabel("暂无记录")
        self.stats.setWordWrap(True)
        layout.addWidget(self.stats)
        self.records = QTextEdit()
        self.records.setReadOnly(True)
        layout.addWidget(self.records, 1)

    def refresh(self):
        records = self.host.store.records()
        errors = [r["视觉误差"] for r in records if r.get("视觉误差") is not None]
        self.stats.setText(f"共 {len(records)} 条记录；有卡尺真值的测量 {len(errors)} 次" +
            (f"；最大绝对误差 {max(abs(e) for e in errors):.4f} mm；平均绝对误差 {sum(abs(e) for e in errors)/len(errors):.4f} mm" if errors else "；缺少真值时不计算精度"))
        self.records.setPlainText(json.dumps(records, ensure_ascii=False, indent=2))

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出记录", "gearvision_results.csv", "CSV (*.csv)")
        if path:
            try:
                export_csv(path, self.host.store.records())
                self.host.statusBar().showMessage("实验记录已导出", 5000)
            except Exception as exc:
                self.host.notify(str(exc))
