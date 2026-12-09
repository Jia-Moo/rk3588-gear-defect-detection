import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QWidget, QVBoxLayout, QFormLayout, QLabel, QLineEdit, QComboBox, QCheckBox, QTextEdit, QFileDialog, QProgressBar
from PySide6.QtCharts import QChart, QChartView, QLineSeries
from app.common.io import ROOT, write_json
from app.dataset.service import validate_dataset
from app.gui.widgets import button, number, row


class TrainingPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.output_dir = host, None
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONUNBUFFERED", "1")
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(lambda err: self.log.append(f"训练进程异常：{self.process.errorString()}"))
        self.buffer = ""
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("YOLO11 训练管理   ·   训练在独立子进程中执行；无真实且已审核训练 / 验证数据会被阻止"))
        form = QFormLayout()
        self.data = QLineEdit()
        form.addRow("数据集 data.yaml", row(self.data, button("选择数据集", self.choose_data)))
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(["yolo11n.pt", "yolo11s.pt"])
        form.addRow("预训练 / 自定义权重", row(self.model, button("导入已有权重", self.choose_model)))
        self.epochs = number(1, 10000, 100, 0)
        self.batch = number(1, 256, 16, 0)
        self.imgsz = number(64, 4096, 640, 0, 32)
        self.lr = number(.000001, 1, .01, 6, .001)
        self.device = QComboBox()
        self.device.addItems(["0", "cpu"])
        form.addRow("epoch / batch / imgsz", row(self.epochs, self.batch, self.imgsz))
        form.addRow("学习率 / 设备", row(self.lr, self.device))
        self.augment = QCheckBox("使用训练时数据增强")
        self.augment.setChecked(True)
        self.augmentation_profile = QComboBox()
        self.augmentation_profile.addItem("完整工件旋转与适度光照", "whole_gear_v2")
        self.augmentation_profile.addItem("通用增强", "standard")
        self.resume = QLineEdit()
        self.resume.setPlaceholderText("空白为新训练；恢复请选择上次输出的 last.pt")
        form.addRow(self.augment)
        form.addRow("增强方式", self.augmentation_profile)
        form.addRow("断点恢复", row(self.resume, button("选择 last.pt", self.choose_resume)))
        layout.addLayout(form)
        layout.addWidget(row(button("检查数据并开始训练", self.start), button("安全停止（当前 epoch 结束）", self.stop),
                             button("查看模型输出目录", self.open_output), button("导出 best.pt", self.export_best), button("读取训练曲线", self.read_curves)))
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(3000)
        layout.addWidget(self.log, 1)
        self.chart = QChart()
        self.chart.setTitle("验证集指标曲线（来自真实 results.csv）")
        view = QChartView(self.chart)
        view.setMinimumHeight(180)
        layout.addWidget(view, 1)
        self.curve_timer = QTimer(self)
        self.curve_timer.setInterval(5000)
        self.curve_timer.timeout.connect(self.update_curves)

    def choose_data(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择本程序导出的 data.yaml", str(ROOT / "data/datasets"), "YAML (*.yaml *.yml)")
        if path:
            self.data.setText(path)

    def choose_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择可信权重", "", "权重 (*.pt)")
        if path:
            self.model.setCurrentText(path)

    def choose_resume(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择断点 last.pt", str(ROOT / "runs"), "权重 (*.pt)")
        if path:
            self.resume.setText(path)

    def start(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.host.notify("训练已在运行")
            return
        try:
            checked = validate_dataset(self.data.text())
            self.log.append(json.dumps(checked, ensure_ascii=False))
            config = {"data": str(Path(self.data.text()).resolve()), "model": self.model.currentText(),
                "epochs": int(self.epochs.value()), "batch": int(self.batch.value()), "imgsz": int(self.imgsz.value()),
                "lr0": self.lr.value(), "device": self.device.currentText(), "augment": self.augment.isChecked(),
                "augmentation_profile": self.augmentation_profile.currentData(),
                "resume": self.resume.text().strip(), "project": str(ROOT / "runs")}
            path = ROOT / "runs" / f"train_config_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
            write_json(path, config)
            self.output_dir, self.buffer = None, ""
            self.progress.setValue(0)
            self.process.setWorkingDirectory(str(ROOT))
            self.process.start(sys.executable, ["-u", "-m", "app.training.runner", str(path)])
            self.curve_timer.start()
        except Exception as exc:
            self.host.notify(f"不能训练：{exc}")

    def output(self):
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.log.moveCursor(self.log.textCursor().MoveOperation.End)
        self.log.insertPlainText(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if "GEARVISION_PROGRESS " in line:
                try:
                    epoch, total = line.split("GEARVISION_PROGRESS ")[1].strip().split("/")
                    self.progress.setValue(int(int(epoch)/int(total)*100))
                except ValueError:
                    pass
            if line.startswith("GEARVISION_OUTPUT "):
                self.output_dir = Path(line.removeprefix("GEARVISION_OUTPUT ").strip())
            if "Results saved to" in line:
                # 目录最终以 GEARVISION_OUTPUT 的无格式输出为准。
                self.host.statusBar().showMessage("模型已输出，请查看训练日志", 5000)

    def stop(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.write(b"STOP\n")
            self.log.append("已请求安全停止，当前 epoch 完成并保存断点后退出；可用 last.pt 恢复。")

    def finished(self, code, status):
        self.curve_timer.stop()
        self.output()
        self.log.append(f"\n训练进程已退出，退出码 {code}；仅退出码为 0 且实际权重存在时才可使用模型。")
        self.update_curves()

    def open_output(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir or ROOT / "runs")))

    def export_best(self):
        source = self.output_dir / "weights/best.pt" if self.output_dir else None
        if source is None or not source.is_file():
            self.host.notify("当前没有可导出的真实 best.pt")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出到新文件", "best.pt", "权重 (*.pt)")
        if path:
            try:
                with Path(path).open("xb") as dst, source.open("rb") as src:
                    shutil.copyfileobj(src, dst)
            except Exception as exc:
                self.host.notify(str(exc))

    def read_curves(self):
        path, _ = QFileDialog.getOpenFileName(self, "读取真实训练曲线", str(ROOT / "runs"), "CSV (*.csv)")
        if path:
            self.plot(Path(path))

    def update_curves(self):
        if self.output_dir and (self.output_dir / "results.csv").is_file():
            self.plot(self.output_dir / "results.csv")

    def plot(self, path):
        try:
            with path.open(encoding="utf-8-sig") as stream:
                rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(stream)]
            self.chart.removeAllSeries()
            for field in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
                series = QLineSeries()
                series.setName(field.removeprefix("metrics/"))
                for row in rows:
                    if field in row:
                        series.append(float(row["epoch"]), float(row[field]))
                self.chart.addSeries(series)
            self.chart.createDefaultAxes()
        except Exception as exc:
            self.log.append(f"曲线暂不可读：{exc}")
