import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import Qt, QSize, QThread, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QLineEdit, QComboBox,
    QListWidget, QListWidgetItem, QFileDialog, QMessageBox, QCheckBox, QTextEdit)
from app.common.io import ROOT, read_image, write_json
from app.common.types import STATUS_ZH
from app.common.regions import is_region, require_region
from app.dataset.service import assign_splits, export_yolo, export_csv
from app.annotation.auto import TraditionalAnnotator, review_priority
from app.gui.widgets import Preview, button, row, pixmap, number


class DatasetPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("数据集管理   ·   标注与训练只用识别区；历史全景仅供查看，不沿用全景标签"))
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("按日期 YYYY-MM-DD、工件编号、采集类别或参数关键字筛选")
        self.filter.textChanged.connect(self.refresh)
        self.condition = QComboBox()
        self.condition.addItems(["全部", "normal", "missing_tooth", "surface_pit", "contamination", "mixed"])
        self.condition.currentTextChanged.connect(self.refresh)
        layout.addWidget(row(self.filter, self.condition, button("刷新", self.refresh)))
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        layout.addWidget(self.stats)
        self.list = QListWidget()
        self.list.setIconSize(QSize(120, 90))
        self.list.currentItemChanged.connect(self.select)
        self.list.itemDoubleClicked.connect(self.open_annotation)
        self.preview = Preview("选择记录查看识别区；同帧全景路径见详情")
        layout.addWidget(row(self.list, self.preview), 1)
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(130)
        layout.addWidget(self.details)
        layout.addWidget(row(button("进入标注", self.open_annotation), button("查看同帧全景", self.show_original),
                             button("导出当前识别区", self.copy_image),
                             button("移除错误记录（保留原文件）", self.remove), button("检查缺失 / 重复 / 修改", self.integrity),
                             button("统计报告", self.report)))
        self.delete_button = button("彻底删除当前采集（含全景原图）", self.delete_current)
        self.delete_button.setStyleSheet("QPushButton {color:#b91c1c; border:1px solid #f0b5b5; background:#fff1f2; padding:8px;}")
        self.delete_button.setToolTip("确认后删除当前照片、配对全景及记录；有关联增强图时请先处理增强图")
        self.delete_button.setEnabled(False)
        layout.addWidget(self.delete_button)
        self.by_session = QCheckBox("同时按批次约束（工件 / 来源始终约束）")
        self.by_session.setChecked(True)
        self.synthetic = QCheckBox("仅调试：允许导出合成测试图")
        layout.addWidget(row(self.by_session, button("生成 train / val / test 分组", self.split), self.synthetic, button("导出 YOLO 数据集", self.export)))

    def refresh(self):
        records = self.host.store.rows()
        counts = Counter(r["sample_condition"] for r in records)
        statuses = Counter(STATUS_ZH[r["annotation_status"]] for r in records)
        self.stats.setText(f"总计 {len(records)} 张（识别区 {sum(is_region(r) for r in records)} 张） | 样本信息 {dict(counts)} | 标签状态 {dict(statuses)}")
        query = self.filter.text().strip().lower()
        condition = self.condition.currentText()
        current_id = self.current_id()
        self.list.clear()
        for record in records:
            text = json.dumps(record, ensure_ascii=False).lower()
            if query and query not in text or condition != "全部" and record["sample_condition"] != condition:
                continue
            item = QListWidgetItem(f"{record['specimen_id']} · {record['sample_condition']}\n{record['capture_timestamp'][:19]} · {STATUS_ZH[record['annotation_status']]}\n{record['provenance']} · {record['dataset_split'] or '未分组'}")
            if not is_region(record):
                item.setText(item.text()+" · 历史全景（不可训练）")
            item.setData(Qt.ItemDataRole.UserRole, record["image_id"])
            try:
                image = read_image(record["image_path"])
                item.setIcon(QIcon(pixmap(image).scaled(120, 90, Qt.AspectRatioMode.KeepAspectRatio)))
            except Exception:
                item.setText(item.text()+" [文件缺失/不可读]")
            self.list.addItem(item)
            if record["image_id"] == current_id:
                self.list.setCurrentItem(item)

    def current_id(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def select(self, item, previous=None):
        self.delete_button.setEnabled(item is not None)
        if item is None:
            self.preview.unavailable("选择记录查看识别区；同帧全景路径见详情")
            self.details.clear()
        if item:
            try:
                record = self.host.store.get(self.current_id())
                self.preview.display(read_image(record["image_path"]))
                self.details.setPlainText(json.dumps(record, indent=2, ensure_ascii=False))
            except Exception as exc:
                self.host.notify(str(exc))

    def open_annotation(self, *_):
        uid = self.current_id()
        if uid:
            try:
                require_region(self.host.store.get(uid))
            except ValueError as exc:
                self.host.notify(str(exc))
                return
            self.host.navigation.setCurrentRow(4)
            page = self.host.annotation
            for i in range(page.list.count()):
                if page.list.item(i).data(Qt.ItemDataRole.UserRole) == uid:
                    page.list.setCurrentRow(i)
                    break

    def show_original(self):
        uid = self.current_id()
        if not uid:
            return
        try:
            record = self.host.store.get(uid)
            path = record.get("raw_image_path")
            if not path:
                raise ValueError("此记录没有配对全景备份；历史全景可直接在列表查看")
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            if not Path(path).is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
                raise ValueError("无法打开同帧全景备份，请检查详情中的路径")
        except Exception as exc:
            self.host.notify(str(exc))

    def copy_image(self):
        uid = self.current_id()
        if not uid:
            return
        record = self.host.store.get(uid)
        folder = QFileDialog.getExistingDirectory(self, "导出原图到目录")
        if folder:
            try:
                source = Path(record["image_path"])
                target = Path(folder) / source.name
                with target.open("xb") as stream, source.open("rb") as input_file:
                    shutil.copyfileobj(input_file, stream)
                self.host.statusBar().showMessage("原图已导出", 4000)
            except Exception as exc:
                self.host.notify(str(exc))

    def remove(self):
        uid = self.current_id()
        if uid and QMessageBox.question(self, "确认移除", "从数据库移除此记录？磁盘原图保留。有关联增强图的原图需先移除增强记录。") == QMessageBox.StandardButton.Yes:
            try:
                self.host.store.remove(uid)
                self.refresh()
            except Exception as exc:
                self.host.notify(str(exc))

    def integrity(self):
        result = self.host.store.integrity()
        self.details.setPlainText(json.dumps(result, ensure_ascii=False, indent=2))

    def delete_current(self):
        uid = self.current_id()
        if not uid:
            return
        try:
            record = self.host.store.get(uid)
            raw = Path(record["raw_image_path"]).name if record.get("raw_image_path") else "无配对全景"
            message = (f"工件：{record['specimen_id']}\n批次：{record['session_id']}\n拍摄时间：{record['capture_timestamp']}\n\n"
                f"照片：{Path(record['image_path']).name}\n全景：{raw}\n\n"
                "将永久删除这条记录及对应文件，不能撤销。当前照片的标注也会删除。\n"
                "共享全景仍被其他记录使用时会保留；有关联增强图时须先删除增强图。\n确定删除？")
            answer = QMessageBox.question(self, "彻底删除当前采集", message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
            result = self.host.store.delete_capture(uid)
            self.host.annotation.forget_image(uid)
            self.host.capture.forget_capture(uid)
            self.refresh()
            self.host.annotation.refresh()
            note = f"已删除采集记录及 {result['deleted_files']} 个图片文件"
            if result["shared_files_kept"]:
                note += "；其他记录仍使用的共享图片已保留"
            if result["missing_files"]:
                note += "；部分文件原先已不存在"
            self.host.statusBar().showMessage(note, 7000)
        except Exception as exc:
            self.host.notify(f"删除未完成：{exc}")

    def report(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存统计报告", "dataset_report.json", "JSON (*.json)")
        if path:
            try:
                rows = self.host.store.rows()
                write_json(path, {"timestamp": datetime.now().astimezone().isoformat(), "total": len(rows),
                    "sample_condition": dict(Counter(r["sample_condition"] for r in rows)),
                    "annotation_status": dict(Counter(r["annotation_status"] for r in rows)),
                    "specimens": len(set(r["specimen_id"] for r in rows)), "integrity": self.host.store.integrity()})
            except Exception as exc:
                self.host.notify(str(exc))

    def split(self):
        try:
            result = assign_splits(self.host.store, self.by_session.isChecked())
            self.host.notify(json.dumps(result, ensure_ascii=False, indent=2))
            self.refresh()
        except Exception as exc:
            self.host.notify(str(exc))

    def export(self):
        folder = QFileDialog.getExistingDirectory(self, "选择空目录导出；不要选择原始采集目录", str(ROOT / "data"))
        if folder:
            try:
                result = export_yolo(self.host.store, folder, self.synthetic.isChecked())
                self.host.notify(f"导出完成：{result}\n仅包括已审核图像；正式训练会拒绝合成测试数据。")
            except Exception as exc:
                self.host.notify(str(exc))


class AutoJob(QThread):
    progress = Signal(str)
    done = Signal(list)

    def __init__(self, store, weights=None, threshold=.25):
        super().__init__()
        self.store, self.weights, self.threshold = store, weights, threshold

    def run(self):
        priorities = []
        try:
            if self.weights:
                from app.inference.backend import PyTorchYOLOBackend
                provider = PyTorchYOLOBackend(self.weights)
            else:
                provider = TraditionalAnnotator()
            records = [r for r in self.store.rows() if r["annotation_status"] == "unlabeled" and is_region(r)]
            for i, record in enumerate(records):
                if self.isInterruptionRequested():
                    break
                try:
                    image = read_image(record["image_path"])
                    boxes = provider.predict(image, self.threshold).boxes if self.weights else provider.suggest(image)
                    # 推理期间如被人工编辑，不覆盖新标签。
                    if self.store.get(record["image_id"])["annotation_status"] != "unlabeled":
                        continue
                    if not self.store.annotate(record["image_id"], boxes, "suggested", expected_status="unlabeled"):
                        continue
                    priorities.append({"image_id": record["image_id"], "specimen": record["specimen_id"],
                                       "uncertainty": review_priority(boxes), "boxes": len(boxes)})
                    self.progress.emit(f"{i+1}/{len(records)} · {record['specimen_id']} · {len(boxes)} 个建议框")
                except Exception as exc:
                    self.progress.emit(f"跳过 {record['image_id']}：{exc}")
            self.done.emit(sorted(priorities, key=lambda r: r["uncertainty"], reverse=True))
        except Exception as exc:
            self.progress.emit(f"自动标注失败：{exc}")


class AutoAnnotationPage(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host, self.job = host, None
        layout = QVBoxLayout(self)
        text = QLabel("自动建议必须逐图审核\n传统视觉仅对纯色背景生成 gear 和深色污渍候选；不预测缺齿，也不能可靠区分表面凹坑与深色污渍。凹坑需人工核对标为 surface_pit。YOLO 模式必须选择自定义四类模型。仅处理未标注图片，不覆盖人工标注。")
        text.setWordWrap(True)
        layout.addWidget(text)
        self.mode = QComboBox()
        self.mode.addItems(["传统视觉辅助", "自定义 YOLO 伪标签"])
        self.weights = QLineEdit()
        self.weights.setPlaceholderText("自定义 best.pt，通用 COCO 模型会被拒绝")
        self.threshold = number(.01, .99, .25, 2, .05)
        layout.addWidget(row(self.mode, self.weights, button("选择权重", self.choose), QLabel("置信度阈值"), self.threshold))
        layout.addWidget(row(button("批量生成待审核建议", self.start), button("停止", self.stop), button("前往逐图审核", lambda: host.navigation.setCurrentRow(4))))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)
        layout.addWidget(QLabel("审核优先级按 1 − 最低置信度排序；无置信度的传统建议及空预测优先审核。未实现 DINO/SAM/CVAT 连接器，仅预留统一建议框接口。"))

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择可信自定义权重", "", "权重 (*.pt)")
        if path:
            self.weights.setText(path)

    def start(self):
        if self.job and self.job.isRunning():
            return
        if self.mode.currentIndex() == 1 and not Path(self.weights.text()).is_file():
            self.host.notify("请先选择自定义权重")
            return
        self.job = AutoJob(self.host.store, self.weights.text() if self.mode.currentIndex() else None, self.threshold.value())
        self.job.progress.connect(self.log.append)
        self.job.done.connect(lambda rows: self.log.append("优先审核清单：\n"+json.dumps(rows, ensure_ascii=False, indent=2)))
        self.job.start()

    def stop(self):
        if self.job:
            self.job.requestInterruption()
