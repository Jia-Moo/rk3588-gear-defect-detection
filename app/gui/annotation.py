from copy import deepcopy
from pathlib import Path
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QShortcut, QKeySequence
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QListWidget, QListWidgetItem, QMessageBox, QFileDialog)
from app.common.io import read_image
from app.common.types import Box, CLASSES, CLASS_LABELS, STATUS_ZH
from app.common.regions import is_region, require_region
from app.gui.widgets import pixmap, button, row, number
from app.annotation.auto import review_priority


class BoxCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(460, 360)
        self.setMouseTracking(True)
        self.image = None
        self.boxes = []
        self.selected = -1
        self.category = 0
        self.scale, self.offset = 1., (0., 0.)
        self.mode, self.anchor, self.original = None, None, None
        self.dirty = False

    def load(self, image, boxes):
        self.image, self.boxes = image, deepcopy(boxes)
        self.pm = pixmap(image)
        self.selected, self.dirty = -1, False
        self.update()

    def clear_image(self):
        self.image, self.pm, self.boxes = None, None, []
        self.selected, self.dirty = -1, False
        self.mode, self.anchor, self.original = None, None, None
        self.update()

    def point(self, event):
        p = event.position()
        h, w = self.image.shape[:2]
        return (max(0., min(w, (p.x()-self.offset[0])/self.scale)),
                max(0., min(h, (p.y()-self.offset[1])/self.scale)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101b2c"))
        if self.image is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "从左侧选择图像")
            return
        h, w = self.image.shape[:2]
        self.scale = min(self.width()/w, self.height()/h)
        self.offset = ((self.width()-w*self.scale)/2, (self.height()-h*self.scale)/2)
        painter.translate(*self.offset)
        painter.scale(self.scale, self.scale)
        painter.drawPixmap(0, 0, self.pm)
        for i, box in enumerate(self.boxes):
            color = QColor("#ffce54" if i == self.selected else "#34d399" if box.source == "human" else "#fb923c")
            painter.setPen(QPen(color, 2/self.scale))
            painter.drawRect(QRectF(box.x1, box.y1, box.x2-box.x1, box.y2-box.y1))
            conf = f" {box.confidence:.2f}" if box.confidence is not None else ""
            painter.drawText(int(box.x1), max(14, int(box.y1)-4), f"{i+1} {CLASSES[box.class_id]}{conf} [{box.source}]")
            if i == self.selected:
                for x, y in ((box.x1, box.y1), (box.x2, box.y1), (box.x1, box.y2), (box.x2, box.y2)):
                    d = 5/self.scale
                    painter.drawRect(QRectF(x-d, y-d, 2*d, 2*d))

    def mousePressEvent(self, event):
        if self.image is None or event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = self.point(event)
        self.anchor = (x, y)
        self.selected = -1
        # Shift 拖动始终创建新框，允许 gear 框内部画缺陷。
        if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            for i in range(len(self.boxes)-1, -1, -1):
                box = self.boxes[i]
                for corner, (cx, cy) in enumerate(((box.x1, box.y1), (box.x2, box.y1), (box.x1, box.y2), (box.x2, box.y2))):
                    if abs(cx-x) < 9/self.scale and abs(cy-y) < 9/self.scale:
                        self.selected, self.mode = i, f"resize{corner}"
                        self.original = deepcopy(box)
                        self.update()
                        return
                if box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2:
                    self.selected, self.mode, self.original = i, "move", deepcopy(box)
                    self.update()
                    return
        self.boxes.append(Box(self.category, x, y, x, y))
        self.selected, self.mode = len(self.boxes)-1, "draw"
        self.update()

    def mouseMoveEvent(self, event):
        if self.mode is None or self.selected < 0:
            return
        x, y = self.point(event)
        box = self.boxes[self.selected]
        h, w = self.image.shape[:2]
        if self.mode == "draw":
            box.x1, box.x2 = sorted((x, self.anchor[0]))
            box.y1, box.y2 = sorted((y, self.anchor[1]))
        elif self.mode == "move":
            old = self.original
            dx = min(w-old.x2, max(-old.x1, x-self.anchor[0]))
            dy = min(h-old.y2, max(-old.y1, y-self.anchor[1]))
            box.x1, box.x2 = old.x1+dx, old.x2+dx
            box.y1, box.y2 = old.y1+dy, old.y2+dy
        else:
            old, corner = self.original, int(self.mode[-1])
            fixed = ((old.x2, old.y2), (old.x1, old.y2), (old.x2, old.y1), (old.x1, old.y1))[corner]
            box.x1, box.x2 = sorted((x, fixed[0]))
            box.y1, box.y2 = sorted((y, fixed[1]))
        box.source = "human"
        self.dirty = True
        self.update()

    def mouseReleaseEvent(self, event):
        if self.selected >= 0:
            b = self.boxes[self.selected]
            if b.x2-b.x1 < 2 or b.y2-b.y1 < 2:
                self.boxes.pop(self.selected)
                self.selected = -1
        self.mode = None
        self.update()

    def remove_selected(self):
        if self.selected >= 0:
            self.boxes.pop(self.selected)
            self.selected, self.dirty = -1, True
            self.update()

    def change_category(self, index):
        self.category = index
        if self.selected >= 0:
            self.boxes[self.selected].class_id = index
            self.boxes[self.selected].source = "human"
            self.dirty = True
            self.update()


class AnnotationPage(QWidget):
    def __init__(self, store, notify):
        super().__init__()
        self.store, self.notify, self.current_id = store, notify, None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("检测框标注与逐图审核   ·   Shift + 拖动新增框 / 拖动框移动 / 四角缩放 / Delete 删除 / Ctrl+S 保存 / ← → 切图"))
        self.category = QComboBox()
        self.category.addItems(CLASS_LABELS)
        self.canvas = BoxCanvas()
        self.category.currentIndexChanged.connect(self.canvas.change_category)
        layout.addWidget(row(QLabel("当前类别"), self.category, button("删除选中框", self.canvas.remove_selected),
                             button("保存待审核", lambda: self.save("manual_pending")), button("审核通过", lambda: self.save("approved")),
                             button("导出当前 TXT", self.export_txt)))
        self.filter_status = QComboBox()
        self.filter_status.addItem("所有状态", "all")
        for value, label in STATUS_ZH.items():
            self.filter_status.addItem(label, value)
        self.max_confidence = number(0, 1, 1, 2, .05)
        self.filter_status.currentIndexChanged.connect(self.refresh)
        self.max_confidence.valueChanged.connect(self.refresh)
        layout.addWidget(row(QLabel("状态筛选"), self.filter_status, QLabel("YOLO 最低置信度不高于"), self.max_confidence,
                             button("刷新 · 按不确定性优先", self.refresh)))
        content = QHBoxLayout()
        self.list = QListWidget()
        self.list.setMaximumWidth(270)
        self.list.currentItemChanged.connect(self.select)
        content.addWidget(self.list)
        content.addWidget(self.canvas, 1)
        layout.addLayout(content, 1)
        self.status = QLabel("未选择图像；自动建议必须逐图审核")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        for key, callback in (("Ctrl+S", lambda: self.save("manual_pending")), ("Delete", self.canvas.remove_selected),
                              ("Right", lambda: self.step(1)), ("Left", lambda: self.step(-1))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)

    def refresh(self):
        if self.canvas.dirty:
            return
        self.list.blockSignals(True)
        self.list.clear()
        records = sorted(self.store.rows(), key=lambda r: review_priority(self.store.boxes(r)), reverse=True)
        for record in records:
            if not is_region(record):
                continue
            if self.filter_status.currentData() not in ("all", record["annotation_status"]):
                continue
            confidences = [b.confidence for b in self.store.boxes(record) if b.confidence is not None]
            if confidences and min(confidences) > self.max_confidence.value():
                continue
            item = QListWidgetItem(f"{record['specimen_id']} · {STATUS_ZH[record['annotation_status']]}\n{Path(record['image_path']).name[:26]}")
            item.setData(Qt.ItemDataRole.UserRole, record["image_id"])
            self.list.addItem(item)
        self.list.blockSignals(False)

    def forget_image(self, image_id):
        if self.current_id == image_id:
            self.current_id = None
            self.canvas.clear_image()
            self.status.setText("当前照片已删除，请选择其他照片")
        self.list.blockSignals(True)
        for index in reversed(range(self.list.count())):
            if self.list.item(index).data(Qt.ItemDataRole.UserRole) == image_id:
                self.list.takeItem(index)
        self.list.blockSignals(False)

    def select(self, item, previous=None):
        if not item:
            return
        if self.canvas.dirty and self.current_id:
            self.save("manual_pending")
            if self.canvas.dirty:
                return
        try:
            uid = item.data(Qt.ItemDataRole.UserRole)
            record = self.store.get(uid)
            require_region(record)
            self.canvas.load(read_image(record["image_path"]), self.store.boxes(record))
            self.current_id = uid
            self.status.setText(f"{record['specimen_id']} | {record['provenance']} | {STATUS_ZH[record['annotation_status']]} | {record['image_path']}")
        except Exception as exc:
            self.notify(str(exc))

    def step(self, delta):
        self.list.setCurrentRow(max(0, min(self.list.count()-1, self.list.currentRow()+delta)))

    def save(self, status):
        if not self.current_id:
            return
        try:
            self.store.annotate(self.current_id, self.canvas.boxes, status)
            self.canvas.dirty = False
            self.status.setText(f"保存成功 · {STATUS_ZH[status]} · {len(self.canvas.boxes)} 个框（空标签允许，但请确认画面确实无目标）")
        except Exception as exc:
            self.notify(str(exc))

    def export_txt(self):
        if self.canvas.image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出 YOLO 标签（选新文件）", "labels.txt", "YOLO (*.txt)")
        if path:
            try:
                h, w = self.canvas.image.shape[:2]
                with Path(path).open("x", encoding="utf-8") as stream:
                    stream.write("\n".join(b.yolo(w, h) for b in self.canvas.boxes))
            except Exception as exc:
                self.notify(str(exc))
