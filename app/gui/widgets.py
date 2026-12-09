from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QPushButton, QDoubleSpinBox, QHBoxLayout, QWidget


def pixmap(image):
    rgb = image[:, :, ::-1].copy()
    return QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy())


class Preview(QLabel):
    def __init__(self, text="等待输入"):
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 220)
        self.setStyleSheet("background:#101b2c; color:#a6b7cc; border-radius:8px;")
        self.image_pixmap = None
        self.notice = QLabel(self)
        self.notice.setWordWrap(True)
        self.notice.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.notice.setStyleSheet("background:rgba(15,23,42,225); color:#ffe29a; padding:8px; border-radius:5px;")
        self.notice.hide()

    def display(self, image):
        self.set_notice("")
        self.image_pixmap = pixmap(image)
        self.refresh()

    def unavailable(self, text):
        """清除旧结果，明确显示当前输入不可用。"""
        self.image_pixmap = None
        self.clear()
        self.set_notice("")
        self.setText(text)

    def set_notice(self, text):
        """叠加当前状态，不清空已有画面，也不修改图像数据。"""
        self.notice.setText(text)
        self.notice.setVisible(bool(text))
        self.position_notice()
        self.notice.raise_()

    def position_notice(self):
        width = max(80, self.width()-24)
        height = max(40, self.notice.heightForWidth(width))
        self.notice.setGeometry(12, 12, width, height)

    def refresh(self):
        if self.image_pixmap:
            self.setPixmap(self.image_pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()
        self.position_notice()


def button(text, callback):
    control = QPushButton(text)
    control.clicked.connect(callback)
    return control


def number(minimum, maximum, value, decimals=2, step=1):
    control = QDoubleSpinBox()
    control.setRange(minimum, maximum)
    control.setDecimals(decimals)
    control.setValue(value)
    control.setSingleStep(step)
    return control


def row(*widgets):
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return container
