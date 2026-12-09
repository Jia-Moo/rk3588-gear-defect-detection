"""用独立选择项组合零件编号和采集批次，不把打印规格当成实测尺寸。"""
from datetime import datetime
from decimal import Decimal
import json
import re
from PySide6.QtCore import QDate, QTimer
from PySide6.QtWidgets import QWidget, QVBoxLayout, QComboBox, QDateEdit, QLineEdit, QLabel
from app.common.io import write_json
from app.gui.widgets import row


def compose_identity(size, part_number, date, suffix):
    size = size.strip().lower().removesuffix("mm").strip()
    if not re.fullmatch(r"\d+(?:\.\d+)?", size) or Decimal(size) <= 0:
        raise ValueError("请选择有效的零件打印尺寸")
    size = format(Decimal(size).normalize(), "f")
    part_number = part_number.strip()
    if not re.fullmatch(r"[0-9]+", part_number) or int(part_number) <= 0:
        raise ValueError("零件数字编号必须为正整数")
    part_number = str(int(part_number))
    if not re.fullmatch(r"[0-9]{8}", date):
        raise ValueError("请选择有效采集日期")
    try:
        datetime.strptime(date, "%Y%m%d")
    except ValueError:
        raise ValueError("请选择有效采集日期") from None
    suffix = suffix.strip()
    if not suffix or any(ord(ch) < 32 for ch in suffix):
        raise ValueError("请填写自定义批次后缀")
    specimen = f"{size}mm-{part_number}"
    return {"specimen_id": specimen, "session_id": f"{date}-{specimen}-{suffix}",
            "design_size_mm": size, "part_number": part_number, "batch_date": date, "batch_suffix": suffix}


class CaptureIdentity(QWidget):
    def __init__(self, store, preferences_path):
        super().__init__()
        self.path = preferences_path
        self.last_today = QDate.currentDate()
        self.refreshing = False
        self.last_valid = None
        records = store.rows()
        sizes, numbers = {"55", "58", "60", "62", "65"}, set(range(1, 9))
        defaults = {"design_size_mm": "60", "part_number": "1"}
        matched_latest = False
        for record in records:
            match = re.fullmatch(r"(\d+(?:\.\d+)?)mm-([0-9]+)", record["specimen_id"])
            if not match:
                continue
            try:
                values = compose_identity(*match.groups(), self.last_today.toString("yyyyMMdd"), "_")
            except ValueError:
                continue
            sizes.add(values["design_size_mm"])
            numbers.add(int(values["part_number"]))
            if not matched_latest:
                defaults = values
                matched_latest = True
        self.preferences = {}
        try:
            prefs = json.loads(self.path.read_text(encoding="utf-8"))
            if prefs["version"] != 1:
                raise ValueError("未知版本")
            defaults = compose_identity(prefs["design_size_mm"], prefs["part_number"],
                                        self.last_today.toString("yyyyMMdd"), "_")
            self.preferences = prefs
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        sizes.add(defaults["design_size_mm"])
        numbers.add(int(defaults["part_number"]))
        self.size = QComboBox()
        self.size.setMinimumWidth(110)
        self.size.setEditable(True)
        self.size.addItems([f"{value}mm" for value in sorted(sizes, key=Decimal)])
        self.size.setCurrentText(defaults["design_size_mm"]+"mm")
        self.size.lineEdit().setMaxLength(12)
        self.size.setToolTip("批次打印的设计尺寸，不是卡尺实测值，也不改变外径测量设置")
        self.part_number = QComboBox()
        self.part_number.setMinimumWidth(80)
        self.part_number.setEditable(True)
        self.part_number.addItems([str(n) for n in sorted(numbers)])
        self.part_number.setCurrentText(defaults["part_number"])
        self.part_number.lineEdit().setMaxLength(9)
        self.date = QDateEdit(self.last_today)
        self.date.setMinimumWidth(115)
        self.date.setCalendarPopup(True)
        self.date.setDisplayFormat("yyyyMMdd")
        self.date.setToolTip("默认当天；可通过日历选择其他日期")
        self.suffix = QLineEdit()
        self.suffix.setMinimumWidth(140)
        self.suffix.setMaxLength(80)
        self.suffix.setPlaceholderText("输入你自己的后缀")
        self.suffix.setToolTip("由你自由输入批次后缀，不预设或自动选择")
        self.specimen, self.session = QLineEdit(), QLineEdit()
        self.specimen.setReadOnly(True)
        self.session.setReadOnly(True)
        self.hint = QLabel("零件尺寸是打印规格；缺陷种类单独选择，同一件实物加工前后保持相同数字编号。")
        self.hint.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(row(QLabel("零件尺寸（打印规格）"), self.size, QLabel("零件数字编号"), self.part_number,
                             QLabel("采集日期"), self.date, QLabel("自定义后缀"), self.suffix))
        layout.addWidget(row(QLabel("自动生成零件编号"), self.specimen, QLabel("自动生成采集批次"), self.session))
        layout.addWidget(self.hint)
        for combo in (self.size, self.part_number):
            combo.currentTextChanged.connect(self.refresh_names)
        self.suffix.textChanged.connect(self.refresh_names)
        self.date.dateChanged.connect(self.refresh_names)
        self.midnight_timer = QTimer(self)
        self.midnight_timer.setInterval(30000)
        self.midnight_timer.timeout.connect(self.refresh_names)
        self.midnight_timer.start()
        self.refresh_names()

    def refresh_today(self):
        today = QDate.currentDate()
        if self.date.date() == self.last_today and today != self.last_today:
            self.date.setDate(today)
        self.last_today = today

    def values(self):
        self.refresh_today()
        return compose_identity(self.size.currentText(), self.part_number.currentText(),
                                self.date.date().toString("yyyyMMdd"), self.suffix.text())

    def refresh_names(self, *_):
        if self.refreshing:
            return
        self.refreshing = True
        try:
            self.refresh_today()
            base = compose_identity(self.size.currentText(), self.part_number.currentText(),
                                    self.date.date().toString("yyyyMMdd"), "_")
            self.specimen.setText(base["specimen_id"])
            self.last_valid = base
            try:
                self.session.setText(self.values()["session_id"])
            except ValueError:
                self.session.clear()
                self.session.setPlaceholderText("填写自定义后缀后自动生成")
        except ValueError:
            self.specimen.clear()
            self.session.clear()
            self.specimen.setPlaceholderText("请检查尺寸与数字编号")
        finally:
            self.refreshing = False

    def save(self, condition):
        # 保存有效尺寸和编号；日期下次按当天初始化，后缀由用户自行填写。
        if self.last_valid:
            values = self.last_valid
            write_json(self.path, {"version": 1, "design_size_mm": values["design_size_mm"],
                "part_number": values["part_number"], "condition": condition})
