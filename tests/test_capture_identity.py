"""结构化编号、批次和缺陷独立选择，不改写已采集资料或计量参数。"""
import json
import numpy as np
import pytest
from PySide6.QtCore import QDate
from PySide6.QtWidgets import QLineEdit, QComboBox
from app.database.store import Store
from app.gui.capture_identity import CaptureIdentity, compose_identity
from app.gui.window import MainWindow


@pytest.mark.parametrize("size,number,suffix,specimen,batch", [
    ("55mm", "1", "D1", "55mm-1", "20261101-55mm-1-D1"),
    ("58 mm", "8", "L2", "58mm-8", "20261101-58mm-8-L2"),
    ("060.0mm", "03", "补拍1", "60mm-3", "20261101-60mm-3-补拍1"),
    ("62.5", "12", "D1-L2", "62.5mm-12", "20261101-62.5mm-12-D1-L2"),
])
def test_names_follow_existing_user_format(size, number, suffix, specimen, batch):
    values = compose_identity(size, number, "20261101", suffix)
    assert values["specimen_id"] == specimen and values["session_id"] == batch


@pytest.mark.parametrize("size,number,date,suffix", [
    ("", "1", "20261101", "D1"), ("0mm", "1", "20261101", "D1"),
    ("60mm", "0", "20261101", "D1"), ("60mm", "abc", "20261101", "D1"),
    ("60mm", "1", "20261131", "D1"), ("60mm", "1", "2026-11-01", "D1"),
    ("60mm", "1", "20261101", "   "),
])
def test_invalid_identity_cannot_be_used_for_capture(size, number, date, suffix):
    with pytest.raises(ValueError):
        compose_identity(size, number, date, suffix)


def test_existing_identity_choices_and_typo_batch_are_read_only(qtbot, tmp_path):
    store = Store(tmp_path / "db.sqlite")
    image = np.full((12, 12, 3), 100, np.uint8)
    old = store.capture(image, tmp_path / "old", "60mm-1", "2026103160mm-1-D1", "0")
    latest = store.capture(image, tmp_path / "old", "65mm-4", "20261101-65mm-4-D1", "0")
    with store.connect() as db:
        db.execute("UPDATE images SET capture_timestamp='2026-10-31T23:00:00+08:00' WHERE image_id=?", (old["image_id"],))
        db.execute("UPDATE images SET capture_timestamp='2026-11-01T01:00:00+08:00' WHERE image_id=?", (latest["image_id"],))
    before = store.rows()
    widget = CaptureIdentity(store, tmp_path / "prefs.json")
    qtbot.addWidget(widget)
    assert widget.specimen.text() == "65mm-4"
    assert isinstance(widget.suffix, QLineEdit) and not isinstance(widget.suffix, QComboBox)
    assert widget.suffix.text() == "" and widget.session.text() == ""
    widget.suffix.setText("D1")
    assert widget.session.text() == QDate.currentDate().toString("yyyyMMdd")+"-65mm-4-D1"
    assert all(widget.part_number.findText(str(number)) >= 0 for number in range(1, 9))
    assert all(widget.size.findText(size+"mm") >= 0 for size in ("55", "58", "60", "62", "65"))
    assert widget.date.calendarPopup() and widget.specimen.isReadOnly() and widget.session.isReadOnly()
    assert store.rows() == before and store.get(old["image_id"])["session_id"] == "2026103160mm-1-D1"


def test_size_and_defect_are_independent_and_never_change_measurement(qtbot, tmp_path):
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    capture = window.capture
    baseline = (window.measurement.nominal.value(), window.measurement.tolerance.value(), window.fiducial.options())
    assert [capture.condition.itemData(i) for i in range(capture.condition.count())] == [
        "normal", "missing_tooth", "surface_pit", "contamination", "mixed"]
    assert capture.condition.findData("oversize") < 0 and capture.condition.findData("undersize") < 0
    assert window.dataset.condition.findText("oversize") < 0 and window.dataset.condition.findText("undersize") < 0
    for size in ("55mm", "58mm", "60mm", "62mm", "65mm"):
        capture.identity.size.setCurrentText(size)
        for defect in range(capture.condition.count()):
            capture.condition.setCurrentIndex(defect)
            assert capture.specimen.text().startswith(size+"-")
            assert (window.measurement.nominal.value(), window.measurement.tolerance.value(), window.fiducial.options()) == baseline
    assert window.close()


def test_preferences_restore_size_but_suffix_remains_user_input(qtbot, tmp_path):
    root = tmp_path / "data"
    window = MainWindow(root, auto_probe=False)
    qtbot.addWidget(window)
    identity = window.capture.identity
    identity.size.setCurrentText("62.5mm")
    identity.part_number.setCurrentText("12")
    identity.suffix.setText("补拍-L2")
    identity.date.setDate(QDate(2026, 10, 20))
    window.capture.condition.setCurrentIndex(window.capture.condition.findData("surface_pit"))
    assert window.close()
    reopened = MainWindow(root, auto_probe=False)
    qtbot.addWidget(reopened)
    assert reopened.capture.specimen.text() == "62.5mm-12"
    assert reopened.capture.identity.date.date() == QDate.currentDate()
    assert reopened.capture.identity.suffix.text() == "" and reopened.capture.session.text() == ""
    reopened.capture.identity.suffix.setText("自己填写的后缀")
    assert reopened.capture.session.text() == QDate.currentDate().toString("yyyyMMdd")+"-62.5mm-12-自己填写的后缀"
    assert reopened.capture.condition.currentData() == "surface_pit"
    assert reopened.close()


def test_default_date_rolls_over_and_explicit_historical_date_is_kept(qtbot, tmp_path):
    widget = CaptureIdentity(Store(tmp_path / "db.sqlite"), tmp_path / "prefs.json")
    qtbot.addWidget(widget)
    widget.suffix.setText("D1")
    widget.last_today = QDate.currentDate().addDays(-1)
    widget.date.setDate(widget.last_today)
    widget.refresh_today()
    assert widget.date.date() == QDate.currentDate()
    chosen = QDate.currentDate().addDays(-7)
    widget.date.setDate(chosen)
    assert widget.values()["batch_date"] == chosen.toString("yyyyMMdd")


def test_locked_frame_keeps_identity_even_if_controls_change(qtbot, tmp_path):
    from test_region_pipeline import configured_window, close_window
    window, raw, notices = configured_window(qtbot, tmp_path)
    try:
        identity = window.capture.identity
        identity.size.setCurrentText("55mm")
        identity.part_number.setCurrentText("2")
        identity.date.setDate(QDate(2026, 11, 1))
        identity.suffix.setText("D1")
        window.capture.condition.setCurrentIndex(window.capture.condition.findData("contamination"))
        assert window.capture.take()["pending"]
        identity.size.setCurrentText("65mm")
        identity.part_number.setCurrentText("8")
        identity.suffix.setText("D2")
        window.capture.condition.setCurrentIndex(window.capture.condition.findData("normal"))
        qtbot.waitUntil(lambda: window.capture.saved == 1, timeout=6000)
        row = window.last_capture
        assert row["specimen_id"] == "55mm-2" and row["session_id"] == "20261101-55mm-2-D1"
        assert row["sample_condition"] == "contamination"
        saved = json.loads(row["actual_camera_settings"])["capture_identity"]
        assert saved["design_size_mm"] == "55" and saved["specimen_id"] == row["specimen_id"]
        assert not notices
    finally:
        close_window(window)


def test_invalid_selection_blocks_files_and_draft_does_not_block_exit(qtbot, tmp_path):
    from test_region_pipeline import configured_window, close_window
    window, raw, notices = configured_window(qtbot, tmp_path)
    try:
        window.capture.identity.part_number.setCurrentText("abc")
        assert window.capture.take() is None
        assert "数字编号" in notices[-1]
        assert not window.store.rows() and window.capture.pending_capture is None
    finally:
        close_window(window)


def test_corrupt_preferences_falls_back_without_changing_existing_data(qtbot, tmp_path):
    path = tmp_path / "prefs.json"
    path.write_text('{"version":1,"design_size_mm":"oops"}', encoding="utf-8")
    widget = CaptureIdentity(Store(tmp_path / "db.sqlite"), path)
    qtbot.addWidget(widget)
    assert widget.specimen.text() == "60mm-1" and widget.suffix.text() == ""


def test_plain_suffix_input_updates_batch_and_empty_input_blocks_capture(qtbot, tmp_path):
    from test_region_pipeline import configured_window, close_window
    window, raw, notices = configured_window(qtbot, tmp_path)
    try:
        identity = window.capture.identity
        identity.date.setDate(QDate(2026, 11, 1))
        identity.size.setCurrentText("60mm")
        identity.part_number.setCurrentText("1")
        identity.suffix.setText("我自己决定-L2")
        assert window.capture.session.text() == "20261101-60mm-1-我自己决定-L2"
        identity.suffix.clear()
        assert window.capture.specimen.text() == "60mm-1" and window.capture.session.text() == ""
        assert window.capture.take() is None
        assert "填写自定义批次后缀" in notices[-1]
        assert not window.store.rows()
    finally:
        close_window(window)
