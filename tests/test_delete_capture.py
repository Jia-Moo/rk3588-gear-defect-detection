"""使用隔离的测试图片验证删除范围、回滚和界面同步，不操作正式数据。"""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox
from app.common.regions import ROI_SPACE
from app.common.types import Box
from app.database.store import Store
from app.gui.window import MainWindow


def pair(store, folder, specimen="SYNTH-1", value=100):
    return store.capture(np.full((40, 50, 3), value, np.uint8), folder, specimen, "SYNTH-BATCH", "synthetic",
        image_space=ROI_SPACE, raw_image=np.full((80, 120, 3), value, np.uint8), provenance="SYNTHETIC TEST DATA")


def test_delete_pair_only_leaves_other_capture_untouched(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    first = pair(store, tmp_path / "带空格 中文照片", "A")
    second = pair(store, tmp_path / "带空格 中文照片", "B", 120)
    before = {key: Path(second[key]).read_bytes() for key in ("image_path", "raw_image_path")}
    result = store.delete_capture(first["image_id"])
    assert result["deleted_files"] == 2
    assert not Path(first["image_path"]).exists() and not Path(first["raw_image_path"]).exists()
    with pytest.raises(ValueError, match="不存在"):
        store.get(first["image_id"])
    assert len(store.rows()) == 1
    assert all(Path(second[key]).read_bytes() == data for key, data in before.items())
    assert store.integrity()["missing"] == []


def test_augmentation_requires_child_first_and_preserves_shared_original(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    parent = pair(store, tmp_path / "pair")
    child = store.capture(np.full((40, 50, 3), 90, np.uint8), tmp_path / "aug", "X", "Y", "0",
                          original_id=parent["image_id"])
    with pytest.raises(ValueError, match="先删除增强图"):
        store.delete_capture(parent["image_id"])
    assert len(store.rows()) == 2 and Path(parent["image_path"]).exists()
    result = store.delete_capture(child["image_id"])
    assert result["deleted_files"] == 1
    assert result["shared_files_kept"] == [str(Path(parent["raw_image_path"]).resolve())]
    assert Path(parent["raw_image_path"]).exists()
    assert store.get(parent["image_id"])
    assert store.delete_capture(parent["image_id"])["deleted_files"] == 2
    assert store.rows() == [] and not Path(parent["raw_image_path"]).exists()


def test_missing_file_does_not_leave_dangling_record(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    row = pair(store, tmp_path / "pair")
    Path(row["raw_image_path"]).unlink()
    result = store.delete_capture(row["image_id"])
    assert result["deleted_files"] == 1 and len(result["missing_files"]) == 1
    assert not store.rows()


def test_legacy_single_image_can_be_deleted(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    row = store.capture(np.zeros((20, 20, 3), np.uint8), tmp_path / "legacy", "OLD", "OLD", "0")
    assert store.delete_capture(row["image_id"])["deleted_files"] == 1
    assert not Path(row["image_path"]).exists()


def test_second_file_failure_restores_first_and_database(tmp_path, monkeypatch):
    store = Store(tmp_path / "db.sqlite")
    row = pair(store, tmp_path / "pair")
    before = {Path(row[key]): Path(row[key]).read_bytes() for key in ("image_path", "raw_image_path")}
    unlink = Path.unlink

    def locked(path, *args, **kwargs):
        if path == Path(row["raw_image_path"]):
            raise PermissionError("test locked file")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        with pytest.raises(PermissionError, match="test locked file"):
            store.delete_capture(row["image_id"])
    assert store.get(row["image_id"]) == row
    assert all(path.read_bytes() == data for path, data in before.items())


def test_database_commit_failure_restores_both_files(tmp_path, monkeypatch):
    store = Store(tmp_path / "db.sqlite")
    row = pair(store, tmp_path / "pair")
    before = {Path(row[key]): Path(row[key]).read_bytes() for key in ("image_path", "raw_image_path")}
    normal_connect = store.connect

    @contextmanager
    def failed_commit():
        with normal_connect() as db:
            yield db
            raise sqlite3.OperationalError("test commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(store, "connect", failed_commit)
        with pytest.raises(sqlite3.OperationalError, match="test commit failure"):
            store.delete_capture(row["image_id"])
    assert store.get(row["image_id"]) == row
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize("change", ["content", "path"])
def test_changed_content_or_unrelated_path_is_not_deleted(tmp_path, change):
    store = Store(tmp_path / "db.sqlite")
    row = pair(store, tmp_path / "pair")
    other = pair(store, tmp_path / "other", "OTHER", 120)
    if change == "content":
        Path(row["raw_image_path"]).write_bytes(b"externally changed")
    else:
        with store.connect() as db:
            db.execute("UPDATE images SET raw_image_path=?,raw_sha256=? WHERE image_id=?",
                       (other["raw_image_path"], other["raw_sha256"], row["image_id"]))
        # 避免共享引用检查提前跳过，使用无记录的其他文件名。
        unrelated = tmp_path / "unrelated.png"
        unrelated.write_bytes(Path(other["raw_image_path"]).read_bytes())
        with store.connect() as db:
            db.execute("UPDATE images SET raw_image_path=? WHERE image_id=?", (str(unrelated), row["image_id"]))
    with pytest.raises(ValueError, match="外部修改|路径与采集编号"):
        store.delete_capture(row["image_id"])
    assert len(store.rows()) == 2
    assert Path(row["image_path"]).exists()
    assert Path(other["image_path"]).exists() and Path(other["raw_image_path"]).exists()


def test_gui_confirmation_cancel_and_confirm_keep_views_consistent(qtbot, tmp_path, monkeypatch):
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    notices = []
    window.notify = notices.append
    row = pair(window.store, tmp_path / "pair")
    window.dataset.refresh()
    window.dataset.list.setCurrentRow(0)
    window.annotation.refresh()
    window.annotation.list.setCurrentRow(0)
    window.annotation.canvas.boxes = [Box(0, 1, 1, 30, 30)]
    window.annotation.canvas.dirty = True
    window.last_capture = row
    window.capture.saved = 1
    window.capture.saved_ids.add(row["image_id"])
    questions = []

    def cancel(*args):
        questions.append(args)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", cancel)
    qtbot.mouseClick(window.dataset.delete_button, Qt.MouseButton.LeftButton)
    assert questions[0][-1] == QMessageBox.StandardButton.No
    assert row["specimen_id"] in questions[0][2] and "不能撤销" in questions[0][2]
    assert len(window.store.rows()) == 1 and Path(row["raw_image_path"]).exists()
    assert window.annotation.canvas.dirty
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    qtbot.mouseClick(window.dataset.delete_button, Qt.MouseButton.LeftButton)
    assert not window.store.rows()
    assert window.dataset.list.count() == 0 and "总计 0" in window.dataset.stats.text()
    assert window.dataset.preview.image_pixmap is None and not window.dataset.details.toPlainText()
    assert not window.dataset.delete_button.isEnabled()
    assert window.annotation.current_id is None and window.annotation.canvas.image is None
    assert not window.annotation.canvas.dirty and window.annotation.list.count() == 0
    window.annotation.save("approved")  # 已删除的缓存不能被重新保存。
    assert window.last_capture is None and window.capture.saved == 0
    assert not Path(row["image_path"]).exists() and not Path(row["raw_image_path"]).exists()
    assert not notices
    assert window.close()


def test_delete_does_not_discard_another_images_unsaved_annotation(qtbot, tmp_path, monkeypatch):
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    first = pair(window.store, tmp_path / "pair", "A")
    second = pair(window.store, tmp_path / "pair", "B", 120)
    window.annotation.refresh()
    for index in range(window.annotation.list.count()):
        if window.annotation.list.item(index).data(Qt.ItemDataRole.UserRole) == second["image_id"]:
            window.annotation.list.setCurrentRow(index)
    window.annotation.canvas.boxes = [Box(0, 1, 1, 30, 30)]
    window.annotation.canvas.dirty = True
    window.dataset.refresh()
    for index in range(window.dataset.list.count()):
        if window.dataset.list.item(index).data(Qt.ItemDataRole.UserRole) == first["image_id"]:
            window.dataset.list.setCurrentRow(index)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    window.dataset.delete_current()
    assert window.annotation.current_id == second["image_id"] and window.annotation.canvas.dirty
    assert len(window.annotation.canvas.boxes) == 1
    assert len(window.store.rows()) == 1 and Path(second["raw_image_path"]).exists()
    assert window.close()
