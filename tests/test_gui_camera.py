import json
import time
from pathlib import Path
import cv2
from PySide6.QtCore import Qt, QPoint
from app.camera.sources import ImageSequenceSource, VideoFileSource, OpenCVCameraSource
from app.camera.worker import CameraWorker
from app.common.io import write_image_new
from app.common.types import Box
from app.dataset.synthetic import gear_image
from app.gui.window import MainWindow
from app.gui.annotation import BoxCanvas


def test_box_drawing_move_resize_delete(qtbot):
    canvas = BoxCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(640, 640)
    canvas.load(gear_image(), [])
    canvas.show()
    qtbot.waitExposed(canvas)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
    qtbot.mouseMove(canvas, QPoint(400, 400))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(400, 400))
    assert len(canvas.boxes) == 1
    assert canvas.boxes[0].x2 == 400
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 200))
    qtbot.mouseMove(canvas, QPoint(230, 220))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(230, 220))
    assert canvas.boxes[0].x1 == 130
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(430, 420))
    qtbot.mouseMove(canvas, QPoint(450, 460))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(450, 460))
    assert canvas.boxes[0].x2 == 450 and canvas.boxes[0].y2 == 460
    canvas.change_category(2)
    assert canvas.boxes[0].class_id == 2
    canvas.remove_selected()
    assert canvas.boxes == []


def test_worker_stop_and_reconnect_sequence(qtbot, tmp_path):
    path = tmp_path / "test.png"
    write_image_new(path, gear_image())
    for _ in range(2):
        source = ImageSequenceSource([path])
        worker = CameraWorker(source)
        with qtbot.waitSignal(worker.frame, timeout=4000) as signal:
            worker.start()
        worker.requestInterruption()
        assert worker.wait(2000)
        assert signal.args[0].shape == (640, 640, 3)


def test_video_source(tmp_path):
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 640))
    assert writer.isOpened()
    for i in range(4):
        writer.write(gear_image(diameter=350+i*10))
    writer.release()
    source = VideoFileSource(path)
    source.open()
    try:
        for _ in range(8):
            assert source.read()[0]
    finally:
        source.close()


def test_gui_empty_demo_capture_annotate_export(qtbot, tmp_path):
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    notifications = []
    window.notify = notifications.append
    window.annotation.notify = notifications.append
    window.show()
    assert window.store.rows() == []
    assert "UNKNOWN" in window.detection.state.text()
    window.demo()
    qtbot.waitUntil(lambda: window.latest is not None, timeout=5000)
    assert len(window.store.rows()) == 6
    assert window.capture.condition.itemText(window.capture.condition.findData("surface_pit")) == "表面凹坑"
    pit_record = next(r for r in window.store.rows() if r["sample_condition"] == "surface_pit")
    window.dataset.condition.setCurrentText("surface_pit")
    assert window.dataset.list.count() == 1
    window.dataset.condition.setCurrentIndex(0)
    assert "表面凹坑" in window.annotation.category.itemText(2)
    window.capture.identity.size.setCurrentText("60mm")
    window.capture.identity.part_number.setCurrentText("1")
    window.capture.identity.suffix.setText("D1")
    # 无标记的几何演示图不能冒充当前帧校正结果。
    assert window.capture.take() is None
    assert notifications and "启用校正" in notifications.pop()
    from test_fiducial import scene
    image, cal = scene()
    board_path = tmp_path / "board.png"
    write_image_new(board_path, image)
    window.calibration = cal
    window.capture.start_source(ImageSequenceSource([board_path]), "synthetic-board", "SYNTHETIC TEST DATA")
    qtbot.waitUntil(lambda: window.latest is not None, timeout=5000)
    window.fiducial.bind_current()
    window.fiducial.print_confirmed.setChecked(True)
    window.fiducial.mode.setCurrentIndex(1)
    window.fiducial.enabled.setChecked(True)
    window.capture.interval.setValue(.1)
    window.capture.begin(3)
    qtbot.waitUntil(lambda: window.capture.saved == 3 or bool(notifications), timeout=6000)
    assert window.capture.saved == 3, (notifications, window.capture.recent.text())
    assert not window.capture.timer.isActive()
    capture = window.last_capture
    assert capture["specimen_id"] == "60mm-1"
    assert capture["provenance"] == "SYNTHETIC TEST DATA"
    window.navigation.setCurrentRow(2)
    window.enhancement.controls["brightness"].setValue(20)
    window.enhancement.save()
    qtbot.waitUntil(lambda: len(window.store.rows()) == 11, timeout=6000)
    augmented = [r for r in window.store.rows() if r["original_image_id"]]
    assert len(augmented) == 1
    window.navigation.setCurrentRow(4)
    pit_item = next(window.annotation.list.item(i) for i in range(window.annotation.list.count())
                    if window.annotation.list.item(i).data(Qt.ItemDataRole.UserRole) == pit_record["image_id"])
    window.annotation.list.setCurrentItem(pit_item)
    window.annotation.category.setCurrentIndex(2)
    window.annotation.canvas.boxes = [Box(0, 100, 100, 540, 540), Box(2, 257, 332, 293, 368)]
    window.annotation.save("approved")
    assert window.store.get(window.annotation.current_id)["annotation_status"] == "approved"
    assert window.store.boxes(window.store.get(pit_record["image_id"]))[1].class_id == 2
    for index in range(10):
        window.navigation.setCurrentRow(index)
    assert not notifications
    assert window.capture.stop()
    assert window.latest is None
    assert window.close()


def test_hardware_set_requires_changed_readback():
    class FakeCap:
        value = 0
        def get(self, prop): return self.value
        def set(self, prop, value):
            self.value = value
            return True
    source = OpenCVCameraSource()
    source.cap = FakeCap()
    assert not source.apply("brightness", 0)["verified"]
    assert source.apply("brightness", 1)["verified"]


def test_named_camera_selection_opens_correct_index_and_restores_choice(qtbot, tmp_path, monkeypatch):
    root = tmp_path / "data"
    devices = [{"index": 0, "name": "DCXIN Camera"}, {"index": 1, "name": "USB2.0 HD UVC WebCam"}]
    window = MainWindow(root, auto_probe=False)
    qtbot.addWidget(window)
    window.capture.scanned(devices)
    assert window.capture.camera.itemText(0) == "DCXIN Camera（编号 0）"
    assert window.capture.camera.itemText(1) == "USB2.0 HD UVC WebCam（编号 1）"
    window.capture.select_camera(1)
    opened = []
    monkeypatch.setattr(window.capture, "start_source", lambda source, source_id, kind: opened.append((source, source_id)))
    window.capture.open_camera()
    assert opened[-1][0].index == 1
    assert opened[-1][1] == "1"
    # 可编辑输入不能误用上一项的隐藏编号。
    window.capture.camera.setEditText("5")
    window.capture.open_camera()
    assert opened[-1][0].index == 5
    window.capture.select_camera(1)
    assert window.close()

    reopened = MainWindow(root, auto_probe=False)
    qtbot.addWidget(reopened)
    try:
        reopened.capture.scanned(devices)
        assert reopened.capture.camera_index() == 1
        assert reopened.capture.camera.currentText() == "USB2.0 HD UVC WebCam（编号 1）"
        reopened.capture.scanned([{"index": 0, "name": "USB Camera"}, {"index": 1, "name": "USB Camera"}])
        assert reopened.capture.camera_index() == 1
    finally:
        assert reopened.close()


def test_camera_probe_keeps_name_and_index_together(qtbot, monkeypatch):
    from app.camera.worker import CameraProbe
    devices = [{"index": 0, "name": "DCXIN Camera", "device_id": "external"},
               {"index": 1, "name": "USB2.0 HD UVC WebCam", "device_id": "internal"}]
    checked = []

    class FakeCapture:
        def __init__(self, index, backend):
            checked.append(index)
        def isOpened(self): return True
        def read(self): return True, gear_image()
        def release(self): pass

    monkeypatch.setattr("app.camera.worker.dshow_devices", lambda: devices)
    monkeypatch.setattr("app.camera.worker.cv2.VideoCapture", FakeCapture)
    probe = CameraProbe()
    with qtbot.waitSignal(probe.found, timeout=3000) as found:
        probe.start()
    assert probe.wait(2000)
    assert checked == [0, 1]
    assert found.args[0] == devices
