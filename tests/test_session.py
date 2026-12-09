"""跨窗口重启验证自动保存、恢复和物理相机匹配，不访问真实摄像头。"""
from dataclasses import asdict
import json
import time
from types import SimpleNamespace
import numpy as np
import pytest
from app.calibration.service import Calibration
from app.camera.sources import OpenCVCameraSource
from app.common.io import write_json
from app.gui.window import MainWindow


def saved_calibration():
    return Calibration(camera_matrix=[[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]],
        distortion=[0.] * 5, image_size=[640, 480], rms=.2, method="charuco",
        camera_id="0", camera_device_id="test-camera-a", camera_stream_id="old-stream",
        lens_settings={"backend": "DSHOW", "focus": 1000., "autofocus": 2.})


def make_window(qtbot, root):
    window = MainWindow(root, auto_probe=False)
    qtbot.addWidget(window)
    return window


def test_exit_and_restart_restore_intrinsics_and_all_measurement_options(qtbot, tmp_path):
    root = tmp_path / "data"
    window = make_window(qtbot, root)
    window.calibration = saved_calibration()
    f = window.fiducial
    f.paper.setCurrentText("A3")
    f.measured_x.setValue(99.6)
    f.measured_y.setValue(100.2)
    f.print_confirmed.setChecked(True)
    f.mode.setCurrentIndex(f.mode.findData("height_compensated"))
    f.height.setValue(5.2)
    f.diameter_mode.setCurrentIndex(f.diameter_mode.findData("fitted_circle"))
    f.enabled.setChecked(True)
    window.capture.camera.setCurrentText("1")
    window.capture.resolution.setCurrentText("1920×1080")
    window.capture.fps.setValue(30)
    window.measurement.nominal.setValue(60.1)
    window.measurement.tolerance.setValue(.3)
    assert window.close()

    snapshot = json.loads((root / "calibration/last_session.json").read_text(encoding="utf-8"))
    assert snapshot["calibration"]["camera_stream_id"] == ""
    reopened = make_window(qtbot, root)
    try:
        assert reopened.calibration.camera_matrix == saved_calibration().camera_matrix
        assert reopened.calibration.distortion == [0.] * 5
        assert reopened.calibration.camera_device_id == "test-camera-a"
        assert reopened.calibration.camera_stream_id == ""
        assert reopened.fiducial.last is None
        assert reopened.fiducial.options().paper == "A3"
        assert reopened.fiducial.options().scale_xy == pytest.approx((.996, 1.002))
        assert reopened.fiducial.print_confirmed.isChecked()
        assert reopened.fiducial.mode.currentData() == "height_compensated"
        assert reopened.fiducial.height.value() == 5.2
        assert reopened.fiducial.diameter_mode.currentData() == "fitted_circle"
        assert reopened.fiducial.enabled.isChecked()
        assert reopened.capture.camera_index() == 1
        reopened.capture.scanned([{"index": 0, "name": "External"}, {"index": 1, "name": "Internal"}])
        assert reopened.capture.camera_index() == 1
        assert reopened.capture.resolution.currentText() == "1920×1080"
        assert reopened.capture.fps.value() == 30
        assert reopened.measurement.nominal.value() == 60.1
        assert reopened.measurement.tolerance.value() == .3
    finally:
        assert reopened.close()


@pytest.mark.parametrize("change,should_bind", [
    ({}, True),
    ({"device_id": "another-camera-with-same-index"}, False),
    ({"device_id": ""}, False),
    ({"focus": 999.}, False),
    ({"autofocus": 1.}, False),
    ({"backend": "MSMF"}, False),
    ({"image_size": [1280, 720]}, False),
    ({"legacy": True}, False),
])
def test_restored_intrinsics_bind_only_matching_camera(qtbot, tmp_path, change, should_bind):
    window = make_window(qtbot, tmp_path / "data")
    window.calibration = saved_calibration()
    window.calibration.camera_stream_id = ""
    settings = {"device_id": "test-camera-a", **window.calibration.lens_settings}
    settings.update({k: v for k, v in change.items() if k not in ("image_size", "legacy")})
    if change.get("legacy"):
        window.calibration.camera_device_id = ""
    width, height = change.get("image_size", [640, 480])
    image = np.zeros((height, width, 3), np.uint8)
    metadata = {"stream_id": "new-stream", "settings": settings, "monotonic": time.perf_counter(), "actual_fps": 30}
    # 同一物理相机即使重新编号，也可在核对设备路径后恢复绑定。
    window.capture.current_source_id = "2"
    window.capture.worker = SimpleNamespace(source=OpenCVCameraSource(2), stream_id="new-stream",
        isRunning=lambda: True, acknowledge=lambda: None)
    try:
        window.on_frame(image, metadata)
        assert (window.calibration.camera_stream_id == "new-stream") is should_bind
        if should_bind:
            assert window.calibration.camera_id == "2"
            assert window.effective_calibration().camera_matrix is not None
        else:
            assert window.effective_calibration().camera_matrix is None
    finally:
        window.capture.worker = None
        assert window.close()


def test_old_export_is_loaded_once_and_clear_remains_cleared(qtbot, tmp_path):
    root = tmp_path / "data"
    old = asdict(saved_calibration())
    old.pop("camera_device_id")
    write_json(root / "calibration/calibration.json", old)
    window = make_window(qtbot, root)
    assert window.calibration.camera_matrix == old["camera_matrix"]
    assert window.calibration.camera_stream_id == ""
    assert window.calibration.camera_device_id == ""
    window.measurement.clear()
    assert window.close()
    reopened = make_window(qtbot, root)
    try:
        assert reopened.calibration.camera_matrix is None
        assert (root / "calibration/calibration.json").is_file()
    finally:
        assert reopened.close()


@pytest.mark.parametrize("content", ["{broken json", '{"version": 99}',
    json.dumps({"version": 1, "calibration": {"camera_matrix": [[1.]], "distortion": [0.] * 5}})])
def test_corrupt_session_does_not_prevent_startup(qtbot, tmp_path, content):
    path = tmp_path / "data/calibration/last_session.json"
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    window = make_window(qtbot, tmp_path / "data")
    try:
        assert window.calibration.camera_matrix is None
        assert "无法读取" in window.statusBar().currentMessage()
        assert "未能自动恢复" in window.fiducial.log.toPlainText()
    finally:
        assert window.close()


def test_save_failure_keeps_window_open_and_intrinsics_in_memory(qtbot, tmp_path, monkeypatch):
    window = make_window(qtbot, tmp_path / "data")
    window.calibration = saved_calibration()
    notices = []
    window.notify = notices.append

    def fail_save():
        raise PermissionError("测试保存失败")

    with monkeypatch.context() as patch:
        patch.setattr(window.session, "save", fail_save)
        assert not window.close()
        assert not window.closing
        assert window.calibration.camera_matrix is not None
        assert len(notices) == 1 and "自动保存" in notices[0]
    assert window.close()
