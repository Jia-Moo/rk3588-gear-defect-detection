"""同帧识别区链路与失败保护；合成几何/模型替身不代表实际缺陷识别率。"""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.common.io import read_image
from app.common.regions import ROI_SPACE
from app.common.types import Box, Prediction
from app.database.store import Store
from app.calibration.plane import PlaneEstimator, PlaneOptions, PlaneResult
from app.gui.window import MainWindow
from app.inference.worker import InferenceWorker
from app.measurement.diameter import measure_on_board
from app.dataset.service import assign_splits, export_yolo, validate_dataset
from test_fiducial import scene


def configured_window(qtbot, tmp_path):
    image, cal = scene(distortion=True)
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    window.show()
    window.capture.worker = SimpleNamespace(stream_id="region-stream", isRunning=lambda: True)
    window.capture.current_source_id = "synthetic-board"
    window.capture.source_kind = "SYNTHETIC TEST DATA"
    window.latest = image
    window.metadata = {"stream_id": "region-stream", "timestamp": "synthetic-frame-1",
                       "monotonic": time.perf_counter(), "settings": {}}
    window.calibration = cal
    window.fiducial.bind_current()
    window.fiducial.print_confirmed.setChecked(True)
    window.fiducial.mode.setCurrentIndex(1)
    window.fiducial.enabled.setChecked(True)
    window.capture.identity.suffix.setText("D1")
    window.metadata["monotonic"] = time.perf_counter()
    notices = []
    window.notify = notices.append
    return window, image, notices


def close_window(window):
    window.capture.worker = None
    window.detection.worker = None
    assert window.close()


def test_snapshot_pair_is_exact_even_when_latest_frame_advances(qtbot, tmp_path):
    window, raw, notices = configured_window(qtbot, tmp_path)
    try:
        expected = PlaneEstimator().process(raw, window.calibration, window.fiducial.options())
        assert expected.valid
        assert window.capture.take()["pending"]
        # GUI 的 latest 已换成完全不同的新帧，磁盘两张图仍必须来自锁定帧。
        window.latest = np.zeros_like(raw)
        window.metadata = {**window.metadata, "timestamp": "synthetic-frame-2", "monotonic": time.perf_counter()}
        qtbot.waitUntil(lambda: window.capture.saved == 1, timeout=6000)
        row = window.last_capture
        assert np.array_equal(read_image(row["raw_image_path"]), raw)
        assert np.array_equal(read_image(row["image_path"]), expected.rectified)
        assert json.loads(row["resolution"]) == list(expected.rectified.shape[1::-1])
        settings = json.loads(row["actual_camera_settings"])
        assert settings["frame_timestamp"] == "synthetic-frame-1"
        assert settings["fiducial"]["details"]["image_to_roi"] == expected.details["image_to_roi"]
        assert settings["fiducial"]["calibration"]["distortion"] == window.calibration.distortion
        assert window.store.integrity()["raw_changed"] == []
        window.annotation.refresh()
        window.annotation.list.setCurrentRow(0)
        assert np.array_equal(window.annotation.canvas.image, expected.rectified)
        assert len(window.store.rows()) == 1  # 全景备份没有混入训练记录。
        assert not notices
    finally:
        close_window(window)


def test_failed_current_capture_never_uses_cached_valid_region(qtbot, tmp_path):
    window, raw, notices = configured_window(qtbot, tmp_path)
    try:
        plane = PlaneEstimator().process(raw, window.calibration, window.fiducial.options())
        metadata = {**window.metadata, "fiducial_generation": window.fiducial.generation, "nominal": 60., "tolerance": .5}
        window.fiducial.on_result(raw, plane, metadata)
        assert window.fiducial.last[1].valid
        window.latest = np.full_like(raw, 255)
        window.metadata = {**window.metadata, "timestamp": "missing-markers", "monotonic": time.perf_counter()}
        window.capture.take()
        qtbot.waitUntil(lambda: bool(notices), timeout=6000)
        assert "当前帧校正失败" in notices[0]
        assert window.capture.saved == 0
        assert not window.store.rows()
        assert not list(window.capture.folder.rglob("*.png"))
        assert window.detection.last is None
        assert window.detection.preview.image_pixmap is not None
        assert '当前帧不可靠' in window.detection.preview.notice.text()
    finally:
        close_window(window)


def test_settings_change_cancels_locked_capture(qtbot, tmp_path):
    window, raw, notices = configured_window(qtbot, tmp_path)
    try:
        window.capture.take()
        window.fiducial.height.setValue(7.)
        assert window.capture.pending_capture is None
        qtbot.wait(300)
        assert not window.store.rows()
        assert window.capture.saved == 0
    finally:
        close_window(window)


def test_model_receives_region_only_and_rejects_invalid_inputs(qtbot, monkeypatch):
    raw, cal = scene()
    plane = PlaneEstimator().process(raw, cal, PlaneOptions(print_confirmed=True, plane_mode="coplanar"))
    inputs = []
    thresholds=[]

    class FakeBackend:
        version = "TEST DOUBLE"
        def __init__(self, *args): pass
        def predict(self, image, confidence, defect_threshold=.4,foreground_frame=None):
            inputs.append(image.copy())
            thresholds.append(defect_threshold)
            return Prediction(model_version=self.version)

    monkeypatch.setattr("app.inference.worker.PyTorchYOLOBackend", FakeBackend)
    worker = InferenceWorker("not-a-real-model")
    metadata = {"fiducial_enabled": True,"defect_threshold":.7}
    assert not worker.submit(raw, cal, 60., .5, .25, metadata, PlaneResult())
    assert not worker.submit(raw, cal, 60., .5, .25, {"fiducial_enabled": False}, plane)
    assert worker.submit(raw, cal, 60., .5, .25, metadata, plane)
    worker.discard_pending()
    assert worker.frames.empty()
    assert worker.submit(raw, cal, 60., .5, .25, metadata, plane)
    try:
        with qtbot.waitSignal(worker.result, timeout=6000) as result:
            worker.start()
        image, prediction, measured, context = result.args
        assert np.array_equal(inputs[0], plane.rectified)
        assert np.array_equal(image, plane.rectified)
        assert np.array_equal(context["_raw"], raw)
        assert context["image_space"] == ROI_SPACE
        assert measured.coordinate_space == ROI_SPACE
    finally:
        worker.requestInterruption()
        assert worker.wait(2000)
    assert len(inputs) == 1
    assert thresholds==[.7]


def test_board_loss_rejects_late_prediction_and_full_frame_fallback(qtbot, tmp_path):
    window, raw, notices = configured_window(qtbot, tmp_path)
    calls = []
    window.detection.worker = SimpleNamespace(isRunning=lambda: True, submit=lambda *args: calls.append(args))
    try:
        f = window.fiducial
        plane = PlaneEstimator().process(raw, window.calibration, f.options())
        metadata = {**window.metadata, "fiducial_enabled": True, "fiducial_generation": f.generation,
                    "nominal": 60., "tolerance": .5, "confidence": .25, "defect_threshold": .4,
                    "specimen_id": "SYNTH", "provenance": "SYNTHETIC TEST DATA"}
        f.on_result(raw, plane, metadata)
        assert len(calls) == 1
        prediction = Prediction([Box(0, 50, 50, 280, 280, .9)], model_version="TEST DOUBLE")
        result_meta = {**metadata, "image_space": ROI_SPACE, "_raw": raw}
        window.detection.on_result(plane.rectified, prediction, measure_on_board(plane), result_meta)
        assert window.detection.last is not None
        failed_meta = {**metadata, "monotonic": time.perf_counter()}
        failed_raw=np.full_like(raw,82)
        window.latest=failed_raw
        f.on_result(failed_raw, PlaneResult(overlay=failed_raw, reason="本帧标记丢失"), failed_meta)
        assert len(calls) == 1
        assert window.detection.last is None
        assert window.detection.preview.image_pixmap is not None
        assert window.detection.preview.image_pixmap.toImage().pixelColor(0,0).red()==82
        window.detection.on_result(plane.rectified, prediction, measure_on_board(plane), result_meta)
        assert window.detection.last is None  # 迟到的成功结果不能覆盖较新的失败。
        assert window.detection.preview.image_pixmap.toImage().pixelColor(0,0).red()==82
        f.enabled.setChecked(False)
        window.metadata = {**window.metadata, "monotonic": time.perf_counter(), "actual_fps": 30}
        window.capture.worker.acknowledge = lambda: None
        window.navigation.setCurrentRow(7)
        window.on_frame(raw, window.metadata)
        assert len(calls) == 1
        assert window.detection.preview.image_pixmap is not None
    finally:
        close_window(window)


def test_legacy_database_is_preserved_but_cannot_annotate_or_train(tmp_path):
    store = Store(tmp_path / "legacy.sqlite3")
    raw, _ = scene()
    row = store.capture(raw, tmp_path / "originals", "OLD", "OLD", "0")
    # 模拟升级前数据库和已审核的全景标签。
    with store.connect() as db:
        db.execute("UPDATE images SET boxes=?,annotation_status='approved',dataset_split='train'",
                   (json.dumps([Box(0, 10, 10, 100, 100).dict()]),))
        for name in ("image_space", "raw_image_path", "raw_sha256", "raw_resolution"):
            db.execute(f"ALTER TABLE images DROP COLUMN {name}")
    reopened = Store(store.path)
    restored = reopened.get(row["image_id"])
    assert restored["image_space"] == "full_frame"
    assert reopened.boxes(restored)[0].x1 == 10
    assert np.array_equal(read_image(restored["image_path"]), raw)
    with pytest.raises(ValueError, match="全景"):
        reopened.annotate(row["image_id"], [], "approved")
    with pytest.raises(ValueError, match="全景"):
        export_yolo(reopened, tmp_path / "export")


def test_unreliable_detection_keeps_current_pixels_and_boxes_with_small_notice(qtbot,tmp_path):
    window,raw,_=configured_window(qtbot,tmp_path)
    try:
        plane=PlaneEstimator().process(raw,window.calibration,window.fiducial.options())
        metadata={**window.metadata,'monotonic':time.perf_counter(),'fiducial_enabled':True,
                  'fiducial_generation':window.fiducial.generation,'defect_threshold':.4,'specimen_id':'TEST',
                  'nominal':60.,'provenance':'SYNTHETIC TEST DATA','confidence':.25,'image_space':ROI_SPACE,'_raw':raw}
        prediction=Prediction([Box(0,50,50,280,280,.9)],reliable=False,diagnostics={'geometry':'unavailable'})
        window.detection.on_result(plane.rectified,prediction,measure_on_board(plane),metadata)
        assert window.detection.preview.image_pixmap is not None
        assert window.detection.preview.notice.text()=='当前帧不可靠'
        assert window.detection.last is not None
        assert window.detection.last[2]['框可靠'] is False
        assert window.detection.state.text()=='UNKNOWN'
    finally:close_window(window)


def test_expired_prediction_does_not_clear_newer_camera_preview(qtbot,tmp_path):
    window,raw,_=configured_window(qtbot,tmp_path)
    try:
        page=window.detection;page.minimum_frame_time=0.;page.result_frame_time=0.
        current=np.full((40,40,3),119,np.uint8);page.preview.display(current)
        metadata={**window.metadata,'monotonic':time.perf_counter()-4,'fiducial_enabled':True,'image_space':ROI_SPACE}
        page.on_result(raw,Prediction(),None,metadata)
        assert page.preview.image_pixmap.toImage().pixelColor(0,0).red()==119
        assert page.minimum_frame_time==0.
    finally:close_window(window)


def test_inference_queue_replaces_pending_frame_with_latest():
    worker=InferenceWorker('not-a-real-model');raw=np.zeros((10,10,3),np.uint8)
    plane=PlaneResult(valid=True,rectified=raw)
    assert worker.submit(raw,None,60,.5,.25,{'fiducial_enabled':True,'token':1},plane)
    assert worker.submit(raw,None,60,.5,.25,{'fiducial_enabled':True,'token':2},plane)
    assert worker.frames.qsize()==1
    assert worker.frames.get_nowait()[5]['token']==2


def test_pair_write_failure_rolls_back_and_augmentation_keeps_region_lineage(tmp_path, monkeypatch):
    store = Store(tmp_path / "paired.sqlite3")
    raw, cal = scene()
    plane = PlaneEstimator().process(raw, cal, PlaneOptions(print_confirmed=True, plane_mode="coplanar"))
    from app.common.io import write_image_new

    def fail_raw(path, image):
        if path.name.endswith("_raw.png"):
            raise OSError("test disk failure")
        write_image_new(path, image)

    with monkeypatch.context() as patch:
        patch.setattr("app.database.store.write_image_new", fail_raw)
        with pytest.raises(OSError):
            store.capture(plane.rectified, tmp_path / "pair", "A", "B", "0", image_space=ROI_SPACE, raw_image=raw)
    assert not store.rows()
    assert not list((tmp_path / "pair").rglob("*.png"))
    parent = store.capture(plane.rectified, tmp_path / "pair", "A", "B", "0", image_space=ROI_SPACE, raw_image=raw)
    store.annotate(parent["image_id"], [Box(0, 50, 50, 280, 280)], "approved")
    augmented = store.capture(plane.rectified, tmp_path / "aug", "X", "Y", "0", original_id=parent["image_id"])
    assert augmented["image_space"] == ROI_SPACE
    assert augmented["raw_image_path"] == parent["raw_image_path"]
    assert augmented["boxes"] == store.get(parent["image_id"])["boxes"]


def test_training_rejects_old_full_frame_manifest(qtbot, tmp_path):
    store = Store(tmp_path / "export.sqlite3")
    from app.dataset.synthetic import populate
    for record in populate(store, tmp_path / "synthetic"):
        store.annotate(record["image_id"], [Box(0, 100, 100, 540, 540)], "approved")
    assign_splits(store)
    path = export_yolo(store, tmp_path / "export", include_synthetic=True)
    assert sum(validate_dataset(path, allow_synthetic=True)["counts"].values()) == 6
    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest:
        record.pop("image_space")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="全景"):
        validate_dataset(path, allow_synthetic=True)
