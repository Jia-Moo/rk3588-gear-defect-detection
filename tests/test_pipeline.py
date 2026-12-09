import json
from pathlib import Path
import cv2
import numpy as np
import pytest
import yaml
from app.common.io import read_image, write_image_new
from app.common.types import Box, Prediction
from app.database.store import Store
from app.dataset.synthetic import gear_image
from app.dataset.service import assign_splits, export_yolo, validate_dataset
from app.augmentation.transforms import Settings, enhance
from app.calibration.service import Calibration
from app.measurement.diameter import measure, Measurement
from app.annotation.auto import TraditionalAnnotator
from app.inference.fusion import fuse


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "中文目录" / "db.sqlite")


def add(store, tmp_path, specimen="A", session="B", variant=0, synthetic=False):
    return store.capture(gear_image(diameter=400+variant), tmp_path / "原图", specimen, session, "0",
                         settings={"exposure": -5}, provenance="SYNTHETIC TEST DATA" if synthetic else "Hardware Capture",
                         image_space="synthetic_roi" if synthetic else "rectified_board_roi")


def test_original_safety_and_metadata(store, tmp_path):
    a, b = add(store, tmp_path), add(store, tmp_path)
    assert a["image_path"] != b["image_path"]
    assert np.array_equal(read_image(a["image_path"]), gear_image())
    assert json.loads(a["actual_camera_settings"])["exposure"] == -5
    with pytest.raises(FileExistsError):
        write_image_new(a["image_path"], gear_image(diameter=300))
    assert np.array_equal(read_image(a["image_path"]), gear_image())
    assert len(store.integrity()["duplicates"]) == 1


def test_augmentation_lineage_and_seed(store, tmp_path):
    original = add(store, tmp_path)
    boxes = [Box(0, 100, 100, 540, 540)]
    store.annotate(original["image_id"], boxes, "approved")
    source = read_image(original["image_path"])
    settings = Settings(noise=5, seed=53, gamma=1.2)
    a, b = enhance(source, settings), enhance(source, settings)
    assert np.array_equal(a, b) and not np.array_equal(a, source)
    augmented = store.capture(a, tmp_path / "aug", "OTHER", "OTHER", "0", augmentation=settings.dict(), original_id=original["image_id"])
    assert augmented["specimen_id"] == original["specimen_id"]
    assert augmented["session_id"] == original["session_id"]
    assert augmented["boxes"] == store.get(original["image_id"])["boxes"]
    assert augmented["provenance"] == "Digital Augmentation"
    with pytest.raises(ValueError):
        store.remove(original["image_id"])


def test_connected_group_split(store, tmp_path):
    a = add(store, tmp_path, "A", "ONE", 0)
    add(store, tmp_path, "A", "TWO", 5)
    add(store, tmp_path, "B", "TWO", 10)
    add(store, tmp_path, "C", "THREE", 15)
    add(store, tmp_path, "D", "FOUR", 20)
    result = assign_splits(store, by_session=True)
    assert result["groups"] == 3
    linked = [r for r in store.rows() if r["specimen_id"] in ("A", "B")]
    assert len({r["dataset_split"] for r in linked}) == 1
    assert {r["dataset_split"] for r in store.rows()} == {"train", "val", "test"}


def test_review_export_validation_and_leakage(store, tmp_path):
    for i in range(5):
        r = add(store, tmp_path, str(i), str(i), i*10)
        store.annotate(r["image_id"], [Box(0, 100, 100, 540, 540)], "approved")
    extra = add(store, tmp_path, "0", "0", 90)
    store.annotate(extra["image_id"], [], "suggested")
    assign_splits(store)
    path = export_yolo(store, tmp_path / "dataset")
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 5
    validation = validate_dataset(path)
    assert sum(validation["counts"].values()) == 5
    with pytest.raises(ValueError):
        export_yolo(store, path.parent)
    label = next((path.parent / "labels").rglob("*.txt"))
    label.write_text("4 0.5 0.5 0.5 0.5", encoding="utf-8")
    with pytest.raises(ValueError, match="标签"):
        validate_dataset(path)


def test_surface_pit_export_and_model_class_contract(store, tmp_path, monkeypatch):
    """验证 ID 2 的标注导出、新类别配置及旧模型拒绝，测试替身不执行推理。"""
    import sys
    from types import SimpleNamespace
    from app.inference.backend import PyTorchYOLOBackend

    for i in range(3):
        record = store.capture(gear_image(diameter=400+i*10, surface_pit=True), tmp_path / "原图",
                               f"PIT-{i}", f"PIT-SESSION-{i}", "0", condition="surface_pit",
                               provenance="SYNTHETIC TEST DATA", image_space="synthetic_roi")
        store.annotate(record["image_id"], [Box(0, 100, 100, 540, 540),
                       Box(2, 257, 332, 293, 368)], "approved")
    assign_splits(store)
    path = export_yolo(store, tmp_path / "pit_dataset", include_synthetic=True)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["names"] == {0: "gear", 1: "missing_tooth", 2: "surface_pit", 3: "contamination"}
    checked = validate_dataset(path, allow_synthetic=True)
    assert all(checked["class_counts"][split]["2"] == 1 for split in ("train", "val", "test"))
    for label in (path.parent / "labels").rglob("*.txt"):
        assert label.read_text(encoding="utf-8").splitlines()[1].startswith("2 ")

    config["names"][2] = "scratch"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="旧划痕"):
        validate_dataset(path, allow_synthetic=True)

    weights = tmp_path / "model.pt"
    weights.write_bytes(b"class-contract test double; not a real model")
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda *args, **kwargs: SimpleNamespace(names=config["names"], overrides={})))
    with pytest.raises(ValueError, match="旧划痕"):
        PyTorchYOLOBackend(weights)
    config["names"][2] = "surface_pit"
    assert PyTorchYOLOBackend(weights).model.names[2] == "surface_pit"
    assert fuse(Prediction([Box(0, 0, 0, 40, 40, .9), Box(2, 10, 10, 20, 20, .9)]),
                Measurement(status="PASS")) == "NG"


def test_no_data_or_suggestions_cannot_train(store, tmp_path):
    with pytest.raises(ValueError, match="已审核"):
        export_yolo(store, tmp_path / "empty")
    r = add(store, tmp_path)
    store.annotate(r["image_id"], [Box(0, 100, 100, 540, 540, source="traditional_suggestion")], "suggested")
    assign_splits(store)
    with pytest.raises(ValueError, match="已审核"):
        export_yolo(store, tmp_path / "suggestions")


def test_synthetic_training_block(store, tmp_path):
    for i in range(3):
        r = add(store, tmp_path, str(i), str(i), i*20, synthetic=True)
        store.annotate(r["image_id"], [Box(0, 100, 100, 540, 540)], "approved")
    extra = add(store, tmp_path, "0", "0", 90, synthetic=True)
    store.annotate(extra["image_id"], [], "approved")
    assign_splits(store)
    with pytest.raises(ValueError, match="已审核"):
        export_yolo(store, tmp_path / "formal")
    path = export_yolo(store, tmp_path / "debug", include_synthetic=True)
    with pytest.raises(ValueError, match="合成"):
        validate_dataset(path)
    assert validate_dataset(path, allow_synthetic=True)["empty_labels"] == 1


def test_all_empty_labels_blocked(store, tmp_path):
    for i in range(3):
        r = add(store, tmp_path, str(i), str(i), i*20)
        store.annotate(r["image_id"], [], "approved")
    assign_splits(store)
    path = export_yolo(store, tmp_path / "dataset")
    with pytest.raises(ValueError, match="全空"):
        validate_dataset(path)


def test_external_photo_changes_and_extra_images_blocked(store, tmp_path):
    for i in range(3):
        r = add(store, tmp_path, str(i), str(i), i*20)
        store.annotate(r["image_id"], [Box(0, 100, 100, 540, 540)], "approved")
    assign_splits(store)
    path = export_yolo(store, tmp_path / "dataset")
    extra = path.parent / "images/train/extra.png"
    write_image_new(extra, gear_image())
    with pytest.raises(ValueError, match="清单"):
        validate_dataset(path)
    extra.unlink()
    first = store.rows()[0]
    Path(first["image_path"]).write_bytes(b"changed file")
    with pytest.raises(ValueError):
        export_yolo(store, tmp_path / "changed")


def test_atomic_auto_annotation_does_not_replace_human(store, tmp_path):
    r = add(store, tmp_path)
    uid = r["image_id"]
    human = [Box(0, 50, 50, 500, 500)]
    store.annotate(uid, human, "manual_pending")
    assert not store.annotate(uid, [], "suggested", expected_status="unlabeled")
    assert store.get(uid)["annotation_status"] == "manual_pending"
    assert store.boxes(store.get(uid))[0].x1 == 50


def test_stopping_keeps_resume_checkpoint(tmp_path):
    import threading
    from types import SimpleNamespace
    from app.training.checkpoint import StopCheckpoint
    event = threading.Event()
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint with optimizer and epoch")
    trainer = SimpleNamespace(last=checkpoint, epoch=3, epochs=100, stop=False)
    keeper = StopCheckpoint(event)
    event.set()
    keeper.on_model_save(trainer)
    keeper.on_fit_epoch_end(trainer)
    assert trainer.stop
    checkpoint.write_bytes(b"stripped by final evaluation")
    keeper.on_fit_epoch_end(trainer)
    keeper.restore(trainer)
    assert checkpoint.read_bytes() == b"checkpoint with optimizer and epoch"


@pytest.mark.parametrize("kwargs", [{}, {"missing": True}, {"surface_pit": True}, {"contamination": True}, {"missing": True, "surface_pit": True, "contamination": True}, {"diameter": 440}])
def test_robust_diameter_pixels(kwargs):
    image = gear_image(**kwargs)
    result = measure(image)
    assert result.status == "MEASUREMENT UNAVAILABLE"
    assert result.diameter_mm is None
    assert abs(result.diameter_px-kwargs.get("diameter", 400)) < 2


def test_calibration_dimension_guard_and_failure(tmp_path):
    cal = Calibration()
    cal.set_scale(60, 400, (640, 640), "SYNTHETIC TEST DATA 基础逻辑校验")
    path = tmp_path / "cal.json"
    cal.save(path)
    cal = Calibration.load(path)
    result = measure(gear_image(missing=True), cal)
    assert result.status == "PASS" and abs(result.diameter_mm-60) < .3
    assert measure(gear_image(diameter=440), cal).status == "NG"
    assert "分辨率" in measure(np.zeros((320, 320, 3), np.uint8), cal).reason
    assert measure(np.zeros((640, 640, 3), np.uint8)).diameter_px is None
    edge = gear_image(diameter=620)
    edge = np.roll(edge, 100, axis=1)
    assert measure(edge).status == "MEASUREMENT UNAVAILABLE"


def test_auto_suggestion_not_a_yolo_prediction():
    boxes = TraditionalAnnotator().suggest(gear_image(contamination=True))
    assert any(b.class_id == 0 for b in boxes)
    assert any(b.class_id == 3 for b in boxes)
    assert all(b.confidence is None and b.source == "traditional_suggestion" for b in boxes)


def test_fusion_never_passes_unloaded_or_uncalibrated():
    gear = Box(0, 0, 0, 20, 20, .9)
    defect = Box(1, 0, 0, 10, 10, .8)
    assert fuse(None, Measurement(status="PASS")) == "UNKNOWN"
    assert fuse(Prediction(), Measurement()) == "NO PART"
    assert fuse(Prediction([gear]), Measurement()) == "MEASUREMENT UNAVAILABLE"
    assert fuse(Prediction([gear]), Measurement(status="PASS")) == "PASS"
    assert fuse(Prediction([gear, defect]), Measurement()) == "NG"
    assert fuse(Prediction([gear, gear]), Measurement(status="PASS")) == "UNKNOWN"
    assert fuse(Prediction([defect]), Measurement(status="PASS")) == "UNKNOWN"
