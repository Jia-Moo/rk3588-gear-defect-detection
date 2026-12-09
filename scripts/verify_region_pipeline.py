"""实拍原图离线回放验收。模型为显式测试替身，不评价真实缺陷识别率。"""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtCore import QEventLoop, QTimer
from app.calibration.service import Calibration
from app.calibration.plane import PlaneEstimator
from app.camera.sources import ImageSequenceSource
from app.common.io import ROOT, read_image, write_image_new, write_json
from app.common.types import Box, Prediction
from app.gui.window import MainWindow
import app.inference.worker as inference_module
import app.gui.detection as detection_module


def wait_for(predicate, timeout=10):
    loop = QEventLoop()
    timer = QTimer()
    end = time.monotonic()+timeout
    timer.timeout.connect(lambda: loop.quit() if predicate() or time.monotonic() >= end else None)
    timer.start(25)
    loop.exec()
    timer.stop()
    if not predicate():
        raise TimeoutError("识别区回放验收超时")


class TestBackend:
    version = "TEST DOUBLE - NO DEFECT MODEL"
    inputs = []

    def __init__(self, *args): pass

    def predict(self, image, confidence):
        self.inputs.append(image.copy())
        h, w = image.shape[:2]
        # 框仅用于验证坐标空间和保存流程，不是识别结果或人工真值。
        return Prediction([Box(0, w*.15, h*.15, w*.85, h*.85, .9, "flow_test")], 1., self.version)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--session", type=Path, default=ROOT / "data/calibration/last_session.json")
    args = parser.parse_args()
    session = json.loads(args.session.read_text(encoding="utf-8"))
    original = read_image(args.image)
    folder = ROOT / "runs/verification" / ("region_pipeline_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True)
    app = QApplication([])
    font_id = QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    families = QFontDatabase.applicationFontFamilies(font_id)
    if families:
        app.setFont(QFont(families[0], 10))
    window = MainWindow(folder / "data", auto_probe=False)
    notices = []
    window.notify = notices.append
    window.annotation.notify = notices.append
    window.calibration = Calibration.from_dict(session["calibration"])
    window.show()
    inference_module.PyTorchYOLOBackend = TestBackend
    detection_module.ROOT = folder
    try:
        window.capture.start_source(ImageSequenceSource([args.image]), "image-sequence", "Image Sequence")
        wait_for(lambda: window.latest is not None)
        f = window.fiducial
        f.bind_current()
        config = session["fiducial"]
        f.paper.setCurrentText(config["paper"])
        f.measured_x.setValue(config["measured_x"])
        f.measured_y.setValue(config["measured_y"])
        f.mode.setCurrentIndex(f.mode.findData(config["plane_mode"]))
        f.height.setValue(config["height_mm"])
        f.diameter_mode.setCurrentIndex(f.diameter_mode.findData(config["diameter_mode"]))
        f.print_confirmed.setChecked(config["print_confirmed"])
        f.enabled.setChecked(True)
        window.capture.identity.suffix.setText("REPLAY-ONLY")
        wait_for(lambda: f.last is not None and f.last[1].valid)
        expected = PlaneEstimator().process(original, window.calibration, f.options())
        window.capture.begin(3)
        window.capture.timer.setInterval(150)
        wait_for(lambda: window.capture.saved == 3)
        assert not window.capture.timer.isActive()
        pair_checks = []
        for row in window.store.rows():
            raw_equal = np.array_equal(read_image(row["raw_image_path"]), original)
            roi_equal = np.array_equal(read_image(row["image_path"]), expected.rectified)
            assert raw_equal and roi_equal
            pair_checks.append({"image_id": row["image_id"], "raw_equal": raw_equal, "roi_equal": roi_equal,
                                "raw_path": row["raw_image_path"], "region_path": row["image_path"]})
        app.processEvents()
        window.grab().save(str(folder / "capture.png"))
        window.navigation.setCurrentRow(4)
        window.annotation.list.setCurrentRow(0)
        assert np.array_equal(window.annotation.canvas.image, expected.rectified)
        app.processEvents()
        window.grab().save(str(folder / "annotation.png"))
        window.navigation.setCurrentRow(7)
        window.detection.start()
        wait_for(lambda: window.detection.last is not None)
        assert TestBackend.inputs and all(np.array_equal(image, expected.rectified) for image in TestBackend.inputs)
        window.detection.save()
        saved_result = next((folder / "runs/results").glob("*/result.json"))
        result_folder = saved_result.parent
        assert np.array_equal(read_image(result_folder / "raw.png"), original)
        assert np.array_equal(read_image(result_folder / "rectified.png"), expected.rectified)
        assert read_image(result_folder / "overlay.png").shape == expected.rectified.shape
        app.processEvents()
        window.grab().save(str(folder / "detection_test_double.png"))
        # 切到缺少标记的新输入，重新绑定回放内参；不得继续预测或保存旧图。
        assert window.detection.stop()
        blank_path = folder / "blank_input.png"
        write_image_new(blank_path, np.full_like(original, 255))
        window.capture.start_source(ImageSequenceSource([blank_path]), "image-sequence", "Image Sequence")
        wait_for(lambda: window.latest is not None)
        f.bind_current()
        wait_for(lambda: f.last is not None and not f.last[1].valid)
        before_calls = len(TestBackend.inputs)
        window.detection.start()
        before_rows = len(window.store.rows())
        window.capture.take()
        wait_for(lambda: bool(notices))
        assert "当前帧校正失败" in notices[-1]
        assert len(window.store.rows()) == before_rows
        assert len(TestBackend.inputs) == before_calls
        assert window.detection.last is None and window.detection.preview.image_pixmap is None
        app.processEvents()
        window.grab().save(str(folder / "calibration_failed.png"))
        evidence = {"scope": "已保存实拍原图的离线回放；不占用摄像头，不训练模型，预测与框为 TEST DOUBLE，仅验证流程",
            "source": str(args.image.resolve()), "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
            "raw_size": list(original.shape[1::-1]), "region_size": list(expected.rectified.shape[1::-1]),
            "calibration_source": str(args.session.resolve()), "options": asdict(f.options()),
            "pairs": pair_checks, "same_measurement_region": True, "clean_pixels_exact": True,
            "annotation_region_exact": True, "test_backend_region_exact": True,
            "failed_frame_saved": False, "failed_frame_predicted": False, "failed_frame_kept_old_preview": False,
            "detector_result_saved": str(saved_result), "expected_failure_notice": notices,
            "measurement_algorithm_sha256": hashlib.sha256((ROOT / "app/measurement/diameter.py").read_bytes()).hexdigest()}
        write_json(folder / "evidence.json", evidence)
        print(json.dumps({"folder": str(folder), "raw_size": evidence["raw_size"], "region_size": evidence["region_size"],
                          "pairs": len(pair_checks), "all_checks_passed": True}, ensure_ascii=False))
    finally:
        assert window.close()


if __name__ == "__main__":
    main()
