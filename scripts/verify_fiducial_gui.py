"""同一套相机输入协议驱动的标记板校正验收，所有输入明确为合成测试。"""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from app.gui.window import MainWindow
from app.camera.sources import ImageSequenceSource
from app.common.io import ROOT, write_image_new, write_json
from test_fiducial import scene


def wait_for(predicate, timeout=15):
    loop = QEventLoop()
    end = time.monotonic()+timeout
    timer = QTimer()
    timer.setInterval(25)
    timer.timeout.connect(lambda: loop.quit() if predicate() or time.monotonic() >= end else None)
    timer.start()
    loop.exec()
    timer.stop()
    if not predicate():
        raise TimeoutError("标记校正 GUI 验收超时")


def main():
    app = QApplication([])
    folder = ROOT / "runs/verification" / ("fiducial_gui_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    image, cal = scene(distortion=True, height=5., distance=450., angles=(6, -3, 2))
    input_file = folder / "synthetic_input.png"
    write_image_new(input_file, image)
    window = MainWindow(folder / "data", auto_probe=False)
    window.show()
    notices = []
    window.notify = notices.append
    window.calibration = cal
    window.capture.start_source(ImageSequenceSource([input_file]), "synthetic-board", "SYNTHETIC TEST DATA")
    wait_for(lambda: window.latest is not None)
    window.fiducial.bind_current()
    window.capture.identity.suffix.setText("SYNTHETIC-PLANE-TEST")
    window.navigation.setCurrentRow(10)
    window.fiducial.print_confirmed.setChecked(True)
    window.fiducial.mode.setCurrentIndex(2)
    window.fiducial.height.setValue(5.)
    window.fiducial.enabled.setChecked(True)
    try:
        wait_for(lambda: window.fiducial.last is not None and window.fiducial.last[1].valid)
        raw, plane, measurement, metadata = window.fiducial.last
        assert measurement.diameter_mm is not None and abs(measurement.diameter_mm-60) < .3
        app.processEvents()
        window.grab().save(str(folder / "fiducial_page.png"))
        write_image_new(folder / "rectified.png", plane.rectified)
        write_image_new(folder / "markers.png", plane.overlay)
        write_json(folder / "evidence.json", {"provenance": "SYNTHETIC TEST DATA", "scope": "相机线程 / GUI / 去畸变 / 平面与高度补偿基础逻辑；没有真实印刷精度或缺陷模型结论",
            "measurement": asdict(measurement), "plane": plane.details, "notifications": notices,
            "model_loaded": False})
        assert not notices
        print(folder)
    finally:
        window.close()


if __name__ == "__main__":
    main()
