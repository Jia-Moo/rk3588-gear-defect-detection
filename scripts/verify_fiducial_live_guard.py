"""真实相机无内参时的保护验收：不保存相机图像、不伪造标定。"""
import argparse
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from app.gui.window import MainWindow
from app.common.io import ROOT, write_json
from verify_fiducial_gui import wait_for


def main(index):
    app = QApplication([])
    folder = ROOT / "runs/verification" / ("fiducial_live_guard_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    window = MainWindow(folder / "data", auto_probe=False)
    window.show()
    notes = []
    window.notify = notes.append
    evidence = {"camera_index": index, "scope": "真实相机输入与缺少内参时的保护，不是实际纸板标定或尺寸精度测试"}
    try:
        window.capture.camera.setCurrentText(str(index))
        window.capture.open_camera()
        window.fiducial.enabled.setChecked(True)
        window.navigation.setCurrentRow(10)
        wait_for(lambda: window.fiducial.last is not None, 20)
        _, plane, measurement, metadata = window.fiducial.last
        assert not plane.valid and measurement.diameter_mm is None
        assert measurement.status == "MEASUREMENT UNAVAILABLE"
        evidence.update(input_resolution=list(window.latest.shape[1::-1]),
            measurement_status=measurement.status, reason=measurement.reason, stream_id=metadata["stream_id"],
            diameter_mm=measurement.diameter_mm, model_loaded=False)
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        evidence["closed_cleanly"] = bool(window.close())
        evidence["notifications"] = notes
        write_json(folder / "evidence.json", evidence)
        print(evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    main(parser.parse_args().camera)
