"""真实相机 GUI 集成验收：会保存 4 张诊断原图和 1 张增强图，独立于正式数据。"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from app.common.io import ROOT, write_json
from app.gui.window import MainWindow


def wait_until(predicate, timeout=20):
    import time
    loop = QEventLoop()
    deadline = time.monotonic()+timeout
    timer = QTimer()
    timer.setInterval(30)
    def check():
        if predicate() or time.monotonic() >= deadline:
            loop.quit()
    timer.timeout.connect(check)
    timer.start()
    loop.exec()
    timer.stop()
    if not predicate():
        raise TimeoutError("GUI 验收条件超时")


def main(index):
    app = QApplication([])
    folder = ROOT / "runs/verification" / ("camera_gui_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    window = MainWindow(folder, auto_probe=False)
    messages = []
    window.notify = messages.append
    window.show()
    evidence = {"camera": index, "data_folder": str(folder)}
    original = None
    try:
        window.capture.camera.setCurrentText(str(index))
        window.capture.identity.suffix.setText("HARDWARE-VERIFICATION")
        window.capture.open_camera()
        wait_until(lambda: window.latest is not None)
        evidence["actual_frame"] = list(window.latest.shape[1::-1])
        evidence["camera_settings"] = window.metadata["settings"]
        original = window.hardware.actual["brightness"]
        window.hardware.entries["brightness"].setValue(original+1)
        window.hardware.apply("brightness")
        wait_until(lambda: "brightness" in window.hardware.verified)
        evidence["brightness_verified"] = window.hardware.verified["brightness"]
        window.hardware.command("brightness", original)
        wait_until(lambda: window.hardware.actual.get("brightness") == original)
        original = None
        assert window.capture.take() is not None
        window.capture.interval.setValue(.2)
        window.capture.begin(2)
        wait_until(lambda: window.capture.saved == 3)
        assert not window.capture.timer.isActive()
        window.enhancement.controls["gamma"].setValue(1.1)
        window.enhancement.save()
        evidence["saved_images"] = len(window.store.rows())
        evidence["provenance"] = sorted(set(r["provenance"] for r in window.store.rows()))
        evidence["integrity"] = window.store.integrity()
        assert window.capture.stop()
        window.capture.open_camera()
        wait_until(lambda: window.latest is not None)
        evidence["gui_reconnect"] = True
        assert window.capture.stop()
        evidence["gui_closed_cleanly"] = bool(window.close())
        evidence["notifications"] = messages
        assert not messages
        write_json(folder / "evidence.json", evidence)
        print(json.dumps(evidence, ensure_ascii=False, indent=2))
    except Exception as exc:
        evidence["error"] = str(exc)
        evidence["notifications"] = messages
        write_json(folder / "evidence.json", evidence)
        raise
    finally:
        if original is not None and window.capture.worker and window.capture.worker.isRunning():
            window.hardware.command("brightness", original)
            try:
                wait_until(lambda: window.hardware.actual.get("brightness") == original, 5)
            except TimeoutError:
                pass
        window.capture.stop()
        window.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=1)
    main(parser.parse_args().camera)
