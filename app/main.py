import argparse
import logging
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="GearVision 齿轮视觉检测实验平台")
    parser.add_argument("--demo", action="store_true", help="生成明确标记的合成流程测试数据")
    parser.add_argument("--smoke", action="store_true", help="自动关闭的 GUI 冒烟测试，不搜索相机")
    parser.add_argument("--no-probe", action="store_true", help="不自动打开摄像头搜索；可手动选择已知设备")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument('--performance-log',type=Path,help='可选逐结果性能验收日志（新文件）')
    args = parser.parse_args()
    from app.common.runtime import configure_runtime
    configure_runtime()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from app.common.io import ROOT
    from app.gui.window import MainWindow
    (ROOT / "runs").mkdir(exist_ok=True)
    logging.basicConfig(filename=ROOT / "runs/app.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    def exception_hook(kind, value, traceback):
        logging.error("未捕获异常", exc_info=(kind, value, traceback))
        sys.__excepthook__(kind, value, traceback)

    sys.excepthook = exception_hook
    app = QApplication(sys.argv[:1])
    app.setApplicationName("GearVision")
    window = MainWindow(args.data_dir, auto_probe=not (args.smoke or args.no_probe))
    if args.performance_log:
        from app.common.performance import ResultTrace
        window.detection.trace=ResultTrace(args.performance_log)
    if args.no_probe:
        from app.camera.devices import dshow_devices
        window.capture.scanned(dshow_devices())
        window.capture.status.setText("已按设备名称列出摄像头；尚未打开验证，请选择后连接")
    window.show()
    if args.demo:
        QTimer.singleShot(100, window.demo)
    if args.screenshot:
        def screenshot():
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.screenshot))
        QTimer.singleShot(1800, screenshot)
    if args.smoke:
        QTimer.singleShot(2500, window.close)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
