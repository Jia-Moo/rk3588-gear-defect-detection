"""正式目录启动已部署优选模型与已保存的DCXIN校正设置，不采集训练照片。"""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json
from app.common.runtime import configure_runtime


def main():
    configure_runtime()
    from app.camera.devices import dshow_devices
    devices=dshow_devices();cams=[d for d in devices if d['name']=='DCXIN Camera']
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    from app.gui.window import MainWindow
    base=ROOT/'runs/final_selection_20261102';app=QApplication([])
    window=MainWindow(ROOT/'data',auto_probe=False);window.setWindowTitle('GearVision · 综合优选模型（正式目录）')
    window.navigation.setCurrentRow(7);window.show();window.capture.scanned(devices)
    if len(cams)==1:window.capture.select_camera(cams[0]['index']);window.capture.open_camera()
    started=False;begin=time.monotonic();timer=QTimer();timer.setInterval(200)
    def verify():
        nonlocal started
        if not started and window.latest is not None and window.fiducial.last is not None:
            window.detection.start();started=True
        if window.detection.last is not None:
            record=window.detection.last[2]
            write_json(base/'formal_live_state.json',{'loaded':True,'camera':'DCXIN Camera','formal_data_dir':str(ROOT/'data'),
                       'weights':window.detection.weights.text(),'geometry_profile':window.detection.geometry_profile,
                       'model_version':record.get('模型版本'),'state':window.detection.state.text(),
                       'display_continuity_fix':hasattr(window.detection,'preview_unverified'),
                       'size_status_text':window.detection.size_summary.text(),'nominal_mm':window.measurement.nominal.value(),'tolerance_mm':window.measurement.tolerance.value(),
                       'new_training_photos':window.capture.saved})
            timer.stop()
        elif time.monotonic()-begin>45:
            write_json(base/'formal_live_state.json',{'loaded':False,'camera_count':len(cams),'state':window.detection.state.text()});timer.stop()
    timer.timeout.connect(verify);timer.start();sys.exit(app.exec())


if __name__=='__main__':main()
