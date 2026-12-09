"""板端正式入口；USB 设备名绑定，独立板端数据目录，保留实时运行状态。"""
import argparse,sys,time,fcntl,signal,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json
from app.common.runtime import configure_runtime


def main():
    parser = argparse.ArgumentParser(description='GearVision RK3588 NPU 检测平台')
    parser.add_argument('--smoke', action='store_true', help='启动并关闭界面，不打开摄像头')
    args = parser.parse_args()
    lock=open(ROOT/'runs/deployment/gui.lock','w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('GearVision already running');return 0
    configure_runtime()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from app.gui.window import MainWindow
    from app.camera.devices import dshow_devices
    app=QApplication([])
    w=MainWindow(ROOT/'data', auto_probe=False, config_path=ROOT/'configs/rk3588.yaml')
    w.setWindowTitle('GearVision · RK3588 NPU 检测平台')
    from app.common.performance import ResultTrace
    trace_path=ROOT/f'runs/deployment/live_trace_{time.time_ns()}.jsonl' if os.environ.get('GEARVISION_TRACE')=='1' else None
    if trace_path:w.detection.trace=ResultTrace(trace_path)
    # 正式部署选择来自板端配置；验收时允许显式指定候选，不改写配置。
    if os.environ.get('GEARVISION_MODEL'):
        w.detection.weights.setText(str(ROOT/os.environ['GEARVISION_MODEL']))
    if os.environ.get('GEARVISION_NG_THRESHOLD'):
        w.detection.defect.setValue(float(os.environ['GEARVISION_NG_THRESHOLD']))
    w.detection.device.setCurrentText('npu');w.detection.geometry_profile='flank_v6'
    w.navigation.setCurrentRow(7);w.show()
    if args.smoke:
        QTimer.singleShot(500, w.close)
        return app.exec()
    devices=dshow_devices();cams=[d for d in devices if 'DCXIN' in d['name'].upper()]
    w.capture.scanned(devices)
    if len(cams)==1:
        w.capture.select_camera(cams[0]['index']);w.capture.open_camera()
    else:w.statusBar().showMessage('请连接唯一的 DCXIN 摄像头，再到采集页搜索并打开')
    started=False;last_saved=0.;stop_requested=False
    def request_stop(*args):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    def update():
        nonlocal started,last_saved
        if stop_requested:w.close();return
        settings=w.metadata.get('settings',{})
        if w.latest is not None and w.calibration.camera_stream_id!=w.metadata.get('stream_id'):
            # 同一物理 DCXIN、原分辨率、固定焦距，迁移 Windows 内参绑定；不修改矩阵或比例。
            previous=w.calibration.lens_settings or {}
            if (len(cams)==1 and settings.get('device_id')==cams[0]['device_id']
                and settings.get('focus')==previous.get('focus')==1000 and settings.get('autofocus')==0
                and list(w.latest.shape[1::-1])==w.calibration.image_size==[1920,1080]):
                w.fiducial.bind_current();w.session.save()
        if not started and w.latest is not None and w.fiducial.last is not None:
            w.detection.start();started=True
        now=time.perf_counter()
        state={'timestamp':time.time(),'camera':w.capture.status.text(),'camera_settings':settings,
               'state':w.detection.state.text(),'performance':w.detection.performance.text(),
               'measurement':w.detection.measurement_summary.text(),'size':w.detection.size_summary.text(),
               'weights':w.detection.weights.text(),'model_started':started,'calibration_bound':w.calibration.camera_stream_id==w.metadata.get('stream_id'),
               'fiducial_state':w.fiducial.state.text() if hasattr(w.fiducial,'state') else '',
               'new_training_photos':w.capture.saved,'trace_file':str(trace_path) if trace_path else None}
        if w.detection.last:
            record=w.detection.last[2];state['last_result']=record
            # 结果到达间隔已由正式界面统计，不把定时器频率当成推理帧率。
        write_json(ROOT/'runs/deployment/live_state.json',state)
        if now-last_saved>10:
            w.grab().save(str(ROOT/'runs/deployment/live_gui.png'));last_saved=now
    timer=QTimer();timer.setInterval(2000);timer.timeout.connect(update);timer.start()
    return app.exec()


if __name__=='__main__':raise SystemExit(main())
