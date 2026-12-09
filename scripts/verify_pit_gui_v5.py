"""使用应用真实Qt流水线与当前DCXIN作前后对照；数据目录隔离，不拍训练照片。"""
import sys,json,time,shutil,argparse,traceback
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json,write_image_new
from app.common.runtime import configure_runtime

def main():
    args=argparse.ArgumentParser();args.add_argument('--seconds',type=int,default=60);opt=args.parse_args()
    configure_runtime()
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QEventLoop,QTimer
    from app.gui.window import MainWindow
    from app.common.performance import ResultTrace
    from app.camera.devices import dshow_devices
    base=ROOT/'runs/pit_recovery_20261102_v5';out=base/'live_gui';out.mkdir(exist_ok=False)
    selected=json.loads((base/'evaluation_state.json').read_text(encoding='utf8'))
    if selected['phase']!='test_passed':raise RuntimeError('固定测试保护未通过，不能进入部署性能验收')
    candidate=Path(selected['weights'])
    data=out/'data';(data/'calibration').mkdir(parents=True)
    session_bytes=(ROOT/'data/calibration/last_session.json').read_bytes()
    shutil.copy2(ROOT/'data/calibration/last_session.json',data/'calibration/last_session.json')
    app=QApplication([]);window=MainWindow(data,auto_probe=False);messages=[];exceptions=[]
    window.notify=messages.append
    def exception_hook(kind,value,tb):
        exceptions.append(''.join(traceback.format_exception(kind,value,tb)));write_json(out/'exceptions.json',exceptions)
    sys.excepthook=exception_hook
    window.setWindowTitle('GearVision · 凹坑恢复性能验收（诊断目录）');window.navigation.setCurrentRow(7);window.show()
    def wait(predicate,timeout):
        loop=QEventLoop();timer=QTimer();deadline=time.perf_counter()+timeout;timer.setInterval(20)
        timer.timeout.connect(lambda:loop.quit() if predicate() or time.perf_counter()>=deadline or exceptions else None)
        timer.start();loop.exec();timer.stop()
        if exceptions:raise RuntimeError(exceptions[-1])
        if not predicate():raise TimeoutError('真实GUI验收等待超时；'+window.detection.state.text())
    report={'seconds_per_arm':opt.seconds,'original_session_unchanged':None,'phases':{},'messages':messages}
    try:
        devices=dshow_devices();cams=[d for d in devices if d['name']=='DCXIN Camera']
        if len(cams)!=1:raise RuntimeError('DCXIN摄像头身份不唯一或未连接')
        window.capture.scanned(devices);window.capture.select_camera(cams[0]['index']);window.capture.open_camera()
        wait(lambda:window.latest is not None and window.fiducial.last is not None,20)
        for name,weights,profile in [('baseline',ROOT/'models/gear_rotation_v2.pt','legacy'),
                ('candidate',candidate,'flank_v6')]:
            write_json(out/'phase.json',{'phase':name,'status':'warming'})
            window.detection.geometry_profile=profile;window.detection.weights.setText(str(weights));window.detection.device.setCurrentText('0')
            window.detection.start();wait(lambda:window.detection.last is not None,35)
            start=time.perf_counter();wait(lambda:time.perf_counter()-start>=5,8)
            trace_path=out/(name+'.jsonl');window.detection.trace=ResultTrace(trace_path)
            start=time.perf_counter();write_json(out/'phase.json',{'phase':name,'status':'measuring','seconds':opt.seconds})
            wait(lambda:time.perf_counter()-start>=opt.seconds,opt.seconds+3)
            elapsed=time.perf_counter()-start
            if window.detection.last is not None:
                _,overlay,record,roi,_=window.detection.last
                write_image_new(out/(name+'_overlay.png'),overlay);write_image_new(out/(name+'_roi.png'),roi);write_json(out/(name+'_last_record.json'),record)
            window.detection.trace.close();window.detection.trace=None
            rows=[json.loads(line) for line in trace_path.read_text(encoding='utf8').splitlines()]
            results=[r for r in rows if r['event']=='result'];ids=[r['frame_monotonic'] for r in results]
            assert len(ids)==len(set(ids)),'检测结果重复使用旧帧'
            summary={'elapsed_seconds':elapsed,'fresh_results':len(results),'actual_fps':len(results)/elapsed,
                'states':dict(Counter(r['state'] for r in results)),
                'counts':dict(Counter(json.dumps(r['counts'],sort_keys=True) for r in results)),
                'unreliable_frames':sum(not r['reliable'] for r in results),
                'invalidations':dict(Counter(r.get('reason','') for r in rows if r['event']=='invalid')),
                'median_timings_ms':{k:float(np.median([r['timings_ms'][k] for r in results])) for k in results[0]['timings_ms']},
                'diameter_mean_mm':float(np.mean([r['diameter_mm'] for r in results if r['diameter_mm'] is not None])),
                'diameter_std_mm':float(np.std([r['diameter_mm'] for r in results if r['diameter_mm'] is not None])),
                'runtime':results[-1]['device'],'geometry_profile':profile,'weights':str(weights)}
            report['phases'][name]=summary;write_json(out/'summary.json',report)
            assert window.detection.stop()
        write_json(out/'phase.json',{'status':'completed'})
    except Exception as e:
        report['error']=str(e);write_json(out/'summary.json',report);raise
    finally:
        window.detection.stop();window.capture.stop();window.close();app.processEvents()
        report['original_session_unchanged']=(ROOT/'data/calibration/last_session.json').read_bytes()==session_bytes
        write_json(out/'summary.json',report)
        assert report['original_session_unchanged'],'正式相机会话发生变化'

if __name__=='__main__':main()
