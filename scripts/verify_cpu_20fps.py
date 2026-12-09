"""核验CPU优化前后同帧像素、轮廓、尺寸和缺齿输出；计时与正确性分开记录。"""
import sys,importlib.util,json,time,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.runtime import configure_runtime
from app.common.types import Box,Prediction
from app.measurement.diameter import ForegroundFrame,measure_on_board,measure,Measurement
from app.calibration.plane import PlaneEstimator,PlaneOptions
from app.calibration.service import Calibration
from app.inference.constraints import constrain
from app.inference.backend import PyTorchYOLOBackend
from app.inference.fusion import fuse
from scripts.evaluate_rotation_v2 import samples
from scripts.verify_tooth_constraints import score

OUT=ROOT/'runs/cpu_20fps'

def baseline(name):
    spec=importlib.util.spec_from_file_location('reference_'+name,OUT/(name+'_before.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module

def main():
    configure_runtime();old_d=baseline('diameter');old_p=baseline('plane');old_s=baseline('service')
    cached=json.loads((ROOT/'runs/tooth_v3/comparison.json').read_text(encoding='utf8'))
    raws={(r['mode'],r['id']):r['raw'] for r in cached['records']}
    records=[];timing=[]
    for mode,uid,image,gt in samples():
        t=time.perf_counter();a=old_d.ForegroundFrame.build(image);ma=old_d.measure(image,foreground_frame=a);t1=time.perf_counter()
        b=ForegroundFrame.build(image);mb=measure(image,foreground_frame=b);t2=time.perf_counter()
        assert a.error==b.error and np.array_equal(a.contour,b.contour) and np.array_equal(a.mask,b.mask),(uid,'segmentation')
        assert a.quality==b.quality and asdict(ma)==asdict(mb),(uid,'measurement')
        raw=[Box(**r) for r in raws[(mode,uid)]]
        ca=constrain(image,raw,a);cb=constrain(image,raw,b);assert ca==cb,(uid,'defect output')
        records.append({'mode':mode,'id':uid,'same_mask':True,'same_measurement':True,'same_constraints':True,
            'reliable':cb[1],'quality':b.quality})
        timing.append({'group':'validation','before':(t1-t)*1000,'after':(t2-t1)*1000})
    ids=['07ed1c1f9b454e88a6723cdd966af9b7','cc635321379e4bd78ad886ede6838eac','a35f0d5c170942528b021b49f0a804bd',
        'c6be980764dc4a869108058c9c78c1ad','4c581aad552f48fa897dbb79a7da74b9']
    backend=PyTorchYOLOBackend(ROOT/'models/gear_rotation_v2.pt','0');real=[]
    for uid in ids:
        r=json.loads((ROOT/'runs/results'/uid/'result.json').read_text(encoding='utf8'));ctx=r['图像校正参数'];raw=read_image(r['原始图像'])
        before=old_p.PlaneEstimator();after=PlaneEstimator();rows=[]
        for n in range(6):
            cv2.setNumThreads(1);t=time.perf_counter();a=before.process(raw,old_s.Calibration.from_dict(ctx['calibration']),old_p.PlaneOptions(**ctx['options']));t1=time.perf_counter()
            cv2.setNumThreads(4);b=after.process(raw,Calibration.from_dict(ctx['calibration']),PlaneOptions(**ctx['options']));t2=time.perf_counter()
            assert a.valid==b.valid and np.array_equal(a.rectified,b.rectified),(uid,'rectified pixels')
            old_m=old_d.measure_on_board(a);fg=ForegroundFrame.build(b.rectified);new_m=measure_on_board(b,foreground_frame=fg)
            old_values,new_values=asdict(old_m),asdict(new_m)
            # 候选搜索路径属于诊断字段；最终角点/姿态、像素、尺寸及质量仍逐项严格相等。
            old_values['calibration_details'].pop('marker_search',None)
            new_values['calibration_details'].pop('marker_search',None)
            assert old_values==new_values,(uid,'physical measurement')
            if n>=2:rows.append({'plane_before_ms':(t1-t)*1000,'plane_after_ms':(t2-t1)*1000})
        boxes=backend._predict_raw(b.rectified,.25)
        old_c=constrain(a.rectified,boxes,old_d.ForegroundFrame.build(a.rectified));new_c=constrain(b.rectified,boxes,fg)
        assert old_c==new_c
        real.append({'id':uid,'same_rectified_pixels':True,'same_measurement':True,'same_defect_boxes':True,
            'marker_search_before':a.details.get('marker_search'),'marker_search_after':b.details.get('marker_search'),
            'diameter_mm':new_m.diameter_mm,'circle_mm':new_m.fitted_diameter_mm,'timing':rows,
            'boxes':[v.dict() for v in new_c[0]],'reliable':new_c[1]})
    write_json(OUT/'verification.json',{'scope':'225previousvalidation views and5storedrealframes; exact numerical consistency regression, not fresh independent accuracy evaluation.',
        'validation':records,'timing':timing,'real_frames':real,'weights_sha256':hashlib.sha256((ROOT/'models/gear_rotation_v2.pt').read_bytes()).hexdigest(),
        'thresholds':{'confidence':.25,'ng':.4,'match_iou':.5}})
    print(json.dumps({'validation_equal':len(records),'real_frames_equal':len(real),
        'measurement_median_ms':{v:float(np.median([r[v] for r in timing])) for v in ['before','after']},
        'plane_median_ms':{v:float(np.median([row[v] for r in real for row in r['timing']])) for v in ['plane_before_ms','plane_after_ms']}},ensure_ascii=False))

if __name__=='__main__':main()
