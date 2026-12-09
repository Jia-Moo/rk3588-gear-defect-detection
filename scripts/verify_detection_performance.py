"""固定真实输入比较标记几何、同帧分割复用和耗时；不更换权重或阈值。"""
import sys,time,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.calibration.service import Calibration
from app.calibration.plane import PlaneEstimator,PlaneOptions
from app.measurement.diameter import ForegroundFrame,measure_on_board
from app.inference.backend import PyTorchYOLOBackend
from app.inference.constraints import constrain
from scripts.evaluate_rotation_v2 import samples

OUT=ROOT/'runs/performance_display'

def main():
    backend=PyTorchYOLOBackend(ROOT/'models/gear_rotation_v2.pt','0')
    validation=[]
    for mode,uid,image,gt in samples():
        # 两条代码路径仍应使用完全相同的分割结果和约束，不能为提速放宽轮廓条件。
        from app.common.types import Box
        frozen=json.loads((ROOT/'runs/tooth_v3/comparison.json').read_text(encoding='utf8')) if not validation else frozen
        if not validation:raws={(r['mode'],r['id']):r['raw'] for r in frozen['records']}
        raw=[Box(**b) for b in raws[(mode,uid)]]
        before=constrain(image,raw)
        frame=ForegroundFrame.build(image);after=constrain(image,raw,frame)
        assert before==after
        validation.append({'id':uid,'mode':mode,'same':True})
    ids=['c877635a81de4c8c9649c848258a49ce','a35f0d5c170942528b021b49f0a804bd','c6be980764dc4a869108058c9c78c1ad','4c581aad552f48fa897dbb79a7da74b9']
    geometry=[];timings=[]
    for uid in ids:
        r=json.loads((ROOT/'runs/results'/uid/'result.json').read_text(encoding='utf8'))
        ctx=r['图像校正参数'];cal=Calibration.from_dict(ctx['calibration']);opt=PlaneOptions(**ctx['options']);raw=read_image(r['原始图像'])
        slow=PlaneEstimator(fast_markers=False);fast=PlaneEstimator()
        for n in range(5):
            t=time.perf_counter();old=slow.process(raw,cal,opt);old_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter();new=fast.process(raw,cal,opt);new_ms=(time.perf_counter()-t)*1000
            assert old.valid and new.valid and set(old.details['marker_ids'])==set(new.details['marker_ids'])
            old_m=measure_on_board(old);frame=ForegroundFrame.build(new.rectified)
            if uid==ids[0] and n<2:backend.predict(new.rectified)
            t=time.perf_counter();p=backend.predict(new.rectified,foreground_frame=frame);t1=time.perf_counter()
            new_m=measure_on_board(new,foreground_frame=frame);fit_ms=(time.perf_counter()-t1)*1000
            assert abs(old_m.diameter_mm-new_m.diameter_mm)<.03
            if n>=2:
                timings.append({'id':uid,'plane_before':old_ms,'plane_after':new_ms,
                    **p.diagnostics['timings_ms'],'fit':fit_ms,'detection_processing':(time.perf_counter()-t)*1000+frame.elapsed_ms})
        geometry.append({'id':uid,'diameter_before':old_m.diameter_mm,'diameter_after':new_m.diameter_mm,
            'circle_before':old_m.fitted_diameter_mm,'circle_after':new_m.fitted_diameter_mm,
            'old_reprojection':old.details['reprojection_rms_px'],'new_reprojection':new.details['reprojection_rms_px'],
            'search':new.details.get('marker_search'),'diagnostics':p.diagnostics})
    medians={k:float(np.median([r[k] for r in timings])) for k in timings[0] if k!='id'}
    write_json(OUT/'verification.json',{'validation_equal':len(validation),'validation':validation,'geometry':geometry,'timings':timings,'medians_ms':medians,'runtime':p.diagnostics['runtime']})
    print(json.dumps({'validation_equal':len(validation),'geometry':geometry,'medians_ms':medians},ensure_ascii=False))

if __name__=='__main__':main()
