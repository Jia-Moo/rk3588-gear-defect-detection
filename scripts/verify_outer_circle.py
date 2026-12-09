"""比较外包圆前后既有测量字段与缺齿约束，新增圆不得改变原判定。"""
import importlib.util
import json
import sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.runtime import configure_runtime
from app.common.types import Box
from app.measurement.diameter import ForegroundFrame,measure
from app.calibration.service import Calibration
from app.inference.constraints import constrain
from scripts.evaluate_rotation_v2 import samples


def main():
    configure_runtime();out=ROOT/'runs/outer_circle'
    spec=importlib.util.spec_from_file_location('outer_circle_reference',out/'diameter_before.py')
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    cached=json.loads((ROOT/'runs/tooth_v3/comparison.json').read_text(encoding='utf8'))
    raws={(r['mode'],r['id']):r['raw'] for r in cached['records']}
    records=[]
    def compare(image,uid,mode,boxes=None):
        a=old.ForegroundFrame.build(image);b=ForegroundFrame.build(image)
        assert a.error==b.error and np.array_equal(a.mask,b.mask) and np.array_equal(a.contour,b.contour)
        cal=Calibration(mm_per_pixel=.25)
        before=old.measure(image,cal,diameter_mode='max_span',foreground_frame=a)
        after=measure(image,cal,diameter_mode='max_span',foreground_frame=b)
        fields=asdict(after)
        for k in ['enclosing_center','enclosing_diameter_px','enclosing_diameter_mm']:fields.pop(k)
        assert asdict(before)==fields,(mode,uid,'legacy measurement changed')
        if boxes is not None:assert constrain(image,boxes,a)==constrain(image,boxes,b),(mode,uid,'defect output changed')
        records.append({'id':uid,'mode':mode,'same_segmentation':True,'same_legacy_measurement':True,
            'same_defect_constraints':True if boxes is not None else None,
            'span_mm':after.maximum_span_mm,'average_circle_mm':after.fitted_diameter_mm,
            'outer_circle_mm':after.enclosing_diameter_mm,'reason':after.reason})
    for mode,uid,image,_ in samples():
        compare(image,uid,mode,[Box(**r) for r in raws[(mode,uid)]])
    for uid in ['936781a8366741b6b0006ec8e0bdec88','8ccea69ce27e48a681d1f8073a276074',
                '0b6fffee85f7475a967b51cd76a07100','07ed1c1f9b454e88a6723cdd966af9b7',
                'cc635321379e4bd78ad886ede6838eac','a35f0d5c170942528b021b49f0a804bd',
                'c6be980764dc4a869108058c9c78c1ad','4c581aad552f48fa897dbb79a7da74b9']:
        compare(read_image(ROOT/'runs/results'/uid/'rectified.png'),uid,'stored_real')
    write_json(out/'verification.json',{'records':records,'scope':'Numerical regression; outer circle uses existing verified tip points. Not independent dimensional accuracy evaluation.'})
    print(json.dumps({'validation_views':225,'stored_real':8,'all_legacy_measurements_equal':True,
        'all_defect_constraints_equal':True},ensure_ascii=False))


if __name__=='__main__':main()
