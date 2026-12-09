"""冻结模型原始框，仅在训练/验证及历史验证变换上比较几何；不读取测试集。"""
import sys,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.runtime import configure_runtime
from app.common.types import Box,Prediction
from app.inference.constraints import constrain
from app.inference.fusion import fuse
from app.measurement.diameter import Measurement
from scripts.evaluate_round2 import matches
from scripts.evaluate_rotation_v2 import samples

def main():
    sys.stdout.reconfigure(encoding='utf8');configure_runtime();out=ROOT/'runs/defect_plan_20261102_v4';data=ROOT/'data/datasets/collection_20261102_v4_shapes'
    old=json.loads((ROOT/'runs/annotation_reaudit_20261102_v3/evaluation/metrics.json').read_text(encoding='utf8'))
    rows=[];totals=defaultdict(Counter);counts=defaultdict(Counter)
    def compare(image,raw,gt,label):
        record={'label':label,'gt':gt,'modes':{}};positive=any(g['class_id']==1 for g in gt)
        for mode,enabled in [('legacy',False),('flank',True)]:
            boxes,reliable,d=constrain(image,raw,enhanced=enabled)
            pp=[{'class_id':b.class_id,'xyxy':[b.x1,b.y1,b.x2,b.y2]} for b in boxes if b.confidence is not None]
            score,*_=matches(gt,pp);state=fuse(Prediction(boxes,reliable=reliable,diagnostics=d),Measurement(status='PASS'))
            record['modes'][mode]={'boxes':[b.dict() for b in boxes],'reliable':reliable,'diagnostics':d,'state':state,'counts':score}
            counts[mode+('_positive' if positive else '_negative')][state]+=1
            totals[mode].update(score[1]);totals[mode]['review_frames']+=any(b.source=='contour_review' for b in boxes)
        rows.append(record)
    for r in old['records']:
        if r['split']!='val':continue
        image=read_image(data/'images/val'/(r['id']+'.png'))
        for name in ['deployed','round2','retrained']:
            raw=[Box(p['class_id'],*p['xyxy'],confidence=p['confidence']) for p in r['models'][name]['raw']]
            compare(image,raw,r['gt'],'val_'+name+'_'+r['id'])
    cache=json.loads((ROOT/'runs/tooth_v3/comparison.json').read_text(encoding='utf8'));cache={(r['mode'],r['id']):r['raw'] for r in cache['records']}
    for mode,uid,im,gt in samples():compare(im,[Box(**b) for b in cache[(mode,uid)]],gt,'historical_'+mode+'_'+uid)
    write_json(out/'geometry_development.json',{'records':rows,'counts':counts,'totals':totals,'scope':'Validation only, fixed raw candidates; no test-driven tuning; rotation rescue excluded equally.'})
    print(json.dumps({'counts':counts,'totals':totals},ensure_ascii=False))

if __name__=='__main__':main()
