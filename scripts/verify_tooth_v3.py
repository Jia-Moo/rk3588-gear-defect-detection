"""固定像素、原始模型输出和真值，比较v2与v3的判定与画框。"""
import importlib.util
import json
import hashlib
import sys
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json
from app.common.types import Box,Prediction
from app.measurement.diameter import Measurement
from app.inference.fusion import fuse
from app.inference.constraints import constrain
from scripts.evaluate_rotation_v2 import samples
from scripts.verify_tooth_constraints import score

OUT=ROOT/'runs/tooth_v3'

def draw(image,boxes):
    panel=Image.fromarray(image[:,:,::-1]);d=ImageDraw.Draw(panel)
    for b in boxes:
        color='lime' if b.class_id==0 else 'orange' if b.confidence is None else 'red'
        d.rectangle((b.x1,b.y1,b.x2,b.y2),outline=color,width=2)
        d.text((max(0,b.x1),max(0,b.y1-12)),f'{b.class_id} '+(f'{b.confidence:.2f}' if b.confidence is not None else 'REVIEW'),fill=color)
    return panel

def main():
    spec=importlib.util.spec_from_file_location('tooth_v2',OUT/'constraints_v2.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    spec=importlib.util.spec_from_file_location('fusion_v2',OUT/'fusion_v2.py');old_fusion=importlib.util.module_from_spec(spec);spec.loader.exec_module(old_fusion)
    known=json.loads((ROOT/'runs/rotation_v2_balanced/comparison/comparison.json').read_text(encoding='utf8'))
    known={(r['mode'],r['id']):r for r in known['records']}
    totals={version:{mode:{c:Counter() for c in range(4)} for mode in ['original','rotation_light']} for version in ['v2','v3']}
    counters={v:Counter() for v in totals};records=[]
    for mode,uid,image,gt in samples():
        cached=known[(mode,uid)]
        assert len(gt)==len(cached['gt']) and all(a['class_id']==b['class_id'] and np.allclose(a['xyxy'],b['xyxy']) for a,b in zip(gt,cached['gt'])), 'Cached labels differ'
        raw=[Box(**b) for b in known[(mode,uid)]['predictions']['new']['raw']]
        rec={'id':uid,'mode':mode,'image_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'gt':gt,'raw':[b.dict() for b in raw]};panels=[]
        positive=any(g['class_id']==1 for g in gt)
        for version,method in [('v2',old.constrain),('v3',constrain)]:
            fusion=old_fusion.fuse if version=='v2' else fuse
            boxes,reliable,details=method(image,raw)
            for c,counts in score(gt,boxes).items():totals[version][mode][c].update(counts)
            counters[version]['unknown']+=not reliable
            counters[version]['independent_true' if positive else 'independent_false']+=details.get('independent_review',0)
            counters[version]['unmarked_positive']+=positive and not any(b.class_id==1 for b in boxes)
            counters[version]['multiple_missing_boxes']+=sum(b.class_id==1 for b in boxes)>1
            state=fusion(Prediction(boxes,reliable=reliable,diagnostics=details),Measurement(status='PASS'))
            counters[version]['incorrect_pass']+=positive and state=='PASS'
            counters[version][('positive_' if positive else 'other_')+state]+=1
            rec[version]={'boxes':[b.dict() for b in boxes],'reliable':reliable,'details':details,
                'state_without_other_ng':state}
            panels.append(draw(image,boxes))
        records.append(rec)
        if positive or rec['v2']['details'].get('independent_review',0) or not rec['v3']['reliable']:
            board=Image.new('RGB',(888,470),'white');d=ImageDraw.Draw(board)
            d.text((2,2),f'{uid[:45]} v2 / v3 | {rec["v3"]["state_without_other_ng"]}',fill='black')
            for i,p in enumerate(panels):p.thumbnail((444,444));board.paste(p,(i*444,26))
            folder=OUT/'comparisons';folder.mkdir(exist_ok=True)
            board.save(folder/(uid+'.jpg'),quality=94)
    write_json(OUT/'comparison.json',{'scope':'Frozen validation images/predictions/labels; full visible system boxes include review candidates, not neural-only accuracy',
        'totals':totals,'summary':counters,'records':records})
    print(json.dumps({'totals':totals,'summary':counters},ensure_ascii=False))

if __name__=='__main__':main()
