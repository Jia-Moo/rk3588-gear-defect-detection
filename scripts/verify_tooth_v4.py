"""固定权重、阈值和真值，核查光照背景假框修正及待复核原因。"""
import sys,json,importlib.util,hashlib
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json,read_image
from app.common.types import Box,Prediction
from app.inference.constraints import constrain
from app.inference.fusion import fuse
from app.inference.backend import PyTorchYOLOBackend
from app.inference.rotation_review import verify_rotations
from app.measurement.diameter import Measurement
from scripts.evaluate_rotation_v2 import samples
from scripts.verify_tooth_constraints import score
from scripts.verify_tooth_v3 import draw

OUT=ROOT/'runs/tooth_v4'

def main():
    spec=importlib.util.spec_from_file_location('constraints_v3',OUT/'constraints_v3.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    frozen=json.loads((ROOT/'runs/tooth_v3/comparison.json').read_text(encoding='utf8'))
    frozen={(r['mode'],r['id']):r for r in frozen['records']}
    backend=PyTorchYOLOBackend(ROOT/'models/gear_rotation_v2.pt','0')
    def combined(image,raw):
        boxes,reliable,d=constrain(image,raw)
        boxes,d=verify_rotations(image,boxes,reliable,d,lambda rot:backend._predict_raw(rot,.25),.4)
        return boxes,reliable,d
    methods=[('v3',old.constrain),('v4_contour',constrain),('v4',combined)]
    totals={v:{c:Counter() for c in range(4)} for v,_ in methods};states={v:Counter() for v in totals}
    records=[]
    for mode,uid,im,gt in samples():
        cached=frozen[(mode,uid)];assert hashlib.sha256(im.tobytes()).hexdigest()==cached['image_sha256']
        raw=[Box(**b) for b in cached['raw']]
        row={'id':uid,'mode':mode,'gt':gt};positive=any(g['class_id']==1 for g in gt)
        for name,method in methods:
            boxes,reliable,details=method(im,raw)
            state=fuse(Prediction(boxes,reliable=reliable,diagnostics=details),Measurement(status='PASS'))
            for c,s in score(gt,boxes).items():totals[name][c].update(s)
            states[name][('positive_' if positive else 'other_')+state]+=1
            states[name]['multi_gear']+=sum(b.class_id==0 for b in boxes)>1
            states[name]['multi_missing']+=sum(b.class_id==1 for b in boxes)>1
            row[name]={'boxes':[b.dict() for b in boxes],'reliable':reliable,'diagnostics':details,'state':state}
        records.append(row)
    # 实景同一帧亮度与90度旋转回放；只作回归，不能当作新实物测试。
    live=[];live_states={v:Counter() for v in totals}
    for source in json.loads((OUT/'live_raw.json').read_text(encoding='utf8')):
        original=read_image(source['file'])
        for k in range(4):
            for gain in [.85,1.15]:
                im=np.clip(np.rot90(original,k).astype(np.float32)*gain,0,255).astype(np.uint8).copy()
                raw=backend._predict_raw(im,.25)
                row={'source':source['id'],'rotation':k*90,'gain':gain,'raw':[b.dict() for b in raw]};panels=[]
                for name,method in methods:
                    boxes,reliable,d=method(im,raw)
                    state=fuse(Prediction(boxes,reliable=reliable,diagnostics=d),Measurement(status='PASS'))
                    live_states[name][state]+=1;live_states[name]['multi_gear']+=sum(b.class_id==0 for b in boxes)>1
                    live_states[name]['multi_missing']+=sum(b.class_id==1 for b in boxes)>1
                    row[name]={'boxes':[b.dict() for b in boxes],'diagnostics':d,'state':state,'reliable':reliable}
                    panels.append(draw(im,boxes))
                board=Image.new('RGB',(1332,470),'white');ImageDraw.Draw(board).text((2,2),f'{source["id"][:8]} {k*90} gain{gain} v3 / v4contour / v4rotations',fill='black')
                for i,p in enumerate(panels):board.paste(p,(444*i,26))
                folder=OUT/'light_compare';folder.mkdir(exist_ok=True)
                board.save(folder/f'{source["id"]}_{k}_{gain}.jpg',quality=94)
                live.append(row)
    # 原12组待复核的定位置信度及1组无法核验原因，保存完整追溯。
    unresolved=[r for r in records if any(g['class_id']==1 for g in r['gt']) and r['v4']['state'] in ['REVIEW','UNKNOWN']]
    write_json(OUT/'comparison.json',{'scope':'Previously used validation225 and16 deterministic transformed views from2liveframes of1physicalgear; not independent test.',
        'weights_sha256':hashlib.sha256((ROOT/'models/gear_rotation_v2.pt').read_bytes()).hexdigest(),
        'confidence':.25,'ng_threshold':.4,'match_iou':.5,'totals':totals,'states':states,'records':records,'live_states':live_states,'live':live,'unresolved':unresolved})
    print(json.dumps({'totals':totals,'states':states,'live_states':live_states,'unresolved':[(r['id'],r['v4']) for r in unresolved]},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
