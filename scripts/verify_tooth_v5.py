"""边角位置回归；固定旧输出和真值，不调预测/判废门槛。"""
import sys,json,hashlib,importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.types import Box,Prediction
from app.inference.backend import PyTorchYOLOBackend
from app.inference.constraints import constrain
from app.inference.rotation_review import verify_rotations
from app.inference.fusion import fuse
from app.measurement.diameter import Measurement
from scripts.evaluate_rotation_v2 import samples
from scripts.verify_tooth_constraints import score
from scripts.verify_tooth_v3 import draw

OUT=ROOT/'runs/tooth_v5'

def main():
    backend=PyTorchYOLOBackend(ROOT/'models/gear_rotation_v2.pt','0')
    def current(im,raw):
        boxes,reliable,d=constrain(im,raw)
        boxes,d=verify_rotations(im,boxes,reliable,d,lambda rot:backend._predict_raw(rot,.25),.4)
        return {'boxes':[b.dict() for b in boxes],'reliable':reliable,'diagnostics':d,
                'state':fuse(Prediction(boxes,reliable=reliable,diagnostics=d),Measurement(status='PASS'))}
    frozen=json.loads((ROOT/'runs/tooth_v3/comparison.json').read_text(encoding='utf8'))
    frozen={(r['mode'],r['id']):r for r in frozen['records']}
    prior=json.loads((ROOT/'runs/tooth_v4/comparison.json').read_text(encoding='utf8'))
    prior_rows={(r['mode'],r['id']):r for r in prior['records']}
    totals={v:{c:Counter() for c in range(4)} for v in ['v4','v5']};states={v:Counter() for v in totals};records=[]
    for mode,uid,im,gt in samples():
        rawrow=frozen[(mode,uid)];assert rawrow['image_sha256']==hashlib.sha256(im.tobytes()).hexdigest()
        row={'mode':mode,'id':uid,'gt':gt,'v4':prior_rows[(mode,uid)]['v4'],'v5':current(im,[Box(**b) for b in rawrow['raw']])}
        positive=any(g['class_id']==1 for g in gt)
        for v in totals:
            for c,s in score(gt,[Box(**b) for b in row[v]['boxes']]).items():totals[v][c].update(s)
            states[v][('positive_' if positive else 'other_')+row[v]['state']]+=1
            states[v]['multi_gear']+=sum(b['class_id']==0 for b in row[v]['boxes'])>1
            states[v]['multi_missing']+=sum(b['class_id']==1 for b in row[v]['boxes'])>1
        records.append(row)
    # 原打光16组保持同一像素/原始模型输出；加入3个本次现场帧以及确定性轻微噪声回放。
    oldspec=importlib.util.spec_from_file_location('prior_constraints',OUT/'constraints_v4.py')
    old=importlib.util.module_from_spec(oldspec);oldspec.loader.exec_module(old)
    live=[];counts={group:{v:Counter() for v in totals} for group in ['previous_light','corner_original','corner_noise']}
    for r in prior['live']:
        origin=read_image(ROOT/'runs/results'/r['source']/'rectified.png')
        im=np.clip(np.rot90(origin,r['rotation']//90).astype(np.float32)*r['gain'],0,255).astype(np.uint8).copy()
        row={'group':'previous_light','id':r['source']+f'_{r["rotation"]}_{r["gain"]}','v4':r['v4'],'v5':current(im,[Box(**b) for b in r['raw']])};live.append(row)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for uid in ['a35f0d5c170942528b021b49f0a804bd','0eb130be50d945ecb47ca49d783e906f','b4367a63ae63411cb5fca5d8dd502a8b']:
        origin=read_image(ROOT/'runs/results'/uid/'rectified.png')
        for n in range(9):
            im=origin if n==0 else np.clip(origin.astype(float)+np.random.default_rng(500+n).normal(0,.5,origin.shape),0,255).astype(np.uint8)
            raw=backend._predict_raw(im,.25);bs,reliable,d=old.constrain(im,raw)
            row={'group':'corner_original' if n==0 else 'corner_noise','id':f'{uid}_{n}',
                'raw':[b.dict() for b in raw],'v4':{'boxes':[b.dict() for b in bs],'reliable':reliable,'diagnostics':d,
                'state':fuse(Prediction(bs,reliable=reliable,diagnostics=d),Measurement(status='PASS'))},'v5':current(im,raw)}
            live.append(row)
            if n==0:
                board=Image.new('RGB',(888,485),'white');ImageDraw.Draw(board).text((6,6),'同一帧：边角修正前（左） / 修正后（右）',font=font,fill='black')
                board.paste(draw(im,bs),(0,40));board.paste(draw(im,[Box(**b) for b in row['v5']['boxes']]),(444,40))
                board.save(OUT/(uid+'_comparison.jpg'),quality=95)
    for row in live:
        for v in totals:
            c=counts[row['group']][v];c[row[v]['state']]+=1
            c['multi_gear']+=sum(b['class_id']==0 for b in row[v]['boxes'])>1
            c['multi_missing']+=sum(b['class_id']==1 for b in row[v]['boxes'])>1
    write_json(OUT/'comparison.json',{'scope':'Reused225validation and16lighttransforms,3cornerliveframes and24noisevariants of same physicalgear;not independent test.',
        'thresholds':{'confidence':.25,'ng':.4,'match_iou':.5},'totals':totals,'states':states,'records':records,'live_counts':counts,'live':live})
    print(json.dumps({'totals':totals,'states':states,'live_counts':counts},ensure_ascii=False))

if __name__=='__main__':main()
