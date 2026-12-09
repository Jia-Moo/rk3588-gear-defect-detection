"""训练完成后比较旧/新模型原始输出，轮廓复核结果单列，不混入模型精度。"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.types import Box
from app.training.whole_gear import WholeGearAugment
from app.inference.constraints import constrain
from scripts.verify_tooth_constraints import score

BASE=ROOT/(sys.argv[sys.argv.index('--base')+1] if '--base' in sys.argv else 'runs/rotation_v2')
RUN=BASE/'gear_whole_rotation_v2'

def plain(x):
    return json.loads(json.dumps(x,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()))

def samples():
    from ultralytics.utils.instance import Instances
    data=ROOT/'data/datasets/collection_20261101_v1'
    for path in sorted((data/'images/val').glob('*.png')):
        image=read_image(path);h,w=image.shape[:2];cls=[];boxes=[]
        for line in (data/'labels/val'/(path.stem+'.txt')).read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split());cls.append([c]);boxes.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        yield 'original',path.stem,image,[{'class_id':int(c[0]),'xyxy':b} for c,b in zip(cls,boxes)]
        for angle in (33,90,179,277):
            for gain in (.85,1.10):
                labels={'img':image.copy(),'cls':np.asarray(cls,np.float32),
                    'instances':Instances(np.asarray(boxes,np.float32),bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
                transformed=WholeGearAugment(angle,False)(labels)
                changed=np.clip(transformed['img'].astype(np.float32)*gain,0,255).astype(np.uint8)
                gt=[{'class_id':int(c[0]),'xyxy':b.tolist()} for c,b in zip(cls,transformed['instances'].bboxes)]
                yield 'rotation_light',f'{path.stem}_{angle}_{gain}',changed,gt

def main():
    if '--wait' in sys.argv:
        import psutil
        pid=int((BASE/'train_pid.txt').read_text(encoding='utf-8-sig').strip())
        while psutil.pid_exists(pid):
            path=RUN/'results.csv'
            rows=list(csv.DictReader(path.open())) if path.exists() else []
            print('Waiting for training; epoch',rows[-1]['epoch'] if rows else 0,flush=True)
            time.sleep(45)
    run=json.loads((RUN/'gearvision_run.json').read_text(encoding='utf8'))
    assert not run['interrupted'] and (RUN/'weights/best.pt').is_file()
    assert (RUN/'best_validation_metrics.json').is_file()
    from ultralytics import YOLO
    out=BASE/'comparison';out.mkdir(exist_ok=False)
    paths={'old':ROOT/'runs/gear_train/weights/best.pt','new':RUN/'weights/best.pt'}
    models={k:YOLO(str(p)) for k,p in paths.items()}
    totals={k:{mode:{c:Counter() for c in range(4)} for mode in ('original','rotation_light')} for k in models}
    reviews={k:Counter() for k in models};records=[]
    for index,(mode,uid,image,gt) in enumerate(samples()):
        rec={'mode':mode,'id':uid,'gt':gt,'predictions':{}}
        panels=[]
        for name,model in models.items():
            result=model.predict(image,imgsz=960,conf=.25,iou=.7,device='0',verbose=False)[0]
            boxes=[Box(int(c),*b,float(p),'yolo') for b,c,p in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist())]
            for c,counts in score(gt,boxes).items():totals[name][mode][c].update(counts)
            checked,reliable,diagnostics=constrain(image,boxes)
            rec['predictions'][name]={'raw':[b.dict() for b in boxes],'reliable':reliable,'contour':diagnostics}
            if mode=='original':
                reviews[name]['independent_candidates']+=diagnostics.get('independent_review',0)
                reviews[name]['unknown_images']+=not reliable
            panel=Image.fromarray(image[:,:,::-1]);d=ImageDraw.Draw(panel)
            for b in boxes:
                color='lime' if b.class_id==0 else 'red'
                d.rectangle((b.x1,b.y1,b.x2,b.y2),outline=color,width=2)
                d.text((b.x1,max(0,b.y1-12)),f'{b.class_id} {b.confidence:.2f}',fill=color)
            panel.thumbnail((444,444));panels.append(panel)
        records.append(rec)
        if mode=='original' or any(g['class_id']==1 for g in gt):
            board=Image.new('RGB',(888,470),'white');d=ImageDraw.Draw(board)
            d.text((2,2),f'{uid[:48]} RAW OLD / RAW NEW (no contour correction)',fill='black')
            for i,panel in enumerate(panels):board.paste(panel,(i*444,26))
            board.save(out/(uid+'.jpg'),quality=92)
        if index%25==0:print('Evaluated',index+1,'validation views',flush=True)
    write_json(out/'comparison.json',plain({'policy':'Validation and deterministic validation transformations only; raw neural scores exclude contour review candidates.',
        'conf':.25,'match_iou':.5,'weights':{k:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in paths.items()},
        'totals':totals,'contour_review':reviews,'records':records}))
    print(json.dumps(plain({'totals':totals,'contour_review':reviews}),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
