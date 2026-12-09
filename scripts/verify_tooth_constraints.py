"""保持模型、置信度及IoU标准不变，比较原始预测、去重和轮廓约束。"""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.types import Box
from app.inference.constraints import constrain,deduplicate
from scripts.evaluate_collection import iou

OUT=ROOT/'runs/missing_tooth_improvement_20261101'
OUT.mkdir(exist_ok=True)

def score(gt,boxes):
    pairs=sorted([(iou(g['xyxy'],[b.x1,b.y1,b.x2,b.y2]),gi,bi) for gi,g in enumerate(gt) for bi,b in enumerate(boxes) if g['class_id']==b.class_id],reverse=True)
    mg=set();mb=set();counts={c:Counter() for c in range(4)}
    for v,gi,bi in pairs:
        if v>=.5 and gi not in mg and bi not in mb:mg.add(gi);mb.add(bi)
    for i,g in enumerate(gt):counts[g['class_id']]['tp' if i in mg else 'fn']+=1
    for i,b in enumerate(boxes):
        if i not in mb:counts[b.class_id]['fp']+=1
    return counts

def draw(im,bs):
    im=Image.fromarray(im[:,:,::-1]);d=ImageDraw.Draw(im)
    for b in bs:
        color='lime' if b.class_id==0 else 'red'
        d.rectangle((b.x1,b.y1,b.x2,b.y2),outline=color,width=2)
        label=f'{b.class_id} {b.confidence:.2f}' if b.confidence is not None else f'{b.class_id} REVIEW'
        d.text((b.x1,max(0,b.y1-12)),label,fill=color)
    im.thumbnail((444,444));return im

def main():
    from ultralytics import YOLO
    split=sys.argv[1] if len(sys.argv)>1 else 'val'
    live=split.startswith('live')
    data=ROOT/'data/datasets/collection_20261101_v1'
    files=sorted((OUT/split).glob('[0-9][0-9][0-9].png')) if live else sorted((data/f'images/{split}').glob('*.png'))
    model=YOLO(str(ROOT/'runs/gear_train/weights/best.pt'))
    totals={s:{c:Counter() for c in range(4)} for s in ('original','dedup','constrained')}
    records=[]
    for index,path in enumerate(files):
        im=read_image(path);h,w=im.shape[:2]
        result=model.predict(im,device='0',imgsz=960,conf=.25,iou=.7,verbose=False)[0]
        raw=[Box(int(c),*b,float(p),'yolo') for b,c,p in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist())]
        final,reliable,details=constrain(im,raw)
        stages={'original':raw,'dedup':deduplicate(raw),'constrained':final}
        gt=[]
        if not live:
            for line in (data/f'labels/{split}'/(path.stem+'.txt')).read_text().splitlines():
                c,x,y,bw,bh=map(float,line.split());gt.append({'class_id':int(c),'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
            for stage,boxes in stages.items():
                for c,counts in score(gt,boxes).items():totals[stage][c].update(counts)
        records.append({'file':str(path),'reliable':reliable,'details':details,'boxes':{s:[asdict(b) for b in bs] for s,bs in stages.items()},'gt':gt})
        sheet=Image.new('RGB',(888,470),'white');d=ImageDraw.Draw(sheet)
        d.text((2,2),f'{path.stem[:12]} ORIGINAL | CONSTRAINED reliable={reliable}',fill='black')
        sheet.paste(draw(im,raw),(0,26));sheet.paste(draw(im,final),(444,26))
        folder=OUT/(split+'_compare');folder.mkdir(exist_ok=True)
        sheet.save(folder/(path.stem+'.jpg'),quality=94)
    write_json(OUT/(split+'_comparison.json'),{'conf':.25,'match_iou':.5,'totals':totals,'records':records,'algorithm_sha256':hashlib.sha256((ROOT/'app/inference/constraints.py').read_bytes()).hexdigest()})
    print(json.dumps({'split':split,'images':len(records),'totals':totals,'reliable':sum(r['reliable'] for r in records),'counts':Counter(len([b for b in r['boxes']['constrained'] if b['class_id']==1]) for r in records)},ensure_ascii=False))

if __name__=='__main__':main()
