"""固定测试集评估；只在首轮训练完成后运行，不据此挑选权重或阈值。"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.common.io import write_json
from app.dataset.service import validate_dataset

def plain(value):
    """Ultralytics 的汇总含 numpy 数值，转为可保存的标准 JSON。"""
    return json.loads(json.dumps(value,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))

def iou(a,b):
    left,top=max(a[0],b[0]),max(a[1],b[1])
    right,bottom=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,right-left)*max(0,bottom-top)
    area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
    return intersection/(area(a)+area(b)-intersection+1e-9)

def evaluate():
    from ultralytics import YOLO
    run=ROOT/'runs/gear_train'
    out=ROOT/'runs/collection_review_20261101/independent_test'
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((run/'gearvision_run.json').read_text(encoding='utf-8'))
    assert not cfg['interrupted']
    data=Path(cfg['config']['data'])
    checked=validate_dataset(data)
    manifest=json.loads((data.parent/'manifest.json').read_text(encoding='utf-8'))
    test=sorted((r for r in manifest if r['dataset_split']=='test'),key=lambda r:(r['specimen_id'],r['image_id']))
    assert len(test)==26 and len({r['specimen_id'] for r in test})==4
    weights=run/'weights/best.pt'
    model=YOLO(str(weights))
    metrics=model.val(data=str(data),split='test',imgsz=960,batch=8,device='0',workers=0,plots=True,
        conf=.001,iou=.7,project=str(out),name='metrics',exist_ok=False)
    write_json(out/'metrics.json',plain({'data_validation':checked,'weights':str(weights),
        'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'split':'test','imgsz':960,'metrics':metrics.results_dict,'per_class':metrics.summary(),
        'note':'AP across confidence thresholds; operating point below uses conf=0.25 and IoU=0.50, fixed before viewing test results.'}))
    counts={c:Counter() for c in range(4)}
    records=[]
    for r in test:
        uid=r['image_id']; image_path=data.parent/'images/test'/f'{uid}.png'
        image=Image.open(image_path).convert('RGB'); w,h=image.size
        gt=[]
        for line in (data.parent/'labels/test'/f'{uid}.txt').read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split())
            gt.append({'class_id':int(c),'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
        pred=model.predict(str(image_path),imgsz=960,device='0',conf=.25,iou=.7,verbose=False)[0]
        boxes=[{'class_id':int(c),'xyxy':list(map(float,b)),'confidence':float(p)} for b,c,p in
            zip(pred.boxes.xyxy.cpu().tolist(),pred.boxes.cls.cpu().tolist(),pred.boxes.conf.cpu().tolist())]
        pairs=sorted([(iou(g['xyxy'],b['xyxy']),gi,bi) for gi,g in enumerate(gt) for bi,b in enumerate(boxes)
            if g['class_id']==b['class_id']],reverse=True)
        matched_g=set();matched_b=set(); matches=[]
        for overlap,gi,bi in pairs:
            if overlap>=.5 and gi not in matched_g and bi not in matched_b:
                matched_g.add(gi);matched_b.add(bi);matches.append({'gt':gi,'pred':bi,'iou':overlap})
        missing=[g for i,g in enumerate(gt) if i not in matched_g]
        extra=[b for i,b in enumerate(boxes) if i not in matched_b]
        for g in gt: counts[g['class_id']]['targets']+=1
        for m in matches: counts[gt[m['gt']]['class_id']]['tp']+=1
        for g in missing: counts[g['class_id']]['fn']+=1
        for b in extra: counts[b['class_id']]['fp']+=1
        rec={'image_id':uid,'specimen_id':r['specimen_id'],'gt':gt,'pred':boxes,'matches':matches,'missed':missing,'false_positives':extra}
        records.append(rec)
        # 左侧真值绿框，右侧预测青框/误检红框；漏检真值用橙色。
        panels=[]
        for side in ('ground_truth','prediction'):
            panel=image.copy();draw=ImageDraw.Draw(panel)
            for j,b in enumerate(gt if side=='ground_truth' else boxes):
                good=j in (matched_g if side=='ground_truth' else matched_b)
                color=('lime' if good else 'orange') if side=='ground_truth' else ('cyan' if good else 'red')
                draw.rectangle(b['xyxy'],outline=color,width=3)
                label=f"{b['class_id']}"+(f" {b['confidence']:.2f}" if 'confidence' in b else '')
                draw.text((b['xyxy'][0],max(0,b['xyxy'][1]-12)),label,fill=color,stroke_width=1)
            panel.thumbnail((480,480));panels.append(panel)
        sheet=Image.new('RGB',(960,510),'white');draw=ImageDraw.Draw(sheet)
        draw.text((5,3),f"{r['specimen_id']} {uid[:8]} | GT left / prediction right | missed {len(missing)} FP {len(extra)}",fill='black')
        for j,panel in enumerate(panels):sheet.paste(panel,(j*480,30))
        sheet.save(out/(uid+'.jpg'),quality=94)
    summary={}
    names=['gear','missing_tooth','surface_pit','contamination']
    for c,t in counts.items():
        summary[names[c]]={**dict(t),'precision':t['tp']/(t['tp']+t['fp']) if t['tp']+t['fp'] else 0,
            'recall':t['tp']/(t['tp']+t['fn']) if t['tp']+t['fn'] else 0}
    write_json(out/'operating_point.json',{'conf':.25,'match_iou':.5,'summary':summary,'images':records})
    # 逐组预测/真值审图板，全部测试照片均可复核。
    for specimen in sorted({r['specimen_id'] for r in records}):
        group=[r for r in records if r['specimen_id']==specimen]
        contact=Image.new('RGB',(960,255*((len(group)+1)//2)),'white')
        for i,r in enumerate(group):
            thumb=Image.open(out/(r['image_id']+'.jpg')).resize((480,255))
            contact.paste(thumb,((i%2)*480,(i//2)*255))
        contact.save(out/(specimen+'_review.jpg'),quality=95)
    print(json.dumps(plain({'per_class':metrics.summary(),'operating_point':summary,'output':str(out)}),ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    if args.wait:
        import psutil
        started=time.monotonic()
        training_pid=int((ROOT/'runs/collection_review_20261101/train_pid.txt').read_text(encoding='utf-8-sig').strip())
        while psutil.pid_exists(training_pid):
            path=ROOT/'runs/gear_train/results.csv'
            rows=list(csv.DictReader(path.open())) if path.exists() else []
            print(json.dumps({'completed_epochs':rows[-1]['epoch'] if rows else 0,'latest':rows[-1] if rows else None}),flush=True)
            if time.monotonic()-started>14400:raise TimeoutError('Training completion not observed within 4h')
            time.sleep(45)
        completed=list(csv.DictReader((ROOT/'runs/gear_train/results.csv').open()))
        assert int(completed[-1]['epoch'])==100, '训练未完成 100 轮，须检查日志后再运行独立测试'
    evaluate()
