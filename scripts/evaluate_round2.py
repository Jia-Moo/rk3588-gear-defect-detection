"""第二轮完成后固定测试集评估；不根据测试结果挑权重、调门槛或改真值。"""
import sys,json,time,csv,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json
from app.dataset.service import validate_dataset
from scripts.evaluate_collection import iou

BASE=ROOT/'runs/collection_review_20261102_v2'
RUN=BASE/'gear_round2_v3'


def matches(gt,pred):
    candidates=sorted([(iou(g['xyxy'],p['xyxy']),gi,pi) for gi,g in enumerate(gt) for pi,p in enumerate(pred)
        if g['class_id']==p['class_id']],reverse=True)
    gs=set();ps=set();matched=[]
    for overlap,g,p in candidates:
        if overlap>=.5 and g not in gs and p not in ps:gs.add(g);ps.add(p);matched.append((g,p))
    counts={c:Counter() for c in range(4)}
    for g in gt:counts[g['class_id']]['targets']+=1
    for g,p in matched:counts[gt[g]['class_id']]['tp']+=1
    for i,g in enumerate(gt):counts[g['class_id']]['fn']+=i not in gs
    for i,p in enumerate(pred):counts[p['class_id']]['fp']+=i not in ps
    return counts,gs,ps


def main():
    import psutil
    if '--wait' in sys.argv:
        pid=int((BASE/'train_pid.txt').read_text(encoding='utf-8-sig').strip());start=time.monotonic()
        while psutil.pid_exists(pid):
            print('Waiting for training completion',flush=True)
            if time.monotonic()-start>21600:raise TimeoutError('Training did not finish within6h')
            time.sleep(30)
    completed=json.loads((RUN/'gearvision_run.json').read_text(encoding='utf8'))
    assert not completed['interrupted'] and (RUN/'weights/best.pt').is_file()
    data=Path(completed['config']['data']);checked=validate_dataset(data)
    assert checked['counts']=={'train':198,'val':57,'test':57}
    manifest=json.loads((data.parent/'manifest.json').read_text(encoding='utf8'))
    test=sorted([r for r in manifest if r['dataset_split']=='test'],key=lambda r:(r['specimen_id'],r['image_id']))
    truth_hash=hashlib.sha256((data.parent/'manifest.json').read_bytes()).hexdigest()
    old_ids={r['image_id'] for r in json.loads((ROOT/'data/datasets/collection_20261101_v1/manifest.json').read_text(encoding='utf8'))}
    groups=json.loads((BASE/'visual_regions.json').read_text(encoding='utf8'))['groups']
    out=BASE/'independent_test';out.mkdir(exist_ok=False)
    from ultralytics import YOLO
    weights={'old':BASE/'starting_model.pt','new':RUN/'weights/best.pt'}
    models={k:YOLO(str(p)) for k,p in weights.items()};metrics={}
    for name,model in models.items():
        m=model.val(data=str(data),split='test',imgsz=960,batch=8,device='0',workers=0,conf=.001,iou=.7,
            plots=True,project=str(out),name=name+'_metrics',exist_ok=False)
        metrics[name]={'metrics':m.results_dict,'per_class':m.summary(),'weights_sha256':hashlib.sha256(weights[name].read_bytes()).hexdigest()}
    totals={k:defaultdict(lambda:{c:Counter() for c in range(4)}) for k in models};records=[]
    for row in test:
        uid=row['image_id'];path=data.parent/'images/test'/(uid+'.png');image=Image.open(path).convert('RGB');w,h=image.size;gt=[]
        for line in (data.parent/'labels/test'/(uid+'.txt')).read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split());gt.append({'class_id':int(c),'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
        form=groups[row['specimen_id']]['form'] if uid not in old_ids else 'old_regression'
        record={'id':uid,'specimen':row['specimen_id'],'cohort':'old26' if uid in old_ids else 'new31','form':form,'gt':gt,'pred':{}}
        panels=[]
        gt_panel=image.copy();d=ImageDraw.Draw(gt_panel)
        for g in gt:d.rectangle(g['xyxy'],outline='lime',width=2)
        panels.append(gt_panel)
        for name,model in models.items():
            result=model.predict(str(path),imgsz=960,device='0',conf=.25,iou=.7,verbose=False)[0]
            pred=[{'class_id':int(c),'xyxy':list(map(float,b)),'confidence':float(p)} for b,c,p in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist())]
            counts,gs,ps=matches(gt,pred);record['pred'][name]={'boxes':pred,'counts':counts}
            for key in ('all',record['cohort'],form):
                for c,t in counts.items():totals[name][key][c].update(t)
            panel=image.copy();d=ImageDraw.Draw(panel)
            for i,p in enumerate(pred):d.rectangle(p['xyxy'],outline='cyan' if i in ps else 'red',width=2)
            for i,g in enumerate(gt):
                if i not in gs:d.rectangle(g['xyxy'],outline='orange',width=2)
            panels.append(panel)
        records.append(record);canvas=Image.new('RGB',(w*3,h+32),'white');d=ImageDraw.Draw(canvas)
        d.text((5,3),row['specimen_id']+' '+uid[:8]+' | GT / OLD RAW / NEW RAW | orange=miss, red=extra',fill='black')
        for i,panel in enumerate(panels):canvas.paste(panel,(i*w,32))
        canvas.save(out/(uid+'.jpg'),quality=94)
    write_json(out/'metrics.json',{'validation':checked,'AP':metrics,'operating_conf':.25,'match_iou':.5,
        'totals':totals,'records':records,'manifest_sha256':truth_hash,
        'scope':'Raw model outputs only. Old26previouslyobserved regression; new31from4newindependentphysicalspecimens. Test not used to select weights/thresholds. No contour/rotation rescue included.'})
    print('Completed fixed independent test',out,flush=True)


if __name__=='__main__':main()
