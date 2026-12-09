"""只读回退诊断：同帧新旧模型、训练样本分布与旋转框几何；不训练或改标注。"""
import sys, json, hashlib, time
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import asdict
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, read_image, write_image_new, write_json
from app.common.runtime import configure_runtime
from app.calibration.service import Calibration
from app.calibration.plane import PlaneEstimator, PlaneOptions
from app.camera.devices import dshow_devices
from app.camera.sources import OpenCVCameraSource
from app.inference.backend import PyTorchYOLOBackend
from scripts.evaluate_collection import iou
from scripts.evaluate_round2 import matches

BASE=ROOT/'runs/collection_review_20261102_v2'
OUT=BASE/'regression_diagnosis'
DATA=ROOT/'data/datasets/collection_20261102_v2'

def truth(uid, split):
    im=read_image(DATA/'images'/split/(uid+'.png')); h,w=im.shape[:2]; boxes=[]
    for line in (DATA/'labels'/split/(uid+'.txt')).read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split())
        boxes.append({'class_id':int(c),'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
    return im,boxes

def panel(im,boxes,label):
    canvas=np.pad(im,((30,0),(0,0),(0,0)),constant_values=245)
    cv2.putText(canvas,label,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA)
    for b in boxes:
        x1,y1,x2,y2=map(round,b['xyxy']); c=b['class_id']
        color=[(0,220,0),(0,0,255),(255,170,0),(220,0,220)][c]
        cv2.rectangle(canvas,(x1,y1+30),(x2,y2+30),color,1)
        cv2.putText(canvas,str(c),(x1,y1+29),0,.35,color,1)
    return canvas

def main():
    import argparse
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--live-only',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.out: OUT=args.out.resolve()
    sys.stdout.reconfigure(encoding='utf-8'); configure_runtime(); OUT.mkdir(exist_ok=False)
    models={k:PyTorchYOLOBackend(p,'0') for k,p in {'old':BASE/'starting_model.pt','new':BASE/'gear_round2_v3/weights/best.pt'}.items()}
    # 明确只打开唯一的外接 DCXIN，不改变镜头或曝光等控制。
    ds=dshow_devices(); cams=[d for d in ds if d['name']=='DCXIN Camera']
    live={'devices':ds,'frames':[],'settings_changed':False}
    if len(cams)!=1: live['error']='DCXIN identity not unique'
    else:
        s=json.loads((ROOT/'data/calibration/last_session.json').read_text(encoding='utf8'))
        cal=Calibration.from_dict(s['calibration']); f=s['fiducial']
        opts=PlaneOptions(paper=f['paper'],scale_xy=(f['measured_x']/100,f['measured_y']/100),print_confirmed=f['print_confirmed'],plane_mode=f['plane_mode'],height_mm=f['height_mm'],diameter_mode=f['diameter_mode'])
        cam=OpenCVCameraSource(cams[0]['index'],1920,1080,30); frames=[]
        try:
            if cal.camera_device_id!=cams[0]['device_id']: raise ValueError('Camera/calibration device mismatch')
            cam.open(); live['settings']=cam.settings(); start=time.perf_counter()
            for n in range(95):
                ok,im=cam.read()
                if not ok: continue
                if n>=20 and n%5==0:frames.append(im.copy())
            live['capture_seconds']=time.perf_counter()-start
        except Exception as e: live['error']=str(e)
        finally: cam.close()
        estimator=PlaneEstimator()
        for n,im in enumerate(frames):
            write_image_new(OUT/f'live_{n:02}_raw.png',im)
            pr=estimator.process(im,cal,opts); rec={'n':n,'valid':pr.valid,'reason':pr.reason,'details':pr.details}
            if pr.valid:
                roi=pr.rectified;write_image_new(OUT/f'live_{n:02}_roi.png',roi)
                rec['pred']={}; panels=[]
                for name,model in models.items():
                    raw=[b.dict() for b in model._predict_raw(roi,.25)]
                    pred=model.predict(roi,.25,.4)
                    rec['pred'][name]={'raw':raw,'final':asdict(pred)}
                    boxes=[{'class_id':b['class_id'],'xyxy':[b[k] for k in ('x1','y1','x2','y2')]} for b in raw]
                    panels.append(panel(roi,boxes,name.upper()+' RAW SAME FRAME'))
                write_image_new(OUT/f'live_{n:02}_comparison.jpg',np.concatenate(panels,1))
            live['frames'].append(rec)
        if frames:write_image_new(OUT/'live_scene.jpg',cv2.resize(frames[-1],(1280,720)))
    write_json(OUT/'live.json',live); print('LIVE COMPLETE',len(live['frames']),live.get('error'),flush=True)
    if args.live_only:return
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    old_ids={r['image_id'] for r in json.loads((ROOT/'data/datasets/collection_20261101_v1/manifest.json').read_text(encoding='utf8'))}
    distribution=defaultdict(lambda:{'images':0,'boxes':Counter(),'entities':defaultdict(set),'aspects':defaultdict(list),'sizes':defaultdict(list)})
    totals=defaultdict(lambda:defaultdict(Counter)); records=[]
    for row in manifest:
        uid=row['image_id']; split=row['dataset_split']; cohort='old' if uid in old_ids else 'new';key=split+'_'+cohort
        im,gt=truth(uid,split);d=distribution[key];d['images']+=1
        for g in gt:
            c=g['class_id'];x1,y1,x2,y2=g['xyxy'];w=x2-x1;h=y2-y1
            d['boxes'][c]+=1;d['entities'][c].add(row['specimen_id']);d['aspects'][c].append(max(w/h,h/w));d['sizes'][c].append([w,h])
        if split=='test':continue  # 不再次以测试集选权重或调参。
        rec={'id':uid,'split':split,'cohort':cohort,'specimen':row['specimen_id'],'gt':gt,'pred':{}}
        panels=[panel(im,gt,'GT '+row['specimen_id'])]
        for name,model in models.items():
            raw=model._predict_raw(im,.25);pred=[{'class_id':b.class_id,'xyxy':[b.x1,b.y1,b.x2,b.y2],'confidence':b.confidence} for b in raw]
            counts,_,_=matches(gt,pred);ious=[]
            for g in gt:
                candidates=[p for p in pred if p['class_id']==g['class_id']]
                best=max(candidates,key=lambda p:iou(g['xyxy'],p['xyxy']),default=None)
                ious.append({'class_id':g['class_id'],'best_iou':iou(g['xyxy'],best['xyxy']) if best else 0,'area_ratio':((best['xyxy'][2]-best['xyxy'][0])*(best['xyxy'][3]-best['xyxy'][1])/((g['xyxy'][2]-g['xyxy'][0])*(g['xyxy'][3]-g['xyxy'][1]))) if best else None})
            rec['pred'][name]={'boxes':pred,'counts':counts,'localization':ious}
            for c,t in counts.items():totals[name][key+'_'+str(c)].update(t)
            panels.append(panel(im,pred,name.upper()))
        if split=='val' and any(g['class_id'] in (2,3) for g in gt):write_image_new(OUT/f'val_{uid}.jpg',np.concatenate(panels,1))
        records.append(rec)
    for d in distribution.values():d['entities']={k:sorted(v) for k,v in d['entities'].items()}
    write_json(OUT/'offline.json',{'distribution':distribution,'totals':totals,'records':records,'scope':'Train/validation descriptive diagnostics; fixed weights, no threshold or truth changes.'})
    print('OFFLINE COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
