"""完整重训后固定验证/测试与原场景回放；不根据测试结果选择权重或阈值。"""
import sys,json,time,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from dataclasses import asdict
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_image_new,write_json
from app.common.runtime import configure_runtime
from app.inference.backend import PyTorchYOLOBackend
from scripts.evaluate_round2 import matches
from scripts.diagnose_round2_regression import panel

BASE=ROOT/'runs/annotation_reaudit_20261102_v3'
RUN=BASE/'gear_full_retrain_v3'
DATA=ROOT/'data/datasets/collection_20261102_v3_reviewed'

def as_boxes(boxes):
    return [{'class_id':b.class_id,'xyxy':[b.x1,b.y1,b.x2,b.y2],'confidence':b.confidence,'source':b.source} for b in boxes]

def load_truth(uid,split):
    im=read_image(DATA/'images'/split/(uid+'.png'));h,w=im.shape[:2];gt=[]
    for line in (DATA/'labels'/split/(uid+'.txt')).read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split());gt.append({'class_id':int(c),'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
    return im,gt

def capture_current(models,out):
    from app.camera.devices import dshow_devices
    from app.camera.sources import OpenCVCameraSource
    from app.calibration.service import Calibration
    from app.calibration.plane import PlaneEstimator,PlaneOptions
    folder=out/'current_live';folder.mkdir();records=[];meta={'settings_changed':False,'records':records}
    cams=[d for d in dshow_devices() if d['name']=='DCXIN Camera']
    if len(cams)!=1:meta['error']='DCXIN identity not unique';return meta
    s=json.loads((ROOT/'data/calibration/last_session.json').read_text(encoding='utf8'));f=s['fiducial'];cal=Calibration.from_dict(s['calibration'])
    options=PlaneOptions(paper=f['paper'],scale_xy=(f['measured_x']/100,f['measured_y']/100),print_confirmed=f['print_confirmed'],
        plane_mode=f['plane_mode'],height_mm=f['height_mm'],diameter_mode=f['diameter_mode'])
    source=OpenCVCameraSource(cams[0]['index'],1920,1080,30);frames=[]
    try:
        if cal.camera_device_id!=cams[0]['device_id']:raise ValueError('Camera/calibration device mismatch')
        source.open();meta['settings']=source.settings()
        if meta['settings']['focus']!=(cal.lens_settings or {}).get('focus'):raise ValueError('Focus changed from calibration')
        for i in range(95):
            ok,image=source.read()
            if ok and i>=20 and i%5==0:frames.append(image.copy())
    except Exception as e:meta['error']=str(e)
    finally:source.close()
    estimator=PlaneEstimator()
    for i,image in enumerate(frames):
        write_image_new(folder/f'{i:02}_raw.png',image);plane=estimator.process(image,cal,options)
        rec={'i':i,'valid':plane.valid,'reason':plane.reason,'details':plane.details,'models':{}};records.append(rec)
        if not plane.valid:continue
        write_image_new(folder/f'{i:02}_roi.png',plane.rectified);panels=[]
        for name,model in models.items():
            pred=model.predict(plane.rectified,.25,.4);bb=as_boxes(pred.boxes)
            rec['models'][name]={'boxes':bb,'reliable':pred.reliable,'diagnostics':pred.diagnostics};panels.append(panel(plane.rectified,bb,name.upper()+' CURRENT FINAL'))
        write_image_new(folder/f'{i:02}_comparison.jpg',np.concatenate(panels,1))
    write_json(folder/'evidence.json',meta)
    return meta

def main():
    import psutil
    sys.stdout.reconfigure(encoding='utf-8')
    if '--wait' in sys.argv:
        pid=int((BASE/'train_pid.txt').read_text(encoding='utf-8-sig').strip());start=time.monotonic()
        while psutil.pid_exists(pid):
            if time.monotonic()-start>21600:raise TimeoutError('Training exceeded6h')
            time.sleep(10)
    run=json.loads((RUN/'gearvision_run.json').read_text(encoding='utf8'));assert run['interrupted'] is False
    out=BASE/'evaluation';out.mkdir(exist_ok=False);configure_runtime()
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    # 以冻结的上轮导出检查全部验证/测试图片与标签，禁止评估时悄悄换真值。
    previous=ROOT/'data/datasets/collection_20261102_v2'
    for r in manifest:
        if r['dataset_split'] in ('val','test'):
            for part,ext in [('images','.png'),('labels','.txt')]:
                p=Path(part)/r['dataset_split']/(r['image_id']+ext)
                assert (DATA/p).read_bytes()==(previous/p).read_bytes()
    paths={'deployed':ROOT/'models/gear_rotation_v2.pt','round2':ROOT/'runs/collection_review_20261102_v2/gear_round2_v3/weights/best.pt','retrained':RUN/'weights/best.pt'}
    models={n:PyTorchYOLOBackend(p,'0') for n,p in paths.items()};AP={}
    for name,model in models.items():
        AP[name]={}
        for split in ('val','test'):
            metrics=model.model.val(data=str(DATA/'data.yaml'),split=split,imgsz=960,batch=8,device='0',workers=0,
                conf=.001,iou=.7,plots=True,project=str(out),name=name+'_'+split,exist_ok=False)
            AP[name][split]={'metrics':metrics.results_dict,'per_class':metrics.summary()}
    totals=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:{c:Counter() for c in range(4)})))
    records=[];sheets=defaultdict(list);failure_ids=[]
    for row in sorted(manifest,key=lambda r:(r['dataset_split'],r['specimen_id'],r['image_id'])):
        split=row['dataset_split']
        if split not in ('val','test'):continue
        uid=row['image_id'];im,gt=load_truth(uid,split);rec={'id':uid,'specimen':row['specimen_id'],'split':split,'gt':gt,'models':{}}
        panels=[panel(im,gt,'GT '+row['specimen_id'])]
        for name,model in models.items():
            raw=as_boxes(model._predict_raw(im,.25));prediction=model.predict(im,.25,.4)
            final=as_boxes([b for b in prediction.boxes if b.confidence is not None]);review=as_boxes([b for b in prediction.boxes if b.confidence is None])
            counts={}
            for stage,boxes in [('raw',raw),('runtime_model_backed',final),('all_display',final+review)]:
                result,*_=matches(gt,boxes);counts[stage]=result
                for c,t in result.items():totals[split][name][stage][c].update(t)
            rec['models'][name]={'raw':raw,'final':final,'review':review,'reliable':prediction.reliable,'diagnostics':prediction.diagnostics,'counts':counts}
            panels.append(panel(im,raw,name.upper()+' RAW'))
        records.append(rec)
        write_image_new(out/f'{split}_{uid}.jpg',np.concatenate(panels,1))
        final=rec['models']['retrained']['final'];cv=panel(im,final+rec['models']['retrained']['review'],row['specimen_id']+' '+uid[:8]+' NEW FINAL')
        # 绿色细框是固定真值，彩色框是新模型最终显示（含明确的待复核候选）。
        for g in gt:
            x1,y1,x2,y2=map(round,g['xyxy']);cv2.rectangle(cv,(x1,y1+30),(x2,y2+30),(0,255,0),1)
        sheets[(split,row['specimen_id'])].append(cv)
        new=rec['models']['retrained'];bad=not new['reliable'] or any(t.get('fn',0) or t.get('fp',0) for c,t in new['counts']['runtime_model_backed'].items() if c>0)
        if bad:failure_ids.append({'split':split,'id':uid})
    for (split,specimen),ims in sheets.items():
        rows=[]
        for i in range(0,len(ims),2):rows.append(np.concatenate(ims[i:i+2]+([np.full_like(ims[0],255)] if len(ims[i:i+2])==1 else []),1))
        write_image_new(out/(split+'_'+specimen+'_final_review.jpg'),np.concatenate(rows,0))
    # 用之前不移动实物采集的两个场景回放，保证同帧比较；另外可随后单独采当前相机。
    live_replay=[];diag=ROOT/'runs/collection_review_20261102_v2/regression_diagnosis'
    for kind,folder in [('stain',diag),('pit',diag/'pit_live')]:
        for path in sorted(folder.glob('live_*_roi.png')):
            im=read_image(path);rec={'kind':kind,'path':str(path),'models':{}};panels=[]
            for name,model in models.items():
                p=model.predict(im,.25,.4);bb=as_boxes(p.boxes);rec['models'][name]={'boxes':bb,'reliable':p.reliable,'diagnostics':p.diagnostics};panels.append(panel(im,bb,name.upper()+' FINAL'))
            live_replay.append(rec)
            if path.name=='live_00_roi.png':write_image_new(out/(kind+'_same_frame_final.jpg'),np.concatenate(panels,1))
    current=capture_current(models,out)
    write_json(out/'metrics.json',{'AP':AP,'totals':totals,'records':records,'failures_to_review':failure_ids,'same_frame_live_replay':live_replay,'current_live':current,
        'weights':{n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in paths.items()},
        'operating_conf':.25,'nms_iou':.7,'match_iou':.5,'defect_ng_threshold':.4,'heldout_unchanged':114,
        'selection':'Standard best validation checkpoint fixed before test. No thresholds/truth/model weights chosen from test results.',
        'scope':'RawAPisneuralonly;runtime_model_backedcounts excludes confidence-null contour_review; all_displaycounts includes REVIEWcandidates and is not raw model accuracy. Test57photos8entities previously observed fixed regression, not new blind test. Live replays are15frames each of2static specimens, not30newindependent specimens.'})
    print('Completed validation/test/live replay',len(records),flush=True)

if __name__=='__main__':main()
