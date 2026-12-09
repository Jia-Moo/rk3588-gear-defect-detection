"""先验证集冻结配置，再固定测试；原始模型、旧几何、新几何分别记账。"""
import sys,json,time,hashlib,shutil
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json,write_image_new
from app.common.runtime import configure_runtime
from app.common.types import Box,Prediction
from app.measurement.diameter import ForegroundFrame,Measurement
from app.inference.backend import PyTorchYOLOBackend
from app.inference.constraints import constrain
from app.inference.rotation_review import verify_rotations
from app.inference.fusion import fuse
from scripts.evaluate_round2 import matches
from scripts.diagnose_round2_regression import panel

BASE=ROOT/'runs/defect_plan_20261102_v4';DATA=ROOT/'data/datasets/collection_20261102_v4_shapes'

def boxes_dict(boxes):
    return [{'class_id':b.class_id,'xyxy':[b.x1,b.y1,b.x2,b.y2],'confidence':b.confidence,'source':b.source} for b in boxes]

def truth(uid,split):
    image=read_image(DATA/'images'/split/(uid+'.png'));gt=[];h,w=image.shape[:2]
    for line in (DATA/'labels'/split/(uid+'.txt')).read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split());gt.append({'class_id':int(c),'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]})
    return image,gt

def main():
    sys.stdout.reconfigure(encoding='utf8')
    if '--wait' in sys.argv:
        start=time.monotonic()
        while True:
            state=json.loads((BASE/'training_state.json').read_text(encoding='utf8'))
            if state['phase']=='failed':raise RuntimeError('Training failed '+str(state))
            if state['phase']=='completed':break
            if time.monotonic()-start>21600:raise TimeoutError('Training wait exceeded6h')
            time.sleep(10)
    out=BASE/'evaluation';out.mkdir(exist_ok=False);configure_runtime()
    snapshots=out/'frozen_code';snapshots.mkdir()
    for name in ['tooth_profile','tooth_evidence','constraints','rotation_review','backend']:
        shutil.copy2(ROOT/f'app/inference/{name}.py',snapshots/(name+'.py'))
    cached=json.loads((ROOT/'runs/annotation_reaudit_20261102_v3/evaluation/metrics.json').read_text(encoding='utf8'))
    cached_rows={(r['split'],r['id']):r for r in cached['records']}
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    old=ROOT/'data/datasets/collection_20261102_v3_reviewed'
    for r in manifest:
        if r['dataset_split'] in ('val','test'):
            for part,ext in [('images','.png'),('labels','.txt')]:
                p=Path(part)/r['dataset_split']/(r['image_id']+ext);assert (DATA/p).read_bytes()==(old/p).read_bytes()
    paths={k:Path(v['path']) for k,v in cached['weights'].items()}
    paths.update({a:BASE/('train_'+a)/'weights/best.pt' for a in ('quarter','polygon')})
    models={k:PyTorchYOLOBackend(p,'0') for k,p in paths.items()};AP=dict(cached['AP'])
    totals=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:{str(c):Counter() for c in range(4)})))
    states=defaultdict(lambda:defaultdict(Counter));records=[]
    def ap_eval(name,split):
        m=models[name].model.val(data=str(DATA/'data.yaml'),split=split,imgsz=960,batch=8,device='0',workers=0,conf=.001,iou=.7,
            plots=True,project=str(out),name=name+'_'+split,exist_ok=False)
        AP.setdefault(name,{})[split]={'metrics':m.results_dict,'per_class':m.summary()}
    def evaluate(split):
        for row in sorted((r for r in manifest if r['dataset_split']==split),key=lambda r:(r['specimen_id'],r['image_id'])):
            uid=row['image_id'];image,gt=truth(uid,split);foreground=ForegroundFrame.build(image)
            record={'id':uid,'split':split,'specimen':row['specimen_id'],'gt':gt,'models':{}}
            for name,model in models.items():
                if name in cached['weights']:
                    raw=[Box(p['class_id'],*p['xyxy'],confidence=p['confidence']) for p in cached_rows[(split,uid)]['models'][name]['raw']]
                else:raw=model._predict_raw(image,.25)
                rr={'raw':boxes_dict(raw),'profiles':{}}
                score,*_=matches(gt,rr['raw'])
                for c,t in score.items():totals[split][name]['raw'][str(c)].update(t)
                for profile,enabled in [('legacy',False),('flank_v6',True)]:
                    fn=lambda im,bs:constrain(im,bs,enhanced=enabled)
                    bs,reliable,d=constrain(image,raw,foreground,enhanced=enabled)
                    bs,d=verify_rotations(image,bs,reliable,d,lambda im:model._predict_raw(im,.25),.4,constrain_fn=fn)
                    model_boxes=boxes_dict([b for b in bs if b.confidence is not None]);review=boxes_dict([b for b in bs if b.confidence is None])
                    score,*_=matches(gt,model_boxes);state=fuse(Prediction(bs,reliable=reliable,diagnostics=d),Measurement(status='PASS'))
                    category='defective' if any(g['class_id']>0 for g in gt) else 'normal'
                    states[split][name+'_'+profile][category+'_'+state]+=1
                    states[split][name+'_'+profile]['multi_missing_frames']+=sum(b.class_id==1 for b in bs)>sum(g['class_id']==1 for g in gt)
                    for c,t in score.items():totals[split][name][profile][str(c)].update(t)
                    rr['profiles'][profile]={'boxes':model_boxes,'review':review,'reliable':reliable,'diagnostics':d,'state':state,'counts':score}
                record['models'][name]=rr
            records.append(record)
        print('evaluated fixed',split,flush=True)
    for a in ('quarter','polygon'):ap_eval(a,'val')
    evaluate('val')
    # 验证保护：原始框和最终框逐类不增加FN/FP；凹坑AP不低于当前部署；自动判定不得偷删UNKNOWN。
    gates={};passing=[];classes=['gear','missing_tooth','surface_pit','contamination']
    pit_baseline=next(p['mAP50-95'] for p in AP['deployed']['val']['per_class'] if p['Class']=='surface_pit')
    for name in models:
        for profile in ('legacy','flank_v6'):
            if name=='deployed' and profile=='legacy':continue
            errors=[]
            for stage,base_stage in [('raw','raw'),(profile,'legacy')]:
                for c in ('1','2','3'):
                    for field in ('fn','fp'):
                        if totals['val'][name][stage][c].get(field,0)>totals['val']['deployed'][base_stage][c].get(field,0):errors.append(stage+'_'+classes[int(c)]+'_'+field)
            pit=next(p['mAP50-95'] for p in AP[name]['val']['per_class'] if p['Class']=='surface_pit')
            if pit+1e-9<pit_baseline:errors.append('pit_AP_regression')
            s=states['val'][name+'_'+profile];baseline=states['val']['deployed_legacy']
            if s['normal_NG']>baseline['normal_NG']:errors.append('false_NG')
            if s['defective_PASS']>baseline['defective_PASS']:errors.append('false_PASS')
            unresolved=lambda z:sum(v for k,v in z.items() if k in ('defective_UNKNOWN','defective_REVIEW'))
            if unresolved(s)>unresolved(baseline):errors.append('more_unresolved_defects')
            key=name+'_'+profile;gates[key]=errors
            quality=float(np.mean([p['mAP50-95'] for p in AP[name]['val']['per_class'] if p['Class']!='gear']))
            if not errors:passing.append((quality,name,profile))
    winner=max(passing,default=(0,'deployed','legacy'))
    selection={'name':winner[1],'profile':winner[2],'validation_defect_AP':winner[0],'validation_gates':gates,
        'selection_frozen_before_test':True,'test_not_used_to_select':True,'speed_and_test_acceptance_still_required':True}
    write_json(out/'selection_before_test.json',selection)
    for a in ('quarter','polygon'):ap_eval(a,'test')
    evaluate('test')
    # 完整测试审图板：选定配置的最终框与固定真值叠加；每个实体独立成图。
    grouped=defaultdict(list)
    for r in records:
        if r['split']!='test':continue
        image,_=truth(r['id'],'test');panels=[panel(image,r['gt'],'GT')]
        for name,profile in [('deployed','legacy'),('quarter','flank_v6'),('polygon','flank_v6')]:
            p=r['models'][name]['profiles'][profile];panels.append(panel(image,p['boxes']+p['review'],name+' '+p['state']))
        write_image_new(out/('test_'+r['id']+'.jpg'),np.concatenate(panels,1))
        selected=r['models'][selection['name']]['profiles'][selection['profile']]
        im=panel(image,selected['boxes']+selected['review'],r['specimen']+' '+r['id'][:8]+' '+selected['state'])
        for g in r['gt']:
            a,b,c,d=map(round,g['xyxy']);cv2.rectangle(im,(a,b+30),(c,d+30),(0,255,0),1)
        grouped[r['specimen']].append(im)
    for name,ims in grouped.items():
        tiles=[np.concatenate(ims[i:i+2]+([np.full_like(ims[0],255)] if len(ims[i:i+2])==1 else []),1) for i in range(0,len(ims),2)]
        write_image_new(out/(name+'_selected_review.jpg'),np.concatenate(tiles,0))
    write_json(out/'metrics.json',{'AP':AP,'totals':totals,'states':states,'records':records,'selection':selection,
        'weights':{n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in paths.items()},
        'operating_conf':.25,'defect_threshold':.4,'match_iou':.5,'heldout_unchanged':114,
        'scope':'Validation selection frozen before fixed57test. Historical test already observed, not fresh blind test. RawAPneuralonly; model-backedfinalcounts exclude confidence-null REVIEW candidates. Defect-only decisions use measurementPASS to isolate defects, not full dimensional acceptance.'})
    print('completed fixed evaluation',selection,flush=True)

if __name__=='__main__':main()
