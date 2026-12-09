"""先逐类验证、冻结一个候选，再一次性固定测试；失败不部署、不用测试反选。"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, read_image, write_image_new, write_json
from app.common.runtime import configure_runtime
from app.common.types import Box, Prediction
from app.inference.backend import PyTorchYOLOBackend
from app.inference.constraints import constrain
from app.inference.rotation_review import verify_rotations
from app.inference.fusion import fuse
from app.measurement.diameter import ForegroundFrame, Measurement
from scripts.evaluate_round2 import matches
from scripts.diagnose_round2_regression import panel

BASE = ROOT/'runs/pit_recovery_20261102_v5'
DATA = ROOT/'data/datasets/collection_20261102_v4_shapes'


def read(path): return json.loads(path.read_text(encoding='utf8'))


def pack(boxes):
    return [dict(class_id=b.class_id, xyxy=[b.x1,b.y1,b.x2,b.y2], confidence=b.confidence, source=b.source) for b in boxes]


def truth(uid, split):
    image = read_image(DATA/'images'/split/(uid+'.png')); h,w=image.shape[:2]; gt=[]
    for line in (DATA/'labels'/split/(uid+'.txt')).read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split());gt.append(dict(class_id=int(c),xyxy=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
    return image,gt


def gates(result, split, old):
    errors=[]
    for c in ('1','2','3'):
        label=['gear','missing_tooth','surface_pit','contamination'][int(c)]
        new_ap=next(r for r in result['AP']['per_class'] if r['Class']==label)
        for metric in ('mAP50','mAP50-95'):
            baseline=max(next(r for r in old['AP'][n][split]['per_class'] if r['Class']==label)[metric] for n in ('deployed','polygon'))
            if new_ap[metric]+1e-9<baseline:errors.append(label+'_'+metric)
        for stage in ('raw','flank_v6'):
            for k in ('fn','fp'):
                if stage=='raw':baseline=min(old['totals'][split][n]['raw'][c].get(k,0) for n in ('deployed','polygon'))
                else:baseline=old['totals'][split]['polygon']['flank_v6'][c].get(k,0)
                if result['totals'][stage][c].get(k,0)>baseline:errors.append(stage+'_'+label+'_'+k)
    baseline=old['states'][split]['polygon_flank_v6'];new=result['states']
    for k in ('normal_NG','defective_PASS','multi_missing_frames'):
        if new.get(k,0)>baseline.get(k,0):errors.append(k)
    unresolved=lambda s:sum(s.get(k,0) for k in ('defective_UNKNOWN','defective_REVIEW','normal_UNKNOWN','normal_REVIEW'))
    if unresolved(new)>unresolved(baseline):errors.append('more_unresolved')
    return errors


def evaluate(name, path, split, out, manifest, old):
    backend=PyTorchYOLOBackend(path,'0',geometry_profile='flank_v6')
    m=backend.model.val(data=str(DATA/'data.yaml'),split=split,imgsz=960,batch=8,device='0',workers=0,
                        conf=.001,iou=.7,plots=True,project=str(out),name=name+'_'+split,exist_ok=False)
    result={'weights':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'AP':{'metrics':m.results_dict,'per_class':m.summary()},'records':[],
            'totals':{stage:{str(c):Counter() for c in range(4)} for stage in ('raw','flank_v6')},'states':Counter()}
    # 验证API可能保留conf=.001；实际工作点必须明确设为原来的.25。
    for row in sorted((r for r in manifest if r['dataset_split']==split),key=lambda r:(r['specimen_id'],r['image_id'])):
        uid=row['image_id'];image,gt=truth(uid,split);fg=ForegroundFrame.build(image);raw=backend._predict_raw(image,.25)
        raw_packed=pack(raw);counts=matches(gt,raw_packed)[0]
        for c,t in counts.items():result['totals']['raw'][str(c)].update(t)
        bs,reliable,diagnostic=constrain(image,raw,fg,enhanced=True)
        fn=lambda im,candidates:constrain(im,candidates,enhanced=True)
        bs,diagnostic=verify_rotations(image,bs,reliable,diagnostic,lambda im:backend._predict_raw(im,.25),.4,constrain_fn=fn)
        final=pack([b for b in bs if b.confidence is not None]);review=pack([b for b in bs if b.confidence is None])
        counts=matches(gt,final)[0]
        for c,t in counts.items():result['totals']['flank_v6'][str(c)].update(t)
        state=fuse(Prediction(bs,reliable=reliable,diagnostics=diagnostic),Measurement(status='PASS'))
        category='defective' if any(g['class_id']>0 for g in gt) else 'normal'
        result['states'][category+'_'+state]+=1
        result['states']['multi_missing_frames']+=sum(b.class_id==1 for b in bs)>sum(g['class_id']==1 for g in gt)
        result['records'].append(dict(id=uid,specimen=row['specimen_id'],gt=gt,raw=raw_packed,boxes=final,review=review,
                                      state=state,reliable=reliable,diagnostics=diagnostic,counts=counts))
    result['gates']=gates(result,split,old)
    result['defect_AP']=float(np.mean([r['mAP50-95'] for r in result['AP']['per_class'] if r['Class']!='gear']))
    ratios=[]
    for r in result['AP']['per_class']:
        if r['Class']=='gear':continue
        minimum=max(next(t for t in old['AP'][n]['val']['per_class'] if t['Class']==r['Class'])['mAP50-95'] for n in ('deployed','polygon'))
        ratios.append(r['mAP50-95']/minimum)
    result['minimum_AP_ratio']=min(ratios)
    write_json(out/(name+'_'+split+'_metrics.json'),result)
    print('evaluated',name,split,'gates',result['gates'],'AP',result['defect_AP'],flush=True)
    return result


def sheets(result, split, out, old):
    prior={r['id']:r for r in old['records'] if r['split']==split};groups=defaultdict(list)
    for row in result['records']:
        im,_=truth(row['id'],split);previous=prior[row['id']]
        panels=[panel(im,row['gt'],'GT '+row['id'][:8])]
        for n,p,label in [('deployed','legacy','deployed'),('polygon','flank_v6','V4')]:
            r=previous['models'][n]['profiles'][p];panels.append(panel(im,r['boxes']+r['review'],label+' '+r['state']))
        panels.append(panel(im,row['boxes']+row['review'],'V5 '+row['state']))
        write_image_new(out/(split+'_'+row['id']+'.jpg'),np.concatenate(panels,1))
        tile=panel(im,row['boxes']+row['review'],row['specimen']+' '+row['id'][:8]+' '+row['state'])
        for g in row['gt']:
            import cv2
            a,b,c,d=map(round,g['xyxy']);cv2.rectangle(tile,(a,b+30),(c,d+30),(0,255,0),1)
        groups[row['specimen']].append(tile)
    for name,tiles in groups.items():
        rows=[np.concatenate(tiles[i:i+2]+([np.full_like(tiles[0],255)] if len(tiles[i:i+2])==1 else []),1) for i in range(0,len(tiles),2)]
        write_image_new(out/(split+'_'+name+'_review.jpg'),np.concatenate(rows,0))


def main():
    sys.stdout.reconfigure(encoding='utf8')
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');parser.add_argument('--name',default='evaluation_01')
    parser.add_argument('--validation-only',action='store_true')
    parser.add_argument('--test-selection',type=Path)
    args=parser.parse_args()
    if args.wait:
        start=time.monotonic()
        while True:
            state=read(BASE/'training_state.json')
            if state['phase']=='failed':raise RuntimeError(str(state))
            if state['phase']=='completed':break
            if time.monotonic()-start>18000:raise TimeoutError('training wait exceeded5h')
            time.sleep(10)
    configure_runtime()
    old=read(ROOT/'runs/defect_plan_20261102_v4/evaluation/metrics.json');manifest=read(DATA/'manifest.json')
    if args.test_selection:
        out=args.test_selection.parent;selection=read(args.test_selection);winner=selection['winner']
        assert winner and selection['selected_before_test'] and not selection['test_used_to_select']
        assert not selection['validation_gates'][winner]
        val=read(out/(winner+'_val_metrics.json'));path=Path(val['weights'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==val['sha256']
        result=evaluate(winner,path,'test',out,manifest,old);sheets(result,'test',out,old)
        write_json(BASE/'evaluation_state.json',dict(phase='test_passed' if not result['gates'] else 'test_failed',
                   directory=str(out),winner=winner,weights=str(path),sha256=result['sha256'],test_gates=result['gates'],deployment_pending=True))
        return
    out=BASE/args.name;out.mkdir(exist_ok=False)
    # 分区图像/真值未变化；旧结果只在完全相同的样本上复用。
    older=ROOT/'data/datasets/collection_20261102_v3_reviewed'
    for r in manifest:
        if r['dataset_split'] not in ('val','test'):continue
        for part,ext in [('images','.png'),('labels','.txt')]:
            p=Path(part)/r['dataset_split']/(r['image_id']+ext);assert (DATA/p).read_bytes()==(older/p).read_bytes()
    candidates={};seen=set()
    for run in sorted(BASE.glob('train_*')):
        completed=run/'gearvision_run.json'
        if not completed.is_file() or read(completed)['interrupted']:continue
        for kind in ('precision_protected_best','counted_balanced_best','protected_best','balanced_best','best'):
            path=run/'weights'/(kind+'.pt')
            if not path.exists():continue
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            if h in seen:continue
            seen.add(h);candidates[run.name.removeprefix('train_')+'_'+kind]=path
    if not candidates:raise RuntimeError('没有已完成的候选训练')
    write_json(out/'candidates_before_validation.json',{n:str(p) for n,p in candidates.items()})
    results={n:evaluate(n,p,'val',out,manifest,old) for n,p in candidates.items()}
    passing=[n for n,r in results.items() if not r['gates']]
    winner=max(passing,key=lambda n:results[n]['defect_AP']) if passing else None
    development=max(results,key=lambda n:results[n]['minimum_AP_ratio'])
    selection=dict(winner=winner,best_development=development,selected_before_test=True,test_used_to_select=False,
                   validation_gates={n:r['gates'] for n,r in results.items()},
                   status='selected_for_test' if winner else 'validation_failed')
    write_json(out/'selection_before_test.json',selection)
    sheets(results[winner or development],'val',out,old)
    if not winner:
        write_json(BASE/'evaluation_state.json',dict(phase='validation_failed',directory=str(out),selection=selection));return
    if args.validation_only:
        write_json(BASE/'evaluation_state.json',dict(phase='validation_passed',directory=str(out),selection=selection));return
    # 只有验证已选中的一个权重可以进入固定测试，测试失败不从其他权重中反选。
    result=evaluate(winner,candidates[winner],'test',out,manifest,old);sheets(result,'test',out,old)
    write_json(BASE/'evaluation_state.json',dict(phase='test_passed' if not result['gates'] else 'test_failed',
                                               directory=str(out),winner=winner,weights=str(candidates[winner]),
                                               sha256=result['sha256'],test_gates=result['gates'],deployment_pending=True))


if __name__=='__main__':main()
