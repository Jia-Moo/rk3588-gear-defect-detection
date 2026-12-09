"""固定验证/测试图片的跨后端回归；不训练，不调整阈值。"""
import argparse,json,sys,time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from app.common.io import ROOT,read_image,write_json
from app.common.runtime import configure_runtime
from app.common.types import Box,Prediction
from app.inference.backend import load_backend
from app.inference.fusion import fuse
from app.measurement.diameter import Measurement


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=x*y;return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def score(gt,boxes):
    result={}
    for c in range(4):
        truth=[g for g in gt if g['class_id']==c];used=set();tp=fp=0
        for b in sorted((b for b in boxes if b.class_id==c and b.confidence is not None),key=lambda b:-b.confidence):
            xy=[b.x1,b.y1,b.x2,b.y2];rank=sorted(((iou(xy,g['xyxy']),i) for i,g in enumerate(truth) if i not in used),reverse=True)
            if rank and rank[0][0]>=.5:tp+=1;used.add(rank[0][1])
            else:fp+=1
        result[str(c)]=dict(tp=tp,fn=len(truth)-tp,fp=fp)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('weights');p.add_argument('dataset');p.add_argument('output');p.add_argument('--device',default='npu');p.add_argument('--ng',type=float,default=.4);p.add_argument('--confidence',type=float,default=.25);a=p.parse_args()
    configure_runtime();backend=load_backend(a.weights,a.device,'flank_v6');dataset=Path(a.dataset)
    result={'weights':a.weights,'version':backend.version,'conf':a.confidence,'NG':a.ng,'match_iou':.5,'records':[],'totals':{}}
    for split in ('val','test'):
        total={str(c):Counter() for c in range(4)};states=Counter();times=[]
        for path in sorted((dataset/'images'/split).glob('*.png')):
            im=read_image(path);h,w=im.shape[:2];gt=[]
            for line in (dataset/'labels'/split/(path.stem+'.txt')).read_text().splitlines():
                c,x,y,bh,bv=map(float,line.split());gt.append({'class_id':int(c),'xyxy':[(x-bh/2)*w,(y-bv/2)*h,(x+bh/2)*w,(y+bv/2)*h]})
            pred=backend.predict(im,a.confidence,defect_threshold=a.ng);counts=score(gt,pred.boxes)
            for c,v in counts.items():total[c].update(v)
            state=fuse(pred,Measurement(status='PASS'),a.ng);condition='defective' if any(g['class_id'] for g in gt) else 'normal';states[condition+'_'+state]+=1
            states['multi_missing_frames']+=sum(b.class_id==1 for b in pred.boxes)>sum(g['class_id']==1 for g in gt)
            times.append(pred.elapsed_ms)
            result['records'].append({'id':path.stem,'split':split,'gt':gt,'boxes':[asdict(b) for b in pred.boxes],
                'reliable':pred.reliable,'state':state,'counts':counts,'timings_ms':pred.diagnostics.get('timings_ms'),'runtime':backend.runtime_info()})
        result['totals'][split]={'counts':total,'states':states,'median_processing_ms':float(np.median(times)),'p95_processing_ms':float(np.percentile(times,95))}
        write_json(a.output,result);print(split,json.dumps(result['totals'][split]),flush=True)
    if hasattr(backend,'close'):backend.close()


if __name__=='__main__':main()
