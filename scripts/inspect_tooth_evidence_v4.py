import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.runtime import configure_runtime
from app.measurement.diameter import foreground
from app.inference.tooth_evidence import analyze

def main():
    sys.stdout.reconfigure(encoding='utf-8');configure_runtime();data=ROOT/'data/datasets/collection_20261102_v3_reviewed';out=ROOT/'runs/defect_plan_20261102_v4';rows=[]
    for r in json.loads((data/'manifest.json').read_text(encoding='utf8')):
        split=r['dataset_split']
        if split not in ('train','val'):continue
        im=read_image(data/'images'/split/(r['image_id']+'.png'))
        labels=(data/'labels'/split/(r['image_id']+'.txt')).read_text().splitlines();gt=[]
        for line in labels:
            c,x,y,w,h=map(float,line.split())
            if int(c)==1:gt.append(np.array([x,y])*444)
        row={'id':r['image_id'],'specimen':r['specimen_id'],'split':split,'positive':bool(gt)}
        try:
            a=analyze(foreground(im)[0]);features=[]
            for s in a['slots']:
                q={k:v for k,v in s.items() if k!='support_indices'}
                q['at_gt']=any(abs(float(np.angle(np.exp(1j*(s['angle']-np.arctan2(*(p-a['center'])[::-1]))))))<a['pitch'] for p in gt)
                features.append(q)
            row['slots']=features
        except ValueError as e:row['error']=str(e)
        rows.append(row)
    write_json(out/'tooth_development_features.json',rows)
    for split in ('train','val'):
        for positive in (False,True):
            s=[t for r in rows if r['split']==split and r['positive']==positive for t in r.get('slots',[]) if (t['at_gt'] if positive else True)]
            print(split,positive,'n',len(s),{k:np.percentile([v[k] for v in s],[0,25,50,75,95,100]).round(3).tolist() for k in ('area','width','relative_peak','noise')})

if __name__=='__main__':main()
