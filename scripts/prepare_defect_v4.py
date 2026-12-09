"""固定开发输入、备份算法，并生成仅训练侧轮廓审阅附件。"""
import sys,json,shutil,hashlib
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json,write_image_new

BASE=ROOT/'runs/defect_plan_20261102_v4';DATA=ROOT/'data/datasets/collection_20261102_v3_reviewed'

def main():
    sys.stdout.reconfigure(encoding='utf-8');BASE.mkdir(exist_ok='--resume-preparation' in sys.argv)
    for name in ['tooth_profile','constraints','backend']:
        if not (BASE/(name+'_before.py')).exists():shutil.copy2(ROOT/f'app/inference/{name}.py',BASE/(name+'_before.py'))
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'));write_json(BASE/'manifest_before.json',manifest)
    annotations={};sheets=defaultdict(list)
    for r in manifest:
        if r['dataset_split']!='train':continue
        uid=r['image_id'];im=read_image(DATA/'images/train'/(uid+'.png'));h,w=im.shape[:2];entries=[]
        lines=(DATA/'labels/train'/(uid+'.txt')).read_text().splitlines()
        for index,line in enumerate(lines):
            c,x,y,bw,bh=map(float,line.split());c=int(c);box=np.array([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]);entry={'class_id':c,'box_index':index,'xyxy':box.tolist()}
            if c in (2,3):
                x1,y1,x2,y2=np.rint(box).astype(int);crop=im[y1:y2,x1:x2].astype(float)
                reference=np.percentile(crop.reshape(-1,3),80,axis=0);gray=cv2.cvtColor(crop.astype(np.uint8),cv2.COLOR_BGR2GRAY)
                if c==3:
                    ratio=crop[:,:,2]/np.maximum(crop[:,:,0],8)
                    cutoff=reference[2]/max(reference[0],8)+.12
                    mask=(((ratio>cutoff)&(gray<np.percentile(gray,85)*.95))|(gray<np.percentile(gray,85)*.80)).astype(np.uint8)*255
                else:mask=(gray<np.percentile(gray,85)*.70).astype(np.uint8)*255
                n,components,stats,_=cv2.connectedComponentsWithStats(mask)
                mask=np.isin(components,[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=max(3,mask.size*.003)]).astype(np.uint8)*255
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if not contours:raise ValueError('Empty defect contour '+uid)
                if c==2:contours=[cv2.convexHull(np.concatenate(contours))]
                entry['polygons']=[(cv2.approxPolyDP(p,.65,True)[:,0]+[x1,y1]).tolist() for p in contours if len(p)>=3]
                entry['shape_family']='pit' if c==2 else ('line' if r['specimen_id']=='65mm-2' else 'loop' if r['specimen_id']=='55mm-2' else 'compact')
                entry['source']='segmentation_assisted_pending_visual_review'
            entries.append(entry)
        annotations[uid]={'sha256':r['sha256'],'size':[w,h],'specimen':r['specimen_id'],'instances':entries}
        if any(e['class_id'] in (2,3) for e in entries):
            vis=im.copy()
            for e in entries:
                if 'polygons' in e:
                    for poly in e['polygons']:cv2.polylines(vis,[np.asarray(poly,np.int32)],True,(0,255,255),1)
                    a,b,c,d=map(round,e['xyxy']);cv2.rectangle(vis,(a,b),(c,d),(0,255,0),1)
            tile=np.pad(vis,((28,0),(0,0),(0,0)),constant_values=255);cv2.putText(tile,uid[:8],(5,20),0,.5,(0,0,0),1);sheets[r['specimen_id']].append(tile)
    write_json(BASE/'training_shapes_pending.json',{'version':1,'image_space':'rectified_board_roi','images':annotations})
    (BASE/'shape_review').mkdir(exist_ok=True)
    for specimen,tiles in sheets.items():
        rows=[]
        for i in range(0,len(tiles),3):rows.append(np.concatenate(tiles[i:i+3]+[np.full_like(tiles[0],255)]*(3-len(tiles[i:i+3])),1))
        write_image_new(BASE/'shape_review'/(specimen+'.jpg'),np.concatenate(rows,0))
    print('prepared',len(annotations),'training images;',len(sheets),'shape review groups')

if __name__=='__main__':main()
