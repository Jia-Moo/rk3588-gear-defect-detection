"""固定权重的离线诊断附件：旋转压力回放和几何示意；不参与选模。"""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_image_new,write_json
from app.common.runtime import configure_runtime
from app.inference.backend import PyTorchYOLOBackend
from scripts.diagnose_round2_regression import panel

def main():
    sys.stdout.reconfigure(encoding='utf-8');configure_runtime()
    b=ROOT/'runs/collection_review_20261102_v2';o=b/'regression_diagnosis'
    models={'old':PyTorchYOLOBackend(b/'starting_model.pt','0'),'new':PyTorchYOLOBackend(b/'gear_round2_v3/weights/best.pt','0')}
    records=[]
    for kind,folder in [('stain',o),('pit',o/'pit_live')]:
        image=read_image(folder/'live_00_roi.png');h,w=image.shape[:2];panels=[]
        for angle in range(0,360,30):
            a=np.deg2rad(angle);s=1. if angle==0 else .97/(abs(np.cos(a))+abs(np.sin(a)))
            matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,s)
            im=image.copy() if angle==0 else cv2.warpAffine(image,matrix,(w,h),borderValue=tuple(map(float,np.median(image.reshape(-1,3),axis=0))))
            rec={'kind':kind,'angle':angle,'scale':s,'models':{}}
            parts=[]
            for name,model in models.items():
                raw=model._predict_raw(im,.25);final=model.predict(im,.25,.4)
                rec['models'][name]={'raw':[z.dict() for z in raw],'final':[z.dict() for z in final.boxes],'reliable':final.reliable,'diagnostics':final.diagnostics}
                boxes=[{'class_id':z.class_id,'xyxy':[z.x1,z.y1,z.x2,z.y2]} for z in final.boxes]
                parts.append(panel(im,boxes,f'{name} final angle={angle}'))
            records.append(rec);panels.append(cv2.resize(np.concatenate(parts,1),(666,356)))
        write_image_new(o/(kind+'_rotated_replay.jpg'),np.concatenate(panels,0))
    write_json(o/'rotated_replay.json',{'scope':'12 deterministic replay views per single live specimen; not12independent specimens, no training/truth/threshold change. Whole-frame fit scale alters size together with angle.','records':records})
    for kind,c in [('stain',3),('pit',2)]:
        for name in models:
            print(kind,name,Counter(sum(z['class_id']==c for z in r['models'][name]['final']) for r in records if r['kind']==kind))
    # 以明确真值掩膜的合成形状说明“旋转矩形”与“旋转目标后重算框”的差异。
    rows=[];stats=[]
    for shape in ['circle','diagonal_line']:
        im=np.full((220,220,3),(210,130,70),np.uint8);mask=np.zeros((220,220),np.uint8)
        if shape=='circle':cv2.circle(mask,(110,110),24,255,-1)
        else:cv2.line(mask,(78,78),(142,142),255,7)
        im[mask>0]=(50,40,30);x,y,w,h=cv2.boundingRect(mask);box=np.array([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]],np.float32);parts=[]
        for angle in [0,45,90]:
            a=np.deg2rad(angle);s=.97/(abs(np.cos(a))+abs(np.sin(a)));matrix=cv2.getRotationMatrix2D((110,110),angle,s)
            dst=cv2.warpAffine(im,matrix,(220,220),borderValue=(210,130,70));dm=cv2.warpAffine(mask,matrix,(220,220),flags=cv2.INTER_NEAREST)
            pts=cv2.transform(box,matrix)[0];bb=np.r_[pts.min(0),pts.max(0)];tx,ty,tw,th=cv2.boundingRect(dm)
            cv2.rectangle(dst,tuple(np.round(bb[:2]).astype(int)),tuple(np.round(bb[2:]).astype(int)),(0,0,255),1);cv2.rectangle(dst,(tx,ty),(tx+tw,ty+th),(0,255,0),1)
            cv2.putText(dst,f'{shape} {angle}',(4,15),0,.4,(255,255,255),1);parts.append(dst)
            stats.append({'shape':shape,'angle':angle,'label_over_actual_bbox_area':float(np.prod(bb[2:]-bb[:2])/(tw*th))})
        rows.append(np.concatenate(parts,1))
    write_json(o/'rotation_geometry_verified.json',{'synthetic_only':True,'red':'current rectangle transform','green':'known target mask tight box','measurements':stats})
    write_image_new(o/'rotation_geometry_verified.jpg',np.concatenate(rows,0))
    print(stats)

if __name__=='__main__':main()
