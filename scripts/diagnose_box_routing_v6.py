"""只用训练集检查类别路由与TAL监督是否一致，不修改训练和测试真值。"""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.training.pit_localization import PitDetectionLoss


def main():
    from ultralytics import YOLO
    base=ROOT/'runs/independent_heads_20261102_v6';data=ROOT/'data/datasets/collection_20261102_v4_shapes'
    model=YOLO(str(ROOT/'runs/defect_plan_20261102_v4/train_polygon/weights/best.pt')).model.float().cuda().eval()
    model.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
    criterion=PitDetectionLoss(model,3.,2.);original=criterion.bbox_loss.forward
    confusion=np.zeros((4,4),int);weighted=np.zeros((4,4),float);predicted=None
    def capture(pd,pb,ap,tb,scores,total,mask):
        true=scores.argmax(-1);weights=scores.sum(-1)
        for a in range(4):
            for b in range(4):
                chosen=mask&(true==a)&(predicted==b)
                confusion[a,b]+=int(chosen.sum());weighted[a,b]+=float(weights[chosen].sum())
        return original(pd,pb,ap,tb,scores,total,mask)
    criterion.bbox_loss.forward=capture
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf8'));rows=[r for r in manifest if r['dataset_split']=='train']
    with torch.no_grad():
        for start in range(0,len(rows),8):
            images=[];cls=[];boxes=[];indices=[]
            for index,row in enumerate(rows[start:start+8]):
                uid=row['image_id'];image=read_image(data/'images/train'/(uid+'.png'));image=cv2.resize(image,(960,960))
                images.append(np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)))
                for line in (data/'labels/train'/(uid+'.txt')).read_text().splitlines():
                    c,x,y,w,h=map(float,line.split());cls.append([c]);boxes.append([x,y,w,h]);indices.append(index)
            image=torch.from_numpy(np.stack(images)).float().cuda()/255.
            result=model(image);feats=result[1]
            predicted=torch.cat([f.reshape(len(images),68,-1) for f in feats],2)[:,64:].argmax(1)
            criterion(result,dict(img=image,cls=torch.tensor(cls,device='cuda'),bboxes=torch.tensor(boxes,device='cuda'),batch_idx=torch.tensor(indices,device='cuda')))
    write_json(base/'routing_diagnostic_train.json',{
        'train_images':len(rows),'augmentation':False,'row_GT_column_predicted_class':confusion.tolist(),
        'weighted_supervision':weighted.tolist(),'scope':'Trainingonly;nogradients,testimagesorpredictionsused.',
        'mismatched_specialist_supervision_count':sum(int(confusion[a,b]) for a in range(4) for b in (2,3) if a!=b)})
    print(confusion)


if __name__=='__main__':main()
