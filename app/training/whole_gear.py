"""完整工件训练增强：任意角度旋转先整体缩放入画，不裁断工件或缺陷。"""
import random
import cv2
import numpy as np
from app.measurement.diameter import foreground


class WholeGearAugment:
    def __init__(self, angle=None, lighting=True, original_probability=.35):
        self.angle, self.lighting = angle, lighting
        self.original_probability = original_probability

    def __call__(self, labels):
        image=labels['img']; h,w=image.shape[:2]
        instances=labels['instances']
        instances.convert_bbox('xyxy'); instances.denormalize(w,h)
        boxes=instances.bboxes.copy()
        if self.angle is None and random.random()<self.original_probability:
            return labels
        angle=random.uniform(-180,180) if self.angle is None else self.angle
        radians=np.deg2rad(angle); cosine,sine=abs(np.cos(radians)),abs(np.sin(radians))
        # 整幅输入四角都在输出范围内，因此边缘工件也不会被旋转裁断。
        scale=min(w/(w*cosine+h*sine),h/(h*cosine+w*sine))
        matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,scale*.97)
        corners=boxes[:,[0,1,2,1,2,3,0,3]].reshape(-1,4,2)
        if len(corners):
            transformed=cv2.transform(corners.reshape(-1,1,2),matrix).reshape(-1,4,2)
            changed=np.concatenate([transformed.min(axis=1),transformed.max(axis=1)],axis=1)
        else:
            changed=np.zeros((0,4),np.float32)
        # 旋转正方形整体框会虚增45°齿轮范围；用同一齿轮轮廓保持整体框紧致。
        gear_ids=np.flatnonzero(labels['cls'].reshape(-1)==0)
        if len(gear_ids)==1:
            try:
                contour,_=foreground(image)
                x,y,cw,ch=cv2.boundingRect(contour); b=boxes[gear_ids[0]]
                intersection=max(0,min(x+cw,b[2])-max(x,b[0]))*max(0,min(y+ch,b[3])-max(y,b[1]))
                union=cw*ch+(b[2]-b[0])*(b[3]-b[1])-intersection
                if intersection/max(union,1)>.85:
                    points=cv2.transform(contour.astype(np.float32),matrix).reshape(-1,2)
                    changed[gear_ids[0]]=np.r_[points.min(0)-2,points.max(0)+2]
            except (ValueError,cv2.error):
                pass  # 不能核验时保留原人工框的四角变换，不能丢弃目标。
        border=np.median(np.concatenate([image[0],image[-1],image[:,0],image[:,-1]]),axis=0)
        result=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=tuple(map(float,border)))
        if self.lighting:
            gain=random.uniform(.85,1.10); gamma=random.uniform(.9,1.1); offset=random.uniform(-3,3)
            table=np.clip(((np.arange(256)/255.)**gamma)*255*gain+offset,0,255).astype(np.uint8)
            result=cv2.LUT(result,table)
        changed[:,[0,2]]=np.clip(changed[:,[0,2]],0,w)
        changed[:,[1,3]]=np.clip(changed[:,[1,3]],0,h)
        assert np.all(changed[:,2:]>changed[:,:2]), '增强框面积异常'
        instances.update(bboxes=changed.astype(np.float32))
        labels['img']=result
        labels['resized_shape']=result.shape[:2]
        return labels


def trainer_class(original_probability=.35):
    # GUI无训练依赖时仍可打开；只有明确训练时才导入Ultralytics。
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.data.augment import Compose,LetterBox,Format

    class WholeGearTrainer(DetectionTrainer):
        def build_dataset(self,img_path,mode='train',batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=='train':
                dataset.transforms=Compose([WholeGearAugment(original_probability=original_probability),LetterBox(new_shape=(self.args.imgsz,self.args.imgsz)),
                    Format(bbox_format='xywh',normalize=True,batch_idx=True,bgr=0.)])
            return dataset
    return WholeGearTrainer
