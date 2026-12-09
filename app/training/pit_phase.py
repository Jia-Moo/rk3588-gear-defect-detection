"""仅凹坑训练图增加像素相位与尺度覆盖，任何变换都不得截断完整工件。"""
import random
import cv2
import numpy as np
from app.training.reviewed_gear import ReviewedGearAugment


def transform_whole_gear(labels,scale,dx,dy):
    image=labels['img'];h,w=image.shape[:2];instances=labels['instances']
    instances.convert_bbox('xyxy');instances.denormalize(w,h);boxes=instances.bboxes.copy()
    matrix=cv2.getRotationMatrix2D((w/2,h/2),0,scale);matrix[:,2]+=[dx,dy]
    low=cv2.transform(boxes[:,:2].reshape(-1,1,2),matrix)[:,0]
    high=cv2.transform(boxes[:,2:].reshape(-1,1,2),matrix)[:,0]
    changed=np.c_[low,high].astype(np.float32)
    # 所有原审核框都在画内才使用变换；不能靠裁剪框掩盖截断。
    if np.any(changed[:,:2]<2) or np.any(changed[:,2:]>[w-2,h-2]):return labels
    border=np.median(np.concatenate([image[0],image[-1],image[:,0],image[:,-1]]),axis=0)
    labels['img']=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=tuple(map(float,border)))
    instances.update(bboxes=changed);labels['resized_shape']=(h,w)
    return labels


class PitPhaseAugment:
    def __init__(self,base):self.base=base

    def __call__(self,labels):
        if not np.any(labels['cls']==2):return self.base(labels)
        if random.random()<.35:return ReviewedGearAugment(0,lighting=False)(labels)
        labels=ReviewedGearAugment(random.randrange(4),lighting=True)(labels)
        h,w=labels['img'].shape[:2]
        return transform_whole_gear(labels,random.uniform(.9,1.1),random.uniform(-4,4)*w/444,random.uniform(-4,4)*h/444)
