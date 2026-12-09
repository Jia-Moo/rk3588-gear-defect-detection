from copy import deepcopy
import cv2
import numpy as np
import pytest
from app.training.whole_gear import WholeGearAugment


@pytest.mark.parametrize('angle',[0,33,45,90,135,179,270])
def test_rotation_preserves_edge_part_and_transforms_defect_labels(angle):
    from ultralytics.utils.instance import Instances
    image=np.full((200,200,3),15,np.uint8)
    cv2.rectangle(image,(3,70),(103,170),(220,150,80),-1)
    cv2.circle(image,(45,110),6,(0,0,250),-1)
    boxes=np.array([[3,70,104,171],[39,104,52,117]],np.float32)
    labels={'img':image,'cls':np.array([[0],[2]],np.float32),
        'instances':Instances(boxes.copy(),bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
    result=WholeGearAugment(angle=angle,lighting=False)(labels)
    changed=result['instances'].bboxes
    assert len(changed)==2 and np.all(changed>=0) and np.all(changed<=200)
    assert np.all(changed[:,2:]>changed[:,:2])
    mask=(result['img'][:,:,2]>180)&(result['img'][:,:,0]<50)
    ys,xs=np.where(mask)
    assert len(xs)>10
    b=changed[1]
    assert xs.min()>=b[0]-1 and xs.max()<=b[2]+1
    assert ys.min()>=b[1]-1 and ys.max()<=b[3]+1
    assert np.all(result['cls']==np.array([[0],[2]]))


def test_empty_background_stays_empty():
    from ultralytics.utils.instance import Instances
    labels={'img':np.full((100,100,3),15,np.uint8),'cls':np.zeros((0,1),np.float32),
        'instances':Instances(np.zeros((0,4),np.float32),bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
    result=WholeGearAugment(angle=33,lighting=False)(labels)
    assert len(result['instances'])==0 and result['cls'].shape==(0,1)


def test_original_view_branch_keeps_pixels_and_annotations():
    from ultralytics.utils.instance import Instances
    image=np.full((100,100,3),120,np.uint8);boxes=np.array([[10,20,50,60]],np.float32)
    labels={'img':image,'cls':np.array([[0]],np.float32),
        'instances':Instances(boxes.copy(),bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
    result=WholeGearAugment(original_probability=1.)(labels)
    assert np.array_equal(result['img'],image) and np.array_equal(result['instances'].bboxes,boxes)
