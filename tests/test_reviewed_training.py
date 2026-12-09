import numpy as np
import pytest
from app.training.reviewed_gear import ReviewedGearAugment,balanced_epoch_indices


@pytest.mark.parametrize('k',range(4))
def test_exact_right_angle_boxes_match_rotated_pixels_on_rectangular_image(k):
    from ultralytics.utils.instance import Instances
    image=np.zeros((60,100,3),np.uint8)
    image[9:18,2:34]=(0,0,255);image[40:58,70:99]=(0,255,0)
    boxes=np.array([[2,9,34,18],[70,40,99,58]],np.float32)
    labels={'img':image,'cls':np.array([[3],[2]],np.float32),
        'instances':Instances(boxes,bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
    out=ReviewedGearAugment(k,lighting=False)(labels)
    assert np.array_equal(out['img'],np.rot90(image,k))
    for i,channel in enumerate([2,1]):
        yy,xx=np.where(out['img'][:,:,channel]>0)
        assert np.array_equal(out['instances'].bboxes[i],[xx.min(),yy.min(),xx.max()+1,yy.max()+1])
    assert out['resized_shape']==out['img'].shape[:2]


def test_sampler_preserves_every_train_photo_and_balances_within_entities():
    items=[('missingA',(0,1))]*4+[('missingB',(0,1))]*4+[('pitA',(0,2))]*2+[('pitB',(0,2))]*2+[('normal',(0,))]*2
    plan=balanced_epoch_indices(items,5)
    assert set(plan)==set(range(len(items)))
    from collections import Counter
    counts=Counter(tuple(sorted(set(items[i][1])-{0})) for i in plan)
    assert set(counts.values())=={8}
    assert len(plan)==24 and plan==balanced_epoch_indices(items,5)
    assert plan!=balanced_epoch_indices(items,6)
    assert sum(items[i][0]=='pitA' for i in plan)==sum(items[i][0]=='pitB' for i in plan)==4


def test_polygon_rotation_recomputes_tight_line_box_without_rotating_old_square():
    import cv2
    from ultralytics.utils.instance import Instances
    from app.training.reviewed_gear import PolygonGearAugment
    image=np.full((200,200,3),20,np.uint8)
    cv2.circle(image,(100,100),70,(230,140,70),-1)
    cv2.line(image,(72,72),(128,128),(0,0,255),5)
    mask=(image[:,:,2]>200).astype(np.uint8)*255
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    circle=np.c_[100+70*np.cos(np.linspace(0,2*np.pi,200)),100+70*np.sin(np.linspace(0,2*np.pi,200))]
    shapes={'sample':{'size':[200,200],'instances':[{'class_id':0,'polygons':[circle.tolist()]},
        {'class_id':3,'polygons':[contours[0][:,0].tolist()]}]}}
    labels={'im_file':'sample.png','img':image,'cls':np.array([[0],[3]],np.float32),
        'instances':Instances(np.array([[30,30,171,171],[69,69,132,132]],np.float32),bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
    out=PolygonGearAugment(shapes,True,angle=45,lighting=False)(labels)
    b=out['instances'].bboxes[1]
    assert b[3]-b[1]<14 and b[2]-b[0]>45
    yy,xx=np.where((out['img'][:,:,2]>180)&(out['img'][:,:,0]<50))
    assert xx.min()>=b[0]-1 and xx.max()<=b[2]+1 and yy.min()>=b[1]-1 and yy.max()<=b[3]+1


def test_shape_sampling_keeps_all_images_and_favors_rare_stain_shapes():
    from collections import Counter
    items=[('gear',(0,1))]*75+[('line',(0,3))]*9+[('loop',(0,3))]*9+[('compact',(0,3))]*33
    families=['none']*75+['line']*9+['loop']*9+['compact']*33
    plan=balanced_epoch_indices(items,0,families)
    assert set(plan)==set(range(len(items)))
    c=Counter(families[i] for i in plan)
    assert c=={'none':75,'line':21,'loop':21,'compact':33}
