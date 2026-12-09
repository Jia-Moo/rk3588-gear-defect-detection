import cv2
import numpy as np
import pytest
from app.common.types import Box, Prediction
from app.inference.constraints import constrain, deduplicate, tooth_gaps
from app.inference.fusion import fuse
from app.measurement.diameter import Measurement


def gear(missing=(), angle=0):
    image=np.full((400,400,3),15,np.uint8)
    theta=np.linspace(0,2*np.pi,4000,endpoint=False)
    radius=104+12*(.5+.5*np.cos(20*theta))
    for tooth in missing:
        distance=np.abs(np.angle(np.exp(1j*(theta-tooth*2*np.pi/20))))
        radius=np.where(distance<np.pi/20*.7,100.,radius)
    theta+=np.deg2rad(angle)
    points=np.c_[200+radius*np.cos(theta),200+radius*np.sin(theta)].astype(np.int32)
    cv2.fillPoly(image,[points],(230,140,70))
    return image


def test_dedup_keeps_nested_gear_and_separate_adjacent_pits():
    boxes=[Box(0,10,10,200,200,.99),Box(1,80,170,120,210,.9),Box(1,84,173,123,212,.5),
        Box(2,80,80,100,100,.9),Box(2,98,80,118,100,.8)]
    kept=deduplicate(boxes)
    assert [b.class_id for b in kept].count(1)==1
    assert [b.class_id for b in kept].count(2)==2
    assert kept[0].class_id==0


@pytest.mark.parametrize('angle',[0,33,91,179,277])
def test_geometry_follows_missing_sector_instead_of_biased_network_box(angle):
    image=gear((0,),angle)
    _,_,teeth,gaps=tooth_gaps(image)
    assert teeth==20 and len(gaps)==1
    xy=np.array([200,200])+110*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    x,y=xy+[3,-3]
    raw=[Box(0,80,80,320,320,.99),Box(1,x-20,y-20,x+20,y+20,.8),Box(1,x-15,y-22,x+23,y+18,.45)]
    result,reliable,details=constrain(image,raw)
    result=[b for b in result if b.class_id==1]
    assert reliable and len(result)==1 and details['refined']==1
    midpoint=np.array([(result[0].x1+result[0].x2)/2,(result[0].y1+result[0].y2)/2])
    assert np.linalg.norm(midpoint-xy)<6
    assert result[0].confidence==.8


def test_distinct_missing_teeth_not_collapsed_to_one():
    image=gear((0,5))
    boxes=[Box(0,80,80,320,320,.99),Box(1,290,180,330,220,.9),Box(1,180,290,220,330,.85)]
    result,reliable,details=constrain(image,boxes)
    assert reliable and len([b for b in result if b.class_id==1])==2 and details['refined']==2


def test_unverifiable_contour_preserves_evidence_and_cannot_pass():
    raw=[Box(0,40,40,350,350,.9),Box(1,200,270,240,310,.8)]
    result,reliable,details=constrain(np.zeros((400,400,3),np.uint8),raw)
    assert not reliable and any(b.class_id==1 for b in result)
    assert fuse(Prediction(result,reliable=reliable),Measurement(status='PASS'))=='UNKNOWN'


def test_intact_gear_cannot_validate_spurious_missing_tooth():
    result,reliable,details=constrain(gear(),[Box(0,80,80,320,320,.99),Box(1,290,180,330,220,.8)])
    assert not reliable and details['unverified']==1
    assert len(result)==2


def test_model_missed_tooth_is_reviewed_without_fabricated_probability():
    result,reliable,details=constrain(gear((0,)),[Box(0,80,80,320,320,.99)])
    candidate=[b for b in result if b.source=='contour_review']
    assert reliable and len(candidate)==1 and candidate[0].confidence is None
    assert details['independent_review']==1
    assert fuse(Prediction(result,reliable=reliable,diagnostics=details),Measurement(status='PASS'))=='REVIEW'


def test_intact_contour_confirms_normal_without_review_box():
    result,reliable,details=constrain(gear(),[Box(0,80,80,320,320,.99)])
    assert reliable and details['independent_review']==0 and len(result)==1
    assert fuse(Prediction(result,reliable=reliable,diagnostics=details),Measurement(status='PASS'))=='PASS'


def test_missed_model_with_unreadable_contour_cannot_pass():
    result,reliable,details=constrain(np.zeros((400,400,3),np.uint8),[Box(0,80,80,320,320,.99)])
    assert not reliable
    assert fuse(Prediction(result,reliable=reliable,diagnostics=details),Measurement(status='PASS'))=='UNKNOWN'


def test_low_confidence_model_with_true_gap_cannot_pass():
    result,reliable,details=constrain(gear((0,)),[Box(0,80,80,320,320,.99),Box(1,290,180,330,220,.3)])
    assert reliable and details['gaps']==1 and details['independent_review']==0
    assert next(b for b in result if b.class_id==1).confidence==.3
    assert fuse(Prediction(result,reliable=reliable,diagnostics=details),Measurement(status='PASS'),.4)=='REVIEW'


@pytest.mark.parametrize('angle',[0,33,91,179,277])
def test_adjacent_missing_teeth_are_one_region(angle):
    _,_,teeth,gaps=tooth_gaps(gear((0,1),angle))
    assert teeth==20 and len(gaps)==1 and len(gaps[0]['slots'])==2


def test_single_entity_can_reject_overlapping_large_background_box():
    raw=[Box(0,80,80,320,320,.99),Box(0,0,0,400,250,.8),Box(1,290,180,330,220,.7)]
    result,reliable,details=constrain(gear((0,)),raw)
    assert reliable and details['background_gear_suppressed']==1
    assert sum(b.class_id==0 for b in result)==1 and sum(b.class_id==1 for b in result)==1
    assert next(b for b in result if b.class_id==1).confidence==.7


def test_second_small_physical_object_prevents_ghost_rejection():
    image=gear((0,))
    cv2.circle(image,(40,40),25,(230,140,70),-1)
    raw=[Box(0,80,80,320,320,.99),Box(0,0,0,400,250,.8)]
    result,reliable,details=constrain(image,raw)
    assert not reliable and len([b for b in result if b.class_id==0])==2
    assert fuse(Prediction(result,reliable=reliable,diagnostics=details),Measurement(status='PASS'))=='UNKNOWN'


def test_spatially_separate_model_box_cannot_be_silently_deleted():
    raw=[Box(0,80,80,320,320,.99),Box(0,5,5,70,70,.5)]
    result,reliable,details=constrain(gear(),raw)
    assert not reliable and len([b for b in result if b.class_id==0])==2


def test_illuminated_background_live_regression():
    import json
    from pathlib import Path
    from app.common.io import read_image
    folder=Path(__file__).parent/'fixtures/illuminated_background'
    raw=[Box(**b) for b in json.loads((folder/'provenance.json').read_text(encoding='utf8'))['raw']]
    result,reliable,details=constrain(read_image(folder/'frame.png'),raw)
    assert reliable and details['background_gear_suppressed']==1 and details['refined']==1
    assert sum(b.class_id==0 for b in result)==1 and sum(b.class_id==1 for b in result)==1
    missing=next(b for b in result if b.class_id==1)
    assert missing.confidence>.4
    assert 285<=(missing.x1+missing.x2)/2<=325 and 315<=(missing.y1+missing.y2)/2<=355
    assert fuse(Prediction(result,reliable=reliable,diagnostics=details),Measurement(status='PASS'))=='NG'


@pytest.mark.parametrize('shift',[-3,-1,0,1,3])
def test_corner_background_does_not_toggle_at_bbox_overlap_boundary(shift):
    import json
    from dataclasses import replace
    from pathlib import Path
    from app.common.io import read_image
    folder=Path(__file__).parent/'fixtures/corner_background'
    raw=[Box(**b) for b in json.loads((folder/'provenance.json').read_text(encoding='utf8'))['raw']]
    raw=[replace(b,y2=b.y2+shift) if b.class_id==0 and b.y1==0 else b for b in raw]
    result,reliable,d=constrain(read_image(folder/'frame.png'),raw)
    assert reliable and d['background_gear_suppressed']==1
    assert sum(b.class_id==0 for b in result)==sum(b.class_id==1 for b in result)==1
    assert fuse(Prediction(result,reliable=reliable,diagnostics=d),Measurement(status='PASS'))=='NG'


def test_corner_has_second_physical_object_cannot_hide_it():
    import json
    from pathlib import Path
    from app.common.io import read_image
    folder=Path(__file__).parent/'fixtures/corner_background'
    raw=[Box(**b) for b in json.loads((folder/'provenance.json').read_text(encoding='utf8'))['raw']]
    im=read_image(folder/'frame.png');cv2.circle(im,(300,130),35,(240,160,90),-1)
    result,reliable,d=constrain(im,raw)
    assert not reliable and sum(b.class_id==0 for b in result)==2
    assert fuse(Prediction(result,reliable=reliable,diagnostics=d),Measurement(status='PASS'))=='UNKNOWN'


def test_physically_clipped_gear_cannot_be_rescued_by_background_rule():
    import json
    from pathlib import Path
    from app.common.io import read_image
    folder=Path(__file__).parent/'fixtures/corner_background'
    raw=[Box(**b) for b in json.loads((folder/'provenance.json').read_text(encoding='utf8'))['raw']]
    im=read_image(folder/'frame.png');im=np.roll(im,-25,axis=1)
    result,reliable,d=constrain(im,raw)
    assert not reliable
    assert fuse(Prediction(result,reliable=reliable,diagnostics=d),Measurement(status='PASS'))=='UNKNOWN'
