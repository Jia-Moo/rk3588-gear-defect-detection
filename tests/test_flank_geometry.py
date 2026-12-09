import cv2
import numpy as np
import pytest
from app.common.types import Box,Prediction
from app.inference.constraints import constrain,tooth_gaps
from app.inference.fusion import fuse
from app.measurement.diameter import Measurement
from test_tooth_constraints import gear


def partial_gear(angle=0,full=False):
    t=np.linspace(0,2*np.pi,5000,endpoint=False);r=104+12*(.5+.5*np.cos(20*t))
    if full:
        delta=np.abs(np.angle(np.exp(1j*t)));r=np.where(delta<np.pi/20*.7,100.,r);target=2*np.pi/20
    else:target=0
    delta=np.angle(np.exp(1j*(t-target)))
    r=np.where((delta>0)&(delta<.13),np.maximum(104,r-7),r)
    t+=np.deg2rad(angle);p=np.c_[200+r*np.cos(t),200+r*np.sin(t)].astype(np.int32)
    im=np.full((400,400,3),15,np.uint8);cv2.fillPoly(im,[p],(230,140,70));return im


@pytest.mark.parametrize('angle',[0,33,91,179,277])
def test_model_and_independent_flank_evidence_verify_partial_without_lowering_crest_gate(angle):
    im=partial_gear(angle);theta=np.deg2rad(angle);xy=np.array([200,200])+110*np.array([np.cos(theta),np.sin(theta)])
    raw=[Box(0,80,80,320,320,.99),Box(1,xy[0]-25,xy[1]-25,xy[0]+25,xy[1]+25,.8)]
    assert not constrain(im,raw)[1]
    bs,reliable,d=constrain(im,raw,enhanced=True)
    assert reliable and len([b for b in bs if b.class_id==1])==1
    assert next(b for b in bs if b.class_id==1).confidence==.8
    assert fuse(Prediction(bs,reliable=reliable,diagnostics=d),Measurement(status='PASS'))=='NG'


def test_continuous_full_and_partial_region_keeps_one_complete_model_box():
    im=partial_gear(full=True)
    raw=[Box(0,80,80,320,320,.99),Box(1,280,175,340,265,.9),Box(1,285,180,333,225,.7)]
    bs,valid,d=constrain(im,raw,enhanced=True)
    assert valid and sum(b.class_id==1 for b in bs)==1
    assert len(d['damage_regions'][0]['slots'])==2
    b=next(b for b in bs if b.class_id==1);assert b.y2>=250


def test_intact_gear_model_false_candidate_cannot_be_confirmed():
    bs,reliable,d=constrain(gear(),[Box(0,80,80,320,320,.99),Box(1,285,175,335,225,.99)],enhanced=True)
    assert not reliable and d['gaps']==0


def test_partial_without_model_is_review_only_not_fabricated_ng():
    bs,reliable,d=constrain(partial_gear(),[Box(0,80,80,320,320,.99)],enhanced=True)
    assert reliable and next(b for b in bs if b.class_id==1).confidence is None
    assert fuse(Prediction(bs,reliable=reliable,diagnostics=d),Measurement(status='PASS'))=='REVIEW'


def test_separate_damage_regions_remain_separate():
    _,_,_,gaps=tooth_gaps(gear((0,5)),enhanced=True)
    assert len(gaps)==2


@pytest.mark.parametrize('angle',[0,33,179])
def test_same_frame_reused_slot_distances_preserve_legacy_gaps(angle):
    import json
    from app.measurement.diameter import foreground
    from app.inference.tooth_evidence import analyze
    from app.inference.tooth_profile import tooth_slots
    image=partial_gear(angle,full=True);contour=foreground(image)[0]
    profile=analyze(contour)
    cached=tooth_slots(image,contour,profile)
    uncached=tooth_slots(image,contour,{k:v for k,v in profile.items() if k!='slot_distances'})
    serialize=lambda value:json.dumps(value,default=lambda entry:entry.tolist(),sort_keys=True)
    assert serialize(cached)==serialize(uncached)


def test_prepared_current_frame_evidence_matches_normal_constraints_and_rejects_other_frame():
    from app.measurement.diameter import ForegroundFrame
    from app.inference.constraints import prepare_geometry
    image=partial_gear();fg=ForegroundFrame.build(image)
    boxes=[Box(0,80,80,320,320,.99),Box(1,285,175,335,225,.8)]
    prepared=prepare_geometry(image,fg,enhanced=True)
    assert constrain(image,boxes,fg,enhanced=True)==constrain(image,boxes,fg,enhanced=True,prepared_geometry=prepared)
    other=image.copy();other_fg=ForegroundFrame.build(other)
    _,reliable,details=constrain(other,boxes,other_fg,enhanced=True,prepared_geometry=prepared)
    assert not reliable and '不属于当前帧' in details['reason']


def test_unused_preparation_error_does_not_change_no_part_decision():
    from app.measurement.diameter import ForegroundFrame
    from app.inference.constraints import prepare_geometry
    image=np.zeros((100,100,3),np.uint8);fg=ForegroundFrame.build(image)
    prepared=prepare_geometry(image,fg,enhanced=True)
    assert prepared.error is not None
    assert constrain(image,[],fg,enhanced=True,prepared_geometry=prepared)==constrain(image,[],fg,enhanced=True)
