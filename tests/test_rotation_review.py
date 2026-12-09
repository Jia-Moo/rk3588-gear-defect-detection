import numpy as np
import pytest
from app.common.types import Box,Prediction
from app.inference.constraints import constrain
from app.inference.rotation_review import verify_rotations,back_to_original
from app.inference.fusion import fuse
from app.measurement.diameter import Measurement
from test_tooth_constraints import gear


@pytest.mark.parametrize('turns',[1,3])
def test_rotation_coordinates_work_for_rectangular_full_frame(turns):
    box=Box(1,10,20,40,70,.8)
    back=back_to_original(box,turns,500,300)
    if turns==1:assert (back.x1,back.y1,back.x2,back.y2)==(430,10,480,40)
    else:assert (back.x1,back.y1,back.x2,back.y2)==(20,260,70,290)


@pytest.mark.parametrize('scores,threshold,expected',[( [.8,.7],.4,'NG'),([.8,.3],.4,'REVIEW'),([.8,.7],.9,'REVIEW')])
def test_both_fixed_views_must_meet_actual_user_ng_threshold(scores,threshold,expected):
    image=gear((0,));bs,reliable,d=constrain(image,[Box(0,80,80,320,320,.99),Box(1,290,180,330,220,.3)])
    seen=[]
    def detector(rotated):
        k=len(seen);seen.append(rotated)
        missing=Box(1,180,70,220,110,scores[k]) if k==0 else Box(1,180,290,220,330,scores[k])
        return [Box(0,80,80,320,320,.99),missing]
    result,detail=verify_rotations(image,bs,reliable,d,detector,threshold)
    assert len(result)==len(bs) and len(seen)==2
    assert np.array_equal(seen[0],np.rot90(image,1)) and np.array_equal(seen[1],np.rot90(image,3))
    assert fuse(Prediction(result,reliable=reliable,diagnostics=detail),Measurement(status='PASS'),threshold)==expected
    candidate=next(b for b in result if b.class_id==1)
    assert candidate.confidence==(min(scores) if expected=='NG' else .3)
    if expected=='NG':assert detail['rotation_review']['confirmed'][0]['original_confidence']==.3


def test_missing_one_direction_does_not_confirm_or_add_box():
    image=gear((0,));bs,reliable,d=constrain(image,[Box(0,80,80,320,320,.99)])
    calls=[]
    def detector(rotated):
        calls.append(1)
        return [Box(0,80,80,320,320,.99)]+([Box(1,180,70,220,110,.9)] if len(calls)==1 else [])
    result,detail=verify_rotations(image,bs,reliable,d,detector,.4)
    assert len(result)==2 and next(b for b in result if b.class_id==1).confidence is None
    assert not detail['rotation_review']['confirmed']
    assert fuse(Prediction(result,reliable=reliable,diagnostics=detail),Measurement(status='PASS'))=='REVIEW'


@pytest.mark.parametrize('intact,reliable',[(True,True),(False,False)])
def test_no_valid_gap_or_unknown_cannot_trigger_rotation_confirmation(intact,reliable):
    image=gear(() if intact else (0,));bs,_,d=constrain(image,[Box(0,80,80,320,320,.99)])
    def unexpected(_):raise AssertionError('Cannot seek confirmations without reliable same-frame gap')
    result,detail=verify_rotations(image,bs,reliable,d,unexpected,.4)
    assert result==bs and detail==d
