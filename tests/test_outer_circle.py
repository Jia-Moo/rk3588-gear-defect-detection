"""外包圆和平均圆具有不同定义，不用打印标称尺寸修正任何几何量。"""
from pathlib import Path
import numpy as np
import pytest
from app.common.io import read_image
from app.calibration.service import Calibration
from app.measurement import diameter as d
from app.dataset.synthetic import gear_image


@pytest.mark.parametrize('fixture',['exposure_boundary/bright.png','exposure_boundary/dim.png',
                                   'corner_background/frame.png','illuminated_background/frame.png'])
def test_outer_circle_encloses_same_verified_points_as_span(fixture,monkeypatch):
    points=[];original=d._maximum_tip_span
    def capture(current):
        points.append(current.copy())
        return original(current)
    monkeypatch.setattr(d,'_maximum_tip_span',capture)
    image=read_image(Path(__file__).parent/'fixtures'/fixture)
    result=d.measure(image,Calibration(mm_per_pixel=.25),diameter_mode='max_span')
    assert result.diameter_px is not None,result.reason
    assert np.max(np.linalg.norm(points[0]-result.enclosing_center,axis=1))<=result.enclosing_diameter_px/2+1e-4
    assert result.enclosing_diameter_px>=result.maximum_span_px-1e-4
    assert result.enclosing_diameter_px-result.maximum_span_px<1.5
    assert result.preview_circle()==(result.enclosing_center,result.enclosing_diameter_px,'可信齿顶外包圆')
    assert result.diameter_px==result.maximum_span_px
    assert result.enclosing_diameter_mm==result.enclosing_diameter_px*.25
    assert result.quality['fit_inlier_fraction']>=.55 and result.quality['angular_sectors']>=9


def test_outer_circle_is_independent_of_nominal_and_does_not_replace_average_measurement():
    image=gear_image(diameter=240,size=440);cal=Calibration(mm_per_pixel=.25)
    a=d.measure(image,cal,nominal=55,diameter_mode='max_span')
    b=d.measure(image,cal,nominal=95,diameter_mode='max_span')
    c=d.measure(image,cal,diameter_mode='fitted_circle')
    assert a.enclosing_center==b.enclosing_center==c.enclosing_center
    assert a.enclosing_diameter_px==b.enclosing_diameter_px==c.enclosing_diameter_px
    assert c.diameter_px==a.fitted_diameter_px==c.fitted_diameter_px
    assert c.preview_circle()==(c.center,c.fitted_diameter_px,'平均拟合圆')
    assert abs(a.enclosing_diameter_mm-60)<.5  # 输入尺寸决定结果，不能被55或95拉动。


def test_invalid_contour_does_not_get_a_circle_or_use_last_frame():
    assert d.measure(gear_image()).enclosing_diameter_px is not None
    invalid=d.measure(np.zeros((440,440,3),np.uint8),diameter_mode='max_span')
    assert invalid.diameter_px is None and invalid.enclosing_diameter_px is None
    assert invalid.preview_circle()[0] is None
