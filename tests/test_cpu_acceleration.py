from pathlib import Path
import cv2
import numpy as np
import pytest
from dataclasses import asdict
from app.common.io import read_image
from app.measurement import numeric_kernels
from app.measurement.diameter import ForegroundFrame,measure
from app.calibration.service import Calibration
from app.calibration.plane import gray_percentile95
from app.calibration.plane import needs_low_light_assist


@pytest.mark.parametrize('size',[1,2,3,20,21,54,101,2000])
def test_count_based_low_light_decision_keeps_exact_percentile_threshold(size):
    rng=np.random.default_rng(size)
    examples=[rng.integers(0,256,(1,size),dtype=np.uint8),np.full((1,size),85,np.uint8)]
    for bright in [85,86,104,105,255]:
        a=np.full(size,bright,np.uint8);a[:int(np.ceil(.95*(size-1)))]=84;examples.append(a.reshape(1,-1))
    for gray in examples:
        assert needs_low_light_assist(gray)==(float(np.percentile(gray,95))<85)


@pytest.mark.parametrize('fixture',['corner_background/frame.png','illuminated_background/frame.png',
    'exposure_boundary/bright.png','exposure_boundary/dim.png','exposure_boundary/dim_later.png'])
def test_analytic_ransac_preserves_inlier_selection_and_final_measurement(fixture,monkeypatch):
    from app.measurement import diameter
    image=read_image(Path(__file__).parent/'fixtures'/fixture)
    optimized=measure(image)
    def reference(samples):
        values=[diameter.fit_circle(s) for s in samples]
        return np.asarray([v[0] for v in values]),np.asarray([v[1] for v in values])
    monkeypatch.setattr(diameter,'_sample_circles',reference)
    assert asdict(optimized)==asdict(measure(image))


@pytest.mark.parametrize('fixture',['corner_background/frame.png','illuminated_background/frame.png',
    'exposure_boundary/bright.png','exposure_boundary/dim.png','exposure_boundary/dim_later.png'])
def test_fused_cpu_math_preserves_segmentation_and_measurement(fixture,monkeypatch):
    if numeric_kernels.signals is None:pytest.skip('Optional native CPU acceleration not installed')
    image=read_image(Path(__file__).parent/'fixtures'/fixture)
    optimized=ForegroundFrame.build(image);optimized_measure=measure(image,foreground_frame=optimized)
    with monkeypatch.context() as change:
        change.setattr(numeric_kernels,'signals',None)
        reference=ForegroundFrame.build(image);reference_measure=measure(image,foreground_frame=reference)
    assert optimized.error==reference.error
    assert np.array_equal(optimized.mask,reference.mask)
    assert np.array_equal(optimized.contour,reference.contour)
    assert optimized.quality==reference.quality
    assert asdict(optimized_measure)==asdict(reference_measure)


def test_cached_maps_preserve_current_pixels_and_follow_changed_intrinsics():
    rng=np.random.default_rng(32);image=rng.integers(0,256,(480,640,3),dtype=np.uint8)
    k=np.array([[650.,0,320],[0,660,240],[0,0,1.]])
    distortion=[-.18,.035,.001,-.001,0]
    cal=Calibration(camera_matrix=k.tolist(),distortion=distortion,image_size=[640,480])
    expected=cv2.undistort(image,k,np.array(distortion));assert np.array_equal(cal.correct(image),expected)
    changed=image.copy();changed[:]=40
    assert np.array_equal(cal.correct(changed),cv2.undistort(changed,k,np.array(distortion)))
    cal.camera_matrix[0][0]=720.;k[0,0]=720.
    assert np.array_equal(cal.correct(image),cv2.undistort(image,k,np.array(distortion)))
    with pytest.raises(ValueError):cal.correct(image[:100])


@pytest.mark.parametrize('size',[1,2,3,20,21,54,101,2000])
def test_histogram_percentile_keeps_numpy_interpolation(size):
    rng=np.random.default_rng(size)
    for image in [rng.integers(0,256,(1,size),dtype=np.uint8),np.full((1,size),85,np.uint8),
                  np.where(np.arange(size)<int(size*.95),60,110).astype(np.uint8).reshape(1,-1)]:
        assert gray_percentile95(image)==float(np.percentile(image,95))
