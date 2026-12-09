import cv2
import numpy as np
import pytest

from app.calibration import native_remap
from app.calibration.service import Calibration


def test_optional_remap_does_not_load_library_when_disabled(monkeypatch):
    monkeypatch.delenv('GEARVISION_NATIVE_REMAP',raising=False)
    def unexpected():raise AssertionError('disabled native library must not load')
    monkeypatch.setattr(native_remap,'_function',unexpected)
    assert native_remap.remap_current(np.zeros((10,10,3),np.uint8),None) is None


@pytest.mark.parametrize('failure',[None,-1])
def test_unavailable_or_failed_native_remap_preserves_current_frame_reference(monkeypatch,failure):
    monkeypatch.setenv('GEARVISION_NATIVE_REMAP','1')
    monkeypatch.setattr(native_remap,'_function',lambda:None if failure is None else lambda *args:failure)
    rng=np.random.default_rng(73)
    image=rng.integers(0,256,(48,64,3),dtype=np.uint8)
    matrix=np.array([[65.,0,32.],[0,66.,24.],[0,0,1.]])
    dist=np.array([-.18,.035,.001,-.001,0])
    cal=Calibration(image_size=[64,48],camera_matrix=matrix.tolist(),distortion=dist.tolist())
    assert np.array_equal(cal.correct(image),cv2.undistort(image,matrix,dist))
    image[:]=25
    assert np.array_equal(cal.correct(image),cv2.undistort(image,matrix,dist))


@pytest.mark.parametrize('image',[np.zeros((10,10),np.uint8),np.zeros((10,10,3),np.float32),np.zeros((10,20,3),np.uint8)[:,::2]])
def test_unsupported_image_uses_reference_without_calling_native(monkeypatch,image):
    monkeypatch.setenv('GEARVISION_NATIVE_REMAP','1')
    def unexpected():raise AssertionError('unsupported image must not reach native code')
    monkeypatch.setattr(native_remap,'_function',unexpected)
    assert native_remap.remap_current(image,None) is None


def test_invalid_fixed_point_map_uses_reference(monkeypatch):
    monkeypatch.setenv('GEARVISION_NATIVE_REMAP','1')
    def unexpected():raise AssertionError('invalid map must not reach native code')
    monkeypatch.setattr(native_remap,'_function',unexpected)
    assert native_remap.remap_current(np.zeros((10,10,3),np.uint8),(np.zeros((10,10,2),np.float32),np.zeros((10,10),np.uint16))) is None
