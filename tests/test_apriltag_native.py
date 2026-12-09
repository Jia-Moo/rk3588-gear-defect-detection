import cv2
import numpy as np
import pytest

from app.calibration.apriltag_native import ExactAprilTag
from app.calibration.targets import dictionary


@pytest.mark.parametrize('turns', range(4))
@pytest.mark.parametrize('uid', [0, 3, 11])
def test_native_decoder_preserves_dictionary_id_and_corner_rotation(turns, uid):
    params = cv2.aruco.DetectorParameters()
    codebook = dictionary()
    decoder = ExactAprilTag.__new__(ExactAprilTag)
    decoder.parameters, decoder.dictionary = params, codebook
    marker = cv2.aruco.generateImageMarker(codebook, uid, 160)
    image = np.full((210, 210), 255, np.uint8)
    image[25:185, 25:185] = np.rot90(marker, turns)
    corners = np.array([[25, 25], [184, 25], [184, 184], [25, 184]], np.float32)
    found = decoder._decode(image, corners)
    expected, ids, _ = cv2.aruco.ArucoDetector(codebook, params).detectMarkers(image)
    assert found[0] == int(ids[0, 0]) == uid
    assert np.array_equal(found[1], expected[0].reshape(4, 2))


def test_native_optional_is_disabled_without_explicit_opt_in(monkeypatch):
    monkeypatch.delenv('GEARVISION_NATIVE_APRILTAG', raising=False)
    assert ExactAprilTag.optional(cv2.aruco.DetectorParameters(), dictionary()) is None


@pytest.mark.parametrize('setting,value', [('aprilTagDeglitch', 1), ('detectInvertedMarker', True)])
def test_native_unsupported_settings_use_reference_detector(setting, value):
    decoder = ExactAprilTag.__new__(ExactAprilTag)
    decoder.parameters = cv2.aruco.DetectorParameters()
    setattr(decoder.parameters, setting, value)
    assert decoder.detect(np.zeros((100, 100), np.uint8), [[10, 10, 90, 90]], [0]) is None
    assert decoder.last_reason == 'unsupported_settings'
