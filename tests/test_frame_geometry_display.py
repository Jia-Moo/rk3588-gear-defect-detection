from pathlib import Path
import time
import cv2
import numpy as np
import pytest
from app.common.io import read_image
from app.common.types import Box,Prediction
from app.measurement.diameter import ForegroundFrame,measure,measure_on_board,Measurement
from app.inference.constraints import constrain
from app.calibration.plane import PlaneEstimator,PlaneResult
from test_region_pipeline import configured_window,close_window
from test_fiducial import scene
from app.calibration.plane import PlaneOptions
from app.calibration.targets import TARGETS


def test_same_frame_segmentation_is_computed_once_for_constraints_and_measurement(monkeypatch):
    import app.measurement.diameter as diameter
    from app.calibration.service import Calibration
    image=read_image(Path(__file__).parent/'fixtures/corner_background/frame.png')
    cal=Calibration(mm_per_pixel=.25)
    reference=measure(image,cal,diameter_mode='max_span')
    calls=[];original=diameter.foreground
    def counted(*args):calls.append(1);return original(*args)
    monkeypatch.setattr(diameter,'foreground',counted)
    frame=ForegroundFrame.build(image)
    def unexpected(*_):raise AssertionError('Repeated segmentation in constraints')
    monkeypatch.setattr('app.inference.constraints.foreground',unexpected)
    boxes,reliable,d=constrain(image,[Box(0,16,208,240,433,.99)],frame)
    actual=measure(image,cal,diameter_mode='max_span',foreground_frame=frame)
    assert calls==[1] and reliable
    assert actual==reference
    other=image.copy()
    assert measure(other,cal,foreground_frame=frame).diameter_px is None
    assert not constrain(other,[Box(0,16,208,240,433,.99)],frame)[1]


def test_failed_same_frame_segmentation_cannot_borrow_previous_success():
    image=np.zeros((200,200,3),np.uint8);frame=ForegroundFrame.build(image)
    assert frame.error
    result=measure(image,foreground_frame=frame)
    assert result.diameter_px is None and result.reason==frame.error


@pytest.mark.parametrize('paper',['A4','A3','A2'])
def test_current_frame_marker_proposals_preserve_full_resolution_geometry(paper):
    image,cal=scene(paper)
    options=PlaneOptions(paper=paper,print_confirmed=True,plane_mode='coplanar')
    before=PlaneEstimator(fast_markers=False).process(image,cal,options)
    after=PlaneEstimator().process(image,cal,options)
    assert before.valid and after.valid
    assert set(before.details['marker_ids'])==set(after.details['marker_ids'])==set(TARGETS[paper].measurement_ids)
    assert abs(measure_on_board(before).diameter_mm-measure_on_board(after).diameter_mm)<.02
    transform_before=np.asarray(before.details['world_to_undistorted_image'])
    transform_after=np.asarray(after.details['world_to_undistorted_image'])
    points=np.asarray(TARGETS[paper].marker_points()[TARGETS[paper].measurement_ids[0]][:,:2],float).reshape(-1,1,2)
    assert np.max(np.linalg.norm(cv2.perspectiveTransform(points,transform_before)-cv2.perspectiveTransform(points,transform_after),axis=2))<.1


def test_missing_marker_proposals_use_full_frame_and_lost_frame_clears_geometry():
    spec=TARGETS['A4'];image,cal=scene(visible=[spec.measurement_ids[i] for i in (0,2,3,5,7)])
    estimator=PlaneEstimator();options=PlaneOptions(print_confirmed=True,plane_mode='coplanar')
    result=estimator.process(image,cal,options)
    assert result.valid and result.details['marker_search']=='full_frame_apriltag'
    lost=estimator.process(np.full_like(image,255),cal,options)
    assert not lost.valid and lost.rectified is None


def test_detection_displays_current_circle_and_both_diameter_definitions(qtbot,tmp_path):
    window,raw,_=configured_window(qtbot,tmp_path)
    try:
        import json
        from app.common.performance import ResultTrace
        trace=tmp_path/'performance.jsonl';window.detection.trace=ResultTrace(trace)
        plane=PlaneEstimator().process(raw,window.calibration,window.fiducial.options())
        measured=measure_on_board(plane)
        assert measured.fitted_diameter_mm is not None
        image=plane.rectified;clean=image.copy()
        metadata={**window.metadata,'fiducial_generation':window.fiducial.generation,'fiducial_enabled':True,
            'image_space':'rectified_board_roi','monotonic':time.perf_counter(),'_raw':raw,
            'specimen_id':'TEST','timestamp':'TEST','nominal':60.,'defect_threshold':.4,'confidence':.25,'provenance':'SYNTHETIC TEST DATA'}
        prediction=Prediction([Box(0,50,50,280,280,.99)],diagnostics={'runtime':{'name':'TEST GPU'},'timings_ms':{'model':10,'foreground':20}})
        window.detection.on_result(image,prediction,measured,metadata)
        summary=window.detection.measurement_summary.text()
        assert f'{measured.diameter_mm:.3f}' in summary and f'{measured.preview_circle_mm():.3f}' in summary
        assert measured.preview_circle()[2]+'直径' in summary and '实际更新' in window.detection.performance.text()
        assert 'TEST GPU' in window.detection.performance.text()
        assert np.array_equal(image,clean)
        overlay=window.detection.last[1]
        assert np.count_nonzero((overlay[:,:,0]<20)&(overlay[:,:,1]>180)&(overlay[:,:,2]>180))>20
        window.detection.on_result(image,prediction,Measurement(reason='当前帧边界不可靠'),{**metadata,'monotonic':time.perf_counter()})
        assert '不可用' in window.detection.measurement_summary.text()
        assert f'{measured.diameter_mm:.3f}' not in window.detection.measurement_summary.text()
        window.detection.invalidate('本帧校正丢失')
        assert window.detection.preview.image_pixmap is not None and window.detection.last is None
        assert '当前帧不可靠' in window.detection.preview.notice.text()
        assert '校正丢失' in window.detection.measurement_summary.text()
        window.detection.on_result(image,prediction,measured,metadata)
        events=[json.loads(line) for line in trace.read_text(encoding='utf8').splitlines()]
        assert [e['event'] for e in events]==['result','result','invalid']
    finally:close_window(window)
