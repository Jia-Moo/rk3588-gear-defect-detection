"""已知几何投影的基础逻辑测试，不能代替真实纸张与齿轮计量验收。"""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from app.calibration.targets import TARGETS, render_measurement_board, dictionary
from app.calibration.service import Calibration
from app.calibration.plane import PlaneEstimator, PlaneOptions
from app.calibration.charuco import calibrate_charuco, _solve_camera
from app.measurement.diameter import measure_on_board
from app.common.io import write_image_new, read_image


def scene(paper="A4", height=0., angles=(8, -5, 3), distortion=False, visible=None, distance=None):
    """将标记平面与实体齿顶平面分别投影，再组合为模拟相机原始帧。"""
    spec = TARGETS[paper]
    ppm = 4
    board = render_measurement_board(spec, ppm)
    if visible is not None:
        for uid, points in spec.marker_points().items():
            if uid not in visible:
                x1, y1 = np.floor(points[0, :2]*ppm-3).astype(int)
                x2, y2 = np.ceil(points[2, :2]*ppm+3).astype(int)
                board[y1:y2, x1:x2] = 255
    width, image_height = 1920, 1440
    focal = 3000. if distance is None else 2300.
    distance = distance or 600.*spec.width_mm/297
    K = np.array([[focal, 0, width/2], [0, focal, image_height/2], [0, 0, 1]], float)
    rotation = cv2.Rodrigues(np.radians(np.asarray(angles, float)))[0]
    tvec = np.array([0., 0., distance])-rotation @ np.array([spec.width_mm/2, spec.height_mm/2, 0.])
    H = K @ np.column_stack((rotation[:, 0], rotation[:, 1], tvec)) @ np.diag([1/ppm, 1/ppm, 1])
    image = cv2.warpPerspective(board, H, (width, image_height), borderValue=(255, 255, 255))
    a = np.linspace(0, 2*np.pi, 320, endpoint=False)
    phase = a/(2*np.pi)*20 % 1
    radii = np.where((phase > .25) & (phase < .75), 30., 25.5)
    points = np.column_stack((spec.width_mm/2+radii*np.cos(a), spec.height_mm/2+radii*np.sin(a), np.full(len(a), -height)))
    projected = cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], tvec, K, None)[0].reshape(-1, 2)
    cv2.fillPoly(image, [np.round(projected).astype(np.int32)], (105, 105, 105))
    D = np.array([-.12, .025, .0008, -.0004, 0.]) if distortion else np.zeros(5)
    if distortion:
        yy, xx = np.mgrid[0:image_height, 0:width].astype(np.float32)
        raw_points = np.stack((xx, yy), axis=-1).reshape(-1, 1, 2)
        undistorted = cv2.undistortPoints(raw_points, K, D, P=K).reshape(image_height, width, 2)
        image = cv2.remap(image, undistorted[:, :, 0], undistorted[:, :, 1], cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    cv2.putText(image, "SYNTHETIC TEST DATA", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 180), 2)
    return image, Calibration(camera_matrix=K.tolist(), distortion=D.tolist(), image_size=[width, image_height],
                              rms=0., method="SYNTHETIC TEST ONLY", camera_id="synthetic-board")


@pytest.mark.parametrize("paper", ["A4", "A3", "A2"])
def test_all_standard_paper_ids_and_geometry(paper):
    spec = TARGETS[paper]
    detector = cv2.aruco.ArucoDetector(dictionary())
    image = render_measurement_board(spec, 4)
    _, ids, _ = detector.detectMarkers(image)
    assert set(ids.ravel()) == set(spec.measurement_ids)
    charuco = spec.charuco()
    corners, ids, _, _ = cv2.aruco.CharucoDetector(charuco).detectBoard(charuco.generateImage((1400, 980)))
    assert len(ids) == 54


@pytest.mark.parametrize("paper", ["A4", "A3", "A2"])
def test_perspective_plane_and_diameter(paper):
    image, cal = scene(paper)
    plane = PlaneEstimator().process(image, cal, PlaneOptions(paper=paper, print_confirmed=True, plane_mode="coplanar"))
    assert plane.valid, plane.reason
    measured = measure_on_board(plane)
    assert measured.status == "PASS", measured.reason
    assert abs(measured.diameter_mm-60) < .3
    assert measured.coordinate_space == "rectified_board_roi"
    assert len(plane.details["marker_ids"]) == 8


def test_known_radial_distortion_is_corrected():
    image, cal = scene(distortion=True)
    plane = PlaneEstimator().process(image, cal, PlaneOptions(print_confirmed=True, plane_mode="coplanar"))
    assert plane.valid, plane.reason
    assert abs(measure_on_board(plane).diameter_mm-60) < .3


def test_height_compensation_not_paper_plane_scale():
    image, cal = scene(height=5., distance=450., angles=(0, 0, 0))
    estimator = PlaneEstimator()
    flat = estimator.process(image, cal, PlaneOptions(print_confirmed=True, plane_mode="coplanar"))
    compensated = estimator.process(image, cal, PlaneOptions(print_confirmed=True, plane_mode="height_compensated", height_mm=5.))
    assert flat.valid and compensated.valid
    flat_d = measure_on_board(flat).diameter_mm
    actual_d = measure_on_board(compensated).diameter_mm
    assert flat_d-60 > .5
    assert abs(actual_d-60) < .25
    assert abs(actual_d-60) < abs(flat_d-60)


@pytest.mark.parametrize("options,reason", [
    (PlaneOptions(plane_mode="coplanar"), "打印"),
    (PlaneOptions(print_confirmed=True), "测量平面"),
    (PlaneOptions(paper="A3", print_confirmed=True, plane_mode="coplanar"), "纸型"),
    (PlaneOptions(print_confirmed=True, plane_mode="height_compensated", height_mm=0), "高度"),
])
def test_unconfirmed_or_wrong_reference_never_passes(options, reason):
    image, cal = scene()
    plane = PlaneEstimator().process(image, cal, options)
    assert not plane.valid and reason in plane.reason
    assert measure_on_board(plane).diameter_mm is None
    assert measure_on_board(plane).status == "MEASUREMENT UNAVAILABLE"


def test_marker_coverage_and_missing_lens_guards():
    options = PlaneOptions(print_confirmed=True, plane_mode="coplanar")
    image, cal = scene(visible=[100, 101, 102, 103])
    plane = PlaneEstimator().process(image, cal, options)
    assert not plane.valid and "包围" in plane.reason
    image, cal = scene(visible=[100, 101, 102])
    assert not PlaneEstimator().process(image, cal, options).valid
    image, cal = scene()
    cal.camera_matrix = None
    assert "内参" in PlaneEstimator().process(image, cal, options).reason


def test_missing_plane_context_cannot_reuse_fixed_scale():
    result = measure_on_board(None)
    assert result.diameter_mm is None
    assert result.status == "MEASUREMENT UNAVAILABLE"
    assert "禁止回退" in result.reason


def test_calibration_rejects_identical_views(tmp_path):
    spec = TARGETS["A4"]
    path = tmp_path / "fixed.png"
    image = cv2.copyMakeBorder(spec.charuco().generateImage((1000, 700)), 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    write_image_new(path, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    with pytest.raises(ValueError):
        calibrate_charuco([path]*12, spec)


def test_charuco_recovers_known_intrinsics_from_views(tmp_path):
    spec = TARGETS["A4"]
    board = spec.charuco().generateImage((1000, 700))
    K = np.array([[1100., 0, 640.], [0, 1100., 480.], [0, 0, 1.]])
    paths = []
    for i in range(16):
        angles = np.radians([(-1 if i % 2 else 1)*(12+i % 4*4), (i % 4-1.5)*10, (i % 3-1)*8])
        R = cv2.Rodrigues(angles)[0]
        center = np.array([(i % 4-1.5)*30, (i//4-1.5)*24, 440.+(i % 3)*25])
        t = center-R @ np.array([125., 87.5, 0.])
        H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ np.diag([.25, .25, 1.])
        view = cv2.warpPerspective(board, H, (1280, 960), borderValue=255)
        path = tmp_path / f"view_{i}.png"
        write_image_new(path, cv2.cvtColor(view, cv2.COLOR_GRAY2BGR))
        paths.append(path)
    calibrated = calibrate_charuco(paths, spec)
    assert calibrated.accepted_views >= 12
    assert calibrated.rms < 1
    actual = np.asarray(calibrated.camera_matrix)
    assert abs(actual[0, 0]-1100) < 35
    assert abs(actual[1, 1]-1100) < 35


@pytest.mark.parametrize("noise_px", [.1, 4.])
def test_strong_distortion_with_mostly_flat_views(noise_px):
    """大畸变、偏中心且多数近正视时，默认初值可落入错误解；不得靠删点过关。"""
    poses = [
        (-4, 4, -6, -44, 45, 386), (-3, 5, 40, 125, 17, 377),
        (-4, 4, 4, 217, 49, 369), (-4, 4, 4, 200, -70, 379),
        (-5, 2, -44, 50, -35, 386), (-6, 1, -82, -81, 12, 391),
        (-6, -1, -113, -9, -27, 389), (-7, -1, -108, -144, -8, 397),
        (-6, -6, -181, -193, 64, 396), (-7, -6, -173, -217, -64, 406),
        (-6, -6, -174, -108, -44, 397), (4, 7, 163, 9, -3, 386),
        (-6, -3, -141, 46, 9, 383), (-27, -7, -174, -12, 0, 350),
        (-11, 35, -166, -22, 2, 335), (-4, -34, -170, -25, 22, 346),
        (39, -5, -172, -12, 13, 302), (-6, -6, -176, -24, 16, 384),
    ]
    obj = TARGETS["A4"].charuco().getChessboardCorners()
    matrix = np.array([[1350., 0., 960.], [0., 1350., 540.], [0., 0., 1.]])
    distortion = np.array([-.44, .23, -.0003, -.0005, -.07])
    rng = np.random.default_rng(29)
    objects, images = [], []
    for pose in poses:
        rvec = np.radians(pose[:3])
        rotation = cv2.Rodrigues(rvec)[0]
        tvec = np.array(pose[3:])-rotation @ np.array([125., 87.5, 0.])
        points = cv2.projectPoints(obj, rvec, tvec, matrix, distortion)[0].astype(np.float32)
        points += rng.normal(0, noise_px, points.shape).astype(np.float32)
        objects.append(obj)
        images.append(points)
    rms, actual, _, rvecs, _ = _solve_camera(objects, images, (1920, 1080))
    assert len(rvecs) == len(poses)
    if noise_px == .1:
        assert rms < .3
        assert np.max(np.abs(actual-matrix)) < 5
    else:
        assert rms > 1., "不一致观测不能通过修改初值伪装成低误差标定"


def test_gui_camera_pipeline_board_loss_and_original_safety(qtbot, tmp_path):
    from app.gui.window import MainWindow
    from app.camera.sources import ImageSequenceSource
    image, cal = scene()
    image_path = tmp_path / "board.png"
    blank_path = tmp_path / "blank.png"
    write_image_new(image_path, image)
    write_image_new(blank_path, np.full_like(image, 255))
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    notices = []
    window.notify = notices.append
    window.show()
    window.calibration = cal
    window.navigation.setCurrentRow(10)
    window.capture.start_source(ImageSequenceSource([image_path]), "synthetic-board", "SYNTHETIC TEST DATA")
    qtbot.waitUntil(lambda: window.latest is not None, timeout=5000)
    window.fiducial.bind_current()
    window.fiducial.print_confirmed.setChecked(True)
    window.fiducial.mode.setCurrentIndex(1)
    window.fiducial.enabled.setChecked(True)
    qtbot.waitUntil(lambda: window.fiducial.last is not None and window.fiducial.last[1].valid, timeout=15000)
    assert abs(window.fiducial.last[2].diameter_mm-60) < .3
    assert "UNKNOWN" in window.detection.state.text()
    window.capture.identity.suffix.setText("D1")
    assert window.capture.take()["pending"]
    qtbot.waitUntil(lambda: window.capture.saved == 1, timeout=6000)
    region_capture = window.last_capture
    assert np.array_equal(read_image(region_capture["raw_image_path"]), image)
    assert region_capture["image_space"] == "rectified_board_roi"
    expected = PlaneEstimator().process(image, cal, window.fiducial.options())
    assert np.array_equal(read_image(region_capture["image_path"]), expected.rectified)
    # 使用测试目录保存记录，验证对象数据而不制造真实相机精度结论。
    last = window.fiducial.last
    window.store.add_record({"工件编号": "SYNTH-BOARD", "尺寸判定": last[2].status,
        "外径测量值": last[2].diameter_mm, "标记校正": last[1].details, "综合判定": "UNKNOWN"})
    assert window.store.records()[0]["标记校正"]["board_id"] == "gearvision-a4-v1"
    window.capture.start_source(ImageSequenceSource([blank_path]), "synthetic-board", "SYNTHETIC TEST DATA")
    qtbot.waitUntil(lambda: window.latest is not None, timeout=5000)
    assert window.effective_calibration().camera_matrix is None
    window.fiducial.bind_current()
    qtbot.waitUntil(lambda: window.fiducial.last is not None and not window.fiducial.last[1].valid, timeout=15000)
    assert window.fiducial.last[2].diameter_mm is None
    assert window.fiducial.last[2].status == "MEASUREMENT UNAVAILABLE"
    assert "标记" in window.fiducial.last[1].reason
    assert not notices
    assert window.close()


def test_capture_preview_does_not_alternate_raw_and_corrected_frames(qtbot, tmp_path, monkeypatch):
    """异步校正期间不能由新到的原始帧覆盖预览，关闭校正后应恢复原图。"""
    from app.gui.window import MainWindow
    from app.camera.sources import ImageSequenceSource

    image, cal = scene(distortion=True)
    path = tmp_path / "distorted_board.png"
    write_image_new(path, image)
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    window.calibration = cal
    window.show()
    try:
        window.capture.start_source(ImageSequenceSource([path]), "synthetic-board", "SYNTHETIC TEST DATA")
        qtbot.waitUntil(lambda: window.latest is not None, timeout=5000)
        window.fiducial.bind_current()
        window.fiducial.print_confirmed.setChecked(True)
        window.fiducial.mode.setCurrentIndex(1)

        raw_displays = []
        display = window.capture.preview.display

        def track_preview(frame):
            raw_displays.append(np.array_equal(frame, image))
            display(frame)

        monkeypatch.setattr(window.capture.preview, "display", track_preview)
        window.fiducial.enabled.setChecked(True)
        qtbot.waitUntil(lambda: window.fiducial.last is not None and window.fiducial.last[1].valid, timeout=15000)
        qtbot.waitUntil(lambda: len(raw_displays) >= 3, timeout=15000)
        assert not any(raw_displays), "校正预览被原始相机帧覆盖，造成视角交替闪烁"
        assert np.array_equal(window.latest, image), "预览校正不得改变采集原图"

        late_result = window.fiducial.last
        window.fiducial.enabled.setChecked(False)
        raw_displays.clear()
        qtbot.waitUntil(lambda: any(raw_displays), timeout=5000)
        assert all(raw_displays)
        count = len(raw_displays)
        raw, plane, _, metadata = late_result
        window.fiducial.on_result(raw, plane, metadata)
        assert len(raw_displays) == count, "关闭校正后，迟到的校正结果不得覆盖原始预览"
    finally:
        assert window.close()


@pytest.mark.parametrize('brightness',[.55,1.,1.15])
def test_half_scale_proposal_keeps_full_resolution_corners_and_roi(brightness):
    image,cal=scene()
    image=np.clip(image.astype(np.float32)*brightness,0,255).astype(np.uint8)
    options=PlaneOptions(print_confirmed=True,plane_mode='coplanar')
    reference=PlaneEstimator().process(image,cal,options)
    optimized=PlaneEstimator(proposal_scale=.5).process(image,cal,options)
    assert reference.valid==optimized.valid
    assert reference.valid,reference.reason
    assert np.array_equal(reference.rectified,optimized.rectified)
    np.testing.assert_allclose(reference.details['image_to_roi'],optimized.details['image_to_roi'],rtol=0,atol=1e-12)


def test_plane_backpressure_preserves_capture_and_only_submits_new_frame():
    from app.calibration.worker import PlaneWorker
    worker=PlaneWorker();worker.processing.set()
    old=np.zeros((16,16,3),np.uint8)
    worker.submit(old,None,None,{'one_plane_at_a_time':True})
    assert worker.frames.empty()
    worker.submit(old,None,None,{'one_plane_at_a_time':True,'capture_token':'same-frame-capture'})
    assert worker.captures.get_nowait()[3]['capture_token']=='same-frame-capture'
    worker.acknowledge();new=np.full_like(old,123)
    worker.submit(new,None,None,{'one_plane_at_a_time':True})
    assert np.array_equal(worker.frames.get_nowait()[0],new)


def test_failed_calibration_preserves_independent_raw_overlay():
    image=np.full((40,60,3),123,np.uint8)
    result=PlaneEstimator().process(image,Calibration(),PlaneOptions())
    assert not result.valid and np.array_equal(result.overlay,image)
    result.overlay[0,0]=0
    assert np.all(image==123)


def test_deferred_overlay_matches_eager_and_stays_bound_to_its_frame():
    image,cal=scene();options=PlaneOptions(print_confirmed=True,plane_mode='coplanar')
    estimator=PlaneEstimator(proposal_scale=.5)
    eager=estimator.process(image,cal,options)
    deferred=estimator.process(image,cal,options,render_overlay=False)
    assert deferred.valid and deferred.overlay is None
    assert np.array_equal(eager.rectified,deferred.rectified)
    image[:]=20;cal.camera_matrix[0][0]*=1.1
    assert np.array_equal(eager.overlay,deferred.ensure_overlay())
    assert deferred.ensure_overlay() is deferred.overlay
    missing=np.full((40,60,3),75,np.uint8)
    failure=estimator.process(missing,Calibration(),options,render_overlay=False)
    missing[:]=200
    assert np.all(failure.ensure_overlay()==75)


def test_board_loss_clears_region_and_invalidates_measurement(qtbot, tmp_path, monkeypatch):
    """校正失败清除旧识别区，不能将旧图当作当前输入。"""
    import time
    from types import SimpleNamespace
    from app.gui.window import MainWindow
    from app.calibration.plane import PlaneResult

    image, cal = scene()
    plane = PlaneEstimator().process(image, cal, PlaneOptions(print_confirmed=True, plane_mode="coplanar"))
    assert plane.valid
    window = MainWindow(tmp_path / "data", auto_probe=False)
    qtbot.addWidget(window)
    window.show()
    window.calibration = cal
    window.latest = image
    window.capture.worker = SimpleNamespace(stream_id="preview-test", isRunning=lambda: True)
    window.navigation.setCurrentRow(10)
    f = window.fiducial
    f.enabled.setChecked(True)
    metadata = {"stream_id": "preview-test", "fiducial_generation": f.generation,
        "monotonic": time.perf_counter(), "nominal": 60., "tolerance": .5}
    try:
        f.on_result(image, plane, metadata)
        assert f.last[2].diameter_mm is not None
        missing = PlaneResult(reason="测试：本帧标记角点不可靠", overlay=image.copy())
        f.on_result(image, missing, {**metadata, "monotonic": time.perf_counter()})
        assert f.rectified_preview.image_pixmap is not None
        assert "无法校正" in f.rectified_preview.notice.text()
        assert window.detection.preview.image_pixmap is not None
        assert f.last[1] is missing
        assert f.last[1].rectified is None
        assert f.last[2].diameter_mm is None
        assert f.last[2].status == "MEASUREMENT UNAVAILABLE"
        # 新的有效帧恢复后，取消暂停标记；数值也是新帧重新测量的结果。
        f.on_result(image, plane, {**metadata, "monotonic": time.perf_counter()})
        assert not f.rectified_preview.notice.text()
        assert f.last[2].diameter_mm is not None
        from app.measurement.diameter import Measurement
        with monkeypatch.context() as patch:
            patch.setattr("app.gui.fiducial.measure_on_board", lambda *args: Measurement(reason="测试：齿顶圆拟合不稳定"))
            f.on_result(image, plane, {**metadata, "monotonic": time.perf_counter()})
            assert f.rectified_preview.image_pixmap is not None
            assert "当前帧外径不可用" in f.rectified_preview.notice.text()
            assert f.last[2].diameter_mm is None
        f.invalidate("测试：输入断流")
        assert f.last is None
        assert "输入断流" in f.rectified_preview.text()
    finally:
        window.capture.worker = None
        assert window.close()
