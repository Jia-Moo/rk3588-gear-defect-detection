"""阴影与均匀暗光分别构造，避免把不同失效原因混在同一个测试里。"""
import cv2
import numpy as np
import pytest
from app.calibration.targets import TARGETS, dictionary, render_measurement_board
from app.calibration.plane import PlaneEstimator, PlaneOptions
from app.dataset.synthetic import gear_image
from app.measurement.diameter import measure
from app.gui.stability import CirclePreviewFilter
from test_fiducial import scene


@pytest.mark.parametrize("paper", ["A4", "A3", "A2"])
def test_black_board_keeps_eight_markers_and_clear_quiet_zones(paper):
    spec = TARGETS[paper]
    image = render_measurement_board(spec, 4, background="black")
    _, ids, _ = cv2.aruco.ArucoDetector(dictionary()).detectMarkers(image)
    assert set(ids.ravel()) == set(spec.measurement_ids)
    x, y, w, h = [round(v*4) for v in spec.roi]
    assert np.all(image[y:y+h, x:x+w] == 0)
    for points in spec.marker_points().values():
        x1, y1 = np.round(points[0, :2]*4).astype(int)
        x2, y2 = np.round(points[2, :2]*4).astype(int)
        assert np.all(image[y1-4:y2+4, x1-4:x1] == 255)


@pytest.mark.parametrize("black", [False, True])
def test_nonuniform_lighting_does_not_merge_background_band_into_gear(black):
    image = gear_image()
    if black:
        image = 255-image
    # 横跨整个背景的照明暗带，与噪声 / 暗光测试分开。
    yy = np.arange(image.shape[0])
    illumination = .45+.55/(1+np.exp(-(yy-285)/12))
    image = np.clip(image.astype(float)*illumination[:, None, None], 0, 255).astype(np.uint8)
    result = measure(image)
    assert result.diameter_px is not None, result.reason
    assert abs(result.diameter_px-400) < 2


def test_uniform_low_light_without_shadow_keeps_diameter_and_center():
    clean = gear_image(diameter=240, size=440)
    # 整个画面同样减暗，绝不添加暗带或投影。
    clean = np.where(clean > 180, 45., 32.).astype(np.float32)
    rng = np.random.default_rng(2026)
    measurements = []
    for _ in range(16):
        image = np.clip(clean+rng.normal(0, 4, clean.shape), 0, 255).astype(np.uint8)
        result = measure(image)
        assert result.diameter_px is not None, result.reason
        measurements.append([result.diameter_px, *result.center])
    values = np.asarray(measurements)
    assert abs(values[:, 0].mean()-240) < .5
    assert values[:, 0].std() < .2
    assert np.max(values[:, 1:].std(axis=0)) < .2


def test_dark_marker_localization_and_lost_board_never_reuses_transform():
    image, cal = scene()
    options = PlaneOptions(print_confirmed=True, plane_mode="coplanar")
    estimator = PlaneEstimator()
    rng = np.random.default_rng(16)
    centers = []
    for _ in range(6):
        dark = np.clip(image.astype(float)*.16+rng.normal(0, 1.5, image.shape), 0, 255).astype(np.uint8)
        plane = estimator.process(dark, cal, options)
        assert plane.valid, plane.reason
        assert plane.details["low_light_assist"]
        transform = np.asarray(plane.details["world_to_undistorted_image"])
        centers.append(cv2.perspectiveTransform(np.array([[[148.5, 105.]]]), transform)[0, 0])
    assert np.max(np.std(centers, axis=0)) < .3
    absent = estimator.process(np.full_like(image, 20), cal, options)
    assert not absent.valid
    assert absent.rectified is None


def test_noise_only_is_not_a_measured_object():
    rng = np.random.default_rng(29)
    noise = np.clip(18+rng.normal(0, 6, (440, 440, 3)), 0, 255).astype(np.uint8)
    assert measure(noise).diameter_px is None


@pytest.mark.parametrize("color", [(180, 70, 40), (45, 140, 45), (35, 50, 180), (40, 170, 180)])
def test_colored_gear_rejects_offset_cast_shadow_without_relaxing_circle_fit(color):
    image = gear_image(diameter=240, size=440)
    body = np.all(image == 110, axis=2).astype(np.uint8)
    image[:] = 235
    # 偏移投影改变明暗轮廓，但没有改变工件反射颜色的比例。
    shadow = cv2.warpAffine(body.astype(np.float32), np.float32([[1, 0, 12], [0, 1, 7]]), (440, 440))
    shadow = cv2.GaussianBlur(shadow, (15, 15), 0)
    image = (image.astype(float)*(1-.6*shadow[:, :, None])).astype(np.uint8)
    image[body > 0] = color
    yy = np.arange(440)
    illumination = .4+.6/(1+np.exp(-(yy-220)/10))
    image = np.clip(image.astype(float)*illumination[:, None, None], 0, 255).astype(np.uint8)
    result = measure(image)
    assert result.diameter_px is not None, result.reason
    assert result.quality["segmentation"] == "normalized_color"
    assert abs(result.diameter_px-240) < 2
    assert result.quality["fit_inlier_fraction"] >= .55
    assert result.quality["angular_sectors"] >= 9


def test_color_segmentation_does_not_hide_a_second_gray_object():
    image = gear_image(diameter=300, size=900)
    body = np.all(image == 110, axis=2)
    image[:] = 235
    image[body] = (180, 65, 40)
    cv2.circle(image, (140, 140), 90, (80, 80, 80), -1)
    result = measure(image)
    assert result.diameter_px is None
    assert "多个" in result.reason


def test_colored_surface_mark_is_not_mistaken_for_the_entire_gray_gear():
    image = gear_image()
    cv2.rectangle(image, (285, 285), (355, 355), (30, 30, 220), -1)
    result = measure(image)
    assert result.diameter_px is not None, result.reason
    assert result.quality["segmentation"] == "relative_brightness"
    assert abs(result.diameter_px-400) < 2


@pytest.mark.parametrize("diameter", [200, 240, 320])
def test_blue_cast_dark_paper_prefers_the_reliable_material_boundary(diameter):
    # 黑墨与浅色工件受到同一偏蓝光源照射，颜色比例接近但明暗分界清楚。
    # 色差不能仅凭全图峰值较大就覆盖更可靠的实体边界。
    body = np.all(gear_image(diameter=diameter, size=440) == 110, axis=2)
    rng = np.random.default_rng(29)
    image = np.empty((440, 440, 3), np.float32)
    image[:] = (60, 35, 10)
    image += rng.normal(0, 2, image.shape)
    image[body] = (250, 160, 70)
    result = measure(np.clip(image, 0, 255).astype(np.uint8), diameter_mode="max_span")
    assert result.diameter_px is not None, result.reason
    assert abs(result.fitted_diameter_px-diameter) < 1
    assert abs(result.diameter_px-diameter) < 2
    assert result.quality["foreground_signal_to_noise"] >= 4
    assert result.quality["fit_inlier_fraction"] >= .55
    assert result.quality["angular_sectors"] >= 9


def test_colored_ellipse_does_not_pass_as_a_gear_tip_circle():
    image = np.full((440, 440, 3), 235, np.uint8)
    cv2.ellipse(image, (220, 220), (130, 85), 20, 0, 360, (180, 65, 40), -1)
    assert measure(image).diameter_px is None


@pytest.mark.parametrize("diameter", [200, 240, 320])
def test_bright_material_keeps_geometry_across_exposure_levels(diameter):
    body = np.all(gear_image(diameter=diameter, size=440) == 110, axis=2)
    scene = np.empty((440, 440, 3), np.float32)
    scene[:] = (60, 35, 10)
    scene[body] = (250, 160, 70)
    spans = []
    for exposure_gain in (1., .5, .25, .125):
        rng = np.random.default_rng(29)
        image = np.clip(scene*exposure_gain+rng.normal(0, .5, scene.shape), 0, 255).astype(np.uint8)
        result = measure(image, diameter_mode="max_span")
        assert result.diameter_px is not None, result.reason
        assert abs(result.diameter_px-diameter) < 2
        assert abs(result.fitted_diameter_px-diameter) < .5
        assert result.quality["foreground_signal_to_noise"] >= 4
        assert result.quality["fit_inlier_fraction"] >= .55
        assert result.quality["angular_sectors"] >= 9
        spans.append(result.diameter_px)
    assert np.ptp(spans) < 1


def test_recorded_black_board_exposure_change_keeps_the_same_boundary():
    from pathlib import Path
    from app.common.io import read_image
    from app.calibration.service import Calibration
    fixture = Path(__file__).parent / "fixtures/exposure_boundary"
    values = []
    for name in ("bright.png", "dim.png", "dim_later.png"):
        result = measure(read_image(fixture / name), Calibration(mm_per_pixel=.25), diameter_mode="max_span")
        assert result.diameter_mm is not None, result.reason
        values.append(result.diameter_px)
        assert result.quality["foreground_signal_to_noise"] >= 4
        assert result.quality["fit_inlier_fraction"] >= .55
        assert result.quality["angular_sectors"] >= 9
    # 相同实体的边界不可因曝光后的通道争抢而扩张数个像素。
    assert np.ptp(values) < 2


@pytest.mark.parametrize("diameter", [200, 240, 320])
def test_caliper_span_is_geometric_and_independent_of_nominal(diameter):
    from app.calibration.service import Calibration
    image = gear_image(diameter=diameter, size=500)
    image[np.all(image == 110, axis=2)] = (180, 65, 40)
    cal = Calibration(mm_per_pixel=.25, image_size=[500, 500])
    measured = measure(image, cal, nominal=diameter/4, diameter_mode="max_span")
    changed_nominal = measure(image, cal, nominal=diameter/4+8, diameter_mode="max_span")
    assert measured.diameter_px is not None, measured.reason
    assert measured.diameter_method == "max_span"
    assert abs(measured.diameter_px-diameter) < 2
    assert measured.diameter_px == changed_nominal.diameter_px
    assert measured.fitted_diameter_px == changed_nominal.fitted_diameter_px
    start, end = measured.span_endpoints
    assert measured.diameter_px == pytest.approx(np.linalg.norm(np.asarray(start)-end))
    assert measured.quality["fit_inlier_fraction"] >= .55
    assert measured.quality["angular_sectors"] >= 9
    assert changed_nominal.status == "NG"


def test_preview_filter_resets_on_motion_invalid_frame_and_stream_change():
    preview = CirclePreviewFilter()
    context = ("stream-1", 1, "a4")
    original = (220., 220.)
    preview.update(original, 240., context, 1.)
    preview.update((220.5, 219.5), 241., context, 1.03)
    center, radius = preview.update((219.5, 220.5), 239., context, 1.06)
    assert center == original and radius == 120.
    # 真正移动工件时立即跟随，不把旧圈留在原位。
    center, _ = preview.update((240., 220.), 240., context, 1.09)
    assert center == (240., 220.)
    assert preview.update(None, None, context, 1.12) is None
    assert preview.update((221., 220.), 240., context, 1.15)[0] == (221., 220.)
    assert preview.update((220., 220.), 240., ("stream-2", 1, "a4"), 1.18)[0] == original
