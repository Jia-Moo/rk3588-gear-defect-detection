"""ChArUco 多视角内参标定，不以单张平面图代替镜头标定。"""
from pathlib import Path
import cv2
import numpy as np
from app.common.io import read_image
from app.calibration.service import Calibration
from app.calibration.targets import TargetSpec


def _usable_fit(fit, size):
    rms, matrix, distortion, _, _ = fit
    return (np.isfinite(rms) and np.isfinite(matrix).all() and np.isfinite(distortion).all()
            and min(matrix[0, 0], matrix[1, 1]) >= min(size)*.15
            and max(matrix[0, 0], matrix[1, 1]) <= max(size)*10)


def _solve_camera(objects, images, size, progress=None):
    """默认初始化失败时，以多个焦距初值求解同一组观测，不删照片或降低门槛。"""
    fits = []
    try:
        fit = cv2.calibrateCamera(objects, images, size, None, None)
        if _usable_fit(fit, size):
            fits.append(fit)
            if fit[0] <= 1.:
                return fit
    except cv2.error:
        pass
    if progress:
        initial = f"{fits[0][0]:.3f}px" if fits else "无有效解"
        progress(f"默认初始化结果 {initial}；尝试多个初值重新求解，保留全部照片，验收线仍为 1px。")
    width, height = size
    for factor in (.5, 1., 2.):
        focal = max(size)*factor
        matrix = np.array([[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]])
        try:
            fit = cv2.calibrateCamera(objects, images, size, matrix, np.zeros(5),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS,
                criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 150, 1e-9))
            if _usable_fit(fit, size):
                fits.append(fit)
                if progress:
                    progress(f"初始焦距 {focal:g}px → 重投影 RMS={fit[0]:.3f}px")
        except cv2.error:
            continue
    if not fits:
        raise ValueError("无法求得有效镜头参数；请检查板面、角点覆盖和视角变化")
    return min(fits, key=lambda fit: fit[0])


def calibrate_charuco(paths, spec: TargetSpec, scale_xy=(1., 1.), progress=None):
    scale_xy = np.asarray(scale_xy, np.float64)
    if scale_xy.shape != (2,) or not np.isfinite(scale_xy).all() or np.any(scale_xy <= 0):
        raise ValueError("打印实测比例无效")
    board = spec.charuco()
    detector = cv2.aruco.CharucoDetector(board)
    objects, images, used_paths, size = [], [], [], None
    for index, path in enumerate(paths):
        image = read_image(path)
        current_size = image.shape[1::-1]
        if size is not None and current_size != size:
            raise ValueError("标定照片分辨率不一致")
        size = current_size
        corners, ids, _, _ = detector.detectBoard(image)
        if ids is None or len(ids) < 12:
            if progress:
                progress(f"跳过 {Path(path).name}：本纸型有效 ChArUco 角点不足 12")
            continue
        obj, pts = board.matchImagePoints(corners, ids)
        obj = obj.astype(np.float32).reshape(-1, 3)
        obj[:, :2] *= scale_xy
        pts = pts.reshape(-1, 2)
        if cv2.contourArea(cv2.convexHull(pts)) < size[0]*size[1]*.015:
            continue
        objects.append(obj)
        images.append(pts.astype(np.float32))
        used_paths.append(Path(path))
        if progress:
            progress(f"读取 {index+1}/{len(paths)} · {len(ids)} 个角点")
    if len(objects) < 12:
        raise ValueError(f"有效照片仅 {len(objects)} 张；需要至少 12 张不同位置和倾角的清晰照片，建议采集 20 张")
    all_points = np.concatenate(images)
    span = np.ptp(all_points, axis=0)/np.asarray(size)
    if np.min(span) < .55:
        raise ValueError("角点覆盖不足：请让标定板覆盖画面中心、四周和边缘，再补拍")
    rms, matrix, distortion, rvecs, tvecs = _solve_camera(objects, images, size, progress)
    errors = [float(np.sqrt(np.mean(np.sum((cv2.projectPoints(o, r, t, matrix, distortion)[0].reshape(-1, 2)-p)**2, axis=1))))
              for o, p, r, t in zip(objects, images, rvecs, tvecs)]
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all() or rms > 1.:
        if progress:
            for index in np.argsort(errors)[-3:][::-1]:
                progress(f"较大误差照片：{used_paths[index].name} · {errors[index]:.3f}px（未自动删除）")
        raise ValueError(f"重投影 RMS={rms:.3f}px，标定未通过（要求 ≤1px）；请检查模糊、板面平整和打印尺寸")
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rvecs])
    angles = np.degrees(np.arccos(np.clip(normals @ normals.T, -1., 1.)))
    if np.max(angles) < 10:
        raise ValueError("标定板姿态变化不足，请增加前后、左右倾斜视角，重复固定画面不能代替多视角标定")
    if min(matrix[0, 0], matrix[1, 1]) < min(size)*.15 or max(matrix[0, 0], matrix[1, 1]) > max(size)*10:
        raise ValueError("估计焦距异常，标定几何可能退化，请重新采集多视角图像")
    return Calibration(image_size=list(size), camera_matrix=matrix.tolist(), distortion=distortion.tolist(),
        rms=float(rms), method="charuco", target_id=spec.board_id, print_scale_xy=scale_xy.tolist(),
        view_errors_px=errors, accepted_views=len(objects),
        reference_note="ChArUco 内参已标定；毫米测量还需识别当前测量底板并确认高度")
