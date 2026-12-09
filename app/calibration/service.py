from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import json
import cv2
import numpy as np
from app.common.io import write_json, read_image


@lru_cache(maxsize=2)
def _undistortion_maps(size,matrix,distortion):
    """只缓存由内参决定的坐标映射，始终重采样当前图像。"""
    camera=np.asarray(matrix,np.float64).reshape(3,3)
    maps=cv2.initUndistortRectifyMap(camera,np.asarray(distortion,np.float64),None,camera,size,cv2.CV_16SC2)
    for item in maps:item.setflags(write=False)
    return maps


@dataclass
class Calibration:
    mm_per_pixel: float | None = None
    image_size: list | None = None
    camera_matrix: list | None = None
    distortion: list | None = None
    rms: float | None = None
    reference_note: str = ""
    camera_id: str = ""
    lens_settings: dict | None = None
    method: str = "manual_or_chessboard"
    target_id: str = ""
    print_scale_xy: list | None = None
    view_errors_px: list | None = None
    accepted_views: int = 0
    camera_stream_id: str = ""
    camera_device_id: str = ""

    def correct(self, image):
        if self.image_size and list(image.shape[1::-1]) != self.image_size:
            raise ValueError("当前分辨率与标定不一致；请重新标定")
        if self.camera_matrix is not None:
            matrix=tuple(np.asarray(self.camera_matrix,np.float64).ravel())
            distortion=tuple(np.asarray(self.distortion,np.float64).ravel())
            maps=_undistortion_maps(tuple(image.shape[1::-1]),matrix,distortion)
            from app.calibration.native_remap import remap_current
            native=remap_current(image,maps)
            if native is not None:return native
            return cv2.remap(image,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        return image

    def save(self, path):
        write_json(path, asdict(self))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        cal = cls(**data)
        if (not isinstance(cal.camera_device_id, str) or not isinstance(cal.camera_id, str)
                or cal.lens_settings is not None and not isinstance(cal.lens_settings, dict)):
            raise ValueError("相机或镜头设置格式无效")
        if cal.rms is not None and (not np.isfinite(cal.rms) or cal.rms < 0):
            raise ValueError("标定误差无效")
        if cal.mm_per_pixel is not None and (not np.isfinite(cal.mm_per_pixel) or cal.mm_per_pixel <= 0):
            raise ValueError("标定比例无效")
        if cal.camera_matrix is not None:
            matrix = np.asarray(cal.camera_matrix, dtype=float)
            distortion = np.asarray(cal.distortion, dtype=float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.isclose(matrix[2, 2], 1)
                    or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()
                    or not cal.image_size or len(cal.image_size) != 2
                    or any(not isinstance(v, int) or v <= 0 for v in cal.image_size)):
                raise ValueError("镜头内参或分辨率无效")
        return cal

    def set_scale(self, reference_mm, reference_px, image_size, note):
        if not np.isfinite(reference_mm+reference_px) or min(reference_mm, reference_px) <= 0:
            raise ValueError("参考物毫米和像素长度必须大于 0")
        if self.camera_matrix is not None and self.image_size != list(image_size):
            raise ValueError("参考图分辨率与内参标定不一致")
        self.mm_per_pixel = reference_mm/reference_px
        self.image_size = list(image_size)
        self.reference_note = note


def calibrate_chessboard(paths, columns=9, rows=6, square_mm=10):
    if min(columns, rows) < 3 or square_mm <= 0:
        raise ValueError("棋盘格内角点数量和方格尺寸无效")
    object_grid = np.zeros((columns*rows, 3), np.float32)
    object_grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)*square_mm
    objects, corners_list, size = [], [], None
    for path in paths:
        gray = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
        if size and size != gray.shape[::-1]:
            raise ValueError("棋盘格图像分辨率不一致")
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, (columns, rows))
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 40, .001))
            objects.append(object_grid)
            corners_list.append(corners)
    if len(objects) < 8:
        raise ValueError(f"仅 {len(objects)} 张找到完整角点，至少需要 8 张不同姿态图像")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(objects, corners_list, size, None, None)
    # 内参标定不自动产生固定平面的毫米比例。
    return Calibration(image_size=list(size), camera_matrix=matrix.tolist(), distortion=distortion.tolist(), rms=float(rms))
