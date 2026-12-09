"""打印图案与检测程序共用的毫米几何定义。标准纸型禁止通过缩放互换。"""
from dataclasses import dataclass, asdict
import cv2
import numpy as np

DICTIONARY_NAME = "DICT_5X5_1000"


@dataclass(frozen=True)
class TargetSpec:
    paper: str
    width_mm: float
    height_mm: float
    square_mm: float
    charuco_first_id: int
    marker_mm: float
    measurement_first_id: int
    roi_mm: float

    @property
    def board_id(self):
        return f"gearvision-{self.paper.lower()}-v1"

    @property
    def measurement_ids(self):
        return list(range(self.measurement_first_id, self.measurement_first_id+8))

    @property
    def roi(self):
        return ((self.width_mm-self.roi_mm)/2, (self.height_mm-self.roi_mm)/2, self.roi_mm, self.roi_mm)

    def marker_points(self, scale_xy=(1., 1.)):
        margin = self.height_mm/7
        xs = (margin+5, self.width_mm/2, self.width_mm-margin-5)
        ys = (margin, self.height_mm/2, self.height_mm-margin)
        positions = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]),
                     (xs[0], ys[1]), (xs[2], ys[1]),
                     (xs[0], ys[2]), (xs[1], ys[2]), (xs[2], ys[2])]
        result = {}
        half = self.marker_mm/2
        for marker_id, (x, y) in zip(self.measurement_ids, positions):
            points = np.array([[x-half, y-half, 0], [x+half, y-half, 0],
                               [x+half, y+half, 0], [x-half, y+half, 0]], np.float32)
            points[:, :2] *= np.asarray(scale_xy)
            result[marker_id] = points
        return result

    def charuco(self):
        return cv2.aruco.CharucoBoard((10, 7), self.square_mm, self.square_mm*.72,
            dictionary(), np.arange(self.charuco_first_id, self.charuco_first_id+35, dtype=np.int32))

    def manifest(self, measurement_background="white"):
        return {**asdict(self), "board_id": self.board_id, "dictionary": DICTIONARY_NAME,
            "measurement_background": measurement_background,
            "orientation": "landscape", "units": "mm", "charuco_squares": [10, 7],
            "charuco_marker_mm": self.square_mm*.72, "measurement_roi": list(self.roi),
            "measurement_markers": {str(k): v.tolist() for k, v in self.marker_points().items()},
            "reference_length_mm": 100., "print_scaling": "100% / Actual size; never fit to page"}


TARGETS = {
    "A4": TargetSpec("A4", 297., 210., 25., 500, 24., 100, 110.),
    "A3": TargetSpec("A3", 420., 297., 35., 600, 32., 120, 150.),
    "A2": TargetSpec("A2", 594., 420., 50., 700, 44., 140, 210.),
}


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)


def marker_bits(marker_id):
    return cv2.aruco.generateImageMarker(dictionary(), int(marker_id), 7)


def render_measurement_board(spec, pixels_per_mm=4, background="white"):
    """算法测试底图，非相机照片；精确沿用同一毫米定义。"""
    image = np.full((round(spec.height_mm*pixels_per_mm), round(spec.width_mm*pixels_per_mm), 3), 255, np.uint8)
    if background not in ("white", "black"):
        raise ValueError("测量区背景必须为 white 或 black")
    if background == "black":
        # 黑色区超出采样 ROI 3 mm，避免重采样时把白色边缘混进测量区。
        x, y, w, h = spec.roi
        x1, y1 = np.round(np.array([x-3, y-3])*pixels_per_mm).astype(int)
        x2, y2 = np.round(np.array([x+w+3, y+h+3])*pixels_per_mm).astype(int)
        image[y1:y2, x1:x2] = 0
    for marker_id, points in spec.marker_points().items():
        x1, y1 = np.round(points[0, :2]*pixels_per_mm).astype(int)
        x2, y2 = np.round(points[2, :2]*pixels_per_mm).astype(int)
        marker = cv2.aruco.generateImageMarker(dictionary(), marker_id, 280)
        marker = cv2.resize(marker, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
        image[y1:y2, x1:x2] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return image
