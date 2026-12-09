"""纯几何测试数据，不能代表真实照片或工业测量精度。"""
import cv2
import numpy as np


def gear_image(diameter=400, missing=False, surface_pit=False, contamination=False, size=640):
    image = np.full((size, size, 3), 242, np.uint8)
    angles = np.linspace(0, 2*np.pi, 20*16, endpoint=False)
    phase = (angles/(2*np.pi)*20) % 1
    radii = np.where((phase > .25) & (phase < .75), diameter/2, diameter*.425)
    if missing:
        radii[(angles > .25) & (angles < .55)] = diameter*.425
    xy = np.column_stack([size/2+radii*np.cos(angles), size/2+radii*np.sin(angles)]).round().astype(np.int32)
    cv2.fillPoly(image, [xy], (110, 110, 110))
    if surface_pit:
        # 凹坑用独立的坑口、坑壁和暗底示意；只是几何测试图，不是实拍缺陷。
        center = (size//2-45, size//2+30)
        cv2.circle(image, center, 18, (65, 65, 65), -1)
        cv2.circle(image, (center[0]+2, center[1]+2), 13, (35, 35, 35), -1)
        cv2.ellipse(image, center, (18, 18), 0, 200, 330, (175, 175, 175), 2)
    if contamination:
        cv2.ellipse(image, (size//2+60, size//2-50), (25, 15), 20, 0, 360, (25, 20, 15), -1)
    cv2.putText(image, "SYNTHETIC TEST DATA", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 180), 1)
    return image


def populate(store, folder):
    rows = []
    for i, (name, kwargs) in enumerate([("normal", {}), ("missing_tooth", {"missing": True}),
                ("surface_pit", {"surface_pit": True}), ("contamination", {"contamination": True}),
                ("mixed", {"missing": True, "surface_pit": True, "contamination": True}),
                ("normal", {"diameter": 440})]):
        rows.append(store.capture(gear_image(**kwargs), folder, f"SYNTH-{i+1:03d}", f"SYNTH-SESSION-{i+1:03d}",
                                  "synthetic", condition=name, provenance="SYNTHETIC TEST DATA", image_space="synthetic_roi"))
    return rows
