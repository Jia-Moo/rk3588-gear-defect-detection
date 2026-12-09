"""逐页检查标准尺寸、矢量图案、标记编号、角点位置和打印缩放设置。"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from pypdf import PdfReader
from app.calibration.targets import TARGETS, dictionary
from app.common.io import ROOT, read_image, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/verification/printed_targets.json")
    parser.add_argument("--directory", type=Path, default=ROOT / "output/pdf")
    parser.add_argument("--measurement-background", choices=("white", "black"), default="white")
    args = parser.parse_args()
    poppler = shutil.which("pdftoppm")
    if not poppler:
        raise RuntimeError("未找到 pdftoppm，请安装 Poppler 并加入 PATH")
    temp = ROOT / "tmp/pdfs/verification" / args.measurement_background
    temp.mkdir(parents=True, exist_ok=True)
    results = []
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary(), parameters)
    for paper, spec in TARGETS.items():
        suffix = "_black" if args.measurement_background == "black" else ""
        path = args.directory / f"gearvision_targets_{paper}{suffix}.pdf"
        reader = PdfReader(path)
        assert len(reader.pages) == 2
        assert reader.trailer["/Root"]["/ViewerPreferences"]["/PrintScaling"] == "/None"
        pages = []
        for index, page in enumerate(reader.pages):
            size = [float(page.mediabox.width)*25.4/72, float(page.mediabox.height)*25.4/72]
            assert np.allclose(size, [spec.width_mm, spec.height_mm], atol=.001)
            # 目标用路径而非嵌入位图绘制，避免打印插值破坏边缘。
            assert not list(page.images)
            assert "GearVision" in page.extract_text()
            pages.append({"page": index+1, "width_mm": size[0], "height_mm": size[1], "embedded_images": len(list(page.images))})
        prefix = temp / paper.lower()
        subprocess.run([poppler, "-scale-to", "2500", "-png", str(path), str(prefix)], check=True, capture_output=True)
        first = read_image(str(prefix)+"-1.png")
        corners, ids, _, _ = cv2.aruco.CharucoDetector(spec.charuco()).detectBoard(first)
        assert ids is not None and len(ids) == 54, f"{paper} ChArUco 角点不完整"
        pages[0]["charuco_corners"] = len(ids)
        second = read_image(str(prefix)+"-2.png")
        if args.measurement_background == "black":
            x, y, w, h = spec.roi
            x1, y1 = round((x+1)*second.shape[1]/spec.width_mm), round((y+1)*second.shape[0]/spec.height_mm)
            x2, y2 = round((x+w-1)*second.shape[1]/spec.width_mm), round((y+h-1)*second.shape[0]/spec.height_mm)
            assert np.max(second[y1:y2, x1:x2]) == 0, f"{paper} 中央黑色区不完整"
        corners, ids, _ = detector.detectMarkers(second)
        assert ids is not None and set(ids.ravel()) == set(spec.measurement_ids)
        expected = spec.marker_points()
        errors = []
        for marker_id, c in zip(ids.ravel(), corners):
            actual = c.reshape(4, 2)/np.asarray([second.shape[1]/spec.width_mm, second.shape[0]/spec.height_mm])
            errors.extend(np.linalg.norm(actual-expected[int(marker_id)][:, :2], axis=1).tolist())
        assert max(errors) < .4, f"{paper} 打印角点几何不一致"
        pages[1].update(marker_ids=ids.ravel().tolist(), max_render_corner_error_mm=max(errors))
        results.append({"paper": paper, "path": str(path), "pages": pages})
    write_json(args.output, {"scope": "PDF 标准尺寸与数字渲染检查；不是物理打印机或真实测量精度验收", "opencv": cv2.__version__, "files": results})
    print(f"Verified 3 PDFs / 6 pages; report: {args.output}")


if __name__ == "__main__":
    main()
