"""生成三种标准纸型的两页矢量 PDF；图案与软件检测共用 TargetSpec。"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.units import mm
from app.calibration.targets import TARGETS, marker_bits
from app.common.io import ROOT, write_json


def draw_marker(pdf, marker_id, left, top, length, page_height):
    bits = marker_bits(marker_id)
    cell = length/7
    pdf.setFillColorRGB(0, 0, 0)
    for row in range(7):
        for col in range(7):
            if bits[row, col] == 0:
                pdf.rect((left+col*cell)*mm, (page_height-top-(row+1)*cell)*mm,
                         cell*mm, cell*mm, stroke=0, fill=1)


def text(pdf, x, y, value, height, size=8, font="GVChinese"):
    pdf.setFont(font, size)
    pdf.setFillColorRGB(0, 0, 0)
    pdf.drawString(x*mm, (height-y)*mm, value)


def references(pdf, spec):
    w, h = spec.width_mm, spec.height_mm
    pdf.setStrokeColorRGB(0, 0, 0)
    pdf.setLineWidth(.25*mm)
    x, y = w/2-50, h-7
    pdf.line(x*mm, (h-y)*mm, (x+100)*mm, (h-y)*mm)
    for xx in (x, x+100):
        pdf.line(xx*mm, (h-y-1.5)*mm, xx*mm, (h-y+1.5)*mm)
    text(pdf, w/2-17, h-9.5, "横向核验线 100.00 mm", h, 7)
    x, y = 9, h/2-50
    pdf.line(x*mm, (h-y)*mm, x*mm, (h-y-100)*mm)
    for yy in (y, y+100):
        pdf.line((x-1.5)*mm, (h-yy)*mm, (x+1.5)*mm, (h-yy)*mm)
    pdf.saveState()
    pdf.translate(6*mm, (h/2-25)*mm)
    pdf.rotate(90)
    pdf.setFont("GVChinese", 7)
    pdf.drawString(0, 0, "纵向核验线 100.00 mm")
    pdf.restoreState()


def header(pdf, spec, purpose):
    text(pdf, 15, 8, f"GearVision | {spec.paper} {spec.width_mm:g} x {spec.height_mm:g} mm | {purpose}", spec.height_mm, 10)
    text(pdf, 15, 13, "按实际大小 100% 打印；关闭适合页面。打印后分别测量横、纵 100 mm 核验线，并固定到平整硬板。", spec.height_mm, 7.5)


def create_pdf(spec, path, measurement_background="white"):
    pdf = canvas.Canvas(str(path), pagesize=(spec.width_mm*mm, spec.height_mm*mm), pageCompression=1)
    pdf.setTitle(f"GearVision {spec.paper} calibration and measurement targets")
    pdf.setAuthor("GearVision")
    pdf.setViewerPreference("PrintScaling", "None")
    header(pdf, spec, "第 1 页：ChArUco 镜头标定板")
    board = spec.charuco()
    left, top = (spec.width_mm-spec.square_mm*10)/2, (spec.height_mm-spec.square_mm*7)/2
    # OpenCV 4.11+ 的本布局左上角为黑格；物理标记角点直接读取 Board 定义。
    for y in range(7):
        for x in range(10):
            if (x+y) % 2 == 0:
                pdf.setFillColorRGB(0, 0, 0)
                pdf.rect((left+x*spec.square_mm)*mm,
                    (spec.height_mm-top-(y+1)*spec.square_mm)*mm, spec.square_mm*mm, spec.square_mm*mm, stroke=0, fill=1)
    for marker_id, points in zip(board.getIds(), board.getObjPoints()):
        draw_marker(pdf, marker_id, left+float(points[0, 0]), top+float(points[0, 1]), spec.square_mm*.72, spec.height_mm)
    references(pdf, spec)
    text(pdf, 15, spec.height_mm-3, f"DICT_5X5_1000 | 10 x 7 格 | 格边 {spec.square_mm:g} mm | 标记 {spec.square_mm*.72:g} mm | IDs {spec.charuco_first_id}-{spec.charuco_first_id+34}", spec.height_mm, 7)
    pdf.showPage()
    header(pdf, spec, "第 2 页：ArUco 黑底测量板（适合浅色工件）" if measurement_background == "black" else "第 2 页：ArUco 日常测量底板")
    if measurement_background == "black":
        x, y, w, h = spec.roi
        pdf.setFillColorRGB(0, 0, 0)
        pdf.rect((x-3)*mm, (spec.height_mm-y-h-3)*mm, (w+6)*mm, (h+6)*mm, stroke=0, fill=1)
    for marker_id, points in spec.marker_points().items():
        x, y = map(float, points[0, :2])
        draw_marker(pdf, marker_id, x, y, spec.marker_mm, spec.height_mm)
        text(pdf, x, y+spec.marker_mm+3, f"ID {marker_id} | {spec.marker_mm:g} mm", spec.height_mm, 6.5)
    # 定位角仅位于测量 ROI 外，中央不打印文字、网格或刻度。
    x, y, w, h = spec.roi
    pdf.setStrokeColorRGB(.5, .5, .5)
    pdf.setLineWidth(.2*mm)
    for cx, cy, dx, dy in ((x-3, y-3, 1, 1), (x+w+3, y-3, -1, 1),
                           (x-3, y+h+3, 1, -1), (x+w+3, y+h+3, -1, -1)):
        pdf.line(cx*mm, (spec.height_mm-cy)*mm, (cx+dx*5)*mm, (spec.height_mm-cy)*mm)
        pdf.line(cx*mm, (spec.height_mm-cy)*mm, cx*mm, (spec.height_mm-cy-dy*5)*mm)
    references(pdf, spec)
    text(pdf, 15, spec.height_mm-3, f"{spec.board_id} | 中央纯色区 {spec.roi_mm:g} x {spec.roi_mm:g} mm | 镜头先标定；测量时确认标记与齿顶平面或录入实测高度", spec.height_mm, 7)
    pdf.showPage()
    pdf.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf")
    parser.add_argument("--measurement-background", choices=("white", "black"), default="white")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    font = Path("C:/Windows/Fonts/simhei.ttf")
    if not font.is_file():
        raise RuntimeError("生成中文打印文件需要黑体 TTF；请配置 generate_targets.py 中的字体路径")
    pdfmetrics.registerFont(TTFont("GVChinese", str(font)))
    for paper, spec in TARGETS.items():
        suffix = "_black" if args.measurement_background == "black" else ""
        path = args.output / f"gearvision_targets_{paper}{suffix}.pdf"
        if path.exists():
            raise FileExistsError(f"不覆盖已有打印文件，请选择新的 --output 目录：{path}")
        create_pdf(spec, path, args.measurement_background)
        write_json(path.with_suffix(".json"), spec.manifest(args.measurement_background))
        print(path)


if __name__ == "__main__":
    main()
