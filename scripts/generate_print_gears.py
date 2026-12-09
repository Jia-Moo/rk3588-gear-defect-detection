"""生成用于外径视觉检测实验的三份实心齿轮 STL，所有坐标单位为毫米。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "https://khkgears.net/new/gear_knowledge/gear_technical_reference/calculation_gear_dimensions.html"


def outline(diameter: float, teeth: int, pressure_deg: float = 20.0):
    """渐开线齿侧、圆弧齿顶和齿根；基圆以内用短斜直线过渡。"""
    module = diameter / (teeth + 2)
    pitch = module * teeth / 2
    base = pitch * math.cos(math.radians(pressure_deg))
    root = module * (teeth - 2.5) / 2
    tip = diameter / 2
    alpha = math.radians(pressure_deg)
    half_base = math.pi / (2 * teeth) + math.tan(alpha) - alpha
    half_root = half_base + math.radians(0.5)
    points = []

    def add(radius, angle):
        points.append((radius * math.cos(angle), radius * math.sin(angle)))

    def half_angle(radius):
        roll = math.sqrt(max(0, (radius / base) ** 2 - 1))
        return half_base - (roll - math.atan(roll))

    for tooth in range(teeth):
        center = tooth * 2 * math.pi / teeth
        # 所有顶点极角严格递增，保证轮廓简单且中心扇形剖分非退化。
        for t in np.linspace(0, 1, 5, endpoint=False):
            add(root + (base - root) * t, center - half_root + (half_root - half_base) * t)
        for radius in np.linspace(base, tip, 49, endpoint=False):
            add(radius, center - half_angle(radius))
        for angle in np.linspace(-half_angle(tip), half_angle(tip), 17, endpoint=False):
            add(tip, center + angle)
        # 显式加入齿顶中央点，以准确保留四个方向的外包尺寸。
        add(tip, center)
        # 上方附加点先排序，避免把中央点放在齿顶弧末端。
        local_start = len(points) - 18
        points[local_start:] = sorted(points[local_start:], key=lambda p: math.atan2(
            p[1] * math.cos(center) - p[0] * math.sin(center),
            p[0] * math.cos(center) + p[1] * math.sin(center)))
        for radius in np.linspace(tip, base, 49, endpoint=False):
            add(radius, center + half_angle(radius))
        for t in np.linspace(0, 1, 5, endpoint=False):
            add(base + (root - base) * t, center + half_base + (half_root - half_base) * t)
        for angle in np.linspace(half_root, 2 * math.pi / teeth - half_root, 25, endpoint=False):
            add(root, center + angle)
    return np.asarray(points), {"module_mm": module, "pitch_diameter_mm": pitch * 2,
        "base_diameter_mm": base * 2, "root_diameter_mm": root * 2,
        "pressure_angle_deg": pressure_deg, "root_transition": "straight relief, not generated cutter trochoid"}


def extrude(points, height):
    """将无孔轮廓拉伸为单一封闭实体，底面 Z=0。"""
    n = len(points)
    vertices = np.vstack((np.column_stack((points, np.zeros(n))),
        np.column_stack((points, np.full(n, height))), [[0, 0, 0], [0, 0, height]]))
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((2*n, j, i), (2*n+1, n+i, n+j), (i, j, n+j), (i, n+j, n+i)))
    return vertices, np.asarray(faces, dtype=np.int32)


def save_stl(path, vertices, faces):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    with path.open("wb") as handle:
        handle.write(b"GearVision solid diameter inspection specimen; coordinates in mm".ljust(80, b" "))
        handle.write(struct.pack("<I", len(faces)))
        for normal, triangle in zip(normals, triangles):
            handle.write(struct.pack("<12fH", *normal, *triangle.ravel(), 0))


def check_mesh(vertices, faces, points, height):
    """核验闭合性、有向边、单连通拓扑、三角形面积和解析体积。"""
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if not np.isfinite(vertices).all() or np.min(np.linalg.norm(cross, axis=1)) <= 1e-10:
        raise ValueError("发现非法坐标或退化三角形")
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if not np.all(counts == 2):
        raise ValueError("网格不闭合：存在边界边或非流形边")
    signed = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    _, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    if np.any(np.bincount(inverse, weights=signed)):
        raise ValueError("三角形绕向不一致")
    euler = len(vertices) - len(counts) + len(faces)
    area = 0.5 * np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1))
    volume = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    if euler != 2 or not np.isclose(volume, area * height, rtol=1e-8) or volume <= 0:
        raise ValueError("拓扑或体积核验失败")
    return {"watertight": True, "consistent_winding": True, "euler_number": int(euler),
        "triangles": len(faces), "volume_mm3": float(volume),
        "bounds_mm": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "dimensions_mm": np.ptp(vertices, axis=0).tolist()}


def make_preview(output, models, height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if f in available), "DejaVu Sans")
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(15, 6), facecolor="#f5f7fa")
    fig.text(.05, .92, "齿轮外径检测 · 3D 打印样件", fontsize=24, weight="bold", color="#172b4d")
    fig.text(.05, .86, f"统一 {models[0]['teeth']} 齿  /  厚度 {height:g} mm  /  实心无孔  /  尺寸单位 mm", fontsize=12, color="#52637a")
    colors = ["#2a9d8f", "#df9250", "#578ccc"]
    limit = max(m["diameter"] for m in models) / 2 + 3
    for index, (model, color) in enumerate(zip(models, colors)):
        ax = fig.add_axes([.015 + index * .33, .18, .31, .62], projection="3d", facecolor="#f5f7fa")
        vertices, faces = model["vertices"], model["faces"]
        tri = vertices[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        light = np.array([-0.4, -0.6, 1.0]); light /= np.linalg.norm(light)
        from matplotlib.colors import to_rgb
        shades = (0.60 + 0.4 * np.maximum(0, normal @ light))[:, None] * np.array(to_rgb(color))
        collection = Poly3DCollection(tri, facecolors=shades, edgecolors="none", linewidths=0, antialiased=False)
        ax.add_collection3d(collection)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(0, 12))
        ax.set_box_aspect((2*limit, 2*limit, 12))
        ax.view_init(elev=50, azim=-65)
        ax.set_axis_off()
        x = .17 + index * .33
        fig.text(x, .18, model["label"], ha="center", fontsize=17, weight="bold", color="#172b4d")
        fig.text(x, .12, f"外径 Ø{model['diameter']:g} mm  ·  {model['deviation']:+g} mm", ha="center", fontsize=13, color="#52637a")
    fig.text(.5, .035, "三款采用相同视角和比例显示；模型无表面文字，便于采集与缺陷检测。", ha="center", fontsize=11, color="#52637a")
    fig.savefig(output / "gear_models_preview.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/stl")
    parser.add_argument("--nominal", type=float, default=config["measurement"]["nominal_diameter_mm"])
    parser.add_argument("--deviation", type=float, default=2.0)
    parser.add_argument("--height", type=float, default=5.0)
    parser.add_argument("--teeth", type=int, default=20)
    args = parser.parse_args()
    tolerance = float(config["measurement"]["tolerance_mm"])
    if args.teeth < 18 or args.teeth % 4 or args.height <= 0 or args.deviation <= tolerance or args.nominal <= args.deviation:
        parser.error("齿数须为至少 20 的 4 的倍数，厚度为正，尺寸偏差须超过当前公差且小于标称外径")
    args.output.mkdir(parents=True, exist_ok=True)
    variants = [("normal", "正常大小", 0), ("oversize", "偏大", args.deviation), ("undersize", "偏小", -args.deviation)]
    models, manifest = [], {"units": "mm", "purpose": "GearVision visual outside-diameter inspection specimens",
        "nominal_diameter_mm": args.nominal, "tolerance_mm": tolerance, "height_mm": args.height,
        "teeth": args.teeth, "center_bore_mm": 0, "reference": REFERENCE, "models": []}
    for name, label, deviation in variants:
        diameter = args.nominal + deviation
        points, geometry = outline(diameter, args.teeth)
        vertices, faces = extrude(points, args.height)
        checks = check_mesh(vertices, faces, points, args.height)
        if not np.allclose(checks["dimensions_mm"], [diameter, diameter, args.height], atol=1e-6):
            raise ValueError("网格包围盒尺寸与设计值不一致")
        path = args.output / f"gear_{name}_{diameter:g}mm.stl"
        save_stl(path, vertices, faces)
        entry = {"file": path.name, "label": label, "outer_diameter_mm": diameter,
            "deviation_mm": deviation, "expected_dimension_status": "PASS" if deviation == 0 else "NG",
            **geometry, **checks, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        manifest["models"].append(entry)
        models.append(dict(label=label, diameter=diameter, deviation=deviation, teeth=args.teeth,
            vertices=vertices, faces=faces))
    make_preview(args.output, models, args.height)
    (args.output / "gear_models_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = "\n".join(f"| {e['label']} | `{e['file']}` | {e['outer_diameter_mm']:g} | {e['deviation_mm']:+g} | {e['expected_dimension_status']} |" for e in manifest["models"])
    readme = f"""# 齿轮检测实验用 3D 打印模型

单位：**毫米（mm）**。STL 格式本身不携带单位，导入切片软件时选择毫米、100% 缩放。

项目依据：`configs/default.yaml` 当前外径标称 {args.nominal:g} mm、公差 ±{tolerance:g} mm；项目 README 要求使用无中心孔实心齿轮。
本次建模选择：偏差 ±{args.deviation:g} mm、厚度 {args.height:g} mm、{args.teeth} 齿、20° 渐开线齿侧、平面上下表面；三款仅在 XY 平面按外径比例改变尺寸，厚度保持一致。

| 模型 | 文件 | 外径 mm | 相对标称偏差 mm | 理想设计尺寸判定 |
|---|---|---:|---:|---|
{rows}

## 打印与实验

1. 三份 STL 分别对应一个封闭实心几何体；底面 Z=0，顶面 Z={args.height:g} mm。这里的实心指模型无中心孔，内部填充率由切片软件设置。
2. 平整大面朝下放置，三份使用相同的材料、层高、壁数和填充率。可从 0.2 mm 层高、3 道壁、20% 填充开始；此形状可直接平放打印，无悬挑支撑需求。
3. 建议采用不反光、与背景对比清晰的同色材料。模型不添加表面编号、中心孔、缺齿、表面凹坑或污渍；用收纳标签区分样件。
4. 打印后去除底边毛刺，使用卡尺测量多个方向的对置齿顶外径及实际厚度，分别记录实体工件编号、实测值和批次。设计值不能代替实物真值。
5. 标记板高度补偿应录入齿轮顶面高于标记平面的实测高度。视觉检测时三个样件均使用同一 {args.nominal:g} mm 标称值和 ±{tolerance:g} mm 公差。
6. 表格中的 PASS/NG 仅表示理想 CAD 尺寸与公差的关系，打印后的实际尺寸和软件识别结果以实验为准。

## 几何与复现

渐开线齿侧使用标准直齿轮的参考圆/基圆/齿顶圆关系，外径 da=m(z+2)；按指定外径反算模数，因此模数不一定属于标准系列。
齿根采用圆弧与短斜直线过渡，未生成刀具展成过渡曲线，也未进行配对啮合或承载设计。本模型用于视觉检测样件。
参考：[KHK 齿轮尺寸计算]({REFERENCE})。

生成器：`scripts/generate_print_gears.py`；在项目目录运行 `.venv/Scripts/python.exe scripts/generate_print_gears.py` 可复现默认模型。
可用 `--nominal`、`--deviation`、`--height`、`--teeth`、`--output` 修改参数；请用新的输出目录保存不同参数版本。
`gear_models_manifest.json` 记录几何参数、包围尺寸、体积、三角面数量、网格检查和文件 SHA256。
`gear_models_preview.png` 为统一比例的模型预览。
"""
    (args.output / "打印说明.md").write_text(readme, encoding="utf-8")
    archive = args.output / "gear_models_STL.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in [e["file"] for e in manifest["models"]] + ["打印说明.md", "gear_models_manifest.json", "gear_models_preview.png"]:
            bundle.write(args.output / name, arcname=name)
    print(json.dumps({"output": str(args.output), "models": [{"file": e["file"], "dimensions_mm": e["dimensions_mm"],
        "triangles": e["triangles"], "volume_mm3": e["volume_mm3"]} for e in manifest["models"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
