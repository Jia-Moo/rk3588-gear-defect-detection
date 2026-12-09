import json
import os
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"不能读取图像：{path}")
    return image


def write_image_new(path, image):
    """独占创建，支持中文路径；失败时不留下损坏文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise IOError("图像编码失败")
    try:
        with path.open("xb") as stream:
            stream.write(data.tobytes())
    except FileExistsError:
        raise
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _json_default(value):
    """将图像与模型统计中的 numpy 标量转换为标准 JSON 数值。"""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
