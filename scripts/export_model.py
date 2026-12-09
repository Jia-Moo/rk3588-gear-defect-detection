"""导出通用 ONNX 作为中间文件；不宣称可直接用于 RKNN。"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.inference.backend import PyTorchYOLOBackend


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", help="可信自定义 best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    backend = PyTorchYOLOBackend(args.weights)
    output = backend.model.export(format="onnx", imgsz=args.imgsz, opset=12, dynamic=False, simplify=False, device="cpu")
    print(f"ONNX 中间文件：{output}；RKNN 转换须使用 Model Zoo 对应导出与后处理，详见 docs/rk3588.md")
