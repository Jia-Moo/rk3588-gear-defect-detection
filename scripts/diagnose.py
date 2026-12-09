"""环境与设备诊断：默认不拍照存盘；--cameras 会真实打开设备并测试亮度后恢复。"""
import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, write_json


def diagnose(cameras=False):
    result = {"timestamp": __import__("datetime").datetime.now().astimezone().isoformat(),
              "python": sys.version, "os": platform.platform(), "executable": sys.executable, "packages": {}}
    for package in ("PySide6", "opencv-python", "numpy", "torch", "torchvision", "ultralytics"):
        try:
            result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][package] = None
    try:
        result["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        result["nvidia_smi"] = str(exc)
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["torch_cuda_runtime"] = torch.version.cuda
        if result["cuda_available"]:
            result["cuda_device"] = torch.cuda.get_device_name(0)
            a = torch.arange(256, dtype=torch.float32, device="cuda").reshape(16, 16)
            torch.cuda.synchronize()
            result["cuda_tensor_test"] = float((a @ a.T).sum().cpu())
            import torchvision
            boxes = torch.tensor([[0., 0., 20., 20.], [1., 1., 19., 19.]], device="cuda")
            scores = torch.tensor([.9, .8], device="cuda")
            result["torchvision_cuda_nms"] = torchvision.ops.nms(boxes, scores, .5).cpu().tolist()
    except Exception as exc:
        result["torch_error"] = str(exc)
    if cameras:
        from app.camera.sources import OpenCVCameraSource
        result["cameras"] = []
        for index in range(4):
            source = OpenCVCameraSource(index, 1280, 720, 30)
            info = {"index": index}
            try:
                source.open()
                info["settings"] = source.settings()
                start = time.perf_counter()
                count = 0
                for _ in range(15):
                    ok, frame = source.read()
                    if ok:
                        count += 1
                        info["resolution"] = list(frame.shape[1::-1])
                info["frames_read"] = count
                info["read_fps"] = count / max(.001, time.perf_counter()-start)
                original = source.settings()["brightness"]
                try:
                    info["brightness_test"] = source.apply("brightness", original+1)
                finally:
                    info["brightness_restore"] = source.apply("brightness", original)
                source.close()
                source.open()
                info["reconnect_read"] = bool(source.read()[0])
            except Exception as exc:
                info["error"] = str(exc)
            finally:
                source.close()
            result["cameras"].append(info)
            print(json.dumps(info, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "runs/verification/environment.json"))
    args = parser.parse_args()
    result = diagnose(args.cameras)
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
