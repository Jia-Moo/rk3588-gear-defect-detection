import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, write_json
from app.dataset.service import validate_dataset
from app.inference.backend import PyTorchYOLOBackend


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("data")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    checked = validate_dataset(args.data)
    if not checked["counts"].get(args.split):
        raise SystemExit("所选评估分组没有有效数据，不能伪称独立测试")
    backend = PyTorchYOLOBackend(args.weights, args.device)
    result = backend.model.val(data=args.data, split=args.split, device=args.device,
                               project=str(ROOT / "runs/evaluation"), plots=True)
    write_json(Path(result.save_dir) / "gearvision_metrics.json", {"split": args.split,
        "metrics": result.results_dict, "per_class": result.summary(), "model": backend.version})
    print(result.results_dict)
