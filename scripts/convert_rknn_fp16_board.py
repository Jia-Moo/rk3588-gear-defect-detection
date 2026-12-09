"""在 Linux x86 的匹配 Toolkit2 环境转换；保持非量化 960 输入。"""
import argparse, hashlib, json
from pathlib import Path
from rknn.api import RKNN

p=argparse.ArgumentParser();p.add_argument('onnx');p.add_argument('output');a=p.parse_args()
r=RKNN(verbose=False)
try:
    assert r.config(target_platform='rk3588',mean_values=[[0,0,0]],std_values=[[255,255,255]],optimization_level=3)==0
    assert r.load_onnx(model=a.onnx)==0
    assert r.build(do_quantization=False)==0
    assert r.export_rknn(a.output)==0
    meta=json.loads(Path(a.onnx).with_suffix('.json').read_text())
    meta['rknn_sha256']=hashlib.sha256(Path(a.output).read_bytes()).hexdigest()
    meta['toolkit_version']='2.2.0'
    Path(a.output).with_suffix('.json').write_text(json.dumps(meta,indent=2))
finally:r.release()
