"""在 Linux x86 的匹配 Toolkit2 环境转换；保持非量化 960 输入。"""
import argparse, hashlib, json
from pathlib import Path
from rknn.api import RKNN

p=argparse.ArgumentParser();p.add_argument('onnx');p.add_argument('output');p.add_argument('--external-normalization',action='store_true');p.add_argument('--calibration',help='仅训练分组图片清单；提供时执行静态 INT8 校准，不训练');p.add_argument('--hybrid-attention',action='store_true');p.add_argument('--hybrid-first-heads',action='store_true');p.add_argument('--quantization-algorithm',choices=['normal','mmse'],default='normal');p.add_argument('--no-cpu-guard',action='store_true');a=p.parse_args()
r=RKNN(verbose=False)
try:
    config=dict(target_platform='rk3588',mean_values=[[0,0,0]],std_values=[[1,1,1]] if a.external_normalization else [[255,255,255]],optimization_level=3)
    if a.calibration:config.update(quantized_method='channel',quantized_algorithm=a.quantization_algorithm)
    assert r.config(**config)==0
    assert r.load_onnx(model=a.onnx)==0
    if a.hybrid_attention or a.hybrid_first_heads:
        assert a.calibration
        block=[['/model.10/Split_output_1','/model.10/m/m.0/attn/proj/conv/Conv_output_0']] if a.hybrid_attention else [['images','/model.0/act/Mul_output_0']]+[[f'/model.{index}/cv2/act/Mul_output_0',f'{kind}_{stride}'] for index,stride in [(16,8),(19,16),(22,32)] for kind in ['dfl','scores']]
        assert r.hybrid_quantization_step1(dataset=a.calibration,custom_hybrid=block)==0
        stem=Path(a.onnx).stem
        r.release();r=RKNN(verbose=False)
        assert r.hybrid_quantization_step2(model_input=stem+'.model',data_input=stem+'.data',model_quantization_cfg=stem+'.quantization.cfg')==0
    else:
        assert r.build(do_quantization=bool(a.calibration),dataset=a.calibration)==0
    assert r.export_rknn(a.output)==0
    meta=json.loads(Path(a.onnx).with_suffix('.json').read_text())
    meta['rknn_sha256']=hashlib.sha256(Path(a.output).read_bytes()).hexdigest()
    meta['toolkit_version']='2.2.0'
    if a.calibration:
        meta.update(precision='INT8',calibration_manifest_sha256=hashlib.sha256(Path(a.calibration).read_bytes()).hexdigest(),calibration_count=len(Path(a.calibration).read_text().splitlines()))
    if a.hybrid_attention:meta.update(precision='INT8 + FP16 attention')
    if a.hybrid_first_heads:meta.update(precision='INT8 + FP16 first and heads')
    meta['fp32_guard']={'onnx':Path(a.onnx).name,'rule':'Verify FP32 if no defect or any defect score < 0.6; unchanged .25/.4 thresholds'}
    if a.no_cpu_guard:meta.pop('fp32_guard',None)
    if a.external_normalization:
        meta.update(input='RGB_float32_NHWC',normalization='divide_255_on_cpu')
    Path(a.output).with_suffix('.json').write_text(json.dumps(meta,indent=2))
finally:r.release()
