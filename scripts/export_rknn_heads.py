"""导出正式权重的三个尺度回归/分类分支；不改变训练权重。"""
import argparse, hashlib, json, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import torch
    from ultralytics import YOLO
    from app.common.types import CLASSES
    p=argparse.ArgumentParser();p.add_argument('weights');p.add_argument('output');p.add_argument('--imgsz',type=int,default=960)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    y=YOLO(a.weights,task='detect');model=y.model.cpu().float().eval()
    assert list(y.names.values())==list(CLASSES)
    head=model.model[-1]
    assert type(head).__name__=='Detect' and not head.end2end and head.reg_max==16
    def forward(self,x):
        return tuple(v for i in range(self.nl) for v in (self.cv2[i](x[i]),self.cv3[i](x[i]).sigmoid()))
    head.forward=types.MethodType(forward,head)
    names=[f'{kind}_{s}' for s in (8,16,32) for kind in ('dfl','scores')]
    torch.onnx.export(model,torch.zeros(1,3,a.imgsz,a.imgsz),str(out),opset_version=12,
                      input_names=['images'],output_names=names,dynamic_axes=None,dynamo=False)
    meta={'schema':'gearvision-rknn-heads-v1','classes':list(CLASSES),'imgsz':a.imgsz,
          'strides':[8,16,32],'reg_max':16,'input':'RGB_uint8_NHWC','normalization':'divide_255_in_rknn',
          'nms_iou':.7,'max_det':300,'geometry_profile':'flank_v6','precision':'FP16',
          'source_weights':Path(a.weights).name,'source_sha256':hashlib.sha256(Path(a.weights).read_bytes()).hexdigest(),
          'onnx_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(out,flush=True)


if __name__=='__main__':main()
