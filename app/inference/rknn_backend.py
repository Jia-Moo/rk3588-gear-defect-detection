"""RK3588 固定输入 NPU 推理；共用正式版几何复核、旋转复核和测量。"""
import hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
from app.common.types import Box,CLASSES
from app.inference.backend import PyTorchYOLOBackend


def letterbox(image,size):
    h,w=image.shape[:2];ratio=min(size/h,size/w)
    nw,nh=round(w*ratio),round(h*ratio)
    left,top=round((size-nw)/2-.1),round((size-nh)/2-.1)
    resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR) if (nw,nh)!=(w,h) else image
    padded=cv2.copyMakeBorder(resized,top,size-nh-top,left,size-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
    return cv2.cvtColor(padded,cv2.COLOR_BGR2RGB)[None],ratio,left,top


def decode_heads(outputs,size,confidence=.25,iou=.7,max_det=300):
    if len(outputs)!=6:raise ValueError('RKNN 输出分支数量不符')
    coords=[];scores=[]
    for i,stride in enumerate((8,16,32)):
        reg=np.asarray(outputs[i*2],np.float32);cls=np.asarray(outputs[i*2+1],np.float32)
        side=size//stride
        if reg.shape!=(1,64,side,side) or cls.shape!=(1,4,side,side):
            raise ValueError(f'RKNN 输出形状不符：{reg.shape} / {cls.shape}')
        # 分类分数已经独立输出；只对通过原阈值的当前帧位置做 DFL，省去空背景解码。
        cls=cls.reshape(4,-1).T
        selected=np.flatnonzero(cls.max(axis=1)>confidence)
        if not len(selected):continue
        reg=reg.reshape(4,16,-1)[:,:,selected].copy();reg-=reg.max(axis=1,keepdims=True)
        p=np.exp(reg);p/=p.sum(axis=1,keepdims=True)
        d=(p*np.arange(16,dtype=np.float32)[None,:,None]).sum(axis=1).T
        yy,xx=np.divmod(selected,side);anchors=np.stack((xx+.5,yy+.5),axis=1)
        coords.append(np.concatenate((anchors-d[:,:2],anchors+d[:,2:]),axis=1)*stride)
        scores.append(cls[selected])
    if not coords:return []
    xyxy=np.concatenate(coords);probs=np.concatenate(scores);labels=probs.argmax(axis=1);conf=probs.max(axis=1)
    ids=np.flatnonzero(conf>confidence);ids=ids[np.argsort(-conf[ids],kind='stable')[:30000]]
    keep=[]
    while len(ids) and len(keep)<max_det:
        best=ids[0];keep.append(best);rest=ids[1:]
        a=np.maximum(xyxy[best,:2],xyxy[rest,:2]);b=np.minimum(xyxy[best,2:],xyxy[rest,2:])
        inter=np.maximum(b-a,0).prod(axis=1)
        areas=np.maximum(xyxy[rest,2:]-xyxy[rest,:2],0).prod(axis=1)
        area=np.maximum(xyxy[best,2:]-xyxy[best,:2],0).prod()
        overlap=inter/np.maximum(area+areas-inter,1e-9)
        ids=rest[(labels[rest]!=labels[best])|(overlap<=iou)]
    return [(int(labels[j]),xyxy[j].copy(),float(conf[j])) for j in keep]


class RKNNBackend(PyTorchYOLOBackend):
    def __init__(self,weights,device='npu',geometry_profile='flank_v6'):
        path=Path(weights);meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if meta.get('schema')!='gearvision-rknn-heads-v1' or meta.get('classes')!=list(CLASSES):
            raise ValueError('RKNN 模型类别或输出契约不匹配')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=meta.get('rknn_sha256'):raise ValueError('RKNN 模型校验失败')
        if geometry_profile not in ('legacy','flank_v6'):raise ValueError('未知缺齿复核版本')
        self.imgsz=int(meta['imgsz']);self.geometry_profile=geometry_profile
        self.version=f'{path.name}:{digest[:12]}:contour-v{6 if geometry_profile=="flank_v6" else 5}'
        self.meta=meta;self.device='npu';self.verifier=None
        self.rotation_review_enabled=meta.get('rotation_review_enabled',True)
        # NPU 的 FP16 分数可能跨过 NG 线；低置信或拟判正常时复算原始 FP32 图，保持原阈值。
        guard=meta.get('fp32_guard')
        if guard:
            import onnxruntime as ort
            verifier_path=path.parent/guard['onnx']
            if hashlib.sha256(verifier_path.read_bytes()).hexdigest()!=meta['onnx_sha256']:
                raise ValueError('FP32 复核模型校验失败')
            options=ort.SessionOptions();options.intra_op_num_threads=int(guard.get('threads',4));options.inter_op_num_threads=1
            options.add_session_config_entry('session.intra_op.allow_spinning','0')
            options.add_session_config_entry('session.inter_op.allow_spinning','0')
            if guard.get('affinities'):options.add_session_config_entry('session.intra_op_thread_affinities',guard['affinities'])
            self.verifier=ort.InferenceSession(str(verifier_path),sess_options=options,providers=['CPUExecutionProvider'])
        self.guard_calls=0;self.npu_calls=0;self.last_raw_timings={}
        from rknnlite.api import RKNNLite
        self.rknn=RKNNLite(verbose=False)
        if self.rknn.load_rknn(str(path))!=0:raise RuntimeError('NPU 模型载入失败')
        if self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)!=0:
            self.rknn.release();raise RuntimeError('NPU 初始化失败，请检查驱动和运行库版本')

    def _predict_raw(self,image,confidence):
        started=time.perf_counter()
        inp,ratio,left,top=letterbox(image,self.imgsz)
        if self.meta.get('normalization')=='divide_255_on_cpu':inp=inp.astype(np.float32)/255
        prepared=time.perf_counter()
        outputs=self.rknn.inference(inputs=[inp],data_format=['nhwc'])
        inferred=time.perf_counter()
        if outputs is None:raise RuntimeError('NPU 未返回输出')
        self.npu_calls+=1
        decoded=decode_heads(outputs,self.imgsz,confidence)
        decoded_at=time.perf_counter();guard_ms=guard_decode_ms=0.
        defects=[score for c,xyxy,score in decoded if c>0]
        if self.verifier is not None and (not defects or min(defects)<.6):
            # .6 仅选择运算精度，不决定 PASS/NG，不抬高置信度或修改 .25/.4 门槛。
            normalized=inp.astype(np.float32) if self.meta.get('normalization')=='divide_255_on_cpu' else inp.astype(np.float32)/255
            outputs=self.verifier.run(None,{'images':np.ascontiguousarray(normalized.transpose(0,3,1,2))})
            guarded_at=time.perf_counter();guard_ms=(guarded_at-decoded_at)*1000
            decoded=decode_heads(outputs,self.imgsz,confidence);self.guard_calls+=1
            guard_decode_ms=(time.perf_counter()-guarded_at)*1000
        h,w=image.shape[:2];boxes=[]
        for category,xyxy,score in decoded:
            xyxy[[0,2]]=(xyxy[[0,2]]-left)/ratio;xyxy[[1,3]]=(xyxy[[1,3]]-top)/ratio
            xyxy[[0,2]]=xyxy[[0,2]].clip(0,w);xyxy[[1,3]]=xyxy[[1,3]].clip(0,h)
            if xyxy[2]>xyxy[0] and xyxy[3]>xyxy[1]:
                boxes.append(Box(category,*map(float,xyxy),confidence=score,source='yolo_suggestion',model_version=self.version))
        self.last_raw_timings={'preprocess':(prepared-started)*1000,'npu':(inferred-prepared)*1000,
            'decode':(decoded_at-inferred)*1000,'fp32_verification':guard_ms,'fp32_decode':guard_decode_ms}
        return boxes

    def runtime_info(self):
        return {'device':'npu','name':'RK3588 NPU (3 cores) + CPU FP32 verification' if self.verifier is not None else 'RK3588 NPU (3 cores)',
                'imgsz':self.imgsz,'precision':self.meta.get('precision','FP16')+(' + guarded FP32' if self.verifier is not None else ''),
                'backend':'RKNN 2.2.0','npu_calls':self.npu_calls,'fp32_guard_calls':self.guard_calls,'raw_timings_ms':self.last_raw_timings,
                'rotation_review_enabled':self.rotation_review_enabled}

    def close(self):
        if getattr(self,'rknn',None) is not None:self.rknn.release();self.rknn=None
