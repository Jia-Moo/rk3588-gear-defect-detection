"""将阻塞的 RKNN 调用放到独立进程，与当前帧校正并行；不缓存预测。"""
import multiprocessing as mp
import os
from app.inference.backend import PyTorchYOLOBackend


def _serve(connection,weights,geometry_profile):
    backend=None
    try:
        import cv2
        cv2.setNumThreads(2)
        from app.inference.rknn_backend import RKNNBackend
        backend=RKNNBackend(weights,'npu',geometry_profile)
        connection.send(('ready',backend.version,backend.imgsz,backend.runtime_info()))
        while True:
            request=connection.recv()
            if request[0]=='close':break
            if request[0]!='predict':raise ValueError('未知 NPU 请求')
            _,image,confidence=request
            boxes=backend._predict_raw(image,confidence)
            connection.send(('result',boxes,{**backend.runtime_info(),'worker_pid':os.getpid()}))
    except EOFError:pass
    except Exception as exc:
        try:connection.send(('error',str(exc)))
        except (EOFError,OSError):pass
    finally:
        if backend is not None:backend.close()
        connection.close()


class RKNNProcessBackend(PyTorchYOLOBackend):
    supports_preparation_overlap=True
    def __init__(self,weights,device='npu',geometry_profile='flank_v6'):
        context=mp.get_context('spawn');self.connection,remote=context.Pipe()
        self.process=context.Process(target=_serve,args=(remote,str(weights),geometry_profile),daemon=True)
        self.process.start();remote.close();self.geometry_profile=geometry_profile
        try:
            reply=self._receive(30)
            if reply[0]!='ready':raise RuntimeError(str(reply))
            _,self.version,self.imgsz,self._runtime=reply
            self.rotation_review_enabled=self._runtime.get('rotation_review_enabled',True)
        except Exception:
            self.close();raise

    def _receive(self,timeout):
        if not self.connection.poll(timeout):raise RuntimeError('NPU 子进程响应超时')
        reply=self.connection.recv()
        if reply[0]=='error':raise RuntimeError(reply[1])
        return reply

    def _predict_raw(self,image,confidence):
        return self._predict_raw_with_callback(image,confidence,None)

    def _predict_raw_with_callback(self,image,confidence,callback):
        self.connection.send(('predict',image,confidence))
        error=None
        if callback is not None:
            try:callback()
            except Exception as exc:error=exc
        # 即使预计算失败也收完本次响应，避免下一帧读到上一帧预测。
        reply=self._receive(15)
        if reply[0]!='result':raise RuntimeError('NPU 返回协议不符')
        _,boxes,self._runtime=reply
        if error is not None:raise error
        return boxes

    def runtime_info(self):return self._runtime

    def close(self):
        try:
            if self.process.is_alive():self.connection.send(('close',))
        except (OSError,EOFError):pass
        self.process.join(2)
        if self.process.is_alive():self.process.terminate();self.process.join(2)
        self.connection.close()
