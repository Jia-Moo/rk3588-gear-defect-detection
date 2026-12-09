"""可选的逐结果验收记录；不写入采集数据集。"""
import json
import time


class ResultTrace:
    def __init__(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.file=path.open('x',encoding='utf8',buffering=1)

    def write(self,record):
        if self.file.closed:return  # 关闭窗口后仍可能收到已排队的线程结束通知。
        self.file.write(json.dumps({'observed_monotonic':time.perf_counter(),**record},ensure_ascii=False,separators=(',',':'))+'\n')

    def close(self):
        self.file.close()
