"""仅稳定预览圆圈；测量数值、判定和保存记录始终使用当前帧结果。"""
from collections import deque
import numpy as np


class CirclePreviewFilter:
    def __init__(self):
        self.samples = deque(maxlen=3)
        self.context = None
        self.timestamp = None

    def reset(self):
        self.samples.clear()
        self.context = self.timestamp = None

    def update(self, center, diameter, context, timestamp):
        if center is None or diameter is None or not np.isfinite([*center, diameter]).all() or diameter <= 0:
            self.reset()
            return None
        sample = np.array([*center, diameter/2], dtype=float)
        if (context != self.context or self.timestamp is None or not 0 <= timestamp-self.timestamp <= .5
                or self.samples and (np.linalg.norm(sample[:2]-self.samples[-1][:2]) > 3
                                     or abs(sample[2]-self.samples[-1][2]) > 2)):
            self.samples.clear()
        self.context, self.timestamp = context, timestamp
        self.samples.append(sample)
        result = np.median(np.asarray(self.samples), axis=0)
        return tuple(result[:2]), float(result[2])
