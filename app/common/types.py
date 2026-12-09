from dataclasses import dataclass, field, asdict
from typing import Protocol
import math

CLASSES = ("gear", "missing_tooth", "surface_pit", "contamination")
CLASS_LABELS = ("gear（齿轮）", "missing_tooth（缺齿 / 崩齿）", "surface_pit（表面凹坑）", "contamination（污渍）")
STATUSES = ("unlabeled", "suggested", "manual_pending", "approved")
STATUS_ZH = {"unlabeled": "未标注", "suggested": "自动建议待审核", "manual_pending": "人工已标注待审核", "approved": "已审核通过"}


@dataclass
class Box:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float | None = None
    source: str = "human"
    model_version: str | None = None

    def validate(self, width, height):
        values = (self.x1, self.y1, self.x2, self.y2)
        if self.class_id not in range(4) or not all(math.isfinite(v) for v in values):
            raise ValueError("类别或坐标无效")
        if not (0 <= self.x1 < self.x2 <= width and 0 <= self.y1 < self.y2 <= height):
            raise ValueError("检测框越界或面积为零")
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("置信度无效")

    def yolo(self, width, height):
        self.validate(width, height)
        return f"{self.class_id} {(self.x1+self.x2)/2/width:.8f} {(self.y1+self.y2)/2/height:.8f} {(self.x2-self.x1)/width:.8f} {(self.y2-self.y1)/height:.8f}"

    def dict(self):
        return asdict(self)


@dataclass
class Prediction:
    boxes: list[Box] = field(default_factory=list)
    elapsed_ms: float = 0
    model_version: str = ""
    reliable: bool = True
    diagnostics: dict = field(default_factory=dict)


class InferenceBackend(Protocol):
    def predict(self, image, confidence: float = .25) -> Prediction: ...


class AnnotationProvider(Protocol):
    """Grounding DINO、SAM 或 CVAT 适配器统一返回像素坐标建议框。"""
    def suggest(self, image) -> list[Box]: ...
