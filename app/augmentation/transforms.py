from dataclasses import dataclass, asdict
import cv2
import numpy as np


@dataclass
class Settings:
    brightness: float = 0
    contrast: float = 1
    gamma: float = 1
    saturation: float = 1
    noise: float = 0
    blur: int = 0
    temperature: float = 0
    seed: int = 42

    def dict(self):
        return asdict(self)


def enhance(image, settings: Settings):
    if settings.gamma <= 0:
        raise ValueError("Gamma 必须大于 0")
    out = np.clip(image.astype(np.float32)*settings.contrast + settings.brightness, 0, 255)
    out = 255 * (out/255) ** (1/settings.gamma)
    out[:, :, 0] -= settings.temperature
    out[:, :, 2] += settings.temperature
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1]*settings.saturation, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if settings.noise > 0:
        out += np.random.default_rng(settings.seed).normal(0, settings.noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if settings.blur > 0:
        k = int(settings.blur)*2 + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out
