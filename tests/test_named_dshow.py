"""具名采集的身份边界；测试替身不打开任何摄像头。"""
import os
import pytest
from app.camera.sources import OpenCVCameraSource

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows DirectShow 接口")


def test_dcxin_uses_named_identity_and_never_index_fallback(monkeypatch):
    device = {"index": 0, "name": "DCXIN Camera", "device_id": "external-device"}
    monkeypatch.setattr("app.camera.sources.dshow_devices", lambda: [device])
    monkeypatch.setattr("app.camera.sources.cv2.VideoCapture", lambda *args: pytest.fail("不应打开编号回退"))
    import app.camera.named_dshow as named
    calls = []

    class FakeCapture:
        def __init__(self, selected, width, height, fps):
            calls.append((selected, width, height, fps))
        def open(self): pass
        def read(self): return True, "frame"
        def settings(self): return {"device_id": "external-device"}
        def apply(self, key, value): return {"key": key, "actual": value}
        def close(self): calls.append("closed")

    monkeypatch.setattr(named, "NamedDShowCapture", FakeCapture)
    source = OpenCVCameraSource(0, 1920, 1080, 30)
    source.open()
    assert calls[0] == (device, 1920, 1080, 30)
    assert source.read() == (True, "frame")
    assert source.settings()["device_id"] == "external-device"
    assert source.apply("exposure", -6)["actual"] == -6
    source.close()
    assert calls[-1] == "closed"


def test_named_open_failure_does_not_switch_to_builtin(monkeypatch):
    monkeypatch.setattr("app.camera.sources.dshow_devices", lambda: [{"index": 0, "name": "DCXIN Camera", "device_id": "external"}])
    monkeypatch.setattr("app.camera.sources.cv2.VideoCapture", lambda *args: pytest.fail("不应打开其他后端"))
    import app.camera.named_dshow as named
    class FailedCapture:
        def __init__(self, *args): pass
        def open(self): raise RuntimeError("test failure")
        def close(self): pass
    monkeypatch.setattr(named, "NamedDShowCapture", FailedCapture)
    source = OpenCVCameraSource()
    with pytest.raises(RuntimeError, match="test failure"):
        source.open()
    source.close()


def test_duplicate_names_are_rejected_before_capture(monkeypatch):
    import app.camera.named_dshow as named
    first = {"index": 0, "name": "DCXIN Camera", "device_id": "external"}
    monkeypatch.setattr(named, "dshow_devices", lambda: [first, {**first, "device_id": "other"}])
    monkeypatch.setattr(named, "NamedCameraControl", lambda *args: pytest.fail("不应绑定有歧义的设备"))
    with pytest.raises(RuntimeError, match="歧义"):
        named.NamedDShowCapture(first, 1920, 1080, 30).open()
