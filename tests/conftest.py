import os
from pathlib import Path
from uuid import uuid4
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_configure(config):
    # Windows 系统临时目录可能被其他账户的 pytest 运行占用，使用工程内独立目录。
    if config.option.basetemp is None:
        parent = Path(__file__).resolve().parents[1] / "runs/test-temp"
        parent.mkdir(parents=True, exist_ok=True)
        config.option.basetemp = str(parent / uuid4().hex)
