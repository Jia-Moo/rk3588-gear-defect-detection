# GearVision · RK3588 齿轮缺陷检测

GearVision 是一套面向 3D 打印齿轮的视觉检测实验平台。Windows 端负责相机采集、标注、训练和评估。RK3588 端通过 RKNN 在 NPU 上执行实时推理，两端共用 PySide6 界面、工件定位、缺陷复核和外径测量流程。

模型标注四类对象 `gear`（齿轮）、`missing_tooth`（缺齿或崩齿）、`surface_pit`（表面凹坑）和 `contamination`（污渍）。外径通过 OpenCV 轮廓拟合和齿顶几何计算。毫米值依赖相机内参、平面标记和已校验的比例。

## Windows

安装 64 位 Python 3.11 或 3.12，在仓库根目录打开 PowerShell：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install.ps1
.\start_demo.bat
```

演示使用明确标注的合成图和独立数据库。实拍时运行 `start.bat`，在采集页打开相机。在实时检测页使用预置权重 `models/gear_defects_selected_20261102.pt`，按机器选择 `cpu` 或 CUDA 设备。具名 DirectShow 相机采集需要 PATH 中的 FFmpeg。

启用 PyTorch 模型推理、评估或训练时安装对应依赖。使用兼容的 NVIDIA GPU 时去掉 `-CPU`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_training.ps1 -CPU
& .venv/Scripts/python.exe -m pytest -q
```

## RK3588

项目部署环境为 Debian 12 ARM64、Python 3.11 和 RKNN Lite2/Runtime 2.2.0。板端应先具备与发行版及 NPU 驱动匹配的 RKNN Runtime，并在系统 Python 中能导入 `rknnlite`。在板端图形桌面的终端里执行以下命令。

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements/rk3588.txt
.venv/bin/python -c 'from rknnlite.api import RKNNLite'
./start_rk3588.sh
```

`configs/rk3588.yaml` 默认使用 640×640 INT8 模型 `models/gear_defects_crop_int8_normal_640.rknn`。连接 USB 摄像头后，在采集页选择设备和分辨率，并按现场条件执行[标定](docs/fiducial_calibration.md)。入口会自动尝试打开唯一的 DCXIN 相机，其他型号可在界面手动选择。板端原生加速库可通过 `sh app/calibration/native_apriltag/build.sh` 构建，需要 C++ 编译器、`pkg-config` 和 OpenCV 开发包。

可直接对随仓库发布的固定验证集和测试集执行 NPU 回归，以下命令不需要摄像头。

```sh
.venv/bin/python scripts/verify_rknn.py \
  models/gear_defects_crop_int8_normal_640.rknn datasets/gear-inspection \
  runs/rk3588-regression.json --ng 0.30
```

## 数据、样件和实验记录

| 内容 | 位置 |
| --- | --- |
| 两端共用源码、测试和平台配置 | [app](app/)、[tests](tests/)、[configs](configs/) |
| PyTorch 和 RKNN 模型与校验值 | [models](models/) |
| 312 张工件识别区图像、YOLO 标签及训练标注元数据 | [datasets/gear-inspection](datasets/gear-inspection/) |
| 标定底纸、五种外径齿轮和支架 STL | [output](output/) |
| 训练、模型评估及端到端实验记录 | [实验结果](docs/results.md)、[results](results/) |
| 早期 OpenCV 划痕检测实验 | [examples/classic-opencv](examples/classic-opencv/) |

识别区数据保留原来的训练／验证／测试划分（198／57／57 张）。新设备需要重新采集和标定。归档中 Windows 在固定 57 张测试图上的 mAP50 为 0.98409，RK3588 最终现场测试窗口的整链路更新速率为 11.04 FPS。两者来自不同实验条件，测试覆盖范围见[实验结果](docs/results.md)。

其他资料见 [Windows 操作手册](docs/user-guide.md)、[标注指南](docs/annotation_guide.md)和 [RK3588 优化记录](docs/RK3588整链路三次优化验收_20261103.md)。

## 许可证

项目按 [GNU AGPL-3.0](LICENSE) 发布。随附的 OpenCV 移植代码保留原始许可和版权声明。RKNN 驱动、Runtime 及其他外部依赖适用其各自的许可证。详见 [第三方代码说明](THIRD_PARTY_NOTICES.md)。
