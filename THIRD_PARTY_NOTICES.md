# 第三方代码与模型

- YOLO11 的架构、预训练权重和训练工具来自 [Ultralytics](https://www.ultralytics.com/license)。本项目的训练脚本及已训练模型随项目按 AGPL-3.0 发布。公开版 PyTorch 检查点只改动路径元数据和 ZIP 封装，张量保持一致。
- `app/calibration/native_apriltag/` 包含来自 OpenCV 的标记检测代码。原始文件中的版权声明和 [OpenCV 许可证](app/calibration/native_apriltag/LICENSE-OpenCV.txt) 随源码提供。
- RKNN 模型通过 [Rockchip RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2) 生成。板端的驱动、Toolkit2 和 Lite2/Runtime 由适用的系统发行版或供应商提供。
