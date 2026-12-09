"""启动线程前统一配置原生图像算子的并行度。"""
import os
import sys
import cv2


def configure_runtime():
    # Ultralytics导入会重置OpenCV线程设置；在任何相机/校正工作线程启动前完成导入。
    try:
        import ultralytics
    except ImportError:
        pass
    requested=int(os.environ.get('GEARVISION_OPENCV_THREADS','4'))
    cv2.setNumThreads(max(1,min(requested,os.cpu_count() or 1)))
    # 降低Python工作线程占用解释器时，界面确认与其他流水线阶段的等待时间。
    sys.setswitchinterval(.001)
