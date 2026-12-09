"""标注、导出和推理统一采用的识别区坐标约定。"""
ROI_SPACE = "rectified_board_roi"
SYNTHETIC_ROI_SPACE = "synthetic_roi"


def is_region(record):
    return record.get("image_space") == ROI_SPACE or (
        record.get("image_space") == SYNTHETIC_ROI_SPACE
        and record.get("provenance") == "SYNTHETIC TEST DATA")


def require_region(record):
    if not is_region(record):
        raise ValueError("此记录是全景原图或旧数据；请重新采集校正识别区后标注，不能沿用全景标签")
