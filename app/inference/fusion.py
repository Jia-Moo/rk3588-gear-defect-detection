def fuse(prediction, measurement, defect_threshold=.4):
    if prediction is None or not prediction.reliable:
        return "UNKNOWN"
    gears = [b for b in prediction.boxes if b.class_id == 0]
    defects = [b for b in prediction.boxes if b.class_id > 0 and (b.confidence or 0) >= defect_threshold]
    if not gears:
        return "UNKNOWN" if defects else "NO PART"
    if len(gears) != 1:
        return "UNKNOWN"  # 单工件工位，不能把一项外径分配给多个工件。
    if defects or measurement.status == "NG":
        return "NG"
    # 有真实缺齿轮廓证据时，低于模型NG门槛的候选也不能被当作正常。
    # 不抬高模型概率、不降低NG门槛，交由复核。
    if prediction.diagnostics.get("independent_review", 0) or prediction.diagnostics.get("gaps", 0):
        return "REVIEW"
    if measurement.status != "PASS":
        return "MEASUREMENT UNAVAILABLE"
    return "PASS"  # 仅表示当前模型和阈值下的通过，非无缺陷保证。
