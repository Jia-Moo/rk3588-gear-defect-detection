"""按实际毫米值判定尺寸，不作为模型缺陷类别。"""
import math


def size_status(diameter,nominal,tolerance):
    if diameter is None or not all(math.isfinite(v) for v in (diameter,nominal,tolerance)) or tolerance<0:
        return '待测量'
    if diameter<nominal-tolerance:return '偏小'
    if diameter>nominal+tolerance:return '偏大'
    return '刚好'
