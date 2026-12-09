from dataclasses import dataclass, field
from functools import lru_cache
import time
import cv2
import numpy as np
from app.measurement import numeric_kernels
from app.common.statistics import linear_percentile


@dataclass
class Measurement:
    diameter_px: float | None = None
    diameter_mm: float | None = None
    center: tuple | None = None
    residual_px: float | None = None
    reason: str = ""
    status: str = "MEASUREMENT UNAVAILABLE"
    coordinate_space: str = "original_or_undistorted"
    calibration_details: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    fitted_diameter_px: float | None = None
    fitted_diameter_mm: float | None = None
    span_endpoints: tuple | None = None
    diameter_method: str = "fitted_circle"
    maximum_span_px: float | None = None
    maximum_span_mm: float | None = None
    enclosing_center: tuple | None = None
    enclosing_diameter_px: float | None = None
    enclosing_diameter_mm: float | None = None

    def preview_circle(self):
        """跨距模式显示可信齿顶外包圆；平均圆模式仍显示原最小二乘圆。"""
        if self.diameter_method == 'max_span':
            return self.enclosing_center,self.enclosing_diameter_px,'可信齿顶外包圆'
        return self.center,self.fitted_diameter_px,'平均拟合圆'

    def preview_circle_mm(self):
        return self.enclosing_diameter_mm if self.diameter_method == 'max_span' else self.fitted_diameter_mm


@dataclass
class ForegroundFrame:
    """仅供同一图像对象复用的实体分割；失败结果也共享，禁止借用旧帧。"""
    image: object
    contour: object = None
    mask: object = None
    quality: dict = field(default_factory=dict)
    error: str = ''
    elapsed_ms: float = 0.

    @classmethod
    def build(cls,image):
        result=cls(image);start=time.perf_counter()
        try:result.contour,result.mask=foreground(image,result.quality)
        except (ValueError,cv2.error) as exc:result.error=str(exc)
        result.elapsed_ms=(time.perf_counter()-start)*1000
        return result

    def get(self,image,quality=None):
        if image is not self.image:raise ValueError('分割结果不属于当前帧，禁止复用')
        if quality is not None:quality.update(self.quality)
        if self.error:raise ValueError(self.error)
        return self.contour,self.mask


def _distance_mask(distance,percentile99=None):
    span = max(float(linear_percentile(distance,99) if percentile99 is None else percentile99), .001)
    normalized = np.clip(distance/span*255, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _foreground_contrast(distance, filled):
    """用实体内部与边界外环的分离度核验通道，避免只比较全图极值。"""
    core = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
    ring = (cv2.dilate(filled, np.ones((11, 11), np.uint8)) > 0) & (filled == 0)
    if not np.any(core) or not np.any(ring):
        raise ValueError("轮廓边界无法核验")
    noise = max(.003, float(np.median(np.abs(distance[ring]-np.median(distance[ring]))))*1.4826)
    separation = float(np.median(distance[core])-np.median(distance[ring]))
    return separation/noise


def _foreground_signal(smooth, background, quality,signals=None):
    """颜色比例在均匀变暗时保持不变；没有可靠颜色差时仍使用明暗差。"""
    photometric = signals[0] if signals is not None else np.sqrt(np.mean(((smooth-background)/np.maximum(background, 24))**2, axis=2))
    photo_mask = _distance_mask(photometric)
    if signals is None:
        chroma = smooth/np.maximum(smooth.sum(axis=2, keepdims=True), 24)
        background_chroma = background/np.maximum(background.sum(axis=2, keepdims=True), 24)
        color_distance = np.sqrt(np.mean((chroma-background_chroma)**2, axis=2))
    else:
        color_distance=signals[1]
    border = np.concatenate([color_distance[:3].ravel(), color_distance[-3:].ravel(),
                             color_distance[:, :3].ravel(), color_distance[:, -3:].ravel()])
    color_signal = float(linear_percentile(color_distance, 99))
    color_noise = float(linear_percentile(border, 95))
    quality.update(segmentation="relative_brightness", color_signal=color_signal, color_noise=color_noise)
    if color_signal <= max(.025, 4*color_noise):
        return photometric, photo_mask

    color_mask = _distance_mask(color_distance,color_signal)
    color_contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    photo_contours, _ = cv2.findContours(photo_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not color_contours or not photo_contours:
        return photometric, photo_mask
    main = max(color_contours, key=cv2.contourArea)
    filled = np.zeros_like(color_mask)
    cv2.drawContours(filled, [main], -1, 255, cv2.FILLED)
    inside = filled > 0
    area = np.count_nonzero(inside)
    if area < color_mask.size*.008:
        return photometric, photo_mask
    references = []
    for contour in photo_contours:
        region = np.zeros_like(photo_mask)
        cv2.drawContours(region, [contour], -1, 255, cv2.FILLED)
        region = region > 0
        references.append((region, np.count_nonzero(region & inside)))
    reference, overlap = max(references, key=lambda entry: entry[1])
    # 局部色斑 / 表面花纹不能代替整个工件；颜色前景应覆盖同一明暗前景的主体。
    if overlap < .7*area or np.count_nonzero(reference & (color_mask > 0)) < .5*np.count_nonzero(reference):
        return photometric, photo_mask
    # 颜色通道不能隐藏旁边的灰色工件，继续利用明暗通道检查第二个显著物体。
    if any(np.count_nonzero(region) > .2*area and overlap < .2*np.count_nonzero(region)
           for region, overlap in references):
        raise ValueError("存在多个显著工件；请仅放置一个齿轮")
    color_contrast = _foreground_contrast(color_distance, filled)
    photo_contrast = _foreground_contrast(photometric, reference.astype(np.uint8)*255)
    quality.update(color_foreground_signal_to_noise=color_contrast,
                   brightness_foreground_signal_to_noise=photo_contrast)
    # 暗底上的浅色工件应由其可靠明暗边界定位；颜色比例在黑背景附近会扩张。
    # 用两通道已核验的共同主体判断材料极性，避免曝光改变后由色差信噪比分数抢占。
    shared = cv2.erode((reference & inside).astype(np.uint8)*255, np.ones((5, 5), np.uint8)) > 0
    photo_region = reference.astype(np.uint8)*255
    ring = (cv2.dilate(photo_region, np.ones((11, 11), np.uint8)) > 0) & ~reference
    if np.any(shared) and np.any(ring):
        difference = smooth-background
        lift = np.median(difference[shared], axis=0)
        surrounding = difference[ring]
        noise = np.maximum(1., 1.4826*np.median(np.abs(surrounding-np.median(surrounding, axis=0)), axis=0))
        bright_channels = int(np.count_nonzero(lift > 4*noise))
        quality.update(material_lift_bgr=lift.tolist(), material_noise_bgr=noise.tolist(),
                       material_bright_channels=bright_channels)
        if photo_contrast >= 4 and bright_channels >= 2:
            quality.update(channel_selection="verified_bright_material", material_polarity="brighter_than_background")
            return photometric, photo_mask
    # 黑墨在偏色照明下可能与蓝色工件具有相近的颜色比例，色差掩膜反而扩散。
    # 明暗通道必须独立通过原 4 倍信噪门槛且明显更可靠，才改用它的实体边界。
    if photo_contrast >= 4 and (color_contrast < 4 or photo_contrast > 2*color_contrast):
        quality["channel_selection"] = "stronger_brightness_boundary"
        return photometric, photo_mask
    quality["segmentation"] = "normalized_color"
    return color_distance, color_mask


def foreground(image, quality=None):
    """从四边估计纯色背景的照明变化，分离工件颜色 / 亮度差异。"""
    # 浮点降噪后再归一化，避免暗光下先量化灰度、阈值随一两个灰阶跳变。
    smooth = cv2.GaussianBlur(image.astype(np.float32), (5, 5), 0)
    h, w = smooth.shape[:2]
    bx, by = max(3, round(w*.035)), max(3, round(h*.035))
    left, right = np.median(smooth[:, :bx], axis=1), np.median(smooth[:, -bx:], axis=1)
    top, bottom = np.median(smooth[:by], axis=0), np.median(smooth[-by:], axis=0)
    left = cv2.GaussianBlur(left[:, None, :], (1, 15), 0)[:, 0]
    right = cv2.GaussianBlur(right[:, None, :], (1, 15), 0)[:, 0]
    top = cv2.GaussianBlur(top[None, :, :], (15, 1), 0)[0]
    bottom = cv2.GaussianBlur(bottom[None, :, :], (15, 1), 0)[0]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    corners = [np.median(smooth[:by, :bx], axis=(0, 1)), np.median(smooth[:by, -bx:], axis=(0, 1)),
               np.median(smooth[-by:, :bx], axis=(0, 1)), np.median(smooth[-by:, -bx:], axis=(0, 1))]
    # Coons 插值同时利用四边，允许水平、竖直和渐变照明；不把横贯背景的暗带当工件。
    signals=None
    if numeric_kernels.signals is not None:
        background,photo,color=numeric_kernels.signals(smooth,left,right,top,bottom,np.asarray(corners),x.ravel(),y.ravel())
        signals=(photo,color)
    else:
        background = (left[:, None, :]*(1-x) + right[:, None, :]*x + top[None, :, :]*(1-y)
                      + bottom[None, :, :]*y - ((1-x)*(1-y)*corners[0] + x*(1-y)*corners[1]
                      + (1-x)*y*corners[2] + x*y*corners[3]))
        background = np.clip(background, 0, 255)
    quality = {} if quality is None else quality
    distance, mask = _foreground_signal(smooth, background, quality,signals)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = mask.shape
    valid = [c for c in contours if cv2.contourArea(c) > w*h*.008]
    if not valid:
        raise ValueError("未找到足够大的外轮廓；请使用纯色高对比背景")
    valid.sort(key=cv2.contourArea, reverse=True)
    if len(valid) > 1 and cv2.contourArea(valid[1]) > cv2.contourArea(valid[0])*.2:
        raise ValueError("存在多个显著工件；请仅放置一个齿轮")
    contour = valid[0]
    x, y, cw, ch = cv2.boundingRect(contour)
    if min(x, y) < 3 or x+cw > w-3 or y+ch > h-3:
        raise ValueError("工件接触画面边缘，外径不可用")
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
    contrast = _foreground_contrast(distance, filled)
    quality["foreground_signal_to_noise"] = contrast
    if contrast < 4:
        raise ValueError("工件与背景对比度不足或噪声过强；请补光或换用高对比背景")
    return contour, mask


def fit_circle(points):
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack((2*x, 2*y, np.ones(len(points))))
    cx, cy, c = np.linalg.lstsq(design, x*x+y*y, rcond=None)[0]
    radius = np.sqrt(max(0, c+cx*cx+cy*cy))
    return np.array([cx, cy]), radius


def _sample_circles(samples):
    """三个非共线点的 FP64 解析圆；保持相同 RANSAC 样本和筛选门槛。"""
    a=samples[:,0].astype(np.float64);u=samples[:,1]-a;v=samples[:,2]-a
    det=2*(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    uu=np.sum(u*u,axis=1);vv=np.sum(v*v,axis=1)
    offset=np.column_stack(((uu*v[:,1]-vv*u[:,1])/det,(u[:,0]*vv-v[:,0]*uu)/det))
    return a+offset,np.sqrt(np.sum(offset*offset,axis=1))


@lru_cache(maxsize=128)
def _ransac_samples(count):
    """只缓存由点数与固定种子决定的采样序号，不缓存任何轮廓或拟合结果。"""
    rng = np.random.default_rng(42)
    indices = np.asarray([rng.choice(count, 3, replace=False) for _ in range(150)])
    indices.setflags(write=False)
    return indices


def _ransac_inliers(selected, center):
    """同一随机样本、同一最小二乘拟合；合并候选圆的数组运算。"""
    threshold = max(1.3, np.median(np.linalg.norm(selected-center, axis=1))*.006)
    samples = selected[_ransac_samples(len(selected))]
    u, v = samples[:, 1]-samples[:, 0], samples[:, 2]-samples[:, 0]
    nondegenerate = np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]) >= 5
    samples=samples[nondegenerate]
    best, best_count, best_score = None, 0, (-1, -1., -1)
    if len(samples):
        centers,radii=_sample_circles(samples)
        residual = np.abs(np.linalg.norm(selected[None, :, :]-centers[:, None, :], axis=2)-radii[:, None])
        inside = residual < threshold
        angles = (np.arctan2(selected[None, :, 1]-centers[:, None, 1],
                             selected[None, :, 0]-centers[:, None, 0])+np.pi)/(2*np.pi)
        bins = np.clip((angles*12).astype(int), 0, 11)
        # 每个候选仍独立统计12个方向，并严格按原样本次序解决同分候选。
        offset_bins = bins + np.arange(len(centers))[:, None]*12
        total = np.bincount(offset_bins.ravel(), minlength=len(centers)*12).reshape(-1, 12)
        supported = np.bincount(offset_bins[inside], minlength=len(centers)*12).reshape(-1, 12)
        coverage = np.count_nonzero(supported, axis=1)
        counts = inside.sum(axis=1)
        for i in np.flatnonzero((coverage >= 9) & (counts >= len(selected)*.55)):
            score = (int(counts[i]), float(np.mean(supported[i, total[i] > 0]/total[i, total[i] > 0])), int(coverage[i]))
            if score > best_score:
                best_score = score
                best, best_count = inside[i], counts[i]
    return best, best_count, threshold


def _localize_color_edges(image, points, center):
    """拟合局部边缘扩散曲线，避免把分割阈值的内缩边界当成实体边界。"""
    direction = points-center
    direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-6)
    steps = np.arange(-10, 10.001, .25, dtype=np.float32)
    grid = points[:, None, :]+direction[:, None, :]*steps[None, :, None]
    smooth = cv2.GaussianBlur(image.astype(np.float32), (3, 3), 0)
    chroma = smooth/np.maximum(smooth.sum(axis=2, keepdims=True), 24)
    profile = cv2.remap(chroma, grid[:, :, 0].astype(np.float32), grid[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    cue = profile[:, :8].mean(axis=1)-profile[:, -8:].mean(axis=1)
    amplitude = np.linalg.norm(cue, axis=1)
    projected = np.sum(profile*cue[:, None, :]/np.maximum(amplitude[:, None, None], .001), axis=2)
    projected -= projected.mean(axis=1, keepdims=True)
    shifts = np.repeat(np.arange(-6, 6.001, .25, dtype=np.float32), 6)
    widths = np.tile(np.array([.5, .8, 1.2, 1.8, 2.5, 3.5], np.float32), len(shifts)//6)
    templates = 1/(1+np.exp(np.clip((steps[None, :]-shifts[:, None])/widths[:, None], -30, 30)))
    templates -= templates.mean(axis=1, keepdims=True)
    correlation = projected @ templates.T
    score = np.maximum(correlation, 0)**2/np.maximum(
        np.sum(projected**2, axis=1)[:, None]*np.sum(templates**2, axis=1)[None, :], 1e-12)
    best = np.argmax(score, axis=1)
    good = (score[np.arange(len(points)), best] > .9) & (amplitude > .02)
    return (points+direction*shifts[best, None])[good]


def _angular_tip_peaks(points, center):
    """逐方向选局部齿顶峰，避免阴影侧的密集边缘点主导整个圆。"""
    if len(points) < 24:
        raise ValueError("可可靠定位的实体边缘点不足")
    radii = np.linalg.norm(points-center, axis=1)
    angles = (np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0])+2*np.pi) % (2*np.pi)
    bins = np.floor(angles/(2*np.pi)*720).astype(int) % 720
    rays = np.full(720, -np.inf)
    np.maximum.at(rays, bins, radii)
    good = np.flatnonzero(np.isfinite(rays))
    rays = np.interp(np.arange(720), np.concatenate([good-720, good, good+720]), np.tile(rays[good], 3))
    local = np.maximum.reduce([np.roll(rays, k) for k in range(-6, 7)])
    return points[(radii >= np.quantile(radii, .6)) & (radii >= local[bins]-.5)]


def _maximum_tip_span(points):
    """可信齿顶凸包的最大跨距，与卡尺测量外侧尺寸的定义对应。"""
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2).astype(float)
    delta = hull[:, None, :]-hull[None, :, :]
    squared = np.sum(delta*delta, axis=2)
    i, j = np.unravel_index(np.argmax(squared), squared.shape)
    return float(np.sqrt(squared[i, j])), (tuple(hull[i]), tuple(hull[j]))


def measure(image, calibration=None, nominal=60., tolerance=.5, diameter_mode="fitted_circle", foreground_frame=None):
    quality = {}
    try:
        if diameter_mode not in ("fitted_circle", "max_span"):
            raise ValueError("外径测量定义无效")
        if calibration:
            image = calibration.correct(image)
        contour, _ = foreground_frame.get(image,quality) if foreground_frame is not None else foreground(image, quality)
        points = contour[:, 0].astype(float)
        moments = cv2.moments(contour)
        center = np.array([moments["m10"]/moments["m00"], moments["m01"]/moments["m00"]])
        # 径向上包络迭代寻找齿顶点；缺齿和齿根不参与最终圆拟合。
        selected = points
        for _ in range(4):
            radius = np.linalg.norm(points-center, axis=1)
            cut = np.quantile(radius, .78)
            selected = points[radius >= cut]
            center, _ = fit_circle(selected)
        if quality.get("segmentation") == "normalized_color":
            localized = _localize_color_edges(image, points, center)
            quality.update(edge_localization="color_edge_spread", localized_edge_points=len(localized))
            selected = _angular_tip_peaks(localized, center)
        if len(selected) < 24:
            raise ValueError("有效齿顶点太少")
        # 确定性 RANSAC，剔除毛刺和局部异常。
        best, best_count, threshold = _ransac_inliers(selected, center)
        quality.update(fit_inlier_fraction=best_count/len(selected), fit_threshold_px=float(threshold),
                       required_inlier_fraction=.55, selected_tip_points=len(selected))
        if best is None or best_count < len(selected)*.55:
            raise ValueError("齿顶圆拟合不稳定，轮廓噪声或透视过大")
        center, radius = fit_circle(selected[best])
        residual = np.abs(np.linalg.norm(selected[best]-center, axis=1)-radius)
        angles = np.arctan2(selected[best, 1]-center[1], selected[best, 0]-center[0])
        occupied = np.unique(((angles+np.pi)/(2*np.pi)*12).astype(int).clip(0, 11))
        quality.update(angular_sectors=len(occupied), required_angular_sectors=9)
        if len(occupied) < 9:
            raise ValueError("齿顶覆盖角度不足，不能可靠估计外径")
        span, endpoints = _maximum_tip_span(selected[best])
        # 与最大跨距共用已通过原RANSAC和方向覆盖核验的同一组点。
        # 外包圆描述这些点的外缘，不更改平均拟合圆、尺寸定义或缺齿判定。
        enclosing_center,enclosing_radius=cv2.minEnclosingCircle(selected[best].astype(np.float32))
        result = Measurement(span if diameter_mode == "max_span" else 2*radius,
                             center=tuple(center), residual_px=float(np.sqrt(np.mean(residual**2))),
                             reason="未标定：只提供像素测量", quality=quality,
                             fitted_diameter_px=2*radius, maximum_span_px=span, span_endpoints=endpoints,
                             diameter_method=diameter_mode,
                             enclosing_center=tuple(enclosing_center),enclosing_diameter_px=2*enclosing_radius)
        if calibration and calibration.mm_per_pixel:
            result.diameter_mm = result.diameter_px * calibration.mm_per_pixel
            result.fitted_diameter_mm = result.fitted_diameter_px * calibration.mm_per_pixel
            result.maximum_span_mm = result.maximum_span_px * calibration.mm_per_pixel
            result.enclosing_diameter_mm = result.enclosing_diameter_px * calibration.mm_per_pixel
            result.status = "PASS" if abs(result.diameter_mm-nominal) <= tolerance else "NG"
            result.reason = "外径定义："+("可信齿顶最大跨距" if diameter_mode == "max_span" else "拟合齿顶圆平均直径")+"；另一项单独记录，真实精度需用卡尺验证"
        return result
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        return Measurement(reason=str(exc), quality=quality)


def measure_on_board(plane_result, nominal=60., tolerance=.5, foreground_frame=None):
    """只消费当前帧的平面解算；失败时不回退到旧的固定比例。"""
    if plane_result is None:
        return Measurement(reason="缺少当前帧的标记解算，禁止回退旧比例", coordinate_space="rectified_board_roi")
    if not plane_result.valid or plane_result.rectified is None:
        return Measurement(reason=plane_result.reason, coordinate_space="rectified_board_roi",
                           calibration_details=plane_result.details.copy())
    from app.calibration.service import Calibration
    image = plane_result.rectified
    cal = Calibration(mm_per_pixel=plane_result.details["mm_per_pixel"], image_size=list(image.shape[1::-1]))
    result = measure(image, cal, nominal, tolerance, plane_result.details.get("diameter_mode", "fitted_circle"),foreground_frame)
    result.coordinate_space = "rectified_board_roi"
    result.calibration_details = plane_result.details.copy()
    if result.diameter_mm is not None:
        result.reason = "当前帧标记板校正；"+result.reason
    return result
