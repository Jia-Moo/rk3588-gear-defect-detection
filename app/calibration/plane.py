"""已标定镜头下的逐帧标记板坐标解算与测量平面校正。"""
from dataclasses import dataclass, field
import cv2
import numpy as np
from app.calibration.targets import TARGETS, TargetSpec, dictionary


def gray_percentile95(image):
    """uint8直方图精确分位数，保持NumPy线性插值定义。"""
    if image.size>2**24:return float(np.percentile(image,95))
    counts=cv2.calcHist([image],[0],None,[256],[0,256]).ravel().astype(np.int64)
    cumulative=np.cumsum(counts)
    position=.95*(image.size-1)
    lo=int(np.floor(position));hi=int(np.ceil(position))
    values=np.searchsorted(cumulative,[lo+1,hi+1])
    fraction=position-lo
    return float(values[1]-(values[1]-values[0])*(1-fraction)) if fraction>=.5 else float(values[0]+(values[1]-values[0])*fraction)


def needs_low_light_assist(gray):
    """精确判定95分位数是否低于85；只在跨阈值插值的边界情况计算完整直方图。"""
    position=.95*(gray.size-1)
    low,high=int(np.floor(position)),int(np.ceil(position))
    below=cv2.countNonZero(cv2.inRange(gray,0,84))
    if below>high:return True
    if below<=low:return False
    return gray_percentile95(gray)<85


@dataclass
class PlaneOptions:
    paper: str = "A4"
    scale_xy: tuple = (1., 1.)
    print_confirmed: bool = False
    plane_mode: str = "unconfirmed"
    height_mm: float = 0.
    pixels_per_mm: float = 4.
    max_tilt_deg: float = 15.
    diameter_mode: str = "fitted_circle"


@dataclass
class PlaneResult:
    valid: bool = False
    reason: str = "测量基准未识别"
    details: dict = field(default_factory=dict)
    rectified: object = None
    overlay: object = None
    _overlay_base: object = field(default=None,repr=False,compare=False)
    _overlay_markers: object = field(default=None,repr=False,compare=False)
    _overlay_ids: object = field(default=None,repr=False,compare=False)
    _overlay_polygon: object = field(default=None,repr=False,compare=False)

    def ensure_overlay(self):
        """需要显示或保存时才绘制本结果所属帧，不读取其他帧或当前界面参数。"""
        if self.overlay is None and self._overlay_base is not None:
            self.overlay=self._overlay_base.copy()
            if self._overlay_ids is not None:
                cv2.aruco.drawDetectedMarkers(self.overlay,self._overlay_markers,self._overlay_ids)
            if self._overlay_polygon is not None:
                cv2.polylines(self.overlay,[self._overlay_polygon],True,(0,180,0),2)
            self._overlay_base=None
        return self.overlay


class PlaneEstimator:
    def __init__(self,fast_markers=True,proposal_scale=1.):
        parameters = cv2.aruco.DetectorParameters()
        # 基于四边直线定位角点，比小邻域亚像素法更不易被暗光噪点拉偏。
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(dictionary(), parameters)
        from app.calibration.apriltag_native import ExactAprilTag
        self.native_detector=ExactAprilTag.optional(parameters,dictionary())
        proposal=cv2.aruco.DetectorParameters()
        proposal.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_NONE
        self.proposal_detector=cv2.aruco.ArucoDetector(dictionary(),proposal)
        self.fast_markers=fast_markers
        if proposal_scale not in (1.,.5):raise ValueError('标记候选比例仅支持 1 或 0.5')
        self.proposal_scale=proposal_scale
        self.clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))

    def detect_current_markers(self,image,spec):
        """当前帧找候选，保留全分辨率和原坐标核验；不使用旧坐标。"""
        if self.fast_markers:
            proposal_image=cv2.resize(image,None,fx=self.proposal_scale,fy=self.proposal_scale,interpolation=cv2.INTER_AREA) if self.proposal_scale!=1. else image
            candidates,ids,_=self.proposal_detector.detectMarkers(proposal_image)
            if self.proposal_scale!=1.:candidates=[c/self.proposal_scale for c in candidates]
            if ids is not None and 8<=len(ids)<=32 and set(spec.measurement_ids).issubset(set(ids.ravel())):
                search_image=np.full_like(image,255)
                rectangles=[]
                for candidate in candidates:
                    x,y,w,h=cv2.boundingRect(candidate)
                    padding=max(24,round(max(w,h)*.25))
                    # 与全图分块阈值网格对齐，避免局部原点改变二值边界与角点位置。
                    x0,y0=max(0,x-padding)//8*8,max(0,y-padding)//8*8
                    x1=min(image.shape[1],(x+w+padding+7)//8*8)
                    y1=min(image.shape[0],(y+h+padding+7)//8*8)
                    search_image[y0:y1,x0:x1]=image[y0:y1,x0:x1]
                    rectangles.append([x0,y0,x1,y1])
                if self.native_detector is not None:
                    try:
                        result=self.native_detector.detect(search_image,rectangles,ids.ravel())
                    except (cv2.error,ValueError,OverflowError):
                        result=None
                    if result is not None:return result[0],result[1],'current_frame_sparse_global_coordinates'
                refined,found,_=self.detector.detectMarkers(search_image)
                if found is not None and sorted(found.ravel())==sorted(ids.ravel()):
                    return refined,found,'current_frame_masked_full_resolution'
        corners,ids,_=self.detector.detectMarkers(image)
        return corners,ids,'full_frame_apriltag'

    def process(self, raw, calibration, options: PlaneOptions,render_overlay=True):
        # 成功路径随即生成去畸变叠加图，避免提前复制一份不会使用的全景。
        result = PlaneResult(_overlay_base=raw)
        try:
            spec = TARGETS[options.paper]
            if calibration.camera_matrix is None or calibration.distortion is None:
                raise ValueError("尚无有效镜头内参；请先进行 ChArUco 标定或载入内参")
            corrected = calibration.correct(raw)
            result._overlay_base=corrected
            gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
            low_light = needs_low_light_assist(gray)
            detection = self.clahe.apply(cv2.GaussianBlur(gray, (3, 3), 0)) if low_light else gray
            corners, ids, search = self.detect_current_markers(detection,spec)
            if ids is None:
                raise ValueError("未检测到测量板标记")
            ids = ids.flatten().tolist()
            result._overlay_markers=corners
            result._overlay_ids=np.asarray(ids,np.int32)
            other = [s.paper for s in TARGETS.values() if s.paper != spec.paper and set(ids) & set(s.measurement_ids)]
            if other:
                raise ValueError(f"检测到 {other[0]} 测量板，当前选择 {spec.paper}；禁止套用错误纸型")
            objects, pixels, visible = [], [], []
            points = spec.marker_points(options.scale_xy)
            for marker_id, c in zip(ids, corners):
                if marker_id in points:
                    if marker_id in visible:
                        raise ValueError("出现重复编号标记，无法确定真实位置")
                    visible.append(marker_id)
                    objects.extend(points[marker_id])
                    pixels.extend(c.reshape(4, 2))
            result.details.update(board_id=spec.board_id, paper=spec.paper, marker_ids=visible,
                low_light_assist=low_light, marker_corner_method="apriltag_lines",
                marker_search=search,
                diameter_mode=options.diameter_mode,
                print_scale_xy=list(options.scale_xy), plane_mode=options.plane_mode,
                height_mm=options.height_mm if options.plane_mode == "height_compensated" else 0., output_pixels_per_mm=options.pixels_per_mm,
                coordinate_space="rectified_board_roi", calibration_rms_px=calibration.rms)
            if len(visible) < 4:
                raise ValueError(f"仅识别 {len(visible)} 个本板标记；至少需要 4 个分散标记")
            if not options.print_confirmed:
                raise ValueError("已识别图案，但尚未确认打印实测尺寸；毫米判定不可用")
            if options.plane_mode not in ("coplanar", "height_compensated"):
                raise ValueError("尚未确认齿顶测量平面；请选择等高或录入实测高度补偿")
            if options.plane_mode == "height_compensated" and options.height_mm <= 0:
                raise ValueError("高度补偿需要录入大于 0 的实测齿顶高度")
            if not (.1 <= options.pixels_per_mm <= 10) or any(not np.isfinite(v) or v <= 0 for v in options.scale_xy):
                raise ValueError("测量板比例参数无效")
            objects = np.asarray(objects, np.float64)
            pixels = np.asarray(pixels, np.float64)
            homography, mask = cv2.findHomography(objects[:, :2], pixels, cv2.RANSAC, 2.)
            if homography is None or mask is None or np.mean(mask) < .8:
                raise ValueError("标记角点几何不一致，可能错位、纸面不平或遮挡")
            good = mask.ravel().astype(bool)
            objects, pixels = objects[good], pixels[good]
            if len(objects) < 12:
                raise ValueError("有效角点不足")
            x, y, w, h = spec.roi
            sx, sy = options.scale_xy
            roi_world = np.array([[x*sx, y*sy], [(x+w)*sx, y*sy], [(x+w)*sx, (y+h)*sy], [x*sx, (y+h)*sy]], np.float32)
            hull = cv2.convexHull(objects[:, :2].astype(np.float32))
            if any(cv2.pointPolygonTest(hull, tuple(map(float, p)), False) < 0 for p in roi_world):
                raise ValueError("可见标记没有包围完整测量区；请露出更多四周标记")
            projected = cv2.perspectiveTransform(objects[:, :2].reshape(-1, 1, 2), homography).reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum((projected-pixels)**2, axis=1))))
            if rms > 1.2:
                raise ValueError(f"测量板重投影误差 {rms:.2f}px 超过 1.2px")
            K = np.asarray(calibration.camera_matrix, np.float64)
            ok, rvec, tvec = cv2.solvePnP(objects, pixels, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or float(tvec[2, 0]) <= 0:
                raise ValueError("无法解算有效相机姿态")
            rotation = cv2.Rodrigues(rvec)[0]
            pose_pixels = cv2.projectPoints(objects, rvec, tvec, K, None)[0].reshape(-1, 2)
            pose_rms = float(np.sqrt(np.mean(np.sum((pose_pixels-pixels)**2, axis=1))))
            tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1., 1.))))
            camera_center = (-rotation.T @ tvec).ravel()
            result.details.update(reprojection_rms_px=rms, pose_rms_px=pose_rms, tilt_deg=tilt,
                camera_height_above_board_mm=float(-camera_center[2]),
                rvec=rvec.ravel().tolist(), tvec_mm=tvec.ravel().tolist(), inlier_corners=len(objects))
            if tilt > options.max_tilt_deg:
                raise ValueError(f"相机倾斜 {tilt:.1f}° 超过当前测量限制 {options.max_tilt_deg:g}°；请接近垂直俯视")
            if pose_rms > 1.5:
                raise ValueError("姿态与镜头内参不一致，请检查对焦、打印比例和标定")
            height = options.height_mm if options.plane_mode == "height_compensated" else 0.
            if -camera_center[2]-height < 50:
                raise ValueError("测量平面高度或相机距离异常")
            if height:
                # Board 的 +Z 指向纸面后方，朝相机的齿顶平面为 Z=-height。
                homography = K @ np.column_stack((rotation[:, 0], rotation[:, 1], tvec.ravel()-height*rotation[:, 2]))
            roi_pixels = cv2.perspectiveTransform(roi_world.reshape(-1, 1, 2).astype(np.float64), homography).reshape(-1, 2)
            ih, iw = raw.shape[:2]
            if np.any(roi_pixels < 4) or np.any(roi_pixels[:, 0] > iw-5) or np.any(roi_pixels[:, 1] > ih-5):
                raise ValueError("测量区域超出有效画面")
            native_scale = min(np.linalg.norm(roi_pixels[1]-roi_pixels[0])/(w*sx),
                               np.linalg.norm(roi_pixels[3]-roi_pixels[0])/(h*sy))
            if native_scale < 2:
                raise ValueError(f"测量区原始采样仅 {native_scale:.2f}px/mm；请提高原始分辨率或缩小视野")
            ppm = options.pixels_per_mm
            to_roi = np.array([[ppm, 0, -x*sx*ppm], [0, ppm, -y*sy*ppm], [0, 0, 1]], np.float64)
            warp = to_roi @ np.linalg.inv(homography)
            size = (round(w*sx*ppm), round(h*sy*ppm))
            result.rectified = cv2.warpPerspective(corrected, warp, size, flags=cv2.INTER_LINEAR)
            result._overlay_polygon=np.round(roi_pixels).astype(np.int32)
            result.details.update(image_to_roi=warp.tolist(), native_pixels_per_mm=float(native_scale),
                mm_per_pixel=1/ppm, roi_world_mm=[x*sx, y*sy, w*sx, h*sy], output_size=list(size),
                world_to_undistorted_image=homography.tolist())
            result.valid = True
            result.reason = "平面校正有效；最终尺寸精度仍需独立实物验证"
        except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as exc:
            result.reason = str(exc)
            if not render_overlay and result._overlay_base is raw:
                result._overlay_base=raw.copy()
        if render_overlay:result.ensure_overlay()
        return result
