"""齿轮缺齿预测的同帧轮廓约束；不修改图像、测量标定或模型置信度。"""
from dataclasses import dataclass,replace
import time
import cv2
import numpy as np
from app.common.types import Box
from app.measurement.diameter import foreground


def overlap(a, b):
    area=lambda q:(q.x2-q.x1)*(q.y2-q.y1)
    intersection=max(0,min(a.x2,b.x2)-max(a.x1,b.x1))*max(0,min(a.y2,b.y2)-max(a.y1,b.y1))
    return intersection/max(1e-9,area(a)+area(b)-intersection), intersection/max(1e-9,min(area(a),area(b)))


def deduplicate(boxes):
    """按类别去重，整体框与局部缺陷允许嵌套；相邻且不重叠的缺陷保留。"""
    kept=[]
    for b in sorted(boxes,key=lambda q:q.confidence or 0,reverse=True):
        if not any(b.class_id==a.class_id and (overlap(a,b)[0]>.40 or overlap(a,b)[1]>.80) for a in kept):
            kept.append(b)
    return kept


def tooth_gaps(image, contour=None,enhanced=False):
    from app.inference.tooth_profile import tooth_slots
    if not enhanced:return tooth_slots(image,contour)
    from app.inference.tooth_evidence import enhanced_gaps,analyze
    contour=contour if contour is not None else foreground(image)[0]
    profile=analyze(contour);legacy=tooth_slots(image,contour,profile)
    return enhanced_gaps(image,contour,legacy,profile)


def reconcile_gears(image, gears, contour, mask):
    """只有同帧单一实体证据充分时，归并被照亮背景产生的重叠齿轮框。"""
    if len(gears)<=1:return gears,0
    x,y,w,h=cv2.boundingRect(contour)
    physical=Box(0,x,y,x+w,y+h)
    matched=[b for b in gears if overlap(b,physical)[0]>=.75]
    if len(matched)!=1:return gears,0
    # 不把第二个实体当作鬼影；使用与测量相同的显著面积门槛，且更严格地要求只有一个实体。
    components,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if sum(cv2.contourArea(c)>mask.size*.008 for c in components)!=1:return gears,0
    good=matched[0]
    extras=[b for b in gears if b is not good]
    def background_hypothesis(b):
        iou,covered=overlap(b,physical)
        if (b.x2-b.x1)*(b.y2-b.y1)<=1.5*w*h or iou>=.5:return False
        if covered>=.35:return True
        # 边角位置不能只依赖两个框的重叠比例。大框被画面至少两边截断，且其中心
        # 没有实体支持，才能判作照亮背景；真正贴边/第二实体仍由上游严格分割拒绝。
        ih,iw=mask.shape
        clipped=sum((b.x1<=1,b.y1<=1,b.x2>=iw-1,b.y2>=ih-1))
        center=((b.x1+b.x2)/2,(b.y1+b.y2)/2)
        radius=max(2.,.15*min(b.x2-b.x1,b.y2-b.y1))
        yy,xx=np.ogrid[:ih,:iw]
        core=(xx-center[0])**2+(yy-center[1])**2<=radius**2
        support=np.count_nonzero((mask>0)&core)/max(1,np.count_nonzero(core))
        return clipped>=2 and covered>0 and support<.05
    # 空间分离、未被边界截断或中心仍有实体支持的候选继续保留并拒绝可靠判定。
    if not all(background_hypothesis(b) for b in extras):return gears,0
    return [good],len(extras)


@dataclass
class GeometryPreparation:
    image: object
    contour: object
    enhanced: bool
    result: object = None
    error: object = None
    elapsed_ms: float = 0.


def prepare_geometry(image,foreground_frame,enhanced=False):
    """仅预计算同一帧的独立齿形证据；模型候选的核验仍在推理完成后执行。"""
    started=time.perf_counter()
    prepared=GeometryPreparation(image,foreground_frame.contour,enhanced)
    try:
        contour,_=foreground_frame.get(image)
        prepared.result=tooth_gaps(image,contour,enhanced)
    except (ValueError,cv2.error) as exc:prepared.error=exc
    prepared.elapsed_ms=(time.perf_counter()-started)*1000
    return prepared


def constrain(image,boxes,foreground_frame=None,enhanced=False,prepared_geometry=None):
    missing=[b for b in boxes if b.class_id==1]
    other=deduplicate([b for b in boxes if b.class_id!=1])
    gears=[b for b in other if b.class_id==0]
    if not missing and not gears:return other,True,{'geometry':'no_part'}
    if not gears:
        return other+deduplicate(missing),False,{'geometry':'single_gear_required'}
    try:
        contour,mask=foreground_frame.get(image) if foreground_frame is not None else foreground(image)
        resolved,suppressed=reconcile_gears(image,gears,contour,mask)
        if len(resolved)!=1:
            return other+deduplicate(missing),False,{'geometry':'single_gear_required'}
        other=[b for b in other if b.class_id!=0]+resolved
        if prepared_geometry is not None:
            if (prepared_geometry.image is not image or prepared_geometry.contour is not contour
                    or prepared_geometry.enhanced!=enhanced):raise ValueError('预计算齿形证据不属于当前帧或当前算法')
            if prepared_geometry.error is not None:raise prepared_geometry.error
            center,radius,teeth,gaps=prepared_geometry.result
        else:center,radius,teeth,gaps=tooth_gaps(image,contour,enhanced)
    except (ValueError,cv2.error) as exc:
        return other+deduplicate(missing),False,{'geometry':'unavailable','reason':str(exc)}
    groups={};unmatched=[]
    for b in missing:
        midpoint=np.array([(b.x1+b.x2)/2,(b.y1+b.y2)/2]); delta=midpoint-center
        angle=np.arctan2(delta[1],delta[0])
        distance=lambda g:abs(float(np.angle(np.exp(1j*(angle-g['angle'])))))
        eligible=[(distance(g),i) for i,g in enumerate(gaps) if distance(g)<2*np.pi/teeth*(.75+.5*(len(g['slots'])-1)) and .65*radius<np.linalg.norm(delta)<1.3*radius]
        if eligible:groups.setdefault(min(eligible)[1],[]).append(b)
        else:unmatched.append(b)
    for index,cluster in groups.items():
        best=max(cluster,key=lambda b:b.confidence or 0)
        gap=gaps[index];xyxy=gap['xyxy'];source='yolo_geometry_refined'
        if enhanced and gap.get('changed_region'):
            # 完整模型框已经覆盖实际损伤证据时保留，不强制套用局部单齿正方形。
            core=Box(1,*gap['support_xyxy']);covered=overlap(core,best)[1]
            area=lambda b:(b.x2-b.x1)*(b.y2-b.y1)
            if covered>=.80 and area(best)<=2.5*area(Box(1,*xyxy)):
                xyxy=[best.x1,best.y1,best.x2,best.y2]
            source='yolo_flank_geometry_verified'
        other.append(replace(best,x1=xyxy[0],y1=xyxy[1],x2=xyxy[2],y2=xyxy[3],source=source))
    # 独立复核始终检查已识别齿轮，即使模型完全没有缺齿候选。
    # 几何结果没有模型概率；明确作为待复核候选，不伪造置信度或训练真值。
    independent=0
    for index,gap in enumerate(gaps):
        if index not in groups:
            other.append(Box(1,*gap['xyxy'],confidence=None,source='contour_review'))
            independent+=1
    # 无法核验的候选继续显示，可靠性置为false，避免约束删框后误报通过。
    diagnostic={'geometry':'periodic_contour','teeth':teeth,'gaps':len(gaps),'refined':len(groups),'unverified':len(unmatched),'independent_review':independent,'background_gear_suppressed':suppressed}
    if enhanced:diagnostic['damage_regions']=[{k:g[k] for k in ('slots','xyxy','evidence_kind','area_scores','normal_reference_slots') if k in g} for g in gaps]
    return other+deduplicate(unmatched),not unmatched,diagnostic
