"""仅复核已有实体缺口：固定双向旋转共同确认，不增框、不降低门槛。"""
from dataclasses import replace
import numpy as np
from app.inference.constraints import constrain,overlap


def back_to_original(box, turns, width, height):
    """将完整图像的90/270度旋转框映射回原识别区。"""
    if turns==1:
        xy=(width-box.y2,box.x1,width-box.y1,box.x2)
    elif turns==3:
        xy=(box.y1,height-box.x2,box.y2,height-box.x1)
    else:
        raise ValueError('仅支持固定90/270度复核')
    return replace(box,x1=xy[0],y1=xy[1],x2=xy[2],y2=xy[3])


def verify_rotations(image, boxes, reliable, diagnostics, predict_raw, threshold,constrain_fn=constrain):
    pending=[i for i,b in enumerate(boxes) if b.class_id==1 and (b.confidence or 0)<threshold]
    if not reliable or not diagnostics.get('gaps') or not pending:return boxes,diagnostics
    # 未核验的原候选不能触发增强确认；不能跨帧借用旧证据。
    if any(boxes[i].source not in ('yolo_geometry_refined','yolo_flank_geometry_verified','contour_review') for i in pending):return boxes,diagnostics
    h,w=image.shape[:2];gear=next(b for b in boxes if b.class_id==0)
    views=[]
    for turns in (1,3):
        rotated=np.rot90(image,turns).copy()
        candidates,valid,detail=constrain_fn(rotated,predict_raw(rotated))
        mapped=[back_to_original(b,turns,w,h) for b in candidates]
        gears=[b for b in mapped if b.class_id==0]
        valid=valid and len(gears)==1 and overlap(gears[0],gear)[0]>=.75
        scores=[]
        for i in pending:
            matched=[b for b in mapped if b.class_id==1 and b.source in ('yolo_geometry_refined','yolo_flank_geometry_verified') and overlap(b,boxes[i])[0]>=.5]
            scores.append(max((b.confidence or 0 for b in matched),default=0.) if valid else 0.)
        views.append({'rotation':turns*90,'reliable':bool(valid),'scores':scores})
    result=list(boxes);confirmed=[]
    for j,i in enumerate(pending):
        scores=[v['scores'][j] for v in views]
        if all(v['reliable'] for v in views) and min(scores)>=threshold:
            result[i]=replace(boxes[i],confidence=min(scores),source='yolo_rotation_verified')
            confirmed.append({'box_index':i,'original_confidence':boxes[i].confidence,'view_confidences':scores,
                              'rule':'both_fixed_rotations_and_same_frame_contour','threshold':threshold})
    diagnostics={**diagnostics,'rotation_review':{'views':views,'confirmed':confirmed,'attempted':len(pending)}}
    return result,diagnostics
