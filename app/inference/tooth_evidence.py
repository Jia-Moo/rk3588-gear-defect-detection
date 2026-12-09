"""同帧齿侧残缺证据；与旧完整缺齿条件并行，不改变旧门槛。"""
import cv2
import numpy as np
from app.common.statistics import linear_percentile


def analyze(contour):
    center,radius=cv2.minEnclosingCircle(contour);center=np.asarray(center)
    p=contour[:,0].astype(float)-center;theta=np.mod(np.arctan2(p[:,1],p[:,0]),2*np.pi);r=np.linalg.norm(p,axis=1)
    count=2048;x=np.arange(count);bins=(theta/(2*np.pi)*count).astype(int)%count;rays=np.full(count,-np.inf);np.maximum.at(rays,bins,r)
    good=np.flatnonzero(np.isfinite(rays));rays=np.interp(x,np.r_[good-count,good,good+count],np.tile(rays[good],3))
    spectrum=np.fft.rfft(rays-np.mean(rays));teeth=int(np.argmax(np.abs(spectrum)[12:49])+12)
    if abs(spectrum[teeth])<3*np.median(np.abs(spectrum)[12:49]):raise ValueError('齿距周期不清晰')
    pitch=2*np.pi/teeth;period=count/teeth
    profiles=np.asarray([np.interp(np.mod(x+k*period,count),np.r_[x,count],np.r_[rays,rays[0]]) for k in range(teeth)])
    expected=np.median(profiles,axis=0);tip=float(linear_percentile(expected,95));root=float(linear_percentile(expected,5));height=tip-root
    if height<2:raise ValueError('齿高不足以核验')
    phase=float(-np.angle(spectrum[teeth])/teeth);angles=x/count*2*np.pi;deficit=expected-rays
    noise=max(.5,float(np.median(np.abs(deficit-np.median(deficit))))*1.4826)
    threshold=max(2.,4*noise);slots=[];slot_distances=[]
    for i in range(teeth):
        angle=(phase+i*pitch)%(2*np.pi);distance=np.abs(np.angle(np.exp(1j*(angles-angle))))
        slot_distances.append(distance)
        region=(distance<.45*pitch)&(expected>root+.20*height)
        active=region&(deficit>threshold)
        width=float(np.count_nonzero(active)/period)
        area=float(np.maximum(deficit[region]-threshold,0).sum()/(height*period))
        peak=float(linear_percentile(deficit[region],95))
        slots.append({'index':i,'angle':angle,'width':width,'area':area,'peak':peak,'relative_peak':peak/height,
            'noise':noise,'height':height,'support_indices':np.flatnonzero(active)})
    return {'center':center,'radius':radius,'teeth':teeth,'rays':rays,'expected':expected,'tip':tip,'root':root,'height':height,
        'phase':phase,'pitch':pitch,'angles':angles,'slots':slots,'deficit':deficit,'noise':noise,
        'slot_distances':slot_distances}


def enhanced_gaps(image,contour,legacy,profile=None):
    """旧深缺齿证据不变；新增齿侧面积/宽度/显著性联合证据后才扩展损伤区。"""
    a=profile if profile is not None else analyze(contour);center=a['center'];teeth=a['teeth'];pitch=a['pitch']
    old={s for g in legacy[3] for s in g['slots']}
    normal=sum(s['area']<.025 for s in a['slots'])
    # 阈值先在训练负样本上固定：最大面积残差约0.015，使用0.04并联合宽度与峰值。
    supported=normal>=max(6,int(np.ceil(teeth*.70))) and a['noise']<=a['height']*.15
    extra={s['index'] for s in a['slots'] if supported and s['area']>=.04 and s['width']>=.25
        and s['peak']>=max(a['height']*.30,5*s['noise'])}
    selected=old|extra
    if not selected:return legacy
    pending=set(selected);groups=[]
    while pending:
        i=min(pending);g=[i];pending.remove(i)
        j=(i+1)%teeth
        while j in pending:g.append(j);pending.remove(j);j=(j+1)%teeth
        j=(i-1)%teeth
        while j in pending:g.insert(0,j);pending.remove(j);j=(j-1)%teeth
        groups.append(g)
    gaps=[];h,w=image.shape[:2]
    for slots in groups:
        unchanged=next((g for g in legacy[3] if set(g['slots'])==set(slots)),None)
        indices=np.unique(np.concatenate([a['slots'][i]['support_indices'] for i in slots]))
        angles=a['angles'][indices]
        points=np.concatenate([center+np.c_[np.cos(angles),np.sin(angles)]*a['rays'][indices,None],
            center+np.c_[np.cos(angles),np.sin(angles)]*a['expected'][indices,None]]) if len(indices) else None
        if unchanged is not None:
            gap=dict(unchanged);gap['evidence_kind']='legacy_full';gap['changed_region']=False
        else:
            angle=float(np.angle(sum(np.exp(1j*a['slots'][i]['angle']) for i in slots)))%(2*np.pi)
            padding=.35*a['radius']*pitch
            low=points.min(0)-padding;high=points.max(0)+padding
            gap={'angle':angle,'xy':center+(a['tip']+a['root'])/2*np.array([np.cos(angle),np.sin(angle)]),
                'side':float(2*np.pi*a['radius']/teeth*1.35),'slots':slots,
                'xyxy':[max(0,float(low[0])),max(0,float(low[1])),min(w,float(high[0])),min(h,float(high[1]))],
                'deficit':max(a['slots'][i]['peak'] for i in slots),'relative_loss':max(a['slots'][i]['relative_peak'] for i in slots),
                'evidence_kind':'joint_flank_area','changed_region':True}
        if points is not None:gap['support_xyxy']=np.r_[points.min(0)-2,points.max(0)+2].tolist()
        gap['area_scores']=[a['slots'][i]['area'] for i in slots];gap['normal_reference_slots']=normal
        gaps.append(gap)
    return center,a['radius'],teeth,gaps
