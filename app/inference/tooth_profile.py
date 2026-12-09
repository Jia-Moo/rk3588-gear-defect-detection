"""以正常齿顶相位核验缺齿，避免把正常齿槽误认为缺失齿位。"""
import cv2
import numpy as np
from app.measurement.diameter import foreground
from app.common.statistics import linear_percentile


def tooth_slots(image, contour=None,profile=None):
    if contour is None:
        contour,_=foreground(image)
    if profile is None:
        center,radius=cv2.minEnclosingCircle(contour)
        center=np.asarray(center)
        points=contour[:,0].astype(float)-center
        theta=np.mod(np.arctan2(points[:,1],points[:,0]),2*np.pi)
        radial=np.linalg.norm(points,axis=1)
        count=2048; x=np.arange(count)
        bins=(theta/(2*np.pi)*count).astype(int)%count
        rays=np.full(count,-np.inf);np.maximum.at(rays,bins,radial)
        good=np.flatnonzero(np.isfinite(rays))
        rays=np.interp(x,np.r_[good-count,good,good+count],np.tile(rays[good],3))
        frequency=np.fft.rfft(rays-np.mean(rays));spectrum=np.abs(frequency)
        teeth=int(np.argmax(spectrum[12:49])+12)
        if spectrum[teeth]<3*np.median(spectrum[12:49]):raise ValueError('齿距周期不清晰')
        period=count/teeth; pitch=2*np.pi/teeth
        profiles=np.asarray([np.interp(np.mod(x+k*period,count),np.r_[x,count],np.r_[rays,rays[0]]) for k in range(teeth)])
        expected=np.median(profiles,axis=0)
        tip=float(linear_percentile(expected,95));root=float(linear_percentile(expected,5));height=tip-root
        if height<2:raise ValueError('齿高不足以核验')
        phase=float(-np.angle(frequency[teeth])/teeth)
        angles=x/count*2*np.pi
    else:
        center,radius,teeth=(profile[k] for k in ('center','radius','teeth'))
        rays,expected,tip,root,height,phase,angles=(profile[k] for k in ('rays','expected','tip','root','height','phase','angles'))
        count=len(rays);period=count/teeth;pitch=2*np.pi/teeth
    deficit=expected-rays
    slots=[]
    for index in range(teeth):
        angle=(phase+index*pitch)%(2*np.pi)
        distances=profile.get('slot_distances') if profile is not None else None
        distance=distances[index] if distances is not None else np.abs(np.angle(np.exp(1j*(angles-angle))))
        crest=distance<.22*pitch
        observed=float(linear_percentile(rays[crest],95))
        relative_loss=(tip-observed)/height
        # 正常齿槽可以有径向残差，但相应齿顶仍存在；必须证实应有的齿顶也变短。
        width=float(np.count_nonzero((distance<.45*pitch)&(deficit>max(2.,height*.40)))/period)
        peak=float(np.max(deficit[crest]))
        if relative_loss>=.55 and peak>=height*.65 and width>=.12:
            slots.append({'index':index,'angle':angle,'relative_loss':relative_loss,'width':width,'deficit':peak})
    # 相邻连续缺失属于同一缺损区域；分开的缺口仍分别输出。
    groups=[]
    pending={s['index']:s for s in slots}
    while pending:
        key=next(iter(pending));group=[pending.pop(key)]
        current=(key+1)%teeth
        while current in pending:group.append(pending.pop(current));current=(current+1)%teeth
        current=(key-1)%teeth
        while current in pending:group.insert(0,pending.pop(current));current=(current-1)%teeth
        groups.append(group)
    gaps=[];h,w=image.shape[:2]
    for group in groups:
        angle=float(np.angle(np.sum([np.exp(1j*s['angle']) for s in group])))%(2*np.pi)
        xy=center+(tip+root)/2*np.array([np.cos(angle),np.sin(angle)])
        side=2*np.pi*radius/teeth*1.35
        locations=np.asarray([center+(tip+root)/2*np.array([np.cos(s['angle']),np.sin(s['angle'])]) for s in group])
        low=locations.min(0)-side/2;high=locations.max(0)+side/2
        gaps.append({'angle':angle,'xy':xy,'side':float(side),'slots':[s['index'] for s in group],
            'xyxy':[max(0,float(low[0])),max(0,float(low[1])),min(w,float(high[0])),min(h,float(high[1]))],
            'deficit':max(s['deficit'] for s in group),'relative_loss':min(s['relative_loss'] for s in group)})
    return center,radius,teeth,gaps
