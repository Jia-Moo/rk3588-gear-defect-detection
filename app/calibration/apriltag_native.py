"""可选的原坐标 AprilTag 内核；不确定时回到原全图检测。"""
import ctypes as c
import os
from pathlib import Path
import cv2
import numpy as np


class ExactAprilTag:
    def __init__(self,parameters,dictionary):
        self.parameters=parameters;self.dictionary=dictionary;self.last_reason='not_attempted'
        self.library=c.CDLL(str(Path(__file__).with_name('native_apriltag')/'libexact_apriltag.so'))
        if self.library.gearvision_apriltag_abi()!=2:raise OSError('原坐标内核ABI不匹配')
        self.function=self.library.gearvision_quads
        self.function.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
        self.function.restype=c.c_int

    @classmethod
    def optional(cls,parameters,dictionary):
        if os.environ.get('GEARVISION_NATIVE_APRILTAG')!='1' or cv2.__version__!='4.11.0':return None
        try:return cls(parameters,dictionary)
        except (OSError,AttributeError):return None

    def _decode(self,image,corners):
        p=self.parameters;b=p.markerBorderBits;cell=p.perspectiveRemovePixelPerCell
        size=self.dictionary.markerSize;total=size+2*b;pixels=total*cell
        destination=np.array([[0,0],[pixels-1,0],[pixels-1,pixels-1],[0,pixels-1]],np.float32)
        matrix=cv2.getPerspectiveTransform(corners,destination)
        patch=cv2.warpPerspective(image,matrix,(pixels,pixels),flags=cv2.INTER_NEAREST)
        mean,std=cv2.meanStdDev(patch[cell//2:pixels-cell//2,cell//2:pixels-cell//2])
        if std[0,0]<p.minOtsuStdDev:bits=np.full((total,total),int(mean[0,0]>127),np.uint8)
        else:
            _,patch=cv2.threshold(patch,125,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
            margin=int(p.perspectiveRemoveIgnoredMarginPerCell*cell)
            cells=patch.reshape(total,cell,total,cell)[:,margin:cell-margin,:,margin:cell-margin]
            bits=((cells>0).sum(axis=(1,3))>cells.shape[1]*cells.shape[3]//2).astype(np.uint8)
        border=int(bits[:b].sum()+bits[-b:].sum()+bits[b:-b,:b].sum()+bits[b:-b,-b:].sum())
        if border>int(size*size*p.maxErroneousBitsInBorderRate):return None
        ok,uid,rotation=self.dictionary.identify(np.ascontiguousarray(bits[b:-b,b:-b]),p.errorCorrectionRate)
        return (int(uid),np.roll(corners,int(rotation),axis=0)) if ok else None

    def _skip(self,reason):
        self.last_reason=reason
        return None

    def detect(self,image,rectangles,expected_ids):
        p=self.parameters
        if p.aprilTagQuadDecimate>1 or p.aprilTagQuadSigma!=0 or p.aprilTagDeglitch!=0 or p.detectInvertedMarker:return self._skip('unsupported_settings')
        if image.dtype!=np.uint8 or image.ndim!=2 or not image.flags.c_contiguous:return self._skip('unsupported_image')
        if max(image.shape)>=32768:return self._skip('unsupported_dimensions')
        rects=np.ascontiguousarray(rectangles,np.int32).copy()
        # 保留原掩膜边界外的白色网格，连同原检测器会分组的外层候选一起提取。
        rects[:,:2]=np.maximum(rects[:,:2]-8,0)
        rects[:,2:]=np.minimum(rects[:,2:]+8,[image.shape[1],image.shape[0]])
        if len(rects)>32:return None
        # 合并相交搜索窗，仍读取原来的完整掩膜，保留相连边缘及全图坐标。
        pending=rects.tolist();merged=[]
        while pending:
            a=pending.pop();changed=True
            while changed:
                changed=False
                for i,b in enumerate(pending):
                    if min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1]):
                        a=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
                        pending.pop(i);changed=True;break
            merged.append(a)
        rects=np.ascontiguousarray(merged,np.int32)
        output=np.empty((512,9),np.float32);which=np.empty(512,np.int32)
        settings=np.asarray([p.aprilTagCriticalRad,p.aprilTagMaxLineFitMse,p.aprilTagMaxNmaxima,
            p.aprilTagMinClusterPixels,p.aprilTagMinWhiteBlackDiff,p.aprilTagDeglitch],np.float64)
        buckets=np.empty(512,np.uint32)
        count=self.function(image.ctypes.data,image.shape[1],image.shape[0],rects.ctypes.data,len(rects),
                            output.ctypes.data,which.ctypes.data,512,settings.ctypes.data,buckets.ctypes.data)
        if count<=0:return self._skip('no_quads')
        if count>512 or not np.isfinite(output[:count]).all() or np.any(which[:count]<0) or np.any(which[:count]>=len(rects)):return self._skip('invalid_native_output')
        quads=output[:count,:8].reshape(-1,4,2);perimeters=output[:count,8]
        order=np.lexsort((buckets[:count],-perimeters));quads=quads[order];perimeters=perimeters[order];which=which[order];buckets=buckets[order]
        distance2=np.full((count,count),np.inf,np.float32)
        for turns in range(4):
            delta=quads[:,None]-np.roll(quads[None,:],turns,axis=2)
            square=np.sum(delta*delta,axis=3)
            distance2=np.minimum(distance2,(((square[:,:,0]+square[:,:,1])+square[:,:,2])+square[:,:,3])*np.float32(.25))
        distances=np.sqrt(distance2)
        group_ids=np.full(count,-1,np.int32);groups=[];selected=np.ones(count,bool)
        thresholds=perimeters[None,:]*np.float32(p.minMarkerDistanceRate)
        upper=np.triu(np.ones((count,count),bool),1)
        if np.any(upper & (np.abs(distances-thresholds).astype(np.float64)<.0001)):return self._skip('group_boundary')
        # nonzero 按原双层循环的行优先顺序枚举，跳过不可能合组的候选对。
        for i,j in zip(*np.nonzero(upper & (distances<thresholds))):
            selected[i]=selected[j]=False
            gi,gj=int(group_ids[i]),int(group_ids[j])
            if gi<0 and gj<0:
                group_ids[i]=group_ids[j]=len(groups);groups.append([i,j])
            elif gi>=0 and gj<0:group_ids[j]=gi;groups[gi].append(j)
            elif gj>=0 and gi<0:group_ids[i]=gj;groups[gj].append(i)
        alternatives={}
        for group in groups:
            group.sort();first=current=group[0];selected[first]=True;alternatives[first]=[]
            for index in group[1:]:
                module=perimeters[index]/np.float32(4*(self.dictionary.markerSize+2*p.markerBorderBits))
                if distances[index,current]>p.minGroupDistance*module:
                    current=index;alternatives[first].append(index)
        decoded=[]
        for i in np.flatnonzero(selected):
            for index in [int(i)]+alternatives.get(int(i),[]):
                found=self._decode(image,np.ascontiguousarray(quads[index]))
                if found is None:continue
                uid,corner=found
                if uid not in expected_ids:return self._skip('additional_decoded_id')
                x0,y0,x1,y1=rects[which[index]]
                if np.any(corner[:,0]<x0+3) or np.any(corner[:,0]>x1-4) or np.any(corner[:,1]<y0+3) or np.any(corner[:,1]>y1-4):return self._skip('window_border')
                decoded.append((uid,corner,perimeters[i],buckets[i]));break
        if sorted(v[0] for v in decoded)!=sorted(map(int,expected_ids)):return self._skip('id_set_mismatch')
        if any(a[2]==b[2] and a[3]==b[3] for a,b in zip(decoded,decoded[1:])):return self._skip('hash_collision')
        self.last_reason='used'
        return [v[1].reshape(1,4,2) for v in decoded],np.asarray([v[0] for v in decoded],np.int32).reshape(-1,1)
