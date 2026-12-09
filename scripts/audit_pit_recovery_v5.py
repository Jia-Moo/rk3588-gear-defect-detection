"""放大训练/验证凹坑供视觉核验，不修改图片或标签。"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, write_json


def main():
    data = ROOT/'data/datasets/collection_20261102_v4_shapes'
    base = ROOT/'runs/pit_recovery_20261102_v5'
    out = base/'pit_review'; out.mkdir(exist_ok=False)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    groups = defaultdict(list)
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf8'))
    cached = json.loads((ROOT/'runs/defect_plan_20261102_v4/evaluation/metrics.json').read_text(encoding='utf8'))
    cached_rows = {r['id']:r for r in cached['records'] if r['split']=='val'}
    metadata = []
    for row in manifest:
        split = row['dataset_split']
        if split not in ('train', 'val'): continue
        uid = row['image_id']; source = Image.open(data/'images'/split/(uid+'.png')).convert('RGB'); w,h = source.size
        gt = []
        for line in (data/'labels'/split/(uid+'.txt')).read_text().splitlines():
            c,x,y,bw,bh = map(float,line.split())
            if int(c)==2: gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        if not gt: continue
        assert len(gt)==1
        g = gt[0]; extent = max(g[2]-g[0],g[3]-g[1])+32
        cx,cy = (g[0]+g[2])/2,(g[1]+g[3])/2
        crop = np.rint([cx-extent/2,cy-extent/2,cx+extent/2,cy+extent/2]).astype(int)
        im = source.crop(tuple(crop)).resize((320,320)); tile = Image.new('RGB',(320,370),'white');tile.paste(im,(0,50));draw=ImageDraw.Draw(tile)
        draw.text((4,0),row['specimen_id']+' '+uid[:8],font=font,fill='black')
        draw.text((4,24),split+' 绿:真值 橙:旧 紫:v4原始',font=font,fill='black')
        boxes=[(g,'#00cc00')]; item={'id':uid,'split':split,'specimen':row['specimen_id'],'gt':g}
        if split=='val':
            for name,color in [('deployed','#ff8800'),('polygon','#dd00dd')]:
                candidates=[b for b in cached_rows[uid]['models'][name]['raw'] if b['class_id']==2]
                if len(candidates)==1:
                    b=candidates[0]['xyxy']; boxes.append((b,color))
                    a=np.array(g); b=np.array(b); inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
                    item[name+'_iou']=float(inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
        for b,color in boxes:
            scale=320/(crop[2]-crop[0]);x1,y1,x2,y2=b
            draw.rectangle(((x1-crop[0])*scale,50+(y1-crop[1])*scale,(x2-crop[0])*scale,50+(y2-crop[1])*scale),outline=color,width=2)
        groups[split+'_'+row['specimen_id']].append(tile); metadata.append(item)
    for group,tiles in groups.items():
        sheet=Image.new('RGB',(960,370*((len(tiles)+2)//3)),'white')
        for i,tile in enumerate(tiles):sheet.paste(tile,((i%3)*320,(i//3)*370))
        sheet.save(out/(group+'.jpg'),quality=95)
    write_json(base/'pit_audit.json',metadata)
    print('train/validation pit images',len(metadata),'groups',list(groups))


if __name__=='__main__': main()
