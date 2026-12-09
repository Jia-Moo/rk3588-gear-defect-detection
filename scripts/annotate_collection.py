"""采集审计与可复查的视觉标注辅助，不从采集类别推断框。"""
import sys, json, sqlite3, hashlib
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.database.store import Store
from app.common.io import read_image, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/collection_review_20261101'
OUT.mkdir(parents=True, exist_ok=True)
store = Store(ROOT/'data/gearvision.sqlite3')
rows = sorted(store.rows(), key=lambda r:(r['specimen_id'],r['capture_timestamp']))
groups=defaultdict(list)
for r in rows: groups[r['specimen_id']].append(r)

def sheets(records, name, boxes=None):
    canvas=Image.new('RGB',(1350,480*((len(records)+2)//3)), 'white')
    draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(records):
        im=Image.open(r['image_path']).convert('RGB')
        if boxes:
            d=ImageDraw.Draw(im)
            for b in boxes[r['image_id']]:
                color=['lime','red','yellow','magenta'][b['class_id']]
                d.rectangle((b['x1'],b['y1'],b['x2'],b['y2']),outline=color,width=3)
                d.text((b['x1'],b['y1']),str(b['class_id']), fill=color,stroke_width=1)
        im.thumbnail((446,446))
        x,y=(i%3)*450,(i//3)*480
        canvas.paste(im,(x,y+30))
        draw.text((x+3,y+3),f"{r['specimen_id']} #{i+1} {r['image_id'][:6]} {r['sample_condition']}",fill='black')
    canvas.save(OUT/(name+'.jpg'),quality=94)

# 下列位置来自逐张多模态目视检查，坐标对应上述审图板；不读取 sample_condition 生成类别。
PITS = {
 '55mm-1':[(190,290),(577,341),(1046,165),(312,678),(736,792),(1135,743),(178,1293),(606,1149),(1208,1217)],
 '58mm-1':[(218,205),(555,324),(1109,247),(281,639),(709,753),(1155,706)],
 '60mm-1':[(222,299),(692,280),(1096,192),(358,650),(695,852),(1094,735)],
 '65mm-1':[(231,259),(782,207),(1184,285),(218,816),(633,760),(1187,751),(178,1285),(572,1304)],
}
DOUBLE_PITS = {'62mm-1':[
 [(306,292),(322,296)],[(594,250),(596,266)],[(1088,189),(1103,181)],
 [(327,676),(343,684)],[(620,815),(616,831)],[(1023,702),(1039,706)],
 [(240,1154),(248,1171)],[(773,1214),(775,1230)]]}
MISSING = {
 '55mm-3':[(126,285),(589,127),(1108,264),(166,659),(758,597),(994,784),(158,1157),(747,1169),(1127,1310)],
 '58mm-3':[(224,150),(555,247),(1209,307),(257,776),(823,735),(1273,722),(253,1173)],
 '60mm-3':[(311,263),(590,231),(1177,116),(357,752),(650,786),(988,871),(312,1256)],
 '62mm-3':[(238,396),(520,330),(1072,111),(271,877),(620,892),(1204,751),(94,1319),(626,1128),(1121,1133)],
 '65mm-3':[(311,223),(790,340),(1041,355),(87,741),(696,585),(1139,899),(115,1342),(616,1159),(1003,1198)]}
STAINS={
 '55mm-2':[(159,228,281,279),(549,311,664,382),(1138,94,1215,203),(254,741,336,842),(571,757,619,882),(1035,628,1139,712),(234,1230,347,1304),(621,1246,675,1367),(1055,1100,1106,1226)],
 '58mm-2':[(210,174,242,274),(554,313,645,370),(1111,185,1210,220),(266,794,367,816),(634,715,735,731),(1006,806,1106,835),(236,1105,315,1176)],
 '60mm-2':[(155,230,268,288),(602,171,696,263),(1146,264,1233,363),(73,785,185,865),(705,619,813,687),(1110,751,1223,827)],
 '62mm-2':[(237,228,265,253),(681,284,707,314),(1192,192,1220,221),(123,706,153,735),(571,775,598,804),(1104,649,1133,675),(241,1170,271,1198),(731,1228,762,1259),(1099,1285,1129,1314)],
 '65mm-2':[(165,202,196,333),(650,142,722,259),(1046,241,1146,339),(152,708,274,776),(689,635,784,739),(1048,734,1164,811),(174,1110,201,1242),(644,1155,766,1220),(1070,1260,1194,1321)]}

def prepare():
    result={}
    for name,records in groups.items():
        for i,r in enumerate(records):
            im=read_image(r['image_path']); h,w=im.shape[:2]
            # 仅辅助定位目视确认的蓝色工件外轮廓，保留全部可见齿顶。
            mask=(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)>65).astype('uint8')*255
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            c=max(contours,key=cv2.contourArea); x,y,bw,bh=cv2.boundingRect(c)
            assert cv2.contourArea(c)>w*h*.08 and x>0 and y>0 and x+bw<w and y+bh<h
            bs=[dict(class_id=0,x1=max(0,x-2),y1=max(0,y-2),x2=min(w,x+bw+2),y2=min(h,y+bh+2),source='codex_visual_review')]
            rects=[]
            if name in PITS:
                px,py=PITS[name][i]; rects.append((2,px-14,py-14,px+14,py+14))
            if name in DOUBLE_PITS:
                for px,py in DOUBLE_PITS[name][i]: rects.append((2,px-10,py-11,px+10,py+11))
            if name in MISSING:
                px,py=MISSING[name][i]; rects.append((1,px-24,py-24,px+24,py+24))
            if name in STAINS: rects.append((3,*STAINS[name][i]))
            for cls,x1,y1,x2,y2 in rects:
                ox,oy=(i%3)*450,(i//3)*480+30
                sx,sy=w/446,h/446
                bs.append(dict(class_id=cls,x1=round((x1-ox)*sx,2),y1=round((y1-oy)*sy,2),x2=round((x2-ox)*sx,2),y2=round((y2-oy)*sy,2),source='codex_visual_review'))
            result[r['image_id']]=bs
    write_json(OUT/'proposed_boxes.json',result)
    for name,records in groups.items(): sheets(records,'review_'+name,result)
    print('Prepared',len(result),'images;',Counter(b['class_id'] for bs in result.values() for b in bs))

def commit_review():
    from app.common.types import Box
    from app.dataset.service import export_yolo, validate_dataset
    proposals=json.loads((OUT/'proposed_boxes.json').read_text(encoding='utf-8'))
    assert set(proposals)=={r['image_id'] for r in rows}
    for r in rows:
        assert r['annotation_status']=='unlabeled', '不覆盖已有标注'
        im=read_image(r['image_path'])
        assert hashlib.sha256(Path(r['image_path']).read_bytes()).hexdigest()==r['sha256']
        for b in proposals[r['image_id']]: Box(**b).validate(im.shape[1],im.shape[0])
    with store.connect() as db:
        for r in rows:
            split={'58mm':'test','60mm':'val'}.get(r['specimen_id'].split('-')[0],'train')
            session=r['session_id'].replace('2026103160mm','20261031-60mm')
            n=db.execute('UPDATE images SET boxes=?,annotation_status=?,dataset_split=?,session_id=? WHERE image_id=? AND annotation_status=?',
                (json.dumps(proposals[r['image_id']]),'approved',split,session,r['image_id'],'unlabeled')).rowcount
            assert n==1
    path=export_yolo(store,ROOT/'data/datasets/collection_20261101_v1')
    checked=validate_dataset(path)
    write_json(OUT/'review_receipt.json',{'reviewer':'Codex multimodal visual review (AI, not human sign-off)',
        'images':len(rows),'source':'clean rectified ROI only','classes':dict(Counter(b['class_id'] for bs in proposals.values() for b in bs)),
        'method':'All 153 originals and box overlays inspected; outline segmentation assisted; defect coordinates selected visually; 62mm-1 two distinguishable adjacent pits separately boxed.',
        'naming_correction':{'before':'2026103160mm-1-D1','after':'20261031-60mm-1-D1','images':6},
        'split_policy':'Fixed complete physical specimens: 55/62/65mm train, 60mm validation, 58mm independent test; do not reassign held-out specimens when adding images.',
        'limitations':'20 physical specimens, one blue material and black background; handmade blind holes/marker/cut teeth; no evidence of industrial generalization.',
        'validation':checked})
    write_json(OUT/'train_config.json',{'data':str(path),'model':'yolo11n.pt','epochs':100,'batch':8,'imgsz':960,'lr0':.001,'device':'0','augment':True,'resume':'','project':str(ROOT/'runs')})
    print(json.dumps(checked,ensure_ascii=False))

if __name__=='__main__':
    if '--commit-reviewed' in sys.argv:
        commit_review(); sys.exit()
    if '--prepare' in sys.argv:
        prepare(); sys.exit()
    if not (OUT/'before.sqlite3').exists():
        with store.connect() as db, sqlite3.connect(OUT/'before.sqlite3') as backup: db.backup(backup)
    write_json(OUT/'records_before.json',rows)
    write_json(OUT/'integrity.json',store.integrity())
    for name,records in groups.items(): sheets(records,name)
    print(json.dumps({'groups':{k:len(v) for k,v in groups.items()},'integrity':store.integrity()},ensure_ascii=False))
