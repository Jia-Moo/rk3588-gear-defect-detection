"""第二轮采集审计与可复查标注；AI逐图审阅，不把采集类别当作真值。"""
import sys,json,sqlite3,hashlib,re
from pathlib import Path
from collections import Counter,defaultdict
import cv2
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,read_image,write_json
from app.common.runtime import configure_runtime
from app.calibration.service import Calibration
from app.measurement.diameter import ForegroundFrame

OUT=ROOT/'runs/collection_review_20261102_v2'


def sheets(rows,folder,proposals=None):
    folder.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for r in rows:groups[r['specimen_id']].append(r)
    for name,records in sorted(groups.items()):
        canvas=Image.new('RGB',(1350,480*((len(records)+2)//3)),'white');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(records):
            im=Image.open(r['image_path']).convert('RGB');d=ImageDraw.Draw(im)
            if proposals:
                for b in proposals.get(r['image_id'],[]):
                    color=['lime','red','yellow','magenta'][b['class_id']]
                    d.rectangle((b['x1'],b['y1'],b['x2'],b['y2']),outline=color,width=2)
            im.thumbnail((444,444));x,y=i%3*450,i//3*480
            canvas.paste(im,(x,y+30));draw.text((x+3,y+3),f'{name} #{i+1} {r["image_id"][:8]}',fill='black')
        canvas.save(folder/(name+'.jpg'),quality=96)


def audit():
    configure_runtime();OUT.mkdir(exist_ok=False)
    db=sqlite3.connect(ROOT/'data/gearvision.sqlite3');db.row_factory=sqlite3.Row
    with sqlite3.connect(OUT/'before.sqlite3') as backup:db.backup(backup)
    rows=[dict(r) for r in db.execute('SELECT * FROM images ORDER BY specimen_id,capture_timestamp')]
    old=json.loads((ROOT/'data/datasets/collection_20261101_v1/manifest.json').read_text(encoding='utf8'));oldids={r['image_id'] for r in old}
    new=[r for r in rows if r['image_id'] not in oldids]
    write_json(OUT/'records_before.json',rows);write_json(OUT/'new_records.json',new)
    checks=[];hashes=defaultdict(list)
    for r in rows:
        path=Path(r['image_path']);digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==r['sha256'],r['image_id']
        hashes[digest].append(r['image_id'])
    for r in new:
        issues=[];image=read_image(r['image_path']);raw=read_image(r['raw_image_path'])
        if hashlib.sha256(Path(r['raw_image_path']).read_bytes()).hexdigest()!=r['raw_sha256']:issues.append('raw_hash_mismatch')
        if image.shape[:2]!=(444,444) or raw.shape[:2]!=(1080,1920):issues.append('unexpected_resolution')
        if r['image_space']!='rectified_board_roi':issues.append('not_roi')
        spec=r['specimen_id'];session=r['session_id']
        if not re.fullmatch(r'\d+(?:\.\d+)?mm-\d+',spec) or not session.startswith(r['capture_timestamp'][:10].replace('-','')+'-'+spec+'-'):issues.append('naming')
        settings=json.loads(r['actual_camera_settings']);f=settings['fiducial'];cal=Calibration.from_dict(f['calibration'])
        remade=cv2.warpPerspective(cal.correct(raw),np.asarray(f['details']['image_to_roi']),tuple(f['details']['output_size']),flags=cv2.INTER_LINEAR)
        if not np.array_equal(image,remade):issues.append('paired_roi_pixels_mismatch')
        frame=ForegroundFrame.build(image);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        checks.append({'id':r['image_id'],'specimen':spec,'issues':issues,'paired_exact':not bool(issues),
            'foreground_error':frame.error,'laplacian_variance':float(cv2.Laplacian(gray,cv2.CV_64F).var()),
            'camera':settings.get('device_name'),'exposure':settings.get('exposure'),'focus':settings.get('focus')})
    summary={'total':len(rows),'old':len(old),'new':len(new),'groups':dict(Counter(r['specimen_id'] for r in new)),
        'issues':[r for r in checks if r['issues']],'duplicate_hashes':{k:v for k,v in hashes.items() if len(v)>1},
        'pending_existing':[r['image_id'] for r in rows if r['image_id'] in oldids and r['annotation_status']!='approved'],
        'checks':checks}
    write_json(OUT/'audit.json',summary);sheets(new,OUT/'raw_sheets')
    pending=[r for r in rows if r['image_id'] in summary['pending_existing']]
    sheets(pending,OUT/'pending_existing',{r['image_id']:json.loads(r['boxes']) for r in pending})
    print(json.dumps({k:v for k,v in summary.items() if k!='checks'},ensure_ascii=False))


def prepare():
    rows=json.loads((OUT/'new_records.json').read_text(encoding='utf8'))
    groups=json.loads((OUT/'visual_regions.json').read_text(encoding='utf8'))['groups']
    grouped=defaultdict(list)
    for row in rows:grouped[row['specimen_id']].append(row)
    assert set(grouped)==set(groups)
    result={}
    for name,records in grouped.items():
        assert len(records)==len(groups[name]['rects'])==8
        for i,r in enumerate(records):
            image=read_image(r['image_path']);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            # 只辅助圈定已经逐图确认的完整蓝色实体；缺陷区域由AI视觉审阅给出。
            mask=(gray>65).astype(np.uint8)*255
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contour=max(contours,key=cv2.contourArea);x,y,w,h=cv2.boundingRect(contour)
            assert cv2.contourArea(contour)>image.shape[0]*image.shape[1]*.08
            boxes=[dict(class_id=0,x1=max(0,x-2),y1=max(0,y-2),x2=min(image.shape[1],x+w+2),
                        y2=min(image.shape[0],y+h+2),source='codex_visual_review_v2')]
            rect=groups[name]['rects'][i]
            if rect is not None:
                ox,oy=i%3*450,i//3*480+30;x1,y1,x2,y2=rect
                boxes.append(dict(class_id=groups[name]['class_id'],x1=x1-ox,y1=y1-oy,x2=x2-ox,y2=y2-oy,source='codex_visual_review_v2'))
            result[r['image_id']]=boxes
    from app.common.types import Box
    for r in rows:
        image=read_image(r['image_path'])
        for box in result[r['image_id']]:Box(**box).validate(image.shape[1],image.shape[0])
    write_json(OUT/'proposed_boxes.json',result);sheets(rows,OUT/'box_sheets',result)
    print('Prepared',len(result),'records',Counter(b['class_id'] for bs in result.values() for b in bs))


def commit():
    from app.database.store import Store
    from app.common.types import Box
    from app.dataset.service import export_yolo,validate_dataset
    before=json.loads((OUT/'records_before.json').read_text(encoding='utf8'))
    rows=json.loads((OUT/'new_records.json').read_text(encoding='utf8'))
    proposals=json.loads((OUT/'proposed_boxes.json').read_text(encoding='utf8'))
    clipped='b9c29b077ce3453fa9b676b525bf0cc8'
    pending='976100aa8de14982a5aaa855a3c0d582'
    store=Store(ROOT/'data/gearvision.sqlite3');current={r['image_id']:r for r in store.rows()}
    assert set(current)=={r['image_id'] for r in before},'采集记录已变化，需重新审计'
    assert set(proposals)=={r['image_id'] for r in rows}
    for r in before:
        assert current[r['image_id']]==r,'记录在审阅期间被改动'
        assert hashlib.sha256(Path(r['image_path']).read_bytes()).hexdigest()==r['sha256']
    for r in rows:
        assert r['annotation_status']=='unlabeled'
        for b in proposals[r['image_id']]:Box(**b).validate(444,444)
    with store.connect() as db:
        for r in rows:
            split={'58mm':'test','60mm':'val'}.get(r['specimen_id'].split('-')[0],'train')
            status='manual_pending' if r['image_id']==clipped else 'approved'
            n=db.execute('UPDATE images SET boxes=?,annotation_status=?,dataset_split=? WHERE image_id=? AND annotation_status=?',
                (json.dumps(proposals[r['image_id']]),status,split,r['image_id'],'unlabeled')).rowcount
            assert n==1
        assert current[pending]['annotation_status']=='manual_pending'
        assert db.execute('UPDATE images SET annotation_status=? WHERE image_id=? AND annotation_status=?',
            ('approved',pending,'manual_pending')).rowcount==1
    dataset=export_yolo(store,ROOT/'data/datasets/collection_20261102_v2')
    validation=validate_dataset(dataset)
    write_json(OUT/'review_receipt.json',{'reviewer':'Codex multimodal visual review (AI, not human sign-off)',
        'new_images_reviewed':160,'new_images_approved':159,'new_boxes':dict(Counter(b['class_id'] for bs in proposals.values() for b in bs)),
        'quarantine':{'image_id':clipped,'reason':'Right tooth tips truncated at ROI x=443; annotated visible gear but excluded from dataset. Files retained.'},
        'existing_pending_reapproved':pending,'existing_boxes_changed':False,
        'entity_confirmation':'User confirmed specimens5-8 are20newphysicalentities.',
        'split_policy':'Preserve old splits:55/62/65mm train,60mm validation,58mm independent test. Group entire physical specimens across captures.',
        'review_method':'Viewed all160cleanROIs and overlays; visual defect locations with segmentation-assisted gear boxes; enlarged two ambiguous rotated images and corrected locations before approval. No model predictions used as truth.',
        'dataset':str(dataset),'validation':validation})
    write_json(OUT/'train_config.json',{'data':str(dataset),'model':str(ROOT/'models/gear_rotation_v2.pt'),
        'epochs':100,'batch':8,'imgsz':960,'lr0':.0001,'device':'0','augment':True,'resume':'',
        'project':str(OUT),'name':'gear_round2_v3','augmentation_profile':'whole_gear_v2'})
    print(json.dumps(validation,ensure_ascii=False))


if __name__=='__main__':
    if '--commit-reviewed' in sys.argv:commit()
    elif '--prepare' in sys.argv:prepare()
    else:audit()
