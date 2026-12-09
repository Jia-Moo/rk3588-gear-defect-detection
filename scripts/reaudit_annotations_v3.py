"""完整训练前逐图复审工具：冻结旧导出，修订仅训练集，保留可追溯快照。"""
import sys,json,sqlite3,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

OUT=ROOT/'runs/annotation_reaudit_20261102_v3'

def sheets(rows,folder,boxes=None):
    folder.mkdir(parents=True,exist_ok=True);groups=defaultdict(list)
    for r in rows:groups[r['specimen_id']].append(r)
    for name,rr in groups.items():
        im=Image.new('RGB',(1350,480*((len(rr)+2)//3)),'white');d=ImageDraw.Draw(im)
        for i,r in enumerate(rr):
            tile=Image.open(r['image_path']).convert('RGB');td=ImageDraw.Draw(tile)
            if boxes is not None:
                for b in boxes[r['image_id']]:
                    td.rectangle([b[k] for k in ('x1','y1','x2','y2')],outline=['lime','red','yellow','magenta'][b['class_id']],width=2)
            x,y=i%3*450,i//3*480;im.paste(tile,(x,y+30));d.text((x+3,y+3),f'{name} #{i+1} {r["image_id"][:8]}',fill='black')
        im.save(folder/(name+'.jpg'),quality=96)

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if '--prepare' in sys.argv:
        OUT.mkdir(exist_ok=False)
        with sqlite3.connect(ROOT/'data/gearvision.sqlite3') as db,sqlite3.connect(OUT/'before.sqlite3') as backup:
            db.backup(backup);db.row_factory=sqlite3.Row;rows=[dict(r) for r in db.execute('SELECT * FROM images ORDER BY specimen_id,capture_timestamp')]
        write_json(OUT/'rows_before.json',rows)
        train=[r for r in rows if r['annotation_status']=='approved' and r['dataset_split']=='train']
        boxes={r['image_id']:json.loads(r['boxes']) for r in train};write_json(OUT/'proposals.json',boxes)
        sheets(train,OUT/'raw_train');sheets(train,OUT/'before_train',boxes)
        write_json(OUT/'integrity.json',{'approved_train':len(train),'groups':dict(Counter(r['specimen_id'] for r in train)),
            'image_hashes_valid':all(hashlib.sha256(Path(r['image_path']).read_bytes()).hexdigest()==r['sha256'] for r in rows)})
        print('Prepared',len(train),'images',len(set(r['specimen_id'] for r in train)))
    elif '--overlays' in sys.argv:
        rows=json.loads((OUT/'rows_before.json').read_text(encoding='utf8'));boxes=json.loads((OUT/'proposals.json').read_text(encoding='utf8'))
        sheets([r for r in rows if r['image_id'] in boxes],OUT/'after_train',boxes)
    elif '--commit-reviewed' in sys.argv:
        from app.database.store import Store
        from app.common.types import Box
        from app.dataset.service import export_yolo,validate_dataset
        rows=json.loads((OUT/'rows_before.json').read_text(encoding='utf8'));boxes=json.loads((OUT/'proposals.json').read_text(encoding='utf8'))
        receipt=json.loads((OUT/'visual_review.json').read_text(encoding='utf8'))
        assert receipt['all_training_images_reviewed']==len(boxes)==198
        store=Store(ROOT/'data/gearvision.sqlite3');current={r['image_id']:r for r in store.rows()}
        assert len(current)==len(rows)
        for r in rows:
            assert current[r['image_id']]==r,'数据库已变化，需重新核查'
            assert hashlib.sha256(Path(r['image_path']).read_bytes()).hexdigest()==r['sha256']
        changed=[]
        with store.connect() as db:
            for r in rows:
                uid=r['image_id']
                if uid not in boxes:continue
                assert r['dataset_split']=='train' and r['annotation_status']=='approved'
                for b in boxes[uid]:Box(**b).validate(444,444)
                if boxes[uid]!=json.loads(r['boxes']):
                    changed.append({'id':uid,'specimen':r['specimen_id'],'before':json.loads(r['boxes']),'after':boxes[uid]})
                    assert db.execute('UPDATE images SET boxes=?,annotation_status=? WHERE image_id=? AND boxes=?',
                        (json.dumps(boxes[uid]),'approved',uid,r['boxes'])).rowcount==1
        data=export_yolo(store,ROOT/'data/datasets/collection_20261102_v3_reviewed');validation=validate_dataset(data)
        # 验证和测试的标签、像素与上轮导出逐字节一致。
        old=ROOT/'data/datasets/collection_20261102_v2'
        heldout=0
        for r in rows:
            if r['annotation_status']=='approved' and r['dataset_split'] in ('val','test'):
                split=r['dataset_split'];uid=r['image_id'];suffix=Path(r['image_path']).suffix
                for part,ext in [('images',suffix),('labels','.txt')]:assert (old/part/split/(uid+ext)).read_bytes()==(data.parent/part/split/(uid+ext)).read_bytes()
                heldout+=1
        with store.connect() as db,sqlite3.connect(OUT/'after.sqlite3') as backup:db.backup(backup)
        write_json(OUT/'commit_receipt.json',{'changed':changed,'validation':validation,'heldout_images_labels_unchanged':heldout,'dataset':str(data),'review':receipt})
        print('Committed',len(changed),'training images; heldout unchanged',heldout,validation)

if __name__=='__main__':main()
