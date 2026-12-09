"""复审数据训练：整图直角旋转保持框紧致，训练采样兼顾类别与实体。"""
import random
from collections import Counter,defaultdict
from pathlib import Path
import json
import cv2
import numpy as np


class ReviewedGearAugment:
    def __init__(self, quarter_turns=None, lighting=True, original_probability=.35):
        if quarter_turns is not None and quarter_turns not in range(4):
            raise ValueError('quarter_turns必须为0～3')
        self.quarter_turns=quarter_turns
        self.lighting=lighting
        self.original_probability=original_probability

    def __call__(self,labels):
        image=labels['img'];h,w=image.shape[:2];instances=labels['instances']
        instances.convert_bbox('xyxy');instances.denormalize(w,h);boxes=instances.bboxes.copy()
        if self.quarter_turns is None and random.random()<self.original_probability:return labels
        k=random.randrange(4) if self.quarter_turns is None else self.quarter_turns
        if k==1:changed=boxes[:,[1,2,3,0]]*np.array([1,-1,1,-1])+np.array([0,w,0,w])
        elif k==2:changed=boxes[:,[2,3,0,1]]*-1+np.array([w,h,w,h])
        elif k==3:changed=boxes[:,[3,0,1,2]]*np.array([-1,1,-1,1])+np.array([h,0,h,0])
        else:changed=boxes
        result=np.ascontiguousarray(np.rot90(image,k))
        if self.lighting:
            gain=random.uniform(.85,1.10);gamma=random.uniform(.9,1.1);offset=random.uniform(-3,3)
            table=np.clip(((np.arange(256)/255.)**gamma)*255*gain+offset,0,255).astype(np.uint8)
            result=cv2.LUT(result,table)
        instances.update(bboxes=changed.astype(np.float32));labels['img']=result;labels['resized_shape']=result.shape[:2]
        return labels


def balanced_epoch_indices(items,seed,families=None):
    """每张真实训练图至少一次；只在训练内补齐类别，优先采样次数较少的实体/照片。"""
    rng=random.Random(seed);buckets=defaultdict(list)
    for i,(entity,classes) in enumerate(items):buckets[tuple(sorted(set(classes)-{0}))].append(i)
    target=max(map(len,buckets.values()));indices=list(range(len(items)))
    usage=Counter(indices);entity_usage=Counter(entity for entity,_ in items)
    for group in buckets.values():
        entities=defaultdict(list)
        for i in group:entities[items[i][0]].append(i)
        for _ in range(target-len(group)):
            eligible=entities
            if families is not None and tuple(sorted(set(items[group[0]][1])-{0}))==(3,):
                family_counts=Counter()
                for i in group:family_counts[families[i]]+=usage[i]
                low=min(family_counts.values());family=rng.choice(sorted(f for f,n in family_counts.items() if n==low))
                eligible={e:ii for e,ii in entities.items() if any(families[i]==family for i in ii)}
            least=min(entity_usage[e] for e in eligible);e=rng.choice(sorted(e for e in eligible if entity_usage[e]==least))
            low=min(usage[i] for i in entities[e]);i=rng.choice([i for i in entities[e] if usage[i]==low])
            indices.append(i);usage[i]+=1;entity_usage[e]+=1
    rng.shuffle(indices)
    return indices


class PolygonGearAugment:
    """仅审核污渍图用任意角度；其他类别保留精确直角旋转和既有真值。"""
    def __init__(self,shapes,arbitrary=False,angle=None,lighting=True):
        self.shapes,self.arbitrary,self.angle,self.lighting=shapes,arbitrary,angle,lighting

    def __call__(self,labels):
        record=self.shapes[Path(labels['im_file']).stem]
        if not self.arbitrary or not any(e['class_id']==3 for e in record['instances']):
            return ReviewedGearAugment(lighting=self.lighting)(labels)
        if self.angle is None and random.random()<.35:
            return ReviewedGearAugment(quarter_turns=0,lighting=False)(labels)
        image=labels['img'];h,w=image.shape[:2];instances=labels['instances']
        instances.convert_bbox('xyxy');instances.denormalize(w,h)
        assert len(instances)==len(record['instances'])
        angle=random.uniform(-180,180) if self.angle is None else self.angle
        radians=np.deg2rad(angle);c,s=abs(np.cos(radians)),abs(np.sin(radians));scale=.97*min(w/(w*c+h*s),h/(h*c+w*s))
        matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,scale);boxes=[]
        for entry in record['instances']:
            assert entry['class_id'] in (0,3) and entry.get('polygons')
            points=np.concatenate([np.asarray(p,np.float32) for p in entry['polygons']])*[w/record['size'][0],h/record['size'][1]]
            transformed=cv2.transform(points.astype(np.float32).reshape(-1,1,2),matrix)[:,0]
            # 轮廓外留两原图像素上下文，不能使用旋转前矩形四角替代真实轮廓。
            margin=2*scale*w/record['size'][0]
            boxes.append(np.r_[transformed.min(0)-margin,transformed.max(0)+margin])
        changed=np.asarray(boxes,np.float32);changed[:,[0,2]]=changed[:,[0,2]].clip(0,w);changed[:,[1,3]]=changed[:,[1,3]].clip(0,h)
        border=np.median(np.concatenate([image[0],image[-1],image[:,0],image[:,-1]]),axis=0)
        result=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=tuple(map(float,border)))
        if self.lighting:
            gain=random.uniform(.85,1.10);gamma=random.uniform(.9,1.1);offset=random.uniform(-3,3)
            table=np.clip(((np.arange(256)/255.)**gamma)*255*gain+offset,0,255).astype(np.uint8);result=cv2.LUT(result,table)
        instances.update(bboxes=changed);labels['img']=result;labels['resized_shape']=result.shape[:2]
        return labels


def trainer_class(shape_path=None,arbitrary=False):
    import torch
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.data.augment import Compose,LetterBox,Format
    from ultralytics.data.build import InfiniteDataLoader
    from app.common.io import write_json
    shapes=json.loads(Path(shape_path).read_text(encoding='utf8'))['images'] if shape_path else None

    class BalancedSampler(torch.utils.data.Sampler):
        def __init__(self,items,seed,families):self.items,self.seed,self.epoch,self.families=items,seed,0,families
        def __len__(self):return len(balanced_epoch_indices(self.items,self.seed,self.families))
        def __iter__(self):
            plan=balanced_epoch_indices(self.items,self.seed+self.epoch,self.families);self.epoch+=1;return iter(plan)

    class ReviewedGearTrainer(DetectionTrainer):
        def build_dataset(self,img_path,mode='train',batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=='train':
                augment=PolygonGearAugment(shapes,arbitrary) if shapes is not None else ReviewedGearAugment()
                dataset.transforms=Compose([augment,LetterBox(new_shape=(self.args.imgsz,self.args.imgsz)),
                    Format(bbox_format='xywh',normalize=True,batch_idx=True,bgr=0.)])
            return dataset

        def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
            if mode!='train':return super().get_dataloader(dataset_path,batch_size,rank,mode)
            if rank not in (-1,0):raise ValueError('复审平衡采样仅支持单GPU训练')
            dataset=self.build_dataset(dataset_path,mode,batch_size)
            manifest=json.loads((Path(self.data['path'])/'manifest.json').read_text(encoding='utf8'))
            known={r['image_id']:r for r in manifest};items=[];families=[]
            for path,label in zip(dataset.im_files,dataset.labels):
                r=known[Path(path).stem];assert r['dataset_split']=='train' and r['annotation_status']=='approved'
                items.append((r['specimen_id'],tuple(int(x) for x in label['cls'].ravel())))
                if shapes is not None:
                    import hashlib
                    shape=shapes[r['image_id']];assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==shape['sha256']
                    families.append(next((e['shape_family'] for e in shape['instances'] if e['class_id']==3),'none'))
            families=families if shapes is not None else None
            plan=balanced_epoch_indices(items,self.args.seed,families)
            write_json(self.save_dir/'sampling_protocol.json',{'unique_training_images':len(items),'samples_per_epoch':len(plan),
                'base_bucket_counts':dict(Counter(str(tuple(sorted(set(c)-{0}))) for _,c in items)),
                'sampled_bucket_counts':dict(Counter(str(tuple(sorted(set(items[i][1])-{0}))) for i in plan)),
                'all_training_indices_in_epoch':len(set(plan))==len(items),'validation_and_test_sampled':False,
                'stain_shape_counts':dict(Counter(families[i] for i in plan if families[i]!='none')) if families else {},
                'policy':'All real training images once, then balance defect/normal buckets with entity and image coverage. Repeats are not new independent samples.'})
            return InfiniteDataLoader(dataset,batch_size=min(batch_size,len(dataset)),shuffle=False,sampler=BalancedSampler(items,self.args.seed,families),
                num_workers=0,pin_memory=self.device.type=='cuda',collate_fn=dataset.collate_fn,
                generator=torch.Generator().manual_seed(self.args.seed))
    return ReviewedGearTrainer
