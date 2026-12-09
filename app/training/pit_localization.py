"""只在训练中加强凹坑框回归，并保存逐类验证信息；不改变推理门槛。"""
from copy import copy

import numpy as np
import torch
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors


class PitBboxLoss(BboxLoss):
    def __init__(self, reg_max=16, pit_gain=3.):
        super().__init__(reg_max)
        if pit_gain < 1:
            raise ValueError('凹坑定位权重不能小于1')
        self.pit_gain = float(pit_gain)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        # 仅改变凹坑正样本的IoU/DFL权重。分母、分类损失和其他类别权重不变。
        scores = target_scores.clone()
        scores[..., 2] *= self.pit_gain
        return super().forward(pred_dist, pred_bboxes, anchor_points, target_bboxes,
                               scores, target_scores_sum, fg_mask)


class PitCornerBboxLoss(PitBboxLoss):
    def __init__(self,reg_max=16,pit_gain=3.,corner_gain=2.):
        super().__init__(reg_max,pit_gain);self.corner_gain=float(corner_gain)

    def forward(self,pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,target_scores_sum,fg_mask):
        box,dfl=super().forward(pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,target_scores_sum,fg_mask)
        wh=(target_bboxes[...,2:]-target_bboxes[...,:2]).clamp_min(1.)
        relative=(pred_bboxes-target_bboxes)/wh.repeat(1,1,2)
        error=torch.nn.functional.smooth_l1_loss(relative,torch.zeros_like(relative),beta=.05,reduction='none').mean(-1)
        weights=target_scores[...,2]*self.pit_gain
        box=box+(error[fg_mask]*weights[fg_mask]).sum()/target_scores_sum*self.corner_gain
        return box,dfl


class PitDetectionLoss(v8DetectionLoss):
    def __init__(self, model, pit_gain=3.,corner_gain=0.):
        super().__init__(model)
        self.bbox_loss = (PitCornerBboxLoss(self.reg_max,pit_gain,corner_gain) if corner_gain else PitBboxLoss(self.reg_max, pit_gain)).to(self.device)


def freeze_except_box_head(model):
    """冻结特征和全部分类参数，只训练检测头的边框分支。"""
    for parameter in model.parameters():parameter.requires_grad_(False)
    for parameter in model.model[-1].cv2.parameters():parameter.requires_grad_(True)
    box_head_train_mode(model)


def box_head_train_mode(model):
    model.eval();model.model[-1].cv2.train()
    # 小数据微调不再改BN运行统计，避免背景/曝光分布导致框校准漂移。
    for module in model.model[-1].cv2.modules():
        if isinstance(module,torch.nn.BatchNorm2d):module.eval()


class AnchoredPitDetectionLoss(PitDetectionLoss):
    def __init__(self, model, teacher_path, pit_gain=3., preserve_gain=5.,corner_gain=0.):
        super().__init__(model, pit_gain,corner_gain)
        from ultralytics import YOLO
        self.teacher=YOLO(str(teacher_path)).model.float().to(self.device).eval()
        for parameter in self.teacher.parameters():parameter.requires_grad_(False)
        self.preserve_gain=float(preserve_gain)

    def __call__(self, preds, batch):
        loss,items=super().__call__(preds,batch)
        features=preds[1] if isinstance(preds,tuple) else preds
        with torch.no_grad():
            teacher=self.teacher(batch['img']);teacher=teacher[1] if isinstance(teacher,tuple) else teacher
            target_dist,target_scores=torch.cat([f.view(features[0].shape[0],self.no,-1) for f in teacher],2).split((self.reg_max*4,self.nc),1)
            anchors,_=make_anchors(features,self.stride,.5)
            target=self.bbox_decode(anchors,target_dist.permute(0,2,1).contiguous())
            confidence,classes=target_scores.sigmoid().max(1)
        dist=torch.cat([f.view(features[0].shape[0],self.no,-1) for f in features],2)[:,:self.reg_max*4]
        predicted=self.bbox_decode(anchors,dist.permute(0,2,1).contiguous())
        wh=(target[...,2:]-target[...,:2]).clamp_min(1.)
        relative=(predicted-target)/wh.repeat(1,1,2)
        error=torch.nn.functional.smooth_l1_loss(relative,torch.zeros_like(relative),beta=.05,reduction='none').mean(-1)
        preservation=error.sum()*0.;present=0
        for c in (0,1,3):
            mask=(classes==c)&(confidence>=.4)
            if mask.any():
                weights=confidence[mask];preservation+=(error[mask]*weights).sum()/weights.sum();present+=1
        preservation=preservation/max(present,1)*self.preserve_gain
        # 分类概率完全冻结；额外锚定非凹坑边框，限制共享回归分支对它们的干扰。
        loss[0]+=preservation*features[0].shape[0]
        items[0]+=preservation.detach()
        return loss,items


class ProtectionValidator(DetectionValidator):
    """在Ultralytics清空匹配记录前，保存固定0.25/0.50工作点计数。"""
    def get_stats(self):
        stats = {k: np.concatenate(v, 0) for k, v in self.metrics.stats.items()}
        self.operating_counts = {}
        for c in range(4):
            chosen = (stats['pred_cls'] == c) & (stats['conf'] >= .25)
            tp = int(stats['tp'][chosen, 0].sum())
            targets = int((stats['target_cls'] == c).sum())
            self.operating_counts[str(c)] = dict(targets=targets, tp=tp,
                                                fn=targets-tp, fp=int(chosen.sum())-tp)
        return super().get_stats()


def trainer_class(shape_path, pit_gain=3., teacher_path=None, preserve_gain=5.,phase_jitter=False,corner_gain=0.):
    from app.training.reviewed_gear import trainer_class as reviewed_trainer
    Parent = reviewed_trainer(shape_path, arbitrary=True)

    class PitTrainer(Parent):
        def build_dataset(self,img_path,mode='train',batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=='train' and phase_jitter:
                from app.training.pit_phase import PitPhaseAugment
                dataset.transforms.transforms[0]=PitPhaseAugment(dataset.transforms.transforms[0])
            return dataset

        def get_validator(self):
            self.loss_names = 'box_loss', 'cls_loss', 'dfl_loss'
            return ProtectionValidator(self.test_loader, save_dir=self.save_dir,
                                       args=copy(self.args), _callbacks=self.callbacks)

        def _setup_train(self):
            super()._setup_train()
            if teacher_path:
                freeze_except_box_head(self.model)
                self.freeze_layer_names.append(f'model.{len(self.model.model)-1}.cv3.')
                self.model.criterion=AnchoredPitDetectionLoss(self.model,teacher_path,pit_gain,preserve_gain,corner_gain)
            else:self.model.criterion = PitDetectionLoss(self.model, pit_gain,corner_gain)

        def _model_train(self):
            super()._model_train()
            if teacher_path:
                box_head_train_mode(self.model)

    return PitTrainer
