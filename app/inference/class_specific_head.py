"""同一主干上的类别独立边框分支；分类概率和其他类别框不参与修改。"""
from copy import deepcopy
import torch
from ultralytics.nn.modules.head import Detect


class ClassSpecificDetect(Detect):
    def forward(self,x):
        if self.end2end:raise ValueError('当前独立框分支不支持end2end检测头')
        for i in range(self.nl):
            features=x[i];scores=self.cv3[i](features);category=scores.argmax(1,keepdim=True)
            distances=self.cv2[i](features)
            for c,branches in self.specialist_regressors.items():
                distances=torch.where(category==int(c),branches[i](features),distances)
            x[i]=torch.cat((distances,scores),1)
        if self.training:return x
        y=self._inference(x)
        return y if self.export else (y,x)


def install_class_heads(model,classes=(2,3)):
    head=model.model[-1]
    if head.end2end:raise ValueError('需要普通YOLO检测头')
    if not isinstance(head,ClassSpecificDetect):
        head.__class__=ClassSpecificDetect
        head.specialist_regressors=torch.nn.ModuleDict()
    for c in classes:
        if not 0<=c<head.nc:raise ValueError('独立框类别超出范围')
        if str(c) not in head.specialist_regressors:
            head.specialist_regressors[str(c)]=deepcopy(head.cv2)
    return model


def specialist_train_mode(model):
    model.eval();branches=model.model[-1].specialist_regressors;branches.train()
    for module in branches.modules():
        if isinstance(module,torch.nn.BatchNorm2d):module.eval()


def freeze_except_specialists(model):
    for parameter in model.parameters():parameter.requires_grad_(False)
    for parameter in model.model[-1].specialist_regressors.parameters():parameter.requires_grad_(True)
    specialist_train_mode(model)
