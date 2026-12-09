import torch
from ultralytics.utils.loss import BboxLoss
from app.training.pit_localization import PitBboxLoss


def evaluate(c, gain):
    dist = torch.linspace(-1., 1., 64).reshape(1, 1, 64).requires_grad_()
    boxes = torch.tensor([[[2., 3., 7., 8.]]], requires_grad=True)
    points = torch.tensor([[4., 5.]])
    target = torch.tensor([[[2.3, 2.7, 7.5, 8.2]]])
    score = torch.zeros(1, 1, 4); score[..., c] = .8
    loss = PitBboxLoss(16, gain)(dist, boxes, points, target, score, .8, torch.ones(1, 1, dtype=torch.bool))
    sum(loss).backward()
    return torch.stack(loss).detach(), boxes.grad.detach(), dist.grad.detach()


def test_only_pit_regression_loss_and_gradients_get_requested_weight():
    for c in range(4):
        ordinary = evaluate(c, 1.)
        weighted = evaluate(c, 3.)
        factor = 3. if c == 2 else 1.
        for before, after in zip(ordinary, weighted):
            torch.testing.assert_close(after, before * factor)


def test_unit_gain_is_exactly_standard_bbox_loss():
    torch.manual_seed(4)
    dist = torch.randn(1, 3, 64)
    boxes = torch.tensor([[[1., 1., 5., 5.], [2., 2., 6., 6.], [3., 3., 7., 7.]]])
    target = boxes + .2
    score = torch.tensor([[[0., .8, 0., 0.], [0., 0., .6, 0.], [0., 0., 0., .7]]])
    args = (dist, boxes, torch.tensor([[3., 3.], [4., 4.], [5., 5.]]), target, score, score.sum(), torch.ones(1, 3, dtype=torch.bool))
    for a, b in zip(BboxLoss(16)(*args), PitBboxLoss(16, 1.)(*args)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_selection_cannot_trade_stain_misses_for_better_average(tmp_path):
    import json
    import numpy as np
    from types import SimpleNamespace
    from app.training.protected_selection import ValidationSelection
    weights = tmp_path/'weights';weights.mkdir();last=weights/'last.pt';last.write_bytes(b'epoch1')
    metric=SimpleNamespace(box=SimpleNamespace(ap_class_index=np.arange(4),all_ap=np.full((4,10),.9)))
    counts={str(c):{'fn':0,'fp':0} for c in range(4)};counts['3']['fn']=1
    trainer=SimpleNamespace(epoch=0,save_dir=tmp_path,last=last,validator=SimpleNamespace(metrics=metric,operating_counts=counts))
    selection=ValidationSelection({'min_ap5095':{'1':.6,'2':.7,'3':.7},'min_ap50':{'2':.9},
                                   'max_counts':{'1':{'fn':0,'fp':0},'2':{'fn':0,'fp':0},'3':{'fn':0,'fp':0}}})
    selection(trainer)
    assert not (weights/'protected_best.pt').exists()
    trainer.epoch=1;counts['3']['fn']=0;last.write_bytes(b'epoch2');selection(trainer)
    assert (weights/'protected_best.pt').read_bytes()==b'epoch2'
    # final_eval不能把同一轮的其他权重写入已选定快照。
    last.write_bytes(b'wrong_final_eval');selection(trainer)
    assert (weights/'protected_best.pt').read_bytes()==b'epoch2'
    assert len(json.loads((tmp_path/'class_validation_history.json').read_text()))==2


def test_box_only_training_preserves_classifier_outputs_exactly():
    from ultralytics.nn.tasks import DetectionModel
    from app.training.pit_localization import freeze_except_box_head
    torch.manual_seed(9)
    model=DetectionModel('yolo11n.yaml',nc=4,verbose=False)
    model.eval();image=torch.rand(2,3,64,64)
    with torch.no_grad():before=model(image)[0].clone()
    freeze_except_box_head(model)
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.001)
    # 直接驱动回归分支一次更新，分类及特征分支应完全不变。
    output=model(image)
    features=output[1]
    objective=sum(f[:,:64].square().mean() for f in features)
    objective.backward();optimizer.step();model.eval()
    with torch.no_grad():after=model(image)[0]
    torch.testing.assert_close(after[:,4:],before[:,4:],rtol=0,atol=0)
    assert not torch.equal(after[:,:4],before[:,:4])


def test_phase_transform_keeps_whole_part_and_box_matches_pixels():
    import numpy as np
    from ultralytics.utils.instance import Instances
    from app.training.pit_phase import transform_whole_gear
    image=np.full((100,100,3),20,np.uint8);image[25:75,25:75]=100;image[40:50,42:52]=(0,0,255)
    labels={'img':image,'cls':np.array([[0],[2]],np.float32),'instances':Instances(
        np.array([[25,25,75,75],[42,40,52,50]],np.float32),bbox_format='xyxy',normalized=False,segments=np.zeros((0,1000,2),np.float32))}
    out=transform_whole_gear(labels,1.,2.5,-1.5);box=out['instances'].bboxes[1]
    yy,xx=np.where(out['img'][:,:,2]>180)
    assert abs(xx.min()-box[0])<=1 and abs(xx.max()+1-box[2])<=1
    assert abs(yy.min()-box[1])<=1 and abs(yy.max()+1-box[3])<=1
    before=out['img'].copy();before_box=out['instances'].bboxes.copy()
    out=transform_whole_gear(out,2.,30,30)
    assert np.array_equal(out['img'],before) and np.array_equal(out['instances'].bboxes,before_box)


def test_corner_loss_affects_only_pit_and_has_no_bias_at_exact_corners():
    from app.training.pit_localization import PitCornerBboxLoss
    dist=torch.zeros(1,1,64);points=torch.tensor([[4.,4.]])
    boxes=torch.tensor([[[1.,1.,7.,7.]]]);target=boxes+.3;mask=torch.ones(1,1,dtype=torch.bool)
    for c in (1,2,3):
        score=torch.zeros(1,1,4);score[...,c]=.8
        args=(dist,boxes,points,target,score,.8,mask)
        standard=PitBboxLoss(16,3.)(*args);corner=PitCornerBboxLoss(16,3.,2.)(*args)
        assert (corner[0]>standard[0]).item() if c==2 else torch.equal(corner[0],standard[0])
        torch.testing.assert_close(corner[1],standard[1])
        exact=(dist,boxes,points,boxes.clone(),score,.8,mask)
        torch.testing.assert_close(PitCornerBboxLoss(16,3.,2.)(*exact)[0],PitBboxLoss(16,3.)(*exact)[0])


def test_selection_uses_same_five_decimal_precision_as_baseline_summary(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from app.training.protected_selection import ValidationSelection
    (tmp_path/'weights').mkdir();last=tmp_path/'weights/last.pt';last.write_bytes(b'candidate')
    values=np.full((4,10),.8);values[2,0]=.9629166666666669
    metric=SimpleNamespace(box=SimpleNamespace(ap_class_index=np.arange(4),all_ap=values))
    trainer=SimpleNamespace(epoch=0,save_dir=tmp_path,last=last,
                            validator=SimpleNamespace(metrics=metric,operating_counts={str(c):{'fn':0,'fp':0} for c in range(4)}))
    selection=ValidationSelection({'min_ap5095':{'1':.6,'2':.7,'3':.7},'min_ap50':{'2':.96292},'max_counts':{}})
    selection(trainer);assert selection.history[-1]['protected']
    values[2,0]=.96290;trainer.epoch=1;selection(trainer)
    assert not selection.history[-1]['protected'] and '2_AP50' in selection.history[-1]['errors']
