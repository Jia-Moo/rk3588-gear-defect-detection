from copy import deepcopy
import torch
from ultralytics.nn.modules.head import Detect
from app.inference.class_specific_head import ClassSpecificDetect,install_class_heads,freeze_except_specialists


def test_new_branches_are_identical_to_original_before_learning_and_save_reload(tmp_path):
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(4);model=DetectionModel('yolo11n.yaml',nc=4,verbose=False).eval();image=torch.rand(2,3,64,64)
    with torch.no_grad():before=model(image)[0].clone()
    install_class_heads(model)
    model.eval()
    with torch.no_grad():after=model(image)[0]
    torch.testing.assert_close(after,before,rtol=0,atol=0)
    path=tmp_path/'head.pt';torch.save(model,path);restored=torch.load(path,weights_only=False).eval()
    with torch.no_grad():torch.testing.assert_close(restored(image)[0],before,rtol=0,atol=0)


def test_class_specific_branch_can_change_pit_boxes_without_changing_other_outputs():
    # 用三个确定类别的尺度同时验证路由，而不是只验证未命中的分支。
    head=Detect(nc=4,ch=(16,32,64)).eval();head.stride=torch.tensor([8.,16.,32.]);head.legacy=False
    for i,c in enumerate((0,2,3)):
        final=head.cv3[i][-1]
        with torch.no_grad():final.weight.zero_();final.bias.fill_(-5);final.bias[c]=5
    container=type('Container',(),{})();container.model=[head]
    install_class_heads(container);head=container.model[-1].eval()
    features=[torch.rand(1,16,8,8),torch.rand(1,32,4,4),torch.rand(1,64,2,2)]
    with torch.no_grad():before=head([x.clone() for x in features])[0].clone()
    with torch.no_grad():
        for branch in head.specialist_regressors['2']:
            branch[-1].bias[0]+=2.
        after=head([x.clone() for x in features])[0]
    torch.testing.assert_close(after[:,4:],before[:,4:],rtol=0,atol=0)
    torch.testing.assert_close(after[:,:4,:64],before[:,:4,:64],rtol=0,atol=0)
    torch.testing.assert_close(after[:,:4,80:],before[:,:4,80:],rtol=0,atol=0)
    assert (after[:,:4,64:80]-before[:,:4,64:80]).abs().max()>.1
