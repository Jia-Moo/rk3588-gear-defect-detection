"""预先固定三个已训练框分支组合，只用验证集比较，不依据测试挑参数。"""
from copy import deepcopy
import hashlib,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

BASE=ROOT/'runs/independent_heads_20261102_v6'


def load(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    return checkpoint,(checkpoint.get('ema') or checkpoint['model']).float()


def mix(first,second,alpha=.5):
    out=deepcopy(first);a=first.state_dict();b=second.state_dict()
    out.load_state_dict({k:a[k]*alpha+b[k]*(1-alpha) if a[k].is_floating_point() else a[k] for k in a})
    return out


def main():
    state=json.loads((BASE/'evaluation_state.json').read_text(encoding='utf8'));assert state['phase']=='validation_failed'
    sources={
        'specialists_best':BASE/'train_specialists/weights/best.pt',
        'specialists_balanced':BASE/'train_specialists/weights/balanced_best.pt',
        'old':ROOT/'models/gear_rotation_v2.pt',
        'phase':ROOT/'runs/pit_recovery_20261102_v5/train_phase/weights/protected_best.pt'}
    models={};checkpoints={}
    for n,p in sources.items():checkpoints[n],models[n]=load(p)
    base=models['specialists_best'];learned=models['specialists_balanced'].model[-1].specialist_regressors['2']
    recipes={
        'old_expert':models['old'].model[-1].cv2,
        'old_learned_average':mix(models['old'].model[-1].cv2,learned),
        'phase_learned_average':mix(models['phase'].model[-1].cv2,learned)}
    write_json(BASE/'composition_protocol.json',{
        'sources':{n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in sources.items()},
        'candidates':list(recipes),'fixed_average':.5,'stain_branch':'specialists_best',
        'gear_missing_classification_features':'V4B unchanged',
        'policy':'Validationonlybeforenewtest.Nonewthresholds,probabilityscalingoradditionalinferencepasses.Allsourceweightsalreadytrained100epochs.',
        'new_v6_test_predictions_observed':False})
    for name,branch in recipes.items():
        run=BASE/('train_composed_'+name);(run/'weights').mkdir(parents=True,exist_ok=False)
        model=deepcopy(base);model.model[-1].specialist_regressors['2']=deepcopy(branch)
        checkpoint=deepcopy(checkpoints['specialists_best']);checkpoint['ema']=None;checkpoint['model']=model.half();checkpoint['optimizer']=None
        torch.save(checkpoint,run/'weights/best.pt')
        write_json(run/'gearvision_run.json',{'interrupted':False,'type':'composition_of_completed_training','recipe':name,'new_epochs':0,'sources':list(sources)})


if __name__=='__main__':main()
