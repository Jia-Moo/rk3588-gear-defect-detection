"""补充保存逐类计数达标快照；与基线汇总使用相同五位AP精度。"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

BASE=ROOT/'runs/pit_recovery_20261102_v5'


def main():
    config=json.loads((BASE/'anchored_config.json').read_text(encoding='utf8'))['protected_selection']
    write_json(BASE/'selection_precision_note.json',{
        'AP_comparison_decimal_places':5,'reason':'BaselinesareUltralyticssummaryroundedto5decimals.0.9629166667andreported0.96292areequalatthatprecision.',
        'thresholds_unchanged':config,'test_predictions_observed':False,
        'policy':'SavehighestminAPratioamongcount-qualifiedepochs;savehighestdefectmeanAPamongfullyqualifiedepochs;validateallbeforetest.'})
    run=BASE/'train_anchored';seen=set();best_ratio=-1;best_quality=-1;start=time.monotonic()
    while True:
        p=run/'class_validation_history.json'
        if p.is_file():
            history=json.loads(p.read_text(encoding='utf8'));r=history[-1];epoch=r['epoch']
            if epoch not in seen:
                ratios=[round(r['ap5095'].get(c,0),5)/v for c,v in config['min_ap5095'].items()]
                counted=all(r['counts'][c][k]<=v for c,values in config['max_counts'].items() for k,v in values.items())
                qualified=counted and min(ratios)+1e-9>=1 and all(round(r['ap50'].get(c,0),5)+1e-9>=v for c,v in config['min_ap50'].items())
                balanced=min(ratios)+r['defect_mean_AP']*.001
                wanted=[]
                if counted and balanced>best_ratio:wanted.append('counted_balanced_best')
                if qualified and r['defect_mean_AP']>best_quality:wanted.append('precision_protected_best')
                if wanted:
                    src=run/'weights/last.pt';pending=run/'weights/watch_snapshot.pt'
                    try:
                        shutil.copy2(src,pending);ckpt=torch.load(pending,map_location='cpu',weights_only=False)
                        if ckpt['epoch']+1!=epoch:
                            pending.unlink(missing_ok=True);time.sleep(.3);continue
                        for name in wanted:
                            target=run/'weights'/(name+'.pt');shutil.copy2(pending,target)
                            write_json(run/(name+'_selection.json'),{**r,'AP_comparison_decimal_places':5,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
                        if 'counted_balanced_best' in wanted:best_ratio=balanced
                        if 'precision_protected_best' in wanted:best_quality=r['defect_mean_AP']
                        pending.unlink(missing_ok=True)
                    except (OSError,EOFError,RuntimeError):
                        pending.unlink(missing_ok=True);time.sleep(.3);continue
                seen.add(epoch)
        state_path=BASE/'anchored_state.json'
        if state_path.exists() and json.loads(state_path.read_text(encoding='utf8'))['phase']=='completed':return
        if time.monotonic()-start>10800:raise TimeoutError('snapshotwatcherexceeded3h')
        time.sleep(.5)


if __name__=='__main__':main()
