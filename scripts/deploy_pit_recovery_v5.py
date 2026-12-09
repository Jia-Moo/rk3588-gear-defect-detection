"""全部保护通过后原子切换默认候选；旧权重和配置备份保留。"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, write_json

BASE=ROOT/'runs/pit_recovery_20261102_v5'


def read(path):return json.loads(path.read_text(encoding='utf8'))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sys.stdout.reconfigure(encoding='utf8')
    parser=argparse.ArgumentParser();parser.add_argument('--deploy',action='store_true');args=parser.parse_args()
    selected=read(BASE/'evaluation_state.json')
    assert selected['phase']=='test_passed' and not selected['test_gates']
    selection=read(Path(selected['directory'])/'selection_before_test.json')
    assert selection['selected_before_test'] and not selection['test_used_to_select']
    assert selection['winner']==selected['winner']
    assert not selection['validation_gates'][selection['winner']]
    live=read(BASE/'live_gui/summary.json')
    assert live['original_session_unchanged']
    assert live['phases']['candidate']['actual_fps']>=20
    assert live['phases']['candidate']['unreliable_frames']<=live['phases']['baseline']['unreliable_frames']
    assert not live['phases']['candidate']['invalidations']
    reviewed=read(BASE/'visual_acceptance.json')
    assert reviewed['test_images_viewed']==57 and reviewed['test_specimens_viewed']==8
    assert reviewed['pit_images_zoomed']==6 and reviewed['accepted']
    checks=read(BASE/'verification_receipt.json')
    assert checks['all_tests_passed'] and checks['heldout_unchanged']==114 and checks['inference_unchanged']
    source=Path(selected['weights']);assert digest(source)==selected['sha256']
    assert digest(ROOT/'models/gear_rotation_v2.pt')==read(BASE/'protocol.json')['production_before_sha256']
    configuration=ROOT/'configs/default.yaml'
    assert configuration.read_bytes()==(BASE/'before/configs/default.yaml').read_bytes(),'正式配置已被其他工作修改，需先核对'
    report={'checks_passed':True,'deployed':False,'weights':str(source),'sha256':selected['sha256']}
    if args.deploy:
        backup=BASE/'deployment_backup';backup.mkdir(exist_ok=False)
        shutil.copy2(configuration,backup/'default.yaml');shutil.copy2(ROOT/'models/gear_rotation_v2.pt',backup/'gear_rotation_v2.pt')
        destination=ROOT/'models/gear_defects_v5.pt';assert not destination.exists()
        pending=destination.with_suffix('.pt.pending');shutil.copy2(source,pending);assert digest(pending)==selected['sha256'];os.replace(pending,destination)
        cfg=yaml.safe_load(configuration.read_text(encoding='utf8'))
        cfg['inference'].update(weights='models/gear_defects_v5.pt',geometry_profile='flank_v6')
        pending_config=configuration.with_suffix('.yaml.pending')
        pending_config.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf8');os.replace(pending_config,configuration)
        report.update(deployed=True,formal_weights=str(destination),geometry_profile='flank_v6',backup=str(backup))
        write_json(BASE/'deployment_receipt.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
