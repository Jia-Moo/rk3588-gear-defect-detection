"""按用户综合选型授权切换已有模型，不调用训练。"""
import argparse,hashlib,json,os,shutil,sys
from pathlib import Path
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

BASE=ROOT/'runs/final_selection_20261102'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--deploy',action='store_true');args=parser.parse_args()
    selected=read(BASE/'provisional_selection.json');ranking=read(BASE/'ranking_before_speed.json')
    assert selected['name']==ranking[0]['name']
    assert read(BASE/'selection_protocol.json')['training_allowed'] is False
    assert not read(BASE/'no_training_processes.json')['active_training_processes']
    assert read(BASE/'visual_acceptance.json')['test_images_viewed']==57
    live=read(BASE/'live_gui/summary.json');assert live['original_session_unchanged']
    assert live['phases']['candidate']['actual_fps']>=20
    assert not live['phases']['candidate']['invalidations']
    assert read(BASE/'verification_receipt.json')['all_tests_passed']
    source=Path(selected['weights']);assert sha(source)==selected['sha256']
    cfg_path=ROOT/'configs/default.yaml';original=cfg_path.read_bytes()
    assert original==(ROOT/'runs/pit_recovery_20261102_v5/before/configs/default.yaml').read_bytes()
    cfg=yaml.safe_load(original.decode('utf8'));assert cfg['inference']['confidence']==.25 and cfg['inference']['defect_threshold']==.4
    report={'name':selected['name'],'source':str(source),'sha256':selected['sha256'],'deployed':False,
            'geometry_profile':selected['geometry_profile'],'selection_policy':'Userexplicitlyauthorizedbestaggregatewithoutrequiringallclassesexceedoldmodel.Thresholdsunchanged.',
            'live_scene':'Emptyblackrecognitionarea;23FPSdoesnotclaimloadedmeasurementthroughput.'}
    if args.deploy:
        backup=BASE/'deployment_backup';backup.mkdir(exist_ok=False)
        shutil.copy2(cfg_path,backup/'default.yaml');shutil.copy2(ROOT/'models/gear_rotation_v2.pt',backup/'gear_rotation_v2.pt')
        shutil.copy2(ROOT/'data/calibration/last_session.json',backup/'last_session.json')
        target=ROOT/'models/gear_defects_selected_20261102.pt';assert not target.exists()
        temporary=target.with_suffix('.pt.pending');shutil.copy2(source,temporary);assert sha(temporary)==selected['sha256'];os.replace(temporary,target)
        text=original.decode('utf8');assert text.count('\ntraining:')==1
        text=text.replace('\ntraining:',f'\n  weights: models/{target.name}\n  geometry_profile: {selected["geometry_profile"]}\ntraining:',1)
        pending=cfg_path.with_suffix('.yaml.pending');pending.write_text(text,encoding='utf8');os.replace(pending,cfg_path)
        report.update(deployed=True,formal_weights=str(target),backup=str(backup),formal_calibration_sha256=sha(ROOT/'data/calibration/last_session.json'))
        write_json(BASE/'deployment_receipt.json',report);write_json(target.with_suffix('.json'),report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
