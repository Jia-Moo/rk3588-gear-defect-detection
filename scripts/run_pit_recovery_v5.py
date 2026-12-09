"""固定凹坑定位恢复实验；只读取训练/验证数据，不接触测试预测。"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT, write_json

BASE = ROOT / 'runs/pit_recovery_20261102_v5'
PREVIOUS = ROOT / 'runs/defect_plan_20261102_v4'


def prepare():
    BASE.mkdir(exist_ok=False)
    before = BASE / 'before'; before.mkdir()
    for relative in ['app/training/runner.py', 'app/training/reviewed_gear.py',
                     'app/training/pit_localization.py', 'app/training/protected_selection.py',
                     'app/inference/backend.py', 'app/inference/constraints.py',
                     'app/inference/tooth_evidence.py', 'app/inference/tooth_profile.py',
                     'app/inference/rotation_review.py', 'configs/default.yaml',
                     'data/calibration/last_session.json']:
        target = before / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    old = json.loads((PREVIOUS / 'evaluation/metrics.json').read_text(encoding='utf8'))
    # 严格取旧部署与v4改善方案中更好的逐类保护值，不能降低凹坑或牺牲污渍/缺齿。
    protected = {'min_ap5095': {}, 'min_ap50': {}, 'max_counts': {}}
    for c in ('1', '2', '3'):
        label = ['gear', 'missing_tooth', 'surface_pit', 'contamination'][int(c)]
        rows = [next(r for r in old['AP'][name]['val']['per_class'] if r['Class'] == label)
                for name in ('deployed', 'polygon')]
        protected['min_ap5095'][c] = max(r['mAP50-95'] for r in rows)
        protected['min_ap50'][c] = max(r['mAP50'] for r in rows)
        protected['max_counts'][c] = {k: min(old['totals']['val'][name]['raw'][c].get(k, 0)
                                          for name in ('deployed', 'polygon')) for k in ('fn', 'fp')}
    for name, starting, lr, freeze in [
            ('preserve', PREVIOUS / 'train_polygon/weights/best.pt', .0002, 10),
            ('scratch', ROOT / 'yolo11n.pt', .001, 0)]:
        config = dict(data=str(ROOT / 'data/datasets/collection_20261102_v4_shapes/data.yaml'),
                      model=str(starting), epochs=100, patience=100, batch=8, imgsz=960,
                      lr0=lr, device='0', augment=True, resume='', seed=0, freeze=freeze,
                      project=str(BASE), name='train_'+name, augmentation_profile='pit_localization_v5',
                      training_shapes=str(ROOT / 'data/datasets/collection_20261102_v4_shapes/training_shapes.json'),
                      pit_box_gain=3., protected_selection=protected)
        write_json(BASE / (name + '_config.json'), config)
    write_json(BASE / 'protocol.json', {
        'arms': ['preserve', 'scratch'], 'epochs': 100, 'same_inference': True,
        'dataset': 'v4_shapes unchanged,198train57val57test; train and val only during development',
        'changes': 'pit-only3xIoU/DFLtrainingweight; keepV4polygonstainaugmentation,sampling,andflank_v6. PreservearmstartsV4Bwithbackbone0to9frozen; scratcharmstartsCOCO.',
        'selection': protected,
        'selection_policy': 'Trainingvalidationprotected_bestfirst;balanced_bestandstandardbestaredevelopmentcandidates. Evaluateallcandidatesonvalidationbeforefreezingonewinner. Testisreadonlyafterfreeze.',
        'final_validation': 'RawFNFPandAP50/AP5095notworsethanbestofdeployedandV4Bperclass; finalFNFP,normalNG,falsePASS,unresolvedandduplicatecountsnotworsethanV4B;20FPSactualGUIrequired.',
        'final_test': 'Sameperclassraw/finalFNFPandAP50/AP5095bestofdeployedandV4Bprotectiononfixed57; no retuning aftertest; keep production unchanged if any gatefails.',
        'production_before_sha256': hashlib.sha256((ROOT/'models/gear_rotation_v2.pt').read_bytes()).hexdigest(),
        'test_note': 'Existingfixedregressiontest,alreadyobserved,notnewblindtest.'})
    write_json(BASE / 'training_state.json', {'phase': 'prepared'})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if args.prepare:
        prepare(); return
    for arm in ('preserve', 'scratch'):
        write_json(BASE / 'training_state.json', {'phase': 'training', 'arm': arm})
        with (BASE / (arm+'_stdout.log')).open('wb') as out, (BASE / (arm+'_stderr.log')).open('wb') as err:
            result = subprocess.run([sys.executable, '-m', 'app.training.runner', str(BASE / (arm+'_config.json'))],
                                    cwd=ROOT, stdout=out, stderr=err,
                                    env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'},
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            write_json(BASE / 'training_state.json', {'phase': 'failed', 'arm': arm, 'returncode': result.returncode})
            raise SystemExit(result.returncode)
        run = json.loads((BASE / ('train_'+arm) / 'gearvision_run.json').read_text(encoding='utf8'))
        assert not run['interrupted']
    write_json(BASE / 'training_state.json', {'phase': 'completed', 'arms': ['preserve', 'scratch']})


if __name__ == '__main__':
    main()
