"""保持既定三类保护，执行全工件相位增强与坑框四边定位训练。"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

BASE=ROOT/'runs/pit_recovery_20261102_v5'


def main():
    state=json.loads((BASE/'evaluation_state.json').read_text(encoding='utf8'))
    assert state['phase']=='validation_failed','只根据验证失败进入下一方案；不得在测试后自动调参'
    config=json.loads((BASE/'anchored_config.json').read_text(encoding='utf8'))
    config.update(name='train_phase',pit_phase_jitter=True,pit_corner_gain=2.)
    write_json(BASE/'phase_config.json',config)
    write_json(BASE/'phase_protocol.json',{
        'reason':'Validationpitboxedgeerrors1to5ROIpx; improvephase/scaleinvarianceandexplicitcornerlocalization.',
        'epochs':100,'train_images_unchanged':198,'scale':[.9,1.1],'shift_ROI_pixels':[-4,4],
        'uncropped_whole_gear_required':True,'original_pit_branch_probability':.35,'pit_corner_gain':2.,
        'same_validation_and_test_gates':True,'test_predictions_observed':False,
        'code':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                ['app/training/runner.py','app/training/pit_localization.py','app/training/pit_phase.py','app/training/protected_selection.py','app/training/reviewed_gear.py']}})
    write_json(BASE/'training_state.json',{'phase':'training','arm':'phase'})
    with (BASE/'phase_stdout.log').open('wb') as out,(BASE/'phase_stderr.log').open('wb') as err:
        result=subprocess.run([sys.executable,'-m','app.training.runner',str(BASE/'phase_config.json')],cwd=ROOT,stdout=out,stderr=err,
                              env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        write_json(BASE/'training_state.json',{'phase':'failed','arm':'phase','returncode':result.returncode});raise SystemExit(result.returncode)
    write_json(BASE/'training_state.json',{'phase':'completed','arms':['preserve','scratch','anchored','phase']})
    with (BASE/'validation_03_stdout.log').open('wb') as out,(BASE/'validation_03_stderr.log').open('wb') as err:
        result=subprocess.run([sys.executable,'scripts/evaluate_pit_recovery_v5.py','--name','evaluation_03','--validation-only'],cwd=ROOT,stdout=out,stderr=err,
                              env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
