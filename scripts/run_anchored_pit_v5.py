"""仅当前两组验证未通过时，运行已固定的分类冻结/框锚定备选训练。"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

BASE=ROOT/'runs/pit_recovery_20261102_v5'


def main():
    sys.stdout.reconfigure(encoding='utf8')
    # 此实验定义在任何新的测试推理之前，只根据训练/验证集决定是否需要。
    config=json.loads((BASE/'preserve_config.json').read_text(encoding='utf8'))
    config.update(name='train_anchored',freeze=23,lr0=.0002,
                  preserve_teacher=config['model'],preserve_box_gain=5.)
    write_json(BASE/'anchored_config.json',config)
    write_json(BASE/'anchored_protocol.json',{
        'purpose':'Ifinitial2armsfailvalidation,freezebackboneandclassificationexactly;learnregressiononlywithpit3xandnonpitteacherboxpreservation5x.',
        'epochs':100,'teacher_sha256':hashlib.sha256(Path(config['model']).read_bytes()).hexdigest(),
        'inference_architecture_unchanged':True,'same_validation_and_test_gates':True,
        'new_test_predictions_observed':False})
    start=time.monotonic()
    while True:
        p=BASE/'evaluation_state.json'
        if p.is_file():
            state=json.loads(p.read_text(encoding='utf8'))
            if state['phase']=='validation_failed':break
            if state['phase']=='validation_passed':
                write_json(BASE/'anchored_state.json',{'phase':'not_needed','reason':'initial_validation_passed'});return
            if state['phase'] in ('test_passed','test_failed'):raise RuntimeError('测试已进行，不能自动追加此预案')
        if time.monotonic()-start>14400:raise TimeoutError('initial validation wait exceeded4h')
        time.sleep(10)
    write_json(BASE/'training_state.json',{'phase':'training','arm':'anchored'})
    write_json(BASE/'anchored_state.json',{'phase':'training'})
    provenance={r:hashlib.sha256((ROOT/r).read_bytes()).hexdigest() for r in
                ['app/training/runner.py','app/training/pit_localization.py','app/training/protected_selection.py','app/training/reviewed_gear.py']}
    write_json(BASE/'anchored_source_fingerprints.json',{'code':provenance,'box_BN_statistics_frozen':True,'test_predictions_observed':False})
    with (BASE/'anchored_stdout.log').open('wb') as out,(BASE/'anchored_stderr.log').open('wb') as err:
        result=subprocess.run([sys.executable,'-m','app.training.runner',str(BASE/'anchored_config.json')],cwd=ROOT,stdout=out,stderr=err,
                              env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        write_json(BASE/'training_state.json',{'phase':'failed','arm':'anchored','returncode':result.returncode});raise SystemExit(result.returncode)
    write_json(BASE/'training_state.json',{'phase':'completed','arms':['preserve','scratch','anchored']})
    write_json(BASE/'anchored_state.json',{'phase':'completed'})
    with (BASE/'validation_02_stdout.log').open('wb') as out,(BASE/'validation_02_stderr.log').open('wb') as err:
        result=subprocess.run([sys.executable,'scripts/evaluate_pit_recovery_v5.py','--name','evaluation_02','--validation-only'],cwd=ROOT,stdout=out,stderr=err,
                              env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
