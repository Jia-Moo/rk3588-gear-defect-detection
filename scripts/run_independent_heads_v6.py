"""新结构独立实验：保留固定测试门槛，先训练验证，不回选v5测试权重。"""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

BASE=ROOT/'runs/independent_heads_20261102_v6'


def main():
    BASE.mkdir(exist_ok=False);previous=ROOT/'runs/pit_recovery_20261102_v5'
    config=json.loads((previous/'preserve_config.json').read_text(encoding='utf8'))
    config.update(project=str(BASE),name='train_specialists',augmentation_profile='independent_heads_v6',freeze=23,lr0=.0002)
    write_json(BASE/'train_config.json',config)
    source=['app/training/runner.py','app/training/independent_heads.py','app/training/pit_localization.py',
            'app/training/pit_phase.py','app/training/reviewed_gear.py','app/training/protected_selection.py',
            'app/inference/class_specific_head.py','app/inference/backend.py','app/inference/constraints.py',
            'app/inference/tooth_evidence.py','app/inference/tooth_profile.py','app/inference/rotation_review.py',
            'configs/default.yaml','data/calibration/last_session.json']
    for p in source:
        target=BASE/'before'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
    write_json(BASE/'protocol.json',{
        'epochs':100,'initial_weights':config['model'],'initial_sha256':hashlib.sha256(Path(config['model']).read_bytes()).hexdigest(),
        'changes':'OnefrozenV4Bbackboneandclassifier;independentpitandstainregressionbranchesclonedfrombasehead.Onlythetwoextrabrancheslearn.Missingandgearoutputsunchangedbyconstruction.',
        'dataset':'198train57val57fixedtestunchanged;trainingonlyforgradients;validationonlyforselection',
        'inference':'Oneforwardwithtwoextrasmallregressionbranches,noextradecisionsorthresholdchanges.Performanceacceptancerequired.',
        'selection':config['protected_selection'],'gates_unchanged_from_v5':True,
        'scope':'Fixedtestalreadyobserved,notnewblindtest.NoV5weightselectedbytestresults.Newtrainingstructurerequiredtoavoidsharedboxcompetition.',
        'production_before_sha256':hashlib.sha256((ROOT/'models/gear_rotation_v2.pt').read_bytes()).hexdigest()})
    write_json(BASE/'training_state.json',{'phase':'training','arm':'specialists'})
    with (BASE/'train_stdout.log').open('wb') as out,(BASE/'train_stderr.log').open('wb') as err:
        result=subprocess.run([sys.executable,'-m','app.training.runner',str(BASE/'train_config.json')],cwd=ROOT,stdout=out,stderr=err,
                              env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        write_json(BASE/'training_state.json',{'phase':'failed','returncode':result.returncode});raise SystemExit(result.returncode)
    write_json(BASE/'training_state.json',{'phase':'completed','arms':['specialists']})
    with (BASE/'validation_stdout.log').open('wb') as out,(BASE/'validation_stderr.log').open('wb') as err:
        result=subprocess.run([sys.executable,'scripts/evaluate_independent_v6.py','--validation-only'],cwd=ROOT,stdout=out,stderr=err,
                              env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
