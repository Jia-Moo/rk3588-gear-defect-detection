"""顺序执行预先固定的两组训练，训练启动后不因测试结果改变参数。"""
import sys,json,subprocess,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

def main():
    base=ROOT/'runs/defect_plan_20261102_v4'
    for arm in ('quarter','polygon'):
        write_json(base/'training_state.json',{'phase':'training','arm':arm})
        with (base/(arm+'_stdout.log')).open('wb') as out,(base/(arm+'_stderr.log')).open('wb') as err:
            result=subprocess.run([sys.executable,'-m','app.training.runner',str(base/(arm+'_config.json'))],cwd=ROOT,stdout=out,stderr=err,
                env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'},creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            write_json(base/'training_state.json',{'phase':'failed','arm':arm,'returncode':result.returncode});raise SystemExit(result.returncode)
        record=json.loads((base/('train_'+arm)/'gearvision_run.json').read_text(encoding='utf8'));assert not record['interrupted']
    write_json(base/'training_state.json',{'phase':'completed','arms':['quarter','polygon']})

if __name__=='__main__':main()
