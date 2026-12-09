"""复用相同数据、数值门槛与先验证后测试的评估器；仅切换实验输出目录。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT
import scripts.evaluate_pit_recovery_v5 as evaluation

if __name__=='__main__':
    evaluation.BASE=ROOT/'runs/independent_heads_20261102_v6'
    evaluation.main()
