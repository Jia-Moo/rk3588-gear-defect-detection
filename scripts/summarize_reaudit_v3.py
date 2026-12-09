"""输出固定评估结果表，供人工复核后写最终报告。"""
import json,sys
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json

def main():
    sys.stdout.reconfigure(encoding='utf-8');base=ROOT/'runs/annotation_reaudit_20261102_v3';out=base/'evaluation'
    m=json.loads((out/'metrics.json').read_text(encoding='utf8'));lines=[]
    names={'deployed':'旧部署','round2':'上轮候选','retrained':'本轮完整重训'};classes=['gear','missing_tooth','surface_pit','contamination'];cn=['齿轮','缺齿/崩齿','表面凹坑','污渍']
    for split in ['val','test']:
        lines.append('## '+{'val':'57张验证','test':'57张固定测试'}[split])
        for stage in ['raw','runtime_model_backed']:
            lines+=['','### '+stage,'','| 类别 | 模型 | TP | FN | FP | 精确率 | 召回率 | AP50 | AP50–95 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
            for c in range(1,4):
                for name in names:
                    t=m['totals'][split][name][stage][str(c)];tp=t.get('tp',0);fn=t.get('fn',0);fp=t.get('fp',0)
                    ap=next(z for z in m['AP'][name][split]['per_class'] if z['Class']==classes[c])
                    # AP仅属于raw，不把修改框后的固定阈值成绩冒充后处理AP。
                    a=f"{ap['mAP50']*100:.2f}%" if stage=='raw' else '—';b=f"{ap['mAP50-95']*100:.2f}%" if stage=='raw' else '—'
                    lines.append(f'| {cn[c]} | {names[name]} | {tp} | {fn} | {fp} | {tp/max(tp+fp,1)*100:.2f}% | {tp/max(tp+fn,1)*100:.2f}% | {a} | {b} |')
    cohorts=defaultdict(lambda:defaultdict(Counter))
    for r in m['records']:
        if r['split']!='test':continue
        for name in names:
            for c,t in r['models'][name]['counts']['runtime_model_backed'].items():cohorts[r['specimen']][name+'_'+c].update(t)
    write_json(out/'cohort_runtime_summary.json',cohorts)
    lines+=['','AP为原始模型独立置信度扫描；TP/FN/FP使用预测0.25、匹配IoU0.50。runtime_model_backed为原有完整流程输出中具模型概率的框，confidence=null的轮廓待复核框不计入此表。两表都不是最终NG/PASS的工业判定准确率。']
    (out/'指标对照表.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines));print('FAILURES',m['failures_to_review'])
    print('LIVE REPLAY')
    for kind in ['pit','stain']:
        for name in names:
            rr=[r for r in m['same_frame_live_replay'] if r['kind']==kind]
            c=2 if kind=='pit' else 3
            print(kind,name,Counter(sum(z['class_id']==c for z in r['models'][name]['boxes']) for r in rr),Counter(r['models'][name]['reliable'] for r in rr))

if __name__=='__main__':main()
