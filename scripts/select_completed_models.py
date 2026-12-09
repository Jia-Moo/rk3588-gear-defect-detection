"""按用户最新指示比较已完成的模型；没有任何训练入口或训练子进程。"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.common.io import ROOT,write_json
from app.common.runtime import configure_runtime
from scripts.evaluate_pit_recovery_v5 import evaluate,sheets

BASE=ROOT/'runs/final_selection_20261102'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def quality(splits):
    false_pass=normal_ng=unresolved=fn=fp=duplicate=0;ap=[]
    for split,result in splits.items():
        state=result['states'];false_pass+=state.get('defective_PASS',0);normal_ng+=state.get('normal_NG',0)
        unresolved+=sum(state.get(k,0) for k in ('normal_UNKNOWN','normal_REVIEW','defective_UNKNOWN','defective_REVIEW'))
        duplicate+=state.get('multi_missing_frames',0)
        for c in ('1','2','3'):
            fn+=result['totals']['flank_v6'][c].get('fn',0);fp+=result['totals']['flank_v6'][c].get('fp',0)
        ap.extend(r['mAP50-95'] for r in result['AP']['per_class'] if r['Class']!='gear')
    return dict(false_PASS=false_pass,normal_NG=normal_ng,unresolved=unresolved,final_FN=fn,final_FP=fp,
                duplicate_missing_frames=duplicate,mean_defect_AP5095=float(np.mean(ap)))


def order(row):
    q=row['quality']
    return (q['false_PASS']+q['normal_NG'],q['final_FN']+q['final_FP'],q['duplicate_missing_frames'],q['unresolved'],-q['mean_defect_AP5095'])


def main():
    sys.stdout.reconfigure(encoding='utf8');BASE.mkdir(exist_ok=False);configure_runtime()
    old=read(ROOT/'runs/defect_plan_20261102_v4/evaluation/metrics.json')
    manifest=read(ROOT/'data/datasets/collection_20261102_v4_shapes/manifest.json')
    write_json(BASE/'selection_protocol.json',{
        'date':'2026-11-02','user_instruction':'这轮跑完就不要再开始新的训练了。在所有历史测试和新开始的测试中，挑一个综合性能最好的部署即可，不必三项全部超过旧模型。',
        'training_allowed':False,'per_class_old_AP_veto_removed_by_explicit_user_instruction':True,
        'runtime_thresholds_unchanged':{'conf':.25,'NG':.4,'NMS_IoU':.7,'match_IoU':.5},
        'ranking':'FirstfewerfalsePASS/normalNG;thenfewerfinalFN+FP;thenfewermissingduplicates;thenfewerunresolved;thenhighermeanof3defectAP5095acrossfixed57val+57test.20FPSliveverificationbeforedeployment.',
        'comparison_scope':'Allcomparablehistoricalfixed57resultsand8existinguntestedcandidates.Noepochsstarted.Nochoosingnewtrainingusingtestfeedback.Fixedtesthasbeenobserved;notblindgeneralization.'})
    results={};metadata={}
    for name in ('deployed','round2','retrained','quarter','polygon'):
        splits={}
        for split in ('val','test'):
            profile='legacy' if name=='deployed' else 'flank_v6'
            splits[split]={'AP':old['AP'][name][split],
                           'totals':{'raw':old['totals'][split][name]['raw'],'flank_v6':old['totals'][split][name][profile]},
                           'states':old['states'][split][name+'_'+profile]}
        key='history_'+name;results[key]=splits;metadata[key]=dict(weights=old['weights'][name]['path'],geometry_profile='legacy' if name=='deployed' else 'flank_v6',origin='cached_fixed57')
    v5=ROOT/'runs/pit_recovery_20261102_v5/evaluation_03'
    v6=ROOT/'runs/independent_heads_20261102_v6/evaluation_02'
    candidates={
        'v5_phase':v5/'phase_protected_best_val_metrics.json',
        'v5_anchored':v5/'anchored_best_val_metrics.json',
        'v5_anchored_counted':v5/'anchored_counted_balanced_best_val_metrics.json',
        'v5_scratch':v5/'scratch_best_val_metrics.json',
        'v6_specialists':v6/'specialists_best_val_metrics.json',
        'v6_specialists_balanced':v6/'specialists_balanced_best_val_metrics.json',
        'v6_old_expert':v6/'composed_old_expert_best_val_metrics.json',
        'v6_old_average':v6/'composed_old_learned_average_best_val_metrics.json',
        'v6_phase_average':v6/'composed_phase_learned_average_best_val_metrics.json'}
    for index,(name,path) in enumerate(candidates.items()):
        val=read(path);weights=Path(val['weights']);assert hashlib.sha256(weights.read_bytes()).hexdigest()==val['sha256']
        write_json(BASE/'progress.json',{'phase':'testing_existing_models','candidate':name,'completed':index,'total':len(candidates)})
        if name=='v5_phase':test=read(v5/'phase_protected_best_test_metrics.json')
        else:test=evaluate(name,weights,'test',BASE,manifest,old)
        results[name]={'val':val,'test':test};metadata[name]=dict(weights=str(weights),sha256=val['sha256'],geometry_profile='flank_v6',origin='completed_training_no_new_epochs')
        write_json(BASE/(name+'_comparison.json'),results[name])
    ranking=[]
    for name,splits in results.items():ranking.append(dict(name=name,quality=quality(splits),**metadata[name]))
    ranking.sort(key=order)
    write_json(BASE/'ranking_before_speed.json',ranking)
    write_json(BASE/'all_results.json',results)
    winner=ranking[0];write_json(BASE/'provisional_selection.json',dict(**winner,status='pending_visual_and_live_speed',training_started=False))
    if winner['name'] in candidates:
        sheets(results[winner['name']]['val'],'val',BASE,old);sheets(results[winner['name']]['test'],'test',BASE,old)
    write_json(BASE/'progress.json',{'phase':'comparison_completed','provisional_winner':winner['name'],'training_started':False})
    print(json.dumps(ranking,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
