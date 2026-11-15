"""Reproduce the additional paper controls from saved test results.

Run from the repository root with:
    python -B scripts/audit_representation_controls.py

This script reads configurations, metrics, predictions, and official split files.
It does not start training or modify files. JSON is printed to standard output.
Confidence intervals and p-values are exploratory and unadjusted.
"""

from pathlib import Path
from collections import Counter
import csv,json,re
import numpy as np
from scipy import stats
import yaml

CORPORA={
'AUTSL':('configs/stage2_hc/autsl',10),
'ASL Citizen':('configs/stage2_ext/asl_citizen',10),
'GSL':('configs/stage2_hc/gsl',20)}
audit={'protocol':{'main_comparison':'learned one-shot top-48 minus full skeleton','normalization_seeds':[4000,4001,4002],'lip_seeds':[4000,4001,4002],'confidence_intervals':'paired Student t intervals, unadjusted, exploratory','macro_recall':'equal weight per class with test support > 0','frequency_bins':'GSL training clips per class: 1-9, 10-49, 50-99, 100+'},'corpora':{}}

def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def summarize(values, compare_zero=True):
    x=np.asarray(values,dtype=float)
    result={'mean':float(x.mean()),'sd':float(x.std(ddof=1)),'n':len(x),'values':x.tolist()}
    if len(x)>1:
        lo,hi=stats.t.interval(.95,len(x)-1,loc=x.mean(),scale=stats.sem(x))
        result['ci95']=[float(lo),float(hi)]
        if compare_zero:
            result['p_unadjusted']=float(stats.ttest_1samp(x,0).pvalue)
    return result

for corpus,(directory,nseeds) in CORPORA.items():
    cfgs={}
    metrics={}
    metric_files={}
    conditions={'topk543':nseeds,'topk48':nseeds,'normsub48':3,'top88':3,'union88':3}
    for condition,n in conditions.items():
        for seed in range(4000,4000+n):
            path=Path(directory)/f'{condition}_seed{seed}.yaml'
            cfg=yaml.safe_load(path.read_text())
            fs=list((Path(cfg['save'])/'predictions').glob('*.metrics.json'))
            assert len(fs)==1,(path,len(fs))
            cfgs[(condition,seed)]=cfg
            metrics[(condition,seed)]=json.loads(fs[0].read_text())
            metric_files[(condition,seed)]=fs[0]
    basecfg=cfgs[('topk543',4000)]
    testrows=rows(basecfg['test_csv'])
    trainrows=rows(basecfg['train_csv'])
    testcounts=Counter(int(r['label']) for r in testrows)
    traincounts=Counter(int(r['label']) for r in trainrows)
    testlabels=sorted(testcounts)
    expected={Path(r['skel_path']).name:int(r['label']) for r in testrows}
    rgb_for_prediction={Path(r['skel_path']).name:Path(r['rgb_path']).name for r in testrows}
    assert len(expected)==len(testrows)
    for key,m in metrics.items():
        for label,count in testcounts.items():
            assert m[str(label)]['support']==count,(corpus,key,label)
        micro=sum(m[str(label)]['recall']*count for label,count in testcounts.items())/len(testrows)
        assert abs(micro-m['accuracy'])<1e-10
    def accuracy(condition,seeds):
        return np.array([metrics[(condition,seed)]['accuracy']*100 for seed in seeds])
    def macro(condition,seeds,labels):
        assert labels
        return np.array([np.mean([metrics[(condition,seed)][str(label)]['recall'] for label in labels])*100 for seed in seeds])
    seeds=list(range(4000,4000+nseeds))
    small=[4000,4001,4002]
    result={'test_clips':len(testrows),'test_classes':len(testlabels),'seeds':seeds,
        'normalization48_vs_full':summarize(accuracy('normsub48',small)-accuracy('topk543',small)),
        'normalization48_vs_default48':summarize(accuracy('normsub48',small)-accuracy('topk48',small)),
        'lip_union88_vs_top88':summarize(accuracy('union88',small)-accuracy('top88',small)),
        'lip_union88_vs_top48':summarize(accuracy('union88',small)-accuracy('topk48',small)),
        'lip_means':{condition:summarize(accuracy(condition,small),compare_zero=False) for condition in ['topk48','top88','union88']},
        'macro_recall48':summarize(macro('topk48',seeds,testlabels),compare_zero=False),
        'macro_recall_full':summarize(macro('topk543',seeds,testlabels),compare_zero=False),
        'source_config_directory':directory}
    result['macro_recall48_minus_full']=summarize(macro('topk48',seeds,testlabels)-macro('topk543',seeds,testlabels))
    for seed in small:
        a,b=cfgs[('top88',seed)],cfgs[('union88',seed)]
        differing={key for key in set(a)|set(b) if a.get(key)!=b.get(key)}
        assert differing<= {'save','joint_indices_file'},(corpus,seed,differing)
        c,d=cfgs[('normsub48',seed)],cfgs[('topk48',seed)]
        differing={key for key in set(c)|set(d) if c.get(key)!=d.get(key)}
        assert differing<= {'save','normalization_scope'},(corpus,seed,differing)
        aindices=json.loads(Path(a['joint_indices_file']).read_text())
        bindices=json.loads(Path(b['joint_indices_file']).read_text())
        top48=json.loads(Path(cfgs[('topk48',seed)]['joint_indices_file']).read_text())
        def unpack(x):
            return x if isinstance(x,list) else x.get('indices',x.get('joint_indices'))
        ai,bi,ti=unpack(aindices),unpack(bindices),unpack(top48)
        assert len(ai)==len(set(ai))==len(bi)==len(set(bi))==88
        assert set(ti)<=set(ai) and set(ti)<=set(bi)
        assert sum(i<468 for i in ti)==0 and sum(i<468 for i in bi)==40
    if corpus=='GSL':
        result['training_frequency_bins']={}
        for label,lo,hi in [('1-9',1,9),('10-49',10,49),('50-99',50,99),('100+',100,10**9)]:
            labels=[l for l in testlabels if lo<=traincounts[l]<=hi]
            if not labels:
                result['training_frequency_bins'][label]={'test_classes':0,'test_clips':0}
                continue
            result['training_frequency_bins'][label]={'test_classes':len(labels),'test_clips':sum(testcounts[l] for l in labels),
                'macro48':summarize(macro('topk48',seeds,labels),compare_zero=False),
                'macro_full':summarize(macro('topk543',seeds,labels),compare_zero=False),
                'difference':summarize(macro('topk48',seeds,labels)-macro('topk543',seeds,labels))}
    else:
        if corpus=='ASL Citizen':
            smap=json.loads(Path('data/asl_citizen/signer_map.json').read_text())
            signer=lambda filename:str(smap[filename])
        else:
            def signer(filename):
                match=re.match(r'(signer[0-9]+)_',filename)
                assert match,filename
                return match[1]
        assignments={filename:signer(rgb_for_prediction[filename]) for filename in expected}
        signer_counts=Counter(assignments.values())
        by_signer={s:{'topk543':[],'topk48':[]} for s in sorted(signer_counts)}
        for condition in ['topk543','topk48']:
            for seed in seeds:
                fs=list(metric_files[(condition,seed)].parent.glob('*.predictions.csv'))
                assert len(fs)==1
                preds=rows(fs[0])
                assert len(preds)==len(testrows)
                assert len({Path(r['test_video']).name for r in preds})==len(expected)
                assert {Path(r['test_video']).name for r in preds}==set(expected)
                correct=Counter()
                for r in preds:
                    filename=Path(r['test_video']).name
                    label=int(r['label'])
                    assert label==expected[filename]
                    if label==int(r['prediction']):
                        correct[assignments[filename]]+=1
                assert abs(sum(correct.values())/len(preds)-metrics[(condition,seed)]['accuracy'])<1e-10
                for s,n in signer_counts.items():
                    by_signer[s][condition].append(correct[s]/n*100)
        result['signers']={s:{'clips':signer_counts[s],'full_mean':float(np.mean(v['topk543'])),
            'top48_mean':float(np.mean(v['topk48'])),'difference':summarize(np.array(v['topk48'])-np.array(v['topk543']))} for s,v in by_signer.items()}
        diffs=[v['difference']['mean'] for v in result['signers'].values()]
        result['signer_summary']={'n':len(diffs),'positive_mean_gains':sum(d>0 for d in diffs),'min_gain':min(diffs),'max_gain':max(diffs)}
    audit['corpora'][corpus]=result

print(json.dumps(audit,sort_keys=True))
