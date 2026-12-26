"""Week 7 validation-only error review using the frozen Week 5 models."""
import argparse
import csv
import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('week5', HERE.parent/'Week-05'/'explain.py')
w5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w5)


def tokens(value):
    return [x.strip().strip("'\"").strip() for x in value.split(';') if x.strip()]


def counts(mask, patients):
    return {'records': int(mask.sum()), 'patients': len(set(patients[mask]))}


def descriptions():
    result = {}
    with (HERE.parent.parent/'ECG-Dataset'/'ECGCode.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            code=row['AHA(Category&Code)'].strip()
            if code and code != 'N/A': result.setdefault(code,[]).append(row['Description'])
    return result


def show_case(case, sig, cams):
    t=np.arange(2500)/500
    fig,axs=plt.subplots(5,1,figsize=(15,10),sharex=True,constrained_layout=True)
    for ax,idx in zip(axs[:3],[1,6,8]):
        ax.plot(t,sig[idx],color='#1b2731',lw=.85)
        ax.set_ylabel(f'{w5.LEADS[idx]} (mV)'); ax.grid(alpha=.22)
    for j,(ax,heat) in enumerate(zip(axs[3:],cams)):
        maximum=float(heat.max()); norm=heat/maximum if maximum>0 else heat
        points=np.column_stack((t,sig[1])).reshape(-1,1,2)
        segments=np.concatenate((points[:-1],points[1:]),axis=1)
        lc=LineCollection(segments,cmap='inferno',norm=plt.Normalize(0,1),linewidth=1.5)
        lc.set_array((norm[:-1]+norm[1:])/2); ax.add_collection(lc)
        ax.set_xlim(0,5); ax.set_ylim(float(sig[1].min())-.15,float(sig[1].max())+.15)
        mod=case['models'][j]
        ax.set_ylabel('II (mV)'); ax.grid(alpha=.22)
        ax.set_title(f"{mod['name']} | score {mod['score']:.3f} | threshold {mod['threshold']:.2f} | {mod['outcome']}",fontsize=10)
    axs[-1].set_xlabel('Time from recording start (s)')
    fig.colorbar(lc,ax=axs[3:],shrink=.75,label='Relative positive Grad-CAM (separate scales)')
    fig.suptitle(f"{case['category']} | {case['ecg_id']} | age {case['age_days']} days | original {case['original_leads']}-lead | Q21.0 label {case['label']}")
    fig.savefig(HERE/'figures'/f"{case['category']}_{case['ecg_id']}.png",dpi=145)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('waveforms',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    _, rows, heldout=w5.partition()
    assert len(rows)==2169 and heldout==1747
    y=np.array([w5.target(r) for r in rows],dtype=bool)
    age=np.array([int(r['Age'][:-1]) if r['Age'].endswith('d') and r['Age'][:-1].isdigit() else -1 for r in rows])
    assert np.all(age>=0)
    lead=np.array([int(r['Lead']) for r in rows])
    patients=np.array([r['Patient_ID'] for r in rows])
    aha_normal=np.array(['A1' in tokens(r['AHA_code']) for r in rows])
    nets=w5.load_models(); scores=np.empty((len(rows),2),dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=pool.map(lambda row:w5.read_signal(args.waveforms,row),rows)
        for start in range(0,len(rows),64):
            signal=np.stack([next(records) for _ in range(min(64,len(rows)-start))])
            signal-=signal.mean(axis=2,keepdims=True)
            with torch.no_grad():
                for j,net in enumerate(nets): scores[start:start+len(signal),j]=net(torch.from_numpy(signal)).flatten().sigmoid().numpy()
            if start%512==0: print('scored',start,flush=True)
    threshold=np.array([m[2] for m in w5.MODELS]); pred=scores>=threshold
    for j,expected in enumerate(((166,477,30,1496),(127,98,69,1875))):
        got=tuple(int(m.sum()) for m in [y & pred[:,j], ~y & pred[:,j], y & ~pred[:,j], ~y & ~pred[:,j]])
        assert got==expected, (got,expected)
    joint_fn=y & ~pred[:,0] & ~pred[:,1]
    joint_fp=~y & pred[:,0] & pred[:,1]
    # Ordered before viewing signals or maps. Selection score is the original model's
    # validation score closest to the pool median; earlier selections take priority.
    specs=[
        ('joint_fn_normal_statement',joint_fn & aha_normal),
        ('joint_fn_older_non_normal_statement',joint_fn & (age>=1825) & ~aha_normal),
        ('original_tp_experimental_fn',y & pred[:,0] & ~pred[:,1]),
        ('joint_fp_9lead',joint_fp & (lead==9)),
        ('joint_fp_12lead',joint_fp & (lead==12)),
        ('joint_tp_normal_statement',y & pred[:,0] & pred[:,1] & aha_normal),
        ('joint_tn_normal_statement',~y & ~pred[:,0] & ~pred[:,1] & aha_normal),
    ]
    mapping=descriptions(); selected=[]; used=set(); (HERE/'figures').mkdir(exist_ok=True)
    for category,mask in specs:
        indices=np.flatnonzero(mask)
        if not len(indices):
            selected.append(dict(category=category,pool_records=0,unavailable='empty pool')); continue
        median=float(np.median(scores[indices,0]))
        ranked=sorted(indices,key=lambda i:(abs(float(scores[i,0])-median),rows[i]['ECG_ID']))
        available=[i for i in ranked if patients[i] not in used]
        if not available:
            selected.append(dict(category=category,pool_records=len(indices),unavailable='no unused patient')); continue
        i=available[0]; used.add(patients[i]); row=rows[i]
        raw=w5.read_signal(args.waveforms,row); raw-=raw.mean(axis=1,keepdims=True)
        xt=torch.from_numpy(raw[None]); model_details=[]; cams=[]
        for j,(name,path,cutoff) in enumerate(w5.MODELS):
            score,heat,lowres=w5.cam(nets[j],xt)
            np.testing.assert_allclose(score,scores[i,j],atol=2e-6)
            assert np.isfinite(heat).all()
            outcome='TP' if y[i] and pred[i,j] else 'FN' if y[i] else 'FP' if pred[i,j] else 'TN'
            model_details.append(dict(name=name,score=score,threshold=cutoff,outcome=outcome,
                                      cam_peak_s=float(np.argmax(heat)/500),cam_max=float(lowres.max())))
            cams.append(heat)
        a=tokens(row['AHA_code'])
        case=dict(category=category,pool_records=int(len(indices)),pool_patients=len(set(patients[indices])),
                  median_original_score=median,ecg_id=row['ECG_ID'],patient_id=row['Patient_ID'],
                  age_days=int(age[i]),original_leads=int(lead[i]),label=int(y[i]),
                  recorded_icd10=tokens(row['ICD-10 code']),recorded_aha_tokens=a,
                  recorded_aha_descriptions=[dict(token=tok,descriptions=mapping.get(tok,[])) for tok in a],
                  recorded_chn_tokens=tokens(row['CHN_code']),models=model_details,
                  input_window_seconds=[0,5],figure=f"figures/{category}_{row['ECG_ID']}.png")
        show_case(case,raw,cams); selected.append(case)
        print('selected',category,row['ECG_ID'],flush=True)
    groups={
        'validation_all':np.ones(len(rows),dtype=bool),
        'q210':y,'q210_normal_statement':y & aha_normal,
        'no_q210_normal_statement':~y & aha_normal,
        'joint_false_negative':joint_fn,
        'joint_false_negative_normal_statement':joint_fn & aha_normal,
        'joint_false_negative_age_1825_plus':joint_fn & (age>=1825),
        'original_tp_experimental_fn':y & pred[:,0] & ~pred[:,1],
        'joint_false_positive':joint_fp,
        'joint_false_positive_9lead':joint_fp & (lead==9),
        'joint_false_positive_12lead':joint_fp & (lead==12),
        'joint_true_positive_normal_statement':y & pred[:,0] & pred[:,1] & aha_normal,
        'joint_true_negative_normal_statement':~y & ~pred[:,0] & ~pred[:,1] & aha_normal,
    }
    # Recording counts for each outcome by age and acquisition format.
    strata={}
    for name,mask in [('joint_fn',joint_fn),('joint_fp',joint_fp),('original_tp_experimental_fn',y & pred[:,0] & ~pred[:,1])]:
        strata[name]={}
        for label,sub in [('under_365d',age<365),('365_to_1824d',(age>=365)&(age<1825)),('1825d_plus',age>=1825),('9lead',lead==9),('12lead',lead==12)]:
            strata[name][label]=counts(mask & sub,patients)
    report=dict(selection='Pools in listed order; within each pool choose original-model score closest to pool median, tie ECG ID; exclude patients already selected; no visual selection.',
                target='Exact Q21.0 token in linked inpatient diagnoses',
                statement='Exact A1 token in AHA_code; ECGCode.csv maps A1 to Normal ECG; retain all other statement tokens',
                validation_records=len(rows),heldout_patients_evaluated=0,
                setting='First 2500 samples at 500 Hz; nine shared leads; per-lead mean-centering; Week 5 positive-logit Grad-CAM',
                model_checkpoints=[dict(name=n,threshold=t,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p,t in w5.MODELS],
                group_counts={k:counts(v,patients) for k,v in groups.items()},error_strata=strata,cases=selected)
    (HERE/'failure_cases.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=True),flush=True)

if __name__=='__main__':
    main()
