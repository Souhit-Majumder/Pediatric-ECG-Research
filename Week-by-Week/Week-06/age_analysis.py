"""Week 6: fixed age groups, frozen models and Week 5 temporal Grad-CAM."""
import argparse, csv, hashlib, importlib.util, json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('week5', HERE.parent / 'Week-05' / 'explain.py')
w5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(w5)
GROUPS = [('Under 1 year', 0, 365), ('1 to under 5 years', 365, 1825), ('5 years and older', 1825, None)]
MODEL_LABELS = ['Original (0.50)', 'Weight 3.57 (0.45)']

def ratio(n, d):
    return float(n / d) if d else None

def measures(y, score, threshold):
    pred = score >= threshold
    tp = int((y & pred).sum()); fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum()); tn = int((~y & ~pred).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                sensitivity=ratio(tp,tp+fn), specificity=ratio(tn,tn+fp), precision=ratio(tp,tp+fp),
                f1=ratio(2*tp,2*tp+fp+fn), auroc=float(roc_auc_score(y,score)) if y.any() and (~y).any() else None,
                average_precision=float(average_precision_score(y,score)) if y.any() else None)

def bootstrap(y, pred, patients, rng, reps=1000):
    # Resample people within this age group, retaining all their ECGs and paired models.
    ids, inv = np.unique(patients, return_inverse=True)
    counts = np.zeros((len(ids), 2, 4), dtype=np.int32)
    for j in range(2):
        for k, mask in enumerate((y & pred[:,j], ~y & pred[:,j], y & ~pred[:,j], ~y & ~pred[:,j])):
            counts[:,j,k] = np.bincount(inv, weights=mask.astype(int), minlength=len(ids)).astype(int)
    draws = rng.integers(0,len(ids),size=(reps,len(ids)))
    multiplicities = np.zeros((reps,len(ids)),dtype=np.int32)
    for i, row in enumerate(draws): multiplicities[i] = np.bincount(row,minlength=len(ids))
    totals = np.einsum('rp,pmc->rmc',multiplicities,counts)
    out=[]
    for j in range(2):
        tp,fp,fn,tn = (totals[:,j,k].astype(float) for k in range(4))
        result={}
        for name,num,den in [('sensitivity',tp,tp+fn),('specificity',tn,tn+fp),('precision',tp,tp+fp)]:
            vals = np.divide(num,den,out=np.full(reps,np.nan),where=den>0)
            vals=vals[np.isfinite(vals)]
            result[name] = dict(low=float(np.percentile(vals,2.5)), high=float(np.percentile(vals,97.5)), valid=int(len(vals))) if len(vals) else None
        out.append(result)
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('waveforms',type=Path)
    args=parser.parse_args(); torch.set_num_threads(4)
    _,rows,reserved=w5.partition(); assert len(rows)==2169 and reserved==1747
    ages=np.array([int(r['Age'][:-1]) if r['Age'].endswith('d') and r['Age'][:-1].isdigit() else -1 for r in rows])
    assert np.all(ages>=0), 'Unexpected or missing age format'
    y=np.array([w5.target(r) for r in rows],dtype=bool)
    patients=np.array([r['Patient_ID'] for r in rows]); leads=np.array([int(r['Lead']) for r in rows])
    nets=w5.load_models(); scores=np.empty((len(rows),2),dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=pool.map(lambda r:w5.read_signal(args.waveforms,r),rows)
        for start in range(0,len(rows),64):
            x=np.stack([next(records) for _ in range(min(64,len(rows)-start))]); x-=x.mean(axis=2,keepdims=True)
            with torch.no_grad():
                for j,net in enumerate(nets): scores[start:start+len(x),j]=net(torch.from_numpy(x)).flatten().sigmoid().numpy()
            if start%512==0: print('scored',start,flush=True)
    thresholds=np.array([m[2] for m in w5.MODELS]); pred=scores>=thresholds
    overall=[measures(y,scores[:,j],thresholds[j]) for j in range(2)]
    assert [overall[0][k] for k in ('tp','fp','fn','tn')]==[166,477,30,1496]
    assert [overall[1][k] for k in ('tp','fp','fn','tn')]==[127,98,69,1875]
    masks=[(ages>=lo) & ((ages<hi) if hi is not None else True) for _,lo,hi in GROUPS]
    assert np.all(np.sum(masks,axis=0)==1)
    rng=np.random.default_rng(42); group_results=[]
    for (label,lo,hi),mask in zip(GROUPS,masks):
        boots=bootstrap(y[mask],pred[mask],patients[mask],rng)
        models=[]
        for j,(name,_,threshold) in enumerate(w5.MODELS):
            models.append(dict(name=name,threshold=threshold,metrics=measures(y[mask],scores[mask,j],threshold),patient_bootstrap_95pct=boots[j]))
        formats={}
        for lead in (9,12):
            sub=mask & (leads==lead)
            formats[str(lead)]=dict(records=int(sub.sum()), patients=int(len(set(patients[sub]))), positive_records=int(y[sub].sum()), positive_patients=int(len(set(patients[sub & y]))), models=[measures(y[sub],scores[sub,j],thresholds[j]) for j in range(2)] if sub.any() else [])
        group_results.append(dict(group=label,lower_days=lo,upper_days_exclusive=hi,records=int(mask.sum()),patients=int(len(set(patients[mask]))),positive_records=int(y[mask].sum()),positive_patients=int(len(set(patients[mask & y]))),nine_lead_records=int((mask & (leads==9)).sum()),twelve_lead_records=int((mask & (leads==12)).sum()),models=models,formats=formats))
    group_per_patient={p:set() for p in patients}
    for gi,mask in enumerate(masks):
        for p in patients[mask]: group_per_patient[p].add(gi)
    across=sum(len(x)>1 for x in group_per_patient.values())
    output=HERE/'figures'; output.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(15,5),sharey=True,constrained_layout=True)
    for ax,metric in zip(axs,['sensitivity','specificity','precision']):
        for j,col in enumerate(['#265f9b','#d48122']):
            values=[g['models'][j]['metrics'][metric] for g in group_results]
            errors=[g['models'][j]['patient_bootstrap_95pct'][metric] for g in group_results]
            x=np.arange(3)+(j-.5)*.25
            ax.errorbar(x,values,yerr=[[max(0,v-e['low']) for v,e in zip(values,errors)],[max(0,e['high']-v) for v,e in zip(values,errors)]],fmt='o',capsize=4,color=col,label=MODEL_LABELS[j])
        ax.set_xticks(range(3),['<1 y','1–<5 y','≥5 y']); ax.set_ylim(0,1.06); ax.grid(axis='y',alpha=.25); ax.set_title(metric.title()); ax.set_ylabel('Proportion')
    axs[0].legend(loc='lower left',fontsize=9)
    fig.suptitle('Validation ECGs: fixed thresholds; patient-cluster bootstrap 95% intervals')
    fig.savefig(output/'age_performance.png',dpi=160); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    x=np.arange(3); n=np.array([g['records'] for g in group_results]); p=np.array([g['positive_records'] for g in group_results]); nine=np.array([g['nine_lead_records'] for g in group_results])
    axs[0].bar(x,p,label='Q21.0 label',color='#cf752a'); axs[0].bar(x,n-p,bottom=p,label='No Q21.0 label',color='#9cb9d4')
    axs[1].bar(x,nine,label='Original 9-lead',color='#577eaa'); axs[1].bar(x,n-nine,bottom=nine,label='Original 12-lead',color='#b9d0e4')
    for ax in axs:
        ax.set_xticks(x,['<1 y','1–<5 y','≥5 y']); ax.set_ylabel('Validation ECGs'); ax.legend(); ax.grid(axis='y',alpha=.2)
    axs[0].set_title('Label support'); axs[1].set_title('Recording format'); fig.savefig(output/'age_group_support.png',dpi=160); plt.close(fig)
    # Fixed rule within each group: joint TP and joint FP closest to group median original score.
    cases=[]; used=set()
    for outcome in ['joint_tp','joint_fp']:
        fig,axs=plt.subplots(3,2,figsize=(17,9),constrained_layout=True)
        for gi,((label,_,_),mask) in enumerate(zip(GROUPS,masks)):
            pool=mask & (y if outcome=='joint_tp' else ~y) & pred[:,0] & pred[:,1]
            idx=np.flatnonzero(pool)
            if not len(idx):
                for ax in axs[gi]: ax.text(.5,.5,'No eligible records',ha='center',transform=ax.transAxes); ax.axis('off')
                cases.append(dict(group=label,outcome=outcome,pool=0)); continue
            med=float(np.median(scores[idx,0])); ordered=sorted(idx,key=lambda i:(abs(float(scores[i,0])-med),rows[i]['ECG_ID']))
            eligible=[i for i in ordered if patients[i] not in used]
            if not eligible: raise RuntimeError(f'No unused patient in {label} {outcome}')
            i=eligible[0]; used.add(patients[i]); row=rows[i]
            sig=w5.read_signal(args.waveforms,row); sig-=sig.mean(axis=1,keepdims=True)
            xx=torch.from_numpy(sig[None]); t=np.arange(2500)/500; results=[]
            for j,ax in enumerate(axs[gi]):
                score,heat,raw=w5.cam(nets[j],xx); np.testing.assert_allclose(score,scores[i,j],atol=2e-6)
                peak=float(heat.max()); norm=heat/peak if peak>0 else heat
                points=np.column_stack((t,sig[1])).reshape(-1,1,2); segments=np.concatenate([points[:-1],points[1:]],axis=1)
                lc=LineCollection(segments,cmap='inferno',norm=plt.Normalize(0,1),linewidth=1.45); lc.set_array((norm[:-1]+norm[1:])/2); ax.add_collection(lc)
                ax.set_xlim(0,5); ax.set_ylim(float(sig[1].min())-.15,float(sig[1].max())+.15); ax.grid(alpha=.2)
                ax.set_title(f'{label} | {row["ECG_ID"]}, {ages[i]} d, {leads[i]}-lead | {MODEL_LABELS[j]} | score {score:.3f}',fontsize=9)
                ax.set_ylabel('Lead II (mV)'); ax.set_xlabel('Time (s)')
                results.append(dict(score=score,peak_time_s=float(t[np.argmax(heat)]),raw_cam_max=float(raw.max())))
            cases.append(dict(group=label,outcome=outcome,pool=int(len(idx)),selection_median_original_score=med,ecg_id=row['ECG_ID'],patient_id=row['Patient_ID'],age_days=int(ages[i]),original_leads=int(leads[i]),label=int(y[i]),models=results))
        fig.colorbar(lc,ax=axs,label='Relative positive Grad-CAM (independent scaling)',shrink=.8)
        fig.suptitle(f'{outcome.replace("_"," ").upper()}: same median-score selection rule in every age group')
        fig.savefig(output/f'age_gradcam_{outcome}.png',dpi=160); plt.close(fig)
    report=dict(age_groups='days at recording: [0,365), [365,1825), [1825,infinity)',patient_cross_group_count=across,validation_records=len(rows),reserved_patients_evaluated=0,bootstrap='1000 patient-cluster resamples per age group, seed 42, paired across models; percentile intervals; invalid denominators omitted',selection='within each age group, joint TP and joint FP; select original-model score nearest pool median, ties ECG ID; no repeated patients, joint TP groups first',models=[dict(name=n,threshold=th,checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p,th in w5.MODELS],overall=overall,groups=group_results,cases=cases)
    (HERE/'age_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (HERE/'age_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['age_group','model','threshold','records','patients','positive_records','positive_patients','nine_lead_records','twelve_lead_records','tp','fp','fn','tn','sensitivity','specificity','precision','f1','auroc','average_precision']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for g in group_results:
            for m in g['models']:
                writer.writerow(dict(age_group=g['group'],model=m['name'],threshold=m['threshold'],**{k:g[k] for k in fields if k in g},**m['metrics']))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
