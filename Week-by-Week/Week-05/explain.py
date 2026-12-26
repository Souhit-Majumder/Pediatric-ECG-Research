"""Explain frozen Week 4 models on validation ECGs only."""
import argparse, json, sys, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'Week-04'))
from prepare import partition, target, read_signal, LEADS
from train import model

MODELS = [('original', HERE.parent/'Week-04'/'vsd_cnn.pt', .50),
          ('weight_3_57', HERE.parent/'Week-04'/'experiments'/'sqrt_ratio.pt', .45)]

def load_models():
    nets = []
    for name, path, threshold in MODELS:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['leads'] == LEADS and ck['samples'] == 2500 and ck['target'] == 'Q21.0'
        net = model().eval(); net.load_state_dict(ck['state_dict'])
        nets.append(net)
        print(name, 'epoch', ck['epoch'], 'weight', ck['positive_weight'], flush=True)
    return nets

def cam(net, x):
    # Grad-CAM at the last ReLU: post-BN activation, before global averaging.
    activation = net[:11](x).detach().requires_grad_(True)
    logit = net[11:](activation).flatten()[0]
    grad, = torch.autograd.grad(logit, activation)
    raw = (grad.mean(dim=2, keepdim=True) * activation).sum(dim=1).relu()
    # Independent check for this GAP + linear head: gradient weights equal classifier weights / time bins.
    direct = (activation * net[-1].weight.detach().view(1, -1, 1)).sum(dim=1).relu() / activation.shape[-1]
    torch.testing.assert_close(raw, direct, rtol=1e-5, atol=1e-8)
    up = F.interpolate(raw[:, None, :], size=2500, mode='linear', align_corners=False)[0,0].detach().numpy()
    return float(logit.detach().sigmoid()), up, raw.detach().numpy()[0]

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('waveforms', type=Path); args=parser.parse_args()
    torch.set_num_threads(4)
    _, rows, heldout = partition(); assert len(rows)==2169 and heldout==1747
    nets=load_models(); scores=np.empty((len(rows),2), dtype=np.float32)
    # Validation records only; no development cache or reserved records needed.
    with ThreadPoolExecutor(max_workers=8) as pool:
        iterator=pool.map(lambda row: read_signal(args.waveforms,row), rows)
        for start in range(0,len(rows),64):
            batch=np.stack([next(iterator) for _ in range(min(64,len(rows)-start))])
            batch-=batch.mean(axis=2,keepdims=True)
            x=torch.from_numpy(batch)
            with torch.no_grad():
                for j,net in enumerate(nets): scores[start:start+len(batch),j]=net(x).flatten().sigmoid().numpy()
            if start%512==0: print('scored',start,flush=True)
    y=np.array([target(r) for r in rows],dtype=bool); pred=scores >= np.array([.50,.45])
    assert tuple(((~y)&pred[:,0]).sum() for _ in [0]) == (477,)
    assert (y&pred[:,0]).sum()==166
    # Joint true positives and joint false positives, closest to median original score,
    # selected separately by acquisition format; ties by ECG ID. One patient per example.
    specs=[('joint_tp', y & pred[:,0] & pred[:,1]),
           ('joint_fp_9', ~y & pred[:,0] & pred[:,1] & np.array([r['Lead']=='9' for r in rows])),
           ('joint_fp_12', ~y & pred[:,0] & pred[:,1] & np.array([r['Lead']=='12' for r in rows])),
           ('original_fp_experiment_tn', ~y & pred[:,0] & ~pred[:,1])]
    selected=[]; used=set()
    for label, mask in specs:
        inds=np.flatnonzero(mask); med=float(np.median(scores[inds,0]));
        order=sorted(inds,key=lambda i:(abs(float(scores[i,0])-med),rows[i]['ECG_ID']))
        i=next(i for i in order if rows[i]['Patient_ID'] not in used); used.add(rows[i]['Patient_ID'])
        selected.append((label,i,len(inds),med))
    out=HERE/'figures'; out.mkdir(exist_ok=True)
    cases=[]
    for label,i,count,med in selected:
        row=rows[i]; signal=read_signal(args.waveforms,row); signal-=signal.mean(axis=1,keepdims=True)
        x=torch.from_numpy(signal[None]); t=np.arange(2500)/500
        fig,axes=plt.subplots(2,1,figsize=(16,6),sharex=True,sharey=True,constrained_layout=True)
        maps=[]
        for j,(ax,net) in enumerate(zip(axes,nets)):
            score,heat,raw=cam(net,x); np.testing.assert_allclose(score,scores[i,j],atol=2e-6)
            peak=float(heat.max()); norm=heat/peak if peak>0 else heat
            # Color Lead II by temporal map; same heat applies to all nine input leads.
            points=np.column_stack((t,signal[1])).reshape(-1,1,2)
            segments=np.concatenate([points[:-1],points[1:]],axis=1)
            lc=LineCollection(segments,cmap='inferno',norm=plt.Normalize(0,1),linewidth=1.7)
            lc.set_array((norm[:-1]+norm[1:])/2); ax.add_collection(lc)
            ax.set_xlim(0,5); ax.set_ylim(float(signal[1].min())-.15,float(signal[1].max())+.15)
            ax.grid(alpha=.25); ax.set_ylabel('Lead II (mV)'); ax.set_title(f'{MODELS[j][0]}: score {score:.3f}, threshold {MODELS[j][2]:.2f}')
            maps.append(dict(score=score, raw_cam_max=float(raw.max()), peak_time_s=float(t[np.argmax(heat)]),
                             top_10_percent_time_s=[float(t[k]) for k in np.flatnonzero(norm>=.9)[::50]] if peak>0 else [],
                             edge_max_fraction=float(max(norm[:100].max(),norm[-100:].max()))))
        fig.colorbar(lc,ax=axes,label='Relative positive Grad-CAM (independently scaled)')
        axes[-1].set_xlabel('Time (s)'); fig.suptitle(f'{label} | {row["ECG_ID"]} | original {row["Lead"]}-lead format | Q21.0 label {int(y[i])}')
        name=f'{label}_{row["ECG_ID"]}.png'; fig.savefig(out/name,dpi=150); plt.close(fig)
        cases.append(dict(category=label,ecg_id=row['ECG_ID'],patient_id=row['Patient_ID'],original_leads=int(row['Lead']),label=int(y[i]),selection_pool=count,median_original_score=med,models=maps,figure='figures/'+name))
    report=dict(method='Grad-CAM last post-ReLU activation (net[10]), positive Q21.0 logit',window='first 2500 samples at 500 Hz; per-lead mean centered; nine shared leads',thresholds=[.5,.45],selection='validation only; joint TP, joint FP stratified by original lead format, and original FP/experimental TN; nearest median original score per pool, tie ECG ID, no repeated patient',models=[dict(name=n,checkpoint=str(p.relative_to(HERE.parent.parent)).replace('\\','/'),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),threshold=th) for n,p,th in MODELS],cases=cases)
    (HERE/'cases.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(cases,indent=2),flush=True)
if __name__=='__main__': main()
