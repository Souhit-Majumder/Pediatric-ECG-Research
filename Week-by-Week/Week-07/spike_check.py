"""Post-hoc local replacement test for one visually identified spike."""
import argparse, importlib.util, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('week5',HERE.parent/'Week-05'/'explain.py'); w5=importlib.util.module_from_spec(spec);spec.loader.exec_module(w5)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('waveforms',type=Path);args=p.parse_args()
    torch.set_num_threads(4)
    report=json.loads((HERE/'failure_cases.json').read_text(encoding='utf8'))
    case=next(c for c in report['cases'] if c['category']=='original_tp_experimental_fn')
    assert case['ecg_id']=='P02051_E01', 'Post-hoc interval was chosen for this specific case.'
    _,rows,_=w5.partition();row=next(r for r in rows if r['ECG_ID']==case['ecg_id'])
    original=w5.read_signal(args.waveforms,row)
    edited=original.copy();start=500;stop=550  # samples [500,550), 1.00 to <1.10 seconds
    for k in range(edited.shape[0]):
        edited[k,start:stop]=np.interp(np.arange(start,stop),[start-1,stop],[original[k,start-1],original[k,stop]])
    nets=w5.load_models(); values=[]
    for data in (original,edited):
        data=data.copy();data-=data.mean(axis=1,keepdims=True)
        with torch.no_grad(): values.append([float(net(torch.from_numpy(data[None])).sigmoid().item()) for net in nets])
    np.testing.assert_allclose(values[0],[m['score'] for m in case['models']],atol=2e-6)
    t=np.arange(2500)/500;fig,axes=plt.subplots(2,1,figsize=(11,5),sharex=True,constrained_layout=True)
    for ax,idx in zip(axes,[6,8]):
        ax.plot(t,original[idx],label='Observed',color='#243b53',lw=1)
        ax.plot(t,edited[idx],label='Locally replaced',color='#d97824',lw=1)
        ax.axvspan(1,1.1,color='orange',alpha=.16); ax.set_ylabel(f'{w5.LEADS[idx]} (mV)');ax.grid(alpha=.2);ax.set_xlim(.8,1.3)
    axes[0].legend();axes[-1].set_xlabel('Time (s)')
    fig.suptitle('Post-hoc replacement of 1.00–<1.10 s in all nine input leads')
    fig.savefig(HERE/'figures'/'posthoc_spike_replacement_P02051_E01.png',dpi=150);plt.close(fig)
    out=dict(ecg_id=case['ecg_id'],interval_seconds=[1.0,1.1],sample_interval='[500,550)',intervention='Replace all 9 leads by straight lines between samples 499 and 550; then center each 5-second lead. Post-hoc after viewing case; not a physiological intervention.',
             displayed_original_min_mV={w5.LEADS[k]:float(original[k,start:stop].min()) for k in (6,8)},
             scores=[dict(model=n,threshold=th,original=values[0][j],edited=values[1][j],difference=values[1][j]-values[0][j]) for j,(n,_,th) in enumerate(w5.MODELS)],
             figure='figures/posthoc_spike_replacement_P02051_E01.png')
    (HERE/'spike_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
