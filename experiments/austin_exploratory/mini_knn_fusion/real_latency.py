"""Actual cached training/query descriptors, search and fusion only; no encoder."""
import csv,time,sys
from pathlib import Path
import numpy as np
from mini_knn import normalize,read_index,retrieve,error
root=Path(__file__).resolve().parent
cache=root.parent/'mini_knn_inputs'
f=normalize(np.load(cache/'train_features.npy'));q=normalize(np.load(cache/'validation_features.npy'))
_,gps=read_index(cache/'train_index.csv')
z=np.load(root/'real_results/predictions.npz');raw=z['raw']
banks=np.load(root/'real_results/bank_indices.npz')
rows=[]
for key in ('grid20m_q4','grid10m_q4','grid20m_q8','grid10m_q8','full'):
    ids=banks[key]; db=f[ids].copy(); coords=gps[ids].copy(); scale=np.array([111195.,85260.])
    def run(i):
        sim=db@q[i]; order=np.argsort(-sim,kind='stable')[:3]
        d=np.sqrt(np.maximum(0,2-2*sim[order])); w=1/np.maximum(d,1e-6);w/=w.sum()
        points=coords[order];p=(w[:,None]*points).sum(axis=0)
        spread=np.sqrt((w*np.sum(((points-p)*scale)**2,axis=-1)).sum())
        return raw[i]+.5*(p-raw[i]) if spread<=20 and np.linalg.norm((p-raw[i])*scale)<=60 else raw[i]
    for i in range(10):run(i)
    timings=[]
    for i in range(len(q)):
        t=time.perf_counter_ns();run(i);timings.append((time.perf_counter_ns()-t)/1e6)
    rows.append(dict(bank=key,n_db=len(ids),feature_mib=db.nbytes/2**20,median_ms=np.median(timings),p90_ms=np.percentile(timings,90)))
with (root/'real_results/real_retrieval_latency.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(*rows,sep='\n')
