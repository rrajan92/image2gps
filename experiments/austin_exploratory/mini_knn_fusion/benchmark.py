"""Synthetic throughput benchmark ONLY: not accuracy or leaderboard runtime."""
import csv,time
from pathlib import Path
import numpy as np
from mini_knn import normalize
rng=np.random.default_rng(5190)
d=2304
out=[]
for n in (128,256,512,1024,2048,5923):
    db=normalize(rng.normal(size=(n,d)).astype(np.float32))
    q=normalize(rng.normal(size=(128,d)).astype(np.float32))
    gps=rng.random((n,2))
    def search(v):
        sim=db@v
        ids=np.argpartition(sim,-3)[-3:]
        dist=np.sqrt(np.maximum(1e-12,2-2*sim[ids]))
        w=1/dist
        return w@gps[ids]/w.sum()
    for v in q[:10]:search(v)
    times=[]
    for _ in range(5):
        for v in q:
            t=time.perf_counter_ns();search(v);times.append((time.perf_counter_ns()-t)/1e6)
    out.append(dict(n_db=n,dimension=d,feature_mib=db.nbytes/2**20,median_ms=np.median(times),p90_ms=np.percentile(times,90)))
with (Path(__file__).parent/'synthetic_latency.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(*out,sep='\n')
