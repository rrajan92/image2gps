"""Offline spatially balanced retrieval and fusion. Requires numpy only.
Run with verified feature arrays and aligned balanced raw predictions; no test labels used for selection.
"""
import argparse,csv,json,time,hashlib,sys
from pathlib import Path
import numpy as np

R=6371008.8
ORIGIN=np.array([39.951625,-75.19135]); SCALE=np.array([1,np.cos(np.deg2rad(ORIGIN[0]))])*np.pi/180*R

def xy(p): return (p-ORIGIN)*SCALE

def error(a,b):
    a,b=np.deg2rad(a),np.deg2rad(b)
    h=np.sin((a[:,0]-b[:,0])/2)**2+np.cos(a[:,0])*np.cos(b[:,0])*np.sin((a[:,1]-b[:,1])/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))

def normalize(a):
    a=np.asarray(a,dtype=np.float32); n=np.linalg.norm(a,axis=1,keepdims=True)
    if not np.isfinite(a).all() or (n<1e-8).any(): raise ValueError('bad embeddings')
    return np.ascontiguousarray(a/n)

def read_index(p):
    with p.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert [int(r['index']) for r in rows]==list(range(len(rows)))
    names=[r['image'].replace('\\','/') for r in rows]
    assert len(set(names))==len(names)
    return names,np.array([[float(r['latitude']),float(r['longitude'])] for r in rows])

def choose(f,gps,cell,quota):
    # Each occupied cell retains a visual medoid, then diverse farthest-first features.
    bins=np.floor(xy(gps)/cell).astype(int)
    out=[]
    for key in sorted(set(map(tuple,bins))):
        ids=np.flatnonzero((bins==key).all(axis=1)); v=f[ids]
        first=int(np.argmax(v@v.mean(axis=0))); picked=[first]
        similarity=v@v[first]; similarity[first]=np.inf
        for _ in range(min(quota,len(ids))-1):
            j=int(np.argmin(similarity)); picked.append(j)
            similarity=np.maximum(similarity,v@v[j]); similarity[picked]=np.inf
        out.extend(ids[picked])
    return np.array(sorted(out))

def retrieve(q,f,gps,ids,k):
    sim=q@f[ids].T
    order=np.argsort(-sim,axis=1,kind='stable')[:,:k]
    neighbors=ids[order]; d=np.sqrt(np.maximum(0,2-2*np.take_along_axis(sim,order,axis=1)))
    w=1/np.maximum(d,1e-6); w/=w.sum(axis=1,keepdims=True)
    points=gps[neighbors]; pred=(w[:,:,None]*points).sum(axis=1)
    spread=np.sqrt((w*np.sum((xy(points)-xy(pred[:,None,:]))**2,axis=-1)).sum(axis=1))
    return pred,d[:,0],spread

def run(train,val,tgps,truth,raw,sessions,out,projector=None):
    out.mkdir(parents=True,exist_ok=False)
    train,val=normalize(train),normalize(val)
    configs=[]; predictions={}; banks={}; rng=np.random.default_rng(5190)
    def add(name,pred,bank,k,beta,gate):
        e=error(pred,truth); predictions[name]=pred
        configs.append(dict(name=name,bank=bank,n_db=len(banks[bank]) if bank else 0,k=k,beta=beta,gate=gate,mean_m=float(e.mean()),median_m=float(np.median(e)),p90_m=float(np.percentile(e,90)),std_m=float(e.std())))
    add('raw',raw,'',0,0,'none')
    banks['full']=np.arange(len(train))
    for cell in (10,20):
        for quota in (4,8):
            key=f'grid{cell}m_q{quota}'; ids=choose(train,tgps,cell,quota); banks[key]=ids
            banks['random_'+key]=np.sort(rng.choice(len(train),len(ids),replace=False))
    timings=[]
    for bank,ids in banks.items():
        kmax=min(3,len(ids)); db=train[ids].copy(); start=time.perf_counter()
        for _ in range(100): _=db@val[0]
        timings.append(dict(bank=bank,n_db=len(ids),feature_bytes=db.nbytes,matvec_ms=(time.perf_counter()-start)*10))
        for k in (1,kmax):
            if k==1 and kmax==1 and any(c['bank']==bank for c in configs):continue
            p,d,spread=retrieve(val,train,tgps,ids,k)
            for beta in (.25,.5,.75,1.):
                add(f'{bank}_k{k}_b{beta}',raw+beta*(p-raw),bank,k,beta,'none')
            if k>1:
                # Fixed agreement gate, no threshold fitted from validation labels.
                w=.5*((spread<=20)&(np.linalg.norm(xy(p)-xy(raw),axis=1)<=60))
                add(f'{bank}_k{k}_gated',raw+w[:,None]*(p-raw),bank,k,.5,'spread20_agreement60')
    if projector is not None:
        for c in configs.copy():
            pred=projector.apply(predictions[c['name']], 'polygon', 1.0)
            add(c['name']+'_polygon',pred,c['bank'],c['k'],c['beta'],c['gate'])
    def write(name,rows):
        with (out/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write('summary.csv',sorted(configs,key=lambda d:d['mean_m']));write('retrieval_timing.csv',timings)
    errors={k:error(p,truth) for k,p in predictions.items()}; hold=[]
    for s in sorted(set(sessions)):
        fit=sessions!=s; test=~fit
        eligible=[c for c in configs if c['bank'] and c['bank'].startswith('grid')]+[c for c in configs if not c['bank']]
        best=min(eligible,key=lambda c:errors[c['name']][fit].mean())
        for c in [x for x in configs if not x['bank']]+[best]:
            e=errors[c['name']][test];hold.append(dict(held_out=s,name=c['name'],n=int(test.sum()),mean_m=e.mean(),median_m=np.median(e),p90_m=np.percentile(e,90)))
    write('session_holdout.csv',hold)
    np.savez_compressed(out/'predictions.npz',truth=truth,raw=raw,sessions=sessions,**{k:v for k,v in predictions.items() if k!='raw'})
    np.savez_compressed(out/'bank_indices.npz',**banks)
    print('Top results:',sorted(configs,key=lambda c:c['mean_m'])[:5]);print('Holdouts:',hold)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--polygon-experiment',type=Path);a=p.parse_args()
    tn,tgps=read_index(a.cache/'train_index.csv');vn,truth=read_index(a.cache/'validation_index.csv')
    assert not set(tn)&set(vn)
    with np.load(a.raw,allow_pickle=False) as z:
        names=[str(n).replace('\\','/') for n in z['images']];assert len(set(names))==len(names) and set(names)==set(vn)
        idx={n:i for i,n in enumerate(names)}; order=[idx[n] for n in vn];raw=z['raw'][order];assert np.allclose(truth,z['truth'][order],rtol=0,atol=1e-9)
    train=np.load(a.cache/'train_features.npy',allow_pickle=False);val=np.load(a.cache/'validation_features.npy',allow_pickle=False)
    assert train.ndim==val.ndim==2 and train.shape==(len(tn),val.shape[1]) and len(val)==len(vn)
    sessions=np.array([n.split('/')[1] for n in vn]);assert len(set(sessions))==2
    assert len(tn)==5923 and len(vn)==584, 'Unexpected original split size'
    assert np.isfinite(raw).all() and np.isfinite(truth).all() and np.isfinite(tgps).all()
    meta=json.loads((a.cache/'metadata.json').read_text())['specification']
    inventory=meta['image_inventory']
    assert [r['image'].replace(chr(92),'/') for r in inventory if r['split']=='train']==tn
    assert [r['image'].replace(chr(92),'/') for r in inventory if r['split']=='validation']==vn
    projector=None
    if a.polygon_experiment:
        sys.path.insert(0,str(a.polygon_experiment.resolve()))
        from polygon_ablation import PolygonProjection,DEFAULT_BOUNDS
        projector=PolygonProjection(a.polygon_experiment/'inputs/campus.geojson',DEFAULT_BOUNDS,a.polygon_experiment/'walkable.geojson')
    run(train,val,tgps,truth,raw,sessions,a.output,projector)
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [a.raw,*[a.cache/n for n in ['train_index.csv','validation_index.csv','train_features.npy','validation_features.npy','metadata.json']]]}
    (a.output/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':main()
