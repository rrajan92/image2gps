"""Read the supplied torch ZIP state dict using a restricted pickle reader (no torch required)."""
import io,zipfile,pickle,collections,ast
from pathlib import Path
import numpy as np
from scipy.special import erf
from mini_knn import error
class Reader(pickle.Unpickler):
    def __init__(self,z):
        self.z=z; self.prefix=z.namelist()[0].split('/')[0];super().__init__(io.BytesIO(z.read(self.prefix+'/data.pkl')))
    def find_class(self,m,n):
        if (m,n)==('collections','OrderedDict'):return collections.OrderedDict
        if m=='torch' and n in ('FloatStorage','LongStorage'):return n
        if (m,n)==('torch._utils','_rebuild_tensor_v2'):return self.tensor
        raise ValueError((m,n))
    def persistent_load(self,p):
        kind,typ,key,loc,size=p;assert kind=='storage'
        return np.frombuffer(self.z.read(self.prefix+'/data/'+key),dtype={'FloatStorage':'<f4','LongStorage':'<i8'}[typ],count=size)
    def tensor(self,storage,offset,shape,stride,*rest):
        return np.lib.stride_tricks.as_strided(storage[offset:],shape=shape,strides=tuple(s*storage.itemsize for s in stride),writeable=False)
def main():
    root=Path(__file__).resolve().parent.parent
    with zipfile.ZipFile(root/'upload/submission-soft-40m-sqrt-balanced-20261207T011346Z-1-001.zip') as z:
        model_src=z.read('submission-soft-40m-sqrt-balanced/model.py').decode()
        with zipfile.ZipFile(io.BytesIO(z.read('submission-soft-40m-sqrt-balanced/model.pt'))) as w:s=Reader(w).load()
    constants={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(model_src).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('GPS_FRAME','MODEL_KWARGS')}
    x=np.load(root/'mini_knn_inputs/validation_features.npy')
    def linear(x,k):return x@s[k+'.weight'].T+s[k+'.bias']
    def norm(x,k):return (x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)*s[k+'.weight']+s[k+'.bias']
    def gelu(x):return .5*x*(1+erf(x/np.sqrt(2)))
    shared=gelu(norm(linear(x[:,:384],'shared.0'),'shared.1'))
    gem=x[:,1920:]; pos=linear(shared,'location')+gem@s['location_gem_weight'].T
    f=np.concatenate([shared,gem],1); logits=linear(f,'zone_classifier');prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    pos+=linear(gelu(norm(linear(np.concatenate([f,prob],1),'zone_refiner.0'),'zone_refiner.1')),'zone_refiner.3')
    g=constants['GPS_FRAME']; pix=pos.astype(float)*g['scale_m']; rad=6371008.8
    gps=np.stack([g['latitude']+np.rad2deg(pix[:,1]/rad),g['longitude']+np.rad2deg(pix[:,0]/rad/np.cos(np.deg2rad(g['latitude'])))],1)
    ref=np.load(root/'mini_knn_handoff/real_results/predictions.npz')['raw']; e=error(gps,ref)
    print('max discrepancy meters',e.max(),'mean',e.mean())
    assert e.max()<.05
    import json
    (root/'mini_knn_handoff/real_results/cached_head_verification.json').write_text(json.dumps({'n':len(e),'max_discrepancy_m':float(e.max()),'mean_discrepancy_m':float(e.mean()),'note':'NumPy head vs cached balanced GPU predictions; full image encoder not executed.'},indent=2))
if __name__=='__main__':main()
