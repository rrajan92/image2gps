"""Create a new submission from original balanced export and selected bank.
Requires torch on user's machine. Does not edit source bundle.
"""
import argparse,hashlib,shutil,json,sys,importlib.util
from pathlib import Path
import numpy as np
import torch

def load_module(path):
    spec=importlib.util.spec_from_file_location('_mini_model',path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--bank',type=Path,default=Path(__file__).with_name('candidate_bank.npz'))
    ap.add_argument('--cache',type=Path,default=Path('runs/knn-ablation-v1'))
    ap.add_argument('--raw',type=Path,default=Path('runs/balanced-polygon-ablation-v1/cached_predictions.npz'))
    a=ap.parse_args()
    assert not a.output.exists()
    manifest=json.loads(Path(__file__).with_name('candidate_manifest.json').read_text())
    for f,h in manifest['source_sha256'].items():assert sha(a.source/f)==h, f'Wrong source: {f}'
    assert sha(a.bank)==manifest['bank_sha256']
    state=torch.load(a.source/'model.pt',map_location='cpu',weights_only=True)
    # Verify the training feature encoder, rather than relying on matching dimensions.
    original=Path('runs/rahul_baseline/checkpoint.pt')
    meta=json.loads((a.cache/'metadata.json').read_text())['specification']
    assert sha(original)==meta['checkpoint_sha256'], 'Original checkpoint/cache mismatch'
    cache_state=torch.load(original,map_location='cpu',weights_only=True)['model']
    old={k:v for k,v in cache_state.items() if k.startswith('backbone.')}
    new={k:v for k,v in state.items() if k.startswith('backbone.')}
    assert old and old.keys()==new.keys() and all(torch.equal(old[k],new[k]) for k in old), 'Different encoder weights'
    mod=load_module(a.source/'model.py')
    info=meta['model_info'];kw=mod.MODEL_KWARGS
    assert json.dumps(info['backbone_config'], sort_keys=True)==json.dumps(kw['config'], sort_keys=True) and info['dino_pooling']==kw['pooling'] and info['contiguous_pooling']==kw['contiguous_pooling']
    bank=np.load(a.bank,allow_pickle=False)
    state['_mini_features']=torch.from_numpy(bank['features'].copy())
    state['_mini_gps']=torch.from_numpy(bank['gps'].copy())
    template=Path(__file__).with_name('submission_wrapper.txt').read_text()
    a.output.mkdir()
    (a.output/'model.py').write_text((a.source/'model.py').read_text()+'\n'+template,encoding='utf-8')
    shutil.copy2(a.source/'preprocess.py',a.output/'preprocess.py')
    torch.save(state,a.output/'model.pt')
    mod=load_module(a.output/'model.py');m=mod.Model();m.load_state_dict(state,strict=True);m.eval()
    # Reproduce actual validation predictions from verified cached features.
    features=np.load(a.cache/'validation_features.npy',allow_pickle=False)
    expected=bank['expected_validation']
    assert sha(a.cache/'validation_features.npy')==manifest['validation_features_sha256']
    with torch.inference_mode():
        pred=np.concatenate([np.asarray(m._predict_from_embeddings(torch.from_numpy(features[i:i+32]))) for i in range(0,len(features),32)])
    diff=np.linalg.norm((pred-expected)*np.array([111195.,85200.]),axis=1)
    print('Max validation prediction discrepancy:',diff.max(),'meters')
    assert diff.max()<0.05,'Candidate does not reproduce offline validation'
    print('PASS: strict load, encoder identity, cached validation prediction equivalence.')
    print('Created',a.output)
if __name__=='__main__':main()
