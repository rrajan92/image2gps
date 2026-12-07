"""Extract soft-zone class confidence and evaluate guarded polygon projection.

Run from image2gps repo root. Uses saved features when proven compatible,
otherwise encodes only validation images. No training or repo edits.
"""
from pathlib import Path
import argparse,csv,hashlib,importlib.util,json,sys
import numpy as np

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--output",type=Path,required=True)
ap.add_argument("--split",choices=("validation","test"),default="validation")
ap.add_argument("--selection",type=Path)
ap.add_argument("--bundle",type=Path,default=Path("runs/submission-soft-40m-raw"))
ap.add_argument("--experiment",type=Path,default=Path("runs/polygon-experiment"))
ap.add_argument("--data-dir",type=Path,default=Path("data/processed-repaired"))
ap.add_argument("--cache",type=Path,default=Path("runs/knn-ablation-v1"))
ap.add_argument("--original-checkpoint",type=Path,default=Path("runs/rahul_baseline/checkpoint.pt"))
ap.add_argument("--device",choices=("cuda","cpu"),default="cuda")
args=ap.parse_args()
if (args.split=="test")!=bool(args.selection):
    ap.error("Test requires a frozen --selection; validation does not.")
if args.output.exists(): raise FileExistsError("Use a new output directory")
sys.path.insert(0,str(args.experiment.resolve()))
from polygon_ablation import PolygonProjection,DEFAULT_BOUNDS,read_predictions,distance_m
import torch
from PIL import Image,ImageOps

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

root=args.experiment
geometry=root/"walkable.geojson"
map_path=root/"inputs/campus.geojson"
p=PolygonProjection(map_path,DEFAULT_BOUNDS,geometry)
n=584 if args.split=="validation" else 10
ref_dir=root/"inputs/soft-zone-40m"
names,truth,raw=read_predictions(ref_dir/f"{args.split}_predictions.csv",n)
fingerprint={str(x.name):sha(x) for x in [geometry,map_path,args.bundle/"model.py",args.bundle/"model.pt",args.bundle/"preprocess.py"]}
fingerprint["validation_predictions"]=sha(ref_dir/"validation_predictions.csv")
fingerprint["script"]=sha(Path(__file__))
if args.selection:
    frozen=json.loads(args.selection.read_text())
    if frozen["fingerprint"]!=fingerprint:raise ValueError("Selection inputs changed.")
device=torch.device(args.device)
if device.type=="cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable; rerun with --device cpu.")
modelmod=import_file("_gate_model",args.bundle/"model.py")
prep=import_file("_gate_prep",args.bundle/"preprocess.py")
weights=torch.load(args.bundle/"model.pt",map_location="cpu",weights_only=True)
model=modelmod.get_model()
model.load_state_dict(weights,strict=True)
if model.zone_mode!="soft": raise ValueError("Expected soft-zone model.")
model.eval()
model.to(device)

@torch.inference_mode()
def consume(embeddings):
    logits=[];gps=[]
    for e in embeddings.split(32):
        result=model.predict_embeddings(e.to(device),include_heading=False)
        logits.append(result["zone_logits"].cpu())
        gps.extend(model.gps_frame.decode(x) for x in result["position"].cpu().tolist())
    return torch.cat(logits),np.asarray(gps)

def try_cache():
    if args.split!="validation":return None
    try:
        meta=json.loads((args.cache/"metadata.json").read_text())["specification"]
        assert sha(args.original_checkpoint)==meta["checkpoint_sha256"]
        old=torch.load(args.original_checkpoint,map_location="cpu",weights_only=True)
        ow={k:v for k,v in old["model"].items() if k.startswith("backbone.")}
        nw={k:v for k,v in weights.items() if k.startswith("backbone.")}
        assert ow and ow.keys()==nw.keys() and all(torch.equal(ow[k],nw[k]) for k in ow)
        info=old["model_info"]
        kwargs=modelmod.MODEL_KWARGS
        assert info["backbone_config"]==kwargs["config"]
        assert info.get("dino_pooling","quadrants")==kwargs["pooling"]
        assert info.get("contiguous_pooling",False)==kwargs["contiguous_pooling"]
        with (args.cache/"validation_index.csv").open(newline="") as f: index=list(csv.DictReader(f))
        idx={r["image"].replace("\\","/"):i for i,r in enumerate(index)}
        assert len(idx)==len(names) and set(idx)==set(names)
        hashes={r["image"].replace("\\","/"):r["sha256"] for r in meta["image_inventory"] if r["split"]=="validation"}
        assert all(sha(args.data_dir/x)==hashes[x] for x in names)
        features=np.load(args.cache/"validation_features.npy",allow_pickle=False)
        assert len(features)==len(names) and np.isfinite(features).all()
        log,gps=consume(torch.from_numpy(features[[idx[x] for x in names]]))
        # End-to-end saved prediction comparison also checks feature layout.
        assert distance_m(gps,raw).max()<0.25
        print("Reused verified cached embeddings; max raw GPS discrepancy",distance_m(gps,raw).max(),flush=True)
        return log,gps
    except (OSError,KeyError,AssertionError,ValueError,RuntimeError) as exc:
        print("Cache not proven compatible; encoding this split only.",type(exc).__name__,flush=True)
        return None

result=try_cache()
if result is None:
    transform=prep.ImageTransform(augment=False)
    logits=[];gps=[]
    with torch.inference_mode():
        for i in range(0,n,16):
            images=[]
            for name in names[i:i+16]:
                with Image.open(args.data_dir/name) as photo:
                    images.append(transform(ImageOps.exif_transpose(photo).convert("RGB")))
            outputs=model(torch.stack(images).to(device),include_heading=False)
            logits.append(outputs["zone_logits"].cpu())
            gps.extend(model.gps_frame.decode(x) for x in outputs["position"].cpu().tolist())
            print(f"Encoded {min(i+16,n)}/{n}",flush=True)
    result=(torch.cat(logits),np.asarray(gps))
logits,gps=result
discrepancy=float(distance_m(gps,raw).max())
if discrepancy>=0.25:
    raise ValueError(f"Raw predictions differ from the saved run by {discrepancy:.3f} m. Check bundle and images.")
prob=logits.double().softmax(dim=1).numpy()
if not np.isfinite(prob).all() or prob.shape[1]<2:raise ValueError("Invalid zone probabilities.")
top=np.sort(prob,axis=1)[:,-2:]
confidence={"top1":top[:,1],"margin":top[:,1]-top[:,0],
            "entropy_confidence":1+(prob*np.log(np.maximum(prob,1e-300))).sum(axis=1)/np.log(prob.shape[1])}
# Keep the exact previous ablation coordinate inputs to isolate gating effects.
projected=p.apply(raw,"polygon",1.)
d=distance_m(raw,projected);b=distance_m(raw,truth);a=distance_m(projected,truth)
outside=d>1e-6
session=np.array([name.split("/")[1] if args.split=="validation" else "test" for name in names])
args.output.mkdir(parents=True)
write_csv(args.output/"confidence.csv",[dict(image=name,session=session[i],
    distance_to_polygon_m=d[i],raw_error_m=b[i],projected_error_m=a[i],
    **{k:v[i] for k,v in confidence.items()}) for i,name in enumerate(names)])

# Fixed, coarse quantile intervals, determined without using error labels.
# Evaluate relative confidence among points actually eligible for correction.
bands=[(0,1),(0,.33),(.33,.67),(.67,1),(.2,.8),(0,.8),(.2,1)]
def configs(fit_mask):
    yield dict(metric="none",lower=None,upper=None,min_m=0,max_m=None)
    yield dict(metric="off",lower=None,upper=None,min_m=0,max_m=None)
    eligible=fit_mask&outside
    for metric,values in confidence.items():
        for low,high in bands[1:]:
            lower=None if low==0 else float(np.quantile(values[eligible],low))
            upper=None if high==1 else float(np.quantile(values[eligible],high))
            for minimum in (0,2,5):
                for maximum in (None,15,30):
                    yield dict(metric=metric,lower=lower,upper=upper,min_m=minimum,max_m=maximum,
                               quantile_band=f"{low:g}-{high:g}")
def gate(c):
    if c["metric"]=="off":return np.zeros(n,dtype=bool)
    mask=outside&(d>=c["min_m"])
    if c["max_m"] is not None:mask&=d<=c["max_m"]
    if c["metric"]!="none":
        v=confidence[c["metric"]]
        if c["lower"] is not None:mask&=v>=c["lower"]
        if c["upper"] is not None:mask&=v<=c["upper"]
    return mask
def evaluate(c,subset):
    m=gate(c)&subset
    e=np.where(m,a,b)[subset]
    return dict(metric=c["metric"],lower=c["lower"],upper=c["upper"],min_m=c["min_m"],
                max_m=c["max_m"],quantile_band=c.get("quantile_band",""),
                mean_m=float(e.mean()),median_m=float(np.median(e)),p90_m=float(np.percentile(e,90)),
                moved=int(m.sum()),improved=int((m&(a<b-1e-6)).sum()),
                worsened=int((m&(a>b+1e-6)).sum()),n=int(subset.sum()))
all_mask=np.ones(n,dtype=bool)
full=dict(metric="none",lower=None,upper=None,min_m=0,max_m=None)
off=dict(full,metric="off")
if args.split=="validation":
    candidates=list(configs(all_mask))
    rows=[evaluate(c,all_mask) for c in candidates]
    write_csv(args.output/"results.csv",rows)
    # Report both the hypothesis-specific mid-confidence winner and the overall winner.
    mid=[c for c in candidates if c.get("quantile_band") in ("0.33-0.67","0.2-0.8")]
    winner=min(candidates,key=lambda c:evaluate(c,all_mask)["mean_m"])
    midwinner=min(mid,key=lambda c:evaluate(c,all_mask)["mean_m"])
    # Fit threshold choice on one entire session, then assess on the other.
    checks=[]
    for s in sorted(set(session)):
        fit=session==s
        chosen=min(configs(fit),key=lambda c:evaluate(c,fit)["mean_m"])
        for label,c in [("full",full),("selected_on_other_session",chosen)]:
            checks.append(dict(fit_session=s,held_out_session=str(session[~fit][0]),method=label,**evaluate(c,~fit)))
    write_csv(args.output/"session_holdout.csv",checks)
    (args.output/"selection.json").write_text(json.dumps(dict(fingerprint=fingerprint,winner=winner,midwinner=midwinner),indent=2))
    selected=[("raw",off),("full",full),("best_mid_confidence",midwinner),("best_validation",winner)]
else:
    selected=[("raw",off),("full",full),("best_mid_confidence",frozen["midwinner"]),("best_validation",frozen["winner"])]
summary=[dict(name=label,**evaluate(c,all_mask)) for label,c in selected]
write_csv(args.output/"summary.csv",summary)
for row in summary:print(row)
print("Saved",args.output)
