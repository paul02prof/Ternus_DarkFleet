import numpy as np, pandas as pd, itertools, importlib.util
spec=importlib.util.spec_from_file_location("pl","/workspace/hack4hack-darkfleet/pipeline.py"); pl=importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)
CLASSES=pl.CLASSES; K=len(CLASSES)
lab=pd.read_csv("/workspace/hack4hack-darkfleet/data_raw/train_labels.csv").set_index("ship_id").label
fids=pd.read_parquet("/workspace/hack4hack-darkfleet/work/shared/features/train.parquet"); ids=pd.Index(fids.index if fids.index.name=="ship_id" else fids.ship_id)
y=pd.Categorical(lab.reindex(ids),categories=CLASSES).codes.astype(np.int64)
folds=np.load("/workspace/hack4hack-darkfleet/work/shared/folds/folds_v2_k5.npy")
comp={"v22":"pseudo_3f5ec7c7","v23":"pseudo_0f07fe56","v38":"pseudo_75861f12","v16":"pseudo_019bf59b"}
W="/workspace/hack4hack-darkfleet/work/cv/"
OOF={k:np.load(f"{W}{d}/oof.npy") for k,d in comp.items()}; TST={k:np.load(f"{W}{d}/test.npy") for k,d in comp.items()}
GRID=np.exp(np.linspace(-2,2,25))

def mf(yy,pred,w=None):
    cm=np.bincount(yy*K+pred,minlength=K*K).reshape(K,K).astype(float)
    tp=np.diag(cm); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp
    den=2*tp+fp+fn
    return float(np.mean(np.where(den>0,2*tp/np.maximum(den,1e-12),0.0)))

def tune(o,yy,n_pass=3):
    wc=np.ones(K); best=mf(yy,(o*wc).argmax(1))
    for _ in range(n_pass):
        for c in range(K):
            cur=wc[c]
            for gv in GRID:
                wc[c]=gv; s=mf(yy,(o*wc).argmax(1))
                if s>best+1e-6: best,cur=s,gv
            wc[c]=cur
    return wc

_cache={}
def tune_c(key,o,yy,mask,tag):
    k=(key,tag)
    if k not in _cache: _cache[k]=tune(o[mask],yy[mask])
    return _cache[k]

def blend(cs,src=OOF): return np.mean([src[c] for c in cs],0)
