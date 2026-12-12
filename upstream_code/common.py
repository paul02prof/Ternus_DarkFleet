import sys, hashlib
R="/workspace/hack4hack-darkfleet/"
sys.path.insert(0,R+"claude_review"); sys.path.insert(0,R+"specialist")
import numpy as np, pandas as pd
import fastcv as F
from fastcv import CLASSES,y,folds,mf
v47=pd.read_csv(R+"submissions/v47_blend_v24_v38_v16_10827ab1.csv")
Bf=pd.read_csv(R+"submissions/v47_mpa_llw_B_106_ec34bea4.csv")
te_ids=pd.read_parquet(R+"work/shared/features/test.parquet").index.astype(str)
order=pd.Index(te_ids).get_indexer(v47.id.astype(str).values); assert (order>=0).all()
TSTo={k:v[order] for k,v in F.TST.items()}
t=np.mean([TSTo[k] for k in ["v22","v23","v38","v16"]],0)
wA=np.load(R+"claude_review/w_v47_A.npy")
cl=CLASSES.index("longlining"); cm=CLASSES.index("mpa_fishing")
pm_te=np.load(R+"specialist/mpa_fishing_pdet_test.npy")[order]
def pred(P,w=wA,m=None,thr=0.4):
    if m is None: m=np.ones(18)
    p=np.argmax(P*(w*m),1); p[pm_te>thr]=cm; return p
mB=np.ones(18); mB[cl]=0.87
def shares(p): return np.bincount(p,minlength=18)/len(p)
labB=Bf.label.values
