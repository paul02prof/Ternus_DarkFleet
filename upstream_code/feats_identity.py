"""Features identity_swap (par navire, invariantes entre mers) : discontinuites de position par rapport a l'estime,
changements en cours de trace des champs statiques AIS (dimensions, tirant d'eau), ecart pings/registre."""
import numpy as np, pandas as pd, sys
from pathlib import Path
R="/workspace/hack4hack-darkfleet/"
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); x=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2; return 2*6371.*np.arcsin(np.sqrt(x))
def build(f):
    out=Path(R+f"specialist/cache_identity_{f}.parquet")
    if out.exists(): return pd.read_parquet(out)
    v=pd.read_csv(R+"data_raw/vessels.csv").set_index("ship_id")
    p=pd.read_parquet(R+f"data_raw/{f}_pings.parquet",columns=["ship_id","ts","lat","lon","sog","dim_bow","dim_stern","draught"]).sort_values(["ship_id","ts"]).reset_index(drop=True)
    s=p.ship_id.astype(str).values; same=np.r_[False,s[1:]==s[:-1]]
    d=hav(p.lat.shift().values,p.lon.shift().values,p.lat.values,p.lon.values); dt=p.ts.diff().values/3600
    expd=(np.maximum(p.sog.shift().values,p.sog.values)+1.5)*1.852*dt
    p["ex"]=np.where(same,d-expd,np.nan); p["ex_big"]=(p.ex>8).astype(float); p["ex_mid"]=(p.ex>3).astype(float)
    p["impl"]=np.where(same,d/np.maximum(dt,1/120)/1.852,np.nan)
    p["ln"]=p.dim_bow+p.dim_stern
    for c in ["ln","draught"]: p["ch_"+c]=((p[c]!=p[c].shift())&same).astype(float)
    g=p.groupby("ship_id",observed=True)
    F=pd.DataFrame({"is_ex_max":g.ex.max().clip(upper=1000),"is_n_ex3":g.ex_mid.sum(),"is_n_ex8":g.ex_big.sum(),
                    "is_impl_max":g.impl.max().clip(upper=2000),"is_len_chg":g.ch_ln.sum(),"is_draught_chg":g.ch_draught.sum(),
                    "is_ln_first":g.ln.first(),"is_ln_last":g.ln.last(),"is_dr_first":g.draught.first(),"is_dr_last":g.draught.last()})
    F["is_len_ratio"]=np.log(F.is_ln_last/F.is_ln_first).abs(); F["is_dr_diff"]=(F.is_dr_last-F.is_dr_first).abs()
    F["is_ping_vs_reg"]=np.log(g.ln.median()/v.length_m.reindex(F.index)).abs()
    F=F.drop(columns=["is_ln_first","is_ln_last","is_dr_first","is_dr_last"]).astype("float32")
    F.index=F.index.astype(str); F.to_parquet(out); return F
if __name__=="__main__":
    for f in ["train","test","unlabelled"]: print(f,build(f).shape)
