"""Features mpa_fishing : temps passe dans les polygones, entrees, vitesse de peche dedans/dehors, profondeur dans la zone.
Tout est relatif a la zone (heures, parts, rapports), jamais de coordonnees absolues."""
import numpy as np, pandas as pd, sys
from pathlib import Path
R="/workspace/hack4hack-darkfleet/"
sys.path.insert(0,R)
import importlib.util
spec=importlib.util.spec_from_file_location("pl",R+"pipeline.py"); pl=importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)
def build(f):
    out=Path(R+f"specialist/cache_mpa_{f}.parquet")
    if out.exists(): return pd.read_parquet(out)
    z=pd.read_csv(R+"data_raw/protected_zones.csv").sort_values(["zone_id","vertex"])
    zones=[(k,g.lat.to_numpy(float),g.lon.to_numpy(float)) for k,g in z.groupby("zone_id")]
    p=pd.read_parquet(R+f"data_raw/{f}_pings.parquet",columns=["ship_id","ts","lat","lon","sog"]).sort_values(["ship_id","ts"]).reset_index(drop=True)
    lat=p.lat.to_numpy(float); lon=p.lon.to_numpy(float)
    inside=np.zeros(len(p),bool); depth=np.full(len(p),np.nan); zid=np.full(len(p),-1)
    for k,(name,plat,plon) in enumerate(zones):
        bb=(lat>plat.min()-.5)&(lat<plat.max()+.5)&(lon>plon.min()-.5)&(lon<plon.max()+.5); idx=np.flatnonzero(bb)
        if len(idx)==0: continue
        ins=pl.points_in_polygon(lat[idx],lon[idx],plat,plon); ii=idx[ins]
        if len(ii)==0: continue
        clat,clon=plat.mean(),plon.mean(); rad=pl.haversine_km(plat,plon,clat,clon).mean()
        d=pl.haversine_km(lat[ii],lon[ii],clat,clon)/rad      # 0 centre, ~1 bord
        inside[ii]=True; depth[ii]=d; zid[ii]=k
    s=p.ship_id.astype(str).values; same=np.r_[False,s[1:]==s[:-1]]
    dt=np.where(same,p.ts.diff().values/3600,0.0); dt=np.clip(dt,0,1.0)
    sog=p.sog.to_numpy(float); slow=(sog>=1.5)&(sog<=6.5)
    ent=same&inside&~np.r_[False,inside[:-1]]
    d=pd.DataFrame({"s":s,"in":inside.astype(float),"inh":inside*dt,"slowh":slow*dt,"slowin":(inside&slow)*dt,"ent":ent.astype(float),"depth":depth,
                    "sog_in":np.where(inside,sog,np.nan),"sog_out":np.where(~inside,sog,np.nan),"slowinp":(inside&slow).astype(float),"slowp":slow.astype(float),"z":zid,"dt":dt})
    g=d.groupby("s")
    F=pd.DataFrame({"mz_in_h":g.inh.sum(),"mz_slowin_h":g.slowin.sum(),"mz_entries":g.ent.sum(),"mz_in_share":g["in"].mean(),
                    "mz_depth_mean":g.depth.mean(),"mz_depth_min":g.depth.min(),"mz_sog_in":g.sog_in.median(),"mz_sog_out":g.sog_out.median(),
                    "mz_n_zones":d[d["in"]>0].groupby("s").z.nunique()})
    F["mz_slow_in_of_slow"]=F.mz_slowin_h/ g.slowh.sum().clip(lower=1e-3)
    F["mz_sog_ratio"]=F.mz_sog_in/F.mz_sog_out.clip(lower=0.1)
    F["mz_in_h"]=F.mz_in_h.fillna(0); F=F.astype("float32"); F.index=F.index.astype(str); F.to_parquet(out); return F
if __name__=="__main__":
    for f in ["train","test","unlabelled"]: print(f,build(f).shape)
