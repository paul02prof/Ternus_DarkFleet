"""Features generiques par navire pour les classes faibles (calculees sur les pings bruts, par fichier) :
- trous de signal : nombre/heures de trous > 1 h, > 3 h, > 6 h, plus long trou, deplacement pendant le plus long trou
  rapporte a la vitesse habituelle (un navire qui coupe l'AIS continue de bouger), distance a la cote au debut du trou ;
- usurpation GPS : positions aberrantes (point a plus de X km de la mediane glissante de ses voisins), allers-retours,
  vitesse implicite / vitesse declaree."""
import numpy as np, pandas as pd
from pathlib import Path
R="/workspace/hack4hack-darkfleet/"
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); x=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2; return 2*6371.*np.arcsin(np.sqrt(x))
def build(f):
    out=Path(R+f"specialist/cache_gen_{f}.parquet")
    if out.exists(): return pd.read_parquet(out)
    p=pd.read_parquet(R+f"data_raw/{f}_pings.parquet",columns=["ship_id","ts","lat","lon","sog","dist_shore_km","nav_status"]).sort_values(["ship_id","ts"]).reset_index(drop=True)
    s=p.ship_id.astype(str).values; same=np.r_[False,s[1:]==s[:-1]]
    dt=np.where(same,p.ts.diff().values/3600,np.nan)
    d=np.where(same,hav(p.lat.shift().values,p.lon.shift().values,p.lat.values,p.lon.values),np.nan)
    sog=p.sog.to_numpy(float)
    medsog=pd.Series(sog).groupby(s).transform("median").to_numpy()
    gap1=dt>1; gap3=dt>3; gap6=dt>6
    gap_move=np.where(gap1, d/np.maximum(dt*np.maximum(medsog,0.5)*1.852,1e-3), np.nan)   # 1 = a bouge comme d'habitude
    shore_prev=p.dist_shore_km.shift().values
    # positions aberrantes : ecart a la mediane des 2 voisins de chaque cote
    lat=p.lat.to_numpy(float); lon=p.lon.to_numpy(float)
    g=pd.DataFrame({"s":s,"lat":lat,"lon":lon})
    mlat=g.groupby("s").lat.transform(lambda x:x.rolling(5,center=True,min_periods=3).median()).to_numpy()
    mlon=g.groupby("s").lon.transform(lambda x:x.rolling(5,center=True,min_periods=3).median()).to_numpy()
    off=hav(lat,lon,mlat,mlon)
    impl=np.where(same&(dt>0),d/np.maximum(dt,1/120)/1.852,np.nan)
    W=pd.DataFrame({"s":s,"g1":gap1*1.,"g3":gap3*1.,"g6":gap6*1.,"g1h":np.where(gap1,dt,0),"dt":dt,"gm":gap_move,
                    "gshore":np.where(gap1,shore_prev,np.nan),"off":off,"off10":(off>10)*1.,"off50":(off>50)*1.,
                    "ratio":np.where(sog>1,impl/np.maximum(sog,1),np.nan)})
    G=W.groupby("s")
    F=pd.DataFrame({"g_n1":G.g1.sum(),"g_n3":G.g3.sum(),"g_n6":G.g6.sum(),"g_h1":G.g1h.sum(),"g_max_h":G.dt.max(),
                    "g_move_med":G.gm.median(),"g_move_max":G.gm.max(),"g_shore_med":G.gshore.median(),
                    "sp_off_max":G.off.max().clip(upper=3000),"sp_n_off10":G.off10.sum(),"sp_n_off50":G.off50.sum(),
                    "sp_ratio_p95":G.ratio.quantile(.95).clip(upper=100),"sp_ratio_med":G.ratio.median().clip(upper=100)})
    dur=G.dt.sum().clip(lower=1)
    F["g_h1_share"]=F.g_h1/dur
    F=F.astype("float32"); F.index=F.index.astype(str); F.to_parquet(out); return F
if __name__=="__main__":
    for f in ["train","test","unlabelled"]: print(f,build(f).shape)
