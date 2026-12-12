# Features spatiales locales (loc_*) et densite (dens_*), calculees DANS chaque mer :
# train = mer d'Arabie (25 000 navires), golfe = non etiquete + test (40 000 navires).
# Position du navire = mediane de ses lat/lon. Sortie : work/shared/searel/loc_{train,unlabelled,test}.parquet
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree
R="/workspace/hack4hack-darkfleet/"
EARTH=6371.0
KEY=["sog_med","sog_max","gap_max_over_med","big_gap_share","gap_med_s","straightness","near_shore_share","depth_mean"]
def pos(f):
    p=pd.read_parquet(R+f"data_raw/{f}_pings.parquet",columns=["ship_id","lat","lon"])
    return p.groupby("ship_id")[["lat","lon"]].median()
def build(files):
    X=pd.concat([pd.read_parquet(R+f"work/shared/features/{f}.parquet") for f in files])
    P=pd.concat([pos(f) for f in files]).reindex(X.index)
    assert P.notna().all().all()
    rad=np.radians(P[["lat","lon"]].to_numpy()); tree=BallTree(rad,metric="haversine")
    out=pd.DataFrame(index=X.index)
    d,j=tree.query(rad,k=101); j=j[:,1:]                      # 100 voisins, hors soi
    for c in KEY:
        v=X[c].to_numpy(dtype="float64"); nb=v[j]
        own=v[:,None]
        r=((nb<own).sum(1)+0.5*(nb==own).sum(1))/np.maximum((~np.isnan(nb)).sum(1),1)
        r[np.isnan(v)]=np.nan; out[f"loc_{c}"]=r
    out["loc_r100_km"]=d[:,-1]*EARTH                          # rayon du voisinage (densite locale)
    vt=X["vessel_type"].to_numpy()
    for rk in (10,50):
        cnt=np.zeros(len(X))
        for t in np.unique(vt):
            m=np.flatnonzero(vt==t); tt=BallTree(rad[m],metric="haversine")
            cnt[m]=tt.query_radius(rad[m],r=rk/EARTH,count_only=True)-1
        out[f"dens_same{rk}"]=cnt
    out["dens_ratio_10_50"]=(out.dens_same10+1)/(out.dens_same50+1)
    nd=np.full(len(X),np.nan); nt=np.full(len(X),-1.0)
    for t in np.unique(vt):
        m=np.flatnonzero(vt==t); o=np.flatnonzero(vt!=t); tt=BallTree(rad[o],metric="haversine")
        dd,jj=tt.query(rad[m],k=1); nd[m]=dd[:,0]*EARTH; nt[m]=vt[o][jj[:,0]]
    out["dens_other_km"]=nd; out["dens_other_type"]=nt
    # les comptes et distances dependent de la taille du lot (golfe 1,6x plus dense) : rang centile dans la mer
    for c in ["loc_r100_km","dens_same10","dens_same50","dens_other_km"]:
        out[c]=out[c].rank(pct=True,method="min")
    return out.astype("float32")
tr=build(["train"]); tr.to_parquet(R+"work/shared/searel/loc_train.parquet")
bay=build(["unlabelled","test"])
u=pd.read_parquet(R+"work/shared/features/unlabelled.parquet").index
bay.loc[u].to_parquet(R+"work/shared/searel/loc_unlabelled.parquet")
bay.drop(index=u).to_parquet(R+"work/shared/searel/loc_test.parquet")
print(tr.describe().T[["mean","50%"]]); print(bay.describe().T[["mean","50%"]])
