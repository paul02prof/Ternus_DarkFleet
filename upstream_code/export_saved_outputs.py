# Exporte les sorties de modeles sauvegardees (entrees du blend final) dans un seul npz, pour le notebook.
import sys; sys.argv=["x"]
src=open("/workspace/hack4hack-darkfleet/searel/build3.py").read(); src=src[:src.index("# reference : swapP3_sm")]; exec(src)
import numpy as np, pandas as pd
L={c:stage("srL_"+c) for c in ["v23","v16"]}
assert all(L.values())
d={}
d["classes"]=np.array(CLASSES); d["y"]=y; d["ids"]=np.array(v47.id.astype(str).tolist(),dtype="U")
d["wA"]=wA; d["mB"]=mB; d["pm_te"]=pm_te; d["pm_oof"]=pm_oof; d["AW"]=AW
d["labB"]=np.array(list(labB),dtype="U")
d["lab_rs090x"]=np.array(list(pd.read_csv(R+"submissions/searel4_swapP3_rs090x_3d6c27b1.csv").label.values),dtype="U")
d["raw_v22_oof"],d["raw_v22_test"]=old["v22"]
for c in ["v23","v38","v16"]: d[f"raw_{c}_test"]=old[c][1]
for c in ["v23","v38","v16"]: d[f"srP_{c}_oof"],d[f"srP_{c}_test"]=P1[c][0],P1[c][1]
for c in ["v23","v16"]: d[f"srL_{c}_oof"],d[f"srL_{c}_test"]=L[c]
np.savez_compressed("/workspace/hack4hack-darkfleet/livraison_L30/saved_outputs/model_outputs.npz",**d)
print({k:(v.shape,v.dtype) for k,v in d.items()})
