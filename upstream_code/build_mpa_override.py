"""Soumission v47 + surcharge mpa_fishing (detecteur specialise AVEC probas v47, seuil de production 0.40).
Reproductible : relance specialist.specialist("mpa_fishing") (graine 42, deterministe) puis applique la surcharge
sur la soumission v47. N'envoie rien."""
import sys, hashlib, json
R = "/workspace/hack4hack-darkfleet/"
sys.path.insert(0, R + "specialist"); sys.path.insert(0, R + "claude_review")
import numpy as np, pandas as pd
import specialist as S
fs = S.FEATS["mpa_fishing"]
rep, pred_after = S.specialist("mpa_fishing", fs["feats"], fs["rank_feats"], use_v47_probs=True, extra_fn=fs["extra_fn"],
                               params=fs["params"], out_tag="mpa_fishing_build")
thr = rep["thr_prod"]; pdet = np.load(R + "specialist/mpa_fishing_build_pdet_test.npy")
v47 = pd.read_csv(R + "submissions/v47_blend_v24_v38_v16_10827ab1.csv")
import fastcv as F
te_ids = S.load("test").index.astype(str)
assert set(te_ids) == set(v47.id.astype(str)), "ids test != v47"
c = F.CLASSES.index("mpa_fishing")
# controle : la prediction avant surcharge reconstruite depuis les probas = v47
wA = np.load(R + "claude_review/w_v47_A.npy")
pb = pd.Series(np.asarray(F.CLASSES)[np.argmax(F.blend(S.V47, F.TST) * wA, 1)], index=te_ids).reindex(v47.id.astype(str).values).values
print("accord prediction reconstruite / v47 :", float((pb == v47.label.values).mean()))
pdet_s = pd.Series(pdet, index=te_ids).reindex(v47.id.astype(str).values).values   # remise dans l ordre de v47
new = v47.label.values.copy()
m = pdet_s > thr
new[m] = "mpa_fishing"
out = v47.copy(); out["label"] = new
sub = pd.DataFrame(out)
fn = R + f"submissions/v47_mpa_override_thr{int(round(thr*1000)):03d}.csv"
h = hashlib.sha1(sub.to_csv(index=False).encode()).hexdigest()[:8]
fn = fn.replace(".csv", f"_{h}.csv")
sub.to_csv(fn, index=False, lineterminator="\n")
# validation stricte
chk = pd.read_csv(fn)
assert list(chk.columns) == list(v47.columns)
assert len(chk) == len(v47) == 15000
assert (chk.id.values == v47.id.values).all()
assert set(chk.label) <= set(F.CLASSES)
diff = chk.label.values != v47.label.values
assert (chk.label.values[diff] == "mpa_fishing").all()
info = dict(file=fn, sha1_8=h, md5=hashlib.md5(open(fn, "rb").read()).hexdigest(), thr=thr,
            n_flagged_by_detector=int(m.sum()), n_changed=int(diff.sum()),
            flagged_already_mpa=int((m & (v47.label.values == "mpa_fishing")).sum()),
            changed_from=pd.Series(v47.label.values[diff]).value_counts().to_dict(),
            mpa_share_v47=float((v47.label == "mpa_fishing").mean()), mpa_share_new=float((chk.label == "mpa_fishing").mean()),
            honest32_gain=rep["honest32_gain"], wins=rep["wins"], losses=rep["losses"])
json.dump(info, open(R + "specialist/mpa_override_build.json", "w"), indent=1)
print(json.dumps(info, indent=1))
