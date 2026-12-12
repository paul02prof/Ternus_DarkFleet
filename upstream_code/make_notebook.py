
import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Hack4Hack Dark Fleet, Round 2: team Ternus, final submission (L30)

This notebook reproduces **searel6_P3_L30_rs090_f732f02b.csv** (public score 0.4026, sha1 f732f02b84d39062c2206a6c026074f1a9b40da8), the best upload of team Ternus.

**What this notebook runs:** the final blend and the post-processing, starting from the saved out-of-fold (OOF) and test probabilities of the six models. Those probabilities come from the training code in `upstream_code/` (feature building, sea-relative ranks, adversarial pruning, local spatial ranks, LightGBM and ExtraTrees). We do not retrain the models here (a full run from raw data takes several hours on 8 cores); the saved outputs are in `saved_outputs/model_outputs.npz`.

**Method in short**
1. The train set is one sea (Arabian Sea), the unlabelled and test ships are another sea (Bay of Bengal). Many raw features (speeds, distance to shore, depth, gaps) are shifted between the two seas.
2. Models were retrained on **sea-relative features**: percentile ranks computed inside each sea (and by vessel type) replace the 26 shifted raw features, then an **adversarial pruning** drops the features that still reveal the sea.
3. Two models add **local spatial ranks** (rank among the 100 nearest neighbours of the same sea) and **density features** (same-type vessels within 10 and 50 km, distance to the nearest vessel of another type).
4. Blend: 0.7 x swapP3 (raw v22 + srP v23, v16, v38, equal weights) + 0.3 x mean(srL v23, srL v16).
5. Post-processing: per-class weights, longlining x0.870, predicted class shares matched to a reference submission with research_survey at 9.0 percent, and an mpa_fishing override from a specialist detector (threshold 0.40).
""")

md("## 0. Paths and imports\nPut this notebook in the same folder as `saved_outputs/` (the whole folder can be pushed as a GitHub repo).")
code("""
import hashlib, json, os
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(".")                                   # folder that contains saved_outputs/
NPZ = HERE / "saved_outputs" / "model_outputs.npz"
OUT = HERE / "searel6_P3_L30_rs090_f732f02b.csv"   # file written by this notebook
EXPECTED_SHA1 = "f732f02b84d39062c2206a6c026074f1a9b40da8"
assert NPZ.exists(), "saved_outputs/model_outputs.npz not found: run the notebook from the repo folder"
""")

md("## 1. Load the saved model outputs\nOOF = out-of-fold probabilities on the 25,000 labelled train ships (5 folds grouped by owner). Test = probabilities for the 15,000 test ships, in submission order.")
code("""
Z = np.load(NPZ, allow_pickle=False)
CLASSES = [str(c) for c in Z["classes"]]
K = len(CLASSES)
y, ids = Z["y"], Z["ids"]
wA, mB = Z["wA"], Z["mB"]                  # class weights (fixed array, tuned earlier) ; longlining x0.87 in mB
pm_te, pm_oof = Z["pm_te"], Z["pm_oof"]    # mpa_fishing specialist detector probabilities (test, OOF)
AW = Z["AW"]                               # adversarial weights squared (test-like weighting of train ships)
cl, cm = CLASSES.index("longlining"), CLASSES.index("mpa_fishing")
rs = CLASSES.index("research_survey")
print(len(CLASSES), "classes;", len(y), "train ships;", len(ids), "test ships")
print("mB longlining =", mB[cl])
""")

md("## 2. Metric, prediction and share-matching helpers\nCopied from `probes/common.py`, `searel/build3.py` and `searel/build6.py` (logic unchanged).")
code("""
def mf(yy, pred):                                   # macro-F1
    cmx = np.bincount(yy * K + pred, minlength=K * K).reshape(K, K).astype(float)
    tp = np.diag(cmx); fp = cmx.sum(0) - tp; fn = cmx.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)))

def mfw(yy, pp, w):                                 # weighted macro-F1 (test-like weighting)
    c = np.bincount(yy * K + pp, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(c); fp = c.sum(0) - tp; fn = c.sum(1) - tp; den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)))

def pred(P, w=wA, m=None, thr=0.4):
    # argmax of class-weighted probabilities, then the mpa_fishing override
    if m is None: m = np.ones(K)
    p = np.argmax(P * (w * m), 1); p[pm_te > thr] = cm
    return p

def shares(p): return np.bincount(p, minlength=K) / len(p)

def cv2(O, m):                                      # (macro-F1, weighted macro-F1) on OOF with the same post-processing
    p = np.argmax(O * (wA * m), 1); p[pm_oof > 0.4] = cm
    return mf(y, p), mfw(y, p, AW)

def avg(parts):                                     # parts: [(oof, test, weight)]
    w = sum(p[2] for p in parts)
    return sum(p[0] * p[2] for p in parts) / w, sum(p[1] * p[2] for p in parts) / w
""")

md("""
## 3. Reference class shares (submission B)
B = the average of the four original models (raw v22, v23, v38, v16) with class weights and longlining x0.87. Its predicted class shares on the test set are the target that the final files are matched to.
""")
code("""
t_raw = np.mean([Z["raw_v22_test"], Z["raw_v23_test"], Z["raw_v38_test"], Z["raw_v16_test"]], 0)
pB = pred(t_raw, wA, mB)
assert (np.asarray(CLASSES)[pB] == Z["labB"]).all(), "B reference not reproduced"
sB = shares(pB)
print("B reproduced exactly. research_survey share in B:", round(sB[rs] * 100, 2), "%")
""")

md("""
## 4. Share matching (class multipliers)
`match` adjusts one multiplier per class so that predicted test shares equal the target shares (mpa_fishing is left alone). `tight` does the same with research_survey forced to 9.0 percent, which is the `rs090` of the file name.
""")
code("""
def match(T, target=sB, it=1500):
    m = mB.copy(); best = (9, m.copy())
    for _ in range(it):
        s = shares(pred(T, wA, m)); g = float(np.abs(s - target).max())
        if g < best[0]: best = (g, m.copy())
        if g < 0.0005: break
        r = np.where(s > 0, target / np.maximum(s, 1e-9), 2.0); r[cm] = 1.0
        m = m * np.clip(r, 0.9, 1.1) ** 0.15
    return best[1]

o_idx = [i for i in range(K) if i not in (rs, cm)]
def tight(T, trs=0.09, it=4000):
    tg = sB.copy(); tg[rs] = trs; tg[o_idx] *= (1 - tg[rs] - tg[cm]) / tg[o_idx].sum(); m = match(T, tg)
    for _ in range(it):
        s = shares(pred(T, wA, m))
        if abs(s[rs] - trs) < 0.0004: break
        m[rs] *= np.clip(trs / max(s[rs], 1e-9), 0.95, 1.05) ** 0.3
        m[o_idx] *= np.clip(np.where(s[o_idx] > 0, tg[o_idx] / np.maximum(s[o_idx], 1e-9), 2.0), 0.9, 1.1) ** 0.15
    return m
""")

md("""
## 5. Base blend swapP3 and the previous best (rs090x)
swapP3 = raw v22 (LightGBM, old features) + srP_v23, srP_v16, srP_v38 (ExtraTrees retrained on sea-relative ranks with adversarial pruning), equal weights. Post-processed with `tight`, it is the previous final (public 0.4021), which we check against the saved labels.
""")
code("""
parts = {"v22": (Z["raw_v22_oof"], Z["raw_v22_test"]),
         "v23": (Z["srP_v23_oof"], Z["srP_v23_test"]),
         "v38": (Z["srP_v38_oof"], Z["srP_v38_test"]),
         "v16": (Z["srP_v16_oof"], Z["srP_v16_test"])}
O, T = avg([(a, b, 1) for a, b in parts.values()])
m0 = tight(T); ref = pred(T, wA, m0); labref = np.asarray(CLASSES)[ref]
assert (labref == Z["lab_rs090x"]).all(), "rs090x not reproduced"
c0, w0 = cv2(O, m0)
print("rs090x reproduced exactly. CV %.4f, weighted CV %.4f" % (c0, w0))
""")

md("""
## 6. Local-feature models and the L30 blend
srL_v23 and srL_v16 are the srP models plus local spatial ranks (among the 100 nearest neighbours in the same sea) and density features. The final blend is 0.7 x swapP3 + 0.3 x mean(srL_v23, srL_v16), on probabilities.
""")
code("""
LO = np.mean([Z["srL_v23_oof"], Z["srL_v16_oof"]], 0)
LT = np.mean([Z["srL_v23_test"], Z["srL_v16_test"]], 0)
a = 0.3
Oc, Tc = (1 - a) * O + a * LO, (1 - a) * T + a * LT
""")

md("## 7. Post-processing (identical to rs090x) and validation scores")
code("""
m = tight(Tc)
c, w = cv2(Oc, m)
p = pred(Tc, wA, m)
lab = np.asarray(CLASSES)[p]
print("L30: CV %.4f, weighted CV %.4f   (rs090x: %.4f / %.4f)" % (c, w, c0, w0))
print("rows changed vs rs090x:", int((lab != labref).sum()), "of", len(lab))
s = shares(p)
print(pd.DataFrame({"B": sB, "rs090x": shares(ref), "L30": s}, index=CLASSES).mul(100).round(2).to_string())
""")

md("## 8. Write the submission file and check its sha1")
code("""
csv = pd.DataFrame({"id": ids, "label": lab}).to_csv(index=False, lineterminator="\\n")
OUT.write_text(csv)
h = hashlib.sha1(OUT.read_bytes()).hexdigest()
ck = pd.read_csv(OUT)
assert list(ck.columns) == ["id", "label"] and len(ck) == 15000 and ck.label.notna().all() and set(ck.label) <= set(CLASSES)
print("written:", OUT, "| sha1:", h)
print("expected:", EXPECTED_SHA1)
print("MATCH" if h == EXPECTED_SHA1 else "MISMATCH")
assert h == EXPECTED_SHA1
""")

md("""
## 9. How the saved model outputs were produced (not re-run here)
Training code is in `upstream_code/` (paths inside those scripts point to our original workspace, they are kept as used):

| Step | File |
|---|---|
| Base pipeline: cleaning, per-ship AIS features, tables (zones, licences, registry, port calls), encounters, augmentation, adversarial weights, CV, label-noise removal, stacking, pseudo-labels | `pipeline.py`, `pipeline_searel.py` (generated from it by `make_pipeline.py`) |
| Sea-relative percentile ranks, adversarial pruning (`sea_rank: 3`), models srP_v23 / srP_v16 / srP_v38 | `pipeline_searel.py` (variants `srP_*`) |
| Local spatial ranks (100 nearest neighbours, haversine BallTree) and density features | `loc_feats.py`, variants `srL_*` in `pipeline_searel.py` |
| mpa_fishing specialist detector (zone features, one-vs-rest LightGBM) | `specialist.py`, `feats_mpa.py` |
| Final blend and post-processing | `build3.py`, `build6.py` (this notebook is the standalone version) |
| Export of the arrays used in this notebook | `export_saved_outputs.py` |

**Validation.** 5-fold StratifiedGroupKFold grouped by owner (test owners are almost all absent from train). We also report a weighted CV where train ships are weighted by an adversarial model (train sea vs test sea) so that ships that look like the test sea count more. Both are in section 7.

**Rules respected.** Only the provided data, no external data, no manual labelling.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.validate(nb)
nbf.write(nb, "/workspace/hack4hack-darkfleet/livraison_L30/Ternus_DarkFleet_L30.ipynb")
print("ok", len(C))
