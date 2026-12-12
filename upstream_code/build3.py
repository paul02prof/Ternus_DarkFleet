# Lot 3 : srP_v22, graines supplementaires, poids grossiers choisis sur la CV ponderee adv^2.
# Tous les fichiers sont recales sur les parts de B (sauf la variante rs 8.5 %), override mpa garde.
import sys, json, hashlib, importlib.util, os, itertools
sys.path.insert(0, "/workspace/hack4hack-darkfleet/probes")
from common import *
spec = importlib.util.spec_from_file_location("ps", R + "searel/pipeline_searel.py"); ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
def stage(v):
    n, k = ps.stage_chain(ps.load_config(v))[-1]; d = R + f"work/cv/{n}_{k}/"
    return (np.load(d + "oof.npy"), np.load(d + "test.npy")[order]) if os.path.exists(d + "oof.npy") else None
pm_oof = np.load(R + "specialist/mpa_fishing_pdet_oof.npy")
AW = np.load(str(ps.adv_dir(R + "work", ps.load_config("v22_densite")) / "weights_train.npy")) ** 2
def mfw(yy, pp, w):
    K = 18; c = np.bincount(yy * K + pp, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(c); fp = c.sum(0) - tp; fn = c.sum(1) - tp; den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)))
def cv2(O, m):
    p = np.argmax(O * (wA * m), 1); p[pm_oof > 0.4] = cm; return mf(y, p), mfw(y, p, AW)
sB = shares(pred(t, wA, mB))
def match(T, target=sB, it=1500):
    m = mB.copy(); best = (9, m.copy())
    for _ in range(it):
        s = shares(pred(T, wA, m)); g = float(np.abs(s - target).max())
        if g < best[0]: best = (g, m.copy())
        if g < 0.0005: break
        r = np.where(s > 0, target / np.maximum(s, 1e-9), 2.0); r[cm] = 1.0
        m = m * np.clip(r, 0.9, 1.1) ** 0.15
    return best[1]
def slot(c, seeds=True):   # moyenne des graines srP_ disponibles
    vs = [f"srP_{c}"] + ([f"srP_{c}_s7", f"srP_{c}_s2026"] if seeds and c in ("v23", "v16") else [])
    st = [stage(v) for v in vs if v in ps.VARIANTS]; st = [x for x in st if x]
    return np.mean([x[0] for x in st], 0), np.mean([x[1] for x in st], 0), len(st)
old = {c: (F.OOF[c], TSTo[c]) for c in ["v22", "v23", "v38", "v16"]}
P1 = {c: slot(c, False) for c in ["v23", "v16", "v38"]}
PS = {c: slot(c, True) for c in ["v23", "v16", "v38"]}
p22 = stage("srP_v22")
info = {"n_seeds": {c: PS[c][2] for c in PS}, "srP_v22_done": p22 is not None}
def avg(parts):   # parts : [(oof, test, poids)]
    w = sum(p[2] for p in parts)
    return sum(p[0] * p[2] for p in parts) / w, sum(p[1] * p[2] for p in parts) / w
ref = pd.read_csv(R + "submissions/searel_swapP3_sm_f29e96d2.csv").label.values
res = {}; cands = {}
def add(name, O, T, target=sB, write=True):
    m = match(T, target); c, cw = cv2(O, m); res[name] = (round(c, 4), round(cw, 4))
    if write: cands[name] = pred(T, wA, m)
    return cw
# reference : swapP3_sm (reproduit)
add("swapP3_sm", *avg([(*old["v22"], 1), (*P1["v23"][:2], 1), (*P1["v38"][:2], 1), (*P1["v16"][:2], 1)]), write=False)
if PS["v23"][2] > 1 or PS["v16"][2] > 1:
    add("swapP3seeds_sm", *avg([(*old["v22"], 1), (*PS["v23"][:2], 1), (*PS["v38"][:2], 1), (*PS["v16"][:2], 1)]))
if p22:
    add("swapP4_sm", *avg([(*p22, 1), (*PS["v23"][:2], 1), (*PS["v38"][:2], 1), (*PS["v16"][:2], 1)]))
# hybride : tous les srP_ (v22 srP si fini, graines) + ancre v22 brut a la fraction f
srp_slots = [PS[c][:2] for c in ["v23", "v38", "v16"]] + ([p22] if p22 else [])
O_srp = np.mean([x[0] for x in srp_slots], 0); T_srp = np.mean([x[1] for x in srp_slots], 0)
if p22:
    for f in (0.15, 0.25, 0.35):
        add(f"hybrid4_raw22-{int(f*100)}_sm", (1 - f) * O_srp + f * old["v22"][0], (1 - f) * T_srp + f * old["v22"][1])
# grille grossiere : v22 = ancien / srP / moitie-moitie ; poids du v22 et du v38
v22opts = {"old": old["v22"]}
if p22: v22opts["srP"] = p22; v22opts["mix"] = ((old["v22"][0] + p22[0]) / 2, (old["v22"][1] + p22[1]) / 2)
grid = []
for (k22, a22), w22, w38 in itertools.product(v22opts.items(), [0.5, 1, 2], [0.5, 1, 2]):
    O, T = avg([(*a22, w22), (*PS["v23"][:2], 1), (*PS["v38"][:2], w38), (*PS["v16"][:2], 1)])
    m = match(T, it=600); c, cw = cv2(O, m); grid.append((cw, c, k22, w22, w38))
grid.sort(reverse=True); res["grid_top5 (cw,cv,v22,w22,w38)"] = [tuple(round(x, 4) if isinstance(x, float) else x for x in g) for g in grid[:5]]
cw, c, k22, w22, w38 = grid[0]
if not (k22 == "old" and w22 == 1 and w38 == 1):
    bestOT = avg([(*v22opts[k22], w22), (*PS["v23"][:2], 1), (*PS["v38"][:2], w38), (*PS["v16"][:2], 1)])
    add(f"gridbest_{k22}_w22-{w22}_w38-{w38}_sm", *bestOT)
else:
    bestOT = avg([(*old["v22"], 1), (*PS["v23"][:2], 1), (*PS["v38"][:2], 1), (*PS["v16"][:2], 1)])
# variante 4 : parts de B mais research_survey a 8,5 %
rs = CLASSES.index("research_survey"); tg = sB.copy(); tg[rs] = 0.085
o = [i for i in range(18) if i not in (rs, cm)]; tg[o] *= (1 - tg[rs] - tg[cm]) / tg[o].sum()
add("seeds_rs085", *bestOT, target=tg)
add("swapP3_rs085", *avg([(*old["v22"], 1), (*P1["v23"][:2], 1), (*P1["v38"][:2], 1), (*P1["v16"][:2], 1)]), target=tg)
print(json.dumps({"info": info, "cv_(plain,advw2)": res}, indent=1))
out = {"info": info, "cv": res}
key = ["research_survey", "trawling", "longlining", "cargo_transit", "tanker_transit"]
for name, p in cands.items():
    lab = np.asarray(CLASSES)[p]
    csv = pd.DataFrame({"id": v47.id, "label": lab}).to_csv(index=False, lineterminator="\n")
    h = hashlib.sha1(csv.encode()).hexdigest(); fn = R + f"submissions/searel3_{name}_{h[:8]}.csv"
    if "--write" in sys.argv:
        open(fn, "w").write(csv); chk = pd.read_csv(fn)
        assert list(chk.columns) == list(Bf.columns) and len(chk) == len(Bf) and (chk.id.astype(str).values == Bf.id.astype(str).values).all()
        assert chk.label.notna().all() and set(chk.label) <= set(CLASSES)
        assert open(fn, "rb").readline() == open(R + "submissions/v47_mpa_llw_B_106_ec34bea4.csv", "rb").readline()
    s = shares(p)
    out[name] = dict(file=fn, sha1=h, cv=res[name], diff_vs_swapP3_sm=int((lab != ref).sum()), diff_vs_B=int((lab != labB).sum()),
                     shares={k: f"{sB[CLASSES.index(k)]*100:.2f}->{s[CLASSES.index(k)]*100:.2f}" for k in key})
print(json.dumps({k: v for k, v in out.items() if k not in ("cv", "info")}, indent=1))
if "--write" in sys.argv: json.dump(out, open(R + "searel/report3.json", "w"), indent=1)
