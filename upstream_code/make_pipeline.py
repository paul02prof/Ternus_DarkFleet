# Genere searel/pipeline_searel.py a partir de pipeline.py (copie + ajout des features relatives a la mer).
R="/workspace/hack4hack-darkfleet/"
s=open(R+"pipeline.py").read()
def rep(a,b):
    global s; assert s.count(a)==1,a; s=s.replace(a,b)
rep('ROOT = Path(__file__).resolve().parent','ROOT = Path("/workspace/hack4hack-darkfleet")')
rep('    "speed_scale": False,                # idem','    "sea_rank": 0,                       # 1 : ajoute les rangs centiles par mer (x type) ; 2 : remplace les brutes\n    "speed_scale": False,                # idem')
rep('''        k["sscale"] = cfg["speed_scale"] if cfg["speed_scale"] in (2, 3) else 1
    return k''','''        k["sscale"] = cfg["speed_scale"] if cfg["speed_scale"] in (2, 3) else 1
    if cfg.get("sea_rank"):
        k["sea_rank"] = cfg["sea_rank"]
    return k''')
rep('''    return out["train"], out["unlabelled"], out["test"], y


def _auc''','''    if cfg.get("sea_rank"):
        add_sea_ranks(ctx, out)
    return out["train"], out["unlabelled"], out["test"], y


SR_SHIFT = 0.03     # feature retenue si |AUC univariee train vs golfe - 0.5| > SR_SHIFT
SR_MIN_GROUP = 200  # groupe (mer x type) plus petit : rang sur la mer entiere


def sea_rank_frame(X, cols):
    """Rang centile (0-1) de chaque feature DANS le lot X (une mer), par type de navire ;
    les petits groupes sont classes contre toute la mer. NaN conserves."""
    vt = X["vessel_type"].to_numpy()
    R_all = X[cols].rank(pct=True)
    R = R_all.copy()
    for t in np.unique(vt[~pd.isna(vt)]):
        m = vt == t
        if m.sum() >= SR_MIN_GROUP:
            R.loc[m] = X.loc[m, cols].rank(pct=True).to_numpy()
    R.columns = [f"sr_{c}" for c in cols]
    return round_sig(R.astype("float64"))


def add_sea_ranks(ctx, out):
    Xa, Xb = out["train"], out["unlabelled"]
    base = pd.read_parquet(ctx.s("features", "train.parquet")).columns
    skip = set(CAT_FEATURES) | {"has_imo", "year_built"}
    cols = []
    for c in Xa.columns:
        if c in skip or c not in base:
            continue
        a = Xa[c].to_numpy(dtype="float64"); b = Xb[c].to_numpy(dtype="float64")
        a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
        if len(a) < 300 or len(b) < 300 or np.unique(a).size < 10:
            continue
        if abs(_auc(a[::5], b[::5]) - 0.5) > SR_SHIFT:
            cols.append(c)
    ctx._sr_cols = cols
    out["train"] = out["train"].join(sea_rank_frame(out["train"], cols))
    bay = pd.concat([out["unlabelled"], out["test"]])          # golfe = non etiquete + test
    Rb = sea_rank_frame(bay, cols)
    out["unlabelled"] = out["unlabelled"].join(Rb.iloc[:len(out["unlabelled"])])
    out["test"] = out["test"].join(Rb.iloc[len(out["unlabelled"]):])
    if ctx.cfg["sea_rank"] == 2:
        for f in out:
            out[f] = out[f].drop(columns=cols)
    if not getattr(ctx, "_sr_shown", False):
        ctx._sr_shown = True
        print(f"  rangs par mer x type : {len(cols)} features ({', '.join(cols)})")


def _auc''')
# augmentation : chaque copie amincie est re-classee dans son propre lot
rep('''        Z[cols] = round_sig(A[cols].astype("float64")).to_numpy()
        frames.append(Z)''','''        Z[cols] = round_sig(A[cols].astype("float64")).to_numpy()
        src = getattr(ctx, "_sr_cols", None)
        if src and f"sr_{src[0]}" in Z.columns:
            if ctx.cfg["sea_rank"] == 2:
                raw = pd.read_parquet(ctx.s("aug", f"train_aug{k}_{t}.parquet")).reindex(Xtr.index)
                full = Z.join(round_sig(raw[[c for c in src if c in raw.columns]].astype("float64")))
                for c in src:
                    if c not in full.columns:
                        full[c] = np.nan
            else:
                full = Z
            Rk = sea_rank_frame(full, src)
            Z[Rk.columns] = Rk.to_numpy()
        frames.append(Z)''')
rep('''    "v14_prior": ''','''    "sr_v22": ("v22_densite", {"sea_rank": 1}, "v22 + rangs centiles par mer x type"),
    "sr_v23": ("v23_et_densite", {"sea_rank": 1}, "v23 + rangs centiles par mer x type"),
    "sr_v38": ("v38_et_qmap2", {"sea_rank": 1}, "v38 + rangs centiles par mer x type"),
    "sr_v16": ("v16_et_echelle", {"sea_rank": 1}, "v16 + rangs centiles par mer x type"),
    "srR_v23": ("v23_et_densite", {"sea_rank": 2}, "v23 avec rangs a la place des brutes decalees"),
    "srR_v22": ("v22_densite", {"sea_rank": 2}, "v22 avec rangs a la place des brutes decalees"),
    "v14_prior": ''')
open(R+"searel/pipeline_searel.py","w").write(s)
print("ok")
# correctifs v2 : ex-aequo classes par le bas (masse en 0 -> ~0 dans les deux mers),
# et le modele adversarial ignore les rangs (sinon les valeurs d'ex-aequo trahissent la mer, AUC 1.0)
s=s.replace('X[cols].rank(pct=True)','X[cols].rank(pct=True, method="min")').replace('X.loc[m, cols].rank(pct=True)','X.loc[m, cols].rank(pct=True, method="min")')
a='''    Xtr = aug_frames(ctx, Xtr)[1]                 # avec augmentation : la copie de validation
    X = pd.concat([Xtr, Xu], ignore_index=True)'''
assert s.count(a)==1
s=s.replace(a,'''    Xtr = aug_frames(ctx, Xtr)[1]                 # avec augmentation : la copie de validation
    Xtr = Xtr[[c for c in Xtr.columns if not c.startswith("sr_")]]
    Xu = Xu[[c for c in Xu.columns if not c.startswith("sr_")]]
    X = pd.concat([Xtr, Xu], ignore_index=True)''')
s=s.replace('k["sea_rank"] = cfg["sea_rank"]','k["sea_rank"] = [cfg["sea_rank"], "min-adv0"]')
open(R+"searel/pipeline_searel.py","w").write(s)
print("ok v2")
a='''    "srR_v22": ('''
assert s.count(a)==1
s=s.replace(a,'''    "srR_v16": ("v16_et_echelle", {"sea_rank": 2}, "v16 avec rangs a la place des brutes decalees"),
    "srR_v22": (''')
open(R+"searel/pipeline_searel.py","w").write(s)
print("ok v3")
# v4 (revue externe) : sea_rank 3 = rangs par MER seule (sans type), remplacent les brutes decalees,
# ratios internes au navire non normalises, puis elagage adversarial (AUC domaine < 0.70 ou 10 retirees).
a='''def sea_rank_frame(X, cols):'''
s=s.replace(a,'''def sea_rank_frame(X, cols, by_type=True):''')
a='''    for t in np.unique(vt[~pd.isna(vt)]):'''
s=s.replace(a,'''    for t in (np.unique(vt[~pd.isna(vt)]) if by_type else []):''')
a='''    ctx._sr_cols = cols
    out["train"] = out["train"].join(sea_rank_frame(out["train"], cols))
    bay = pd.concat([out["unlabelled"], out["test"]])          # golfe = non etiquete + test
    Rb = sea_rank_frame(bay, cols)'''
assert s.count(a)==1
s=s.replace(a,'''    bt = ctx.cfg["sea_rank"] != 3
    if not bt:
        cols = [c for c in cols if c not in SR_INTERNAL_RATIOS]
    ctx._sr_cols = cols
    out["train"] = out["train"].join(sea_rank_frame(out["train"], cols, bt))
    bay = pd.concat([out["unlabelled"], out["test"]])          # golfe = non etiquete + test
    Rb = sea_rank_frame(bay, cols, bt)''')
a='''    if ctx.cfg["sea_rank"] == 2:
        for f in out:
            out[f] = out[f].drop(columns=cols)'''
assert s.count(a)==1
s=s.replace(a,'''    if ctx.cfg["sea_rank"] in (2, 3):
        for f in out:
            out[f] = out[f].drop(columns=cols)
    if ctx.cfg["sea_rank"] == 3:
        drop = adv_prune(ctx, out)
        for f in out:
            out[f] = out[f].drop(columns=drop)''')
a='''def _auc(a, b):'''
s=s.replace(a,'''SR_INTERNAL_RATIOS = {"straightness", "gap_max_over_med", "gap_rel_max", "msgs_per_hour"}


def adv_prune(ctx, out, target=0.70, max_drop=10, step_n=3):
    """Classifieur de domaine leger (train vs 40 000 navires du golfe) ; retire par paquets de 3 les
    features qui trahissent le plus la mer, jusqu'a AUC < target ou max_drop retirees.
    Jamais les entrees du detecteur mpa (mz_*, *mpa*). Resultat mis en cache (json)."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    fp = ctx.s("searel", f"prune_{sub_hash(feature_key(ctx.cfg))}.json")
    if fp.exists():
        return json.loads(fp.read_text())["dropped"]
    Xa = out["train"]; Xb = pd.concat([out["unlabelled"], out["test"]])
    X = pd.concat([Xa, Xb], ignore_index=True); t = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    fold = np.arange(len(X)) % 3
    prot = {c for c in X.columns if c.startswith("mz_") or "mpa" in c}
    dropped, path = [], []
    while True:
        cols = [c for c in X.columns if c not in dropped]
        oof = np.zeros(len(X)); imp = pd.Series(0.0, index=cols)
        for k in range(3):
            tr, va = fold != k, fold == k
            m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=15, min_child_samples=100,
                                   colsample_bytree=0.8, random_state=42, verbose=-1, importance_type="gain")
            m.fit(X.loc[tr, cols], t[tr]); oof[va] = m.predict_proba(X.loc[va, cols])[:, 1]
            imp += pd.Series(m.feature_importances_, index=cols)
        auc = float(roc_auc_score(t, oof))
        top = [c for c in imp.sort_values(ascending=False).index if c not in prot]
        path.append({"auc": round(auc, 4), "n_dropped": len(dropped), "top5": top[:5]})
        print(f"  elagage adversarial : AUC {auc:.4f} apres {len(dropped)} retirees ; tete : {', '.join(top[:5])}")
        if auc < target or len(dropped) >= max_drop:
            break
        dropped += top[:min(step_n, max_drop - len(dropped))]
    atomic_write_text(fp, json.dumps({"dropped": dropped, "path": path}, indent=1))
    return dropped


def _auc(a, b):''',1)
a='''        src = getattr(ctx, "_sr_cols", None)
        if src and f"sr_{src[0]}" in Z.columns:
            if ctx.cfg["sea_rank"] == 2:'''
assert s.count(a)==1
s=s.replace(a,'''        src = getattr(ctx, "_sr_cols", None)
        if src and any(f"sr_{c}" in Z.columns for c in src):
            if ctx.cfg["sea_rank"] in (2, 3):''')
a='''            Rk = sea_rank_frame(full, src)
            Z[Rk.columns] = Rk.to_numpy()'''
assert s.count(a)==1
s=s.replace(a,'''            Rk = sea_rank_frame(full, src, ctx.cfg["sea_rank"] != 3)
            Rk = Rk[[c for c in Rk.columns if c in Z.columns]]
            Z[Rk.columns] = Rk.to_numpy()''')
a='''    "srR_v16": ('''
s=s.replace(a,'''    "srP_v23": ("v23_et_densite", {"sea_rank": 3}, "v23 : rangs par mer seule a la place des brutes + elagage adversarial"),
    "srP_v16": ("v16_et_echelle", {"sea_rank": 3}, "v16 : idem"),
    "srP_v38": ("v38_et_qmap2", {"sea_rank": 3}, "v38 : idem"),
    "srR_v16": (''')
open(R+"searel/pipeline_searel.py","w").write(s)
print("ok v4")
# v5 : srP_v22 + graines supplementaires des ExtraTrees srP_
a='''    "srR_v16": ('''
s=s.replace(a,'''    "srP_v22": ("v22_densite", {"sea_rank": 3}, "v22 (LightGBM) : rangs par mer seule + elagage adversarial"),
    "srP_v23_s7": ("srP_v23", {"seeds": [7]}, "srP_v23, graine 7"),
    "srP_v16_s7": ("srP_v16", {"seeds": [7]}, "srP_v16, graine 7"),
    "srP_v23_s2026": ("srP_v23", {"seeds": [2026]}, "srP_v23, graine 2026"),
    "srP_v16_s2026": ("srP_v16", {"seeds": [2026]}, "srP_v16, graine 2026"),
    "srR_v16": (''')
open(R+"searel/pipeline_searel.py","w").write(s)
print("ok v5")
# v6 : features spatiales locales + densite (searel/loc_feats.py), jointes avant les rangs par mer
a='''        if cfg.get("use_extra"):
            X = X.join(pd.read_parquet(ctx.s("extra", f"{f}.parquet")))'''
assert s.count(a)==1
s=s.replace(a,a+'''
        if cfg.get("loc_feats"):
            X = X.join(pd.read_parquet(ctx.s("searel", f"loc_{f}.parquet")))''')
s=s.replace('''    if cfg.get("sea_rank"):
        k["sea_rank"]''','''    if cfg.get("loc_feats"):
        k["loc"] = 1
    if cfg.get("sea_rank"):
        k["sea_rank"]''')
s=s.replace('''    "sea_rank": 0,  ''','''    "loc_feats": False,
    "sea_rank": 0,  ''')
a='''    "srR_v16": ('''
s=s.replace(a,'''    "srL_v23": ("srP_v23", {"loc_feats": True}, "srP_v23 + rangs locaux (100 voisins) + densite"),
    "srL_v16": ("srP_v16", {"loc_feats": True}, "srP_v16 + rangs locaux + densite"),
    "srL_v38": ("srP_v38", {"loc_feats": True}, "srP_v38 + rangs locaux + densite"),
    "srR_v16": (''')
open(R+"searel/pipeline_searel.py","w").write(s)
print("ok v6")
