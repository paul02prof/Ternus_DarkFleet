"""Detecteur specialise post-v47, generique : specialist(cls, feats, rank_feats).
- Features invariantes entre mers ou normalisees par mer : rang (percentile) calcule dans chaque mer
  (train = mer d'Arabie ; golfe = test + non etiquete) et dans chaque type de navire.
- Modele un-contre-tous LightGBM (deterministe, graine 42), OOF sur les memes 5 folds groupes par armateur.
- Surcharge : un navire devient `cls` seulement si p_detecteur > seuil. Seuil et poids par classe v47
  regles sur 3 folds, evalues sur 2 (10 partitions), comme le controle honnete de reference.
Aucun fichier existant modifie. Usage : python specialist/specialist.py research_survey
"""
import sys, itertools, json
sys.path.insert(0, "/workspace/hack4hack-darkfleet/claude_review")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import fastcv as F
from fastcv import CLASSES, K, y, folds, mf, tune

R = "/workspace/hack4hack-darkfleet/"; W = R + "work/shared/"
V47 = ["v22", "v23", "v38", "v16"]

EXTRA = None   # fonction f -> DataFrame (index ship_id) de features supplementaires, fixee par cls

def load(f):
    X = pd.read_parquet(W + f"features/{f}.parquet").join(pd.read_parquet(W + f"tables/{f}.parquet"), rsuffix="_t")
    X = X.join(pd.read_parquet(W + f"multi/{f}_0fc018f6.parquet"), rsuffix="_m")
    if EXTRA is not None:
        X = X.join(EXTRA(f))
    return X

def sea_rank(Xs, cols):
    """Percentile dans la mer et dans le type de navire (Xs = liste de frames d'une meme mer)."""
    A = pd.concat(Xs)
    out = A[cols].groupby(A["vessel_type"]).rank(pct=True)
    return [out.loc[x.index] for x in Xs]

def pcf(yy, p):
    cm = np.bincount(yy * K + p, minlength=K * K).reshape(K, K).astype(float); tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1); return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)

def adv_auc_within_type(a, b, vta, vtb):
    """AUC train vs golfe, moyenne dans chaque type de navire (insensible au melange de types)."""
    r = []; wts = []
    for t in np.unique(vta):
        x = a[vta == t].dropna(); z = b[vtb == t].dropna()
        if len(x) > 50 and len(z) > 50:
            r.append(roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(z))], np.r_[x, z])); wts.append(len(x) + len(z))
    return float(np.average(r, weights=wts))

def specialist(cls, feats, rank_feats, use_v47_probs=True, extra_fn=None, thr_grid=np.round(np.arange(0.20, 0.96, 0.025), 3),
               params=None, rounds=300, out_tag=None, mode="add"):
    if mode == "remove" and thr_grid is not None and thr_grid.max() > 0.9:
        thr_grid = np.round(np.r_[0.005, 0.01, 0.02, 0.03, np.arange(0.05, 0.55, 0.05)], 3)
    global EXTRA
    EXTRA = extra_fn
    c = CLASSES.index(cls)
    Xtr, Xte, Xu = load("train"), load("test"), load("unlabelled")
    feats = [f for f in feats if f in Xtr.columns]; rank_feats = [f for f in rank_feats if f in Xtr.columns]
    raw = [f for f in feats if f not in rank_feats]
    rtr, = sea_rank([Xtr], rank_feats); rte, ru = sea_rank([Xte, Xu], rank_feats)
    def mat(X, rk): return pd.concat([X[raw], rk.add_prefix("rk_")], axis=1)
    Mtr, Mte, Mu = mat(Xtr, rtr), mat(Xte, rte), mat(Xu, ru)
    # derive des features : train vs golfe (non etiquete), dans chaque type
    vta, vtu = Xtr["vessel_type"].to_numpy(), Xu["vessel_type"].to_numpy()
    adv = {f: adv_auc_within_type(Mtr[f].astype(float), Mu[f].astype(float), vta, vtu) for f in Mtr.columns if f != "vessel_type"}
    o = F.blend(V47); t = F.blend(V47, F.TST)
    if use_v47_probs:
        P = pd.DataFrame(np.log(o + 1e-4), index=Mtr.index, columns=[f"p47_{k}" for k in CLASSES])
        Mtr = pd.concat([Mtr, P], axis=1)
        Mte = pd.concat([Mte, pd.DataFrame(np.log(t + 1e-4), index=Mte.index, columns=P.columns)], axis=1)
    yb = (y == c).astype(int)
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, deterministic=True, force_col_wise=True,
               seed=42, verbosity=-1, num_threads=8)
    if params: prm.update(params)
    pd_oof = np.zeros(len(yb)); pd_te = np.zeros(len(Mte))
    for k in range(5):
        tr, va = folds != k, folds == k
        m = lgb.train(prm, lgb.Dataset(Mtr[tr], yb[tr], categorical_feature=["vessel_type"]), rounds)
        pd_oof[va] = m.predict(Mtr[va]); pd_te += m.predict(Mte) / 5
    det_auc = roc_auc_score(yb, pd_oof)
    # surcharge, honnete 3/2 : poids v47 et seuil regles sur 3 folds, evalues sur 2
    def apply(oo, w, pdet, thr):
        p = np.argmax(oo * w, 1).copy()
        if mode == "add":
            p[pdet > thr] = c
        else:   # "remove" : on retire cls quand le detecteur n'y croit pas, au profit de la 2e classe de v47
            s2 = oo * w; s2[:, c] = -1; alt = np.argmax(s2, 1)
            m = (p == c) & (pdet < thr); p[m] = alt[m]
        return p
    res = []; pc_b = []; pc_a = []; thrs = []
    for hold in itertools.combinations(range(5), 2):
        te = np.isin(folds, hold); tu = ~te
        w = F.tune_c("v47", o, y, tu, tuple(sorted(set(range(5)) - set(hold))))
        base_tu = mf(y[tu], np.argmax(o[tu] * w, 1))
        sc = [mf(y[tu], apply(o[tu], w, pd_oof[tu], th)) for th in thr_grid]
        th = thr_grid[int(np.argmax(sc))] if max(sc) > base_tu else (9.0 if mode == "add" else -1.0)
        thrs.append(th)
        pb = np.argmax(o[te] * w, 1); pa = apply(o[te], w, pd_oof[te], th)
        res.append((mf(y[te], pb), mf(y[te], pa))); pc_b.append(pcf(y[te], pb)); pc_a.append(pcf(y[te], pa))
    res = np.array(res)
    # production : poids v47 de production + seuil regle sur tout l'OOF
    wA = np.load(R + "claude_review/w_v47_A.npy")
    base_all = mf(y, np.argmax(o * wA, 1))
    sc_all = [mf(y, apply(o, wA, pd_oof, th)) for th in thr_grid]
    thr = float(thr_grid[int(np.argmax(sc_all))]) if max(sc_all) > base_all else (9.0 if mode == "add" else -1.0)
    pt_b = np.argmax(t * wA, 1); pt_a = apply(t, wA, pd_te, thr)
    oof_b = np.argmax(o * wA, 1); oof_a = apply(o, wA, pd_oof, thr)
    out = dict(cls=cls, mode=mode, n_feats=Mtr.shape[1], detector_oof_auc=det_auc,
               honest32_before=res[:, 0].mean(), honest32_after=res[:, 1].mean(),
               honest32_gain=(res[:, 1] - res[:, 0]).mean(), wins=int(((res[:, 1] - res[:, 0]) > 1e-9).sum()),
               losses=int(((res[:, 1] - res[:, 0]) < -1e-9).sum()), thr_per_split=[float(x) for x in thrs],
               cls_f1_honest_before=float(np.mean(pc_b, 0)[c]), cls_f1_honest_after=float(np.mean(pc_a, 0)[c]),
               insample_final_before=base_all, insample_final_after=float(max(sc_all)), thr_prod=thr,
               train_share=float((y == c).mean()), oof_share_before=float((oof_b == c).mean()),
               oof_share_after=float((oof_a == c).mean()),
               test_share_before=float((pt_b == c).mean()), test_share_after=float((pt_a == c).mean()),
               test_changed=int((pt_a != pt_b).sum()))
    d = np.mean(pc_a, 0) - np.mean(pc_b, 0)
    out["per_class_delta_honest"] = {CLASSES[i]: round(float(d[i]), 4) for i in np.argsort(d) if abs(d[i]) > 1e-4}
    out["adv_auc_within_type"] = {k: round(v, 3) for k, v in sorted(adv.items(), key=lambda kv: -abs(kv[1] - .5))}
    tag = out_tag or cls
    np.save(R + f"specialist/{tag}_pdet_oof.npy", pd_oof); np.save(R + f"specialist/{tag}_pdet_test.npy", pd_te)
    np.save(R + f"specialist/{tag}_test_pred_after.npy", pt_a)
    json.dump(out, open(R + f"specialist/{tag}_report.json", "w"), indent=1)
    return out, pt_a

FEATS = {"research_survey": dict(
    feats=["vessel_type", "lic_n", "lic_valid_n", "lic_trawl", "lic_longline", "lic_purse", "lic_has_sec_share",
           "lic_valid_share", "lic_v_trawl_share", "lic_v_long_share", "lic_nosec_share", "lic_expired_share",
           "n_sectors", "dcog_mean", "dcog_std", "hdg_cog_slow_mean", "cog_vs_cur_slow", "st7_share", "st0_share",
           "n_status_chg", "sog_med", "sog_std", "dsog_mean"],
    rank_feats=["n_status_chg", "sog_med", "sog_std", "dsog_mean", "dcog_mean", "dcog_std",
                "hdg_cog_slow_mean", "cog_vs_cur_slow", "n_sectors"])}

sys.path.insert(0, R + "specialist")
import feats_identity as _fi
FEATS["identity_swap"] = dict(
    feats=["vessel_type", "is_ex_max", "is_n_ex3", "is_n_ex8", "is_impl_max", "is_len_chg", "is_draught_chg",
           "is_len_ratio", "is_dr_diff", "is_ping_vs_reg", "sog_med", "n_sectors", "length_m"],
    rank_feats=["sog_med", "n_sectors"], extra_fn=_fi.build,
    params=dict(min_data_in_leaf=5, num_leaves=7, scale_pos_weight=10.0, learning_rate=0.03))

import feats_mpa as _fm
FEATS["mpa_fishing"] = dict(
    feats=["vessel_type", "mpa_share", "mpa_n", "mpa_dist_min", "mpa_fish_share", "mpa_work_share", "mpa_slow_share",
           "mz_in_h", "mz_slowin_h", "mz_entries", "mz_in_share", "mz_depth_mean", "mz_depth_min", "mz_sog_ratio",
           "mz_n_zones", "mz_slow_in_of_slow", "lic_valid_share", "lic_has_sec_share", "lic_nosec_share", "lic_expired_share",
           "sog_med", "n_sectors"],
    rank_feats=["sog_med", "n_sectors"], extra_fn=_fm.build,
    params=dict(min_data_in_leaf=20, num_leaves=7, scale_pos_weight=3.0, learning_rate=0.03))

import feats_gen as _fg
def extra_all(f):
    return _fg.build(f).join(_fi.build(f)).join(_fm.build(f))
_P = dict(min_data_in_leaf=10, num_leaves=7, scale_pos_weight=3.0, learning_rate=0.03)
ENC = ["mc_top_steps", "mc_top_hours", "mc_top_span_h", "mc_top_dmean", "mc_top_sog_self", "mc_top_sog_other", "mc_top_dsog",
       "mc_top_both_slow", "mc_top_both_moving", "mc_top_type", "mc_top_len", "mc_top_share_other", "mc_top_share_self"]
BASE = ["vessel_type", "sog_med", "slow_share", "vslow_share", "shore_mean", "depth_mean", "g_n6", "g_move_med"]
RANKB = ["sog_med", "slow_share", "vslow_share"]
FEATS["going_dark"] = dict(feats=["vessel_type", "g_n6", "g_move_med", "g_move_max", "g_shore_med", "sog_med", "shore_mean",
                                  "n_status_chg", "st0_share", "st7_share", "dcog_mean", "slow_share"],
                           rank_feats=["sog_med", "n_status_chg", "dcog_mean", "slow_share"], extra_fn=extra_all, params=_P)
FEATS["drifting_breakdown"] = dict(feats=BASE + ["sog_minus_cur", "cog_vs_cur_slow", "still_underway_share", "st1_share", "st2_share",
                                  "hdg_cog_slow_mean", "rot_abs_mean", "straightness", "dsog_mean"] + ENC,
                           rank_feats=RANKB + ["dsog_mean", "rot_abs_mean"], extra_fn=extra_all, params=_P)
FEATS["gps_spoofing"] = dict(feats=["vessel_type", "sp_off_max", "sp_n_off10", "sp_n_off50", "sp_ratio_p95", "sp_ratio_med",
                                    "is_ex_max", "is_n_ex8", "is_impl_max", "jump_share", "spd_max", "sog_med", "shore_mean"],
                           rank_feats=["sog_med"], extra_fn=extra_all, params=_P)
FEATS["unlicensed_fishing"] = dict(feats=["vessel_type", "lic_n", "lic_valid_n", "lic_trawl", "lic_longline", "lic_purse",
                                  "lic_days_left_min", "lic_days_since_start_min", "lic_has_sec_share", "lic_valid_share",
                                  "lic_v_trawl_share", "lic_v_long_share", "lic_v_purse_share", "lic_nosec_share", "lic_expired_share",
                                  "n_sectors", "st7_share", "sog_med", "mz_in_h", "mpa_dist_min"],
                           rank_feats=["sog_med", "n_sectors"], extra_fn=extra_all, params=_P)
for _c in ["catch_transshipment", "fuel_transfer", "rendezvous_wait", "rescue_assist"]:
    FEATS[_c] = dict(feats=BASE + ENC + ["st1_share", "hdg_cog_slow_mean", "sog_minus_cur", "straightness"],
                     rank_feats=RANKB, extra_fn=extra_all, params=_P)
FEATS["sanctions_tanker"] = dict(feats=BASE + ENC + ["rh_flag_n", "rh_name_n", "rh_last_days", "rh_n_365", "rh_n_flags", "owner_n",
                                 "owner_rh_mean", "owner_ships_with_rh", "owner_tanker_share", "flag", "has_imo", "year_built",
                                 "dest_known_share", "n_dest_chg", "is_ex_max", "sp_n_off50"],
                                 rank_feats=RANKB, extra_fn=extra_all, params=_P)

if __name__ == "__main__":
    cls = sys.argv[1]; fs = FEATS[cls]
    mode = "remove" if "--remove" in sys.argv else "add"
    out, _ = specialist(cls, fs["feats"], fs["rank_feats"], use_v47_probs=("--noprob" not in sys.argv),
                        extra_fn=fs.get("extra_fn"), params=fs.get("params"), mode=mode,
                        out_tag=cls + ("_noprob" if "--noprob" in sys.argv else "") + ("_remove" if mode == "remove" else ""))
    print(json.dumps(out, indent=1))
