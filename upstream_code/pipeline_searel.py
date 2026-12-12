#!/usr/bin/env python3
"""
Pipeline reprenable - Hack4Hack Dark Fleet (equipe Ternus). UN SEUL FICHIER.

Lancer (dans le dossier qui contient pipeline.py et data_raw/) :
    python pipeline.py                  variante recommandee (v08), du debut a la soumission
    python pipeline.py --variant v03    une autre variante (v01 ... v10)
    python pipeline.py --all            toutes les variantes, dans l'ordre, un CSV chacune
    python pipeline.py --list           liste des variantes
    python pipeline.py --journal        tableau des scores CV deja obtenus
Apres une coupure de courant : relancer EXACTEMENT la meme commande, tout reprend.

Principes :
  - Chaque etape ecrit ses sorties sur disque en ECRITURE ATOMIQUE (.tmp puis os.replace).
  - Si les sorties d'une etape existent deja, l'etape est SAUTEE.
  - Les etapes de donnees (clean, features, tables, multi) sont communes a toutes les variantes.
  - Chaque etape de modele a un dossier dont le nom contient le hash de SES reglages :
    deux variantes qui partagent les memes reglages partagent les memes resultats (pas de recalcul).
  - CV : un fichier par (etape, seed, fold) ; LightGBM : snapshot toutes les N iterations.
  - Tout est fixe (seeds, folds, deterministic=True) : resultats reproductibles (exige si top 5).
  - Uniquement les donnees fournies, aucun etiquetage manuel (regles du challenge).

Options : --only ETAPE, --force ETAPE (refait l'etape et les suivantes), --shift (rapport de decalage).
config.json (facultatif) a cote du script : surcharge les reglages par defaut ci-dessous.
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 0. CONFIG  (reglages par defaut ; config.json facultatif pour les surcharger)
# --------------------------------------------------------------------------
ROOT = Path("/workspace/hack4hack-darkfleet")          # dossier du script : data_raw/ doit etre a cote
CONFIG_PATH = ROOT / "config.json"

DEFAULT_CONFIG = {
    "data_dir": os.environ.get("DARKFLEET_DATA", str(ROOT / "data_raw")),
    "work_dir": os.environ.get("DARKFLEET_WORK", str(ROOT / "work")),
    "submissions_dir": os.environ.get("DARKFLEET_SUBS", str(ROOT / "submissions")),
    "backup_dir": "A-REMPLIR",          # ex: E:/darkfleet_backup (cle USB) ou dossier Drive synchronise
    "n_classes": 18,
    "repro_version": 2,                  # v2 : folds sans sklearn, features arrondies (reproductible d'un PC a l'autre)
    "seeds": [42],
    "n_folds": 5,
    "num_threads": 0,                    # 0 = tous les coeurs
    # --- features
    "use_tables": False,                 # zones protegees, licences, registre, escales
    "use_multi": False,                  # navires proches au meme moment
    "drop_features": [],                 # liste de noms, ou "COUVERTURE" (voir FEATURES_COUVERTURE)
    "multi_step_s": 600, "multi_close_km": 1.0, "multi_near_km": 5.0, "multi_max_gap_s": 7200,
    # --- poids
    "class_weight_power": 0.5,           # poids de classe (n / n_classe)^p : 0 = aucun, 1 = equilibre
    "use_adv_weights": False,            # poids adversarial : navires du train qui ressemblent au test
    "adv_clip": [0.2, 5.0],
    "adv_rounds": 300,
    # --- bruit d'etiquettes (sans cleanlab)
    "use_label_cleaning": False,
    "noise_min_prob": 0.05,              # proba OOF de l'etiquette donnee en dessous de ce seuil = suspecte
    "noise_weight": 0.0,                 # 0 = on retire le navire, 0.3 = on le garde avec un poids faible
    # --- pseudo-etiquetage (non etiquete, mer du test)
    "use_pseudo_labels": False,
    "pseudo_min_prob": 0.85,
    "pseudo_max_per_class": 1500,
    "pseudo_weight": 0.5,
    # --- 2e niveau : probas du partenaire de rencontre (multi-navires)
    "use_partner_stack": False,
    # --- decision
    "use_thresholds": False,             # poids par classe regles sur l'OOF pour le macro-F1
    "use_prior_em": False,               # correction des proportions de classes sur le test (EM), non validable en CV
    "blend_of": [],                      # v10 : liste de variantes a melanger, ou "auto" (2 meilleures CV)
    # --- LightGBM
    "lgbm_params": {
        "objective": "multiclass", "learning_rate": 0.05, "num_leaves": 31,
        "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
        "min_data_in_leaf": 20, "lambda_l2": 1.0, "verbosity": -1,
        "deterministic": True, "force_col_wise": True,
    },
    "lgbm_rounds": 2000,
    "lgbm_snapshot_every": 100,
    "early_stopping": 100,
}

# Reglages ajoutes apres coup (v11+). Ils n'entrent dans les hash QUE s'ils different de ces
# valeurs : les resultats deja calcules des variantes v01 a v10 restent valables.
NEW_DEFAULTS = {
    "use_extra": False,                  # profil de vitesse, demi-tours (features de trajectoire)
    "aug_copies": 0,                     # copies du train "facon golfe du Bengale" (messages retires, coupures)
    "aug_keep_p": 0.85, "aug_n_out": 5.5, "aug_gap": [3600, 7000],
    "model": "lgbm",                     # "lgbm" ou "et" (ExtraTrees de sklearn, autre famille de modele)
    "et_params": {"n_estimators": 500, "min_samples_leaf": 3, "max_features": 0.3},
    "prior_em_strength": 1.0,            # 1 = correction EM complete, 0.5 = a mi-chemin
    "domain_scale": False,               # remet longueurs/tonnages du test a l'echelle du train
    "share_match": 0.0,                  # >0 : rapproche les parts predites sur le test de parts attendues
                                         # (proportions du train par type de navire x types du test)
    "pseudo_frac": 0.0,                  # >0 : pseudo-etiquettes equilibrees (top fraction de chaque classe predite)
    "pseudo_from": [],                   # variantes dont on moyenne les probas du non etiquete pour choisir
    "thr_adv": False,                    # poids par classe regles sur l'OOF pondere facon test
    "quantile_map_state": False,         # recalage par (type, en route / a l'arret) au lieu du type seul
    "quantile_map": 0.0,                 # >0 : par type de navire, recale par quantiles (golfe -> train)
                                         # chaque feature dont le decalage (AUC univariee) depasse 0.5 + ce seuil
    "type_scale": False,                 # rapports par type de navire sur rot, bruit de vitesse et de cap
    "loc_feats": False,
    "sea_rank": 0,                       # 1 : ajoute les rangs centiles par mer (x type) ; 2 : remplace les brutes
    "speed_scale": False,                # idem pour les vitesses des navires en route (cargo, tanker, research)
}
DEFAULT_CONFIG.update(copy.deepcopy(NEW_DEFAULTS))

# Variantes : (variante parente, reglages modifies, description). Chaque variante reprend
# sa parente et change UNE chose. Pour modifier : changez seulement le dictionnaire ici.
VARIANTS = {
    "v01_base":            (None, {}, "LightGBM sur les 80 features de base"),
    "v02_sans_couverture": ("v01_base", {"drop_features": "COUVERTURE"},
                            "v01 sans les features de couverture (trous de signal tres decales)"),
    "v03_tables":          ("v02_sans_couverture", {"use_tables": True},
                            "v02 + tables annexes (zones, licences, registre, escales)"),
    "v04_multinavires":    ("v03_tables", {"use_multi": True, "use_partner_stack": True},
                            "v03 + rencontres entre navires (+ probas du partenaire)"),
    "v05_adv_weights":     ("v04_multinavires", {"use_adv_weights": True},
                            "v04 + poids adversarial (train qui ressemble au test)"),
    "v06_bruit":           ("v05_adv_weights", {"use_label_cleaning": True},
                            "v05 + retrait des etiquettes suspectes"),
    "v07_pseudo":          ("v06_bruit", {"use_pseudo_labels": True},
                            "v06 + pseudo-etiquetage du non etiquete"),
    "v08_seuils":          ("v07_pseudo", {"use_thresholds": True},
                            "v07 + seuils par classe regles pour le macro-F1 (RECOMMANDEE)"),
    "v09_seeds":           ("v08_seuils", {"seeds": [42, 7, 2026]},
                            "v08 avec moyenne de 3 seeds"),
    "v10_blend":           ("v08_seuils", {"blend_of": "auto"},
                            "melange des 2 variantes deja lancees qui ont le meilleur score CV"),
    # ---- v11+ : decalage de mer (augmentation), modele plus regularise, autre famille, EM
    "v11_aug":             ("v08_seuils", {"aug_copies": 2, "early_stopping": 200,
                                           "lgbm_params": {"learning_rate": 0.03, "num_leaves": 15,
                                                           "min_data_in_leaf": 40, "feature_fraction": 0.5,
                                                           "lambda_l2": 5.0}},
                            "v08 + train aminci facon golfe du Bengale + LightGBM plus regularise"),
    "v12_et":              ("v11_aug", {"model": "et"},
                            "v11 avec ExtraTrees (autre famille de modele, pour le melange)"),
    "v13_blend":           ("v08_seuils", {"blend_of": ["v11_aug", "v12_et"]},
                            "melange v11 + v12 (lance v11 et v12 si besoin)"),
    "v15_echelle":         ("v11_aug", {"domain_scale": True},
                            "v11 + navires du test remis a l'echelle du train (longueur x1.25, tonnage x1.74)"),
    "v16_et_echelle":      ("v12_et", {"domain_scale": True}, "v12 (ExtraTrees) + test remis a l'echelle du train"),
    "v17_blend_echelle":   ("v08_seuils", {"blend_of": ["v15_echelle", "v16_et_echelle"]},
                            "melange v15 + v16 (lance v15 et v16 si besoin)"),
    "v18_vitesse":         ("v15_echelle", {"speed_scale": True},
                            "v15 + vitesses des cargos/tankers/recherche en route remises a l'echelle du train"),
    "v19_et_vitesse":      ("v16_et_echelle", {"speed_scale": True}, "v16 (ExtraTrees) + vitesses remises a l'echelle"),
    "v20_blend_vitesse":   ("v08_seuils", {"blend_of": ["v18_vitesse", "v19_et_vitesse"]},
                            "melange v18 + v19 (lance v18 et v19 si besoin)"),
    "v21_parts":           ("v17_blend_echelle", {"share_match": 0.5},
                            "v17 + parts de classes du test rapprochees (a mi-chemin) des parts attendues par type de navire"),
    "v22_densite":         ("v18_vitesse", {"drop_features": "COUVERTURE+DENSITE"},
                            "v18 sans les features de densite de rencontres (golfe 1,6x plus dense)"),
    "v23_et_densite":      ("v19_et_vitesse", {"drop_features": "COUVERTURE+DENSITE"}, "v19 (ExtraTrees) sans densite"),
    "v24_blend_densite":   ("v08_seuils", {"blend_of": ["v22_densite", "v23_et_densite"]},
                            "melange v22 + v23 (lance v22 et v23 si besoin)"),
    "v25_peche":           ("v22_densite", {"speed_scale": 2},
                            "v22 + vitesse de travail des peches remise a l'echelle (x1.25)"),
    "v26_peche_seule":     ("v15_echelle", {"speed_scale": 3, "drop_features": "COUVERTURE+DENSITE"},
                            "v15 + sans densite + vitesse de travail des peches x1.25 (cargos/tankers non corriges)"),
    "v27_reception":       ("v15_echelle", {"drop_features": "COUVERTURE+DENSITE+RECEPTION"},
                            "v15 sans densite de rencontres ni features de reception (satellite, rssi, nb de messages en zone)"),
    "v28_pseudo":          ("v22_densite", {"pseudo_frac": 0.4, "pseudo_from": ["v23_et_densite"]},
                            "v22 + pseudo-etiquettes equilibrees (40 % les plus sures de chaque classe, LGBM+ET)"),
    "v29_et_pseudo":       ("v23_et_densite", {"pseudo_frac": 0.4, "pseudo_from": ["v22_densite"]},
                            "v23 (ExtraTrees) + memes pseudo-etiquettes equilibrees"),
    "v30_blend_pseudo":    ("v08_seuils", {"blend_of": ["v28_pseudo", "v29_et_pseudo"]},
                            "melange v28 + v29 (lance v28 et v29 si besoin)"),
    "v32_et_tout":         ("v23_et_densite", {"speed_scale": 2, "type_scale": True, "pseudo_frac": 0.4},
                            "ExtraTrees + toutes les mises a l'echelle (peche, rot, bruit recherche) + pseudo equilibre"),
    "v31_tout":            ("v22_densite", {"speed_scale": 2, "type_scale": True, "pseudo_frac": 0.4,
                                            "pseudo_from": ["v32_et_tout"]},
                            "LightGBM + toutes les mises a l'echelle + pseudo equilibre (choisi avec v32)"),
    "v33_blend_tout":      ("v08_seuils", {"blend_of": ["v32_et_tout", "v31_tout"]},
                            "melange v32 + v31 (lance v32 puis v31 si besoin)"),
    "v35_et_qmap":         ("v32_et_tout", {"quantile_map": 0.06}, "v32 + recalage par quantiles par type"),
    "v34_qmap":            ("v31_tout", {"quantile_map": 0.06, "pseudo_from": ["v35_et_qmap"]},
                            "v31 + recalage par quantiles, par type de navire, de chaque feature encore decalee"),
    "v36_blend_qmap":      ("v08_seuils", {"blend_of": ["v35_et_qmap", "v34_qmap"]},
                            "melange v35 + v34 (lance v35 puis v34 si besoin)"),
    "v38_et_qmap2":        ("v35_et_qmap", {"quantile_map_state": True}, "v35 + recalage par (type, en route/arret)"),
    "v37_qmap2":           ("v34_qmap", {"quantile_map_state": True, "pseudo_from": ["v38_et_qmap2"]},
                            "v34 + recalage par (type, en route/arret)"),
    "v39_blend_qmap2":     ("v08_seuils", {"blend_of": ["v38_et_qmap2", "v37_qmap2"], "thr_adv": True},
                            "melange v38 + v37, poids par classe regles sur l'OOF pondere facon test"),
    "v40_blend_tout_adv":  ("v33_blend_tout", {"thr_adv": True}, "v33 avec poids par classe regles facon test"),
    "v42_et_bruit03":      ("v38_et_qmap2", {"noise_weight": 0.3}, "v38 avec etiquettes suspectes gardees au poids 0.3"),
    "v41_bruit03":         ("v37_qmap2", {"noise_weight": 0.3, "pseudo_from": ["v42_et_bruit03"]},
                            "v37 avec etiquettes suspectes gardees au poids 0.3 (au lieu de retirees)"),
    "v43_blend_bruit03":   ("v08_seuils", {"blend_of": ["v42_et_bruit03", "v41_bruit03"], "thr_adv": True},
                            "melange v42 + v41, poids par classe regles facon test"),
    "v44_blend_3":         ("v08_seuils", {"blend_of": ["v32_et_tout", "v31_tout", "v38_et_qmap2"]},
                            "melange v32 + v31 + v38 (deux ExtraTrees, un LightGBM)"),
    "v45_blend_et_lgbm":   ("v08_seuils", {"blend_of": ["v38_et_qmap2", "v31_tout"]},
                            "melange v38 (ET recale par quantiles) + v31 (LightGBM)"),
    "v46_blend_v24_v38":   ("v08_seuils", {"blend_of": ["v22_densite", "v23_et_densite", "v38_et_qmap2"]},
                            "v24 (v22 + v23) + v38 (ExtraTrees recale par quantiles)"),
    "v47_blend_v24_v38_v16": ("v08_seuils", {"blend_of": ["v22_densite", "v23_et_densite", "v38_et_qmap2",
                                                          "v16_et_echelle"]},
                              "v46 + v16 (ExtraTrees de v17, echelle des dimensions seule)"),
    "v48_et_qmap_base":    ("v23_et_densite", {"quantile_map": 0.06, "quantile_map_state": True},
                            "v23 (ExtraTrees, base v24) + recalage par quantiles par (type, etat), sans peche/giration/bruit/pseudo equilibre"),
    "v49_qmap_base":       ("v22_densite", {"quantile_map": 0.06, "quantile_map_state": True},
                            "v22 (LightGBM, base v24) + meme recalage par quantiles"),
    "v50_blend_base":      ("v08_seuils", {"blend_of": ["v22_densite", "v23_et_densite", "v48_et_qmap_base"]},
                            "v22 + v23 + v48"),
    "v51_blend_base16":    ("v08_seuils", {"blend_of": ["v22_densite", "v23_et_densite", "v48_et_qmap_base", "v16_et_echelle"]},
                            "v50 + v16"),
    "sr_v22": ("v22_densite", {"sea_rank": 1}, "v22 + rangs centiles par mer x type"),
    "sr_v23": ("v23_et_densite", {"sea_rank": 1}, "v23 + rangs centiles par mer x type"),
    "sr_v38": ("v38_et_qmap2", {"sea_rank": 1}, "v38 + rangs centiles par mer x type"),
    "sr_v16": ("v16_et_echelle", {"sea_rank": 1}, "v16 + rangs centiles par mer x type"),
    "srR_v23": ("v23_et_densite", {"sea_rank": 2}, "v23 avec rangs a la place des brutes decalees"),
    "srP_v23": ("v23_et_densite", {"sea_rank": 3}, "v23 : rangs par mer seule a la place des brutes + elagage adversarial"),
    "srP_v16": ("v16_et_echelle", {"sea_rank": 3}, "v16 : idem"),
    "srP_v38": ("v38_et_qmap2", {"sea_rank": 3}, "v38 : idem"),
    "srP_v22": ("v22_densite", {"sea_rank": 3}, "v22 (LightGBM) : rangs par mer seule + elagage adversarial"),
    "srP_v23_s7": ("srP_v23", {"seeds": [7]}, "srP_v23, graine 7"),
    "srP_v16_s7": ("srP_v16", {"seeds": [7]}, "srP_v16, graine 7"),
    "srP_v23_s2026": ("srP_v23", {"seeds": [2026]}, "srP_v23, graine 2026"),
    "srP_v16_s2026": ("srP_v16", {"seeds": [2026]}, "srP_v16, graine 2026"),
    "srL_v23": ("srP_v23", {"loc_feats": True}, "srP_v23 + rangs locaux (100 voisins) + densite"),
    "srL_v16": ("srP_v16", {"loc_feats": True}, "srP_v16 + rangs locaux + densite"),
    "srL_v38": ("srP_v38", {"loc_feats": True}, "srP_v38 + rangs locaux + densite"),
    "srR_v16": ("v16_et_echelle", {"sea_rank": 2}, "v16 avec rangs a la place des brutes decalees"),
    "srR_v22": ("v22_densite", {"sea_rank": 2}, "v22 avec rangs a la place des brutes decalees"),
    "v14_prior":           ("v13_blend", {"use_prior_em": True, "prior_em_strength": 0.5},
                            "v13 + correction des proportions de classes du test (EM, a mi-chemin)"),
}
DEFAULT_VARIANT = "v08_seuils"


def find_variant(name):
    """Accepte le nom complet ou le debut (ex: v03)."""
    if name in VARIANTS:
        return name
    hits = [v for v in VARIANTS if v.startswith(name)]
    if len(hits) != 1:
        sys.exit(f"Variante inconnue : {name}. Variantes : {', '.join(VARIANTS)}")
    return hits[0]


def variant_overrides(name):
    parent, over, _ = VARIANTS[name]
    out = variant_overrides(parent) if parent else {}
    out = copy.deepcopy(out)
    out.update(copy.deepcopy(over))
    return out


def load_config(variant=DEFAULT_VARIANT):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():                        # surcharges de l'utilisateur (facultatif)
        user = json.loads(CONFIG_PATH.read_text())
        for k, v in user.items():
            if k == "data_dir" and not Path(v).exists():
                continue                            # chemin d'une autre machine : on garde le defaut
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    for k, v in variant_overrides(variant).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}                # ex: lgbm_params partiels
        else:
            cfg[k] = v
    cfg["variant"] = variant
    return cfg


def config_hash(cfg):
    # Les chemins ne doivent pas changer le hash (autre machine = memes resultats).
    c = {k: v for k, v in cfg.items()
         if k not in ("backup_dir", "data_dir", "work_dir", "submissions_dir", "num_threads")
         and not (k in NEW_DEFAULTS and v == NEW_DEFAULTS[k])}
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]


def sub_hash(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------
# 1. ECRITURE ATOMIQUE + LECTURE
# --------------------------------------------------------------------------
def _replace(tmp: Path, final: Path):
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())          # force l'ecriture du fichier sur le disque
    os.replace(tmp, final)            # atomique : fichier complet ou absent
    if os.name != "nt":               # force aussi l'ecriture du renommage (dossier)
        fd = os.open(str(Path(final).parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    _replace(tmp, path)


def save_parquet(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=True)
    _replace(tmp, path)


def save_npy(arr, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    _replace(tmp, path)


def save_pickle(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    _replace(tmp, path)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_csv(df, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    _replace(tmp, path)


def clean_tmp(work: Path):
    """Supprime les .tmp laisses par une coupure (fichiers incomplets)."""
    for p in work.rglob("*.tmp"):
        p.unlink(missing_ok=True)



# --------------------------------------------------------------------------
# 2. CONTEXTE + SAUVEGARDE
# --------------------------------------------------------------------------
CLASSES = ["cargo_transit", "tanker_transit", "sanctions_tanker", "at_anchor", "rendezvous_wait",
           "drifting_breakdown", "trawling", "longlining", "purse_seining", "research_survey",
           "mpa_fishing", "unlicensed_fishing", "fuel_transfer", "catch_transshipment",
           "rescue_assist", "gps_spoofing", "identity_swap", "going_dark"]


def feature_key(cfg):
    k = {"use_tables": cfg["use_tables"], "use_multi": cfg["use_multi"],
         "drop_features": cfg["drop_features"]}
    if cfg["use_multi"]:
        k["multi"] = [cfg["multi_step_s"], cfg["multi_close_km"], cfg["multi_near_km"],
                      cfg["multi_max_gap_s"]]
    if cfg.get("use_extra"):
        k["extra"] = 1
    if cfg.get("aug_copies"):
        k["aug"] = [cfg["aug_copies"], cfg["aug_keep_p"], cfg["aug_n_out"], cfg["aug_gap"]]
    if cfg.get("domain_scale"):
        k["dscale"] = 2
    if cfg.get("type_scale"):
        k["tscale"] = 1
    if cfg.get("quantile_map", 0) > 0:
        k["qmap"] = cfg["quantile_map"]
        if cfg.get("quantile_map_state"):
            k["qmap_state"] = 1
    if cfg.get("speed_scale"):
        k["sscale"] = cfg["speed_scale"] if cfg["speed_scale"] in (2, 3) else 1
    if cfg.get("loc_feats"):
        k["loc"] = 1
    if cfg.get("sea_rank"):
        k["sea_rank"] = [cfg["sea_rank"], "min-adv0"]
    return k


def stage_chain(cfg):
    """Etapes de modele actives, dans l'ordre : [(nom, hash de ses reglages)].
    Le hash de chaque etape inclut celui de la precedente."""
    if cfg.get("blend_of"):
        return []
    feat = feature_key(cfg)
    base = {"feat": feat, "lgbm": cfg["lgbm_params"], "rounds": cfg["lgbm_rounds"],
            "es": cfg["early_stopping"], "seeds": cfg["seeds"], "n_folds": cfg["n_folds"],
            "cwp": cfg["class_weight_power"], "adv": cfg["use_adv_weights"],
            "repro": cfg["repro_version"]}
    if cfg.get("model", "lgbm") != "lgbm":
        base["model"] = [cfg["model"], cfg["et_params"]]
    if cfg["use_adv_weights"]:
        base["adv_params"] = [cfg["adv_clip"], cfg["adv_rounds"]]
    chain = [("base", sub_hash(base))]
    if cfg["use_label_cleaning"]:
        chain.append(("noise", sub_hash([chain[-1][1], cfg["noise_min_prob"], cfg["noise_weight"]])))
    if cfg["use_partner_stack"] and cfg["use_multi"]:
        chain.append(("stack", sub_hash([chain[-1][1], "stack-v1"])))
    if cfg["use_pseudo_labels"]:
        ph = [chain[-1][1], cfg["pseudo_min_prob"], cfg["pseudo_max_per_class"], cfg["pseudo_weight"]]
        if cfg.get("pseudo_frac", 0) > 0:
            ph.append(["frac", cfg["pseudo_frac"], cfg["pseudo_from"]])
        chain.append(("pseudo", sub_hash(ph)))
    return chain


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.variant = cfg["variant"]
        self.hash = config_hash(cfg)
        self.root = Path(cfg["work_dir"])
        self.work = self.root / f"{self.variant}_{self.hash}"
        self.work.mkdir(parents=True, exist_ok=True)
        # dossier commun aux etapes qui ne dependent pas des reglages du modele
        self.shared = self.root / "shared"
        self.shared.mkdir(parents=True, exist_ok=True)
        self.subs = Path(cfg["submissions_dir"])
        self.chain = stage_chain(cfg)
        clean_tmp(self.root)
        # copie de la config utilisee, pour la reproductibilite (note a rendre si top 5)
        atomic_write_text(self.work / "config_used.json", json.dumps(cfg, indent=2, sort_keys=True))
        atomic_write_text(self.work / "versions.json", json.dumps(versions(), indent=2))

    def p(self, *parts):
        return self.work.joinpath(*parts)

    def s(self, *parts):
        return self.shared.joinpath(*parts)

    def raw(self, name):
        return Path(self.cfg["data_dir"]) / name

    def stage_dir(self, name):
        """Dossier d'une etape de modele (nom + hash de ses reglages), ou None si inactive."""
        for n, k in self.chain:
            if n == name:
                return self.root / "cv" / f"{n}_{k}"
        return None

    def adv_dir(self):
        return adv_dir(self.root, self.cfg)


def adv_dir(root, cfg):
    return Path(root) / "cv" / f"adversarial_{sub_hash([feature_key(cfg), cfg['adv_rounds'], cfg['adv_clip'], 'v2'])}"


PINNED = {"lightgbm": "4.7.0", "numpy": "2.5.5", "pandas": "3.1.2", "sklearn": "1.10.0", "pyarrow": "26.0.1"}


def check_versions():
    v = versions()
    bad = [f"{k} {v[k]} (attendu {p})" for k, p in PINNED.items() if v[k] != p]
    if bad:
        print("ATTENTION : versions differentes de celles de reference, les scores peuvent differer un peu :")
        print("   " + ", ".join(bad))
        print("   -> pip install -r requirements.txt  (versions exactes)")


def versions():
    out = {"python": sys.version.split()[0], "os": platform.platform(),
           "date": datetime.now().isoformat(timespec="seconds")}
    for m in ("numpy", "pandas", "pyarrow", "sklearn", "lightgbm"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = "absent"
    return out


def backup(ctx: Ctx):
    """Copie incrementale du dossier de travail vers USB/Drive (ignore si non configure)."""
    dst = ctx.cfg.get("backup_dir", "A-REMPLIR")
    if dst == "A-REMPLIR" or not Path(dst).parent.exists():
        return
    for base, sub in ((ctx.root, "work"), (ctx.subs, "submissions")):
        for src in base.rglob("*"):
            if src.is_file() and src.suffix != ".tmp" and "_snaps" not in str(src):
                out = Path(dst) / sub / src.relative_to(base)
                if (not out.exists()
                        or out.stat().st_size != src.stat().st_size
                        or out.stat().st_mtime < src.stat().st_mtime):
                    out.parent.mkdir(parents=True, exist_ok=True)
                    tmp = out.with_name(out.name + ".tmp")
                    shutil.copy2(src, tmp)
                    os.replace(tmp, out)


# --------------------------------------------------------------------------
# 3. MECANISME D'ETAPES : skip si les sorties existent
# --------------------------------------------------------------------------
STEPS = []   # (nom, fonction, fonction_sorties)


def step(name, outputs):
    """outputs(ctx) -> liste de Path. L'etape est sautee si tous existent (liste vide = inactive)."""
    def deco(fn):
        STEPS.append((name, fn, outputs))
        return fn
    return deco


def _opt(d):
    return [d] if d is not None else []


# Ce que --force supprime pour chaque etape (dossiers entiers, snapshots compris)
STEP_PATHS = {
    "clean":       lambda c: [c.s("clean")],
    "features":    lambda c: [c.s("features")],
    "extra":       lambda c: [c.s("extra")],
    "aug":         lambda c: [c.s("aug")],
    "tables":      lambda c: [c.s("tables")],
    "multi":       lambda c: [c.s("multi")],
    "adversarial": lambda c: [c.adv_dir()],
    "cv":          lambda c: _opt(c.stage_dir("base")),
    "noise":       lambda c: _opt(c.stage_dir("noise")),
    "stack":       lambda c: _opt(c.stage_dir("stack")),
    "pseudo":      lambda c: _opt(c.stage_dir("pseudo")),
    "submit":      lambda c: [c.p("submission.csv"), c.p("report.json")],
}


def purge(ctx, name):
    for p in STEP_PATHS[name](ctx):
        p = Path(p)
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)


def run(ctx, only=None, force=None):
    names = [n for n, _, _ in STEPS]
    if force:
        if force not in names:
            sys.exit(f"Etape inconnue : {force}. Etapes : {', '.join(names)}")
        invalid = names[names.index(force):]       # l'etape forcee + toutes les suivantes
        print("[FORCE] suppression de :", ", ".join(invalid))
        for n in invalid:
            purge(ctx, n)
    for name, fn, outputs in STEPS:
        if only and name != only:
            continue
        outs = outputs(ctx)
        if all(Path(o).exists() for o in outs):
            if outs:
                print(f"[SKIP] {name}")
            continue
        t0 = time.time()
        print(f"[RUN ] {name}")
        fn(ctx)
        print(f"[DONE] {name} ({time.time() - t0:.0f}s)")
        backup(ctx)


# --------------------------------------------------------------------------
# 4. ETAPES
# --------------------------------------------------------------------------
FILES = ["train", "unlabelled", "test"]


# ---- 4.1 Nettoyage des parquet fournis (un fichier par jeu, donc reprise fine) ----
@step("clean", lambda c: [c.s("clean", f"{f}.parquet") for f in FILES])
def s_clean(ctx):
    for f in FILES:
        out = ctx.s("clean", f"{f}.parquet")
        if out.exists():
            continue
        df = pd.read_parquet(ctx.raw(f"{f}_pings.parquet"))
        n0 = len(df)
        # controle : doublons sur (ship_id, ts) vs lignes entierement identiques
        n_key = int(df.duplicated(["ship_id", "ts"]).sum())
        n_full = int(df.duplicated().sum())
        print(f"  {f}: doublons (ship_id, ts) = {n_key:,} ; lignes identiques = {n_full:,}")
        # doublons (~1 %) puis tri par navire et par temps
        df = (df.drop_duplicates(["ship_id", "ts"])
                .sort_values(["ship_id", "ts"]).reset_index(drop=True))
        df["receiver"] = (df["receiver"] == "S").astype("int8")     # 1 = satellite
        df["ais_class"] = (df["ais_class"] == "B").astype("int8")   # 1 = classe B
        for c in ["ship_id", "destination", "firmware"]:
            df[c] = df[c].astype("category")                        # economise la RAM
        for c in df.select_dtypes("float64").columns:
            if c not in ("lat", "lon"):                             # lat/lon gardes en float64
                df[c] = df[c].astype("float32")
        print(f"  {f}: {n0:,} -> {len(df):,} lignes, "
              f"{df.ship_id.nunique():,} navires, "
              f"{df.memory_usage(deep=True).sum() / 1e6:.0f} Mo en RAM")
        save_parquet(df, out)


# ---- 4.2 Features par navire, SEPAREMENT par fichier ----------------------
KN = 1.852   # 1 noeud = 1,852 km/h
VESSEL_TYPES = ["fishing", "cargo", "tanker", "research", "reefer", "bunker", "tug"]

# Features qui dependent de la couverture (satellite / terrestre), laquelle change
# entre train et test (trous de signal : 0,66 % -> 4,9 %). A tester AVEC et SANS
# (CV + adversarial) avant de les garder.
FEATURES_COUVERTURE = ["gap_med_s", "gap_p90_s", "gap_max_s", "gap_1h_share",
                       "n_msgs", "msgs_per_hour", "sat_share", "rssi_mean", "rssi_std"]


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Cap (0-360) pour aller du point 1 au point 2."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def circ_diff(a, b):
    """Difference entre deux angles (degres), ramenee dans [-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def build_features(pings: pd.DataFrame, ctx: Ctx) -> pd.DataFrame:
    """Features de base d'un fichier de pings (trie par navire puis temps), un navire par ligne.
    Tout est vectorise (pas de apply par navire). Pas de meteo brute ni de coordonnees brutes."""
    d = pings
    n = len(d)
    cats = np.asarray(d["ship_id"].cat.categories)
    sid = d["ship_id"].cat.codes.to_numpy()
    same = np.zeros(n, dtype=bool)
    same[1:] = sid[1:] == sid[:-1]            # meme navire que le message precedent ?

    def f64(c):
        return np.array(d[c], dtype="float64")     # copie modifiable

    def prev(a):
        """Valeur du message precedent du meme navire (NaN au premier message)."""
        a = np.asarray(a, dtype="float64")
        out = np.full(n, np.nan)
        out[1:] = a[:-1]
        out[~same] = np.nan
        return out

    def flag(cond, valid=None):
        """Booleen -> 0/1 (float), NaN la ou l'information manque."""
        out = np.asarray(cond).astype("float64")
        if valid is not None:
            out[~np.asarray(valid)] = np.nan
        return out

    def changed(a):
        a = np.asarray(a, dtype="float64")
        p = prev(a)
        return flag(a != p, ~np.isnan(a) & ~np.isnan(p))

    ts, lat, lon = f64("ts"), f64("lat"), f64("lon")
    sog, cog = f64("sog"), f64("cog")
    hdg = f64("heading"); hdg[hdg == 511] = np.nan          # 511 = non disponible
    rot = f64("rot"); rot[rot == -128] = np.nan             # -128 = non disponible
    status = d["nav_status"].to_numpy()
    shore = f64("dist_shore_km")
    ok_sog = ~np.isnan(sog)

    # ecarts de temps et vitesse deduite des positions (noeuds)
    dt = ts - prev(ts)
    dist = np.full(n, np.nan)
    dist[1:] = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dist[~same] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        spd = dist / (dt / 3600.0) / KN

    # destination declaree -> position du port (NaN si destination absente de ports.csv)
    ports = pd.read_csv(ctx.raw("ports.csv")).set_index("port_id")
    dcats = d["destination"].cat.categories.astype(str)
    plat = np.append(ports["lat"].reindex(dcats).to_numpy(dtype="float64"), np.nan)
    plon = np.append(ports["lon"].reindex(dcats).to_numpy(dtype="float64"), np.nan)
    dcode = d["destination"].cat.codes.to_numpy()           # -1 -> derniere case (NaN)
    dlat, dlon = plat[dcode], plon[dcode]
    ddist = haversine_km(lat, lon, dlat, dlon)
    derr = np.abs(circ_diff(cog, bearing_deg(lat, lon, dlat, dlon)))
    derr[~(sog > 3)] = np.nan                               # cap fiable seulement si le navire avance

    with np.errstate(invalid="ignore"):
        hdg_cog = np.abs(circ_diff(hdg, cog))
        w = pd.DataFrame({
            "sid": sid, "ts": ts, "lat": lat, "lon": lon, "sog": sog,
            "slow": flag(sog < 1, ok_sog), "vslow": flag(sog < 0.5, ok_sog),
            "fast": flag(sog > 10, ok_sog),
            "dsog": np.abs(sog - prev(sog)),
            "dcog": np.abs(circ_diff(cog, prev(cog))),
            "rot_abs": np.abs(rot), "rot_na": flag(np.isnan(rot)), "hdg_na": flag(np.isnan(hdg)),
            "hdg_cog": hdg_cog,
            "hdg_cog_slow": np.where(sog < 3, hdg_cog, np.nan),   # cap ecarte de la route = derive
            "dt": dt, "dist": dist, "spd": spd,
            "jump": flag(spd > 60, ~np.isnan(spd)),               # saut de position impossible
            "spd_gap": np.where(dt < 1800, np.abs(spd - sog), np.nan),  # vitesse declaree vs deduite
            "st0": flag(status == 0), "st1": flag(status == 1), "st2": flag(status == 2),
            "st5": flag(status == 5), "st7": flag(status == 7), "st8": flag(status == 8),
            "st15": flag(status == 15),
            "still_underway": flag((status == 0) & (sog < 0.5), ok_sog),   # "en route" mais immobile
            "anch_moving": flag(np.isin(status, (1, 5)) & (sog > 1), ok_sog),  # "ancre/amarre" mais en mouvement
            "fish_fast": flag((status == 7) & (sog > 6), ok_sog),          # "peche" mais rapide
            "st_chg": changed(status), "dest_chg": changed(dcode),
            "dim_chg": np.fmax(changed(f64("dim_bow")), changed(f64("dim_stern"))),
            "firm_chg": changed(d["firmware"].cat.codes.to_numpy()),
            "class_chg": changed(f64("ais_class")),
            "dest_known": flag(~np.isnan(dlat)), "ddist": ddist, "derr": derr,
            "draught": f64("draught"),
            "sat": f64("receiver"), "rssi": f64("rssi"), "clsB": f64("ais_class"),
            "ant_len": f64("dim_bow") + f64("dim_stern"),
            "shore": shore, "near_shore": flag(shore < 20, ~np.isnan(shore)),
            "depth": f64("depth_m"),
            "sog_m_cur": sog - f64("current_speed"),
            "cog_cur": np.where(sog < 3, np.abs(circ_diff(cog, f64("current_dir"))), np.nan),
        })

    # trous de signal RELATIFS a la cadence propre de chaque navire
    med = w.groupby("sid")["dt"].transform("median").to_numpy()
    ok_dt = ~np.isnan(dt)
    w["gap_1h"] = flag(dt > 3600, ok_dt)
    w["big_gap"] = flag(dt > 5 * med, ok_dt & ~np.isnan(med))
    w["gap_rel"] = dt / med

    g = w.groupby("sid", sort=True)
    spec = {
        "n_msgs": ("sog", "size"), "ts_min": ("ts", "min"), "ts_max": ("ts", "max"),
        "sog_mean": ("sog", "mean"), "sog_std": ("sog", "std"), "sog_max": ("sog", "max"),
        "sog_med": ("sog", "median"),
        "slow_share": ("slow", "mean"), "vslow_share": ("vslow", "mean"),
        "fast_share": ("fast", "mean"),
        "dsog_mean": ("dsog", "mean"), "dcog_mean": ("dcog", "mean"), "dcog_std": ("dcog", "std"),
        "rot_abs_mean": ("rot_abs", "mean"), "rot_na_share": ("rot_na", "mean"),
        "hdg_na_share": ("hdg_na", "mean"),
        "hdg_cog_mean": ("hdg_cog", "mean"), "hdg_cog_slow_mean": ("hdg_cog_slow", "mean"),
        "gap_med_s": ("dt", "median"), "gap_max_s": ("dt", "max"),
        "gap_1h_share": ("gap_1h", "mean"), "big_gap_share": ("big_gap", "mean"),
        "n_big_gaps": ("big_gap", "sum"), "gap_rel_max": ("gap_rel", "max"),
        "path_km": ("dist", "sum"), "jump_share": ("jump", "mean"),
        "spd_max": ("spd", "max"), "spd_gap_mean": ("spd_gap", "mean"),
        "lat_min": ("lat", "min"), "lat_max": ("lat", "max"),
        "lon_min": ("lon", "min"), "lon_max": ("lon", "max"),
        "lat_first": ("lat", "first"), "lat_last": ("lat", "last"),
        "lon_first": ("lon", "first"), "lon_last": ("lon", "last"),
        "st0_share": ("st0", "mean"), "st1_share": ("st1", "mean"), "st2_share": ("st2", "mean"),
        "st5_share": ("st5", "mean"), "st7_share": ("st7", "mean"), "st8_share": ("st8", "mean"),
        "st15_share": ("st15", "mean"),
        "still_underway_share": ("still_underway", "mean"),
        "anch_moving_share": ("anch_moving", "mean"), "fish_fast_share": ("fish_fast", "mean"),
        "n_status_chg": ("st_chg", "sum"), "n_dest_chg": ("dest_chg", "sum"),
        "n_dim_chg": ("dim_chg", "sum"), "n_firm_chg": ("firm_chg", "sum"),
        "n_class_chg": ("class_chg", "sum"),
        "dest_known_share": ("dest_known", "mean"),
        "dest_dist_first": ("ddist", "first"), "dest_dist_last": ("ddist", "last"),
        "dest_dist_mean": ("ddist", "mean"), "dest_err_mean": ("derr", "mean"),
        "draught_mean": ("draught", "mean"), "draught_std": ("draught", "std"),
        "draught_min": ("draught", "min"), "draught_max": ("draught", "max"),
        "draught_first": ("draught", "first"), "draught_last": ("draught", "last"),
        "sat_share": ("sat", "mean"), "rssi_mean": ("rssi", "mean"), "rssi_std": ("rssi", "std"),
        "classB_share": ("clsB", "mean"), "ant_len": ("ant_len", "mean"),
        "shore_mean": ("shore", "mean"), "shore_min": ("shore", "min"),
        "shore_max": ("shore", "max"), "near_shore_share": ("near_shore", "mean"),
        "depth_mean": ("depth", "mean"), "depth_min": ("depth", "min"),
        "sog_minus_cur": ("sog_m_cur", "mean"), "cog_vs_cur_slow": ("cog_cur", "mean"),
    }
    feat = g.agg(**spec)
    feat["gap_p90_s"] = g["dt"].quantile(0.9)

    # features derivees
    feat["hours"] = (feat["ts_max"] - feat["ts_min"]) / 3600.0
    feat["msgs_per_hour"] = feat["n_msgs"] / feat["hours"].clip(lower=1 / 60)
    feat["gap_max_over_med"] = feat["gap_max_s"] / feat["gap_med_s"]
    feat["disp_km"] = haversine_km(feat["lat_first"], feat["lon_first"],
                                   feat["lat_last"], feat["lon_last"])
    feat["straightness"] = feat["disp_km"] / feat["path_km"].where(feat["path_km"] > 0)
    mid_lat = np.radians((feat["lat_min"] + feat["lat_max"]) / 2)
    feat["extent_km"] = np.hypot((feat["lat_max"] - feat["lat_min"]) * 111.0,
                                 (feat["lon_max"] - feat["lon_min"]) * 111.0 * np.cos(mid_lat))
    feat["dest_dist_change"] = feat["dest_dist_last"] - feat["dest_dist_first"]
    feat["draught_range"] = feat["draught_max"] - feat["draught_min"]
    feat["draught_change"] = feat["draught_last"] - feat["draught_first"]
    # on retire tout ce qui est coordonnee brute ou intermediaire
    feat = feat.drop(columns=["ts_min", "ts_max", "lat_min", "lat_max", "lon_min", "lon_max",
                              "lat_first", "lat_last", "lon_first", "lon_last"])
    feat.index = pd.Index(cats[feat.index.to_numpy()], name="ship_id")

    # registre : type, taille, tonnage, annee, numero OMI
    v = pd.read_csv(ctx.raw("vessels.csv")).set_index("ship_id").reindex(feat.index)
    feat["vessel_type"] = pd.Categorical(v["vessel_type"], categories=VESSEL_TYPES).codes.astype("int8")
    for c in ["length_m", "gross_tonnage", "year_built", "has_imo"]:
        feat[c] = v[c].to_numpy()

    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat.astype({c: "float32" for c in feat.columns if feat[c].dtype == "float64"})


def report_shift(ctx, top=15):
    """Compare les features entre train, non-etiquete et test :
    ecart standardise = (moyenne autre fichier - moyenne train) / ecart-type train."""
    tr = pd.read_parquet(ctx.s("features", "train.parquet"))
    res, nan_share = {}, {"train": tr.isna().mean()}
    for f in ("unlabelled", "test"):
        x = pd.read_parquet(ctx.s("features", f"{f}.parquet"))
        res[f] = (x.mean() - tr.mean()) / tr.std().replace(0, np.nan)
        nan_share[f] = x.isna().mean()
    r = pd.DataFrame(res)
    r = r.reindex(r["test"].abs().sort_values(ascending=False).index)
    print(f"\n[DECALAGE] {top} features les plus decalees (ecart standardise, test vs train) :")
    print(r.head(top).round(2).to_string())
    nans = pd.DataFrame(nan_share)
    nans = nans[(nans > 0.3).any(axis=1)]
    print("\n[NaN] features avec plus de 30 % de valeurs manquantes (part par fichier) :")
    print(nans.round(2).to_string() if len(nans) else "  aucune")


@step("features", lambda c: [c.s("features", f"{f}.parquet") for f in FILES])
def s_features(ctx):
    for f in FILES:
        out = ctx.s("features", f"{f}.parquet")
        if out.exists():
            continue
        pings = pd.read_parquet(ctx.s("clean", f"{f}.parquet"))
        X = build_features(pings, ctx)
        print(f"  {f}: {X.shape[0]:,} navires x {X.shape[1]} features")
        save_parquet(X, out)
        del pings, X
    report_shift(ctx)


# ---- 4.3 Tables annexes (zones protegees, licences, registre, escales) ------
def _day(ts):
    return (np.asarray(ts, dtype="int64") // 86400).astype("int64")


def _date_day(s):
    """Date texte (AAAA-MM-JJ ou ISO) -> numero de jour Unix."""
    t = pd.to_datetime(s, errors="coerce", format="mixed")
    # pandas 3 : la resolution (s, us, ns) depend du texte, donc on divise par un Timedelta
    return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)).to_numpy(dtype="float64")


def load_zones(ctx):
    """Polygones des zones protegees : liste de (zone_id, lat[], lon[])."""
    z = pd.read_csv(ctx.raw("protected_zones.csv")).sort_values(["zone_id", "vertex"])
    return [(k, g["lat"].to_numpy(float), g["lon"].to_numpy(float)) for k, g in z.groupby("zone_id")]


def points_in_polygon(lat, lon, plat, plon):
    """Ray casting vectorise (sans shapely) : True si le point est dans le polygone."""
    inside = np.zeros(len(lat), dtype=bool)
    n = len(plat)
    j = n - 1
    for i in range(n):
        yi, xi, yj, xj = plat[i], plon[i], plat[j], plon[j]
        cross = (yi > lat) != (yj > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= cross & (lon < xint)
        j = i
    return inside


def zone_features(lat, lon, zones):
    """Pour chaque message : dans une zone protegee ? et distance (km) au sommet de zone le plus proche."""
    inside = np.zeros(len(lat), dtype=bool)
    dmin = np.full(len(lat), 999.0)
    for _, plat, plon in zones:
        bb = ((lat > plat.min() - 1) & (lat < plat.max() + 1)
              & (lon > plon.min() - 1) & (lon < plon.max() + 1))
        idx = np.flatnonzero(bb)
        if len(idx) == 0:
            continue
        inside[idx] |= points_in_polygon(lat[idx], lon[idx], plat, plon)
        for k in range(0, len(idx), 200_000):          # par paquets pour la RAM
            ii = idx[k:k + 200_000]
            d = haversine_km(lat[ii, None], lon[ii, None], plat[None, :], plon[None, :]).min(axis=1)
            dmin[ii] = np.minimum(dmin[ii], d)
    dmin[inside] = 0.0
    return inside, dmin


def sector_index(ctx, lat, lon):
    """Indice du secteur de peche (lignes de sectors.csv), -1 hors grille."""
    s = pd.read_csv(ctx.raw("sectors.csv"))
    out = np.full(len(lat), -1, dtype="int32")
    for i, r in enumerate(s.itertuples()):
        m = (lat >= r.lat_min) & (lat < r.lat_max) & (lon >= r.lon_min) & (lon < r.lon_max)
        out[m] = i
    return out, s["sector_id"].to_numpy()


def build_tables(pings: pd.DataFrame, ctx: Ctx) -> pd.DataFrame:
    """Features issues des tables annexes, un navire par ligne (meme index que build_features)."""
    d = pings
    cats = np.asarray(d["ship_id"].cat.categories)
    sid = d["ship_id"].cat.codes.to_numpy()
    lat = np.array(d["lat"], dtype="float64"); lon = np.array(d["lon"], dtype="float64")
    sog = np.array(d["sog"], dtype="float64")
    ts = np.array(d["ts"], dtype="int64")
    st7 = d["nav_status"].to_numpy() == 7
    # "en peche probable" : statut peche OU vitesse de travail (0,5 a 5 noeuds)
    work = st7 | ((sog >= 0.5) & (sog <= 5))
    ships = pd.Index(cats, name="ship_id")
    feat = pd.DataFrame(index=ships)

    # -- zones protegees
    inside, dmin = zone_features(lat, lon, load_zones(ctx))
    w = pd.DataFrame({"sid": sid, "in": inside.astype("float32"), "dz": dmin.astype("float32"),
                      "in7": np.where(st7, inside, np.nan).astype("float32"),
                      "inw": np.where(work, inside, np.nan).astype("float32"),
                      "inslow": np.where((sog >= 0.5) & (sog <= 5), inside, np.nan).astype("float32")})
    g = w.groupby("sid")
    z = g.agg(mpa_share=("in", "mean"), mpa_n=("in", "sum"), mpa_dist_min=("dz", "min"),
              mpa_dist_mean=("dz", "mean"), mpa_fish_share=("in7", "mean"),
              mpa_work_share=("inw", "mean"), mpa_slow_share=("inslow", "mean"))
    z.index = cats[z.index.to_numpy()]
    feat = feat.join(z)

    # -- licences : secteur x jour x engin
    sec, sec_ids = sector_index(ctx, lat, lon)
    lic = pd.read_csv(ctx.raw("licences.csv"))
    lic = lic[lic["ship_id"].isin(cats)].copy()
    lic["sec"] = pd.Index(sec_ids).get_indexer(lic["sector_id"])
    lic["sid"] = pd.Index(cats).get_indexer(lic["ship_id"])
    lic["d0"] = _date_day(lic["valid_from"]); lic["d1"] = _date_day(lic["valid_to"])
    day = _day(ts)
    tmid = pd.Series(ts).groupby(sid).median()           # jour median de la trace
    # nombre de licences, engins, et validite au jour median (independamment du secteur)
    lic["mid"] = tmid.reindex(lic["sid"]).to_numpy() / 86400
    lic["valid_mid"] = ((lic["d0"] <= lic["mid"]) & (lic["mid"] <= lic["d1"])).astype(float)
    gl = lic.groupby("sid")
    L = pd.DataFrame({
        "lic_n": gl.size(), "lic_valid_n": gl["valid_mid"].sum(),
        "lic_trawl": gl["gear"].apply(lambda s: (s == "trawl").sum()),
        "lic_longline": gl["gear"].apply(lambda s: (s == "longline").sum()),
        "lic_purse": gl["gear"].apply(lambda s: (s == "purse_seine").sum()),
        "lic_days_left_min": gl.apply(lambda x: (x["d1"] - x["mid"]).min(), include_groups=False),
        "lic_days_since_start_min": gl.apply(lambda x: (x["mid"] - x["d0"]).min(), include_groups=False),
    })
    L.index = cats[L.index.to_numpy()]
    feat = feat.join(L)
    feat[["lic_n", "lic_valid_n", "lic_trawl", "lic_longline", "lic_purse"]] = \
        feat[["lic_n", "lic_valid_n", "lic_trawl", "lic_longline", "lic_purse"]].fillna(0)

    # messages "au travail" regroupes par (navire, secteur, jour) puis confrontes aux licences
    m = work & (sec >= 0)
    a = (pd.DataFrame({"sid": sid[m], "sec": sec[m], "day": day[m], "st7": st7[m].astype(int)})
           .groupby(["sid", "sec", "day"]).agg(n=("st7", "size"), n7=("st7", "sum")).reset_index())
    j = a.merge(lic[["sid", "sec", "gear", "d0", "d1"]], on=["sid", "sec"], how="left")
    j["has_sec"] = j["gear"].notna()
    j["valid"] = j["has_sec"] & (j["d0"] <= j["day"]) & (j["day"] <= j["d1"])
    for gname, col in (("trawl", "v_trawl"), ("longline", "v_long"), ("purse_seine", "v_purse")):
        j[col] = j["valid"] & (j["gear"] == gname)
    k = j.groupby(["sid", "sec", "day"]).agg(n=("n", "first"), n7=("n7", "first"),
                                             has_sec=("has_sec", "max"), valid=("valid", "max"),
                                             v_trawl=("v_trawl", "max"), v_long=("v_long", "max"),
                                             v_purse=("v_purse", "max")).reset_index()
    tot = k.groupby("sid")["n"].sum()
    tot7 = k.groupby("sid")["n7"].sum()
    out = pd.DataFrame({"lic_work_msgs": tot})
    for c in ("has_sec", "valid", "v_trawl", "v_long", "v_purse"):
        out[f"lic_{c}_share"] = (k["n"] * k[c]).groupby(k["sid"]).sum() / tot
        out[f"lic_{c}_share7"] = (k["n7"] * k[c]).groupby(k["sid"]).sum() / tot7.where(tot7 > 0)
    out["lic_nosec_share"] = 1 - out["lic_has_sec_share"]
    out["lic_expired_share"] = out["lic_has_sec_share"] - out["lic_valid_share"]
    out["n_sectors"] = k.groupby("sid")["sec"].nunique()
    out.index = cats[out.index.to_numpy()]
    feat = feat.join(out)
    feat["lic_work_msgs"] = feat["lic_work_msgs"].fillna(0)

    # -- registre : pavillon, armateur, historique des changements
    v = pd.read_csv(ctx.raw("vessels.csv"))
    flags = sorted(v["flag"].astype(str).unique())
    v["owner_n"] = v.groupby("owner_id")["ship_id"].transform("size")
    for t in ("tanker", "cargo", "fishing", "reefer", "bunker"):
        v[f"owner_{t}_share"] = (v["vessel_type"] == t).groupby(v["owner_id"]).transform("mean")
    rh = pd.read_csv(ctx.raw("registry_history.csv"))
    rh["dd"] = _date_day(rh["date"])
    rh_n = rh.groupby("ship_id").size()
    v["rh_n"] = v["ship_id"].map(rh_n).fillna(0)
    v["owner_rh_mean"] = v.groupby("owner_id")["rh_n"].transform("mean")
    v["owner_ships_with_rh"] = (v["rh_n"] > 0).groupby(v["owner_id"]).transform("mean")
    vv = v.set_index("ship_id").reindex(ships)
    feat["flag"] = pd.Categorical(vv["flag"].astype(str), categories=flags).codes.astype("int16")
    for c in ["owner_n", "owner_tanker_share", "owner_cargo_share", "owner_fishing_share",
              "owner_reefer_share", "owner_bunker_share", "owner_rh_mean", "owner_ships_with_rh"]:
        feat[c] = vv[c].to_numpy()

    rh = rh[rh["ship_id"].isin(cats)].copy()
    rh["mid"] = tmid.reindex(pd.Index(cats).get_indexer(rh["ship_id"])).to_numpy() / 86400
    rh["age"] = rh["mid"] - rh["dd"]                       # jours entre le changement et la trace
    gr = rh.groupby("ship_id")
    R = pd.DataFrame({
        "rh_flag_n": gr["field"].apply(lambda s: (s == "flag").sum()),
        "rh_name_n": gr["field"].apply(lambda s: (s == "name").sum()),
        "rh_last_days": gr["age"].min(),
        "rh_n_365": gr["age"].apply(lambda s: ((s >= 0) & (s <= 365)).sum()),
        "rh_n_flags": gr.apply(lambda x: pd.unique(pd.concat([x.loc[x.field == "flag", "old_value"],
                                                             x.loc[x.field == "flag", "new_value"]])).size,
                               include_groups=False),
    })
    feat = feat.join(R)
    for c in ["rh_flag_n", "rh_name_n", "rh_n_365", "rh_n_flags"]:
        feat[c] = feat[c].fillna(0)

    # -- escales des 90 jours precedents
    pc = pd.read_csv(ctx.raw("port_calls.csv"))
    pc = pc[pc["ship_id"].isin(cats)].copy()
    ports = pd.read_csv(ctx.raw("ports.csv")).set_index("port_id")
    pc["kind"] = ports["kind"].reindex(pc["port_id"]).to_numpy()
    a0 = pd.to_datetime(pc["arrival"], format="mixed"); a1 = pd.to_datetime(pc["departure"], format="mixed")
    pc["stay_h"] = (a1 - a0) / pd.Timedelta(hours=1)
    pc["dep"] = (a1 - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    t0 = pd.Series(ts).groupby(sid).min()
    pc["t0"] = t0.reindex(pd.Index(cats).get_indexer(pc["ship_id"])).to_numpy()
    pc["since_h"] = (pc["t0"] - pc["dep"]) / 3600
    gp = pc.groupby("ship_id")
    P = pd.DataFrame({
        "pc_n": gp.size(), "pc_ports": gp["port_id"].nunique(),
        "pc_stay_mean_h": gp["stay_h"].mean(), "pc_stay_max_h": gp["stay_h"].max(),
        "pc_since_last_h": gp["since_h"].min(),
        "pc_fishing": gp["kind"].apply(lambda s: (s == "fishing").sum()),
        "pc_commercial": gp["kind"].apply(lambda s: (s == "commercial").sum()),
        "pc_anchorage": gp["kind"].apply(lambda s: (s == "offshore_anchorage").sum()),
    })
    feat = feat.join(P)
    for c in ["pc_n", "pc_ports", "pc_fishing", "pc_commercial", "pc_anchorage"]:
        feat[c] = feat[c].fillna(0)

    feat = feat.replace([np.inf, -np.inf], np.nan)
    feat.index.name = "ship_id"
    return feat.astype({c: "float32" for c in feat.columns if feat[c].dtype == "float64"})


# Les comptes de navires "a moins de 5 km" dependent de la densite du trafic (plus forte dans le
# groupe non etiquete + test) : on ne garde que ce qui concerne les navires a moins de 1 km.
# ---- 4.4 Features multi-navires (navires proches au meme moment) -----------
# train seul d'un cote ; non-etiquete + test ensemble de l'autre (meme mer, meme periode :
# le partenaire d'un navire du test peut etre dans le fichier non etiquete).
MULTI_GROUPS = {"train": ["train"], "bob": ["unlabelled", "test"]}


def resample_tracks(pings, step_s, max_gap_s):
    """Positions interpolees toutes les step_s secondes entre deux messages
    consecutifs du meme navire (si l'ecart est < max_gap_s). Tout est vectorise."""
    sid = pings["sid"].to_numpy()
    ts = pings["ts"].to_numpy(dtype="int64")
    lat = pings["lat"].to_numpy(dtype="float64"); lon = pings["lon"].to_numpy(dtype="float64")
    sog = pings["sog"].to_numpy(dtype="float64")
    b = ts // step_s
    same = np.zeros(len(ts), dtype=bool); same[1:] = sid[1:] == sid[:-1]
    # point de grille au premier message de chaque navire + entre messages consecutifs
    ok = same.copy(); ok[1:] &= (ts[1:] - ts[:-1]) <= max_gap_s
    i1 = np.flatnonzero(ok); i0 = i1 - 1
    cnt = (b[i1] - b[i0]).astype("int64")                  # nb de points de grille dans ]t0, t1]
    keep = cnt > 0
    i0, i1, cnt = i0[keep], i1[keep], cnt[keep]
    rep0 = np.repeat(i0, cnt); rep1 = np.repeat(i1, cnt)
    offs = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + 1
    gb = b[rep0] + offs
    tg = gb * step_s
    f = (tg - ts[rep0]) / np.maximum(ts[rep1] - ts[rep0], 1)
    out = pd.DataFrame({
        "sid": sid[rep0].astype("int32"), "b": gb.astype("int64"),
        "lat": lat[rep0] + f * (lat[rep1] - lat[rep0]),
        "lon": lon[rep0] + f * (lon[rep1] - lon[rep0]),
        "sog": (sog[rep0] + f * (sog[rep1] - sog[rep0])).astype("float32"),
    })
    return out.drop_duplicates(["sid", "b"])


def find_encounters(r, cell_deg, radius_km):
    """Paires (a, b, case de temps) a moins de radius_km : grille spatiale + memes cases de temps.
    On joint chaque point aux 9 cases voisines (radius_km doit etre < taille de case)."""
    cy = np.floor(r["lat"].to_numpy() / cell_deg).astype("int64")
    cx = np.floor(r["lon"].to_numpy() / cell_deg).astype("int64")
    W = 1 << 16
    base = (r["b"].to_numpy() * W + (cy + 2000)) * W + (cx + 2000)
    left = pd.DataFrame({"k": base, "i": np.arange(len(r), dtype="int64")})
    pairs = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            right = pd.DataFrame({"k": base + dy * W + dx, "j": np.arange(len(r), dtype="int64")})
            m = left.merge(right, on="k")
            m = m[m["i"] != m["j"]]
            pairs.append(m[["i", "j"]].to_numpy())
    p = np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype="int64")
    lat = r["lat"].to_numpy(); lon = r["lon"].to_numpy()
    d = haversine_km(lat[p[:, 0]], lon[p[:, 0]], lat[p[:, 1]], lon[p[:, 1]])
    k = d < radius_km
    p, d = p[k], d[k]
    sid = r["sid"].to_numpy(); sog = r["sog"].to_numpy()
    return pd.DataFrame({"a": sid[p[:, 0]], "o": sid[p[:, 1]], "b": r["b"].to_numpy()[p[:, 0]],
                         "d": d.astype("float32"), "sa": sog[p[:, 0]], "so": sog[p[:, 1]]})


def build_multi(pings, ctx):
    """Features de rencontre par navire pour un groupe de fichiers (meme mer)."""
    cfg = ctx.cfg
    step_s = cfg.get("multi_step_s", 600)
    close_km = cfg.get("multi_close_km", 1.0)
    near_km = cfg.get("multi_near_km", 5.0)
    cats = np.asarray(pings["ship_id"].cat.categories)
    p = pd.DataFrame({"sid": pings["ship_id"].cat.codes.to_numpy(), "ts": pings["ts"].to_numpy(),
                      "lat": pings["lat"].to_numpy(), "lon": pings["lon"].to_numpy(),
                      "sog": pings["sog"].to_numpy()})
    r = resample_tracks(p, step_s, cfg.get("multi_max_gap_s", 7200))
    n_pts = r.groupby("sid").size()
    # cellule ~ near_km : 1 degre ~ 111 km
    e = find_encounters(r, cell_deg=max(near_km / 111.0 * 1.05, 0.01), radius_km=near_km)
    print(f"    {len(r):,} points interpoles, {len(e):,} paires a moins de {near_km} km")
    del r
    ships = pd.Index(np.arange(len(cats)), name="sid")
    F = pd.DataFrame(index=ships)
    F["mc_pts"] = n_pts.reindex(ships).fillna(0)
    e["close"] = e["d"] < close_km
    # par point de grille : un autre navire proche ?
    pt = e.groupby(["a", "b"]).agg(dmin=("d", "min"), close=("close", "max"), n_near=("o", "size"))
    ga = pt.groupby(level="a")
    F["mc_close_steps"] = ga["close"].sum()
    F["mc_dmin"] = ga["dmin"].min()
    # par paire de navires
    pr = e.groupby(["a", "o"]).agg(n=("b", "size"), nc=("close", "sum"), dmin=("d", "min"),
                                   dmean=("d", "mean"), b0=("b", "min"), b1=("b", "max"))
    prc = pr[pr["nc"] > 0]
    F["mc_partners_close"] = prc.groupby(level="a").size()
    # partenaire principal : le plus de pas de temps a moins de close_km
    top = prc.sort_values("nc", ascending=False).reset_index().drop_duplicates("a").set_index("a")
    F["mc_top_steps"] = top["nc"]
    F["mc_top_hours"] = top["nc"] * step_s / 3600
    F["mc_top_span_h"] = (top["b1"] - top["b0"] + 1) * step_s / 3600
    F["mc_top_dmean"] = top["dmean"]
    ec = e[e["close"]]
    ec = ec.merge(top[["o"]].reset_index(), on=["a", "o"])   # messages proches avec le partenaire principal
    gc = ec.groupby("a")
    F["mc_top_sog_self"] = gc["sa"].mean()
    F["mc_top_sog_other"] = gc["so"].mean()
    F["mc_top_dsog"] = (ec["sa"] - ec["so"]).abs().groupby(ec["a"]).mean()
    F["mc_top_both_slow"] = ((ec["sa"] < 1) & (ec["so"] < 1)).groupby(ec["a"]).mean()
    F["mc_top_both_moving"] = ((ec["sa"] > 2) & (ec["so"] > 2)).groupby(ec["a"]).mean()
    # le partenaire principal : type, longueur, part de son temps passe avec nous
    v = pd.read_csv(ctx.raw("vessels.csv")).set_index("ship_id")
    o_ids = cats[top["o"].to_numpy()]
    F.loc[top.index, "mc_top_type"] = pd.Categorical(v["vessel_type"].reindex(o_ids),
                                                     categories=VESSEL_TYPES).codes
    F.loc[top.index, "mc_top_len"] = v["length_m"].reindex(o_ids).to_numpy()
    F.loc[top.index, "mc_top_share_other"] = (top["nc"] / n_pts.reindex(top["o"]).to_numpy()).to_numpy()
    F["mc_close_share"] = F["mc_close_steps"] / F["mc_pts"].where(F["mc_pts"] > 0)
    F["mc_top_share_self"] = F["mc_top_steps"] / F["mc_pts"].where(F["mc_pts"] > 0)
    for c in ["mc_close_steps", "mc_partners_close",
              "mc_top_steps", "mc_top_hours"]:
        F[c] = F[c].fillna(0)
    F.index = pd.Index(cats, name="ship_id")
    # partenaire principal de chaque navire (pour les groupes de CV et l'etape stack)
    partners = pd.DataFrame({"partner": cats[top["o"].to_numpy()],
                             "steps": top["nc"].to_numpy().astype("int32")},
                            index=pd.Index(cats[top.index.to_numpy()], name="ship_id"))
    return F.astype("float32"), partners


def multi_tag(cfg):
    return sub_hash([cfg["multi_step_s"], cfg["multi_close_km"], cfg["multi_near_km"],
                     cfg["multi_max_gap_s"]])


# ---- 4.5 Features de trajectoire + copies du train "facon golfe du Bengale" ------
# Decalage de mer mesure sur les messages : le test a 30 % de messages en moins par navire
# (117 contre 166), des ecarts medians de 830 s contre 710 s et 5 % d'ecarts de plus d'1 h
# contre 0,7 %. On fabrique des copies du train avec ces memes trous (augmentation) : le modele
# apprend sur des traces qui ressemblent au test, et la validation se fait sur une copie a part.
def build_extra(pings: pd.DataFrame) -> pd.DataFrame:
    """Motifs de trajectoire : allers-retours (campagne scientifique en 'tondeuse'),
    demi-tours, regularite des segments droits, vitesse pendant les segments."""
    d = pings
    cats = np.asarray(d["ship_id"].cat.categories)
    sid = d["ship_id"].cat.codes.to_numpy()
    sog = np.array(d["sog"], dtype="float64"); cog = np.array(d["cog"], dtype="float64")
    ts = np.array(d["ts"], dtype="float64")
    mv = sog > 2
    th = np.radians(cog)
    w = pd.DataFrame({"sid": sid,
                      "c1": np.where(mv, np.cos(th), np.nan), "s1": np.where(mv, np.sin(th), np.nan),
                      "c2": np.where(mv, np.cos(2 * th), np.nan), "s2": np.where(mv, np.sin(2 * th), np.nan),
                      "mv": mv.astype(float)})
    # demi-tour : cap qui change de plus de 150 degres en 3 messages (meme navire)
    n = len(d)
    lag = 3
    same = np.zeros(n, dtype=bool); same[lag:] = sid[lag:] == sid[:-lag]
    dc = np.full(n, np.nan)
    dc[lag:] = np.abs((cog[lag:] - cog[:-lag] + 180) % 360 - 180)
    dc[~same] = np.nan
    ok = same & mv & np.r_[np.zeros(lag, bool), mv[:-lag]]
    ut = np.where(ok, (dc > 150).astype(float), np.nan)
    ut_ev = ut.copy(); ut_ev[np.isnan(ut_ev)] = 0
    # un evenement = debut d'une serie de demi-tours
    start = (ut_ev == 1) & ~np.r_[False, (ut_ev[:-1] == 1) & (sid[1:] == sid[:-1])]
    w["ut"] = ut; w["ut_start"] = start.astype(float)
    w["sog_mv"] = np.where(mv, sog, np.nan)
    # profil de vitesse : parts par tranche, changements de regime, autocorrelation
    edges = [0.5, 2, 3.5, 5, 7, 10]
    bins = np.digitize(np.nan_to_num(sog, nan=-1), edges)
    for b in range(len(edges) + 1):
        w[f"sogbin{b}"] = (bins == b).astype(float)
    s1 = np.zeros(n, dtype=bool); s1[1:] = sid[1:] == sid[:-1]
    prevb = np.r_[-1, bins[:-1]]
    w["regime_chg"] = np.where(s1, (bins != prevb).astype(float), np.nan)
    prevs = np.r_[np.nan, sog[:-1]]; prevs[~s1] = np.nan
    w["sog_x"] = sog; w["sog_p"] = prevs
    g = w.groupby("sid", sort=True)
    F = pd.DataFrame(index=pd.RangeIndex(len(cats)))
    m = g[["c1", "s1", "c2", "s2"]].mean()
    F["axial_R2"] = np.hypot(m["c2"], m["s2"])           # cap concentre sur un axe (allers-retours)
    F["polar_R1"] = np.hypot(m["c1"], m["s1"])           # cap concentre dans un sens
    F["axial_minus_polar"] = F["axial_R2"] - F["polar_R1"]
    F["uturn_share"] = g["ut"].mean()
    F["n_uturns"] = g["ut_start"].sum()
    F["sog_mv_std"] = g["sog_mv"].std()
    F["sog_mv_cv"] = F["sog_mv_std"] / g["sog_mv"].mean()
    F["moving_share"] = g["mv"].mean()
    for b in range(len(edges) + 1):
        F[f"sogbin{b}_share"] = g[f"sogbin{b}"].mean()
    F["regime_chg_share"] = g["regime_chg"].mean()
    q = g["sog_x"].quantile([0.1, 0.25, 0.75, 0.9]).unstack()
    for qq, nm in zip([0.1, 0.25, 0.75, 0.9], ["sog_p10", "sog_p25", "sog_p75", "sog_p90"]):
        F[nm] = q[qq]
    F["sog_iqr"] = F["sog_p75"] - F["sog_p25"]
    cc = w[["sid", "sog_x", "sog_p"]].dropna()
    F["sog_autocorr"] = cc.groupby("sid").apply(lambda x: x["sog_x"].corr(x["sog_p"]), include_groups=False)
    # regularite des intervalles entre demi-tours (heures)
    ev = pd.DataFrame({"sid": sid[start], "t": ts[start]})
    ev["dt"] = ev.groupby("sid")["t"].diff() / 3600
    ge = ev.groupby("sid")["dt"]
    F["uturn_gap_med_h"] = ge.median()
    F["uturn_gap_cv"] = ge.std() / ge.mean()
    hours = (g["sid"].size() * 0 + (pd.Series(ts).groupby(sid).max() - pd.Series(ts).groupby(sid).min()) / 3600)
    F["uturns_per_h"] = F["n_uturns"] / hours.clip(lower=1)
    F.index = pd.Index(cats[F.index.to_numpy()], name="ship_id")
    return F.astype("float32")


def thin_pings(d, seed, keep_p=0.85, n_out=5.5, gmin=3600, gmax=7000):
    """Copie 'facon golfe du Bengale' : on retire des messages au hasard et on cree des coupures
    de 1 a 2,5 h (comme les trous de reception du test). Deterministe (seed)."""
    rng = np.random.default_rng(seed)
    sid = d["ship_id"].cat.codes.to_numpy(); ts = d["ts"].to_numpy()
    ns = sid.max() + 1
    t0 = np.full(ns, np.iinfo(np.int64).max); np.minimum.at(t0, sid, ts)
    t1 = np.zeros(ns, dtype=np.int64); np.maximum.at(t1, sid, ts)
    keep = rng.random(len(ts)) < keep_p
    k = rng.poisson(n_out, ns)
    for j in range(k.max()):
        st = t0 + rng.random(ns) * (t1 - t0)
        ln = rng.uniform(gmin, gmax, ns)
        act = k > j
        s, e = st[sid], (st + ln)[sid]
        keep &= ~(act[sid] & (ts >= s) & (ts < e))
    # au moins 2 messages par navire
    first = np.r_[True, sid[1:] != sid[:-1]]; last = np.r_[sid[1:] != sid[:-1], True]
    keep |= first | last
    return d[keep].reset_index(drop=True)



def _extra_outputs(c):
    if not c.cfg.get("use_extra") or c.cfg.get("blend_of"):
        return []
    return [c.s("extra", f"{f}.parquet") for f in FILES]


@step("extra", _extra_outputs)
def s_extra(ctx):
    for f in FILES:
        out = ctx.s("extra", f"{f}.parquet")
        if not out.exists():
            p = pd.read_parquet(ctx.s("clean", f"{f}.parquet"), columns=["ship_id", "ts", "sog", "cog"])
            save_parquet(build_extra(p), out)


def aug_tag(cfg):
    return sub_hash([cfg["aug_keep_p"], cfg["aug_n_out"], cfg["aug_gap"]])


def _aug_outputs(c):
    n = c.cfg.get("aug_copies", 0)
    if not n or c.cfg.get("blend_of"):
        return []
    t = aug_tag(c.cfg)
    return [c.s("aug", f"train_aug{k}_{t}.parquet") for k in range(n + 1)]   # +1 = copie de validation


@step("aug", _aug_outputs)
def s_aug(ctx):
    cfg = ctx.cfg
    t = aug_tag(cfg)
    p = None
    for k in range(cfg["aug_copies"] + 1):
        out = ctx.s("aug", f"train_aug{k}_{t}.parquet")
        if out.exists():
            continue
        if p is None:
            p = pd.read_parquet(ctx.s("clean", "train.parquet"))
        g0, g1 = cfg["aug_gap"]
        q = thin_pings(p, 1000 + k, cfg["aug_keep_p"], cfg["aug_n_out"], g0, g1)
        X = build_features(q, ctx).join(build_extra(q[["ship_id", "ts", "sog", "cog"]]))
        print(f"  copie {k} : {len(q) / len(p):.0%} des messages gardes")
        save_parquet(X, out)


def _tables_outputs(c):
    return [c.s("tables", f"{f}.parquet") for f in FILES] if c.cfg["use_tables"] and not c.cfg.get("blend_of") else []


@step("tables", _tables_outputs)
def s_tables(ctx):
    for f in FILES:
        out = ctx.s("tables", f"{f}.parquet")
        if out.exists():
            continue
        cols = ["ship_id", "ts", "lat", "lon", "sog", "nav_status"]
        pings = pd.read_parquet(ctx.s("clean", f"{f}.parquet"), columns=cols)
        X = build_tables(pings, ctx)
        print(f"  {f}: {X.shape[0]:,} navires x {X.shape[1]} features (tables annexes)")
        save_parquet(X, out)
        del pings, X


def _multi_outputs(c):
    # toujours calcule (rapide) : les paires de navires servent aussi aux groupes de CV
    if c.cfg.get("blend_of"):
        return []
    tag = multi_tag(c.cfg)
    return ([c.s("multi", f"{f}_{tag}.parquet") for f in FILES]
            + [c.s("multi", f"partners_{g}_{tag}.parquet") for g in MULTI_GROUPS])


@step("multi", _multi_outputs)
def s_multi(ctx):
    tag = multi_tag(ctx.cfg)
    for g, files in MULTI_GROUPS.items():
        if all(ctx.s("multi", f"{f}_{tag}.parquet").exists() for f in files) \
                and ctx.s("multi", f"partners_{g}_{tag}.parquet").exists():
            continue
        cols = ["ship_id", "ts", "lat", "lon", "sog"]
        parts = [pd.read_parquet(ctx.s("clean", f"{f}.parquet"), columns=cols) for f in files]
        p = pd.concat(parts, ignore_index=True)
        p["ship_id"] = p["ship_id"].astype(str).astype("category")
        p = p.sort_values(["ship_id", "ts"], kind="stable").reset_index(drop=True)
        F, partners = build_multi(p, ctx)
        print(f"  {g}: {F.shape[0]:,} navires x {F.shape[1]} features (rencontres)")
        save_parquet(partners, ctx.s("multi", f"partners_{g}_{tag}.parquet"))
        for f, part in zip(files, parts):
            ids = part["ship_id"].astype(str).unique()
            save_parquet(F.loc[np.sort(ids)], ctx.s("multi", f"{f}_{tag}.parquet"))
        del p, parts, F


# --------------------------------------------------------------------------
# 5. MATRICES D'APPRENTISSAGE
# --------------------------------------------------------------------------
# Les plus decalees au rapport de decalage (trous de signal relatifs) : retirees avec "COUVERTURE"
FEATURES_COUVERTURE_PLUS = FEATURES_COUVERTURE + ["n_big_gaps", "big_gap_share", "gap_rel_max",
                                                  "gap_max_over_med"]
CAT_FEATURES = ["vessel_type", "flag", "mc_top_type"]
# Rencontres qui dependent du nombre de navires du lot : le golfe (non etiquete + test = 40 000
# navires) est 1,6 fois plus dense que le train (25 000), donc 53 % des navires y ont un voisin
# proche contre 28 % au train, sans lien avec leur comportement.
FEATURES_DENSITE = ["mc_dmin", "mc_partners_close", "mc_close_steps", "mc_close_share", "mc_pts"]
# Reception : part satellite (0.63 -> 0.68) et rssi dependent des recepteurs de chaque mer ;
# lic_work_msgs est un nombre de messages (moins de messages au golfe) non recalcule par l'aminci.
# Au train ils separent longlining et trawling, au test ils poussent les peches vers longlining.
FEATURES_RECEPTION = ["sat_share", "rssi_mean", "rssi_std", "lic_work_msgs"]


def round_sig(X, digits=5):
    """Arrondi a 5 chiffres significatifs : efface les ecarts de calcul (1e-7) entre machines,
    processeurs et versions de bibliotheques ; sans effet sur la qualite du modele."""
    a = X.to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.floor(np.log10(np.abs(a)))
        e = np.where(np.isfinite(e), e, 0.0)
        sc = 10.0 ** (digits - 1 - e)
        r = np.where(np.isfinite(a), np.round(a * sc) / sc, a)
    return pd.DataFrame(r.astype("float32"), index=X.index, columns=X.columns)


def load_matrices(ctx):
    """X_train, X_unlabelled, X_test (memes colonnes), y (codes 0..17), ids."""
    cfg = ctx.cfg
    out = {}
    for f in FILES:
        X = pd.read_parquet(ctx.s("features", f"{f}.parquet"))
        if cfg["use_tables"]:
            X = X.join(pd.read_parquet(ctx.s("tables", f"{f}.parquet")))
        if cfg["use_multi"]:
            tag = multi_tag(cfg)
            X = X.join(pd.read_parquet(ctx.s("multi", f"{f}_{tag}.parquet")))
        if cfg.get("use_extra"):
            X = X.join(pd.read_parquet(ctx.s("extra", f"{f}.parquet")))
        if cfg.get("loc_feats"):
            X = X.join(pd.read_parquet(ctx.s("searel", f"loc_{f}.parquet")))
        out[f] = X
    drop = cfg["drop_features"]
    if drop == "COUVERTURE":
        drop = FEATURES_COUVERTURE_PLUS
    elif drop == "COUVERTURE+DENSITE":
        drop = FEATURES_COUVERTURE_PLUS + FEATURES_DENSITE
    elif drop == "COUVERTURE+DENSITE+RECEPTION":
        drop = FEATURES_COUVERTURE_PLUS + FEATURES_DENSITE + FEATURES_RECEPTION
    cols = [c for c in out["train"].columns if c not in set(drop)]
    for f in FILES:
        out[f] = round_sig(out[f].reindex(columns=cols).astype("float64"))
    lab = pd.read_csv(ctx.raw("train_labels.csv")).set_index("ship_id")["label"]
    lab = lab.reindex(out["train"].index)
    if lab.isna().any():
        sys.exit(f"{lab.isna().sum()} navires du train sans etiquette")
    y = pd.Categorical(lab, categories=CLASSES).codes.astype(int)
    if (y < 0).any():
        sys.exit("Etiquette inconnue dans train_labels.csv")
    if cfg.get("domain_scale"):
        ref = aug_frames(ctx, out["train"])[1] if cfg.get("aug_copies") else out["train"]
        sc = domain_scales(ref, out["unlabelled"])
        cs = list(sc)
        for f in ("unlabelled", "test"):
            if cs:
                out[f][cs] = round_sig(out[f][cs] / pd.Series(sc))
        if cfg.get("speed_scale"):
            ss = speed_scales(ref, out["unlabelled"], fishing=cfg["speed_scale"] in (2, 3),
                              ships=cfg["speed_scale"] != 3)
            for f in ("unlabelled", "test"):
                X = out[f]
                fac = np.ones(len(X))
                for t, r in ss.items():
                    lo, hi = SPEED_BANDS[VESSEL_TYPES[t]]
                    sm = X["sog_med"].to_numpy()
                    fac[(X["vessel_type"].to_numpy() == t) & (sm > lo * r) & (sm < hi * r)] = 1 / r
                cs = [c for c in SPEED_COLS if c in X.columns]
                X[cs] = round_sig(X[cs].mul(fac, axis=0))
            print("  vitesses des navires en route remises a l'echelle :",
                  ", ".join(f"{VESSEL_TYPES[t]} x{1 / r:.3f}" for t, r in ss.items()))
        if cfg.get("type_scale"):
            ref2 = ref.copy()
            ts = type_scales(ref2, out["unlabelled"])
            for f in ("unlabelled", "test"):
                X = out[f]
                for (t, c), r in ts.items():
                    m = X["vessel_type"].to_numpy() == t
                    X.loc[m, c] = round_sig(X.loc[m, [c]] / r)[c]
            print("  rapports par type remis a l'echelle :",
                  ", ".join(f"{VESSEL_TYPES[t]}:{c} x{1 / r:.3f}" for (t, c), r in ts.items()))
        if cfg.get("quantile_map", 0) > 0:
            st = bool(cfg.get("quantile_map_state"))
            qm = quantile_maps(ref, out["unlabelled"], cfg["quantile_map"], state=st)
            for f in ("unlabelled", "test"):
                X = out[f]
                vt = qmap_groups(X, st)
                for (t, c), (gb, ga) in qm.items():
                    m = vt == t
                    x = X.loc[m, c].to_numpy(dtype="float64")
                    ok = ~np.isnan(x)
                    x[ok] = np.interp(x[ok], gb, ga)
                    X.loc[m, c] = x.astype(X[c].dtype)
                out[f] = round_sig(X)
            if not getattr(ctx, "_qmap_shown", False):
                ctx._qmap_shown = True
                print(f"  recalage par quantiles : {len(qm)} couples (type, feature), ex. "
                      + ", ".join(f"{t}:{c}" for t, c in list(qm)[:12]))
        if not getattr(ctx, "_dscale_shown", False):
            ctx._dscale_shown = True
            print("  mise a l'echelle golfe du Bengale -> mer d'Arabie :",
                  ", ".join(f"{c} x{1 / r:.3f}" for c, r in sc.items()))
    if cfg.get("sea_rank"):
        add_sea_ranks(ctx, out)
    return out["train"], out["unlabelled"], out["test"], y


SR_SHIFT = 0.03     # feature retenue si |AUC univariee train vs golfe - 0.5| > SR_SHIFT
SR_MIN_GROUP = 200  # groupe (mer x type) plus petit : rang sur la mer entiere


def sea_rank_frame(X, cols, by_type=True):
    """Rang centile (0-1) de chaque feature DANS le lot X (une mer), par type de navire ;
    les petits groupes sont classes contre toute la mer. NaN conserves."""
    vt = X["vessel_type"].to_numpy()
    R_all = X[cols].rank(pct=True, method="min")
    R = R_all.copy()
    for t in (np.unique(vt[~pd.isna(vt)]) if by_type else []):
        m = vt == t
        if m.sum() >= SR_MIN_GROUP:
            R.loc[m] = X.loc[m, cols].rank(pct=True, method="min").to_numpy()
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
    bt = ctx.cfg["sea_rank"] != 3
    if not bt:
        cols = [c for c in cols if c not in SR_INTERNAL_RATIOS]
    ctx._sr_cols = cols
    out["train"] = out["train"].join(sea_rank_frame(out["train"], cols, bt))
    bay = pd.concat([out["unlabelled"], out["test"]])          # golfe = non etiquete + test
    Rb = sea_rank_frame(bay, cols, bt)
    out["unlabelled"] = out["unlabelled"].join(Rb.iloc[:len(out["unlabelled"])])
    out["test"] = out["test"].join(Rb.iloc[len(out["unlabelled"]):])
    if ctx.cfg["sea_rank"] in (2, 3):
        for f in out:
            out[f] = out[f].drop(columns=cols)
    if ctx.cfg["sea_rank"] == 3:
        drop = adv_prune(ctx, out)
        for f in out:
            out[f] = out[f].drop(columns=drop)
    if not getattr(ctx, "_sr_shown", False):
        ctx._sr_shown = True
        print(f"  rangs par mer x type : {len(cols)} features ({', '.join(cols)})")


SR_INTERNAL_RATIOS = {"straightness", "gap_max_over_med", "gap_rel_max", "msgs_per_hour"}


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


def _auc(a, b):
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    return (r[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def qmap_groups(X, state):
    """Groupe de recalage : type de navire, et si state : x2 + (en route = sog median > 1.5)."""
    g = X["vessel_type"].to_numpy().astype(int)
    if state:
        g = g * 2 + (X["sog_med"].to_numpy() > 1.5).astype(int)
    return g


def quantile_maps(Xa, Xb, thr, n_q=201, state=False):
    """Pour chaque type de navire et chaque feature numerique encore decalee entre les mers
    (|AUC univariee - 0.5| > thr, train aminci contre non etiquete), table de correspondance
    quantile golfe -> quantile train. L'ordre des navires dans le golfe est conserve, seule
    l'echelle change. Deterministe (grille fixe de quantiles)."""
    out = {}
    skip = set(CAT_FEATURES) | {"vessel_type"}
    ta, tb = qmap_groups(Xa, state), qmap_groups(Xb, state)
    qs = np.linspace(0, 1, n_q)
    for t in range(len(VESSEL_TYPES) * (2 if state else 1)):
        ma, mb = ta == t, tb == t
        if ma.sum() < 300 or mb.sum() < 300:
            continue
        for c in Xa.columns:
            if c in skip:
                continue
            a = Xa[c].to_numpy(dtype="float64")[ma]; b = Xb[c].to_numpy(dtype="float64")[mb]
            a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
            if len(a) < 300 or len(b) < 300 or np.unique(a).size < 10:
                continue
            if abs(_auc(a, b) - 0.5) <= thr:
                continue
            gb, ga = np.quantile(b, qs), np.quantile(a, qs)
            gb, idx = np.unique(gb, return_index=True)       # interp exige des x croissants
            out[(t, c)] = (gb, ga[idx])
    return out


TYPE_SCALE_COLS = ["rot_abs_mean", "sog_std", "dsog_mean", "dcog_mean", "dcog_std"]


def type_scales(Xa, Xb, q=(0.35, 0.5, 0.65)):
    """Golfe : taux de giration x1.13 pour tous les types, et pour les navires de recherche un
    bruit de vitesse x2 et de cap x1.4. Rapport estime par type (train aminci contre non
    etiquete), garde seulement s'il est net (>8 %) et stable sur les quantiles (<4 %)."""
    out = {}
    ta, tb = Xa["vessel_type"].to_numpy(), Xb["vessel_type"].to_numpy()
    for t in range(4):
        for c in TYPE_SCALE_COLS:
            if c not in Xa.columns:
                continue
            a = Xa[c].to_numpy()[ta == t]; b = Xb[c].to_numpy()[tb == t]
            a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
            if len(a) < 200 or len(b) < 200:
                continue
            qa, qb = np.quantile(a, q), np.quantile(b, q)
            if np.any(np.abs(qa) < 1e-6):
                continue
            rs = qb / qa
            m = float(np.median(rs))
            if abs(m - 1) > 0.08 and float(np.max(np.abs(rs - m))) < 0.04:
                out[(t, c)] = float(f"{m:.3f}")
    return out


SPEED_MOVING = 2.0
SPEED_COLS = ["sog_mean", "sog_med", "sog_max", "sog_minus_cur", "path_km", "disp_km", "extent_km",
              "mc_top_sog_self"]


SPEED_BANDS = {"cargo": (SPEED_MOVING, 99), "tanker": (SPEED_MOVING, 99), "research": (SPEED_MOVING, 99),
               "fishing": (1.5, 6.0)}   # peche : seulement la vitesse de travail (en route a 8 noeuds inchangee)


def speed_scales(Xa, Xb, q=(0.3, 0.5, 0.7), fishing=False, ships=True):
    """Dans le golfe du Bengale les cargos, tankers et navires de recherche en route vont environ
    17-20 % moins vite, au meme rapport a chaque quantile. Les navires au mouillage (bruit 0.8
    noeud) et les peches (en route a 8 noeuds dans les deux mers) ne changent pas : on ne corrige
    que les navires en route (sog median > 2) de ces types, si le rapport est net et stable."""
    out = {}
    ta, tb = Xa["vessel_type"].to_numpy(), Xb["vessel_type"].to_numpy()
    for name in (("cargo", "tanker", "research") if ships else ()) + (("fishing",) if fishing else ()):
        t = VESSEL_TYPES.index(name)
        lo, hi = SPEED_BANDS[name]
        a = Xa["sog_med"].to_numpy()[(ta == t)]; b = Xb["sog_med"].to_numpy()[(tb == t)]
        a = a[(a > lo) & (a < hi)]; b = b[(b > lo * 0.8) & (b < hi * 0.8)]
        if len(a) < 200 or len(b) < 200:
            continue
        rs = np.quantile(b, q) / np.quantile(a, q)
        m = float(np.median(rs))
        if abs(m - 1) > 0.08 and float(np.max(np.abs(rs - m))) < 0.03:
            out[t] = float(f"{m:.3f}")
    return out


def domain_scales(Xa, Xb, q=(0.3, 0.5, 0.7)):
    """Changement de mer : dans le golfe du Bengale, longueurs, tonnages, vitesses et distances
    sont multiplies par un facteur presque constant (meme rapport pour chaque type de navire et
    chaque quantile, ex. longueur x0.80, vitesse x0.82). On estime ce rapport colonne par colonne
    (mediane des rapports de quantiles par type de navire, train aminci contre non etiquete) et on
    ne garde que les colonnes ou il est net et stable. Deterministe, sans etiquette du test."""
    out = {}
    if "vessel_type" not in Xa.columns:
        return out
    # Seules les dimensions sont remises a l'echelle. Les vitesses aussi baissent (x0.83 en route)
    # mais pas partout (peche en route x1.0, mouillage inchange) : les corriger rendait le test
    # PLUS reconnaissable (AUC adversariale 0.996 -> 1.000), essai abandonne.
    ta, tb = Xa["vessel_type"].to_numpy(), Xb["vessel_type"].to_numpy()
    for c in ("length_m", "ant_len", "gross_tonnage"):
        if c not in Xa.columns:
            continue
        rs = []
        for t in (0, 1, 2, 3):
            a = Xa[c].to_numpy()[ta == t]; b = Xb[c].to_numpy()[tb == t]
            a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
            if len(a) < 200 or len(b) < 200:
                continue
            qa, qb = np.quantile(a, q), np.quantile(b, q)
            if np.all(qa > 1e-6) and np.all(qb > 1e-6):
                rs += list(qb / qa)
        if len(rs) < 9:
            continue
        rs = np.array(rs)
        m = float(np.median(rs))
        if abs(m - 1) > 0.08 and float(np.median(np.abs(rs - m))) < 0.03:
            out[c] = float(f"{m:.3f}")
    if "length_m" in out and "mc_top_len" in Xa.columns:
        out["mc_top_len"] = out["length_m"]          # longueur du partenaire, lui aussi du golfe
    return out


def make_groups(ctx, ids):
    """Groupes de CV : armateur (owner_id), car les armateurs du test sont presque tous absents
    du train. On fusionne aussi les navires qui se rencontrent (les 2 navires d'un transbordement
    dans le meme fold, sinon fuite par l'etape stack), sans depasser une taille de groupe maximale
    (sinon tout s'enchaine en un seul groupe geant)."""
    v = pd.read_csv(ctx.raw("vessels.csv")).set_index("ship_id")
    owner = v["owner_id"].reindex(ids).fillna("?").astype(str).to_numpy()
    parent = pd.factorize(owner)[0].copy()           # au depart : un groupe par armateur
    n_g = parent.max() + 1
    root = np.arange(n_g)
    size = np.bincount(parent, minlength=n_g)
    cap = max(len(ids) // (4 * ctx.cfg["n_folds"]), 50)

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    pp = sorted(ctx.s("multi").glob("partners_train_*.parquet")) if ctx.s("multi").exists() else []
    n_merged = 0
    if pp:
        pr = pd.read_parquet(pp[0]).sort_values("steps", ascending=False, kind="stable")
        pos = pd.Index(ids).get_indexer(pr.index)
        po = pd.Index(ids).get_indexer(pr["partner"])
        for a, b, n in zip(pos, po, pr["steps"].to_numpy()):
            if a < 0 or b < 0 or n < 3:
                continue
            ra, rb = find(parent[a]), find(parent[b])
            if ra != rb and size[ra] + size[rb] <= cap:
                root[max(ra, rb)] = min(ra, rb)
                size[min(ra, rb)] += size[max(ra, rb)]
                n_merged += 1
    g = np.array([find(x) for x in parent])
    print(f"  groupes : {len(np.unique(g))} (armateurs + {n_merged} fusions de navires qui se rencontrent, "
          f"plus gros groupe {np.bincount(g).max()} navires)")
    return g


def _h(x):
    """Entier stable (sha1) : ne depend ni de la version de Python, ni de numpy, ni de l'OS."""
    return int(hashlib.sha1(str(x).encode()).hexdigest()[:12], 16)


def stable_group_folds(y, groups, k):
    """Folds par groupe, equilibres par classe, SANS sklearn ni hasard : glouton deterministe
    (gros groupes d'abord, egalites departagees par sha1). Meme resultat sur tous les PC."""
    K = len(CLASSES)
    ug, inv = np.unique(groups, return_inverse=True)
    cnt = np.zeros((len(ug), K))
    np.add.at(cnt, (inv, y), 1)
    target = cnt.sum(0) / k + 1e-9
    order = sorted(range(len(ug)), key=lambda i: (-cnt[i].sum(), _h(ug[i])))
    fc = np.zeros((k, K))
    assign = np.zeros(len(ug), dtype=int)
    for i in order:
        cost = (((fc + cnt[i]) / target) ** 2).sum(1) + 0.5 * ((fc.sum(1) + cnt[i].sum()) / (len(y) / k)) ** 2
        f = int(np.argmin(np.round(cost, 9)))             # egalite : plus petit fold
        assign[i] = f
        fc[f] += cnt[i]
    return assign[inv]


def get_folds(ctx, y, ids):
    """Folds communs a toutes les variantes (memes y, memes groupes) : sauves une seule fois."""
    path = ctx.s("folds", f"folds_v2_k{ctx.cfg['n_folds']}.npy")
    if path.exists():
        f = np.load(path)
        if len(f) == len(y):
            return f
    groups = make_groups(ctx, ids)
    folds = stable_group_folds(y, groups, ctx.cfg["n_folds"])
    print(f"  folds : {np.bincount(folds).tolist()} navires, {len(np.unique(groups))} groupes")
    save_npy(folds, path)
    return folds


def macro_f1(y, pred, w=None):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, labels=np.arange(len(CLASSES)), average="macro",
                          sample_weight=w, zero_division=0))


def per_class_f1(y, pred):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, labels=np.arange(len(CLASSES)), average=None, zero_division=0)


def class_weights(ctx, y):
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (len(y) / (len(CLASSES) * np.maximum(cnt, 1))) ** ctx.cfg["class_weight_power"]
    return w[y]


# --------------------------------------------------------------------------
# 6. ETAPES DE MODELE
# --------------------------------------------------------------------------
def lgb_params(ctx, seed, **extra):
    p = dict(ctx.cfg["lgbm_params"], seed=seed, num_threads=ctx.cfg["num_threads"])
    p.update(extra)
    return p


# ---- 6.1 Adversarial validation + poids ------------------------------------
def _adv_outputs(c):
    if c.cfg.get("blend_of"):
        return []
    d = c.adv_dir()
    return [d / "weights_train.npy", d / "auc.json"]


@step("adversarial", _adv_outputs)
def s_adversarial(ctx):
    """Classifieur train (0) vs non-etiquete (1), OOF en 5 folds ; poids = p/(1-p), bornes.
    Sert aussi a calculer un macro-F1 'facon test' (OOF pondere) pour toutes les variantes."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    d = ctx.adv_dir()
    Xtr, Xu, _, _ = load_matrices(ctx)
    Xtr = aug_frames(ctx, Xtr)[1]                 # avec augmentation : la copie de validation
    Xtr = Xtr[[c for c in Xtr.columns if not c.startswith("sr_")]]
    Xu = Xu[[c for c in Xu.columns if not c.startswith("sr_")]]
    X = pd.concat([Xtr, Xu], ignore_index=True)
    t = np.r_[np.zeros(len(Xtr)), np.ones(len(Xu))]
    oof = np.zeros(len(X))
    imp = np.zeros(X.shape[1])
    afold = np.zeros(len(X), dtype=int)                      # 5 folds stratifies, sans hasard
    for tv in (0.0, 1.0):
        idx = np.flatnonzero(t == tv)
        idx = idx[np.argsort([_h(f"{tv}_{i}") for i in idx], kind="stable")]
        afold[idx] = np.arange(len(idx)) % 5
    for k in range(5):
        tr, va = np.flatnonzero(afold != k), np.flatnonzero(afold == k)
        fp = d / f"fold{k}_oof.npy"
        if fp.exists():
            oof[va] = np.load(fp)
            continue
        params = lgb_params(ctx, 0, objective="binary", num_class=1, learning_rate=0.05,
                            num_leaves=31, min_data_in_leaf=50)
        params.pop("num_class")
        m = lgb.train(params, lgb.Dataset(X.iloc[tr], t[tr]), num_boost_round=ctx.cfg["adv_rounds"])
        oof[va] = m.predict(X.iloc[va])
        imp += m.feature_importance("gain")
        save_npy(oof[va], fp)
    auc = roc_auc_score(t, oof)
    p = np.clip(oof[:len(Xtr)], 1e-4, 1 - 1e-4)
    w = p / (1 - p) * (len(Xtr) / len(Xu))
    lo, hi = ctx.cfg["adv_clip"]
    w = np.clip(w / w.mean(), lo, hi)
    w = w / w.mean()
    top = pd.Series(imp, index=X.columns).sort_values(ascending=False).head(15)
    print(f"  AUC train vs non-etiquete = {auc:.3f} (0,5 = indiscernables)")
    print(f"  poids : min {w.min():.2f}, mediane {np.median(w):.2f}, max {w.max():.2f}, "
          f"taille effective {w.sum() ** 2 / (w ** 2).sum():,.0f} / {len(w):,}")
    if top.sum() > 0:
        print("  features qui trahissent le plus la mer (gain) :", ", ".join(top.index[:10]))
    save_npy(w, d / "weights_train.npy")
    atomic_write_text(d / "auc.json", json.dumps({"auc": auc, "top_features": list(top.index)}, indent=2))


# ---- 6.2 CV LightGBM par (etape, seed, fold), reprenable -------------------
def fold_paths(d, seed, fold):
    d = Path(d) / f"seed{seed}"
    return d / f"fold{fold}_oof.npy", d / f"fold{fold}_test.npy", d / f"fold{fold}_unl.npy"


def fold_done(d, seed, fold):
    """Un fold est termine seulement si l'OOF existe (ecrit en DERNIER)."""
    return all(p.exists() for p in fold_paths(d, seed, fold))


def save_fold(d, seed, fold, oof_pred, test_pred, unl_pred):
    """Test et non-etiquete d'abord, l'OOF en dernier : l'OOF sert de marqueur de fin.
    Si le courant coupe entre les deux, fold_done() reste faux et le fold est refait."""
    oof, test, unl = fold_paths(d, seed, fold)
    save_npy(test_pred, test)
    save_npy(unl_pred, unl)
    save_npy(oof_pred, oof)


def stage_outputs(name):
    def f(c):
        d = c.stage_dir(name)
        return [] if d is None else [d / "oof.npy", d / "test.npy", d / "unl.npy"]
    return f


def train_lgbm_fold(ctx, Xtr, ytr, Xva, yva, seed, snap_dir, w=None):
    """LightGBM avec snapshots : reprend depuis le dernier snapshot apres coupure.
    L'early stopping est fait ici (et non par lgb.early_stopping) pour que la meilleure
    iteration survive a une coupure : elle est sauvee a cote de chaque snapshot.
    Renvoie (modele, meilleure iteration) ; predire avec num_iteration=meilleure iteration."""
    import lightgbm as lgb
    cfg = ctx.cfg
    snap_dir = Path(snap_dir); snap_dir.mkdir(parents=True, exist_ok=True)
    params = lgb_params(ctx, seed, num_class=cfg["n_classes"])

    # Reprise : on essaie le snapshot le plus recent ; s'il est abime, on l'ecarte
    # et on essaie le precedent.
    done = 0
    init_model = None
    best = {"iter": 0, "score": float("inf")}
    snaps = sorted(snap_dir.glob("snap_*.txt"),
                   key=lambda p: int(p.stem.split("_")[1]), reverse=True)
    for s in snaps:
        try:
            init_model = lgb.Booster(model_file=str(s))
            done = init_model.current_iteration()
            bj = s.with_name(s.stem + "_best.json")
            if bj.exists():
                best = json.loads(bj.read_text())
            print(f"    reprise au snapshot {s.name} (meilleure iteration connue : {best['iter']})")
            break
        except Exception:
            s.unlink(missing_ok=True)

    def es_and_snapshot_cb(env):
        # current_iteration() = nombre total d'iterations du modele (anciennes + nouvelles)
        it = env.model.current_iteration()
        score = env.evaluation_result_list[0][2]          # multi_logloss sur le fold de validation
        if score < best["score"]:
            best["score"], best["iter"] = float(score), it
        if it % cfg["lgbm_snapshot_every"] == 0:
            tmp = snap_dir / f"snap_{it}.txt.tmp"
            env.model.save_model(str(tmp))
            atomic_write_text(snap_dir / f"snap_{it}_best.json", json.dumps(best))
            _replace(tmp, snap_dir / f"snap_{it}.txt")    # le modele en dernier : marqueur
            for old in snap_dir.glob("snap_*.txt"):      # on garde les 2 derniers (place disque)
                n = int(old.stem.split("_")[1])
                if n < it - cfg["lgbm_snapshot_every"]:
                    old.unlink(missing_ok=True)
                    old.with_name(old.stem + "_best.json").unlink(missing_ok=True)
        if it - best["iter"] >= cfg["early_stopping"]:
            raise lgb.callback.EarlyStopException(best["iter"] - 1, env.evaluation_result_list)

    cats = [c for c in CAT_FEATURES if c in Xtr.columns]
    dtr = lgb.Dataset(Xtr, ytr, weight=w, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr, categorical_feature=cats)
    if done >= cfg["lgbm_rounds"] or (done and done - best["iter"] >= cfg["early_stopping"]):
        return init_model, max(best["iter"], 1)       # deja fini avant la coupure
    model = lgb.train(
        params, dtr, num_boost_round=cfg["lgbm_rounds"] - done,
        valid_sets=[dva], init_model=init_model, callbacks=[es_and_snapshot_cb],
    )
    return model, max(best["iter"], 1)


def aug_frames(ctx, Xtr):
    """Copies d'apprentissage + jeu de validation. Sans augmentation : ([Xtr], Xtr).
    Avec : les colonnes calculees sur les messages sont remplacees par celles des copies
    amincies ; les autres (tables, rencontres, probas du partenaire) restent celles de Xtr."""
    n = ctx.cfg.get("aug_copies", 0)
    if not n:
        return [Xtr], Xtr
    t = aug_tag(ctx.cfg)
    frames = []
    for k in range(n + 1):
        A = pd.read_parquet(ctx.s("aug", f"train_aug{k}_{t}.parquet")).reindex(Xtr.index)
        cols = [c for c in A.columns if c in Xtr.columns]
        Z = Xtr.copy()
        Z[cols] = round_sig(A[cols].astype("float64")).to_numpy()
        src = getattr(ctx, "_sr_cols", None)
        if src and any(f"sr_{c}" in Z.columns for c in src):
            if ctx.cfg["sea_rank"] in (2, 3):
                raw = pd.read_parquet(ctx.s("aug", f"train_aug{k}_{t}.parquet")).reindex(Xtr.index)
                full = Z.join(round_sig(raw[[c for c in src if c in raw.columns]].astype("float64")))
                for c in src:
                    if c not in full.columns:
                        full[c] = np.nan
            else:
                full = Z
            Rk = sea_rank_frame(full, src, ctx.cfg["sea_rank"] != 3)
            Rk = Rk[[c for c in Rk.columns if c in Z.columns]]
            Z[Rk.columns] = Rk.to_numpy()
        frames.append(Z)
    return [Xtr] + frames[:n], frames[n]


def train_et_fold(ctx, Xa, ya, wa, seed):
    from sklearn.ensemble import ExtraTreesClassifier
    p = ctx.cfg["et_params"]
    m = ExtraTreesClassifier(n_estimators=p["n_estimators"], min_samples_leaf=p["min_samples_leaf"],
                             max_features=p["max_features"], n_jobs=ctx.cfg["num_threads"] or -1,
                             random_state=seed)
    m.fit(np.nan_to_num(Xa.to_numpy(dtype="float32"), nan=-999.0), ya, sample_weight=wa)
    return m


def et_predict(m, X):
    p = np.zeros((len(X), len(CLASSES)))
    p[:, m.classes_] = m.predict_proba(np.nan_to_num(X.to_numpy(dtype="float32"), nan=-999.0))
    return p


def run_cv(ctx, d, Xtr, y, w, Xte, Xu, folds, extra=None):
    """CV complete d'une etape. extra = (X, y, w) ajoutes a l'apprentissage de chaque fold
    (pseudo-etiquettes), jamais a la validation. Sauve oof.npy, test.npy, unl.npy (moyennes)."""
    d = Path(d)
    K = len(CLASSES)
    seeds = ctx.cfg["seeds"]
    oof = np.zeros((len(seeds), len(y), K))
    te = np.zeros((len(seeds), len(Xte), K))
    un = np.zeros((len(seeds), len(Xu), K))
    copies, Xval = aug_frames(ctx, Xtr)
    for si, seed in enumerate(seeds):
        for k in range(ctx.cfg["n_folds"]):
            va = folds == k
            tr = ~va
            po, pt, pu = fold_paths(d, seed, k)
            if not fold_done(d, seed, k):
                t0 = time.time()
                Xa = pd.concat([C[tr] for C in copies], ignore_index=True)
                ya = np.tile(y[tr], len(copies)); wa = np.tile(w[tr], len(copies))
                if extra is not None:
                    Xa = pd.concat([Xa, extra[0]], ignore_index=True)
                    ya = np.r_[ya, extra[1]]; wa = np.r_[wa, extra[2]]
                snap = d / f"seed{seed}" / f"fold{k}_snaps"
                if ctx.cfg.get("model", "lgbm") == "et":
                    m = train_et_fold(ctx, Xa, ya, wa, seed)
                    bi = ctx.cfg["et_params"]["n_estimators"]
                    p_va = et_predict(m, Xval[va])
                    save_fold(d, seed, k, p_va, et_predict(m, Xte), et_predict(m, Xu))
                else:
                    m, bi = train_lgbm_fold(ctx, Xa, ya, Xval[va], y[va], seed, snap, w=wa)
                    p_va = m.predict(Xval[va], num_iteration=bi)
                    save_fold(d, seed, k, p_va, m.predict(Xte, num_iteration=bi),
                              m.predict(Xu, num_iteration=bi))
                shutil.rmtree(snap, ignore_errors=True)
                print(f"    seed {seed} fold {k} : {bi} iterations, "
                      f"macro-F1 du fold {macro_f1(y[va], p_va.argmax(1)):.4f} ({time.time() - t0:.0f}s)")
            oof[si][va] = np.load(po)
            te[si] += np.load(pt) / ctx.cfg["n_folds"]
            un[si] += np.load(pu) / ctx.cfg["n_folds"]
    oof, te, un = oof.mean(0), te.mean(0), un.mean(0)
    print(f"  macro-F1 OOF ({d.name}) = {macro_f1(y, oof.argmax(1)):.4f}")
    save_npy(te, d / "test.npy")
    save_npy(un, d / "unl.npy")
    save_npy(oof, d / "oof.npy")                     # en dernier : marqueur de fin
    return oof, te, un


def base_weights(ctx, y):
    """Poids d'apprentissage : classe (x adversarial si active) (x bruit si active)."""
    w = class_weights(ctx, y)
    if ctx.cfg["use_adv_weights"]:
        w = w * np.load(ctx.adv_dir() / "weights_train.npy")
    nd = ctx.stage_dir("noise")
    if nd is not None and (nd / "noise_weights.npy").exists():
        w = w * np.load(nd / "noise_weights.npy")
    return w


def load_stage(d):
    d = Path(d)
    return np.load(d / "oof.npy"), np.load(d / "test.npy"), np.load(d / "unl.npy")


def prev_stage_dir(ctx, name):
    names = [n for n, _ in ctx.chain]
    i = names.index(name)
    return ctx.stage_dir(names[i - 1]) if i > 0 else None


@step("cv", stage_outputs("base"))
def s_cv(ctx):
    Xtr, Xu, Xte, y = load_matrices(ctx)
    print(f"  {Xtr.shape[1]} features, {len(Xtr):,} navires d'apprentissage")
    folds = get_folds(ctx, y, Xtr.index)
    run_cv(ctx, ctx.stage_dir("base"), Xtr, y, base_weights(ctx, y), Xte, Xu, folds)


# ---- 6.3 Etiquettes suspectes (bruit ~10 %) sans cleanlab ------------------
@step("noise", stage_outputs("noise"))
def s_noise(ctx):
    """Proba OOF de l'etiquette donnee tres basse = etiquette probablement fausse :
    poids noise_weight (0 = retiree). Jamais plus de 30 % d'une classe."""
    d = ctx.stage_dir("noise")
    Xtr, Xu, Xte, y = load_matrices(ctx)
    folds = get_folds(ctx, y, Xtr.index)
    nw_path = d / "noise_weights.npy"
    if not nw_path.exists():
        oof = np.load(prev_stage_dir(ctx, "noise") / "oof.npy")
        p_own = oof[np.arange(len(y)), y]
        sus = p_own < ctx.cfg["noise_min_prob"]
        for c in range(len(CLASSES)):
            idx = np.flatnonzero((y == c) & sus)
            cap = int(0.3 * (y == c).sum())
            if len(idx) > cap:                       # on garde les moins suspectes
                keep = idx[np.argsort(p_own[idx], kind="stable")[cap:]]
                sus[keep] = False
        nw = np.where(sus, ctx.cfg["noise_weight"], 1.0)
        cnt = pd.Series(np.asarray(CLASSES)[y[sus]]).value_counts()
        print(f"  {sus.sum():,} etiquettes suspectes ({sus.mean():.1%}) : "
              + ", ".join(f"{k} {v}" for k, v in cnt.head(8).items()))
        save_npy(nw, nw_path)
    run_cv(ctx, d, Xtr, y, base_weights(ctx, y), Xte, Xu, folds)


# ---- 6.4 2e niveau : probas propres + probas du partenaire de rencontre ----
def partner_features(ctx, Xtr, Xu, Xte, prev):
    """Ajoute aux features les probas OOF du navire et celles de son partenaire principal
    (le navire passe le plus de temps a moins de 1 km). Train : OOF ; mer du test : test + non etiquete."""
    oof, te, un = load_stage(prev)
    tag = multi_tag(ctx.cfg)
    P = {"train": pd.DataFrame(oof, index=Xtr.index),
         "bob": pd.concat([pd.DataFrame(un, index=Xu.index), pd.DataFrame(te, index=Xte.index)])}
    names = [f"p_{c}" for c in CLASSES]
    out = []
    for X, g in ((Xtr, "train"), (Xu, "bob"), (Xte, "bob")):
        pr = pd.read_parquet(ctx.s("multi", f"partners_{g}_{tag}.parquet"))
        own = P[g].reindex(X.index).to_numpy()
        par = P[g].reindex(pr["partner"].reindex(X.index)).to_numpy()   # NaN si pas de partenaire
        Z = X.copy()
        Z[names] = own.astype("float32")
        Z[[f"partner_{n}" for n in names]] = par.astype("float32")
        out.append(Z)
    return out


@step("stack", stage_outputs("stack"))
def s_stack(ctx):
    Xtr, Xu, Xte, y = load_matrices(ctx)
    folds = get_folds(ctx, y, Xtr.index)
    Xtr, Xu, Xte = partner_features(ctx, Xtr, Xu, Xte, prev_stage_dir(ctx, "stack"))
    run_cv(ctx, ctx.stage_dir("stack"), Xtr, y, base_weights(ctx, y), Xte, Xu, folds)


# ---- 6.5 Pseudo-etiquetage (non etiquete, meme mer que le test) ------------
@step("pseudo", stage_outputs("pseudo"))
def s_pseudo(ctx):
    """Navires non etiquetes predits avec une forte confiance -> ajoutes a l'apprentissage
    de chaque fold (poids pseudo_weight). La validation reste 100 % vraies etiquettes."""
    d = ctx.stage_dir("pseudo")
    prev = prev_stage_dir(ctx, "pseudo")
    Xtr, Xu, Xte, y = load_matrices(ctx)
    folds = get_folds(ctx, y, Xtr.index)
    if ctx.stage_dir("stack") is not None:           # memes features que l'etape stack
        Xtr, Xu, Xte = partner_features(ctx, Xtr, Xu, Xte, prev_stage_dir(ctx, "stack"))
    sel_path = d / "selected_ids.pkl"
    if not sel_path.exists():
        un = np.load(Path(prev) / "unl.npy")
        frac = ctx.cfg.get("pseudo_frac", 0)
        if frac > 0 and ctx.cfg.get("pseudo_from"):
            uns = [un]
            for n in ctx.cfg["pseudo_from"]:
                c2 = load_config(find_variant(n))
                c2["data_dir"], c2["work_dir"] = ctx.cfg["data_dir"], ctx.cfg["work_dir"]
                st = [x for x in stage_chain(c2) if x[0] != "pseudo"][-1]
                uns.append(np.load(ctx.root / "cv" / f"{st[0]}_{st[1]}" / "unl.npy"))
            un = np.mean(uns, 0)
        lab, conf = un.argmax(1), un.max(1)
        keep = np.zeros(len(un), dtype=bool)
        for c in range(len(CLASSES)):
            if frac > 0:
                # equilibre : la fraction la plus sure de CHAQUE classe predite (classes rares comprises)
                idx = np.flatnonzero(lab == c)
                idx = idx[np.argsort(-conf[idx], kind="stable")][:int(round(frac * len(idx)))]
            else:
                idx = np.flatnonzero((lab == c) & (conf >= ctx.cfg["pseudo_min_prob"]))
                idx = idx[np.argsort(-conf[idx], kind="stable")][:ctx.cfg["pseudo_max_per_class"]]
            keep[idx] = True
        sel = {"ids": list(Xu.index[keep]), "labels": lab[keep].tolist(),
               "conf": conf[keep].tolist()}
        cnt = pd.Series(np.asarray(CLASSES)[lab[keep]]).value_counts()
        print(f"  {keep.sum():,} navires pseudo-etiquetes : "
              + ", ".join(f"{k} {v}" for k, v in cnt.head(8).items()))
        save_pickle(sel, sel_path)
    sel = load_pickle(sel_path)
    pos = Xu.index.get_indexer(sel["ids"])
    yp = np.asarray(sel["labels"], dtype=int)
    wp = np.full(len(yp), float(ctx.cfg["pseudo_weight"]))
    if ctx.cfg.get("pseudo_frac", 0) > 0:                # poids proportionnel a la confiance
        wp = wp * np.asarray(sel["conf"]) / max(np.max(sel["conf"]), 1e-9)
    extra = (Xu.iloc[pos].reset_index(drop=True), yp, wp)
    run_cv(ctx, d, Xtr, y, base_weights(ctx, y), Xte, Xu, folds, extra=extra)


# ---- 6.6 Decision : poids par classe pour le macro-F1, EM, melange ----------
def tune_class_weights(oof, y, n_pass=3, w=None):
    """Montee par coordonnees : un poids multiplicatif par classe, choisi sur une grille
    pour maximiser le macro-F1 OOF de argmax(p * poids) (pondere par w si donne)."""
    K = oof.shape[1]
    wc = np.ones(K)
    grid = np.exp(np.linspace(-2, 2, 25))
    best = macro_f1(y, (oof * wc).argmax(1), w)
    for _ in range(n_pass):
        for c in range(K):
            cur = wc[c]
            for gv in grid:
                wc[c] = gv
                s = macro_f1(y, (oof * wc).argmax(1), w)
                if s > best + 1e-6:
                    best, cur = s, gv
            wc[c] = cur
    return wc, best


def prior_em(p, prior_train, n_iter=100):
    """Saerens et al. (2002) : re-estime les proportions de classes du test et corrige les probas."""
    prior = prior_train.copy()
    for _ in range(n_iter):
        q = p * (prior / prior_train)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - prior).max() < 1e-6:
            break
        prior = new
    return q, prior


def expected_shares(y, vt_tr, vt_te):
    """Parts de classes attendues sur le test si chaque type de navire garde le melange de
    comportements du train : somme sur les types de P(classe | type) x part du type dans le test."""
    K = len(CLASSES)
    out = np.zeros(K)
    for t in np.unique(vt_te):
        m = vt_tr == t
        p = np.bincount(y[m], minlength=K) / m.sum() if m.sum() else np.bincount(y, minlength=K) / len(y)
        out += p * (vt_te == t).mean()
    return out


def match_shares(P, want, iters=60):
    """Facteurs par classe g tels que les parts de argmax(P * g) approchent `want` (deterministe)."""
    g = np.ones(P.shape[1])
    for _ in range(iters):
        cur = np.bincount((P * g).argmax(1), minlength=P.shape[1]) / len(P)
        g = g * np.clip((want + 1e-4) / (cur + 1e-4), 0.5, 2.0) ** 0.3
        g = g / g.max()
    return g


def read_journal(ctx):
    j = ctx.subs / "journal.csv"
    return pd.read_csv(j) if j.exists() else pd.DataFrame()


def final_probs(ctx):
    """Probas OOF + test de la variante (derniere etape de modele, ou melange)."""
    if ctx.cfg.get("blend_of"):
        names = ctx.cfg["blend_of"]
        if names == "auto":
            j = read_journal(ctx)
            j = j[~j["variant"].astype(str).str.startswith("v10")] if len(j) else j
            if len(j) < 2:
                sys.exit("v10_blend : lancez d'abord au moins 2 autres variantes.")
            j = j.sort_values("cv_f1_final", ascending=False).drop_duplicates("variant")
            names = list(j["variant"].head(2))
        oofs, tes = [], []
        for n in names:
            c2 = load_config(find_variant(n))
            c2["data_dir"], c2["work_dir"] = ctx.cfg["data_dir"], ctx.cfg["work_dir"]
            last = stage_chain(c2)[-1]
            d = ctx.root / "cv" / f"{last[0]}_{last[1]}"
            if not (d / "oof.npy").exists():
                sys.exit(f"v10_blend : la variante {n} n'est pas terminee ({d}).")
            oofs.append(np.load(d / "oof.npy")); tes.append(np.load(d / "test.npy"))
        print(f"  melange de : {', '.join(names)}")
        return np.mean(oofs, 0), np.mean(tes, 0), names
    d = ctx.stage_dir(ctx.chain[-1][0])
    return np.load(d / "oof.npy"), np.load(d / "test.npy"), None


def _submit_outputs(c):
    return [c.p("submission.csv"), c.p("report.json"), c.subs / f"{c.variant}_{c.hash}.csv"]


@step("submit", _submit_outputs)
def s_submit(ctx):
    """probas -> poids de decision (macro-F1) -> labels -> id,label (15 000 lignes)."""
    cfg = ctx.cfg
    lab = pd.read_csv(ctx.raw("train_labels.csv")).set_index("ship_id")["label"]
    ids_tr = pd.read_parquet(ctx.s("features", "train.parquet"), columns=[]).index
    ids_te = pd.read_parquet(ctx.s("features", "test.parquet"), columns=[]).index
    y = pd.Categorical(lab.reindex(ids_tr), categories=CLASSES).codes.astype(int)
    oof, te, blended = final_probs(ctx)
    # poids adversarial pour le score "facon test" (melange : celui de la 1re variante melangee)
    acfg = load_config(find_variant(blended[0])) if blended else cfg
    adv = adv_dir(ctx.root, acfg) / "weights_train.npy"
    w_adv = np.load(adv) if adv.exists() else None
    f1_argmax = macro_f1(y, oof.argmax(1))
    wc = np.ones(len(CLASSES))
    if cfg["use_thresholds"]:
        wc, _ = tune_class_weights(oof, y, w=w_adv if cfg.get("thr_adv") and w_adv is not None else None)
    pred_oof = (oof * wc).argmax(1)
    f1_final = macro_f1(y, pred_oof)
    f1_adv = macro_f1(y, pred_oof, w_adv) if w_adv is not None else float("nan")
    pt = te
    if cfg["use_prior_em"]:
        # proportions "vues par le modele" sur le train = moyenne des probas OOF (tient compte
        # des poids de classe), puis correction EM sur le test, eventuellement a mi-chemin
        prior_tr = oof.mean(0)
        pt, prior = prior_em(te, prior_tr)
        a = cfg["prior_em_strength"]
        if a < 1:
            pt = te * (prior / prior_tr) ** a
            pt /= pt.sum(1, keepdims=True)
        print("  proportions estimees sur le test (EM) :",
              ", ".join(f"{c} {p:.3f}" for c, p in zip(CLASSES, prior)))
    if cfg.get("share_match", 0) > 0:
        vt_tr = pd.read_parquet(ctx.s("features", "train.parquet"), columns=["vessel_type"])["vessel_type"].to_numpy()
        vt_te = pd.read_parquet(ctx.s("features", "test.parquet"), columns=["vessel_type"])["vessel_type"].to_numpy()
        target = expected_shares(y, vt_tr, vt_te)
        # les poids de decision (macro-F1) ne predisent pas les vraies parts : on garde sur le test
        # le meme rapport "part predite / part vraie" que sur l'OOF
        true_sh = np.bincount(y, minlength=len(CLASSES)) / len(y)
        oof_sh = np.bincount(pred_oof, minlength=len(CLASSES)) / len(y)
        target = target * (oof_sh + 1e-4) / (true_sh + 1e-4)
        target = target / target.sum()
        cur = np.bincount((pt * wc).argmax(1), minlength=len(CLASSES)) / len(pt)
        a = cfg["share_match"]
        want = np.maximum(cur, 1e-4) ** (1 - a) * np.maximum(target, 1e-4) ** a
        wc = wc * match_shares(pt * wc, want / want.sum())
        print("  parts attendues sur le test :", ", ".join(f"{c} {p:.3f}" for c, p in zip(CLASSES, target)))
    pred = np.asarray(CLASSES)[(pt * wc).argmax(1)]
    sub = pd.read_csv(ctx.raw("sample_submission.csv"))[["id"]]
    pm = pd.Series(pred, index=ids_te)
    if not set(sub["id"]).issubset(set(ids_te)):
        sys.exit("Des id de sample_submission.csv n'ont pas de features : verifiez test_pings.parquet")
    sub["label"] = pm.reindex(sub["id"]).to_numpy()
    assert len(sub) == len(pd.read_csv(ctx.raw("sample_submission.csv")))
    assert sub["label"].isin(CLASSES).all() and sub["id"].is_unique

    pcf = per_class_f1(y, pred_oof)
    print(f"\n  macro-F1 OOF : argmax {f1_argmax:.4f} | final {f1_final:.4f} | "
          f"pondere facon test (adversarial) {f1_adv:.4f}")
    print("  F1 par classe (OOF) :")
    for c, v in sorted(zip(CLASSES, pcf), key=lambda t: t[1]):
        print(f"    {c:<22s} {v:.3f}")
    print("  classes predites sur le test :",
          ", ".join(f"{k} {v}" for k, v in sub["label"].value_counts().items()))
    report = {"variant": ctx.variant, "hash": ctx.hash, "cv_f1_argmax": f1_argmax,
              "cv_f1_final": f1_final, "cv_f1_adv": f1_adv, "class_weights": wc.tolist(),
              "per_class_f1": dict(zip(CLASSES, map(float, pcf))), "blend_of": blended,
              "stages": ctx.chain, "versions": versions()}
    save_csv(sub, ctx.p("submission.csv"))
    out = ctx.subs / f"{ctx.variant}_{ctx.hash}.csv"
    save_csv(sub, out)
    # journal : une ligne par (variante, hash), remplacee si on relance
    j = read_journal(ctx)
    row = pd.DataFrame([{"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "variant": ctx.variant,
                         "hash": ctx.hash, "cv_f1_argmax": round(f1_argmax, 4),
                         "cv_f1_final": round(f1_final, 4), "cv_f1_adv": round(f1_adv, 4),
                         "fichier": out.name, "description": VARIANTS[ctx.variant][2]}])
    if len(j):
        j = j[~((j["variant"] == ctx.variant) & (j["hash"] == ctx.hash))]
    j = pd.concat([j, row], ignore_index=True)
    save_csv(j, ctx.subs / "journal.csv")
    atomic_write_text(ctx.p("report.json"), json.dumps(report, indent=2))
    print(f"\n  FICHIER A SOUMETTRE : {out}")


def print_journal(cfg):
    j = Path(cfg["submissions_dir"]) / "journal.csv"
    if not j.exists():
        print("Journal vide : aucune variante terminee.")
        return
    d = pd.read_csv(j).sort_values(["cv_f1_final", "cv_f1_adv"], ascending=False)
    print(d.to_string(index=False))
    print("\nTrie par cv_f1_final (macro-F1 OOF). cv_f1_adv = meme score pondere 'facon test'.")
    print("Pour le DERNIER envoi : une variante en haut des DEUX colonnes (pas seulement le score public).")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dark Fleet : de data_raw/ au fichier de soumission")
    ap.add_argument("--variant", default=DEFAULT_VARIANT, help="ex: v03 (defaut : v08)")
    ap.add_argument("--all", action="store_true", help="toutes les variantes, dans l'ordre")
    ap.add_argument("--list", action="store_true", help="liste des variantes")
    ap.add_argument("--journal", action="store_true", help="scores CV des variantes terminees")
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", default=None)
    ap.add_argument("--shift", action="store_true",
                    help="reaffiche le rapport de decalage des features (features deja calculees)")
    a = ap.parse_args()
    if a.list:
        for k, (_, _, desc) in VARIANTS.items():
            print(f"  {k:<22s} {desc}")
        sys.exit(0)
    if a.journal:
        print_journal(load_config())
        sys.exit(0)
    missing = [f for f in ("train_pings.parquet", "test_pings.parquet", "unlabelled_pings.parquet",
                           "train_labels.csv", "sample_submission.csv", "vessels.csv", "ports.csv")
               if not (Path(load_config()["data_dir"]) / f).exists()]
    if missing:
        sys.exit(f"Fichiers absents de {load_config()['data_dir']} : {', '.join(missing)}")
    check_versions()
    todo = list(VARIANTS) if a.all else [find_variant(a.variant)]
    # un melange a liste fixe lance d'abord les variantes qu'il melange (sautees si deja faites)
    full = []
    for v in todo:
        b = load_config(v).get("blend_of")
        if isinstance(b, list):
            full += [find_variant(x) for x in b if find_variant(x) not in full]
        if v not in full:
            full.append(v)
    todo = full
    for v in todo:
        ctx = Ctx(load_config(v))
        print(f"\n===== Variante {v} ({VARIANTS[v][2]}) =====")
        print(f"Dossier de sortie : {ctx.work}")
        if a.shift:
            report_shift(ctx)
            break
        run(ctx, only=a.only, force=a.force)
