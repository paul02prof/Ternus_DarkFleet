# Guide de lancement (équipe Ternus, envoi final L30)

## Prérequis
Python 3.12 ou plus. `pip install -r requirements.txt jupyter`. Aucune donnée brute n'est nécessaire pour le notebook.

## Reproduire le fichier final
1. Placez tout le dossier tel quel (le notebook lit `saved_outputs/model_outputs.npz`).
2. `jupyter notebook Ternus_DarkFleet_L30.ipynb`, puis exécutez toutes les cellules. Durée : quelques secondes.
3. Sortie attendue : `searel6_P3_L30_rs090_f732f02b.csv`, sha1 f732f02b84d39062c2206a6c026074f1a9b40da8 (le notebook affiche MATCH).

## Réentraîner les modèles (non relancé pour cette livraison)
Le code est dans `upstream_code/` (chemins absolus de notre poste à adapter, données officielles dans `data_raw/`). Ordre : `pipeline_searel.py` pour les variantes v22_densite, v23_et_densite, v38_et_qmap2, v16_et_echelle (modèles bruts), puis srP_v23, srP_v16, srP_v38, `loc_feats.py`, puis srL_v23 et srL_v16 ; détecteur mpa_fishing avec `specialist.py mpa_fishing` ; enfin `export_saved_outputs.py` puis le notebook. Ne lancez pas deux modèles en parallèle : la contention des coeurs a fait passer l'élagage adversarial de quelques secondes à 35 minutes. Durée indicative, un modèle seul : environ 7 minutes. Les graines sont fixées dans les scripts.

Détail de la méthode : `WRITEUP.md`.
