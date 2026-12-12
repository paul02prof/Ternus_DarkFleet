# Dark Fleet, Round 2, team Ternus: final submission (L30)

Best upload: `searel6_P3_L30_rs090_f732f02b.csv` (public score 0.4026, sha1 f732f02b84d39062c2206a6c026074f1a9b40da8).

## Run the notebook
```
pip install -r requirements.txt jupyter
jupyter notebook Ternus_DarkFleet_L30.ipynb
```
Run all cells from this folder. It takes a few seconds and checks that the written CSV has the expected sha1. (Colab: upload the whole folder, or clone the repo, and run it from the repo folder.)

## Folder content
- `Ternus_DarkFleet_L30.ipynb`: final blend and post-processing, executed, with outputs.
- `saved_outputs/model_outputs.npz`: out-of-fold and test probabilities of the six models, class weights and the mpa_fishing detector output, in full float64 precision (needed for a byte-identical result).
- `searel6_P3_L30_rs090_f732f02b.csv`: the submitted file, as written by the notebook.
- `upstream_code/`: the code that produced the saved outputs, copied as used (it contains absolute paths of our original workspace, so it is a reference, not a ready-to-run package): `pipeline.py` and `pipeline_searel.py` (features, models, sea-relative ranks, adversarial pruning, srP_ and srL_ variants), `loc_feats.py` (local spatial ranks and density), `specialist.py` and `feats_mpa.py` (mpa_fishing detector), `build3.py` and `build6.py` (blend and post-processing), `export_saved_outputs.py`, `w_v47_A.npy` (class weights).

## What was verified and what was not
- Verified: the notebook rebuilds reference B, the previous final (rs090x) and the L30 file from the saved outputs, and the sha1 matches.
- Not re-run: training of the six models from the raw data (several hours on 8 cores). The saved outputs are the real outputs of those runs.
