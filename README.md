# DeepCellMorpho features + routed heads + per-plate OT

Improves the classifier of the organisers' DeepCellMorpho-XS baseline
(ml-jku/batchbench-baselines @ edc3da5). Encoder, MAD normalisation and per-source Harmony
are unchanged; the encoder weights and bundled training features are fetched at build time
from that commit's Git LFS objects and SHA-256-verified (`fetch_lfs_assets.py`).

Changes (`dino_plus_heads.py`):
1. Plate-type routing: 8-class head (positive controls) / 301-class head (JUMP-Target plates,
   trained only on target plates), EM recheck for large control-like plates.
2. All nine public sources used for fitting (source 2 was early-stopping only); fixed epochs.
3. Each head: shrinkage LDA + 3 seeds of a label-smoothed, weight-decayed linear probe, with the
   probe's training prior divided out.
4. Per-plate Sinkhorn balancing (`plate_ot.py`).

**Test leakage: Yes** — inherited from the DeepCellMorpho encoder (pretrained on JUMP-CP).
Env switches for ablation: DP_EPOCHS, DP_SEEDS, DP_LDA_WEIGHT, DP_OT_ITERS, DP_OT_STRENGTH.
