# BatchBench: feature model + CS-ARM-BN ensemble + per-plate optimal transport

Submission for the [BatchBench / JUMP-CP leaderboard](https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge).

**No new training.** Two released models are combined: the organisers' CS-ARM-BN checkpoints and the
hand-crafted-feature model of the Otsu-LDA-Boosting entry (CC-BY-4.0, see `third_party/probst/NOTICE.md`).
`BB_MODE=cnn` gives the CNN-only variant (submitted as CS-ARM-BN-PlateOT).

## Ensemble (default)

- **Feature model** (unchanged #3 pipeline): 308 features per 250px tile (Otsu nuclei/cell
  compartments, band-pass, spots, LBP, GLCM, channel correlations), per-plate robust z,
  per-source/layout whitening, plate routing with EM recheck, LDA + gradient boosting.
- **CNN**: 3 CS-ARM-BN checkpoints x 4 flips, per-plate BatchNorm with negative controls.
- **Fusion per plate** (log space), using the feature model's routing:
  control plates 50/50; target plates feature model only (the Routed-Compartment-Stack notes
  report that a CNN adds nothing on the 301-class route).
- **Per-plate Sinkhorn balancing** of the fused posteriors (below).
Nothing from sources 4, 6, 9 or 13 is used for training, pre-training or model selection.

## Method

1. **Network** – the three official CS-ARM-BN ResNet-18 checkpoints
   ([ml-jku/batchbench-baselines](https://github.com/ml-jku/batchbench-baselines), seeds 0/42/645).
   BatchNorm statistics come from each test plate plus 32 of its DMSO negative controls.
   Log-probabilities are averaged over 4 flips x 3 seeds (as in the CS-ARM-BN-Ens-TTA entry).
2. **Plate-type routing** – in all public sources, plates with >= 240 images use the JUMP-Target
   layout (301 labels); smaller plates hold the 8 positive controls (4 wells each) plus rare
   compounds. Each image is scored only over its plate type's labels. An EM estimate of the
   control share reroutes a large plate that looks like a control plate.
3. **Prior correction** – the network was trained with ~5,250 images per positive control and
   ~70 per TARGET compound; on target plates that training prior is divided out.
4. **Per-plate optimal transport** – labels are near-balanced within a plate (about one image per
   compound on target plates, four per positive control on control plates). Sinkhorn balancing of
   each plate's posterior matrix enforces that, then each image takes its row argmax. This is the
   per-plate assignment idea from Kaggle's Recursion Cellular Image Classification competition,
   softened (entropic, uniform marginals) because test plate sizes differ from public ones.

All post-processing (`plate_ot.py`) uses only the `(source, batch, plate)` identifiers the server
provides. `label_sets.json` lists the 301 target-plate labels, the 8 positive controls and the
training counts, derived from the public `train_domain_data.csv`.

## Validate on a held-out public source

```bash
python tools/fetch_source2.py --source source_2 --target-plates 8 --control-plates 60
python tools/validate.py infer --seeds 0,42,645 --flips 4   # resumable
python tools/validate.py score
```

## Build

```bash
python tools/fetch_checkpoints.py   # local runs only; the Docker build fetches them itself
docker build -t batchbench-plate-ot .
```

## Credits

Feature model: Sánchez, Topf, Probst, batchbench-simple v0.0.2, https://doi.org/10.5281/zenodo.24593447 (CC-BY-4.0).

Network code and checkpoints: ml-jku/batchbench-baselines (BatchBench organisers).
Plate-layout observations also reported by the Routed-Compartment-Stack entry (dehaenw).
