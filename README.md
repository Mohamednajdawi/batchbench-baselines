# BatchBench: CS-ARM-BN ensemble + per-plate optimal transport

Submission for the [BatchBench / JUMP-CP leaderboard](https://huggingface.co/spaces/ai-lab-jku/jumpcp-challenge).

**No training, no pretrained weights beyond the organisers' released CS-ARM-BN checkpoints.**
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

Network code and checkpoints: ml-jku/batchbench-baselines (BatchBench organisers).
Plate-layout observations also reported by the Routed-Compartment-Stack entry (dehaenw).
