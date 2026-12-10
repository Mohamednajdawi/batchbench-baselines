"""BatchBench submission: feature model (#3, CC-BY-4.0) + CS-ARM-BN x3 ensemble + plate OT.

Set BB_MODE=cnn to run the CNN-only variant (CS-ARM-BN-PlateOT).

Network part: the three CS-ARM-BN ResNet-18 checkpoints released by the
organisers (ml-jku/batchbench-baselines; trained on the eight public training
sources, source 2 for selection). BatchNorm statistics are taken from each test
plate together with 32 of that plate's DMSO negative controls, exactly as in the
official CS-ARM-BN submission. Logits are averaged over 4 flips and 3 seeds.

Post-processing (plate_ot.py) uses only (source, batch, plate) identifiers:
plate-type routing, training-prior correction and per-plate Sinkhorn balancing.
No data from sources 4, 6, 9 or 13 is used anywhere.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SUBMISSION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SUBMISSION_DIR))

import numpy as np
import torch

from data_loading import TransformedImageDataset, make_data_loader
from image_transforms import create_image_transform
from model import NUM_CLASSES, create_resnet
from plate_ot import EnsembleConfig, PostConfig, ensemble_postprocess, postprocess

PROBST_DIR = SUBMISSION_DIR / "third_party" / "probst"

CHECKPOINTS = [SUBMISSION_DIR / "models" / f"cs_arm_bn_{s}.pt" for s in (0, 42, 645)]
BATCH_SIZE = 256
NEGATIVE_CONTROLS_PER_PLATE = 32
NUM_WORKERS = int(os.environ.get("BB_WORKERS", "8"))
FLIPS = ((), (-1,), (-2,), (-2, -1))

# Values chosen on held-out source 2 (see tools/validate.py); env overrides for ablations.
POST = PostConfig(
    prior_alpha=float(os.environ.get("BB_PRIOR_ALPHA", "1.0")),
    ot_iters=int(os.environ.get("BB_OT_ITERS", "50")),
    ot_tau=float(os.environ.get("BB_OT_TAU", "1.0")),
    ot_strength=float(os.environ.get("BB_OT_STRENGTH", "1.0")),
)


ENSEMBLE = EnsembleConfig(
    cnn_weight_control=float(os.environ.get("BB_CNN_W_CONTROL", "0.5")),
    cnn_weight_target=float(os.environ.get("BB_CNN_W_TARGET", "0.0")),
    ot_iters=int(os.environ.get("BB_OT_ITERS", "50")),
    ot_tau=float(os.environ.get("BB_OT_TAU", "1.0")),
    ot_strength=float(os.environ.get("BB_OT_STRENGTH", "1.0")),
)
MODE = os.environ.get("BB_MODE", "ensemble")


def feature_model_probs(test_images, test_metadata) -> np.ndarray:
    """(N, 2000) probabilities from the unchanged #3 pipeline (features, per-plate
    robust z, per-source whitening, routing with EM recheck, LDA + boosting)."""
    sys.path.insert(0, str(PROBST_DIR))
    import joblib
    from evaluate import predict as probst_predict, profiles
    from features import extract_array
    ids = np.array([(r[0], r[2]) for r in test_metadata], dtype=str).reshape(-1, 2)
    source, plate = ids[:, 0], ids[:, 1]
    model = joblib.load(PROBST_DIR / "models" / "model.joblib")
    Z, W, tgt = profiles(extract_array(test_images), source, plate)
    out = probst_predict(model, Z, W, tgt, source, plate, NUM_CLASSES) + 1e-6
    return out / out.sum(1, keepdims=True)


class Submission:
    def __init__(self, checkpoints=CHECKPOINTS, flips=FLIPS, post: PostConfig | None = POST):
        torch.manual_seed(0)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        for path in checkpoints:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            m = create_resnet()
            state = torch.load(path, map_location=self.device, weights_only=True)
            m.load_state_dict(state["model_state_dict"])
            m.to(self.device).train()  # train mode: BatchNorm uses each plate batch
            self.models.append(m)
        self.flips = flips
        self.post = post
        self.transform = create_image_transform(training=False)

    def adapt(self, test_images, test_metadata, negcon_images, negcon_metadata) -> None:
        return None  # adaptation happens per plate inside predict()

    @torch.inference_mode()
    def network_probs(self, test_images, test_metadata, negcon_images, negcon_metadata) -> np.ndarray:
        n = len(test_images)
        rows = np.arange(n, dtype=np.int64)
        dataset = TransformedImageDataset(test_images, rows, rows, self.transform, test_metadata)
        neg_rows = np.arange(len(negcon_images), dtype=np.int64)
        neg_dataset = TransformedImageDataset(
            negcon_images, neg_rows, np.full(len(negcon_images), -1, dtype=np.int64),
            self.transform, negcon_metadata)
        loader = make_data_loader(
            dataset, batch_size=BATCH_SIZE, shuffle=False, workers=NUM_WORKERS,
            prefetch_factor=2, metadata=test_metadata, group_by="plate",
            negative_dataset=neg_dataset, negative_metadata=negcon_metadata,
            negative_samples_per_group=NEGATIVE_CONTROLS_PER_PLATE)
        logits = torch.zeros((n, NUM_CLASSES), dtype=torch.float32)
        for inputs, indices, _ in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            keep = indices >= 0
            acc = None
            for model in self.models:
                for dims in self.flips:
                    x = torch.flip(inputs, dims) if dims else inputs
                    out = torch.log_softmax(model(x).float(), dim=1)
                    acc = out if acc is None else acc + out
            acc = acc / (len(self.models) * len(self.flips))
            logits[indices[keep]] = acc[keep.to(acc.device)].cpu()
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, test_images, test_metadata, negcon_images, negcon_metadata) -> np.ndarray:
        if len(test_images) != len(test_metadata):
            raise ValueError("test_images and test_metadata must have equal length.")
        if not len(test_images):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        probs = self.network_probs(test_images, test_metadata, negcon_images, negcon_metadata)
        if MODE == "ensemble" and self.post is not None:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            feat = feature_model_probs(test_images, test_metadata)
            return ensemble_postprocess(feat, probs, test_metadata, ENSEMBLE)
        if self.post is None:
            return probs.astype(np.float32)
        return postprocess(probs, test_metadata, self.post)
