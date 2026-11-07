"""CS-ARM-BN seed ensemble with dihedral flip test-time augmentation.

Why this should beat a single CS-ARM-BN model
---------------------------------------------
* Seed ensemble: the three released CS-ARM-BN checkpoints (seeds 0, 42, 645)
  were trained independently. Averaging their class probabilities reduces the
  variance of the 2,000-way classifier, which is large for a ResNet-18 trained
  from scratch on few images per compound.
* Flip TTA: cell images have no preferred orientation, and the baselines were
  trained with random horizontal/vertical flips, so the four flip views
  (identity, H, V, H+V) are in-distribution. Averaging them gives a cheap,
  rotation-robust prediction.
* Per-plate BatchNorm adaptation with matching negative controls (CS-ARM-BN)
  is kept unchanged for every model and every view, so each forward pass still
  normalises with the statistics of one coherent experimental domain.

Nothing is trained on test data and no labels are used.
"""

from __future__ import annotations

from pathlib import Path
import sys

SUBMISSION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SUBMISSION_DIR))

import numpy as np
import torch
from tqdm import tqdm

from data_loading import TransformedImageDataset, make_data_loader
from image_transforms import create_image_transform
from model import NUM_CLASSES, create_resnet


CHECKPOINT_DIR = SUBMISSION_DIR / "models"
CHECKPOINT_GLOB = "cs_arm_bn_*.pt"

BATCH_SIZE = 256
NEGATIVE_CONTROLS_PER_PLATE = 32
NUM_WORKERS = 8
PREFETCH_FACTOR = 2
INFERENCE_GROUP_BY: str | None = "plate"

# Flip views: dims to flip on an NCHW tensor. () is the identity view.
TTA_FLIPS: tuple[tuple[int, ...], ...] = ((), (3,), (2,), (2, 3))


def _load_models(device: torch.device) -> list[torch.nn.Module]:
    paths = sorted(CHECKPOINT_DIR.glob(CHECKPOINT_GLOB))
    if not paths:
        raise FileNotFoundError(
            f"No checkpoints matching {CHECKPOINT_GLOB} in {CHECKPOINT_DIR}."
        )
    models = []
    for path in paths:
        model = create_resnet()
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        # Train mode: BatchNorm uses the statistics of each per-plate batch.
        model.train()
        models.append(model)
    return models


class Submission:
    def __init__(self, group_by: str | None = INFERENCE_GROUP_BY):
        torch.manual_seed(0)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = _load_models(self.device)
        self.transform = create_image_transform(training=False)
        self.group_by = group_by

    def adapt(self, test_images, test_metadata, negcon_images, negcon_metadata) -> None:
        # Adaptation happens online in predict() through per-plate BN statistics.
        return None

    def predict(self, test_images, test_metadata, negcon_images, negcon_metadata) -> np.ndarray:
        if len(test_images) != len(test_metadata):
            raise ValueError("test_images and test_metadata must have equal length.")
        if len(negcon_images) != len(negcon_metadata):
            raise ValueError("negcon_images and negcon_metadata must have equal length.")
        if not len(test_images):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)

        rows = np.arange(len(test_images), dtype=np.int64)
        dataset = TransformedImageDataset(
            test_images, rows, rows, self.transform, test_metadata
        )
        neg_rows = np.arange(len(negcon_images), dtype=np.int64)
        negcon_dataset = TransformedImageDataset(
            negcon_images,
            neg_rows,
            np.full(len(negcon_images), -1, dtype=np.int64),
            self.transform,
            negcon_metadata,
        )
        loader = make_data_loader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            workers=NUM_WORKERS,
            prefetch_factor=PREFETCH_FACTOR,
            metadata=test_metadata,
            group_by=self.group_by,
            negative_dataset=negcon_dataset,
            negative_metadata=negcon_metadata,
            negative_samples_per_group=NEGATIVE_CONTROLS_PER_PLATE,
        )

        probabilities = torch.zeros((len(dataset), NUM_CLASSES), dtype=torch.float32)
        n_views = len(self.models) * len(TTA_FLIPS)

        for inputs, indices, _ in tqdm(loader):
            inputs = inputs.to(self.device, non_blocking=True)
            mask = indices >= 0
            mask_dev = mask.to(self.device)
            batch_probs = torch.zeros(
                (int(mask.sum()), NUM_CLASSES), device=self.device
            )
            with torch.inference_mode():
                for model in self.models:
                    for dims in TTA_FLIPS:
                        view = torch.flip(inputs, dims) if dims else inputs
                        logits = model(view)[mask_dev]
                        batch_probs += torch.softmax(logits.float(), dim=1)
            probabilities[indices[mask]] = (batch_probs / n_views).cpu()

        return probabilities.numpy().astype(np.float32, copy=False)
