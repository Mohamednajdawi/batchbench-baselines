"""DeepCellMorpho features + routed heads + per-plate OT (see dino_plus_heads.py).

Encoder, per-plate MAD normalisation and per-source Harmony are exactly those of the
DeepCellMorpho-XS baseline (dinov2_linear_base.py); only the classifier changes.
"""

from __future__ import annotations

import numpy as np

from dino_plus_heads import fit_and_predict
from dinov2_linear_base import (
    MAD_EPSILON, NUM_CLASSES, RANDOM_SEED, Submission as BaseSubmission,
    harmony_correct_experimental_batch, mad_normalize_by_group, metadata_plate_group_ids,
)


class Submission(BaseSubmission):
    def predict(self, test_images, test_metadata, negative_control_images=None,
                negative_control_metadata=None) -> np.ndarray:
        if len(test_images) != len(test_metadata):
            raise ValueError("test_images and test_metadata must have equal length.")
        if not len(test_images):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        test_metadata = [tuple(str(v) for v in m) for m in test_metadata]
        features = self._encode(test_images, test_metadata)
        mad_normalize_by_group(features, metadata_plate_group_ids(test_metadata),
                               epsilon=MAD_EPSILON, output=features)
        (tr_X, tr_y, tr_m), (va_X, va_y, va_m) = self.feature_splits
        self.feature_splits = None
        train_X = np.concatenate((tr_X, va_X))          # all nine public sources
        train_y = np.concatenate((tr_y, va_y))
        train_m = tr_m + va_m
        joint = np.concatenate((train_X, features))
        joint_m = train_m + list(test_metadata)
        del tr_X, va_X, features
        by_source: dict[str, list[int]] = {}
        for i, (s, _, _) in enumerate(joint_m):
            by_source.setdefault(s, []).append(i)
        for rows in by_source.values():
            joint[rows] = harmony_correct_experimental_batch(
                joint[rows], [joint_m[i] for i in rows], random_state=RANDOM_SEED)
        n = len(train_X)
        return fit_and_predict(joint[:n], train_y, train_m, joint[n:], list(test_metadata),
                               device=str(self.device))
