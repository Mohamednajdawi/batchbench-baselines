"""Fetch the DeepCellMorpho encoder and bundled training features (Git LFS objects of
ml-jku/batchbench-baselines @ edc3da5) and verify their SHA-256."""
import hashlib, sys, urllib.request
from pathlib import Path

BASE = "https://media.githubusercontent.com/media/ml-jku/batchbench-baselines/edc3da50132f789d9d36373a410839d1702fff2c/"
ASSETS = {
    "models/DeepCellMorpho/pre_trained_DINOv2_ViT_B16.pth": ("26179fb01234652f11c141e727acdb9876eb0beb0f693c6b2e875fdd23d9e162", "/submission/models/pre_trained_DINOv2_ViT_B16.pth"),
    "artifacts/dinov2_vitb16_train_features/train_features.npy": ("e85a5c27f5e3a3267ab68cc224b360ee0e3af36e17cc85c5698ff1211979f2e8", "/submission/training_data/train_features.npy"),
}
for src, (sha, dst) in ASSETS.items():
    h = hashlib.sha256(); Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BASE + src, timeout=1800) as r, open(dst, "wb") as f:
        while chunk := r.read(1 << 22):
            h.update(chunk); f.write(chunk)
    if h.hexdigest() != sha:
        sys.exit(f"checksum mismatch for {src}: {h.hexdigest()}")
    print("ok", src)
