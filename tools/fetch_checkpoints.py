"""Fetch the official CS-ARM-BN checkpoints (ml-jku/batchbench-baselines @ edc3da50132f789d9d36373a410839d1702fff2c) and verify them."""
import hashlib, sys, urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ml-jku/batchbench-baselines/edc3da50132f789d9d36373a410839d1702fff2c/models/cs_arm_bn/"
SHA256 = {
    "cs_arm_bn_0.pt": "7f2830daa40da775aa32ce1c48ea384a38d20196c27e3f201e1f68777fbabfd6",
    "cs_arm_bn_42.pt": "423f15acb2b3b896558bf155f8e6d9d3624660b63808e8d9363c6c0dddab3a1f",
    "cs_arm_bn_645.pt": "4ca7183f1918d841e5ff6b63eef6ecb2fd411c8b0f4d3ac86e4f2c851d485a3f",}
out = Path(sys.argv[1] if len(sys.argv) > 1 else "models")
out.mkdir(parents=True, exist_ok=True)
for name, digest in SHA256.items():
    data = urllib.request.urlopen(BASE + name, timeout=600).read()
    got = hashlib.sha256(data).hexdigest()
    if got != digest:
        raise SystemExit(f"checksum mismatch for {name}: {got}")
    (out / name).write_bytes(data)
    print("ok", name, len(data))
