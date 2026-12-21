#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${1:-/workspace/data}"
PYTHON_BIN="${PYTHON_BIN:-/workspace/weather-seg/.venv/bin/python}"
mkdir -p "${DATA_ROOT}"

echo "Downloading Cityscapes and BDD100K 10K to ${DATA_ROOT} (skipping legacy/bdd100k_seg_2018.zip)..."

"${PYTHON_BIN}" - "${DATA_ROOT}" <<'PY'
import json
import os
import sys
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download
from PIL import Image

from weather_seg.data import (
    BDD100KDataset,
    build_luminance_slices,
    compute_mean_luminance,
    map_label_ids_to_train_ids,
    validate_train_ids,
)

data_root = Path(sys.argv[1])
hf_token = os.environ.get("HF_TOKEN") or None

# 1. Cityscapes (Chris1/cityscapes_segmentation): train + validation splits
cs_root = data_root / "cityscapes"
for split in ("train", "validation"):
    img_dir = cs_root / "images" / split
    mask_dir = cs_root / "masks" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("Chris1/cityscapes_segmentation", split=split, token=hf_token)
    for idx, row in enumerate(ds):
        stem = f"cityscapes_{split}_{idx:05d}"
        img_out = img_dir / f"{stem}.png"
        mask_out = mask_dir / f"{stem}.png"
        if not img_out.exists():
            row["image"].convert("RGB").save(img_out)
        if not mask_out.exists():
            raw_mask = row["semantic_segmentation"]
            train_mask = map_label_ids_to_train_ids(raw_mask, source=stem)
            Image.fromarray(train_mask, mode="L").save(mask_out)
    print(f"Cityscapes {split}: decoded & G1-validated {len(ds)} samples.")

# 2. BDD100K 10K Semantic Segmentation (skip legacy/bdd100k_seg_2018.zip 1.31 GB duplicate)
bdd_root = data_root / "bdd100k"
snapshot_download(
    repo_id="dronefreak/BDD100K-Semantic-Segmentation",
    repo_type="dataset",
    local_dir=str(bdd_root),
    ignore_patterns=["legacy/*", "legacy/**", "*.zip"],
    token=hf_token,
)

# Optional attribute metadata JSONLs (small text files only)
meta_root = data_root / "bdd100k_meta"
for sub_name, repo_id in (
    ("period", "dronefreak/BDD100K-Period-Classification"),
    ("weather", "dronefreak/BDD100K-Weather-Classification"),
):
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(meta_root / sub_name),
        allow_patterns=["*metadata*.jsonl"],
        token=hf_token,
    )

# Validate G1 on BDD100K val and compute deterministic darkest-20% luminance slices
bdd_val = BDD100KDataset(root=bdd_root, split="val")
luma_map = {}
portrait_ids = []
for i in range(len(bdd_val)):
    sample = bdd_val[i]
    validate_train_ids(sample.mask, source=sample.image_id)
    luma_map[sample.image_id] = compute_mean_luminance(sample.image)
    if sample.meta["is_portrait"]:
        portrait_ids.append(sample.image_id)

slices = build_luminance_slices(luma_map, low_light_fraction=0.20)
slices["portrait_ids"] = portrait_ids
slices_path = data_root / "bdd100k_luminance_slices.json"
slices_path.write_text(json.dumps(slices, indent=2) + "\n", encoding="utf-8")
print(
    f"BDD100K val: G1-validated {len(bdd_val)} samples "
    f"({slices['num_low_light']} low_light, {slices['num_daytime']} daytime, "
    f"{len(portrait_ids)} portrait). Saved {slices_path}."
)
PY
