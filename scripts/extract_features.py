"""Compute the CLIP embedding of every tweet text and image, and save them.

Output (git-ignored): data/features/clip_vit_b32.npz, with three arrays:
    image_id   one id per tweet-image pair
    text       text embeddings, shape (pairs, 512)
    image      image embeddings, shape (pairs, 512)
The run time, GPU memory and a sanity check go to results/feature_extraction.json.

Usage, from the repository folder with the project venv:
    python scripts/extract_features.py              all pairs
    python scripts/extract_features.py --limit 200  quick check on 200 pairs, nothing is saved
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from askphoto.data import load_pairs
from askphoto.features import MODEL_NAME, MODEL_REVISION, embed_images, embed_texts, load_clip
from askphoto.paths import CRISISMMD_DIR, DATA_DIR, REPO_ROOT

FEATURES_FILE = DATA_DIR / "features" / "clip_vit_b32.npz"
REPORT_FILE = REPO_ROOT / "results" / "feature_extraction.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only use the first N pairs and save nothing")
    args = parser.parse_args()

    # Every pair of both tasks, once. Sorting makes the order the same on every run.
    pairs = pd.concat([load_pairs("humanitarian"), load_pairs("informative")])
    pairs = pairs.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    if args.limit:
        pairs = pairs.head(args.limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_clip(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start = time.time()
    text = embed_texts(pairs["text"].tolist(), model, processor, device)
    image = embed_images([CRISISMMD_DIR / path for path in pairs["image_path"]], model, processor, device)
    seconds = time.time() - start

    # Sanity check: a text should be closer to its own image than to a random other image.
    shuffled = np.random.default_rng(0).permutation(len(pairs))
    report = {
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "pairs": len(pairs),
        "seconds": round(seconds, 1),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        "mean_cosine_own_image": round(float((text * image).sum(axis=1).mean()), 4),
        "mean_cosine_random_image": round(float((text * image[shuffled]).sum(axis=1).mean()), 4),
    }
    print(json.dumps(report, indent=2))

    if args.limit:
        print("Quick check only: nothing was saved.")
        return
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES_FILE, image_id=pairs["image_id"].to_numpy(dtype=str), text=text, image=image)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {FEATURES_FILE} and {REPORT_FILE}")


if __name__ == "__main__":
    main()
