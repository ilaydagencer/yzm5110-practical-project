# Experiment log

Every run is recorded here, including failed ones. Runs on the test set are marked **TEST**.

| ID | Date | Commit | What was run | Split | Result | Notes |
|---|---|---|---|---|---|---|
| R001 | 2026-11-29 | a948749 | `scripts/extract_features.py --limit 200` | first 200 pairs | 9.9 s, peak GPU memory 870 MB; mean cosine of a text with its own image 0.289, with a random image 0.194 | Quick check of CLIP before the full run; nothing saved |
| R002 | 2026-11-29 | a948749 | `scripts/extract_features.py` | all 18,081 pairs | 834 s (14 min) on the RTX 3050 Ti Laptop GPU, peak GPU memory 1.2 GB; mean cosine own image 0.285, random image 0.181 | Features saved to `data/features/` (not in Git); details in `results/feature_extraction.json` |
