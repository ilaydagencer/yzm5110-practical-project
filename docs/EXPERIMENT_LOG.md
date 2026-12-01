# Experiment log

Every run is recorded here, including failed ones. Runs on the test set are marked **TEST**.

| ID | Date | Commit | What was run | Split | Result | Notes |
|---|---|---|---|---|---|---|
| R001 | 2026-11-29 | a948749 | `scripts/extract_features.py --limit 200` | first 200 pairs | 9.9 s, peak GPU memory 870 MB; mean cosine of a text with its own image 0.289, with a random image 0.194 | Quick check of CLIP before the full run; nothing saved |
| R002 | 2026-11-29 | a948749 | `scripts/extract_features.py` | all 18,081 pairs | 834 s (14 min) on the RTX 3050 Ti Laptop GPU, peak GPU memory 1.2 GB; mean cosine own image 0.285, random image 0.181 | Features saved to `data/features/` (not in Git); details in `results/feature_extraction.json` |
| R003 | 2026-11-29 | 2591689 | `scripts/train_baselines.py` | train → dev, agreeing pairs | Humanitarian macro-F1: text 0.661, image 0.710, text+image concat 0.803, late fusion 0.757. Informative: 0.837, 0.878, 0.880, 0.909 | The photo helps more in the humanitarian task (+0.14); this choice is recorded in D7. Full table: `results/baselines_dev.csv` |
| R004 | 2026-12-01 | 29a695d | `scripts/evaluate_policies.py` | train → dev, agreeing humanitarian pairs | Never 0.661, Always 0.803. At 30% budget: learned 0.754 (gain recovered 0.66), text uncertainty 0.720 (0.42), random 0.700 (0.27). Area under the curve: 0.768, 0.755, 0.729 | The photo fixes the text decision for 15.1% of train and 13.7% of dev pairs. The learned curve dips from 0.766 at 20% to 0.754 at 30%. A one-off per-class check showed the dip is in "affected individuals" (F1 0.62 → 0.52, only 16 dev pairs), while accuracy still rises (0.821 → 0.826). Took 18 s. Full table: `results/policies_dev.csv` |
