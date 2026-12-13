# Evaluation protocol (pre-registered)

Written on 29 November 2026, before any photo-request policy was built or run. It fixes what
will be measured on the test split and what counts as success. A later change to this file must
be committed with its reason before the test run. A change made after the test run is reported as
a post-hoc change.

## Data

- Task: humanitarian category, 5 classes (design note D7).
- Main evaluation: pairs whose text and image labels agree (D6). Train is used for fitting, dev
  for every choice, and test **once**, at the end.
- Conflict test: pairs whose text and image labels disagree.

## Photo-request policies

Each policy sees only the text and decides whether to ask for the photo. If it asks, the
text + image model decides; otherwise the text-only model decides (D7). Every policy is compared
at the same share of reports asked (the "budget").

| Policy | Asks for the photo when |
|---|---|
| Never | never (text only) |
| Always | always |
| Random | at random |
| Text uncertainty | the text-only model is least sure (lowest top probability) |
| **Learned (ours)** | a small model, trained on the train split, predicts that the photo will turn a wrong text-only decision into a right one |

## Metrics

- Macro-F1 at budgets of 10%, 20%, 30%, 40% and 50%, and the full curve from 0% to 100%.
- Gain recovered at 30%: (F1 of the policy − F1 of Never) / (F1 of Always − F1 of Never).
- 95% intervals from 1,000 bootstrap resamples of the test pairs. Random is averaged over 20 seeds.

## Robustness tests

- **Missing:** the requested photo does not arrive for 25%, 50% or 100% of the requests. The text-only
  model then decides.
- **Corrupted:** the photo is blurred, darkened, JPEG-compressed or noisy, at three strengths.
- **Conflicting:** the photo comes from a report of another class (swapped), and the natural
  conflict pairs with disagreeing labels.

## Success criteria (checked on test)

1. At 30% budget, Learned has a higher macro-F1 than Random, with the 95% interval of the
   difference above 0.
2. At 30% budget, Learned recovers at least half of the photo gain (gain recovered ≥ 0.5).
3. Learned is compared with Text uncertainty at 30% budget and the result is reported either way.
4. With missing photos, macro-F1 is never more than 0.01 below Never.
5. A conflict flag separates the natural conflict pairs from the agreeing pairs with AUROC ≥ 0.70.

Each criterion is reported as met or not met. Criteria that are not met are reported as they are.

## Added on 1 December 2026, before the test run

The test run also reports the checks of design note D10 (quality check, match check and the
conflict flag as a warning) in every robustness test. Their limits are taken from the clean dev
pairs and are not changed on test. These are extra results; the criteria above do not change.

## How the test run is done (added on 2 December 2026, before the test run)

The test split is used only by the scripts that produced the dev results, with `--split test`,
in this order:

1. `scripts/extract_corrupted_features.py --split test`: the damaged test photos.
2. `scripts/evaluate_policies.py --split test`: the curve of every policy.
3. `scripts/evaluate_robustness.py --split test`: the robustness tests, with the limits from dev.
4. `scripts/evaluate_criteria.py --split test`: the 95% intervals and the five criteria.

Every policy is scored on the same 1,000 resamples, so the differences between policies are
paired. For criterion 5, the agreeing pairs and the conflict pairs are resampled separately.
Criterion 4 uses the mean over 20 seeds and has no interval. Step 4 was first run on dev, where it
reproduced the dev results exactly.

## Changes before the test run (added on 2 December 2026)

Two choices were improved before the test run. Both were made on the train split only, with
dev as a check (design notes D12 and D13):

- The regularisation of every classifier is chosen by cross-validation on train.
- The learned policy sees seven numbers from the text-only model instead of the text embedding.
  It still predicts whether the photo will turn a wrong text-only decision into a right one.

The robustness tests also include partly wrong photos: 25% and 50% of the requested photos come
from a report of another class, next to the case where all of them do (D14). The checks of D10 do
not change.

The criteria do not change. The test run also reports two extra results: the learned policy with
its threshold fixed on dev, as in the demo, with the share of reports it actually asks for; and
the F1 of every class.

## Claim, scope and extra outputs (added on 13 December 2026, before the test run)

**Claim.** On the CrisisMMD humanitarian test pairs whose text and image labels agree, the
learned policy, which reads only the text and asks for the photo of 30% of the reports, beats
asking at random (the 95% interval of the paired difference is above 0) and keeps at least half
of the macro-F1 gain of asking for every photo (criteria 1 and 2). The claim is false if either
part fails.

**Baselines and controls.** Never is the text-only model and Always the text + image model. Text
uncertainty is a strong rule that needs no training. Random asking does not look at the report,
and in the wrong-photo test the photo comes from a report of another class (a shuffled control).
All of them run through the same scripts on the same pairs, and every score comes from the human
labels of CrisisMMD; no model judges another.

**Scope.** English tweets with one photo, from seven disasters of 2017 (CrisisMMD v2.0); five
humanitarian classes; frozen CLIP ViT-B/32 embeddings and logistic regression; one laptop with an
NVIDIA RTX 3050 Ti Laptop GPU.

**Not tested:**
- how real reporters respond when they are asked: whether and how fast they send a photo, and
  which one (missing and wrong photos are simulated);
- other languages, other kinds of disaster, later years and other data sets;
- real camera faults (only synthetic blur, darkness, JPEG compression and noise), and edited or
  generated photos;
- how operators act on the conflict warning;
- speed, battery and network use on phones;
- video, audio, location and time stamps;
- fine-tuning CLIP or other encoders;
- the informative task, beyond the baselines.

**Extra outputs.** The criteria do not change. The test run also:
- saves every pair's predictions (`results/predictions_test.csv`);
- puts every wrong decision of each policy at 30% in the stage where it arises: both models are
  wrong, the photo was not asked for, the checks rejected a photo that would have helped, or the
  photo made a right text decision wrong (`results/error_stages_test.csv`).

This adds a fifth step to the test run, `scripts/analyse_errors.py --split test`. One command
runs all five steps: `python scripts/reproduce.py --split test`.

Resource use does not depend on the labels, so it is measured on dev inputs with the demo system
(`scripts/measure_resources.py`): the time of each stage at the median (P50) and the 95th
percentile (P95) on the CPU and the GPU, CLIP tokens of the texts and the photos, photo data,
reporters asked again after a failed check, memory and model sizes.

## Last additions before the test run (added on 13 December 2026)

A last review of what the test run reports led to two extra results. The criteria do not change
and are still judged on all test pairs.

- **Unimodal baselines on test.** The main table also gives the image-only model and late fusion
  (the mean of the text-only and image-only probabilities), on the same 1,000 resamples; the
  per-class table also gives the image-only model.
- **Pairs that repeat a train pair.** A check of the inputs only, without labels or scores, found
  that no test tweet repeats a train tweet and only 1 of 970 test texts repeats a train text, but
  70 test photos (7.2%) are a near copy of a train photo (CLIP cosine of at least 0.95; 8 are the
  same file). The image model may have seen these photos, which could make a photo look more
  useful than it is. The main results are therefore also given without the pairs whose text or
  photo repeats a train pair (`results/without_repeats_test.csv`, design note D16).
