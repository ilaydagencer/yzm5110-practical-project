# Design notes

The main decisions and why they were made. New decisions are added at the end.

## D1 — Topic (2026-11-29)

Text-first triage of disaster reports. The system reads the text and asks for a photo only when
the photo is likely to change the decision.

**Why.** The problem has a clear user and a clear decision. I found no crisis-triage work that
decides whether to ask for the photo. I dropped other topics because close work already existed
(for example CrisisAlign; Chiu et al., 2020; Azizi, 2026) or because the data was not ready.

## D2 — Data: CrisisMMD v2.0 (2026-11-29)

**Why.** Each tweet has both a text and an image, and each is labelled separately, so real
text–image conflicts can be tested. The licence is CC BY-NC-SA 4.0 and the download is about 1.9 GB.

**Limitation.** Tweets stand in for reports sent through an emergency app.

## D3 — Model: frozen CLIP ViT-B/32 with small classifiers (2026-11-29)

**Why.** It fits a 4 GB GPU, and text and images share one embedding space. Only the small
classifiers are trained, so they are quick to retrain and easy to explain.

## D4 — Evaluation by simulation (2026-11-29)

The system first sees only the text. The image is shown only if the system asks for it.

**Why.** The simulation is reproducible, and there is no time for a study with real users. This
is reported as a limitation.

## D5 — The test set is used once (2026-11-29)

All choices are made on the validation set. The test set is run once, at the end.

## D6 — Labels: agreeing pairs for the main task, disagreeing pairs for the conflict test (2026-11-29)

Each tweet-image pair has a text label and an image label, which were given separately. The two
labels agree in 45% of the humanitarian pairs and in 70% of the informative pairs
(`results/data_summary.csv`).

- **Main task:** pairs whose two labels agree, because there the correct team is clear. Ofli et
  al. (2020) did the same.
- **Conflict test:** pairs whose labels disagree. These are real cases of a photo that
  contradicts the text.
- **Where the labels come from:** both labels come from the per-event TSV files. The "label" field
  of the Hugging Face JSON files is not used, because for disagreeing pairs it sometimes holds the
  text label and sometimes the image label.
- **Dropped pairs:** one test pair without labels is dropped.
- **No leakage:** no tweet appears in more than one split.

## D7 — Main task and classifiers (2026-11-29)

**Main task: the humanitarian category (5 classes).**
- On dev, the photo raises macro-F1 from 0.661 (text only) to 0.803. In the informative task the
  rise is smaller, from 0.837 to 0.909 (`results/baselines_dev.csv`).
- The larger gain leaves more room for deciding when a photo is worth asking for, and the five
  classes match the idea of routing a report to the right team.
- The informative task stays only as a comparison in the baseline table.
- Note: "affected individuals" is rare among the agreeing pairs (98 train, 16 dev, 15 test), so
  its score will be noisy (`results/class_counts.csv`).

**Classifiers.**
- Each classifier is a logistic regression on the CLIP embeddings, with balanced class weights.
- The text + image model puts the two embeddings side by side. On humanitarian dev it beats
  averaging the two single-modality models (0.803 vs 0.757).
- When there is no photo, the text-only model decides.

## D8 — The learned photo-request policy (2026-12-01)

A small model reads the text and predicts whether the photo will turn a wrong text-only decision
into a right one. Reports with the highest predictions are asked for a photo.

- **Input:** the text embedding and the text-only class probabilities. It never sees the photo.
- **Target:** "the photo fixes the decision". This is true for 15% of the train pairs.
- **Training:** the target is computed from predictions on pairs the models did not see
  (5 folds, the pairs of one tweet in the same fold). Predictions on training pairs are too good:
  the target would then be true for only 7% of the pairs, against 14% on dev.
- **Settings:** the same logistic regression as in D7. Nothing was tuned on dev.
- **Oracle:** a hindsight policy that knows the answer. It is shown only as an upper reference.

**Why.** Text uncertainty asks when the text model is unsure, but the photo cannot fix every
unsure case. The learned policy aims directly at the cases where the photo changes the decision.

## D9 — Damaged photos (2026-12-01)

Four kinds of damage at three strengths: blur, darkness, JPEG compression and noise.

- **Where:** the damage is applied to the 224 × 224 view that CLIP sees, so a strength means the
  same for a small and a large photo.
- **Strengths:** blur, JPEG and noise use severities 1, 3 and 5 of ImageNet-C (Hendrycks and
  Dietterich, 2019). Darkness is not in ImageNet-C; it keeps 50%, 30% or 10% of the brightness.
- **Repeatable:** the noise of each photo comes from a fixed seed.
- **Quality check:** the brightness and sharpness of every damaged photo are saved too.

**Why.** Photos sent during a disaster are often taken at night or without power (dark), in a
hurry (blurred), on a slow network (compressed) or in low light (noisy).

## D10 — Checks on a photo that arrives (2026-12-01)

Chosen on dev after the trials in R006. The limits come from the clean dev pairs and stay fixed
for the test run. A photo that is "not used" leaves the decision to the text-only model; in the
demo, the reporter is asked again.

- **Quality check:** the photo is not used if it is blurrier or noisier than 99.5% of clean
  photos (sharpness outside the 0.5% tails). A brightness check was dropped, because dark photos
  still helped.
- **Match check:** the photo is not used if its CLIP cosine with the text is in the lowest 5% of
  clean pairs. It catches photos that are about something else.
- **Conflict flag:** the text-only and image-only models disagree (`conflict_score`). It only
  warns the operator. Discarding flagged photos throws away many useful photos too, because a
  photo that corrects the text often disagrees with it.

**Why.** Each check is simple and can be explained to an operator. In R006, other options were
worse: a brightness check, a check of how unusual the CLIP embedding is, and a confidence check.

## D11 — The demo (2026-12-02)

- **One small model file in Git.** `scripts/export_demo_model.py` saves the classifiers, the
  learned policy, the ask threshold and the check limits in one small file (133 KB), so the demo
  runs without the 1.9 GB dataset. The file is derived from CrisisMMD (CC BY-NC-SA 4.0) and gives
  the same dev results as the robustness run (R014; R007 before D12–D13).
- **Ask threshold.** The lowest policy score that is still asked when 30% of the dev reports are
  asked (0.476; 0.563 before D12–D13).
- **No dataset photos in Git.** Tweet photos belong to their authors. The demo shows sample photos
  only if `data/demo_photos/` exists on the computer.
- **A photo is optional.** Without a photo, the team comes from the text.
- **The decision is explained.** The page shows the photo decision, the team, and how the decision
  was made, so an operator can see why a photo was asked for.

**Why.** The demo has to be easy to run for the course without sharing the data.

## D12 — Regularisation chosen on train (2026-12-02)

Every classifier first used the default setting C = 1. A check before the test run showed that
this let the models overfit the 512 or 1,024 numbers of each pair.

- **How it is chosen:** 5-fold cross-validation on the train split, with the pairs of one tweet
  in one fold, over C from 0.0003 to 1 (`scripts/choose_regularisation.py`). Dev and test are not
  used.
- **Chosen:** text C = 0.01, image C = 0.003, text + image C = 0.03. The cross-validated macro-F1
  on train rises from 0.697 to 0.737 (text), 0.736 to 0.786 (image) and 0.838 to 0.860
  (text + image) (`results/regularisation_cv.csv`).
- **Fusion (D7) is kept:** with these settings, putting the two embeddings side by side still beats
  averaging the two single-modality models in train cross-validation (0.860 against 0.848). On
  dev, averaging is 0.003 higher, which is within noise.

**Why.** A fair comparison needs well-tuned baselines, and a better text + image model is what a
requested photo is for.

## D13 — Inputs of the learned policy (2026-12-02)

In D8 the policy saw the 512-number text embedding and the text-only probabilities. A nested
cross-validation on train showed that this policy is worse than the simple text-uncertainty rule:
it overfits the embedding (`scripts/compare_policy_designs.py`, `results/policy_designs.csv`).

- **New inputs:** seven numbers from the text-only model: its five class probabilities, their
  entropy, and the gap between the two most likely classes (`policy_features`). The target is
  unchanged: will the photo turn a wrong text-only decision into a right one?
- **Choice:** on train, three designs on these seven numbers (logistic regression, the same with
  the predicted class added, and gradient boosting) are within 0.002 of each other in area under
  the curve, and all beat text uncertainty (0.843–0.845 against 0.838). We keep the simplest,
  logistic regression. Dev agrees (0.830 against 0.824).

**Why.** The value of a photo depends on how unsure the text model is and between which teams it
hesitates. Seven numbers capture this and are easy to explain; the full embedding added noise.

## D14 — Wrong photos: the checks stay, the test gets more realistic (2026-12-02)

A wrong photo, one that belongs to another report, passes the checks of D10 about a third of the
time. A learned wrong-photo detector was tried: a logistic regression trained on train with
genuine photos against photos swapped in from a report of another class, on four signals (the
text–photo match, the conflict score and the confidence of each model).

- **It separates wrong photos better:** AUROC on dev 0.979, against 0.956 for the match alone.
- **But it also rejects useful photos.** A photo that corrects the text usually disagrees with it,
  so the conflict signal pushes these photos out too. With 5% of the genuine requested photos
  rejected, normal reports score 0.826, against 0.837 with the current checks. Without the
  conflict signal, the detector is no better than the match check.
- **Decision:** keep the checks of D10.
- **More realistic test:** in the robustness tests, 25%, 50% or 100% of the requested photos are
  wrong; before, only 100%. On dev, with the checks, the system stays above Never up to 50% wrong
  photos (0.754 against 0.712) and falls below it only when every requested photo is wrong (0.672).

**Why.** Stopping more wrong photos always costs useful photos, and under realistic shares of
wrong photos the current balance is better. In practice the reporter would be asked for a new
photo, and the time and place stored in a photo could be checked; this is left for future work.

## D15 — The evaluation package (2026-12-13)

The lecturer asked every practical-project report to contain six items. Where each one is:

1. **Claim and scope**, with what was not tested: `docs/PROTOCOL.md`.
2. **Cheap baselines and blind controls:** text only, image only and the text-uncertainty rule;
   random asking and wrong (shuffled) photos. All run through the same scripts, and the scores
   come from human labels.
3. **Paired results with uncertainty:** every policy on the same 1,000 bootstrap resamples of the
   test pairs, and 20 seeds for Random (`scripts/evaluate_criteria.py`).
4. **Errors by stage:** every wrong decision is put in one of four stages
   (`scripts/analyse_errors.py`).
5. **Resources:** time per stage at P50 and P95 on the CPU and the GPU, tokens, photo data,
   reporters asked again, memory and sizes (`scripts/measure_resources.py`).
6. **One-command reproduction:** `scripts/reproduce.py`, with pinned data and CLIP revisions,
   `requirements.lock.txt`, and every pair's predictions saved.

**Why.** With these items, someone else can check the claim without trusting the author.

## D16 — Photos repeated between the splits (2026-12-13)

The same photo is often shared again by other accounts, so a dev or test photo can be a resized or
recompressed copy of a train photo. Only the inputs were checked, not the labels or the scores.

- **Tweets and texts:** no dev or test tweet is also in train, and only one text in each split
  repeats a train text (ignoring case and signs).
- **Photos:** a photo counts as repeated if its CLIP cosine with a train photo is at least 0.95
  (`askphoto.overlap`). This marks 9.0% of the dev and 7.2% of the test pairs; only 1.2% and 0.8%
  are the same file. On the test split the share is 15.7% at 0.90 and 2.1% at 0.99. In five dev
  pairs just above 0.95, two were the same photo and three were near-identical satellite images
  of a hurricane; copies of the same photo also occur a little below 0.95, so no limit is perfect.
- **What is reported:** the criteria are judged on all pairs, as planned, and the main results
  are also given without the repeated pairs. On dev, the conclusions do not change: the learned
  policy at 30% is 0.081 above random without them (0.091 with them) and keeps 97% of the gain.

**Why.** If the image model has seen a near copy of a test photo, the photo can look more useful
than it would be for a new report.

## D17 — The demo tells the story (2026-12-13)

The final presentation is a demo, not a report, so the page itself has to show the use case, the
solution and how well it works.

- **Three views:** the problem (who the system is for, what goes wrong without it, how it works),
  the console, and the results of the single test run in the words of the use case: photos asked
  for, photo data, reports sent to the wrong team, and time per report.
- **Results from the files:** the results view reads `results/` when the demo starts, so it always
  shows the committed test results; if they are missing, it says so.
- **The chart:** macro-F1 against the share of reports asked for a photo. Its three colours were
  checked for colour blindness and contrast on the light and the dark surface; a legend, a direct
  label, the values on hover and a table view mean that no value depends on colour alone.
- **Time of each step:** the console shows how long each step took. CLIP runs on the CPU by
  default, about 40 ms per report and 170 ms with a photo: the laptop GPU sleeps when idle and
  needs about half a second to wake up (R025). `ASKPHOTO_DEVICE=cuda` uses the GPU anyway.
- **Examples in the order of the story:** two clear reports that need no photo, then three
  unclear ones that do; with the first sample photo, one of them shows the conflict warning.
- **A guided demo** (added 2026-12-15): five scenarios, each run with one click, fill in a report
  and a photo and say what to notice: no photo needed, the photo decides, the quality check, the
  match check and the conflict warning. In a live demo, nothing depends on clicking the right
  photo.
- **A slider over the share of photos** (added 2026-12-15): it moves the chosen share on the chart
  and shows the photos per 1,000 reports, the macro-F1 and the share of the photo's benefit kept,
  read from the same test curve. It lets the viewer see that asking for more than about 30% of the
  photos adds little.

**Why.** The lecturer judges the demo: the use case, the problem, the model and its modalities,
and its performance have to be visible without the report.

## D18 — A Hugging Face Space of the demo (2026-12-15)

- **Built from this repository.** `scripts/build_space.py` copies the files the demo needs and writes
  the Space card, whose numbers are read from the committed test results. The Space therefore never
  drifts from GitHub.
- **A plain copy works.** The demo puts `src/` on the Python path, so the Space needs no install
  step, and the Gradio version is fixed in the card.
- **ZeroGPU hardware, CLIP on the CPU.** A free account can host a Gradio Space only on ZeroGPU,
  which lends a shared GPU to a function marked with `spaces.GPU`. A visitor who is not signed in
  gets only a few GPU runs a day: when the demo asked for the GPU at every report, it stopped after
  a few tries with "ZeroGPU quota exceeded" (R027). CLIP therefore runs on the Space's CPU, where a
  report takes about 10 to 40 ms. One GPU function is kept but never called, in case ZeroGPU expects
  one; `ASKPHOTO_DEVICE=cuda` still lends the GPU to each report. ZeroGPU needs PyTorch 2.8 or newer,
  so the Space uses 2.8.0 while the experiments used 2.3.1.
- **Address:** <https://huggingface.co/spaces/ilaydagencer/askphoto>.
- **Public-domain sample photos.** CrisisMMD photos belong to their authors and are not shared. The
  samples are a FEMA photo of Hurricane Katrina (2005, not one of the CrisisMMD disasters), its
  blurred and noisy versions made with `askphoto.corruptions`, and a photo of a cat. With the demo
  examples, they show a photo that changes the team, two photos that fail the quality check, one
  that fails the match check and a conflict warning (R026).
- **Licence.** The Space follows CC BY-NC-SA 4.0, because it contains the model file derived from
  CrisisMMD; the code stays MIT.

**Why.** The lecturer recommends Hugging Face Spaces: a link lets anyone try the system without
installing anything.

## D19 — The report (2026-12-15)

- **Built from the results.** `report/build_report.py` reads every number in the text and the tables
  from `results/`, and `report/make_figures.py` draws the figures from the same files, so the report
  cannot drift from the results. Word only fits the tables and writes the PDF (`report/export_pdf.py`).
- **Structure.** The sections follow the six items of the evaluation package (D15), and a table on the
  first page says where each one is. English, Times New Roman 12 and A4, as in the research report.
- **In Git:** the PDF, the scripts and the figures. The Word file is rebuilt by the script.
- **After the test run.** The report uses the test results as they are; nothing was run on test again.

**Why.** The final session is a demo, but the report is part of the submission; building it from the
result files keeps every number checkable.

## D20 — Following the project description (2026-12-15)

The lecturer shared the project description, `practical-project-description.pdf`. A check against it
led to these changes, all after the test run and none of them to the system or its results:

- **Report.** Renamed `Gencer_YZM5110_Practical.pdf`, as the description asks, and reordered along its
  seven suggested parts. New: a novelty statement that answers its four questions; the closest tools and
  projects in the comparison table (Disaster-Triaging, CivicTriage, CrisisAlign); why text and photo, the
  access conditions and the difference between training and deployment inputs; an ablation table built
  from the existing results; randomness and repeats; the confusions among the test errors; conclusions.
- **Failure analysis.** The confusions are counted from the saved test predictions
  (`results/predictions_test.csv`). Nothing was run on test again and nothing was chosen from it (R028).
- **CrisisAlign.** Its review score is the same as our conflict score, so the warning is not claimed as
  new (`REUSE.md`).
- **Small runnable example.** `scripts/example.py` runs the guided scenarios without the dataset.
- **README.** Where the settings and seeds are, the resources needed, the external services and the
  limits of reproducibility.

**Why.** The description is what the project is graded against; each of its requirements now has a
place in the report and the repository.

