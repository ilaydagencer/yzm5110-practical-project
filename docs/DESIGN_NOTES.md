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

## Open question

What should the main task be: the humanitarian category (5 classes) or informative / not
informative (2 classes)? This will be decided on the validation set. In the agreeing
humanitarian pairs, "affected individuals" is rare (98 train, 16 dev, 15 test pairs), so its
score will be noisy (`results/class_counts.csv`).
