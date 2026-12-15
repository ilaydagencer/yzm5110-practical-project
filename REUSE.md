# Reused components

This file lists what this project takes from elsewhere. Reused items are cited and are not
claimed as new work.

## From my research project

Source: [ilaydagencer/yzm5110-robust-selfmm](https://github.com/ilaydagencer/yzm5110-robust-selfmm),
tag `v1.0-submission`.

- **Finding.** Agreement between the unimodal predictions did not work as a reliability signal,
  which means reliability has to be learned. Here it is used only as motivation.
- **Working habits.** Checking files with SHA-256 and fixing all choices before the test run.
- **Not reused:** the data (CMU-MOSI), the model (Self-MM), the checkpoints and the code.

## External

| Item | Licence | Use |
|---|---|---|
| CrisisMMD v2.0 (Alam, Ofli and Imran, 2018) | CC BY-NC-SA 4.0 | Data |
| CLIP ViT-B/32 (OpenAI) | MIT | Frozen text and image encoder |
| ImageNet-C (Hendrycks and Dietterich, 2019) | Cited; no code used | Strengths of blur, JPEG and noise (D9) |
| CrisisAlign (course project, github.com/Oghuz20/CrisisAlign) | Cited; no code used | Its review score, one minus the dot product of the text and image class distributions, is the same as the conflict score here, so the conflict warning is not claimed as new |

Python libraries, with versions in `requirements.txt`:
- PyTorch (BSD-3-Clause)
- Transformers and Hugging Face Hub (Apache-2.0)
- NumPy, pandas and scikit-learn (BSD-3-Clause)
- Pillow (MIT-CMU)
- tqdm (MPL-2.0 and MIT)
- Gradio (Apache-2.0), for the demo
- pytest (MIT)

## New in this project

- Deciding, report by report, whether to ask for a photo.
- Testing what happens when a requested photo is missing, corrupted or contradicts the text.
- The code, experiments and demo in this repository.
