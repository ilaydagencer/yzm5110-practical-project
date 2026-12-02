# Data and model licences

## CrisisMMD v2.0

- Paper: Firoj Alam, Ferda Ofli and Muhammad Imran. *CrisisMMD: Multimodal Twitter Datasets from
  Natural Disasters.* ICWSM 2018. <https://arxiv.org/abs/1805.00713>
- Official copy (Qatar Computing Research Institute):
  <https://huggingface.co/datasets/QCRI/CrisisMMD>
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  (<https://creativecommons.org/licenses/by-nc-sa/4.0/>).

This repository does **not** contain CrisisMMD images or tweet texts. The scripts download them
from the official copy into the git-ignored `data/` folder.

## Files derived from CrisisMMD

Features, predictions and trained model weights computed from CrisisMMD are derived from it.
When they are shared, they are shared under CC BY-NC-SA 4.0, with attribution, for
non-commercial use only. Aggregate result tables contain no tweet text and no images. The demo
model file `models/askphoto_demo.joblib` is one of these derived files.

## Demo examples

The example report texts in the demo are written by the author and are not taken from Twitter.
The repository contains no example photos. If a git-ignored `data/demo_photos/` folder exists,
the demo shows its photos as samples; on the author's laptop these come from CrisisMMD and are
not shared.

## Pretrained model

The image and text encoder is CLIP ViT-B/32 (`openai/clip-vit-base-patch32`), released by OpenAI
under the MIT licence (<https://github.com/openai/CLIP>). Its weights are downloaded when the code
runs and are not stored in this repository.

## Citation

```bibtex
@inproceedings{alam2018crisismmd,
  title     = {CrisisMMD: Multimodal Twitter Datasets from Natural Disasters},
  author    = {Alam, Firoj and Ofli, Ferda and Imran, Muhammad},
  booktitle = {Proceedings of the 12th International AAAI Conference on Web and Social Media (ICWSM)},
  year      = {2018}
}
```
