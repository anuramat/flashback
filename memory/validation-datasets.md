---
name: validation-datasets
description: the public datasets that `shake`, the turn of a face and the pictures of labels were checked on, and how to download them without a login
metadata:
  type: reference
---

Used on 2026-12-14; the results are in `docs/outputs.md` and
`docs/todo.md`, the scripts weren't kept.

- **Blur:** Kaggle's `kwentar/blur-dataset`, 350 scenes, each sharp, with
  the camera moved and out of focus. `curl -L
  https://www.kaggle.com/api/v1/datasets/download/kwentar/blur-dataset`
  gets a zip of 1.6 GB without a login; use the top-level `sharp/`,
  `motion_blurred/` and `defocused_blurred/`, with files named
  `N_CAMERA_{S,M,F}`. Its blurs are heavy: mild shake was made from the
  sharp photos, with a blur along a line, then noise and JPEG.
- **Turn of a head:** Hugging Face's `StevenLe456/head-pose`, parquet with
  the image `x` and `y = [tilt, pan]` in degrees, pan from -90 to 90 in
  steps of 15. The dev shell can't read parquet: use a `python3` with
  `pyarrow` from nixpkgs.

- **Faces in photos** (2026-12-28, results in `docs/commands.md`): WIDER
  FACE's validation set, 3226 photos of events at 1024 pixels, without
  identities: `WIDER_val.zip` (363 MB) in `data/` of Hugging Face's
  `CUHK-CSE/wider_face`.
- **Same person or not** (2026-12-28): LFW's test pairs, in Hugging Face's
  `logasja/lfw`, `pairs/test-00000-of-00001.parquet` (58 MB): `img_0`,
  `img_1` and `pair`, 1 for the same person. The usual figshare link of
  LFW no longer downloads with `curl`.

None has bursts, or photos from a real shoot, which is what
`docs/todo.md` still asks for.
