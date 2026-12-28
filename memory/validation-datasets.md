---
name: validation-datasets
description: the public datasets that `shake` and the turn of a face were checked on, and how to download them without a login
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

Neither has bursts, or photos from a real shoot, which is what
`docs/todo.md` still asks for.
