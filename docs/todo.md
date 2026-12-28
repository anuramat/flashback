# To do

## Second-stage outputs

An aesthetic score, composition, colour, noise and subject sharpness,
following Facet's set. Each is a new output name with its own producer.
Adding one MUST NOT require changing existing rows or the best-shot
rule.

## A view of clusters

A second view of the [window](window.md): the clusters of the set, shown
without anything being asked for, and a slider for how specific the
groups are, which is the distance that the tree of `clusters` is cut
at. The window is then about more than faces, and needs another name
than `flashback-faces`.

## Open points

- The embedding checkpoint: so400m is the quality choice; a smaller
  one may be needed if scanning on CPU is too slow.
- Untested guesses, to be tuned on real data:
  - the burst defaults, `--max-gap` 2 and `--min-similarity` 0.85;
  - the exposure-outlier thresholds of the best-shot rule, 0.02 and
    0.15;
  - what keeps a face from being the subject of a frame in that rule:
    a centre within 0.1 of a side of the frame, and the turn at which
    the nose tip is over a cheek's contour;
  - the similarity a face needs to take a name, 0.45, and the distance
    at which unnamed faces are grouped, 0.55.

- The best-shot rule on real bursts:
  - the sharpest subject need not be the same person in every frame,
    and a small face may have a higher `focus` than a large one that
    is as sharp: `focus` is not scaled by the size of the face;
  - a covered face still counts as a subject. The detector's
    confidence does not tell: on portraits with half the face pasted
    over, its median fell from 0.86 to 0.78-0.80 only. Motion blur as
    long as a fifth of the face left it at 0.82;
  - the turn of a face was checked on 4627 faces with a labelled
    pan in steps of 15 degrees, one face per picture. It tells faces
    turned by up to 30 degrees from those turned by 75 or more as well
    as the head pose of InsightFace's 3D landmark model does (AUC
    0.9995 for both), which would cost 135 ms of CPU time per face and
    a rescan.
- `shake` has not been tried on real shoots: the photos it was checked
  on were shaken on purpose, most of them heavily, and scaled to a
  long side of 2048. Its constants are from that check: the long side
  of 2048, the short side of 64 that halving stops at, and the 3 steps
  that slopes are compared over. On four photos of a keyboard in low
  light, sharp at a glance, it is 0.85.
- The face labelling window:
  - opening the whole library at once needs faster grouping in
    `flashback`;
  - the constants: 512 pixels and the factor 1.5 of a crop, 2048
    pixels of a preview, 4 faces per `crops` call.
- `similar` has not been tried on real photos, by the mean or with
  `--nearest`, and the [panel](panel.md) has not been used on them.
  That `--unlike` takes off the whole similarity to its references is
  a guess from made-up embeddings: there it found the most when every
  other kind had references, and less than no `--unlike` at all when
  one kind had none. Taking off only what exceeds the similarity to
  the `--to` references was never worse than no `--unlike`, and
  seldom much better.

## Gaps

- The face detector misses about a third of the faces that fill their
  image. The pictures of labels get a border against that; close-ups
  and the image of a face search do not.
- Only JPEG and Nikon NEF are accepted. Other RAW formats may work if
  the preview extractor handles them, but their files are skipped.
- `people` and `clusters` take about 0.19 s for one photo, barely inside
  the 200 ms a query SHOULD answer in; `info` and `bursts` take 0.07 s.
- No test runs a query while a scan is running.
- `darktable` writes tables that are darktable's own, not a documented
  interface: `tags` and `tagged_images`, found through `images` and
  `film_rolls`. The tests have those of darktable 5.6.2, and no test
  runs darktable itself; a later darktable may change them.
- The [panel](panel.md) has no automated test: it needs a darktable
  with the sort order "script". It was checked by hand in such a
  darktable 5.6.2, with made-up outputs for nine photos.
- `darktable` has not been timed on a whole library. Its transaction
  takes 0.3 s for 48,000 attachments; reading every photo of the
  library to fingerprint it is the part that is unknown.
