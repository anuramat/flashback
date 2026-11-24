# flashback -- photo analysis CLI

## Purpose

`flashback` analyses photos once, stores the per-photo model output keyed by
file content, and answers questions that span photos -- similarity
clusters, bursts with a best shot, text search, people -- from the stored
output.

It has no UI. A UI comes later as a separate consumer (planned: a
darktable Lua panel that shells out to `flashback`, shows results in
darktable's own grid, and leaves rating to darktable). The CLI and its
JSON output are that consumer's only interface.

## Invariants

1. `flashback` MUST NOT create, modify or delete anything in or under a
   photo directory: no sidecars, no thumbnails, no index files.
2. Records are keyed by a fingerprint of the file's bytes. Paths are
   never stored. Moving or renaming a photo costs nothing; byte-identical
   copies share one record.
3. Model output is a cache: a pure function of the file's bytes and the
   producer that computed it. Deleting it loses compute time only.
4. User state (face labels) lives in a separate store and does not
   depend on any model or model version.
5. `scan` is the only command that runs models on photos. Every other
   command only reads stored output; `search` additionally runs the text
   model on the query string.
6. Commands other than `scan` and `search` MUST NOT import PyTorch or
   any model library, and SHOULD answer for one photo in under 200 ms.

## Non-goals

- Any UI, server or long-running mode.
- Ratings, tags, captions, albums, or any metadata writing (EXIF, XMP).
- Duplicate detection, bracket and panorama detection, auto-culling.
- Decoding RAW sensor data.
- Merging two stores, garbage-collecting records of deleted photos.
- Multiple users.

## Terms

- **photo**: one supported image file.
- **set**: the photos named by a command's `PATH` arguments.
- **output**: one named per-photo result, e.g. `embedding`.
- **producer**: what computed an output, as an id string
  `NAME@VERSION`, e.g. `faces-buffalo_l@1`. The id is a constant in the
  code; it MUST be bumped whenever the model, its weights or its
  preprocessing change.
- **current**: an output whose stored producer id equals the one in the
  running code. Anything else is treated as missing.

## Implementation

Python and PyTorch. One installable package with a `flashback` console
script. Runs on CPU; uses a GPU when PyTorch finds one. Model weights
are downloaded on first use into `$XDG_CACHE_HOME/flashback/`; there is no
other network access.

## Fingerprint

```
fingerprint = hex(blake2b-128(size as 8 bytes little-endian
                              || first min(size, 65536) bytes
                              || last  min(size, 65536) bytes))
```

This format is part of the store and MUST NOT change between versions.

## Input image

- JPEG: the file itself.
- RAW: the largest embedded JPEG preview. The sensor data is not
  decoded.

The EXIF orientation of the containing file is applied before any
analysis. All boxes and sizes below refer to this oriented image, the
*analysed image*.

The first version MUST support JPEG and Nikon NEF. Other RAW formats
MAY work if the preview extractor handles them. Unsupported files are
skipped and counted.

## Store

A directory, `$FLASHBACK_HOME` or else `$XDG_DATA_HOME/flashback/`, holding two
SQLite databases:

- `cache.db` -- model output. One row per
  `(fingerprint, output name)`: producer id and payload. Safe to delete.
- `state.db` -- user state: face labels.

Queries MUST work while a scan is running (SQLite WAL). Copying the
directory to another machine carries everything; nothing in it refers
to a path or a host.

## Outputs

First stage:

| Output | Content |
|---|---|
| `meta` | capture time with sub-second precision; camera make, model and serial number; width and height of the analysed image |
| `embedding` | L2-normalised image embedding from an image-text model (SigLIP 2, so400m at 384 px unless testing favours a smaller one), stored as float16 |
| `focus` | one number, see below |
| `exposure` | `clip_high`, `clip_low`, `median`, see below |
| `faces` | list of faces from InsightFace `buffalo_l`: `box` (x1, y1, x2, y2 as fractions of the analysed image), `confidence`, 106 landmark points, 512-number embedding (float16), `focus` of the box |

`eyes_open` and `smile` are not stored. They are computed from the
stored landmarks whenever a face is printed: `eyes_open` from the eye
aspect ratio (10 = wide open, 0 = closed), `smile` from mouth-corner
lift (5 = neutral, 10 = broad smile, 0 = frown). They are display
values only and MUST NOT feed any ranking.

**focus.** Laplacian variance of the luma at full analysed resolution,
computed per tile on a 16 x 16 grid; the value is the mean of the top
10% of tiles. A sharp subject on a blurred background therefore scores
as sharp. A face's `focus` is the Laplacian variance inside its box.
The values are raw: they are comparable between frames of one burst,
not between cameras, ISO settings or picture styles.

**exposure.** On the 8-bit analysed image: `clip_high` is the fraction
of pixels with any channel >= 254, `clip_low` the fraction with every
channel <= 1, `median` the median luma in 0..1.

Second stage, not part of the first version: an aesthetic score,
composition, colour, noise and subject sharpness, following Facet's
set. Each is a new output name with its own producer. Adding one MUST
NOT require changing existing rows or the best-shot rule.

## Commands

`PATH` is a file or a directory (walked recursively); `-` reads
newline-separated paths from stdin.

Every command prints one JSON document on stdout and logs to stderr.
Paths in the output are the paths as given or discovered. Query
commands list under `unscanned` the photos of the set that lack a
current output the command needs; those photos are left out of the
result. Query commands never scan.

Exit status is 0 on success and non-zero on any error.

### `flashback scan [--device DEVICE] PATH...`

Computes every missing or non-current output for each photo of the
set.

- Each photo is committed when done. An interrupted scan is resumed by
  running it again.
- A photo that fails is reported and does not stop the scan; the exit
  status is then non-zero.
- Progress goes to stderr. The JSON summary counts photos computed,
  already current, unsupported and failed, and lists the failed paths.

### `flashback info PATH...`

Everything stored for each photo, plus the derived face values and
resolved names (see People). Missing outputs are omitted.

```json
[{"path": "a.nef", "fingerprint": "9f2c...",
  "meta": {"time": "2026-05-01T14:03:22.410", "camera": "NIKON Z 8 / 3001234",
           "width": 8256, "height": 5504},
  "focus": 812.4,
  "exposure": {"clip_high": 0.012, "clip_low": 0.0, "median": 0.42},
  "faces": [{"box": [0.41, 0.22, 0.53, 0.40], "confidence": 0.93,
             "focus": 640.1, "eyes_open": 8.7, "smile": 5.2,
             "name": "Alice", "labelled": false}]}]
```

### `flashback clusters [--cut DISTANCE] PATH...`

Average-linkage agglomerative clustering of the set, on cosine
distance between image embeddings. Expected scale is one shoot, up to
about 5,000 photos.

Without `--cut` the output is the whole tree, so that a consumer can
cut it at any level without calling again:

```json
{"leaves": ["a.nef", "b.nef", "c.nef"],
 "merges": [[0, 1, 0.08], [3, 2, 0.31]],
 "unscanned": []}
```

`leaves` is in tree order, so similar photos are adjacent. `merges` is
sorted by distance; each entry joins two nodes, where a node below
`len(leaves)` is a leaf index and node `len(leaves) + k` is the result
of merge `k`.

With `--cut` the output is the flat clusters at that distance, in tree
order:

```json
{"clusters": [["a.nef", "b.nef"], ["c.nef"]], "unscanned": []}
```

Clusters MUST nest: every cluster at a smaller distance is a subset of
one cluster at any larger distance.

### `flashback bursts [--max-gap SECONDS] [--min-similarity COSINE] PATH...`

Photos are grouped per camera (make, model, serial) and sorted by
capture time. Two consecutive photos belong to the same burst when
their time gap is at most `--max-gap` (default 2) and the cosine
similarity of their embeddings is at least `--min-similarity`
(default 0.85). A burst is a maximal run of two or more. Photos
without a capture time are never in a burst.

Each burst is ranked by focus and exposure only:

1. The focus value of a frame is the `focus` of its largest face if
   every frame of the burst has at least one face, otherwise the
   frame's `focus`.
2. A frame is an exposure outlier if its `clip_high + clip_low`
   exceeds the burst's lowest by more than 0.02, or its `median`
   differs from the burst's median `median` by more than 0.15.
3. Frames are ranked by focus value, highest first, with all outliers
   after all other frames. Rank 1 is the best shot.

```json
{"bursts": [{"best": "b.nef",
             "frames": [{"path": "a.nef", "rank": 2, "focus": 640.1, "outlier": false},
                        {"path": "b.nef", "rank": 1, "focus": 902.7, "outlier": false}]}],
 "unscanned": []}
```

`frames` is in capture order. The two thresholds in step 2 are
constants to be tuned on real bursts.

### `flashback search [--limit N] QUERY PATH...`

Embeds `QUERY` with the text half of the embedding model and ranks the
set by cosine similarity, best first.

```json
{"results": [{"path": "a.nef", "similarity": 0.21}], "unscanned": []}
```

The model is loaded on every call. Model loading MUST sit behind one
function, so that a long-running mode can be added later without
restructuring.

### People

A face is written `PATH#INDEX`, where `INDEX` is the zero-based
position in that photo's `faces` as printed by `info`.

**State.** A label is `(fingerprint, box, name, negative)`. It records
a fact about a photo -- "the face at this box is Alice" or "is not
Alice" -- and no embedding. A label is matched to a detected face by
box overlap (intersection over union >= 0.5), so labels survive a
change of face model.

- `flashback label NAME FACE...` -- the faces are `NAME`. Replaces an
  earlier positive label on the same face.
- `flashback label --not NAME FACE...` -- the faces are not `NAME`.
- `flashback unlabel FACE...` -- removes every label on the faces.
- `flashback rename OLD NEW` -- renames a person in all labels.

**Resolution**, used by `people` and `info`:

1. The references of a name are the embeddings of all faces carrying a
   positive label for it, in any scanned photo, not only in the set.
2. A face with a positive label has that name.
3. Any other face takes the name whose nearest reference is most
   similar, if that cosine similarity is at least 0.45 and the face has
   no negative label for that name; with a negative label, the next
   best name is tried.

`flashback people PATH...` resolves every face of the set and groups the
faces left without a name by average-linkage clustering at cosine
distance 0.55:

```json
{"named": [{"name": "Alice",
            "faces": [{"path": "a.nef", "face": 0, "box": [0.41, 0.22, 0.53, 0.40],
                       "labelled": true}]}],
 "unnamed": [[{"path": "b.nef", "face": 1, "box": [0.10, 0.30, 0.18, 0.44]}]],
 "unscanned": []}
```

`unnamed` is ordered by group size, largest first. The 0.45 threshold
is a constant to be tuned on real data.

If `cache.db` is deleted, labels are kept but names resolve again only
after the labelled photos have been rescanned.

## Acceptance criteria

1. Scanning a directory twice: the second run computes nothing.
2. After renaming and moving scanned files, `scan` computes nothing
   and `info` prints the same records under the new paths.
3. A full scan and every query leave the photo directory byte-for-byte
   and listing-for-listing unchanged.
4. Interrupting a scan and running it again completes without
   recomputing finished photos.
5. Bumping one producer id recomputes that output only.
6. `info`, `clusters`, `bursts`, `people`, `label`, `unlabel` and
   `rename` run with PyTorch made unimportable.
7. `clusters --cut` at increasing distances yields nested partitions,
   and they equal the partitions obtained by cutting the tree output.
8. In a burst where one frame is blurred and one is overexposed, the
   blurred frame is not the best shot and the overexposed frame ranks
   last. Changing `eyes_open`, `smile` or any second-stage score does
   not change the ranking.
9. After labelling one face of a person, `people` names that person's
   other faces in the set; after `label --not` on one of them, that
   face is no longer given the name.
10. After deleting `cache.db` and rescanning, `people` prints the same
    names as before.
11. `search` ranks a photo matching the query above unrelated photos
    (slow test, real model).

## Known limitations

- Scores describe the camera's JPEG rendering, not the sensor data:
  highlights clip earlier than in the RAW, and picture style,
  in-camera sharpening and noise reduction are baked in.
- A camera that embeds only a small preview gives a meaningless
  `focus`.
- A RAW file and its JPEG twin from the same shot form a two-frame
  burst.
- The InsightFace `buffalo_l` weights are licensed for non-commercial
  use.

## Open points

- The embedding checkpoint: so400m is the quality choice; a smaller
  one may be needed if scanning on CPU is too slow.
- Burst defaults (`--max-gap`, `--min-similarity`) and the constants in
  the best-shot rule and in name resolution are untested guesses.
