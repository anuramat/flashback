# flashback -- photo analysis CLI

`flashback` analyses photos once, stores the per-photo model output keyed by
file content, and answers questions that span photos -- similarity
clusters, bursts with a best shot, text search, photos like given ones,
people -- from the stored output. It can also write the names of the
people on each photo into darktable's library, as tags.

The `flashback` CLI has no UI: it and its JSON output are a consumer's
only interface. The one exception is `flashback-faces`, a window for
labelling faces: a second package in this repository that calls the
functions behind the commands directly.

- [docs/commands.md](docs/commands.md) -- the commands and what they print
- [docs/outputs.md](docs/outputs.md) -- what is computed for a photo
- [docs/store.md](docs/store.md) -- fingerprints and the two databases
- [docs/window.md](docs/window.md) -- the face labelling window
- [docs/panel.md](docs/panel.md) -- the panel in darktable's lighttable
- [docs/todo.md](docs/todo.md) -- what is not done yet, and open points

## Invariants

1. `flashback` MUST NOT create, modify or delete anything in or under a
   photo directory: no sidecars, no thumbnails, no index files.
2. Records are keyed by a fingerprint of the file's bytes. Paths are
   never stored. Moving or renaming a photo costs nothing; byte-identical
   copies share one record.
3. Model output is a cache: a pure function of the file's bytes and the
   producer that computed it. Deleting it loses compute time only.
4. User state (face labels) lives in a separate store and does not
   depend on any model or model version, nor on the photos: a label
   holds a picture of its face, so names outlive the labelled photo.
5. `scan` is the only command that runs models on photos and on the
   pictures of labels. Every other command only reads stored output;
   `search` additionally runs the text model on the query string, and
   `label` decodes a photo if the crop of the face is missing, and
   `sync` copies the output that labels need from another host. The
   window's face search runs the face models on its query image through
   `query.likeness`, which is not a command, and stores nothing.
6. Commands other than `scan` and `search` MUST NOT import PyTorch or
   any model library, and SHOULD answer for one photo in under 200 ms.
7. The `flashback` package MUST NOT import the window's package or GTK.
8. `darktable` is the only command that writes outside the store and
   `$XDG_CACHE_HOME/flashback/`: into darktable's databases, and there
   only the tags below `flashback|` and their attachments. It MUST NOT
   write while darktable runs. That darktable later copies those tags
   into its own sidecars in a photo directory does not break
   invariant 1. `sync` writes the store of another host too, but only
   through the `flashback` there.

## Non-goals

- Any UI, server or long-running mode of the `flashback` CLI.
- Ratings, tags, captions, albums, or any metadata writing (EXIF, XMP),
  other than the names of people as tags in darktable's library.
- Duplicate detection, bracket and panorama detection, auto-culling.
- Decoding RAW sensor data.
- Syncing photos between hosts, or model output that no label needs.
- Finding out which photos were deleted: paths are not stored, so
  `scan --prune` has to be given all the photos there are.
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

Python and PyTorch. One installable distribution of two packages:
`flashback` with its console script, and the window's `flashback_faces`
with `flashback-faces`. The embedding model uses a GPU when PyTorch
finds one; everything else runs on the CPU. Model weights are downloaded
on first use into `$XDG_CACHE_HOME/flashback/`; the only other network
access is the `ssh` that `sync` runs. That directory also holds the
crops and previews made for the window.

The flake has the distribution as the packages `rocm` and `cuda`, and
as the overlay `default`, which builds it from the package set that it
is applied to.

The loading of a model MUST sit behind one function, so that a
long-running mode can be added later without restructuring.

## Acceptance criteria

Each has a test marked `# acceptance criterion N`. `just check` runs
them, except the last, which needs `just test -m slow`. The window has
its own in [docs/window.md](docs/window.md).

1. Scanning a directory twice: the second run computes nothing.
2. After renaming and moving scanned files, `scan` computes nothing
   and `info` prints the same records under the new paths.
3. A full scan, every query and `darktable` leave the photo directory
   byte-for-byte and listing-for-listing unchanged.
4. Interrupting a scan and running it again completes without
   recomputing finished photos.
5. Bumping one producer id recomputes that output only.
6. `info`, `clusters`, `bursts`, `similar`, `people`, `label`, `unlabel`,
   `rename`, `delete`, `sync` and `darktable` run with PyTorch made
   unimportable.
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
11. After `darktable`, the images of darktable's library carry the tag
    `flashback|NAME` of every name `people` gives a face of their
    photo, and no other tag below `flashback|`. Every other row of
    darktable's databases is unchanged, and running it again changes
    no row at all.
12. After the labelled photo of a person is deleted, `people` still
    names that person's other faces: before and after a scan, with or
    without `--prune`, and once a scan has run a new face model.
13. `scan --prune` deletes the outputs, crops and previews of the photos
    that are not in the set, and nothing of those that were moved,
    renamed or have a copy left. It deletes nothing if a `PATH` has no
    photo or a photo cannot be read.
14. After labelling a face on each of two hosts that hold different
    photos, one `sync` makes `people` on both name the other faces of
    both persons, without a scan, and leaves both with the same labels.
15. `search` ranks a photo matching the query above unrelated photos
    (slow test, real model).
