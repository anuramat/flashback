# Commands

The outputs they print are defined in [outputs.md](outputs.md).

`PATH` is a file or a directory (walked recursively); `-` reads
newline-separated paths from stdin.

Every command prints one JSON document on stdout and logs to stderr.
Paths in the output are the paths as given or discovered. Query
commands list under `unscanned` the photos of the set that lack a
current output the command needs; those photos are left out of the
result. Query commands never scan.

Exit status is 0 on success and non-zero on any error.

## `flashback scan [--device DEVICE] [--prune] PATH...`

Computes every missing or non-current output for each photo of the
set. `--device` is the PyTorch device of the embedding model, by
default the GPU if PyTorch finds one.

- Each photo is committed when done. An interrupted scan is resumed by
  running it again.
- A photo that fails is reported and does not stop the scan; the exit
  status is then non-zero.
- When it computes `faces`, it also makes the crops of the faces for
  the [window](window.md) and for labels, so that both have them at
  once.
- It also computes the faces on the pictures of all [labels](#people)
  where they are missing, and takes the picture for each label on a
  photo of the set that has none.
- Progress goes to stderr. The JSON summary counts photos computed,
  already current and failed, and lists the failed paths. `pruned` is
  the number of photos and pictures of labels forgotten.

```json
{"computed": 12, "current": 4310, "failed": 1, "failed_paths": ["x.nef"], "pruned": 87}
```

With `--prune`, it then forgets every photo that is not in the set: its
outputs, crops and previews are deleted. The set has to be all the
photos there are, e.g. the root of the library, as the store does not
know where a photo was: scanning one shoot with `--prune` forgets all
the others.

- A photo that was moved or renamed within the set is kept, and so is
  one with a copy left in it.
- Labels are kept, and names resolve as before: what they need of a
  photo that is gone is not deleted.
- Before anything is scanned, it fails if a `PATH` has no photo, as when
  a drive is not mounted. After the scan, it deletes nothing if a photo
  of the set cannot be read. A photo that failed otherwise is kept.
- What it deletes by mistake, a scan computes again.

## `flashback info [--no-faces] PATH...`

Everything stored for each photo, plus the derived face values and
resolved names (see [People](#people)). Missing outputs are omitted.
With `--no-faces`, `faces` is omitted too: for a consumer that wants
the numbers of many photos and not their people.

```json
[{"path": "a.nef", "fingerprint": "9f2c...",
  "meta": {"time": "2026-05-01T14:03:22.410", "camera": "NIKON Z 8 / 3001234",
           "width": 8256, "height": 5504},
  "focus": 812.4,
  "exposure": {"clip_high": 0.012, "clip_low": 0.0, "median": 0.42},
  "shake": 0.41,
  "faces": [{"box": [0.41, 0.22, 0.53, 0.40], "confidence": 0.93,
             "focus": 640.1, "eyes_open": 8.7, "smile": 5.2,
             "name": "Alice", "labelled": false}]}]
```

## `flashback clusters [--cut DISTANCE] PATH...`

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

## `flashback bursts [--max-gap SECONDS] [--min-similarity COSINE] PATH...`

Photos are grouped per camera (make, model, serial) and sorted by
capture time. Two consecutive photos belong to the same burst when
their time gap is at most `--max-gap` (default 2) and the cosine
similarity of their embeddings is at least `--min-similarity`
(default 0.85). A burst is a maximal run of two or more. Photos
without a capture time are never in a burst.

Each burst is ranked by focus and exposure only:

1. A face can be the subject of its frame unless its centre is within
   a tenth of the frame's width or height of a side of the frame, or it
   is turned away: so far to a side that its nose tip is over the
   contour of a cheek, going by its landmarks.
2. The focus value of a frame is the highest `focus` of such a face if
   every frame of the burst has one, otherwise the frame's `focus`.
3. A frame is an exposure outlier if its `clip_high + clip_low`
   exceeds the burst's lowest by more than 0.02, or its `median`
   differs from the burst's median `median` by more than 0.15.
4. Frames are ranked by focus value, highest first, with all outliers
   after all other frames. Rank 1 is the best shot.

Of labelled faces, none that was turned by up to 30 degrees counted as
turned away, 8% of those turned by 45 degrees, half of those turned by
60, and nearly all in profile. The size of a face plays no part, and
neither does whether something covers it.

```json
{"bursts": [{"best": "b.nef",
             "frames": [{"path": "a.nef", "rank": 2, "focus": 640.1, "outlier": false},
                        {"path": "b.nef", "rank": 1, "focus": 902.7, "outlier": false}]}],
 "unscanned": []}
```

`frames` is in capture order.

## `flashback search [--limit N] QUERY PATH...`

Embeds `QUERY` with the text half of the embedding model and ranks the
set by cosine similarity, best first.

```json
{"results": [{"path": "a.nef", "similarity": 0.21}], "unscanned": []}
```

The model is loaded on every call.

## `flashback similar [--nearest] --to PATH... [--unlike PATH]... PATH...`

Ranks the set by similarity to the references, best first: the photos
that `--to` names, as `PATH` names the set. They need not be in the
set; unscanned ones are left out. The similarity of a photo is the mean
cosine similarity of its embedding to those of the references. With
`--nearest` it is the highest of them: when the references are of
several kinds, photos of each kind come first, and not the photos
that are between the kinds.

`--unlike` names references that count against, as `--to` names those
that count for, and may be repeated too. The similarity of a photo is
then that to the `--to` references less that to the `--unlike` ones,
each taken as above. It says how much more a photo is like the former
than like the latter, not how like the former it is: photos of a kind
that neither names come first when they are far enough from the
`--unlike` references, which naming references of that kind as `--unlike`
ends.

```json
{"results": [{"path": "a.nef", "similarity": 0.83}], "unscanned": []}
```

## People

A face is written `PATH#INDEX`, where `INDEX` is the zero-based
position in that photo's `faces` as printed by `info`.

**State.** A label is `(fingerprint, box, name, negative, picture)`. It
records a fact about a photo -- "the face at this box is Alice" or "is
not Alice" -- and no embedding. A label is matched to a detected face by
box overlap (intersection over union >= 0.5), so labels survive a
change of face model.

A label that says who a face is holds a picture of it, so that it also
survives the photo: the crop described in [window.md](window.md), 512
pixels a side, 30 kB in the median. It is taken when the face is
labelled, and by a later scan if the photo could not be decoded then.

A face is labelled as being one name, or else as not being each of
several, never both: that it is Alice says that it is nobody else.

- `flashback label NAME FACE...` -- the faces are `NAME`. Replaces
  every label on the same face.
- `flashback label --not NAME FACE...` -- the faces are not `NAME`. A
  face labelled `NAME` loses that label; a face labelled as someone
  else is left as it is. Said twice, it is stored once.
- `flashback unlabel [--name NAME] FACE...` -- removes every label on
  the faces, or only those about `NAME`.
- `flashback rename OLD NEW` -- renames a person in all labels.
- `flashback delete NAME` -- removes every label of a person.

A name is also a tag in [darktable](#flashback-darktable---configdir-dir),
which nests tags at `|` and lists them by `,` and `;`. `label` and
`rename` fail on a name that is empty, starts or ends with whitespace,
or contains `|`, `,`, `;` or a control character.

**Resolution**, used by `people` and `info`:

1. The references of a name are the embeddings of all faces carrying a
   positive label for it, in any photo, not only in the set. The
   embedding is the one stored for the photo, or, if that is gone or
   not current, the one that `scan` found on the picture of the label.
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
                       "rejected": [], "labelled": true, "similarity": null},
                      {"path": "c.nef", "face": 0, "box": [0.30, 0.25, 0.44, 0.47],
                       "rejected": ["Bob"], "labelled": false, "similarity": 0.62}],
            "rejected": [{"path": "b.nef", "face": 1, "box": [0.10, 0.30, 0.18, 0.44],
                          "rejected": ["Alice"]}]}],
 "unnamed": [[{"path": "b.nef", "face": 1, "box": [0.10, 0.30, 0.18, 0.44],
               "rejected": ["Alice"]}]],
 "unscanned": []}
```

- `rejected` of a face is the names it is labelled as not being,
  sorted.
- `similarity` is that of a face named by rule 3 to the nearest
  reference of its name; `null` for a labelled face.
- `rejected` of a person is the faces of the set labelled as not being
  that person. Each is also listed where it resolves: under another
  name, or in `unnamed`. A person with such faces is listed even with
  no `faces`.
- `named` is ordered by name, `unnamed` by group size, largest first.

If `cache.db` is deleted, or the face model replaced, labels are kept
and names resolve again after the next scan, whichever photos it is of.

An embedding from a picture is not quite that from the photo. On 623
faces of 260 photos of WIDER FACE, at least 40 pixels long, the cosine
similarity of the two was 0.98 in the median and above 0.86 for 95%. On
497 pairs of photos of LFW, half of them of one person, both told the
same pairs apart at 0.45. The face was not found on its picture for 6%
of the 623, and for 0.9% of those with a `confidence` of at least 0.7.
Such a label needs its photo: `scan --prune` keeps the record of the
photo, but once the face model is replaced, the label names nobody else
until the photo is back.

## `flashback darktable [--configdir DIR]`

Tags the photos of darktable's library with the names of the people on
them. The set is every photo of the library, so there is no `PATH`.
`--configdir` is darktable's configuration directory, as given to
darktable's own flag; by default `$XDG_CONFIG_HOME/darktable/`.

An image gets the tag `flashback|NAME` for every name that `people`
gives a face of its photo, labelled or not. darktable nests tags at
`|`, so the names are listed under one `flashback` tag.

- Every tag below `flashback|` belongs to the command. Each run removes
  them all, with their attachments, and writes them again, in one
  transaction: a name that is on no photo any more is no tag any more,
  and running it twice changes nothing. Nothing else is changed.
- The tags are private: darktable leaves them out of the files it
  exports, unless told to export private tags.
- Every version of a photo in the library is tagged.
- A photo whose file is missing, unsupported or unscanned gets no tag.
- While darktable runs, the command fails and changes nothing:
  darktable keeps what it has read in memory.
- The tags are written into darktable's databases, `library.db` and
  `data.db`, not into its sidecars. darktable copies them into the
  sidecar of an image when it next writes that sidecar.

```json
{"tagged": {"Alice": 12, "Bob": 3}, "unscanned": []}
```

`tagged` is the number of images given the tag of each name.

## `flashback sync HOST`

Makes the labels on this host and on `HOST` the same, for photos that
are split between the two. `HOST` is as `ssh` takes it, and needs the
same version of `flashback`. It goes both ways: it does not matter on
which of the two it is run.

- Of the edits of a face on the two hosts, the later one wins, by their
  clocks, and the other is dropped. To label, to unlabel, to rename and
  to delete are edits of every face that they change. A face labelled
  as not being Alice on one host and as not being Bob on the other is
  only the later of the two.
- A rename does not reach a face that got the old name on the other host
  since the last sync: rename again.
- With a label go its picture and the stored `faces` that hold its
  embedding, those of the picture or else of the photo. It names faces
  at once, without a scan. No other output is copied: each host scans
  its own photos. As the `faces` are not sent again, a label whose face
  is not found on its picture names nobody else on the host without the
  photo once `cache.db` is deleted there or the face model replaced.
- Only what the other host lacks is sent, about 30 kB per face. A
  rename sends all the faces of the person again, with their pictures.
- If it fails halfway, a host has all the edits or none; run it again.
- [`darktable`](#flashback-darktable---configdir-dir) is run on each
  host, for its own library.

```json
{"received": 3, "sent": 12}
```

These are the numbers of faces whose labels were taken over from
`HOST`, and by it.

`flashback sync -` is the other end, which `sync` runs on `HOST` through
`ssh`. It talks over stdin and stdout, one JSON document per line, the
last of which is its own `received` and `sent`.
