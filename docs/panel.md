# The panel in darktable

`darktable/flashback.lua` is a Lua script for darktable. It adds a
module "flashback" to the right panel of the lighttable, and four
fields to image information. It is a consumer like any other: it runs
`flashback`, reads the JSON through `jq`, and stores nothing.

## Setup

- darktable MUST have the sort order "script": the Lua call
  `darktable.gui.libs.filtering.script_order(images)` shows the images
  in the order of the list. darktable 5.6 has it only with a patch,
  which is kept outside this repository.
- darktable SHOULD give a script the n-th image of the collection in
  constant time. darktable 5.6 runs the whole query of the collection
  for each image, so every button waits before its command starts:
  19 s with 4000 images shown, and 55 s once they are in the order of a
  script. A second patch, also kept outside this repository, makes it
  0.1 s.
- `@flashback@` and `@jq@` in the script MUST be replaced by the two
  commands. The flake's package has the script with both replaced, as
  its attribute `panel`.
- The result is darktable's `luarc`, or a part of it: it works when
  appended to other scripts.

## The module

The set is the images that the lighttable shows, except for "group
bursts". Every version of a photo in the library is ordered and grouped
with it. A photo that is unscanned comes last in an order, and is not
grouped.

| Control | What it does |
|---|---|
| "sort by", "sort" | orders the images by one number of `info`, the highest first: `focus`, `shake`, or `clip_high`, `clip_low` or `median` of `exposure`. "similarity" is the order of the leaves of `clusters` instead, in which similar photos are adjacent. |
| text, "search" | orders the images as `search` ranks them for the text |
| "like", "unlike", "similar to all", "similar to any" | order the images as `similar` ranks them. Its `--to` references are the images with a colour label that is ticked in "like", or the selected images when none is ticked; its `--unlike` references are the images with a label ticked in "unlike". "similar to all" ranks by the mean, "similar to any" with `--nearest`, for examples of several kinds. |
| "group bursts" | makes a darktable group of each burst that `bursts` finds among the selected images, led by the best shot |

- While a button's command runs, darktable shows "flashback: " and the
  button's label among its background jobs, at the bottom of the left
  panel. There is no percentage: no command of the panel reports one.
- An order is darktable's sort order "script": the arrow next to it
  reverses the order, choosing another sort order ends it, and it is
  gone when darktable exits.
- The two "similar" buttons order what is shown when they are pressed.
  The images with a ticked label are looked for in the whole film
  rolls of the shown images, so a filter may hide them: with the
  labelled photos hidden, only those still to be told apart are
  ordered. With no example, a button says so and changes nothing.
- darktable takes half a millisecond to give a script each image of a
  film roll, 2.3 s for 4000: a roll is listed at the first press that
  needs it, and the list is kept until darktable exits or the roll has
  another number of images. A press then takes 0.2 s longer than one
  that takes the selection.
- To split a shoot into kinds, give a few photos of each kind a colour
  label of its own, tick the label of one kind in "like" and those of
  the others in "unlike", and press a button; label more of the first
  photos, and press again. A kind that has no label yet can come
  first: see `--unlike` of `similar`.
- With nothing ticked in "like", the photos like the selected ones are
  found: show only a few marked ones, select them all, remove the
  filter, and then press a button. darktable keeps an image selected
  for as long as it stays shown.
- "group bursts" takes the frames out of the groups they were in.
  It takes the selection, not everything shown, so that groups made
  by hand are not undone by one click.

## Image information

"focus", "shake", "clipped highlights", "clipped shadows" and "median
brightness" of the photo under the pointer: the same five numbers,
clipping as a percentage of the pixels. An unscanned photo has `-`,
and so does one that lacks any of the numbers: after an update of
`flashback` that adds one, until it is scanned again.
What was read is kept until darktable exits, except for unscanned
photos, which are asked about again.

## Limits

- `search` loads its model on every call, which takes seconds.
- The numbers are not shown on the thumbnails: darktable has no way for
  a script to draw there.
- A path containing a tab or a newline is not supported.
- The files of the examples go on the command line of `similar`, which
  holds 128 kB: about a thousand of them.
