# flashback-faces -- face labelling window

## Purpose

`flashback-faces PATH...` opens a window on the faces of a set. It shows
them as `flashback people` groups them and lets the user name groups,
confirm or reject suggested names, and correct labels.

It is a second package in this repository and calls the functions
behind the `flashback` commands directly. It is sized for one shoot of
up to about 5,000 photos. Browsing photos by person is not its job;
that belongs to the planned darktable panel.

## Invariants

1. The window reaches the store and the photos only through functions
   of the `flashback` package. It MUST NOT open the store or decode a
   photo itself. It does show the crop and preview files those
   functions return.
2. The window holds no state. Everything it shows comes from calls made
   in the session; it writes no file of its own, so closing and
   reopening it shows the same.
3. The window never scans, and MUST NOT import PyTorch or any model
   library.
4. The `flashback` package MUST NOT import the window's package or GTK.

## Non-goals

- Scanning from the window.
- Undo.
- Hiding faces that will never be named, such as strangers.
- Drawing or editing face boxes.
- Deleting a person.
- Browsing, filtering or exporting photos by person.

## Terms

- **listing**: the last result of `people` for the window's paths.
- **row**: a person of the listing's `named`, or a group of its
  `unnamed`.
- **labelled face**: a face of a person with `labelled` true.
- **suggested face**: a face of a person with `labelled` false.

## Changes to `flashback`

### Command functions

Each command is one function already. These functions now take the
command's arguments as plain parameters instead of the parsed command
line, and the CLI calls them with the parsed arguments. The window
calls the same functions:

```python
people(paths)  # the document that `flashback people` prints
label(name, faces, negative=False)
unlabel(faces)
rename(old, new)
```

A face is written `PATH#INDEX` here as well.

### Labels that contradict

`flashback label --not NAME FACE...` also removes a positive label for
`NAME` on the same face. Without this, rejecting a labelled face takes
`unlabel`, which also drops its other labels.

### New functions

Three functions that only the window needs; they are not commands.

**`names()`** returns every name that has a positive label, as a list
sorted as `people` sorts names.

**`crops(faces)`** makes a picture of each face and returns the files,
one per face in order.

- A crop is the square centred on the face's box whose side is 1.5
  times the longer side of the box, in pixels of the analysed image,
  scaled to 256 x 256 and stored as JPEG. What lies outside the image
  is black.
- Files live in `$XDG_CACHE_HOME/flashback/crops/` and are named
  `FINGERPRINT-X1-Y1-X2-Y2.jpg`, the box fractions multiplied by 10000
  and rounded. A crop is therefore never stale. The directory is safe
  to delete.
- A file that exists is not made again. A file is written under another
  name and renamed, so a file under its final name is complete.
- A photo is decoded at most once per call.
- An entry is `None` when the crop cannot be made: the photo has no
  current `faces` output, the index does not exist, or the photo cannot
  be decoded. The reason is logged and the other crops are still made.

**`preview(path)`** returns a file holding the analysed image of the
photo, scaled down so that its longer side is at most 2048 pixels
(never enlarged), as JPEG.

- Files live in `$XDG_CACHE_HOME/flashback/previews/`, named by
  fingerprint. The photo need not be scanned.
- Existing files and renaming work as for `crops`.
- It raises when the photo cannot be decoded.

The decoding of the analysed image lives in the scan module, which
imports PyTorch. It moves to a module that does not.

### Documentation

- `AGENTS.md`: "no UI" and the non-goal "any UI, server or long-running
  mode" apply to the `flashback` CLI; invariant 4 above is added; the
  cache directory also holds crops and previews.
- `docs/commands.md`: the changed `label --not`.
- The window gets its own page under `docs/`.

## The window

`flashback-faces PATH...`: each `PATH` is a file or a directory and is
passed to `people` unchanged. `-` is not accepted.

### Listing

On start, after every action, and on `F5`, the window calls
`people(paths)` and `names()` and shows what they return.

### Layout

- **Sidebar.** One row per person in `named`, then one row per group in
  `unnamed`, both in the order given. A person's row shows the name, the
  number of faces, the number of suggested faces if there are any, and
  the crop of the first labelled face, or of the first face if none is
  labelled. A group's row shows the number of faces and the crop of the
  first face.
- **Name entry**, above the grid. It holds the person's name, or is
  empty for a group. It completes from `names()`. When a group is
  shown, it has the keyboard focus.
- **Grid.** The faces of the selected row as crops. For a person:
  suggested faces first, then labelled faces, each in the order given;
  labelled faces carry a mark.
- **Status line.** "N photos are not scanned" when `unscanned` is not
  empty, and the error of the last failed call.

When the listing has no faces, the grid says so.

### Selection

The grid has a multiple selection: click, `Ctrl`+click, `Shift`+click,
`Ctrl+A` for all faces shown, `Escape` for none. Choosing another row
clears it.

### Actions

`NAME` is the text of the name entry with surrounding whitespace
removed; `PERSON` is the name of the selected row.

| Action | Trigger | Available | Calls |
|---|---|---|---|
| Name | `Enter` in the name entry | group, nothing selected, `NAME` not empty | `label(NAME, faces)` with every face of the group |
| Name | `Enter` in the name entry | faces selected, `NAME` not empty | `label(NAME, faces)` with the selected faces |
| Rename | `Enter` in the name entry | person, nothing selected, `NAME` not empty and not `PERSON` | `rename(PERSON, NAME)` |
| Confirm | button, `c` | person, faces selected | `label(PERSON, faces)` with the selected faces |
| Not this person | button, `n` | person, faces selected | `label(PERSON, faces, negative=True)` with the selected faces |
| Forget | button, `Delete` | faces selected | `unlabel(faces)` with the selected faces |

- `c`, `n` and `Delete` act when the grid has the keyboard focus.
- Rename applies to every label of the person, also outside the set.
  If `NAME` is already in `names()`, the two people are merged; the
  window asks for confirmation first and calls nothing if it is
  refused.
- After the call of an action, the listing is refreshed. One action
  runs at a time: until the refresh is done, the action controls are
  insensitive, while the window still scrolls and repaints.
- After a refresh of a person, the selected row is the person of the
  same name (the new name after a rename); if that person is no longer
  listed, the row at the same position in the sidebar, or the last row.
- After a refresh of a group, the selected row is the group at the same
  position among the groups; the last group if there are fewer; the
  last person if there is no group.

### Photo view

Activating a face (double click, or `Enter` in the grid) shows its
photo in place of the grid: the file from `preview(path)`, scaled to
fit, with the box of that face outlined and the path shown. `Escape`
returns to the grid with the selection unchanged.

### Crops

The window shows the files that `crops` returns.

- Crops are requested in the background, 32 faces per call and one call
  at a time: first the faces visible in the grid, then the rest of the
  selected row, then the faces shown in the sidebar, then every other
  face of the listing. The order is decided anew before each call.
- A face whose crop has not arrived shows a placeholder. A `None` entry
  shows a different one and is not requested again until the next
  refresh.

### Threads

No call into `flashback` runs on the GTK main thread: `people` can take
a second and a `crops` call several. Actions, refreshes and previews
run in order on one thread, `crops` calls on a second one, so that
crops do not delay actions.

### Errors

A call that raises has failed. The status line shows the error's
message, and the listing is refreshed. If the refresh itself fails, the
window keeps what it showed; `F5` tries again. A `crops` call that
raises counts as `None` for each of its faces.

## Implementation

Python and GTK 4 through PyGObject. A second package, `flashback_faces`,
in `src/` of the same distribution, with a `flashback-faces` console
script. The devshell provides GTK 4 and its introspection data.

- What is shown and which calls an action makes MUST be decided by code
  that does not import GTK, so that it is tested without a display. The
  widgets only present it.
- Both threads live as long as the window: exiftool dies with the
  thread that started it.

## Acceptance criteria

Tests run without a display, with the fake models.

1. The existing tests pass unchanged: every command prints what it
   printed before.
2. `names()` returns exactly the names that have a positive label,
   sorted.
3. `crops` returns one file per face in order. Each is a 256 x 256 JPEG
   showing that face: for a face at the edge of the image the part
   outside is black, and for a rotated RAW file the crop comes from the
   oriented preview.
4. A second `crops` call for the same faces returns the same files and
   does not rewrite them.
5. `preview` returns an image whose longer side is at most 2048 pixels,
   not enlarged, oriented, and for a RAW file taken from the preview.
6. With one undecodable photo among several, `crops` returns `None`
   for its faces and makes the others; `preview` of it raises.
7. After `label --not NAME` on a face labelled `NAME`, `people` no
   longer gives that face the name.
8. The window's code other than its widgets, `names`, `crops` and
   `preview` run with PyTorch made unimportable.
9. The window's code other than its widgets, and every `flashback`
   command, run with `gi` made unimportable.
10. The rows are the people and groups of `people` in its order, with
    their counts; a person's faces list the suggested before the
    labelled.
11. Naming a group with nothing selected labels all its faces; with a
    selection, only the selected ones. The selected row is then the
    group at the same position.
12. Confirm turns the selected suggested faces into labelled ones.
13. After "Not this person" on suggested and on labelled faces, none of
    them is listed under that person.
14. Rename lists the person's faces under the new name. Onto an
    existing name it asks first; refused, it calls nothing.
15. Forget removes the labels of the selected faces.
16. A failing call leaves the rows as `people` reports them and puts
    its error in the status line.
17. A session of every action, `crops` and `preview` leaves the photo
    directory byte-for-byte and listing-for-listing unchanged.

The widgets are checked by hand: the sandbox has no display.

## Known limitations

- A crop needs its photo decoded once, about 0.1 s per photo on one
  thread. A large group fills in over several seconds the first time.
- Every action recomputes the listing: about 0.02 s with 600 unnamed
  faces, 0.9 s with 4,000, 14 s with 15,000.
- Suggested faces are not ordered by how sure the match is; `people`
  does not return the similarity.
- Forget removes negative labels along with positive ones.
- Crops and previews of deleted photos are never removed.
- Installing the distribution pulls in GTK.

## Open points

- Opening the whole library at once needs faster grouping in
  `flashback`.
- Making the crops during `scan` would show them at once, at the cost
  of a larger store, a derived output and a rescan.
- The constants: 256 pixels and the factor 1.5 of a crop, 2048 pixels
  of a preview, 32 faces per `crops` call.
