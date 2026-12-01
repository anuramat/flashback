# flashback-faces -- face labelling window

`flashback-faces PATH...` opens a window on the faces of a set. It shows
them as `flashback people` groups them and lets the user name groups,
confirm or reject suggested names, and correct labels.

It is a second package in this repository, `flashback_faces`, and calls
the functions behind the `flashback` commands directly. It is sized for
one shoot of up to about 5,000 photos. Browsing photos by person is not
its job; that belongs to the planned darktable panel.

Each `PATH` is a file or a directory and is passed to `people`
unchanged. `-` is not accepted.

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

## What it calls

Each command is one function of `flashback.query` that takes the
command's arguments as plain parameters; the CLI calls it with the
parsed arguments, the window with its own:

```python
people(paths)  # the document that `flashback people` prints
label(name, faces, negative=False)
unlabel(faces)
rename(old, new)
```

A face is written `PATH#INDEX` here as well. Three more functions are
there for the window only; they are not commands.

**`query.names()`** returns every name that has a positive label, as a
list sorted as `people` sorts names.

**`pictures.crops(faces)`** makes a picture of each face and returns the
files, one per face in order.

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
- A photo is decoded at most once per call, and decoding it makes the
  crops of all its faces.
- `scan` makes the crops of a photo when it computes its `faces`; a
  call finds them made unless they were deleted or the photo was
  scanned before scans made them.
- An entry is `None` when the crop cannot be made: the photo has no
  current `faces` output, the index does not exist, or the photo cannot
  be decoded. The reason is logged and the other crops are still made.

**`pictures.preview(path)`** returns a file holding the analysed image
of the photo, scaled down so that its longer side is at most 2048 pixels
(never enlarged), as JPEG.

- Files live in `$XDG_CACHE_HOME/flashback/previews/`, named by
  fingerprint. The photo need not be scanned.
- Existing files and renaming work as for `crops`.
- It raises when the photo cannot be decoded.

`flashback.pictures` also holds the decoding of the analysed image, so
that neither function imports PyTorch; `scan` decodes through it.

## The window

### Listing

On start, after every action, and on `F5`, the window calls
`people(paths)` and `names()` and shows what they return.

### Layout

- **Sidebar.** One row per person in `named`, then one row per group in
  `unnamed`, both in the order given. A person's row shows the name, the
  number of faces, the number of suggested faces if there are any, and
  the crop of the first labelled face, or of the first face if none is
  labelled. A group's row shows the number of faces and the crop of the
  first face. On start the first row is selected.
- **Name entry**, above the grid. It holds the person's name, or is
  empty for a group. It completes from `names()`. When a group is
  shown, it has the keyboard focus.
- **Grid.** The faces of the selected row as crops. For a person:
  suggested faces first, then labelled faces, each in the order given;
  labelled faces have a green frame.
- **Status line.** "N photos are not scanned" when `unscanned` is not
  empty, and the error of the last action if it failed.

When the listing has no faces, the grid says so.

### Selection

The grid has a multiple selection: click, `Ctrl`+click, `Shift`+click,
`Ctrl+A` for all faces shown, `Escape` for none. Choosing another row
clears it, and so does a refresh.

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
  The grid then has the keyboard focus.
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

- Crops are requested in the background, 4 faces per call, so that
  they show as they are made, and one call at a time: first the faces
  visible in the grid, then the rest of the selected row, then the
  faces shown in the sidebar, then every other face of the listing. The order is decided anew before each call.
- A face whose crop has not arrived shows an empty square. A `None`
  entry shows a broken-image icon and is not requested again until the
  next refresh.

### Threads

No call into `flashback` runs on the GTK main thread: `people` can take
a second and a `crops` call several. Actions, refreshes and previews
run in order on one thread, `crops` calls on a second one, so that
crops do not delay actions.

### Errors

A call that raises has failed. The status line shows the error, and the
listing is refreshed. If the refresh itself fails, the window keeps
what it showed; `F5` tries again. A `crops` call that raises counts as
`None` for each of its faces.

## Implementation

Python and GTK 4 through PyGObject. The devshell provides GTK 4 and its
introspection data.

- `flashback_faces.session` decides what is shown and which calls an
  action makes. It MUST NOT import GTK, so that it is tested without a
  display. `flashback_faces.window` holds the widgets, which only
  present it, and the two threads.
- Both threads live as long as the window: exiftool dies with the
  thread that started it.

## Acceptance criteria

Each has a test marked `# window criterion N`, run by `just check`
without a display and with the fake models. The widgets are checked by
hand.

1. `names()` returns exactly the names that have a positive label,
   sorted.
2. `crops` returns one file per face in order. Each is a 256 x 256 JPEG
   showing that face: for a face at the edge of the image the part
   outside is black, and for a rotated RAW file the crop comes from the
   oriented preview.
3. A second `crops` call for the same faces returns the same files and
   does not rewrite them.
4. `preview` returns an image whose longer side is at most 2048 pixels,
   not enlarged, oriented, and for a RAW file taken from the preview.
5. With one undecodable photo among several, `crops` returns `None`
   for its faces and makes the others; `preview` of it raises.
6. After `label --not NAME` on a face labelled `NAME`, `people` no
   longer gives that face the name.
7. The window's code other than its widgets, `names`, `crops` and
   `preview` run with PyTorch made unimportable.
8. The window's code other than its widgets, and every `flashback`
   command, run with `gi` made unimportable.
9. The rows are the people and groups of `people` in its order, with
   their counts; a person's faces list the suggested before the
   labelled.
10. Naming a group with nothing selected labels all its faces; with a
    selection, only the selected ones. The selected row is then the
    group at the same position.
11. Confirm turns the selected suggested faces into labelled ones.
12. After "Not this person" on suggested and on labelled faces, none of
    them is listed under that person.
13. Rename lists the person's faces under the new name. Onto an
    existing name it asks first; refused, it calls nothing.
14. Forget removes the labels of the selected faces.
15. A failing call leaves the rows as `people` reports them and puts
    its error in the status line.
16. A session of every action, `crops` and `preview` leaves the photo
    directory byte-for-byte and listing-for-listing unchanged.

## Known limitations

- A crop that `scan` did not make needs its photo decoded once, about
  0.1 s per photo on one thread. A large group fills in over several
  seconds the first time.
- Every action recomputes the listing: about 0.02 s with 600 unnamed
  faces, 0.9 s with 4,000, 14 s with 15,000.
- Suggested faces are not ordered by how sure the match is; `people`
  does not return the similarity.
- Forget removes negative labels along with positive ones.
- Crops and previews of deleted photos are never removed.
- Installing the distribution pulls in GTK.
