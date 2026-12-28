# flashback-faces -- face labelling window

`flashback-faces PATH...` opens a window on the faces of a set. It shows
them as `flashback people` groups them and lets the user name faces,
confirm or reject suggested names, and correct, rename and delete what
is labelled, the rejections included. A face search puts the person on
a given image first.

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
3. The window never scans. It MUST NOT import PyTorch or any model
   library; only `likeness`, called for a face search, imports them,
   in the process that makes the window's calls.
4. The `flashback` package MUST NOT import the window's package or GTK.

## Non-goals

- Scanning from the window.
- Undo.
- Hiding faces that will never be named, such as strangers.
- Drawing or editing face boxes.
- Showing labels on photos of the set that match no face there, and
  rejections on other photos, other than by the name they are about.
- Browsing, filtering or exporting photos by person.

## Terms

- **listing**: the last result of `people` for the window's paths.
- **row**: a person of the listing's `named`, a group of its
  `unnamed`, or a name of `label_counts()` that the listing lacks: a
  person without a face in the set.
- **labelled face**: a face of a person's `faces` with `labelled` true.
- **suggested face**: a face of a person's `faces` with `labelled`
  false.
- **rejected face**: a face of a person's `rejected`: one labelled as
  not being that person. It is also a face of the row it resolves to.
- **face elsewhere**: a face labelled as being a person, on a photo that
  is not in the set, not scanned, or deleted. The store cannot tell
  these apart: it holds no paths. With the whole library open, it is a
  face on a deleted photo, or on one of another host that labels were
  [synced](commands.md#flashback-sync-host) with.
- **likeness**: the cosine similarity of a face to the face searched
  for; of a row, the highest likeness of its faces.

## What it calls

Each command is one function of `flashback.query` that takes the
command's arguments as plain parameters; the CLI calls it with the
parsed arguments, the window with its own:

```python
people(paths)  # the document that `flashback people` prints
label(name, faces, negative=False)
unlabel(faces, name=None)
rename(old, new)
delete(name)
```

A face is written `PATH#INDEX` here as well. A face elsewhere has no
path and is written `FINGERPRINT#X1,Y1,X2,Y2`, after its label; `label`,
`unlabel` and `crops` take it like any other. Five more functions are
there for the window only; they are not commands.

**`query.listing(paths)`** returns what `people(paths)` does, what
`label_counts()` does, and the faces elsewhere, as a mapping from name
to faces, in one pass over the photos.

**`query.label_counts()`** returns the number of labels of every name
that has one, positive or negative, in any photo, as a mapping in the
order in which `people` lists names.

**`query.likeness(image, paths)`** returns the likeness of every face
of the set to the largest face of `image`, as a mapping from face to
cosine similarity.

- `image` is the path of a photo or of a PNG image, which need not be
  scanned or belong to the set, or the pixels of an image as an RGB
  array of height, width and 3.
- It runs the face models on the image, as `scan` would, and stores
  nothing: no record, no crop. It is the only function here that
  imports the model libraries.
- Faces of unscanned photos are left out.
- It raises when the image cannot be decoded or shows no face.

**`pictures.crops(faces)`** makes a picture of each face and returns the
files, one per face in order.

- A crop is the square centred on the face's box whose side is 1.5
  times the longer side of the box, in pixels of the analysed image,
  scaled to 512 x 512 and stored as JPEG. What lies outside the image
  is black. A label keeps a copy of it for good, so a later size or
  scale does not reach the labels that exist.
- Files live in `$XDG_CACHE_HOME/flashback/crops-512/` and are named
  `FINGERPRINT-X1-Y1-X2-Y2.jpg`, the box fractions multiplied by 10000
  and rounded. A crop is therefore never stale. The directory is safe
  to delete.
- The crop of a face elsewhere is the picture that its label holds.
- A file that exists is not made again. A file is written under another
  name and renamed, so a file under its final name is complete.
- A photo is decoded at most once per call, and decoding it makes the
  crops of all its faces.
- `scan` makes the crops of a photo when it computes its `faces`; a
  call finds them made unless they were deleted or the photo was
  scanned before scans made them.
- An entry is `None` when the crop cannot be made: the label of a face
  elsewhere has no picture, the photo has no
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
`listing(paths)` and shows what it returns.

### Layout

- **Sidebar.** One row per person in `named`, then one per group in
  `unnamed`, both in the order given, then one per person without a
  face in the set, by name. A person's row shows the name, the number
  of `faces`, of the suggested and of the rejected among them if there
  are any, and the crop of the first labelled face, else of the first
  face, else of the first rejected face, else of the first face
  elsewhere, else none. A group's row shows
  the number of faces and the crop of the first face. During a face
  search every row with a face also shows its likeness. On start the
  first row is selected.
- **Name entry**, above the grid. It holds the person's name, or is
  empty for a group. It completes from the names of `label_counts()`.
  When a group is shown, it has the keyboard focus.
- **Filter**, under the name entry: one of All, Confirmed, Suggested,
  Rejected and Elsewhere, All on start. It says which faces of a person
  the grid shows: the suggested and the labelled, the labelled, the
  suggested, the rejected, or those elsewhere, which All leaves out. It
  stays as rows are chosen, and does not apply to
  groups.
- **Grid.** The faces of the selected row that the filter lets through,
  as crops. For a person: suggested faces first, the most similar
  first, then labelled faces in the order given; labelled faces have a
  green frame. Rejected faces and those of a group are in the order
  given. Hovering over a crop shows what else is known of the face: its
  name, with a question mark and the similarity if it is suggested, the
  names it is labelled as not being, and its path, or that its photo is
  deleted or not among these.
- **Progress bar**, under the filter. It moves while an action, a
  face search, a refresh or a preview runs, and is empty otherwise.
- **Status line.** "N photos are not scanned" when `unscanned` is not
  empty, and the error of the last action if it failed.

While there is no row, the place of the grid says why: "Loading
faces..." while a refresh runs, as on start, and "No faces in these
photos" after one that listed none. After a refresh that failed it is
empty.

### Face search

"Find face..." (button, `Ctrl+F`) asks for an image file and calls
`likeness(image, paths)`. `Ctrl+V` calls it with the pixels of the
image on the clipboard, wherever the keyboard focus is, and also when a
search is on, which the new one replaces. A clipboard that holds no
image is left to the name entry, which pastes its text. Until the
search ends:

- The rows, people and groups alike, are in the order of their
  likeness, highest first; rows of equal likeness keep the order of the
  listing, and rows without a face come last. The grid is as without a
  search.
- The order is kept through every refresh, from the one call: a face
  scanned since has the likeness -1.
- The button reads "End search"; it, or `Ctrl+F`, ends the search, and
  the rows are in the order of the listing again.

A search starts and ends as an action does, one at a time, but without
a refresh: the rows of the listing are put in the new order, and the
first row is selected. A search that fails has ended, and is followed
by a refresh.

### Selection

The grid has a multiple selection: click, `Ctrl`+click, `Shift`+click,
`Ctrl+A` for all faces shown, `Escape` for none. `Ctrl+A` selects them
wherever the keyboard focus is, except in a name entry that holds text,
which it selects instead. Choosing another row or another filter clears
the selection, and so does a refresh.

### Actions

`NAME` is the text of the name entry with surrounding whitespace
removed; `PERSON` is the name of the selected row.

| Action | Trigger | Available | Calls |
|---|---|---|---|
| Name | `Enter` in the name entry | faces selected, `NAME` not empty | `label(NAME, faces)` with the selected faces |
| Rename | button, `F2` | person, `NAME` not empty and not `PERSON` | `rename(PERSON, NAME)` |
| Confirm | button, `c` | person, faces selected | `label(PERSON, faces)` with the selected faces |
| Not this person | button, `n` | person, faces selected | `label(PERSON, faces, negative=True)` with the selected faces |
| Forget | button, `Delete` | faces selected | `unlabel(faces, PERSON)` with the selected faces; for a group, `unlabel(faces)` |
| Delete person | button | person | `delete(PERSON)` |

- No action takes all faces of a row by itself: to name a group, its
  faces are selected first, with `Ctrl+A`.
- `c`, `n` and `Delete` act when the grid or the photo has the keyboard
  focus.
- Forget on a person's row removes only what the faces' labels say
  about that person: the name of a labelled face, the rejection of a
  rejected one. On a group's row it removes every label of the faces,
  which are rejections.
- Rename and Delete person apply to every label of the person, also
  outside the set. If `NAME` is already in `label_counts()`, Rename
  merges the two people. Before a merge and before Delete person the
  window asks for confirmation, for the latter with the number of
  labels, and calls nothing if it is refused.
- After the call of an action, the listing is refreshed. One action
  runs at a time: until the refresh is done, the action controls are
  insensitive, while the window still scrolls and repaints.
- After a refresh of a person, the selected row is the person of the
  same name (the new name after a rename); if that person is no longer
  listed, the row at the same position in the sidebar, or the last row.
  The grid then has the keyboard focus, or the photo if it is shown.
- After a refresh of a group, the selected row is the group at the same
  position among the groups; the last group if there are fewer; the
  last row if there is no group.

### Photo view

Activating a face (double click, or `Enter` in the grid) selects it
and shows its photo in place of the grid: the file from
`preview(path)`, scaled to fit, with the path shown. A face elsewhere is
only selected.

- Every face of the photo that the listing has is outlined, the
  selected ones more boldly, with its name under the box: `Alice` if it
  is labelled, `Alice?` if it is suggested, nothing if it has no name.
- Hovering over a box shows what hovering over the face's crop shows.
- A click on a box selects that face as the grid would: the row that
  lists it becomes the selected row, the filter All, and the face the
  selection. The actions then act on it.
- An action leaves the photo shown; after its refresh the boxes are
  those of the new listing. `Escape` returns to the grid.

### Crops

The window shows the files that `crops` returns.

- Crops are requested in the background, 4 faces per call, so that
  they show as they are made, and one call at a time: first the faces
  visible in the grid, then the rest of what the grid shows, then the
  faces shown in the sidebar, then every other face of the listing. The order is decided anew before each call.
- A face whose crop has not arrived shows an empty square. A `None`
  entry shows a broken-image icon and is not requested again until the
  next refresh.

### Process and thread

No call into `flashback` runs on the GTK main thread, and the window
scrolls, repaints and resizes at all times.

- Actions, face searches, refreshes and previews run in order in one
  process of their own, started with the window; a thread of the
  window waits for each. Made on that thread, they would keep the
  Python interpreter to themselves for seconds on end, while faces are
  grouped or the model libraries are loaded, and the window would
  stand still.
- `crops` calls run on a second thread, so that crops do not delay
  actions; they mostly wait for files.
- The process ends with the window, however that ends. If the process
  dies, the action it was performing fails, and so does every later
  one.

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
  present it, the two threads and the process.
- The threads and the process live as long as the window: exiftool
  dies with the thread that started it, and the face models stay
  loaded.
- The process is started afresh, not as a copy of the window's, and
  loads the module of the entry point, `flashback_faces`. That module
  therefore loads GTK only when the window is opened.

## Acceptance criteria

Each has a test marked `# window criterion N`, run by `just check`
without a display and with the fake models. The widgets are checked by
hand.

1. `label_counts()` returns exactly the names that have a label, each
   with the number of its labels, in the order of `people`.
2. `crops` returns one file per face in order. Each is a 512 x 512 JPEG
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
   longer gives that face the name. Said twice, it is stored once.
7. The window's code other than its widgets and a face search,
   `label_counts`, `crops` and `preview` run with PyTorch made
   unimportable.
8. The window's code other than its widgets, and every `flashback`
   command, run with `gi` made unimportable.
9. The rows are the people and groups of `people` in its order, with
   their counts; a person's faces list the suggested before the
   labelled.
10. Naming labels the selected faces, and nothing when none is
    selected. After all faces of a group are named, the selected row is
    the group at the same position.
11. Confirm turns the selected suggested faces into labelled ones.
12. After "Not this person" on suggested and on labelled faces, none of
    them is among that person's faces: they are its rejected ones.
    Confirm takes a rejection back.
13. Rename lists the person's faces under the new name, with or
    without a selection. Onto an existing name it asks first; refused,
    it calls nothing.
14. Forget removes the labels of the selected faces; on a person's row,
    only those about that person.
15. A failing call leaves the rows as `people` reports them and puts
    its error in the status line.
16. A session of every action, a face search, `crops` and `preview`
    leaves the photo directory byte-for-byte and listing-for-listing
    unchanged.
17. `likeness` gives every face of the set its cosine similarity to the
    largest face of the image, also for an image that is not scanned or
    is given as pixels, and stores nothing. For an image without a face
    it raises.
18. A face search puts the rows, people and groups alike, in the order
    of their likeness, shows it in each row and selects the first row.
    The order holds after an action; ending the search restores the
    order of `people`. A search for pixels does the same, and replaces
    a search that is on.
19. While there is no row, the window says that the faces are loading
    until the refresh is done, then that there are none; nothing after
    a refresh that failed.
20. Each filter shows its faces of a person: the suggested and the
    labelled, the labelled, the suggested, those labelled as not being
    that person, or those elsewhere; all the faces of a group. Choosing one clears
    the selection, and the actions act on the faces it shows.
21. A person whose faces in the set are all rejected has a row, and so
    has a person with labels and no face in the set, after the groups.
    Either can be renamed and deleted. Delete person asks first, with
    the number of labels; confirmed, no label of that name is left.
22. The faces of a photo are those of the listing on it, each with its
    name, marked if it is only suggested. A click on one selects it in
    the row that lists it, with the filter All.
23. The calls of actions are made by another process, which loads
    neither GTK nor a model library and ends when the window's end of
    the connection closes. Once it has died, an action fails with an
    error and leaves the rows as they were.
24. After a labelled photo is deleted, and forgotten by `scan --prune`,
    its faces are among those elsewhere of the people they are labelled
    as, with the pictures of the labels as crops. They can be selected,
    named and forgotten there; one that is forgotten names nobody.

## Known limitations

- A crop that `scan` did not make needs its photo decoded once, about
  0.1 s per photo on one thread. A large group fills in over several
  seconds the first time.
- Every action recomputes the listing: about 0.01 s with 600 unnamed
  faces, 0.2 s with 4,000, 4 s with 15,000, 14 s with 28,000, where it
  needs 7 GB of memory. Meanwhile the window keeps the rows it showed,
  with the action controls insensitive.
- The progress bar shows that something runs, not how far it is: most
  of a refresh is one library call.
- If the process that makes the calls dies, as when grouping the faces
  of a very large set runs out of memory, the status line says so, and
  the window has to be opened again: the process is not started a
  second time.
- A suggested face shows its similarity, but not the labelled face it
  comes from.
- Rejections on photos outside the paths given are not shown, nor are
  labels that match no face of their photo, as after a change of the
  face model; only Rename and Delete person reach them.
- Assigning a name drops the face's rejections: once the name is
  removed, the face may be suggested the rejected names again.
- The first face search of a window takes 3 to 7 s longer than the
  later ones: the model libraries are imported and the face models
  loaded.
- A face search takes the largest face of the image and does not show
  which one that was; an image of several people has to be cropped
  first. Only JPEG, PNG and NEF files are accepted, and from the
  clipboard only an image, not a copied file.
- On X11, GTK does not hand over a large image of the clipboard, as
  seen with a PNG of 12 MB, and `Ctrl+V` then does nothing. On Wayland
  it does.
- Crops and previews of deleted photos stay until `scan --prune`.
- Naming faces whose crops have not arrived yet decodes their photos
  first, as labels hold the crops.
- Installing the distribution pulls in GTK.
