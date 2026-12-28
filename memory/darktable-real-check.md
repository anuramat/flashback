---
name: darktable-real-check
description: how to check `flashback darktable` against a library that the real darktable made, without touching anyone's own
metadata:
  type: reference
---

The tables that `flashback darktable` writes aren't a documented
interface, and the tests have only a copy of their schema. After changing
`src/flashback/darktable.py`, or when darktable is upgraded, do the first
two of these (done with 5.6.2 on 2026-12-04):

- **A genuine library:** `darktable-cli IN.jpg OUT.jpg --core --configdir
  $S/dt --library $S/dt/library.db --disable-opencl` imports the photo
  into a library that darktable makes. Photos and store come from the
  fakes of `tests/conftest.py`.
- **Whether darktable reads the tags:** export again with `--conf
  plugins/lighttable/export/metadata_flags=1003f`, which includes private
  tags, and read `Subject` and `HierarchicalSubject` with `exiftool`; with
  `3f`, they must be absent.
- **The lock:** `darktable` itself writes `library.db.lock`, with its pid
  and a NUL, and leaves it behind when it's killed.
- **Speed:** run the transaction with made-up names on copies of a big
  `library.db` and `data.db`.

You MUST NOT run `flashback darktable` without a scratch `--configdir`:
the default is the user's own library.
