# Store

A directory, `$FLASHBACK_HOME` or else `$XDG_DATA_HOME/flashback/`, holding two
SQLite databases:

- `cache.db` -- model output. One row per
  `(fingerprint, output name)`: producer id and payload. Safe to delete.
  The picture of a label has a fingerprint too, and `faces` as its only
  output, computed with a black border around it that is as wide as the
  picture: without one, the detector misses a third of the faces.
- `state.db` -- user state: face labels, one row per label, with the
  JPEG picture of the face, and `edit`, the time at which the labels on
  a face were last edited, one row per face. It is 0 for labels older
  than that table. A face keeps its row when it loses its labels, so
  that [`sync`](commands.md#flashback-sync-host) can tell a removed
  label from one that the other host has not seen.

Only `scan --prune` deletes rows of `cache.db`, and only labelling
commands and `sync` those of `state.db`.

Queries MUST work while a scan is running (SQLite WAL). Copying the
directory to another machine carries everything; nothing in it refers
to a path or a host. For two machines that are both in use, `sync`
exchanges the labels; each scans its own photos.

## Fingerprint

```
fingerprint = hex(blake2b-128(size as 8 bytes little-endian
                              || first min(size, 65536) bytes
                              || last  min(size, 65536) bytes))
```

This format is part of the store and MUST NOT change between versions.
