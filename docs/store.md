# Store

A directory, `$FLASHBACK_HOME` or else `$XDG_DATA_HOME/flashback/`, holding two
SQLite databases:

- `cache.db` -- model output. One row per
  `(fingerprint, output name)`: producer id and payload. Safe to delete.
- `state.db` -- user state: face labels.

Queries MUST work while a scan is running (SQLite WAL). Copying the
directory to another machine carries everything; nothing in it refers
to a path or a host.

## Fingerprint

```
fingerprint = hex(blake2b-128(size as 8 bytes little-endian
                              || first min(size, 65536) bytes
                              || last  min(size, 65536) bytes))
```

This format is part of the store and MUST NOT change between versions.
