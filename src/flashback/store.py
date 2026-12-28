"""Photo sets, fingerprints and the two databases."""

import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import numpy as np

SUFFIXES = {".jpg", ".jpeg", ".nef"}

# Output name -> producer id. An id MUST be bumped whenever the model, its
# weights or its preprocessing change.
PRODUCERS = {
    "meta": "exiftool@1",
    "embedding": "siglip2-so400m-patch14-384@1",
    "focus": "laplacian-tiles@1",
    "exposure": "clipping@1",
    "shake": "slopes-alike@1",
    "faces": "faces-buffalo_l@1",
}

# box as fractions of the analysed image, landmarks in its pixels
FACE = np.dtype(
    [
        ("box", "<f4", 4),
        ("confidence", "<f4"),
        ("landmarks", "<f4", (106, 2)),
        ("embedding", "<f2", 512),
        ("focus", "<f4"),
    ]
)
# Outputs stored as raw arrays; every other output is stored as JSON.
ARRAYS = {"embedding": np.dtype("<f2"), "faces": FACE}


class Record(NamedTuple):
    path: str
    fingerprint: str
    outputs: dict[str, Any]  # current outputs only


def expand(args: list[str]) -> Iterator[str]:
    """The files named by PATH arguments."""
    for arg in args:
        if arg == "-":
            yield from expand(sys.stdin.read().splitlines())
        elif os.path.isdir(arg):
            for root, dirs, files in os.walk(arg):
                dirs.sort()
                yield from (os.path.join(root, file) for file in sorted(files))
        else:
            yield arg


def supported(path: str) -> bool:
    return Path(path).suffix.lower() in SUFFIXES


def fingerprint(path: str) -> str:
    with open(path, "rb") as file:
        return digest(file)


def digest(file: BinaryIO) -> str:
    """The fingerprint of an open file."""
    # This format is part of the store and MUST NOT change between versions.
    size = file.seek(0, os.SEEK_END)
    file.seek(0)
    head = file.read(65536)
    file.seek(max(size - 65536, 0))
    tail = file.read()
    return hashlib.blake2b(
        size.to_bytes(8, "little") + head + tail, digest_size=16
    ).hexdigest()


def connect(name: str, *schema: str) -> sqlite3.Connection:
    data_home = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    home = Path(os.environ.get("FLASHBACK_HOME") or Path(data_home) / "flashback")
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / name)
    db.execute("PRAGMA journal_mode=WAL")
    for statement in schema:
        db.execute(statement)
    return db


def cache_home() -> Path:
    """Where the weights, crops and previews are kept; safe to delete."""
    cache_home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache_home) / "flashback"


def cache() -> sqlite3.Connection:
    return connect(
        "cache.db",
        "CREATE TABLE IF NOT EXISTS output (fingerprint TEXT, name TEXT,"
        " producer TEXT, payload, PRIMARY KEY (fingerprint, name))",
    )


def state() -> sqlite3.Connection:
    return connect(
        "state.db",
        "CREATE TABLE IF NOT EXISTS label (fingerprint TEXT, x1 REAL, y1 REAL,"
        " x2 REAL, y2 REAL, name TEXT, negative INTEGER, picture BLOB)",
        # when the labels on a face were last edited, 0 if that was before this table
        "CREATE TABLE IF NOT EXISTS edit AS"
        " SELECT DISTINCT fingerprint, x1, y1, x2, y2, 0.0 AS time FROM label",
        "CREATE INDEX IF NOT EXISTS label_photo ON label (fingerprint)",
        "CREATE INDEX IF NOT EXISTS edit_photo ON edit (fingerprint)",
    )


def load(db: sqlite3.Connection, fingerprint: str) -> dict[str, Any]:
    """The current outputs of a photo."""
    rows = db.execute(
        "SELECT name, producer, payload FROM output WHERE fingerprint = ?",
        (fingerprint,),
    )
    return {
        name: np.frombuffer(payload, ARRAYS[name])
        if name in ARRAYS
        else json.loads(payload)
        for name, producer, payload in rows
        if PRODUCERS.get(name) == producer
    }


def save(db: sqlite3.Connection, fingerprint: str, name: str, value: Any) -> None:
    payload = value.tobytes() if name in ARRAYS else json.dumps(value)
    db.execute(
        "INSERT OR REPLACE INTO output VALUES (?, ?, ?, ?)",
        (fingerprint, name, PRODUCERS[name], payload),
    )


def prune(kept: set[str]) -> int:
    """Deletes the outputs of every other fingerprint; returns how many it had."""
    db = cache()
    stored = {key for (key,) in db.execute("SELECT DISTINCT fingerprint FROM output")}
    gone = [(key,) for key in stored - kept]
    with db:
        db.executemany("DELETE FROM output WHERE fingerprint = ?", gone)
    db.execute("VACUUM")
    return len(gone)


def records(args: list[str], *needs: str) -> tuple[list[Record], list[str]]:
    """The photos of the set having every needed output, and the paths of the rest."""
    db = cache()
    scanned, unscanned = [], []
    for path in filter(supported, expand(args)):
        key = fingerprint(path)
        outputs = load(db, key)
        if outputs.keys() >= set(needs):
            scanned.append(Record(path, key, outputs))
        else:
            unscanned.append(path)
    return scanned, unscanned
