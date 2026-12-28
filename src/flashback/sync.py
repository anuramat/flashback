"""Brings the labels of two hosts together: the later edit of a face wins."""

import json
import sqlite3
import subprocess
import sys
from base64 import b64decode, b64encode
from collections import defaultdict
from collections.abc import Iterable
from itertools import compress
from typing import IO, Any

from flashback import store
from flashback.faces import MATCH_IOU, iou, labels, remove_labels, source, stamp

# fingerprint, box, time, and whether a label on the face has a picture: a scan
# adds it later, which is no edit. As a list: that is what JSON makes of it.
Edit = list[Any]


def edits(state: sqlite3.Connection) -> list[Edit]:
    """The last edit of every face that was ever labelled."""
    rows = state.execute(
        "SELECT *, EXISTS (SELECT 1 FROM label WHERE picture IS NOT NULL"
        " AND (label.fingerprint, label.x1, label.y1, label.x2, label.y2)"
        " = (edit.fingerprint, edit.x1, edit.y1, edit.x2, edit.y2)) FROM edit"
    )
    return [list(row) for row in rows]


def news(edits: Iterable[Edit], known: Iterable[Edit]) -> list[bool]:
    """Of each edit, whether it is later than every known one of the same face."""
    by_photo = defaultdict(list)
    for fingerprint, *box, time, pictured in known:
        by_photo[fingerprint].append((box, (time, pictured)))
    return [
        all(
            (time, pictured) > version
            for other, version in by_photo[fingerprint]
            if iou(box, other) >= MATCH_IOU
        )
        for fingerprint, *box, time, pictured in edits
    ]


def bundle(
    state: sqlite3.Connection, cache: sqlite3.Connection, edits: list[Edit]
) -> dict[str, Any]:
    """What another store needs to take the edits over.

    That is the labels now on each face, and the stored faces which hold the
    embeddings of the labels, so that these name faces there without a scan.
    """
    labelled, faces = [], {}
    for edit in edits:
        rows = []
        for rowid, _, negative in labels(state, edit[0], edit[1:5]):
            *row, picture = state.execute(
                "SELECT * FROM label WHERE rowid = ?", (rowid,)
            ).fetchone()
            rows.append([*row, picture and b64encode(picture).decode()])
            if not negative:
                key = source(cache, edit[0], picture)
                for producer, payload in cache.execute(
                    "SELECT producer, payload FROM output"
                    " WHERE fingerprint = ? AND name = 'faces'",
                    (key,),
                ):
                    faces[key] = producer, b64encode(payload).decode()
        labelled.append((edit, rows))
    return {"labelled": labelled, "faces": faces}


def merge(
    state: sqlite3.Connection, cache: sqlite3.Connection, bundle: dict[str, Any]
) -> int:
    """Takes over the edits of a bundle; returns how many faces that changed."""
    with cache:
        for key, (producer, payload) in bundle["faces"].items():
            if "faces" not in store.load(cache, key):
                cache.execute(
                    "INSERT OR REPLACE INTO output VALUES (?, 'faces', ?, ?)",
                    (key, producer, b64decode(payload)),
                )
    with state:
        # a face may have been labelled here since the bundle was asked for
        state.execute("BEGIN IMMEDIATE")
        new = news((edit for edit, _ in bundle["labelled"]), edits(state))
        for (fingerprint, *box, time, _), rows in compress(bundle["labelled"], new):
            remove_labels(state, fingerprint, box)
            state.executemany(
                "INSERT INTO label VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(*row, picture and b64decode(picture)) for *row, picture in rows],
            )
            stamp(state, fingerprint, box, time)
    return sum(new)


def exchange(incoming: IO[str], outgoing: IO[str], first: bool) -> dict[str, int]:
    """One side of a sync. The other runs this too, with `first` the other way round:
    were both to send at once, neither might be reading."""

    def swap(ours: Any) -> Any:
        theirs = None if first else receive(incoming)
        print(json.dumps(ours), file=outgoing, flush=True)
        return receive(incoming) if first else theirs

    state, cache = store.state(), store.cache()
    ours = edits(state)
    sent = [*compress(ours, news(ours, swap(ours)))]
    return {
        "received": merge(state, cache, swap(bundle(state, cache, sent))),
        "sent": len(sent),
    }


def receive(incoming: IO[str]) -> Any:
    if not (line := incoming.readline()):
        raise ConnectionError("the other side has ended")
    return json.loads(line)


def sync(host: str) -> dict[str, int]:
    if host == "-":  # stdout itself, as the CLI has redirected sys.stdout
        assert sys.__stdout__
        return exchange(sys.stdin, sys.__stdout__, first=False)
    with subprocess.Popen(
        ["ssh", "-C", host, "flashback sync -"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as peer:
        assert peer.stdin and peer.stdout
        document = exchange(peer.stdout, peer.stdin, first=True)
        receive(peer.stdout)  # its document: it has stored what it was sent
    return document
