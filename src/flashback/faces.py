"""Face labels, name resolution and the values derived from landmarks."""

import io
import re
import sqlite3
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import accumulate
from typing import Any, NamedTuple

import numpy as np

from flashback import store
from flashback.store import Record

MATCH_IOU = 0.5  # a label belongs to the detected face it overlaps this much
NAME_SIMILARITY = 0.45  # to be tuned on real data
# The face that the picture of a label was made of is centred on it, up to
# this share of the bordered picture, which is a quarter of that face.
OFF_CENTRE = 0.05

# The 106 landmarks: the contours of the two eyes and of the mouth, the
# mouth corners, the contours of the two cheeks and the tip of the nose.
EYES = slice(33, 43), slice(87, 97)
MOUTH = slice(52, 72)
MOUTH_CORNERS = [52, 61]
CHEEKS = slice(10, 17), slice(26, 33)
NOSE_TIP = 86
# Display scales, guessed from a handful of faces. Eye height over width:
EYE_CLOSED, EYE_WIDE_OPEN = 0.1, 0.4
# Lift of the mouth corners above the centre of the mouth, in mouth widths:
NEUTRAL_LIFT, BROAD_SMILE_LIFT = 0.02, 0.15
# What keeps a face from being the subject of a photo, to be tuned on real
# bursts. Its centre is this close to a side of the frame, in frame sizes:
MARGIN = 0.1
# or it is turned this far, which is at about 60 degrees:
TURNED = 1


# The four below take the landmarks of one face, or of any number of faces at
# once: one face at a time takes many times longer.


def aspect(points: np.ndarray) -> np.ndarray:
    """The extent of points across their main axis over the extent along it."""
    centred = points - points.mean(axis=-2, keepdims=True)
    turned = centred @ np.linalg.svd(centred)[2].swapaxes(-1, -2)
    along, across = np.moveaxis(np.ptp(turned, axis=-2), -1, 0)
    return across / along


def eyes_open(landmarks: np.ndarray) -> np.ndarray:
    """10 = wide open, 0 = closed."""
    height = np.mean([aspect(landmarks[..., eye, :]) for eye in EYES], axis=0)
    openness = (height - EYE_CLOSED) / (EYE_WIDE_OPEN - EYE_CLOSED)
    return np.clip(openness, 0, 1) * 10


def smile(landmarks: np.ndarray) -> np.ndarray:
    """5 = neutral, 10 = broad smile, 0 = frown."""
    centre = landmarks[..., MOUTH, :].mean(axis=-2)
    left, right = np.moveaxis(landmarks[..., MOUTH_CORNERS, :], -2, 0)
    eyes = np.concatenate([landmarks[..., eye, :] for eye in EYES], axis=-2).mean(
        axis=-2
    )
    up = (eyes - centre) / np.linalg.norm(eyes - centre, axis=-1, keepdims=True)
    width = np.linalg.norm(right - left, axis=-1)
    lift = np.vecdot((left + right) / 2 - centre, up) / width
    smiling = (lift - NEUTRAL_LIFT) / (BROAD_SMILE_LIFT - NEUTRAL_LIFT)
    return np.clip(5 + 5 * smiling, 0, 10)


def turn(landmarks: np.ndarray) -> np.ndarray:
    """0 = facing the camera, 1 = the nose tip is over the contour of a cheek."""
    one, other = (landmarks[..., cheek, :].mean(axis=-2) for cheek in CHEEKS)
    across = other - one
    tip = np.vecdot(landmarks[..., NOSE_TIP, :] - one, across)
    return abs(2 * tip / np.vecdot(across, across) - 1)


def stacked(records: Sequence[Record]) -> tuple[np.ndarray, list[slice]]:
    """The faces of the records as one array, and where in it those of each are."""
    found = [record.outputs.get("faces", np.zeros(0, store.FACE)) for record in records]
    ends = list(accumulate(map(len, found)))
    return np.concatenate([np.zeros(0, store.FACE), *found]), [
        slice(end - len(faces), end) for faces, end in zip(found, ends, strict=True)
    ]


def describe(faces: np.ndarray, resolved: Iterable["Resolved"]) -> list[dict[str, Any]]:
    """Faces as printed by info."""
    return [
        {
            "box": box,
            "confidence": confidence,
            "focus": focus,
            "eyes_open": eyes,
            "smile": smiling,
            "name": name,
            "labelled": labelled,
        }
        for box, confidence, focus, eyes, smiling, (name, labelled, *_) in zip(
            faces["box"].tolist(),
            faces["confidence"].tolist(),
            faces["focus"].tolist(),
            eyes_open(faces["landmarks"]).tolist(),
            smile(faces["landmarks"]).tolist(),
            resolved,
            strict=True,
        )
    ]


def area(box: Sequence[float]) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def subjects(faces: np.ndarray) -> np.ndarray:
    """The faces that their photo may be of: off its sides and not turned away."""
    centre = (faces["box"][:, :2] + faces["box"][:, 2:]) / 2
    inside = (abs(centre - 0.5) < 0.5 - MARGIN).all(axis=1)
    return faces[inside & (turn(faces["landmarks"]) < TURNED)]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    shared = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return shared / (area(a) + area(b) - shared)


def locate(cache: sqlite3.Connection, face: str) -> tuple[str, list[float]]:
    """The fingerprint and box of a face, written PATH#INDEX or as by `unplaced`."""
    path, _, index = face.rpartition("#")
    if "," in index:
        return path, [float(side) for side in index.split(",")]
    fingerprint = store.fingerprint(path)
    found = store.load(cache, fingerprint)["faces"]
    return fingerprint, found[int(index)]["box"].tolist()


def unplaced(fingerprint: str, box: Sequence[float]) -> str:
    """A labelled face, written without a path: its photo may be gone."""
    return f"{fingerprint}#{','.join(map(str, box))}"


def check_name(name: str) -> None:
    """A name is also a tag in darktable: | nests tags there, and , and ; list them."""
    if not name or name != name.strip() or re.search(r"[|,;\x00-\x1f\x7f]", name):
        raise ValueError(f"not a name: {name!r}")


def labels(
    state: sqlite3.Connection, fingerprint: str, box: Sequence[float]
) -> list[tuple[int, str, int]]:
    """The labels on a face: the row, the name and whether it is negative."""
    rows = state.execute(
        "SELECT rowid, name, negative, x1, y1, x2, y2 FROM label WHERE fingerprint = ?",
        (fingerprint,),
    )
    return [
        (rowid, name, negative)
        for rowid, name, negative, *labelled in rows.fetchall()
        if iou(labelled, box) >= MATCH_IOU
    ]


def remove_labels(
    state: sqlite3.Connection,
    fingerprint: str,
    box: Sequence[float],
    name: str | None = None,
) -> int:
    """Removes the labels on a face, about one name or about any; returns how many."""
    removed = [
        (rowid,)
        for rowid, labelled, _ in labels(state, fingerprint, box)
        if name in (None, labelled)
    ]
    state.executemany("DELETE FROM label WHERE rowid = ?", removed)
    return len(removed)


def stamp(
    state: sqlite3.Connection,
    fingerprint: str,
    box: Sequence[float],
    edited: float | None = None,
) -> None:
    """Records when the labels on a face were edited, by default now, for `sync`.

    A face that has lost its labels keeps the record: that is an edit too.
    """
    rows = state.execute(
        "SELECT rowid, x1, y1, x2, y2 FROM edit WHERE fingerprint = ?", (fingerprint,)
    )
    state.executemany(
        "DELETE FROM edit WHERE rowid = ?",
        [(rowid,) for rowid, *other in rows.fetchall() if iou(other, box) >= MATCH_IOU],
    )
    state.execute(
        "INSERT INTO edit VALUES (?, ?, ?, ?, ?, ?)",
        (fingerprint, *box, time.time() if edited is None else edited),
    )


def stamp_person(state: sqlite3.Connection, name: str) -> None:
    """Records an edit of every face with a label about a name."""
    rows = state.execute(
        "SELECT DISTINCT fingerprint, x1, y1, x2, y2 FROM label WHERE name = ?", (name,)
    )
    for fingerprint, *box in rows.fetchall():
        stamp(state, fingerprint, box)


def portrayed(cache: sqlite3.Connection, picture: bytes | None) -> list[np.ndarray]:
    """The embedding of the face that the picture of a label was made of.

    Empty if there is no picture, or if the face has not been found on it.
    """
    if picture is None:
        return []
    found = store.load(cache, store.digest(io.BytesIO(picture))).get("faces", ())

    def offset(face: np.void) -> float:
        return abs((face["box"][:2] + face["box"][2:]) / 2 - 0.5).max()

    nearest = sorted(found, key=offset)[:1]
    return [face["embedding"] for face in nearest if offset(face) < OFF_CENTRE]


def source(cache: sqlite3.Connection, fingerprint: str, picture: bytes | None) -> str:
    """The fingerprint whose stored faces have the embedding of a label.

    That is the picture of the label, or the photo itself if the picture is no
    substitute for it.
    """
    if picture and portrayed(cache, picture):
        return store.digest(io.BytesIO(picture))
    return fingerprint


def needed(cache: sqlite3.Connection) -> set[str]:
    """The fingerprints that labels need, whether or not their photos still exist."""
    rows = store.state().execute(
        "SELECT fingerprint, picture FROM label WHERE NOT negative"
    )
    return {source(cache, fingerprint, picture) for fingerprint, picture in rows}


class Resolved(NamedTuple):
    """What the labels make of a face."""

    name: str | None
    labelled: bool  # the name comes from a label on that face
    similarity: float | None  # to the nearest reference of the name, if suggested
    rejected: list[str]  # the names it is labelled as not being


class Names:
    """Name resolution: the labels joined with the stored faces."""

    def __init__(self) -> None:
        # fingerprint -> (rowid, box, name, negative) of its labels
        self.labels = defaultdict(list)
        cache, state = store.cache(), store.state()
        for rowid, fingerprint, *box, name, negative in state.execute(
            "SELECT rowid, fingerprint, x1, y1, x2, y2, name, negative FROM label"
            " ORDER BY rowid"
        ):
            self.labels[fingerprint].append((rowid, box, name, negative))
        references = defaultdict(list)
        for fingerprint, labels in self.labels.items():
            found = store.load(cache, fingerprint).get("faces", ())
            for rowid, box, name, negative in labels:
                if negative:
                    continue
                references[name] += [
                    face["embedding"]
                    for face in found
                    if iou(box, face["box"]) >= MATCH_IOU
                ] or portrayed(  # the photo is gone, or not scanned
                    cache,
                    *state.execute(
                        "SELECT picture FROM label WHERE rowid = ?", (rowid,)
                    ).fetchone(),
                )
        # name -> embeddings of the faces carrying a positive label for it
        self.references = {
            name: np.array(embeddings, np.float32)
            for name, embeddings in references.items()
            if embeddings
        }

    def labelled(self, fingerprint: str, face: np.void) -> tuple[list[str], list[str]]:
        """The names a face is labelled as being, and as not being."""
        names = [], []
        for _, box, name, negative in self.labels.get(fingerprint, ()):
            if iou(box, face["box"]) >= MATCH_IOU:
                names[negative].append(name)
        return names

    def resolve(self, records: Sequence[Record]) -> list[list[Resolved]]:
        """What the labels make of the faces of each record.

        All the faces at once: one at a time takes many times longer.
        """
        faces, spans = stacked(records)
        marks = [
            self.labelled(record.fingerprint, face)
            for record, span in zip(records, spans, strict=True)
            for face in faces[span]
        ]
        # name x face: the similarity to the nearest reference of the name;
        # no name comes first, with 0, which is what no reference at all gives
        names = [None, *sorted(self.references)]
        embeddings = faces["embedding"].astype(np.float32)
        nearest = np.zeros((len(names), len(faces)), np.float32)
        for row, name in enumerate(names[1:], 1):
            nearest[row] = (embeddings @ self.references[name].T).max(axis=1)
        for column, (_, negative) in enumerate(marks):
            for name in self.references.keys() & negative:
                nearest[names.index(name), column] = -np.inf
        # of equally similar names the last, as the greatest of (similarity, name)
        best = len(names) - 1 - nearest[::-1].argmax(axis=0)
        resolved = []
        for column, ((positive, negative), row) in enumerate(
            zip(marks, best.tolist(), strict=True)
        ):
            rejected = sorted(set(negative))
            similarity = float(nearest[row, column])
            if positive:
                resolved.append(Resolved(positive[-1], True, None, rejected))
            elif similarity < NAME_SIMILARITY:
                resolved.append(Resolved(None, False, None, rejected))
            else:
                resolved.append(Resolved(names[row], False, similarity, rejected))
        return [resolved[span] for span in spans]
