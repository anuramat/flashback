"""Face labels, name resolution and the values derived from landmarks."""

import re
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from flashback import store

MATCH_IOU = 0.5  # a label belongs to the detected face it overlaps this much
NAME_SIMILARITY = 0.45  # to be tuned on real data

# The 106 landmarks: the contours of the two eyes and of the mouth, and the
# mouth corners.
EYES = slice(33, 43), slice(87, 97)
MOUTH = slice(52, 72)
MOUTH_CORNERS = [52, 61]
# Display scales, guessed from a handful of faces. Eye height over width:
EYE_CLOSED, EYE_WIDE_OPEN = 0.1, 0.4
# Lift of the mouth corners above the centre of the mouth, in mouth widths:
NEUTRAL_LIFT, BROAD_SMILE_LIFT = 0.02, 0.15


def aspect(points: np.ndarray) -> float:
    """The extent of points across their main axis over the extent along it."""
    centred = points - points.mean(axis=0)
    along, across = np.ptp(centred @ np.linalg.svd(centred)[2].T, axis=0)
    return across / along


def eyes_open(landmarks: np.ndarray) -> float:
    """10 = wide open, 0 = closed."""
    height = np.mean([aspect(landmarks[eye]) for eye in EYES])
    openness = (height - EYE_CLOSED) / (EYE_WIDE_OPEN - EYE_CLOSED)
    return float(np.clip(openness, 0, 1) * 10)


def smile(landmarks: np.ndarray) -> float:
    """5 = neutral, 10 = broad smile, 0 = frown."""
    centre = landmarks[MOUTH].mean(axis=0)
    left, right = landmarks[MOUTH_CORNERS]
    eyes = np.concatenate([landmarks[eye] for eye in EYES]).mean(axis=0)
    up = (eyes - centre) / np.linalg.norm(eyes - centre)
    lift = ((left + right) / 2 - centre) @ up / np.linalg.norm(right - left)
    smiling = (lift - NEUTRAL_LIFT) / (BROAD_SMILE_LIFT - NEUTRAL_LIFT)
    return float(np.clip(5 + 5 * smiling, 0, 10))


def describe(face: np.void, name: str | None, labelled: bool) -> dict[str, Any]:
    """A face as printed by info."""
    return {
        "box": face["box"].tolist(),
        "confidence": float(face["confidence"]),
        "focus": float(face["focus"]),
        "eyes_open": eyes_open(face["landmarks"]),
        "smile": smile(face["landmarks"]),
        "name": name,
        "labelled": labelled,
    }


def area(box: Sequence[float]) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def largest(faces: np.ndarray) -> np.void:
    return max(faces, key=lambda face: area(face["box"]))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    shared = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return shared / (area(a) + area(b) - shared)


def locate(cache: sqlite3.Connection, face: str) -> tuple[str, list[float]]:
    """The fingerprint and box of a face written PATH#INDEX."""
    path, _, index = face.rpartition("#")
    fingerprint = store.fingerprint(path)
    found = store.load(cache, fingerprint)["faces"]
    return fingerprint, found[int(index)]["box"].tolist()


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


class Resolved(NamedTuple):
    """What the labels make of a face."""

    name: str | None
    labelled: bool  # the name comes from a label on that face
    similarity: float | None  # to the nearest reference of the name, if suggested
    rejected: list[str]  # the names it is labelled as not being


class Names:
    """Name resolution: the labels joined with the stored faces."""

    def __init__(self) -> None:
        # fingerprint -> (box, name, negative) of its labels
        self.labels = defaultdict(list)
        for fingerprint, *box, name, negative in store.state().execute(
            "SELECT * FROM label ORDER BY rowid"
        ):
            self.labels[fingerprint].append((box, name, negative))
        cache = store.cache()
        references = defaultdict(list)
        for fingerprint in self.labels:
            for face in store.load(cache, fingerprint).get("faces", ()):
                for name in self.labelled(fingerprint, face)[0]:
                    references[name].append(face["embedding"])
        # name -> embeddings of the faces carrying a positive label for it
        self.references = {
            name: np.array(embeddings, np.float32)
            for name, embeddings in references.items()
        }

    def labelled(self, fingerprint: str, face: np.void) -> tuple[list[str], list[str]]:
        """The names a face is labelled as being, and as not being."""
        names = [], []
        for box, name, negative in self.labels.get(fingerprint, ()):
            if iou(box, face["box"]) >= MATCH_IOU:
                names[negative].append(name)
        return names

    def resolve(self, fingerprint: str, face: np.void) -> Resolved:
        positive, negative = self.labelled(fingerprint, face)
        rejected = sorted(set(negative))
        if positive:
            return Resolved(positive[-1], True, None, rejected)
        embedding = face["embedding"].astype(np.float32)
        similarity, name = max(
            (
                (float((embeddings @ embedding).max()), name)
                for name, embeddings in self.references.items()
                if name not in negative
            ),
            default=(0.0, None),
        )
        if similarity < NAME_SIMILARITY:
            return Resolved(None, False, None, rejected)
        return Resolved(name, False, similarity, rejected)
