"""The commands that only read stored output."""

import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from itertools import chain, groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import numpy as np

from flashback import faces, store
from flashback.faces import (
    check_name,
    labels,
    locate,
    remove_labels,
    stamp,
    stamp_person,
)
from flashback.store import Record

# best-shot rule, to be tuned on real bursts
CLIP_EXCESS = 0.02
MEDIAN_SHIFT = 0.15

UNNAMED_CUT = 0.55


def tree(vectors: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """Average-linkage tree on cosine distance: SciPy linkage matrix and leaf order."""
    from scipy.cluster import hierarchy  # slow to import
    from scipy.spatial.distance import squareform

    if len(vectors) < 2:
        return np.empty((0, 4)), list(range(len(vectors)))
    # one matrix product: SciPy's pairwise distances take many times longer
    unit = np.array(vectors, np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    # rounding puts the distance of equal vectors just below zero
    distances = np.clip(1 - squareform(unit @ unit.T, checks=False), 0, None)
    linkage = hierarchy.linkage(distances, "average")
    return linkage, hierarchy.leaves_list(linkage).tolist()


def flat(linkage: np.ndarray, order: list[int], distance: float) -> list[list[int]]:
    """The flat clusters of a tree at a distance, in tree order."""
    from scipy.cluster import hierarchy

    # fewer than two leaves have no linkage: each is its own cluster
    labels = hierarchy.fcluster(linkage, distance, "distance") if order[1:] else order
    return [list(group) for _, group in groupby(order, key=lambda leaf: labels[leaf])]


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two normalised embeddings."""
    return float(a.astype(np.float32) @ b.astype(np.float32))


def info(paths: list[str], with_faces: bool = True) -> list[dict[str, Any]]:
    records = store.records(paths)[0]
    documents = [
        {"path": path, "fingerprint": fingerprint}
        | {name: output for name, output in outputs.items() if name not in store.ARRAYS}
        for path, fingerprint, outputs in records
    ]
    if with_faces:
        found, spans = faces.stacked(records)
        described = faces.describe(found, chain(*faces.Names().resolve(records)))
        for document, record, span in zip(documents, records, spans, strict=True):
            if "faces" in record.outputs:
                document["faces"] = described[span]
    return documents


def clusters(paths: list[str], cut: float | None = None) -> dict[str, Any]:
    scanned, unscanned = store.records(paths, "embedding")
    linkage, order = tree([record.outputs["embedding"] for record in scanned])
    if cut is not None:
        groups = flat(linkage, order, cut)
        return {
            "clusters": [[scanned[leaf].path for leaf in group] for group in groups],
            "unscanned": unscanned,
        }
    # leaves are renumbered by their position in tree order
    nodes = np.argsort(order).tolist() + list(range(len(order), 2 * len(order)))
    return {
        "leaves": [scanned[leaf].path for leaf in order],
        "merges": [[nodes[int(a)], nodes[int(b)], d] for a, b, d, _ in linkage],
        "unscanned": unscanned,
    }


def same_burst(a: Record, b: Record, max_gap: float, min_similarity: float) -> bool:
    before, after = a.outputs["meta"], b.outputs["meta"]
    gap = datetime.fromisoformat(after["time"]) - datetime.fromisoformat(before["time"])
    return (
        before["camera"] == after["camera"]
        and gap.total_seconds() <= max_gap
        and similarity(a.outputs["embedding"], b.outputs["embedding"]) >= min_similarity
    )


def ranked(burst: list[Record]) -> dict[str, Any]:
    """A burst with its frames ranked by focus and exposure only."""
    subjects = [faces.subjects(record.outputs["faces"]) for record in burst]
    if all(len(found) for found in subjects):
        focus = [float(found["focus"].max()) for found in subjects]
    else:
        focus = [record.outputs["focus"] for record in burst]
    exposure = [record.outputs["exposure"] for record in burst]
    clipped = [frame["clip_high"] + frame["clip_low"] for frame in exposure]
    median = statistics.median(frame["median"] for frame in exposure)
    outlier = [
        clip - min(clipped) > CLIP_EXCESS
        or abs(frame["median"] - median) > MEDIAN_SHIFT
        for clip, frame in zip(clipped, exposure, strict=True)
    ]
    best_first = sorted(range(len(burst)), key=lambda i: (outlier[i], -focus[i]))
    return {
        "best": burst[best_first[0]].path,
        "frames": [
            {
                "path": record.path,
                "rank": best_first.index(i) + 1,
                "focus": focus[i],
                "outlier": outlier[i],
            }
            for i, record in enumerate(burst)
        ],
    }


def bursts(
    paths: list[str], max_gap: float = 2, min_similarity: float = 0.85
) -> dict[str, Any]:
    scanned, unscanned = store.records(
        paths, "meta", "embedding", "focus", "exposure", "faces"
    )
    timed = [record for record in scanned if record.outputs["meta"]["time"]]
    timed.sort(key=lambda record: itemgetter("camera", "time")(record.outputs["meta"]))
    runs: list[list[Record]] = []  # maximal runs of photos that belong together
    for record in timed:
        if runs and same_burst(runs[-1][-1], record, max_gap, min_similarity):
            runs[-1].append(record)
        else:
            runs.append([record])
    return {
        "bursts": [ranked(run) for run in runs if len(run) > 1],
        "unscanned": unscanned,
    }


def ranking(
    scanned: list[Record], score: Callable[[np.ndarray], float]
) -> list[dict[str, Any]]:
    """The photos with the score of their embedding as their similarity, best first."""
    results = [
        {"path": path, "similarity": score(outputs["embedding"])}
        for path, _, outputs in scanned
    ]
    return sorted(results, key=lambda result: -result["similarity"])


def search(query: str, paths: list[str], limit: int | None = None) -> dict[str, Any]:
    from flashback import models

    scanned, unscanned = store.records(paths, "embedding")
    embedded = models.embed_text(query, "cpu")  # one short text: no gain from a GPU
    results = ranking(scanned, lambda embedding: similarity(embedding, embedded))
    return {"results": results[:limit], "unscanned": unscanned}


def similar(
    to: list[str], paths: list[str], unlike: Sequence[str] = (), nearest: bool = False
) -> dict[str, Any]:
    scanned, unscanned = store.records(paths, "embedding")
    among = np.max if nearest else np.mean  # of the similarities to references

    def references(args: Sequence[str]) -> np.ndarray:
        found = store.records(list(args), "embedding")[0]
        return np.array([record.outputs["embedding"] for record in found], np.float32)

    liked, disliked = references(to), references(unlike)

    def score(embedding: np.ndarray) -> float:
        embedding = embedding.astype(np.float32)
        against = among(disliked @ embedding) if len(disliked) else 0
        return float(among(liked @ embedding) - against)

    return {"results": ranking(scanned, score), "unscanned": unscanned}


def people(paths: list[str]) -> dict[str, Any]:
    return resolved_people(*store.records(paths, "faces"))


def resolved_people(scanned: list[Record], unscanned: list[str]) -> dict[str, Any]:
    names = faces.Names()
    named, refused = defaultdict(list), defaultdict(list)  # name -> faces
    unnamed, embeddings = [], []
    for (path, _, outputs), resolved in zip(
        scanned, names.resolve(scanned), strict=True
    ):
        for index, (face, (name, labelled, similarity, rejected)) in enumerate(
            zip(outputs["faces"], resolved, strict=True)
        ):
            box = face["box"].tolist()
            entry = {"path": path, "face": index, "box": box, "rejected": rejected}
            if name:
                known = {"labelled": labelled, "similarity": similarity}
                named[name].append(entry | known)
            else:
                unnamed.append(entry)
                embeddings.append(face["embedding"])
            for other in rejected:
                refused[other].append(entry)
    groups = flat(*tree(embeddings), UNNAMED_CUT)
    return {
        "named": [
            {
                "name": name,
                "faces": named.get(name, []),
                "rejected": refused.get(name, []),
            }
            for name in sorted(named.keys() | refused.keys())
        ],
        "unnamed": [
            [unnamed[leaf] for leaf in sorted(group)]
            for group in sorted(groups, key=len, reverse=True)
        ],
        "unscanned": unscanned,
    }


def listing(
    paths: list[str],
) -> tuple[dict[str, Any], dict[str, int], dict[str, list[str]]]:
    """What people prints, label_counts, and the labelled faces of every other photo.

    The latter are by name: those on photos that are gone, not in the set or not
    scanned.
    """
    scanned, unscanned = store.records(paths, "faces")
    here = {record.fingerprint for record in scanned}
    elsewhere = defaultdict(list)
    for name, fingerprint, *box in store.state().execute(
        "SELECT name, fingerprint, x1, y1, x2, y2 FROM label WHERE NOT negative"
        " ORDER BY rowid"
    ):
        if fingerprint not in here:
            elsewhere[name].append(faces.unplaced(fingerprint, box))
    return resolved_people(scanned, unscanned), label_counts(), dict(elsewhere)


def label_counts() -> dict[str, int]:
    """The number of labels of every name, in the order in which people lists names."""
    rows = store.state().execute("SELECT name, count(*) FROM label GROUP BY name")
    return dict(sorted(rows))


def likeness(image: str | np.ndarray, paths: list[str]) -> dict[str, float]:
    """The cosine similarity of each face of the set to the largest face of an image.

    The image is a file, which need not be scanned, or RGB pixels. Runs the face
    models on it; stores nothing.
    """
    from flashback import models, pictures

    pixels = pictures.Photo(image).image if isinstance(image, str) else image
    found = models.detect_faces(np.asarray(pixels))
    if not found:
        raise LookupError("no face in the image")
    sought = max(found, key=lambda face: faces.area(face.bbox)).normed_embedding
    return {
        f"{path}#{index}": similarity(face["embedding"], sought)
        for path, _, outputs in store.records(paths, "faces")[0]
        for index, face in enumerate(outputs["faces"])
    }


def label(name: str, faces: list[str], negative: bool = False) -> dict[str, Any]:
    """A face is labelled as one name, or else as not being each of several.

    With a name goes a picture of the face, which outlasts the photo.
    """
    from flashback import pictures

    check_name(name)
    cache, state = store.cache(), store.state()
    crops = [None] * len(faces) if negative else pictures.crops(faces)
    labelled = 0
    with state:
        for face, crop in zip(faces, crops, strict=True):
            fingerprint, box = locate(cache, face)
            found = labels(state, fingerprint, box)
            if negative and any(
                other != name and not rejected for _, other, rejected in found
            ):
                continue  # it is someone else, which says as much
            # a name replaces every label, a rejection those about its name
            remove_labels(state, fingerprint, box, name if negative else None)
            state.execute(
                "INSERT INTO label VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (fingerprint, *box, name, negative, crop and Path(crop).read_bytes()),
            )
            stamp(state, fingerprint, box)
            labelled += 1
    return {"labelled": labelled}


def unlabel(faces: list[str], name: str | None = None) -> dict[str, Any]:
    cache, state = store.cache(), store.state()
    removed = 0
    with state:
        for face in faces:
            fingerprint, box = locate(cache, face)
            if count := remove_labels(state, fingerprint, box, name):
                stamp(state, fingerprint, box)
                removed += count
    return {"removed": removed}


def rename(old: str, new: str) -> dict[str, Any]:
    check_name(new)
    state = store.state()
    with state:
        stamp_person(state, old)
        renamed = state.execute("UPDATE label SET name = ? WHERE name = ?", (new, old))
    return {"renamed": renamed.rowcount}


def delete(name: str) -> dict[str, Any]:
    state = store.state()
    with state:
        stamp_person(state, name)
        deleted = state.execute("DELETE FROM label WHERE name = ?", (name,))
    return {"deleted": deleted.rowcount}
