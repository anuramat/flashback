"""The commands that only read stored output."""

import argparse
import statistics
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from operator import itemgetter
from typing import Any

import numpy as np

from flashback import faces, store
from flashback.store import Record

# best-shot rule, to be tuned on real bursts
CLIP_EXCESS = 0.02
MEDIAN_SHIFT = 0.15

UNNAMED_CUT = 0.55


def tree(vectors: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """Average-linkage tree on cosine distance: SciPy linkage matrix and leaf order."""
    from scipy.cluster import hierarchy  # slow to import

    if len(vectors) < 2:
        return np.empty((0, 4)), list(range(len(vectors)))
    linkage = hierarchy.linkage(np.array(vectors, float), "average", "cosine")
    return linkage, hierarchy.leaves_list(linkage).tolist()


def cut(linkage: np.ndarray, order: list[int], distance: float) -> list[list[int]]:
    """The flat clusters of a tree at a distance, in tree order."""
    from scipy.cluster import hierarchy

    # fewer than two leaves have no linkage: each is its own cluster
    labels = hierarchy.fcluster(linkage, distance, "distance") if order[1:] else order
    return [list(group) for _, group in groupby(order, key=lambda leaf: labels[leaf])]


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two normalised embeddings."""
    return float(a.astype(np.float32) @ b.astype(np.float32))


def info(args: argparse.Namespace) -> list[dict[str, Any]]:
    names = faces.Names()
    documents = []
    for path, fingerprint, outputs in store.records(args.paths)[0]:
        document = {"path": path, "fingerprint": fingerprint} | {
            name: output for name, output in outputs.items() if name not in store.ARRAYS
        }
        if "faces" in outputs:
            document["faces"] = [
                faces.describe(face, *names.resolve(fingerprint, face))
                for face in outputs["faces"]
            ]
        documents.append(document)
    return documents


def clusters(args: argparse.Namespace) -> dict[str, Any]:
    scanned, unscanned = store.records(args.paths, "embedding")
    linkage, order = tree([record.outputs["embedding"] for record in scanned])
    if args.cut is not None:
        groups = cut(linkage, order, args.cut)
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


def same_burst(a: Record, b: Record, args: argparse.Namespace) -> bool:
    before, after = a.outputs["meta"], b.outputs["meta"]
    gap = datetime.fromisoformat(after["time"]) - datetime.fromisoformat(before["time"])
    return (
        before["camera"] == after["camera"]
        and gap.total_seconds() <= args.max_gap
        and similarity(a.outputs["embedding"], b.outputs["embedding"])
        >= args.min_similarity
    )


def ranked(burst: list[Record]) -> dict[str, Any]:
    """A burst with its frames ranked by focus and exposure only."""
    detected = [record.outputs["faces"] for record in burst]
    if all(len(found) for found in detected):
        focus = [float(faces.largest(found)["focus"]) for found in detected]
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


def bursts(args: argparse.Namespace) -> dict[str, Any]:
    scanned, unscanned = store.records(
        args.paths, "meta", "embedding", "focus", "exposure", "faces"
    )
    timed = [record for record in scanned if record.outputs["meta"]["time"]]
    timed.sort(key=lambda record: itemgetter("camera", "time")(record.outputs["meta"]))
    runs: list[list[Record]] = []  # maximal runs of photos that belong together
    for record in timed:
        if runs and same_burst(runs[-1][-1], record, args):
            runs[-1].append(record)
        else:
            runs.append([record])
    return {
        "bursts": [ranked(run) for run in runs if len(run) > 1],
        "unscanned": unscanned,
    }


def search(args: argparse.Namespace) -> dict[str, Any]:
    from flashback import models

    scanned, unscanned = store.records(args.paths, "embedding")
    query = models.embed_text(args.query, "cpu")  # one short text: no gain from a GPU
    results = [
        {"path": path, "similarity": similarity(outputs["embedding"], query)}
        for path, _, outputs in scanned
    ]
    results.sort(key=lambda result: -result["similarity"])
    return {"results": results[: args.limit], "unscanned": unscanned}


def people(args: argparse.Namespace) -> dict[str, Any]:
    scanned, unscanned = store.records(args.paths, "faces")
    names = faces.Names()
    named = defaultdict(list)
    unnamed, embeddings = [], []
    for path, fingerprint, outputs in scanned:
        for index, face in enumerate(outputs["faces"]):
            entry = {"path": path, "face": index, "box": face["box"].tolist()}
            name, labelled = names.resolve(fingerprint, face)
            if name:
                named[name].append(entry | {"labelled": labelled})
            else:
                unnamed.append(entry)
                embeddings.append(face["embedding"])
    groups = cut(*tree(embeddings), UNNAMED_CUT)
    return {
        "named": [
            {"name": name, "faces": found} for name, found in sorted(named.items())
        ],
        "unnamed": [
            [unnamed[leaf] for leaf in sorted(group)]
            for group in sorted(groups, key=len, reverse=True)
        ],
        "unscanned": unscanned,
    }


def label(args: argparse.Namespace) -> dict[str, Any]:
    cache, state = store.cache(), store.state()
    with state:
        for fingerprint, box in (faces.locate(cache, face) for face in args.faces):
            if not args.negative:
                faces.unlabel(state, fingerprint, box, positive_only=True)
            state.execute(
                "INSERT INTO label VALUES (?, ?, ?, ?, ?, ?, ?)",
                (fingerprint, *box, args.name, args.negative),
            )
    return {"labelled": len(args.faces)}


def unlabel(args: argparse.Namespace) -> dict[str, Any]:
    cache, state = store.cache(), store.state()
    with state:
        removed = sum(
            faces.unlabel(state, *faces.locate(cache, face)) for face in args.faces
        )
    return {"removed": removed}


def rename(args: argparse.Namespace) -> dict[str, Any]:
    state = store.state()
    with state:
        renamed = state.execute(
            "UPDATE label SET name = ? WHERE name = ?", (args.new, args.old)
        )
    return {"renamed": renamed.rowcount}
