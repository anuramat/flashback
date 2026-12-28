import json
import os
import sqlite3
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import (
    GREEN,
    LANDMARKS,
    RED,
    Hosts,
    Run,
    angle,
    face,
    halves,
    imported,
    jpeg,
    put,
    texture,
)
from PIL import Image, ImageFilter

from flashback import faces, store

EXPOSURE = {"clip_high": 0.0, "clip_low": 0.0, "median": 0.4}
NO_FACES = np.zeros(0, store.FACE)


def frame(
    path: Path,
    time: str | None = "2026-05-01T14:03:22.000",
    degrees: float = 0,
    focus: float = 100,
    camera: str = "ACME / Cam / 1",
    faces: np.ndarray = NO_FACES,
    **exposure: float,
) -> Path:
    """A stored photo for burst tests."""
    return put(
        path,
        meta={"time": time, "camera": camera, "width": 6000, "height": 4000},
        embedding=angle(degrees).astype("<f2"),
        focus=focus,
        exposure=EXPOSURE | exposure,
        faces=faces,
    )


def partition(clusters: list[list[str]]) -> set[frozenset[str]]:
    return {frozenset(cluster) for cluster in clusters}


def cut_tree(tree: dict[str, Any], distance: float) -> list[list[str]]:
    """Cuts the tree printed by `clusters` the way a consumer would."""
    leaves = tree["leaves"]
    members = {index: [index] for index in range(len(leaves))}
    for number, (a, b, merge_distance) in enumerate(tree["merges"]):
        if merge_distance <= distance:
            members[len(leaves) + number] = members.pop(a) + members.pop(b)
    return [[leaves[index] for index in sorted(node)] for node in members.values()]


def test_info_format(run: Run, photos: Path) -> None:
    path = jpeg(
        photos / "a.jpg",
        halves(RED, GREEN),
        time="2026:05:01 14:03:22",
        subsecond="410",
    )
    assert run("info", path) == [
        {"path": str(path), "fingerprint": store.fingerprint(str(path))}
    ]
    run("scan", path)
    (record,) = run("info", path)
    assert record.keys() == {
        "path",
        "fingerprint",
        "meta",
        "focus",
        "exposure",
        "shake",
        "faces",
    }
    assert record["meta"]["time"] == "2026-05-01T14:03:22.410"
    assert isinstance(record["focus"], float)
    assert isinstance(record["shake"], float)
    assert record["exposure"].keys() == {"clip_high", "clip_low", "median"}
    assert [found["name"] for found in record["faces"]] == [None, None]
    assert [found["labelled"] for found in record["faces"]] == [False, False]
    assert all(0 <= found["eyes_open"] <= 10 for found in record["faces"])
    assert all(0 <= found["smile"] <= 10 for found in record["faces"])


def test_info_without_faces(run: Run, photos: Path) -> None:
    jpeg(photos / "a.jpg", halves(RED, GREEN))
    put(photos / "b.jpg", focus=1.0)
    run("scan", photos / "a.jpg")
    with_faces = run("info", photos)
    assert [len(record.get("faces", ())) for record in with_faces] == [2, 0]
    for record in with_faces:
        record.pop("faces", None)
    assert run("info", "--no-faces", photos) == with_faces


def test_info_lists_every_photo_in_order(run: Run, photos: Path) -> None:
    put(photos / "b.jpg", focus=1.0)
    put(photos / "a.jpg")
    (photos / "notes.txt").write_text("not a photo")
    assert [(Path(r["path"]).name, r.get("focus")) for r in run("info", photos)] == [
        ("a.jpg", None),
        ("b.jpg", 1.0),
    ]


def test_clusters_tree(run: Run, photos: Path) -> None:
    for name, degrees in (("a", 0), ("b", 60), ("c", 5), ("d", 62)):
        put(photos / f"{name}.jpg", embedding=angle(degrees).astype("<f2"))
    put(photos / "e.jpg", focus=1.0)
    tree = run("clusters", photos)
    assert tree["unscanned"] == [str(photos / "e.jpg")]
    # in tree order similar photos are adjacent
    names = [Path(leaf).stem for leaf in tree["leaves"]]
    assert {frozenset(names[:2]), frozenset(names[2:])} == {
        frozenset("ac"),
        frozenset("bd"),
    }
    (a, b, d1), (c, d, d2), (e, f, d3) = tree["merges"]
    assert {names[a], names[b]} == {"b", "d"}  # 2 degrees apart
    assert {names[c], names[d]} == {"a", "c"}  # 5 degrees apart
    assert {e, f} == {4, 5}  # node len(leaves) + k is the result of merge k
    assert d1 == pytest.approx(1 - np.cos(np.radians(2)), abs=1e-3)
    assert d2 == pytest.approx(1 - np.cos(np.radians(5)), abs=1e-3)
    # average linkage
    average = np.mean([1 - np.cos(np.radians(x)) for x in (60, 62, 55, 57)])
    assert d3 == pytest.approx(average, abs=1e-3)
    assert d1 <= d2 <= d3


def test_clusters_cut(run: Run, photos: Path) -> None:
    for name, degrees in (("a", 0), ("b", 60), ("c", 5), ("d", 62)):
        put(photos / f"{name}.jpg", embedding=angle(degrees).astype("<f2"))

    def cut_at(distance: float) -> set[frozenset[str]]:
        clusters = run("clusters", "--cut", distance, photos)["clusters"]
        return partition(
            [[Path(path).stem for path in cluster] for cluster in clusters]
        )

    assert cut_at(0) == partition([["a"], ["b"], ["c"], ["d"]])
    assert cut_at(0.01) == partition([["a", "c"], ["b", "d"]])
    assert cut_at(1) == partition([["a", "b", "c", "d"]])
    cut = run("clusters", "--cut", 0.01, photos)
    assert cut.keys() == {"clusters", "unscanned"}
    # flat clusters come in tree order
    leaves = run("clusters", photos)["leaves"]
    assert [path for cluster in cut["clusters"] for path in cluster] == leaves


@pytest.mark.parametrize("count", [0, 1, 2])
def test_clusters_of_tiny_sets(run: Run, photos: Path, count: int) -> None:
    paths = [
        str(put(photos / f"{i}.jpg", embedding=angle(90 * i).astype("<f2")))
        for i in range(count)
    ]
    tree = run("clusters", photos)
    assert sorted(tree["leaves"]) == paths
    assert len(tree["merges"]) == max(count - 1, 0)
    assert partition(run("clusters", "--cut", 0.5, photos)["clusters"]) == partition(
        [[path] for path in paths]
    )


# acceptance criterion 7
def test_cuts_nest_and_equal_the_cut_tree(run: Run, photos: Path) -> None:
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(6, 32))
    for i in range(60):
        vector = centres[i % 6] + rng.normal(scale=0.4 + 0.1 * (i % 6), size=32)
        put(
            photos / f"{i:02}.jpg",
            embedding=(vector / np.linalg.norm(vector)).astype("<f2"),
        )
    tree = run("clusters", photos)
    assert len(tree["leaves"]) == 60 and len(tree["merges"]) == 59
    merge_distances = [merge[2] for merge in tree["merges"]]
    assert merge_distances == sorted(merge_distances)

    cuts = [0, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 1, 2]
    # cutting exactly at a merge distance includes that merge
    cuts = sorted(cuts + merge_distances[::7])
    partitions = []
    for distance in cuts:
        clusters = run("clusters", "--cut", distance, photos)["clusters"]
        assert [path for cluster in clusters for path in cluster] == tree["leaves"]
        assert partition(clusters) == partition(cut_tree(tree, distance))
        partitions.append(partition(clusters))
    assert len(partitions[0]) == 60 and len(partitions[-1]) == 1
    assert len({len(p) for p in partitions}) > 5
    for finer, coarser in pairwise(partitions):
        assert all(any(small <= large for large in coarser) for small in finer)


def test_bursts_format(run: Run, photos: Path) -> None:
    a = frame(photos / "a.jpg", "2026-05-01T14:03:22.000", focus=640.5)
    b = frame(photos / "b.jpg", "2026-05-01T14:03:22.500", focus=902.5)
    c = put(photos / "c.jpg", focus=1.0)
    assert run("bursts", photos) == {
        "bursts": [
            {
                "best": str(b),
                "frames": [
                    {"path": str(a), "rank": 2, "focus": 640.5, "outlier": False},
                    {"path": str(b), "rank": 1, "focus": 902.5, "outlier": False},
                ],
            }
        ],
        "unscanned": [str(c)],
    }


def burst_names(document: dict[str, Any]) -> list[list[str]]:
    return [
        [Path(f["path"]).stem for f in burst["frames"]] for burst in document["bursts"]
    ]


def test_bursts_split_on_time_gap(run: Run, photos: Path) -> None:
    for name, second in (("a", 0.0), ("b", 2.0), ("c", 4.5), ("d", 5.0), ("e", 9.0)):
        frame(photos / f"{name}.jpg", f"2026-05-01T14:03:{second:06.3f}")
    assert burst_names(run("bursts", photos)) == [["a", "b"], ["c", "d"]]
    assert burst_names(run("bursts", "--max-gap", 2.5, photos)) == [list("abcd")]
    assert burst_names(run("bursts", "--max-gap", 0.4, photos)) == []
    assert burst_names(run("bursts", "--max-gap", 10, photos)) == [list("abcde")]


def test_bursts_split_on_similarity(run: Run, photos: Path) -> None:
    # cos(30 degrees) = 0.87, cos(35 degrees) = 0.82: only consecutive frames compare
    for name, second, degrees in (
        ("a", 0, 0),
        ("b", 1, 30),
        ("c", 2, 60),
        ("d", 3, 95),
    ):
        frame(photos / f"{name}.jpg", f"2026-05-01T14:03:0{second}.000", degrees)
    assert burst_names(run("bursts", photos)) == [["a", "b", "c"]]
    assert burst_names(run("bursts", "--min-similarity", 0.8, photos)) == [list("abcd")]
    assert burst_names(run("bursts", "--min-similarity", 0.9, photos)) == []


def test_bursts_are_per_camera(run: Run, photos: Path) -> None:
    for name, second, camera in (
        ("a", 0, "1"),
        ("b", 1, "2"),
        ("c", 2, "1"),
        ("d", 3, "2"),
    ):
        frame(photos / f"{name}.jpg", f"2026-05-01T14:03:0{second}.000", camera=camera)
    assert burst_names(run("bursts", photos)) == [["a", "c"], ["b", "d"]]


def test_bursts_ignore_photos_without_time(run: Run, photos: Path) -> None:
    frame(photos / "a.jpg", None)
    frame(photos / "b.jpg", None)
    frame(photos / "c.jpg")
    assert run("bursts", photos) == {"bursts": [], "unscanned": []}


def test_bursts_frames_in_capture_order(run: Run, photos: Path) -> None:
    for name, second in (("c", 0), ("a", 1), ("b", 2)):
        frame(photos / f"{name}.jpg", f"2026-05-01T14:03:0{second}.000", focus=second)
    (burst,) = run("bursts", photos)["bursts"]
    assert [Path(f["path"]).stem for f in burst["frames"]] == ["c", "a", "b"]
    assert [f["rank"] for f in burst["frames"]] == [3, 2, 1]


def ranks(document: dict[str, Any]) -> dict[str, tuple[int, bool]]:
    (burst,) = document["bursts"]
    return {Path(f["path"]).stem: (f["rank"], f["outlier"]) for f in burst["frames"]}


def test_exposure_outliers_rank_last(run: Run, photos: Path) -> None:
    times = (f"2026-05-01T14:03:0{i}.000" for i in range(9))
    frame(photos / "ok.jpg", next(times), focus=10, clip_high=0.01)
    # 0.019 and 0.021 above the lowest clipping of the burst
    frame(photos / "sharper.jpg", next(times), focus=20, clip_high=0.019, clip_low=0.01)
    frame(photos / "clipped.jpg", next(times), focus=90, clip_high=0.02, clip_low=0.011)
    # 0.16, 0.16 and 0.14 from the median 0.4
    frame(photos / "dark.jpg", next(times), focus=80, clip_high=0.01, median=0.24)
    frame(photos / "bright.jpg", next(times), focus=70, clip_high=0.01, median=0.56)
    frame(photos / "edge.jpg", next(times), focus=5, clip_high=0.01, median=0.54)
    assert ranks(run("bursts", "--max-gap", 10, photos)) == {
        "ok": (2, False),
        "sharper": (1, False),
        "edge": (3, False),
        "clipped": (4, True),
        "dark": (5, True),
        "bright": (6, True),
    }


def test_sharpest_subject_is_used_when_every_frame_has_one(
    run: Run, photos: Path
) -> None:
    boxes = {"small": (0.2, 0.2, 0.3, 0.3), "large": (0.3, 0.3, 0.7, 0.9)}
    aside = LANDMARKS.copy()
    aside[faces.NOSE_TIP] = (1.1, 0.5)  # over the contour of a cheek
    # sharper than any subject: a face turned away, and one at a side of the frame
    others = [
        face([1], focus=900, landmarks=aside),
        face([1], box=(0, 0.4, 0.19, 0.6), focus=800),
    ]

    def shot(name: str, second: int, focus: float, **subjects: float) -> None:
        found = [face([1], boxes[size], sharp) for size, sharp in subjects.items()]
        time = f"2026-05-01T14:03:0{second}.000"
        frame(photos / name, time, focus=focus, faces=np.concatenate(found + others))

    shot("a.jpg", 0, 50, small=10, large=30)
    shot("b.jpg", 1, 20, small=40, large=20)
    (burst,) = run("bursts", photos)["bursts"]
    # the sharpest subject decides: not the largest or the sharpest face, nor the frame
    assert [(f["focus"], f["rank"]) for f in burst["frames"]] == [(30, 2), (40, 1)]

    shot("c.jpg", 2, 40)
    (burst,) = run("bursts", photos)["bursts"]
    assert [(f["focus"], f["rank"]) for f in burst["frames"]] == [
        (50, 1),
        (20, 3),
        (40, 2),
    ]


# acceptance criterion 8
def test_best_shot_of_real_frames(run: Run, photos: Path) -> None:
    sharp = texture()
    soft = sharp.filter(ImageFilter.GaussianBlur(0.6))
    blurred = sharp.filter(ImageFilter.GaussianBlur(3))
    # a tenth of the frame is blown out, the rest has twice the contrast
    overexposed = Image.eval(sharp, lambda value: min(255, 2 * value - 100))
    for name, image, subsecond in (
        ("blurred", blurred, "00"),
        ("over", overexposed, "30"),
        ("sharp", sharp, "60"),
        ("soft", soft, "90"),
    ):
        jpeg(
            photos / f"{name}.jpg",
            image,
            time="2026:05:01 14:03:22",
            subsecond=subsecond,
        )
    run("scan", photos)
    document = run("bursts", photos)
    assert Path(document["bursts"][0]["best"]).stem == "sharp"
    assert ranks(document) == {
        "sharp": (1, False),
        "soft": (2, False),
        "blurred": (3, False),
        "over": (4, True),
    }
    # the overexposed frame would win on focus alone
    focus = {Path(f["path"]).stem: f["focus"] for f in document["bursts"][0]["frames"]}
    assert focus["over"] > focus["sharp"]


# acceptance criterion 8
def test_display_values_and_other_outputs_do_not_change_the_ranking(
    run: Run, photos: Path, home: Path
) -> None:
    def shoot(landmarks: np.ndarray) -> None:
        for i, focus in enumerate((30, 90, 60)):
            frame(photos / f"{i}.jpg", f"2026-05-01T14:03:0{i}.000", focus=focus,
                  faces=face([1], focus=100 - focus, landmarks=landmarks))  # fmt: skip

    shoot(LANDMARKS)
    before = run("bursts", photos)
    assert [f["rank"] for f in before["bursts"][0]["frames"]] == [1, 3, 2]
    displayed = [
        (found["eyes_open"], found["smile"])
        for record in run("info", photos)
        for found in record["faces"]
    ]

    closed = LANDMARKS.copy()
    for part in (*faces.EYES, faces.MOUTH):
        closed[part, 1] *= 0.01  # flat eyes and mouth
    shoot(closed)
    db = sqlite3.connect(home / "cache.db")
    for i, score in enumerate((9.0, 1.0, 5.0)):
        fingerprint = store.fingerprint(str(photos / f"{i}.jpg"))
        db.execute(
            "INSERT INTO output VALUES (?, 'aesthetic', 'aesthetic@1', ?)",
            (fingerprint, json.dumps(score)),
        )
    db.commit()
    assert displayed != [
        (found["eyes_open"], found["smile"])
        for record in run("info", photos)
        for found in record["faces"]
    ]
    assert run("bursts", photos) == before


def test_search(run: Run, photos: Path) -> None:
    for name, colour in (("r", RED), ("g", GREEN), ("rg", (200, 120, 0))):
        jpeg(photos / f"{name}.jpg", Image.new("RGB", (64, 64), colour))
    jpeg(photos / "new.jpg", Image.new("RGB", (64, 64), (9, 9, 9)))
    run("scan", photos / "r.jpg", photos / "g.jpg", photos / "rg.jpg")
    document = run("search", "red", photos)
    assert [Path(r["path"]).stem for r in document["results"]] == ["r", "rg", "g"]
    similarities = [r["similarity"] for r in document["results"]]
    assert similarities == sorted(similarities, reverse=True)
    assert similarities[0] == pytest.approx(1, abs=1e-3)
    assert document["unscanned"] == [str(photos / "new.jpg")]
    assert [
        Path(r["path"]).stem for r in run("search", "green", photos)["results"]
    ] == [
        "g",
        "rg",
        "r",
    ]
    limited = run("search", "--limit", 2, "red", photos)
    assert [Path(r["path"]).stem for r in limited["results"]] == ["r", "rg"]


def test_similar(run: Run, photos: Path, tmp_path: Path, home: Path) -> None:
    for degrees in (0, 10, 20, 90):
        put(photos / f"{degrees}.jpg", embedding=angle(degrees).astype("<f2"))
    new = jpeg(photos / "new.jpg")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    put(elsewhere / "40.jpg", embedding=angle(40).astype("<f2"))
    jpeg(elsewhere / "unscanned.jpg")
    stored = sqlite3.connect(home / "cache.db").execute("SELECT * FROM output")
    before = stored.fetchall()

    def stems(document: dict[str, Any]) -> list[str]:
        return [Path(result["path"]).stem for result in document["results"]]

    # the references are at 0 and 40 degrees, so their mean points at 20: the
    # nearest to the mean is first, not the reference that is in the set
    document = run("similar", "--to", photos / "0.jpg", "--to", elsewhere, photos)
    assert stems(document) == ["20", "10", "0", "90"]
    assert [result["similarity"] for result in document["results"]] == pytest.approx(
        [
            (np.cos(np.radians(degrees)) + np.cos(np.radians(degrees - 40))) / 2
            for degrees in (20, 10, 0, 90)
        ],
        abs=1e-3,
    )
    assert document["unscanned"] == [str(new)]
    # by the nearest reference, the one that is in the set is first
    nearest = run(
        "similar", "--nearest", "--to", photos / "0.jpg", "--to", elsewhere, photos
    )
    assert stems(nearest) == ["0", "10", "20", "90"]
    assert [result["similarity"] for result in nearest["results"]] == pytest.approx(
        np.cos(np.radians([0, 10, 20, 50])), abs=1e-3
    )
    assert nearest["unscanned"] == [str(new)]
    alone = run("similar", "--to", photos / "90.jpg", photos)
    assert stems(alone) == ["90", "20", "10", "0"]
    assert alone["results"][0]["similarity"] == pytest.approx(1, abs=1e-3)
    # the set is only what PATH names, and nothing was scanned
    assert stems(run("similar", "--to", photos, elsewhere)) == ["40"]
    assert stored.connection.execute("SELECT * FROM output").fetchall() == before


def test_similar_unlike(run: Run, photos: Path) -> None:
    for degrees in (0, 30, 90, 330):
        put(photos / f"{degrees}.jpg", embedding=angle(degrees).astype("<f2"))
    new = jpeg(photos / "new.jpg")

    def scores(*argv: Any) -> dict[str, float]:
        results = run("similar", *argv, photos)["results"]
        similarities = [result["similarity"] for result in results]
        assert similarities == sorted(similarities, reverse=True)
        return {Path(result["path"]).stem: result["similarity"] for result in results}

    def cos(degrees: float) -> float:
        return float(np.cos(np.radians(degrees)))

    like = ("--to", photos / "0.jpg")
    # 30 and 330 are as similar to the reference; what is unlike is nearer to 30
    assert scores(*like)["30"] == pytest.approx(scores(*like)["330"], abs=1e-3)
    assert scores(*like, "--unlike", photos / "90.jpg") == pytest.approx(
        {
            "330": cos(30) - cos(120),
            "0": 1,
            "30": cos(30) - cos(60),
            "90": -1,
        },
        abs=2e-3,
    )
    # two that are unlike, at 90 and 330: their mean similarity counts against
    unlike = ("--unlike", photos / "90.jpg", "--unlike", photos / "330.jpg")
    assert scores(*like, *unlike) == pytest.approx(
        {
            "330": cos(30) - (cos(120) + 1) / 2,
            "0": 1 - (0 + cos(30)) / 2,
            "30": cos(30) - (cos(60) + cos(60)) / 2,
            "90": 0 - (1 + cos(120)) / 2,
        },
        abs=2e-3,
    )
    # or the similarity to the nearest of them
    assert scores("--nearest", *like, *unlike) == pytest.approx(
        {"30": cos(30) - cos(60), "0": 1 - cos(30), "330": cos(30) - 1, "90": -1},
        abs=2e-3,
    )
    # an unscanned one counts for nothing
    assert scores(*like, "--unlike", new) == scores(*like)


def test_queries_never_scan(run: Run, photos: Path, home: Path) -> None:
    path = jpeg(photos / "a.jpg")
    assert run("clusters", path) == {
        "leaves": [],
        "merges": [],
        "unscanned": [str(path)],
    }
    assert run("clusters", "--cut", 0.5, path) == {
        "clusters": [],
        "unscanned": [str(path)],
    }
    assert run("bursts", path) == {"bursts": [], "unscanned": [str(path)]}
    assert run("search", "red", path) == {"results": [], "unscanned": [str(path)]}
    assert run("people", path) == {"named": [], "unnamed": [], "unscanned": [str(path)]}
    assert (
        sqlite3.connect(home / "cache.db").execute("SELECT * FROM output").fetchall()
        == []
    )


# acceptance criterion 6
def test_queries_run_without_model_libraries(
    run: Run, on: Hosts, photos: Path, home: Path, config: Path
) -> None:
    paths = [
        jpeg(photos / f"{i}.jpg", halves(RED, GREEN), time=f"2026:05:01 14:03:0{i}")
        for i in range(3)
    ]
    run("scan", photos)
    imported(config, *paths)
    # exiftool too: only `label` may decode a photo, to take a picture of the face
    program = (
        "import sys\n"
        "blocked = ['torch', 'transformers', 'insightface', 'onnxruntime']\n"
        "for name in blocked + ['exiftool'] * (sys.argv[1] != 'label'):\n"
        "    sys.modules[name] = None\n"
        "from flashback.cli import main\n"
        "main()\n"
    )
    documents = {}
    for argv in (
        ["info", photos],
        ["clusters", photos],
        ["clusters", "--cut", 0.5, photos],
        ["bursts", photos],
        ["similar", "--to", paths[0], photos],
        ["label", "Alice", f"{paths[0]}#0"],
        ["label", "--not", "Alice", f"{paths[1]}#0"],
        ["people", photos],
        ["darktable"],
        ["rename", "Alice", "Bob"],
        ["unlabel", "--name", "Bob", f"{paths[1]}#0"],
        ["sync", "other"],
        ["delete", "Bob"],
        ["unlabel", f"{paths[0]}#0"],
    ):
        result = subprocess.run(
            [sys.executable, "-c", program, *map(str, argv)],
            capture_output=True,
            text=True,
            env=os.environ | {"FLASHBACK_HOME": str(home)},
        )
        assert result.returncode == 0, result.stderr
        documents[" ".join(map(str, argv[:2]))] = json.loads(result.stdout)
    assert len(documents["info " + str(photos)]) == 3
    assert len(documents["bursts " + str(photos)]["bursts"]) == 1
    assert len(documents["similar --to"]["results"]) == 3
    assert documents["people " + str(photos)]["named"][0]["name"] == "Alice"
    assert documents["darktable"] == {"tagged": {"Alice": 2}, "unscanned": []}
    assert documents["rename Alice"] == {"renamed": 2}
    assert documents["unlabel --name"] == {"removed": 1}
    assert documents["sync other"] == {"received": 0, "sent": 2}
    assert documents["delete Bob"] == {"deleted": 1}
    # the check has teeth: the commands that need a model do fail
    for argv in (["search", "red", photos], ["scan", photos]):
        result = subprocess.run(
            [sys.executable, "-c", program, *map(str, argv)],
            capture_output=True,
            text=True,
            env=os.environ | {"FLASHBACK_HOME": str(home)},
        )
        assert result.returncode != 0 and "ModuleNotFoundError" in result.stderr
