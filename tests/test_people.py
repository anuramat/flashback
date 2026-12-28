import io
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    Run,
    angle,
    face,
    halves,
    jpeg,
    label_pictures,
    put,
)
from PIL import Image

from flashback import faces, pictures, query, store

LEFT, RIGHT = (0.1, 0.2, 0.3, 0.6), (0.6, 0.2, 0.8, 0.6)
NOT_ANYONE = {"rejected": ["Alice", "Bob", "Zoe"]}


def labels(home: Path) -> list[tuple[str, int]]:
    """Name and whether it is negative, of every stored label."""
    rows = sqlite3.connect(home / "state.db").execute(
        "SELECT name, negative FROM label"
    )
    return sorted(rows)


def names(document: dict[str, Any]) -> dict[str, list[tuple[str, int, bool]]]:
    """Name -> (file, face, labelled) of the faces `people` gave it."""
    return {
        person["name"]: [
            (Path(found["path"]).name, found["face"], found["labelled"])
            for found in person["faces"]
        ]
        for person in document["named"]
    }


def unnamed(document: dict[str, Any]) -> list[list[tuple[str, int]]]:
    return [
        [(Path(found["path"]).name, found["face"]) for found in group]
        for group in document["unnamed"]
    ]


@pytest.fixture
def shoot(run: Run, photos: Path) -> Path:
    """Red is on three photos, green on two, blue on one."""
    jpeg(photos / "a.jpg", halves(RED, GREEN))
    jpeg(photos / "b.jpg", halves(GREEN, RED))
    jpeg(photos / "c.jpg", halves(RED, BLUE))
    jpeg(photos / "d.jpg", halves(BLACK, BLACK))
    run("scan", photos)
    return photos


def test_people_format(run: Run, shoot: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    put(shoot / "e.jpg")
    document = run("people", shoot)
    assert document["named"][0] == {
        "name": "Alice",
        "faces": [
            {
                "path": str(shoot / "a.jpg"),
                "face": 0,
                "box": [0, 0, 0.5, 1],
                "rejected": [],
                "labelled": True,
                "similarity": None,
            },
            {
                "path": str(shoot / "b.jpg"),
                "face": 1,
                "box": [0.5, 0, 1, 1],
                "rejected": [],
                "labelled": False,
                "similarity": pytest.approx(1, abs=0.01),
            },
            {
                "path": str(shoot / "c.jpg"),
                "face": 0,
                "box": [0, 0, 0.5, 1],
                "rejected": [],
                "labelled": False,
                "similarity": pytest.approx(1, abs=0.01),
            },
        ],
        "rejected": [],
    }
    assert document["unnamed"][0][0] == {
        "path": str(shoot / "a.jpg"),
        "face": 1,
        "box": [0.5, 0, 1, 1],
        "rejected": [],
    }
    assert document["unscanned"] == [str(shoot / "e.jpg")]


def test_people_lists_the_rejected_faces(run: Run, shoot: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "Bob", f"{shoot / 'a.jpg'}#1")
    # red, which Alice would be suggested for, and blue, which nobody is
    for name in ("Alice", "Zoe"):
        run("label", "--not", name, f"{shoot / 'b.jpg'}#1", f"{shoot / 'c.jpg'}#1")
    run("label", "--not", "Bob", f"{shoot / 'c.jpg'}#1")
    document = run("people", shoot)
    rejected = {"path": str(shoot / "b.jpg"), "face": 1, "box": [0.5, 0, 1, 1]}
    blue = {"path": str(shoot / "c.jpg"), "face": 1, "box": [0.5, 0, 1, 1]}
    assert [(person["name"], person["rejected"]) for person in document["named"]] == [
        ("Alice", [rejected | {"rejected": ["Alice", "Zoe"]}, blue | NOT_ANYONE]),
        ("Bob", [blue | NOT_ANYONE]),
        # all that the set has of Zoe is who she is not
        ("Zoe", [rejected | {"rejected": ["Alice", "Zoe"]}, blue | NOT_ANYONE]),
    ]
    assert document["named"][2]["faces"] == []
    # each is listed where it resolves as well, with the names it is not
    assert document["unnamed"] == [
        [rejected | {"rejected": ["Alice", "Zoe"]}],
        [blue | NOT_ANYONE],
    ]
    assert names(document) == {
        "Alice": [("a.jpg", 0, True), ("c.jpg", 0, False)],
        "Bob": [("a.jpg", 1, True), ("b.jpg", 0, False)],
        "Zoe": [],
    }


def test_unnamed_faces_are_grouped_largest_first(run: Run, shoot: Path) -> None:
    document = run("people", shoot)
    assert document["named"] == []
    assert unnamed(document) == [
        [("a.jpg", 0), ("b.jpg", 1), ("c.jpg", 0)],
        [("a.jpg", 1), ("b.jpg", 0)],
        [("c.jpg", 1)],
    ]


def test_unnamed_faces_are_grouped_at_the_cut(run: Run, photos: Path) -> None:
    # cosine distances: a-b 0.5, b-c 0.5, a-c 1.5; a-d and the rest above 0.55
    for name, degrees in (("a", 0), ("b", 60), ("c", 120), ("d", 250)):
        put(photos / f"{name}.jpg", faces=face(angle(degrees)))
    groups = unnamed(run("people", photos))
    # average linkage: c is 1.0 from the cluster of a and b
    assert sorted(map(len, groups), reverse=True) == [2, 1, 1]
    assert groups[0] in ([("a.jpg", 0), ("b.jpg", 0)], [("b.jpg", 0), ("c.jpg", 0)])


# acceptance criterion 9
def test_label_names_the_other_faces(run: Run, shoot: Path) -> None:
    assert run("label", "Alice", f"{shoot / 'a.jpg'}#0") == {"labelled": 1}
    document = run("people", shoot)
    assert names(document) == {
        "Alice": [("a.jpg", 0, True), ("b.jpg", 1, False), ("c.jpg", 0, False)]
    }
    assert unnamed(document) == [[("a.jpg", 1), ("b.jpg", 0)], [("c.jpg", 1)]]

    run("label", "--not", "Alice", f"{shoot / 'b.jpg'}#1")
    document = run("people", shoot)
    assert names(document) == {"Alice": [("a.jpg", 0, True), ("c.jpg", 0, False)]}
    assert [("b.jpg", 1)] in unnamed(document)


def test_info_resolves_names(run: Run, shoot: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "--not", "Alice", f"{shoot / 'c.jpg'}#0")
    resolved = {
        Path(record["path"]).name: [(f["name"], f["labelled"]) for f in record["faces"]]
        for record in run("info", shoot)
    }
    assert resolved == {
        "a.jpg": [("Alice", True), (None, False)],
        "b.jpg": [(None, False), ("Alice", False)],
        "c.jpg": [(None, False), (None, False)],
        "d.jpg": [],
    }


def test_references_come_from_outside_the_set(run: Run, shoot: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    assert names(run("people", shoot / "c.jpg")) == {"Alice": [("c.jpg", 0, False)]}


def test_several_people(run: Run, shoot: Path) -> None:
    assert run("label", "Bob", f"{shoot / 'a.jpg'}#1", f"{shoot / 'c.jpg'}#1") == {
        "labelled": 2
    }
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    document = run("people", shoot)
    # people are listed by name
    assert [person["name"] for person in document["named"]] == ["Alice", "Bob"]
    assert names(document) == {
        "Alice": [("a.jpg", 0, True), ("b.jpg", 1, False), ("c.jpg", 0, False)],
        # the two references of Bob are different people: either one names a face
        "Bob": [("a.jpg", 1, True), ("b.jpg", 0, False), ("c.jpg", 1, True)],
    }
    assert document["unnamed"] == []


def test_a_name_replaces_every_label(run: Run, shoot: Path, home: Path) -> None:
    target = f"{shoot / 'a.jpg'}#0"
    run("label", "--not", "Carol", target)
    run("label", "--not", "Alice", target)
    assert labels(home) == [("Alice", 1), ("Carol", 1)]
    run("label", "Alice", target)
    assert labels(home) == [("Alice", 0)]
    run("label", "Bob", target)
    assert names(run("people", shoot)).keys() == {"Bob"}
    assert labels(home) == [("Bob", 0)]
    # it is Bob, which says that it is not Carol
    assert run("label", "--not", "Carol", target, f"{shoot / 'a.jpg'}#1") == {
        "labelled": 1
    }
    assert labels(home) == [("Bob", 0), ("Carol", 1)]


# window criterion 6
def test_negative_label_removes_the_positive_one(
    run: Run, shoot: Path, home: Path
) -> None:
    target, other = f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1"
    run("label", "Alice", target, other)
    run("label", "--not", "Alice", target)
    assert names(run("people", shoot)) == {
        "Alice": [("b.jpg", 1, True), ("c.jpg", 0, False)]
    }
    assert [("a.jpg", 0)] in unnamed(run("people", shoot))
    # said twice, it is stored once
    run("label", "--not", "Alice", target)
    run("label", "--not", "Carol", target)
    assert labels(home) == [("Alice", 0), ("Alice", 1), ("Carol", 1)]


# window criterion 1
def test_label_counts(run: Run, shoot: Path) -> None:
    assert query.label_counts() == {}
    run("label", "Bob", f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1")
    run("label", "alice", f"{shoot / 'a.jpg'}#1")
    run("label", "Zoe", f"{shoot / 'c.jpg'}#1")
    run("label", "--not", "Carol", f"{shoot / 'c.jpg'}#0")
    counts = {"Bob": 2, "Carol": 1, "Zoe": 1, "alice": 1}
    assert query.label_counts() == counts
    # in the order of people, whether or not the set has their faces
    assert [person["name"] for person in run("people", shoot)["named"]] == [
        *query.label_counts()
    ]
    assert [*query.label_counts()] == ["Bob", "Carol", "Zoe", "alice"]
    assert [person["name"] for person in run("people", shoot / "a.jpg")["named"]] == [
        "Bob",
        "alice",
    ]


def test_unlabel(run: Run, shoot: Path, home: Path) -> None:
    target, other = f"{shoot / 'a.jpg'}#0", f"{shoot / 'a.jpg'}#1"
    run("label", "--not", "Alice", target)
    run("label", "--not", "Bob", target)
    run("label", "Carol", other)
    # those about one name
    assert run("unlabel", "--name", "Alice", target, other) == {"removed": 1}
    assert labels(home) == [("Bob", 1), ("Carol", 0)]
    assert run("unlabel", "--name", "Carol", other) == {"removed": 1}
    assert names(run("people", shoot)) == {"Bob": []}
    # or every one
    run("label", "--not", "Alice", target)
    assert run("unlabel", target, other) == {"removed": 2}
    assert labels(home) == []


def test_delete(run: Run, shoot: Path, home: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "--not", "Alice", f"{shoot / 'b.jpg'}#1")
    run("label", "Bob", f"{shoot / 'a.jpg'}#1")
    assert run("delete", "Alice") == {"deleted": 2}
    assert labels(home) == [("Bob", 0)]
    assert names(run("people", shoot)).keys() == {"Bob"}
    assert run("delete", "Nobody") == {"deleted": 0}


def test_rename(run: Run, shoot: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "--not", "Alice", f"{shoot / 'b.jpg'}#1")
    run("label", "Bob", f"{shoot / 'a.jpg'}#1")
    assert run("rename", "Alice", "Alicia") == {"renamed": 2}
    assert names(run("people", shoot)) == {
        "Alicia": [("a.jpg", 0, True), ("c.jpg", 0, False)],
        "Bob": [("a.jpg", 1, True), ("b.jpg", 0, False)],
    }
    assert run("rename", "Nobody", "Somebody") == {"renamed": 0}


@pytest.mark.parametrize(
    "name",
    ["", " Alice", "Alice ", "Al|ice", "|", "Alice,Bob", "Alice;Bob", "Al\nice", "\t"],
)
def test_a_name_must_be_a_tag_in_darktable(
    run: Run, shoot: Path, home: Path, name: str
) -> None:
    target = f"{shoot / 'a.jpg'}#0"
    run("label", "Alice", target)
    for argv in (
        ("label", name, f"{shoot / 'b.jpg'}#0"),
        ("label", "--not", name, target),
        ("rename", "Alice", name),
    ):
        with pytest.raises(ValueError, match="not a name"):
            run(*argv)
    assert labels(home) == [("Alice", 0)]
    # an old name need not be one: it can be renamed away, removed and deleted
    assert run("rename", name, "Bob") == {"renamed": 0}
    assert run("unlabel", "--name", name, target) == {"removed": 0}
    assert run("delete", name) == {"deleted": 0}


def test_label_needs_a_scanned_face(run: Run, shoot: Path) -> None:
    for target in (
        f"{shoot / 'a.jpg'}#2",
        f"{put(shoot / 'e.jpg')}#0",
        "missing.jpg#0",
    ):
        with pytest.raises((IndexError, KeyError, FileNotFoundError)):
            run("label", "Alice", target)
    assert run("people", shoot)["named"] == []


def test_similarity_threshold(run: Run, photos: Path) -> None:
    # cos(63 degrees) = 0.454, cos(64 degrees) = 0.438
    put(photos / "ref.jpg", faces=face(angle(0)))
    put(photos / "near.jpg", faces=face(angle(63)))
    put(photos / "far.jpg", faces=face(angle(64)))
    run("label", "Alice", f"{photos / 'ref.jpg'}#0")
    document = run("people", photos)
    assert names(document) == {"Alice": [("near.jpg", 0, False), ("ref.jpg", 0, True)]}
    # a suggested face comes with its similarity to the nearest reference
    assert [face["similarity"] for face in document["named"][0]["faces"]] == [
        pytest.approx(0.454, abs=0.001),
        None,
    ]


def test_nearest_reference_decides(run: Run, photos: Path) -> None:
    put(photos / "alice.jpg", faces=face(angle(0)))
    put(photos / "bob1.jpg", faces=face(angle(50)))
    put(photos / "bob2.jpg", faces=face(angle(-50)))
    put(photos / "x.jpg", faces=face(angle(20)))
    put(photos / "y.jpg", faces=face(angle(30)))
    run("label", "Alice", f"{photos / 'alice.jpg'}#0")
    run("label", "Bob", f"{photos / 'bob1.jpg'}#0", f"{photos / 'bob2.jpg'}#0")
    # y is nearer to a reference of Bob, although Bob's references average to Alice
    resolved = {
        Path(r["path"]).stem: r["faces"][0]["name"] for r in run("info", photos)
    }
    assert (resolved["x"], resolved["y"]) == ("Alice", "Bob")

    # with a negative label the next best name is tried, if it is similar enough
    run("label", "--not", "Alice", f"{photos / 'x.jpg'}#0")
    run("label", "--not", "Bob", f"{photos / 'y.jpg'}#0")
    resolved = {
        Path(r["path"]).stem: r["faces"][0]["name"] for r in run("info", photos)
    }
    assert (resolved["x"], resolved["y"]) == ("Bob", "Alice")
    put(photos / "z.jpg", faces=face(angle(-10)))
    run("label", "--not", "Alice", f"{photos / 'z.jpg'}#0")
    assert run("info", photos / "z.jpg")[0]["faces"][0]["name"] == "Bob"
    put(photos / "w.jpg", faces=face(angle(-70)))
    run("label", "--not", "Bob", f"{photos / 'w.jpg'}#0")
    assert run("info", photos / "w.jpg")[0]["faces"][0]["name"] is None


def test_labels_match_faces_by_overlap(run: Run, photos: Path) -> None:
    """Labels survive a change of face model that moves the boxes."""
    path = put(
        photos / "a.jpg",
        faces=np.concatenate([face(angle(0), LEFT), face(angle(90), RIGHT)]),
    )
    put(photos / "b.jpg", faces=face(angle(95)))
    run("label", "Alice", f"{path}#0")
    run("label", "--not", "Alice", f"{path}#1")
    run("label", "Bob", f"{path}#1")
    # the new model orders the faces differently, shifts the boxes and finds a third
    shifted = (0.11, 0.22, 0.31, 0.62)  # overlaps LEFT by more than half
    barely = (0.2, 0.2, 0.4, 0.6)  # overlaps LEFT by a third
    put(path, faces=np.concatenate([
        face(angle(88), RIGHT), face(angle(3), shifted), face(angle(3), barely),
    ]))  # fmt: skip
    assert faces.iou(LEFT, shifted) > 0.5 > faces.iou(LEFT, barely) > 0.3
    found = run("info", path)[0]["faces"]
    assert [(f["name"], f["labelled"]) for f in found] == [
        ("Bob", True),
        ("Alice", True),
        ("Alice", False),
    ]
    # references use the embeddings of the new model
    assert run("info", photos / "b.jpg")[0]["faces"][0]["name"] == "Bob"
    assert run("unlabel", f"{path}#1") == {"removed": 1}
    assert [f["name"] for f in run("info", path)[0]["faces"]] == ["Bob", None, None]


# acceptance criterion 10
def test_names_survive_losing_the_cache(run: Run, shoot: Path, home: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "Bob", f"{shoot / 'a.jpg'}#1")
    run("label", "--not", "Alice", f"{shoot / 'b.jpg'}#1")
    before = run("people", shoot)
    assert names(before).keys() == {"Alice", "Bob"}

    for path in home.glob("cache.db*"):
        path.unlink()
    lost = run("people", shoot)
    assert lost["named"] == [] and len(lost["unscanned"]) == 4
    # any scan brings the names back, from the pictures of the labels
    run("scan", shoot / "b.jpg", shoot / "c.jpg", shoot / "d.jpg")
    assert names(run("people", shoot)) == {
        "Alice": [("c.jpg", 0, False)],
        "Bob": [("b.jpg", 0, False)],
    }
    run("scan", shoot)
    assert run("people", shoot) == before


# acceptance criterion 12
@pytest.mark.parametrize("prune", [["--prune"], []])
def test_names_outlive_the_labelled_photo(
    run: Run, shoot: Path, monkeypatch: pytest.MonkeyPatch, prune: list[str]
) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "Bob", f"{shoot / 'a.jpg'}#1")
    (shoot / "a.jpg").unlink()
    expected = {"Alice": [("b.jpg", 1, False), ("c.jpg", 0, False)]}
    expected["Bob"] = [("b.jpg", 0, False)]
    assert names(run("people", shoot)) == expected
    # the record of the photo is forgotten, and the face model replaced
    run("scan", *prune, shoot)
    assert names(run("people", shoot)) == expected
    monkeypatch.setitem(store.PRODUCERS, "faces", "faces-other@1")
    assert run("people", shoot)["named"] == []
    run("scan", *prune, shoot)
    assert names(run("people", shoot)) == expected


def test_label_keeps_a_picture_of_the_face(
    run: Run, shoot: Path, home: Path, cache_home: Path
) -> None:
    target = f"{shoot / 'a.jpg'}#0"
    run("label", "Alice", target)
    (crop,) = pictures.crops([target])
    assert crop and label_pictures(home) == [Path(crop).read_bytes()]
    with Image.open(crop) as image:
        assert image.size == (512, 512)
    # who a face is not matters only while its photo is there
    run("label", "--not", "Alice", target)
    assert label_pictures(home) == [None]
    # the crop is made if there is none
    shutil.rmtree(cache_home / "crops-512")
    run("label", "Alice", target)
    assert label_pictures(home) == [Path(crop).read_bytes()]
    run("rename", "Alice", "Bob")
    assert label_pictures(home) == [Path(crop).read_bytes()]


def test_scan_gives_labels_the_pictures_they_lack(
    run: Run, shoot: Path, home: Path, cache_home: Path
) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1")
    run("label", "Bob", f"{shoot / 'a.jpg'}#1")
    run("label", "--not", "Bob", f"{shoot / 'c.jpg'}#0")
    before = label_pictures(home)
    assert [picture is None for picture in before] == [False, False, False, True]
    with sqlite3.connect(home / "state.db") as state:
        state.execute("UPDATE label SET picture = NULL")
    shutil.rmtree(cache_home / "crops-512")
    run("scan", shoot / "a.jpg")  # b is not in the set
    assert label_pictures(home) == [before[0], None, before[2], None]
    # without a picture, a photo that is gone keeps its record, which has the face
    pictured, bare = (store.fingerprint(str(shoot / f"{name}.jpg")) for name in "ab")
    (shoot / "a.jpg").unlink()
    (shoot / "b.jpg").unlink()
    assert run("scan", "--prune", shoot)["pruned"] == 1
    assert store.load(store.cache(), bare) and not store.load(store.cache(), pictured)


def test_a_photo_without_a_picture_can_be_labelled(
    run: Run, photos: Path, home: Path
) -> None:
    path = put(photos / "a.jpg", faces=face(angle(0)))  # which cannot be decoded
    run("label", "Alice", f"{path}#0")
    assert label_pictures(home) == [None]
    assert run("info", path)[0]["faces"][0]["labelled"]


def test_the_face_in_the_middle_of_a_picture_counts() -> None:
    cache, picture = store.cache(), b"picture"
    assert faces.portrayed(cache, None) == faces.portrayed(cache, picture) == []

    def show(*found: np.ndarray) -> list[float]:
        rows = np.concatenate(found) if found else np.zeros(0, store.FACE)
        store.save(cache, store.digest(io.BytesIO(picture)), "faces", rows)
        return [float(found[0]) for found in faces.portrayed(cache, picture)]

    beside, near = (0.5, 0.4, 0.7, 0.6), (0.43, 0.4, 0.63, 0.6)
    middle = (0.41, 0.4, 0.61, 0.6)
    assert show() == show(face([0.5], beside)) == []
    assert show(face([0.5], beside), face([1], middle), face([0.25], near)) == [1]


def test_state_does_not_depend_on_models(run: Run, shoot: Path, home: Path) -> None:
    run("label", "Alice", f"{shoot / 'a.jpg'}#0")
    run("label", "--not", "Bob", f"{shoot / 'a.jpg'}#1")
    rows = sqlite3.connect(home / "state.db").execute("SELECT * FROM label").fetchall()
    fingerprint = store.fingerprint(str(shoot / "a.jpg"))
    assert rows == [
        (fingerprint, 0, 0, 0.5, 1, "Alice", 0, label_pictures(home)[0]),
        (fingerprint, 0.5, 0, 1, 1, "Bob", 1, None),
    ]


def test_iou() -> None:
    assert faces.iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1
    assert faces.iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
    assert faces.iou((0, 0, 1, 1), (1, 0, 2, 1)) == 0
    assert faces.iou((0, 0, 2, 2), (1, 1, 3, 3)) == pytest.approx(1 / 7)
    assert faces.iou((0, 0, 2, 2), (0, 0, 2, 1)) == pytest.approx(0.5)


def landmarks(
    eye_height: float = 0.3, lift: float = 0.02, roll: float = 0, nose: float = 0
) -> np.ndarray:
    """A schematic face, rolled: eyes of width 1 above a mouth of width 2.

    The nose tip is midway between the cheeks at 0, over a cheek at -1 and 1.
    """
    # eight points on the lids and, as in the real layout, two on the pupil
    around = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    lids = np.stack([np.cos(around) / 2, np.sin(around) * eye_height / 2], axis=1)
    eye = np.concatenate([lids, np.zeros((2, 2))])
    points = np.zeros((106, 2))
    points[faces.EYES[0]] = eye - np.array([1, 0])
    points[faces.EYES[1]] = eye + np.array([1, 0])
    # image coordinates: the mouth is below the eyes, a lifted corner has a smaller y
    lips = np.stack([np.linspace(-0.8, 0.8, 18), np.tile([2.9, 3.1], 9)], axis=1)
    corner_y = 3 - 2 * lift / 0.9  # the centre of the mouth moves by a tenth of it
    points[faces.MOUTH] = [(-1, corner_y), *lips[:8], (1, corner_y), *lips[8:]]
    for cheek, x in zip(faces.CHEEKS, (-1.6, 1.6), strict=True):
        points[cheek] = np.stack([np.full(7, x), np.linspace(0.5, 2.5, 7)], axis=1)
    points[faces.NOSE_TIP] = 1.6 * nose, 1.5
    rotation = np.array([[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]])
    return (points @ rotation.T * 80 + 500).astype(np.float32)


def test_eyes_open() -> None:
    assert faces.eyes_open(landmarks(eye_height=0.02)) == 0
    assert faces.eyes_open(landmarks(eye_height=0.1)) == pytest.approx(0, abs=0.01)
    assert faces.eyes_open(landmarks(eye_height=0.25)) == pytest.approx(5, abs=0.01)
    assert faces.eyes_open(landmarks(eye_height=0.4)) == pytest.approx(10, abs=0.01)
    assert faces.eyes_open(landmarks(eye_height=0.6)) == 10


def test_smile() -> None:
    assert faces.smile(landmarks(lift=0.02)) == pytest.approx(5, abs=0.01)
    assert faces.smile(landmarks(lift=0.085)) == pytest.approx(7.5, abs=0.01)
    assert faces.smile(landmarks(lift=0.15)) == pytest.approx(10, abs=0.01)
    assert faces.smile(landmarks(lift=0.3)) == 10
    assert faces.smile(landmarks(lift=-0.11)) == pytest.approx(0, abs=0.01)
    assert faces.smile(landmarks(lift=-0.3)) == 0


def test_turn() -> None:
    assert faces.turn(landmarks()) == pytest.approx(0, abs=1e-6)
    assert faces.turn(landmarks(nose=0.5)) == pytest.approx(0.5)
    assert faces.turn(landmarks(nose=-0.5)) == pytest.approx(0.5)
    assert faces.turn(landmarks(nose=1)) == pytest.approx(1)
    assert faces.turn(landmarks(nose=-1.3)) == pytest.approx(1.3)


@pytest.mark.parametrize(
    ("box", "nose", "subject"),
    [
        ((0.4, 0.2, 0.6, 0.5), 0, True),
        ((0.4, 0.2, 0.6, 0.5), 0.95, True),
        ((0.4, 0.2, 0.6, 0.5), -0.95, True),
        ((0.4, 0.2, 0.6, 0.5), 1.05, False),
        ((0.4, 0.2, 0.6, 0.5), -1.05, False),
        # the centre is 0.11 and 0.09 from each side of the frame
        ((0.01, 0.4, 0.21, 0.6), 0, True),
        ((0, 0.4, 0.18, 0.6), 0, False),
        ((0.79, 0.4, 0.99, 0.6), 0, True),
        ((0.82, 0.4, 1, 0.6), 0, False),
        ((0.4, 0.01, 0.6, 0.21), 0, True),
        ((0.4, 0, 0.6, 0.18), 0, False),
        ((0.4, 0.79, 0.6, 0.99), 0, True),
        ((0.4, 0.82, 0.6, 1), 0, False),
    ],
)
def test_subjects(
    box: tuple[float, float, float, float], nose: float, subject: bool
) -> None:
    found = np.concatenate(
        [face([1], focus=1), face([1], box, focus=2, landmarks=landmarks(nose=nose))]
    )
    assert faces.subjects(found)["focus"].tolist() == [1, 2][: 1 + subject]
    assert len(faces.subjects(found[:0])) == 0


def test_landmark_values_of_many_faces_at_once() -> None:
    each = [landmarks(0.02), landmarks(0.25, 0.085), landmarks(0.2, -0.11, 0.5, 0.4)]
    for value in faces.eyes_open, faces.smile, faces.turn:
        assert value(np.stack(each)).tolist() == pytest.approx(
            [float(value(one)) for one in each], abs=1e-6
        )
        assert value(np.zeros((0, 106, 2), np.float32)).shape == (0,)


@pytest.mark.parametrize("roll", [0.5, -1.2, 3.0])
def test_landmark_values_do_not_depend_on_roll(roll: float) -> None:
    upright, rolled = landmarks(0.2, 0.08, nose=0.4), landmarks(0.2, 0.08, roll, 0.4)
    assert faces.eyes_open(rolled) == pytest.approx(faces.eyes_open(upright), abs=0.01)
    assert faces.smile(rolled) == pytest.approx(faces.smile(upright), abs=0.01)
    assert faces.turn(rolled) == pytest.approx(faces.turn(upright), abs=0.01)
    assert 0 < faces.eyes_open(upright) < 10 and 5 < faces.smile(upright) < 10
    assert 0 < faces.turn(upright) < 1
