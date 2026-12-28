import sqlite3
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    BLUE,
    GREEN,
    RED,
    Hosts,
    angle,
    face,
    halves,
    jpeg,
    put,
)

from flashback import faces, pictures, query, store
from flashback.sync import merge

NOTHING = {"received": 0, "sent": 0}


def rows(table: str) -> list[Any]:
    """The rows of a table of the current host's labels."""
    return sorted(store.state().execute(f"SELECT * FROM {table}"), key=repr)


def labels() -> list[tuple[str, int]]:
    return sorted((name, negative) for *_, name, negative, _ in rows("label"))


def named(document: dict[str, Any]) -> dict[str, list[str]]:
    """Name -> the faces that `people` gave it."""
    return {
        person["name"]: [
            f"{Path(found['path']).name}#{found['face']}" for found in person["faces"]
        ]
        for person in document["named"]
    }


@pytest.fixture
def split(on: Hosts, tmp_path: Path) -> Callable[[str], Path]:
    """Photos split between two hosts, scanned; the directory of each host's.

    Red is on both, green on the laptop only and blue on the desktop only.
    """
    for host, name, colour in (("laptop", "a", GREEN), ("desktop", "b", BLUE)):
        (tmp_path / host / "photos").mkdir(parents=True)
        jpeg(tmp_path / host / "photos" / f"{name}.jpg", halves(RED, colour))
        on(host, "scan", tmp_path / host / "photos")
    return lambda host: tmp_path / host / "photos"


def same(on: Hosts) -> bool:
    """Whether both hosts have the same labels, and a sync finds nothing to do."""
    tables = []
    for host, other in (("laptop", "desktop"), ("desktop", "laptop")):
        assert on(host, "sync", other) == NOTHING
        tables.append((rows("label"), rows("edit")))
    return tables[0] == tables[1]


# acceptance criterion 14
@pytest.mark.parametrize("scanned", [False, True])
def test_labels_name_the_faces_of_both_hosts(
    on: Hosts, split: Callable[[str], Path], scanned: bool
) -> None:
    laptop, desktop = split("laptop"), split("desktop")
    on("laptop", "label", "Alice", f"{laptop / 'a.jpg'}#0")
    if scanned:  # the embedding is then that of the label's picture
        on("laptop", "scan", laptop)
    on("desktop", "label", "Bob", f"{desktop / 'b.jpg'}#1")
    # one sync, from either host, updates both, and needs no scan
    assert on("desktop", "sync", "laptop") == {"received": 1, "sent": 1}
    assert named(on("desktop", "people", desktop)) == {
        "Alice": ["b.jpg#0"],
        "Bob": ["b.jpg#1"],
    }
    # the window shows the face, though its photo is on the other host
    ((elsewhere,),) = query.listing([str(desktop)])[2].values()
    (crop,) = pictures.crops([elsewhere])
    assert crop and Path(crop).read_bytes() in [row[-1] for row in rows("label")]
    assert named(on("laptop", "people", laptop)) == {"Alice": ["a.jpg#0"]}
    assert labels() == [("Alice", 0), ("Bob", 0)]
    assert same(on)
    # what was copied outlasts a pruning of the host's own photos
    on("desktop", "scan", "--prune", desktop)
    assert named(on("desktop", "people", desktop)) == {
        "Alice": ["b.jpg#0"],
        "Bob": ["b.jpg#1"],
    }


def test_a_name_travels_if_its_picture_shows_no_face(
    on: Hosts, split: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    laptop, desktop = split("laptop"), split("desktop")
    on("laptop", "label", "Alice", f"{laptop / 'a.jpg'}#0")
    monkeypatch.setattr("flashback.models.detect_faces", lambda pixels: [])
    on("laptop", "scan", laptop)
    on("laptop", "sync", "desktop")
    for argv in (["people", desktop], ["scan", "--prune", desktop]):
        on("desktop", *argv)
        assert named(on("desktop", "people", desktop)) == {"Alice": ["b.jpg#0"]}


def test_every_edit_travels(on: Hosts, split: Callable[[str], Path]) -> None:
    photo = split("laptop") / "a.jpg"
    on("laptop", "label", "Alice", f"{photo}#0")
    on("laptop", "label", "Bob", f"{photo}#1")
    assert on("laptop", "sync", "desktop") == {"received": 0, "sent": 2}
    # each is made on the host without the photo, or on the one with it
    on("desktop", "rename", "Alice", "Zoe")
    assert on("desktop", "sync", "laptop") == {"received": 0, "sent": 1}
    assert same(on) and labels() == [("Bob", 0), ("Zoe", 0)]
    on("laptop", "label", "--not", "Zoe", f"{photo}#0")
    on("laptop", "label", "--not", "Bob", f"{photo}#0")
    on("laptop", "sync", "desktop")
    assert same(on) and labels() == [("Bob", 0), ("Bob", 1), ("Zoe", 1)]
    on("desktop", "delete", "Bob")
    assert on("desktop", "sync", "laptop") == {"received": 0, "sent": 2}
    assert same(on) and labels() == [("Zoe", 1)]
    on("laptop", "unlabel", f"{photo}#0")
    on("laptop", "sync", "desktop")
    assert same(on) and labels() == []
    # a face without labels can be labelled again
    on("laptop", "label", "Alice", f"{photo}#0")
    on("desktop", "sync", "laptop")
    assert same(on) and labels() == [("Alice", 0)]


@pytest.mark.parametrize("last", ["laptop", "desktop"])
@pytest.mark.parametrize(
    "edit, expected",
    [
        (["label", "Bob"], [("Bob", 0)]),
        (["label", "--not", "Zoe"], [("Zoe", 1)]),
        (["unlabel"], []),
    ],
)
def test_the_later_edit_of_a_face_wins(
    on: Hosts, tmp_path: Path, last: str, edit: list[str], expected: list[Any]
) -> None:
    # the hosts found the face of the same photo at boxes that differ a little
    boxes = {"laptop": (0.4, 0.2, 0.6, 0.5), "desktop": (0.41, 0.2, 0.61, 0.5)}
    first = "desktop" if last == "laptop" else "laptop"
    photo = tmp_path / "a.jpg"
    for host in boxes:
        on(host)
        put(photo, faces=face(angle(0), boxes[host]))
        on(host, "label", "Zoe", f"{photo}#0")
    on(first, "label", "Alice", f"{photo}#0")
    on(last, "label", "Zoe", f"{photo}#0")
    on(last, *edit, f"{photo}#0")
    assert on(first, "sync", last) == {"received": 1, "sent": 0}
    assert same(on) and labels() == expected


def test_what_changes_nothing_is_no_edit(on: Hosts, tmp_path: Path) -> None:
    on("laptop")
    photo = put(tmp_path / "a.jpg", faces=face(angle(0)))
    on("laptop", "label", "Alice", f"{photo}#0")
    before = rows("edit")
    on("laptop", "label", "--not", "Bob", f"{photo}#0")  # it is Alice
    on("laptop", "unlabel", "--name", "Bob", f"{photo}#0")
    on("laptop", "rename", "Bob", "Zoe")
    on("laptop", "delete", "Bob")
    assert rows("edit") == before


def test_a_picture_that_a_scan_adds_travels(
    on: Hosts, split: Callable[[str], Path]
) -> None:
    laptop = split("laptop")
    on("laptop", "label", "Alice", f"{laptop / 'a.jpg'}#0")
    with store.state() as state:
        state.execute("UPDATE label SET picture = NULL")
    on("laptop", "sync", "desktop")
    on("laptop", "scan", laptop)
    (picture,) = [row[-1] for row in rows("label")]
    assert picture
    assert on("laptop", "sync", "desktop") == {"received": 0, "sent": 1}
    assert same(on) and [row[-1] for row in rows("label")] == [picture]
    # it does not undo an edit that the other host made in the meantime
    with store.state() as state:
        state.execute("UPDATE label SET picture = NULL")
    on("desktop", "rename", "Alice", "Zoe")
    on("laptop", "scan", laptop)
    on("laptop", "sync", "desktop")
    assert same(on) and labels() == [("Zoe", 0)]


def test_labels_older_than_the_record_of_edits(
    on: Hosts, split: Callable[[str], Path]
) -> None:
    photo = split("laptop") / "a.jpg"
    on("laptop", "label", "Alice", f"{photo}#0")
    on("laptop", "label", "Bob", f"{photo}#1")
    store.state().execute("DROP TABLE edit")
    assert on("laptop", "sync", "desktop") == {"received": 0, "sent": 2}
    assert same(on) and {time for *_, time in rows("edit")} == {0}
    on("desktop", "rename", "Alice", "Zoe")
    on("desktop", "sync", "laptop")
    assert same(on) and labels() == [("Bob", 0), ("Zoe", 0)]


def test_a_face_labelled_during_a_sync_is_kept(on: Hosts, tmp_path: Path) -> None:
    on("laptop")
    photo = put(tmp_path / "a.jpg", faces=face(angle(0)))
    fingerprint, box = faces.locate(store.cache(), f"{photo}#0")
    row = [fingerprint, *box, "Bob", 0, None]
    bundle = {"labelled": [[[fingerprint, *box, time.time(), 0], [row]]], "faces": {}}
    on("laptop", "label", "Alice", f"{photo}#0")
    assert merge(store.state(), store.cache(), bundle) == 0
    assert labels() == [("Alice", 0)]


def test_more_than_a_pipe_holds_goes_both_ways(on: Hosts, tmp_path: Path) -> None:
    for host in ("laptop", "desktop"):
        on(host)
        with store.state() as state:
            for number in range(1000):
                key = f"{host}-{number}"
                state.execute(
                    "INSERT INTO label VALUES (?, 0, 0, 1, 1, 'Alice', 0, ?)",
                    (key, number.to_bytes(2) * 1500),
                )
                faces.stamp(state, key, (0, 0, 1, 1))
    assert on("laptop", "sync", "desktop") == {"received": 1000, "sent": 1000}
    assert same(on) and len(labels()) == 2000


def test_a_failed_sync_changes_nothing(on: Hosts, split: Callable[[str], Path]) -> None:
    on("laptop", "label", "Alice", f"{split('laptop') / 'a.jpg'}#0")
    before = rows("label"), rows("edit")
    with pytest.raises(ConnectionError):
        on("laptop", "sync", "unreachable")
    assert (rows("label"), rows("edit")) == before


def test_the_other_side_fails_without_input(on: Hosts, home: Path) -> None:
    result = subprocess.run(
        ["flashback", "sync", "-"], stdin=subprocess.DEVNULL, capture_output=True
    )
    assert result.returncode != 0 and b"ConnectionError" in result.stderr
    with sqlite3.connect(home / "state.db") as state:
        assert state.execute("SELECT count(*) FROM label").fetchone() == (0,)
