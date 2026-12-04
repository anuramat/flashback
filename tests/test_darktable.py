import os
import sqlite3
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from conftest import BLACK, BLUE, GREEN, RED, Run, halves, imported, jpeg, put

PRIVATE = 2
ALICE, BOB = "flashback|Alice", "flashback|Bob"
OURS = "name GLOB 'flashback|*'"
TAGS = (
    "SELECT imgid, filename, name FROM tagged_images JOIN images ON images.id = imgid"
    " JOIN data.tags ON tags.id = tagid"
)


def rows(config: Path, query: str, *parameters: Any) -> list[Any]:
    """What a query finds in darktable's two databases; changes are committed."""
    db = sqlite3.connect(config / "library.db")
    with closing(db), db:
        db.execute("ATTACH ? AS data", (str(config / "data.db"),))
        return db.execute(query, parameters).fetchall()


def tags(config: Path, where: str = OURS) -> dict[str, list[str]]:
    """File name -> its tags, by default those below the prefix."""
    found = defaultdict(list)
    for _, filename, name in rows(config, f"{TAGS} WHERE {where} ORDER BY imgid, name"):
        found[filename].append(name)
    return dict(found)


def everything(config: Path, where: str = "1") -> list[list[Any]]:
    """Every row of both databases, or only those of the tags chosen."""
    chosen = f"SELECT id FROM data.tags WHERE {where}"
    return [
        rows(config, "SELECT * FROM film_rolls ORDER BY id"),
        rows(config, "SELECT * FROM images ORDER BY id"),
        rows(config, f"SELECT * FROM data.tags WHERE {where} ORDER BY id"),
        rows(
            config,
            f"SELECT * FROM tagged_images WHERE tagid IN ({chosen})"
            " ORDER BY imgid, tagid",
        ),
    ]


def tag(config: Path, name: str, *images: int) -> None:
    """Creates a tag and attaches it, as darktable does."""
    rows(config, "INSERT OR IGNORE INTO data.tags (name) VALUES (?)", name)
    for image in images:
        rows(
            config,
            "INSERT INTO tagged_images SELECT ?, id,"
            " (SELECT (IFNULL(MAX(position), 0) & 0xFFFFFFFF00000000) + (1 << 32)"
            " FROM tagged_images) FROM data.tags WHERE name = ?",
            image,
            name,
        )


def named(document: dict[str, Any]) -> dict[str, list[str]]:
    """File name -> the tags of the names that `people` gives its faces."""
    found = defaultdict(set)
    for person in document["named"]:
        for face in person["faces"]:
            found[Path(face["path"]).name].add(f"flashback|{person['name']}")
    return {file: sorted(names) for file, names in sorted(found.items())}


@pytest.fixture
def shoot(run: Run, photos: Path, config: Path) -> Path:
    """Four photos of darktable's library: Alice is on three, Bob on two."""
    jpeg(photos / "a.jpg", halves(RED, GREEN))
    jpeg(photos / "b.jpg", halves(GREEN, RED))
    jpeg(photos / "c.jpg", halves(RED, BLUE))
    jpeg(photos / "d.jpg", halves(BLACK, BLACK))
    run("scan", photos)
    run("label", "Alice", f"{photos / 'a.jpg'}#0")
    run("label", "Bob", f"{photos / 'a.jpg'}#1")
    assert imported(config, *sorted(photos.iterdir())) == [1, 2, 3, 4]
    return photos


# acceptance criterion 11
def test_tags_are_the_names_of_people(run: Run, shoot: Path, config: Path) -> None:
    tag(config, "darktable|format|jpg", 1, 2, 3, 4)
    tag(config, "holiday", 1, 4)
    tag(config, "flashback|Gone", 1, 4)
    others = everything(config, f"NOT {OURS}")
    assert run("darktable") == {"tagged": {"Alice": 3, "Bob": 2}, "unscanned": []}
    expected = {"a.jpg": [ALICE, BOB], "b.jpg": [ALICE, BOB], "c.jpg": [ALICE]}
    assert tags(config) == expected == named(run("people", shoot))
    assert everything(config, f"NOT {OURS}") == others
    # again: nothing changes
    synced = everything(config)
    assert run("darktable") == {"tagged": {"Alice": 3, "Bob": 2}, "unscanned": []}
    assert everything(config) == synced


def test_tags_follow_the_labels(run: Run, shoot: Path, config: Path) -> None:
    run("darktable")
    run("rename", "Alice", "Carol")
    run("label", "--not", "Bob", f"{shoot / 'b.jpg'}#0")
    run("label", "Dave", f"{shoot / 'c.jpg'}#1")
    carol, dave = "flashback|Carol", "flashback|Dave"
    assert run("darktable")["tagged"] == {"Bob": 1, "Carol": 3, "Dave": 1}
    assert tags(config) == {
        "a.jpg": [BOB, carol],
        "b.jpg": [carol],
        "c.jpg": [carol, dave],
    }
    # a name that is on no photo any more is no tag any more
    names = rows(config, f"SELECT name FROM data.tags WHERE {OURS} ORDER BY name")
    assert names == [(BOB,), (carol,), (dave,)]
    for name in ("Bob", "Carol", "Dave"):
        run("delete", name)
    assert run("darktable") == {"tagged": {}, "unscanned": []}
    assert everything(config, OURS)[2:] == [[], []]


def test_only_tags_below_the_prefix_are_touched(
    run: Run, shoot: Path, config: Path
) -> None:
    kept = ["Flashback|Alice", "flashback", "flashbackup|Alice", "flashback:Alice"]
    for name in kept:
        tag(config, name, 2, 4)
    rows(config, "UPDATE data.tags SET synonyms = 'trip', flags = 1")
    others = everything(config, f"NOT {OURS}")
    run("darktable")
    assert everything(config, f"NOT {OURS}") == others
    assert tags(config, f"NOT {OURS}") == {"b.jpg": sorted(kept), "d.jpg": sorted(kept)}
    assert tags(config)["b.jpg"] == [ALICE, BOB]


def test_tags_are_private(run: Run, shoot: Path, config: Path) -> None:
    run("darktable")
    found = rows(config, f"SELECT name, synonyms, flags FROM data.tags WHERE {OURS}")
    assert sorted(found) == [(ALICE, None, PRIVATE), (BOB, None, PRIVATE)]


def test_attachments_are_numbered_as_by_darktable(
    run: Run, shoot: Path, config: Path
) -> None:
    tag(config, "holiday", 1, 4)
    run("darktable")
    positions = [
        position
        for (position,) in rows(
            config, "SELECT position FROM tagged_images ORDER BY position"
        )
    ]
    # the count is in the high half, and goes on from the attachments there were
    assert positions == [count << 32 for count in range(1, 8)]
    ours = f"tagid IN (SELECT id FROM data.tags WHERE {OURS})"
    first = rows(config, f"SELECT min(position) FROM tagged_images WHERE {ours}")
    assert first == [(3 << 32,)]


def test_every_version_of_a_photo_is_tagged(
    run: Run, shoot: Path, config: Path
) -> None:
    (copy,) = imported(config, shoot / "c.jpg")
    assert run("darktable")["tagged"] == {"Alice": 4, "Bob": 2}
    found = rows(config, f"SELECT imgid, name FROM ({TAGS}) WHERE filename = 'c.jpg'")
    assert sorted(found) == [(3, ALICE), (copy, ALICE)]


def test_photos_in_several_film_rolls(run: Run, shoot: Path, config: Path) -> None:
    (shoot / "sub").mkdir()
    jpeg(shoot / "sub" / "a.jpg", halves(BLUE, RED))
    run("scan", shoot)
    (other,) = imported(config, shoot / "sub" / "a.jpg")
    assert run("darktable")["tagged"] == {"Alice": 4, "Bob": 2}
    found = rows(config, f"SELECT imgid, name FROM ({TAGS}) WHERE filename = 'a.jpg'")
    assert sorted(found) == [(1, ALICE), (1, BOB), (other, ALICE)]


def test_photos_that_cannot_be_named_get_no_tag(
    run: Run, shoot: Path, config: Path
) -> None:
    unscanned = jpeg(shoot / "e.jpg", halves(RED, RED))
    other = put(shoot / "f.tif")  # not a supported photo
    imported(config, unscanned, other, shoot / "gone.jpg", shoot)
    tag(config, "flashback|Alice", 5, 6, 7, 8)
    document = run("darktable")
    assert document == {"tagged": {"Alice": 3, "Bob": 2}, "unscanned": [str(unscanned)]}
    assert tags(config).keys() == {"a.jpg", "b.jpg", "c.jpg"}


def test_no_labels(run: Run, photos: Path, config: Path) -> None:
    jpeg(photos / "a.jpg", halves(RED, GREEN))
    run("scan", photos)
    imported(config, photos / "a.jpg")
    assert run("darktable") == {"tagged": {}, "unscanned": []}
    assert run("darktable") == {"tagged": {}, "unscanned": []}
    assert tags(config) == {}


def test_empty_library(run: Run, config: Path) -> None:
    assert run("darktable") == {"tagged": {}, "unscanned": []}


def test_names_are_tags_as_they_are(run: Run, shoot: Path, config: Path) -> None:
    for old, new in (("Alice", "Zoë O'Brien-Smith"), ("Bob", "山田 太郎 (a:b_c%)")):
        run("rename", old, new)
    run("darktable")
    assert tags(config)["a.jpg"] == [
        "flashback|Zoë O'Brien-Smith",
        "flashback|山田 太郎 (a:b_c%)",
    ]


def test_refuses_while_darktable_runs(run: Run, shoot: Path, config: Path) -> None:
    tag(config, "flashback|Gone", 4)
    before = everything(config)
    lock = config / "library.db.lock"
    # darktable writes its process id and the byte that ends the string
    lock.write_bytes(f"{os.getpid()}\0".encode())
    with pytest.raises(RuntimeError, match="darktable is running"):
        run("darktable")
    assert everything(config) == before
    # a lock that darktable left behind when it crashed does not count
    finished = subprocess.Popen([sys.executable, "-c", ""])
    finished.wait()
    lock.write_bytes(f"{finished.pid}\0".encode())
    assert run("darktable")["tagged"] == {"Alice": 3, "Bob": 2}
    assert lock.read_bytes() == f"{finished.pid}\0".encode()


def test_a_failed_change_is_no_change(run: Run, shoot: Path, config: Path) -> None:
    tag(config, "flashback|Gone", 4)
    rows(
        config,
        "CREATE TRIGGER full BEFORE INSERT ON tagged_images WHEN new.imgid = 3"
        " BEGIN SELECT RAISE(ABORT, 'disk full'); END",
    )
    before = everything(config)
    with pytest.raises(sqlite3.IntegrityError, match="disk full"):
        run("darktable")
    # neither database lost the tags there were, nor got those written so far
    assert everything(config) == before
    assert tags(config) == {"d.jpg": ["flashback|Gone"]}


def test_configdir(run: Run, shoot: Path, config: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    config.rename(other)
    config.mkdir()
    with pytest.raises(sqlite3.OperationalError):
        run("darktable")
    assert run("darktable", "--configdir", other)["tagged"] == {"Alice": 3, "Bob": 2}
    assert tags(other).keys() == {"a.jpg", "b.jpg", "c.jpg"}


def test_a_missing_database_is_not_created(
    run: Run, config: Path, tmp_path: Path
) -> None:
    (config / "data.db").unlink()
    empty = tmp_path / "empty"
    empty.mkdir()
    for directory in (config, empty, tmp_path / "nowhere"):
        listing = sorted(directory.glob("*"))
        with pytest.raises(sqlite3.OperationalError):
            run("darktable", "--configdir", directory)
        assert sorted(directory.glob("*")) == listing
