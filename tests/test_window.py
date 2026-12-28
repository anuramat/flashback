"""The window without its widgets: what it shows and which calls it makes."""

import json
import multiprocessing
import os
import pickle
import subprocess
import sys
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
    detect_faces,
    face,
    halves,
    jpeg,
    jpeg_bytes,
    put,
    raw,
    snapshot,
    texture,
)
from PIL import Image

from flashback import faces, pictures, query, store
from flashback_faces import session as sessions
from flashback_faces.session import (
    ALL,
    CONFIRMED,
    ELSEWHERE,
    REJECTED,
    SUGGESTED,
    Action,
    Row,
    Session,
)


@pytest.fixture
def shoot(run: Run, photos: Path) -> Path:
    """Red is on three photos, green on two, blue on one."""
    jpeg(photos / "a.jpg", halves(RED, GREEN))
    jpeg(photos / "b.jpg", halves(GREEN, RED))
    jpeg(photos / "c.jpg", halves(RED, BLUE))
    jpeg(photos / "d.jpg", halves(BLACK, BLACK))
    run("scan", photos)
    return photos


def do(session: Session, action: Action | None) -> sessions.Outcome:
    """An action as the window carries it out, the worker's part included.

    The call goes to another process and its outcome comes back, both pickled.
    """
    assert action is not None
    perform = pickle.loads(pickle.dumps(session.start(action)))
    outcome = pickle.loads(pickle.dumps(perform()))
    session.show(outcome)
    assert session.running == 0
    return outcome


def opened(*paths: Path) -> Session:
    session = Session([str(path) for path in paths])
    do(session, Action())
    return session


def shown(session: Session) -> list[tuple[str | None, list[tuple[str, bool]]]]:
    """The rows: name and (face, labelled) of the faces, without the directory."""
    return [
        (row.name, [(Path(face.id).name, face.labelled) for face in row.faces])
        for row in session.rows
    ]


def ids(session: Session) -> list[str]:
    """The faces of the grid."""
    return [Path(face.id).name for face in session.shown]


def unplaced(path: Path, index: int) -> str:
    """The face of a label as the window has it when its photo is not in the set."""
    return faces.unplaced(*faces.locate(store.cache(), f"{path}#{index}"))


def choose(session: Session, name: str | None, *faces: str) -> None:
    """Selects the first row of that name showing these faces and, in it, the faces."""
    for position, row in enumerate(session.rows):
        session.choose(position)
        if row.name == name and set(faces) <= set(ids(session)):
            return session.select(ids(session).index(face) for face in faces)
    raise LookupError(name)


def every(session: Session) -> None:
    """Ctrl+A: selects all faces of the grid."""
    session.select(range(len(session.shown)))


def icon(row: Row) -> str | None:
    """The face the sidebar shows of a row."""
    return row.face and Path(row.face.id).name


RED_GROUP = [("a.jpg#0", False), ("b.jpg#1", False), ("c.jpg#0", False)]
GREEN_GROUP = [("a.jpg#1", False), ("b.jpg#0", False)]
BLUE_GROUP = [("c.jpg#1", False)]


# window criterion 9
def test_rows(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    query.label("Bob", [f"{shoot / 'c.jpg'}#1"])
    put(shoot / "e.jpg")
    session = opened(shoot)
    document = query.people([str(shoot)])
    # the people, then the groups, as people orders them
    assert [row.name for row in session.rows] == [
        *(person["name"] for person in document["named"]),
        *(None for _ in document["unnamed"]),
    ]
    assert shown(session) == [
        # the suggested faces before the labelled ones
        ("Alice", [("b.jpg#1", False), ("c.jpg#0", False), ("a.jpg#0", True)]),
        ("Bob", [("c.jpg#1", True)]),
        (None, GREEN_GROUP),
    ]
    assert [row.caption for row in session.rows] == [
        "Alice\n3 faces, 2 suggested",
        "Bob\n1 face",
        "2 faces",
    ]
    # the sidebar shows the first labelled face, or else the first face
    assert [icon(row) for row in session.rows] == ["a.jpg#0", "c.jpg#1", "a.jpg#1"]
    alice = session.rows[0].faces[0]
    assert alice.similarity == pytest.approx(1, abs=0.01)
    assert alice._replace(similarity=None) == sessions.Face(
        f"{shoot / 'b.jpg'}#1",
        str(shoot / "b.jpg"),
        [0.5, 0, 1, 1],
        "Alice",
        False,
        None,
        [],
    )
    assert session.counts == {"Alice": 1, "Bob": 1}
    assert session.status == "1 photos are not scanned"
    # the first row is selected, and nothing in the grid
    assert session.row == session.rows[0] and session.selected == []


def test_person_without_a_labelled_face_in_the_set(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    session = opened(shoot / "c.jpg")
    assert shown(session) == [("Alice", [("c.jpg#0", False)]), (None, BLUE_GROUP)]
    assert session.rows[0].caption == "Alice\n1 face, 1 suggested"
    assert icon(session.rows[0]) == "c.jpg#0"
    assert session.status == ""


def test_listing_without_faces(photos: Path) -> None:
    jpeg(photos / "a.jpg")
    session = opened(photos)
    assert session.rows == [] and session.row is None
    assert session.status == "1 photos are not scanned"
    assert session.enter("Alice") is None and session.forget() is None
    assert session.rename("Alice") is None and session.delete() is None
    assert session.decide(False) is None and session.wanted([]) == []
    assert session.shown == []


# window criterion 19
def test_notice(photos: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jpeg(photos / "a.jpg")
    session = Session([str(photos)])
    perform = session.start(Action())
    # the first listing may take a minute
    assert session.rows == [] and session.notice == "Loading faces..."
    session.show(perform())
    assert session.notice == "No faces in these photos"
    perform = session.start(Action())  # F5
    assert session.notice == "Loading faces..."
    # a listing that failed does not tell whether there are faces
    monkeypatch.setattr(query, "listing", lambda paths: 1 / 0)
    session.show(perform())
    assert session.notice == "" and "ZeroDivisionError" in session.status


# window criterion 10
def test_name_a_group(shoot: Path) -> None:
    session = opened(shoot)
    assert shown(session) == [
        (None, RED_GROUP),
        (None, GREEN_GROUP),
        (None, BLUE_GROUP),
    ]
    # nothing is selected: nobody to name
    assert session.enter("Alice") is None
    every(session)
    do(session, session.enter("  Alice "))
    assert shown(session) == [
        ("Alice", [("a.jpg#0", True), ("b.jpg#1", True), ("c.jpg#0", True)]),
        (None, GREEN_GROUP),
        (None, BLUE_GROUP),
    ]
    # the group at the same position among the groups is selected
    assert session.position == 1 and ids(session) == ["a.jpg#1", "b.jpg#0"]
    # with a selection: only the selected faces
    session.select([1])
    do(session, session.enter("Bob"))
    assert shown(session)[1:] == [
        ("Bob", [("a.jpg#1", False), ("b.jpg#0", True)]),
        (None, BLUE_GROUP),
    ]
    assert session.position == 2 and session.selected == []
    assert session.counts == {"Alice": 3, "Bob": 1}
    # no group is left: the last person
    every(session)
    do(session, session.enter("Abe"))
    assert [row.name for row in session.rows] == ["Abe", "Alice", "Bob"]
    assert session.position == 2


def test_group_after_the_last_one_is_named(run: Run, photos: Path) -> None:
    for name, degrees in (("a", 0), ("b", 5), ("c", 90), ("d", 180)):
        put(photos / f"{name}.jpg", faces=face(angle(degrees)))
    session = opened(photos)
    assert [len(row.faces) for row in session.rows] == [2, 1, 1]
    session.choose(1)
    last = ids(session)
    session.choose(2)
    every(session)
    do(session, session.enter("Dora"))
    # fewer groups than before: the last one
    assert [row.name for row in session.rows] == ["Dora", None, None]
    assert session.position == 2 and ids(session) == last


def test_name_selected_faces_of_a_person(shoot: Path) -> None:
    """Correcting labels: the name entry also names faces of a person."""
    query.label("Alice", [f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1"])
    session = opened(shoot)
    choose(session, "Alice", "b.jpg#1", "c.jpg#0")
    do(session, session.enter("Bob"))
    assert shown(session)[:2] == [
        ("Alice", [("a.jpg#0", True)]),
        ("Bob", [("b.jpg#1", True), ("c.jpg#0", True)]),
    ]
    assert session.row == session.rows[0]  # the person of the same name


# window criterion 11
def test_confirm(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    session = opened(shoot)
    assert session.decide(False) is None  # nothing is selected
    choose(session, "Alice", "b.jpg#1")
    do(session, session.decide(False))
    assert shown(session)[0] == (
        "Alice",
        [("c.jpg#0", False), ("a.jpg#0", True), ("b.jpg#1", True)],
    )
    assert session.position == 0 and session.selected == []
    # a group has nobody to confirm
    choose(session, None, "a.jpg#1")
    assert session.decide(False) is None and session.decide(True) is None


# window criterion 12
def test_not_this_person(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1"])
    session = opened(shoot)
    choose(session, "Alice", "c.jpg#0", "a.jpg#0")  # a suggested and a labelled face
    do(session, session.decide(True))
    assert shown(session) == [
        ("Alice", [("b.jpg#1", True)]),
        (None, [("a.jpg#0", False), ("c.jpg#0", False)]),
        (None, GREEN_GROUP),
        (None, BLUE_GROUP),
    ]
    assert session.position == 0
    # every face of the person: listed all the same, by who she is not
    choose(session, "Alice", "b.jpg#1")
    do(session, session.decide(True))
    assert [row.name for row in session.rows] == ["Alice", None, None, None]
    assert session.position == 0 and session.counts == {"Alice": 3}
    assert session.rows[0].caption == "Alice\n0 faces\n3 rejected"
    assert ids(session) == [] and icon(session.rows[0]) == "a.jpg#0"
    # Confirm takes a rejection back
    session.sift(REJECTED)
    assert ids(session) == ["a.jpg#0", "b.jpg#1", "c.jpg#0"]
    session.select([1])
    do(session, session.decide(False))
    assert shown(session)[0] == ("Alice", [("b.jpg#1", True)])
    assert ids(session) == ["a.jpg#0", "c.jpg#0"]  # the filter stays


def test_person_that_is_no_longer_listed(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    query.label("Bob", [f"{shoot / 'a.jpg'}#1"])
    query.label("Carol", [f"{shoot / 'c.jpg'}#1"])
    session = opened(shoot)
    choose(session, "Carol", "c.jpg#1")
    do(session, session.forget())
    # the row at the same position
    assert [row.name for row in session.rows] == ["Alice", "Bob", None]
    assert session.position == 2
    choose(session, None, "c.jpg#1")
    do(session, session.enter("Carol"))
    choose(session, "Carol", "c.jpg#1")
    do(session, session.enter("Bob"))
    # or the last row
    assert [row.name for row in session.rows] == ["Alice", "Bob"]
    assert session.position == 1


# window criterion 13
def test_rename(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    query.label("Bob", [f"{shoot / 'a.jpg'}#1"])
    session = opened(shoot)
    choose(session, "Bob")
    assert session.rename("Bob") is None and session.rename("  ") is None
    assert session.enter("Aaron") is None  # which names faces, and none is selected
    action = session.rename("Aaron")
    assert action is not None and not action.question
    do(session, action)
    assert shown(session)[:2] == [
        ("Aaron", [("b.jpg#0", False), ("a.jpg#1", True)]),
        ("Alice", [("b.jpg#1", False), ("c.jpg#0", False), ("a.jpg#0", True)]),
    ]
    # the person is selected under the new name
    assert session.position == 0 and [*session.counts] == ["Aaron", "Alice"]

    # onto an existing name: asked first, and nothing is called until then
    before = query.people([str(shoot)])
    action = session.rename("Alice")
    assert action is not None and action.question == "Merge Aaron into Alice?"
    assert query.people([str(shoot)]) == before and session.running == 0
    assert shown(session)[0][0] == "Aaron"
    # confirmed
    do(session, action)
    assert shown(session) == [
        (
            "Alice",
            [
                *(("b.jpg#0", False), ("b.jpg#1", False), ("c.jpg#0", False)),
                *(("a.jpg#0", True), ("a.jpg#1", True)),
            ],
        ),
        (None, BLUE_GROUP),
    ]
    assert session.position == 0 and session.counts == {"Alice": 2}
    # a group has no name to change
    choose(session, None)
    assert session.rename("Bob") is None


def test_rename_applies_outside_the_set(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1"])
    session = opened(shoot / "a.jpg")
    choose(session, "Alice")
    do(session, session.rename("Alicia"))
    people = query.people([str(shoot)])["named"]
    assert [person["name"] for person in people] == ["Alicia"]
    assert sum(found["labelled"] for found in people[0]["faces"]) == 2


# window criterion 14
def test_forget(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0", f"{shoot / 'b.jpg'}#1"])
    query.label("Bob", [f"{shoot / 'a.jpg'}#1"], negative=True)
    session = opened(shoot)
    assert session.forget() is None  # nothing is selected
    choose(session, "Alice", "a.jpg#0")
    do(session, session.forget())
    assert shown(session)[0] == (
        "Alice",
        [("a.jpg#0", False), ("c.jpg#0", False), ("b.jpg#1", True)],
    )
    # in a group as well, where the labels are negative ones
    choose(session, None, "a.jpg#1")
    do(session, session.forget())
    choose(session, "Alice", "b.jpg#1")
    do(session, session.forget())
    assert shown(session) == [
        (None, RED_GROUP),
        (None, GREEN_GROUP),
        (None, BLUE_GROUP),
    ]
    assert query.unlabel([face.id for row in session.rows for face in row.faces]) == {
        "removed": 0
    }
    # of a person's face, only what is about the person
    target = [f"{shoot / 'a.jpg'}#0"]
    query.label("Alice", target, negative=True)
    query.label("Bob", target, negative=True)
    do(session, Action())
    session.sift(REJECTED)
    choose(session, "Alice", "a.jpg#0")
    do(session, session.forget())
    assert session.counts == {"Bob": 1}


def test_one_action_at_a_time(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    session = opened(shoot)
    choose(session, "Alice", "b.jpg#1")
    perform = session.start(session.forget() or Action())
    # until the refresh is done, no action is available
    assert session.running == 1
    assert session.enter("Bob") is None and session.forget() is None
    assert session.decide(False) is None and session.decide(True) is None
    assert session.rename("Bob") is None and session.delete() is None
    session.show(perform())
    choose(session, "Alice", "b.jpg#1")
    assert None not in (session.enter("Bob"), session.forget(), session.decide(True))


# window criterion 15
def test_failing_call(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    put(shoot / "e.jpg")
    session = opened(shoot)
    choose(session, "Alice", "c.jpg#0")
    os.remove(shoot / "c.jpg")
    outcome = do(session, session.decide(False))
    assert outcome.error.startswith("FileNotFoundError: ")
    assert str(shoot / "c.jpg") in outcome.error
    assert session.status == f"1 photos are not scanned -- {outcome.error}"
    # the rows are what people reports now
    assert session.rows == sessions.rows(query.people([str(shoot)]))
    assert shown(session) == [
        ("Alice", [("b.jpg#1", False), ("a.jpg#0", True)]),
        (None, GREEN_GROUP),
    ]
    # the error is that of the last action
    do(session, Action())
    assert session.status == "1 photos are not scanned"


def test_failing_refresh(shoot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    session = opened(shoot)
    choose(session, None, "a.jpg#1")
    before = shown(session), session.position, session.selected, session.counts

    def fail(paths: list[str]) -> Any:
        raise OSError("no store")

    with monkeypatch.context() as patched:
        patched.setattr(query, "listing", fail)
        outcome = do(session, Action())
        assert outcome.listing is None
        # the window keeps what it showed
        assert (
            shown(session),
            session.position,
            session.selected,
            session.counts,
        ) == before
        assert session.status == "OSError: no store"
        # an action that works is still followed by the failing refresh
        do(session, session.enter("Bob"))
        assert session.status == "OSError: no store" and shown(session) == before[0]
    do(session, Action())  # F5
    assert session.status == ""
    assert shown(session)[1] == ("Bob", [("b.jpg#0", False), ("a.jpg#1", True)])


def test_view(shoot: Path, cache_home: Path) -> None:
    put(shoot / "e.jpg", faces=face(angle(200)))
    session = opened(shoot)
    choose(session, None, "a.jpg#0", "b.jpg#1")
    before = shown(session), session.position, session.selected
    assert session.row is not None
    outcome = do(session, session.view(session.row.faces[1]))
    assert outcome.value == pictures.preview(str(shoot / "b.jpg"))
    assert Path(outcome.value).parent == cache_home / "previews"
    # no refresh: the grid is as it was, the selection included
    assert outcome.listing is None and outcome.error == ""
    assert (shown(session), session.position, session.selected) == before
    # a preview that fails is followed by a refresh
    (broken,) = (
        face for row in session.rows for face in row.faces if "e.jpg" in face.id
    )
    outcome = do(session, session.view(broken))
    assert outcome.value is None and outcome.listing is not None
    assert session.status == outcome.error != ""
    assert session.selected == []


# window criterion 20
def test_filters(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    query.label("Alice", [f"{shoot / 'b.jpg'}#1"], negative=True)
    session = opened(shoot)
    assert session.rows[0].caption == "Alice\n2 faces, 1 suggested\n1 rejected"
    assert session.filter == ALL and ids(session) == ["c.jpg#0", "a.jpg#0"]
    for chosen, expected in (
        (CONFIRMED, ["a.jpg#0"]),
        (SUGGESTED, ["c.jpg#0"]),
        (REJECTED, ["b.jpg#1"]),  # only what is labelled as not being her
        (ALL, ["c.jpg#0", "a.jpg#0"]),
    ):
        session.select([0])
        session.sift(chosen)
        # another filter, and nothing is selected
        assert ids(session) == expected and session.selected == []
    # a group shows its faces whatever the filter, and the filter stays
    session.sift(REJECTED)
    choose(session, None, "b.jpg#1")
    assert ids(session) == ["b.jpg#1"] and session.filter == REJECTED
    # the actions act on what the filter shows
    choose(session, "Alice", "b.jpg#1")
    do(session, session.forget())
    assert ids(session) == [] and session.rows[0].rejected == []
    session.sift(SUGGESTED)
    every(session)
    do(session, session.decide(False))
    assert shown(session)[0] == (
        "Alice",
        [("a.jpg#0", True), ("b.jpg#1", True), ("c.jpg#0", True)],
    )


def test_suggested_faces_are_in_the_order_of_similarity(photos: Path) -> None:
    for name, degrees in (("a", 60), ("b", 10), ("c", 40), ("d", 180), ("ref", 0)):
        put(photos / f"{name}.jpg", faces=face(angle(degrees)))
    query.label("Alice", [f"{photos / 'ref.jpg'}#0"])
    query.label("Bob", [f"{photos / 'b.jpg'}#0"], negative=True)
    query.label("Abe", [f"{photos / 'b.jpg'}#0"], negative=True)
    session = opened(photos)
    choose(session, "Alice")
    # the most similar first, then the labelled
    assert ids(session) == ["b.jpg#0", "c.jpg#0", "a.jpg#0", "ref.jpg#0"]
    near, _, far, labelled = session.shown
    assert (near.caption, far.caption, labelled.caption) == (
        "Alice?",
        "Alice?",
        "Alice",
    )
    # what a tooltip says
    assert near.details == f"Alice?, similarity 0.98\nnot Abe, Bob\n{near.path}"
    assert far.details == f"Alice?, similarity 0.50\n{far.path}"
    assert labelled.details == f"Alice\n{labelled.path}"
    (unnamed,) = session.rows[-1].faces
    assert (unnamed.caption, unnamed.details) == ("", unnamed.path)


# window criterion 21
def test_people_without_a_face_in_the_set(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    query.label("Bob", [f"{shoot / 'b.jpg'}#0"])
    query.label("Zoe", [f"{shoot / 'c.jpg'}#1"], negative=True)
    session = opened(shoot / "c.jpg")
    # the people of the listing, its groups, then the other names
    assert [row.name for row in session.rows] == ["Alice", "Zoe", None, "Bob"]
    assert [row.caption for row in session.rows] == [
        "Alice\n1 face, 1 suggested",
        "Zoe\n0 faces\n1 rejected",
        "1 face",
        "Bob\n0 faces",
    ]
    assert [icon(row) for row in session.rows] == [
        "c.jpg#0",
        "c.jpg#1",
        "c.jpg#1",
        unplaced(shoot / "b.jpg", 0),  # there is no other
    ]
    choose(session, "Bob")
    assert ids(session) == [] and session.wanted([]) != []
    do(session, session.rename("Robert"))
    assert session.position == 3 and session.rows[3].name == "Robert"
    # Delete person asks first, and nothing is called until then
    action = session.delete()
    assert action is not None and action.question == (
        "Delete Robert? That removes 1 label, those outside these photos too."
    )
    assert query.label_counts() == {"Alice": 1, "Robert": 1, "Zoe": 1}
    do(session, action)
    assert query.label_counts() == {"Alice": 1, "Zoe": 1}
    # the row at the same position, or the last one
    assert [row.name for row in session.rows] == ["Alice", "Zoe", None]
    assert session.position == 2 and session.delete() is None  # a group
    # with the labels in the set as well
    query.label("Zoe", [f"{shoot / 'a.jpg'}#1", f"{shoot / 'b.jpg'}#0"])
    do(session, Action())
    choose(session, "Zoe")
    action = session.delete()
    assert action is not None and "removes 3 labels" in action.question
    do(session, action)
    assert shown(session) == [("Alice", [("c.jpg#0", False)]), (None, BLUE_GROUP)]


# window criterion 24
def test_labelled_faces_on_other_photos(
    run: Run, shoot: Path, tmp_path: Path, cache_home: Path
) -> None:
    query.label("Alice", [f"{shoot / name}" for name in ("a.jpg#0", "b.jpg#1")])
    query.label("Alice", [f"{shoot / 'c.jpg'}#0"], negative=True)
    query.label("Bob", [f"{shoot / 'a.jpg'}#1"])
    red, green = unplaced(shoot / "a.jpg", 0), unplaced(shoot / "a.jpg", 1)
    session = opened(shoot)
    session.sift(ELSEWHERE)
    assert ids(session) == []  # every photo is in the set
    # one photo is deleted, and forgotten with its crops; another is elsewhere
    (shoot / "a.jpg").unlink()
    (tmp_path / "other").mkdir()
    (shoot / "c.jpg").rename(tmp_path / "other" / "c.jpg")
    run("scan", "--prune", shoot, tmp_path / "other")
    do(session, Action())
    assert [row.name for row in session.rows] == ["Alice", "Bob"]
    # the filter stays; who a face is not is not shown, as before
    assert session.filter == ELSEWHERE and ids(session) == [red]
    session.sift(ALL)
    assert ids(session) == ["b.jpg#1"]
    # its crop is the picture of the label
    session.sift(ELSEWHERE)
    assert session.wanted([])[0] == red
    session.crops |= sessions.crops([red, green])
    before = [Path(session.crops[face] or "") for face in (red, green)]
    assert {file.parent for file in before} == {cache_home / "crops-512"}
    colours = [np.asarray(Image.open(file))[256, 256] for file in before]
    assert np.allclose(colours, [RED, GREEN], atol=48)
    # it has no photo to open
    assert session.view(session.shown[0]) is None
    assert session.shown[0].details == "Alice\nIts photo is deleted, or not among these"
    # it can get another name, and keeps its picture
    data = before[0].read_bytes()
    before[0].unlink()
    every(session)
    do(session, session.enter("Bob"))
    assert session.row == session.rows[0] and ids(session) == []
    choose(session, "Bob", red, green)
    assert Path(sessions.crops([red])[red] or "").read_bytes() == data
    # and be forgotten: it names nobody any more
    assert shown(session)[1] == ("Bob", [("b.jpg#0", False)])
    choose(session, "Bob", green)
    do(session, session.forget())
    assert session.counts == {"Alice": 2, "Bob": 1}
    assert [row.name for row in session.rows] == ["Alice", None, "Bob"]
    # it is a face of its own photo again, should that come back
    choose(session, "Bob", red)
    do(session, session.decide(True))
    assert session.rows[-1].elsewhere == [] and session.counts["Bob"] == 1


def test_a_labelled_face_without_a_picture(photos: Path, tmp_path: Path) -> None:
    path = put(photos / "a.jpg", faces=face(angle(0)))
    query.label("Alice", [f"{path}#0"])
    session = opened(tmp_path / "home")  # a set without photos
    session.sift(ELSEWHERE)
    (label,) = ids(session)
    assert label == unplaced(path, 0) and sessions.crops([label]) == {label: None}


# window criterion 22
def test_faces_of_a_photo(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    session = opened(shoot)
    labelled, unnamed = session.on(str(shoot / "a.jpg"))
    assert (labelled.caption, unnamed.caption) == ("Alice", "")
    assert [face.caption for face in session.on(str(shoot / "c.jpg"))] == ["Alice?", ""]
    assert session.on(str(shoot / "d.jpg")) == []
    # a click on a face: its row, a filter that shows it, and the face selected
    session.sift(REJECTED)
    session.go(unnamed)
    assert session.row == session.rows[1] and session.selected == [unnamed]
    assert session.filter == ALL and unnamed in session.shown
    session.sift(SUGGESTED)
    session.go(labelled)
    assert session.position == 0 and session.selected == [labelled]
    assert session.filter == ALL and labelled in session.shown
    # the actions act on it
    do(session, session.decide(True))
    assert [face.caption for face in session.on(str(shoot / "a.jpg"))] == ["", ""]


def test_crops_are_asked_for_in_order(
    shoot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    session = opened(shoot)
    session.choose(1)  # the green group
    assert session.selected == []

    def wanted(*visible: str) -> list[str]:
        return [Path(face).name for face in session.wanted(visible)]

    monkeypatch.setattr(sessions, "BATCH", 32)  # every face
    # the faces visible in the grid, the rest of the row, those of the sidebar,
    # then every other face
    assert wanted(f"{shoot / 'b.jpg'}#0") == [
        "b.jpg#0",
        "a.jpg#1",
        "a.jpg#0",
        "c.jpg#1",
        "b.jpg#1",
        "c.jpg#0",
    ]
    assert wanted() == [
        "a.jpg#1",
        "b.jpg#0",
        "a.jpg#0",
        "c.jpg#1",
        "b.jpg#1",
        "c.jpg#0",
    ]
    monkeypatch.setattr(sessions, "BATCH", 2)
    assert wanted() == ["a.jpg#1", "b.jpg#0"]
    # the order is decided anew: another row, and crops that arrived
    session.crops |= sessions.crops(session.wanted([]))
    session.choose(0)
    assert wanted() == ["b.jpg#1", "c.jpg#0"]
    assert wanted(f"{shoot / 'a.jpg'}#1", f"{shoot / 'c.jpg'}#1") == [
        "c.jpg#1",
        "b.jpg#1",
    ]
    assert sessions.BATCH == 2 and len(session.wanted([])) == 2


def test_batch_size() -> None:
    assert sessions.BATCH == 4


def test_crops_arrive(shoot: Path, cache_home: Path) -> None:
    put(shoot / "e.jpg", faces=face(angle(200)))
    session = opened(shoot)
    assert session.crops == {}  # every face shows the placeholder
    while faces := session.wanted([]):
        session.crops |= sessions.crops(faces)
    every = {face.id for row in session.rows for face in row.faces}
    assert session.crops.keys() == every and len(every) == 7
    broken = f"{shoot / 'e.jpg'}#0"
    assert session.crops[broken] is None
    assert all(
        file and Path(file).parent == cache_home / "crops-512"
        for face, file in session.crops.items()
        if face != broken
    )
    # what could not be made is not asked for again, until the next refresh
    assert session.wanted([broken]) == []
    made = {face: file for face, file in session.crops.items() if file}
    do(session, Action())
    assert session.crops == made and session.wanted([]) == [broken]


def test_failing_crops_call(shoot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(faces: list[str]) -> Any:
        raise OSError("no cache")

    monkeypatch.setattr(pictures, "crops", fail)
    assert sessions.crops(["a#0", "b#1"]) == {"a#0": None, "b#1": None}


# window criterion 17
def test_likeness(
    shoot: Path, tmp_path: Path, cache_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flashback import models  # not at the top: PyTorch may be unimportable

    def likeness(image: Path | np.ndarray) -> dict[str, float]:
        file = str(image) if isinstance(image, Path) else image
        found = query.likeness(file, [str(shoot)])
        return {Path(face).name: round(value, 2) for face, value in found.items()}

    put(shoot / "e.jpg")  # not scanned: it has no faces to compare
    # an image that is neither of the set nor scanned
    image = jpeg(tmp_path / "selfie.jpg", halves(BLACK, RED))
    stored = snapshot(cache_home)
    assert likeness(image) == {
        "a.jpg#0": 1,
        "a.jpg#1": 0,
        "b.jpg#0": 0,
        "b.jpg#1": 1,
        "c.jpg#0": 1,
        "c.jpg#1": 0,
    }
    # nothing is stored for it
    assert snapshot(cache_home) == stored
    assert query.info([str(image)])[0].keys() == {"path", "fingerprint"}
    # a RAW file is searched by its preview
    nef = raw(tmp_path / "selfie.nef", [jpeg_bytes(halves(GREEN, BLACK))])
    assert [face for face, value in likeness(nef).items() if value == 1] == [
        "a.jpg#1",
        "b.jpg#0",
    ]
    # so is a PNG, such as a screenshot, which is no photo
    png = tmp_path / "selfie.png"
    halves(BLACK, BLUE).convert("RGBA").save(png)
    assert [face for face, value in likeness(png).items() if value == 1] == ["c.jpg#1"]
    # and so are pixels, such as the clipboard holds, which are no file at all
    pixels = np.asarray(halves(BLUE, BLACK))
    assert [face for face, value in likeness(pixels).items() if value == 1] == [
        "c.jpg#1"
    ]
    assert snapshot(cache_home) == stored
    for faceless in (shoot / "d.jpg", np.asarray(halves(BLACK, BLACK))):
        with pytest.raises(LookupError, match="no face in the image"):
            likeness(faceless)

    # of several faces, the largest is the one searched for
    def left_is_small(rgb: Any) -> list[Any]:
        left, right = detect_faces(rgb)
        left.bbox = left.bbox / 2
        return [left, right]

    monkeypatch.setattr(models, "detect_faces", left_is_small)
    assert likeness(shoot / "c.jpg") == {
        "a.jpg#0": 0,
        "a.jpg#1": 0,
        "b.jpg#0": 0,
        "b.jpg#1": 0,
        "c.jpg#0": 0,
        "c.jpg#1": 1,
    }


# window criterion 18
def test_face_search(shoot: Path, tmp_path: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#1"])
    session = opened(shoot)
    assert [row.name for row in session.rows] == ["Alice", None, None]
    assert [row.likeness for row in session.rows] == [None, None, None]
    session.choose(2)
    session.select([0])
    # mostly blue, half as green, not red at all
    image = jpeg(tmp_path / "selfie.jpg", halves(BLACK, (0, 128, 255)))
    do(session, session.search(str(image)))
    # the most alike first, people and groups alike
    alice = ("Alice", [("b.jpg#0", False), ("a.jpg#1", True)])
    assert shown(session) == [(None, BLUE_GROUP), alice, (None, RED_GROUP)]
    likeness = [row.likeness for row in session.rows]
    assert likeness == pytest.approx([0.89, 0.45, 0], abs=0.01)
    assert [row.caption for row in session.rows] == [
        f"1 face\nlikeness {likeness[0]:.2f}",
        f"Alice\n2 faces, 1 suggested\nlikeness {likeness[1]:.2f}",
        "3 faces\nlikeness 0.00",
    ]
    # the first row is selected, and nothing in the grid
    assert session.position == 0 and session.selected == []

    # the order holds after an action, and the selected row is found in it
    choose(session, None, "a.jpg#0")  # the second of the groups
    every(session)
    do(session, session.enter("Bob"))
    assert [row.name for row in session.rows] == [None, "Alice", "Bob"]
    assert session.position == 0  # fewer groups than before: the last one
    choose(session, "Bob", "a.jpg#0")
    do(session, session.forget())
    assert session.position == 2  # the person of the same name
    assert shown(session)[2] == (
        "Bob",
        [("a.jpg#0", False), ("b.jpg#1", True), ("c.jpg#0", True)],
    )
    do(session, session.rename("Alice"))  # onto an existing name
    assert [row.name for row in session.rows] == [None, "Alice"]
    assert session.position == 1
    choose(session, None)
    every(session)
    do(session, session.enter("Carol"))
    assert [row.name for row in session.rows] == ["Carol", "Alice"]
    assert session.position == 1  # no group is left: the last row

    # a face scanned since the search is the least alike
    put(shoot / "e.jpg", faces=face((0, 0, 0, 1)))
    do(session, Action())
    assert shown(session)[2] == (None, [("e.jpg#0", False)])
    assert session.rows[2].likeness == -1

    # while an action runs, no search starts or ends
    perform = session.start(Action())
    assert session.search(str(image)) is None and session.search(None) is None
    session.show(perform())

    # ended: the rows of people again, the first one selected
    do(session, session.search(None))
    assert session.likeness == {} and session.position == 0
    assert session.rows == sessions.rows(query.people([str(shoot)]))
    assert [row.name for row in session.rows] == ["Alice", "Carol", None]

    # pixels, as the clipboard holds them, are searched for as a file is, and
    # a search that is on gives way to the next one
    do(session, session.search(str(image)))
    assert session.rows[0].name == "Carol"
    session.choose(1)
    do(session, session.search(np.asarray(halves(BLACK, RED))))
    assert session.rows[0].name == "Alice" and session.position == 0
    assert session.rows[0].likeness == pytest.approx(1)


def test_failing_face_search(shoot: Path, tmp_path: Path) -> None:
    session = opened(shoot)
    do(session, session.search(str(jpeg(tmp_path / "selfie.jpg", halves(RED, BLACK)))))
    assert shown(session)[0] == (None, RED_GROUP) and session.rows[0].likeness
    # an image without a face: the error is shown, and the search has ended
    do(session, session.search(str(shoot / "d.jpg")))
    assert session.status == "LookupError: no face in the image"
    assert session.likeness == {}
    assert session.rows == sessions.rows(query.people([str(shoot)]))
    do(session, session.search(str(tmp_path / "selfie.jpg")))
    assert session.status == "" and session.likeness
    do(session, session.search(np.asarray(halves(BLACK, BLACK))))  # pixels
    assert session.status == "LookupError: no face in the image"
    assert session.likeness == {}


def test_face_search_makes_no_refresh(
    shoot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = opened(shoot)
    before = shown(session)

    def fail(paths: list[str]) -> Any:
        raise OSError("no store")

    # the listing of a large shoot takes long, and a search does not change it
    monkeypatch.setattr(query, "people", fail)
    image = jpeg(tmp_path / "selfie.jpg", halves(BLACK, BLUE))
    perform = session.start(session.search(str(image)) or Action())
    assert session.show(perform())  # there are new rows to show
    assert session.status == "" and shown(session)[0] == (None, BLUE_GROUP)
    assert session.rows[0].likeness == pytest.approx(1, abs=0.01)
    assert do(session, session.search(None)).listing is None
    assert session.status == "" and shown(session) == before
    # a search that fails has ended, even if the refresh after it fails too
    do(session, session.search(str(image)))
    do(session, session.search(str(shoot / "d.jpg")))
    assert session.status == "LookupError: no face in the image"
    assert session.likeness == {} and shown(session) == before


def session_of_every_action(shoot: Path) -> Session:
    session = opened(shoot)
    choose(session, None, "a.jpg#0")
    every(session)
    do(session, session.enter("Alice"))  # Name, a group
    choose(session, None, "a.jpg#1")
    do(session, session.enter("Bob"))  # Name, some of its faces
    choose(session, "Bob", "b.jpg#0")
    do(session, session.decide(False))  # Confirm
    choose(session, "Alice", "c.jpg#0")
    do(session, session.decide(True))  # Not this person
    session.sift(REJECTED)
    assert ids(session) == ["c.jpg#0"]
    session.sift(ALL)
    choose(session, "Alice", "b.jpg#1")
    do(session, session.forget())  # Forget
    choose(session, None, "c.jpg#1")
    every(session)
    do(session, session.enter("Zed"))
    choose(session, "Zed")
    do(session, session.delete())  # Delete person
    choose(session, "Alice")
    do(session, session.rename("Alicia"))  # Rename
    do(session, session.rename("Bob"))  # onto an existing name
    assert session.row is not None
    do(session, session.view(session.row.faces[0]))
    session.go(session.on(session.row.faces[0].path)[-1])  # a click on the photo
    while faces := session.wanted([]):
        session.crops |= sessions.crops(faces)
    do(session, Action())
    return session


# window criterion 16
def test_photo_directory_is_left_unchanged(run: Run, photos: Path) -> None:
    jpeg(photos / "a.jpg", halves(RED, GREEN))
    jpeg(photos / "b.jpg", halves(GREEN, RED))
    jpeg(photos / "c.jpg", halves(RED, BLUE))
    (photos / "sub").mkdir()
    raw(photos / "sub" / "r.nef", [jpeg_bytes(halves(BLACK, BLUE))])
    jpeg(photos / "sub" / "unscanned.jpg", texture())
    (photos / "notes.txt").write_text("not a photo")
    run(
        "scan",
        photos / "a.jpg",
        photos / "b.jpg",
        photos / "c.jpg",
        photos / "sub/r.nef",
    )
    before = snapshot(photos)
    session = session_of_every_action(photos)
    assert shown(session)[0][0] == "Bob" and len(session.crops) == 7
    assert None not in session.crops.values()
    assert session.status == "1 photos are not scanned"
    do(session, session.search(str(photos / "sub" / "r.nef")))  # a face search
    assert session.status == "1 photos are not scanned"
    assert session.rows[0].name is None and session.rows[0].likeness
    pictures.preview(str(photos / "sub" / "r.nef"))
    pictures.preview(str(photos / "sub" / "unscanned.jpg"))
    assert snapshot(photos) == before


def loaded() -> list[str]:
    """Which of the libraries that the calls must do without are loaded."""
    return sorted({"gi", "torch", "onnxruntime"} & sys.modules.keys())


# window criterion 23
def test_calls_are_made_in_another_process(shoot: Path) -> None:
    query.label("Alice", [f"{shoot / 'a.jpg'}#0"])
    spawn = multiprocessing.get_context("spawn")
    ours, theirs = spawn.Pipe()
    process = spawn.Process(target=sessions.serve, args=(theirs,), daemon=True)
    process.start()
    theirs.close()
    session = Session([str(shoot)])
    outcome = sessions.relay(ours, Action(), session.start(Action()))
    assert session.show(outcome) and outcome.error == ""
    assert shown(session) == shown(opened(shoot))
    action = session.view(session.rows[0].faces[0])
    assert action is not None
    outcome = sessions.relay(ours, action, session.start(action))
    assert not session.show(outcome) and session.running == 0
    assert Path(outcome.value).parent.name == "previews"
    # the process is not this one, and has loaded neither GTK nor the models
    for call, answers in ((os.getpid, [process.pid]), (loaded, [[]])):
        ours.send(call)
        assert ours.recv() in answers
    # once it has died, an action fails: the rows stay, the status line says so
    process.kill()
    for _ in range(2):
        action = Action()
        outcome = sessions.relay(ours, action, session.start(action))
        assert outcome == sessions.Outcome(action, None, None, outcome.error)
        assert outcome.error.startswith("The process that makes the calls has died (")
        assert not session.show(outcome) and session.status == outcome.error
    assert shown(session) == shown(opened(shoot))
    # and it ends by itself when the window's end of the connection is closed
    ours, theirs = spawn.Pipe()
    process = spawn.Process(target=sessions.serve, args=(theirs,), daemon=True)
    process.start()
    theirs.close()
    ours.close()
    process.join(10)
    assert process.exitcode == 0


# window criterion 7
def test_runs_without_pytorch(shoot: Path, cache_home: Path) -> None:
    blocked = ("torch", "transformers", "insightface", "onnxruntime", "gi")
    program = (
        "import json, sys\n"
        f"for name in {blocked}:\n"
        "    sys.modules[name] = None\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import test_window\n"
        "from pathlib import Path\n"
        "from flashback import pictures, query\n"
        "session = test_window.session_of_every_action(Path(sys.argv[1]))\n"
        "faces = [face.id for row in session.rows for face in row.faces]\n"
        "print(json.dumps({\n"
        "    'rows': test_window.shown(session),\n"
        "    'names': [*query.label_counts()],\n"
        "    'crops': pictures.crops(faces),\n"
        "    'preview': pictures.preview(faces[0].rpartition('#')[0]),\n"
        "    'loaded': [name for name in sys.modules if name.endswith(\n"
        "        ('flashback.scan', 'flashback.models', 'flashback_faces.window'))],\n"
        "}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(shoot)],
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["rows"][0][0] == "Bob" and document["names"] == ["Bob"]
    assert len(document["crops"]) == 6 and None not in document["crops"]
    assert all(
        Path(file).parent == cache_home / "crops-512" for file in document["crops"]
    )
    assert Path(document["preview"]).parent == cache_home / "previews"
    assert document["loaded"] == []
    # the check has teeth: what needs PyTorch does fail
    result = subprocess.run(
        [sys.executable, "-c", program.replace("pictures, query", "scan"), str(shoot)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "ModuleNotFoundError" in result.stderr


# window criterion 8
def test_runs_without_gtk(
    run: Run, shoot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # nothing imported so far has loaded it; from here on, loading it fails
    assert "gi" not in sys.modules
    monkeypatch.setitem(sys.modules, "gi", None)
    with pytest.raises(ImportError):
        import gi  # noqa: F401
    target = f"{shoot / 'a.jpg'}#0"
    for argv in (
        ["scan", "--device", "cpu", shoot],
        ["info", shoot],
        ["clusters", shoot],
        ["clusters", "--cut", 0.5, shoot],
        ["bursts", shoot],
        ["search", "red", shoot],
        ["label", "Alice", target],
        ["label", "--not", "Alice", f"{shoot / 'b.jpg'}#1"],
        ["people", shoot],
        ["rename", "Alice", "Bob"],
        ["unlabel", target],
    ):
        run(*argv)
    session = session_of_every_action(shoot)
    assert shown(session)[0][0] == "Bob"
    do(session, session.search(str(shoot / "c.jpg")))
    assert session.status == "" and session.rows[0].likeness
    # and neither package imports the widgets
    assert "flashback_faces.window" not in sys.modules
