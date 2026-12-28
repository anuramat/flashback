"""What the window shows and which calls its actions make; no GTK here."""

from collections.abc import Callable, Iterable
from contextlib import suppress
from functools import partial
from itertools import chain, islice
from multiprocessing.connection import Connection
from typing import Any, NamedTuple

import numpy as np

from flashback import pictures, query

BATCH = 4  # faces per crops call: few, so that crops show as they are made


# what the grid shows of a person
ALL, CONFIRMED, SUGGESTED, REJECTED, ELSEWHERE = FILTERS = (
    "All",  # the suggested and the confirmed
    "Confirmed",
    "Suggested",
    "Rejected",
    "Elsewhere",  # confirmed, on photos that are gone or not in the set
)


class Face(NamedTuple):
    id: str  # as `flashback.faces.locate` takes it
    path: str  # empty: its photo is gone or not in the set
    box: list[float]
    name: str | None  # None: in a group
    labelled: bool  # the name comes from a label on the face, not from a likeness
    similarity: float | None  # of a suggested face to the nearest labelled one
    rejected: list[str]  # the names it is labelled as not being

    @property
    def caption(self) -> str:
        """Its name, with a question mark if that is only suggested."""
        return f"{self.name}{'' if self.labelled else '?'}" * (self.name is not None)

    @property
    def details(self) -> str:
        """What is known of it besides the name, for a tooltip."""
        name = self.caption
        if self.similarity is not None:
            name += f", similarity {self.similarity:.2f}"
        rejected = "not " + ", ".join(self.rejected) if self.rejected else ""
        path = self.path or "Its photo is deleted, or not among these"
        return "\n".join(filter(None, (name, rejected, path)))


class Row(NamedTuple):
    name: str | None  # of a person; None for a group
    # of the group, or those the person is the name of: the suggested first,
    # the most similar of them first
    faces: list[Face]
    rejected: list[Face]  # labelled as not being the person
    elsewhere: list[Face]  # labelled as being the person, on no photo of the set
    likeness: float | None = None  # of its most alike face, during a face search

    @property
    def caption(self) -> str:
        lines = [f"{len(self.faces)} face" + "s" * (len(self.faces) != 1)]
        if self.name is not None:
            suggested = sum(not face.labelled for face in self.faces)
            lines[0] += f", {suggested} suggested" * bool(suggested)
            lines += [f"{len(self.rejected)} rejected"] * bool(self.rejected)
            lines.insert(0, self.name)
        if self.likeness is not None:
            lines.append(f"likeness {self.likeness:.2f}")
        return "\n".join(lines)

    @property
    def face(self) -> Face | None:
        """The face the sidebar shows; none of a person without a face in the set."""
        confirmed = [face for face in self.faces if face.labelled]
        shown = confirmed or self.faces or self.rejected or self.elsewhere
        return next(iter(shown), None)

    def shown(self, filter: str) -> list[Face]:
        """The faces the grid shows; those of a group are all of one kind."""
        if self.name is None or filter == ALL:
            return self.faces
        if filter == REJECTED:
            return self.rejected
        if filter == ELSEWHERE:
            return self.elsewhere
        return [face for face in self.faces if face.labelled == (filter == CONFIRMED)]


class Action(NamedTuple):
    """What a worker thread is to do."""

    call: Callable[[], Any] | None = None  # None: only the listing is refreshed
    question: str = ""  # to be confirmed before anything is done
    renamed: str | None = None  # the name the call gives the selected person
    refresh: bool = True  # False: the listing is refreshed only if the call fails
    # The call returns the likeness of the faces, or none of it: the rows
    # already listed are put in order.
    search: bool = False


class Outcome(NamedTuple):
    """What a worker thread hands back."""

    action: Action
    value: Any  # of the call
    # what query.listing returns, if refreshed
    listing: tuple[dict[str, Any], dict[str, int], dict[str, list[str]]] | None
    error: str  # of the call or else of the refresh, if one failed


def identity(entry: dict[str, Any]) -> str:
    return f"{entry['path']}#{entry['face']}"


def rows(
    listing: dict[str, Any],
    names: Iterable[str] = (),
    likeness: dict[str, float] | None = None,
    elsewhere: dict[str, list[str]] | None = None,
) -> list[Row]:
    """The people of a listing, its groups, then the other names, without a face in it.

    With a likeness, the most alike first. A face without one, scanned since the
    search, is the least alike, and so is a row without a face.
    """
    found = [
        (person["name"], person["faces"], person["rejected"])
        for person in listing["named"]
    ]
    found += [(None, group, []) for group in listing["unnamed"]]
    faces = {  # every face of the listing, as resolved
        identity(entry): Face(
            identity(entry),
            entry["path"],
            entry["box"],
            name,
            entry.get("labelled", False),
            entry.get("similarity"),
            entry["rejected"],
        )
        for name, entries, _ in found
        for entry in entries
    }
    others = {  # name -> its faces that the listing lacks
        name: [Face(face, "", [], name, True, None, []) for face in labelled]
        for name, labelled in (elsewhere or {}).items()
    }
    shown = [
        Row(
            name,
            sorted(
                (faces[identity(entry)] for entry in entries),
                key=lambda face: (face.labelled, -(face.similarity or 0)),
            ),
            [faces[identity(entry)] for entry in rejected],
            others.get(name, []),
        )
        for name, entries, rejected in found
    ]
    listed = people(shown)
    shown += [
        Row(name, [], [], others.get(name, [])) for name in names if name not in listed
    ]
    if not likeness:
        return shown

    def alike(row: Row) -> float:
        return max((likeness.get(face.id, -1.0) for face in row.faces), default=-1.0)

    ranked = sorted(shown, key=alike, reverse=True)
    return [row._replace(likeness=alike(row) if row.faces else None) for row in ranked]


def people(shown: list[Row]) -> list[str]:
    return [row.name for row in shown if row.name is not None]


def attempt(call: Callable[[], Any]) -> tuple[Any, str]:
    """What a call into flashback returns, and its error if it failed."""
    try:
        return call(), ""
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def perform(paths: list[str], action: Action) -> Outcome:
    """Makes the call of an action, then refreshes the listing."""
    value, error = attempt(action.call) if action.call else (None, "")
    listing = None
    if action.refresh or error:
        listing, failure = attempt(partial(query.listing, paths))
        error = error or failure
    return Outcome(action, value, listing, error)


def serve(calls: Connection) -> None:
    """A process of its own: makes the calls it is sent, sends back what they return.

    It ends when the other end of the connection does.
    """
    with suppress(EOFError, OSError):
        while True:
            calls.send(calls.recv()())


def relay(calls: Connection, action: Action, perform: Callable[[], Outcome]) -> Outcome:
    """Has the process at the other end perform an action; it fails if that has died."""
    outcome, error = attempt(lambda: (calls.send(perform), calls.recv())[1])
    died = f"The process that makes the calls has died ({error})"
    return outcome or Outcome(action, None, None, died)


def crops(faces: list[str]) -> dict[str, str | None]:
    """The crop of each face; a call that fails has made none."""
    files = attempt(partial(pictures.crops, faces))[0] or [None] * len(faces)
    return dict(zip(faces, files, strict=True))


class Session:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        # the last result of people
        self.listing: dict[str, Any] = {"named": [], "unnamed": [], "unscanned": []}
        self.counts: dict[str, int] = {}  # name -> how many labels it has, anywhere
        # name -> its labelled faces on no photo of the set
        self.elsewhere: dict[str, list[str]] = {}
        self.rows: list[Row] = []
        self.unscanned = 0
        self.error = ""  # of the last action, if it failed
        self.position = 0  # of the selected row
        self.filter = ALL  # what the grid shows of a person
        self.selected: list[Face] = []  # in the grid
        # face -> the file of its crop, None if it cannot be made
        self.crops: dict[str, str | None] = {}
        # face -> its similarity to the face searched for; empty when none is
        self.likeness: dict[str, float] = {}
        self.running = 0  # actions started and not shown yet

    @property
    def row(self) -> Row | None:
        return self.rows[self.position] if self.rows else None

    @property
    def status(self) -> str:
        unscanned = f"{self.unscanned} photos are not scanned" * bool(self.unscanned)
        return " -- ".join(filter(None, (unscanned, self.error)))

    @property
    def notice(self) -> str:
        """What stands in place of the grid while there is no row."""
        if self.running:
            return "Loading faces..."
        return "" if self.error else "No faces in these photos"

    @property
    def shown(self) -> list[Face]:
        """The faces of the grid."""
        return self.row.shown(self.filter) if self.row else []

    def choose(self, position: int) -> None:
        """Selects a row."""
        self.position, self.selected = position, []

    def sift(self, filter: str) -> None:
        """Chooses what the grid shows of a person."""
        self.filter, self.selected = filter, []

    def select(self, positions: Iterable[int]) -> None:
        """Selects faces of the grid."""
        self.selected = [self.shown[i] for i in positions]

    def go(self, face: Face) -> None:
        """Selects a face in the row that lists it, with a filter that shows it."""
        position = next(at for at, row in enumerate(self.rows) if face in row.faces)
        self.position, self.filter, self.selected = position, ALL, [face]

    def on(self, path: str) -> list[Face]:
        """The faces of a photo."""
        return [face for row in self.rows for face in row.faces if face.path == path]

    def enter(self, text: str) -> Action | None:
        """Name: the selected faces are NAME."""
        name = text.strip()
        if not name or not self.selected or self.running:
            return None
        return Action(partial(query.label, name, [face.id for face in self.selected]))

    def rename(self, text: str) -> Action | None:
        """Rename: the selected person is NAME from now on."""
        name, row = text.strip(), self.row
        if not name or not row or row.name in (None, name) or self.running:
            return None
        merge = f"Merge {row.name} into {name}?" * (name in self.counts)
        return Action(partial(query.rename, row.name, name), merge, name)

    def delete(self) -> Action | None:
        """Delete person: every label of the selected person goes."""
        row = self.row
        if not row or row.name is None or self.running:
            return None
        count = self.counts.get(row.name, 0)
        question = (
            f"Delete {row.name}? That removes {count} label{'s' * (count != 1)},"
            " those outside these photos too."
        )
        return Action(partial(query.delete, row.name), question)

    def decide(self, negative: bool) -> Action | None:
        """Confirm or Not this person: the selected faces are, or are not, PERSON."""
        row = self.row
        if not self.selected or not row or row.name is None or self.running:
            return None
        faces = [face.id for face in self.selected]
        return Action(partial(query.label, row.name, faces, negative))

    def forget(self) -> Action | None:
        """Forget: the labels of the selected faces go.

        On a person's row, only those about that person.
        """
        row = self.row
        if not self.selected or not row or self.running:
            return None
        faces = [face.id for face in self.selected]
        return Action(partial(query.unlabel, faces, row.name))

    def search(self, image: str | np.ndarray | None) -> Action | None:
        """Face search for the largest face of an image; without one, its end.

        The image is a file or RGB pixels.
        """
        if self.running:
            return None
        call = dict if image is None else partial(query.likeness, image, self.paths)
        return Action(call, refresh=False, search=True)

    def view(self, face: Face) -> Action | None:
        """The file to show the photo of a face from, if its photo is in the set."""
        if not face.path:
            return None
        return Action(partial(pictures.preview, face.path), refresh=False)

    def start(self, action: Action) -> Callable[[], Outcome]:
        """Begins an action; a worker thread makes the returned call."""
        self.running += 1
        return partial(perform, self.paths, action)

    def show(self, outcome: Outcome) -> bool:
        """Ends an action: takes in what the worker thread handed back.

        Tells whether there are new rows to show.
        """
        self.running -= 1
        self.error = outcome.error
        if outcome.action.search:
            self.likeness = outcome.value or {}
        if outcome.listing:
            self.listing, self.counts, self.elsewhere = outcome.listing
        elif not outcome.action.search:
            return False
        new = rows(self.listing, self.counts, self.likeness, self.elsewhere)
        old = self.row
        if outcome.action.search:
            position = 0
        elif old and old.name is None:
            # the group at the same position among the groups, or the last one;
            # the last row if there is no group
            ahead = sum(row.name is None for row in self.rows[: self.position])
            groups = [at for at, row in enumerate(new) if row.name is None]
            position = (groups[ahead:] or groups[-1:] or [len(new) - 1])[0]
        else:
            # the person of the same name, or the row at the same position
            name = outcome.action.renamed or (old and old.name)
            names = [row.name for row in new]
            position = names.index(name) if name in people(new) else self.position
        self.rows, self.unscanned = new, len(self.listing["unscanned"])
        self.choose(max(min(position, len(new) - 1), 0))
        # what could not be made is asked for again
        self.crops = {face: file for face, file in self.crops.items() if file}
        return True

    def wanted(self, visible: Iterable[str]) -> list[str]:
        """The faces to make the next crops of, the most urgent first."""
        order = chain(
            visible,
            (face.id for face in self.shown),
            (row.face.id for row in self.rows if row.face),
            (face.id for row in self.rows for face in row.faces),
        )
        missing = (face for face in dict.fromkeys(order) if face not in self.crops)
        return list(islice(missing, BATCH))
