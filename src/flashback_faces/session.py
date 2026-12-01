"""What the window shows and which calls its actions make; no GTK here."""

from collections.abc import Callable, Iterable
from functools import partial
from itertools import chain, islice
from typing import Any, NamedTuple

from flashback import pictures, query

BATCH = 4  # faces per crops call: few, so that crops show as they are made


class Face(NamedTuple):
    id: str  # PATH#INDEX
    path: str
    box: list[float]
    labelled: bool


class Row(NamedTuple):
    name: str | None  # of a person; None for a group
    faces: list[Face]  # as the grid shows them

    @property
    def caption(self) -> str:
        count = f"{len(self.faces)} face" + "s" * (len(self.faces) != 1)
        if self.name is None:
            return count
        suggested = sum(not face.labelled for face in self.faces)
        return f"{self.name}\n{count}" + (f", {suggested} suggested" * bool(suggested))

    @property
    def face(self) -> Face:
        """The face the sidebar shows."""
        return next((face for face in self.faces if face.labelled), self.faces[0])


class Action(NamedTuple):
    """What a worker thread is to do."""

    call: Callable[[], Any] | None = None  # None: only the listing is refreshed
    question: str = ""  # to be confirmed before anything is done
    renamed: str | None = None  # the name the call gives the selected person
    refresh: bool = True  # False: the listing is refreshed only if the call fails


class Outcome(NamedTuple):
    """What a worker thread hands back."""

    action: Action
    value: Any  # of the call
    listing: tuple[dict[str, Any], list[str]] | None  # people and names, if refreshed
    error: str  # of the call or else of the refresh, if one failed


def rows(listing: dict[str, Any]) -> list[Row]:
    """The people of a listing, then its groups."""
    found = [(person["name"], person["faces"]) for person in listing["named"]]
    found += [(None, group) for group in listing["unnamed"]]
    return [
        Row(
            name,
            sorted(  # the suggested faces first
                (
                    Face(
                        f"{face['path']}#{face['face']}",
                        face["path"],
                        face["box"],
                        face.get("labelled", False),
                    )
                    for face in faces
                ),
                key=lambda face: face.labelled,
            ),
        )
        for name, faces in found
    ]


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
        listing, failure = attempt(lambda: (query.people(paths), query.names()))
        error = error or failure
    return Outcome(action, value, listing, error)


def crops(faces: list[str]) -> dict[str, str | None]:
    """The crop of each face; a call that fails has made none."""
    files = attempt(partial(pictures.crops, faces))[0] or [None] * len(faces)
    return dict(zip(faces, files, strict=True))


class Session:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.rows: list[Row] = []
        self.names: list[str] = []
        self.unscanned = 0
        self.error = ""  # of the last action, if it failed
        self.position = 0  # of the selected row
        self.selected: list[Face] = []  # in the grid
        # face -> the file of its crop, None if it cannot be made
        self.crops: dict[str, str | None] = {}
        self.running = 0  # actions started and not shown yet

    @property
    def row(self) -> Row | None:
        return self.rows[self.position] if self.rows else None

    @property
    def status(self) -> str:
        unscanned = f"{self.unscanned} photos are not scanned" * bool(self.unscanned)
        return " -- ".join(filter(None, (unscanned, self.error)))

    def choose(self, position: int) -> None:
        """Selects a row."""
        self.position, self.selected = position, []

    def select(self, positions: Iterable[int]) -> None:
        """Selects faces of the grid."""
        self.selected = [self.rows[self.position].faces[i] for i in positions]

    def enter(self, text: str) -> Action | None:
        """Name or Rename, whichever the name entry stands for."""
        name, row = text.strip(), self.row
        if not name or not row or self.running:
            return None
        if self.selected or row.name is None:
            faces = [face.id for face in self.selected or row.faces]
            return Action(partial(query.label, name, faces))
        if name == row.name:
            return None
        merge = f"Merge {row.name} into {name}?" * (name in self.names)
        return Action(partial(query.rename, row.name, name), merge, name)

    def decide(self, negative: bool) -> Action | None:
        """Confirm or Not this person: the selected faces are, or are not, PERSON."""
        row = self.row
        if not self.selected or not row or row.name is None or self.running:
            return None
        faces = [face.id for face in self.selected]
        return Action(partial(query.label, row.name, faces, negative))

    def forget(self) -> Action | None:
        if not self.selected or self.running:
            return None
        return Action(partial(query.unlabel, [face.id for face in self.selected]))

    def view(self, face: Face) -> Action:
        """The file to show the photo of a face from."""
        return Action(partial(pictures.preview, face.path), refresh=False)

    def start(self, action: Action) -> Callable[[], Outcome]:
        """Begins an action; a worker thread makes the returned call."""
        self.running += 1
        return partial(perform, self.paths, action)

    def show(self, outcome: Outcome) -> None:
        """Ends an action: takes in what the worker thread handed back."""
        self.running -= 1
        self.error = outcome.error
        if not outcome.listing:
            return
        listing, self.names = outcome.listing
        new, old = rows(listing), self.row
        if old and old.name is None:
            # the group at the same position among the groups, or the last row
            position = self.position - len(people(self.rows)) + len(people(new))
        else:
            # the person of the same name, or the row at the same position
            name = outcome.action.renamed or (old and old.name)
            position = people(new).index(name) if name in people(new) else self.position
        self.rows, self.unscanned = new, len(listing["unscanned"])
        self.choose(max(min(position, len(new) - 1), 0))
        # what could not be made is asked for again
        self.crops = {face: file for face, file in self.crops.items() if file}

    def wanted(self, visible: Iterable[str]) -> list[str]:
        """The faces to make the next crops of, the most urgent first."""
        order = chain(
            visible,
            (face.id for row in self.rows[self.position :][:1] for face in row.faces),
            (row.face.id for row in self.rows),
            (face.id for row in self.rows for face in row.faces),
        )
        missing = (face for face in dict.fromkeys(order) if face not in self.crops)
        return list(islice(missing, BATCH))
