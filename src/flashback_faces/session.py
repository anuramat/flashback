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
    likeness: float | None = None  # of its most alike face, during a face search

    @property
    def caption(self) -> str:
        lines = [f"{len(self.faces)} face" + "s" * (len(self.faces) != 1)]
        if self.name is not None:
            suggested = sum(not face.labelled for face in self.faces)
            lines[0] += f", {suggested} suggested" * bool(suggested)
            lines.insert(0, self.name)
        if self.likeness is not None:
            lines.append(f"likeness {self.likeness:.2f}")
        return "\n".join(lines)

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
    # The call returns the likeness of the faces, or none of it: the rows
    # already listed are put in order.
    search: bool = False


class Outcome(NamedTuple):
    """What a worker thread hands back."""

    action: Action
    value: Any  # of the call
    listing: tuple[dict[str, Any], list[str]] | None  # people and names, if refreshed
    error: str  # of the call or else of the refresh, if one failed


def rows(
    listing: dict[str, Any], likeness: dict[str, float] | None = None
) -> list[Row]:
    """The people of a listing, then its groups; with a likeness, the most alike first.

    A face without a likeness, scanned since the search, is the least alike.
    """
    found = [(person["name"], person["faces"]) for person in listing["named"]]
    found += [(None, group) for group in listing["unnamed"]]
    shown = [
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
    if not likeness:
        return shown

    def alike(row: Row) -> float:
        return max(likeness.get(face.id, -1.0) for face in row.faces)

    ranked = sorted(shown, key=alike, reverse=True)
    return [row._replace(likeness=alike(row)) for row in ranked]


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
        # the last result of people
        self.listing: dict[str, Any] = {"named": [], "unnamed": [], "unscanned": []}
        self.rows: list[Row] = []
        self.names: list[str] = []
        self.unscanned = 0
        self.error = ""  # of the last action, if it failed
        self.position = 0  # of the selected row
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

    def search(self, image: str | None) -> Action | None:
        """Face search for the largest face of an image; without one, its end."""
        if self.running:
            return None
        call = partial(query.likeness, image, self.paths) if image else dict
        return Action(call, refresh=False, search=True)

    def view(self, face: Face) -> Action:
        """The file to show the photo of a face from."""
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
            self.listing, self.names = outcome.listing
        elif not outcome.action.search:
            return False
        new, old = rows(self.listing, self.likeness), self.row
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
            (face.id for row in self.rows[self.position :][:1] for face in row.faces),
            (row.face.id for row in self.rows),
            (face.id for row in self.rows for face in row.faces),
        )
        missing = (face for face in dict.fromkeys(order) if face not in self.crops)
        return list(islice(missing, BATCH))
