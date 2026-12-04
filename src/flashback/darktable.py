"""The names of the people on each photo, as tags in darktable's library."""

import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from flashback import faces, store

PREFIX = "flashback|"  # darktable nests tags at "|"; every tag below is ours
PRIVATE = 2  # darktable's DT_TF_PRIVATE: the tag is left out of exported files
OURS = f"SELECT id FROM data.tags WHERE name GLOB '{PREFIX}*'"
IMAGES = (
    "SELECT images.id, folder || '/' || filename FROM images"
    " JOIN film_rolls ON film_rolls.id = film_id"
)
# as darktable attaches a tag: the high half of position counts the attachments
ATTACH = (
    "INSERT INTO tagged_images (imgid, tagid, position) SELECT ?, id,"
    " (SELECT (IFNULL(MAX(position), 0) & 0xFFFFFFFF00000000) + (1 << 32)"
    " FROM tagged_images) FROM data.tags WHERE name = ?"
)


def library(config: Path) -> sqlite3.Connection:
    """darktable's two databases on one connection: a change to both is atomic."""
    # a running darktable keeps its process id in a lock file, and tags in memory
    lock = config / "library.db.lock"
    if lock.exists() and Path("/proc", lock.read_text().rstrip("\0")).exists():
        raise RuntimeError("darktable is running")
    # mode=rw: a missing database is an error, not a new file
    db = sqlite3.connect(f"file:{config / 'library.db'}?mode=rw", uri=True)
    db.execute("ATTACH ? AS data", (f"file:{config / 'data.db'}?mode=rw",))
    return db


def sync(configdir: str | None = None) -> dict[str, Any]:
    config_home = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    db = library(Path(configdir or Path(config_home) / "darktable"))
    images = defaultdict(list)  # path -> image ids: the versions of a photo
    for image, path in db.execute(IMAGES):
        images[path].append(image)
    scanned, unscanned = store.records(list(filter(os.path.isfile, images)), "faces")
    names = faces.Names()
    tagged = sorted(
        {
            (image, name)
            for (path, _, _), resolved in zip(
                scanned, names.resolve(scanned), strict=True
            )
            for name, *_ in resolved
            if name
            for image in images[path]
        }
    )
    people = Counter(name for _, name in tagged)
    with db:
        db.execute(f"DELETE FROM tagged_images WHERE tagid IN ({OURS})")
        db.execute(f"DELETE FROM data.tags WHERE id IN ({OURS})")
        db.executemany(
            "INSERT INTO data.tags (name, flags) VALUES (?, ?)",
            [(PREFIX + name, PRIVATE) for name in sorted(people)],
        )
        db.executemany(ATTACH, [(image, PREFIX + name) for image, name in tagged])
    return {"tagged": dict(sorted(people.items())), "unscanned": unscanned}
