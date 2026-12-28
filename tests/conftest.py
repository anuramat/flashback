"""Shared fixtures: a temporary store, fake models and generated photos.

The fake models make a person a colour: the embedding of an image is its mean
colour, and each half of an image that is not dark is a face whose embedding is
the mean colour of that half. The picture of a label shows one face, whose
embedding is the colour in its middle.
"""

import io
import json
import os
import sqlite3
import struct
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from flashback import cli, faces, pictures, store

RED, GREEN, BLUE, GREY, BLACK = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (128, 128, 128),
    (0, 0, 0),
)
COLOURS = {"red": RED, "green": GREEN, "blue": BLUE}
SIZE = (256, 192)
LANDMARKS = np.random.default_rng(0).random((106, 2), np.float32)
# facing the camera: the nose tip is midway between the cheeks
LANDMARKS[faces.CHEEKS[0]], LANDMARKS[faces.CHEEKS[1]] = (0, 0.5), (1, 0.5)
LANDMARKS[faces.NOSE_TIP] = 0.5
# The tables of darktable 5.6.2 that the darktable command uses, as that version
# creates them; images has many more columns.
DARKTABLE = {
    "library.db": """
        CREATE TABLE film_rolls (id INTEGER PRIMARY KEY, access_timestamp INTEGER,
            folder VARCHAR(1024) NOT NULL);
        CREATE TABLE images (id INTEGER PRIMARY KEY AUTOINCREMENT, group_id INTEGER,
            film_id INTEGER, filename VARCHAR, version INTEGER,
            FOREIGN KEY(film_id) REFERENCES film_rolls(id)
                ON DELETE CASCADE ON UPDATE CASCADE);
        CREATE TABLE tagged_images (imgid INTEGER, tagid INTEGER, position INTEGER,
            PRIMARY KEY (imgid, tagid),
            FOREIGN KEY(imgid) REFERENCES images(id)
                ON UPDATE CASCADE ON DELETE CASCADE);
        CREATE INDEX tagged_images_tagid_index ON tagged_images (tagid);
        CREATE INDEX tagged_images_position_index ON tagged_images (position);
    """,
    "data.db": """
        CREATE TABLE tags (id INTEGER PRIMARY KEY, name VARCHAR, synonyms VARCHAR,
            flags INTEGER);
        CREATE UNIQUE INDEX tags_name_idx ON tags (name);
    """,
}


def unit(vector: Any) -> np.ndarray:
    vector = np.asarray(vector, np.float32)
    return vector / np.linalg.norm(vector)


def angle(degrees: float) -> np.ndarray:
    """A unit vector; the cosine similarity of two is the cosine of their angle."""
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


def embed_image(image: Image.Image, device: str) -> np.ndarray:
    return unit(np.asarray(image).reshape(-1, 3).mean(axis=0) + 1)


def embed_text(text: str, device: str) -> np.ndarray:
    return unit(np.array(COLOURS[text]) + 1)


def detect_faces(rgb: np.ndarray) -> list[Any]:
    print("libraries print to stdout")
    height, width = rgb.shape[:2]
    found = []
    boxes = [(0, 0, width // 2, height), (width // 2, 0, width, height)]
    if height == width == 3 * pictures.CROP_SIDE:  # with the border that scan adds
        middle = width // 2
        boxes = [(middle - 9, middle - 9, middle + 9, middle + 9)]
    for x1, y1, x2, y2 in boxes:
        colour = rgb[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)
        if colour.max() > 64:
            embedding = np.zeros(512, np.float32)
            embedding[:3] = unit(colour)
            box = np.array([x1, y1, x2, y2], np.float32)
            found.append(
                SimpleNamespace(
                    bbox=box,
                    det_score=0.9,
                    landmark_2d_106=box[:2] + LANDMARKS * (box[2:] - box[:2]),
                    normed_embedding=embedding,
                )
            )
    return found


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The store, outside the photo directory."""
    monkeypatch.setenv("FLASHBACK_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture(autouse=True)
def fake_models(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if "slow" not in request.keywords:
        from flashback import models

        monkeypatch.setattr(models, "thumbnail", lambda image: image)
        monkeypatch.setattr(models, "embed_image", embed_image)
        monkeypatch.setattr(models, "embed_text", embed_text)
        monkeypatch.setattr(models, "detect_faces", detect_faces)
        monkeypatch.setattr(models, "default_device", lambda: "cpu")


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    """The photo directory."""
    path = tmp_path / "photos"
    path.mkdir()
    return path


@pytest.fixture(autouse=True)
def cache_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where crops and previews go, outside the photo directory."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache" / "flashback"


@pytest.fixture(autouse=True)
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """darktable's configuration directory, outside the photo directory.

    Its library is empty. Every test has it, so that none finds the real one.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    path = tmp_path / "config" / "darktable"
    path.mkdir(parents=True)
    for name, schema in DARKTABLE.items():
        with closing(sqlite3.connect(path / name)) as db:
            db.executescript(schema)
    return path


def imported(config: Path, *paths: Path) -> list[int]:
    """Adds photos to darktable's library, a film roll per folder; their image ids."""
    with closing(sqlite3.connect(config / "library.db")) as db, db:
        ids = []
        for path in paths:
            folder = (str(path.parent),)
            roll = db.execute("SELECT id FROM film_rolls WHERE folder = ?", folder)
            (film,) = roll.fetchone() or (
                db.execute(
                    "INSERT INTO film_rolls (folder) VALUES (?)", folder
                ).lastrowid,
            )
            image = db.execute(
                "INSERT INTO images (film_id, filename, version) VALUES (?, ?, 0)",
                (film, path.name),
            )
            ids.append(image.lastrowid)
        return ids


Run = Callable[..., Any]


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> Run:
    """Runs the CLI in process and returns the JSON document it printed."""

    def run(*argv: Any, status: int = 0, stdin: str = "") -> Any:
        monkeypatch.setattr(sys, "argv", ["flashback", *map(str, argv)])
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        with pytest.raises(SystemExit) as exit:
            cli.main()
        assert exit.value.code == status
        return json.loads(capsys.readouterr().out)

    return run


Hosts = Callable[..., Any]


@pytest.fixture
def on(run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Hosts:
    """Runs the CLI as `run` does, on a host: each has a store and a cache of its own.

    Without a command it only makes that host the current one. `ssh` is a script
    that runs the command on the host that it is given.
    """
    script = tmp_path / "bin" / "ssh"
    script.parent.mkdir()
    script.write_text(
        "#!/bin/sh\n"
        "shift\n"  # -C
        "[ $1 != unreachable ] || exit 255\n"
        f"export FLASHBACK_HOME={tmp_path}/$1/home XDG_CACHE_HOME={tmp_path}/$1/cache\n"
        'exec sh -c "$2"\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(script.parent), prepend=os.pathsep)

    def on(host: str, *argv: Any) -> Any:
        monkeypatch.setenv("FLASHBACK_HOME", str(tmp_path / host / "home"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / host / "cache"))
        return run(*argv) if argv else None

    return on


def halves(left: tuple[int, int, int], right: tuple[int, int, int]) -> Image.Image:
    """An image whose halves the fake detector sees as the faces of two people."""
    image = Image.new("RGB", SIZE, left)
    image.paste(right, (SIZE[0] // 2, 0, SIZE[0], SIZE[1]))
    return image


def texture(seed: int = 0) -> Image.Image:
    """Mid-grey noise: sharp, and neither clipped nor dark."""
    noise = np.random.default_rng(seed).integers(
        64, 192, (SIZE[1], SIZE[0], 1), np.uint8
    )
    return Image.fromarray(noise.repeat(3, axis=2))


def exif(
    time: str | None = None,
    subsecond: str | None = None,
    serial: str | None = "1",
    model: str = "Cam",
    orientation: int | None = None,
) -> Image.Exif:
    tags = Image.Exif()
    tags[0x010F], tags[0x0110] = "ACME", model
    if orientation:
        tags[0x0112] = orientation
    ifd = tags.get_ifd(0x8769)
    for tag, value in ((0x9003, time), (0x9291, subsecond), (0xA431, serial)):
        if value:
            ifd[tag] = value
    return tags


def jpeg(path: Path, image: Image.Image | None = None, **tags: Any) -> Path:
    (image or texture()).save(path, quality=95, exif=exif(**tags))
    return path


def jpeg_bytes(image: Image.Image, **options: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", **options)
    return buffer.getvalue()


def raw(path: Path, previews: list[bytes], orientation: int = 1) -> Path:
    """A minimal TIFF-based RAW file: no sensor data, JPEG previews in SubIFDs."""

    def ifd(entries: list[tuple[int, int, int, int]]) -> bytes:
        packed = b"".join(struct.pack("<HHII", *entry) for entry in entries)
        return struct.pack("<H", len(entries)) + packed + struct.pack("<I", 0)

    make = b"ACME\0"
    main_size, sub_size = 2 + 4 * 12 + 4, 2 + 3 * 12 + 4
    make_at = 8 + main_size
    subs_at = make_at + len(make)
    first_sub = subs_at + 4 * len(previews)
    data_at = first_sub + sub_size * len(previews)
    subs, data = b"", b""
    for preview in previews:
        # Compression = old-style JPEG, JPEGInterchangeFormat, ...Length
        subs += ifd(
            [
                (259, 3, 1, 6),
                (513, 4, 1, data_at + len(data)),
                (514, 4, 1, len(preview)),
            ]
        )
        data += preview
    sub_offsets = [first_sub + sub_size * i for i in range(len(previews))]
    main = ifd(
        [
            (271, 2, len(make), make_at),
            (272, 2, 4, int.from_bytes(b"Cam\0", "little")),
            (274, 3, 1, orientation),
            # SubIFDs: one offset is stored inline, several behind a pointer
            (330, 4, len(previews), subs_at if len(previews) > 1 else first_sub),
        ]
    )
    path.write_bytes(
        b"II*\0"
        + struct.pack("<I", 8)
        + main
        + make
        + struct.pack(f"<{len(previews)}I", *sub_offsets)
        + subs
        + data
    )
    return path


def put(path: Path, **outputs: Any) -> Path:
    """A photo that was never decoded: unique bytes, outputs written to the store."""
    path.write_bytes(path.name.encode())
    db = store.cache()
    for name, value in outputs.items():
        store.save(db, store.fingerprint(str(path)), name, value)
    db.commit()
    return path


def face(
    embedding: Any,
    box: tuple[float, float, float, float] = (0.4, 0.2, 0.6, 0.5),
    focus: float = 100,
    landmarks: np.ndarray = LANDMARKS,
) -> np.ndarray:
    """One stored face; concatenate several for a photo."""
    stored = np.zeros(1, store.FACE)
    stored["box"], stored["confidence"], stored["focus"] = box, 0.9, focus
    stored["landmarks"] = landmarks
    stored["embedding"][0, : len(embedding)] = embedding
    return stored


def label_pictures(home: Path) -> list[Any]:
    """The picture of every stored label."""
    rows = sqlite3.connect(home / "state.db").execute("SELECT picture FROM label")
    return [picture for (picture,) in rows]


def snapshot(directory: Path) -> dict[str, tuple[bytes, int]]:
    """Listing and contents of a directory tree."""
    return {
        str(path.relative_to(directory)): (
            path.read_bytes() if path.is_file() else b"",
            path.stat().st_mtime_ns,
        )
        for path in sorted(directory.rglob("*"))
    }
