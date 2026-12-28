"""The analysed image of a photo, and the pictures a consumer shows of it."""

import base64
import io
import os
import re
import signal
import sys
import tempfile
import threading
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numpy as np
from exiftool import ExifToolHelper
from PIL import Image

from flashback import store
from flashback.faces import locate

TAGS = [
    "-FileType",
    "-SubSecDateTimeOriginal",
    "-DateTimeOriginal",
    "-Make",
    "-Model",
    "-SerialNumber",
    "-Orientation#",
]
# every copy of each (-a), under distinct keys (-G4)
PREVIEWS = ["-a", "-G4", "-JpgFromRaw", "-PreviewImage", "-OtherImage"]
# EXIF orientation -> the transposition that undoes it
ORIENTATIONS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
# the file types decoded as they are; of any other, an embedded preview is
DECODED = {"JPEG", "PNG"}
EXIFTOOL = threading.Lock()  # its process answers one thread at a time
CROP_SIDE = 512  # labels keep crops for good: enough for a later face model too
CROP_SCALE = 1.5  # the side of a crop over the longer side of the face's box
PREVIEW_SIDE = 2048


class ExifTool(ExifToolHelper):
    def run(self) -> None:
        """Starts exiftool with SIGINT blocked.

        A terminal sends its Ctrl-C to exiftool too, and a thread waiting for
        the answer of an exiftool that died would wait forever.
        """
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        super().run()
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


@cache
def exiftool() -> ExifTool:
    return ExifTool(common_args=["-b", "-d", "%Y-%m-%dT%H:%M:%S%3f"])


def read(*arguments: str) -> dict[str, Any]:
    with EXIFTOOL:
        return exiftool().execute_json(*arguments)[0]


class Photo:
    """A photo being decoded."""

    def __init__(self, path: str) -> None:
        self.path = path

    @cached_property
    def tags(self) -> dict[str, Any]:
        return read(*TAGS, self.path)

    @cached_property
    def image(self) -> Image.Image:
        """The analysed image."""
        if self.tags["FileType"] in DECODED:
            source = self.path
        else:
            previews = read(*PREVIEWS, self.path)
            del previews["SourceFile"]
            # binary values arrive as "base64:..."
            largest = max(previews.values(), key=len)
            source = io.BytesIO(base64.b64decode(largest[7:]))
        image = Image.open(source).convert("RGB")
        orientation = ORIENTATIONS.get(self.tags.get("Orientation", 1))
        return image if orientation is None else image.transpose(orientation)


def encoded(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def write(picture: bytes, file: Path) -> None:
    """Under another name first, so that a file under its final name is complete."""
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as partial:
        partial.write(picture)
    os.replace(partial.name, file)


def crop(image: Image.Image, box: list[float]) -> Image.Image:
    """The square around a face; what lies outside the image is black."""
    x1, y1, x2, y2 = np.multiply(box, image.size * 2)
    side = round(CROP_SCALE * max(x2 - x1, y2 - y1))
    left, top = round((x1 + x2 - side) / 2), round((y1 + y2 - side) / 2)
    square = image.crop((left, top, left + side, top + side))
    return square.resize((CROP_SIDE, CROP_SIDE))


def crop_home() -> Path:
    return store.cache_home() / f"crops-{CROP_SIDE}"


def preview_home() -> Path:
    return store.cache_home() / "previews"


def crop_file(fingerprint: str, box: list[float]) -> Path:
    corners = "-".join(str(round(fraction * 10000)) for fraction in box)
    return crop_home() / f"{fingerprint}-{corners}.jpg"


def save_crops(image: Image.Image, fingerprint: str, boxes: list[list[float]]) -> None:
    """Makes the crops of the faces of a photo that are missing."""
    for box in boxes:
        if not (file := crop_file(fingerprint, box)).exists():
            write(encoded(crop(image, box)), file)


def label_picture(fingerprint: str, box: list[float]) -> bytes:
    """The picture that the label of a face holds."""
    found = store.state().execute(
        "SELECT picture FROM label WHERE fingerprint = ?"
        " AND (x1, y1, x2, y2) = (?, ?, ?, ?) AND picture IS NOT NULL",
        (fingerprint, *box),
    )
    return next(found)[0]


def crops(faces: list[str]) -> list[str | None]:
    """A picture of each face, as `locate` takes it: its file, or None if it has none.

    Decoding a photo makes the crops of all its faces.
    """
    cache = store.cache()
    files: list[Path | None] = []
    missing = {}  # path -> fingerprint and boxes of a photo with crops to make
    for face in faces:
        path = face.rpartition("#")[0]
        try:
            fingerprint, box = locate(cache, face)
            file = crop_file(fingerprint, box)
            if not file.exists() and path == fingerprint:  # its photo may be gone
                write(label_picture(fingerprint, box), file)
            elif not file.exists():
                boxes = store.load(cache, fingerprint)["faces"]["box"].tolist()
                missing[path] = fingerprint, boxes
        except Exception as error:
            print(f"{face}: {error!r}", file=sys.stderr)
            files.append(None)
            continue
        files.append(file)
    for path, (fingerprint, boxes) in missing.items():  # each photo is decoded once
        try:
            save_crops(Photo(path).image, fingerprint, boxes)
        except Exception as error:
            print(f"{path}: {error!r}", file=sys.stderr)
    return [str(file) if file and file.exists() else None for file in files]


def preview(path: str) -> str:
    """A file holding the analysed image, scaled down to the side of a preview."""
    file = preview_home() / f"{store.fingerprint(path)}.jpg"
    if not file.exists():
        image = Photo(path).image
        image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
        write(encoded(image), file)
    return str(file)


def prune(kept: set[str]) -> None:
    """Deletes the crops and previews of the photos of every other fingerprint."""
    for file in (*crop_home().glob("*.jpg"), *preview_home().glob("*.jpg")):
        if re.split(r"[-.]", file.name)[0] not in kept:
            file.unlink()
