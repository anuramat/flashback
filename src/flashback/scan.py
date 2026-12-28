"""The scan command: the only code that runs models on photos."""

import io
import sqlite3
import sys
import traceback
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import cached_property
from itertools import chain
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from flashback import models, pictures, store
from flashback.faces import needed
from flashback.pictures import exiftool

GRID = 16
SHAKE_SIDE = 2048  # shake is measured on a picture of about this long side,
SHAKE_SMALLEST = 64  # and on halvings of it down to this short side
# the directions that it is measured along, as the step of a pixel: down, right
DIRECTIONS = (0, 1), (1, 1), (1, 0), (1, -1)
REACH = 3  # how many steps apart the slopes of a picture are compared
WORKERS = 8  # threads loading photos ahead of the models


class Photo(pictures.Photo):
    """A photo being scanned; whatever the producers share is computed once."""

    def __init__(self, path: str, device: str) -> None:
        super().__init__(path)
        self.device = device

    @cached_property
    def thumbnail(self) -> Image.Image:
        return models.thumbnail(self.image)

    # The image statistics are computed on the CPU whatever the device: it
    # is fast enough, and the values do not depend on the GPU.
    @cached_property
    def pixels(self) -> torch.Tensor:
        return torch.tensor(np.asarray(self.image))

    @cached_property
    def luma(self) -> torch.Tensor:
        return self.pixels.float() @ torch.tensor([0.299, 0.587, 0.114])

    @cached_property
    def laplacian(self) -> torch.Tensor:
        luma = self.luma
        return (
            luma[:-2, 1:-1]
            + luma[2:, 1:-1]
            + luma[1:-1, :-2]
            + luma[1:-1, 2:]
            - 4 * luma[1:-1, 1:-1]
        )


def meta(photo: Photo) -> dict[str, Any]:
    tags = photo.tags
    camera = [
        str(tags[tag]) for tag in ("Make", "Model", "SerialNumber") if tag in tags
    ]
    return {
        "time": tags.get("SubSecDateTimeOriginal") or tags.get("DateTimeOriginal"),
        "camera": " / ".join(camera),
        "width": photo.image.width,
        "height": photo.image.height,
    }


def embedding(photo: Photo) -> np.ndarray:
    return models.embed_image(photo.thumbnail, photo.device).astype("<f2")


def focus(photo: Photo) -> float:
    height, width = (side // GRID for side in photo.laplacian.shape)
    tiles = photo.laplacian[: height * GRID, : width * GRID]
    variances = tiles.reshape(GRID, height, GRID, width).var(dim=(1, 3))
    return variances.flatten().topk(GRID * GRID // 10).values.mean().item()


def smear(luma: torch.Tensor, down: int, right: int) -> float:
    """The length in pixels over which the slope along a direction stays alike.

    A sharp edge that the direction crosses has a slope in one place; one that
    is blurred along the direction by some length has it over that length.
    """
    margin = REACH + 1
    height, width = (side - 2 * margin for side in luma.shape)

    def moved(steps: int) -> torch.Tensor:
        top, left = margin + steps * down, margin + steps * right
        return luma[top : top + height, left : left + width]

    slopes = [moved(steps + 1) - moved(steps) for steps in range(REACH + 1)]
    alike = torch.stack([(slopes[0] * slope).mean() for slope in slopes])
    alike = alike / alike[0].clamp(min=1e-9)
    # the area below `alike`, from no step apart to REACH steps apart
    area = (alike.sum() - (alike[0] + alike[-1]) / 2).clamp(min=0)
    return area.item() * (down * down + right * right) ** 0.5


def shake(photo: Photo) -> float:
    pool = torch.nn.functional.avg_pool2d
    luma = photo.luma[None]
    picture = pool(luma, max(1, round(max(luma.shape) / SHAKE_SIDE)))
    found = [0.0]  # of a picture too small to tell
    while min(picture.shape[1:]) >= SHAKE_SMALLEST:
        a, b, c, d = (smear(picture[0], *direction) ** 2 for direction in DIRECTIONS)
        # a blur along one direction is longer along it than across it, and
        # this is by how much, whatever the direction; one to all sides is not
        found.append(((a - c) ** 2 + (b - d) ** 2) ** 0.25)
        picture = pool(picture, 2)
    return max(found)


def exposure(photo: Photo) -> dict[str, float]:
    brightest = photo.pixels.amax(dim=2)
    return {
        "clip_high": (brightest >= 254).count_nonzero().item() / brightest.numel(),
        "clip_low": (brightest <= 1).count_nonzero().item() / brightest.numel(),
        "median": photo.luma.median().item() / 255,
    }


def faces(photo: Photo) -> np.ndarray:
    pixels = photo.pixels.numpy()
    found = models.detect_faces(pixels)
    height, width = pixels.shape[:2]
    size = np.array([width, height, width, height])
    stored = np.zeros(len(found), store.FACE)
    for record, face in zip(stored, found, strict=True):
        x1, y1, x2, y2 = box = np.clip(face.bbox, 0, size)
        record["box"] = box / size
        record["confidence"] = face.det_score
        record["landmarks"] = face.landmark_2d_106
        record["embedding"] = face.normed_embedding
        record["focus"] = photo.laplacian[int(y1) : int(y2), int(x1) : int(x2)].var()
    return stored


PRODUCE: dict[str, Callable[[Photo], Any]] = {
    "meta": meta,
    "embedding": embedding,
    "focus": focus,
    "exposure": exposure,
    "shake": shake,
    "faces": faces,
}


# The producers that run a model on the device, which only the main thread
# does, and what the worker threads have ready for each of them.
INPUTS: dict[str, Callable[[Photo], Any]] = {
    "embedding": lambda photo: photo.thumbnail,
}


def load(
    path: str, device: str, bare: dict[str, list[list[float]]]
) -> tuple[str, Photo, dict[str, Any]]:
    """A photo's fingerprint, the inputs of its models and its other outputs.

    Makes the crops of its faces, and of the boxes in `bare`, by fingerprint.
    """
    fingerprint = store.fingerprint(path)
    with closing(store.cache()) as db:  # connections are not shared by threads
        missing = store.PRODUCERS.keys() - store.load(db, fingerprint).keys()
    photo = Photo(path, device)
    for name in missing & INPUTS.keys():
        INPUTS[name](photo)
    outputs = {name: PRODUCE[name](photo) for name in missing - INPUTS.keys()}
    boxes = [*bare.get(fingerprint, ())]
    if "faces" in outputs:  # while the photo is decoded, for the window and for labels
        boxes += outputs["faces"]["box"].tolist()
    if boxes:
        pictures.save_crops(photo.image, fingerprint, boxes)
    return fingerprint, photo, outputs


def ahead[T](items: Iterable[T], count: int) -> Iterator[T]:
    """The items, each drawn `count` items before it is yielded."""
    drawn: deque[T] = deque()
    for item in items:
        drawn.append(item)
        if len(drawn) > count:
            yield drawn.popleft()
    yield from drawn


def picture_faces(picture: bytes) -> np.ndarray:
    """The faces on the picture of a label.

    It gets a border as wide as itself: of the faces that fill the image they
    are on, the detector misses every third.
    """
    image = Image.open(io.BytesIO(picture)).convert("RGB")
    photo = Photo("", "cpu")
    photo.image = ImageOps.expand(image, image.width)
    return faces(photo)


def scan_pictures(
    db: sqlite3.Connection, state: sqlite3.Connection, pool: ThreadPoolExecutor
) -> None:
    """Computes the faces of the pictures of labels where they are missing."""
    missing = (
        (fingerprint, picture)
        for (picture,) in state.execute(
            "SELECT picture FROM label WHERE picture IS NOT NULL"
        )
        if "faces"
        not in store.load(db, fingerprint := store.digest(io.BytesIO(picture)))
    )
    jobs = ((key, pool.submit(picture_faces, picture)) for key, picture in missing)
    for fingerprint, job in ahead(jobs, WORKERS):
        with db:
            store.save(db, fingerprint, "faces", job.result())


def scan(
    paths: list[str], device: str | None = None, prune: bool = False
) -> dict[str, Any]:
    db, state = store.cache(), store.state()
    device = device or models.default_device()
    sets = [list(filter(store.supported, store.expand([path]))) for path in paths]
    if prune and not all(sets):  # e.g. a drive that is not mounted
        raise LookupError(f"no photos in {paths[sets.index([])]}, so nothing is pruned")
    photos = [*chain(*sets)]
    computed = current = pruned = 0
    seen, failed = set(), []
    # labels without a picture, made before labels had one or when the photo
    # could not be decoded: fingerprint -> boxes
    bare = defaultdict(list)
    for fingerprint, *box in state.execute(
        "SELECT fingerprint, x1, y1, x2, y2 FROM label"
        " WHERE picture IS NULL AND NOT negative"
    ):
        bare[fingerprint].append(box)
    # exiftool dies with the thread that started it, hence not a worker thread
    with exiftool(), ThreadPoolExecutor(WORKERS) as pool:
        jobs = ahead(
            (pool.submit(load, path, device, bare) for path in photos), WORKERS
        )
        for number, (path, job) in enumerate(zip(photos, jobs, strict=True), 1):
            print(f"[{number}/{len(photos)}] {path}", file=sys.stderr)
            try:
                fingerprint, photo, outputs = job.result()
                # read again: an identical copy may have been committed meanwhile
                missing = store.PRODUCERS.keys() - store.load(db, fingerprint).keys()
                for name in missing & INPUTS.keys():
                    outputs[name] = PRODUCE[name](photo)
                with db:  # a photo is committed when done
                    for name in missing:
                        store.save(db, fingerprint, name, outputs[name])
                for box in bare.get(fingerprint, ()):
                    picture = pictures.crop_file(fingerprint, box).read_bytes()
                    with state:
                        state.execute(
                            "UPDATE label SET picture = ? WHERE picture IS NULL"
                            " AND NOT negative AND fingerprint = ?"
                            " AND (x1, y1, x2, y2) = (?, ?, ?, ?)",
                            (picture, fingerprint, *box),
                        )
            except Exception:
                traceback.print_exc()
                failed.append(path)
            else:
                seen.add(fingerprint)
                computed += bool(missing)
                current += not missing
        scan_pictures(db, state, pool)
    if prune:
        # a photo that failed is there, unless it cannot even be read
        kept = seen | {store.fingerprint(path) for path in failed} | needed(db)
        pruned = store.prune(kept)
        pictures.prune(kept)
    return {
        "computed": computed,
        "current": current,
        "failed": len(failed),
        "failed_paths": failed,
        "pruned": pruned,
    }
