"""The scan command: the only code that runs models on photos."""

import sys
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import cached_property
from typing import Any

import numpy as np
import torch
from PIL import Image

from flashback import models, pictures, store
from flashback.pictures import exiftool

GRID = 16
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
    "faces": faces,
}


# The producers that run a model on the device, which only the main thread
# does, and what the worker threads have ready for each of them.
INPUTS: dict[str, Callable[[Photo], Any]] = {
    "embedding": lambda photo: photo.thumbnail,
}


def load(path: str, device: str) -> tuple[str, Photo, dict[str, Any]]:
    """A photo's fingerprint, the inputs of its models and its other outputs."""
    fingerprint = store.fingerprint(path)
    with closing(store.cache()) as db:  # connections are not shared by threads
        missing = store.PRODUCERS.keys() - store.load(db, fingerprint).keys()
    photo = Photo(path, device)
    for name in missing & INPUTS.keys():
        INPUTS[name](photo)
    return (
        fingerprint,
        photo,
        {name: PRODUCE[name](photo) for name in missing - INPUTS.keys()},
    )


def ahead[T](items: Iterable[T], count: int) -> Iterator[T]:
    """The items, each drawn `count` items before it is yielded."""
    drawn: deque[T] = deque()
    for item in items:
        drawn.append(item)
        if len(drawn) > count:
            yield drawn.popleft()
    yield from drawn


def scan(paths: list[str], device: str | None = None) -> dict[str, Any]:
    db = store.cache()
    device = device or models.default_device()
    paths = list(store.expand(paths))
    computed = current = unsupported = 0
    failed = []
    # exiftool dies with the thread that started it, hence not a worker thread
    with exiftool(), ThreadPoolExecutor(WORKERS) as pool:
        jobs = ahead(
            (
                pool.submit(load, path, device) if store.supported(path) else None
                for path in paths
            ),
            WORKERS,
        )
        for number, (path, job) in enumerate(zip(paths, jobs, strict=True), 1):
            print(f"[{number}/{len(paths)}] {path}", file=sys.stderr)
            if job is None:
                unsupported += 1
                continue
            try:
                fingerprint, photo, outputs = job.result()
                # read again: an identical copy may have been committed meanwhile
                missing = store.PRODUCERS.keys() - store.load(db, fingerprint).keys()
                for name in missing & INPUTS.keys():
                    outputs[name] = PRODUCE[name](photo)
                with db:  # a photo is committed when done
                    for name in missing:
                        store.save(db, fingerprint, name, outputs[name])
            except Exception:
                traceback.print_exc()
                failed.append(path)
            else:
                computed += bool(missing)
                current += not missing
    return {
        "computed": computed,
        "current": current,
        "unsupported": unsupported,
        "failed": len(failed),
        "failed_paths": failed,
    }
