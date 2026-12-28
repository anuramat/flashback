import os
import shutil
import signal
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    Run,
    angle,
    face,
    halves,
    jpeg,
    jpeg_bytes,
    put,
    raw,
    texture,
)
from PIL import Image

from flashback import pictures, store


def shows(file: str | None, point: tuple[int, int], colour: tuple[int, ...]) -> bool:
    """Whether a picture has about that colour there; JPEG is not exact."""
    assert file is not None
    pixel = np.asarray(Image.open(file).convert("RGB"), int)[point[1], point[0]]
    return bool(np.abs(pixel - colour).max() < 48)


def stamps(files: list[str | None]) -> list[tuple[int, int]]:
    return [(os.stat(file).st_ino, os.stat(file).st_mtime_ns) for file in files if file]


@pytest.fixture
def decoded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The paths of the photos decoded, in order."""
    paths = []

    class Counted(pictures.Photo):
        def __init__(self, path: str) -> None:
            paths.append(path)
            super().__init__(path)

    monkeypatch.setattr(pictures, "Photo", Counted)
    return paths


# window criterion 2
def test_crops_show_the_faces(run: Run, photos: Path, cache_home: Path) -> None:
    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    b = jpeg(photos / "b.jpg", halves(BLUE, BLACK))
    run("scan", photos)
    files = pictures.crops([f"{a}#1", f"{b}#0", f"{a}#0"])
    # one file per face, in order, named after the photo and the box
    fingerprints = [store.fingerprint(str(path)) for path in (a, b, a)]
    boxes = ["5000-0-10000-10000", "0-0-5000-10000", "0-0-5000-10000"]
    assert files == [
        str(cache_home / "crops-512" / f"{fingerprint}-{box}.jpg")
        for fingerprint, box in zip(fingerprints, boxes, strict=True)
    ]
    # nothing is left of the names the files were written under
    assert sorted(os.listdir(cache_home / "crops-512")) == sorted(
        Path(file).name for file in files if file
    )
    for file in files:
        assert file is not None
        with Image.open(file) as image:
            assert (image.format, image.size) == ("JPEG", (512, 512))
    # The square is 1.5 times the longer side of the box, 288 pixels, around
    # its centre: a pixel of the crop is 9/16 pixels of the photo.
    right, blue, left = files
    assert shows(left, (256, 256), RED)  # the centre of the box
    assert shows(left, (480, 256), GREEN)  # the neighbour, 190 pixels into the photo
    for outside in ((8, 256), (256, 8), (256, 504), (8, 8)):
        assert shows(left, outside, BLACK)
    assert shows(right, (256, 256), GREEN)
    assert shows(right, (8, 256), RED)
    for outside in ((504, 256), (256, 8), (256, 504)):
        assert shows(right, outside, BLACK)
    assert shows(blue, (256, 256), BLUE)


# window criterion 2
def test_crop_of_a_rotated_raw_file(run: Run, photos: Path) -> None:
    # red is on the left as stored, on top once oriented
    preview = jpeg_bytes(halves(RED, GREEN), quality=95)
    path = raw(photos / "a.nef", [preview], orientation=6)
    run("scan", photos)
    box = run("info", path)[0]["faces"][0]["box"]
    assert box == [0, 0, 0.5, 1]  # of the oriented image, 192 x 256
    (file,) = pictures.crops([f"{path}#0"])
    # the square has a side of 384 pixels: a pixel of the crop is 0.75 of the photo
    assert shows(file, (256, 170), RED)
    assert shows(file, (256, 342), GREEN)
    assert shows(file, (320, 170), RED)  # the other half of the oriented image
    for outside in ((20, 256), (500, 256), (256, 20), (256, 500)):
        assert shows(file, outside, BLACK)


def test_crop_follows_the_box(run: Run, photos: Path) -> None:
    """A wide box away from the edges: the crop is centred on it."""
    image = Image.new("RGB", (400, 300), BLACK)
    image.paste(RED, (100, 100, 200, 140))
    image.paste(GREEN, (0, 0, 60, 60))
    path = jpeg(photos / "a.jpg", image)
    db = store.cache()
    store.save(
        db, store.fingerprint(str(path)), "faces", face([1], (0.25, 1 / 3, 0.5, 7 / 15))
    )
    db.commit()
    (file,) = pictures.crops([f"{path}#0"])
    # the square has a side of 150 pixels and starts at (75, 45)
    assert shows(file, (256, 256), RED)
    for x, y in ((96, 198), (416, 198), (96, 314), (416, 314)):  # just inside the box
        assert shows(file, (x, y), RED)
    for x, y in ((72, 256), (440, 256), (256, 174), (256, 338)):  # just outside it
        assert shows(file, (x, y), BLACK)
    assert not shows(file, (8, 8), GREEN)  # (77, 47) of the photo


# window criterion 3
def test_crops_are_made_once(
    run: Run, photos: Path, decoded: list[str], cache_home: Path
) -> None:
    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    b = jpeg(photos / "b.jpg", halves(GREEN, BLUE))
    run("scan", photos)
    shutil.rmtree(cache_home / "crops-512")  # made by the scan
    faces = [f"{a}#0", f"{b}#1", f"{a}#1", f"{b}#0"]
    files = pictures.crops(faces)
    assert len(set(files)) == 4 and None not in files
    assert sorted(decoded) == [str(a), str(b)]  # each photo once
    before = stamps(files)
    assert pictures.crops(faces) == files
    assert stamps(files) == before
    assert len(decoded) == 2  # nothing was decoded
    # only the missing crop of a photo is made
    os.remove(files[2])  # type: ignore[arg-type]
    assert pictures.crops(faces) == files
    assert stamps(files)[:2] == before[:2] and stamps(files)[3] == before[3]
    assert decoded[2:] == [str(a)]
    assert len(os.listdir(cache_home / "crops-512")) == 4


def test_scan_makes_the_crops(
    run: Run, photos: Path, decoded: list[str], cache_home: Path
) -> None:
    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    b = jpeg(photos / "b.jpg", halves(BLUE, BLACK))
    run("scan", photos)
    made = sorted(os.listdir(cache_home / "crops-512"))
    files = pictures.crops([f"{a}#0", f"{a}#1", f"{b}#0"])
    assert decoded == [] and sorted(Path(file).name for file in files if file) == made
    assert shows(files[0], (256, 256), RED) and shows(files[2], (256, 256), BLUE)
    # a rescan computes nothing and makes no crop
    os.remove(files[0])  # type: ignore[arg-type]
    run("scan", photos)
    assert len(os.listdir(cache_home / "crops-512")) == 2


def test_decoding_makes_the_crops_of_every_face(
    run: Run, photos: Path, decoded: list[str], cache_home: Path
) -> None:
    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    run("scan", photos)
    shutil.rmtree(cache_home / "crops-512")
    pictures.crops([f"{a}#0"])
    (second,) = pictures.crops([f"{a}#1"])
    assert decoded == [str(a)] and shows(second, (256, 256), GREEN)


def test_identical_copies_share_their_crops(run: Run, photos: Path) -> None:
    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    (photos / "copy.jpg").write_bytes(a.read_bytes())
    run("scan", photos)
    first, second = pictures.crops([f"{a}#0", f"{photos / 'copy.jpg'}#0"])
    assert first == second and shows(first, (256, 256), RED)


# window criterion 5
def test_crops_that_cannot_be_made(
    run: Run, photos: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    b = jpeg(photos / "b.jpg", halves(BLUE, RED))
    run("scan", photos)
    # scanned by some other means: it has faces, and bytes that are no image
    broken = put(
        photos / "broken.jpg",
        faces=np.concatenate([face(angle(0)), face(angle(90), (0.6, 0.2, 0.8, 0.6))]),
    )
    unscanned = jpeg(photos / "unscanned.jpg", halves(GREEN, GREEN))
    files = pictures.crops(
        [
            f"{broken}#0",
            f"{a}#0",
            f"{a}#2",  # no such index
            f"{unscanned}#0",
            f"{broken}#1",
            f"{photos / 'missing.jpg'}#0",
            f"{b}#0",
        ]
    )
    assert [file is None for file in files] == [
        True,
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    assert shows(files[1], (256, 256), RED) and shows(files[6], (256, 256), BLUE)
    # the reasons are logged
    log = capsys.readouterr().err
    for path in (broken, f"{a}#2", f"{unscanned}#0", "missing.jpg#0"):
        assert str(path) in log
    with pytest.raises(Exception):  # noqa: B017 -- whatever the decoder raises
        pictures.preview(str(broken))
    with pytest.raises(FileNotFoundError):
        pictures.preview(str(photos / "missing.jpg"))


# window criterion 4
def test_preview(photos: Path, cache_home: Path, decoded: list[str]) -> None:
    wide = Image.new("RGB", (4096, 1024), GREEN)
    wide.paste(RED, (0, 0, 512, 512))
    paths = {
        "wide": jpeg(photos / "wide.jpg", wide),
        "small": jpeg(photos / "small.jpg", halves(RED, GREEN)),
        "exact": jpeg(photos / "exact.jpg", Image.new("RGB", (1024, 2048), BLUE)),
    }
    files = {name: pictures.preview(str(path)) for name, path in paths.items()}
    # named by fingerprint; the photos were never scanned
    assert files == {
        name: str(cache_home / "previews" / f"{store.fingerprint(str(path))}.jpg")
        for name, path in paths.items()
    }
    sizes = {}
    for name, file in files.items():
        with Image.open(file) as image:
            assert image.format == "JPEG"
            sizes[name] = image.size
    # scaled down to 2048 pixels, never enlarged
    assert sizes == {"wide": (2048, 512), "small": (256, 192), "exact": (1024, 2048)}
    assert shows(files["wide"], (128, 128), RED)
    assert shows(files["wide"], (1024, 128), GREEN)
    assert shows(files["small"], (200, 96), GREEN)
    # a file that exists is not made again
    before = stamps(list(files.values()))
    assert len(decoded) == 3
    assert {name: pictures.preview(str(path)) for name, path in paths.items()} == files
    assert stamps(list(files.values())) == before and len(decoded) == 3
    assert len(os.listdir(cache_home / "previews")) == 3


# window criterion 4
@pytest.mark.parametrize(
    ("orientation", "size", "red_corner"),
    [(1, (256, 192), (0, 0)), (6, (192, 256), (1, 0)), (8, (192, 256), (0, 1))],
)
def test_preview_is_oriented(
    photos: Path, orientation: int, size: tuple[int, int], red_corner: tuple[int, int]
) -> None:
    image = Image.new("RGB", (256, 192), BLACK)
    image.paste(RED, (0, 0, 64, 64))  # top left as stored
    files = [
        pictures.preview(str(jpeg(photos / "a.jpg", image, orientation=orientation))),
        # a RAW file: the largest preview, oriented as the containing file says
        pictures.preview(
            str(
                raw(
                    photos / "b.nef",
                    [
                        jpeg_bytes(Image.new("RGB", (64, 48), GREEN)),
                        jpeg_bytes(image, exif=Image.Exif(), quality=95),
                    ],
                    orientation=orientation,
                )
            )
        ),
    ]
    for file in files:
        with Image.open(file) as preview:
            assert preview.size == size
        x, y = (red_corner[0] * (size[0] - 1), red_corner[1] * (size[1] - 1))
        assert shows(file, (x, y), RED)
        assert shows(file, (size[0] // 2, size[1] // 2), BLACK)


def test_preview_of_a_raw_file_without_preview_fails(photos: Path) -> None:
    path = photos / "a.nef"
    path.write_bytes(b"II*\0" + (8).to_bytes(4, "little") + bytes(6))
    with pytest.raises(ValueError):
        pictures.preview(str(path))


def test_pictures_leave_the_photos_alone(run: Run, photos: Path) -> None:
    from conftest import snapshot

    a = jpeg(photos / "a.jpg", halves(RED, GREEN))
    r = raw(photos / "r.nef", [jpeg_bytes(texture())])
    run("scan", photos)
    before = snapshot(photos)
    pictures.crops([f"{a}#0", f"{a}#1", f"{r}#0"])
    pictures.preview(str(a))
    pictures.preview(str(r))
    assert snapshot(photos) == before


def test_exiftool_outlives_the_interrupt_of_a_terminal(photos: Path) -> None:
    """Ctrl-C reaches every process of the terminal, and whoever waits for the
    answer of an exiftool that died of it waits forever."""
    path = str(jpeg(photos / "a.jpg"))
    assert pictures.read("-FileType", path)["FileType"] == "JPEG"  # starts it
    process = pictures.exiftool()._process
    assert process
    os.kill(process.pid, signal.SIGINT)
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(timeout=0.5)
    assert pictures.read("-FileType", path)["FileType"] == "JPEG"
    assert pictures.exiftool()._process is process  # not one started anew
