import hashlib
import io
import os
import shutil
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    BLACK,
    GREEN,
    RED,
    Run,
    detect_faces,
    embed_image,
    halves,
    imported,
    jpeg,
    jpeg_bytes,
    label_pictures,
    raw,
    snapshot,
    texture,
)
from PIL import Image, ImageFilter

from flashback import cli, models, pictures, scan, store

WHITE = (255, 255, 255)


def shoot(photos: Path, count: int = 3) -> list[Path]:
    """Distinct photos with faces, taken a second apart."""
    return [
        jpeg(
            photos / f"{i}.jpg",
            halves(RED, (0, 255 - 40 * i, 0)),
            time=f"2026:05:01 14:03:{i:02}",
        )
        for i in range(count)
    ]


def stored(home: Path) -> set[str]:
    """The fingerprints that have outputs."""
    rows = sqlite3.connect(home / "cache.db").execute("SELECT fingerprint FROM output")
    return {fingerprint for (fingerprint,) in rows}


@pytest.fixture
def computed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the outputs computed, in order."""
    names = []

    def counting(name: str, produce: scan.Callable) -> scan.Callable:
        def counted(photo: scan.Photo) -> object:
            names.append(name)
            return produce(photo)

        return counted

    for name, produce in scan.PRODUCE.items():
        monkeypatch.setitem(scan.PRODUCE, name, counting(name, produce))
    return names


def test_fingerprint_of_small_file(tmp_path: Path) -> None:
    data = b"small"
    (tmp_path / "f").write_bytes(data)
    expected = hashlib.blake2b(
        len(data).to_bytes(8, "little") + data + data, digest_size=16
    ).hexdigest()
    assert store.fingerprint(str(tmp_path / "f")) == expected
    assert len(expected) == 32


def test_fingerprint_of_large_file(tmp_path: Path) -> None:
    data = np.random.default_rng(0).bytes(200_000)
    (tmp_path / "f").write_bytes(data)
    expected = hashlib.blake2b(
        (200_000).to_bytes(8, "little") + data[:65536] + data[-65536:], digest_size=16
    ).hexdigest()
    assert store.fingerprint(str(tmp_path / "f")) == expected
    # the middle of the file is not read, the size is
    (tmp_path / "g").write_bytes(data[:65536] + bytes(68_928) + data[-65536:])
    assert store.fingerprint(str(tmp_path / "g")) == expected
    (tmp_path / "h").write_bytes(data[:65536] + data[-65536:])
    assert store.fingerprint(str(tmp_path / "h")) != expected


def test_expand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("d/b.jpg", "d/a.jpg", "d/sub/c.jpg", "e.jpg", "f.jpg"):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).touch()
    assert list(store.expand(["e.jpg", "d"])) == [
        "e.jpg",
        "d/a.jpg",
        "d/b.jpg",
        "d/sub/c.jpg",
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("f.jpg\nd/sub\n"))
    assert list(store.expand(["-"])) == ["f.jpg", "d/sub/c.jpg"]


def test_supported() -> None:
    assert all(map(store.supported, ["a.jpg", "a.JPG", "a.jpeg", "a.nef", "a.NEF"]))
    assert not any(map(store.supported, ["a.txt", "a.xmp", "a.nef.xmp", "nef", "a"]))


def test_store_layout(run: Run, photos: Path, home: Path) -> None:
    run("scan", *shoot(photos))
    run("label", "Alice", f"{photos / '0.jpg'}#0")
    assert {"cache.db", "state.db"} <= {path.name for path in home.iterdir()}
    for name in ("cache.db", "state.db"):
        assert sqlite3.connect(home / name).execute(
            "PRAGMA journal_mode"
        ).fetchone() == ("wal",)
    # nothing in the store refers to a path
    for path in home.iterdir():
        assert b"photos" not in path.read_bytes()
        assert b"0.jpg" not in path.read_bytes()
    rows = sqlite3.connect(home / "cache.db").execute(
        "SELECT name, producer FROM output WHERE fingerprint = ?",
        (store.fingerprint(str(photos / "0.jpg")),),
    )
    assert dict(rows) == store.PRODUCERS


def test_store_in_xdg_data_home(
    run: Run, photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FLASHBACK_HOME")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    run("scan", *shoot(photos, 1))
    assert (tmp_path / "data/flashback/cache.db").exists()


def test_scan_summary(run: Run, photos: Path) -> None:
    shoot(photos)
    (photos / "notes.txt").write_text("not a photo")
    (photos / "broken.jpg").write_bytes(b"not a JPEG")
    summary = run("scan", photos, status=1)
    assert summary == {
        "computed": 3,
        "current": 0,
        "failed": 1,
        "failed_paths": [str(photos / "broken.jpg")],
        "pruned": 0,
    }
    # the failed photo stored nothing
    assert run("info", photos / "broken.jpg")[0].keys() == {"path", "fingerprint"}


def test_progress_is_of_photos_only(
    photos: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = shoot(photos, 2)
    (photos / "0.xmp").write_text("a sidecar")
    scan.scan([str(photos)])
    assert capsys.readouterr().err.splitlines() == [f"[1/2] {first}", f"[2/2] {second}"]


def test_scan_failure_does_not_stop(run: Run, photos: Path) -> None:
    (photos / "0-broken.jpg").write_bytes(b"not a JPEG")
    shoot(photos)
    assert run("scan", photos, status=1)["computed"] == 3


def test_scan_missing_file_fails(run: Run, photos: Path) -> None:
    summary = run("scan", photos / "missing.jpg", status=1)
    assert summary["failed_paths"] == [str(photos / "missing.jpg")]


def test_scan_reads_stdin(run: Run, photos: Path) -> None:
    paths = shoot(photos)
    assert run("scan", "-", stdin=f"{paths[0]}\n{paths[1]}\n")["computed"] == 2
    assert run("clusters", "-", stdin=f"{photos}\n")["unscanned"] == [str(paths[2])]


def test_stdout_is_one_json_document(
    photos: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    shoot(photos)
    monkeypatch.setattr("sys.argv", ["flashback", "scan", str(photos)])
    with pytest.raises(SystemExit):
        cli.main()
    out, err = capfd.readouterr()
    assert out.count("\n") == 1 and out.startswith('{"computed": 3')
    # what libraries print and the progress end up on stderr
    assert "libraries print to stdout" in err
    assert f"[3/3] {photos / '2.jpg'}" in err


# acceptance criterion 1
def test_second_scan_computes_nothing(
    run: Run, photos: Path, computed: list[str]
) -> None:
    shoot(photos)
    assert run("scan", photos)["computed"] == 3
    assert sorted(computed) == sorted([*store.PRODUCERS] * 3)
    computed.clear()
    assert run("scan", photos) == {
        "computed": 0,
        "current": 3,
        "failed": 0,
        "failed_paths": [],
        "pruned": 0,
    }
    assert computed == []


def test_identical_copies_share_a_record(
    run: Run, photos: Path, computed: list[str]
) -> None:
    (path,) = shoot(photos, 1)
    shutil.copy(path, photos / "copy.jpg")
    assert run("scan", photos) == {
        "computed": 1,
        "current": 1,
        "failed": 0,
        "failed_paths": [],
        "pruned": 0,
    }
    first, second = run("info", photos)
    assert first | {"path": ""} == second | {"path": ""}


# acceptance criterion 2
def test_moved_files_keep_their_records(
    run: Run, photos: Path, computed: list[str]
) -> None:
    paths = shoot(photos)
    run("scan", photos)
    before = run("info", *paths)
    (photos / "moved").mkdir()
    moved = [path.rename(photos / "moved" / f"renamed-{path.name}") for path in paths]
    computed.clear()
    assert run("scan", photos)["computed"] == 0
    assert computed == []
    after = run("info", *moved)
    assert [record["path"] for record in after] == [str(path) for path in moved]
    assert [record | {"path": ""} for record in after] == [
        record | {"path": ""} for record in before
    ]
    assert all(
        record.keys() > {"meta", "focus", "exposure", "faces"} for record in after
    )


# acceptance criterion 13
def test_prune_forgets_only_photos_that_are_gone(
    run: Run, photos: Path, tmp_path: Path, home: Path, cache_home: Path
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    copied, moved, deleted = shoot(photos)
    shutil.copy(copied, other / "copy.jpg")
    run("scan", photos, other)
    run("label", "Alice", f"{deleted}#0")
    pictures.preview(str(moved))
    pictures.preview(str(deleted))
    keys = [store.fingerprint(str(path)) for path in (copied, moved, deleted)]
    before = run("info", moved)
    assert before[0]["faces"][0]["name"] == "Alice"
    copied.unlink()
    (photos / "sub").mkdir()
    moved = moved.rename(photos / "sub" / "renamed.jpg")
    data = deleted.read_bytes()
    deleted.unlink()
    summary = {"computed": 0, "current": 2, "failed": 0, "failed_paths": []}
    # without the flag, nothing is forgotten
    assert run("scan", photos, other) == summary | {"pruned": 0}
    assert set(keys) < stored(home)
    assert run("scan", "--prune", photos, other) == summary | {"pruned": 1}
    picture = store.digest(io.BytesIO(label_pictures(home)[0]))
    assert stored(home) == {*keys[:2], picture}
    assert {
        (file.parent.name, file.name[:32]) for file in cache_home.glob("*/*.jpg")
    } == {("crops-512", keys[0]), ("crops-512", keys[1]), ("previews", keys[1])}
    # what is left of the others is as it was, the names included
    assert [record | {"path": ""} for record in run("info", moved)] == [
        record | {"path": ""} for record in before
    ]
    assert run("scan", "--prune", photos, other) == summary | {"pruned": 0}
    # a photo that comes back has its label
    deleted.write_bytes(data)
    assert run("scan", photos)["computed"] == 1
    (face, _) = run("info", deleted)[0]["faces"]
    assert (face["name"], face["labelled"]) == ("Alice", True)
    # the picture of a label that is gone is forgotten as well
    run("unlabel", f"{deleted}#0")
    assert run("scan", "--prune", photos, other)["pruned"] == 1
    assert stored(home) == set(keys)


@pytest.mark.parametrize("missing", ["empty", "notes.txt"])
def test_prune_needs_photos_under_every_path(
    run: Run,
    photos: Path,
    tmp_path: Path,
    home: Path,
    cache_home: Path,
    computed: list[str],
    missing: str,
) -> None:
    run("scan", *shoot(photos))
    jpeg(photos / "new.jpg")
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("not a photo")
    before = stored(home), sorted(cache_home.rglob("*"))
    computed.clear()
    with pytest.raises(LookupError, match=f"no photos in .*{missing}"):
        run("scan", "--prune", photos, tmp_path / missing)
    assert (stored(home), sorted(cache_home.rglob("*"))) == before
    assert computed == []  # it is told before the scan
    assert run("scan", photos, tmp_path / missing)["computed"] == 1


def test_prune_needs_every_photo_to_be_readable(
    run: Run, photos: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, broken, gone = shoot(photos)
    run("scan", photos)
    before = stored(home)
    listed = "\n".join(map(str, (kept, broken, gone)))
    gone.unlink()
    # listed, and yet not there: is it deleted, or its drive not mounted?
    with pytest.raises(FileNotFoundError):
        run("scan", "--prune", "-", stdin=listed)
    assert stored(home) == before
    # one that is there and fails keeps its record
    monkeypatch.setitem(store.PRODUCERS, "focus", "laplacian-tiles@2")
    focus = scan.PRODUCE["focus"]

    def fails_on_one(photo: scan.Photo) -> float:
        if photo.path == str(broken):
            raise ValueError("broken")
        return focus(photo)

    monkeypatch.setitem(scan.PRODUCE, "focus", fails_on_one)
    summary = run("scan", "--prune", photos, status=1)
    assert (summary["failed_paths"], summary["pruned"]) == ([str(broken)], 1)
    assert stored(home) == {store.fingerprint(str(path)) for path in (kept, broken)}


# acceptance criterion 3
def test_photo_directory_is_left_unchanged(
    run: Run, photos: Path, config: Path
) -> None:
    paths = shoot(photos)
    (photos / "sub").mkdir()
    raw(photos / "sub" / "r.nef", [jpeg_bytes(texture())])
    (photos / "notes.txt").write_text("not a photo")
    before = snapshot(photos)
    run("scan", photos)
    run("info", photos)
    run("clusters", photos)
    run("clusters", "--cut", 0.2, photos)
    run("bursts", photos)
    run("search", "red", photos)
    run("people", photos)
    run("label", "Alice", f"{paths[0]}#0")
    run("label", "--not", "Alice", f"{paths[1]}#0")
    run("people", photos)
    imported(config, *paths, photos / "sub" / "r.nef")
    assert run("darktable")["tagged"]
    run("rename", "Alice", "Bob")
    run("unlabel", f"{paths[0]}#0")
    assert run("darktable")["tagged"] == {}
    assert run("scan", "--prune", photos)["current"] == 4
    assert snapshot(photos) == before


# acceptance criterion 4
def test_interrupted_scan_resumes(
    run: Run, photos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shoot(photos, 5)
    embedded = []

    def interrupted(image: Image.Image, device: str) -> np.ndarray:
        if len(embedded) == 2:
            raise KeyboardInterrupt
        embedded.append(image)
        return embed_image(image, device)

    monkeypatch.setattr(models, "embed_image", interrupted)
    monkeypatch.setattr("sys.argv", ["flashback", "scan", str(photos)])
    with pytest.raises(KeyboardInterrupt):
        cli.main()
    # the photo that was interrupted stored nothing
    assert [
        record.keys() > {"path", "fingerprint"} for record in run("info", photos)
    ] == [
        True,
        True,
        False,
        False,
        False,
    ]

    embedded.clear()
    monkeypatch.setattr(
        models, "embed_image", lambda *a: embedded.append(a) or embed_image(*a)
    )
    summary = run("scan", photos)
    assert (summary["computed"], summary["current"]) == (3, 2)
    assert len(embedded) == 3


# acceptance criterion 5
def test_bumped_producer_recomputes_one_output(
    run: Run, photos: Path, computed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    shoot(photos)
    run("scan", photos)
    before = run("info", photos)
    monkeypatch.setitem(store.PRODUCERS, "focus", "laplacian-tiles@2")
    # an output that is not current is treated as missing
    assert all("focus" not in record for record in run("info", photos))
    assert len(run("bursts", photos)["unscanned"]) == 3
    assert run("clusters", photos)["unscanned"] == []
    computed.clear()
    assert run("scan", photos)["computed"] == 3
    assert computed == ["focus"] * 3
    assert run("info", photos) == before


def test_bumped_model_recomputes_one_output(
    run: Run, photos: Path, computed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    shoot(photos)
    run("scan", photos)
    before = run("info", photos)
    monkeypatch.setitem(store.PRODUCERS, "faces", "faces-buffalo_l@2")
    computed.clear()
    assert run("scan", photos)["computed"] == 3
    assert computed == ["faces"] * 3
    assert run("info", photos) == before


def test_ahead() -> None:
    drawn = []

    def items() -> Iterator[int]:
        for item in range(5):
            drawn.append(item)
            yield item

    assert [(item, len(drawn)) for item in scan.ahead(items(), 2)] == [
        (0, 3),
        (1, 4),
        (2, 5),
        (3, 5),
        (4, 5),
    ]
    assert list(scan.ahead([1], 2)) == [1]
    assert list(scan.ahead([], 2)) == []


def test_photos_loaded_ahead_keep_their_outputs(run: Run, photos: Path) -> None:
    count = 3 * scan.WORKERS
    paths = [
        jpeg(photos / f"{i:02}.jpg", Image.new("RGB", (64 + i, 48), (20 * i, 128, 0)))
        for i in range(count)
    ]
    assert run("scan", photos)["computed"] == count
    for i, path in enumerate(paths):
        (record,) = store.records([str(path)])[0]
        # a worker thread computed the one, the main thread the other
        assert record.outputs["meta"]["width"] == 64 + i
        assert np.array_equal(
            record.outputs["embedding"],
            embed_image(Image.open(path), "cpu").astype("<f2"),
        )


def test_only_the_main_thread_runs_the_model_on_the_device(
    run: Run, photos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads = defaultdict(set)

    def record(name: str) -> None:
        function = getattr(models, name)

        def recorded(*args: object) -> object:
            threads[name].add(threading.current_thread())
            return function(*args)

        monkeypatch.setattr(models, name, recorded)

    for name in ("thumbnail", "embed_image", "detect_faces"):
        record(name)
    shoot(photos, 2 * scan.WORKERS)
    run("scan", photos)
    main = threading.main_thread()
    assert threads["embed_image"] == {main}
    # what it takes is prepared ahead, and the faces need no device
    for name in ("thumbnail", "detect_faces"):
        assert threads[name] and main not in threads[name]


def test_faces_do_not_wait_for_the_embedding(
    run: Run, photos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detected = []
    later_photo_reached = threading.Event()

    def detecting(rgb: np.ndarray) -> list[object]:
        detected.append(rgb)
        if len(detected) > 1:
            later_photo_reached.set()
        return detect_faces(rgb)

    def embedding(image: Image.Image, device: str) -> np.ndarray:
        assert later_photo_reached.wait(10)
        return embed_image(image, device)

    monkeypatch.setattr(models, "detect_faces", detecting)
    monkeypatch.setattr(models, "embed_image", embedding)
    shoot(photos)
    assert run("scan", photos)["computed"] == 3


def test_idle_openmp_threads_sleep() -> None:
    assert os.environ["OMP_WAIT_POLICY"] == "passive"


def test_exposure(run: Run, photos: Path) -> None:
    half = Image.new("RGB", (200, 100), WHITE)
    half.paste(BLACK, (0, 0, 50, 100))
    # lossless enough: flat areas away from the edge keep their values
    jpeg(photos / "half.jpg", half)
    jpeg(photos / "grey.jpg", Image.new("RGB", (64, 64), (128, 128, 128)))
    jpeg(photos / "red.jpg", Image.new("RGB", (64, 64), (254, 0, 0)))
    run("scan", photos)
    half_, grey, red = (
        run("info", photos / f"{name}.jpg")[0]["exposure"]
        for name in ("half", "grey", "red")
    )
    assert half_["clip_high"] == pytest.approx(0.75, abs=0.02)
    assert half_["clip_low"] == pytest.approx(0.25, abs=0.02)
    assert half_["median"] == pytest.approx(1.0, abs=0.01)
    assert grey == {
        "clip_high": 0,
        "clip_low": 0,
        "median": pytest.approx(128 / 255, abs=0.01),
    }
    # clipped as soon as any channel is, dark only when every channel is
    assert red["clip_high"] == pytest.approx(1, abs=0.02)
    assert red["clip_low"] == 0


def test_focus(run: Run, photos: Path) -> None:
    sharp = texture()
    jpeg(photos / "sharp.jpg", sharp)
    jpeg(photos / "blurred.jpg", sharp.filter(ImageFilter.GaussianBlur(2)))
    jpeg(photos / "flat.jpg", Image.new("RGB", sharp.size, (128, 128, 128)))
    # a sharp subject on a flat background scores as sharp
    subject = Image.new("RGB", (1024, 768), (128, 128, 128))
    subject.paste(sharp, (384, 288))
    jpeg(photos / "subject.jpg", subject)
    run("scan", photos)
    focus = {
        Path(record["path"]).stem: record["focus"] for record in run("info", photos)
    }
    assert focus["sharp"] > 10 * focus["blurred"] > 0
    assert focus["flat"] == pytest.approx(0, abs=0.1)
    assert focus["subject"] > 0.5 * focus["sharp"]


def test_focus_matches_definition(run: Run, photos: Path) -> None:
    path = jpeg(photos / "a.jpg", texture())
    run("scan", path)
    luma = np.asarray(Image.open(path).convert("RGB"), float) @ [0.299, 0.587, 0.114]
    laplacian = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4 * luma[1:-1, 1:-1]
    )
    height, width = laplacian.shape[0] // 16, laplacian.shape[1] // 16
    tiles = [
        laplacian[y * height : (y + 1) * height, x * width : (x + 1) * width].var(
            ddof=1
        )
        for y in range(16)
        for x in range(16)
    ]
    assert run("info", path)[0]["focus"] == pytest.approx(
        np.mean(sorted(tiles)[-25:]), rel=1e-3
    )


def blobs(size: tuple[int, int] = (1024, 768), grain: float = 6) -> np.ndarray:
    """Light and dark patches with sharp edges that run in every direction."""
    noise = np.random.default_rng(0).integers(0, 255, size[::-1], np.uint8)
    soft = np.asarray(Image.fromarray(noise).filter(ImageFilter.GaussianBlur(grain)))
    return np.where(soft > np.median(soft), 192, 64).astype(np.uint8)


def smeared(pixels: np.ndarray, length: int, down: int, right: int) -> Image.Image:
    """The picture as a camera takes it that moves `length` steps while it does."""
    steps = ((step * down, step * right) for step in range(length))
    moved = np.mean([np.roll(pixels, step, (0, 1)) for step in steps], axis=0)
    return Image.fromarray(moved.astype(np.uint8)).convert("RGB")


def shakes(
    run: Run, photos: Path, pictures: dict[str, Image.Image]
) -> dict[str, float]:
    for name, picture in pictures.items():
        jpeg(photos / f"{name}.jpg", picture)
    run("scan", photos)
    return {
        Path(record["path"]).stem: record["shake"] for record in run("info", photos)
    }


def test_shake(run: Run, photos: Path) -> None:
    sharp = blobs()
    moving = {"right": (0, 1), "down": (1, 0), "diagonal": (1, 1), "other": (1, -1)}
    shake = shakes(
        run,
        photos,
        {name: smeared(sharp, 9, *step) for name, step in moving.items()}
        | {
            "sharp": smeared(sharp, 1, 0, 0),
            "slight": smeared(sharp, 3, 0, 1),
            # blurred to all sides, as when out of focus
            "round": smeared(sharp, 1, 0, 0).filter(ImageFilter.GaussianBlur(4)),
            "flat": Image.new("RGB", (1024, 768), (128, 128, 128)),
            "tiny": smeared(sharp[:48, :48], 9, 0, 1),
            # the same scene and the same shake of the camera at two picture sizes
            "double": smeared(blobs((2048, 1536), 12), 18, 0, 1),
            "fourfold": smeared(blobs((4096, 3072), 24), 36, 0, 1),
        },
    )
    assert shake["sharp"] < 0.3
    assert all(shake[name] > 1.8 for name in moving)
    assert 1 < shake["slight"] < shake["right"]
    assert shake["round"] < 0.5
    assert shake["flat"] == 0
    assert shake["tiny"] == 0  # too small to tell
    assert shake["double"] > 1.8
    assert shake["fourfold"] == pytest.approx(shake["double"], rel=0.1)


def test_shake_matches_definition(run: Run, photos: Path) -> None:
    edge = np.full((768, 1024), 64, np.uint8)
    edge[:, 512:] = 192
    shake = shakes(
        run,
        photos,
        {"across": smeared(edge, 9, 0, 1), "along": smeared(edge, 9, 1, 0)},
    )
    # The slope is in nine places across the edge. Up to three steps apart, 9, 8,
    # 7 and 6 of them meet: the area below 1, 8/9, 7/9 and 6/9 is 2.5. Along the
    # edge there is no slope, and both diagonals cross it alike.
    assert shake["across"] == pytest.approx(2.5, abs=0.1)
    # untouched, the slope is in one place: the area below 1, 0, 0 and 0
    assert shake["along"] == pytest.approx(0.5, abs=0.05)


def test_face_output(run: Run, photos: Path) -> None:
    left = texture().crop((0, 0, 128, 192))
    image = Image.new("RGB", (256, 192), BLACK)
    image.paste(left, (0, 0))
    image.paste(GREEN, (128, 0, 256, 192))
    path = jpeg(photos / "a.jpg", image)
    run("scan", path)
    sharp, flat = run("info", path)[0]["faces"]
    assert sharp["box"] == [0, 0, 0.5, 1]
    assert flat["box"] == [0.5, 0, 1, 1]
    assert sharp["confidence"] == pytest.approx(0.9)
    # the focus of a face is that of its box
    assert sharp["focus"] > 100 * flat["focus"]
    assert sharp.keys() == {
        "box",
        "confidence",
        "focus",
        "eyes_open",
        "smile",
        "name",
        "labelled",
    }
    (record,) = store.records([str(path)])[0]
    assert record.outputs["faces"].dtype == store.FACE
    assert record.outputs["faces"]["embedding"].dtype == np.float16
    assert record.outputs["embedding"].dtype == np.float16
    assert np.linalg.norm(record.outputs["embedding"].astype(float)) == pytest.approx(
        1, abs=1e-3
    )


def test_photo_without_faces(run: Run, photos: Path) -> None:
    path = jpeg(photos / "a.jpg", Image.new("RGB", (64, 64), BLACK))
    run("scan", path)
    assert run("info", path)[0]["faces"] == []
    assert run("people", path) == {"named": [], "unnamed": [], "unscanned": []}


def test_meta(run: Run, photos: Path) -> None:
    jpeg(photos / "a.jpg", time="2026:05:01 14:03:22", subsecond="41", serial="3001234")
    jpeg(photos / "b.jpg", time="2026:05:01 14:03:22", serial=None, model="Other")
    Image.new("RGB", (64, 48)).save(photos / "c.jpg")
    run("scan", photos)
    a, b, c = (record["meta"] for record in run("info", photos))
    assert a == {
        "time": "2026-05-01T14:03:22.410",
        "camera": "ACME / Cam / 3001234",
        "width": 256,
        "height": 192,
    }
    assert b["time"] == "2026-05-01T14:03:22.000"
    assert b["camera"] == "ACME / Other"
    assert c == {"time": None, "camera": "", "width": 64, "height": 48}


@pytest.mark.parametrize(
    ("orientation", "size", "red_corner"),
    [
        (1, (256, 192), (0, 0)),
        (3, (256, 192), (1, 1)),
        (6, (192, 256), (1, 0)),
        (8, (192, 256), (0, 1)),
    ],
)
def test_orientation(
    run: Run,
    photos: Path,
    monkeypatch: pytest.MonkeyPatch,
    orientation: int,
    size: tuple[int, int],
    red_corner: tuple[int, int],
) -> None:
    """The analysed image is the oriented one, for a JPEG and for a RAW preview."""
    image = Image.new("RGB", (256, 192), BLACK)
    image.paste(RED, (0, 0, 32, 32))  # top left as stored
    seen = []
    monkeypatch.setattr(
        models,
        "embed_image",
        lambda image, device: seen.append(image) or embed_image(image, device),
    )
    jpeg(photos / "a.jpg", image, orientation=orientation)
    # the orientation of the preview itself is not the one of the containing file
    preview = jpeg_bytes(image, exif=Image.Exif(), quality=95)
    raw(photos / "b.nef", [preview], orientation=orientation)
    run("scan", photos)
    for record, analysed in zip(run("info", photos), seen, strict=True):
        assert (
            (record["meta"]["width"], record["meta"]["height"]) == size == analysed.size
        )
        x, y = (red_corner[0] * (size[0] - 1), red_corner[1] * (size[1] - 1))
        assert analysed.getpixel((x, y))[0] > 200  # type: ignore[index]
        assert analysed.getpixel((size[0] // 2, size[1] // 2)) == BLACK


def test_raw_uses_largest_preview(
    run: Run, photos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = jpeg_bytes(Image.new("RGB", (64, 48), RED))
    large = jpeg_bytes(texture(), quality=95)
    medium = jpeg_bytes(Image.new("RGB", (128, 96), GREEN))
    path = raw(photos / "a.nef", [small, large, medium])
    seen = []
    monkeypatch.setattr(
        models,
        "embed_image",
        lambda image, device: seen.append(image) or embed_image(image, device),
    )
    assert run("scan", path)["computed"] == 1
    meta = run("info", path)[0]["meta"]
    assert (meta["width"], meta["height"]) == (256, 192) == seen[0].size
    assert meta["camera"] == "ACME / Cam"


def test_raw_without_preview_fails(run: Run, photos: Path) -> None:
    path = photos / "a.nef"
    path.write_bytes(b"II*\0" + (8).to_bytes(4, "little") + bytes(6))
    assert run("scan", path, status=1)["failed_paths"] == [str(path)]


def test_jpeg_content_decides_not_the_suffix(run: Run, photos: Path) -> None:
    """A record is a function of the bytes: a JPEG named .nef is still read as JPEG."""
    path = jpeg(photos / "a.jpg").rename(photos / "a.nef")
    assert run("scan", path)["computed"] == 1
    assert run("info", path)[0]["meta"]["width"] == 256
