"""The real models, on the CPU: `just test -m slow`.

Downloads the weights on first use.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import insightface
import numpy as np
import onnxruntime
import pytest
from conftest import BLUE, GREEN, RED, Run, jpeg, label_pictures
from PIL import Image

from flashback import faces, models, store
from flashback.query import likeness, similarity

pytestmark = pytest.mark.slow

# six people facing the camera
GROUP = Path(insightface.__file__).parent / "data/images/t1.jpg"


def test_accelerator_agrees_with_cpu() -> None:
    device = models.default_device()
    if device == "cpu":
        pytest.skip("no accelerator")
    image = Image.open(GROUP)
    assert models.embed_image(image, device) @ models.embed_image(image, "cpu") > 0.999
    text = "a group of people"
    assert models.embed_text(text, device) @ models.embed_text(text, "cpu") > 0.999
    assert models.embed_image(image, device) @ models.embed_text(text, "cpu") > 0.05


def test_thumbnail_is_what_the_processor_makes() -> None:
    image = Image.open(GROUP)
    assert np.array_equal(
        models.embed_image(models.thumbnail(image), "cpu"),
        models.embed_image(image, "cpu"),
    )


def test_threads_share_the_face_models(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    models.face_models.cache_clear()
    sessions = []
    session = onnxruntime.InferenceSession
    monkeypatch.setattr(
        onnxruntime,
        "InferenceSession",
        lambda *args: sessions.append(args) or session(*args),
    )
    rgb = np.asarray(Image.open(GROUP))
    with ThreadPoolExecutor(4) as pool:
        first, *rest = (
            np.stack([face.normed_embedding for face in found])
            for found in pool.map(models.detect_faces, [rgb] * 4)
        )
    # loaded once, without a complaint about an execution provider
    assert len(sessions) == 3
    assert "EP Error" not in "".join(capfd.readouterr())
    assert len(first) == 6
    assert all(np.array_equal(first, other) for other in rest)


# acceptance criterion 14
def test_search_ranks_the_matching_photo_first(run: Run, photos: Path) -> None:
    for name, colour in (("red", RED), ("green", GREEN), ("blue", BLUE)):
        jpeg(photos / f"{name}.jpg", Image.new("RGB", (384, 384), colour))
    jpeg(photos / "people.jpg", Image.open(GROUP))
    assert run("scan", "--device", "cpu", photos)["computed"] == 4
    for query, best in (
        ("a group of people", "people"),
        ("a plain red square", "red"),
        ("Green", "green"),
        ("the colour blue", "blue"),
    ):
        results = run("search", query, photos)["results"]
        assert Path(results[0]["path"]).stem == best, query
        assert results[0]["similarity"] > results[1]["similarity"] + 0.01
    assert len(run("search", "--limit", 1, "people", photos)["results"]) == 1
    # the image embeddings of the solid colours are closer to each other
    cut = run("clusters", "--cut", 0.5, photos)["clusters"]
    assert [str(photos / "people.jpg")] in cut


def test_faces_of_real_people(run: Run, photos: Path) -> None:
    group = Image.open(GROUP)
    full = jpeg(photos / "full.jpg", group)
    # the three people on the left, slightly larger
    left = group.crop((0, 0, group.width // 2, group.height))
    jpeg(photos / "left.jpg", left.resize((left.width * 5 // 4, left.height * 5 // 4)))
    run("scan", "--device", "cpu", photos)
    found = sorted(run("info", full)[0]["faces"], key=lambda face: face["box"][0])
    assert len(found) == 6
    for face in found:
        x1, y1, x2, y2 = face["box"]
        assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
        assert face["confidence"] > 0.5 and face["focus"] > 0
        assert 0 <= face["eyes_open"] <= 10 and 0 <= face["smile"] <= 10
    # from the left: two calm faces, then two broad smiles, the second one squinting
    assert all(4 < face["smile"] < 6 for face in found[:2])
    assert all(face["smile"] > 8 for face in found[2:4])
    assert found[1]["eyes_open"] > found[3]["eyes_open"] + 3

    unnamed = run("people", photos)["unnamed"]
    assert sorted(map(len, unnamed)) == [1, 1, 1, 2, 2, 2]
    # the leftmost person is on both photos
    stored = run("info", full)[0]["faces"]
    run("label", "Alice", f"{full}#{stored.index(found[0])}")
    people = run("people", photos)
    (alice,) = people["named"]
    assert [(Path(f["path"]).name, f["labelled"]) for f in alice["faces"]] == [
        ("full.jpg", True),
        ("left.jpg", False),
    ]
    assert sorted(map(len, people["unnamed"])) == [1, 1, 1, 2, 2]
    (other,) = (f for f in alice["faces"] if not f["labelled"])
    run("label", "--not", "Alice", f"{other['path']}#{other['face']}")
    assert len(run("people", photos)["named"][0]["faces"]) == 1


def test_faces_on_the_pictures_of_labels(run: Run, photos: Path, home: Path) -> None:
    full = jpeg(photos / "full.jpg", Image.open(GROUP))
    run("scan", "--device", "cpu", photos)
    stored = store.load(store.cache(), store.fingerprint(str(full)))["faces"]
    assert len(stored) == 6
    for index in range(6):
        run("label", f"Person {index}", f"{full}#{index}")
    run("scan", "--device", "cpu", photos)
    for face, picture in zip(stored, label_pictures(home), strict=True):
        (embedding,) = faces.portrayed(store.cache(), picture)
        assert similarity(face["embedding"], embedding) > 0.9


def test_likeness_of_real_people(run: Run, photos: Path, tmp_path: Path) -> None:
    group = Image.open(GROUP)
    full = jpeg(photos / "full.jpg", group)
    run("scan", "--device", "cpu", photos)
    # the three people on the left, slightly larger, in an image that is not scanned
    left = group.crop((0, 0, group.width // 2, group.height))
    left = left.resize((left.width * 5 // 4, left.height * 5 // 4))
    found = likeness(str(jpeg(tmp_path / "left.jpg", left)), [str(photos)])
    assert len(found) == 6
    # one of the three is searched for, and only that person is alike
    (alike,) = (face for face, value in found.items() if value > 0.45)
    assert found[alike] > 0.8
    box = run("info", full)[0]["faces"][int(alike.rpartition("#")[2])]["box"]
    assert box[2] < 0.5
