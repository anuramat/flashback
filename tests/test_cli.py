import pytest

from flashback.cli import build_parser


@pytest.mark.parametrize(
    "argv",
    [
        "scan --device cpu a.nef dir",
        "scan --prune dir other",
        "info a.nef b.jpg",
        "info --no-faces dir",
        "clusters dir",
        "clusters --cut 0.3 dir",
        "bursts --max-gap 1 --min-similarity 0.9 dir",
        "search --limit 5 dog dir",
        "similar --to a.nef dir",
        "similar --to a.nef --to refs -",
        "similar --nearest --to a.nef dir",
        "similar --to a.nef --unlike b.nef --unlike refs dir",
        "people -",
        "label Alice a.nef#0",
        "label --not Alice a.nef#0 b.nef#1",
        "unlabel a.nef#0",
        "unlabel --name Alice a.nef#0",
        "rename Alice Bob",
        "delete Alice",
        "darktable",
        "darktable --configdir dir",
        "sync host",
        "sync -",
    ],
)
def test_accepts(argv: str) -> None:
    build_parser().parse_args(argv.split())


@pytest.mark.parametrize(
    "argv",
    [
        "",
        "scan",
        "scan --prune",
        "info --prune dir",
        "search dog",
        "similar dir",
        "similar --to a.nef",
        "similar --unlike a.nef dir",
        "label Alice",
        "rename Alice",
        "delete",
        "darktable dir",
        "sync",
        "sync host other",
        "frobnicate dir",
    ],
)
def test_rejects(argv: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv.split())


def test_defaults() -> None:
    args = build_parser().parse_args(["bursts", "dir"])
    assert (args.max_gap, args.min_similarity) == (2, 0.85)
    assert build_parser().parse_args(["clusters", "dir"]).cut is None
    similar = build_parser().parse_args(["similar", "--to", "a", "dir"])
    assert (similar.nearest, similar.unlike) == (False, [])
    assert not build_parser().parse_args(["label", "Alice", "a.nef#0"]).negative
    assert not build_parser().parse_args(["scan", "dir"]).prune
    assert build_parser().parse_args(["info", "dir"]).with_faces
    assert not build_parser().parse_args(["info", "--no-faces", "dir"]).with_faces
