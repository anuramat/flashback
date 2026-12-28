"""Photo analysis: one JSON document on stdout, logs on stderr."""

import argparse
import contextlib
import json
import sys
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flashback", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=help, description=help)

    def paths(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "paths",
            nargs="+",
            metavar="PATH",
            help="file, directory, or - for paths on stdin",
        )

    def faces(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "faces", nargs="+", metavar="FACE", help="PATH#INDEX, as printed by info"
        )

    p = command("scan", "compute every missing output")
    p.add_argument("--device")
    p.add_argument(
        "--prune",
        action="store_true",
        help="then forget every other photo: the set is all the photos there are",
    )
    paths(p)

    p = command("info", "print everything stored for each photo")
    p.add_argument(
        "--no-faces", dest="with_faces", action="store_false", help="but its faces"
    )
    paths(p)

    p = command("clusters", "cluster the set by image similarity")
    p.add_argument("--cut", type=float, metavar="DISTANCE")
    paths(p)

    p = command("bursts", "group the set into bursts and rank their frames")
    p.add_argument("--max-gap", type=float, default=2, metavar="SECONDS")
    p.add_argument("--min-similarity", type=float, default=0.85, metavar="COSINE")
    paths(p)

    p = command("search", "rank the set against a text query")
    p.add_argument("--limit", type=int, metavar="N")
    p.add_argument("query", metavar="QUERY")
    paths(p)

    p = command("similar", "rank the set by similarity to reference photos")
    p.add_argument(
        "--nearest", action="store_true", help="to the nearest one, not to all"
    )
    p.add_argument(
        "--to",
        action="append",
        required=True,
        metavar="PATH",
        help="a reference, as PATH; may be repeated",
    )
    p.add_argument(
        "--unlike",
        action="append",
        default=[],
        metavar="PATH",
        help="a reference that counts against, as PATH; may be repeated",
    )
    paths(p)

    p = command("people", "name the faces of the set and group the rest")
    paths(p)

    p = command("label", "state that the faces are, or are not, NAME")
    p.add_argument("--not", dest="negative", action="store_true")
    p.add_argument("name", metavar="NAME")
    faces(p)

    p = command("unlabel", "remove the labels on the faces")
    p.add_argument("--name", metavar="NAME", help="only those about this name")
    faces(p)

    p = command("rename", "rename a person in all labels")
    p.add_argument("old", metavar="OLD")
    p.add_argument("new", metavar="NEW")

    p = command("delete", "remove every label of a person")
    p.add_argument("name", metavar="NAME")

    p = command("darktable", "tag the photos of darktable's library with their people")
    p.add_argument("--configdir", metavar="DIR", help="darktable's, as its own flag")

    p = command("sync", "exchange labels with another host, both ways")
    p.add_argument(
        "host", metavar="HOST", help="as ssh takes it, or - for the other end of it"
    )

    return parser


def run(command: str, **arguments: Any) -> Any:
    """Runs a command and returns its JSON document."""
    # the model libraries are imported only by the commands that need them
    if command == "scan":
        from flashback.scan import scan

        return scan(**arguments)
    if command == "darktable":
        from flashback import darktable

        return darktable.sync(**arguments)
    if command == "sync":
        from flashback.sync import sync

        return sync(**arguments)
    from flashback import query

    return getattr(query, command)(**arguments)


def main() -> None:
    args = build_parser().parse_args()
    with contextlib.redirect_stdout(sys.stderr):  # libraries print to stdout
        document = run(**vars(args))
    print(json.dumps(document))
    sys.exit(args.command == "scan" and document["failed"] > 0)
