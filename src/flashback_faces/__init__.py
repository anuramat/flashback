"""flashback-faces: a window on the faces of a set."""


def main() -> None:
    # GTK is loaded here and not on import: the process that makes the window's
    # calls imports the module of this function too, and needs no GTK
    from flashback_faces.window import main

    main()
