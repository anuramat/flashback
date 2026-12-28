---
name: faces-window-test
description: how to run, drive and screenshot the `flashback-faces` window without a display, with fake models
metadata:
  type: reference
---

The widgets have no automated tests, and a run under Xvfb has caught a
real bug (`Gtk.Paned` swallowing Escape in the photo view): after changing
`src/flashback_faces/window.py`, do one. In the agents' sandbox, the
`sandbox-gui-testing` skill has the general part.

```sh
nix shell nixpkgs#xvfb nixpkgs#xdotool nixpkgs#imagemagick -c nix develop .#rocm -c sh -c '
  export GSK_RENDERER=cairo GDK_BACKEND=x11 DISPLAY=:77
  Xvfb :77 -screen 0 1300x850x24 -nolisten tcp & sleep 1
  python launcher.py "$PHOTOS" & sleep 12
  xdotool mousemove 100 90 click 1; import -window root out.png'
```

**The launcher**, a script that patches things and then calls the
window's `main`:

- Data without model weights: patch `flashback.models` with the fakes of
  `tests/conftest.py` and call `flashback.scan.scan(paths)`, with
  `FLASHBACK_HOME` and `XDG_CACHE_HOME` in a scratch directory.
- The window makes its calls in a spawned process, which imports the
  launcher too: put everything under `if __name__ == "__main__":`, and
  patch `flashback.models` in that process as well.
- Don't name a script next to it like a module of the standard library
  (`profile.py`).
- The file dialog can't be driven reliably: replace `Gtk.FileDialog.open`
  with `lambda self, parent, cancellable, done: done(self, None)`, and
  `open_finish` with one that returns `Gio.File.new_for_path(...)`.
- Busy states: wrap `query.people` or `query.likeness` in a
  `time.sleep`. Freezes: a `GLib.timeout_add` tick of 50 ms that logs gaps
  over 0.25 s.
- To close the window, `get_windows()[0].close()` on a timer: `xdotool
  windowquit` needs a window manager.

**Input:** keys go to the window under the pointer. Send a sequence of
keys in one `xdotool` call, as the first key of a second call can arrive
as another one. A tooltip shows after a small move and 3 s. Popups, e.g.
an entry's completion, render blank.

**Clipboard and Wayland:** GTK's X11 backend never delivers a large image
(12 MB), which isn't the window's bug. Headless sway is the closer check:
`WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman sway
-c EMPTY_FILE`, with a short `XDG_RUNTIME_DIR`, `wl-copy -t image/png`,
`grim` for screenshots, and `wtype -s 300 -M ctrl -s 100 -k v -s 100 -m
ctrl -s 300`, which loses keys without the pauses.
