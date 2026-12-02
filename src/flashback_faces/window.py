"""A window on the faces of a set: name groups, confirm, reject and correct names.

It also finds a person by an image of their face.
"""

import argparse
import queue
import threading
from collections.abc import Callable
from functools import partial
from typing import Any, cast

import cairo
import gi

gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Gdk, Gio, GLib, GObject, Gtk, Pango  # noqa: E402

from flashback_faces.session import Action, Face, Outcome, Session, crops  # noqa: E402

CROP, ICON = 128, 48  # pixels of a crop in the grid and in the sidebar
# a crop that has not arrived is an empty square, a labelled face has a frame
CSS = """
.crop { background: alpha(currentColor, 0.1); margin: 3px; }
.labelled { outline: 3px solid #2ec27e; outline-offset: -3px; }
"""
# list item -> its image and the face it shows
Shown = dict[GObject.Object, tuple[Gtk.Image, str]]


class Worker:
    """A thread that makes calls in order and hands the main loop what they return.

    It lives as long as the process: exiftool dies with the thread that started it.
    """

    def __init__(self) -> None:
        self.calls: queue.SimpleQueue[tuple[Callable[[], Any], Callable[[Any], None]]]
        self.calls = queue.SimpleQueue()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self) -> None:
        while True:
            call, done = self.calls.get()
            GLib.idle_add(done, call())

    def submit(self, call: Callable[[], Any], done: Callable[[Any], None]) -> None:
        self.calls.put((call, done))


def scrolled(child: Gtk.Widget) -> Gtk.ScrolledWindow:
    return Gtk.ScrolledWindow(child=child, hscrollbar_policy=Gtk.PolicyType.NEVER)


class Window(Gtk.ApplicationWindow):
    def __init__(self, application: Gtk.Application, paths: list[str]) -> None:
        super().__init__(application=application, title="flashback-faces")
        self.set_default_size(1200, 800)
        self.session = Session(paths)
        # actions, refreshes and previews wait for one another, crops do not
        self.actions, self.cropper = Worker(), Worker()
        self.cropping = False  # a crops call is being made
        self.cells: Shown = {}  # of the grid
        self.icons: Shown = {}  # of the sidebar
        self.box = [0.0, 0.0, 0.0, 0.0]  # of the face whose photo is shown

        self.people = Gtk.SingleSelection(model=Gtk.StringList())
        self.chosen = self.people.connect("notify::selected", self.choose)
        self.sidebar = Gtk.ListView(
            model=self.people, factory=self.factory(self.row, self.bind_row, self.icons)
        )

        self.entry = Gtk.Entry(hexpand=True, placeholder_text="Name")
        self.entry.connect("activate", self.enter)
        self.names = Gtk.ListStore(str)
        self.entry.set_completion(Gtk.EntryCompletion(model=self.names, text_column=0))
        bar = Gtk.Box(spacing=6)
        bar.append(self.entry)
        # label, key in the grid, the action
        controls = (
            ("Confirm", Gdk.KEY_c, partial(self.session.decide, False)),
            ("Not this person", Gdk.KEY_n, partial(self.session.decide, True)),
            ("Forget", Gdk.KEY_Delete, self.session.forget),
        )
        self.buttons = []  # with the action of each
        self.keys = {}  # key in the grid -> action
        for label, key, action in controls:
            button = Gtk.Button(label=label)
            button.connect("clicked", lambda _button, action=action: self.act(action()))
            bar.append(button)
            self.buttons.append((button, action))
            self.keys[key] = action
        self.find = Gtk.Button()
        self.find.connect("clicked", self.find_face)
        bar.append(self.find)

        self.faces = Gtk.MultiSelection(model=Gtk.StringList())
        self.faces.connect("selection-changed", self.select)
        self.grid = Gtk.GridView(
            model=self.faces,
            factory=self.factory(self.crop, self.bind_face, self.cells),
            max_columns=32,
        )
        self.grid.connect("activate", self.view)
        grid_keys = Gtk.EventControllerKey()
        grid_keys.connect("key-pressed", self.grid_key)
        self.grid.add_controller(grid_keys)

        self.path = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.START)
        # focusable: the pane would keep Escape to itself if the focus fell to it
        self.photo = Gtk.Picture(can_shrink=True, vexpand=True, focusable=True)
        self.outline = Gtk.DrawingArea()
        self.outline.set_draw_func(self.draw_outline)
        photo = Gtk.Overlay(child=self.photo)
        photo.add_overlay(self.outline)
        view = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        view.append(self.path)
        view.append(photo)

        self.notice = Gtk.Label()
        self.stack = Gtk.Stack(vexpand=True)
        self.stack.add_named(self.notice, "empty")  # first: shown until a listing is
        self.stack.add_named(scrolled(self.grid), "grid")
        self.stack.add_named(view, "photo")
        self.status = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END)
        self.progress = Gtk.ProgressBar()
        GLib.timeout_add(100, self.pulse)
        main = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        for side in ("top", "bottom", "start", "end"):
            main.set_property(f"margin-{side}", 6)
        for widget in (bar, self.progress, self.stack, self.status):
            main.append(widget)
        self.set_child(
            Gtk.Paned(start_child=scrolled(self.sidebar), end_child=main, position=280)
        )

        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self.key)
        self.add_controller(keys)
        self.start(Action())

    def factory(
        self,
        widget: Callable[[], Gtk.Widget],
        bind: Callable[[Gtk.ListItem], None],
        shown: Shown,
    ) -> Gtk.SignalListItemFactory:
        """Makes the items of a list, and keeps track of the faces they show."""
        factory = Gtk.SignalListItemFactory()
        factory.connect("setup", lambda _factory, item: item.set_child(widget()))
        factory.connect("bind", lambda _factory, item: bind(item))
        factory.connect("unbind", lambda _factory, item: shown.pop(item))
        return factory

    def row(self) -> Gtk.Widget:
        row = Gtk.Box(spacing=8)
        row.append(self.crop(ICON))
        row.append(Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END))
        return row

    def bind_row(self, item: Gtk.ListItem) -> None:
        row = self.session.rows[item.get_position()]
        box = cast(Gtk.Box, item.get_child())
        cast(Gtk.Label, box.get_last_child()).set_label(row.caption)
        self.icons[item] = cast(Gtk.Image, box.get_first_child()), row.face.id
        self.paint(*self.icons[item])

    def crop(self, side: int = CROP) -> Gtk.Widget:
        image = Gtk.Image(
            pixel_size=side,
            css_classes=["crop"],
            halign=Gtk.Align.CENTER,
            valign=Gtk.Align.CENTER,  # a row of three lines is taller than its crop
        )
        image.set_size_request(side, side)
        return image

    def bind_face(self, item: Gtk.ListItem) -> None:
        face = self.session.rows[self.session.position].faces[item.get_position()]
        image = cast(Gtk.Image, item.get_child())
        (image.add_css_class if face.labelled else image.remove_css_class)("labelled")
        self.cells[item] = image, face.id
        self.paint(image, face.id)

    def paint(self, image: Gtk.Image, face: str) -> None:
        """The crop of a face: nothing until it arrives, an icon if there is none."""
        file = self.session.crops.get(face, "")
        if file:
            image.set_from_file(file)
        elif file is None:
            image.set_from_icon_name("image-missing")
        else:
            image.clear()

    def request_crops(self) -> None:
        """Asks for the next crops, one call at a time."""
        faces = self.session.wanted(face for _, face in self.cells.values())
        if faces and not self.cropping:
            self.cropping = True
            self.cropper.submit(partial(crops, faces), self.take_crops)

    def take_crops(self, files: dict[str, str | None]) -> None:
        self.cropping = False
        self.session.crops |= files
        for image, face in (*self.cells.values(), *self.icons.values()):
            if face in files:
                self.paint(image, face)
        self.request_crops()

    def act(self, action: Action | None) -> None:
        """Starts an action that is available, once it is confirmed."""
        if action and action.question:
            dialog = Gtk.AlertDialog(message=action.question, cancel_button=0)
            dialog.set_buttons(["Cancel", "Merge"])
            dialog.choose(
                self,
                None,
                lambda dialog, result: self.act(
                    action._replace(question="")
                    if dialog.choose_finish(result)
                    else None
                ),
            )
        elif action:
            self.start(action)

    def start(self, action: Action, then: Callable[[Any], None] | None = None) -> None:
        """Hands an action to its thread; `then` takes what its call returned."""
        self.actions.submit(self.session.start(action), partial(self.done, then=then))
        self.update()

    def done(self, outcome: Outcome, then: Callable[[Any], None] | None) -> None:
        listed = self.session.show(outcome)
        self.update()
        if listed:
            self.show_listing()
        elif then and not outcome.error:
            then(outcome.value)

    def pulse(self) -> bool:
        """Moves the progress bar while something runs; how far it is, nothing tells."""
        if self.session.running:
            self.progress.pulse()
        return True

    def update(self) -> None:
        """The action controls are sensitive when their action is available."""
        if not self.session.running:
            self.progress.set_fraction(0)
        for button, action in self.buttons:
            button.set_sensitive(action() is not None)
        if self.session.running and self.entry.get_focus_child():
            self.set_focus(None)  # an entry that turns insensitive keeps blinking
        self.entry.set_sensitive(not self.session.running)
        self.find.set_label("End search" if self.session.likeness else "Find face...")
        self.find.set_sensitive(not self.session.running)
        self.status.set_label(self.session.status)
        self.notice.set_label(self.session.notice)

    def show_listing(self) -> None:
        session = self.session
        with self.people.handler_block(self.chosen):
            captions = [row.caption for row in session.rows]
            self.people.set_model(Gtk.StringList.new(captions))
            self.people.set_selected(session.position)
        self.names.clear()
        for name in session.names:
            self.names.append([name])
        self.show_row()
        if session.row:
            self.sidebar.scroll_to(session.position, Gtk.ListScrollFlags.NONE, None)
            if session.row.name is not None:
                self.grid.grab_focus()

    def show_row(self) -> None:
        """The selected row: its faces in the grid, its name in the entry."""
        row = self.session.row
        faces = [face.id for face in row.faces] if row else []
        self.faces.set_model(Gtk.StringList.new(faces))
        self.entry.set_text((row and row.name) or "")
        self.stack.set_visible_child_name("grid" if row else "empty")
        if row and row.name is None:
            self.entry.grab_focus()
        self.request_crops()

    def choose(self, *_: Any) -> None:
        self.session.choose(self.people.get_selected())
        self.show_row()
        self.update()

    def select(self, *_: Any) -> None:
        selected = self.faces.get_selection()
        self.session.select(selected.get_nth(i) for i in range(selected.get_size()))
        self.update()

    def enter(self, entry: Gtk.Entry) -> None:
        self.act(self.session.enter(entry.get_text()))

    def find_face(self, *_: Any) -> None:
        """Ends the face search, or starts one with an image the user picks."""
        if self.session.likeness:
            self.act(self.session.search(None))
        else:
            dialog = Gtk.FileDialog(title="Image of the face to find")
            dialog.open(self, None, self.search)

    def search(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> None:
        try:
            file = cast(Gio.File, dialog.open_finish(result))
        except GLib.Error:  # dismissed
            return
        self.act(self.session.search(file.get_path()))

    def view(self, _grid: Gtk.GridView, position: int) -> None:
        face = self.session.rows[self.session.position].faces[position]
        self.start(self.session.view(face), partial(self.show_photo, face))

    def show_photo(self, face: Face, file: str) -> None:
        self.box = face.box
        self.photo.set_filename(file)
        self.path.set_label(face.path)
        self.outline.queue_draw()
        self.stack.set_visible_child_name("photo")
        self.photo.grab_focus()

    def draw_outline(
        self, _area: Gtk.DrawingArea, context: cairo.Context, width: int, height: int
    ) -> None:
        """The box of the face, on the photo as the picture fits it."""
        photo = self.photo.get_paintable()
        if not photo:
            return
        size = photo.get_intrinsic_width(), photo.get_intrinsic_height()
        scale = min(width / size[0], height / size[1])
        x1, y1, x2, y2 = (
            (area - side * scale) / 2 + fraction * side * scale
            for fraction, side, area in zip(
                self.box, size * 2, (width, height) * 2, strict=True
            )
        )
        context.rectangle(x1, y1, x2 - x1, y2 - y1)
        context.set_source_rgb(1, 0.8, 0)
        context.set_line_width(2)
        context.stroke()

    def grid_key(self, _controller: Any, key: int, _code: int, _state: Any) -> bool:
        if key in self.keys:
            self.act(self.keys[key]())
        return key in self.keys

    def key(
        self, _controller: Any, key: int, _code: int, state: Gdk.ModifierType
    ) -> bool:
        if key == Gdk.KEY_F5:
            self.start(Action())
        elif key == Gdk.KEY_f and state & Gdk.ModifierType.CONTROL_MASK:
            if self.find.get_sensitive():
                self.find_face()
        elif key != Gdk.KEY_Escape:
            return False
        elif self.stack.get_visible_child_name() == "photo":
            self.stack.set_visible_child_name("grid")
            self.grid.grab_focus()
        else:
            self.faces.unselect_all()
        return True


def main() -> None:
    parser = argparse.ArgumentParser(prog="flashback-faces", description=__doc__)
    parser.add_argument("paths", nargs="+", metavar="PATH", help="file or directory")
    paths = parser.parse_args().paths
    if "-" in paths:
        parser.error("- is not accepted")
    provider = Gtk.CssProvider()
    provider.load_from_string(CSS)
    Gtk.StyleContext.add_provider_for_display(
        cast(Gdk.Display, Gdk.Display.get_default()),
        provider,
        Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
    )
    application = Gtk.Application(flags=Gio.ApplicationFlags.NON_UNIQUE)
    application.connect("activate", lambda _: Window(application, paths).present())
    application.run(None)
