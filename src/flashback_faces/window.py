"""A window on the faces of a set: name groups, confirm, reject and correct names.

It also finds a person by an image of their face.
"""

import argparse
import multiprocessing
import queue
import threading
from collections.abc import Callable
from functools import partial
from typing import Any, cast

import cairo
import gi
import numpy as np

gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import (  # noqa: E402
    Gdk,
    Gio,
    GLib,
    GObject,
    Gtk,
    Pango,
    PangoCairo,
)

from flashback_faces.session import (  # noqa: E402
    FILTERS,
    Action,
    Face,
    Outcome,
    Session,
    crops,
    relay,
    serve,
)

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
        # The actions' thread only waits: a process makes their calls. A thread
        # that groups faces or loads the models keeps the interpreter to itself,
        # and the window would not even repaint. The process is started afresh,
        # as a copy of this one would hold GTK's state.
        spawn = multiprocessing.get_context("spawn")
        self.remote, served = spawn.Pipe()
        spawn.Process(target=serve, args=(served,), daemon=True).start()
        served.close()  # ours: the wait for an answer ends if the process dies
        self.cropping = False  # a crops call is being made
        self.cells: Shown = {}  # of the grid
        self.icons: Shown = {}  # of the sidebar
        self.shot = ""  # the path of the photo that is shown
        self.pictured: list[Face] = []  # the faces of that photo

        self.people = Gtk.SingleSelection(model=Gtk.StringList())
        self.chosen = self.people.connect("notify::selected", self.choose)
        self.sidebar = Gtk.ListView(
            model=self.people, factory=self.factory(self.row, self.bind_row, self.icons)
        )

        self.entry = Gtk.Entry(hexpand=True, placeholder_text="Name")
        self.entry.connect("activate", self.enter)
        self.entry.connect("changed", lambda _entry: self.update())
        self.names = Gtk.ListStore(str)
        self.entry.set_completion(Gtk.EntryCompletion(model=self.names, text_column=0))
        bar = Gtk.Box(spacing=6)
        bar.append(self.entry)
        # what the grid shows of a person, on a line of its own with Delete person
        person = Gtk.Box(spacing=6)
        filters = Gtk.Box(css_classes=["linked"], hexpand=True)
        person.append(filters)
        self.filters = []
        for choice in FILTERS:
            toggle = Gtk.ToggleButton(label=choice, active=not self.filters)
            toggle.set_group(self.filters[0] if self.filters else None)
            toggle.connect("toggled", self.sift, choice)
            filters.append(toggle)
            self.filters.append(toggle)
        # label, key in the grid or the photo, the action, the line it is on
        controls = (
            ("Rename", None, self.rename, bar),  # F2, wherever the focus is
            ("Confirm", Gdk.KEY_c, partial(self.session.decide, False), bar),
            ("Not this person", Gdk.KEY_n, partial(self.session.decide, True), bar),
            ("Forget", Gdk.KEY_Delete, self.session.forget, bar),
            ("Delete person", None, self.session.delete, person),
        )
        self.buttons = []  # with the action of each
        self.keys = {}  # key -> action
        for label, key, action, line in controls:
            button = Gtk.Button(label=label)
            button.connect("clicked", lambda _button, action=action: self.act(action()))
            line.append(button)
            self.buttons.append((button, action))
            if key:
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

        self.path = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.START)
        # focusable: the pane would keep Escape to itself if the focus fell to it
        self.photo = Gtk.Picture(can_shrink=True, vexpand=True, focusable=True)
        for widget in (self.grid, self.photo):  # where the keys of the actions act
            action_keys = Gtk.EventControllerKey()
            action_keys.connect("key-pressed", self.action_key)
            widget.add_controller(action_keys)
        self.outline = Gtk.DrawingArea(has_tooltip=True)
        self.outline.set_draw_func(self.draw_outlines)
        self.outline.connect("query-tooltip", self.describe)
        click = Gtk.GestureClick()
        click.connect("pressed", self.go)
        self.outline.add_controller(click)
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
        for widget in (bar, person, self.progress, self.stack, self.status):
            main.append(widget)
        self.set_child(
            Gtk.Paned(start_child=scrolled(self.sidebar), end_child=main, position=280)
        )

        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self.key)
        self.add_controller(keys)
        # before the name entry takes Ctrl+A, which it keeps for a text it has,
        # and Ctrl+V, which it keeps for a clipboard without an image
        early = Gtk.EventControllerKey(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        early.connect("key-pressed", self.early_key)
        self.add_controller(early)
        self.start(Action())

    @property
    def viewing(self) -> bool:
        """Whether the photo view is open."""
        return self.stack.get_visible_child_name() == "photo"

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
        face = row.face.id if row.face else ""
        self.icons[item] = cast(Gtk.Image, box.get_first_child()), face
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
        face = self.session.shown[item.get_position()]
        image = cast(Gtk.Image, item.get_child())
        (image.add_css_class if face.labelled else image.remove_css_class)("labelled")
        image.set_tooltip_text(face.details)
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
            # a question begins with the verb of what it asks about
            dialog.set_buttons(["Cancel", action.question.split()[0]])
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
        call = partial(relay, self.remote, action, self.session.start(action))
        self.actions.submit(call, partial(self.done, then=then))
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
        for name in session.counts:
            self.names.append([name])
        self.show_row()
        self.pictured = session.on(self.shot)
        self.outline.queue_draw()
        if session.row:
            self.sidebar.scroll_to(session.position, Gtk.ListScrollFlags.NONE, None)
            if session.row.name is not None:
                (self.photo if self.viewing else self.grid).grab_focus()

    def show_faces(self) -> None:
        """The faces of the selected row that the filter lets through, in the grid."""
        faces = [face.id for face in self.session.shown]
        self.faces.set_model(Gtk.StringList.new(faces))
        self.request_crops()

    def show_row(self) -> None:
        """The selected row: its faces in the grid, its name in the entry."""
        row = self.session.row
        self.show_faces()
        self.entry.set_text((row and row.name) or "")
        if not self.viewing:  # an action leaves the photo open
            self.stack.set_visible_child_name("grid" if row else "empty")
        if row and row.name is None:
            self.entry.grab_focus()

    def choose(self, *_: Any) -> None:
        self.session.choose(self.people.get_selected())
        self.show_row()
        self.update()

    def sift(self, toggle: Gtk.ToggleButton, choice: str) -> None:
        if toggle.get_active() and choice != self.session.filter:
            self.session.sift(choice)
            self.show_faces()
            self.update()

    def select(self, *_: Any) -> None:
        selected = self.faces.get_selection()
        self.session.select(selected.get_nth(i) for i in range(selected.get_size()))
        self.update()
        self.outline.queue_draw()  # the selected faces stand out on the photo

    def enter(self, entry: Gtk.Entry) -> None:
        self.act(self.session.enter(entry.get_text()))

    def rename(self) -> Action | None:
        return self.session.rename(self.entry.get_text())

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

    def paste(self, clipboard: Gdk.Clipboard, result: Gio.AsyncResult) -> None:
        """Starts a face search with the image of the clipboard."""
        texture = cast(Gdk.Texture, clipboard.read_texture_finish(result))
        downloader = Gdk.TextureDownloader.new(texture)
        downloader.set_format(Gdk.MemoryFormat.R8G8B8)
        data, stride = downloader.download_bytes()
        height, width = texture.get_height(), texture.get_width()
        rows = np.frombuffer(cast(bytes, data.get_data()), np.uint8)
        pixels = rows.reshape(height, stride)[:, : width * 3]
        self.act(self.session.search(pixels.reshape(height, width, 3)))

    def view(self, _grid: Gtk.GridView, position: int) -> None:
        self.faces.select_item(position, True)  # it is the one that stands out
        face = self.session.shown[position]
        if action := self.session.view(face):
            self.start(action, partial(self.show_photo, face))

    def show_photo(self, face: Face, file: str) -> None:
        self.shot, self.pictured = face.path, self.session.on(face.path)
        self.photo.set_filename(file)
        self.path.set_label(face.path)
        self.outline.queue_draw()
        self.stack.set_visible_child_name("photo")
        self.photo.grab_focus()

    def placed(self, box: list[float]) -> tuple[float, float, float, float]:
        """A box of the photo as the picture fits it: its corner, width and height."""
        photo = cast(Gdk.Paintable, self.photo.get_paintable())
        size = photo.get_intrinsic_width(), photo.get_intrinsic_height()
        area = self.outline.get_width(), self.outline.get_height()
        scale = min(area[0] / size[0], area[1] / size[1])
        x1, y1, x2, y2 = (
            (area - side * scale) / 2 + fraction * side * scale
            for fraction, side, area in zip(box, size * 2, area * 2, strict=True)
        )
        return x1, y1, x2 - x1, y2 - y1

    def draw_outlines(
        self, area: Gtk.DrawingArea, context: cairo.Context, _width: int, _height: int
    ) -> None:
        """The box of every face of the photo, with its name; the selected stand out."""
        for face in self.pictured:
            x, y, width, height = self.placed(face.box)
            selected = face in self.session.selected
            context.set_source_rgb(*((1, 0.8, 0) if selected else (1, 1, 1)))
            context.set_line_width(3 if selected else 1)
            context.rectangle(x, y, width, height)
            context.stroke()
            # the name under the box, on a backdrop; above the edge of the picture
            name = area.create_pango_layout(face.caption)
            wide, high = name.get_pixel_size()
            top = min(y + height, area.get_height() - high)
            context.rectangle(x, top, wide, high)
            context.set_source_rgba(0, 0, 0, 0.6)
            context.fill()
            context.set_source_rgb(1, 1, 1)
            context.move_to(x, top)
            PangoCairo.show_layout(context, name)

    def face_at(self, x: float, y: float) -> Face | None:
        """The face of the photo under the pointer; the smallest, if boxes overlap."""

        def size(face: Face) -> float:
            left, top, width, height = self.placed(face.box)
            inside = left <= x <= left + width and top <= y <= top + height
            return width * height if inside else float("inf")

        face = min(self.pictured, key=size, default=None)
        return face if face and size(face) < float("inf") else None

    def describe(
        self, _area: Any, x: int, y: int, _keyboard: bool, tooltip: Gtk.Tooltip
    ) -> bool:
        face = self.face_at(x, y)
        tooltip.set_text(face and face.details)
        return face is not None

    def go(self, _gesture: Any, _presses: int, x: float, y: float) -> None:
        """A click on a face of the photo selects it, in the row that lists it."""
        face = self.face_at(x, y)
        if not face:
            return
        self.filters[0].set_active(True)
        self.session.go(face)
        with self.people.handler_block(self.chosen):
            self.people.set_selected(self.session.position)
        self.show_row()
        self.faces.select_item(self.session.shown.index(face), True)
        self.sidebar.scroll_to(self.session.position, Gtk.ListScrollFlags.NONE, None)

    def action_key(self, _controller: Any, key: int, _code: int, _state: Any) -> bool:
        if key in self.keys:
            self.act(self.keys[key]())
        return key in self.keys

    def early_key(
        self, _controller: Any, key: int, _code: int, state: Gdk.ModifierType
    ) -> bool:
        clipboard = self.get_clipboard()
        named = self.entry.get_focus_child() and self.entry.get_text()
        if not state & Gdk.ModifierType.CONTROL_MASK:
            return False
        if key == Gdk.KEY_a and not named:
            self.faces.select_all()
        # a clipboard without an image is the name entry's, which pastes its text
        elif key == Gdk.KEY_v and clipboard.get_formats().contain_gtype(Gdk.Texture):
            clipboard.read_texture_async(None, self.paste)
        else:
            return False
        return True

    def key(
        self, _controller: Any, key: int, _code: int, state: Gdk.ModifierType
    ) -> bool:
        if key == Gdk.KEY_F5:
            self.start(Action())
        elif key == Gdk.KEY_F2:
            self.act(self.rename())
        elif key == Gdk.KEY_f and state & Gdk.ModifierType.CONTROL_MASK:
            if self.find.get_sensitive():
                self.find_face()
        elif key != Gdk.KEY_Escape:
            return False
        elif self.viewing:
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
