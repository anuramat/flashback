---
name: panel-test
description: how to test `darktable/flashback.lua` in a real darktable under Xvfb, driven from Lua, with a made-up store
metadata:
  type: reference
---

The panel has no automated test. It was tested like this in darktable
5.6.2 with the two patches that `docs/panel.md` asks for (last on
2026-12-07). In the agents' sandbox, the `sandbox-gui-testing` skill has
how to start darktable; see also [[darktable-real-check]].

**Setup**

- Photos: real JPEGs, so that darktable imports them. Outputs: made up,
  written with `store.save` under the photos' fingerprints; embeddings as
  2-D angle vectors, as in `tests/test_query.py`.
- `@flashback@`: a wrapper that runs the dev shell's python on a launcher
  which replaces `models.embed_text` and calls `cli.main()`. One that
  sleeps first shows the busy state.
- The test's code goes after the panel in `CONFIGDIR/luarc`: in the same
  chunk, it reaches the panel's locals, e.g. `sort`, `search`, `similar`,
  `group_bursts`, `like[i].value`. `similar(flags)` returns the button's
  function, so call `similar("")()`.

**Driving it from Lua**

- Run the test in `dt.control.dispatch(function() ... end)`, wait with
  `dt.control.sleep(ms)`, write what you find to a file. Lua can't quit
  darktable: ctrl+q, with the pointer over the window.
- `dt.collection[i]` is the grid in the order shown.
  `dt.database.import(dir)` doesn't change the collection: set a
  `DT_COLLECTION_PROP_FILMROLL` rule with `dt.gui.libs.collect.filter`.
- After `img:group_with`, the lighttable is stale until the collection is
  set again: `filter(filter())` with that same function.
- The colour label filter is a second rule,
  `DT_COLLECTION_PROP_COLORLABEL`: `0x80000008` is blue, `0x8001F000` "no
  label at all".
- Real clicks: take the positions from a screenshot. Move the pointer away
  between two of them, as a button's tooltip covers the button below it.
  Dragging the side panel's scrollbar works, the mouse wheel doesn't.

**When it's slow**

- Time the listing of `dt.collection` apart from the command, before you
  change flashback: without the second patch, it takes 19 s for 4000
  photos. Wall time comes from `io.popen("date +%s.%N")`, as `os.clock()`
  is the CPU time of all threads.
- `film[i]` takes 0.5 ms per call, which is why the panel keeps the list
  of a roll; `#film` and `img.blue` are cheap.
- A big collection: one small JPEG with 200 kB of random bytes appended
  per file. 4000 import in under a minute.
