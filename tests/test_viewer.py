#!/usr/bin/env python3
"""Checks of the atlas: python tests/test_viewer.py. Needs `pip install lupa`, which brings LuaJIT, the engine OpenMW uses.

The mod's own scripts run against viewer/web/shim.lua, the strict stand-in for OpenMW that the testing page uses too.
"""
import json
import sys
from pathlib import Path

import numpy as np
from lupa import luajit21 as lupa

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import build_atlas as build  # noqa: E402


def tiny():
    """A small atlas: a world of two lands, one with a region in it and a town with two maps."""
    tex = lambda n, w, h: dict(path=n, w=w, h=h)
    light = dict(texture=tex("lit", 40, 40), x=0, y=0, w=500, h=1000)
    sheet = lambda i, t, up, **k: dict(id=i, title=t, parent=up, texture=tex(i, 1000, 1000), width=1000, height=1000, plate=dict(x=100, y=100, w=800, h=800),
                                       cells=[0, 0, 8, 8], areas=[], points=[], **k)
    world, land = sheet("world", "World", None), sheet("land", "Land", "world")
    world["areas"] = [dict(name="Land", target="land", light=light), dict(name="Other", target="other", light=light)]
    world["grid"] = dict(w=4, h=2, rows=[[2, 1, 4, 2], [1, 0, 2, 1, 4, 2]])
    land["points"] = [dict(name="Town", x=300, y=300, r=20, target="town", tag=dict(x=330, y=290, w=90, h=20),
                           piece=dict(still=tex("still", 150, 60), lit=tex("still_lit", 150, 60), x=275, y=270, w=150, h=60))]
    land["areas"] = [dict(name="Other", target="other", light=light)]
    land["grid"] = dict(w=4, h=1, rows=[[3, 0, 4, 1]])
    towns = [dict(id=i, title=i, parent="land", texture=tex(i, 600, 400), width=600, height=400, set=["town", "town2"]) for i in ("town", "town2")]
    return dict(root="world", maps={m["id"]: m for m in [world, land, sheet("other", "Other", "world")] + towns}, marks=dict(here=tex("here", 8, 8)))


class Game:
    """The mod in a pretend game. `log` holds errors, sounds and messages; `painted` the widgets by element."""

    def __init__(self, data=None, w=1600, h=900):
        self.lua, self.log, self.painted = lupa.LuaRuntime(unpack_returned_tuples=True), [], {}
        g, data = self.lua.globals(), data or tiny()
        names = {m["texture"]["path"] for m in data["maps"].values()} | {q["light"]["texture"]["path"] for m in data["maps"].values() for q in m.get("areas", [])} \
            | {q["piece"][k]["path"] for m in data["maps"].values() for q in m.get("points", []) if q.get("piece") for k in ("still", "lit")} \
            | {q["path"] for q in data["marks"].values()}
        g.HOST = self.lua.table(paint=lambda i, s: self.painted.__setitem__(i, json.loads(s)), destroy=lambda i: self.painted.pop(i, None),
                                log=lambda k, t: self.log.append((k, str(t))), pictures=self.lua.table_from({n: True for n in names}))
        code = {f"scripts.TamrielAtlas.{n}": (HERE / "viewer/mod/scripts/TamrielAtlas" / f"{n}.lua").read_text("utf8") for n in ("core", "view", "player")}
        code["scripts.TamrielAtlas.data"] = "return " + build.lua(data)
        g.SOURCES = self.lua.table_from(code)
        self.lua.execute((HERE / "viewer/web/shim.lua").read_text("utf8"))
        self.g = g.GAME
        self.g.screen(w, h)
        self.g.player(1, 7, True)
        self.g.start()
        self.key("n")
        self.run()

    def run(self, seconds=1.0):
        for _ in range(int(seconds * 60)):
            self.g.frame(1 / 60)
        errors = [t for k, t in self.log if k == "error"]
        assert not errors, errors[0]

    def key(self, symbol, code=0):
        self.g.key(code, symbol)

    @property
    def state(self):
        return json.loads(self.g.state())

    def at(self, x, y):
        """A spot on the sheet, as a position in the view."""
        s = self.state
        return (x - s["x"]) * s["s"] + s["w"] / 2, (y - s["y"]) * s["s"] + s["h"] / 2

    def send(self, name, x, y, button=None):
        """A mouse event on the clear sheet over the map; its corner is taken as (0, 0)."""
        for i, d in list(self.painted.items()):
            for c in d.get("ch", []):
                if c.get("name") == "catcher":
                    return self.g.mouse(i, c["k"], name, x, y, button, self.lua.eval("function() return 0, 0 end"))
        raise AssertionError("there is no map to click")

    def hover(self, x, y):
        self.send("mouseMove", *self.at(x, y))
        self.run(.5)

    def click(self, x, y, button=1):
        p = self.at(x, y)
        self.send("mouseMove", *p), self.send("mousePress", *p, button), self.send("mouseRelease", *p, button)
        self.run()

    def words(self):
        out = []

        def walk(d):
            if "el" in d:
                d = self.painted[d["el"]]
            if d.get("txt"):
                out.append(d["txt"])
            for c in d.get("ch", []):
                walk(c)
        walk(next(d for d in self.painted.values() if d.get("name") == "window"))
        return out

    def press_button(self, text):
        for i, d in list(self.painted.items()):
            if d.get("name") == "button" and d["ch"][0]["txt"] == text:
                for e in ("mousePress", "mouseRelease"):
                    self.g.mouse(i, "w", e, 0, 0, 1, self.lua.eval("function() return 0, 0 end"))
                return self.run()
        raise AssertionError(f"no button {text}")


def test_opens_where_the_player_is():
    g = Game()
    assert g.state["map"] == "land", g.state                     # cell 1, 7 is on Land
    g.key("n"), g.run()
    assert not g.g.isOpen()
    g.g.player(100, 100, True), g.key("n"), g.run()
    assert g.state["map"] == "world"                             # and this is nowhere


def test_indoors_keeps_the_last_place():
    g = Game()
    g.key("n"), g.run(), g.g.player(0, 0, False), g.key("n"), g.run()
    assert g.state["map"] == "land"


def test_hover_and_click_go_inwards():
    g = Game()
    g.press_button("World")
    g.hover(200, 200)
    assert g.state["over"] == "Land" and "Land" in g.words()
    g.hover(800, 200)
    assert g.state["over"] == "Other"
    g.hover(150, 800)                                            # sea
    assert "over" not in g.state
    g.click(200, 200)
    assert g.state["map"] == "land"
    g.click(300, 300)                                            # the town, before the land under it
    assert g.state["map"] == "town"


def test_ways_out():
    g = Game()
    g.click(300, 300)
    g.click(300, 200, 3)                                         # right-click
    assert g.state["map"] == "land"
    g.key("backspace", 42), g.run()
    assert g.state["map"] == "town"
    g.press_button("World")
    assert g.state["map"] == "world"
    g.press_button("Back")
    assert g.state["map"] == "town"
    g.click(300, 200, 3), g.click(500, 500, 3), g.click(500, 500, 3)      # no further than the outermost
    assert g.state["map"] == "world"


def test_back_returns_to_the_same_view():
    g = Game()
    g.hover(300, 300)
    for _ in range(4):
        g.g.wheel(1), g.run(.5)
    before = g.state
    g.click(300, 300), g.press_button("Back")
    for k in "xys":
        assert abs(g.state[k] - before[k]) < .5, (k, before, g.state)


def test_a_town_lights_up_with_its_name():
    g = Game()
    g.click(300, 300) if g.state["map"] == "world" else None
    g.run()
    assert g.state["map"] == "land"

    def pieces():
        return {c["img"]: c for d in g.painted.values() for c in d.get("ch", []) if str(c.get("img", "")).startswith("still")}
    g.send("mouseMove", *g.at(700, 700))
    g.run()
    assert set(pieces()) == {"still"}
    small = pieces()["still"]["s"][0]
    g.send("mouseMove", *g.at(400, 300))                         # on the name, well away from the sign
    g.run()
    assert set(pieces()) == {"still_lit"} and pieces()["still_lit"]["s"][0] > 1.1 * small
    g.click(400, 300)
    g.run()
    assert g.state["map"] == "town"


def test_maps_of_one_town():
    g = Game()
    g.click(300, 300)
    assert "1 of 2" in g.words()
    g.press_button("Next")
    assert g.state["map"] == "town2"
    g.press_button("Next")
    assert g.state["map"] == "town"
    g.press_button("Back")                                       # turning pages isn't going anywhere
    assert g.state["map"] == "land"


def test_zoom_keeps_the_spot_under_the_cursor():
    g = Game(w=800, h=900)                                       # filled by the map, which would be centred otherwise
    g.hover(520, 480)
    p = g.at(520, 480)
    for _ in range(5):
        g.g.wheel(1)
        for _ in range(20):
            g.run(1 / 60)
            q = g.at(520, 480)
            assert abs(p[0] - q[0]) + abs(p[1] - q[1]) < 1.5, (p, q)
    s = g.state["s"]
    for _ in range(40):
        g.g.wheel(1), g.run(.1)
    assert 1.59 < g.state["s"] <= 1.61 and s > 1
    for _ in range(60):
        g.g.wheel(-1), g.run(.1)
    s = g.state
    assert abs(s["s"] - min(s["w"], s["h"]) / 1000) < .002 and abs(s["x"] - 500) < .5


def test_dragging_moves_and_does_not_click():
    g = Game()
    g.hover(300, 300)
    for _ in range(6):
        g.g.wheel(1), g.run(.3)
    before, p = g.state, g.at(300, 300)
    g.send("mousePress", *p, 1)                                  # begun on the town
    for i in range(20):
        g.send("mouseMove", p[0] - 5 * i, p[1] - 3 * i, 1)
    g.send("mouseRelease", p[0] - 95, p[1] - 57, 1), g.run()
    after = g.state
    assert after["map"] == "land" and abs(after["x"] - before["x"] - 95 / before["s"]) < 1
    for i in range(400):                                         # never past the edge of the sheet
        g.send("mousePress", 100, 100, 1), g.send("mouseMove", 0, 0, 1), g.send("mouseRelease", 0, 0, 1)
    s = g.state
    assert s["x"] + s["w"] / 2 / s["s"] <= 1000.5


def test_escape_closes_and_nothing_is_left_behind():
    g = Game()
    g.key("escape"), g.run()
    assert not g.g.isOpen()
    g.key("n"), g.run()
    start = g.g.count()
    for _ in range(12):
        g.click(300, 300), g.press_button("Back")
    assert g.g.count() == start, (start, g.g.count())
    for _ in range(5):
        g.key("n"), g.run(.2)
    assert not [i for i, d in g.painted.items() if d.get("name") in ("bar", "sheet", "button")]


def test_every_screen():
    for w, h in ((1024, 768), (1280, 800), (2560, 1440), (640, 400)):
        g = Game(w=w, h=h)
        s = g.state
        assert 0 < s["s"] <= 1.61 and s["w"] < w and s["h"] < h


def test_a_whole_map_stays_whole_when_the_window_changes():
    g = Game()
    corner = next((i, c["k"]) for i, d in g.painted.items() if d.get("name") == "window" for c in d["ch"] if c.get("name") == "corner")
    zero = g.lua.eval("function() return 0, 0 end")
    for name, x, y in (("mousePress", 900, 800), ("mouseMove", 500, 500), ("mouseRelease", 500, 500)):
        g.g.mouse(*corner, name, x, y, 1, zero)
    g.run()
    s = g.state
    assert s["w"] < 1000 and abs(s["s"] - min(s["w"], s["h"]) / 1000) < .002, s


def test_the_stand_in_is_strict():
    # Reached through a script of the mod, as only those can use `require`.
    for name, src in (("prop", "props = { colour = 1 }"), ("event", "events = { mouseWheeled = 1 }"), ("field", "event = {}")):
        h = Game.__new__(Game)
        h.log, h.painted = [], {}
        text = (HERE / "viewer/mod/scripts/TamrielAtlas/view.lua").read_text("utf8").replace("props = { relativeSize = v2(1, 1), propagateEvents = false }", src if name == "prop" else "props = {}, " + src, 1)
        lua = lupa.LuaRuntime(unpack_returned_tuples=True)
        q = lua.globals()
        q.HOST = lua.table(paint=lambda *a: None, destroy=lambda *a: None, log=lambda k, t: h.log.append((k, str(t))), pictures=lua.table_from({}))
        q.SOURCES = lua.table_from({"scripts.TamrielAtlas.core": (HERE / "viewer/mod/scripts/TamrielAtlas/core.lua").read_text("utf8"), "scripts.TamrielAtlas.view": text,
                                    "scripts.TamrielAtlas.player": (HERE / "viewer/mod/scripts/TamrielAtlas/player.lua").read_text("utf8"), "scripts.TamrielAtlas.data": "return " + build.lua(tiny())})
        lua.execute((HERE / "viewer/web/shim.lua").read_text("utf8"))
        q.GAME.start(), q.GAME.key(0, "n"), q.GAME.frame(.02)
        assert any(k == "error" for k, _ in h.log), name


def test_sections():
    """Every sizeable place of the sample is in the section it should be."""
    sections = json.loads((HERE / "data/morrowind.json").read_text("utf8"))["sections"]
    ids = [None] + [s["id"] for s in sections]
    rows = json.loads((HERE / "data/sample-places.json").read_text("utf8"))["places"]["1"]
    where = {n: ids[build.section_at(sections, x / 8192, y / 8192)] for n, x, y, *_ in rows}
    assert None not in where.values(), [n for n, v in where.items() if v is None]
    wanted = dict(solstheim="Raven Rock, Skaal Village, Thirsk, Fort Frostmoth",
                  vvardenfell="Vivec, Balmora, Ald'ruhn, Sadrith Mora, Gnisis, Dagon Fel, Tel Branora, Ebonheart, Molag Mar, Khuul, Tel Mora, Seyda Neen, Tel Fyr, Tel Aruhn",
                  west="Old Ebonheart, Almas Thirr, Narsis, Bal Foyen, Othrenis, Nanaav, Roa Dyr, Varon, Tilmeth, Teyn, Gol Mok, Ikinammassu, Ministry of Doctrine, Hlerynhul, Firemoth Legion Fort, Bodrum",
                  east="Necrom, Port Telvannis, Firewatch, Helnim, Akamora, Darvonis, Gorne, Bahrammu, Tel Rivus, Nivalis, Mount Aras, Nerayn, Morandano, Idaverrano, Dreynim, Denaven Manor, Tel Oren, Ammar")
    for section, names in wanted.items():
        for n in names.split(", "):
            assert where[n] == section, (n, where[n], section)


def test_lookup_and_highlight():
    ext = build.Box((0, 0, 10, 6))
    own, land = np.zeros((96, 160), np.uint8), np.zeros((96, 160), np.float32)
    own[:, :80], own[:, 80:] = 1, 2
    land[20:70, 20:140] = 1
    g = build.lookup(own, land, ext)
    assert (g["w"], g["h"], len(g["rows"])) == (40, 24, 24) and all(r[-2] == 40 for r in g["rows"])

    def at(x, y):
        r = g["rows"][int(y * 4)]
        return next(r[i + 1] for i in range(0, len(r), 2) if int(x * 4) + 1 <= r[i])
    assert at(3, 3) == 1 and at(7, 3) == 2 and at(1.0, 3) == 1
    im, x, y, w, h = build.highlight(own == 1, land, (100, 50, 1000, 600))
    a = np.asarray(im)[..., 3]
    assert x < 100 + 125 and 100 + 500 < x + w < 100 + 560, (x, w)           # from the coast to the border, and its glow
    assert a[a.shape[0] // 2, a.shape[1] // 2] > 30 and a[0].max() < 60


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name[5:].replace("_", " "))
