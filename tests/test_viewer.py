#!/usr/bin/env python3
"""Checks of the atlas: python tests/test_viewer.py. Needs `pip install lupa`, which brings LuaJIT, the engine OpenMW uses.

The mod's own scripts run against viewer/web/shim.lua, the strict stand-in for OpenMW that the testing page uses too.
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
from lupa import luajit21 as lupa
from PIL import Image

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
    return dict(root="world", maps={m["id"]: m for m in [world, land, sheet("other", "Other", "world")] + towns}, marks=dict(here=tex("here", 8, 8), up=dict(tex("up", 600, 240), pad=20), up_lit=tex("up_lit", 600, 240),
                           zoom=dict(tex("zoom", 216, 920), pad=20, button=88, track=236), **{n: tex(n, 120, 120) for n in ("zoom_in", "zoom_out", "stone", "stone_lit")}))


class Game:
    """The mod in a pretend game. `log` holds errors, sounds and messages; `painted` the widgets by element."""

    def __init__(self, data=None, w=1600, h=900, stored=None):
        self.lua, self.log, self.painted = lupa.LuaRuntime(unpack_returned_tuples=True), [], {}
        g, data = self.lua.globals(), data or tiny()
        names = {m["texture"]["path"] for m in data["maps"].values()} | {q["light"]["texture"]["path"] for m in data["maps"].values() for q in m.get("areas", [])} \
            | {q["piece"][k]["path"] for m in data["maps"].values() for q in m.get("points", []) if q.get("piece") for k in ("still", "lit", "faint") if q["piece"].get(k)} \
            | {q["path"] for q in data["marks"].values()}
        g.HOST = self.lua.table(paint=lambda i, s: self.painted.__setitem__(i, json.loads(s)), destroy=lambda i: self.painted.pop(i, None),
                                log=lambda k, t: self.log.append((k, str(t))), pictures=self.lua.table_from({n: True for n in names}))
        g.HOST.stored = self.lua.table_from(stored or {}, recursive=True)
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

    def stored(self):
        """What the mod has stored, to start another game with."""
        plain = lambda t: {k: plain(v) for k, v in t.items()} if lupa.lua_type(t) == "table" else t
        return plain(self.lua.globals().HOST.stored)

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
    core = g.lua.eval("function(x, y) local c = GAME.core(); c:setPlayer(x, y); return c:home() end")
    assert core(100, 100) == "world"                             # and this is nowhere


def test_indoors_keeps_the_last_place():
    g = Game()
    g.g.player(100, 100, False), g.run()
    assert g.lua.eval("function() return GAME.core():home() end")() == "land"


def zoomed_in():
    """A game in which Land has been zoomed into and dragged."""
    g = Game()
    g.hover(300, 300)
    for _ in range(6):
        g.g.wheel(1), g.run(.3)
    g.send("mousePress", 400, 400, 1), g.send("mouseMove", 420, 470, 1), g.send("mouseRelease", 420, 470, 1), g.run()
    return g


def same(a, b):
    return a["map"] == b["map"] and all(abs(a[k] - b[k]) < .01 for k in "xys")


def test_opens_as_it_was_closed():
    """The same map, spot and zoom, wherever the player has gone meanwhile, and Back still works."""
    for key in ("n", "escape"):
        g = zoomed_in()
        before = g.state
        assert before["s"] > 1 and abs(before["x"] - 500) > 20 and abs(before["y"] - 500) > 20
        g.key(key), g.run()
        assert not g.g.isOpen()
        g.g.player(100, 100, True), g.key("n"), g.g.frame(1 / 60)
        assert same(g.state, before), (before, g.state)          # at once, not by gliding there
        g.run()
        assert same(g.state, before), (before, g.state)
    g.press_button("World")
    g.key("n"), g.run(), g.key("n"), g.run()
    assert g.state["map"] == "world"
    g.press_button("Back")
    assert same(g.state, before), (before, g.state)


def test_closed_while_still_zooming():
    g = zoomed_in()
    g.g.wheel(-2), g.key("n"), g.run(), g.key("n"), g.run()
    closed = g.state
    g = zoomed_in()
    g.g.wheel(-2), g.run()
    assert same(g.state, closed), (g.state, closed)              # where the zoom was going


def test_remembers_after_the_game_is_started_again():
    g = zoomed_in()
    before = g.state
    g.key("n"), g.run()
    assert same(Game(stored=g.stored()).state, before)
    data = tiny()                                                # a newer version, with a larger picture of Land
    land = data["maps"]["land"]
    land.update(width=2000, height=2000, plate=dict(x=200, y=200, w=1600, h=1600))
    now = Game(data, stored=g.stored()).state
    assert abs(now["x"] / 2 - before["x"]) < .01 and abs(now["s"] * 2 - before["s"]) < .01, (before, now)
    g = Game()                                                   # shown whole, it fits another screen too
    g.key("n"), g.run()
    s = Game(w=1024, h=768, stored=g.stored()).state
    assert s["map"] == "land" and abs(s["s"] - min(s["w"], s["h"]) / 1000) < .002


def test_a_remembered_map_that_is_gone():
    g = Game(stored=dict(TamrielAtlasMemory=dict(last=dict(map="removed", x=.5, y=.5, s=2000))))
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


def test_the_way_up_stays_in_the_corner():
    """The button in the bottom right corner: one level out, on every map but the outermost, at every zoom, and never the land under it."""
    g = Game()

    def corner():
        s = g.state
        return s["w"] - 60, s["h"] - 30

    def shown(name):
        return [c for d in g.painted.values() for c in d.get("ch", []) if c.get("img") == name]

    def press(x, y, to=None):
        g.send("mouseMove", x, y), g.send("mousePress", x, y, 1)
        if to:
            g.send("mouseMove", *to, 1)
        g.send("mouseRelease", *(to or (x, y)), 1), g.run()
    g.click(300, 300)
    place, s = shown("up")[0], g.state
    assert abs(place["p"][0] + place["s"][0] - s["w"]) < 12 and abs(place["p"][1] + place["s"][1] - s["h"]) < 12
    for _ in range(4):
        g.g.wheel(1), g.run(.3)
    assert shown("up")[0]["p"] == place["p"]
    g.send("mouseMove", *corner()), g.run()
    assert g.state["over"] == "Up to Land" and "Up to Land" in g.words() and shown("up_lit") and not shown("up")
    before = g.state
    press(*corner(), to=(200, 200))                              # let go elsewhere: neither a click nor a drag
    assert g.state["map"] == "town" and g.state["x"] == before["x"]
    press(*corner())
    assert g.state["map"] == "land"
    press(*corner())
    assert g.state["map"] == "world" and "over" not in g.state
    press(*corner())                                             # there is nowhere to go from here, so no button
    assert g.state["map"] == "world" and not shown("up") and not shown("up_lit")
    g = Game(w=640, h=400)
    g.press_button("World")
    g.hover(500, 500)
    for _ in range(12):
        g.g.wheel(1), g.run(.2)
    g.send("mouseMove", *corner()), g.run()
    assert g.state["over"] == "Other"                            # its corner belongs to the land
    press(*corner())
    assert g.state["map"] == "other" and shown("up_lit")       # and the button is back


def test_the_zoom_on_the_left():
    """+ and - and the track between them zoom about the middle, and never touch the map under them."""
    g = Game()
    s = g.state
    x, middle, least = 34, s["h"] / 2, s["s"]
    ends = middle - 110 + 59, middle + 110 - 59                  # the track's

    def shown(name):
        return [c for d in g.painted.values() for c in d.get("ch", []) if c.get("img") == name]

    def press(y):
        g.send("mouseMove", x, y), g.send("mousePress", x, y, 1), g.send("mouseRelease", x, y, 1)
    stone = lambda: (lambda c: c["p"][1] + c["s"][1] / 2)((shown("stone") or shown("stone_lit"))[0])
    assert shown("zoom") and abs(stone() - ends[1]) < 1.5
    press(middle - 88), press(middle - 88), g.run()              # the second doesn't wait for the first to arrive
    assert abs(g.state["s"] - 1.6) < .01 and shown("zoom_in") and not shown("zoom_out")
    assert abs(g.state["x"] - 500) < 1 and abs(g.state["y"] - 500) < 1
    press(middle + 88), g.run()
    assert abs(g.state["s"] - 1.6 / 1.5) < .01
    g.send("mouseMove", x, middle), g.send("mousePress", x, middle, 1), g.run()
    assert abs(stone() - middle) < 1.5
    g.send("mouseMove", x + 400, ends[0] - 50, 1), g.run()       # held, it follows the cursor wherever that is
    assert abs(g.state["s"] - 1.6) < .01 and abs(stone() - ends[0]) < 1.5 and shown("stone_lit")
    g.send("mouseRelease", x + 400, ends[0] - 50, 1), g.run()
    g.send("mouseMove", x + 400, middle), g.run()
    assert abs(g.state["s"] - 1.6) < .01 and g.state["map"] == "land" and shown("stone")
    for _ in range(12):
        press(middle + 88)
    g.run()
    assert abs(g.state["s"] - least) < .002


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


def test_a_place_without_a_map():
    """It neither grows nor lights up, a click goes to the land under it, and a town with a map comes first."""
    data = tiny()
    piece = lambda n, x: dict(still=dict(path=n, w=150, h=60), lit=None, x=x, y=270, w=150, h=60)
    data["maps"]["land"]["points"] += [dict(name="Farm", x=800, y=300, r=20, target=None, tag=None, piece=piece("farm", 775)),
                                       dict(name="Mill", x=305, y=300, r=20, target=None, tag=None, piece=piece("mill", 280)),
                                       dict(name="Camp", x=500, y=600, r=20, target=None, tag=None, piece=piece("camp", 475))]
    build.check(data)
    g = Game(data)
    wide = lambda: next(c["s"][0] for d in g.painted.values() for c in d.get("ch", []) if c.get("img") == "farm")
    small = wide()
    solid = {c["img"]: c.get("al", 1) for d in g.painted.values() for c in d.get("ch", []) if c.get("img") in ("farm", "still")}
    assert solid == {"farm": .5, "still": 1}, solid
    g.hover(800, 300)
    assert g.state["over"] == "Farm" and g.state["target"] == "other" and wide() == small
    assert any(c.get("img") == "lit" for d in g.painted.values() for c in d.get("ch", []))       # the land stays lit
    g.hover(305, 300)
    assert g.state["over"] == "Town"
    g.click(500, 600)                                            # no land of its own here
    assert g.state["map"] == "land" and g.state["over"] == "Camp" and "target" not in g.state
    g.click(800, 300)
    assert g.state["map"] == "other"


def test_overlay_places():
    """The setting takes every place off the sheet; without it only those with a map are."""
    ink = Image.new("RGBA", (20, 10), (60, 0, 0, 255))
    spots = [dict(name=n, x=x + 5, y=25, r=5, box=(x, 20, x + 20, 30), tag=None, image=ink) for n, x in (("Town", 10), ("Farm", 50), ("Farm", 80))]
    full, bare = Image.new("RGBA", (120, 60), (200, 180, 140, 255)), Image.new("RGBA", (120, 60), (200, 180, 140, 255))
    for t in spots:
        full.paste(ink, t["box"][:2])
    for on, names, left in ((False, ["Town"], 400), (True, ["Town", "Farm", "Farm"], 0)):
        saved = {}
        a = build.Atlas.__new__(build.Atlas)
        a.args, a.maps, a.town_maps = argparse.Namespace(overlay_places=on), {}, {"Town": [("town",)]}
        a.texture = lambda name, im: saved.update({name: im}) or dict(path=name, w=im.width, h=im.height)
        m = a.add("land", "Land", None, dict(image=full, bare=bare, plate=(0, 0, 120, 60), cells=(0, 0, 2, 1), land=None, tokens=spots, f=6))
        assert [p["name"] for p in m["points"]] == names and [p["target"] for p in m["points"]] == ["town"] + [None] * (len(names) - 1)
        assert (np.asarray(saved["land"].convert("L")) < 50).sum() == left
        colour = lambda n: np.ptp(np.asarray(saved[n].convert("RGB"), int)[saved[n].height // 2, saved[n].width // 2])
        assert colour("land_at_town") > 40 and (not on or colour("land_at_farm") == 0)            # black and white without a map
        assert len(saved) == 2 + len(names) and [bool(p["piece"]["lit"]) for p in m["points"]] == [n == "Town" for n in names]


def test_dots():
    """Settlements have a dot of their own size. It is faint unless there is a map of the town further in, and a click goes to the land under it."""
    import atlas
    for icon, mark, dot in ((-1, "capital", "seat"), (1, "city", "dot"), (4, "hamlet", "dot")):
        p = atlas.Place("Here", 0, 0, icon, 10, "morrowind")
        assert (p.mark, p.size) == (mark, atlas.SIZES[mark][0])
        p.dot = True
        assert (p.mark, p.size) == (dot, atlas.DOTS[mark])
    ink = Image.new("RGBA", (20, 10), (120, 20, 10, 255))
    im, saved = Image.new("RGBA", (120, 60), (200, 180, 140, 255)), {}
    a = build.Atlas.__new__(build.Atlas)
    a.args, a.maps, a.town_maps = argparse.Namespace(overlay_places=True), {}, {"Town": [("town",)]}
    a.texture = lambda name, im: saved.update({name: im}) or dict(path=name, w=im.width, h=im.height)
    spot = dict(name="Town", x=15, y=25, r=5, box=(10, 20, 30, 30), tag=None, image=ink)
    sheet = dict(image=im, bare=im, plate=(0, 0, 120, 60), cells=(0, 0, 2, 1), land=None, f=6)
    assert a.add("near", "Near", None, dict(sheet, tokens=[spot]))["points"][0]["target"] == "town"
    p = a.add("far", "Far", None, dict(sheet, tokens=[dict(spot, dot=True)]))["points"][0]
    assert p["dot"] and not p["target"] and not p["piece"]["lit"] and p["leads"] == "town" and p["piece"]["faint"]["path"] == "far_at_town_faint"
    colour = lambda n: np.ptp(np.asarray(saved[n].convert("RGB"), int)[saved[n].height // 2, saved[n].width // 2])
    assert colour("far_at_town") > 40 and colour("far_at_town_faint") < 5
    p = a.add("far", "Far", None, dict(sheet, tokens=[dict(spot, dot=True, name="Elsewhere")]))["points"][0]
    assert not p["leads"] and not p["piece"]["faint"] and colour("far_at_elsewhere") < 5
    data = tiny()
    dot = lambda name, x, leads: dict(name=name, x=x, y=300, r=9, target=None, dot=True, leads=leads, tag=None,
                                      piece=dict(still=dict(path=name, w=50, h=50), lit=None, faint=dict(path=name + "_faint", w=50, h=50) if leads else None, x=x - 25, y=275, w=50, h=50))
    data["maps"]["land"]["points"] += [dot("mapped", 800, "town"), dot("gone", 700, "not_installed"), dot("bare", 600, None)]
    build.check(data)
    g = Game(data)
    shown = {c["img"]: c.get("al", 1) for d in g.painted.values() for c in d.get("ch", []) if c.get("img")}
    assert shown["mapped"] == 1 and shown["gone_faint"] == .5 and shown["bare"] == .5 and "gone" not in shown and "mapped_faint" not in shown
    g.click(800, 300)
    assert g.state["map"] == "other"


def test_signs_have_no_stains():
    """A sign keeps its flat colours in the sheet's tone, whatever lies on the paper there."""
    rng, ink = np.random.default_rng(1), np.zeros((40, 40, 4), np.uint8)
    ink[5:35, 5:35] = (40, 20, 10, 255)
    ink[10:30, 10:30] = (220, 200, 160, 255)
    paper, tone = np.full((60, 300, 3), (200, 180, 140), np.float32), np.float32((.9, .85, .8))
    sheet, tokens = paper.copy(), []
    for i in range(5):
        a = ink[..., 3:] / 255 * .94
        sheet[10:50, 10 + 55 * i:50 + 55 * i] = sheet[10:50, 10 + 55 * i:50 + 55 * i] * (1 - a) + ink[..., :3] * tone * a
        tokens.append(dict(box=(10 + 55 * i, 10, 50 + 55 * i, 50), image=Image.fromarray(ink, "RGBA")))
    sheet += rng.normal(0, 2, sheet.shape)
    sheet[28:32], sheet[:, 20:32] = (150, 40, 40), sheet[:, 20:32] * .7                       # a line, and a stain
    im = lambda v: Image.fromarray(v.clip(0, 255).astype(np.uint8))
    for t in build.toned(tokens, im(sheet), im(paper)):
        q = np.asarray(t["image"], np.float32)
        assert (q[..., 3] == ink[..., 3]).all() and np.ptp(q[10:30, 10:30], axis=(0, 1)).max() == 0
        assert np.abs(q[20, 20, :3] - np.float32((220, 200, 160)) * tone).max() < 6, q[20, 20]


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


def test_a_draft_while_the_build_is_running():
    """The page works with the few sheets that are drawn, and takes in more; nothing but its own folder is written."""
    def sheet(ident):
        im = Image.new("RGBA", (400, 300), (200, 180, 140, 255))
        d = dict(image=im, bare=im, plate=(20, 20, 360, 260), cells=(-30, -60, 60, 30), land=np.ones((90, 90), np.float32), tokens=[], f=4.0, real=None, print="old")
        (sheets / f"{ident}.pickle").write_bytes(pickle.dumps(d))
    was = build.WORK, build.MOD, build.PAGE, build.PACKS
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        build.WORK, build.MOD, build.PAGE = tmp / "build", tmp / "output", tmp / "page"
        try:
            args = argparse.Namespace(stand_in=True, sample_places=False, released=False, tiles=False, cache=str(tmp), pack=None, blank_towns=False, no_regions=True,
                                      town_previews=None, overlay_places=True, web_size=256, max_size=2048, theme=None, header="auto", weathering=1.0, fillers=3)
            draft = build.Draft(args)
            draft.look()
            assert draft.made is None and draft.news() == {}
            sheets = build.sheets_of(args)
            sheets.mkdir(parents=True)
            sheet("tamriel"), sheet("morrowind")
            (sheets / "vvardenfell.pickle").write_bytes(b"\x80\x04half a sheet")
            draft.look()
            maps = draft.made["data"]["maps"]
            assert draft.news()["done"] == 2 and maps["vvardenfell"]["waiting"] and "waiting" not in maps["morrowind"]
            g = Game(draft.made["data"])                         # blank sheets open and close like the others
            g.g.go("vvardenfell"), g.run()
            assert g.state["map"] == "vvardenfell" and "Vvardenfell" in g.words()
            g.press_button("Morrowind")
            assert g.state["map"] == "morrowind"
            mark = draft.news()["mark"]
            sheet("vvardenfell")
            draft.look()
            assert draft.news()["done"] == 3 and draft.news()["mark"] != mark and "waiting" not in draft.made["data"]["maps"]["vvardenfell"]
            build.write_page(draft.made, draft.atlas.page)
            assert all((draft.atlas.page / p).exists() for p in draft.made["pictures"].values())
            assert not build.MOD.exists() and not build.PAGE.exists() and not draft.finished()
            (build.WORK / "atlas.json").write_text('{"standin": true}')
            assert draft.finished()                              # until a sheet is drawn again
            (build.WORK / "atlas.json").write_text('{"standin": false}')
            args.stand_in = False                                # a finished atlas without the town maps that are there now
            build.sheets_of(args).mkdir()
            build.PACKS = tmp / "packs"
            assert draft.finished()
            build.pack_of(args).mkdir(parents=True)
            (build.pack_of(args) / "pack.json").write_text("{}")
            assert not draft.finished()
            args.stand_in = True
            (build.WORK / "atlas.json").write_text('{"standin": true}')
            sheet("east")
            later = (build.WORK / "atlas.json").stat().st_mtime + 1
            os.utime(sheets / "east.pickle", (later, later))
            assert not draft.finished()
        finally:
            build.WORK, build.MOD, build.PAGE, build.PACKS = was



def test_parts_that_are_not_installed_are_left_out():
    def kept(*there):
        lua, data = lupa.LuaRuntime(unpack_returned_tuples=True), tiny()
        for t in ("town", "town2"):                              # a town of the base file that hangs from a map of the part
            data["maps"][t]["parent"] = "other"
        data["maps"]["land"]["points"].append(dict(name="Theirs", x=1, y=1, r=1))
        split = dict(parts=dict(more=dict(mark="more.txt", maps=["other"], places=dict(land=["Theirs"]), alone=dict(land=dict(path="land_alone", w=1, h=1)))),
                     homes=dict(town="land", town2="land"))
        parts = lua.execute((HERE / "viewer/mod/scripts/TamrielAtlas/parts.lua").read_text("utf8"))
        return parts(lua.execute("return " + build.lua(data)), lua.execute("return " + build.lua(split)), lambda p: p in there).maps
    m = kept()
    assert not m["other"] and m["town"].parent == "land" and m["land"].texture.path == "land_alone"
    assert [p.name for p in m["land"].points.values()] == ["Town"] and m["land"].points[1].target == "town"
    assert m["world"].areas[1].target == "land" and not m["world"].areas[2].target
    assert list(m["world"].grid.rows[1].values()) == [2, 1, 4, 0] and list(m["land"].grid.rows[1].values()) == [3, 0, 4, 0]
    m = kept("more.txt")
    assert m["other"] and m["town"].parent == "other" and m["land"].texture.path == "land" and len(m["land"].points) == 2
    assert list(m["world"].grid.rows[1].values()) == [2, 1, 4, 2]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name[5:].replace("_", " "))
