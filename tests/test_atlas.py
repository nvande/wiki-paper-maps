"""Checks of the parts that can be checked without the wiki: python tests/test_atlas.py. Four of them need the pictures in images/satellite and images/plans."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atlas  # noqa: E402
from standin import StandIn  # noqa: E402

wm = atlas.wm


class Ruler:
    """Tiles whose colours say which cell they show, and where in it, to test the joinery."""
    note = ""

    def tile(self, world, z, tx, ty):
        size = atlas.SPAN / 2 ** z
        at = (np.arange(256) + .5) / 256 * size
        x, y = np.meshgrid(world.left + tx * size + at, world.top - ty * size - at)
        return cv2.imencode(".png", np.dstack([np.floor(x) % 50 * 4 + 40, np.floor(y) % 50 * 4 + 40, (x % 1) * 200 + 20]).astype(np.uint8))[1].tobytes()


def test_grid():
    """The constants agree with the bounds that get_worlds reports."""
    for key, left, top in (("morrowind", -376812, 311140), ("cyrodiil", -1556480, 90112), ("skyrim", -1392640, 581632)):
        w = atlas.WORLDS[key]
        assert abs(w.left - left / 8192) < .03 and abs(w.top - top / 8192) < .03, key
    assert [atlas.per_cell(z) for z in (3, 6, 8)] == [16, 128, 512]


def test_mosaic():
    """Every place's pixel shows the cell that the place is in, at any zoom and across all three worlds."""
    find, atlas.find_sea = atlas.find_sea, lambda img, there: np.zeros(there.shape, bool)
    try:
        source, sample = Ruler(), StandIn()
        worlds = list(atlas.WORLDS.values())
        places = [p for w in worlds for p in atlas.read_places(sample, w)]
        n = 0
        for ext, zooms in ((atlas.Extent(-5, -40, 17, -13), (3, 5, 6, 7)), (atlas.Extent(-141, -78, 51, 44), (1, 2, 3, 4))):
            for z in zooms:
                img, _, known = atlas.mosaic(source, ext, z, worlds, places)
                ppc = atlas.per_cell(z)
                assert img.shape[:2] == (ext.h * ppc, ext.w * ppc)
                for p in places:
                    if ext.x0 <= p.x < ext.x1 and ext.y0 < p.y <= ext.y1:
                        px, py = ext.pixel(p.x, p.y, ppc)
                        assert known[int(py), int(px)]
                        b, g, r = (int(v) for v in img[int(py), int(px)])
                        if min(p.x % 1, 1 - p.x % 1, p.y % 1, 1 - p.y % 1) * ppc < 1:
                            continue                             # on the very edge of a cell
                        assert b == int(np.floor(p.x) % 50 * 4 + 40) and g == int(np.floor(p.y) % 50 * 4 + 40), (p, z)
                        assert abs((r - 20) / 200 - p.x % 1) <= 1 / ppc + .01, (p, z)
                        n += 1
        print(f"  {n} places looked up")
        assert n > 300
    finally:
        atlas.find_sea = find


def test_water():
    """The sea is found in every world, also in a small province on a big empty sheet."""
    source = StandIn()
    worlds = list(atlas.WORLDS.values())
    places = [p for w in worlds for p in atlas.read_places(source, w)]
    img, water, known = atlas.mosaic(source, atlas.Extent(-141, -78, 51, 44), 3, worlds, places)
    blue = (img[..., 0].astype(int) - img[..., 2] > 25) & known  # the stand-in's sea, and only that
    edge = cv2.dilate(blue.astype(np.uint8), np.ones((5, 5))) != cv2.erode(blue.astype(np.uint8), np.ones((5, 5)))
    for name, cols in (("west", slice(0, 1000)), ("east", slice(1200, None))):
        a, b, sure = water[:, cols], blue[:, cols], (known & ~edge)[:, cols]
        print(f"  {name}: {(a == b)[sure].mean():.1%} right, {b[sure].mean():.0%} of it sea")
        assert (a == b)[sure].mean() > .93


def test_members():
    """A region's own places are kept; a linked city elsewhere and a namesake far away are not."""
    source = StandIn()
    places = atlas.read_places(source, atlas.WORLDS["morrowind"])
    places.append(atlas.Place("Bthung", 40.0, 30.0, 11, 14, "morrowind"))
    found = atlas.members(source.get("https://en.uesp.net/wiki/Tamriel_Rebuilt:Aanthirin"), places)
    names = {p.name for p in found}
    assert {"Old Ebonheart", "Almas Thirr", "Hlan Oek", "Barendreth"} <= names and "Narsis" not in names
    assert not any(p.name == "Bthung" and p.x == 40 for p in found) and "Nav Andaram (Disabled)" not in {p.name for p in places}


def test_hooks():
    """wikimap is itself again afterwards, even if a sheet fails."""
    names = ("find_water", "draw_plate", "grand_place", "empty_parts", "showpiece", "draw_header", "choose_fillers")
    before = [getattr(wm, k) for k in names]
    try:
        with atlas.hooked(None, None):
            assert wm.draw_plate is not before[1]
            raise ValueError
    except ValueError:
        pass
    assert [getattr(wm, k) for k in names] == before


def test_settlements():
    """Every province has its own four signs, great cities theirs, and none is cut off by its box."""
    from PIL import Image, ImageDraw
    seen, T = {}, atlas.THEMES["plain"]
    for land in atlas.settlements.SETS:
        for kind in atlas.settlements.KINDS + tuple(c for c, w in atlas.settlements.GREAT.items() if w == land):
            im = Image.new("RGBA", (300, 300), T.ink + (0,))
            atlas.sign(kind, ImageDraw.Draw(im), 300, 300, T, land)
            a = np.asarray(im)[..., 3]
            assert a.any() and not (a[0].any() or a[-1].any() or a[:, 0].any() or a[:, -1].any()), (land, kind)
            seen[im.tobytes()] = land, kind
    assert len(seen) == 9 * 4 + len(atlas.settlements.GREAT)
    here = lambda name, icon, world: atlas.Place(name, 0, 0, icon, 10, world)
    for name, icon, world, mark in (("Vivec", 1, "morrowind", "Vivec"), ("Haafingar", 1, "skyrim", "Solitude"), ("Imperial City", -1, "cyrodiil", "Imperial City"),
                                    ("Vivec", 12, "morrowind", "tomb"), ("Vivec", 1, "skyrim", "city"), ("Balmora", 2, "morrowind", "town")):
        p = here(name, icon, world)
        assert p.mark == mark and (p.size > atlas.SIZES["city"][0]) == (mark in atlas.settlements.GREAT), name
        p.dot = True
        assert icon == 12 or p.mark in ("dot", "seat")           # Tamriel's sheet keeps its dots
    for gap, wide in ((2.0, False), (9.0, True)):                # a great city makes way for the town next door
        chart = atlas.Chart(atlas.Extent(0, 0, 20, 20), [here("Vivec", 1, "morrowind"), here("Ebonheart", 2, "morrowind")], np.ones((8, 8), bool), False, "test")
        for p, x in zip(chart.places, (8, 8 + gap)):
            p.x, p.y = x, 10
        chart.scale = 40
        spots = chart.settle(800, 800, 40)
        assert len(spots) == 2 and not chart.lost and (spots[0][3] == atlas.GREAT * 40) == wide


def test_labels():
    """No name overlaps another, and nothing is dropped without being reported."""
    source = StandIn()
    places = [p for w in atlas.WORLDS.values() for p in atlas.read_places(source, w)]
    for ext, pw in ((atlas.Extent(-4, -40, 17, -13), 2400), (atlas.Extent(-32, -64, 51, 31), 2600)):
        here = [p for p in places if ext.x0 <= p.x <= ext.x1 and ext.y0 <= p.y <= ext.y1]
        ph = round(pw * ext.h / ext.w)
        chart = atlas.Chart(ext, here, np.ones((8, 8), bool), False, "test")
        chart.scale, f = pw / ext.w, pw / (60 * (pw / ph) ** .5)
        pen = wm.Pen(8, 8, atlas.THEMES["plain"])
        spots = chart.settle(pw, ph, f)
        names = chart.letter(pen, spots, np.zeros((ph, pw), np.float32), f)
        b = [(x, y, x + im.width, y + im.height) for im, x, y in names]
        for i, p in enumerate(b):
            assert all(p[2] <= q[0] + 1 or p[0] >= q[2] - 1 or p[3] <= q[1] + 1 or p[1] >= q[3] - 1 for q in b[:i])
        assert len(names) + len(chart.lost) == len(here), (len(names), len(chart.lost), len(here))


def test_picture_grid():
    """A cell of the one big picture lands on the same cell of the sheet, whatever size the copy is."""
    for wide in (2180, 5000):
        cell, left, top = wide / atlas.LIES["cells_across"], atlas.LIES["west"], atlas.LIES["north"]
        tall = round(wide * 5909 / 5000)
        x, y = np.meshgrid(left + (np.arange(wide) + .5) / cell, top - (np.arange(tall) + .5) / cell)
        made = np.dstack([np.floor(x) % 50 * 4 + 40, np.floor(y) % 50 * 4 + 40, np.full(x.shape, 200)]).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(f"{folder}/export.png", made)
            ext = atlas.Extent(-4, -40, 17, -13)
            img, _, known = atlas.from_picture(f"{folder}/export.png", ext)
        assert known.all()
        for cx in range(ext.x0, ext.x1):
            for cy in range(ext.y0, ext.y1):
                px, py = ext.pixel(cx + .5, cy + .5, 32)
                b, g, _ = (int(v) for v in img[int(py), int(px)])
                assert abs(b - (cx % 50 * 4 + 40)) < 3 and abs(g - (cy % 50 * 4 + 40)) < 3, (wide, cx, cy)


def test_picture_water():
    """On the real picture: towns stand on land, lakes and sea are water, ash is not. Needs the picture."""
    if not atlas.satellite("morrowind"):
        print("  SKIPPED: no picture in images/satellite/morrowind")
        return
    ext = atlas.MAINLAND
    _, water, known = atlas.from_picture(atlas.satellite("morrowind"), ext)

    def at(x, y):
        px, py = ext.pixel(x, y, 32)
        return water[int(py), int(px)]

    for name, x, y in (("Inner Sea", 7.9, -15), ("Thirr River", 5.4, -22), ("Lake Andaram", 12.5, -35.9)):
        assert at(x, y), name
    places = [p for p in atlas.read_places(StandIn(), atlas.WORLDS["morrowind"]) if p.level <= 13 and p.icon != 105
              and ext.x0 < p.x < ext.x1 and ext.y0 < p.y < ext.y1]
    wet = [p.name for p in places if at(p.x, p.y)]
    print(f"  {len(places) - len(wet)} of {len(places)} places on land; in water: {', '.join(wet) or 'none'}")
    assert len(wet) < .1 * len(places)
    assert not any(at(p.x, p.y) for p in places if p.name in ("Ghostgate", "Ald'ruhn", "Maar Gan", "Molag Mar"))


def test_colovia():
    """On Project Cyrodiil's picture: towns stand on land, and sea, lagoon and river are water. Needs that picture too."""
    if not atlas.satellite("cyrodiil"):
        print("  SKIPPED: no picture in images/satellite/cyrodiil")
        return
    ext = atlas.COLOVIA
    _, water, known = atlas.from_colovia(atlas.satellite("cyrodiil"))
    ppc = water.shape[1] // ext.w

    def at(px, py):                                              # in pixels of the picture at 1968 across
        return water[int(py / 61.5 * ppc), int(px / 61.5 * ppc)]

    for name, x, y in (("open sea", 300, 480), ("Naharine River", 1330, 1088), ("its mouth", 1000, 945), ("lagoon", 1190, 820), ("harbour", 1110, 1150)):
        assert at(x, y), name
    for name, x, y in (("burnt ground", 1090, 590), ("bluffs", 1130, 680), ("marsh wood", 1505, 1210), ("marsh path", 1730, 1200)):
        assert not at(x, y), name
    places = [p for p in atlas.read_places(StandIn(), atlas.WORLDS["cyrodiil"]) if p.kind in ("city", "town", "village", "hamlet", "fort", "keep", "ayleid")]
    spots = [(p, *(int(v) for v in ext.pixel(p.x, p.y, ppc))) for p in places]
    wet = [p.name for p, x, y in spots if water[y, x]]
    print(f"  {len(places) - len(wet)} of {len(places)} places on land; in water: {', '.join(wet) or 'none'}")
    assert len(places) > 30 and len(wet) < .1 * len(places) and all(known[y, x] for _, x, y in spots)


def test_reach():
    """On Home of the Nords' picture: places stand on built, dry land, and cliffs, forest and river are where they should be."""
    if not atlas.satellite("skyrim"):
        print("  SKIPPED: no picture in images/satellite/skyrim")
        return
    ext, ppc = atlas.THE_REACH, 56
    _, water, known, crags, woods = atlas.from_reach(atlas.satellite("skyrim"), ppc)
    at = lambda mask, x, y: mask[int(y * ppc), int(x * ppc)]     # in cells from the top left
    for name, mask, x, y in (("Karth", water, 16.6, 12.6), ("Karth by the falls", water, 13.4, 15.0), ("tarn", water, 8.5, 3.4), ("cliff by Dragonstar", crags, 5.4, 8.8),
                             ("forest", woods, 14.2, 6.9), ("forest south", woods, 14.5, 11.3)):
        assert at(mask, x, y), name
    assert not at(known, 1, 1) and not at(known, 21, 3) and not at(crags, 3, 8.5) and not at(woods, 10, 7.5)
    assert not (water & crags).any() and not (woods & crags).any()
    spots = [(p, *(int(v) for v in ext.pixel(p.x, p.y, ppc))) for p in atlas.read_places(StandIn(), atlas.WORLDS["skyrim"])]
    lost, wet = [p.name for p, x, y in spots if not known[y, x]], [p.name for p, x, y in spots if water[y, x]]
    print(f"  {len(spots)} places; on unbuilt ground: {', '.join(lost) or 'none'}; in water: {', '.join(wet) or 'none'}")
    assert len(spots) > 40 and not lost and len(wet) < 3


def test_plans():
    """On the planning maps: shores agree with the released pictures, and the listed towns, roads and borders fit them."""
    for name, sea, land in (("skyrim", ((-90, 42), (-40, 40), (-34, 63)), ((-70, 13), (-68, 57), (-60, -5))),
                                  ("cyrodiil", ((-130, -60), (-66, -40), (-46, -52), (-38, -88.5)), ((-61.7, -33.5), (-90, -40), (-25, -50), (-100, -80)))):
        file, ext = atlas.planned(name), atlas.plan_block(name)
        if not file:
            print(f"  SKIPPED {name}: no picture in images/plans/{name}")
            continue
        water, blocks = atlas.from_plan(file, name)
        at = lambda x, y: bool(water[min(water.shape[0] - 1, int((ext.y1 - y) * 40)), int((x - ext.x0) * 40)])
        assert all(at(*p) for p in sea) and not any(at(*p) for p in land), name
        more = atlas.FACTS[name]["whole"]
        wet = [n for n, x, y, _ in more["towns"] if at(x, y)]
        way = [at(x, y) for _, line in more["roads"] for x, y in line]
        print(f"  {name}: {len(more['towns']) - len(wet)} of {len(more['towns'])} towns on land; in water: {', '.join(wet) or 'none'}; {np.mean(way):.0%} of the roads over water")
        assert len(wet) < .2 * len(more["towns"]) and np.mean(way) < .15
        assert (name == "cyrodiil") == bool(blocks.any()) and not (blocks & water).any()
        if name == "cyrodiil" and atlas.satellite(name):                                   # both show the Gold Coast: they must be on one grid
            part = atlas.COLOVIA
            _, real, known = atlas.from_colovia(atlas.satellite(name), 40)
            box = water[(ext.y1 - part.y1) * 40:(ext.y1 - part.y0) * 40, (part.x0 - ext.x0) * 40:(part.x1 - ext.x0) * 40]
            same = (box == real)[known].mean()
            print(f"  its shores and the released picture's agree over {same:.1%} of the Gold Coast")
            assert same > .93


def test_homelands():
    """Each planned province holds its own towns, and no spot belongs to two."""
    ext = atlas.Extent(-139, -91, -28, 65)
    land = {w: atlas.homeland(w, ext, (ext.h * 8, ext.w * 8)) for w in ("skyrim", "cyrodiil")}
    assert (land["skyrim"] & land["cyrodiil"]).mean() < .004
    for w, mask in land.items():
        out = [n for n, x, y, _ in atlas.FACTS[w]["whole"]["towns"] if not mask[int((ext.y1 - y) * 8), min(mask.shape[1] - 1, int((x - ext.x0) * 8))] and x < ext.x1]
        assert not out, (w, out)
    assert not land["skyrim"][int((65 + 40) * 8), int((139 - 60) * 8)] and not land["cyrodiil"][int((65 - 10) * 8), int((139 - 75) * 8)]


def test_ocean():
    """The clouds round the continent keep off its coasts, towns and names, and do lie along the frame."""
    ext = atlas.Extent(*atlas.EVERYWHERE["satellite"]["cells"])
    land = np.zeros((ext.h * 8, ext.w * 8), np.uint8)
    for parts in atlas.masthead.GLOBE["provinces"].values():
        for q in parts:
            cv2.fillPoly(land, [np.int32([ext.pixel(x, y, 8) for x, y in q])], 1)
    land = atlas.despeck(land > 0, 60 * 64)
    places = [atlas.Place(n, x, y, 1, 10.5, "") for n, x, y, _ in atlas.EVERYWHERE["towns"]] + [atlas.Place(n, x, y, 105, v, "") for n, x, y, v in atlas.EVERYWHERE["labels"]]
    known = atlas.charted(~land, places, ext, 8)
    near = cv2.distanceTransform(known.astype(np.uint8), cv2.DIST_L2, 5) / 8
    assert near[land].min() > 1.3                                # build_atlas.py takes what is nearer for clouded
    assert all(known[int(y), int(x)] for x, y in (ext.pixel(p.x, p.y, 8) for p in places))
    rim = np.concatenate([known[0], known[-1], known[:, 0], known[:, -1]])
    print(f"  {1 - known.mean():.0%} of the sheet and {1 - rim.mean():.0%} of its edge under cloud")
    assert not any((known[0, 0], known[0, -1], known[-1, 0], known[-1, -1])) and rim.mean() < .4


def test_the_compass_keeps_off_the_legend():
    """Where the compass would lie on the legend, the legend makes way; where it wouldn't, it stays."""
    place = [atlas.Place("Ruin", x, y, 8, 13, "morrowind") for x, y in ((9, 9), (9, 10), (8, 9))]
    T, sea = wm.THEMES["plain"], np.ones((1000, 1000), np.float32)

    def lay(rose, built=np.ones((100, 100), bool)):
        c = atlas.Chart(atlas.Extent(0, 0, 10, 10), place, built, True, "test")
        c.outside, c.rose = np.zeros_like(sea), rose
        im, x, y = c.legend(wm.Pen(1000, 1000, T), [(p, p.x * 100, 1000 - p.y * 100, 12) for p in place], [], sea, 24, T)
        return c, (x, y, im.width, im.height)
    c, box = lay(lambda taken: (500, 500, 120))
    assert len(c.taken) and not atlas.covers((500, 500, 120), box)
    rose = box[0] + box[2] / 2, box[1] + box[3] + 170, 160       # only the crest over its N would touch it
    c, other = lay(lambda taken: rose)
    assert atlas.covers(rose, box) and c.fixed == rose and not atlas.covers(rose, other)
    # Clouds are the best place for it, and they go on under it.
    built = np.ones((100, 100), bool)
    built[55:, 50:] = False
    c, (x, y, w, h) = lay(lambda taken: (200, 200, 120), built)
    assert c.aloft and x > 500 and y > 550 and x + w <= 1000 and y + h <= 1000
    assert not atlas.covers((500, 500, 100), (620, 400, 50, 200)) and atlas.covers((500, 500, 100), (590, 400, 50, 200))


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
