#!/usr/bin/env python3
"""
atlas.py - region, province and continent maps in the style of wikimap.py.

    python atlas.py zone Aanthirin
    python atlas.py province morrowind --theme imperial
    python atlas.py province skyrim                 # all of it, under broken cloud where nothing is released
    python atlas.py province skyrim --released      # only what is released: the Reach
    python atlas.py continent
    python atlas.py zone Aanthirin --stand-in       # offline: real places on made-up ground
    python atlas.py zone Aanthirin --tiles --dry-run        # what it would download, and how long that takes

The ground comes from the satellite pictures in images/satellite/, one folder to a province, or with
--tiles from the tiles of UESP's interactive map. What isn't released yet comes from the planning maps
in images/plans/. Where a picture lies on the game's grid is in data/.

wikimap.py doesn't know about any of this: `hooked` below swaps seven of its functions while a sheet
is drawn, and puts them back. docs/atlas-notes.md has the reasoning and what is still open.
"""
import argparse, json, math, re, urllib.error, urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
import masthead
import settlements
import wikimap as wm
from themes import THEMES, blur, disc, legible, noise, seeded, smoothstep

# --------------------------------------------------------------------------
# The world: one grid of cells for all three mods
# --------------------------------------------------------------------------

UNIT = 8192                 # game units to a cell
SPAN = 128                  # cells to a side of each world's square of tiles
TILE = 256                  # pixels to a side of a tile
DEEPEST = 8                 # the closest zoom there is: 512 pixels to a cell
TILES = "https://maps.uesp.net/ptrmap/{world}/leaflet/{layer}/zoom{z}/{world}-{x}-{y}.jpg"
PLACES = "https://gamemap.uesp.net/db/gamemap.php?action=get_locs&db=ptr&world={id}"


@dataclass(frozen=True)
class World:
    """One mod's square of the map. `left` and `top` are its edges, in cells."""
    key: str
    id: int
    name: str
    layer: str
    left: int
    top: int
    title: str


# From the map's own get_worlds. Its `gridStart` names the top left cell, whose upper edge is one higher.
WORLDS = {w.key: w for w in (
    World("morrowind", 1, "tamrielrebuilt", "world", -46, 38, "Morrowind"),
    World("cyrodiil", 2, "pc", "default", -190, 11, "Cyrodiil"),
    World("skyrim", 3, "shotn", "default", -170, 71, "Skyrim"))}


def per_cell(z):
    """Pixels to a cell at a zoom level."""
    return TILE * 2 ** z // SPAN


@dataclass(frozen=True)
class Extent:
    """A block of whole cells; y counts northwards, as in the game."""
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    def pixel(self, x, y, ppc):
        """Where a point in cells falls on a picture of this block."""
        return (x - self.x0) * ppc, (self.y1 - y) * ppc


def tiles_for(world, ext, z):
    """The tiles of one world that touch a block: (column, row)."""
    n, size = 2 ** z, SPAN / 2 ** z                              # tiles to a side, cells to a tile
    a, b = math.floor((ext.x0 - world.left) / size), math.ceil((ext.x1 - world.left) / size)
    c, d = math.floor((world.top - ext.y1) / size), math.ceil((world.top - ext.y0) / size)
    return [(i, j) for j in range(max(0, c), min(n, d)) for i in range(max(0, a), min(n, b))]


# --------------------------------------------------------------------------
# Places
# --------------------------------------------------------------------------

@dataclass
class Place:
    name: str
    x: float                # in cells
    y: float
    icon: int
    level: float            # the zoom at which UESP's map first shows it: lower is more important
    world: str
    inside: bool = True     # part of the zone that is being drawn
    dot: bool = False       # only a dot, as on the map of all Tamriel

    @property
    def kind(self):
        # Project Cyrodiil uses the citadels' icon for its Ayleid ruins; Anvil's castle is the one exception.
        if self.icon == 116 and self.world == "skyrim":
            return "direnni"
        return "ayleid" if self.icon == 5 and self.world == "cyrodiil" and self.name != "Goldstone" else KINDS[self.icon]

    @property
    def mark(self):
        """The sign to draw: its kind's, or its own name for a city that has a sign of its own."""
        if self.dot:
            return "seat" if self.kind == "capital" else "dot"
        return self.kind in DOTS and settlements.great(self.name, self.world) or self.kind

    @property
    def size(self):
        """The radius of that sign, in f."""
        if self.dot:
            return DOTS[self.kind]
        return max(SIZES.get(self.kind, SITE)[0], GREAT if self.mark in settlements.GREAT else 0)


# The map's own icon numbers, sorted into what a cartographer would draw.
KINDS = {-1: "capital", 1: "city", 2: "town", 3: "village", 4: "hamlet", 5: "keep", 7: "camp", 8: "fort", 9: "stronghold", 10: "shrine",
         11: "dwemer", 12: "tomb", 13: "tomb", 14: "tower", 15: "cave", 16: "land", 17: "hamlet", 18: "tower", 20: "shrine", 30: "cave",
         31: "mine", 32: "mine", 33: "mine", 34: "mine", 35: "mine", 70: "hamlet", 71: "hamlet", 105: "land", 106: "watch", 108: "shrine", 112: "ruin", 114: "cave",
         116: "ruin", 120: "village", 121: "fort", 122: "camp"}
CALLED = dict(city="City", town="Town", village="Village", hamlet="Farm or hamlet", keep="Citadel", camp="Camp", fort="Fort", stronghold="Stronghold",
              shrine="Shrine", dwemer="Dwemer ruin", tomb="Tomb", tower="Tower", cave="Cave", mine="Mine", watch="Lookout", ruin="Ruin", ayleid="Ayleid ruin", direnni="Direnni ruin")
RANK = dict(land=0, capital=0, city=1, town=2, keep=3, fort=3, village=3, hamlet=4, camp=5, stronghold=5)
WATERS = re.compile(r"\b(river|lake|sea|bay|gulf|ocean|strait|sound|pond|falls|reef|rift)\b", re.I)


def read_places(source, world):
    """The places of UESP's interactive map, and those that aren't on it: Mournhold is a world of its own in the game."""
    out, seen = [Place(n, x, y, icon, level, world.key) for n, x, y, icon, level in FACTS[world.key].get("places", [])], set()
    for q in json.loads(source.get(PLACES.format(id=world.id)))["locations"]:
        name = q["name"].strip()
        if q["iconType"] not in KINDS or not q.get("visible", 1) or not name or re.search(r"\(disabled\)|,", name, re.I):
            continue
        p = Place(name, q["x"] / UNIT, q["y"] / UNIT, q["iconType"], q["displayLevel"], world.key)
        if (name, round(p.x), round(p.y)) not in seen:           # doors of the same place
            seen.add((name, round(p.x), round(p.y)))
            out.append(p)
    return out


def whole(places):
    """From afar, Dragonstar East and Dragonstar West are one city."""
    out, halves = [], {}
    for p in places:
        base = re.sub(r"\s+(North|South|East|West)$", "", p.name)
        if base != p.name:
            halves.setdefault((base, p.world), []).append(p)
        else:
            out.append(p)
    for (base, _), q in halves.items():
        if len(q) > 1 and max(math.hypot(p.x - q[0].x, p.y - q[0].y) for p in q) < 2:
            top = min(q, key=lambda p: p.level)
            out.append(Place(base, sum(p.x for p in q) / len(q), sum(p.y for p in q) / len(q), top.icon, top.level, top.world))
        else:
            out += q
    return out


def members(html, places):
    """Which places a region's wiki page is about.

    Its "(map)" links name them outright. Large settlements have none, only an ordinary link,
    and so do towns next door, so those count only if they lie among the ones that are sure.
    """
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("#mw-content-text") or soup
    sure, linked = set(), set()
    for a in body.find_all("a", href=True):
        hit = re.search(r"[?&]centeron=([^&#]+)", a["href"])
        if hit:
            sure.add(urllib.parse.unquote_plus(hit[1]).lower())
        else:
            linked.add(re.sub(r"\s+", " ", a.get_text(" ")).strip().lower())
    core = [p for p in places if p.name.lower() in sure]
    if len(core) < 3:
        raise RuntimeError("this page links to too few places on the map to tell where the region is; use --cells")
    # One name may belong to two places far apart: drop what is nowhere near the rest.
    xy = np.array([(p.x, p.y) for p in core])
    mid = np.median(xy, 0)
    far = np.hypot(*(xy - mid).T)
    core = [p for p, d in zip(core, far) if d <= max(6, 3.5 * np.median(far))]
    xy = np.array([(p.x, p.y) for p in core])

    def among(p):
        return np.sort(np.hypot(xy[:, 0] - p.x, xy[:, 1] - p.y))[min(2, len(xy) - 1)] < 7
    more = [p for p in places if p.name.lower() in linked and p.name.lower() not in sure and among(p)]
    return core + more


def around(places, pad, worlds, shape=(0.80, 1.60)):
    """A block of cells round some places, no longer or taller than looks well on a sheet."""
    x0, x1 = min(p.x for p in places) - pad, max(p.x for p in places) + pad
    y0, y1 = min(p.y for p in places) - pad, max(p.y for p in places) + pad
    if (x1 - x0) / (y1 - y0) < shape[0]:
        more = shape[0] * (y1 - y0) - (x1 - x0)
        x0, x1 = x0 - more / 2, x1 + more / 2
    elif (x1 - x0) / (y1 - y0) > shape[1]:
        more = (x1 - x0) / shape[1] - (y1 - y0)
        y0, y1 = y0 - more / 2, y1 + more / 2
    return Extent(max(math.floor(x0), min(w.left for w in worlds)), max(math.floor(y0), min(w.top for w in worlds) - SPAN),
                  min(math.ceil(x1), max(w.left for w in worlds) + SPAN), min(math.ceil(y1), max(w.top for w in worlds)))


# --------------------------------------------------------------------------
# The picture, put together from tiles
# --------------------------------------------------------------------------

class Wiki:
    """The real thing, through wikimap's own polite, cached download."""
    note = ""

    def __init__(self, args):
        self.cache, self.refresh = Path(args.cache), args.refresh

    def get(self, url):
        return wm.fetch(url, self.cache, self.refresh)

    def tile(self, world, z, x, y):
        """A tile, or None where the map has none. That is remembered too."""
        url = TILES.format(world=world.name, layer=world.layer, z=z, x=x, y=y)
        gone = self.cache / (re.sub(r"[^\w.-]+", "_", url.split("://", 1)[1]) + ".none")
        if gone.exists() and not self.refresh:
            return None
        try:
            return self.get(url)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            gone.write_bytes(b"")
            return None


def choose_zoom(ext, want):
    """The coarsest zoom with enough detail for a map `want` pixels long. Finer ones only cost downloads."""
    return next((z for z in range(1, DEEPEST) if per_cell(z) * max(ext.w, ext.h) >= 0.75 * want), DEEPEST)


def owners(ext, worlds, places):
    """Which world each cell belongs to where their squares overlap: the one with the nearest place."""
    yy, xx = np.mgrid[0:ext.h, 0:ext.w]
    cx, cy = ext.x0 + xx + 0.5, ext.y1 - yy - 0.5
    far = np.full((len(worlds), ext.h, ext.w), 1e6, np.float32)
    for i, w in enumerate(worlds):
        for p in places:
            if p.world == w.key:
                far[i] = np.minimum(far[i], np.hypot(cx - p.x, cy - p.y))
    return far


def mosaic(source, ext, z, worlds, places):
    """(picture, water, known): everything at `per_cell(z)` pixels to a cell.

    `known` is False where no mod has built anything yet.
    """
    ppc = per_cell(z)
    H, W = ext.h * ppc, ext.w * ppc
    img, water, known = np.zeros((H, W, 3), np.uint8), np.zeros((H, W), bool), np.zeros((H, W), bool)
    far, nearest = owners(ext, worlds, places), np.full((ext.h, ext.w), 1e9, np.float32)
    for w, dist in zip(worlds, far):
        part, got = np.zeros((H, W, 3), np.uint8), 0
        wanted = tiles_for(w, ext, z)
        for x, y in wanted:
            raw = source.tile(w, z, x, y)
            if raw is None:
                continue
            t = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if t is None or t.shape[:2] != (TILE, TILE):
                raise RuntimeError(f"not a {TILE} pixel tile: {w.name} zoom {z}, {x}-{y}")
            got += 1
            size = SPAN / 2 ** z
            px, py = (round(v) for v in ext.pixel(w.left + x * size, w.top - y * size, ppc))
            a, b, c, d = max(0, py), min(H, py + TILE), max(0, px), min(W, px + TILE)
            if a < b and c < d:
                part[a:b, c:d] = t[a - py:b - py, c - px:d - px]
        if not got:
            continue
        # Black is the map's own colour for nothing. Judged by the cell, so dark rocks don't count.
        there = cv2.resize(part.max(2), (ext.w, ext.h), interpolation=cv2.INTER_AREA) > 10
        full = cv2.resize(there.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        wm.log(f"  {w.title}: {got} of {len(wanted)} tiles hold something, {there.mean():.0%} of the sheet")
        wet = find_sea(part, full)                               # each mod's pictures have a light of their own
        mine = there & (dist < nearest)
        nearest[mine] = dist[mine]
        mine = cv2.resize(mine.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        img[mine], water[mine], known[mine] = part[mine], wet[mine], True
    if not known.any():
        raise RuntimeError("there are no tiles here")
    if not known.all():                                          # an even ground, so nothing is "drawn" there
        img[~known] = np.median(img[known & ~water][::97] if (known & ~water).any() else img[known][::97], 0)
    return img, water, known


def find_sea(img, there, longest=2200):
    """wikimap's own water finder, on a smaller copy cropped to what exists.

    It judges by shares of the picture and by what most of it looks like, so a small province on
    a big empty sheet has to be cut out first, and gaps filled with ground, not with a mixture.
    """
    out = np.zeros(there.shape, bool)
    ys, xs = np.nonzero(there.any(1))[0], np.nonzero(there.any(0))[0]
    if not len(ys):
        return out
    box = slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)
    img, there = img[box], there[box]
    k = min(1.0, longest / max(img.shape[:2]))
    size = max(2, round(img.shape[1] * k)), max(2, round(img.shape[0] * k))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok = cv2.resize(there.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    if not ok.all():
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rough = np.sqrt(np.maximum(cv2.blur(grey ** 2, (9, 9)) - cv2.blur(grey, (9, 9)) ** 2, 0))
        inner = cv2.erode(ok.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        inner = inner if inner.any() else ok
        pool = small[inner & (rough >= np.percentile(rough[inner], 60))]     # the broken ground is dry land
        small[~ok] = pool[np.random.default_rng(1).integers(len(pool), size=int((~ok).sum()))]
    wet = wm.find_water(small, "auto") & ok
    out[box] = cv2.resize(wet.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0
    return out


# --------------------------------------------------------------------------
# The satellite pictures: one to a province, in images/satellite/
# --------------------------------------------------------------------------

SATELLITE, PLANNED = HERE / "images" / "satellite", HERE / "images" / "plans"
FACTS = {w: json.loads((HERE / "data" / f"{w}.json").read_text("utf8")) for w in WORLDS}      # borders, names, roads and where each picture lies
EVERYWHERE = json.loads((HERE / "data" / "tamriel.json").read_text("utf8"))      # the same for the whole continent
LIES = FACTS["morrowind"]["satellite"]
MAINLAND = Extent(*LIES["cells"])        # the whole cells used of Morrowind's picture
COLOVIA = Extent(*FACTS["cyrodiil"]["satellite"]["cells"])       # the other two show whole cells exactly
THE_REACH = Extent(*FACTS["skyrim"]["satellite"]["cells"])


def only_picture(folder):
    """The picture in a folder, or None. Its name doesn't matter, but there may only be one."""
    found = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"))
    if len(found) > 1:
        raise RuntimeError(f"{folder.relative_to(HERE).as_posix()} holds {len(found)} pictures ({', '.join(p.name for p in found)}); leave only the one to use, and move the rest to a folder inside it")
    return str(found[0]) if found else None


def satellite(world):
    return only_picture(SATELLITE / world)


def planned(world):
    """The planning map of a province that isn't finished, or None."""
    return only_picture(PLANNED / world) if "whole" in FACTS[world] else None


NOTHING = (55, 62, 65)                   # the brown it has where nothing is built (BGR)


def within(ext):
    """What Morrowind's picture shows of a block."""
    return Extent(max(ext.x0, MAINLAND.x0), max(ext.y0, MAINLAND.y0), min(ext.x1, MAINLAND.x1), min(ext.y1, MAINLAND.y1))


def reshaped(path, world):
    return f"{Path(path).name} has another shape than the last picture of {world}, so its place on the grid isn't known; set it under \"satellite\" in data/{world}.json"


def from_picture(path, ext, ppc=32):
    """(picture, water, known) like `mosaic`, cut from the export. Its cells were fitted to the
    stepped edge of the built-up land, and checked against sixteen towns."""
    whole_ = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if whole_ is None:
        raise RuntimeError(f"could not read {path}")
    if abs(whole_.shape[0] / whole_.shape[1] - LIES["height_to_width"]) > .08:
        raise RuntimeError(reshaped(path, "morrowind"))
    cell, left, top = whole_.shape[1] / LIES["cells_across"], LIES["west"], LIES["north"]
    W, H, k = ext.w * ppc, ext.h * ppc, ppc / cell
    m = np.float32([[k, 0, (left - ext.x0) * ppc], [0, k, (ext.y1 - top) * ppc]])
    img = cv2.warpAffine(whole_, m, (W, H), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=NOTHING)
    # Built or not, by whole cells. Deep sea has the same brown, so a gap all round which something is built counts.
    some = (np.abs(img.astype(int) - NOTHING).max(2) > 5).astype(np.float32)
    q = ppc // 5                                                 # the middle of each cell, as rocks hang over the edges
    built = (some.reshape(ext.h, ppc, ext.w, ppc)[:, q:-q, :, q:-q].mean((1, 3)) > .10).astype(np.uint8)
    _, part = cv2.connectedComponents(np.pad(1 - built, 1, constant_values=1), connectivity=4)
    cells = (part != part[0, 0])[1:-1, 1:-1].astype(np.uint8)
    known = cv2.resize(cells, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    water = murky_sea(img, known, ppc / 28.34)
    # The sea goes on past the last cell with a sea bed in it, but the land stops where it stops.
    wet = (water.reshape(ext.h, ppc, ext.w, ppc).mean((1, 3)) > .55) & (cells > 0)
    if wet.any():
        to_sea, to_land = (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) if m.any() else np.full(wet.shape, 1e6, np.float32) for m in (wet, (cells > 0) & ~wet))
        more = cv2.resize(((cells == 0) & (to_sea <= 3.2) & (to_sea < to_land)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        known, water = known | more, water | more
    wm.log(f"  {Path(path).name}: {cell:.2f} pixels to a cell, {known.mean():.0%} of the sheet built, {(water & known).sum() / max(1, known.sum()):.0%} of that water")
    img[~known] = np.median(img[known & ~water][::97], 0)
    return img, water, known


def from_colovia(path, ppc=60):
    """(picture, water, known) of Project Cyrodiil's export. Unlike the other it fills what isn't built
    with a smooth blend of colours, and its sea is plainly darker and greyer than any land."""
    whole_ = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if whole_ is None:
        raise RuntimeError(f"could not read {path}")
    ext = COLOVIA
    if abs(whole_.shape[1] / whole_.shape[0] - ext.w / ext.h) > .02:
        raise RuntimeError(reshaped(path, "cyrodiil"))
    img = cv2.resize(whole_, (ext.w * ppc, ext.h * ppc), interpolation=cv2.INTER_AREA if whole_.shape[1] > ext.w * ppc else cv2.INTER_CUBIC)
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L, b, s = lab[..., 0], lab[..., 2], ppc / 61.5
    q = round(ppc * .15)
    cells = np.abs(L - blur(L, 2 * s)).reshape(ext.h, ppc, ext.w, ppc)[:, q:-q, :, q:-q].mean((1, 3)) > .25
    known = cv2.resize(cells.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    sea = (blur(L, 2.2 * s) < 39) & (blur(b, 2.5 * s) < 9.8) & known
    n, lbl, st, _ = cv2.connectedComponentsWithStats(sea.astype(np.uint8), connectivity=4)
    big = st[:, cv2.CC_STAT_AREA] > 9000 * s * s
    big[0] = False
    out = big[lbl]
    # Rocks can be as dark as a pond, so ponds are only believed where the project's own map has one.
    n, lbl, st, _ = cv2.connectedComponentsWithStats(((blur(L, 1.3 * s) < 40) & (blur(b, 1.5 * s) < 13) & known).astype(np.uint8), connectivity=4)
    size = ppc / 61.5
    for x, y in PONDS:
        a, c = int(y * size + (ext.y1 + 37) * ppc), int(x * size + (-139 - ext.x0) * ppc)     # they were measured from cell -139,-37
        if not (0 <= a < ext.h * ppc and 0 <= c < ext.w * ppc):
            continue
        near = lbl[max(0, a - 6):a + 7, max(0, c - 6):c + 7]
        for i in set(near[near > 0].tolist()):
            if st[i, cv2.CC_STAT_AREA] < 40000 * s * s:
                out |= lbl == i
    n, lbl, st, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8))
    speck = st[:, cv2.CC_STAT_AREA] < 60 * s * s
    speck[0] = False
    out = (out | speck[lbl]) & known
    wm.log(f"  {Path(path).name}: {known.mean():.0%} of the sheet built, {out.sum() / known.sum():.0%} of that water")
    img[~known] = np.median(img[known & ~out][::97], 0)
    return img, out, known


# Inland water shown on TD3-book-Anvil_Region_Map.png, in pixels of the export at 1968 across.
PONDS = ((1058, 782), (1066, 838), (1092, 888), (1125, 908), (1215, 742), (1270, 745), (1315, 800), (1332, 822), (1225, 862), (1180, 740), (1525, 1115), (1520, 1105), (1150, 760),
         (1300, 765), (1240, 740), (1535, 1130),
         (1300, 1085), (1480, 1070), (1400, 1085), (1190, 820), (1150, 925))      # and the river, which bridges cut in pieces


# The Karth and its side stream where rapids, a bridge and an island break them up, then ponds. In cells
# from cell -120,22, read off the picture by eye.
KARTH = (((12.99, 15.80), (13.30, 15.18), (13.62, 14.69), (13.93, 14.33), (14.29, 14.06), (14.73, 13.86), (15.31, 13.75), (15.89, 13.68)), .46), \
    (((17.86, 13.39), (18.17, 13.68), (18.57, 13.82)), .39), (((18.97, 14.78), (19.38, 15.04)), .32), (((19.29, 10.98), (19.46, 10.54), (19.64, 10.18)), .41), \
    (((19.96, 10.88), (20.20, 10.63), (20.40, 10.27)), .36), (((21.70, 8.97), (21.92, 9.20)), .36)
TARNS = ((8.39, 2.77), (8.93, .98), (8.53, 4.38), (8.53, 5.49), (8.48, 3.57), (8.93, 1.25), (8.30, 2.95))


def from_reach(path, ppc=112):
    """(picture, water, known, crags, woods) of Home of the Nords' export.

    Unbuilt ground is one flat grey, and the mesas' cliffs stick out over it, so that goes by the pixel.
    Bare rock has hardly any colour, and the forest is the darkest green.
    """
    whole_ = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if whole_ is None:
        raise RuntimeError(f"could not read {path}")
    ext = THE_REACH
    if abs(whole_.shape[1] / whole_.shape[0] - ext.w / ext.h) > .02:
        raise RuntimeError(reshaped(path, "skyrim"))
    img = cv2.resize(whole_, (ext.w * ppc, ext.h * ppc), interpolation=cv2.INTER_AREA if whole_.shape[1] > ext.w * ppc else cv2.INTER_CUBIC)
    s = ppc / 112
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(n * s) | 1),) * 2)

    def parts(mask, least, most=1e12):
        n, lbl, st, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
        ok = (st[:, cv2.CC_STAT_AREA] > least * s * s) & (st[:, cv2.CC_STAT_AREA] < most * s * s)
        ok[0] = False
        return ok[lbl]

    flat = cv2.morphologyEx((np.abs(img.astype(int) - 64).max(2) <= 5).astype(np.uint8), cv2.MORPH_OPEN, ell(15))
    known = ~parts(flat, 30000)
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    (L, a, b), soft = cv2.split(lab), lambda v, r: blur(v, r * s)
    rough = np.sqrt(np.maximum(soft(L * L, 5) - soft(L, 5) ** 2, 0))
    water = parts(cv2.morphologyEx(np.uint8((rough < 3.4) & (soft(L, 4) > 18) & (soft(L, 4) < 27.5) & (soft(b, 5) < 3.6) & (soft(b, 5) > -2) & (soft(a, 5) < -1) & known), cv2.MORPH_OPEN, ell(5)), 900)
    river, shift = np.zeros(L.shape, np.uint8), (-120 - ext.x0, ext.y1 - 22)
    for line, wide in KARTH:
        cv2.polylines(river, [np.int32((np.array(line) + shift) * ppc)], False, 1, round(wide * ppc))
    loose = (rough < 6) & (soft(L, 2.5) > 15) & (soft(L, 2.5) < 30) & (soft(b, 3) < 6.5)
    water |= known & ((river > 0) & loose | (cv2.erode(river, ell(17)) > 0))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8((rough < 5) & (soft(L, 3) < 27) & (soft(b, 4) < 4.8) & (soft(a, 4) < -1) & known), cv2.MORPH_OPEN, ell(7)))
    for x, y in TARNS:
        c, d, k = int((y + shift[1]) * ppc), int((x + shift[0]) * ppc), round(9 * s)
        if not (0 <= c < ext.h * ppc and 0 <= d < ext.w * ppc):
            continue
        near = lbl[max(0, c - k):c + k, max(0, d - k):d + k]
        for i in set(near[near > 0].tolist()):
            if st[i, cv2.CC_STAT_AREA] < 30000 * s * s:
                water |= lbl == i
    water = cv2.morphologyEx(np.uint8(water), cv2.MORPH_CLOSE, ell(13)) > 0
    crags = (np.hypot(soft(a, 4), soft(b, 4)) < 5.4) & (soft(L, 5) > 17) & known & ~water
    crags = parts(cv2.morphologyEx(cv2.morphologyEx(np.uint8(crags), cv2.MORPH_CLOSE, ell(11)), cv2.MORPH_OPEN, ell(15)), 4500)
    crags |= parts(~crags, 0, 2500)
    crags &= ~water
    rest = (~crags & known & ~water).astype(np.float32)
    mean = lambda v: soft(v * rest, 16) / (soft(rest, 16) + 1e-3)
    woods = (mean(L) < 22.5) & (mean(a) < -.7) & (rest > 0)
    wm.log(f"  {Path(path).name}: {known.mean():.0%} of the sheet built; of that {water.sum() / known.sum():.0%} water, {crags.sum() / known.sum():.0%} cliffs, {woods.sum() / known.sum():.0%} forest")
    img = np.uint8(np.clip(img.astype(np.float32) * 2.3, 0, 255))        # it was taken at dusk
    img[~known] = np.median(img[known & ~water][::97], 0)
    return img, water, known, crags, woods


# --------------------------------------------------------------------------
# The planning maps: whole provinces, for what isn't released yet
# --------------------------------------------------------------------------

def plan_block(world):
    """The cells drawn of a province's planning map."""
    return Extent(*FACTS[world]["whole"]["plan"]["cells"])


def from_plan(path, which):
    """(water, blocks): the coast, lakes and rivers of a whole province off its planning map, 40 pixels to a
    cell, and in Cyrodiil the streets' blocks round the capital."""
    whole_ = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if whole_ is None:
        raise RuntimeError(f"could not read {path}")
    plan, C, ext = FACTS[which]["whole"]["plan"], 40, plan_block(which)
    left, top = plan["corner"]
    if whole_.shape[1] < (ext.x1 - left) * C or whole_.shape[0] < (top - ext.y0) * C:
        raise RuntimeError(f"{Path(path).name} has been shrunk or cut; the original planning map is needed, at 40 pixels to a cell")
    im = whole_[(top - ext.y1) * C:(top - ext.y0) * C, (ext.x0 - left) * C:(ext.x1 - left) * C]
    water, blocks = (plain_plan if which == "skyrim" else claimed_plan)(im)
    for kind, to in (("land", False), ("sea", True)):
        for x0, y0, x1, y1 in plan[kind]:
            water[max(0, round((ext.y1 - y1) * C)):max(0, round((ext.y1 - y0) * C)), max(0, round((x0 - ext.x0) * C)):max(0, round((x1 - ext.x0) * C))] = to
    water = despeck(despeck(water, 200), 160, True)
    return water, blocks & ~water


def despeck(mask, least, holes=False):
    """Drop the small pieces of a mask, or fill its small holes."""
    if holes:
        return ~despeck(~mask, least)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    ok = st[:, cv2.CC_STAT_AREA] >= least
    ok[0] = False
    return ok[lbl]


def plain_plan(im):
    """Skyrim's is flat colour under its lettering and icons, so a pixel goes with the plain ground nearest to it."""
    f = im.astype(int)
    # Sea has two shades, from the grid laid over it. Some settlements' squares are a paler blue.
    sea = np.minimum(np.abs(f - (191, 175, 142)).max(2), np.abs(f - (201, 187, 159)).max(2)) < 14
    dry = (f[..., 0] - f[..., 2] < -4) & (f.max(2) > 150) & (np.ptp(f, axis=2) < 70)
    near, wide = (np.stack([blur(m.astype(np.float32), r) for m in (sea, dry)]) for r in (2.2, 11))
    return np.where(near.max(0) > .25, near[0] > near[1], wide[0] > wide[1]), np.zeros(sea.shape, bool)


def claimed_plan(im):
    """Cyrodiil's is washed with a colour for each realm, cell by cell.

    Whatever the colour, water is the same step darker and bluer than the land, so each cell's own two
    shades tell them apart; where one has only the one, its neighbours' do.
    """
    C, (H, W) = 40, im.shape[:2]
    ny, nx = H // C, W // C
    code = (im // 6).astype(np.int32) @ np.array((2500, 50, 1))

    def shades(j, i):
        c, b = (a[j * C + 2:(j + 1) * C - 1, i * C + 2:(i + 1) * C - 1].reshape(-1, *a.shape[2:]) for a in (code, im))
        v, n = np.unique(c, return_counts=True)
        out = []
        for a in np.argsort(-n)[:8]:
            if n[a] < .04 * len(c):
                break
            m = np.median(b[c == v[a]], 0)
            if all(np.abs(e - m).max() >= 9 for e in out):
                out.append(m)
        return out

    def step(a, b):
        d = b - a
        return -72 < d[2] < -26 and d[2] + 22 < d[0] and -44 < d[1] < 2 and d[0] > d[1] - 2
    tones = [[shades(j, i) for i in range(nx)] for j in range(ny)]
    pairs = [[[(a, b) for a in t for b in t if step(a, b)] for t in row] for row in tones]
    often = []                                                   # a real pair of shades turns up in many cells
    for a, b in (p for row in pairs for q in row for p in q):
        for c in often:
            if np.abs(c[0] - a).max() < 7 and np.abs(c[1] - b).max() < 9:
                c[2] += 1
                break
        else:
            often.append([a, b, 1])
    often = [(a, b) for a, b, n in often if n > 2 and np.abs(b - (167, 178, 182)).max() > 5]     # that is bare land
    real = lambda p: any(np.abs(c[0] - p[0]).max() < 8 and np.abs(c[1] - p[1]).max() < 10 for c in often)
    pairs = [[[p for p in q if real(p)] for q in row] for row in pairs]
    dry, wet = np.zeros((2, H, W), np.float32)
    town = np.zeros((H, W), bool)
    for j in range(ny):
        for i in range(nx):
            here = slice(j * C, (j + 1) * C), slice(i * C, (i + 1) * C)
            px = im[here].reshape(-1, 1, 3).astype(np.float32)
            for use in ([p for r in pairs[max(0, j - 1):j + 2] for q in r[max(0, i - 1):i + 2] for p in q], often):
                if use:
                    a, b = (np.abs(px - np.unique([p[k] for p in use], axis=0)).max(2).min(1) for k in (0, 1))
                    if (np.minimum(a, b) < 9).mean() > .45:
                        break
            dry[here], wet[here] = a.reshape(C, C), b.reshape(C, C)
            town[here] = any(np.abs(t - (100, 110, 172)).max() < 14 for t in tones[j][i])      # the capital's own colour
    sure = np.minimum(dry, wet) < 11
    water = sure & (wet < dry)
    raw = water.copy()
    # A cell all of one kind is a settlement's square or a legend's if it doesn't go on over its sides.
    broad = cv2.morphologyEx(np.uint8(water), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))       # over the grid's lines
    broad = cv2.morphologyEx(broad, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))) > 0
    sides = [((slice(3, 6), slice(None)), (slice(-6, -3), slice(None)), -1, 0), ((slice(-6, -3), slice(None)), (slice(3, 6), slice(None)), 1, 0),
             ((slice(None), slice(3, 6)), (slice(None), slice(-6, -3)), 0, -1), ((slice(None), slice(-6, -3)), (slice(None), slice(3, 6)), 0, 1)]
    for turn in range(4):
        cells = water.reshape(ny, C, nx, C).swapaxes(1, 2)
        full, odd = cells[:, :, 3:-3, 3:-3].mean((2, 3)), []
        for j, i in np.argwhere((full < .12) | (full > .88)):
            out = [cells[j + b, i + a][far] != (full[j, i] > .5) for _, far, b, a in sides if 0 <= j + b < ny and 0 <= i + a < nx]
            if sum(v.mean() > .7 for v in out) >= 2 or full[j, i] > .88 and not broad[j * C:(j + 1) * C, i * C:(i + 1) * C].any():
                odd.append((j, i))
        for j, i in odd:
            here = slice(j * C, (j + 1) * C), slice(i * C, (i + 1) * C)
            water[here] = full[j, i] < .5
            sure[here] = True
    # Lettering and icons go with what is close by. Whole blocks nothing is known of go with their edges.
    near, wide = (np.stack([blur((sure & m).astype(np.float32), r) for m in (water, ~water)]) for r in (1.6, 9))
    out = np.where(near.max(0) > .25, near[0] > near[1], wide[0] > wide[1])
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8(~sure), cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)))
    for k in range(1, n):
        x, y, w, h, _ = st[k]
        box = slice(max(0, y - 30), y + h + 30), slice(max(0, x - 30), x + w + 30)
        part = np.uint8(lbl[box] == k)
        grown = cv2.dilate(part, np.ones((41, 41), np.uint8)) > 0
        rim = (cv2.dilate(part, np.ones((61, 61), np.uint8)) > 0) & ~grown & sure[box]
        out[box][grown] = rim.any() and out[box][rim].mean() > .5
    # Round the capital the same dark shade marks blocks of houses, with streets between them.
    blocks = raw & town
    blocks &= ~despeck(blocks, 1700)
    streets = cv2.dilate(np.uint8(blocks), np.ones((9, 9), np.uint8)) > 0
    return out & ~(town & streets & ~despeck(raw, 1700)), despeck(blocks, 12)


def murky_sea(img, known, s):
    """Water in the export: dark, a little green, and smooth. `s` is the scale against the copy this was tuned on.

    wikimap's own finder sees none here, as this sea is as dark as the ashlands and not bluer than the
    land. The ash is just as dark but rougher and without the green.
    """
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L, soft = lab[..., 0], lambda a, r: blur(a, r * s)
    l, a, b = soft(L, 1.2), soft(lab[..., 1], 2), soft(lab[..., 2], 2)
    rough = np.sqrt(np.maximum(soft(L * L, 2.2) - soft(L, 2.2) ** 2, 0))
    odd = np.sqrt(((l - 26) / 3) ** 2 + (np.minimum(a + 1.2, 0) / 1.4) ** 2 + (np.maximum(a + 1.2, 0) / 1.1) ** 2 + ((b - 3.6) / 1.7) ** 2 + (np.maximum(rough - 1, 0) / 1.6) ** 2)
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(n * s) | 1),) * 2)

    def parts(mask):
        return cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)

    core = cv2.morphologyEx((odd < 1.5).astype(np.uint8), cv2.MORPH_OPEN, ell(5))
    n, lbl, _, _ = parts((odd < 2.1) | (core > 0))
    keep = np.bincount(lbl.ravel(), core.ravel(), n) > 150 * s * s
    keep[0] = False
    sea = keep[lbl] & known
    # Rivers are too narrow for any smoothness: go by colour alone, then by shape.
    l, a, b = soft(L, .8), soft(lab[..., 1], 1.3), soft(lab[..., 2], 1.3)
    thin = cv2.morphologyEx(((l > 20.5) & (l < 33) & (a < -.9) & (a > -4) & (b > 1) & (b < 6.8) & known).astype(np.uint8), cv2.MORPH_OPEN, ell(3))
    n, lbl, st, _ = parts(thin)
    joins = np.bincount(lbl.ravel(), cv2.dilate(sea.astype(np.uint8), ell(5)).ravel(), n) > 0
    long = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) / s
    area = st[:, cv2.CC_STAT_AREA] / s ** 2
    keep = joins | (long > 24) & (area < .42 * long ** 2) & (area > 60)
    keep[0] = False
    out = sea | keep[lbl]
    # Bridges, reeds and boats break a river up: close short gaps where the ground is still greenish and dark.
    out |= (cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, ell(9)) > 0) & (a < -.3) & (l < 36) & known
    # Patches of sea that are only a shade off, and specks either way.
    n, lbl, st, _ = parts(~out & known)
    size = np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    dull = (np.bincount(lbl.ravel(), rough.ravel(), n) / size < 2.0) & (np.bincount(lbl.ravel(), a.ravel(), n) / size < -1.6) & (np.bincount(lbl.ravel(), l.ravel(), n) / size < 28)
    fill = (dull & (size < 4000 * s * s)) | (size < 22 * s * s)
    fill[0] = False
    out |= fill[lbl]
    n, lbl, st, _ = parts(out)
    keep = st[:, cv2.CC_STAT_AREA] > 60 * s * s
    keep[0] = False
    return keep[lbl]


# --------------------------------------------------------------------------
# Signs for places: small pen drawings, all in a box from -1 to 1
# --------------------------------------------------------------------------

def sign(kind, d, w, h, T, world=""):
    """`kind` is a place's `mark`; settlements also need the province whose houses they have."""
    if kind in settlements.GREAT or kind in settlements.KINDS:
        return settlements.sign(world, kind, d, w, h, T)
    c, r, k = w / 2, w * 0.46, max(1, round(w * 0.055))
    P = lambda pts: [(c + x * r, c + y * r) for x, y in pts]
    pale = tuple(int(v + (255 - v) * .5) for v in T.paper)

    def shape(pts, fill=pale):
        d.polygon(P(pts), fill=fill)
        d.line(P(pts + pts[:2]), fill=T.ink, width=k, joint="curve")

    def tower(x, y, s, tall, roof):
        shape([(x - s, y), (x - s, y - tall), (x + s, y - tall), (x + s, y)])
        shape([(x - s * 1.4, y - tall), (x, y - tall - s * 2.4), (x + s * 1.4, y - tall)], roof)

    if kind in ("dot", "seat"):                                  # the seat of a province has a ring round it
        if kind == "seat":
            disc(d, c, c, r, pale, T.ink, max(1, round(w * .07)))
        disc(d, c, c, r * (.58 if kind == "seat" else 1), T.accent, T.ink, max(1, round(w * .09)))
    elif kind in ("fort", "keep", "stronghold"):
        fill = T.accent if kind == "fort" else T.second if kind == "stronghold" else pale
        shape([(-.8, .75), (-.65, -.35), (-.35, -.35), (-.35, -.05), (-.15, -.05), (-.15, -.35), (.15, -.35), (.15, -.05), (.35, -.05), (.35, -.35), (.65, -.35), (.8, .75)], fill)
        shape([(-.16, .75), (-.16, .30), (.16, .30), (.16, .75)], T.ink)
    elif kind == "camp":
        shape([(-.8, .65), (0, -.65), (.8, .65)], T.second), shape([(-.2, .65), (0, .05), (.2, .65)], T.ink)
    elif kind == "shrine":
        shape([(0, -.85), (.55, 0), (0, .85), (-.55, 0)], T.accent), shape([(0, -.38), (.24, 0), (0, .38), (-.24, 0)])
    elif kind == "dwemer":
        teeth = [wm.polar(0, 0, .85 if i % 4 < 2 else .60, i / 32) for i in range(32)]
        shape(teeth, T.second), disc(d, c, c, r * .28, pale, T.ink, k)
    elif kind == "tomb":
        t = np.linspace(math.pi, 2 * math.pi, 14)
        shape([(-.5, .7)] + [(.5 * math.cos(a), -.2 + .5 * math.sin(a)) for a in t] + [(.5, .7)])
        d.line(P([(0, -.45), (0, .25)]), fill=T.ink, width=k), d.line(P([(-.22, -.2), (.22, -.2)]), fill=T.ink, width=k)
    elif kind in ("tower", "watch"):
        tower(0, .8, .26 if kind == "tower" else .18, 1.0, T.second if kind == "tower" else T.ink)
    elif kind == "mine":
        for s in (-1, 1):
            d.line(P([(-s * .6, .7), (s * .45, -.5)]), fill=T.ink, width=round(k * 1.6))
            d.line(P([(s * .10, -.72), (s * .5, -.52), (s * .75, -.08)]), fill=T.ink, width=round(k * 1.8), joint="curve")
    elif kind == "ayleid":
        disc(d, c, c, r * .92, pale, T.ink, k), disc(d, c, c, r * .60, T.accent, T.ink, k), disc(d, c, c, r * .24, pale, T.ink, k)
        for i in range(8):
            d.line([wm.polar(c, c, r * .62, i / 8), wm.polar(c, c, r * .92, i / 8)], fill=T.ink, width=k)
    elif kind == "direnni":
        t = np.linspace(0, 1, 12)
        shape([(-.62, .85)] + [(-.62 + .62 * u ** 2.2, .05 - .95 * u ** .8) for u in t] + [(.62 - .62 * u ** 2.2, .05 - .95 * u ** .8) for u in t[::-1]] + [(.62, .85)], T.second)
        shape([(-.28, .85), (-.28, .20), (0, -.22), (.28, .20), (.28, .85)])
    elif kind == "ruin":
        for x, y in ((-.55, -.35), (0, -.65), (.55, .0)):
            shape([(x - .15, .7), (x - .15, y), (x + .15, y + .12), (x + .15, .7)])
        d.line(P([(-.85, .72), (.85, .72)]), fill=T.ink, width=k)
    else:                                                        # a cave
        t = np.linspace(math.pi, 2 * math.pi, 14)
        shape([(-.7, .6)] + [(.7 * math.cos(a), .1 + .7 * math.sin(a)) for a in t] + [(.7, .6)])
        shape([(-.36, .6)] + [(.36 * math.cos(a), .25 + .4 * math.sin(a)) for a in t] + [(.36, .6)], T.ink)


SIZES = dict(capital=(2.5, 1.55), city=(1.25, 1.18), town=(.95, .95), village=(.72, .78), hamlet=(.52, .62), keep=(.80, .78), fort=(.72, .74), camp=(.56, .62),
             stronghold=(.62, .64))                              # radius of the sign, size of the lettering, in f
SITE = (.46, .54)
GREAT = 1.8                              # radius at least of a city's own sign, or it can't be made out
DOTS = dict(capital=.58, city=.40, town=.33, village=.26, hamlet=.20)      # what counts as a settlement, and the radius of its dot


# --------------------------------------------------------------------------
# What goes on top of the redrawn picture
# --------------------------------------------------------------------------

@dataclass
class Chart:
    """The generalised drawing: relief, border, signs and names, laid out for one sheet."""
    ext: Extent
    places: list
    known: np.ndarray
    zone: bool
    slug: str
    grid: int = 0
    small: float = 1.0      # signs and lettering against their usual size
    taken: list = field(default_factory=list)    # (x, y, r) that nothing else may cover
    lost: list = field(default_factory=list)     # names there was no room for
    drawn: list = field(default_factory=list)    # (place, x, y)
    clouds: bool = True     # over what isn't built; without them it is bare paper
    masthead: str = ""      # the name for the grand title, on the main map of the set
    roads: list = field(default_factory=list)    # (name, [(x, y) in cells, ...])
    real: object = None     # with `wild`: what is released
    cover: object = None    # with `wild`: where nothing is released yet, though the lie of the land is known
    wild: dict = field(default_factory=dict)     # ranges, woods and the border of a whole province, in cells
    blocks: object = None   # mask of a great town's blocks of houses
    crags: object = None    # masks of the picture's size: bare rock, and forest
    woods: object = None
    key: bool = False       # a legend, though it isn't a zone
    cloudiness: float = .56 # how much of `cover` lies under cloud
    hilly: bool = True      # hills and trees read off the picture; not where the ranges were set by hand
    clear: object = None    # the drawing before the clouds came over it
    rose: object = None     # finds the compass's place, clear of `taken` as far as it can be: (x, y, radius)
    fixed: object = None    # that place, once the legend has been laid clear of it
    slip: tuple = ()        # the legend's box: x, y, width, height
    aloft: bool = False     # the legend lies on the clouds

    def draw(self, plate, sea, img, theme):
        ph, pw = sea.shape
        s = self.scale = pw / self.ext.w                         # pixels to a cell on the sheet
        f = self.small * pw / (60 * math.sqrt(pw / ph))          # wikimap's type size for a map with no key
        rng = seeded(self.slug, "chart")
        # Seen from this far off, texture is noise: keep the coast, let the land go quieter.
        land = 1 - sea[..., None]
        plate = plate + (1 - plate) * land * (0.45 if self.zone else 0.58)
        plate = self.tinted(plate, sea, img)
        if self.crags is not None:
            plate = self.rocks(plate, sea, min(f, .55 * s) if self.wild else f, theme, rng)
        if self.zone:
            plate = self.border(plate, sea, f, theme)
        pen = wm.Pen(pw, ph, theme)
        spots = self.settle(pw, ph, f)
        names = self.letter(pen, spots, sea, f)
        if not self.zone:
            self.outside = np.zeros((ph, pw), np.float32)
        table = self.legend(pen, spots, names, sea, f, theme) if self.zone or self.key else None
        if table:
            names.append(table)
        halo = Image.new("L", (pw, ph), 0)
        if self.wild:
            plate = self.streets(plate, f, theme)
            self.sierra(pen, sea, f, theme, rng, spots, names)
        if self.hilly and (not self.wild or not self.known.all()):    # on a province's own sheet the ranges are enough
            self.relief(pen, img, sea, f, theme, rng, spots, names)
        for name, line in self.roads:
            (self.track if name == "track" else self.road)(pen, line, f, theme)
        if self.woods is not None:
            self.forest(pen, min(f, .62 * s) if self.wild else f, theme, rng, spots, names)
        if self.grid:
            self.graticule(pen, f, theme)
        ink = Image.new("RGBA", (pw, ph), theme.ink + (0,))
        for p, x, y, r in spots:
            pen_sign = pen.sprite(2 * r, 2 * r, lambda d, w, h, p=p: sign(p.mark, d, w, h, theme, p.world))
            ink.alpha_composite(pen_sign, (max(0, round(x - r)), max(0, round(y - r))))
        for im, x, y in names:
            ink.alpha_composite(im, (x, y))
        # Lettering stands on bare paper, as if the engraver had stopped short of it.
        halo.paste(ink.getchannel("A"))
        grown = np.asarray(halo.filter(ImageFilter.MaxFilter(2 * max(1, round((.10 if self.crags is None else .17) * f)) + 1)), np.float32) / 255
        clear = np.clip(blur(grown, .10 * f) * 1.1, 0, 1)[..., None] * .86
        plate = self.unknown(plate, sea, f, rng)
        self.clear = plate
        if self.clouds and not self.known.all():
            plate = self.overcast(plate, spots, names, f, theme)
        self.frontier(ink, sea, f, theme, spots, names)
        for layer in (pen.im, ink):
            if layer is ink:
                if self.clouds and self.cover is not None:       # these are thin, and go over the drawing
                    plate = self.overcast(plate, spots, names, f, theme, True)
                plate = plate + (1 - plate) * clear
            q = np.asarray(layer, np.float32) / 255
            a = q[..., 3:] * .94
            plate = plate * (1 - a) + q[..., :3] * a
        return plate, sea

    def on_sheet(self, mask, pw, ph, r=0.0):
        a = cv2.resize(mask.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA if pw < mask.shape[1] else cv2.INTER_LINEAR)
        return blur(a, r) if r else a

    def rocks(self, plate, sea, f, T, rng):
        """Cliffs and mountains in hachures: strokes that run downhill from every crest, heavy on the
        side away from the light."""
        ph, pw = sea.shape
        rock = smoothstep(self.on_sheet(self.crags, pw, ph, .10 * f), .42, .58) * (1 - sea)
        solid = np.uint8(rock > .5)
        deep = blur(cv2.distanceTransform(solid, cv2.DIST_L2, 5), .10 * f)
        gy, gx = np.gradient(blur(deep, .12 * f))                # points uphill, away from the edge
        n = np.maximum(np.hypot(gx, gy), 1e-3)
        ux, uy = gx / n, gy / n
        lee = np.clip(-(ux * .62 + uy * .78), -1, 1)             # 1 where a slope faces down and to the right
        off = .24 * f
        foot = blur(cv2.warpAffine(rock, np.float32([[1, 0, off], [0, 1, off]]), (pw, ph)), .18 * f) * (1 - rock) * (1 - sea)
        plate = plate * (1 - foot[..., None] * .34)
        shade = np.clip(.97 - .17 * np.clip(blur(lee, .10 * f), 0, 1), 0, 1)[..., None] * np.array((.945, .96, .985), np.float32)
        plate = plate * (1 - rock[..., None]) + (.45 * plate + .55) * shade * rock[..., None]
        ink = Image.new("L", (pw, ph), 0)
        d = ImageDraw.Draw(ink)
        tier = .46 * f
        warp = noise(rng, ph, pw, 1.1 * f, 2) * .13 * f          # so the tiers don't run like machined steps
        level = deep + warp * (deep > .3 * tier)
        for k in range(int(level.max() / tier) + 1):
            ring = cv2.findContours(np.uint8((level > k * tier + 1) & (solid > 0)), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]
            for line in ring:
                line = line[:, 0]
                if len(line) < 1.2 * f:
                    continue
                i = 0.0
                while i < len(line):
                    x, y = line[int(i)]
                    dark = float(lee[y, x])
                    i += f * (.115 - .035 * dark) * rng.uniform(.75, 1.3)
                    if dark < -.25 and rng.random() < .30:
                        continue
                    long = tier * (.80 + .35 * dark) * rng.uniform(.65, 1.12)
                    px, py, pts = float(x), float(y), [(float(x), float(y))]
                    for _ in range(4):                           # climb from the foot of the slope
                        c, e = min(ph - 1, max(0, int(py))), min(pw - 1, max(0, int(px)))
                        px, py = px + ux[c, e] * long / 4, py + uy[c, e] * long / 4
                        pts.append((px, py))
                    wide = f * (.050 + .045 * max(0, dark))
                    for j in range(4):
                        d.line([pts[j], pts[j + 1]], fill=round(150 + 90 * max(0, dark)), width=max(1, round(wide * (1.15 - .28 * j))))
                if k == 0:                                       # the rim itself
                    p = line.astype(np.float32)
                    for j in range(0, len(p), 6):
                        x, y = line[j]
                        q = p[np.arange(j, j + 8) % len(p)]
                        d.line([tuple(v) for v in q], fill=235, width=max(1, round(f * (.045 + .075 * max(0, float(lee[y, x]))))))
        a = blur(np.asarray(ink, np.float32) / 255, .6)[..., None] * .88 * (1 - sea[..., None])
        return plate * (1 - a) + np.array(T.ink, np.float32) / 255 * a

    def forest(self, pen, f, T, rng, spots, names):
        """Rows of firs wherever the picture has forest."""
        pw, ph = pen.im.size
        q = max(1, round(pw / 700))
        free = cv2.resize(self.woods.astype(np.float32), (pw // q, ph // q), interpolation=cv2.INTER_AREA) > .75
        yy, xx = np.ogrid[:free.shape[0], :free.shape[1]]
        for _, x, y, r in spots:
            free &= np.hypot(xx - x / q, yy - y / q) > (r + .35 * f) / q
        for im, x, y in names:
            free[int(max(0, (y - .10 * f) / q)):int((y + im.height + .55 * f) / q), int(max(0, (x - .3 * f) / q)):int((x + im.width + .3 * f) / q)] = False
        for _, line in self.roads:
            lane = np.zeros(free.shape, np.uint8)
            cv2.polylines(lane, [np.int32([[v / q for v in self.ext.pixel(x, y, self.scale)] for x, y in line])], False, 1, max(1, round(.8 * f / q)))
            free &= lane == 0
        step, leaf = .66 * f, tuple(int(.45 * a + .55 * b) for a, b in zip(T.paper, (86, 112, 80)))
        for j in range(int(ph / (step * .70)) + 1):
            for i in range(int(pw / step) + 1):
                x, y = (i + .5 * (j % 2) + rng.uniform(-.22, .22)) * step, (j + rng.uniform(-.2, .2)) * step * .70
                a, b = int(y / q), int(x / q)
                if not (0 <= a < free.shape[0] and 0 <= b < free.shape[1]) or not free[a, b]:
                    continue
                h, k = f * rng.uniform(.52, .74), max(1, round(.030 * f))
                pen.d.line([(x, y), (x, y - h * .2)], fill=T.ink + (220,), width=max(1, round(.06 * f)))
                for n in range(3):
                    w, top = h * (.30 - .065 * n), y - h * (.14 + .25 * n)
                    pts = [(x - w, top), (x, top - h * .40), (x + w, top)]
                    pen.d.polygon(pts, fill=leaf + (255,))
                    pen.d.polygon([(x + w * .1, top), (x, top - h * .40), (x + w, top)], fill=tuple(int(v * .72) for v in leaf) + (255,))
                    pen.d.line(pts + pts[:1], fill=T.ink + (225,), width=k, joint="curve")

    def tinted(self, plate, sea, img):
        """The colours of the land laid on thin: ash grey, forest green, the red of the south."""
        ph, pw = sea.shape
        k = min(1.0, 700 / img.shape[1])
        small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        dry = cv2.resize((1 - sea) * cv2.resize(self.known.astype(np.float32), (pw, ph)), small.shape[1::-1], interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        r = .45 * small.shape[1] / self.ext.w                    # blurred over about a cell, within the land
        lab = np.dstack([blur(lab[..., i] * dry, r) / (blur(dry, r) + .02) for i in range(3)])
        if dry.sum() < 50:
            return plate
        mid = float((lab[..., 0] * dry).sum() / dry.sum())
        wash = np.dstack([np.clip(88 + .55 * (lab[..., 0] - mid), 76, 97), np.clip(1.25 * lab[..., 1], -16, 26), np.clip(1.25 * lab[..., 2], -6, 34)]).astype(np.float32)
        rgb = cv2.resize(np.clip(cv2.cvtColor(wash, cv2.COLOR_LAB2RGB), 0, 1), (pw, ph), interpolation=cv2.INTER_CUBIC)
        return plate * (1 - (1 - np.clip(rgb, 0, 1)) * (1 - sea[..., None]) * .62)

    @property
    def cloudy(self):
        return self.clouds and (self.cover is not None or not self.known.all())

    def where(self, p):
        return self.ext.pixel(p.x, p.y, self.scale)

    # -- signs ------------------------------------------------------------

    def settle(self, pw, ph, f):
        """Signs that fit, the most important first: (place, x, y, radius)."""
        out = []
        for p in sorted(self.places, key=lambda p: (not p.inside, RANK.get(p.kind, 6), p.level)):
            kind = p.kind
            x, y = self.where(p)
            if kind == "land" or not (0 < x < pw and 0 < y < ph):
                continue
            r = p.size * f * (1 if p.inside else .8)
            if p.mark in settlements.GREAT:                      # no larger than its neighbours leave room for
                near = [math.dist((x, y), self.where(q)) / .80 - q.size * f * (1 if q.inside else .8) for q in self.places if q is not p and q.kind != "land"]
                r = min(r, max(SIZES[kind][0] * f * (1 if p.inside else .8), min(near, default=r) * .99))
            if x < r or y < r or x > pw - r or y > ph - r or any(math.hypot(x - a, y - b) < .80 * (r + c) for _, a, b, c in out):
                self.lost.append(f"{p.name} (sign and name)")
                continue
            out.append((p, x, y, r))
            self.taken.append((x, y, r))
            self.drawn.append((p, x, y))
        return out

    # -- names ------------------------------------------------------------

    def letter(self, pen, spots, sea, f):
        """Names beside their signs: eight places round each are tried and the quietest one wins."""
        ph, pw = sea.shape
        boxes = [(x - r, y - r, x + r, y + r) for _, x, y, r in spots]
        own = {id(q[0]): i for i, q in enumerate(spots)}
        for _, line in self.roads:                               # names keep off the roads
            for (x0, y0), (x1, y1) in zip(line, line[1:]):
                n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) * self.scale / (.4 * f)))
                for u in np.linspace(0, 1, n + 1):
                    x, y = self.ext.pixel(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, self.scale)
                    boxes.append((x - .15 * f, y - .15 * f, x + .15 * f, y + .15 * f))
        there = self.known.astype(np.float32)
        kx, ky = there.shape[1] / pw, there.shape[0] / ph

        def missing(a, b, w, h):
            """How much of a name would lie where nothing is built."""
            part = there[max(0, int(b * ky)):int((b + h) * ky) + 1, max(0, int(a * kx)):int((a + w) * kx) + 1]
            return 1 - float(part.mean()) if part.size else 1.0

        shore = np.abs(sea - blur(sea, .5 * f))
        stony = self.on_sheet(self.crags, pw, ph) if self.crags is not None else np.zeros_like(sea)
        table = cv2.integral((shore + .45 * stony).astype(np.float32))
        out = []

        paved = range(len(spots), len(boxes))

        def free(box, but=-1, over=False):
            x0, y0, x1, y1 = box
            if x0 < .3 * f or y0 < .3 * f or x1 > pw - .3 * f or y1 > ph - .3 * f:
                return False
            return all(i == but or over and i in paved or x1 < a or x0 > c or y1 < b or y0 > d for i, (a, b, c, d) in enumerate(boxes))

        def busy(box):
            x0, y0, x1, y1 = (int(v) for v in box)
            return float(table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]) / max(1, (x1 - x0) * (y1 - y0))

        def put(im, box):
            boxes.append(box)
            out.append((im, round(box[0]), round(box[1])))
            x0, y0, x1, y1 = box
            h = (y1 - y0) / 2
            for x in np.arange(x0 + h, max(x0 + h, x1 - h) + 1, h):
                self.taken.append((x, (y0 + y1) / 2, h * 1.2))

        T_ink = tuple(int(.75 * a + .25 * b) for a, b in zip(pen.t.ink, pen.t.second))
        # Lands and waters have no sign: their names lie across them, spaced out.
        for p in sorted((p for p in self.places if p.kind == "land"), key=lambda p: p.level):
            x, y = self.where(p)
            if not (0 < x < pw and 0 < y < ph):
                continue
            wet = p.name != "The Rift" and bool(WATERS.search(p.name) or p.name.endswith(" Road"))
            minor = self.crags is not None and p.level >= 13 and not wet     # mesas and passes, beneath the regions they are in
            h = round(1.2 * f)                                   # on the water if it is wide enough, else beside it
            open_ = wet and not minor and ("River" not in p.name or float(sea[max(0, int(y) - h):int(y) + h, max(0, int(x) - 3 * h):int(x) + 3 * h].mean()) > .5)
            best = None
            for k in (1, .85, .7, .58):                          # smaller is better than far from home
                im = self.spaced(pen, p.name, ((1.7 if p.level <= 10 else .80) if wet else 1.5 if p.level <= 11 else .85) * f * k, wet or minor, T_ink if minor else None)
                # Its point is where the interactive map has it, so it may move a little out of the way.
                far = 9 if p.level <= 10 else 4                  # a whole island has more room to choose from
                tries = [(x - im.width / 2 + dx * f, y - im.height / 2 + dy * f) for dx in range(-far, far + 1) for dy in np.arange(-far, far + 1, .75)]
                fits = [(abs(a - x + im.width / 2) + 1.5 * abs(b - y + im.height / 2) + 6 * f * abs(open_ - float(sea[int(b):int(b + im.height), int(a):int(a + im.width)].mean())) + 14 * f * missing(a, b, im.width, im.height)
                         + 5 * f * float(stony[int(b):int(b + im.height):3, int(a):int(a + im.width):3].mean()), a, b)
                        for a, b in tries if free((a, b, a + im.width, b + im.height))]
                if fits:
                    cost, a, b = min(fits)
                    if best is None or cost + 9 * f * (1 - k) < best[0]:
                        best = cost + 9 * f * (1 - k), im, a, b
            if best:
                _, im, a, b = best
                put(im, (a, b, a + im.width, b + im.height))
            else:
                self.lost.append(p.name)

        for p, x, y, r in spots:
            kind = p.kind
            size, grand = SIZES.get(kind, SITE)[1] * f * (1 if p.inside else .82), kind in ("capital", "city", "town")
            for k in (1, .88, .78):
                im = self.plain(pen, p.name, size * k, "caps" if grand else "text" if RANK.get(kind, 6) < 5 else "italic", p.inside)
                w, h, g = im.width, im.height, .10 * f
                spot = {"E": (x + r + g, y - h / 2, 0), "W": (x - r - g - w, y - h / 2, .02), "S": (x - w / 2, y + r + g / 2, .03), "N": (x - w / 2, y - r - g / 2 - h, .04),
                        "NE": (x + .7 * r + g, y - .7 * r - h, .05), "SE": (x + .7 * r + g, y + .7 * r, .05), "NW": (x - .7 * r - g - w, y - .7 * r - h, .07), "SW": (x - .7 * r - g - w, y + .7 * r, .07)}
                fits = []
                for a, b, cost in spot.values():
                    box = (a, b, a + w, b + h)
                    if free(box, own[id(p)], kind == "capital"):
                        fits.append((cost + 1.5 * busy(box), box))
                if fits:
                    put(im, min(fits)[1])
                    break
            else:
                self.lost.append(p.name)
        return out

    def legend(self, pen, spots, names, sea, f, T):
        """What the lesser signs mean, on a slip laid where it hides least, on the clouds if they are wide enough; None if there is no room."""
        kinds = [k for k in CALLED if k not in ("city", "town", "village") and any(p.mark == k for p, *_ in spots)]
        if not kinds:
            return None
        font, row, pad = pen.font("text", .56 * f), .98 * f, .55 * f
        cols = 1 if len(kinds) < 5 else 2
        rows, wide = math.ceil(len(kinds) / cols), max(pen.d.textlength(CALLED[k], font=font) for k in kinds) + 1.7 * f
        w, h = round(cols * wide + 2 * pad), round(rows * row + 2 * pad)
        ph, pw = sea.shape
        boxes = [(x - r, y - r, x + r, y + r) for _, x, y, r in spots] + [(x, y, x + im.width, y + im.height) for im, x, y in names]

        cloud = cv2.resize(np.float32(~self.known), (pw, ph), interpolation=cv2.INTER_AREA) if self.clouds else np.zeros_like(sea)

        def under_cloud(x, y):
            m = .4 * f
            return float(cloud[max(0, int(y - m)):int(y + h + m), max(0, int(x - m)):int(x + w + m)].min()) > .99

        def quietest(rose, clouds=True):
            best = None
            for x in np.linspace(.6 * f, pw - w - .6 * f, 24):
                for y in np.linspace(.6 * f, ph - h - .6 * f, 30):
                    if any(x - .4 * f < c and x + w + .4 * f > a and y - .4 * f < d and y + h + .4 * f > b for a, b, c, d in boxes):
                        continue
                    if rose and covers(rose, (x, y, w, h), .4 * f):
                        continue
                    at = (slice(int(y), int(y + h), 9), slice(int(x), int(x + w), 9))
                    cost = float((1 - sea[at]).mean()) + .8 * float((1 - self.outside[at]).mean())
                    if clouds and under_cloud(x, y):                        # the best place, as there is nothing to hide
                        cost = -1
                    cost += .3 * (min(x, pw - w - x) / pw + min(y, ph - h - y) / ph)
                    if best is None or cost < best[0]:
                        best = cost, round(x), round(y)
            return best and best[1:]

        def dots(x, y):
            return [(u, v, h * .4) for u in np.arange(x + h / 4, x + w, h / 2) for v in (y + h / 4, y + 3 * h / 4)]
        # The compass goes where it would with the legend on open sea or land, and then the legend keeps off it. Its
        # place decides how much of the compass the frame cuts off, so clouds are left out of that.
        at = quietest(None, False)
        if at and self.rose:
            self.fixed = self.rose(self.taken + dots(*at))
            at = quietest(self.fixed)
            high = quietest(None)
            if under_cloud(*high) and not (at and under_cloud(*at)):      # the compass has the only clouds, and moves
                rose = self.rose(self.taken + dots(*high))
                if not covers(rose, (*high, w, h)):
                    self.fixed, at = rose, high
        if at is None:
            wm.log("  no room for the legend")
            return None
        x, y = at
        self.slip, self.aloft = (x, y, w, h), under_cloud(x, y)
        im = Image.new("RGBA", (w, h), tuple(int(v + (255 - v) * .35) for v in T.paper) + (235,))
        d = ImageDraw.Draw(im)
        for i, k in ((0, .07), (.17 * f, .03)):
            d.rectangle([i, i, w - 1 - i, h - 1 - i], outline=T.ink + (255,), width=max(1, round(k * f)))
        for n, kind in enumerate(kinds):
            a, b = pad + (n // rows) * wide, pad + (n % rows + .5) * row
            r = .42 * f
            im.alpha_composite(pen.sprite(2 * r, 2 * r, lambda d, w, h, k=kind: sign(k, d, w, h, T, next(p.world for p, *_ in spots if p.mark == k))), (round(a), round(b - r)))
            d.text((a + 1.15 * f, b), CALLED[kind], font=font, fill=T.ink + (255,), anchor="lm")
        self.taken += dots(x, y)
        return im, x, y

    def plain(self, pen, text, size, face, inside=True):
        T, font = pen.t, pen.font(face, size)
        x0, y0, x1, y1 = font.getbbox(text)
        im = Image.new("RGBA", (x1 - x0 + 2, y1 - y0 + 2), T.ink + (0,))
        ImageDraw.Draw(im).text((1 - x0, 1 - y0), text, font=font, fill=(T.ink if inside else wm.muted(T.ink, .5)) + (255 if inside else 205,))
        return im

    def spaced(self, pen, text, size, wet, tone=None):
        """Letters set apart along a shallow arc."""
        T = pen.t
        face, colour = ("italic", legible(tuple(int(v * .45) for v in T.water), T.paper)) if wet else ("caps", T.accent)
        if text.endswith(" Road"):
            wet, face, colour = True, "italic", T.ink
        colour = tone or colour
        text, font, gap = text if wet else text.upper(), pen.font(face, size), size * (.16 if wet else .62)
        widths = [pen.d.textlength(c, font=font) for c in text]
        w, rise = sum(widths) + gap * (len(text) - 1), 0.0 if wet else size * .35
        im = Image.new("RGBA", (round(w + size), round(size * 1.6 + rise)), colour + (0,))
        d, x = ImageDraw.Draw(im), size / 2
        for c, cw in zip(text, widths):
            u = (x + cw / 2 - size / 2) / max(1, w) * 2 - 1
            d.text((x, size * 1.15 + rise * u * u), c, font=font, fill=colour + (225,), anchor="ls")
            x += cw + gap
        return im.crop(im.getbbox())

    # -- the lie of the land ----------------------------------------------

    def relief(self, pen, img, sea, f, theme, rng, spots, names):
        """Hills where the ground is broken and trees where it is green, instead of every rock.

        Both are read off the picture: there are no heights to be had from it.
        """
        ph, pw = sea.shape
        q = max(1, round(pw / 700))
        small = cv2.resize(img, (pw // q, ph // q), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        dry = cv2.resize(1 - sea, small.shape[1::-1], interpolation=cv2.INTER_AREA) > .98
        there = cv2.resize((self.depth(pw) > 1.8 * self.melt(f)).astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        ok = cv2.erode((dry & there).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if ok.mean() < .02:
            return
        L = lab[..., 0]
        if self.wild:
            ok &= cv2.erode(cv2.resize(self.real.astype(np.uint8), ok.shape[::-1], interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
        if not ok.any():
            return
        w = ok.astype(np.float32)
        near = lambda a, r: blur(a * w, r) / (blur(w, r) + 1e-3)
        reach = max(1.5, .8 * f / q)
        level = near(L, reach)                                   # against its own brightness, or dark mountains would look flat
        rough = 40 * np.sqrt(np.maximum(near((L - level) ** 2, reach), 0)) / np.maximum(level, 12)
        green = near(-lab[..., 1], reach)
        high, woody = np.percentile(rough[ok], 66), max(2.0, float(np.percentile(green[ok], 62)))
        free = ok.copy()
        if self.crags is not None:                               # where the rocks themselves are drawn, hills only fill in
            free &= cv2.dilate(cv2.resize(self.crags.astype(np.uint8), free.shape[::-1], interpolation=cv2.INTER_NEAREST), np.ones((2 * round(.7 * f / q) + 1,) * 2, np.uint8)) == 0
        if self.woods is not None:
            free &= cv2.resize(self.woods.astype(np.uint8), free.shape[::-1], interpolation=cv2.INTER_NEAREST) == 0
        yy, xx = np.ogrid[:small.shape[0], :small.shape[1]]
        for _, x, y, r in spots:
            free &= np.hypot(xx - x / q, yy - y / q) > (r + .9 * f) / q
        for im, x, y in names:
            free[int(max(0, (y - .9 * f) / q)):int((y + im.height + .5 * f) / q), int(max(0, (x - .9 * f) / q)):int((x + im.width + .9 * f) / q)] = False
        for _, line in self.roads:                               # nothing grows on a road
            pts = np.int32([[v / q for v in self.ext.pixel(x, y, self.scale)] for x, y in line])
            lane = np.zeros(free.shape, np.uint8)
            cv2.polylines(lane, [pts], False, 1, max(1, round(1.3 * f / q)))
            free &= lane == 0
        # Rows from north to south, so nearer hills stand in front.
        step = (1.55 if self.zone else 1.25) * f
        for j in range(int(ph / (step * .62))):
            for i in range(int(pw / step)):
                x, y = (i + .5 * (j % 2) + rng.uniform(.1, .9)) * step, (j + rng.uniform(.2, .8)) * step * .62
                a, b = int(y / q), int(x / q)
                if not (0 <= a < free.shape[0] and 0 <= b < free.shape[1]) or not free[a, b]:
                    continue
                up = (rough[a, b] - high) / max(.5, high)
                if up > 0 and rng.random() < .80:
                    self.hill(pen, x, y, f * min(1.15, .55 + .9 * up), theme, rng)
                elif green[a, b] > woody and up < -.05 and rng.random() < .62:
                    self.tree(pen, x, y, f * rng.uniform(.30, .40), theme)

    def road(self, pen, line, f, T):
        """A paved road: two thin lines with ties across, like a rope laid over the land."""
        p = np.array([self.ext.pixel(x, y, self.scale) for x, y in line], np.float32)
        p = np.array(masthead.smooth(p, len(p) * 14), np.float32)
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        at = np.arange(0, run[-1], .10 * f)
        x, y = np.interp(at, run, p[:, 0]), np.interp(at, run, p[:, 1])
        x, y = (np.convolve(np.pad(v, 4, "edge"), np.ones(9) / 9, "valid") for v in (x, y))
        dx, dy = np.gradient(x), np.gradient(y)
        n = np.maximum(np.hypot(dx, dy), 1e-6)
        nx, ny, w = -dy / n, dx / n, .105 * f
        body = list(zip(x + nx * w, y + ny * w)) + list(zip(x - nx * w, y - ny * w))[::-1]
        pen.d.polygon(body, fill=tuple(int(.45 * a + .55 * b) for a, b in zip(T.paper, T.second)) + (235,))
        for k in (-1, 1):
            pen.d.line(list(zip(x + k * nx * w, y + k * ny * w)), fill=T.ink + (230,), width=max(1, round(.045 * f)), joint="curve")
        for i in range(3, len(x) - 2, 5):
            pen.d.line([(x[i] - nx[i] * w, y[i] - ny[i] * w), (x[i] + nx[i] * w, y[i] + ny[i] * w)], fill=T.ink + (150,), width=max(1, round(.03 * f)))

    def track(self, pen, line, f, T):
        """An unpaved way: dashes."""
        p = np.array(masthead.smooth([self.ext.pixel(x, y, self.scale) for x, y in line], len(line) * 14), np.float32)
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        at = lambda q: (float(np.interp(q, run, p[:, 0])), float(np.interp(q, run, p[:, 1])))
        for q in np.arange(0, run[-1], .30 * f):
            dash = [at(min(run[-1], q + u * .18 * f)) for u in (0, .5, 1)]
            pen.d.line(dash, fill=tuple(T.paper) + (255,), width=max(2, round(.17 * f)))
            pen.d.line(dash, fill=tuple(int(.45 * a + .55 * b) for a, b in zip(T.ink, T.second)) + (255,), width=max(1, round(.085 * f)))

    @staticmethod
    def hill(pen, x, y, s, T, rng):
        """A molehill: one bold flank, one light one, and shading down the lee side."""
        t = np.linspace(0, 1, 9)
        top = (x + rng.uniform(-.1, .1) * s, y - s * rng.uniform(.75, .95))
        left = [(x - .8 * s + (top[0] - x + .8 * s) * u, y - (y - top[1]) * u ** .8) for u in t]
        right = [(top[0] + (x + .8 * s - top[0]) * u, top[1] + (y - top[1]) * u ** 1.25) for u in t]
        k = max(1, round(s * .055))
        pen.d.polygon(left + right, fill=tuple(int(v + (255 - v) * .6) for v in T.paper) + (150,))
        pen.d.line(left, fill=T.ink + (170,), width=k)
        pen.d.line(right, fill=T.ink + (225,), width=round(k * 1.5))
        for u in (.18, .38, .58, .78):
            i = int(u * 8)
            a = right[i]
            pen.d.line([a, (a[0] - .10 * s, min(y, a[1] + .38 * s * (1 - .5 * u)))], fill=T.ink + (130,), width=max(1, round(k * .7)))

    @staticmethod
    def tree(pen, x, y, s, T):
        k = max(1, round(s * .10))
        pen.d.line([(x, y), (x, y - s * .7)], fill=T.ink + (170,), width=k)
        pen.d.ellipse([x - s * .48, y - s * 1.5, x + s * .48, y - s * .5], fill=tuple(int(.55 * a + .45 * b) for a, b in zip(T.paper, T.second)) + (170,), outline=T.ink + (170,), width=k)

    # -- edges ------------------------------------------------------------

    def border(self, plate, sea, f, theme):
        """Fade what lies outside the zone and dot a line between.

        The wiki gives no outline as data, so a cell goes with whichever place is nearest to it.
        """
        ph, pw = sea.shape
        q = max(1, round(pw / 420))
        yy, xx = np.mgrid[0:ph // q, 0:pw // q].astype(np.float32) * q
        near = {True: np.full(xx.shape, 1e9, np.float32), False: np.full(xx.shape, 1e9, np.float32)}
        for p in self.places:
            if p.kind != "land":
                x, y = self.where(p)
                near[p.inside] = np.minimum(near[p.inside], np.hypot(xx - x, yy - y))
        self.outside = np.zeros((ph, pw), np.float32)
        if near[False].min() > 1e8:
            return plate
        edge = near[False] - near[True]
        limit = 4.5 * self.scale - near[True]                    # nor does it reach far beyond its last place
        edge = blur(np.minimum(edge, 2 * limit), 14)
        # One piece without holes: a village the page forgot to mention doesn't make an enclave, nor a stray one an exclave.
        n, part, st, _ = cv2.connectedComponentsWithStats((edge > 0).astype(np.uint8))
        if n > 2:
            big = st[1:, cv2.CC_STAT_AREA].max()
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] < .25 * big:
                    edge[part == i] = -np.abs(edge[part == i])
        n, part, st, _ = cv2.connectedComponentsWithStats((edge <= 0).astype(np.uint8))
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            if x > 0 and y > 0 and x + w < edge.shape[1] and y + h < edge.shape[0]:
                edge[part == i] = np.abs(edge[part == i]) + .1
        edge = blur(edge, 4)
        for p in self.places:                                    # and what lies inside belongs
            x, y = self.where(p)
            a, b = int(y / q), int(x / q)
            p.inside = 0 <= a < edge.shape[0] and 0 <= b < edge.shape[1] and bool(edge[a, b] > 0)
        side = cv2.resize(edge, (pw, ph), interpolation=cv2.INTER_CUBIC)
        self.outside = out = 1 - smoothstep(side, -1.2 * f, .4 * f)
        plate = plate + (1 - plate) * (out * (1 - sea) * .48)[..., None]
        tint = np.exp(-np.clip(side, 0, None) / (.9 * f)) * (side > 0) * (1 - sea)
        plate = plate * (1 - .20 * tint[..., None] * (1 - np.array(theme.accent, np.float32) / 255))
        im = Image.new("L", (pw, ph), 0)
        d, dot = ImageDraw.Draw(im), .085 * f
        for line in cv2.findContours((edge > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            p = line[:, 0].astype(np.float32) * q
            if len(p) < 40:
                continue
            p = np.stack([np.convolve(np.pad(p[:, i], 6, "wrap"), np.ones(13) / 13, "valid") for i in (0, 1)], 1)
            run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            for t in np.arange(0, run[-1], .48 * f):
                x, y = np.interp(t, run, p[:, 0]), np.interp(t, run, p[:, 1])
                if f < x < pw - f and f < y < ph - f and sea[int(y), int(x)] < .3:
                    d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=255)
        a = np.asarray(im, np.float32)[..., None] / 255 * .85
        return plate * (1 - a) + np.array(legible(theme.accent, theme.paper), np.float32) / 255 * a

    def depth(self, pw):
        """How far inside the built-up part of the world each point is, in the sheet's pixels."""
        if self.known.all():
            return np.full(self.known.shape, 1e6, np.float32)
        pad = 64                                                 # the picture's own edge is not an end of the world
        k = np.pad(self.known.astype(np.uint8), pad, mode="edge")
        return cv2.distanceTransform(k, cv2.DIST_L2, 5)[pad:-pad, pad:-pad] * pw / self.known.shape[1]

    def melt(self, f):
        """How gradually the drawing gives out; a small province mustn't vanish in it."""
        return min(f, 1.1 * self.scale) if not self.zone else f

    def unknown(self, plate, sea, f, rng):
        """Where nothing has been built the drawing runs out into bare paper. `sea` is changed too."""
        if self.known.all():
            return plate
        ph, pw = sea.shape
        f = self.melt(f)
        deep = cv2.resize(self.depth(pw), (pw, ph), interpolation=cv2.INTER_LINEAR) / f
        ends = (0, .9) if self.clouds else (.5, 2.6)             # clouds cover the edge themselves
        keep = smoothstep(deep + .9 * noise(rng, ph, pw, 5 * f, 4) + .25 * noise(rng, ph, pw, .8 * f, 2), *ends)
        sea *= keep
        return plate * keep[..., None] + 1 - keep[..., None]

    def frontier(self, ink, sea, f, T, spots, names):
        """A province's border, dotted, over clouds and all."""
        ph, pw = sea.shape
        d = ImageDraw.Draw(ink)
        boxes = [(x - r, y - r, x + r, y + r) for _, x, y, r in spots] + [(x, y, x + im.width, y + im.height) for im, x, y in names]
        dot = .095 * f
        for line in self.wild.get("border", ()):
            p = np.array([self.ext.pixel(x, y, self.scale) for x, y in line], np.float32)
            run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            for t in np.arange(0, run[-1], .40 * f):
                x, y = np.interp(t, run, p[:, 0]), np.interp(t, run, p[:, 1])
                if .2 * f < x < pw - .2 * f and .2 * f < y < ph - .2 * f and not any(u < x < w and v < y < z for u, v, w, z in boxes):
                    d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=legible(T.accent, T.paper) + (235,))

    def within(self, shapes, size, q):
        """A mask of polygons given in cells, on a sheet shrunk `q` times."""
        out = np.zeros(size, np.uint8)
        for line in shapes:
            cv2.fillPoly(out, [np.int32([[v / q for v in self.ext.pixel(x, y, self.scale)] for x, y in line])], 1)
        return out

    def streets(self, plate, f, T):
        """The blocks of a great town, in brick with a dark edge."""
        if self.blocks is None or not self.blocks.any():
            return plate
        ph, pw = plate.shape[:2]
        a = self.on_sheet(self.blocks, pw, ph)
        off = max(1, round(.05 * f))
        cast = np.clip(np.roll(a, (off, off), (0, 1)) - a, 0, 1)[..., None]
        solid = np.uint8(a > .5)
        rim = (blur(cv2.dilate(solid, np.ones((3, 3), np.uint8)).astype(np.float32) - solid, .5) * .8)[..., None]
        brick = np.array([.42 * u + .58 * v for u, v in zip(T.paper, (176, 98, 66))], np.float32) / 255
        plate = plate * (1 - .45 * cast)
        plate = plate * (1 - a[..., None] * .82) + brick * a[..., None] * .82
        return plate * (1 - rim) + np.array(T.ink, np.float32) / 255 * rim

    def sierra(self, pen, sea, f, T, rng, spots, names):
        """Mountain ranges and woods of a whole province, from the shapes it was given."""
        ph, pw = sea.shape
        q = max(1, round(pw / 900))
        size, s = (ph // q, pw // q), self.scale
        free = cv2.resize(sea, size[::-1], interpolation=cv2.INTER_AREA) < .25
        yy, xx = np.ogrid[:size[0], :size[1]]
        for _, x, y, r in spots:
            free &= (np.abs(xx - x / q) > 1.15 * r / q) | (yy < (y - 1.0 * r) / q) | (yy > (y + 1.3 * r) / q)
        for im, x, y in names:
            free[int(max(0, (y - .05 * f) / q)):int((y + im.height + .35 * f) / q), int(max(0, (x - .3 * f) / q)):int((x + im.width + .3 * f) / q)] = False
        lane = np.zeros(size, np.uint8)
        for _, line in self.roads:
            cv2.polylines(lane, [np.int32([[v / q for v in self.ext.pixel(x, y, s)] for x, y in line])], False, 1, max(1, round(.35 * s / q)))
        free &= lane == 0
        if self.blocks is not None:
            free &= cv2.dilate(np.uint8(cv2.resize(self.blocks.astype(np.float32), size[::-1], interpolation=cv2.INTER_AREA) > .3), np.ones((9, 9), np.uint8)) == 0
        todo, high = [], np.zeros(size, np.uint8)
        for shape, tall in self.wild.get("ranges", ()):
            m = self.within([shape], size, q)
            deep = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            deep, high = deep / max(1, deep.max()), high | m
            step = 1.12 * s
            for j in range(int(ph / (step * .62)) + 1):
                for i in range(int(pw / step) + 1):
                    x, y = (i + .5 * (j % 2) + rng.uniform(-.25, .25)) * step, (j + rng.uniform(-.2, .2)) * step * .62
                    a, b = int(y / q), int(x / q)
                    if 0 <= a < size[0] and 0 <= b < size[1] and m[a, b] and free[a, b]:
                        h = s * tall * (.50 + .55 * deep[a, b]) * rng.uniform(.8, 1.15)
                        if free[max(0, int((y - .8 * h) / q)), b]:
                            todo.append((y, x, "peak", h))
        for shape, kind in self.wild.get("woods", ()):
            m = self.within([shape], size, q) & (high == 0)
            step = .50 * s
            for j in range(int(ph / (step * .72)) + 1):
                for i in range(int(pw / step) + 1):
                    x, y = (i + .5 * (j % 2) + rng.uniform(-.3, .3)) * step, (j + rng.uniform(-.25, .25)) * step * .72
                    a, b = int(y / q), int(x / q)
                    if 0 <= a < size[0] and 0 <= b < size[1] and m[a, b] and free[a, b] and rng.random() < .86:
                        todo.append((y, x, kind, s * rng.uniform(.42, .60)))
        for x, y, tall in self.wild.get("peaks", ()):            # the ones with a name
            x, y = self.ext.pixel(x, y, s)
            todo = [t for t in todo if not (abs(t[1] - x) < .85 * tall * s and -1.05 * tall * s < t[0] - y < .05 * s)] + [(y, x, "peak", tall * s)]
        for y, x, kind, h in sorted(todo):
            (self.alp if kind == "peak" else self.fir if kind == "fir" else self.oak)(pen, x, y, h, T, rng)

    @staticmethod
    def alp(pen, x, y, h, T, rng):
        """A mountain: a jagged ridge, snow on top, the lee side in shade."""
        w = h * rng.uniform(.72, .92)
        t = np.linspace(0, 1, 7)
        jag = lambda: rng.uniform(-.05, .05, 7) * h * np.sin(t * math.pi)
        top = (x + rng.uniform(-.12, .12) * w, y - h)
        left = [(x - w + (top[0] - x + w) * u + j, y - h * u ** 1.15 + k) for u, j, k in zip(t, jag(), jag())]
        right = [(top[0] + (x + w - top[0]) * u + j, y - h * (1 - u) ** 1.15 + k) for u, j, k in zip(t, jag(), jag())]
        spine = [top] + [(top[0] + (.10 if i % 2 else -.04) * h + rng.uniform(-.03, .03) * h, top[1] + h * i / 5) for i in range(1, 6)]
        rock = [tuple(int(v * a + b * c) for v, b in zip(T.paper, (120, 128, 140))) for a, c in ((.78, .22), (.42, .58))]
        k = max(1, round(.035 * h))
        pen.d.polygon(left + right[1:], fill=rock[0] + (255,))
        pen.d.polygon(spine + right[::-1], fill=rock[1] + (255,))
        cut_ = [left[4], (left[4][0] + .12 * h, left[4][1] - .05 * h), (top[0] - .06 * h, top[1] + .46 * h), (top[0] + .04 * h, top[1] + .28 * h), (top[0] + .16 * h, top[1] + .42 * h), right[2]]
        pen.d.polygon(left[4:] + right[1:3] + cut_[::-1], fill=(250, 249, 244, 255))
        for u in (.42, .58, .74, .90):                           # the lee side's hachures
            a = np.interp(u, t, [p[0] for p in right]), np.interp(u, t, [p[1] for p in right])
            pen.d.line([a, (a[0] - .20 * h * u, min(y, a[1] + .26 * h))], fill=T.ink + (150,), width=max(1, round(.6 * k)))
        pen.d.line(left, fill=T.ink + (225,), width=k, joint="curve")
        pen.d.line(right, fill=T.ink + (245,), width=round(1.5 * k), joint="curve")

    @staticmethod
    def fir(pen, x, y, h, T, rng):
        leaf, k = tuple(int(.45 * a + .55 * b) for a, b in zip(T.paper, (86, 112, 80))), max(1, round(.05 * h))
        pen.d.line([(x, y), (x, y - .2 * h)], fill=T.ink + (220,), width=k + 1)
        for n in range(3):
            w, top = h * (.32 - .07 * n), y - h * (.14 + .27 * n)
            pts = [(x - w, top), (x, top - h * .44), (x + w, top)]
            pen.d.polygon(pts, fill=leaf + (255,))
            pen.d.line(pts + pts[:1], fill=T.ink + (225,), width=k, joint="curve")

    @staticmethod
    def oak(pen, x, y, h, T, rng):
        leaf, k = tuple(int(.42 * a + .58 * b) for a, b in zip(T.paper, (92, 124, 62))), max(1, round(.05 * h))
        dark = tuple(int(.74 * v) for v in leaf)
        pen.d.line([(x, y), (x, y - .4 * h)], fill=T.ink + (230,), width=k + 1)
        for dx, dy, r in ((-.20, -.46, .24), (.20, -.46, .24), (0, -.68, .28)):
            pen.d.ellipse([x + (dx - r) * h - k, y + (dy - r) * h - k, x + (dx + r) * h + k, y + (dy + r) * h + k], fill=T.ink + (230,))
        for dx, dy, r in ((-.20, -.46, .24), (.20, -.46, .24), (0, -.68, .28)):
            pen.d.ellipse([x + (dx - r) * h, y + (dy - r) * h, x + (dx + r) * h, y + (dy + r) * h], fill=dark + (255,))
            pen.d.ellipse([x + (dx - r) * h, y + (dy - r) * h, x + (dx + .55 * r) * h, y + (dy + .5 * r) * h], fill=leaf + (255,))

    def overcast(self, plate, spots, names, f, theme, thin=False):
        """Clouds over everything that isn't built, right up to its edge. `thin` ones lie over what is only planned."""
        ph, pw = plate.shape[:2]
        k = 900 / max(pw, ph)
        size = round(pw * k), round(ph * k)
        if thin:                                                 # broken cloud, thinnest over what is best worth seeing
            off = cv2.resize(self.cover.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
            rng = seeded(self.slug, "gaps")
            sights = np.zeros(size[::-1], np.float32)
            for p, x, y, r in spots:
                if not p.inside or p.kind == "capital":
                    r = max(r, SIZES.get(p.kind, SITE)[0] * f)   # a dot needs as wide a gap as the sign would
                    cv2.circle(sights, (int(x * k), int(y * k)), int((1.5 if p.kind == "city" else 1.1) * r * k) + 1, 1, -1)
            if self.blocks is not None:
                sights = np.maximum(sights, blur(cv2.resize(self.blocks.astype(np.float32), size, interpolation=cv2.INTER_AREA), 5) * 1.6)
            bank = noise(rng, size[1], size[0], 3.4 * self.scale * k, 3) - .55 * np.clip(blur(sights, .5 * f * k), 0, 1)
            off = np.uint8((off > 0) & (bank > np.quantile(bank[off > 0], 1 - self.cloudiness)))
            for x, y, tall in self.wild.get("peaks", ()):        # a great mountain stands clear, with cloud about its foot
                x, y = self.ext.pixel(x, y, self.scale * k)
                h = tall * self.scale * k
                cv2.ellipse(off, (int(x), int(y - .55 * h)), (int(.85 * h), int(.75 * h)), 0, 0, 360, 0, -1)
        else:
            off = 1 - cv2.resize(self.known.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
            reach = max(1, round(.9 * self.melt(f) * k))         # they hide where the drawing gives out
            off = cv2.dilate(off, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
        if self.aloft:                                           # they go on under the legend
            names = [q for q in names if q[1:] != self.slip[:2]]
        shut = np.zeros(off.shape, np.uint8)
        for x0, y0, x1, y1 in [(x - r, y - r, x + r, y + r) for _, x, y, r in spots] + [(x, y, x + im.width, y + im.height) for im, x, y in names]:
            cv2.rectangle(shut, (int((x0 - .15 * f) * k), int((y0 - .15 * f) * k)), (int((x1 + .15 * f) * k), int((y1 + .15 * f) * k)), 1, -1)
        im, n = masthead.cloud_cover(pw, ph, off, shut, f, theme, seeded(self.slug, "clouds"), thin)
        wm.log(f"  {n} clouds over what isn't built")
        q = np.asarray(im, np.float32) / 255
        off = round(.22 * f)                                     # and throw a shadow on the land
        cast = blur(cv2.warpAffine(q[..., 3], np.float32([[1, 0, off], [0, 1, off]]), (pw, ph)), .20 * f)
        if thin:                                                 # and a haze lies over all that is still to come
            haze = blur(cv2.resize(self.cover.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA), .5 * f)[..., None] * .20
            plate = plate * (1 - haze) + np.array((.955, .945, .92), np.float32) * haze
            q = q * np.array((1, 1, 1, .68), np.float32)
        plate = plate * (1 - .30 * cast[..., None])
        return plate * (1 - q[..., 3:]) + q[..., :3] * q[..., 3:]

    def graticule(self, pen, f, T):
        """The game's own cell numbers, which its players navigate by."""
        n, font = self.grid, pen.font("num", .5 * f)
        for v in range(math.ceil(self.ext.x0 / n) * n, self.ext.x1, n):
            x, _ = self.ext.pixel(v, 0, self.scale)
            pen.d.line([(x, 0), (x, pen.im.height)], fill=T.ink + (46,), width=1)
            pen.d.text((x + .15 * f, .15 * f), str(v), font=font, fill=T.ink + (150,), anchor="lt")
        for v in range(math.ceil(self.ext.y0 / n) * n, self.ext.y1, n):
            _, y = self.ext.pixel(0, v, self.scale)
            pen.d.line([(0, y), (pen.im.width, y)], fill=T.ink + (46,), width=1)
            pen.d.text((.15 * f, y - .1 * f), str(v), font=font, fill=T.ink + (150,), anchor="ls")


# --------------------------------------------------------------------------
# Drawing a sheet with wikimap
# --------------------------------------------------------------------------

# The main maps, and what they are lettered in: a face, its size, and an italic if it has one.
MAIN = {"Morrowind": ("Pelagiad", 1.0), "Kingdom of Anvil": (masthead.PETROCK, 1.06), "The Reach": ("Balgruf", 1.0, "BalgrufItalic"),
        "Skyrim": ("Balgruf", 1.0, "BalgrufItalic"), "Cyrodiil": (masthead.PETROCK, 1.06)}


def covers(rose, box, gap=0.0):
    """Whether a compass (x, y, radius), with the crest over its N, touches a box (x, y, width, height)."""
    (cx, cy, r), (x, y, w, h) = rose, box
    near = math.hypot(max(x - cx, 0, cx - x - w), max(y - cy, 0, cy - y - h)) < 1.06 * r + gap
    return near or x < cx + .3 * r + gap and x + w > cx - .3 * r - gap and y < cy and y + h > cy - 1.32 * r - gap


@contextmanager
def hooked(chart, water):
    """Swap in what this needs while wikimap.compose runs, and put everything back after."""
    themes = wm.THEMES
    before = {k: getattr(wm, k) for k in ("find_water", "draw_plate", "grand_place", "empty_parts", "showpiece", "draw_header", "choose_fillers", "rhumbs")}

    def draw_plate(rng, img, wet, pw, ph, theme):
        # The coast comes from the mask, so the ground itself can be blurred a good deal.
        soft = cv2.GaussianBlur(cv2.medianBlur(img, 5), (0, 0), max(.8, 1.3 * img.shape[1] / pw, .0045 * img.shape[1]))
        plate, sea = before["draw_plate"](rng, soft, wet, pw, ph, theme)
        chart.rose = lambda taken: before["grand_place"](img, wet, None, pw, ph, clear_of(taken, pw, ph))
        return chart.draw(plate, sea, img, theme)

    def clear_of(taken, pw, ph):
        return [(x, y + d * min(pw, ph)) for x, y, _ in taken for d in (0, .045)]     # clear of the crest over its N too

    def grand_place(img, wet, printed, pw, ph, spots, spare=None):
        return chart.fixed or before["grand_place"](img, wet, printed, pw, ph, clear_of(chart.taken, pw, ph), spare)

    def empty_parts(img, wet, plate, sea, views, taken):
        clear = plate if chart.clear is None else chart.clear    # a cloud doesn't stand in anything's way
        if chart.masthead == "Tamriel" and chart.clouds and not chart.known.all():
            # The bank round the continent is narrow, and half sea and half paper beneath. It counts as one free
            # place, and the only one, so that the wind's head sits on the clouds.
            wide = chart.known.shape[1]                          # they billow out over its edge, and wikimap takes a margin off
            bank = cv2.distanceTransform(np.uint8(chart.known), cv2.DIST_L2, 5) < .014 * wide
            bank = cv2.resize(bank.astype(np.float32), sea.shape[::-1], interpolation=cv2.INTER_AREA)
            free, _, k = before["empty_parts"](img, wet, clear, bank, views, taken + chart.taken)
            return free, np.ones_like(free), k
        return before["empty_parts"](img, wet, clear, sea, views, taken + chart.taken)

    def rhumbs(*a):
        """The compass's lines pass under the legend."""
        im = before["rhumbs"](*a)
        if chart.slip:
            x, y, w, h = chart.slip
            im.paste((0, 0, 0, 0), (x, y, x + w, y + h))
        return im

    def choose_fillers(rng, theme, rustic, at_sea, on_land, k, most):
        """Nothing can stand on a cloud, so with clouds only what flies or swims will do."""
        used = {"Kingdom of Anvil": ("lighthouse", "hippocamp", "galleon", "roundship"), "The Reach": ("longship", "rosmarus"), "Skyrim": ("longship",), "Cyrodiil": ("trireme", "clouds")}.get(chart.masthead, ())       # in its title, or too far from the sea
        fit = [q for q in wm.fillers.POOLS[theme.name][rustic] if wm.fillers.place(q) in ("sky", "sea") and q not in used]
        if chart.masthead == "The Reach":
            fit = ["windhead"] + fit
        if chart.masthead == "Tamriel":                          # its title has sun, moons and ships enough
            fit = ["windhead"]
        if chart.cloudy:
            if not fit:
                return []
            pools, wm.fillers.POOLS = wm.fillers.POOLS, {theme.name: {rustic: fit}}
            try:
                return before["choose_fillers"](rng, theme, rustic, at_sea, on_land, k, most)
            finally:
                wm.fillers.POOLS = pools
        return before["choose_fillers"](rng, theme, rustic, at_sea, on_land, k, most)

    def showpiece(pen, m, aspect, banner, design):
        """The map under a title as wide as the sheet, whose foot hangs over the frame."""
        if not chart.masthead:
            return before["showpiece"](pen, m, aspect, banner, design)
        U = wm.U
        pw = 60 * U * math.sqrt(aspect)
        ph, W = pw / aspect, pw + 2 * pen.rim + 2 * wm.MARGIN
        _, (x0, y0, x1, _), frame = masthead.SCENES[chart.masthead]
        g = (W - 1.15 * wm.MARGIN) / (x1 - x0)
        x, y = (W - g * (x1 - x0)) / 2, .62 * wm.MARGIN
        top = y + g * (frame - y0)
        # The box is only the plate with the name: stains and wear keep off it.
        a, b, c, d = masthead.PLATE
        plate = (x + g * (a - x0), y + g * (b - y0), c * g, d * g)
        return wm.Plan(W, top + ph + 2 * pen.rim + .75 * U + wm.MARGIN, (W - pw) / 2, top + pen.rim, pw, ph,
                       wm.TitleBlock(plate[2], plate[3], g, 0), plate, r=.5 * U)

    def draw_header(pen, m, tb, box, k, corner, rng):
        if not chart.masthead:
            return before["draw_header"](pen, m, tb, box, k, corner, rng)
        g = tb.size * k
        im = masthead.draw_masthead(chart.masthead, m.region, g, pen.t, rng, wm.HERE / "fonts")
        x0, y0 = masthead.SCENES[chart.masthead][1][:2]
        pen.stamp(im, box[0] * k - g * (masthead.PLATE[0] - x0), box[1] * k - g * (masthead.PLATE[1] - y0))

    try:
        if chart and chart.masthead in MAIN:                     # a main map is lettered like its title; Tamriel keeps its theme's
            face, k, *slant = MAIN[chart.masthead]
            wm.THEMES = {n: replace(t, fonts=dict(caps=(face, k), head=(face, k), text=(face, k), italic=(slant[0] if slant else face, .96 * k), num=(face, k))) for n, t in wm.THEMES.items()}
        for k, f in dict(find_water=lambda img, spec: water, draw_plate=draw_plate, grand_place=grand_place, empty_parts=empty_parts, showpiece=showpiece, draw_header=draw_header,
                         choose_fillers=choose_fillers, rhumbs=rhumbs).items():
            setattr(wm, k, f)
        yield
    finally:
        wm.THEMES = themes
        for k, f in before.items():
            setattr(wm, k, f)


def settings(args, region):
    """The options wikimap.compose reads."""
    return argparse.Namespace(theme=args.theme, seed=args.seed, header=args.header, official_crests=False, water=None, screen="16:9", max_size=args.max_size,
                              type_size=32, fillers=args.fillers, weathering=args.weathering, region=region, html=None if region else "-", cache=args.cache, refresh=False)


# What a map of all Tamriel says besides the cities: name, where, and how large (see Chart.letter).
AFAR = (("Morrowind", 2, 10.5, 10.5), ("Skyrim", -73, 10, 10.5), ("Cyrodiil", -92, -36, 10.5), ("Hammerfell", -128, -12, 11), ("High Rock", -127, 30, 11), ("Valenwood", -113, -74, 11),
        ("Elsweyr", -72, -71, 11), ("Black Marsh", -17, -80, 11), ("Sea of Ghosts", -90, 44, 10), ("Abecean Sea", -132, -54, 10), ("Topal Bay", -41, -88, 12))


def joined(args, source, pictures, plans):
    """The continent, put together from the provinces' pictures, and from the planning maps where there are any."""
    everything = whole([p for w in pictures for p in read_places(source, WORLDS[w])])
    shown = [p for p in everything if p.level <= (args.detail or (11 if plans else 12))]
    blocks = dict(morrowind=MAINLAND, cyrodiil=COLOVIA, skyrim=THE_REACH)
    ext, ppc = around(shown, 7, list(WORLDS.values())), 24
    if plans:
        every = [plan_block(w) for w in plans] + [blocks[w] for w in pictures if w not in plans]
        ext = Extent(min(b.x0 for b in every), min(b.y0 for b in every), max(b.x1 for b in every), max(b.y1 for b in every))
    size = ext.h * ppc, ext.w * ppc
    img, water, known = np.zeros(size + (3,), np.uint8), np.zeros(size, bool), np.zeros(size, bool)
    masks = {k: np.zeros(size, bool) for k in ("cover", "real", "blocks", "crags", "woods")}
    wild = dict(ranges=[], woods=[], peaks=[], border=[])

    def lay(block, pic, **parts):
        """Put a province in its place. All masks come at any scale; `there` says where it counts."""
        to = block.w * ppc, block.h * ppc
        fit = lambda m: cv2.resize(m.astype(np.float32), to, interpolation=cv2.INTER_AREA) > .5
        left, top = (block.x0 - ext.x0) * ppc, (ext.y1 - block.y1) * ppc
        y0, y1, x0, x1 = max(0, top), min(size[0], top + to[1]), max(0, left), min(size[1], left + to[0])
        cut = slice(y0 - top, y1 - top), slice(x0 - left, x1 - left)
        at, there = (slice(y0, y1), slice(x0, x1)), fit(parts.pop("there"))[cut]
        img[at][there], known[at][there] = cv2.resize(pic, to, interpolation=cv2.INTER_AREA)[cut][there], True
        water[at][there] = fit(parts.pop("water"))[cut][there]
        for k, m in masks.items():
            m[at][there] = fit(parts[k])[cut][there] if parts.get(k) is not None else False
    for w in sorted(plans):                                      # Cyrodiil first, then Skyrim up to the border between them
        block, (land, wet, _, *rock), more = whole_province(w, plans[w], pictures[w])
        there = np.ones(wet.shape, bool)
        for other in plans:
            if other != w and other < w:
                there &= ~homeland(other, block, wet.shape)
        lay(block, land, there=there, water=wet, cover=more["cover"], real=more["real"], blocks=more["blocks"], **dict(zip(("crags", "woods"), rock)))
        for k in wild:
            wild[k] += more["wild"][k]
    for w, path in pictures.items():
        if w not in plans:
            got = from_picture(path, MAINLAND) if w == "morrowind" else (from_colovia if w == "cyrodiil" else from_reach)(path)
            pic, dry = got[0], got[2] & ~got[1]
            if plans:                                            # as light as the planned land beside it
                pic = np.uint8(np.clip(pic * (165 / max(1.0, float(np.median(pic[dry].max(1))))), 0, 255))
            lay(blocks[w], pic, there=got[2], water=got[1], real=got[2])
    img[~known] = np.median(img[known & ~water][::97], 0)
    if not plans:
        return finish(args, source, ext, shown, "Tamriel", "Starry Heart of Dawn's Beauty", "", (img, water, known))
    towns = [Place(n, x, y, 1, 9 if k == "capital" else 10, w) for w in plans for n, x, y, k in FACTS[w]["whole"]["towns"] if k in ("capital", "city")]
    here = {(p.name, p.world) for p in shown}
    shown = [p for p in shown if p.kind in ("city", "town")] + [p for p in towns if (p.name, p.world) not in here] + [Place(n, x, y, 105, v, "") for n, x, y, v in AFAR]
    got = (img, water, known) + ((masks["crags"], masks["woods"]) if masks["crags"].any() else ())
    more = dict(cover=masks["cover"], real=masks["real"], blocks=masks["blocks"], wild=wild)
    return finish(args, source, ext, shown, "Tamriel", "Starry Heart of Dawn's Beauty", "", got, (), more)


def charted(water, places, ext, ppc, reach=8.5):
    """What of the continent's map is clear of the clouds round it: the land with the sea along its coasts, and round
    everything that has a name. Beyond lies the open ocean."""
    small = ext.w * 4, ext.h * 4
    land = despeck(cv2.resize((~water).astype(np.float32), small, interpolation=cv2.INTER_AREA) > .5, 40 * 16)      # islets don't hold clouds off
    near = np.uint8(land)
    for p in places:
        x, y = ext.pixel(p.x, p.y, 4)
        if p.kind == "land":                                     # a sea's name is wide; those of lands lie on land
            cv2.ellipse(near, (round(x), round(y)), (round(.75 * len(p.name) * 4), 6), 0, 0, 360, 1, -1)
        else:
            cv2.circle(near, (round(x), round(y)), 6, 1, -1)
    far = cv2.distanceTransform(1 - near, cv2.DIST_L2, 5) / 4
    ragged = far + 2.2 * (noise(seeded("Tamriel", "ocean"), small[1], small[0], 40, 3) - .5)
    open_ = despeck(ragged < reach, 200 * 16, True)              # no lone cloud in a strait
    return cv2.resize(np.uint8(open_), (ext.w * ppc, ext.h * ppc), interpolation=cv2.INTER_NEAREST) > 0


def whole_continent(args, source, path):
    """The continent with all of its land, from images/satellite/tamriel. What the mods have built is laid over it
    from their own pictures; the rest goes under broken cloud, and the ocean all round under a thick bank of it."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"could not read {path}")
    ext, ppc = Extent(*EVERYWHERE["satellite"]["cells"]), 20
    if abs(img.shape[1] / img.shape[0] - ext.w / ext.h) > .02:
        raise RuntimeError(reshaped(path, "tamriel"))
    size = ext.w * ppc, ext.h * ppc
    fit = lambda m, to=size: cv2.resize(m.astype(np.float32), to, interpolation=cv2.INTER_AREA) > .5
    water = fit(img[..., 0].astype(int) - img[..., 2] > 21)      # its land is never this blue
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    light = float(np.median(img[~water].max(1)))
    img = np.uint8(np.clip(img * (165 / max(1.0, light)), 0, 255))
    real, crags, woods, blocks = (np.zeros(water.shape, bool) for _ in range(4))

    def place(block, to):
        """Where a province's block falls on this picture, and on its own scaled to `to`."""
        left, top = (block.x0 - ext.x0) * ppc, (ext.y1 - block.y1) * ppc
        y0, y1, x0, x1 = max(0, top), min(size[1], top + to[1]), max(0, left), min(size[0], left + to[0])
        return (slice(y0, y1), slice(x0, x1)), (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
    for w, picture in args.pictures.items():
        block = dict(morrowind=MAINLAND, cyrodiil=COLOVIA, skyrim=THE_REACH)[w]
        pic, wet, there, *rock = from_picture(picture, block) if w == "morrowind" else (from_colovia if w == "cyrodiil" else from_reach)(picture)
        to = block.w * ppc, block.h * ppc
        at, cut = place(block, to)
        pic = pic * (165 / max(1.0, float(np.median(pic[there & ~wet].max(1)))))
        ok = fit(there, to)[cut]
        img[at][ok] = np.uint8(np.clip(cv2.resize(pic, to, interpolation=cv2.INTER_AREA), 0, 255))[cut][ok]
        water[at][ok], real[at][ok] = fit(wet, to)[cut][ok], True
        for mask, m in zip((crags, woods), rock):
            mask[at][ok] = (fit(m, to) & ~fit(wet, to))[cut][ok]
    plan = getattr(args, "plans", {}).get("cyrodiil")
    if plan:                                                     # the capital's streets
        town = from_plan(plan, "cyrodiil")[1]
        block = Extent(*FACTS["cyrodiil"]["whole"]["plan"]["cells"])
        at, cut = place(block, (block.w * ppc, block.h * ppc))
        blocks[at] = fit(town, (block.w * ppc, block.h * ppc))[cut]
    # Clouds stay a little back from the sea, so that the coast can be read.
    n, lbl, st, _ = cv2.connectedComponentsWithStats(np.uint8(water))
    sea = st[:, cv2.CC_STAT_AREA] > 90 * ppc * ppc
    sea[0] = False
    shore = cv2.distanceTransform(np.uint8(~sea[lbl]), cv2.DIST_L2, 5) / ppc
    wild = {k: list(EVERYWHERE[k]) for k in ("ranges", "woods", "peaks")}
    wild.update(border=list(EVERYWHERE["borders"]))
    for w in ("cyrodiil", "skyrim"):
        for k in wild:
            wild[k] += FACTS[w]["whole"][k]
    shown = [p for p in whole([p for w in args.pictures for p in read_places(source, WORLDS[w])]) if p.level <= (args.detail or 11) and p.kind in ("city", "town")]
    here = {p.name for p in shown}
    for w in ("cyrodiil", "skyrim"):
        shown += [Place(n, x, y, 1, 9 if k == "capital" else 10, w) for n, x, y, k in FACTS[w]["whole"]["towns"] if k in ("capital", "city") and n not in here]
    shown += [Place(n, x, y, 1, 10.5, "") for n, x, y, _ in EVERYWHERE["towns"]] + [Place(n, x, y, 105, v, "") for n, x, y, v in EVERYWHERE["labels"]]
    got = (img, water, charted(water, shown, ext, ppc)) + ((crags, woods) if crags.any() else ())
    more = dict(hilly=False, cover=~water & ~real & (shore > .7), real=real, blocks=blocks if blocks.any() else None, wild=wild, small=.60, cloudiness=.44)
    return finish(args, source, ext, shown, "Tamriel", "Starry Heart of Dawn's Beauty", "", got, (), more)


def whose(names, ext, shape):
    """Which of these provinces each spot belongs to, by the outlines in data/globe.json: 0 for none, else its number from 1."""
    out, (h, w) = np.zeros(shape, np.uint8), shape
    for title, parts in masthead.GLOBE["provinces"].items():
        n = names.index(title.lower()) + 1 if title.lower() in names else 0
        for q in parts:
            cv2.fillPoly(out, [np.int32([((x - ext.x0) * w / ext.w, (ext.y1 - y) * h / ext.h) for x, y in q])], n)
    return out


def make(args, source):
    if args.scale == "continent" and len(args.pictures) > 1 and satellite("tamriel") and not getattr(args, "released", False):
        return whole_continent(args, source, satellite("tamriel"))
    if args.scale == "continent" and len(args.pictures) > 1:
        return joined(args, source, args.pictures, args.plans)
    worlds = list(WORLDS.values())
    if args.scale == "province":
        worlds = [WORLDS[args.name]]
    everything = [p for w in worlds for p in read_places(source, w)]
    region = ""
    if args.scale == "zone":
        page = source.get(wm.page_url(args.name, args.wiki))
        title = wm.plain_name(args.name)
        world = dict(rebuilt="morrowind", cyrodiil="cyrodiil", skyrim="skyrim")[args.wiki]
        ours = [p for p in everything if p.world == world]
        if args.cells:
            x0, y0, x1, y1 = args.cells
            inside = [p for p in ours if x0 <= p.x < x1 and y0 <= p.y < y1]
        else:
            inside = members(page, ours)
        ext = Extent(*args.cells) if args.cells else around(inside, 2.5, [WORLDS[world]])
        for p in everything:
            p.inside = any(p is q for q in inside)
        over, region, detail = WORLDS[world].title, title, args.detail or 14
        wm.log(f"{title}: {len(inside)} places on its page")
    else:
        title = WORLDS[args.name].title if args.scale == "province" else "Tamriel"
        over, detail = ("The Province of", args.detail or 12.5) if args.scale == "province" else ("Starry Heart of Dawn's Beauty", args.detail or 12)
        if args.scale == "province" and args.name == "cyrodiil":
            title, over, detail = "Kingdom of Anvil", "The Province of Cyrodiil", args.detail or 14     # all there is so far
        if args.plan:
            title, over, detail = WORLDS[args.name].title, "The Province of", args.detail or 11
        elif args.scale == "province" and args.name == "skyrim":
            title, over, detail = "The Reach", "The Province of Skyrim", args.detail or 14
        everything = whole(everything)
        shown = [p for p in everything if p.level <= detail]
        ext = Extent(*args.cells) if args.cells else around(shown, 7, worlds)
    # Outside the zone only landmarks are worth a name.
    places = [p for p in everything if p.level <= (detail if p.inside else 13) and ext.x0 <= p.x <= ext.x1 and ext.y0 <= p.y <= ext.y1]
    if args.plan:
        more = FACTS[args.name]["whole"]
        ext, ground, extra = whole_province(args.name, args.plan, args.picture)
        kinds = {v: k for k, v in reversed(KINDS.items())}
        places = [p for p in everything if p.level <= detail] + [Place(n, x, y, 105, v, args.name) for n, x, y, v in more["labels"]]
        places += [Place(n, x, y, kinds[k], dict(capital=8, city=9, town=10).get(k, 11), args.name, k == "capital") for n, x, y, k in more["towns"]]
        wm.log(f"{title}: cells {ext.x0},{ext.y0} to {ext.x1},{ext.y1} ({ext.w} x {ext.h}), {len(places)} places")
        return finish(args, source, ext, places, title, over, region, ground, more["roads"], extra)
    if args.picture and args.name in ("cyrodiil", "skyrim"):
        ext, more = COLOVIA if args.name == "cyrodiil" else THE_REACH, FACTS[args.name]
        places = [p for p in everything if p.level <= detail] + [Place(n, x, y, 105, v, args.name) for n, x, y, v in more["labels"]]
        wm.log(f"{title}: cells {ext.x0},{ext.y0} to {ext.x1},{ext.y1} ({ext.w} x {ext.h}), {len(places)} places")
        return finish(args, source, ext, places, title, over, region, (from_colovia if args.name == "cyrodiil" else from_reach)(args.picture), more["roads"])
    if args.picture:
        ext = within(ext)
        wm.log(f"{title}: cells {ext.x0},{ext.y0} to {ext.x1},{ext.y1} ({ext.w} x {ext.h}), {len(places)} places")
        got = from_picture(args.picture, ext)
        return finish(args, source, ext, places, title, over, region, got)
    worlds = [w for w in worlds if tiles_for(w, ext, 4)]
    z = args.zoom or choose_zoom(ext, 0.72 * args.max_size)
    count = sum(len(tiles_for(w, ext, z)) for w in worlds)
    wm.log(f"{title}: cells {ext.x0},{ext.y0} to {ext.x1},{ext.y1} ({ext.w} x {ext.h}), {len(places)} places")
    wm.log(f"  zoom {z}: {per_cell(z)} pixels to a cell, {count} tiles, about {math.ceil(count * 2 / 60)} minutes the first time")
    if args.dry_run:
        return None
    return finish(args, source, ext, places, title, over, region, mosaic(source, ext, z, worlds, everything))


REACH_SEED = 278            # which of the many papers the Reach is drawn on


def homeland(world, ext, shape):
    """A province inside its border, as a mask over `ext`. Its shores close the outline, so the sea off them counts too."""
    b, (h, w) = FACTS[world]["whole"]["border"], shape
    x0, y0, x1, y1 = FACTS[world]["whole"]["plan"]["cells"]
    if world == "skyrim":
        loop = b[0] + [(x1, y1 + 1), (x0 - 1, y1 + 1)]
    else:
        loop = b[0] + [(b[0][-1][0], y0 - 1), (b[1][0][0], y0 - 1)] + b[1] + [(x0 - 1, b[1][-1][1]), (x0 - 1, b[0][0][1])]
    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.int32([((x - ext.x0) * w / ext.w, (ext.y1 - y) * h / ext.h) for x, y in loop])], 1)
    return out > 0


def whole_province(name, plan, picture):
    """(ext, ground, chart settings): all of a province, its released part from the export and the rest from
    the planning map, to go under broken cloud."""
    more = FACTS[name]["whole"]
    water, blocks = from_plan(plan, name)
    ext, ppc = plan_block(name), 40
    built, part = dict(skyrim=(from_reach, THE_REACH), cyrodiil=(from_colovia, COLOVIA))[name]
    ph, pw = water.shape
    home = homeland(name, ext, water.shape) & ~water
    # The colour of the country, blended between a few points.
    q = 20
    yy, xx = np.mgrid[0:ph // q, 0:pw // q] * float(q)
    at = np.array([ext.pixel(x, y, ppc) for x, y, _ in more["tints"]])
    hue = np.array([[int(c[i:i + 2], 16) for i in (5, 3, 1)] for _, _, c in more["tints"]], np.float32)
    w = 1 / (np.hypot(xx[..., None] - at[:, 0], yy[..., None] - at[:, 1]) + 60) ** 3
    land = cv2.resize(np.float32((w @ hue) / w.sum(2)[..., None]), (pw, ph), interpolation=cv2.INTER_CUBIC)
    land = np.uint8(np.clip(np.where((home | water)[..., None], land, (196, 206, 210)), 0, 255))       # the neighbours, pale
    out = np.zeros(water.shape, bool)
    crags, woods = out.copy(), out.copy()
    img, wet, there, *extra = built(picture, ppc * 2)
    y, x = (ext.y1 - part.y1) * ppc, (part.x0 - ext.x0) * ppc
    box = slice(y, y + part.h * ppc), slice(x, x + part.w * ppc)
    half = lambda m: cv2.resize(m.astype(np.float32), (part.w * ppc, part.h * ppc), interpolation=cv2.INTER_AREA) > .5
    there = half(there)
    real = half(wet) & there
    land[box] = np.where((there & ~real)[..., None], cv2.resize(img, there.shape[::-1], interpolation=cv2.INTER_AREA), land[box])
    # The planning map's rivers run on smoothly from the real ones, so both count, but not its lakes on real land.
    close = cv2.dilate(np.uint8(real), np.ones((25, 25), np.uint8)) > 0
    water[box] = np.where(there, real | water[box] & close, water[box])
    out[box] = there
    if extra:
        n, lbl = cv2.connectedComponents(np.uint8(half(extra[0]) & there))
        for side in (lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]):    # rock cut off by the picture's edge
            for i in np.flatnonzero(np.bincount(side, minlength=n)[1:] > .8 * ppc) + 1:
                extra[0] = extra[0] & (cv2.resize(np.uint8(lbl == i), extra[0].shape[::-1], interpolation=cv2.INTER_NEAREST) == 0)
        crags[box], woods[box] = half(extra[0]) & there & ~water[box], half(extra[1]) & there & ~water[box]
    # Clouds stay a little back from the sea, so the coast can be read, but not from rivers and lakes.
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8(water), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))))
    big = st[:, cv2.CC_STAT_AREA] > 90 * ppc * ppc
    big[0] = False
    shore = cv2.distanceTransform(np.uint8(~big[lbl]), cv2.DIST_L2, 5) / ppc
    inland = cv2.morphologyEx(np.uint8(home), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
    cover = inland & ~out & (shore > .7)
    dry = home | out & ~water
    wm.log(f"  {Path(plan).name}: {(dry & out).sum() / dry.sum():.0%} of {name.title()} is released")
    ground = (land, water, np.ones(water.shape, bool)) + ((crags, woods) if extra else ())
    return ext, ground, dict(cover=cover, real=out, blocks=blocks if blocks.any() else None, wild={k: more[k] for k in ("ranges", "woods", "peaks", "border")}, small=.74)


def finish(args, source, ext, places, title, over, region, got, roads=(), more=None):
    """Draw and save a sheet from (picture, water, known)."""
    img, water, known, *ground = got
    slug = re.sub(r"\W+", "_", f"{title} {args.scale}")
    chart = Chart(ext, places, known, args.scale == "zone", slug, args.grid, .74 if args.scale == "continent" else 1.0)
    for p in places:                                             # from so far off, a settlement is only a dot
        p.dot = args.scale == "continent" and p.kind in DOTS
    chart.clouds = not args.no_clouds
    chart.masthead = title if args.header == "auto" and (title in MAIN if args.scale == "province" else args.scale == "continent") else ""
    for k, v in (more or {}).items():
        setattr(chart, k, v)
    if title == "The Reach" and args.seed is None:                # this one came out on a cleaner sheet
        args.seed = REACH_SEED
    chart.roads, chart.key = list(roads), title in ("Kingdom of Anvil", "The Reach")
    if ground:
        chart.crags, chart.woods = ground
    m = wm.WikiMap(title, over, "", wm.page_url("Maps"), slug, town=title)
    with hooked(chart, water):
        sheet = wm.compose(m, img, [(0, 0, img.shape[1], img.shape[0])], {}, settings(args, region))
    wm.log(f"  {len(chart.drawn)} signs drawn" + (f"; no room for {len(chart.lost)}: {', '.join(chart.lost)}" if chart.lost else ""))
    if source.note and args.stand_in:                            # never to be taken for the real thing
        d = ImageDraw.Draw(sheet)
        d.text((sheet.width / 2, sheet.height * .984), source.note, font=wm.Pen(8, 8, THEMES["plain"]).font("italic", sheet.height / 62), fill=(120, 20, 20, 255), anchor="mm")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / f"{slug}.png")
    wm.log(f"  wrote {out / f'{slug}.png'} ({sheet.width}x{sheet.height})")
    return sheet, chart


def usual_theme(scale, name, plan=None):
    if scale != "province":
        return "plain"
    return (dict(cyrodiil="imperial", skyrim="nord") if plan else dict(cyrodiil="anvil", skyrim="reach")).get(name, "plain")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Region, province and continent maps.")
    ap.add_argument("scale", choices=["zone", "province", "continent"])
    ap.add_argument("name", nargs="?", default="", help="the region's page, or morrowind, cyrodiil or skyrim")
    ap.add_argument("--wiki", choices=["rebuilt", "cyrodiil", "skyrim"], default="rebuilt", help="whose region it is")
    ap.add_argument("--cells", type=lambda v: tuple(int(q) for q in v.split(",")), metavar="X0,Y0,X1,Y1", help="set the block of cells by hand")
    ap.add_argument("--detail", type=float, help="least important places shown, as a zoom level of UESP's map (10 to 17)")
    ap.add_argument("--zoom", type=int, choices=range(1, DEEPEST + 1), help="tile zoom (default: as coarse as the sheet allows)")
    ap.add_argument("--grid", type=int, default=0, metavar="N", help="draw the game's cell grid every N cells")
    ap.add_argument("--theme", choices=list(THEMES), help="default: plain, or the Kingdom of Anvil's own")
    ap.add_argument("--header", choices=("auto",) + wm.HEADERS, default="auto")
    ap.add_argument("--fillers", type=int, choices=range(4), default=3)
    ap.add_argument("--weathering", type=float, default=1.0)
    ap.add_argument("--max-size", type=int, choices=[2048, 4096, 8192], default=4096)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="previews/atlas")
    ap.add_argument("--cache", default=".wikicache")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only say what would be downloaded")
    ap.add_argument("--stand-in", action="store_true", help="offline: real places on made-up ground")
    ap.add_argument("--no-clouds", action="store_true", help="leave what isn't built as bare paper")
    ap.add_argument("--picture", help="use this satellite picture instead of the one in images/satellite")
    ap.add_argument("--released", action="store_true", help="only what is released of Cyrodiil and Skyrim, without the planning maps")
    ap.add_argument("--tiles", action="store_true", help="download tiles of UESP's interactive map instead of using the pictures")
    ap.add_argument("--sample-places", action="store_true", help="take the places from data/sample-places.json instead of the wiki")
    args = ap.parse_args(argv)
    args.plans, args.plan = {}, None
    if args.picture and (args.scale == "continent" or args.wiki != "rebuilt"):
        ap.error("--picture works for the three provinces, and for zones of Morrowind")
    if args.scale == "zone" and not args.name or args.scale == "province" and args.name not in WORLDS:
        ap.error("name a region" if args.scale == "zone" else f"name one of {', '.join(WORLDS)}")
    if args.cells and (len(args.cells) != 4 or args.cells[0] >= args.cells[2] or args.cells[1] >= args.cells[3]):
        ap.error("--cells takes west,south,east,north")
    args.pictures = {}
    if not (args.tiles or args.stand_in):
        args.pictures = {w: p for w in WORLDS for p in [satellite(w)] if p}
        ground = args.name if args.scale == "province" else "morrowind" if args.scale == "zone" and args.wiki == "rebuilt" else None
        args.picture = args.picture or args.pictures.get(ground)
        if not args.released:
            args.plans = {w: p for w in args.pictures for p in [planned(w)] if p}
            args.plan = args.plans.get(args.name) if args.scale == "province" else None
        if not args.picture and not (args.scale == "continent" and len(args.pictures) > 1):
            wm.log(f"no satellite picture for this in {SATELLITE}, so using tiles")
    args.theme = args.theme or usual_theme(args.scale, args.name, args.plan)
    if args.stand_in or args.sample_places:
        from standin import StandIn
        return make(args, StandIn())
    return make(args, Wiki(args))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        raise SystemExit(f"Stopped: {e}")
