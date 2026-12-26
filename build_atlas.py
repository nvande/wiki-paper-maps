#!/usr/bin/env python3
"""
build_atlas.py - the clickable atlas: every sheet, what lights up and what a click opens, as an
OpenMW mod, and a page that runs the same mod in a browser.

    python build_atlas.py                       # from the satellite pictures in images/satellite/
    python build_atlas.py --stand-in            # everything on made-up ground, offline
    python build_atlas.py --serve               # the testing page at localhost:8017, made anew at every reload; also while
                                                # a build is running in another terminal: it shows the sheets drawn so far
    python build_atlas.py --released            # without the parts of Cyrodiil and Skyrim that are only planned
    python build_atlas.py --page                # only the scripts and the page, in a second
    python build_atlas.py --no-overlay-places   # print the places that can't be clicked into the sheets
    python build_atlas.py --redraw west         # draw this sheet again whatever happened

A sheet is drawn again by itself when its satellite picture, planning map, file in data/ or the options change.
The mod goes to output/ beside the town maps, the page to test-page/, plain copies to previews/atlas/.
docs/atlas.md explains the rest.
"""
import argparse, hashlib, http.server, json, math, os, pickle, re, shutil, threading, time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
MOD, PAGE, WORK = HERE / "output", HERE / "test-page", HERE / "build"
PACKS = MOD / "Wayfarers Atlas Maps"        # where wikimap.py puts the town maps

PER = 4                     # squares of the lookup grid to a cell
REACH = 2.2                 # cells out to sea that still count as the land's
LIGHT = 1024                # longest side of a highlight's picture
TEXTURES = "textures/TamrielAtlas/"
SHAPE = 1.05, 1.60         # a section's sheet, width to height: a window is wide, so a tall one wastes it
GOLD, PALE = (214, 138, 26), (255, 236, 176)


def sheets_of(args):
    """Where the finished sheets are kept. Made-up ground has a folder of its own, so trying it costs no real sheet."""
    return WORK / ("sheets-stand-in" if args.stand_in else "sheets")


def pack_of(args):
    """The folder of the pack of town maps."""
    return Path(args.pack) if args.pack and Path(args.pack).is_dir() else PACKS / (args.pack or "UESP Paper Maps")


def pack_print(args):
    """Tells one state of the town maps from another, or None if the atlas goes without them."""
    file = pack_of(args) / "pack.json"
    return hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() and (args.pack or not args.stand_in) else None


def slug(name):
    return re.sub(r"\W+", "_", name.lower().replace("'", "")).strip("_")


# --------------------------------------------------------------------------
# Drawing sheets, and noting where things land
# --------------------------------------------------------------------------

@contextmanager
def caught(atlas, wm, border=None):
    """Listen in on atlas.py: `seen` gets the ground, the layout and its scale, and each sheet is drawn twice:
    first as `bare`, without the signs and names of places, then in full. Both are the same in everything else."""
    seen = {}
    before = atlas.finish, wm.resolution, atlas.Chart

    def finish(args, source, ext, places, title, over, region, got, *more):
        seen["got"] = got
        inside = [p.inside for p in places]                      # drawing a border changes this
        Chart.bare = True
        try:
            seen["bare"] = before[0](args, source, ext, places, title, over, region, got, *more)[0]
        finally:
            Chart.bare = False
        for p, v in zip(places, inside):
            p.inside = v
        return before[0](args, source, ext, places, title, over, region, got, *more)

    def resolution(plan, *a):
        k = before[1](plan, *a)
        seen["plan"], seen["k"] = plan, k
        return k

    class Chart(before[2]):
        bare = False

        def settle(self, *a):
            self.spots = super().settle(*a)
            return self.spots

        def plain(self, pen, text, *a, **k):
            im = super().plain(pen, text, *a, **k)
            self.said = getattr(self, "said", []) + [(im, text)]
            return im

        def letter(self, *a):
            self.names = super().letter(*a)                      # the legend is added to this same list later
            return self.names

        def draw(self, plate, sea, img, theme):
            plate, sea = super().draw(plate, sea, img, theme)
            ph, pw = sea.shape
            pen, clear = wm.Pen(pw, ph, theme), theme.ink + (0,)
            every, kept, self.tokens = Image.new("RGBA", (pw, ph), clear), Image.new("RGBA", (pw, ph), clear), []
            text = {id(im): t for im, t in self.said}
            left = [(im, x, y, text.get(id(im))) for im, x, y in self.names]
            for p, x, y, r in self.spots:
                im = pen.sprite(2 * r, 2 * r, lambda d, w, h, p=p: atlas.sign(p.mark, d, w, h, theme, p.world))
                parts = [(im, max(0, round(x - r)), max(0, round(y - r)))]
                far = lambda q: math.hypot(q[1] + q[0].width / 2 - x, q[2] + q[0].height / 2 - y)
                mine = min((q for q in left if q[3] == p.name), key=far, default=None)
                if mine:
                    left = [q for q in left if q is not mine]
                    parts.append(mine[:3])
                self.tokens.append((p, x, y, r, parts))
            for im, x, y in [q for t in self.tokens for q in t[4]] + [q[:3] for q in left]:
                every.alpha_composite(im, (x, y))
            if self.bare:                                        # take all the ink off again, and put back what isn't a place's
                for im, x, y, _ in left:
                    kept.alpha_composite(im, (x, y))
                (c, a), (d, b) = ((q[..., :3], q[..., 3:] * .94) for q in (np.asarray(v, np.float32) / 255 for v in (every, kept)))
                plate = np.clip((plate - c * a) / (1 - a), 0, 1) * (1 - b) + d * b
            return plate, sea

        def border(self, plate, sea, f, theme):
            return border(self, plate, sea, f, theme) if border else super().border(plate, sea, f, theme)

    atlas.finish, wm.resolution, atlas.Chart = finish, resolution, Chart
    try:
        yield seen
    finally:
        atlas.finish, wm.resolution, atlas.Chart = before


def section_border(atlas, sections, mine):
    """A section's own outline, faded outside and dotted along the line, from the borders that also make its highlight."""
    from themes import blur, legible, smoothstep

    def border(chart, plate, sea, f, theme):
        ph, pw = sea.shape
        q = max(1, round(pw / 420))
        own = owner_of_sections(sections, chart.ext, (ph // q, pw // q)) == mine + 1
        d = lambda m: cv2.distanceTransform(np.pad(m.astype(np.uint8), 1, mode="edge"), cv2.DIST_L2, 5)[1:-1, 1:-1]
        edge = blur((d(own) - d(~own)).astype(np.float32) * q, 2)
        side = cv2.resize(edge, (pw, ph), interpolation=cv2.INTER_CUBIC)
        chart.outside = out = 1 - smoothstep(side, -1.2 * f, .4 * f)
        plate = plate + (1 - plate) * (out * (1 - sea) * .48)[..., None]
        tint = np.exp(-np.clip(side, 0, None) / (.9 * f)) * (side > 0) * (1 - sea)
        plate = plate * (1 - .20 * tint[..., None] * (1 - np.array(theme.accent, np.float32) / 255))
        im = Image.new("L", (pw, ph), 0)
        pen, dot = ImageDraw.Draw(im), .085 * f
        for line in cv2.findContours((edge > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            p = line[:, 0].astype(np.float32) * q
            if len(p) < 20:
                continue
            run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            for t in np.arange(0, run[-1], .48 * f):
                x, y = np.interp(t, run, p[:, 0]), np.interp(t, run, p[:, 1])
                if f < x < pw - f and f < y < ph - f and sea[int(y), int(x)] < .3:
                    pen.ellipse([x - dot, y - dot, x + dot, y + dot], fill=255)
        a = np.asarray(im, np.float32)[..., None] / 255 * .85
        return plate * (1 - a) + np.array(legible(theme.accent, theme.paper), np.float32) / 255 * a
    return border


class Downloaded:
    """The wiki as far as it has been downloaded. The build does the downloading; a draft beside it asks for nothing."""
    note = ""

    def __init__(self, args):
        self.cache = Path(args.cache)

    def get(self, url):
        return (self.cache / re.sub(r"[^\w.-]+", "_", url.split("://", 1)[1])).read_bytes()       # named as in wikimap.fetch


class Studio:
    """Draws sheets with atlas.py, or takes them from build/sheets. For a draft it only takes them, and downloads nothing."""

    def __init__(self, args, draft=False):
        import atlas, wikimap
        self.a, self.wm, self.args, self.draft = atlas, wikimap, args, draft
        say = (lambda *a: None) if draft else print
        self.keep = sheets_of(args)
        self.keep.mkdir(parents=True, exist_ok=True)
        self.pictures = {} if args.stand_in else {w: p for w in atlas.WORLDS for p in [atlas.satellite(w)] if p}
        if not args.stand_in:
            say("Satellite pictures:")
            for w in atlas.WORLDS:
                say(f"  {w:10} {Path(self.pictures[w]).name if w in self.pictures else 'none' + (', so tiles' if args.tiles else ', so it is left out')}")
            if "morrowind" not in self.pictures and not args.tiles:
                raise SystemExit("Put Morrowind's picture in images/satellite/morrowind (see images/README.md), or try --stand-in.")
        self.plans = {} if args.stand_in or args.released else {w: p for w in self.pictures for p in [atlas.planned(w)] if p}
        if self.plans:
            say("Planning maps, for what isn't released yet:")
            for w, p in self.plans.items():
                say(f"  {w:10} {Path(p).name}")
        self.prints = {}
        if args.stand_in or args.sample_places:
            from standin import StandIn
            self.source = StandIn()
        else:
            self.source = (Downloaded if draft else atlas.Wiki)(argparse.Namespace(cache=args.cache, refresh=False))
        self.places = [p for w in atlas.WORLDS.values() for p in atlas.read_places(self.source, w)]

    def options(self, scale, name="", detail=None, released=False):
        """The options atlas.py works with. `released` leaves out what is only planned of a province."""
        q = self.args
        plan = None if released or scale != "province" else self.plans.get(name)
        return argparse.Namespace(scale=scale, name=name, wiki="rebuilt", cells=None, detail=detail, zoom=None, grid=0,
                                  theme=q.theme or self.a.usual_theme(scale, name, plan), header=q.header, fillers=q.fillers,
                                  weathering=q.weathering, max_size=q.max_size, seed=None, out=str(HERE / "previews" / "atlas"), cache=q.cache, refresh=False,
                                  dry_run=False, stand_in=q.stand_in, no_clouds=False,
                                  picture=self.pictures.get(name if scale == "province" else "morrowind" if scale == "zone" else ""), pictures=self.pictures, plan=plan, plans=self.plans, tiles=q.tiles, sample_places=q.sample_places)

    def made_from(self, *worlds):
        """What a sheet depends on, as a short print: it is drawn again when this changes."""
        q = self.args
        for w in worlds:
            if w not in self.prints:
                h = hashlib.sha256((HERE / "data" / f"{w}.json").read_bytes())
                h.update(Path(self.pictures[w]).read_bytes() if w in self.pictures else b"tiles" if q.tiles else b"none")
                h.update(Path(self.plans[w]).read_bytes() if w in self.plans else b"")
                self.prints[w] = h.hexdigest()
        code = [(HERE / f).read_bytes() for f in ("atlas.py", "masthead.py", "settlements.py")]
        if len(worlds) > 1:                                      # the continent has a picture and data of its own
            code += [Path(p).read_bytes() for p in (HERE / "data" / "globe.json", HERE / "data" / "tamriel.json", self.a.satellite("tamriel")) if p]
        return hashlib.sha256(repr([[self.prints[w] for w in worlds], q.stand_in, q.sample_places, q.max_size, q.theme, q.header, q.weathering, q.fillers, code]).encode()).hexdigest()

    def draw(self, ident, work, border=None, worlds=("morrowind",)):
        """{image, plate, cells, land, points...} for one sheet; `work` does the drawing. A draft gets None if there is none yet."""
        name = self.keep / f"{ident}.pickle"
        if self.draft:
            try:
                return pickle.loads(name.read_bytes())
            except Exception:                                    # not drawn yet, or being written at this moment
                return None
        print_ = self.made_from(*worlds)
        if name.exists() and not (self.args.redraw is not None and (not self.args.redraw or ident in self.args.redraw)):
            kept = pickle.loads(name.read_bytes())
            if kept.get("print") == print_:
                return kept
        print(f"drawing {ident}")
        for p in self.places:
            p.inside = True
        with caught(self.a, self.wm, border) as seen:
            made = work()
        sheet, chart = made
        plan, k = seen["plan"], seen["k"]
        x, y, w, h = (int(round(v * k)) for v in (plan.x, plan.y, plan.pw, plan.ph))
        _, water, known = seen["got"][:3]                         # some grounds bring cliffs and woods too
        small = round(chart.ext.w * 16), round(chart.ext.h * 16)
        ppc = known.shape[1] / chart.ext.w                       # what lies at the edge of the built part is under clouds
        clear = cv2.distanceTransform(np.pad(known.astype(np.uint8), 8, mode="edge"), cv2.DIST_L2, 5)[8:-8, 8:-8] > 1.3 * ppc if not known.all() else known
        land = cv2.resize((clear & ~water).astype(np.float32), small, interpolation=cv2.INTER_AREA)
        f = chart.small * w / (60 * math.sqrt(w / h))
        out = dict(image=sheet, plate=(x, y, w, h), cells=(chart.ext.x0, chart.ext.y0, chart.ext.x1, chart.ext.y1), land=land,
                   signs=[(p.name, p.world, x + a, y + b, p.size * f * (1 if p.inside else .8)) for p, a, b in chart.drawn])
        out.update(print=print_, bare=seen["bare"], tokens=toned([token(p, x, y, a, b, r, parts) for p, a, b, r, parts in chart.tokens], sheet, seen["bare"]), f=f)
        # What is released of a planned province, on the same raster as the land.
        out["real"] = None if chart.real is None else cv2.resize(chart.real.astype(np.float32), small, interpolation=cv2.INTER_AREA) > .5
        fresh = name.with_suffix(".new")                         # so that nobody reads half a sheet
        fresh.write_bytes(pickle.dumps(out))
        os.replace(fresh, name)
        return out


def token(place, left, top, x, y, r, parts):
    """A place's sign and name as they were drawn, before the paper aged round them."""
    x0, y0 = min(q[1] for q in parts), min(q[2] for q in parts)
    x1, y1 = max(q[1] + q[0].width for q in parts), max(q[2] + q[0].height for q in parts)
    ink = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    for im, a, b in parts:
        ink.alpha_composite(im, (a - x0, b - y0))
    tag = None
    if len(parts) > 1:
        im, a, b = parts[1]
        tag = left + a, top + b, im.width, im.height
    return dict(name=place.name, world=place.world, dot=place.dot, x=left + x, y=top + y, r=r, box=(left + x0, top + y0, left + x1, top + y1), tag=tag, image=ink)


def toned(tokens, sheet, bare):
    """The places in the tone that ink has on this sheet. It is one even tone, taken from all of them together,
    so that no stain, fold or line of the paper stays on a sign."""
    drawn, seen = [], []
    for t in tokens:
        q = np.asarray(t["image"], np.float32)
        solid = q[..., 3] > 250
        full, under = (np.asarray(v.crop(t["box"]).convert("RGB"), np.float32)[solid] for v in (sheet, bare))
        drawn.append(q[solid][:, :3])
        seen.append((full - under * .06) / .94)                  # the sheet has its ink at 94%
    if not drawn or not sum(map(len, drawn)):
        return tokens
    drawn, seen = np.concatenate(drawn), np.concatenate(seen)
    tone = []
    for c in range(3):
        # Signs are drawn in a few flat colours. The middle of what became of each is what most of it looks like, stains or not.
        flat, n = np.unique(drawn[:, c], return_counts=True)
        flat, n = flat[n >= .01 * n.sum()], n[n >= .01 * n.sum()]
        now = np.array([np.median(seen[drawn[:, c] == v, c]) for v in flat])
        k, d = np.polyfit(flat, now, 1, w=np.sqrt(n)) if len(flat) > 1 and np.ptp(flat) > 20 else (1.0, float(np.median(seen[:, c] - drawn[:, c])))
        tone.append((k, d))
    k, d = np.float32(tone).T
    out = []
    for t in tokens:
        q = np.asarray(t["image"], np.float32)
        rgb = np.clip(q[..., :3] * k + d, 0, 255)
        out.append(dict(t, image=Image.fromarray(np.dstack([rgb, q[..., 3]]).round().astype(np.uint8), "RGBA")))
    return out


def lifted(image, f):
    """A place as a piece of its own: (as it lies on the map, lit up, how much wider they are on each side)."""
    pad = max(4, math.ceil(.85 * f))
    q = np.pad(np.asarray(image, np.float32), ((pad, pad), (pad, pad), (0, 0)))
    rgb, a = q[..., :3], q[..., 3] / 255
    soft = lambda m, s: cv2.GaussianBlur(m, (0, 0), max(.4, s * f))
    grow = lambda m, s: cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(s * f)) + 1,) * 2))
    body = grow(a, .09)

    def stack(*layers):                                          # (colour, alpha), the lowest first
        out, cover = np.zeros_like(rgb), np.zeros_like(a)
        for colour, m in layers:
            over = m + cover * (1 - m)
            out = np.where(over[..., None] > 1e-4, (colour * m[..., None] + out * (cover * (1 - m))[..., None]) / np.maximum(over, 1e-4)[..., None], out)
            cover = over
        return Image.fromarray(np.dstack([out, cover * 255]).clip(0, 255).astype(np.uint8), "RGBA")

    flat = lambda c: np.full_like(rgb, 1) * np.array(c, np.float32)
    drop = cv2.warpAffine(soft(body, .10), np.float32([[1, 0, .07 * f], [0, 1, .11 * f]]), a.shape[::-1])
    still = stack((flat((52, 30, 14)), drop * .34), (flat((250, 238, 206)), soft(body, .04) * .62), (rgb, a))
    halo = np.clip(soft(grow(a, .26), .16) * 1.15, 0, 1)
    bright = np.where(rgb.max(2, keepdims=True) > 90, np.minimum(rgb * 1.3, 255), rgb * .8)        # fills shine in their own colour, ink stays ink
    lit = stack((flat(GOLD), halo * .92), (flat((255, 246, 208)), soft(grow(a, .13), .06) * .96), (bright, np.clip(a * 1.06, 0, 1)))
    return still, lit, pad


def way_up(wm, w=560, h=184):
    """The button that leads one level out: a scrap of the maps' own paper with an arrow like a compass's north. Shown at a quarter of this size."""
    from themes import THEMES, make_paper, vary
    t = THEMES["plain"]
    rgb, alpha = make_paper(t, vary(t, "way up"), "way up", h, w, 22)
    im = Image.fromarray((np.dstack([rgb, alpha]) * 255).astype(np.uint8), "RGBA")
    pen = wm.Pen(w, h, t)

    def ink(d, W, H):
        k = W / w
        for gap, line in ((19, 4), (27, 1.6)):
            d.rectangle([gap * k, gap * k, W - gap * k, H - gap * k], outline=t.ink, width=round(line * k))
        x, top, foot = 92 * k, 42 * k, H - 42 * k
        neck, half, stem = top + 50 * k, 32 * k, 7 * k
        d.polygon([(x - stem, neck - 8 * k), (x + stem, neck - 8 * k), (x + stem, foot), (x, foot - 9 * k), (x - stem, foot)], fill=t.ink)
        d.polygon([(x, top), (x + half, neck + 8 * k), (x, neck - 6 * k)], fill=t.accent)
        d.polygon([(x, top), (x - half, neck + 8 * k), (x, neck - 6 * k)], fill=t.ink)
    pen.stamp(pen.sprite(w, h, ink), 0, 0)
    pen.d.text((332, h / 2), "Back up", font=pen.fit("Back up", "caps", 92, 350), fill=t.ink, anchor="mm")
    im.alpha_composite(pen.im)
    return im


def zoom_parts(wm, w=176, h=880, button=88, track=236):
    """The zoom, drawn as `way_up` is: (strip, [+, -], stone, and how far the buttons' middles and the track's ends are from the strip's ends)."""
    from themes import THEMES, make_paper, vary
    t = THEMES["plain"]
    rgb, alpha = make_paper(t, vary(t, "way up"), "zoom", h, w, 22)
    im = Image.fromarray((np.dstack([rgb, alpha]) * 255).astype(np.uint8), "RGBA")
    pen, r = wm.Pen(w, h, t), 46

    def sign(plus):
        def ink(d, W, H):
            k, c = W / (2 * r), W / 2
            d.ellipse([0, 0, W - 1, H - 1], fill=t.ink)
            d.ellipse([4 * k, 4 * k, W - 4 * k, H - 4 * k], fill=tuple(min(255, v + 12) for v in t.paper))
            d.ellipse([8 * k, 8 * k, W - 8 * k, H - 8 * k], outline=t.ink, width=round(1.6 * k))
            for a, b in ((24, 4.5), (4.5, 24))[:1 + plus]:
                d.rectangle([c - a * k, c - b * k, c + a * k, c + b * k], fill=t.accent)
        return pen.sprite(2 * r, 2 * r, ink)

    def ink(d, W, H):
        k = W / w
        for gap, line in ((19, 4), (27, 1.6)):
            d.rectangle([gap * k, gap * k, W - gap * k, H - gap * k], outline=t.ink, width=round(line * k))
        top, foot, x, n = track * k, H - track * k, W / 2, 12
        d.rectangle([x - 6 * k, top, x + 6 * k, foot], fill=t.paper, outline=t.ink, width=round(2 * k))
        for i in range(n):                                       # chequered like the maps' frames, with a ruler's marks beside it
            if i % 2 == 0:
                d.rectangle([x - 6 * k, top + (foot - top) * i / n, x + 6 * k, top + (foot - top) * (i + 1) / n], fill=t.ink)
        for i in range(n + 1):
            y, far = top + (foot - top) * i / n, 34 if i % 3 == 0 else 24
            for s in (-1, 1):
                d.line([x + 14 * s * k, y, x + far * s * k, y], fill=t.ink, width=round(2.4 * k))
    pen.stamp(pen.sprite(w, h, ink), 0, 0)
    buttons = [sign(True), sign(False)]
    for b, y in zip(buttons, (button, h - button)):
        pen.stamp(b, w / 2 - r, y - r)
    im.alpha_composite(pen.im)

    def gem(d, W, H):
        c = W / 2
        for q, colour in ((1, t.ink), (.84, (252, 236, 190)), (.62, (178, 32, 20))):
            d.polygon([(c, c - c * q), (c + c * q, c), (c, c + c * q), (c - c * q, c)], fill=colour)
    return im, buttons, pen.sprite(76, 76, gem), button, track


# --------------------------------------------------------------------------
# Who owns each spot
# --------------------------------------------------------------------------

def grid_points(ext, shape):
    h, w = shape
    x = ext.x0 + (np.arange(w) + .5) / w * (ext.x1 - ext.x0)
    y = ext.y1 - (np.arange(h) + .5) / h * (ext.y1 - ext.y0)
    return np.meshgrid(x, y)


def owner_of_sections(sections, ext, shape):
    """0 for nobody's, else the section's number from 1, on a raster of this shape over `ext`."""
    h, w = shape
    fine = 16
    out = np.zeros(shape, np.uint8)
    for n in range(len(sections), 0, -1):                        # the first in the list has the last word
        p = np.array(sections[n - 1]["outline"], np.float64)
        q = np.stack([(p[:, 0] - ext.x0) / (ext.x1 - ext.x0) * w - .5, (ext.y1 - p[:, 1]) / (ext.y1 - ext.y0) * h - .5], 1)
        cv2.fillPoly(out, [np.int32(np.round(q * fine))], n, cv2.LINE_8, 4)
    return out


def section_at(sections, x, y):
    for n, s in enumerate(sections, 1):
        if cv2.pointPolygonTest(np.float32(s["outline"]), (float(x), float(y)), False) >= 0:
            return n
    return 0


def owner_by_nearest(groups, others, ext, shape, limit):
    """Land goes with whichever place is nearest: `groups` are lists of places, `others` belong to none of them.

    The edges are softened, and strays and holes are dropped, just as atlas.py draws a region's border.
    """
    xx, yy = grid_points(ext, shape)
    cell = shape[1] / (ext.x1 - ext.x0)

    def far(places):
        out = np.full(shape, 1e3)
        for p in places:
            out = np.minimum(out, np.hypot(xx - p.x, yy - p.y))
        return out
    every = [far(q) for q in [others] + groups]
    best, out = np.zeros(shape, np.float32), np.zeros(shape, np.uint8)
    for n in range(1, len(every)):
        edge = np.minimum(np.min([q for i, q in enumerate(every) if i != n], 0) - every[n], 2 * (limit - every[n]))
        edge = cv2.GaussianBlur(np.clip(edge, -9, 9).astype(np.float32), (0, 0), .8 * cell)
        m = (edge > 0).astype(np.uint8)
        count, part, st, _ = cv2.connectedComponentsWithStats(m)
        if count > 1:
            size = st[:, cv2.CC_STAT_AREA]
            m[np.isin(part, np.nonzero(size < .25 * size[1:].max())[0])] = 0
        count, part, st, _ = cv2.connectedComponentsWithStats(1 - m)
        for i in range(1, count):
            x, y, w, h, _ = st[i]
            if x > 0 and y > 0 and x + w < shape[1] and y + h < shape[0]:
                m[part == i] = 1
        edge = np.where(m > 0, np.maximum(edge, .01), 0)
        out[edge > best], best = n, np.maximum(best, edge)
    return out


class Box:
    def __init__(self, cells):
        self.x0, self.y0, self.x1, self.y1 = cells


# --------------------------------------------------------------------------
# Highlights
# --------------------------------------------------------------------------

def highlight(own, land, plate, strength=1.0):
    """The shape of an area on the paper, lit up: (RGBA picture, x, y, width, height on the sheet), or None.

    `own` is 0..1 on any raster over the plate, and so is `land`. A shade of pale gold lies on the land, a line
    runs along its edge, and a glow spreads outwards from it.
    """
    x, y, w, h = plate
    k = min(1.0, 1500 / max(w, h))
    size = max(8, round(w * k)), max(8, round(h * k))
    big = lambda a: cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
    soft = lambda a, s: cv2.GaussianBlur(a, (0, 0), max(.4, s))
    u = max(size) / 1000
    m = (soft(big(own), 2.5 * u) > .5) & (soft(big(land), 1.2 * u) > .45)
    n, part, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))         # islets are left out
    if n < 2:
        return None
    keep = st[:, cv2.CC_STAT_AREA] > 60 * u * u
    keep[0] = False
    m = keep[part]
    n, part, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8))         # ponds and streams light up too
    lakes = st[:, cv2.CC_STAT_AREA] < 900 * u * u
    lakes[0] = False
    m |= lakes[part]
    if not m.any():
        return None
    out = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) / u
    into = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) / u
    fill = m * (.19 + .40 * np.exp(-into / 10))          # thin in the middle, so names stay readable
    glow = (~m) * .62 * np.exp(-(out / 7.5) ** 1.3)
    line = np.exp(-(np.where(m, into, out) / 1.7) ** 2) * .95
    a = np.maximum(np.maximum(fill, glow), line) * strength
    gold = np.clip(line / np.maximum(a / strength, 1e-3) + (~m) * .45, 0, 1)[..., None]
    rgb = np.array(PALE, np.float32) * (1 - gold) + np.array(GOLD, np.float32) * gold
    ys, xs = np.nonzero(a > .012)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    im = Image.fromarray(np.dstack([rgb, a * 255]).clip(0, 255).astype(np.uint8)[y0:y1, x0:x1], "RGBA")
    if max(im.size) > LIGHT:
        q = LIGHT / max(im.size)
        im = im.resize((round(im.width * q), round(im.height * q)), Image.LANCZOS)
    return im, x + x0 * w / size[0], y + y0 * h / size[1], (x1 - x0) * w / size[0], (y1 - y0) * h / size[1]


def lookup(own, land, ext):
    """The grid that core.lua reads: rows of last column, owner, last column, owner..."""
    h, w = (ext.y1 - ext.y0) * PER, (ext.x1 - ext.x0) * PER
    own = cv2.resize(own, (w, h), interpolation=cv2.INTER_NEAREST)
    dry = cv2.resize(land, (w, h), interpolation=cv2.INTER_AREA) > .25
    if not dry.any():
        return dict(w=w, h=h, rows=[[w, 0]] * h)
    near = cv2.distanceTransform((~dry).astype(np.uint8), cv2.DIST_L2, 5) <= REACH * PER
    rows = []
    for line in np.where(near, own, 0):
        ends = np.append(np.nonzero(np.diff(line.astype(int)))[0], w - 1)
        rows.append([v for e in ends for v in (int(e) + 1, int(line[e]))])
    return dict(w=w, h=h, rows=rows)


# --------------------------------------------------------------------------
# The atlas
# --------------------------------------------------------------------------

class Atlas:
    """Puts the sheets together. A `draft` is made of those that are there already, for the testing page only: the others are
    blank sheets, and nothing outside its own folder in build/ is written. What it makes of a sheet is kept for the next time."""

    def __init__(self, args, draft=False):
        self.args, self.draft, self.maps, self.pictures, self.later = args, draft, {}, {}, {}
        if draft:
            self.page = WORK / ("draft-stand-in" if args.stand_in else "draft")
            (self.page / "img").mkdir(parents=True, exist_ok=True)
        else:
            self.mod, self.page = WORK / "new" / "mod", WORK / "new" / "page"    # moved into place once all of it is done
            for d in (self.mod / TEXTURES, self.page / "img"):
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
        import wikimap
        self.wm = wikimap

    def texture(self, name, im):
        """Save a picture for both; returns what core.lua needs to know of it."""
        if not self.draft:
            self.wm.save_texture(im, self.mod / TEXTURES / f"{name}.dds")
        web = im
        if max(im.size) > self.args.web_size:
            q = self.args.web_size / max(im.size)
            web = im.resize((round(im.width * q), round(im.height * q)), Image.LANCZOS)
        web.save(self.page / "img" / f"{name}.webp", quality=82, method=4)
        self.pictures[TEXTURES + f"{name}.dds"] = f"img/{name}.webp"
        return dict(path=TEXTURES + f"{name}.dds", w=im.width, h=im.height)

    def put(self, s, ident, title, parent, work, lay=None, border=None, worlds=("morrowind",)):
        """Have a sheet drawn and add it. `lay` gets the drawn sheet and returns the `areas` and `own` of `add`."""
        note, stamp = self.page / f"{ident}.json", None
        if self.draft:
            file = s.keep / f"{ident}.pickle"
            stamp = [file.stat().st_mtime_ns, file.stat().st_size, self.basis] if file.exists() else None
            kept = json.loads(note.read_text("utf8")) if stamp and note.exists() else {}
            if kept.get("stamp") == stamp and stamp:
                self.maps[ident] = kept["map"]
                self.pictures.update(kept["pictures"])
                self.old += kept["print"] != s.made_from(*worlds)
                return
        d = s.draw(ident, work, border, worlds)
        if d is None:
            self.maps[ident] = dict(id=ident, title=title, parent=parent, texture=self.blank, width=self.blank["w"], height=self.blank["h"], waiting=True)
            return
        before, self.pictures = self.pictures, {}
        m = self.add(ident, title, parent, d, *(lay(d) if lay else ()))
        if self.draft:
            print(f"  {title}")
            self.old += d.get("print") != s.made_from(*worlds)
            note.write_text(json.dumps(dict(stamp=stamp, print=d.get("print"), map=m, pictures=self.pictures)), "utf8")
        self.pictures = {**before, **self.pictures}

    def add(self, ident, title, parent, drawn, areas=(), own=None):
        """One sheet. `areas` are (name, target, strength) in the order of the numbers in `own`.

        Places are left off the sheet and come as pieces that lie on top of it. Those without a map of their own
        can't be clicked, so they are black and white and have no lit picture; with --no-overlay-places they are printed in the sheet.
        Nor can Tamriel's dots: a click on one goes to the land under it. One keeps its colour if there is a map of the town further in,
        which it `leads` to; `faint` is how it looks without, as that map may belong to a download that isn't installed.
        """
        im, ext, used = drawn["image"], Box(drawn["cells"]), set()
        opens = lambda t: None if t.get("dot") else self.town_maps.get(t["name"])
        pieces = [t for t in drawn["tokens"] if self.args.overlay_places or opens(t)]
        if pieces:
            im = im.copy()
            for t in pieces:
                im.paste(drawn["bare"].crop(t["box"]), t["box"][:2], t["image"].getchannel("A").point(lambda v: 255 * (v > 0)))
        m = dict(id=ident, title=title, parent=parent, texture=self.texture(ident, im), width=im.width, height=im.height,
                 plate=dict(zip("xywh", drawn["plate"])), cells=list(drawn["cells"]), areas=[], points=[])
        order = np.zeros(256, np.uint8)
        for n, (name, target, strength) in enumerate(areas, 1):
            lit = highlight(own == n, drawn["land"], drawn["plate"], strength)
            if lit is None:
                continue
            pic, x, y, w, h = lit
            light = dict(texture=self.texture(f"{ident}_{slug(name)}", pic), x=round(x, 1), y=round(y, 1), w=round(w, 1), h=round(h, 1))
            m["areas"].append(dict(name=name, target=target, light=light))
            order[n] = len(m["areas"])
        if m["areas"]:
            m["grid"] = lookup(order[own], drawn["land"], ext)
        for t in pieces:
            maps, dot, name = opens(t), t.get("dot"), f"{ident}_at_{slug(t['name'])}"
            leads = self.town_maps.get(t["name"]) if dot else None
            grey = t["image"].convert("LA").convert("RGBA")
            still, lit, pad = lifted(t["image"] if maps or leads else grey, drawn["f"])
            while name in used:                                  # two places of one name
                name += "_"
            used.add(name)
            m["points"].append(dict(name=t["name"], x=round(t["x"], 1), y=round(t["y"], 1), r=round(t["r"], 1), target=slug_id(maps[0][0]) if maps else None, dot=dot or None, leads=slug_id(leads[0][0]) if leads else None,
                                    tag=dict(zip("xywh", t["tag"])) if t["tag"] else None,
                                    piece=dict(still=self.texture(name, still), lit=self.texture(name + "_lit", lit) if maps else None,
                                               faint=self.texture(name + "_faint", lifted(grey, drawn["f"])[0]) if leads else None, x=t["box"][0] - pad, y=t["box"][1] - pad, w=still.width, h=still.height)))
        self.maps[ident] = m
        return m

    def towns(self):
        """The town maps of a pack made by wikimap.py, or a few made-up ones: {town: [(ident, title, texture, width, height)]}."""
        out = {}
        folder = pack_of(self.args)
        if self.args.pack and not (folder / "pack.json").exists():
            raise SystemExit(f"there is no pack.json in {folder}; make the town maps with wikimap.py first")
        if self.args.pack or not self.args.stand_in and (folder / "pack.json").exists():
            print(f"Town maps: {folder.name}")
            items = json.loads((folder / "pack.json").read_text("utf8"))
            for ident, it in items.items():
                town, _, part = it["name"].partition(":")
                path = f"{folder.parent.name}/{folder.name}/{it['file']}"
                shown = Path(self.args.town_previews or HERE / "previews") / (Path(it["file"]).stem + ".png")
                shown = next((p for p in (shown, folder / it["file"]) if p.exists()), None)
                if shown:
                    name = f"img/town_{slug(ident)}.webp"
                    self.pictures[path], self.later[name] = name, (shown, it["width"], it["height"])
                    if not self.draft:
                        self.town_picture(name)
                out.setdefault(town, []).append((bool(part), ident, town + (f":{part}" if part else ""), dict(path=path, w=it["width"], h=it["height"]), it["width"], it["height"]))
        elif self.args.stand_in or self.args.blank_towns:
            for name in ("Old Ebonheart", "Almas Thirr", "Vivec: Foreign Quarter", "Vivec: Temple", "Vivec: Arena", "Narsis", "Necrom", "Balmora", "Anvil", "Karthwasten"):
                im = self.placeholder(name)
                out.setdefault(name.split(":")[0], []).append((":" in name, "town_" + slug(name), name, self.texture("town_" + slug(name), im), im.width, im.height))
        return {t: [v[1:] for v in sorted(q, key=lambda v: (v[0], v[2]))] for t, q in out.items()}

    def town_picture(self, name):
        """Make the page's picture of a town map, from its preview or from the mod's own texture. A draft does so when it is asked for."""
        if name not in self.later:
            return
        source, w, h = self.later[name]
        out = self.page / name
        if out.exists() and out.stat().st_mtime_ns > source.stat().st_mtime_ns:
            return
        im = Image.open(source).convert("RGBA")
        if source.suffix == ".dds":                              # the map is at the top left of a larger canvas
            im = im.crop((0, 0, w, h))
        im.thumbnail((self.args.web_size,) * 2)
        fresh = out.with_suffix(f".{threading.get_ident()}")
        im.save(fresh, "WEBP", quality=82)
        os.replace(fresh, out)

    def placeholder(self, name, line="The town map from wikimap.py goes here"):
        from themes import THEMES, make_paper, vary
        t, w, h = THEMES["plain"], 1400, 900
        rgb, alpha = make_paper(t, vary(t, name), name, h, w, 40)
        im = Image.fromarray((np.dstack([rgb, alpha]) * 255).astype(np.uint8), "RGBA")
        pen = self.wm.Pen(w, h, t)
        for y, text, face, size in ((h * .44, name, "caps", 96), (h * .56, line, "italic", 40)):
            pen.d.text((w / 2, y), text, font=pen.font(face, size), fill=t.ink, anchor="mm")
        im.alpha_composite(pen.im)
        return im

    def marks(self):
        n, k = 128, 4
        here = Image.new("RGBA", (n * k, n * k), (0, 0, 0, 0))
        d = ImageDraw.Draw(here)
        for r, c in ((60, (38, 20, 12, 255)), (50, (252, 236, 190, 255)), (36, (178, 32, 20, 255))):
            d.polygon([(64 * k, (64 - r) * k), ((64 + r) * k, 64 * k), (64 * k, (64 + r) * k), ((64 - r) * k, 64 * k)], fill=c)
        still, lit, pad = lifted(way_up(self.wm), 40)
        return dict(here=self.texture("here", here.resize((n, n), Image.LANCZOS)), up=dict(self.texture("up", still), pad=pad), up_lit=self.texture("up_lit", lit), **self.zoom())

    def zoom(self):
        """The strip with + and - and a track between them, those two lit up, and the stone that slides on the track."""
        strip, buttons, stone, button, track = zoom_parts(self.wm)
        still, _, pad = lifted(strip, 40)
        out = dict(zoom=dict(self.texture("zoom", still), pad=pad, button=button, track=track))
        for name, im in zip(("zoom_in", "zoom_out"), buttons):
            out[name] = self.texture(name, lifted(im, 26)[1])
        for name, im in zip(("stone", "stone_lit"), lifted(stone, 26)):
            out[name] = self.texture(name, im)
        return out

    def gather(self):
        """All that the page and the mod need to know, with every sheet drawn or, in a draft, looked for."""
        if not hasattr(self, "studio"):                          # a draft is gathered again and again
            self.pack = pack_print(self.args)
            self.studio, self.town_maps = Studio(self.args, self.draft), self.towns()
        s, self.maps, self.old = self.studio, {}, 0
        plan = s.a.FACTS["morrowind"]
        sections = plan["sections"]
        released = dict(cyrodiil=("anvil", "Kingdom of Anvil"), skyrim=("reach", "The Reach"))         # all that is built of them so far
        by_world = {w: [p for p in s.places if p.world == w] for w in s.a.WORLDS}
        regions = {q["id"]: self.regions(s, plan["regions"].get(q["id"], [])) for q in sections}
        if self.draft:
            self.blank = self.texture("waiting", self.placeholder("Still being drawn", "Reload the page in a while"))
            files = [Path(__file__)] + [HERE / "data" / f"{w}.json" for w in (*s.a.WORLDS, "globe", "tamriel")]
            links = {t: slug_id(v[0][0]) for t, v in self.town_maps.items()}
            self.basis = hashlib.sha256(repr([[f.read_bytes() for f in files], links, {k: list(v) for k, v in regions.items()}, sorted(s.pictures), sorted(s.plans), self.args.web_size, self.args.overlay_places]).encode()).hexdigest()

        # The provinces, and the continent round them if there are tiles for it.
        ground = [w for w in s.a.WORLDS if self.args.stand_in or self.args.tiles or w in s.pictures]
        whole = len(ground) > 1
        root = "tamriel" if whole else "morrowind"
        if whole:
            def lay(d):
                ext, shape = Box(d["cells"]), d["land"].shape
                if len(s.pictures) > 1 and s.a.satellite("tamriel"):       # every province to its borders
                    own = s.a.whose(ground, s.a.Extent(*d["cells"]), shape)
                elif s.plans:                                    # their borders are known
                    own = np.uint8(d["real"]) * (ground.index("morrowind") + 1)
                    for w in s.plans:
                        own[s.a.homeland(w, s.a.Extent(*d["cells"]), shape)] = ground.index(w) + 1
                else:
                    own = owner_by_nearest([by_world[w] for w in ground], [], ext, shape, 14)
                return [(s.a.WORLDS[w].title, w, 1) for w in ground], own
            self.put(s, "tamriel", "Tamriel", None, lambda: s.a.make(s.options("continent"), s.source), lay, worlds=tuple(ground))

        # Morrowind and its sections.
        self.put(s, "morrowind", "Morrowind", "tamriel" if whole else None, lambda: s.a.make(s.options("province", "morrowind"), s.source),
                 lambda d: ([(q["title"], q["id"], 1) for q in sections], owner_of_sections(sections, Box(d["cells"]), d["land"].shape)))
        for w in ground[1:]:
            ident, title = released[w]
            work = lambda **k: s.a.make(s.options("province", w, **k), s.source)
            if w not in s.plans:
                self.put(s, w, title, root, work, worlds=(w,))
                continue
            # The whole province, and what is released of it one level further in.
            self.put(s, w, s.a.WORLDS[w].title, root, work, lambda d: ([(title, ident, 1)], np.uint8(d["real"])), worlds=(w,))
            self.put(s, ident, title, w, lambda: work(released=True), worlds=(w,))
        for n, q in enumerate(sections):
            def work(n=n, q=q):
                ours = by_world["morrowind"]
                for p in ours:
                    p.inside = section_at(sections, p.x, p.y) == n + 1
                o = s.options("zone", q["title"], 13)
                ext = s.a.around([p for p in ours if p.inside and p.kind != "land"], 3, [s.a.WORLDS["morrowind"]], SHAPE)
                if o.picture:
                    ext = s.a.within(ext)
                    got = s.a.from_picture(o.picture, ext)
                else:
                    z = s.a.choose_zoom(ext, .72 * o.max_size)
                    got = s.a.mosaic(s.source, ext, z, [s.a.WORLDS["morrowind"]], ours)
                shown = [p for p in ours if p.level <= (13 if p.inside else 11.5) and ext.x0 <= p.x <= ext.x1 and ext.y0 <= p.y <= ext.y1]
                return s.a.finish(o, s.source, ext, shown, q["title"], "Morrowind", "", got)

            def lay(d, n=n, inner=regions[q["id"]]):
                ext, shape = Box(d["cells"]), d["land"].shape
                own = owner_of_sections(sections, ext, shape)
                near = [(v["title"], v["id"], .75) for i, v in enumerate(sections) if i != n]      # the neighbours along the edge
                number = np.zeros(256, np.uint8)
                for k, i in enumerate((i for i in range(len(sections)) if i != n), 1):
                    number[i + 1] = k
                areas, own = list(near), np.where(own == n + 1, 0, number[own])
                if inner:
                    mine = owner_by_nearest(list(inner.values()), [p for p in by_world["morrowind"] if not any(p in v for v in inner.values())], ext, shape, 4.5)
                    own = np.where((own == 0) & (mine > 0), mine + len(near), own).astype(np.uint8)
                    areas += [(name, slug(name), 1) for name in inner]
                return areas, own
            self.put(s, q["id"], q["title"], "morrowind", work, lay, section_border(s.a, sections, n))
            for name in regions[q["id"]]:
                self.put(s, slug(name), name, q["id"], lambda: s.a.make(s.options("zone", name), s.source))
        drawn = sum(not m.get("waiting") for m in self.maps.values()), len(self.maps)

        # Towns hang from the closest map that shows them.
        towns = self.town_maps
        depth = lambda i: 0 if not self.maps[i]["parent"] else 1 + depth(self.maps[i]["parent"])
        sheets = list(self.maps.items())
        for town, set_ in towns.items():
            homes = [i for i, m in sheets if any(p["name"] == town and p["target"] for p in m.get("points", []))]
            if not homes:
                if not self.draft:
                    print(f"  {town} has a map but isn't on any sheet that would open it")
                continue
            ids = [slug_id(v[0]) for v in set_]
            for ident, title, texture, w, h in set_:
                self.maps[slug_id(ident)] = dict(id=slug_id(ident), title=title, parent=max(homes, key=depth), texture=texture, width=w, height=h, set=ids)
        data = dict(root=root, maps=self.maps, marks=self.marks())
        check(data)
        spots = sorted(({"name": p.name, "x": round(p.x, 2), "y": round(p.y, 2)} for p in s.places if p.level <= 11.5 and p.kind in ("city", "town")), key=lambda p: p["name"])
        made = dict(data=data, pictures=dict(self.pictures), places=spots, pack=self.pack, standin=bool(self.args.stand_in),
                    blank=bool(self.args.blank_towns and not (PACKS / "UESP Paper Maps" / "pack.json").exists() and not self.args.pack))
        if self.draft:
            made["draft"] = dict(done=drawn[0], total=drawn[1], old=self.old)
        return json.loads(json.dumps(made))                      # plain numbers only, as Lua can't read numpy's

    def build(self):
        import atlas
        made = self.gather()
        for new, old in ((self.mod / TEXTURES, MOD / TEXTURES), (self.page / "img", PAGE / "img")):
            shutil.rmtree(old, ignore_errors=True)
            old.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(new), str(old))
        shutil.rmtree(WORK / "new", ignore_errors=True)
        (WORK / "atlas.json").write_text(json.dumps(made), "utf8")
        (MOD / TEXTURES / "CREDITS.txt").write_text("Maps adapted from images and place data of the UESPWiki (https://uesp.net), CC BY-SA 2.5\n"
                                              "(https://creativecommons.org/licenses/by-sa/2.5/). The adapted maps are released under the same licence.\n"
                                              + ("The coasts, borders and cities of Tamriel outside Morrowind, Skyrim and Cyrodiil follow Lady Nerevar's map of Tamriel\n(https://ladynerevar.com).\n" if atlas.satellite("tamriel") else ""), "utf8")

    def regions(self, s, names):
        """{region: its places} for the regions whose pages can be read."""
        out, lost = {}, []
        for name in names if not self.args.no_regions else []:
            try:
                page = s.source.get(self.wm.page_url(name, "rebuilt"))
                out[name] = [p for p in s.a.members(page, [q for q in s.places if q.world == "morrowind"]) if p.kind != "land"]
            except Exception as e:                               # the others may be fine
                lost.append(f"{name} ({e})" if not self.args.stand_in else name)
        if lost:
            (print if not self.draft else str)(f"  regions left out, as their pages couldn't be used: {', '.join(lost)}")
        return out


def slug_id(ident):
    return slug(ident)


def check(data):
    """Every link leads somewhere, and every map can be left again."""
    for m in data["maps"].values():
        for link in [m["parent"]] + [q["target"] for q in m.get("areas", []) + m.get("points", [])] + m.get("set", []):
            if link and link not in data["maps"]:
                raise RuntimeError(f"{m['id']} links to {link}, which isn't there")


# --------------------------------------------------------------------------
# Writing the mod and the page
# --------------------------------------------------------------------------

def lua(v, deep=0):
    if v is None:
        return "nil"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'
    if isinstance(v, (list, tuple)):
        if v and isinstance(v[0], (list, dict)):
            return "{\n" + "".join("\t" * (deep + 1) + lua(q, deep + 1) + ",\n" for q in v) + "\t" * deep + "}"
        return "{" + ", ".join(lua(q) for q in v) + "}"
    items = [(k if re.fullmatch(r"[a-zA-Z]\w*", k) and k not in ("end", "for", "in", "not", "or", "and", "do", "if") else f'["{k}"]', q) for k, q in v.items() if q is not None]
    if all(not isinstance(q, (list, dict)) for _, q in items):
        return "{ " + ", ".join(f"{k} = {lua(q)}" for k, q in items) + " }"
    return "{\n" + "".join("\t" * (deep + 1) + f"{k} = {lua(q, deep + 1)},\n" for k, q in items) + "\t" * deep + "}"


def data_lua(made):
    return ("-- Written by build_atlas.py. Sheets are measured in pixels, `cells` in game cells: west, south, east, north.\nreturn " + lua(made["data"]) + "\n")


def scripts():
    """The mod's own Lua, and its data written as Lua. The marks are drawn again too, so a change to them needs no build."""
    at = WORK / "atlas.json"
    was, made, out = at.stat(), json.loads(at.read_text("utf8")), MOD
    a = Atlas.__new__(Atlas)
    import wikimap
    a.args, a.draft, a.pictures, a.mod, a.page, a.wm = argparse.Namespace(web_size=2048), False, {}, MOD, PAGE, wikimap
    for folder in (MOD / TEXTURES, PAGE / "img"):
        folder.mkdir(parents=True, exist_ok=True)
    marks = a.marks()
    if made["data"]["marks"] != marks:
        made["data"]["marks"] = marks
        made["pictures"].update(a.pictures)
        at.write_text(json.dumps(made), "utf8")
        os.utime(at, ns=(was.st_atime_ns, was.st_mtime_ns))      # Draft.finished goes by its age
    shutil.copytree(HERE / "viewer" / "mod", out, dirs_exist_ok=True)
    (out / "scripts" / "TamrielAtlas" / "data.lua").write_text(data_lua(made), "utf8")
    return made


def write_page(made=None, folder=None):
    """index.html: the mod's scripts, a stand-in for OpenMW, and the tools round them. Without `made`, the finished
    atlas is written, mod and page; a draft only gets its page."""
    made, folder = made or scripts(), folder or PAGE
    web, at = HERE / "viewer" / "web", HERE / "viewer" / "mod" / "scripts" / "TamrielAtlas"
    code = {f"scripts.TamrielAtlas.{n}": (at / f"{n}.lua").read_text("utf8") for n in ("core", "view", "player")}
    code["scripts.TamrielAtlas.data"] = data_lua(made)
    fill = dict(HOST=(web / "host.js").read_text("utf8"),
                CODE=json.dumps(dict(shim=(web / "shim.lua").read_text("utf8"), modules=code)),
                ATLAS=json.dumps(made, separators=(",", ":")))
    html = (web / "page.html").read_text("utf8")
    for k, v in fill.items():
        html = html.replace(f"/*{k}*/", v.replace("</script", "<\\/script"))
    (folder / "img").mkdir(parents=True, exist_ok=True)
    scene = next((p for p in sorted((HERE / "images" / "test-page").glob("*")) if p.suffix.lower() in (".webp", ".png", ".jpg", ".jpeg")), None)
    if scene:                                                    # any screenshot will do
        Image.open(scene).convert("RGB").save(folder / "img" / "backdrop.webp", quality=88)
    (folder / "body.html").write_text(html, "utf8")       # for publishing, where the head is added
    (folder / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n' + html, "utf8")


NOTHING_YET = """<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="5"><title>Tamriel atlas test bench</title>
<body style="margin:0;padding:4em 2em;background:#452a24;color:#f6e9d8;font:20px/1.5 system-ui,sans-serif"><h1>No map is finished yet</h1>
<p>Run <code>python build_atlas.py%s</code> in another terminal, if it isn't running. This page opens by itself when the first map is drawn.</p>"""


class Draft:
    """The atlas as far as it has been drawn, for looking at while the rest is being made."""

    def __init__(self, args):
        self.args, self.atlas, self.made, self.seen = args, None, None, None

    def sheets(self):
        out = []
        for p in sorted(sheets_of(self.args).glob("*.pickle")):
            try:
                out.append((p.name, p.stat().st_mtime_ns, p.stat().st_size))
            except OSError:                                      # replaced at this moment
                pass
        return out

    def finished(self):
        """Whether the finished atlas is the one to show: it is there, no sheet has been drawn since, and it has the town maps of now."""
        at = WORK / "atlas.json"
        if not at.exists():
            return False
        made = json.loads(at.read_text("utf8"))
        if self.args.stand_in and not made["standin"] or not made["standin"] and made.get("pack") != pack_print(self.args):
            return False
        return all(q[1] <= at.stat().st_mtime_ns for q in self.sheets())

    def look(self):
        """Take in the sheets that are new since the last time."""
        now, pack = self.sheets(), pack_print(self.args)
        if not now or (now, pack) == self.seen:
            return
        print("Putting the new sheets on the page:" if self.made else "Putting the sheets drawn so far on the page:")
        try:
            if not self.atlas or self.atlas.pack != pack:        # other town maps: begin again
                self.atlas = Atlas(self.args, draft=True)
            made = self.atlas.gather()
            made["draft"]["mark"] = hashlib.sha256(repr((now, pack)).encode()).hexdigest()[:12]
            self.made = made
            print("{done} of {total} maps are there".format(**made["draft"]))
        except (Exception, SystemExit) as e:                     # the page stays as it was
            print(f"  that didn't work: {type(e).__name__}: {e}")
        self.seen = now, pack

    def news(self):
        return dict(mark="finished") if self.finished() else self.made["draft"] if self.made else {}


class Finished:
    """The finished atlas as the website has it, in tiles, so that it opens fast. They are only cut again after a build."""

    def __init__(self):
        self.of, self.cuts, self.site, self.lock = None, None, None, threading.Lock()

    def ready(self):
        at = WORK / "atlas.json"
        with self.lock:
            now = at.stat().st_mtime_ns
            if now != self.of:
                import publish
                made = json.loads(at.read_text("utf8"))
                self.site = WORK / ("site-stand-in" if made["standin"] else "site")
                print("Cutting the maps into tiles; this takes a while after a new build ...", flush=True)
                self.cuts = publish.cuts(made, PAGE, self.site)
                self.of = now
            return self.site

    def page(self):
        """The page made anew, with viewer/ as it is now."""
        import publish
        self.ready()
        with self.lock:
            publish.index(scripts(), *self.cuts, self.site, [f for f in (MOD / TEXTURES / "CREDITS.txt", pack_of(argparse.Namespace(pack=None)) / "CREDITS.txt") if f.exists()])


def serve(args, port=8017):
    draft, whole = Draft(args), Finished()

    class Pages(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            path, done = self.path.split("?")[0], draft.finished()
            self.directory = str(whole.ready() if done else draft.atlas.page if draft.made else PAGE)
            if path == "/news":
                return self.say(json.dumps(draft.news()), "application/json")
            if path in ("/", "/index.html"):
                if done:
                    write_page()                                 # the mod's scripts and test-page/ keep up as well
                    whole.page()
                elif draft.made:
                    write_page(draft.made, draft.atlas.page)
                else:
                    return self.say(NOTHING_YET % (" --stand-in" if args.stand_in else ""), "text/html; charset=utf-8")
            elif not done and draft.made:
                draft.atlas.town_picture(path.lstrip("/"))
            super().do_GET()

        def say(self, text, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(text.encode())

        def end_headers(self):
            # Tiles and packs have new names when they change.
            fixed = self.path.startswith(("/tiles/", "/packs/"))
            self.send_header("Cache-Control", "max-age=86400" if fixed else "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass

    def watch():
        while True:
            if not draft.finished():
                draft.look()
            time.sleep(3)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Pages)
    if draft.finished():
        whole.ready()
    else:
        draft.look()
    threading.Thread(target=watch, daemon=True).start()
    print(f"http://localhost:{port} - edit the files in viewer/ and reload the page. Ctrl+C stops it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


@contextmanager
def alone():
    """One build at a time: two would write over each other's files. The lock goes with the process, however it ends."""
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "lock", "a+") as f:
        try:
            try:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except ImportError:                                  # Windows
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("A build is running already. python build_atlas.py --serve shows what it has drawn so far.")
        yield


def main(argv=None):
    ap = argparse.ArgumentParser(description="The clickable atlas for OpenMW, and its testing page.")
    ap.add_argument("--stand-in", action="store_true", help="real places on made-up ground, without downloads")
    ap.add_argument("--tiles", action="store_true", help="download tiles for the provinces that have no picture")
    ap.add_argument("--released", action="store_true", help="only what is released of Cyrodiil and Skyrim, without the planning maps")
    ap.add_argument("--sample-places", action="store_true", help="take the places from data/sample-places.json instead of the wiki")
    ap.add_argument("--pack", help="the pack of town maps to link, by name or folder (default: \"UESP Paper Maps\", if it has been made)")
    ap.add_argument("--blank-towns", action="store_true", help="blank sheets for a few towns if no pack has been made, to try the clicks")
    ap.add_argument("--overlay-places", action=argparse.BooleanOptionalAction, default=True, help="keep the signs and names of all places out of the sheets, as pieces on top; with --no-overlay-places only the towns that can be clicked are")
    ap.add_argument("--town-previews", help="where wikimap.py put its PNG previews (default: previews)")
    ap.add_argument("--no-regions", action="store_true", help="stop at the four sections of Morrowind")
    ap.add_argument("--redraw", nargs="*", metavar="SHEET", help="draw these sheets again, or all of them if none is named")
    ap.add_argument("--max-size", type=int, choices=[2048, 4096, 8192], default=4096)
    ap.add_argument("--web-size", type=int, default=2048, help="longest side of the page's pictures")
    ap.add_argument("--theme"), ap.add_argument("--header", default="auto")
    ap.add_argument("--weathering", type=float, default=1.0), ap.add_argument("--fillers", type=int, default=3)
    ap.add_argument("--cache", default=str(HERE / ".wikicache"))
    ap.add_argument("--page", action="store_true", help="only write the scripts and the page again")
    ap.add_argument("--serve", action="store_true", help="show the page at localhost, made anew at every reload, also while a build is running elsewhere")
    args, usual = ap.parse_args(argv), ap.parse_args([])
    options = WORK / "options.json"                              # of the last build, so that --serve needn't be told them again
    if args.serve:
        last = json.loads(options.read_text("utf8")) if options.exists() else {}
        if last.get("stand_in") or not args.stand_in:
            for k, v in last.items():
                if getattr(args, k, None) == getattr(usual, k, None):
                    setattr(args, k, v)
        return serve(args)
    if args.page:
        if not (WORK / "atlas.json").exists():
            raise SystemExit("There is no finished atlas yet: run python build_atlas.py first. --serve shows what has been drawn so far.")
        write_page()
    else:
        with alone():
            options.write_text(json.dumps({k: v for k, v in vars(args).items() if k not in ("page", "serve", "redraw") and v != getattr(usual, k)}), "utf8")
            try:
                Atlas(args).build()
            except RuntimeError as e:
                raise SystemExit(f"Stopped, and left the finished atlas as it was: {e}")
            write_page()
    print(f"mod: {MOD}\npage: {PAGE / 'index.html'}")


if __name__ == "__main__":
    main()
