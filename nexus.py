#!/usr/bin/env python3
"""
nexus.py - the pictures for the mod's page on Nexus Mods.

    python nexus.py                 # all of them, into nexus/
    python nexus.py primary header  # only some

They are put together from the finished sheets in previews/atlas/ and the town maps in test-page/img/, so run
build_atlas.py first. The titles are engraved with masthead.py: the first two in the manner of Tamriel's own, the others
on the nameplates of the provinces.
"""
import contextlib, math, sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import masthead as mh
import wikimap as wm
from cartouche import Plate, volute
from themes import THEMES, blur, noise, seeded

HERE = wm.HERE
FONTS = HERE / "fonts"
OUT = HERE / "nexus"
THEME = THEMES["plain"]
NAME, OVER = "Tamrielic Cartographer's Atlas", "Starry Heart of Dawn's Beauty"     # the ribbon says what it says on the map
PRIMARY, HEADER, GALLERY = (2360, 1330), (3072, 876), (2560, 1440)
FELL = FONTS / "IMFellFrenchCanon.ttf"
PROVINCES = ("Summerset", "High Rock", "Hammerfell", "Skyrim", "Cyrodiil", "Morrowind", "Valenwood", "Elsweyr", "Black Marsh")


# --------------------------------------------------------------------------
# Titles
# --------------------------------------------------------------------------

@contextlib.contextmanager
def moved(p, dx=0.0, dy=0.0):
    """Whatever is drawn meanwhile lands (dx, dy) further along."""
    p.x0, p.y0 = p.x0 - dx, p.y0 - dy
    yield
    p.x0, p.y0 = p.x0 + dx, p.y0 + dy


@contextlib.contextmanager
def instead(**new):
    """Other functions in the place of some of masthead.py's."""
    old = {k: getattr(mh, k) for k in new}
    for k, f in new.items():
        setattr(mh, k, f)
    try:
        yield
    finally:
        for k, f in old.items():
            setattr(mh, k, f)


def lapis(p, field, step=2.1):
    """Blue stone with gold in it, under a map's net of lines."""
    box, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    a, b = field.max(0)
    glow = np.exp(-(px / a / .70) ** 2 - (py / b / .85) ** 2)[..., None]
    stone = np.array((18, 28, 66), np.float32) * (1 - glow) + np.array((38, 74, 132), np.float32) * glow
    fleck = np.clip(noise(p.rng, *px.shape, .16 * p.q, 2) - 1.9, 0, 1)[..., None]
    net = np.zeros(px.shape, np.float32)
    line = lambda d: np.clip((.018 - np.abs(d)) * p.q + .5, 0, 1)
    for v in np.arange(-math.ceil(a / step), math.ceil(a / step) + 1):
        net = np.maximum(net, line(px - v * step * (1 - .30 * (py / b) ** 2)))
    for v in np.arange(-math.ceil(b), math.ceil(b)) + .5:
        net = np.maximum(net, line(py - v * (1.05 - .22 * (px / a) ** 2)))
    stone = stone + (np.array((150, 170, 196), np.float32) - stone) * (net * .34)[..., None]
    p.lay(box, inside, 0 * px, stone * (1 - fleck) + np.array((222, 176, 92), np.float32) * fleck, shade=.30 * np.exp(-np.clip(inside, 0, None) / .20), line=.06, wash=1.0, gap=.09, hatch=.4)


def degrees(p, a, b, w=.70):
    """The scale round a map: dark and light by turns, along the top and the foot."""
    n = 2 * round((2 * a - 2.1) / w / 2)
    w = (2 * a - 2.1) / n
    for up in (-1, 1):
        y = up * (b - .57)
        for i in range(0, n, 2):
            q = -a + 1.05 + (i + (up > 0)) * w
            p.area([(q, y - .13), (q + w, y - .13), (q + w, y + .13), (q, y + .13)], (44, 34, 38), relief=0, line=0, hatch=0)
        for s in (-1, 1):
            p.stroke([(-a + 1.05, y + s * .14), (a - 1.05, y + s * .14)], .03)


def plate(p, a, b):
    """Tamriel's nameplate, as large as it needs to be."""
    for s in (-1, 1):
        for up in (-1, 1):
            volute(p, s * (a + .9), up * (b - .40), .95, (0 if s < 0 else math.pi) - up * s * .3, s * up * 1.25, mh.BRASS, eye=mh.RED)
    p.area(mh.smooth_corner(a, b, .55), mh.BRASS, bevel=.30, relief=.26, line=.08)
    p.area(mh.smooth_corner(a - .33, b - .33, .42), mh.CREAM, relief=.02, line=.05, hatch=.2)
    degrees(p, a, b)
    field = mh.smooth_corner(a - .74, b - .84, .22)
    lapis(p, field)
    p.lines(field, .16, width=.045, colour=mh.GOLD)


def lettering(p, text, wide, tall, face):
    """masthead.lettering for names of several words, however long: every word has its large capital."""
    size = 300
    big, small = (ImageFont.truetype(str(face), v) for v in (round(size * 1.34), size))
    runs, x = [], 0
    for word in text.upper().split():
        for i, c in enumerate(word):
            font = big if i == 0 and word not in ("TO", "OF") or c.isdigit() else small
            runs.append((x, c, font))
            x += font.getlength(c) + size * (-.02 if i == 0 else .05 if c in "OR" else .09)
        x += size * .34
    im = Image.new("L", (int(x) + size, size * 3))
    for x, c, font in runs:
        ImageDraw.Draw(im).text((size // 2 + x, size * 2), c, font=font, fill=255, anchor="ls")
    im = im.crop(im.getbbox())
    k = min(wide * p.q / im.width, tall * p.q / im.height)
    pad = int(.5 * p.q)
    m = np.pad(np.asarray(im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS), np.float32) / 255, pad)
    fat = lambda v: cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(v * p.q)) + 1,) * 2))
    p.raised(fat(.18), .07, .14, (26, 10, 10), relief=0, line=0, wash=1.0, hatch=0)
    p.raised(fat(.09), 0, .04, (196, 74, 34), relief=.03, line=.03, wash=1.0, hatch=0)
    letter = fat(.02)
    v = np.linspace(0, 1, letter.shape[0], dtype=np.float32)[:, None, None]
    gold = np.array((255, 226, 150), np.float32) * (1 - v) + np.array((226, 138, 44), np.float32) * v
    p.raised(letter, 0, .04, np.broadcast_to(gold, letter.shape + (3,)), relief=.13, line=.034, wash=1.0, hatch=.35)


def grand(p, lines, a, b, spread=0.0, dial=2.55):
    """Tamriel's title with another name. `lines` holds (text, y, width, height); the plate is a by b, hung from
    where Tamriel's hangs, and the sea with what swims in it lies `spread` further out."""
    mid, dy = b - 2.95, 2 * (b - 2.95)
    old = {k: getattr(mh, k) for k in ("breakers", "paste", "dial", "badge", "pearls")}

    def waves(p, y, x0, x1, step, high, colour, turn=0.0):
        old["breakers"](p, y, x0 - spread * (x0 < 0), x1 + spread * (x1 > 0), step, high, colour, turn)

    def name(p, *_):
        for text, y, wide, tall in lines:
            with moved(p, dy=mid + y):
                lettering(p, text, wide, tall, FELL)

    def hung(p, *_):
        with moved(p, dy=dy):
            for i in range(9):
                x, y = (i - 4) * 2.75, 4.35 - .03 * (i - 4) ** 2
                p.strap([(x, 2.6), (x, 3.2), (x, y - .8)], .07, mh.GOLD, line=.03)
        with moved(p, dy=mid):
            for s in (-1, 1):
                old["dial"](p, s * (a + 2.0 + (dial - 2.55) * .75), 0, dial, s > 0)
            plate(p, a, b)

    def badge(p, *rest):
        with moved(p, dy=dy):
            old["badge"](p, *rest)

    def pearls(p, *rest):
        with moved(p, dy=dy):
            old["pearls"](p, *rest)

    with instead(breakers=waves, paste=lambda p, n, x, *r: old["paste"](p, n, x + math.copysign(spread * .8, x), *r), dial=lambda *_: None,
                 atlas_plate=hung, lettering=name, badge=badge, pearls=pearls):
        mh.tamriel(p, NAME, OVER, FONTS)


def cut_out(draw, box, g, seed):
    """An engraving as an RGBA picture with a little shadow under it; `g` pixels to the unit."""
    p = Plate(*box, g * 1.5, THEME, seeded("nexus", seed))
    draw(p)
    p.a = np.clip(p.a * 1.3, 0, 1)
    return shadowed(p.picture(round(p.w / 1.5), round(p.h / 1.5)), .16 * g, .5, 0)


def shadowed(im, size, dark=.6, pad=None):
    """`im` with its shadow, falling down and to the right."""
    pad = int(size * 3) if pad is None else pad
    out = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad))
    out.paste(im, (pad, pad))
    a = np.asarray(out.getchannel("A"), np.float32) / 255
    a = blur(np.roll(a, (round(size), round(size * .7)), (0, 1)), size) * dark
    under = np.zeros(a.shape + (4,), np.uint8)
    under[..., :3], under[..., 3] = (24, 14, 10), np.uint8(np.clip(a, 0, 1) * 255)
    under = Image.fromarray(under, "RGBA")
    under.alpha_composite(out)
    return under


def banner(kind, name, g):
    """A nameplate of one of the provinces, without the scene behind it."""
    def draw(p):
        if kind == "tamriel":
            for s in (-1, 1):
                mh.dial(p, s * 17.7, 0, 2.55, s > 0)
            plate(p, 15.7, 2.95)
            wide, tall, face = 27.4, 3.3, FELL
        elif kind == "morrowind":
            for s in (-1, 1):
                mh.shell_end(p, s)
            mh.nameplate(p)
            wide, tall, face = 26.4, 3.7, FONTS / "Pelagiad.ttf"
        elif kind == "anvil":
            mh.sea_plate(p)
            wide, tall, face = 25.4, 3.5, FELL
        elif kind == "cyrodiil":
            mh.imperial_plate(p)
            wide, tall, face = 22.6, 3.5, FELL
        else:
            mh.timbers(p)
            wide, tall, face = 23.0, 3.3, FONTS / "Balgruf.ttf"
        lettering(p, name, wide, tall, face)
        if kind == "morrowind":
            mh.scarab(p, 0, 3.95, 1.05)
    return cut_out(draw, (-23, -5.6, 23, 6.0), g, kind)


# --------------------------------------------------------------------------
# What they stand on
# --------------------------------------------------------------------------

def sheet(name):
    return Image.open(HERE / "previews" / "atlas" / f"{name}.png").convert("RGBA")


def town(name):
    return Image.open(HERE / "test-page" / "img" / f"town_uesp_tr_{name}.webp").convert("RGBA")


_cloth = {}


def night(w, h):
    """The night of Tamriel's title as a table to lay maps on, framed like a map."""
    if (w, h) not in _cloth:
        g = w / 64
        a, b = 32, h / g / 2
        p = Plate(-a, -b, a, b, g, THEME, seeded("nexus", "night"))
        box = lambda d: np.array([(-a + d, -b + d), (a - d, -b + d), (a - d, b - d), (-a + d, b - d)])
        p.area(box(.06), mh.BRASS, bevel=.3, relief=.26, line=.08)
        p.area(box(.42), mh.CREAM, relief=.02, line=.05, hatch=.2)
        for up in (-1, 1):
            for i in range(0, 62, 2):
                q = -a + 1 + i + (up > 0)
                p.area([(q, up * (b - .66) - .13), (q + 1, up * (b - .66) - .13), (q + 1, up * (b - .66) + .13), (q, up * (b - .66) + .13)], (44, 34, 38), relief=0, line=0, hatch=0)
            n = int(2 * b - 2) // 2 * 2
            s = (2 * b - 2) / n
            for i in range(0, n, 2):
                q = -b + 1 + (i + (up > 0)) * s
                p.area([(up * (a - .66) - .13, q), (up * (a - .66) + .13, q), (up * (a - .66) + .13, q + s), (up * (a - .66) - .13, q + s)], (44, 34, 38), relief=0, line=0, hatch=0)
        lapis(p, box(.92), 4.2)
        p.lines(box(.92), .2, width=.05, colour=mh.GOLD)
        for _ in range(420):
            p.ball(p.rng.uniform(-a + 1.6, a - 1.6), p.rng.uniform(-b + 1.6, b - 1.6), p.rng.uniform(.025, .07), mh.CREAM, line=0, hatch=0)
        spots = [(x, y) for y in (-14, -6, 2.5, 11) for x in (-27.5, -19, -10, 0, 10, 19, 27.5) if y > -10 or abs(x) > 24]
        for i, (x, y) in enumerate(spots):
            stars, joined = mh.SIGNS[i * 5 % len(mh.SIGNS)]
            q = [(x + (m - .5) * 3.6, y + (n - .5) * 3.6) for m, n in stars]
            for i, j in joined:
                p.stroke([q[i], q[j]], .05, (246, 214, 138))
            for o in q:
                mh.star(p, *o, .42, (255, 240, 190))
        im = np.clip(p.rgb, 0, 1)
        _cloth[w, h] = Image.fromarray(np.uint8(im * 255), "RGB").resize((w, h)).convert("RGBA")
    return _cloth[w, h].copy()


def put(page, im, x, y, wide=None, tall=None, turn=0.0, size=None):
    """Lay a picture on the page with its middle at (x, y)."""
    k = wide / im.width if wide else tall / im.height
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    if turn:
        im = im.rotate(turn, Image.BICUBIC, expand=True)
    im = shadowed(im, size or page.width / 190, .72)
    whole = Image.new("RGBA", page.size)
    whole.paste(im, (round(x - im.width / 2), round(y - im.height / 2)))
    page.alpha_composite(whole)


def title(page, im, y):
    whole = Image.new("RGBA", page.size)
    whole.paste(im, ((page.width - im.width) // 2, y))
    page.alpha_composite(whole)


def lens(im, x, y, r, size):
    """A round piece of a sheet in a brass ring, r pixels of the sheet each way."""
    part = im.crop((int(x - r), int(y - r), int(x + r), int(y + r))).resize((size * 2, size * 2), Image.LANCZOS)
    mask = Image.new("L", part.size)
    ImageDraw.Draw(mask).ellipse([30, 30, size * 2 - 30, size * 2 - 30], fill=255)
    part.putalpha(mask)

    def ring(p):
        p.area(mh.oval(10, 10), mh.BRASS, holes=[mh.oval(9.15, 9.15)], bevel=.3, relief=.28, line=.10)
        for i in range(72):
            t = i * math.pi / 36
            p.stroke([(9.3 * math.cos(t), 9.3 * math.sin(t)), ((9.8 if i % 6 == 0 else 9.6) * math.cos(t), (9.8 if i % 6 == 0 else 9.6) * math.sin(t))], .09 if i % 6 == 0 else .05)
    p = Plate(-10.2, -10.2, 10.2, 10.2, size * 2 / 20.4, THEME, seeded("nexus", "ring"))
    ring(p)
    part.alpha_composite(p.picture(*part.size))
    return part


# --------------------------------------------------------------------------
# The pictures
# --------------------------------------------------------------------------

def clouded(w, h, corners, rim, size):
    """Tamriel's map filling the picture and leaning back a little, as if seen from high up, with banks of clouds drawn
    on it all round its edge. They are the sheets' own clouds and lie flat on the map, so they lean
    back with it. `corners` are the spots on the sheet that come to the picture's corners, clockwise from the top left;
    `rim` is how far the clouds reach in at the sides, the top and the foot."""
    old = np.asarray(sheet("Tamriel_continent").convert("RGB"))
    m = cv2.getPerspectiveTransform(np.float32(corners), np.float32([(0, 0), (w, 0), (w, h), (0, h)]))
    # Where they go, worked out on the picture and carried back to the sheet.
    rng = seeded("nexus", "banks")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wave = 1 + .42 * cv2.resize(noise(rng, h // 8 + 1, w // 8 + 1, 34, 3).astype(np.float32), (w, h))
    edge = np.minimum(np.minimum(xx, w - xx) / rim[0], np.minimum(yy / rim[1], (h - yy) / rim[2])) < wave
    want = np.float32(edge)
    x0, y0 = int(min(c[0] for c in corners)), int(min(c[1] for c in corners))
    pw, ph = int(max(c[0] for c in corners)) - x0, int(max(c[1] for c in corners)) - y0
    shift = np.float32([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
    empty = cv2.warpPerspective(want, np.linalg.inv(m @ shift), (pw, ph), flags=cv2.INTER_LINEAR, borderValue=1)
    empty = np.float32(cv2.resize(empty, (pw // 4, ph // 4), interpolation=cv2.INTER_AREA) > .5)
    bank, _ = mh.cloud_cover(pw, ph, empty, np.zeros(empty.shape, np.uint8), size, THEME, rng)
    q = np.asarray(bank, np.float32) / 255
    a = q[..., 3:]
    part = old[y0:y0 + ph, x0:x0 + pw].astype(np.float32) / 255
    grey = part.mean(-1, keepdims=True)
    part = np.clip((grey + (part - grey) * 1.28 - .5) * 1.10 + .5, 0, 1)
    part = part * (1 - .45 * blur(np.roll(a[..., 0], (9, 5), (0, 1)), 13)[..., None])                 # a thin shade where they rest on it
    tint = np.array((1.06, .975, .80), np.float32)               # the colour of the paper
    part = part * (1 - a) + q[..., :3] * tint * a
    part = np.clip(part, 0, 1)
    return np.clip(cv2.warpPerspective(part, m @ shift, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT), 0, 1)


def over(page, layer, drop, size, dark):
    """Lay `layer` on the page (an array from 0 to 1), its shadow falling `drop` pixels below."""
    im = np.asarray(layer, np.float32) / 255
    a = im[..., 3]
    cast = blur(np.roll(a, (drop, round(drop * .45)), (0, 1)), size) * dark
    page = page * (1 - cast[..., None] * np.array([.86, .92, 1.0], np.float32))
    return page * (1 - a[..., None]) + im[..., :3] * a[..., None]


def rays(page, x, y, reach, n=46, strength=.42):
    """Light breaking out from behind the globe."""
    h, w = page.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    far, turn = np.hypot(xx - x, yy - y) / reach, np.arctan2(yy - y, xx - x)
    beam = .5 + .5 * np.sin(turn * n / 2 + .7 * np.sin(turn * 5))
    beam = smooth_step(beam, .35, .9) * (.6 + .4 * np.sin(turn * 7 + 1))
    light = np.exp(-(far / .62) ** 2) * .75 + beam * np.exp(-(far / .95) ** 2) * .55
    light = np.clip(light * strength, 0, 1)[..., None] * np.array((1.0, .86, .58), np.float32)
    return 1 - (1 - page) * (1 - light)


def smooth_step(v, a, b):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def aloft(w, h, corners, g, art, top, rim, size):
    """The title standing over the clouded map, with light behind it."""
    at = ((w - art.width) // 2, top)
    page = clouded(w, h, corners, rim, size)
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    page = page * (1 - np.clip(np.hypot(xx * .85, yy * .85) - .50, 0, 1)[..., None] * np.array([.62, .62, .52], np.float32))
    page = rays(page, w / 2, top + 6.9 * g, w * .42, strength=.62)
    whole = Image.new("RGBA", (w, h))
    whole.paste(art, at)
    page = over(page, whole, round(g * .9), g * .7, .62)
    return Image.fromarray(np.uint8(np.clip(page, 0, 1) * 255 + .5), "RGB")


def primary():
    w, h = PRIMARY
    g = 37.0
    lines = (("Tamrielic", -1.55, 29.0, 3.7), ("Cartographer's Atlas", 1.95, 30.6, 2.5))
    art = cut_out(lambda p: grand(p, lines, 16.9, 4.55, .6, dial=3.0), (-27.4, -16.6, 27.4, 9.6), g, "primary")
    return aloft(w, h, ((130, 1640), (3662, 1640), (3090, 3900), (702, 3900)), g, art, 50, (210, 90, 130), 52)


def header():
    w, h = HEADER
    g = 34.0
    art = cut_out(lambda p: grand(p, ((NAME, 0, 47.6, 3.2),), 25.5, 2.95, 13.5), (-40, -16.6, 40, 6.3), g, "header")
    return aloft(w, h, ((130, 1900), (3662, 1900), (3330, 3060), (462, 3060)), g, art, 18, (260, 70, 75), 42)


def journey():
    """From the whole of Tamriel down to a city."""
    page = night(*GALLERY)
    title(page, banner("tamriel", "From Sky to Sea", 33), -4)
    for im, x, y, tall, turn in ((sheet("Morrowind_province"), 1018, 880, 830, -1), (sheet("Tamriel_continent"), 425, 830, 780, 1.2), (sheet("Vvardenfell_zone"), 1570, 830, 760, 1), (town("vivec"), 2165, 890, 590, -1.2)):
        put(page, im, x, y, tall=tall, turn=turn)
    return page


def provinces():
    page = night(*GALLERY)
    put(page, sheet("Skyrim_province"), 545, 720, tall=1170, turn=2.2)
    put(page, sheet("Cyrodiil_province"), 1995, 735, wide=1020, turn=-2.2)
    put(page, sheet("Morrowind_province"), 1240, 720, tall=1330)
    return page


def regions():
    page = night(*GALLERY)
    rows = ((("Shipal_Shin", "Telvanni_Isles", "Sundered_Scar", "Armun_Ashlands", "Sacred_Lands"), 335, (-2, 1.5, -1, 1.5, -1.5)),
            (("Vvardenfell", "Solstheim", "Western_Mainland", "Boethiah_s_Spine", "Velothi_Mountains"), 750, (1.5, -1, 1, -1.5, 1.5)))
    for names, top, turns in rows:
        for i, n in enumerate(names):
            im = sheet(n + "_zone")
            put(page, im, 320 + i * 480, top + 232 * im.height / im.width, wide=464, turn=turns[i])
    title(page, banner("morrowind", "Detailed Region Maps", 33), -4)
    return page


def towns():
    page = night(*GALLERY)
    for n, x, y, wide, turn in (("urshilaku_camp", 1290, 640, 520, 1.5), ("karthwasten", 1960, 590, 850, -3), ("old_ebonheart", 590, 590, 850, 3), ("aldruhn", 470, 910, 780, -3),
                                ("balmora", 2090, 910, 780, 3), ("sadrith_mora", 1870, 1165, 730, -2), ("dragonstar", 690, 1150, 700, 2), ("vivec", 1280, 1000, 850, 0)):
        put(page, town(n), x, y, wide=wide, turn=turn)
    title(page, banner("anvil", "Cities, Towns & Camps", 33), -4)
    return page


def monsters():
    page = night(*GALLERY)
    for i, (n, x, y, r) in enumerate(LENSES):
        put(page, lens(sheet(n), x, y, r, 560), 370 + 607 * i if i < 4 else 673 + 607 * (i - 4), 640 if i < 4 else 1115, wide=560)
    title(page, banner("skyrim", "Tamriel Comes Alive", 33), -4)
    return page


# sheet, middle, and how far round it
LENSES = (("Skyrim_province", 1217, 1590, 500), ("Telvanni_Isles_zone", 1800, 1278, 620), ("Nedothril_zone", 2030, 1800, 450), ("Telvanni_Isles_zone", 1937, 3320, 560),
          ("Western_Mainland_zone", 785, 2600, 620), ("Skyrim_province", 2693, 1803, 540), ("Sacred_Lands_zone", 2677, 3542, 480))
PICTURES = {"primary": ("01 Primary image", primary), "header": ("00 Header", header), "journey": ("02 From sky to sea", journey), "provinces": ("03 Provinces", provinces),
            "regions": ("04 Detailed region maps", regions), "towns": ("05 Town maps", towns), "monsters": ("06 Tamriel comes alive", monsters)}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for key in sys.argv[1:] or PICTURES:
        file, draw = PICTURES[key]
        im = draw().convert("RGB")
        im.save(OUT / f"{file}.jpg", quality=92, subsampling=0, optimize=True)
        print(f"{file}: {im.width}x{im.height}, {(OUT / f'{file}.jpg').stat().st_size / 1e6:.1f} MB")
