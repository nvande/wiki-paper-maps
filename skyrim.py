"""Alignments of Skyrim: Home of the Nords.

The Kingdom of the Reach and the Nord clans, the Reachmen in their hills, and the Redguards
of Dragonstar. The devices are generic ones that suit each people, not official crests.
"""
import math

import numpy as np

from cartouche import PAINTS
from themes import (HANDS, HANGINGS, KEYWORDS, RIMS, SEALS, SECTIONS, SHAPES, THEMES, Seal, Theme, disc, feather, mix, north,
                    polar, star)


def width(v):
    return max(1, round(v))


# --------------------------------------------------------------------------
# The Kingdom of the Reach: Nord lords in cities of old stone, over silver mines
# --------------------------------------------------------------------------

def motif_reach(d, cx, cy, r, T):
    """Two peaks over a river, in a ring."""
    disc(d, cx, cy, r, T.paper, T.ink, r * .11)
    disc(d, cx, cy, r * .82, None, T.accent, r * .05)
    P = lambda q: [(cx + x * r, cy + y * r) for x, y in q]
    d.polygon(P([(-.66, .22), (-.24, -.52), (.02, -.06), (.24, -.34), (.66, .22)]), fill=T.ink)
    d.polygon(P([(-.24, -.52), (-.38, -.27), (-.27, -.32), (-.20, -.20), (-.10, -.27)]), fill=T.paper)
    d.polygon(P([(.24, -.34), (.12, -.17), (.23, -.21), (.30, -.10), (.38, -.15)]), fill=T.paper)
    for k, (y, w) in enumerate(((.38, .56), (.55, .40))):
        pts = [(cx + r * w * t, cy + r * (y + .05 * math.sin(t * 7 + k))) for t in np.linspace(-1, 1, 30)]
        d.line(pts, fill=T.accent, width=width(r * .085), joint="curve")


def tile_reach(d, w, h, T, n):
    """Two strands plaited together."""
    t = np.linspace(0, 1, 40)
    a = [(w * x, h * (.51 + .27 * math.sin(2 * math.pi * x))) for x in t]
    b = [(w * x, h * (.51 - .27 * math.sin(2 * math.pi * x))) for x in t]
    outer, inner = width(h * .25), width(h * .12)
    under, over = (a, b) if n % 2 else (b, a)
    for line, lo, hi in ((under, 0, 40), (over, 0, 40), (under, 12, 29)):  # over and under by turns
        d.line(line[lo:hi], fill=T.ink, width=outer, joint="curve")
        d.line(line[max(0, lo - 1):hi + 1], fill=T.paper if line is a else mix(T.accent, T.paper, .35), width=inner, joint="curve")


def compass_reach(d, cx, cy, r, T, font):
    """A standing-stone ring cut with staves."""
    full, r = r, r * .92
    disc(d, cx, cy, r * .70, mix(T.ink, T.paper, .62), T.ink, r * .022)
    disc(d, cx, cy, r * .52, T.paper, T.ink, r * .016)
    marks = ("|", "\\", "Y", "/", "X", "|", "<", "/", "T", "\\", "Y", ">", "|", "X", "/", "T")
    for i, m in enumerate(marks):                                # short cuts, like a mason's tally
        a = (i + .5) / 16
        p = lambda u, v: polar(cx, cy, r * (.61 + .058 * u), a + .0135 * v)
        cuts = dict([("|", [((-1, 0), (1, 0))]), ("/", [((-1, -.7), (1, .7))]), ("\\", [((-1, .7), (1, -.7))]), ("Y", [((-1, 0), (.1, 0)), ((.1, 0), (1, -.9)), ((.1, 0), (1, .9))]),
                     ("X", [((-1, -.8), (1, .8)), ((-1, .8), (1, -.8))]), ("T", [((-1, 0), (1, 0)), ((1, -.9), (1, .9))]), ("<", [((-1, .7), (0, -.7)), ((0, -.7), (1, .7))]),
                     (">", [((-1, -.7), (0, .7)), ((0, .7), (1, -.7))])])[m]
        for (u0, v0), (u1, v1) in cuts:
            d.line([p(u0, v0), p(u1, v1)], fill=T.ink, width=width(r * .017))
    star(d, cx, cy, 4, r * .46, r * .12, .125, mix(T.second, T.paper, .15), T.paper, T.ink, r * .009)
    star(d, cx, cy, 4, r * .68, r * .13, 0, T.accent, T.paper, T.ink, r * .011)
    disc(d, cx, cy, r * .10, T.second, T.ink, r * .016)
    disc(d, cx, cy, r * .04, T.paper, T.ink, r * .010)
    d.polygon([polar(cx, cy, r * .82, 0), polar(cx, cy, r * .70, -.03), polar(cx, cy, r * .70, .03)], fill=T.accent, outline=T.ink)
    north(d, cx, cy, full, T, font, .17, at=1.0)


def furs(hang, s):
    """A fox's brush, and a lace with silver rings."""
    rng, t = hang.rng, np.linspace(0, 1, 30)
    spine = np.stack([-.10 - .10 * np.sin(t * 2.4), .30 + 1.18 * t], 1)
    hairs = []
    for i in range(900):                                         # laid from the tip upwards
        q = 1 - (i / 900) ** .9
        x, y = np.interp(q, t, spine[:, 0]), np.interp(q, t, spine[:, 1])
        v, long = rng.normal(0, .48), rng.uniform(.16, .30)
        fat = .10 + .115 * math.sin(math.pi * min(1, q * .92 + .06))
        u = np.linspace(0, 1, 6)
        px, py = x + v * fat * (1 + .55 * u), y + long * u + .02 * abs(v)
        tip = np.array((238, 230, 214)) if q > .80 else np.array(s.tail if rng.random() < .7 else s.trim)
        shade = (.50 + .50 * rng.random()) * (1.05 - .34 * abs(v)) * (.85 + .25 * (v < 0))
        hairs.append((np.stack([px, py], 1), tip[None] * (shade * (.62 + .55 * u))[:, None]))
    hang.threads(hairs, .010)
    lace = np.stack([.26 + .07 * np.sin(t * 3), .28 + 1.02 * t], 1)
    hang.band(lace, .030, "straight", (92, 62, 40), "leather", None, .1)
    for y, size in ((.98, .050), (1.10, .050), (1.27, .085)):
        x = float(np.interp(y, lace[:, 1], lace[:, 0]))
        hang.dome(x, y, size, size, (172, 176, 180), 1.0, 46, metal=True)
        if size > .06:
            hang.dome(x, y, size * .45, size * .45, (70, 78, 88), .4, 20)


# --------------------------------------------------------------------------
# The Nord clans
# --------------------------------------------------------------------------

def motif_nord(d, cx, cy, r, T):
    """A bear's paw."""
    d.ellipse([cx - r * .52, cy + r * .02, cx + r * .52, cy + r * .82], fill=T.ink)
    d.ellipse([cx - r * .66, cy + r * .16, cx - r * .10, cy + r * .66], fill=T.ink)
    d.ellipse([cx + r * .10, cy + r * .16, cx + r * .66, cy + r * .66], fill=T.ink)
    for x, y, s in ((-.70, -.06, .15), (-.39, -.34, .17), (0, -.44, .18), (.39, -.34, .17), (.70, -.06, .15)):
        disc(d, cx + x * r, cy + y * r, s * r, T.ink)
        tilt = x * .30
        a, b = (cx + (x + tilt * .4) * r, cy + (y - s * 1.05) * r), (cx + (x + tilt) * r, cy + (y - s - .36) * r)
        d.polygon([(a[0] - r * .075, a[1]), b, (a[0] + r * .075, a[1])], fill=T.accent)


def tile_nord(d, w, h, T, n):
    """Axe heads, turned about."""
    f = (lambda y: y) if n % 2 else (lambda y: 1 - y)
    P = lambda q: [(w * x, h * f(y)) for x, y in q]
    d.polygon(P([(.42, .12), (.58, .12), (.62, .40), (.88, .76), (.66, .88), (.50, .90), (.34, .88), (.12, .76), (.38, .40)]), fill=T.accent if n % 2 else T.ink)
    d.line(P([(.18, .74), (.36, .82), (.50, .84), (.64, .82), (.82, .74)]), fill=T.paper, width=width(h * .05))


def compass_nord(d, cx, cy, r, T, font):
    """A painted round shield."""
    full, r = r, r * .92
    disc(d, cx, cy, r * .72, T.ink)
    for i in range(8):
        d.pieslice([cx - r * .66, cy - r * .66, cx + r * .66, cy + r * .66], i * 45 - 22.5, i * 45 + 22.5,
                   fill=mix(T.accent, T.paper, .15) if i % 2 else mix(T.paper, T.ink, .05), outline=T.ink)
    for i in range(16):
        disc(d, *polar(cx, cy, r * .69, i / 16), r * .022, T.second, T.ink, r * .008)
    for i in range(4):
        d.polygon([polar(cx, cy, r * (.86 if i == 0 else .64), i / 4), polar(cx, cy, r * .30, i / 4 - .045), polar(cx, cy, r * .30, i / 4 + .045)],
                  fill=T.accent if i == 0 else T.ink, outline=T.paper)
    disc(d, cx, cy, r * .25, T.second, T.ink, r * .026)
    disc(d, cx, cy, r * .13, mix(T.second, T.paper, .5), T.ink, r * .014)
    north(d, cx, cy, full, T, font, .16, at=1.0)


def claws(hang, s):
    """Bear claws on a thong."""
    t = np.linspace(0, 1, 30)
    for i, (x, long, sway) in enumerate(((-.36, 1.22, -.07), (-.02, 1.42, .05), (.34, 1.28, .08))):
        lace = np.stack([x * (.5 + .5 * t) + sway * np.sin(t * math.pi), .25 + (long - .25) * t], 1)
        hang.band(lace, .032, "straight", s.tail, "leather", None, .1)
        a = np.linspace(0, 1, 18)
        bend = .16 * (1 if i != 0 else -1)
        curve = np.stack([lace[-1][0] + bend * a ** 1.8, long - .05 + .36 * a], 1)
        box, u, d, L = hang.swept(curve, .10)
        half = .070 * np.clip(1 - u / L, 0, 1) ** .62
        rgb = np.ones(u.shape + (3,), np.float32) * (np.array((226, 208, 172), np.float32) * (1 - .62 * np.clip(u / L, 0, 1))[..., None] + np.array((52, 40, 34), np.float32) * (.62 * np.clip(u / L, 0, 1))[..., None]) / 255
        rgb *= (1 + .07 * hang.streaks(d, u, .008, .3))[..., None]
        v = np.clip(d / np.maximum(half, 1e-3), -1, 1)
        hang.put(box, hang.cover(np.minimum(half - np.abs(d), u + .01)), hang.lit(rgb, half * .9 * np.sqrt(1 - v ** 2), .7, 30, .34), .022)
        hang.dome(float(lace[-1][0]), long - .06, .052, .040, s.trim, .5, 26, metal=True)


# --------------------------------------------------------------------------
# The Reachmen
# --------------------------------------------------------------------------

def spiral(cx, cy, r, a0, turns, way=1, n=60):
    t = np.linspace(0, 1, n)
    return [(cx + r * (1 - .86 * q) * math.cos(a0 + way * turns * 2 * math.pi * q), cy + r * (1 - .86 * q) * math.sin(a0 + way * turns * 2 * math.pi * q)) for q in t]


def motif_reachmen(d, cx, cy, r, T):
    """Three spirals running into one another, as cut on old stones."""
    w = width(r * .115)
    for i in range(3):
        a = -math.pi / 2 + i * 2 * math.pi / 3
        x, y = cx + r * .50 * math.cos(a), cy + r * .50 * math.sin(a)
        d.line(spiral(x, y, r * .43, a + math.pi * .80, 1.55), fill=T.ink if i else T.accent, width=w, joint="curve")
        d.line([(cx, cy), spiral(x, y, r * .43, a + math.pi * .80, 1.55)[0]], fill=T.ink if i else T.accent, width=w)
    disc(d, cx, cy, r * .11, T.ink)


def tile_reachmen(d, w, h, T, n):
    """Spirals carved in a row."""
    way = 1 if n % 2 else -1
    y = h * (.50 + .03 * way)
    d.line([(0, h * .52), (w * .16, h * .52)] + spiral(w * .52, y, h * .36, math.pi, 1.5, way), fill=T.accent if n % 2 else T.ink, width=width(h * .115), joint="curve")
    d.line([(w * .52 + h * .36, y), (w, h * .52)], fill=T.accent if n % 2 else T.ink, width=width(h * .115))


def compass_reachmen(d, cx, cy, r, T, font):
    """A stone circle seen from above, the sun's spiral in the middle."""
    full, r = r, r * .92
    disc(d, cx, cy, r * .52, None, mix(T.ink, T.paper, .35), r * .012)
    for i in range(16):
        a, big = i / 16, i % 4 == 0
        x, y = polar(cx, cy, r * .63, a)
        long, wide = (.115, .050) if big else (.060 + .012 * (i % 3), .042)
        ux, uy = polar(0, 0, 1, a)
        pts = []
        for q in np.linspace(0, 2 * math.pi, 14):                # rough stones, no two alike
            k = 1 + .13 * math.sin(q * 3 + i * 1.7) + .08 * math.sin(q * 5 + i)
            u, v = math.cos(q) * r * long * k, math.sin(q) * r * wide * k
            pts.append((x + ux * u - uy * v, y + uy * u + ux * v))
        d.polygon(pts, fill=T.accent if i == 0 else mix(T.second, T.paper, .25) if big else mix(T.ink, T.paper, .45), outline=T.ink)
        d.line(pts + pts[:2], fill=T.ink, width=width(r * .013), joint="curve")
    for i in range(4):
        d.polygon([polar(cx, cy, r * .47, i / 4), polar(cx, cy, r * .22, i / 4 - .06), polar(cx, cy, r * .22, i / 4 + .06)],
                  fill=T.accent if i == 0 else T.ink)
    disc(d, cx, cy, r * .25, T.paper, T.ink, r * .020)
    d.line(spiral(cx, cy, r * .20, 0, 2.3), fill=T.ink, width=width(r * .030), joint="curve")
    north(d, cx, cy, full, T, font, .17, at=1.0)


def feathers(hang, s):
    """Hill birds' feathers, knotted in with grass."""
    t = np.linspace(0, 1, 26)
    for x, long, size, sway in ((-.34, .98, .46, -.05), (.30, 1.02, .44, .07), (-.02, 1.10, .60, .03)):
        cord = np.stack([x * (.5 + .5 * t) + sway * np.sin(t * math.pi), .25 + (long - .25) * t], 1)
        feather(hang, cord[-1] + [0, -.03], size)
        hang.cord(cord, .034, s.tail, s.trim, .9, .08)
        hang.dome(float(cord[-1][0]), long - .02, .046, .038, (168, 120, 62), .5, 24, (90, 54, 28))


# --------------------------------------------------------------------------
# Dragonstar: Redguard nobles who keep the old crown
# --------------------------------------------------------------------------

def motif_dragonstar(d, cx, cy, r, T):
    """A crown of five points."""
    P = lambda q: [(cx + x * r, cy + y * r) for x, y in q]
    d.polygon(P([(-.66, .46), (-.90, -.40), (-.52, -.02), (-.40, -.62), (-.14, -.08), (0, -.84), (.14, -.08), (.40, -.62), (.52, -.02), (.90, -.40), (.66, .46)]), fill=T.ink)
    d.polygon(P([(-.70, .54), (.70, .54), (.66, .78), (-.66, .78)]), fill=T.accent)
    d.line(P([(-.70, .54), (.70, .54), (.66, .78), (-.66, .78), (-.70, .54), (.70, .54)]), fill=T.ink, width=width(r * .06))
    for x, y in ((-.90, -.46), (-.40, -.70), (0, -.92), (.40, -.70), (.90, -.46)):
        disc(d, cx + x * r, cy + y * r, r * .085, T.accent, T.ink, r * .03)
    for x in (-.36, 0, .36):
        q = r * .10
        a, b = cx + x * r, cy + r * .24
        d.polygon([(a, b - q * 1.3), (a + q, b), (a, b + q * 1.3), (a - q, b)], fill=T.paper)


def tile_dragonstar(d, w, h, T, n):
    """A lattice of stars and crosses."""
    c, m = (w * .5, h * .51), h * .40
    pts = []
    for i in range(16):
        a, q = i / 16, m if i % 2 == 0 else m * .60
        pts.append((c[0] + q * math.sin(2 * math.pi * a), c[1] - q * math.cos(2 * math.pi * a)))
    k = width(h * .07)
    for x0, x1 in ((0, c[0] - m), (c[0] + m, w)):
        d.line([(x0, h * .51), (x1, h * .51)], fill=T.ink, width=k)
    d.polygon(pts, fill=T.accent if n % 2 else T.second)
    d.line(pts + pts[:2], fill=T.ink, width=k, joint="curve")
    disc(d, *c, m * .28, T.paper, T.ink, k * .8)
    for x in (0, w):
        q = h * .15
        d.polygon([(x, h * .51 - q), (x + q, h * .51), (x, h * .51 + q), (x - q, h * .51)], fill=T.ink)


def compass_dragonstar(d, cx, cy, r, T, font):
    """A rosette of tilework."""
    full, r = r, r * .92
    pale = mix(T.paper, (255, 255, 255), .2)
    disc(d, cx, cy, r * .72, T.second, T.ink, r * .020)
    ring = lambda k0, k1, n, turn=0: [polar(cx, cy, r * (k0 if i % 2 == 0 else k1), turn + i / (2 * n)) for i in range(2 * n)]
    for pts, fill in ((ring(.71, .56, 16), pale), (ring(.56, .44, 16, 1 / 32), T.accent), (ring(.47, .34, 8), pale)):
        d.polygon(pts, fill=fill)
        d.line(pts + pts[:2], fill=T.ink, width=width(r * .013), joint="curve")
    for i in range(16):
        disc(d, *polar(cx, cy, r * .655, (i + .5) / 16), r * .018, T.paper, T.ink, r * .006)
    star(d, cx, cy, 8, r * .33, r * .12, .0625, T.second, pale, T.ink, r * .007)
    star(d, cx, cy, 4, r * .54, r * .10, 0, T.ink, pale, T.ink, r * .009)
    d.polygon([(cx, cy), polar(cx, cy, r * .54, 0), polar(cx, cy, r * .10, -.125)], fill=T.accent, outline=T.ink)
    disc(d, cx, cy, r * .075, T.accent, T.ink, r * .014)
    d.polygon([polar(cx, cy, r * .84, 0), polar(cx, cy, r * .73, -.028), polar(cx, cy, r * .73, .028)], fill=T.accent, outline=T.ink)
    north(d, cx, cy, full, T, font, .16, at=1.0)


def silks(hang, s):
    """Two long silks with tasselled ends."""
    gold = np.array(s.trim, np.float32) / 255

    def woven(rgb, height, u, v, along, d):
        on = np.exp(-((np.abs(v) - .80) / .07) ** 4)
        zig = np.abs(((along * 9) % 1) - .5) * 2
        on = np.maximum(on, np.clip((.16 - np.abs(np.abs(v) - zig * .50)) * 7, 0, 1) * (u > .5))
        return rgb * (1 - on[..., None]) + gold * on[..., None], height + .008 * on

    t = np.linspace(0, 1, 30)
    for side, long, k in ((-1, 1.30, .88), (1, 1.42, 1.05)):
        line = np.stack([side * (.13 + .22 * t) + .03 * np.sin(t * 5), .25 + (long - .25) * t], 1)
        lean = float(line[-1][0] - line[-4][0]) * .5
        for dx in (-.10, 0, .10):
            hang.skirt(float(line[-1][0]) + dx, long - .02, lean, .026, .052, .24, s.trim, (150, 104, 44), 60)
        hang.band(line, .165, "straight", tuple(v * k for v in s.tail), "silk", woven, .9)


for t in (
    Theme("reach", "Kingdom of the Reach", (220, 213, 196), (36, 38, 44), (52, 80, 108), (156, 118, 62), (126, 150, 160),
          dict(caps=("CaesarDressing", .92), head=("CaesarDressing", .86), text=("Neuton", 1.10), italic=("Balthazar", 1)),
          ("laid", "parchment", "hide"), ("worn", "torn", "burnt"), ("quarters", "letter", "roll"),
          dict(rust=3, tide=3, grease=2, foxing=1), "ripples", "square", "thick", border="double",
          wash=(.75, -1.0, 3.0), clouds=1.0, burn=.6, motif=motif_reach, tile=tile_reach, compass=compass_reach, pitch=1.9),
    Theme("nord", "Nord clans", (214, 196, 166), (44, 33, 27), (142, 64, 24), (86, 96, 84), (130, 150, 150),
          dict(caps=("MetalMania", 1.0), head=("MetalMania", .94), text=("Grenze", 1.02), italic=("Esteban", .96)),
          ("hide", "parchment", "weave"), ("torn", "hide", "burnt"), ("roll", "crumple", "letter"),
          dict(grease=4, soot=2, tide=2, scorch=1), "lines", "shield", "thick",
          wash=(.9, .5, 7.0), clouds=1.4, burn=1.0, motif=motif_nord, tile=tile_nord, compass=compass_nord, pitch=1.2),
    Theme("reachmen", "Reachmen", (204, 184, 146), (48, 38, 26), (82, 98, 40), (140, 74, 40), (128, 148, 134),
          dict(caps=("IrishGrover", .88), head=("IrishGrover", .82), text=("Ruluko", 1.0), italic=("Underdog", .94)),
          ("hide", "parchment", "fungal"), ("hide", "torn"), ("none", "roll", "crumple"),
          dict(mould=3, soot=3, tide=2, grease=2), "ripples", "daub", "wavy", border="stitch",
          wash=(.9, .5, 8.0), clouds=1.7, burn=.7, motif=motif_reachmen, tile=tile_reachmen, compass=compass_reachmen, pitch=1.35),
    Theme("dragonstar", "Republic of Dragonstar", (237, 219, 184), (50, 30, 34), (172, 62, 28), (28, 102, 104), (120, 164, 162),
          dict(caps=("Amita", .84), head=("Amita", .78), text=("ElMessiri", .90), italic=("ArefRuqaa", .96)),
          ("vellum", "weave", "laid"), ("deckle", "worn"), ("letter", "roll", "map"),
          dict(tide=2, foxing=2, grease=1, ring=1), "waves", "coin", "double", border="fine",
          wash=(1.0, 1.5, 10.0), clouds=.8, burn=.5, motif=motif_dragonstar, tile=tile_dragonstar, compass=compass_dragonstar, pitch=1.6),
):
    THEMES[t.name] = t

HANDS.update(reach=("WalterTurncoat", .92, "PatrickHand", 1.0), nord=("PermanentMarker", .82, "CaveatBrush", 1.0),
             reachmen=("SedgwickAve", 1.0, "Pangolin", .94), dragonstar=("Marhey", .90, "Neucha", 1.06))

SECTIONS.update({name: tuple(tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for c in colours.split()) for name, colours in dict(
    reach="2c5478 8a5a14 8c2a2a 3a6c40 6a4690 0e6e76 a0502a 42444a",
    nord="96400f 38603e 2c5a8c 8e2632 6c4488 6e6414 1a6c6c 443630",
    reachmen="4c6418 96451c 2c5e84 7a3a7c 8c6a0c 1a6c5e a02e3c 443a2a",
    dragonstar="a43a14 16666a 8a6206 3c4e96 94306a 4a6c1c 6e3e8c 4a3638").items()})

SEALS.update(
    reach=Seal((44, 68, 92), (168, 96, 46), (120, 66, 32), "round", "knot", "furs", 1.72, .8, .90),
    nord=Seal((140, 66, 24), (88, 58, 38), (150, 140, 122), "round", "knot", "claws", 1.76, 1.3, .90),
    reachmen=Seal((88, 100, 44), (142, 124, 70), (96, 88, 46), "lump", "thumbed", "feathers", 1.72, 2.1, .96),
    dragonstar=Seal((182, 74, 30), (24, 104, 106), (216, 172, 88), "starry", "beaded", "silks", 1.72, .6, .84),
)

PAINTS.update(
    reach=((86, 108, 130), (128, 120, 108), (194, 158, 98), (234, 228, 212)),
    nord=((166, 92, 50), (102, 112, 96), (198, 160, 100), (228, 212, 182)),
    reachmen=((112, 126, 70), (160, 98, 62), (200, 164, 96), (220, 202, 164)),
    dragonstar=((50, 124, 126), (188, 88, 54), (222, 180, 98), (246, 232, 200)),
)

SHAPES["starry"] = lambda a: np.array([[(.82 if i % 2 == 0 else .67) * math.sin(math.pi * i / 8), -(.82 if i % 2 == 0 else .67) * math.cos(math.pi * i / 8)]
                                       for i in range(16)])


def knot(sd, q, t):
    """Two strands plaited round the rim."""
    wave, out = np.sin(11 * t), 0
    for side in (-1, 1):
        strand = np.clip(1 - np.abs(sd - .105 - side * .038 * wave) / .026, 0, 1)
        out = np.maximum(out, np.sqrt(strand) * (.030 + .010 * side * np.cos(11 * t) * np.sign(wave)))
    return out + .022 * np.exp(-((sd - .185) / .010) ** 2) + .016 * np.exp(-((sd - .030) / .010) ** 2)


RIMS["knot"] = knot
HANGINGS.update(furs=furs, claws=claws, feathers=feathers, silks=silks)
KEYWORDS[:0] = [("kingdom of the reach", "reach"), ("bear clan", "nord"), ("fire-hand", "nord"), ("companions", "nord"), ("nord", "nord"),
                ("reachm", "reachmen"), ("taliesinn", "reachmen"), ("braign", "reachmen"), ("pachkan", "reachmen"), ("hunnath", "reachmen"),
                ("alovach", "reachmen"), ("dragonstar", "dragonstar"), ("crowns", "dragonstar"), ("redguard", "dragonstar")]
