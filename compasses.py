"""Grand compass roses, for maps that have no key and so have room to show off.

They are engraved like the headers. Each alignment gets a ring, a star and a crest of its
own from GRAND at the end. The rose is 5 units in radius, plus its crest.
"""
import math

import cv2
import numpy as np
from PIL import Image

from cartouche import TAU, Plate, curl, oval, shell, smooth
from headers import beast, horns, lotus, mix, mushroom, rope, rosette, star8, triskele, weave

MID, HALF = 4.18, .50           # the ornamental ring: its middle and half its width
OUT = 6.05                      # half the picture


def at(r, a):
    """A point at an angle in turns, clockwise from north."""
    return np.array([r * math.sin(a * TAU), -r * math.cos(a * TAU)])


def around(n, start=0.0):
    return [(i + start) / n for i in range(n)]


def fields(p):
    box, x, y = p.window(-OUT, -OUT, OUT, OUT, 0)
    return box, np.hypot(x, y), (np.arctan2(x, -y) / TAU) % 1


def band(p, r0, r1, colour, **k):
    """A plain ring."""
    k.setdefault("bevel", .10)
    k.setdefault("relief", .08)
    p.area(oval(r1, r1), colour, holes=[oval(r0, r0)], **k)


def edges(p, colour):
    """Raised mouldings either side of the ornament."""
    for r in (MID - HALF - .04, MID + HALF + .04):
        band(p, r - .085, r + .085, colour, bevel=.07, relief=.07, line=.040)


# --------------------------------------------------------------------------
# Rings
# --------------------------------------------------------------------------

def ground(p, colour, dark=.0):
    band(p, MID - HALF, MID + HALF, mix(colour, p.t.ink, dark), relief=0, hatch=0, wash=.95)


def ring_chequer(p):
    main, second, gold, panel = p.paints
    ground(p, panel)
    for i, a in enumerate(around(32, .5)):
        q = [at(MID - .06, a - 1 / 64), at(MID - .06, a + 1 / 64), at(MID - HALF, a + 1 / 64), at(MID - HALF, a - 1 / 64)]
        if i % 2:
            p.area(q, p.t.ink, relief=0, hatch=0, line=0)
        p.leaf([at(MID + .05, a - .011), at(MID + .24, a), at(MID + .45, a + .011)], .10, main if i % 2 else gold, line=.026)
    edges(p, gold)


def ring_coins(p):
    """Beading and struck coins."""
    main, second, gold, panel = p.paints
    ground(p, main)
    for i, a in enumerate(around(24, .5)):
        x, y = at(MID, a)
        p.ball(x, y, .40, gold if i % 2 else mix(gold, panel, .45), line=.036, hatch=.6)
        p.stroke(oval(.28, .28, n=30) + [x, y], .022)
        p.area(np.array([(-.10, 0), (0, -.10), (.10, 0), (0, .10)]) + [x, y], main, relief=0, line=.024)
    edges(p, gold)
    for a in around(72):
        p.ball(*at(MID + HALF + .16, a), .075, gold, line=.022)


def ring_lames(p):
    """Laced plates, overlapping like a shell."""
    main, second, gold, panel = p.paints
    n = 24
    for i, a in enumerate(around(n)):
        t = np.linspace(a - .62 / n, a + .62 / n, 9)
        tip = [at(MID + HALF + .20 * math.cos((u - a) * n * 2.4), u) for u in t]
        p.area(np.array(tip + [at(MID - HALF, u) for u in t[::-1]]), main if i % 2 else mix(main, p.t.ink, .35), bevel=.16, relief=.14)
        for s in (-.10, .10):
            p.stroke([at(MID - HALF + .10, a + s / n), at(MID + .22, a + s / n)], .062, mix(gold, panel, .25))
        p.stroke([at(MID - .02, a - .2 / n), at(MID + .06, a + .2 / n)], .045)
    band(p, MID - HALF - .14, MID - HALF + .04, gold, bevel=.07, relief=.08)


def ring_vine(p):
    """A stem winding round, with leaves and toadstools."""
    main, second, gold, panel = p.paints
    n = 10
    t = np.linspace(0, 1, 500)
    line = np.array([at(MID + .26 * math.sin(u * TAU * n), u) for u in t])
    box, r, a = fields(p)
    mid = MID + .26 * np.sin(a * TAU * n)
    slope = np.sqrt(1 + (.26 * n * np.cos(a * TAU * n) / MID) ** 2)
    for i in range(2 * n):                                       # tendrils curl into the bends
        s, u = (1 if i % 2 else -1), (i + .5) / (2 * n)
        x, y = at(MID + s * .16, u)
        p.strap(curl(x, y, .27, .06, (u + .25) * TAU, s * 1.3, 36), lambda v: .055 - .025 * v, second, line=.024)
        o = at(MID - s * .22, u)
        p.leaf(smooth([o, at(MID - s * .46, u + .012), at(MID - s * .62, u + .034)], 14), .14, gold if i % 4 < 2 else second, line=.030)
    d = (r - mid) / slope
    p.lay(box, .105 - np.abs(d), .10 * np.sqrt(np.clip(1 - (d / .105) ** 2, 0, 1)), second, line=.034)
    for u in around(4, .5):
        x, y = at(MID, u)
        mushroom(p, x, y + .50, .62, .25 if x > 0 else -.25, main, mix(panel, gold, .3), gold)
    return line


def ring_feathers(p):
    """Overlapping feathers, spread like the sun's rays."""
    main, second, gold, panel = p.paints
    for rank, (n, r0, r1, wide, colour) in enumerate(((40, 3.9, 5.02, .21, gold), (40, 3.75, 4.72, .20, main), (40, 3.6, 4.36, .19, mix(panel, main, .20)))):
        for a in around(n, .5 * (rank % 2)):
            p.leaf([at(r0, a), at((r0 + r1) / 2, a), at(r1, a)], wide, colour, line=.030, hatch=.7)
    band(p, MID - HALF - .16, MID - HALF + .06, gold, bevel=.08, relief=.09)


def ring_rosettes(p):
    main, second, gold, panel = p.paints
    ground(p, main)
    for i, a in enumerate(around(24, .5)):
        x, y = at(MID, a)
        if i % 2:
            rosette(p, x, y, .37, mix(panel, (255, 252, 240), .3), gold, 10)
        else:
            p.area(star8(x, y, .30, .45, a * TAU), second, bevel=.06, relief=.05, line=.030)
            p.ball(x, y, .10, gold, line=.024)
    edges(p, gold)
    for a in around(48):                                         # little steps round the outside
        q = [(-.42, .10), (-.42, .20), (-.22, .20), (-.22, .32), (.22, .32), (.22, .20), (.42, .20), (.42, .10)]
        p.area([at(MID + HALF + v, a + u / 48) for u, v in q], mix(panel, second, .25), bevel=.04, relief=.04, line=.026)


def ring_laurel(p):
    main, second, gold, panel = p.paints
    ground(p, panel)
    green = mix(second, (104, 122, 66), .45)
    for s in (-1, 1):
        for i in range(17):
            a = s * (.485 - .455 * i / 16.5)
            for k in (-1, 1):
                p.leaf([at(MID + k * .03, a), at(MID + k * .24, a - s * .014), at(MID + k * .34, a - s * .036)], .135,
                       green if (i + k) % 3 else mix(green, panel, .35), line=.030)
            if i % 3 == 1:
                p.ball(*at(MID, a - s * .012), .085, main, line=.024)
    edges(p, gold)


def ring_reeds(p):
    """Upright lotus and reed, as round a painted column."""
    main, second, gold, panel = p.paints
    ground(p, panel)
    for i, a in enumerate(around(32, .5)):
        if i % 2:
            p.area([at(MID - HALF, a - .013), at(MID + .30, a - .011), at(MID + HALF, a), at(MID + .30, a + .011), at(MID - HALF, a + .013)], second, bevel=.08, relief=.07, line=.030)
        else:
            for v in (-.017, .017, 0):
                p.leaf([at(MID - HALF + .04, a), at(MID, a + v * .7), at(MID + .46, a + v)], .115, main if v == 0 else gold, line=.028)
    edges(p, gold)


def ring_felt(p):
    """Triangles and ram's horns on felt."""
    main, second, gold, panel = p.paints
    ground(p, main)
    cream = mix(panel, gold, .22)
    for a in around(40):
        p.area([at(MID + HALF, a - .0115), at(MID + HALF, a + .0115), at(MID + .22, a)], cream, relief=0, hatch=0, line=.026)
        p.area([at(MID - HALF, a - .0115), at(MID - HALF, a + .0115), at(MID - .24, a)], gold, relief=0, hatch=0, line=.026)
    for i, a in enumerate(around(20, .5)):
        x, y = at(MID - .02, a)
        c = a * TAU
        for s in (-1, 1):                                        # horns, turned to face outwards
            q = curl(s * .125, -.05, .125, .035, math.pi if s > 0 else 0, s * 1.3, 24)
            q = np.concatenate([[(0, .20)], q])
            p.strap(np.stack([x + q[:, 0] * math.cos(c) - q[:, 1] * math.sin(c), y + q[:, 0] * math.sin(c) + q[:, 1] * math.cos(c)], 1), .035, second if i % 2 else cream, line=.020)
    edges(p, second)
    for a in around(60):                                         # tassels
        p.strap([at(MID + HALF + .12, a), at(MID + HALF + .36, a + .002)], .040, (main, gold, second)[round(a * 60) % 3], line=.024)


def ring_waves(p):
    """Rolling waves inside a rope."""
    main, second, gold, panel = p.paints
    ground(p, mix(main, panel, .72))
    n = 16
    box, r, a = fields(p)
    u = (a * n) % 1
    crest = MID - .34 + .58 * u ** 1.5
    p.lay(box, np.minimum(crest - r, r - MID + HALF), .06, main, line=.036)
    for a0 in around(n):
        x, y = at(MID + .06, a0 + .006)
        p.strap(curl(x, y, .25, .06, (a0 + .55) * TAU, 1.25, 34), lambda v: .085 - .045 * v, main, line=.030)
    band(p, MID - HALF - .125, MID - HALF + .045, gold, bevel=.07, relief=.07, line=.040)
    rope(p, oval(MID + HALF + .10, MID + HALF + .10, n=400), .15, mix(gold, panel, .25), mix(gold, panel, .25))


def ring_rope(p):
    """Two ropes and the pegs of a ship's wheel."""
    main, second, gold, panel = p.paints
    for a in around(8, .5):
        p.strap([at(MID, a), at(MID + 1.05, a)], lambda u: .11 + .06 * np.sin(u * math.pi) ** 2, mix(second, gold, .35))
        p.ball(*at(MID + 1.10, a), .15, gold)
    ground(p, mix(second, gold, .35))
    for a in around(32, .5):
        p.stroke([at(MID - .34, a), at(MID + .34, a)], .030)
        p.ball(*at(MID, a + 1 / 64), .085, gold, line=.026)
    for r in (MID - HALF, MID + HALF):
        rope(p, oval(r, r, n=400), .14, mix(gold, panel, .25), mix(gold, panel, .25))


def ring_wall(p):
    """A town wall of cut stone, its battlements outwards."""
    main, second, gold, panel = p.paints
    stone = mix(panel, main, .16)
    for a in around(32, .5):
        p.area([at(MID + .28, a - .0095), at(MID + .72, a - .0085), at(MID + .72, a + .0085), at(MID + .28, a + .0095)], stone, bevel=.06, relief=.06, line=.038)
    band(p, MID - HALF, MID + .36, stone, relief=.05, hatch=.6)
    for r in (MID - .21, MID + .08):
        p.stroke(np.concatenate([oval(r, r), oval(r, r)[:1]]), .024)
    for k, (r0, r1) in enumerate(((MID - HALF, MID - .21), (MID - .21, MID + .08), (MID + .08, MID + .36))):
        for a in around(36, .5 * (k % 2)):
            p.stroke([at(r0 + .03, a), at(r1 - .03, a)], .022)
    for a in around(4, .5):                                      # round towers
        x, y = at(MID + .06, a)
        for b in around(8):
            p.ball(x + .50 * math.sin(b * TAU), y - .50 * math.cos(b * TAU), .14, stone, line=.034)
        p.ball(x, y, .50, stone, line=.050, hatch=.5)
        p.ball(x, y, .28, main, line=.036)
    band(p, MID - HALF - .13, MID - HALF + .04, gold, bevel=.07, relief=.08)


def ring_plait(p):
    """A three-strand plait without beginning or end."""
    main, second, gold, panel = p.paints
    ground(p, main, .45)
    box, r, a = fields(p)
    n, amp = 18, .27
    f = [amp * np.sin(a * TAU * n + j * TAU / 3) for j in range(3)]
    g = [amp * n / MID * np.cos(a * TAU * n + j * TAU / 3) for j in range(3)]
    colours = mix(panel, gold, .35), gold, mix(second, panel, .45)
    strands = [((r - MID - f[j]) / np.sqrt(1 + g[j] ** 2), .105, colours[j]) for j in range(3)]
    weave(p, box, strands, lambda j, i: (g[j] > g[i]) == (f[j] + f[i] > 0))
    edges(p, gold)


def ring_spirals(p):
    main, second, gold, panel = p.paints
    ground(p, main, .35)
    cream = mix(panel, gold, .35)
    for i, a in enumerate(around(20, .5)):
        x, y = at(MID, a)
        s = 1 if i % 2 else -1
        p.strap(curl(x, y, .37, .07, (a + .25) * TAU - s * .6, s * 1.7, 44), lambda u: .066 - .025 * u, cream if i % 2 else gold, line=.026)
    edges(p, gold)
    for a in around(16, .5):                                     # standing stones about it
        c, k = at(MID + .78, a), .16 + .04 * math.sin(a * 91)
        t = np.linspace(0, TAU, 12, endpoint=False)
        u, v = at(1, a), at(1, a + .25)
        p.area(np.array([c + u * math.cos(q) * (.20 + .05 * math.sin(q * 2 + a * 60)) + v * math.sin(q) * k for q in t]), mix(panel, second, .30), bevel=.08, relief=.09, line=.040)


def ring_tiles(p):
    main, second, gold, panel = p.paints
    ground(p, second)
    pale = mix(panel, (255, 250, 238), .35)
    n = 24
    for i, a in enumerate(around(n, .5)):
        p.area(star8(*at(MID, a), .47, .72, a * TAU), main if i % 2 else pale, bevel=.05, relief=.05, line=.034, hatch=.5)
        p.area(star8(*at(MID, a), .24, .70, a * TAU + TAU / 32), pale if i % 2 else second, relief=0, hatch=0, line=.026)
        p.ball(*at(MID, a), .075, gold, line=.022)
    edges(p, gold)
    for a in around(32):                                         # lobes round the outside
        p.ball(*at(MID + HALF + .20, a), .20, main if round(a * 32) % 2 else pale, line=.034, hatch=.5)
    band(p, MID + HALF - .05, MID + HALF + .13, gold, bevel=.07, relief=.08)


# --------------------------------------------------------------------------
# The star
# --------------------------------------------------------------------------

def outline(kind, long, wide):
    """One side of a ray, from the hub (0, 0) out to its point: (along, across)."""
    if kind == "flame":
        t = np.linspace(0, 1, 26)
        return np.stack([t * long, wide * 1.1 * np.sin((.10 + .90 * t) ** .85 * math.pi) ** .85], 1)
    if kind == "leaf":
        t = np.linspace(0, 1, 26)
        return np.stack([t * long, wide * 1.15 * np.sin(t ** .75 * math.pi) ** .9], 1)
    if kind == "spear":
        return np.array([(0, 0), (.10 * long, wide * .55), (.58 * long, wide * .30), (.61 * long, wide * .95), (.70 * long, wide * .98), (long, 0)])
    if kind == "blade":                                          # hollow-sided
        t = np.linspace(0, 1, 16)
        return np.concatenate([[(0, 0)], np.stack([long * (.20 + .80 * t), wide * (1 - t) ** 1.7], 1)])
    return np.array([(0, 0), (.24 * long, wide), (long, 0)])


def rays(p, n, turn, long, wide, dark, light, kind, line=.040):
    """Rays of two halves, one in shade."""
    side = outline(kind, long, wide)
    for a in around(n, turn):
        u, v = at(1, a), at(1, a + .25)
        wave = .16 * wide * np.sin(side[:, 0] / long * 9) if kind == "flame" else 0 * side[:, 0]
        spine = side[:, :1] * u + wave[:, None] * v
        for s, colour in ((-1, light), (1, dark)):
            p.area(np.concatenate([spine + s * side[:, 1:] * v, spine[::-1]]), colour, bevel=.07, relief=.05, line=line, hatch=.7)


def rose(p, kind):
    main, second, gold, panel = p.paints
    pale = mix(panel, (255, 252, 244), .25)
    R = MID - HALF - .16
    p.area(oval(R + .06, R + .06), panel, relief=0, hatch=0, wash=.80, line=0)
    # A scale of degrees.
    band(p, R - .30, R - .10, pale, relief=0, hatch=0, wash=.8, line=.028)
    for i, a in enumerate(around(36)):
        if i % 2:
            t = np.linspace(a, a + 1 / 36, 5)
            p.area([at(R - .29, u) for u in t] + [at(R - .11, u) for u in t[::-1]], p.t.ink, relief=0, hatch=0, line=0)
    for i, a in enumerate(around(180)):
        p.stroke([at(R - .10, a), at(R - (.02 if i % 5 else -.06), a)], .018)
    for r in (R - .44, 1.62, 1.72):
        p.stroke(np.concatenate([oval(r, r), oval(r, r)[:1]]), .026)
    for a in around(32, .5):
        p.stroke([at(1.74, a), at(R - .46, a)], [.030, .010])
    rays(p, 16, .5, 2.72, .15, mix(gold, p.t.ink, .30), mix(gold, panel, .5), "blade" if kind != "leaf" else "leaf", .030)
    for a in around(16, .5):
        p.ball(*at(2.86, a), .070, main, line=.024)
    rays(p, 8, .5, 2.98, .28, mix(second, p.t.ink, .15), mix(second, pale, .72), kind)
    band(p, 1.34, 1.52, gold, bevel=.07, relief=.08)
    rays(p, 4, .5, 3.12, .46, second, pale, kind)
    rays(p, 4, 0, R + .02, .60, main, pale, kind, .048)
    for i, a in enumerate(around(16, .5)):                       # a flower at the heart
        p.leaf([at(.35, a), at(.72, a), at(1.08, a)], .17, gold if i % 2 else mix(main, panel, .25), line=.030)
    p.area(oval(.76, .76), gold, bevel=.16, relief=.15, line=.055)
    p.area(oval(.60, .60), main, bevel=.08, relief=.06, hatch=.5)
    p.device(0, 0, .54, panel)


# --------------------------------------------------------------------------
# What stands at north, and the letters
# --------------------------------------------------------------------------

def crest(p, kind):
    main, second, gold, panel = p.paints
    y = -MID - HALF - .10
    if kind == "lotus":
        lotus(p, 0, y + .06, .98, main, gold)
    elif kind == "horns":
        horns(p, 0, y - .42, .85, gold)
    elif kind == "beasts":
        for s in (-1, 1):
            p.strap(smooth([(s * .15, y + .10), (s * .55, y - .06), (s * .82, y - .30)], 20), lambda u: .17 - .03 * u, main)
            beast(p, s * 1.08, y - .44, .52, s, main, gold, -.05)
        p.area([(-.20, y + .1), (0, y - .84), (.20, y + .1)], gold, bevel=.09, relief=.09)
    elif kind == "triskele":
        triskele(p, 0, y - .42, .78, main, gold)
    elif kind == "blades":                                       # a helmet's crest
        for s in (-1, 1):
            q = np.linspace(0, 1, 24)
            a = np.stack([s * (.10 + .80 * np.sin(q * 1.8)), y + .10 - .92 * q ** 1.3], 1)
            b = np.stack([s * (.22 + .95 * np.sin(q * 1.8) + .12 * np.sin(q * math.pi)), y + .20 - 1.02 * q ** 1.4], 1)
            p.area(np.concatenate([a, [(a[-1] + b[-1]) / 2 + [-s * .06, -.16]], b[::-1]]), gold, bevel=.09, relief=.09)
        p.area([(-.16, y + .1), (0, y - .60), (.16, y + .1)], main, bevel=.08, relief=.08)
    elif kind == "toadstool":
        mushroom(p, 0, y + .30, .80, 0, main, mix(panel, gold, .3), gold)
    elif kind == "lily":
        for s in (-1, 1):
            p.leaf(smooth([(0, y + .05), (s * .30, y - .52), (s * .68, y - .60), (s * .74, y - .28)], 24), .19, gold)
        p.leaf([(0, y + .10), (0, y - .45), (0, y - 1.08)], .27, main)
        p.area(oval(.36, .11) + [0, y - .12], gold, bevel=.05, relief=.06, line=.034)
    else:
        shell(p, 0, y + .02, .98, gold, main)


def letters(p, letter):
    """N, E, S and W on bosses over the ring; `letter(name, size)` gives a mask."""
    main, second, gold, panel = p.paints
    for i, name in enumerate("NESW"):
        x, y = at(MID, i / 4)
        r = .74 if i == 0 else .60
        p.area(oval(r, r) + [x, y], gold, bevel=.13, relief=.13, line=.052)
        p.area(oval(r * .80, r * .80) + [x, y], main if i == 0 else panel, bevel=.06, relief=.05, hatch=.3, wash=.98)
        mask = np.pad(letter(name, int(r * 1.10 * p.q)), 10)
        if i == 0:                                               # a little bolder, being pale on dark
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.022 * p.q)) + 1,) * 2))
        p.raised(mask, x, y, mix(panel, (255, 252, 244), .4) if i == 0 else p.t.ink, relief=0, line=0, wash=1.0, hatch=0)


# alignment: (ring, shape of the rays, crest)
GRAND = dict(plain=(ring_chequer, "straight", "lily"), hlaalu=(ring_coins, "straight", "shell"), redoran=(ring_lames, "spear", "blades"), telvanni=(ring_vine, "leaf", "toadstool"),
             indoril=(ring_feathers, "flame", "lotus"), temple=(ring_rosettes, "flame", "lotus"), imperial=(ring_laurel, "straight", "shell"), dres=(ring_reeds, "blade", "lotus"),
             ashlander=(ring_felt, "spear", "horns"), anvil=(ring_waves, "straight", "shell"), navy=(ring_rope, "straight", "lily"), kvatch=(ring_wall, "spear", "lily"),
             sutch=(ring_wall, "blade", "lily"), reach=(ring_plait, "blade", "beasts"), nord=(ring_plait, "spear", "beasts"), reachmen=(ring_spirals, "leaf", "triskele"),
             dragonstar=(ring_tiles, "blade", "lily"))


def grand_compass(radius, theme, rng, letter):
    """The rose as a picture, `radius` pixels from its middle to the edge of the ring."""
    g = radius / 5
    fine = 2 if g < 50 else 1.5
    p = Plate(-OUT, -OUT, OUT, OUT, g * fine, theme, rng)
    ring, kind, top = GRAND[theme.name]
    crest(p, top)
    ring(p)
    rose(p, kind)
    letters(p, letter)
    side = round(p.w / fine)
    return p.picture(side, side)


def rough_compass(q, letter_at):
    """The same idea from a village hand: `q` is a Quill whose unit is a fifth of the radius."""
    t = np.linspace(0, TAU * 1.04, 120)
    for r, w in ((3.9, .10), (3.45, .06)):
        q.line(np.stack([r * np.cos(t - 1), r * np.sin(t - 1)], 1), w)
    for a in around(32):
        q.line([at(3.48, a), at(3.86, a)], .055)
    for n, turn, long, wide, c in ((4, .5, 2.7, .42, q.t.ink), (4, 0, 3.35, .55, q.t.accent)):
        for a in around(n, turn):
            tip, hub = at(long, a), at(.10, a)
            for s in (-1, 1):
                side = at(.75, a + s * .10) * (wide / .5)
                q.line([hub, side, tip], .085)
            q.line([hub, tip], .06)
            for u in np.linspace(.22, .86, 9):                   # one half filled in with strokes
                q.line([tip * u, tip * u + (at(.75, a + .10) * wide / .5) * (1 - u) * .9], .055, c)
    q.dot(0, 0, .20, q.t.accent)
    for i, name in enumerate("NESW"):
        letter_at(name, *at(4.62, i / 4), 1.35 if i == 0 else .95)


def clip_line(x, y, dx, dy, w, h):
    """How far one can go from (x, y) before leaving a w by h box."""
    far = [((w if dx > 0 else 0) - x) / dx if abs(dx) > 1e-9 else 1e9, ((h if dy > 0 else 0) - y) / dy if abs(dy) > 1e-9 else 1e9]
    return min(far)


def rhumbs(w, h, x, y, start, theme):
    """Faint sailing lines running out from the compass, as on a sea chart."""
    out = np.zeros((h, w, 4), np.float32)
    for i, a in enumerate(around(32)):
        dx, dy = math.sin(a * TAU), -math.cos(a * TAU)
        far = clip_line(x, y, dx, dy, w, h)
        if far <= start:
            continue
        colour, strength = (theme.ink, .34) if i % 8 == 0 else (theme.accent, .30) if i % 4 == 0 else (theme.second, .22) if i % 2 == 0 else (theme.ink, .13)
        m = np.zeros((h, w), np.uint8)
        p, q = ((round((x + dx * v) * 16), round((y + dy * v) * 16)) for v in (start, far))
        cv2.line(m, p, q, 255, max(1, round(min(w, h) / 900)), cv2.LINE_AA, 4)
        m = m.astype(np.float32) / 255 * strength
        better = m > out[..., 3]
        out[better, :3] = np.array(colour, np.float32) / 255
        out[..., 3] = np.maximum(out[..., 3], m)
    return Image.fromarray(np.uint8(out * 255 + .5), "RGBA")
