"""Title ornaments after the building and craft of many peoples, and which of them suit whom.

`cartouche.py` holds the European atlas ornaments and the engraving itself. These follow
the cultures that each part of Tamriel borrows from; POOLS at the end shares them out.
Letters, runes and inscriptions are only suggested: none of the marks mean anything.
"""
import math

import numpy as np

from cartouche import ORNAMENTS, TAU, curl, oval, smooth, volute


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def mix(a, b, k):
    return tuple(u * (1 - k) + v * k for u, v in zip(a, b))


def panel_in(p, a, b, *insets, wash=.60):
    """The ground that the name stands on."""
    p.area(rect(-a, -b, a, b), p.paints[3], relief=0, hatch=0, wash=wash)
    if insets:
        p.lines(rect(-a, -b, a, b), *insets, width=.026)


def stone_of(p, k=.30):
    return mix(p.paints[3], p.paints[0], k)


def weave(p, box, strands, over, **k):
    """Interlace: `strands` are (distance from the middle, half width, colour).

    over(j, i) says where strand j passes over strand i.
    """
    for i, (d, half, colour) in enumerate(strands):
        inside = half - np.abs(d)
        for j, (e, wide, _) in enumerate(strands):
            if j != i:
                inside = np.where(over(j, i), np.minimum(inside, np.abs(e) - wide - .02), inside)
        v = np.clip(d / half, -1, 1)
        # Doubly contoured, with a groove down the middle.
        p.lay(box, inside, .55 * half * np.sqrt(1 - v ** 2) - .22 * half * np.exp(-(v / .22) ** 2), colour, line=k.get("line", .034), hatch=k.get("hatch", .8))


def plait(p, x0, y0, x1, y1, colours, step=1.0, fill=.96):
    """A three-strand plait along the longer side of a box."""
    flat = x1 - x0 >= y1 - y0
    box, x, y = p.window(x0, y0, x1, y1, 0)
    u, v = (x - x0, y - (y0 + y1) / 2) if flat else (y - y0, x - (x0 + x1) / 2)
    L, T = (x1 - x0, y1 - y0) if flat else (y1 - y0, x1 - x0)
    n = max(1, round(L / (step * T * 1.9)))
    k, half = TAU * n / L, T * .115
    amp = T * fill / 2 - half * 1.15
    at = [(amp * np.sin(k * u + f), amp * k * np.cos(k * u + f)) for f in (0, TAU / 3, 2 * TAU / 3)]
    strands = [((v - f) / np.sqrt(1 + g ** 2), half, colours[i % len(colours)]) for i, (f, g) in enumerate(at)]
    weave(p, box, strands, lambda j, i: (at[j][1] > at[i][1]) == (at[j][0] + at[i][0] > 0))


def triskele(p, x, y, r, colour, eye):
    """Three spirals springing from one point."""
    for i in range(3):
        a = -math.pi / 2 + i * TAU / 3
        cx, cy, q = x + r * .52 * math.cos(a), y + r * .52 * math.sin(a), r * .42
        c = curl(cx, cy, q, q * .18, a + math.pi * .78, 1.6, 56)
        p.strap(np.concatenate([[(x, y)], c]), lambda u: r * (.085 - .03 * u), colour, line=.026, hatch=.7)
        p.ball(cx, cy, r * .10, eye, line=.024)


def beast(p, x, y, s, way, colour, eye, turn=0.0):
    """A dragon's head in profile, looking to one side (`way` is 1 or -1)."""
    c, n = math.cos(turn), math.sin(turn)

    def put(q):
        q = np.asarray(q, np.float64) * s
        return np.stack([x + way * (q[:, 0] * c - q[:, 1] * n), y + q[:, 0] * n + q[:, 1] * c], 1)

    p.leaf(put(smooth([(-.10, -.30), (-.55, -.62), (-.95, -.60), (-1.12, -.88)], 24)), .15 * s, colour, line=.034)
    p.strap(put(smooth([(.62, .08), (.95, .10), (1.22, .02), (1.34, .16)], 20)), lambda u: s * (.045 - .02 * u), eye, line=.022)
    p.area(put(np.concatenate([smooth([(-.62, .34), (-.60, -.24), (-.16, -.47), (.22, -.40), (.48, -.24), (.84, -.27), (1.06, -.50)], 50),
                               smooth([(1.24, -.40), (1.18, -.12), (.98, .02), (.44, .04)], 24), smooth([(.46, .10), (.84, .22), (.98, .16), (.94, .34), (.50, .44), (-.10, .36)], 34)])),
           colour, bevel=.14 * s, relief=.15 * s)
    q = put([(.20, -.17)])[0]
    p.ball(q[0], q[1], .135 * s, eye, ry=.085 * s, line=.034)
    p.ball(q[0] + way * .03 * s, q[1], .05 * s, p.t.ink, line=0)
    p.stroke(put(smooth([(-.42, .16), (-.18, .02), (.06, .10)], 16)), .030)


def rosette(p, x, y, r, petals, heart, n=12):
    p.ball(x, y, r, petals, line=.036, hatch=.35)
    for i in range(n):
        a = (i + .5) * TAU / n
        p.stroke([(x + r * .34 * math.cos(a), y + r * .34 * math.sin(a)), (x + r * .93 * math.cos(a), y + r * .93 * math.sin(a))], .026)
    p.ball(x, y, r * .34, heart, line=.030)


def star8(x, y, r, inner=.72, turn=0.0):
    a = np.arange(16) * TAU / 16 + turn - math.pi / 2
    q = np.where(np.arange(16) % 2, r * inner, r)
    return np.stack([x + q * np.cos(a), y + q * np.sin(a)], 1)


def boss(p, x, y, r, ground=None, device=None):
    """A round boss with the alignment's device."""
    main, second, gold, panel = p.paints
    p.area(oval(r, r) + [x, y], gold, bevel=r * .22, relief=r * .20)
    p.area(oval(r * .78, r * .78) + [x, y], ground or main, bevel=.07, relief=.05, hatch=.5)
    p.device(x, y, r * .72, device or panel)


def rope(p, outline, half, colour, other):
    """A twisted rope or torque along the edge of a convex shape."""
    c = np.asarray(outline, np.float64)
    wide = np.concatenate([c, c[:1]])
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(wide, axis=0).T))])
    d = np.gradient(c, axis=0)
    out = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    big, little = c + out * half, c - out * half
    box, inside = p.shape(big, [little])
    _, x, y = p.window(*big.min(0), *big.max(0))
    # How far round each point is: a guess from its bearing, then slid along to the nearest place.
    bearing = np.arctan2(c[:, 1], c[:, 0]) % TAU
    order = np.argsort(bearing)
    s = np.interp(np.arctan2(y, x) % TAU, bearing[order], run[:-1][order], period=TAU)
    tangent = np.gradient(c, axis=0)
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
    for _ in range(6):
        at = lambda v: np.interp(s % run[-1], run, np.append(v, v[0]))
        s = s + .8 * ((x - at(c[:, 0])) * at(tangent[:, 0]) + (y - at(c[:, 1])) * at(tangent[:, 1]))
    s %= run[-1]
    n = max(8, 2 * round(run[-1] / (half * 3.0)))
    across = inside
    _, mid = p.shape(big)
    v = np.clip((mid - half) / half, -1, 1)
    turn = s / run[-1] * n + v * .42
    strand = np.abs((turn % 1) - .5) * 2
    height = half * (.55 * np.sqrt(np.clip(1 - v ** 2, 0, 1)) + .42 * np.sqrt(np.clip(1 - strand ** 2, 0, 1)))
    light = np.array(colour, np.float32), np.array(other, np.float32)
    p.lay(box, across, height, colour, shade=.55 * np.clip((strand - .80) / .20, 0, 1), gap=.10)
    if colour != other:                                          # every other strand in the second colour
        odd = (np.floor(turn) % 2 == 0) & (strand < .86)
        p.lay(box, np.where(odd, np.minimum(across, (.86 - strand) * half * .7), -1), height, tuple(light[1]), line=0, gap=.10)


# --------------------------------------------------------------------------
# Norse: rune stones, stave churches and the ring-chain
# --------------------------------------------------------------------------

STAVES = ([(0, -1, 0, 1), (0, -1, .5, -.4), (0, -.2, .5, .4)], [(0, -1, 0, 1), (0, -.3, .5, .3)], [(0, -1, 0, 1), (-.4, -.5, 0, -1), (0, -1, .4, -.5)],
          [(-.3, -1, -.3, 1), (.3, -1, .3, 1), (-.3, -.3, .3, .3)], [(0, -1, 0, 1), (-.4, -.3, .4, .3)], [(.3, -1, -.3, 0), (-.3, 0, .3, 1)],
          [(-.3, -1, -.3, 1), (-.3, -1, .4, -.5), (.4, -.5, .4, 1)])


def runestone(p, w, h):
    """A serpent coiled round the name, its body cut with staves, as on the stones of Uppland."""
    main, second, gold, panel = p.paints
    a, b, T, P = w * 1.06 + .72, h * 1.12 + .66, .72, 3.6
    t = np.linspace(0, TAU, 240, endpoint=False)
    rough = 1 + .010 * np.sin(t * 5) + .007 * np.sin(t * 11 + 1)
    p.area((oval(a + T + .42, b + T + .80, 3.0) + [0, .40]) * rough[:, None], stone_of(p, .22), bevel=.30, relief=.22, wash=.75)
    p.area(oval(a, b, P), panel, relief=0, hatch=0, wash=.62, line=0)
    ring, hole = oval(a + T, b + T, P), oval(a, b, P)
    p.area(ring, main, holes=[hole], bevel=.16, relief=.12, hatch=.8)
    for at in (.13, T - .13):
        line = oval(a + at, b + at, P)
        p.stroke(np.concatenate([line, line[:1]]), .030)
    mid = oval(a + T / 2, b + T / 2, P, 1200)
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.concatenate([mid, mid[:1]]), axis=0).T))])
    n, cream, y = int(run[-1] / .50), mix(panel, gold, .25), b + T / 2
    for i in range(n):
        k = min(len(mid) - 1, int(np.searchsorted(run, (i + .5) / n * run[-1])))
        q, d = mid[k], mid[(k + 4) % len(mid)] - mid[k - 4]
        if (q[1] > b and abs(q[0]) < 1.55) or (q[1] < -b and abs(q[0]) < .75):
            continue
        u = d / np.hypot(*d)
        out = np.array([u[1], -u[0]])
        for u0, v0, u1, v1 in STAVES[int(p.rng.integers(len(STAVES)))]:
            p.stroke([q + u * u0 * .26 - out * v0 * .185, q + u * u1 * .26 - out * v1 * .185], .058, cream)
    # Below, its tail and neck cross and are held by a clasp.
    p.area(rect(-1.30, b - .03, 1.30, b + T + .03), stone_of(p, .22), relief=0, hatch=0, line=0, wash=1)
    p.strap(smooth([(1.42, y), (.80, y + .04), (.10, y + .42), (-.70, y + .92), (-1.60, y + .98), (-2.05, y + .66), (-1.70, y + .44), (-1.46, y + .66)], 70), lambda u: .34 * (1 - .84 * u) + .02, main)
    p.strap(smooth([(-1.42, y), (-.80, y + .04), (-.10, y + .42), (.55, y + .78), (1.10, y + .82)], 50), lambda u: .35 - .08 * u, main)
    beast(p, 1.52, y + .80, .80, 1, main, gold, -.05)
    box, x, yy = p.window(-.6, y - .3, .6, y + 1.1)
    d = np.hypot(x, yy - y - .42) - .44
    p.lay(box, .11 - np.abs(d), .09 * np.sqrt(np.clip(1 - (d / .11) ** 2, 0, 1)), gold)
    boss(p, 0, -b - T / 2, .60, second)


def shingles(p, x0, x1, y0, y1, lean, colour):
    """A roof of scale-shaped shingles; its ends slope in by `lean` towards the top."""
    outline = [(x0, y1), (x1, y1), (x1 - lean, y0), (x0 + lean, y0)]
    p.area(outline, colour, bevel=.10, relief=.10, hatch=.6)
    rows = max(2, round((y1 - y0) / .27))
    for r in range(rows):
        y = y0 + (y1 - y0) * (r + .62) / rows
        cut = lean * (y1 - y) / (y1 - y0)
        n = max(2, round((x1 - x0 - 2 * cut) / .36))
        xs = np.linspace(x0 + cut, x1 - cut, n + 1)
        for u, v in zip(xs, xs[1:]):
            t = np.linspace(0, math.pi, 9)
            p.stroke(np.stack([(u + v) / 2 - (v - u) / 2 * np.cos(t), y + .13 * np.sin(t)], 1), .036)
            p.stroke([(u, y), (u, y - .13)], .022)


def stave(p, w, h):
    """The tiered, shingled roof of a stave church, with dragons on the ridge."""
    main, second, gold, panel = p.paints
    wood, a, b = mix(second, gold, .30), w + .55, h + .45
    W = a + .72
    panel_in(p, a + .05, b, .14)
    for sx in (-1, 1):                                           # carved door posts
        x = sx * (a + .36)
        p.area(rect(x - .36, -b, x + .36, b + .10), wood, bevel=.08, relief=.08, hatch=.6)
        plait(p, x - .27, -b + .10, x + .27, b, (mix(panel, gold, .3), gold), 1.0)
    p.area(rect(-W - .16, b + .02, W + .16, b + .30), wood, bevel=.08, relief=.08)
    y = -b
    p.area(rect(-W - .05, y - .20, W + .05, y + .02), wood, bevel=.07, relief=.07)
    for sx in (-1, 1):                                           # the ridge's dragons go behind its boards
        top, x = y - 2.42, sx * (W - 1.05)
        p.strap(smooth([(x - sx * .4, top + .12), (x + sx * .25, top + .02), (x + sx * .55, top - .30), (x + sx * .66, top - .62)], 30), lambda u: .20 - .05 * u, main)
        beast(p, x + sx * .92, top - .80, .56, sx, main, gold, -.12)
        x = sx * (W + .02)
        p.strap(smooth([(x - sx * .3, y - .24), (x + sx * .30, y - .30), (x + sx * .56, y - .62)], 24), lambda u: .15 - .04 * u, main)
        beast(p, x + sx * .74, y - .76, .42, sx, main, gold, -.12)
    shingles(p, -W - .28, W + .28, y - 1.14, y - .18, .52, main)
    p.area(rect(-W + .55, y - 1.44, W - .55, y - 1.12), wood, bevel=.05, relief=.05)
    for x in np.linspace(-W + .85, W - .85, max(3, round(W * 1.7))):
        p.stroke([(x, y - 1.40), (x, y - 1.16)], .10)            # the row of little openings
    shingles(p, -W + .28, W - .28, y - 2.34, y - 1.42, .55, main)
    p.area(rect(-W + .80, y - 2.52, W - .80, y - 2.32), wood, bevel=.07, relief=.08)
    # A gabled dormer with the device.
    g = [(-1.02, y - 1.34), (0, y - 2.86), (1.02, y - 1.34)]
    p.area(g, panel, relief=0, hatch=.3)
    for sx in (-1, 1):
        p.strap([(sx * 1.22, y - 1.18), (0, y - 2.98)], .13, wood)
    p.strap([(-.10, y - 2.72), (.10, y - 3.26)], .075, wood)
    p.strap([(.10, y - 2.72), (-.10, y - 3.26)], .075, wood)
    boss(p, 0, y - 1.86, .43)


def ringchain(p, w, h):
    """Chains of linked rings over and under the name, held in the jaws of beasts."""
    main, second, gold, panel = p.paints
    r = .44
    for sy in (-1, 1):
        y, X = sy * (h + .86), w + .15
        n = max(3, round((2 * X - 2 * r) / (r * 1.32)) + 1)
        xs = np.linspace(-X + r, X - r, n)
        for sx in (-1, 1):
            p.strap([(sx * (X - .25), y), (sx * (X + .30), y)], .20, main)
        box, x, yy = p.window(-X, y - r - .1, X, y + r + .1)
        rings = [np.hypot(x - c, yy - y) - (r - .10) for c in xs]
        wide = .10
        for i, d in enumerate(rings):                            # each over its neighbour above, under it below
            inside = wide - np.abs(d)
            for j, up in ((i - 1, False), (i + 1, True)):
                if 0 <= j < n:
                    inside = np.where((yy < y) == up, np.minimum(inside, np.abs(rings[j]) - wide - .02), inside)
            p.lay(box, inside, .07 * np.sqrt(np.clip(1 - (d / wide) ** 2, 0, 1)), main if i % 2 else second, line=.034)
        for u, v in zip(xs, xs[1:]):                             # lozenges and bars across the links
            c = (u + v) / 2
            p.area([(c - .15, y), (c, y - .23), (c + .15, y), (c, y + .23)], gold, bevel=.07, relief=.07, line=.036)
        for sx in (-1, 1):
            beast(p, sx * (X + .62), y, .66, sx, main, gold)


# --------------------------------------------------------------------------
# Celtic: painted gospel pages, torcs
# --------------------------------------------------------------------------

def knotwork(p, w, h):
    """A plaited border with spirals at its corners, like a page of an old gospel book."""
    main, second, gold, panel = p.paints
    a, b, T = w + .52, h + .42, .92
    p.area(rect(-a - T - .14, -b - T - .14, a + T + .14, b + T + .14), gold, bevel=.09, relief=.09)
    p.area(rect(-a - T, -b - T, a + T, b + T), mix(main, p.t.ink, .45), relief=0, hatch=0, wash=1.0)
    cream = mix(panel, gold, .35)
    strands = (cream, gold, mix(second, panel, .45))
    for s in (-1, 1):
        plait(p, -a - .02, s * (b + T / 2) - T / 2 + .06, a + .02, s * (b + T / 2) + T / 2 - .06, strands)
        plait(p, s * (a + T / 2) - T / 2 + .06, -b - .02, s * (a + T / 2) + T / 2 - .06, b + .02, strands)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y, k = sx * (a + T / 2), sy * (b + T / 2), T / 2 + .20
            p.area(rect(x - k, y - k, x + k, y + k), gold, bevel=.08, relief=.09)
            p.area(rect(x - k + .10, y - k + .10, x + k - .10, y + k - .10), mix(second, p.t.ink, .25), relief=0, hatch=0, wash=1.0)
            triskele(p, x, y, k * .86, cream, gold)
    p.area(rect(-a - .10, -b - .10, a + .10, b + .10), gold, bevel=.07, relief=.08)
    p.area(rect(-a, -b, a, b), panel, relief=0, hatch=0, wash=.65)
    for x in np.arange(-a + .16, a - .10, .17):                  # a row of red dots, as round the initials
        for y in (-b + .14, b - .14):
            p.ball(x, y, .030, main, line=0)


def torc(p, w, h):
    """A twisted neck ring, open at the top between two terminals."""
    main, second, gold, panel = p.paints
    a, b = w * 1.10 + 1.02, h * 1.16 + .88
    p.area(oval(a, b, 2.6), panel, relief=0, hatch=0, wash=.45, line=0)
    rope(p, oval(a, b, 2.6, 400), .30, gold, mix(main, gold, .25))
    gap = 1.20
    p.area(rect(-gap, -b - .45, gap, -b + .36), panel, relief=0, hatch=0, line=0, wash=.9)
    triskele(p, 0, -b - .10, .84, main, gold)
    for sx in (-1, 1):
        p.ball(sx * (gap + .12), -b, .52, gold, line=.055)
        p.area(oval(.33, .33) + [sx * (gap + .12), -b], main, bevel=.08, relief=.06, hatch=.5)
        p.stroke(curl(sx * (gap + .12), -b, .25, .05, 0, sx * 1.6, 40), .042, mix(panel, gold, .3))
        for k in range(3):
            p.strap([(sx * (gap + .66 + .15 * k), -b - .37), (sx * (gap + .66 + .15 * k), -b + .37)], .070, second if k == 1 else gold, line=.030)
    boss(p, 0, b, .46)


# --------------------------------------------------------------------------
# Moorish: arcades, tiles, illuminated headings
# --------------------------------------------------------------------------

def merlons(p, x0, x1, y, size, colour, steps=3):
    """Stepped battlements standing on the line y."""
    n = max(2, round((x1 - x0) / (size * 1.18)))
    for i in range(n):
        c, half = x0 + (i + .5) * (x1 - x0) / n, size * .48
        pts = []
        for k in range(steps):
            pts += [(c - half * (1 - k / steps), y - size * k / steps), (c - half * (1 - k / steps), y - size * (k + 1) / steps)]
        p.area(pts + [(2 * c - x, v) for x, v in pts[::-1]], colour, bevel=.05, relief=.05, line=.036)


def tiles(p, x0, x1, y, r, ground, colours):
    """A strip of star-and-cross tilework."""
    p.area(rect(x0, y - r - .05, x1, y + r + .05), ground, relief=0, hatch=0, wash=.95)
    n = max(2, round((x1 - x0) / (2 * r)))
    for i in range(n):
        x = x0 + (i + .5) * (x1 - x0) / n
        p.area(star8(x, y, r * .97, .74), colours[i % len(colours)], bevel=.05, relief=.04, line=.030, hatch=.5)
        p.area(star8(x, y, r * .46, .70, TAU / 32), colours[(i + 1) % len(colours)], relief=0, hatch=0, line=.024)


def horseshoe(p, w, h):
    """An arcade of horseshoe arches with stones of two colours, in a tiled frame."""
    main, second, gold, panel = p.paints
    a, b = w + .50, h + .42
    pale, W = mix(panel, (255, 250, 238), .35), a + .82
    tall, y0 = 1.62, -b - .10
    p.area(rect(-W, y0 - tall - .30, W, b + .50), stone_of(p, .16), bevel=.08, relief=.08, hatch=.6)
    merlons(p, -W, W, y0 - tall - .52, .50, pale)
    p.area(rect(-W - .12, y0 - tall - .54, W + .12, y0 - tall - .28), gold, bevel=.07, relief=.08)
    n = max(3, 2 * round((2 * a + .5) / 3.1) + 1)                # an odd number, so one is in the middle
    step = (2 * a + .5) / n
    for i in range(n):
        x, R = (i - (n - 1) / 2) * step, min(step * .47, .74)
        cy, r = y0 - tall + R + .02, R * .62
        t = np.linspace(-.24 * math.pi, 1.24 * math.pi, 60)
        arc = lambda q: np.stack([x + q * np.cos(t), cy - q * np.sin(t)], 1)
        p.area(np.concatenate([arc(r), [(x - r * .74, y0 - .12), (x + r * .74, y0 - .12)]]), mix(second, p.t.ink, .30), relief=0, hatch=.2, wash=.95)
        m = 11
        for k in range(m):                                       # the wedge-shaped stones
            t0, t1 = (-.24 + 1.48 * k / m) * math.pi, (-.24 + 1.48 * (k + 1) / m) * math.pi
            q = np.linspace(t0, t1, 5)
            p.area(np.concatenate([np.stack([x + r * np.cos(q), cy - r * np.sin(q)], 1), np.stack([x + R * np.cos(q[::-1]), cy - R * np.sin(q[::-1])], 1)]),
                   main if k % 2 == 0 else pale, relief=.03, bevel=.05, line=.030, hatch=.5)
        for sx in (-1, 1):                                       # slender columns
            c = x + sx * step / 2 if step < 1.7 else x + sx * R * .95
            p.strap([(c, cy + R * .72), (c, y0 - .14)], .085, pale, line=.032)
            p.area(rect(c - .17, cy + R * .60, c + .17, cy + R * .76), gold, bevel=.04, relief=.05, line=.030)
        if i == n // 2:
            p.device(x, cy + .02, r * .66, gold)
    for sx in (-1, 1):
        for k in range(max(2, round(2 * b / .62))):              # tiles up the sides
            m = max(2, round(2 * b / .62))
            y = -b + (k + .5) * 2 * b / m
            p.area(star8(sx * (a + .44), y, .29, .74), (main, second)[k % 2], bevel=.05, relief=.04, line=.030, hatch=.5)
            p.ball(sx * (a + .44), y, .09, gold, line=.024)
    p.area(rect(-a - .12, y0 - .02, a + .12, b + .12), gold, bevel=.06, relief=.07)
    panel_in(p, a, b, .12, .19, wash=.72)
    p.area(rect(-W - .12, b + .44, W + .12, b + .66), gold, bevel=.07, relief=.08)


def sura(p, w, h):
    """An illuminated heading: a gilded band with a palmette at either margin."""
    main, second, gold, panel = p.paints
    a, b, T = w + 1.05, h + .46, .56
    cream = mix(panel, gold, .30)
    for sx in (-1, 1):                                           # the palmettes, on their stalks
        x = sx * (a + T + .95)
        p.strap([(sx * (a + T), 0), (x, 0)], .10, gold)
        t = np.linspace(0, TAU, 200, endpoint=False)
        lobed = np.stack([np.cos(t) * .82, np.sin(t) * 1.12], 1) * (1 + .075 * np.abs(np.sin(t * 5)))[:, None]
        p.area(lobed + [x, 0], gold, bevel=.12, relief=.12)
        p.area(lobed * .76 + [x, 0], second, relief=0, hatch=0, wash=.95, line=.034)
        for k in range(5):
            v = (k - 2) * .52
            p.leaf(smooth([(x - sx * .34, 0), (x + sx * .04, .30 * math.sin(v)), (x + sx * .50 * math.cos(v), .74 * math.sin(v))], 16), .115, cream if k % 2 else mix(main, panel, .3), line=.028)
        p.ball(x - sx * .32, 0, .12, gold)
        for sy in (-1, 1):                                       # fine blue finials
            p.stroke([(x, sy * 1.18), (x, sy * 1.50)], [.045, .015], second)
            p.ball(x, sy * 1.36, .055, main, line=.02)
    p.area(rect(-a - T - .10, -b - T - .10, a + T + .10, b + T + .10), gold, bevel=.08, relief=.08)
    for sy in (-1, 1):
        tiles(p, -a - T, a + T, sy * (b + T / 2), T / 2 - .05, mix(second, p.t.ink, .15), (gold, mix(main, panel, .15)))
    for sx in (-1, 1):
        p.area(rect(sx * (a + T / 2) - T / 2, -b, sx * (a + T / 2) + T / 2, b), mix(second, p.t.ink, .15), relief=0, hatch=0, wash=.95)
        m = max(2, round(2 * b / .50))
        for k in range(m):
            p.area(star8(sx * (a + T / 2), -b + (k + .5) * 2 * b / m, .22, .74), (gold, mix(main, panel, .15))[k % 2], bevel=.05, relief=.04, line=.028)
    p.area(rect(-a, -b, a, b), main, relief=0, hatch=0, wash=.92)
    for sx in (-1, 1):                                           # leafwork in the corners
        for sy in (-1, 1):
            c = curl(sx * (a - .36), sy * (b - .34), .27, .06, 0 if sx > 0 else math.pi, sx * sy * 1.4, 40)
            p.strap(c, lambda u: .058 - .02 * u, cream, line=.022, hatch=.5)
    q = np.array([(a - .12, 0), (a - .34, .16), (a - .40, b * .52), (a - .72, b * .60), (a - .84, b - .10)])   # a cloud-ended field
    right = np.concatenate([q[::-1] * [1, -1], q[1:]])
    p.area(np.concatenate([right, right[::-1] * [-1, 1]]), panel, bevel=.06, relief=.04, hatch=.3, wash=.86)


# --------------------------------------------------------------------------
# Mesopotamia: stepped temples, winged suns
# --------------------------------------------------------------------------

def ziggurat(p, w, h):
    """A stepped temple of brick, with rosettes and battlements."""
    main, second, gold, panel = p.paints
    brick, a, b = stone_of(p, .30), w + .50, h + .42
    W = a + .86
    p.area(rect(-W, -b - .62, W, b + .34), brick, bevel=.06, relief=.05, hatch=.7)
    for sx in (-1, 1):                                           # buttresses and niches
        for k in range(2):
            x = sx * (a + .26 + .36 * k)
            p.area(rect(x - .12, -b + .08, x + .12, b + .16), mix(brick, p.t.ink, .45) if k else mix(main, p.t.ink, .1), bevel=.04, relief=-.05, line=.034, hatch=.5)
    y, half = -b - .62, W
    p.area(rect(-W + .10, -b - .56, W - .10, -b - .06), main, relief=0, hatch=0, wash=.95)
    n = max(4, 2 * round(W / .62))
    for i in range(n):                                           # glazed bricks with rosettes
        rosette(p, (i - (n - 1) / 2) * (2 * W - .3) / n, -b - .31, .20, mix(panel, (255, 252, 240), .3), gold, 8)
    tiers = 3
    for k in range(tiers):
        inner = max(1.10, W * (.76 - .24 * k)) if k < tiers - 1 else .98
        for sx in (-1, 1):
            if half - inner > .30:
                x0, x1 = sorted((sx * inner, sx * half))
                merlons(p, x0, x1, y, .30, mix(brick, panel, .4))
        tall = (.62, .60, 1.14)[k]
        p.area(rect(-inner, y - tall, inner, y + .02), mix(brick, main, .10 * k), bevel=.06, relief=.05, hatch=.7)
        if k < tiers - 1:
            m = max(3, 2 * round(inner / .52) + 1)
            for i in range(m):
                x = (i - (m - 1) / 2) * 2 * inner / m
                p.area(rect(x - .09, y - tall + .14, x + .09, y - .02), mix(second, p.t.ink, .35), relief=0, line=.030, hatch=0)
        half, y = inner, y - tall
    boss(p, 0, y + .57, .44)
    merlons(p, -half, half, y, .34, gold)
    p.area(rect(-a - .08, -b - .04, a + .08, b + .08), gold, bevel=.06, relief=.07)
    panel_in(p, a, b, .13, wash=.70)
    p.area(rect(-W - .26, b + .30, W + .26, b + .58), brick, bevel=.07, relief=.08)


def winged(p, w, h):
    """A winged sun above the name, and a band of rosettes below."""
    main, second, gold, panel = p.paints
    y, span = -h - 1.10, w + 1.15
    for sx in (-1, 1):
        # Three ranks of feathers, the longest laid down first.
        for rank, (reach, drop, wide, colour) in enumerate(((span, .52, .135, second), (span * .70, .36, .120, mix(panel, gold, .35)), (span * .42, .22, .105, main))):
            n = max(6, round(reach / .30))
            for i in range(n, 0, -1):
                q = i / n
                x = sx * (.45 + (reach - .45) * q)
                top = y - .34 + .10 * math.sin(q * math.pi) - .16 * q ** 2 + .10 * rank
                long = drop * (1.55 - .30 * q)
                pts = smooth([(x - sx * .34, top), (x - sx * .06, top + long * .35), (x + sx * (.10 + .30 * q), top + long)], 14)
                p.leaf(pts, wide * 1.12, colour if i % 4 else gold, line=.032, hatch=.8)
        t = np.linspace(0, 1, 40)
        p.strap(np.stack([sx * (.40 + (span - .40) * t), y - .42 + .10 * np.sin(t * math.pi) - .16 * t ** 2], 1), lambda u: .15 - .09 * u, gold)
        volute(p, sx * .86, y + .62, .24, -math.pi / 2, sx * 1.3, main, eye=gold)
    p.area(oval(.86, .86) + [0, y], gold, bevel=.16, relief=.16, line=.060)
    for i in range(16):
        c = i * TAU / 16
        p.stroke([(.60 * math.cos(c), y + .60 * math.sin(c)), (.76 * math.cos(c), y + .76 * math.sin(c))], .035)
    p.area(oval(.58, .58) + [0, y], main, bevel=.07, relief=.05, hatch=.5)
    p.device(0, y, .52, panel)
    y, X = h + .84, w + .35
    p.area(rect(-X, y - .34, X, y + .34), main, relief=0, hatch=0, wash=.92)
    for s in (-1, 1):
        p.area(rect(-X - .10, y + s * .36 - .06, X + .10, y + s * .36 + .06), gold, bevel=.05, relief=.05, line=.036)
    n = max(5, 2 * round(X / .66) + 1)
    for i in range(n):
        rosette(p, (i - (n - 1) / 2) * 2 * X / n, y, .245, mix(panel, (255, 252, 240), .3), gold if i % 2 else second, 10)


# --------------------------------------------------------------------------
# India: the gateway of a shrine
# --------------------------------------------------------------------------

def lotus(p, x, y, r, colour, back):
    """An open lotus seen from the side."""
    for a, long, c in ((-1.30, .86, back), (1.30, .86, back), (-.88, .98, colour), (.88, .98, colour), (-.42, 1.05, back), (.42, 1.05, back), (0, 1.12, colour)):
        q = np.linspace(0, 1, 14)
        p.leaf(np.stack([x + r * long * q * np.sin(a * (.62 + .38 * q)), y - r * long * q * np.cos(a * (.62 + .38 * q))], 1), r * .27, c, line=.034)
    p.area(oval(r * .52, r * .17) + [x, y + r * .06], colour, bevel=.07, relief=.06)


def torana(p, w, h):
    """The gateway of a shrine: bowed beams with rolled ends on carved posts."""
    main, second, gold, panel = p.paints
    a, b = w + .50, h + .40
    stone, W = stone_of(p, .24), a + .62
    panel_in(p, a + .05, b, .13, .20)
    for sx in (-1, 1):
        x = sx * (a + .36)
        p.area(rect(x - .34, -b - .10, x + .34, b + .22), stone, bevel=.08, relief=.08)
        m = max(1, round((2 * b) / 1.15))
        for k in range(m):                                       # medallions up the posts
            y = -b + .02 + (k + .5) * (2 * b) / m
            rosette(p, x, y, .27, gold, main, 12)
            if k:
                p.stroke([(x - .30, y - b / m), (x + .30, y - b / m)], .045)
        p.area(rect(x - .50, b + .16, x + .50, b + .44), stone, bevel=.08, relief=.08)
        lotus(p, x, -b - .16, .40, main, gold)
    y = -b - .34
    bow = lambda half, at: np.stack([np.linspace(-half, half, 50), at - .24 * np.cos(np.linspace(-1, 1, 50) * math.pi / 2)], 1)
    for k in range(3):                                           # three beams, shorter as they rise
        half, at = W + .62 - .42 * k, y - .80 * k
        if k < 2:
            for x in np.linspace(-W + .5, W - .5, max(3, round(W * 1.1))):
                p.strap([(x, at - .20), (x, at - .74)], .095, stone, line=.034)
        line = bow(half, at)
        box, inside = p.shape(np.concatenate([line + [0, -.24], (line + [0, .24])[::-1]]))
        p.lay(box, inside, .12 * np.sqrt(np.clip(1 - (1 - np.clip(inside / .10, 0, 1)) ** 2, 0, 1)), (main, second, main)[k])
        for s in (-1, 1):
            p.stroke(line[1:-1] + [0, s * .155], .030)
        n = max(3, 2 * round(half / .80) + 1)
        for i in range(n):
            j = int((i + .5) / n * 49)
            if k == 1 and i % 2:
                p.area(np.array([(-.13, 0), (0, -.11), (.13, 0), (0, .11)]) + line[j], gold, bevel=.05, relief=.05, line=.026)
            else:
                p.ball(*line[j], .085, gold, line=.026)
        for sx in (-1, 1):
            volute(p, sx * (half + .10), at + .02, .34, math.pi, sx * 1.35, (main, second, main)[k], wide=.34, eye=gold)
    top = y - 1.60 - .46
    boss(p, 0, top - .34, .50)
    for sx in (-1, 1):
        lotus(p, sx * max(1.35, W * .52), top + .10, .46, gold, main)


# --------------------------------------------------------------------------
# Japan: the helmet and the curved gable
# --------------------------------------------------------------------------

def lame(p, half, y, tall, colour, lace, flare=.0):
    """One plate of laced armour."""
    p.area([(-half, y), (half, y), (half + flare, y + tall), (-half - flare, y + tall)], colour, bevel=.10, relief=.12)
    n = max(4, round(2 * half / .60))
    for i in range(n):
        x = (i + .5) / n * 2 - 1
        x0, x1 = x * half, x * (half + flare)
        for s in (-1, 1):                                        # pairs of cords, knotted across
            p.stroke([(x0 + s * .075, y + .06), (x1 + s * .075, y + tall - .12)], .075, lace)
        p.stroke([(x0 - .11, y + tall * .52), (x0 + .11, y + tall * .40)], .050, p.t.ink)
    p.stroke([(-half - flare + .08, y + tall - .09), (half + flare - .08, y + tall - .09)], .045, lace)


def kabuto(p, w, h):
    """A war helmet's horned crest over plates of laced armour."""
    main, second, gold, panel = p.paints
    dark, a, b = mix(main, p.t.ink, .45), w + .60, h + .40
    lace, y = mix(gold, panel, .25), -b - .56
    for sx in (-1, 1):                                           # tall flat horns
        q = np.linspace(0, 1, 50)
        inner = np.stack([sx * (.42 + 2.05 * np.sin(q * 1.75)), y + .15 - 2.30 * q ** 1.25], 1)
        outer = np.stack([sx * (.62 + 2.35 * np.sin(q * 1.80) + .30 * np.sin(q * math.pi)), y + .52 - 2.55 * q ** 1.35], 1)
        p.area(np.concatenate([inner, [(sx * 2.44, y - 2.52)], outer[::-1]]), gold, bevel=.13, relief=.13, line=.056)
    # The turned-back wings of the brow, at each side.
    for sx in (-1, 1):
        p.area(smooth([(sx * (a - .1), -b - .50), (sx * (a + .62), -b - .72), (sx * (a + 1.02), -b - .20), (sx * (a + .86), .25), (sx * (a + .30), .45), (sx * (a - .1), .25)], 60, True), main, bevel=.14, relief=.14)
        boss(p, sx * (a + .52), -b * .35 - .12, .32, panel, main)
    for k in range(3, 0, -1):                                    # the skirt, each plate over the next
        lame(p, a + .10 * k, b - .36 + .40 * k, .52, dark if k % 2 else main, lace, .10)
    lame(p, a + .02, -b - .56, .62, dark, lace, .06)
    p.area(rect(-a - .10, -b - .02, a + .10, b + .12), gold, bevel=.07, relief=.09)
    panel_in(p, a, b, .13, wash=.72)
    # A chrysanthemum plate on the brow.
    for i in range(16):
        c = i * TAU / 16
        p.leaf([(.30 * math.cos(c), y + .05 + .30 * math.sin(c)), (.55 * math.cos(c), y + .05 + .55 * math.sin(c)), (.86 * math.cos(c), y + .05 + .86 * math.sin(c))], .15, gold, line=.034)
    p.area(oval(.52, .52) + [0, y + .05], main, bevel=.08, relief=.08, hatch=.5, line=.055)
    p.device(0, y + .05, .47, panel)


def gable(p, w, h):
    """A swelling, curved gable with a tiled roof, as over a castle's gate."""
    main, second, gold, panel = p.paints
    a, b = w + .50, h + .42
    wood, tile, W = mix(main, p.t.ink, .30), mix(second, p.t.ink, .25), a + .62
    panel_in(p, a + .05, b, .13)
    for sx in (-1, 1):
        x = sx * (a + .30)
        p.area(rect(x - .24, -b - .30, x + .24, b + .20), wood, bevel=.08, relief=.08)
        for y in (-b + .12, b - .16):                            # metal bands
            p.area(rect(x - .28, y - .10, x + .28, y + .10), gold, bevel=.05, relief=.06, line=.036)
    p.area(rect(-W - .20, b + .16, W + .20, b + .42), wood, bevel=.08, relief=.08)
    s = np.linspace(-1, 1, 160)
    e, H, half = np.abs(s), min(1.70, .34 * W + .45), W + .85
    rise = H * .5 * (1 + np.cos(np.clip(e / .80, 0, 1) * math.pi)) + .34 * np.clip((e - .80) / .20, 0, 1) ** 1.6
    eave = np.stack([s * half, -b - .32 - rise], 1)
    p.area(np.concatenate([eave[16:-16], [(eave[-17][0], -b - .10), (eave[16][0], -b - .10)]]), mix(panel, main, .12), relief=0, hatch=0, shade=.10)
    p.area(rect(-W - .05, -b - .34, W + .05, -b - .02), wood, bevel=.07, relief=.08)
    over = eave + [0, -.62] + np.stack([s * .10, 0 * s], 1)
    p.area(np.concatenate([eave, over[::-1]]), tile, bevel=.08, relief=.08, hatch=.6)
    n = max(8, round(2 * half / .36))
    for i in range(1, n):                                        # the ends of the round tiles
        j = int(i / n * 159)
        p.stroke([eave[j] + [0, -.14], over[j] + [0, .05]], .050)
        p.ball(eave[j][0], eave[j][1] - .13, .10, gold if i % 2 else tile, line=.030)
    p.strap(eave[::3] + [0, .06], .15, wood)
    p.strap(over[::3], .11, tile)
    for sx in (-1, 1):
        j = 0 if sx < 0 else -1
        volute(p, over[j][0], over[j][1] - .16, .27, math.pi / 2, sx * 1.2, tile, wide=.42, eye=gold)
        for k in range(2):                                       # cloud scrolls in the gable
            x = sx * (1.10 + .74 * k)
            if x * sx < W * .62:
                volute(p, x, -b - .72 + .12 * k, .36 - .10 * k, 0 if sx < 0 else math.pi, sx * 1.4, second, eye=gold)
    y = -b - .32 - H * .52
    boss(p, 0, y, min(.58, H * .40), panel, main)
    p.area([(-.44, over[80][1] + .06), (-.34, over[80][1] - .42), (.34, over[80][1] - .42), (.44, over[80][1] + .06)], tile, bevel=.08, relief=.09)
    for sx in (-1, 1):
        volute(p, sx * .50, over[80][1] - .16, .20, -math.pi / 2, sx * 1.2, tile, wide=.42, eye=gold)


# --------------------------------------------------------------------------
# Art Nouveau: things that were grown, not built
# --------------------------------------------------------------------------

def mushroom(p, x, y, s, lean, cap, stem, spot):
    """A toadstool on a bent stalk, its foot at (x, y)."""
    top = (x + lean * s, y - 1.25 * s)
    p.strap(smooth([(x, y), (x + lean * s * .15, y - .55 * s), top], 24), lambda u: s * (.15 - .06 * u), stem)
    c, n = math.cos(lean * .5), math.sin(lean * .5)
    t = np.linspace(math.pi, TAU, 40)
    q = np.concatenate([np.stack([.72 * np.cos(t), .66 * np.sin(t) * (1 - .15 * np.cos(t) ** 2)], 1), [(.60, .13), (.25, .05), (-.25, .05), (-.60, .13)]]) * s
    p.area(np.stack([q[:, 0] * c - q[:, 1] * n, q[:, 0] * n + q[:, 1] * c], 1) + top, cap, bevel=.26 * s, relief=.26 * s)
    for u, v, r in ((-.34, -.24, .09), (.06, -.42, .11), (.38, -.20, .08)):
        p.ball(top[0] + s * (u * c - v * n), top[1] + s * (u * n + v * c), r * s, spot, line=.022)


def whiplash(p, w, h):
    """Stems that whip round the name and toadstools sprung from their roots."""
    main, second, gold, panel = p.paints
    a, b = w + .75, h + .62
    green = mix(second, gold, .12)
    p.area(oval(a + .30, b + .25, 4.0), panel, relief=0, hatch=0, wash=.42, line=0)
    root = b + .30
    for sx in (-1, 1):
        S = lambda pts: np.array(pts) * [sx, 1]
        outer = smooth(S([(.05, root + .20), (a * .45, root + .34), (a * .92, root + .02), (a + .55, b * .30), (a + .30, -b * .55), (a - .25, -b - .30), (a * .52, -b - .62), (.95, -b - .35), (.62, -b - .78), (1.02, -b - 1.12), (1.32, -b - .84), (1.10, -b - .68)]), 130)
        inner = smooth(S([(.10, root), (a * .40, root + .02), (a * .80, root + .30), (a + .78, b * .72), (a + .92, -.10), (a + .52, -b * .78), (a + .88, -b - .42), (a + 1.18, -b - .10), (a + .98, -b + .14), (a + .80, -b - .02)]), 120)
        p.strap(inner, lambda u: .165 - .095 * u, main)
        p.strap(outer, lambda u: .240 - .150 * u, green)
        for at, dx, dy, wd, c in ((34, .95, .55, .27, gold), (52, .80, -.62, .25, green), (74, -.45, -.80, .22, gold), (92, -.10, -.62, .15, main)):
            o = outer[at]
            p.leaf(smooth([o, o + [sx * dx * .55, dy * .35], o + [sx * dx, dy]], 18), wd, c, line=.036)
        x = sx * (a + .42)
        mushroom(p, x, root + .34, .84, sx * .22, main, mix(panel, gold, .3), gold)
        mushroom(p, x + sx * .62, root + .36, .52, sx * .55, gold, mix(panel, gold, .3), main)
        p.strap(smooth([(sx * .1, root + .22), (sx * .5, root + .66), (sx * 1.05, root + .62), (sx * 1.0, root + .36), (sx * .74, root + .42)], 40), lambda u: .10 - .05 * u, main)
    mushroom(p, 0, -b - .10, .74, 0, main, mix(panel, gold, .3), gold)
    boss(p, 0, root + .28, .44)


# --------------------------------------------------------------------------
# The steppe: felt and stretched hides
# --------------------------------------------------------------------------

def horns(p, x, y, r, colour, up=-1, line=.030):
    """A pair of ram's horns."""
    for sx in (-1, 1):
        c = curl(x + sx * r * .48, y + up * r * .30, r * .46, r * .11, math.pi if sx > 0 else 0, sx * -up * 1.30, 50)
        p.strap(np.concatenate([[(x, y - up * r * .62)], c]), lambda u: r * (.150 - .05 * u), colour, line=line, hatch=.35)
    p.ball(x, y - up * r * .60, r * .15, colour, line=line)


def felt(p, w, h):
    """A felt rug: ram's horns and a border of triangles, stitched on."""
    main, second, gold, panel = p.paints
    a, b, T = w + .60, h + .45, 1.02
    A, B, rng = a + T, b + T, p.rng
    n = max(5, round(2 * A / .50))
    for i in range(n):                                           # a fringe at the foot
        x = (i - (n - 1) / 2) * 2 * A / n
        p.strap(smooth([(x, B), (x + rng.uniform(-.05, .05), B + .30), (x + rng.uniform(-.08, .08), B + .58)], 12), lambda u: .065 + .035 * u, (main, gold, second)[i % 3], line=.030)
    p.area(rect(-A - .12, -B - .12, A + .12, B + .12), second, bevel=.14, relief=.12)
    p.area(rect(-A, -B, A, B), main, bevel=.05, relief=.03, hatch=.4, wash=.95)
    cream = mix(panel, gold, .22)
    for s in (-1, 1):                                            # triangles for luck round the edge
        for half, side, flat in ((A, B, True), (B, A, False)):
            m = max(4, round(2 * half / .42))
            for i in range(m):
                q = [(-half + 2 * half * (i + k) / m, s * (side - o)) for k, o in ((.04, .03), (.5, .27), (.96, .03))]
                p.area(q if flat else [(v, u) for u, v in q], cream, relief=0, hatch=0, line=.026)
    m = max(3, 2 * round(a / 1.05) + 1)
    for i in range(m):
        x = (i - (m - 1) / 2) * 2 * (a - .1) / m
        for s in (-1, 1):
            horns(p, x, s * (b + .38), .43, cream if i % 2 else gold, up=s if i % 2 else -s)
    m = max(1, round(2 * b / 1.0))
    for i in range(m):
        for sx in (-1, 1):
            horns(p, sx * (a + .38), -b + (i + .5) * 2 * b / m, .40, gold if i % 2 else cream)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (a + .36), sy * (b + .36)
            p.area([(x, y - .34), (x + .34, y), (x, y + .34), (x - .34, y)], second, bevel=.06, relief=.05)
            p.area([(x, y - .17), (x + .17, y), (x, y + .17), (x - .17, y)], gold, relief=0, line=.028)
    p.area(rect(-a, -b, a, b), panel, bevel=.09, relief=.07, hatch=.5, wash=.86)
    for s in (-1, 1):                                            # running stitches
        for half, side, flat in ((a, b, True), (b, a, False)):
            for u in np.arange(-half + .20, half - .20, .26):
                q = [(u, s * (side - .13)), (u + .14, s * (side - .13))]
                p.stroke(q if flat else [(v, k) for k, v in q], .042, main)


def hide(p, w, h):
    """A hide laced into a frame of poles."""
    main, second, gold, panel = p.paints
    a, b, rng = w + .78, h + .56, p.rng
    X, Y = a + .62, b + .56
    wood, skin = mix(second, gold, .45), mix(panel, gold, .18)
    # The skin, pulled out into points where it is laced.
    pts, laces = [], []
    for (x0, y0), (x1, y1), (ox, oy) in (((-a, -b), (a, -b), (0, -1)), ((a, -b), (a, b), (1, 0)), ((a, b), (-a, b), (0, 1)), ((-a, b), (-a, -b), (-1, 0))):
        m = max(2, round(math.hypot(x1 - x0, y1 - y0) / .80))
        for i in range(m):
            for k, o in ((0, .13), (.28, -.02), (.5, -.07), (.72, -.02)):
                q = (i + k) / m
                pts.append((x0 + (x1 - x0) * q + ox * o + rng.normal(0, .015), y0 + (y1 - y0) * q + oy * o + rng.normal(0, .015)))
            q = i / m
            laces.append((x0 + (x1 - x0) * q, y0 + (y1 - y0) * q, ox, oy, i))
    for x, y, ox, oy, i in laces:
        px, py = (x, oy * Y) if oy else (ox * X, y)
        if i == 0:                                               # corners pull both ways
            px, py = math.copysign(X, x), math.copysign(Y, y)
        for s in (-.13, .13):
            p.strap([(x + ox * .02 - oy * .02, y + oy * .02), (px + s * abs(oy), py + s * abs(ox))], .042, main, line=.026)
    p.area(smooth(pts, len(pts) * 5, True), skin, bevel=.22, relief=.14, wash=.88, hatch=.8)
    for x, y, ox, oy, i in laces:
        p.ball(x + (0 if i else -math.copysign(.12, x)), y - oy * .06 + (0 if i or oy else 0), .050, p.t.ink, line=0)
    ends = ((-X - .55, -Y, X + .55, -Y), (-X - .55, Y, X + .55, Y), (-X, -Y - .55, -X, Y + .50), (X, -Y - .55, X, Y + .50))
    for x0, y0, x1, y1 in ends:
        t = np.linspace(0, 1, 12)
        bend = .05 * np.sin(t * 5 + rng.uniform(0, 6))
        up = abs(x1 - x0) > abs(y1 - y0)
        line = np.stack([x0 + (x1 - x0) * t + (0 if up else bend), y0 + (y1 - y0) * t + (bend if up else 0)], 1)
        p.strap(line, .17, wood)
        for s in (-.05, .06):                                    # the grain
            p.stroke(line[1:-1] + ([0, s] if up else [s, 0]), .018)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for k in range(4):                                   # lashings
                o = (k - 1.5) * .095
                p.strap([(sx * X - .23, sy * Y + o - .11), (sx * X + .23, sy * Y + o + .11)], .052, main if k % 2 else gold, line=.026)
        for k in range(2):                                       # feathers hung from the lower corners
            x, y = sx * (X - .12 + .26 * k), Y + .24
            p.strap([(x, y - .1), (x + sx * .04, y + .22)], .026, main, line=.02)
            p.leaf(smooth([(x + sx * .04, y + .18), (x + sx * .10, y + .52), (x + sx * .06, y + .92 - .12 * k)], 16), .13, mix(panel, second, .35 * k), line=.030)
    # A horned skull's place is taken by a painted shield.
    boss(p, 0, -Y - .02, .56)


# --------------------------------------------------------------------------
# Egypt: a temple gate on a river of reeds
# --------------------------------------------------------------------------

def pylon(p, w, h):
    """Leaning towers under a flaring cornice, between bundled reeds."""
    main, second, gold, panel = p.paints
    a, b = w + .50, h + .42
    stone, W = stone_of(p, .28), a + 1.55
    panel_in(p, a + .1, b, .13, .20, wash=.66)
    for sx in (-1, 1):
        x0, x1 = a + .05, W
        p.area([(sx * (x0 + .16), -b - .34), (sx * (x1 - .22), -b - .34), (sx * x1, b + .16), (sx * x0, b + .16)], stone, bevel=.08, relief=.08, hatch=.7)
        c = sx * (a + .48)                                       # a column like a bundle of papyrus
        for k in (-1, 1, 0):
            p.strap([(c + k * .13, b + .02), (c + k * .11, -b + .62)], .095, second, line=.030)
        for y in (-b + .66, -b + .80, b - .10):
            p.area(rect(c - .25, y - .05, c + .25, y + .05), gold, bevel=.03, relief=.04, line=.028)
        for v in (-.62, .62, -.32, .32, 0):
            p.leaf([(c, -b + .66), (c + v * .45, -b + .28), (c + v * .85, -b - .06)], .15, second if v else main, line=.032)
        m = max(2, round(2 * b / .46))
        for i in range(m):                                       # picture writing that says nothing
            x, y = sx * (a + 1.08 + .10 * (i + .5) / m), -b + (i + .5) * (2 * b) / m
            k = int(p.rng.integers(5))
            if k == 0:
                p.ball(x, y, .12, main, line=.030)
            elif k == 1:
                p.stroke([(x - .15, y + .05), (x - .08, y - .05), (x, y + .05), (x + .08, y - .05), (x + .15, y + .05)], .042)
            elif k == 2:
                p.leaf([(x, y + .15), (x + .03, y), (x, y - .16)], .07, second, line=.028)
            elif k == 3:
                p.stroke([(x, y + .15), (x, y - .15), (x + .12, y - .08)], .046, main)
            else:
                p.area([(x - .13, y + .08), (x + .13, y + .08), (x, y - .12)], gold, relief=0, line=.030)
    y, T = -b - .32, .82
    p.strap([(-W + .10, y), (W - .10, y)], .11, gold)            # the round moulding
    n = max(9, 2 * round(W / .40) + 1)
    top, foot = W + .22, W - .20
    for i in range(n):                                           # the cornice, of upright leaves
        u0, u1 = 2 * i / n - 1, 2 * (i + 1) / n - 1
        q = np.linspace(0, 1, 8)
        side = lambda u: np.stack([u * (foot + (top - foot) * q ** 2.2), y - .10 - T * q], 1)
        p.area(np.concatenate([side(u0), side(u1)[::-1]]), (main, mix(panel, gold, .25), second)[i % 3], bevel=.08, relief=.06, line=.034, hatch=.6, shade=.0)
    p.area(rect(-top - .04, y - T - .28, top + .04, y - T - .08), gold, bevel=.06, relief=.08)
    boss(p, 0, y - T * .52 - .08, .56)
    for sx in (-1, 1):                                           # wings either side of it
        for k in range(3):
            p.leaf(smooth([(sx * .50, y - .62 + .16 * k), (sx * 1.15, y - .74 + .20 * k), (sx * (1.95 - .30 * k), y - .62 + .20 * k)], 18), .125, gold if k % 2 else panel, line=.034)
    p.area(rect(-W - .14, b + .12, W + .14, b + .40), stone, bevel=.08, relief=.08)


# --------------------------------------------------------------------------
# Venice: palaces of merchants
# --------------------------------------------------------------------------

def ogee(p, w, h):
    """A palace loggia: pointed arches, pierced quatrefoils and a crested roof."""
    main, second, gold, panel = p.paints
    a, b = w + .50, h + .42
    stone, W = mix(panel, (250, 244, 230), .35), a + .60
    deep, tall, y0 = mix(second, p.t.ink, .35), 2.06, -b - .10
    p.area(rect(-W, y0 - tall, W, y0 + .02), stone, bevel=.05, relief=.04, hatch=.5)
    n = max(3, 2 * round(W / 1.5) + 1)
    step = 2 * W / n
    for i in range(n):
        x, r = (i - (n - 1) / 2) * step, min(.48, step * .36)
        # An S-shaped curve up each side to the point.
        side = smooth([(r, -.10), (r, -.52), (r * .96, -.80), (r * .52, -1.05), (r * .15, -1.18), (0, -1.42)], 40)
        arch = np.concatenate([side, side[::-1] * [-1, 1]])
        p.area(arch * [1.24, 1.06] + [x, y0], main, bevel=.05, relief=.05, line=.036)
        p.area(arch * [.96, .97] + [x, y0], deep, relief=0, hatch=0, line=.036, wash=.96)
        for s in (-1, 1):                                        # cusps inside
            p.ball(x + s * r * .62, y0 - .78, r * .17, stone, line=.024)
        p.ball(x, y0 - 1.53, .085, gold, line=.028)
    for i in range(n + 1):
        x = -W + i * step
        c = min(max(x, -W + .14), W - .14)
        p.strap([(c, y0 - .12), (c, y0 - .74)], .080, stone, line=.034)
        p.area(rect(c - .15, y0 - .86, c + .15, y0 - .72), gold, bevel=.04, relief=.05, line=.030)
        if 0 < i < n:                                            # quatrefoils over the columns
            q = min(.33, step * .26)
            p.ball(x, y0 - 1.62, q * 1.12, main, line=.036, hatch=.4)
            t = np.linspace(0, TAU, 80, endpoint=False)
            p.area(np.stack([np.cos(t), np.sin(t)], 1) * (q * (.42 + .42 * np.abs(np.cos(2 * t)) ** .7))[:, None] + [x, y0 - 1.62], deep, relief=0, hatch=0, line=.028)
    top = y0 - tall
    p.area(rect(-W - .14, top - .22, W + .14, top + .02), gold, bevel=.07, relief=.08)
    m = max(5, 2 * round(W / .62) + 1)
    for i in range(m):                                           # lacy cresting
        x, k = (i - (m - 1) / 2) * 2 * W / m, .44 if i % 2 == 0 else .26
        p.area(np.array([(-.17, 0), (-.17, -k * .45), (-.07, -k * .60), (0, -k * 1.35), (.07, -k * .60), (.17, -k * .45), (.17, 0)]) + [x, top - .20], stone, bevel=.05, relief=.05, line=.034)
    for sx in (-1, 1):                                           # twisted columns
        x = sx * (a + .30)
        box, px, py = p.window(x - .22, -b - .02, x + .22, b + .02)
        v = np.clip((px - x) / .22, -1, 1)
        coil = np.abs((py / .42 + v * .45) % 1 - .5) * 2
        p.lay(box, np.minimum(.22 - np.abs(px - x), b - np.abs(py)), .16 * np.sqrt(1 - v ** 2) + .07 * np.sqrt(np.clip(1 - coil ** 2, 0, 1)), stone, shade=.4 * (coil > .86))
    p.area(rect(-a - .06, -b - .06, a + .06, b + .06), gold, bevel=.05, relief=.06)
    panel_in(p, a, b, .12, wash=.70)
    boss(p, 0, top - .14, .52)
    p.area(rect(-W - .10, b + .02, W + .10, b + .24), stone, bevel=.07, relief=.07)
    m = max(4, round(2 * W / .46))
    for i in range(m):                                           # a balustrade
        x = -W + (i + .5) * 2 * W / m
        p.ball(x, b + .42, .095, stone, ry=.19, line=.030)
    p.area(rect(-W - .18, b + .58, W + .18, b + .78), stone, bevel=.07, relief=.07)


# --------------------------------------------------------------------------
# The sea
# --------------------------------------------------------------------------

def dolphin(p, x, y, s, way, colour, fin):
    """A sea beast as engravers drew them, who had never seen one."""
    P = lambda q: np.asarray(q) * [way * s, s] + [x, y]
    body = smooth(P([(1.30, .30), (.85, .02), (.25, -.22), (-.45, .02), (-1.0, .46), (-1.55, .30), (-1.70, -.25)]), 50)
    for dx, dy in ((-.62, -.42), (.30, -.70)):                   # the tail
        p.leaf(smooth(P([(-1.68, -.18), (-1.68 + dx * .5, -.18 + dy * .8), (-1.68 + dx, -.30 + dy)]), 16), .20 * s, fin, 2)
    p.leaf(smooth(P([(.25, -.35), (-.05, -.78), (-.55, -.82)]), 16), .20 * s, fin, 3)
    p.strap(body, lambda u: s * (.10 + .30 * np.exp(-((u - .20) / .26) ** 2)), colour)
    p.leaf(smooth(P([(.45, .12), (.30, .50), (-.05, .66)]), 14), .15 * s, fin, 2)
    q = P([(.92, -.10), (1.10, .20), (1.32, .32)])
    p.ball(q[0][0], q[0][1], .085 * s, p.paints[3], line=.030)
    p.ball(q[0][0], q[0][1], .035 * s, p.t.ink, line=0)
    p.stroke(smooth(P([(1.30, .40), (1.05, .28), (.80, .26)]), 12), .035)
    for u in np.linspace(.35, .80, 7):                           # scales
        c = body[int(u * (len(body) - 1))]
        p.stroke([c + [-.07 * s, -.05 * s], c + [0, .06 * s], c + [.07 * s, -.05 * s]], .024)


def nautical(p, w, h):
    """A name framed in rope, with a shell, an anchor and beasts of the sea."""
    main, second, gold, panel = p.paints
    a, b = w + .82, h + .66
    for sx in (-1, 1):
        dolphin(p, sx * max(2.05, a * .52), -b - .72, .80, -sx, main, second)
    p.area(oval(a, b, 5), panel, relief=0, hatch=0, wash=.62, line=0)
    rope(p, oval(a, b, 5, 500), .21, mix(gold, panel, .25), mix(gold, panel, .25))
    p.lines(oval(a - .30, b - .30, 5), .0, .07, width=.024)
    for sx in (-1, 1):                                           # rope knotted at the sides
        x = sx * (a + .04)
        for k in (-1, 1):
            p.strap(smooth([(x, k * .10), (x + sx * .52, k * .46), (x + sx * .86, k * .16), (x + sx * .46, -k * .10), (x - sx * .02, -k * .34)], 36), .105, mix(gold, panel, .25))
        p.ball(x + sx * .10, 0, .24, main)
    y = b + .52                                                  # the anchor, lying across the foot
    iron = mix(second, p.t.ink, .30)
    p.strap(smooth([(-1.06, y + .18), (-.72, y + .72), (0, y + .98), (.72, y + .72), (1.06, y + .18)], 40), lambda u: .10 + .08 * np.sin(u * math.pi), iron)
    for sx in (-1, 1):
        p.area(np.array([(1.06, -.06), (1.36, .42), (1.02, .34), (.76, .54)]) * [sx, 1] + [0, y], iron, bevel=.06, relief=.07)
    p.strap([(0, y - .42), (0, y + .98)], lambda u: .10 + .05 * u, iron)
    p.strap([(-.62, y - .12), (.62, y - .12)], .095, mix(gold, second, .4))
    box, x, yy = p.window(-.3, y - .85, .3, y - .3)
    d = np.hypot(x, yy - y + .56) - .17
    p.lay(box, .06 - np.abs(d), .05, iron)
    # A scallop at the head.
    top = -b - .12
    for i in sorted(range(9), key=lambda i: -abs(i - 4)):
        c = (i - 4) / 4 * 1.15
        p.leaf([(0, top + .16), (.55 * math.sin(c), top + .10 - .62 * math.cos(c)), (1.06 * math.sin(c), top + .10 - 1.12 * math.cos(c))], .20, gold if i % 2 else mix(panel, gold, .35), line=.038)
    p.area(oval(.34, .22) + [0, top + .18], gold, bevel=.08, relief=.09)


# --------------------------------------------------------------------------
# Castles of the old kingdoms
# --------------------------------------------------------------------------

def courses(p, x0, x1, y0, y1, tall=.30):
    """Joints of cut stone."""
    n = max(1, round((y1 - y0) / tall))
    for r in range(n):
        y, down = y0 + (y1 - y0) * r / n, (y1 - y0) / n
        if r:
            p.stroke([(x0 + .04, y), (x1 - .04, y)], .020)
        for x in np.arange(x0 + (.26 if r % 2 else .52), x1 - .12, .52):
            if p.rng.random() < .8:
                p.stroke([(x, y + .02), (x, y + down - .02)], .018)


def castle(p, w, h):
    """A walled gate between round towers, with pennants flying."""
    main, second, gold, panel = p.paints
    a, b = w + .46, h + .42
    stone, W, y = stone_of(p, .16), a + 1.50, -b
    battle = lambda x0, x1, at, size: [p.area(rect(x - size * .33, at - size, x + size * .33, at + .03), stone, bevel=.05, relief=.05, line=.040)
                                       for x in np.linspace(x0 + size * .33, x1 - size * .33, max(3, round((x1 - x0) / (size * 1.25))))]
    battle(-a - .1, a + .1, y - .78, .34)
    p.area(rect(-a - .1, y - .80, a + .1, y + .02), stone, bevel=.05, relief=.05, hatch=.6)
    courses(p, -a - .1, a + .1, y - .76, y - .06)
    for x in np.linspace(-a + .5, a - .5, max(2, round(a * .8))):
        if abs(x) > .9:
            p.stroke([(x, y - .60), (x, y - .24)], .085)         # arrow slits
            p.stroke([(x - .10, y - .42), (x + .10, y - .42)], .060)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * (a + .02), sx * W))
        c, r = (x0 + x1) / 2, (x1 - x0) / 2
        top = y - 1.42
        p.strap([(c, top - .3), (c, top - 1.62)], .040, gold, line=.024)      # the pennant
        q = np.linspace(0, 1, 24)
        up, low = top - 1.58 + .05 * np.sin(q * 6), top - 1.06 + .05 * np.sin(q * 6) - .22 * q
        p.area(np.concatenate([np.stack([c + sx * 1.02 * q, up], 1), [(c + sx * .72, top - 1.38)], np.stack([c + sx * 1.02 * q, low], 1)[::-1]]), main, relief=0, shade=.10, bevel=.05)
        p.ball(c, top - 1.68, .075, gold, line=.026)
        box, inside = p.shape(rect(x0 + .10, top, x1 - .10, b + .24))
        _, px, _ = p.window(x0 + .10, top, x1 - .10, b + .24)
        v = np.clip((px - c) / (r - .08), -1, 1)
        p.lay(box, inside, .62 * np.sqrt(1 - v ** 2), stone, angle=.05, gap=.10)
        courses(p, x0 + .12, x1 - .12, top + .1, b + .16)
        p.area([(x0 - .02, top - .28), (x1 + .02, top - .28), (x1 - .10, top + .16), (x0 + .10, top + .16)], stone, bevel=.06, relief=.08)
        battle(x0 - .04, x1 + .04, top - .26, .36)
        t = np.linspace(math.pi, TAU, 14)                        # a window
        at = (top - y) / 2 + y - .06 if b < 1.6 else -b * .35
        p.area(np.concatenate([np.stack([c + .17 * np.cos(t), at + .17 * np.sin(t)], 1), [(c + .17, at + .34), (c - .17, at + .34)]]), mix(second, p.t.ink, .5), relief=0, hatch=0, line=.045)
    p.area(rect(-a - .06, -b - .04, a + .06, b + .08), gold, bevel=.05, relief=.06)
    panel_in(p, a, b, .13, .20, wash=.72)
    p.area(rect(-W - .16, b + .18, W + .16, b + .46), stone, bevel=.07, relief=.08)
    # A shield over the gate.
    q = np.linspace(0, 1, 20)
    side = np.stack([.62 * (1 - q ** 2.6), -.62 + 1.42 * q], 1)
    out = np.concatenate([[(-.62, -.62)], side, side[::-1] * [-1, 1]])
    p.area(out + [0, y - .72], gold, bevel=.12, relief=.12)
    p.area(out * .80 + [0, y - .72], main, bevel=.06, relief=.05, hatch=.5)
    p.device(0, y - .80, .42, panel)


TALL = ("strapwork", "wreath", "portal", "parchment", "runestone", "stave", "knotwork", "torc", "horseshoe", "ziggurat", "torana", "gable", "whiplash", "hide",
        "pylon", "ogee", "nautical", "castle", "felt", "kabuto")  # and these take a long name in two lines

ORNAMENTS.update(
    runestone=(runestone, (2.10, 1.95, 2.10, 2.55)), stave=(stave, (2.62, 4.20, 2.62, .82)), ringchain=(ringchain, (1.75, 1.48, 1.75, 1.48)),
    knotwork=(knotwork, (1.86, 1.76, 1.86, 1.76)), torc=(torc, (1.40, 2.00, 1.40, 1.44)),
    horseshoe=(horseshoe, (1.50, 3.10, 1.50, 1.14)), sura=(sura, (3.56, 1.18, 3.56, 1.18)),
    ziggurat=(ziggurat, (1.70, 3.80, 1.70, 1.06)), winged=(winged, (1.78, 2.10, 1.78, 1.32)),
    torana=(torana, (2.26, 3.90, 2.26, .92)), kabuto=(kabuto, (1.74, 3.72, 1.74, 1.80)), gable=(gable, (2.40, 4.05, 2.40, .90)),
    whiplash=(whiplash, (2.70, 2.45, 2.70, 1.72)), felt=(felt, (1.80, 1.66, 1.80, 2.12)), hide=(hide, (2.10, 1.82, 2.10, 2.30)),
    pylon=(pylon, (2.40, 2.00, 2.40, .90)), ogee=(ogee, (1.34, 3.36, 1.34, 1.26)),
    nautical=(nautical, (1.82, 2.12, 1.82, 2.32)), castle=(castle, (2.42, 3.68, 2.42, .96)),
)

# --------------------------------------------------------------------------
# Small towns: a few strokes of the pen in the same spirit
# --------------------------------------------------------------------------


class Quill:
    """An unsteady hand. Positions are in units of about a letter's height."""

    def __init__(self, d, cx, y, e, theme, rng):
        self.d, self.cx, self.y, self.e, self.t, self.rng = d, cx, y, e, theme, rng

    def line(self, pts, width=.085, colour=None):
        p = np.asarray(pts, np.float64)
        if len(p) < 9:                                           # straight pieces waver a little too
            q = np.linspace(0, len(p) - 1, 9 * (len(p) - 1) + 1)
            p = np.stack([np.interp(q, np.arange(len(p)), p[:, i]) for i in (0, 1)], 1)
        n, f = len(p), self.rng.uniform(0, 6, 3)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        p = p + .022 * np.stack([np.sin(s * 5 + f[0]), np.sin(s * 4.3 + f[1])], 1)
        xy = [(self.cx + x * self.e, self.y + y * self.e) for x, y in p]
        for i in range(n - 1):
            k = width * self.e * (.82 + .30 * math.sin(s[i] * 3 + f[2])) * min(1, .45 + 4 * min(i + 1, n - i) / n)
            self.d.line([xy[i], xy[i + 1]], fill=colour or self.t.ink, width=max(1, round(k)))
            r = k / 2
            if r > 1:
                self.d.ellipse([xy[i][0] - r, xy[i][1] - r, xy[i][0] + r, xy[i][1] + r], fill=colour or self.t.ink)

    def dot(self, x, y, r=.08, colour=None):
        r *= self.rng.uniform(.85, 1.2) * self.e
        x, y = self.cx + x * self.e, self.y + y * self.e
        self.d.ellipse([x - r, y - r * .9, x + r, y + r * .9], fill=colour or self.t.ink)


def spread(half, step):
    n = max(1, 2 * round(half / step - .5) + 1)
    return [(i - (n - 1) / 2) * step for i in range(n)]


def ink_runes(q, half):
    """Staves between two lines."""
    q.line([(-half, -.55), (half, -.52)])
    q.line([(-half, .52), (half, .55)])
    for x in spread(half - .2, .62):
        for u0, v0, u1, v1 in STAVES[int(q.rng.integers(len(STAVES)))]:
            q.line([(x + u0 * .34, v0 * .36), (x + u1 * .34, v1 * .36)], .075, q.t.accent)


def ink_serpent(q, half):
    """A long snake."""
    t = np.linspace(0, 1, 160)
    x, y = -half + .7 + (2 * half - 1.5) * t, .36 * np.sin(t * TAU * max(2, round(half / 1.5))) * np.clip(t * 6, 0, 1)
    q.line(np.concatenate([curl(-half + .62, -.22, .22, .06, math.pi / 2, 1.2, 24)[::-1], np.stack([x, y], 1)]), .16)
    ex, ey = x[-1], y[-1]
    q.line(smooth([(ex, ey), (ex + .22, ey - .26), (ex + .62, ey - .16), (ex + .82, ey), (ex + .45, ey + .16), (ex, ey)], 40), .085)
    q.dot(ex + .36, ey - .06, .055)
    q.line([(ex + .82, ey), (ex + 1.02, ey + .02), (ex + 1.14, ey - .10)], .05, q.t.accent)


def ink_plait(q, half):
    """Two cords, crossing."""
    n = max(2, round(half / .95)) * 2
    for strand, c in enumerate((q.t.ink, q.t.accent)):
        for i in range(n):
            # They cross at every multiple of 1/n, and the one underneath breaks off there.
            lo, hi = (.17 if (i + j + strand) % 2 and 0 < i + j < n else 0 for j in (0, 1))
            t = np.linspace(i + lo, i + 1 - hi, 24)
            q.line(np.stack([-half + 2 * half * t / n, (1 - 2 * strand) * .36 * np.sin(t * math.pi)], 1), .105, c)


def ink_spirals(q, half):
    for i, x in enumerate(spread(half - .3, 1.15)):
        q.line(curl(x, 0, .46, .06, math.pi, 1.9, 60), .085, q.t.accent if i % 2 == 0 else None)
        q.line(smooth([(x - .46, 0), (x - .62, .28), (x - .78, .18)], 14), .075)


def ink_steps(q, half):
    """A stepped skyline."""
    pts, x = [(-half, .4)], -half
    while x < half - .9:
        for dx, y in ((.18, .4), (0, .1), (.16, .1), (0, -.2), (.22, -.2), (0, .1), (.16, .1), (0, .4), (.20, .4)):
            x += dx
            pts.append((x, y))
    q.line(np.array(pts) - [(x - half) / 2 + 0, 0], .085)
    q.line([(-half, .66), (half, .64)], .07, q.t.accent)


def ink_horns(q, half):
    """Ram's horns, alternately up and down."""
    for i, x in enumerate(spread(half - .3, 1.25)):
        up = -1 if i % 2 else 1
        for s in (-1, 1):
            c = curl(x + s * .27, -.10 * up, .25, .05, math.pi if s > 0 else 0, s * up * 1.3, 40)
            q.line(np.concatenate([[(x, .46 * up)], c]), .090, q.t.accent if i % 2 else None)


def ink_stitches(q, half):
    """Cross-stitches along a seam."""
    q.line([(-half, 0), (half, .02)], .06)
    for x in spread(half - .1, .62):
        for s in (-1, 1):
            q.line([(x - .17, -.26 * s), (x + .17, .26 * s)], .080, q.t.accent)


def ink_arches(q, half):
    """A row of little arches."""
    t = np.linspace(-.2 * math.pi, 1.2 * math.pi, 30)
    for x in spread(half - .2, .86):
        q.line(np.concatenate([[(x + .24, .52)], np.stack([x + .33 * np.cos(t), -.08 - .36 * np.sin(t)], 1), [(x - .24, .52)]]), .075)
        q.dot(x, -.02, .07, q.t.accent)
    q.line([(-half, .58), (half, .56)], .085)


def ink_stars(q, half):
    """Stars of two squares, strung on a line."""
    xs = spread(half - .3, 1.30)
    for x in xs:
        for k in (0, 1):
            a = math.pi / 4 * k + np.arange(5) * math.pi / 2
            q.line(np.stack([x + .40 * np.cos(a), .40 * np.sin(a)], 1), .065, q.t.accent if k else None)
        q.dot(x, 0, .07)
    for u, v in zip(xs, xs[1:]):
        q.line([(u + .46, 0), (v - .46, 0)], .06)


def ink_waves(q, half):
    """Rolling waves."""
    xs = spread(half - .2, .98)
    for x in xs:
        q.line(np.concatenate([smooth([(x - .52, .34), (x - .22, .22), (x - .04, -.18)], 16), curl(x + .18, -.10, .22, .05, math.pi, .95, 24)]), .085)
        q.line(smooth([(x - .04, -.10), (x + .02, .22), (x + .48, .34)], 14), .075)
    q.line([(-half + .3, .62), (half - .4, .60)], .055, q.t.accent)


def ink_sprig(q, half):
    """A leafy twig on either side of a berry."""
    for s in (-1, 1):
        q.line([(s * .18, .02), (s * half * .6, -.03), (s * half, .06)], .065)
        for i, x in enumerate(np.arange(.45, half - .1, .42)):
            for k in (-1, 1):
                a = np.array([s * x, 0])
                q.line(smooth([a, a + [s * .13, k * .27], a + [s * .42, k * .32], a + [s * .24, k * .08], a], 24), .055, q.t.accent if (i + k) % 3 == 0 else None)
    q.dot(0, 0, .13, q.t.accent)


def ink_spores(q, half):
    """Toadstools in a row, no two of a height."""
    for i, x in enumerate(spread(half - .3, .86)):
        k = .62 + .38 * math.sin(i * 2.4 + 1) ** 2
        t = np.linspace(math.pi, TAU, 20)
        q.line([(x + .03, .55), (x, .55 - .62 * k)], .080)
        top = .55 - .60 * k
        q.line(np.concatenate([np.stack([x + .32 * k * np.cos(t), top + .42 * k * np.sin(t)], 1), [(x - .32 * k, top)]]), .080, q.t.accent if i % 2 == 0 else None)
    q.line([(-half, .60), (half, .57)], .07)


def ink_brush(q, half):
    """One sweep of a broad brush, dry at the end."""
    t = np.linspace(0, 1, 70)
    for k in range(9):
        o, stop = (k - 4) * .040, int(q.rng.integers(38, 70))
        q.line(np.stack([-half + 2 * half * t, .16 * np.sin(t * 3.4) - .10 + o * (1 - .35 * t)], 1)[:stop], .062, q.t.accent)
    q.dot(-half + .05, -.09, .19, q.t.accent)


def ink_lotus(q, half):
    """A flower on the water."""
    for a in (-1.15, -.58, 0, .58, 1.15):
        tip = np.array([.66 * math.sin(a), .34 - .80 * math.cos(a)])
        side = np.array([math.cos(a), math.sin(a)]) * .17
        mid = (tip + [0, .34]) / 2
        q.line(smooth([(0, .34), mid - side, tip, mid + side, (0, .34)], 28), .065, q.t.accent if abs(a) == .58 else None)
    for s in (-1, 1):
        q.line(smooth([(s * .50, .40), (s * half * .55, .30), (s * half, .42)], 24), .070)
        q.line(smooth([(s * .85, .58), (s * half * .5, .54), (s * half * .72, .60)], 20), .05)


# name: (drawing, whether it goes above the name, half its height)
DOODLES = dict(runes=(ink_runes, False, .60), serpent=(ink_serpent, False, .55), plait=(ink_plait, False, .45), spirals=(ink_spirals, False, .52),
               steps=(ink_steps, True, .60), horns=(ink_horns, False, .52), stitches=(ink_stitches, False, .34), arches=(ink_arches, True, .55),
               stars=(ink_stars, False, .45), waves=(ink_waves, False, .60), sprig=(ink_sprig, False, .40), spores=(ink_spores, True, .60),
               brush=(ink_brush, False, .36), lotus=(ink_lotus, False, .55))


# --------------------------------------------------------------------------
# Who uses what: (official maps, small towns)
# --------------------------------------------------------------------------

POOLS = dict(
    # Nobody in particular: the printed atlases of Europe.
    plain=("strapwork ribbon parchment flourish initial", "plain underlined overline ledger stacked winged"),
    # Rome.
    imperial=("portal wreath tablet strapwork", "sprig ledger winged underlined"),
    # Merchants with palaces and account books: Venice, and clay-walled towns further south.
    hlaalu=("ogee horseshoe ribbon initial", "arches ledger winged steps"),
    # Warriors with a code, in lacquered shell: Japan of the samurai.
    redoran=("kabuto gable parchment", "brush overline stacked"),
    # Wizards who grow their towers: Art Nouveau.
    telvanni=("whiplash flourish initial", "spores winged plain"),
    # Priestly nobles under a sun: India, and the winged suns of the Near East.
    indoril=("torana winged tablet", "lotus overline winged"),
    # Stepped, tiered shrines: Mesopotamia and India.
    temple=("ziggurat torana winged", "steps lotus underlined"),
    # Planters on a wide river plain: Egypt and Babylon.
    dres=("pylon ziggurat tablet", "lotus steps sprig"),
    # Nomads with Assyrian names: the felts and tents of the steppe.
    ashlander=("felt hide winged", "horns stitches steps"),
    # A Mediterranean port.
    anvil=("nautical ogee wreath strapwork", "waves arches sprig winged"),
    navy=("nautical tablet ribbon", "waves ledger underlined"),
    # Roman frontier kingdoms grown medieval.
    kvatch=("castle wreath ribbon portal", "sprig stacked underlined"),
    sutch=("castle tablet strapwork parchment", "steps ledger overline"),
    # Norse lords over older Celtic stone.
    reach=("stave runestone knotwork castle", "runes plait underlined"),
    # Norse.
    nord=("runestone stave ringchain hide", "runes serpent plait stitches"),
    # Celts and Picts.
    reachmen=("knotwork torc hide", "spirals plait stitches"),
    # Moorish.
    dragonstar=("horseshoe sura flourish", "stars arches winged"),
)
POOLS = {k: (tuple(a.split()), tuple(b.split())) for k, (a, b) in POOLS.items()}
