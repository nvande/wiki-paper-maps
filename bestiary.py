"""A bestiary for the maps: beasts, spirits and landmarks, engraved like those in fillers.py.

The creatures are new, or come from folklore, old bestiaries and real nature. None is taken
from the games. Each was thought up from the land and the header style of an alignment:
NOTES says what it is, and POOLS who uses it. Importing this adds the set to
the one in fillers.py, and `python fillers.py` draws both.
"""
import math

import numpy as np

import fillers
from cartouche import TAU, curl, oval, shell, smooth, volute
from fillers import (WHITE, billow, bellied, blob, even, eye, fish, flag, fluke, horse, hull, ink_on, lotus, mast, mix, move,
                     normals, palm, peak, pen, rect, rock, scales, scrollcloud, sea, square_sail, star8, tapered, tint, tooth_row, tree)
from headers import horns, rosette, triskele

FILLERS, SKETCHES, NOTES = {}, {}, {}


def art(x0, y0, x1, y1, note):
    """Register an engraved drawing, the room it needs and what it is."""
    def keep(f):
        name = f.__name__.rstrip("_")
        FILLERS[name], NOTES[name] = (f, (x0, y0, x1, y1)), note
        return f
    return keep


# --------------------------------------------------------------------------
# Shared pieces. Animals face left and stand on y = 0.
# --------------------------------------------------------------------------

def ground(p, x0, x1, y=.08, n=3):
    for k in range(n):
        a, b = x0 + (x1 - x0) * .10 * k, x1 - (x1 - x0) * .14 * k
        pen(p, [(a, y + .16 * k), ((a + b) / 2, y - .05 + .16 * k), (b, y + .16 * k)], .052 - .008 * k)


def tuft(p, x, y, s=1.0, colour=None):
    for k in (-.30, -.10, .10, .30):
        p.strap(smooth([(x + k * .3 * s, y), (x + k * .7 * s, y - .28 * s), (x + k * 1.5 * s, y - .58 * s)], 10), lambda u: s * .05 * np.clip(1 - u, 0, 1) + .012, colour or p.paints[1], line=.024)


def limb(p, x, top, w, c, foot, claws=0, bend=.12, y=0.0):
    p.strap(smooth([(x, top), (x + bend, top * .5 + y * .5), (x, y - .10)], 26), lambda u: w * (1.15 - .50 * u), c, line=.042)
    if claws:
        p.area(smooth([(x + w * .8, y - .22), (x + w * .7, y), (x - w * 1.7, y), (x - w * 1.5, y - .20), (x - w * .5, y - .34)], 30, True), c, bevel=.10, relief=.09, line=.040)
        for k in range(claws):
            p.leaf([(x - w * (1.5 - .55 * k), y - .10), (x - w * (1.75 - .55 * k), y - .06), (x - w * (2.0 - .55 * k), y + .02)], .05, foot, line=.022)
    else:
        p.area([(x - w * .62, y - .24), (x + w * .62, y - .24), (x + w * .85, y), (x - w * .95, y)], foot, bevel=.06, relief=.06, line=.038)


def body(p, c, foot, back=(-2.2, -2.0, -2.1), long=1.6, belly=-.85, w=.26, claws=0, **k):
    """The trunk and four legs of a beast."""
    dark = mix(c, p.t.ink, .25)
    for x in (-long + .55, long - .45):
        limb(p, x, -1.2, w, dark, foot, claws, .10)
    blob(p, [(-long - .25, -1.5), (-long + .25, back[0]), (0, back[1]), (long - .35, back[2]), (long + .28, -1.45), (long + .05, belly - .05), (0, belly), (-long, belly - .05)], c, 110, bevel=.7, relief=.5, **k)
    for x in (-long + .08, long - .02):
        limb(p, x, -1.25, w * 1.1, c, foot, claws, .16 if x > 0 else -.02)


def coil(p, x, y, r, way, c, w=.18, a=math.pi / 2, line=.028):
    p.strap(curl(x, y, r, r * .15, a, way * 1.5, 46), lambda u: r * (w - w * .5 * u), c, line=line)


def wing(p, x, y, s, way, lift, colours, n=8):
    """A spread wing: long feathers, then two ranks of coverts and the arm."""
    for rank, (reach, wide, m) in enumerate(((1.0, .15, n), (.66, .13, n - 1), (.40, .11, n - 2))):
        for i in range(m, -1, -1):
            q = i / m
            root = np.array([x + way * s * (.15 + 1.35 * q), y - s * lift * math.sin(q * 1.9) * .62])
            a = math.radians(100 - 88 * q ** 1.2)
            long = s * reach * (1.15 + .75 * q)
            e = root + long * np.array([way * math.cos(a), math.sin(a) - lift * .55 * q])
            p.leaf(smooth([root, (root + e) / 2 + [way * .06 * s, .05 * s], e], 16), wide * s, colours[(rank + (i % 2 if rank == 1 else 0)) % len(colours)], line=.032, hatch=.8)
    q = np.linspace(0, 1, 24)
    p.strap(np.stack([x + way * s * (.05 + 1.48 * q), y - s * lift * np.sin(q * 1.9) * .62], 1), lambda u: s * (.19 - .10 * u), colours[-1])


def robe(p, x, top, foot, w, c, trim, folds=5):
    """A standing gown, wider at the hem."""
    q = np.linspace(0, 1, 26)
    side = np.stack([w * (.38 + .62 * q ** 1.4), top + (foot - top) * q], 1)
    hem = np.stack([np.linspace(w, -w, 30), foot + .10 * np.abs(np.sin(np.linspace(0, math.pi * folds, 30)))], 1)
    p.area(np.concatenate([side, hem, (side * [-1, 1])[::-1]]) + [x, 0], c, bevel=.45, relief=.34)
    for k in np.linspace(-.72, .72, folds):
        pen(p, [(x + k * w * .42, top + (foot - top) * .34), (x + k * w * .72, top + (foot - top) * .7), (x + k * w, foot)], .048)
    p.strap(hem[2:-2] + [x, -.14], .07, trim, line=.026)


def dome(p, x, y, w, h, c, cells=True, **k):
    t = np.linspace(math.pi, TAU, 50)
    p.area(np.stack([x + w * np.cos(t), y + h * np.sin(t)], 1), c, bevel=min(w, h) * .7, relief=min(w, h) * .5, **k)


# --------------------------------------------------------------------------
# No alignment: the margins of old books
# --------------------------------------------------------------------------

@art(-3.6, -4.6, 4.6, .8, "The cockatrice of the bestiaries: a cock before, a serpent behind.")
def cockatrice(p):
    M, S, G, P = p.paints
    tail = smooth([(.6, -1.6), (1.9, -.7), (3.1, -.55), (3.7, -1.5), (3.0, -2.3), (2.4, -1.75)], 90)
    p.strap(tail, lambda u: .62 * np.clip(1 - u, 0, 1) ** .7 + .05, M)
    scales(p, tail, lambda u: .62 * np.clip(1 - u, 0, 1) ** .7 + .05, .28, .1, .95)
    p.area(np.array([(-.05, -.2), (.35, -.02), (-.05, .2)]) @ [[-1, 0], [0, 1]] + tail[-1], S, bevel=.05, relief=.05)
    for x in (-.35, .45):
        p.strap([(x, -1.0), (x + .08, -.12)], .11, G)
        for k in (-.45, -.12, .25):
            p.strap(smooth([(x + .06, -.16), (x + .06 + k * .6, -.08), (x + .06 + k, .06)], 10), lambda u: .07 * (1.05 - u), G, line=.026)
    blob(p, [(-1.3, -2.1), (-.6, -2.5), (.7, -2.3), (1.3, -1.6), (.6, -.8), (-.6, -.8), (-1.3, -1.4)], S, bevel=.7, relief=.5)
    wing(p, .1, -2.0, .95, 1, 1.1, (M, G, mix(M, P, .3)), 6)
    p.strap(smooth([(-.8, -1.7), (-1.45, -2.4), (-1.3, -3.3)], 30), lambda u: .58 - .26 * u, S)
    for k in range(7):
        y = -1.75 - .22 * k
        p.leaf([(-1.0 - .06 * k, y - .2), (-1.05 - .03 * k, y + .15), (-.85 - .05 * k, y + .55)], .14, G if k % 2 else mix(S, P, .3), line=.028)
    p.ball(-1.35, -3.4, .42, S)
    for x, y in ((-1.62, -3.85), (-1.35, -4.02), (-1.08, -3.92), (-.86, -3.70)):
        p.ball(x, y, .19, M, ry=.27, line=.034)
    p.area([(-1.65, -3.52), (-2.40, -3.25), (-1.66, -3.16)], G, bevel=.07, relief=.07)
    p.ball(-1.70, -2.90, .15, M, ry=.27, line=.034)
    eye(p, -1.45, -3.48, .12, -1)
    ground(p, -2.6, 3.8, .14)


@art(-4.2, -3.6, 4.4, 1.6, "A bookworm grown fat on old charts, halfway through another.")
def chartworm(p):
    M, S, G, P = p.paints
    page = mix(P, WHITE, .35)
    p.area(smooth([(-3.6, -.9), (-1, -1.15), (1.6, -.85), (3.9, -1.1), (3.7, 1.0), (1.4, 1.2), (-1.2, .95), (-3.8, 1.15)], 90, True), page, bevel=.1, relief=.06)
    for pts in ([(-3.1, .0), (-2.4, -.45), (-1.7, .2), (-1.5, .7)], [(1.9, -.6), (2.4, -.1), (3.2, -.2), (3.4, .4)], [(-.4, .55), (.6, .3), (1.7, .75)]):
        pen(p, pts, .045)
    for x, y in ((-2.7, .45), (2.6, .5), (2.9, -.65)):
        p.area(np.array([(-.22, .12), (0, -.24), (.22, .12)]) + [x, y], mix(S, P, .4), relief=0, line=.030, hatch=.5)
    p.area(oval(.95, .38) + [.55, .05], mix(p.t.ink, S, .2), relief=0, hatch=0)
    q = smooth([(.75, .25), (1.0, -.9), (.35, -1.7), (-.7, -1.75), (-1.35, -2.3)], 60)
    for i in range(0, 60, 6):
        w = .50 + .05 * math.sin(i)
        p.ball(q[i][0], q[i][1], w, mix(G, P, .25) if i // 6 % 2 else mix(G, P, .45), line=.046)
    p.area(smooth([(.05, .35), (.3, .18), (.55, .36), (.85, .20), (1.1, .38), (1.4, .22), (1.5, .5), (.6, .62), (-.1, .5)], 50, True), page, relief=0, hatch=0, line=.034)
    p.ball(-1.55, -2.45, .62, mix(G, M, .3), line=.05)
    for x in (-1.85, -1.32):                                     # its spectacles
        p.ball(x, -2.55, .23, mix(P, WHITE, .6), line=.060, hatch=0)
        p.ball(x - .05, -2.53, .08, p.t.ink, line=0)
    p.stroke([(-1.65, -2.6), (-1.52, -2.6)], .05)
    p.area(rect(-2.35, -2.22, -1.75, -1.85), page, relief=0, hatch=0, line=.034)
    pen(p, [(-1.95, -2.08), (-1.6, -2.0), (-1.3, -2.12)], .05)
    for s in (-1, 1):
        q2 = smooth([(-1.55 + .15 * s, -3.0), (-1.6 + .35 * s, -3.3), (-1.55 + .55 * s, -3.35)], 12)
        p.strap(q2, .04, S, line=.022)


@art(-3.2, -4.8, 3.2, .9, "A fingerpost at a crossroads. The bird knows which arm is lying.")
def crossroads(p):
    M, S, G, P = p.paints
    wood = mix(G, S, .5)
    p.strap([(0, .1), (.05, -3.9)], .17, wood)
    for y, way, long, t in ((-3.3, -1, 2.1, .06), (-2.55, 1, 2.3, -.05), (-1.8, -1, 1.6, -.08)):
        q = move([(-.35, -.26), (long, -.26), (long + .35, 0), (long, .26), (-.35, .26)], 0, y, 1, way, t)
        p.area(q, mix(wood, P, .25), bevel=.06, relief=.07)
        for k in np.arange(.2, long - .1, .30):
            a = move([(k, -.10), (k + .10, .10), (k + .19, -.06)], 0, y, 1, way, t)
            p.stroke(a, .036, M)
    dark = mix(S, p.t.ink, .6)
    p.leaf(smooth([(.25, -4.15), (.75, -3.95), (1.15, -3.85)], 14), .16, dark)
    p.area(smooth([(-.35, -4.35), (0, -4.42), (.5, -4.2), (.45, -3.95), (.05, -3.85), (-.25, -4.0)], 40, True), dark, bevel=.2, relief=.16)
    p.area([(-.33, -4.38), (-.68, -4.24), (-.33, -4.20)], G, bevel=.04, relief=.04, line=.03)
    eye(p, -.18, -4.28, .06, -1)
    rock(p, -.4, .2, .6, .35, mix(P, M, .35)), rock(p, .5, .22, .5, .28, mix(P, M, .3))
    for d in (-1, 1):
        pen(p, [(d * .5, .3), (d * 1.5, .05), (d * 2.9, .0)], .06), pen(p, [(d * .3, .6), (d * 1.6, .35), (d * 3.0, .3)], .06)
    tuft(p, -1.9, .1), tuft(p, 1.9, .15)


@art(-5, -2.4, 4.6, 2.4, "A blazing star, drawn with a face as the almanacs had it.")
def comet(p):
    M, S, G, P = p.paints
    for i, k in enumerate(np.linspace(-1, 1, 9)):
        t = np.linspace(0, 1, 40)
        q = np.stack([-1.9 + (6.2 - 1.5 * abs(k)) * t, k * (.75 + .95 * t) + .16 * np.sin(t * 8 + i) * t], 1)
        p.strap(q, lambda u: .26 * np.clip(1 - u, 0, 1) ** .7 + .012, (G, M, mix(G, P, .5))[i % 3], line=.038, hatch=.6)
    a = np.arange(28) * TAU / 28
    p.area(np.stack([-2.6 + np.where(np.arange(28) % 2, 1.18, 1.75) * np.cos(a), np.where(np.arange(28) % 2, 1.18, 1.75) * np.sin(a)], 1), G, bevel=.12, relief=.10)
    p.ball(-2.6, 0, 1.05, mix(P, G, .35), line=.05)
    for s in (-1, 1):
        p.leaf([(-2.6 + s * .18, -.20), (-2.6 + s * .42, -.32), (-2.6 + s * .68, -.18)], .10, WHITE, line=.034, hatch=0)
        p.ball(-2.62 + s * .42, -.23, .06, p.t.ink, line=0)
        pen(p, [(-2.6 + s * .12, -.42), (-2.6 + s * .42, -.62), (-2.6 + s * .76, -.42)], .07)
    pen(p, [(-2.58, -.2), (-2.72, .14), (-2.56, .18)], .05)
    p.ball(-2.6, .47, .14, mix(M, p.t.ink, .3), ry=.11, line=.034)
    for x, y, r in ((-4.5, -1.7, .24), (3.6, -1.9, .2), (-4.2, 1.8, .2), (1.2, 2.05, .18)):
        p.area(star8(x, y, r, .4), G, relief=0, line=.026)


@art(-3.6, -3.4, 3.6, 2, "The moon as a ferry, with one star for a lantern.")
def moonferry(p):
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .5)
    t = np.linspace(-.10 * math.pi, 1.10 * math.pi, 60)
    out, inn = np.stack([2.7 * np.cos(t), -.6 + 2.0 * np.sin(t)], 1), np.stack([2.35 * np.cos(t[::-1]), -.95 + 1.15 * np.sin(t[::-1])], 1)
    p.area(np.concatenate([out, inn]), G, bevel=.4, relief=.3)
    for x, y, r in ((-1.3, .55, .16), (.2, .85, .22), (1.4, .5, .13), (-.5, .95, .10)):
        p.ball(x, y, r, mix(G, S, .25), line=.028)
    p.strap([(0, .25), (0, -2.7)], .07, mix(S, G, .4))
    bellied(p, square_sail(0, -2.55, 1.1, 1.75, .2), pale, .5, 4)
    p.strap([(-1.25, -2.6), (1.25, -2.6)], .06, S, line=.030)
    p.area(star8(0, -1.75, .42, .45), M, bevel=.05, relief=.05)
    p.strap(smooth([(-2.55, -1.2), (-3.0, -1.7), (-2.85, -2.2)], 18), .05, S, line=.026)
    p.area(star8(-2.8, -2.45, .34, .42), G, bevel=.05, relief=.05)
    scrollcloud(p, [(-2.3, 1.25, .38, 1), (-1.65, 1.35, .32, -1), (1.5, 1.4, .34, 1), (2.2, 1.25, .40, -1)], pale, [([(-1.8, 1.55), (0, 1.75), (1.6, 1.55)], .16)])


# --------------------------------------------------------------------------
# Imperial
# --------------------------------------------------------------------------

@art(-4.2, -5.4, 3.8, .8, "A gatehouse dog with three heads, who agree about nothing.")
def threehound(p):
    M, S, G, P = p.paints
    c = mix(S, P, .15)
    p.strap(smooth([(1.6, -1.8), (2.5, -2.1), (2.9, -2.9), (2.5, -3.2)], 30), lambda u: .17 - .11 * u, c)
    body(p, c, G, (-2.5, -2.1, -2.2), 1.55, -1.05, .24, 3)
    for (hx, hy), tn, tone in (((-1.55, -3.7), -.30, .22), ((-2.9, -1.95), .25, .12), ((-2.55, -3.0), 0, 0)):
        k = mix(c, p.t.ink, tone)
        p.strap(smooth([(-1.0, -1.85), ((hx - 1.0) / 2 - .1, (hy - 1.85) / 2 - .15), (hx + .35, hy + .1)], 26), lambda u: .56 - .22 * u, k)
        H = lambda q: move(q, hx, hy, .95, 1, tn)
        p.leaf(H([(.28, -.32), (.42, -.7), (.22, -1.0)]), .17, k, line=.04)
        p.area(H([(-.15, .18), (-.75, .22), (-1.12, .40), (-.62, .56), (.15, .45)]), k, bevel=.12, relief=.10)
        p.area(H(smooth([(.45, .1), (.40, -.38), (0, -.52), (-.35, -.30), (-1.05, -.18), (-1.22, .02), (-1.05, .18), (-.3, .25), (.2, .42)], 60, True)), k, bevel=.25, relief=.2)
        tooth_row(p, H(np.array([(-1.0, .17), (-.8, .2), (-.6, .21), (-.4, .22), (-.2, .23)])), .12, WHITE, -1)
        e = H([(-.18, -.18), (-1.15, -.08)])
        eye(p, *e[0], .09, -1), p.ball(*e[1], .08, p.t.ink, line=0)
        a = H([(.42, -.45), (.62, .0), (.45, .55)])
        p.strap(smooth(a, 16), .10, M, line=.034)
    ground(p, -2.6, 2.6)


@art(-4, -4.6, 4, .9, "A triumphal arch nobody remembers the reason for.")
def brokenarch(p):
    M, S, G, P = p.paints
    st, green = mix(P, G, .25), mix(S, (104, 122, 66), .6)
    t = np.linspace(math.pi, TAU, 26)
    hole = np.concatenate([np.stack([1.0 * np.cos(t), -2.1 + 1.0 * np.sin(t)], 1), [(1.0, .1), (-1.0, .1)]])
    out = [(-2.6, .1), (-2.6, -4.0), (-.7, -4.0), (-.3, -3.75), (.2, -4.05), (.8, -3.6), (1.5, -3.8), (1.8, -3.15), (2.45, -3.0), (2.2, -2.3), (2.6, -1.9), (2.6, .1)]
    p.area(out, st, holes=[hole], bevel=.08, relief=.09)
    p.area(rect(-2.8, -4.15, -.9, -3.92), st, bevel=.06, relief=.08), p.area(rect(-2.8, -3.2, -.75, -3.05), st, bevel=.05, relief=.06)
    for k in range(9):
        a = math.pi * (1 + (k + .5) / 9)
        p.stroke([(1.02 * math.cos(a), -2.1 + 1.02 * math.sin(a)), (1.38 * math.cos(a), -2.1 + 1.38 * math.sin(a))], .03)
    p.stroke(np.stack([1.4 * np.cos(t), -2.1 + 1.4 * np.sin(t)], 1), .035)
    p.ball(-1.8, -2.4, .42, G, line=.04), p.device(-1.8, -2.4, .34, M)
    for sx in (-1, 1):
        for x in (1.35, 2.25):
            p.strap([(sx * x, -.2), (sx * x, -1.75 if x < 2 or sx < 0 else -1.4)], .13, st)
        p.area(rect(sx * 1.8 - .75, -.22, sx * 1.8 + .75, .12), st, bevel=.06, relief=.07)
    for x, y, r in ((.9, .1, .35), (3.1, .1, .4), (-.2, .15, .25)):
        p.area(move(rect(-r, -r * .8, r, r * .5), x, y - .1, 1, 1, x * .3), st, bevel=.07, relief=.08)
    for pts in ([(-2.5, -3.9), (-2.75, -3.0), (-2.5, -2.2), (-2.7, -1.3)], [(2.4, -2.9), (2.1, -2.2), (2.5, -1.5)]):
        q = smooth(pts, 30)
        p.strap(q, .035, green, line=.022)
        for i in range(2, len(q), 4):
            p.leaf([q[i], q[i] + [.12 * (-1) ** i, .1], q[i] + [.26 * (-1) ** (i // 4), .2]], .09, green, line=.024)
    ground(p, -3.6, 3.7, .25)


@art(-3.6, -4.6, 3.6, 1.6, "A legion's standard, planted and forgotten, with a wren's nest on it.")
def standard(p):
    M, S, G, P = p.paints
    p.strap([(0, .5), (0, -3.6)], .09, mix(G, S, .5))
    p.strap([(-1.35, -2.95), (1.35, -2.95)], .07, G)
    q = np.linspace(-1.15, 1.15, 40)
    low = np.stack([q, -.75 + .12 * np.sin(q * 5)], 1)
    p.area(np.concatenate([[(-1.15, -2.88), (1.15, -2.88)], low[::-1]]), M, bevel=.1, relief=.06)
    for x in np.linspace(-1.1, 1.1, 9):
        p.strap([(x, -.78), (x, -.42)], .05, G, line=.024)
    p.area(oval(.70, .70) + [0, -1.85], G, bevel=.12, relief=.12), p.area(oval(.55, .55) + [0, -1.85], P, relief=0), p.device(0, -1.85, .48, M)
    for s in (-1, 1):
        for k in range(8):
            a = math.pi / 2 - s * (.35 + .30 * k)
            o = np.array([.62 * math.cos(a), -3.62 + .62 * math.sin(a)])
            p.leaf([o, o + [s * .16, -.14], o + [s * .16, -.38]], .11, mix(S, (104, 122, 66), .5), line=.026)
    p.area(smooth([(-.45, -4.0), (.45, -4.0), (.3, -3.7), (-.3, -3.7)], 24, True), mix(G, S, .6), bevel=.1, relief=.1)
    p.area(smooth([(-.34, -4.18), (-.1, -4.32), (.22, -4.12), (.48, -4.34), (.24, -3.95), (-.12, -3.95)], 34, True), mix(S, G, .5), bevel=.1, relief=.1, line=.034)
    p.area([(-.32, -4.18), (-.52, -4.14), (-.30, -4.08)], G, relief=0, line=.026), p.ball(-.2, -4.16, .035, p.t.ink, line=0)
    p.area(smooth([(-1.9, .75), (-1.2, .2), (0, .0), (1.1, .25), (2.0, .75)], 40).tolist() + [[2.0, .85], [-1.9, .85]], mix(P, G, .3), bevel=.2, relief=.15)
    tuft(p, -1.5, .7), tuft(p, 1.4, .72)
    ground(p, -2.6, 2.7, .95, 2)


# --------------------------------------------------------------------------
# House Hlaalu
# --------------------------------------------------------------------------

@art(-4.2, -4.6, 3.6, .9, "The kiln tortoise: its shell is a brick oven, and potters follow it about.")
def kilntortoise(p):
    M, S, G, P = p.paints
    skin, brick = mix(M, P, .15), mix(S, P, .25)
    for x in (-1.0, 1.5):
        limb(p, x, -.9, .34, mix(skin, p.t.ink, .25), G, 3)
    p.strap(smooth([(-1.6, -.9), (-2.4, -1.15), (-2.9, -1.6)], 24), lambda u: .42 - .10 * u, skin)
    p.area(smooth([(-2.6, -2.0), (-3.1, -2.15), (-3.65, -1.85), (-3.75, -1.55), (-3.2, -1.35), (-2.6, -1.4)], 50, True), skin, bevel=.25, relief=.2)
    eye(p, -3.2, -1.85, .10, -1), pen(p, [(-3.7, -1.62), (-3.3, -1.55), (-3.0, -1.65)], .04)
    scrollcloud(p, [(.6, -3.55, .30, 1), (.95, -3.95, .38, -1), (1.55, -4.0, .30, 1)], mix(P, WHITE, .3), [([(1.5, -3.85), (2.3, -3.7), (3.2, -4.0)], .16)])
    p.area(rect(-.05, -3.4, .65, -2.7), brick, bevel=.06, relief=.07), p.area(rect(-.15, -3.5, .75, -3.3), G, bevel=.05, relief=.06)
    t = np.linspace(math.pi, TAU, 50)
    dome(p, .2, -.65, 2.15, 2.4, brick)
    for r in range(1, 7):                                        # courses of brick
        y = -.65 - .33 * r
        w = 2.15 * math.sqrt(max(0, 1 - ((y + .65) / 2.4) ** 2))
        p.stroke([(.2 - w + .05, y), (.2 + w - .05, y)], .026)
        for x in np.arange(.2 - w + .25 + .22 * (r % 2), .2 + w - .1, .46):
            p.stroke([(x, y), (x, y + .30)], .024)
    a = np.concatenate([np.stack([.1 + .62 * np.cos(t), -1.15 + .72 * np.sin(t)], 1), [(.72, -.68), (-.52, -.68)]])
    p.area(a * 1.0, mix(G, P, .2), bevel=.05, relief=.06)
    p.area((a - [.1, -.9]) * .78 + [.1, -.88], mix(p.t.ink, S, .3), relief=0, hatch=0)
    for k in (-.25, .0, .25):
        p.leaf(smooth([(.1 + k, -.74), (.05 + k, -1.05), (.16 + k, -1.35 + abs(k))], 12), .13, S if k else G, line=.026)
    p.strap(smooth([(-2.05, -.62), (.2, -.48), (2.45, -.62)], 30), .16, G)
    for x in (-1.55, 1.95):
        limb(p, x, -.75, .38, skin, G, 3)
    ground(p, -2.9, 3.0)


@art(-3.4, -3.4, 3.8, .9, "The purse toad. It swallows coins and will not say whose.")
def pursetoad(p):
    M, S, G, P = p.paints
    c, bag = mix(M, P, .1), mix(S, P, .15)
    for s in (-1, 1):
        p.strap(smooth([(s * 1.3, -.9), (s * 2.3, -1.3), (s * 2.2, -.35), (s * 1.6, -.1)], 30), lambda u: .42 - .16 * u, c)
        for k in (-.35, 0, .35):
            p.leaf([(s * 1.7, -.08), (s * 2.1, .02 + .05 * k), (s * (2.5 + k * .4), .12)], .10, c, line=.03)
    blob(p, [(-1.7, -.6), (-1.6, -1.7), (-1.1, -2.35), (0, -2.5), (1.1, -2.35), (1.6, -1.7), (1.7, -.6), (0, .05)], c, bevel=.9, relief=.6)
    p.area(smooth([(-1.0, -1.45), (-.4, -1.35), (.4, -1.35), (1.0, -1.45), (1.2, -.55), (0, .02), (-1.2, -.55)], 60, True), bag, bevel=.4, relief=.32)
    for k in np.linspace(-.7, .7, 6):
        pen(p, [(k, -1.35), (k * 1.15, -1.0), (k * 1.1, -.65)], .036)
    p.strap(smooth([(-1.05, -1.42), (0, -1.28), (1.05, -1.42)], 24), .075, G)
    for s in (-1, 1):
        p.strap(smooth([(0, -1.28), (s * .25, -1.0), (s * .18, -.72)], 14), .04, G, line=.024), p.ball(s * .18, -.68, .08, G, line=.026)
        p.ball(s * .85, -2.5, .42, c, line=.05), p.ball(s * .85, -2.52, .27, G, line=.04), p.area(oval(.20, .07) + [s * .85, -2.52], p.t.ink, relief=0, line=0)
        p.ball(s * .14, -2.12, .035, p.t.ink, line=0)
        limb(p, s * 1.05, -.7, .20, c, G, 3)
    pen(p, [(-1.3, -1.92), (0, -1.68), (1.3, -1.92)], .075)
    for x, y in ((-1.3, -1.55), (1.35, -1.45), (.4, -2.35), (-.35, -2.3)):
        p.ball(x, y, .08, mix(c, G, .5), line=.024)
    for x, y in ((2.7, .15), (3.1, .22), (2.9, -.02), (-2.7, .2), (3.35, .1)):
        p.ball(x, y, .24, G, ry=.12, line=.034)
    ground(p, -2.9, 3.4, .25, 2)


@art(-3.2, -4.6, 3.2, 1.4, "An owl with coins for eyes that audits the night.")
def ledgerowl(p):
    M, S, G, P = p.paints
    c, pale = mix(S, P, .2), mix(P, WHITE, .3)
    p.strap([(-2.7, -.05), (2.7, .02)], .15, mix(G, S, .6))
    for x in (-2.1, 2.2):
        p.leaf(smooth([(x, -.1), (x + .3, -.45), (x + .7, -.5)], 12), .16, M)
    for k in (-.3, 0, .3):
        p.leaf([(k, -.4), (k * 1.3, .3), (k * 1.7, .85)], .2, c)
    blob(p, [(-1.25, -1.6), (-1.2, -3.0), (-.6, -3.75), (.6, -3.75), (1.2, -3.0), (1.25, -1.6), (.6, -.25), (-.6, -.25)], c, bevel=.7, relief=.5)
    for r in range(5):
        for i in range(5 - r % 2):
            x = (i - (4 - r % 2) / 2) * .38
            p.leaf([(x, -2.1 + .34 * r), (x, -1.9 + .34 * r), (x, -1.62 + .34 * r)], .14, pale if (i + r) % 2 else mix(G, P, .4), line=.026)
    for s in (-1, 1):
        for k in range(4):
            p.leaf(smooth([(s * 1.0, -2.6 + .2 * k), (s * (1.4 - .05 * k), -1.7 + .25 * k), (s * (1.05 - .12 * k), -.6 + .15 * k)], 16), .2, M if k % 2 else mix(c, p.t.ink, .2))
        p.leaf([(s * .55, -3.5), (s * .95, -3.85), (s * 1.12, -4.25)], .19, c)
        p.ball(s * .50, -3.05, .50, pale, line=.044)
        for a in np.arange(0, TAU, TAU / 14):
            p.stroke([(s * .50 + .36 * math.cos(a), -3.05 + .36 * math.sin(a)), (s * .50 + .47 * math.cos(a), -3.05 + .47 * math.sin(a))], .026)
        p.ball(s * .50, -3.05, .33, G, line=.04), p.area(rect(s * .50 - .09, -3.14, s * .50 + .09, -2.96), p.t.ink, relief=0, line=0)
        for k in (-.14, .02, .18):
            p.leaf([(s * .42 + k, -.28), (s * .42 + k, -.08), (s * .42 + k, .14)], .08, G, line=.026)
    p.area([(-.14, -2.92), (.14, -2.92), (0, -2.45)], G, bevel=.06, relief=.07)
    p.area(move(rect(-.7, -.1, .7, .85), 1.35, .02, 1, 1, .1), pale, bevel=.05, relief=.05)
    for k in range(4):
        p.stroke(move([(-.5, .1 + .18 * k), (.5 - .15 * (k % 2), .1 + .18 * k)], 1.35, .02, 1, 1, .1), .03)


# --------------------------------------------------------------------------
# House Redoran
# --------------------------------------------------------------------------

@art(-4.2, -5.4, 3.4, 1.2, "The cinder heron, which fishes in lava vents. Its feathers are banked coals.")
def cinderheron(p):
    M, S, G, P = p.paints
    coal = mix(S, p.t.ink, .45)
    for x, k in ((-.1, -.15), (.55, .12)):
        p.strap(smooth([(x, -1.6), (x + k, -.8), (x - .05, .52)], 24), .055, coal, line=.026)
        for d in (-.42, -.1, .22):
            p.stroke([(x - .05, .50), (x - .05 + d, .64)], .06, coal)
        p.ball(x + k * .95, -.8, .09, coal, line=.026)
    for i, a in enumerate(np.linspace(.12, .95, 5)):
        p.leaf(smooth([(.9, -2.0), (1.7, -2.0 + a * .6), (2.5, -2.0 + a * 1.5)], 18), .21, (M, coal, G)[i % 3])
    blob(p, [(-1.0, -2.5), (-.1, -2.95), (1.0, -2.55), (1.5, -1.95), (.6, -1.45), (-.5, -1.6)], coal, bevel=.55, relief=.42)
    for r in range(3):                                           # embers show between the feathers
        for i in range(5 - r):
            x, y = -.45 + .42 * i + .2 * r, -2.55 + .32 * r + .05 * i
            p.leaf([(x - .1, y), (x + .22, y + .08), (x + .58, y + .22)], .17, (coal, mix(M, coal, .3))[(i + r) % 2], line=.034)
            p.leaf([(x + .12, y + .08), (x + .3, y + .12), (x + .5, y + .2)], .05, G, line=.016, hatch=0)
    neck = smooth([(-.7, -2.3), (-1.4, -2.7), (-1.0, -3.55), (-1.55, -4.35)], 50)
    p.strap(neck, lambda u: .30 - .14 * u, coal)
    p.ball(-1.62, -4.45, .27, coal), p.area([(-1.80, -4.62), (-3.45, -4.15), (-1.76, -4.28)], G, bevel=.07, relief=.07)
    for k in range(3):
        p.leaf(smooth([(-1.5, -4.6), (-.9, -4.85 + .12 * k), (-.35, -4.75 + .25 * k)], 16), .08, M, line=.026)
    eye(p, -1.68, -4.50, .08, -1)
    for x, w, h in ((-2.5, .75, .5), (1.9, .7, .45)):
        rock(p, x, .55, w, h, mix(S, P, .2)), p.ball(x, .55 - h * .92, w * .42, M, ry=.12, line=.04)
        for k in (-.15, .12):
            p.leaf(smooth([(x + k, .5 - h), (x + k - .08, .2 - h), (x + k + .06, -.1 - h)], 12), .10, G if k > 0 else M, line=.026)
    ground(p, -3.3, 2.8, .55)


@art(-3.2, -5, 3.2, 3, "The helm beetle. Smiths copied their shoulder plates from it, or so smiths say.")
def helmbeetle(p):
    M, S, G, P = p.paints
    dark = mix(M, p.t.ink, .35)
    for s in (-1, 1):
        for y, dy in ((-1.0, -.9), (.0, .1), (.9, 1.1)):
            p.strap(smooth([(s * .9, y), (s * 1.9, y + dy * .6 - .2), (s * 2.3, y + dy), (s * 2.7, y + dy * 1.5 + .2)], 30), lambda u: .15 - .10 * u, dark)
        q = smooth([(s * .25, -2.3), (s * 1.3, -3.0), (s * 1.35, -4.0), (s * .55, -4.6)], 50)
        p.strap(q, lambda u: .26 - .19 * u, G, line=.05)
        for i in (24, 34):
            n = normals(q)[i] * -s
            p.area([q[i] - [0, .12], q[i] - n * .42, q[i] + [0, .12]], G, bevel=.05, relief=.05)
    for s in (-1, 1):
        t = np.linspace(0, 1, 40)
        side = np.stack([s * 1.45 * np.sin(math.pi * (.12 + .86 * t)) ** .7, -1.05 + 3.35 * t], 1)
        p.area(np.concatenate([[(s * .02, -1.1)], side, [(s * .02, 2.35)]]), M, bevel=.55, relief=.42)
        for y in np.arange(-.65, 1.9, .42):
            w = 1.45 * math.sin(math.pi * (.12 + .86 * (y + 1.05) / 3.35)) ** .7
            pen(p, [(s * .06, y + .10), (s * w * .6, y + .12), (s * w * .96, y - .08)], .05)
            for k in (.35, .55):
                p.stroke([(s * w * k, y - .06), (s * w * k, y + .24)], .055, G)
    p.area(smooth([(-1.25, -1.05), (-1.1, -1.85), (0, -2.15), (1.1, -1.85), (1.25, -1.05), (0, -.85)], 60, True), dark, bevel=.3, relief=.26)
    p.device(0, -1.45, .40, G)
    p.area(smooth([(-.65, -2.0), (-.55, -2.5), (0, -2.65), (.55, -2.5), (.65, -2.0), (0, -1.9)], 50, True), M, bevel=.2, relief=.18)
    for s in (-1, 1):
        p.ball(s * .52, -2.3, .12, P, line=.034)
        p.stroke(smooth([(s * .35, -2.55), (s * .7, -3.1), (s * .5, -3.5)], 16), .04)


@art(-3, -5, 3, 1.2, "A dust devil, with the things it has picked up.")
def dustdevil(p):
    M, S, G, P = p.paints
    dun = mix(P, S, .30)
    t = np.linspace(0, 1, 9)
    for i in range(9):                                           # hoops, wide at the top
        y, w = .5 - 4.7 * t[i], .28 + 1.9 * t[i] ** 1.3
        x = .35 * math.sin(t[i] * 5)
        a = np.linspace(-.25, math.pi + .25, 40)
        q = np.stack([x + w * np.cos(a), y + w * .20 * np.sin(a)], 1)
        b = np.stack([x + w * np.cos(-a), y + w * .20 * np.sin(-a)], 1)
        p.strap(b, .10 + .10 * t[i], mix(dun, p.t.ink, .2), line=.036)
        p.strap(q, .17 + .15 * t[i], dun if i % 2 else mix(dun, WHITE, .25), line=.046)
        p.stroke(q[6:-6] + [0, .04], tapered(28, .036))
    p.area(move(rect(-.3, -.2, .3, .2), 1.5, -2.9, 1, 1, .6), G, bevel=.05, relief=.06)
    p.leaf([(-1.6, -1.6), (-1.3, -1.8), (-.9, -1.75)], .13, M), p.leaf([(1.3, -1.1), (1.55, -1.3), (1.9, -1.2)], .12, S)
    p.area(move([(-.3, .15), (0, -.35), (.3, .15)], -1.7, -3.1, 1, 1, -.5), M, bevel=.08, relief=.08)      # somebody's hat
    p.strap(move([(-.55, .16), (.55, .16)], -1.7, -3.1, 1, 1, -.5), .06, M)
    scrollcloud(p, [(-.7, .55, .30, 1), (0, .65, .34, -1), (.7, .55, .28, -1)], dun, [([(-.6, .8), (-1.6, .95), (-2.5, .8)], .14), ([(.6, .8), (1.6, .95), (2.5, .8)], .14)])


# --------------------------------------------------------------------------
# House Telvanni
# --------------------------------------------------------------------------

@art(-4.6, -3.6, 4.6, 3.6, "The inkwell moth. Its wings are marbled like endpapers and it drinks from the desk.")
def inkmoth(p):
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .2)
    for s in (-1, 1):
        for pts, c, ctr in (([(.25, .1), (1.5, .2), (2.6, 1.0), (2.75, 2.0), (2.0, 2.75), (1.5, 2.3), (1.1, 2.9), (.45, 1.6)], S, (1.55, 1.45)),
                            ([(.2, -.4), (1.2, -2.0), (2.9, -2.9), (4.1, -2.7), (3.9, -1.4), (3.0, -.2), (1.4, .35)], M, (2.45, -1.35))):
            q = smooth(np.array(pts) * [s, 1], 110, True)
            box, inside = p.area(q, c, bevel=.25, relief=.14, line=.055)
            _, x, y = p.window(*q.min(0), *q.max(0))
            d = np.hypot((x - s * ctr[0]) * .9, y - ctr[1])      # combed marbling round an eye
            w = d + .16 * np.sin(np.arctan2(y - ctr[1], s * (x - s * ctr[0])) * 7)
            for k, tone in ((.95, pale), (1.35, G)):
                tint(p, box, (np.abs(w - k) < .09) & (inside > .12), c, tone)
            ink_on(p, box, (np.abs(((w * 5) % 1) - .5) < .055) * (inside > .10) * (w > .55) * .75)
            p.ball(s * ctr[0], ctr[1], .40, pale, line=.044), p.ball(s * ctr[0], ctr[1], .25, G, line=.034), p.ball(s * ctr[0], ctr[1], .10, p.t.ink, line=0)
        q = np.concatenate([smooth([(s * .12, -1.0), (s * .5, -1.9), (s * 1.0, -2.6)], 24), curl(s * 1.0, -2.85, .25, .05, math.pi / 2, -s * 1.3, 24)])
        p.strap(q, lambda u: .055 - .03 * u, G, line=.026)
    for k in range(7, -1, -1):
        p.ball(0, .1 + .30 * k, .33 - .028 * k, mix(P, M, .35) if k % 2 else mix(G, P, .3), ry=.24, line=.038)
    p.ball(0, -.35, .46, mix(P, M, .25), ry=.50), p.ball(0, -.95, .30, M)
    for s in (-1, 1):
        p.ball(s * .20, -1.0, .10, G, line=.03)
    p.stroke(np.concatenate([smooth([(0, -1.2), (.05, -1.5)], 6), curl(-.12, -1.55, .17, .03, 0, -1.4, 26)]), .04)


@art(-3.8, -4.2, 4, .9, "The lamp snail. Something has moved into the shell and left a light on.")
def lampsnail(p):
    M, S, G, P = p.paints
    skin = mix(S, P, .3)
    p.area(smooth([(-3.0, -.1), (-2.2, -.55), (0, -.7), (2.0, -.55), (3.6, .05), (1.5, .2), (-2.2, .2)], 80, True), skin, bevel=.3, relief=.24)
    p.strap(smooth([(-1.7, -.35), (-2.5, -.9), (-2.75, -1.7)], 26), lambda u: .46 - .12 * u, skin)
    for k in (-.18, .16):
        q = smooth([(-2.8 + k, -1.85), (-3.0 + k * 1.6, -2.4), (-2.95 + k * 2.6, -2.85)], 18)
        p.strap(q, .06, skin, line=.03), eye(p, *q[-1], .14, -1)
    p.ball(.55, -1.9, 1.62, M, line=.06)
    r = curl(.55, -1.9, 1.55, .12, .9, 2.3, 140)
    p.stroke(r, np.linspace(.085, .035, 140))
    for i in range(6, 105, 7):
        a = r[i]
        d = (np.array([.55, -1.9]) - a) * .22
        p.stroke([a, a + d], .034)
    p.area(rect(.28, -3.85, .82, -3.3), mix(M, S, .5), bevel=.08, relief=.09), p.area(rect(.1, -4.0, 1.0, -3.75), G, bevel=.06, relief=.07)
    for x, y, s in ((-.25, -2.15, .24), (1.25, -2.35, .24), (.5, -1.15, .26)):      # round lit windows
        p.ball(x, y, s, G, line=.055, hatch=.2), p.stroke([(x - s, y), (x + s, y)], .034), p.stroke([(x, y - s), (x, y + s)], .034)
    p.area(np.concatenate([np.stack([1.45 + .30 * np.cos(t := np.linspace(math.pi, TAU, 14)), -.95 + .35 * np.sin(t)], 1), [(1.75, -.42), (1.15, -.42)]]), S, bevel=.05, relief=.06), p.ball(1.63, -.70, .04, G, line=.02)
    pen(p, [(-3.05, -1.45), (-2.8, -1.35), (-2.55, -1.45)], .045)
    for k in np.linspace(-1.8, 2.6, 9):
        pen(p, [(k, -.35), (k + .1, -.15), (k, .08)], .032, 8)
    ground(p, -3.3, 3.6, .3, 2)


@art(-3.8, -5, 3.8, 1, "A glass orchard: one tree, grown crooked round a wizard's bottles.")
def bottletree(p):
    M, S, G, P = p.paints
    bark = mix(S, G, .3)
    limbs = [([(0, .3), (-.35, -1.0), (.25, -2.0), (0, -3.0)], .42), ([(.05, -1.7), (1.0, -2.3), (2.0, -2.1), (2.6, -2.8)], .22), ([(-.1, -1.2), (-1.2, -1.7), (-1.9, -2.7), (-2.8, -2.6)], .24), ([(0, -2.8), (-.6, -3.7), (-1.4, -3.8)], .15), ([(.05, -2.8), (.8, -3.7), (1.6, -3.7)], .15)]
    ends = []
    for pts, w in limbs:
        q = smooth(pts, 50)
        d = math.copysign(1, pts[-1][0] - .01)
        c = curl(q[-1][0], q[-1][1] - .26, .26, .05, math.pi / 2, -d * 1.3, 30)
        p.strap(np.concatenate([q, c[1:]]), lambda u, w=w: w * (1 - .82 * u), bark)
        ends += [q[-1], q[int(len(q) * .72)]]
    for i, (x, y) in enumerate(ends[2:] + [ends[0]]):
        c = (M, mix(p.t.water, WHITE, .2), G, mix(M, P, .5))[i % 4]
        d = .30 + .14 * (i % 3)
        p.stroke([(x, y), (x, y + d)], .026)
        y += d
        p.strap([(x, y), (x, y + .24)], .085, c, line=.032)
        p.ball(x, y + .50, .29, c, ry=.32, line=.044, hatch=.7), p.ball(x, y - .02, .09, G, ry=.07, line=.026)
        pen(p, [(x - .15, y + .40), (x - .18, y + .52), (x - .12, y + .66)], .05, 8, WHITE)
    for s, x in ((-1, -.9), (1, .95), (-1, -1.6), (1, 1.6)):
        p.strap(smooth([(s * .15, .1), (x * .7, .25), (x, .62)], 16), lambda u: .20 * (1.05 - u), bark)
    for x, y in ((-.18, -.55), (.10, -1.55)):
        p.ball(x, y, .15, mix(bark, p.t.ink, .5), ry=.21, line=.04)
    ground(p, -3.0, 3.0, .62, 2)


# --------------------------------------------------------------------------
# House Indoril
# --------------------------------------------------------------------------

@art(-4.2, -5.5, 4.2, 1.8, "The rain weigher, who measures storms in a pair of pans and is always a little short.")
def rainweigher(p):
    M, S, G, P = p.paints
    skin, pale = mix(p.t.water, P, .45), mix(P, WHITE, .5)
    for i in range(18):
        a = math.pi + (i + .5) * math.pi / 18
        p.leaf([(1.0 * math.cos(a), -3.5 + math.sin(a)), (1.25 * math.cos(a), -3.5 + 1.25 * math.sin(a)), (1.5 * math.cos(a), -3.5 + 1.5 * math.sin(a))], .11, G if i % 2 else M, line=.026)
    p.ball(0, -3.5, 1.02, mix(G, P, .4), line=.044, hatch=.3)
    for s in (-1, 1):                                            # four arms: two hold the beam, two rest
        p.strap(smooth([(s * .5, -2.3), (s * 1.2, -1.75), (s * .75, -1.05), (s * .2, -1.0)], 30), .15, skin)
        p.strap(smooth([(s * .55, -2.45), (s * 1.45, -2.7), (s * 1.75, -3.35)], 26), .16, skin)
        for y in (-2.62,):
            p.strap([(s * 1.15, y - .16), (s * 1.22, y + .18)], .06, G, line=.026)
    robe(p, 0, -1.55, .55, 1.35, M, G)
    blob(p, [(-.62, -2.45), (.62, -2.45), (.50, -1.6), (.55, -1.2), (-.55, -1.2), (-.50, -1.6)], skin, 60, bevel=.35, relief=.28)
    p.strap(smooth([(-.55, -2.45), (0, -2.0), (.55, -2.45)], 24), .09, G), p.ball(0, -1.98, .13, S)
    p.strap([(0, -2.4), (0, -2.8)], .19, skin), p.ball(0, -3.25, .52, skin, ry=.62)
    for s in (-1, 1):
        p.leaf([(s * .08, -3.28), (s * .23, -3.36), (s * .40, -3.28)], .06, WHITE, line=.032, hatch=0), pen(p, [(s * .06, -3.45), (s * .24, -3.56), (s * .42, -3.46)], .045)
        p.ball(s * .55, -3.05, .08, G, line=.024)
    pen(p, [(0, -3.3), (-.06, -3.05), (.05, -3.04)], .035), pen(p, [(-.14, -2.87), (0, -2.82), (.14, -2.87)], .05)
    p.area([(-.5, -3.65), (-.42, -4.1), (-.18, -3.9), (0, -4.45), (.18, -3.9), (.42, -4.1), (.5, -3.65)], G, bevel=.08, relief=.09)
    for s in (-1, 1):
        x = s * 2.75
        p.strap([(s * 1.62, -3.45), (x, -3.55)], .06, G, line=.03)
        for k in (-.6, 0, .6):
            p.stroke([(x, -3.5), (x + k, -2.0 - .15 * s)], .026)
        y = -1.98 - .15 * s
        if s < 0:
            billow(p, [(x - .4, y - .2, .27), (x, y - .42, .36), (x + .4, y - .2, .27)], mix(M, p.t.ink, .1), floor=y)
        else:
            billow(p, [(x - .35, y - .15, .22), (x, y - .30, .28), (x + .35, y - .15, .22)], pale, floor=y)
        p.area(np.stack([x + .8 * np.cos(t := np.linspace(0, math.pi, 24)), y + .32 * np.sin(t)], 1), G, bevel=.12, relief=.12)
        for k in np.linspace(-.6, .6, 6 if s < 0 else 3):
            for j in range(3):
                p.stroke([(x + k - .1 * j, y + .5 + .4 * j), (x + k - .16 - .1 * j, y + .74 + .4 * j)], [.055, .02], M)
    scrollcloud(p, [(-1.3, .9, .46, -1), (-.5, .75, .5, 1), (.45, .78, .5, -1), (1.3, .9, .46, 1)], pale, [([(-1.4, 1.2), (-2.6, 1.4), (-3.7, 1.2)], .18), ([(1.4, 1.2), (2.6, 1.4), (3.7, 1.2)], .18)])


@art(-4.2, -4.6, 3.8, 1.4, "The cloud elephant. When it bathes there is weather.")
def cloudelephant(p):
    M, S, G, P = p.paints
    c, pale = mix(P, WHITE, .35), mix(P, WHITE, .6)
    p.strap(smooth([(2.0, -2.3), (2.5, -1.7), (2.35, -1.0)], 18), .07, c, line=.034), p.leaf([(2.36, -1.05), (2.35, -.8), (2.45, -.55)], .12, M)
    for x in (-.8, 1.0):
        limb(p, x, -1.4, .40, mix(c, S, .25), G, 0, .04)
    blob(p, [(-1.9, -1.8), (-1.6, -2.9), (-.4, -3.3), (1.0, -3.15), (2.0, -2.5), (2.1, -1.3), (1.0, -.9), (-1.0, -.9)], c, bevel=.9, relief=.65)
    for x in (-1.35, 1.6):
        limb(p, x, -1.5, .44, c, G, 0, .02)
    p.area(smooth([(-.9, -3.25), (.3, -3.42), (1.3, -3.1), (1.35, -1.8), (.2, -1.55), (-.85, -1.85)], 60, True), M, bevel=.14, relief=.12)
    for i, x in enumerate(np.linspace(-.6, 1.1, 5)):
        lotus(p, x, -2.0, .24, G, P), p.ball(x - .05, -1.66, .08, G, line=.024)
    p.area(oval(.42, .42) + [.25, -2.65], G, bevel=.08, relief=.08), p.device(.25, -2.65, .35, M)
    trunk = smooth([(-2.5, -2.6), (-3.1, -1.9), (-3.0, -1.0), (-3.5, -.5), (-3.95, -.9)], 60)
    p.strap(trunk, lambda u: .46 - .32 * u, c)
    for i in range(12, 54, 6):
        n, w = normals(trunk)[i], .42 - .32 * i / 60
        p.stroke([trunk[i] - n * w, trunk[i] + n * w], .028)
    blob(p, [(-2.9, -2.9), (-2.6, -3.7), (-1.9, -3.85), (-1.3, -3.3), (-1.4, -2.4), (-2.1, -2.05), (-2.7, -2.3)], c, bevel=.5, relief=.4)
    for dy in (0, .30):
        p.strap(smooth([(-2.45, -2.2 + dy * .5), (-2.9, -1.55 + dy), (-3.6, -1.65 + dy)], 20), lambda u: .13 * np.clip(1 - u, 0, 1) + .02, pale)
    p.area(smooth([(-1.75, -3.5), (-1.0, -3.65), (-.55, -2.9), (-.9, -2.0), (-1.45, -2.2), (-1.7, -2.8)], 50, True), mix(c, M, .18), bevel=.2, relief=.14)
    eye(p, -2.45, -2.95, .10, -1), p.area([(-2.6, -3.7), (-2.25, -3.35), (-1.85, -3.8), (-2.2, -4.2)], G, bevel=.08, relief=.09), p.ball(-2.22, -3.78, .1, M, line=.026)
    scrollcloud(p, [(-2.0, .25, .5, 1), (-1.1, .1, .5, -1), (-.2, .25, .5, 1), (.7, .1, .5, -1), (1.6, .25, .5, -1), (2.3, .35, .38, 1)], pale, [([(-1.9, .6), (-3.0, .8), (-4.0, .6)], .18), ([(1.9, .6), (2.8, .8), (3.6, .6)], .18)])


@art(-3.4, -5, 4, 1.2, "The hour bird. It sings once with each of its three heads, at dawn, noon and dusk.")
def hourbird(p):
    M, S, G, P = p.paints
    for i, (dx, dy) in enumerate(((2.9, -.3), (2.9, .5), (2.4, 1.0), (1.7, 1.35))):
        q = np.concatenate([smooth([(.7, -1.4), (.7 + dx * .45, -1.6 + dy * .4), (.7 + dx, -1.4 + dy)], 30), curl(.7 + dx, -1.65 + dy, .25, .06, math.pi / 2, -1.2, 24)])
        p.strap(q, lambda u: .13 - .05 * u, (M, G, S, M)[i])
        p.ball(.7 + dx, -1.65 + dy, .15, G, line=.03)
    for x in (-.4, .2):
        p.strap([(x, -.9), (x + .05, .2)], .06, G, line=.03)
        for k in (-.35, -.05, .25):
            p.stroke([(x + .05, .18), (x + .05 + k, .34)], .055)
    blob(p, [(-1.1, -1.9), (-.4, -2.4), (.6, -2.1), (1.2, -1.4), (.4, -.7), (-.7, -.8)], M, bevel=.55, relief=.42)
    for k in range(4):
        p.leaf(smooth([(-.3 + .1 * k, -1.95 + .22 * k), (.4 + .08 * k, -1.75 + .22 * k), (1.3 - .1 * k, -1.25 + .16 * k)], 18), .19, (S, G, mix(M, P, .4), G)[k])
    for (x, y), c in (((-2.3, -2.5), S), ((-1.5, -3.7), G), ((-.2, -4.0), mix(M, P, .3))):
        q = smooth([(-.65, -1.8), ((x - .65) / 2 - .15, (y - 1.8) / 2), (x, y)], 34)
        p.strap(q, lambda u: .34 - .17 * u, M)
        p.ball(x, y, .27, c), eye(p, x - .08, y - .05, .075, -1)
        p.area([(x - .2, y - .13), (x - .72, y - .02), (x - .2, y + .10)], G, bevel=.05, relief=.05, line=.034)
        for a in (-1.9, -1.45, -1.0):
            e = (x + .55 * math.cos(a), y + .55 * math.sin(a))
            p.stroke([(x + .22 * math.cos(a), y + .22 * math.sin(a)), e], .034), p.ball(*e, .06, G, line=.02)
    p.strap([(-1.6, .38), (2.0, .38)], .13, mix(G, S, .4)), lotus(p, -1.5, .3, .35, M, G), lotus(p, 1.8, .3, .35, M, G)
    ground(p, -2.2, 2.6, .72, 2)


# --------------------------------------------------------------------------
# Tribunal Temple
# --------------------------------------------------------------------------

@art(-3.2, -5.4, 3.4, 1, "A split obelisk. The two halves still lean away from each other.")
def obelisk(p):
    M, S, G, P = p.paints
    st = mix(P, S, .25)
    for q, k in (([(-1.0, .0), (-.85, -3.0), (-.62, -4.4), (-.30, -5.1), (-.12, -4.3), (-.32, -3.5), (.0, -2.6), (-.2, -1.6), (.05, -.8), (-.05, 0)], -1),
                 ([(.10, 0), (.22, -.75), (.0, -1.55), (.25, -2.5), (.1, -3.3), (.42, -3.9), (.95, -3.6), (1.05, -2.0), (1.1, 0)], 1)):
        p.area(move(q, 0, 0, 1, 1, .07 * k), st, bevel=.12, relief=.11, line=.058)
    for i in range(7):                                           # marks that say nothing
        y = -.6 - .48 * i
        for x in (-.55, .62):
            if y < (-3.1 if x > 0 else -3.2):
                continue
            x += (.22 if x < 0 else -.22) * (-y / 5) * (-1 if x < 0 else -1) * .6
            k = (i * 3 + (x > 0) * 2) % 5
            if k == 0:
                p.ball(x, y, .13, M, line=.03)
            elif k == 1:
                p.stroke([(x - .16, y + .1), (x, y - .12), (x + .16, y + .1)], .05)
            elif k == 2:
                p.stroke(curl(x, y, .15, .03, 0, 1.2, 24), .042)
            elif k == 3:
                p.stroke([(x - .15, y), (x + .15, y)], .05), p.stroke([(x, y - .14), (x, y + .14)], .05)
            else:
                p.area(np.array([(-.13, 0), (0, -.15), (.13, 0), (0, .15)]) + [x, y], G, relief=0, line=.03)
    for k, (w, y) in enumerate(((1.5, .28), (1.95, .58))):
        p.area(rect(-w, y - .30, w, y), mix(st, P, .3), bevel=.06, relief=.08)
    for x, r in ((-2.3, .35), (2.4, .45), (1.75, .22)):
        rock(p, x, .58, r, r * .9, st)
    ground(p, -3.0, 3.1, .68, 2)


@art(-3.6, -5.2, 3.6, 1, "A bell house on steps. The rope goes down through the floor and nobody pulls it.")
def bellshrine(p):
    M, S, G, P = p.paints
    st = mix(P, S, .22)
    for k in range(4):
        w, y = 3.0 - .45 * k, .55 - .38 * k
        p.area(rect(-w, y - .38, w, y), mix(st, WHITE, .06 * k), bevel=.06, relief=.08)
        for x in np.arange(-w + .4, w - .2, .62):
            p.stroke([(x + .2 * (k % 2), y - .34), (x + .2 * (k % 2), y - .04)], .022)
    p.area(rect(-1.15, -3.2, 1.15, -.95), mix(p.t.ink, S, .45), relief=0, hatch=0)
    for x in (-1.25, 1.25):
        p.area(rect(x - .22, -3.3, x + .22, -.95), M, bevel=.09, relief=.09)
        for y in (-3.0, -1.2):
            p.area(rect(x - .28, y - .10, x + .28, y + .10), G, bevel=.05, relief=.06, line=.034)
    q = np.linspace(0, 1, 30)
    side = np.stack([.30 + .52 * q ** 3 + .18 * np.sin(q * math.pi / 2), -2.85 + 1.25 * q], 1)
    p.stroke([(0, -3.3), (0, -2.8)], .07, G)
    p.ball(0, -1.48, .15, S), p.stroke([(0, -1.4), (0, -.97)], .05, P)
    p.area(np.concatenate([side, (side * [-1, 1])[::-1]]), G, bevel=.4, relief=.34)
    for y in (-2.45, -1.85):
        w = .30 + .52 * ((y + 2.85) / 1.25) ** 3 + .18
        p.stroke([(-w + .03, y), (w - .03, y)], .04)
    p.device(0, -2.14, .24, M)
    for k in range(3):
        w, y = 2.0 - .55 * k, -3.28 - .55 * k
        p.area([(-w, y), (w, y), (w - .38, y - .42), (-w + .38, y - .42)], M if k % 2 == 0 else S, bevel=.10, relief=.11)
        for sx in (-1, 1):
            volute(p, sx * w, y - .10, .17, math.pi / 2, sx * 1.2, G)
    p.leaf([(0, -4.75), (-.08, -4.95), (.02, -5.15)], .10, M), p.ball(0, -4.78, .16, G)
    ground(p, -3.3, 3.3, .66, 2)


@art(-2.8, -5.9, 2.8, 1, "The wax pilgrim walks until it has burned down, then somebody lights the next.")
def waxpilgrim(p):
    M, S, G, P = p.paints
    wax = mix(P, WHITE, .5)
    for i, a in enumerate(np.linspace(math.pi * 1.05, math.pi * 1.95, 9)):
        p.stroke([(.62 * math.cos(a), -4.45 + .62 * math.sin(a)), ((1.0 + .2 * (i % 2)) * math.cos(a), -4.45 + (1.0 + .2 * (i % 2)) * math.sin(a))], [.05, .015], G)
    p.strap([(1.55, .3), (1.35, -3.9)], .07, mix(G, S, .5))
    p.strap(curl(1.35, -4.1, .28, .07, math.pi / 2, -1.2, 30), .055, mix(G, S, .5), line=.026)
    robe(p, 0, -3.0, .35, 1.5, M, G, 6)
    p.area(smooth([(-.75, -2.9), (0, -3.15), (.75, -2.9), (1.0, -1.9), (0, -1.45), (-1.0, -1.9)], 60, True), S, bevel=.3, relief=.24)
    for s in (-1, 1):
        p.strap(smooth([(s * .7, -2.6), (s * 1.05, -1.9), (s * (.35 if s < 0 else 1.45), -1.75)], 24), lambda u: .20 + .08 * u, M)
        p.ball(s * .30 if s < 0 else 1.45, -1.75, .15, wax, line=.034)
    p.area(smooth([(-.42, -2.85), (-.40, -3.95), (0, -4.02), (.40, -3.95), (.42, -2.85), (0, -2.75)], 60, True), wax, bevel=.25, relief=.22)
    for x, l in ((-.36, .75), (-.12, .4), (.2, .95), (.37, .5)):
        p.strap([(x, -3.92), (x, -3.92 + l)], .075, WHITE, line=.03), p.ball(x, -3.92 + l, .09, WHITE, line=.03)
    p.stroke([(0, -4.0), (.02, -4.2)], .05)
    for w, h, c in ((.26, .85, M), (.16, .55, G), (.08, .3, WHITE)):
        p.area(smooth([(-w, -4.35), (-w * .5, -4.35 - h * .55), (.03, -4.25 - h), (w * .7, -4.35 - h * .45), (w, -4.32), (0, -4.12)], 40, True), c, bevel=.08, relief=.05, line=.036 if w > .2 else .02, hatch=.3)
    for k in (-.9, -.3, .5, 1.0):
        p.ball(k, .42, .16, wax, ry=.07, line=.03)
    p.area(oval(.24, .30) + [-.55, -1.25], G, bevel=.06, relief=.07), p.device(-.55, -1.25, .18, M)
    ground(p, -2.4, 2.4, .55, 2)


# --------------------------------------------------------------------------
# House Dres
# --------------------------------------------------------------------------

@art(-4.2, -5, 3.8, 1, "The sickle mantis, which harvests on its own account.")
def sicklemantis(p):
    M, S, G, P = p.paints
    for x, tx in ((-.6, -1.6), (.2, -.3), (1.3, 1.2), (2.0, 2.7)):
        p.strap(smooth([(x, -1.7), ((x + tx) / 2 + .1, -2.4), (tx, .3)], 26), lambda u: .10 - .05 * u, mix(M, p.t.ink, .15 * (tx % 1 > .4)), line=.032)
    for k in range(3):
        p.leaf(smooth([(-.4, -2.4 + .12 * k), (1.2, -2.2 + .22 * k), (3.3 - .3 * k, -1.2 + .22 * k)], 26), .42 - .06 * k, (mix(M, P, .35), G, M)[k])
    p.strap(smooth([(-.6, -2.0), (.8, -1.6), (2.4, -1.0)], 30), lambda u: .34 * np.sin(np.clip(u, 0, 1) * 2.6 + .4) + .03, M)
    p.strap(smooth([(-.45, -1.9), (-1.0, -2.9), (-1.35, -3.9)], 30), lambda u: .27 - .11 * u, M)
    for dy, dx in ((.25, .35), (0, 0)):                          # sickles for arms
        e, h = np.array([-2.35 + dx, -2.75 + dy]), np.array([-1.95 + dx, -3.9 + dy])
        p.strap(smooth([(-1.2, -3.45 + dy), (-1.7 + dx, -2.5 + dy), e], 20), lambda u: .19 - .05 * u, M)
        t = np.linspace(0, 1, 40)
        a = 2.75 + 2.4 * t
        out = np.stack([h[0] - .55 + 1.05 * np.cos(a), h[1] + .75 + 1.05 * np.sin(a)], 1)
        inn = np.stack([h[0] - .50 + (.80 + .24 * t) * np.cos(a + .10 * t), h[1] + .82 + (.80 + .24 * t) * np.sin(a + .10 * t)], 1)
        p.strap([e, out[0] + [.12, 0]], .10, mix(G, S, .5))
        p.area(np.concatenate([out, inn[::-1]]), mix(S, P, .55), bevel=.10, relief=.10, line=.05)
    p.area(smooth([(-1.9, -4.35), (-1.35, -4.6), (-.85, -4.35), (-1.2, -3.95), (-1.5, -3.65), (-1.65, -3.95)], 50, True), M, bevel=.18, relief=.16)
    for x in (-1.80, -.98):
        p.ball(x, -4.32, .19, G, ry=.23, line=.04), p.ball(x - .05, -4.30, .06, p.t.ink, line=0)
    for k in (-1, 1):
        p.stroke(smooth([(-1.35 + .1 * k, -4.5), (-1.4 + .4 * k, -4.85), (-1.6 + .9 * k, -4.9)], 14), .035)
    for x, h in ((3.2, 1.3), (-3.5, 1.1), (-3.1, .8)):
        p.strap([(x, .35), (x + .12, .35 - h)], .04, G, line=.022)
        for k in range(5):
            p.leaf([(x + .06, .5 - h + .13 * k), (x + .2, .38 - h + .13 * k), (x + .32, .2 - h + .13 * k)], .06, G, line=.02), p.leaf([(x + .06, .5 - h + .13 * k), (x - .06, .38 - h + .13 * k), (x - .16, .2 - h + .13 * k)], .06, G, line=.02)
    ground(p, -3.6, 3.5, .4)


@art(-4.6, -5.1, 4.2, 1, "The reed ox stands so long in the marsh that rushes root along its back.")
def reedox(p):
    M, S, G, P = p.paints
    c = mix(S, P, .10)
    for x, h, l in ((-.9, 1.2, -.2), (-.3, 1.7, 0), (.35, 1.45, .1), (1.0, 1.1, .3)):
        q = smooth([(x, -2.5), (x + l * .5, -2.5 - h * .6), (x + l, -2.5 - h)], 16)
        p.strap(q, .05, M, line=.026), p.strap([q[-1], q[-1] + [l * .1, -.4]], .10, mix(S, p.t.ink, .3), line=.03)
        p.leaf(smooth([(x + .1, -2.5), (x + .35, -3.0), (x + .7, -3.2)], 12), .10, M, line=.026)
    p.strap(smooth([(1.75, -2.1), (2.2, -1.6), (2.1, -.8)], 18), .06, c, line=.03), p.leaf([(2.1, -.9), (2.08, -.6), (2.2, -.3)], .13, mix(S, p.t.ink, .4))
    body(p, c, mix(S, p.t.ink, .5), (-2.75, -2.55, -2.4), 1.6, -.95, .27)
    for k in range(9):                                           # shaggy skirt
        x = -1.5 + .37 * k
        p.leaf([(x, -1.25), (x - .05, -.95), (x + .05, -.62 - .08 * (k % 2))], .15, mix(c, p.t.ink, .12 * (k % 2)), line=.03)
    p.area(smooth([(-1.3, -2.6), (-2.0, -2.75), (-2.7, -2.2), (-3.05, -1.35), (-2.75, -1.05), (-2.25, -1.2), (-1.5, -1.3)], 70, True), c, bevel=.4, relief=.3)
    p.ball(-2.85, -1.25, .30, mix(P, S, .3), ry=.24)
    for x in (-3.0, -2.75):
        p.ball(x, -1.3, .05, p.t.ink, line=0)
    for s, k in ((1, .15), (-1, 0)):
        q = smooth([(-2.1, -2.6), (-2.1 + s * .8, -2.75), (-2.1 + s * 1.35, -3.3), (-2.1 + s * 1.2, -3.95)], 34)
        p.strap(q, lambda u: .19 * np.clip(1 - u, 0, 1) ** .7 + .02, mix(G, P, .2 + k))
    p.leaf(smooth([(-1.75, -2.35), (-1.3, -2.45), (-1.0, -2.15)], 12), .16, c)
    eye(p, -2.45, -1.95, .11, -1)
    p.strap(smooth([(-1.55, -2.65), (-1.7, -1.8), (-1.45, -1.1)], 18), .08, M, line=.03), p.ball(-1.5, -.98, .16, G, line=.034)
    for x in (-3.4, 2.7, 3.0):
        tuft(p, x, .1, 1.2, M)
    for y, a, b in ((.02, -2.9, 2.6), (.28, -3.6, 3.2), (.52, -2.4, 2.2)):
        pen(p, [(a, y), ((a + b) / 2, y - .08), (b, y)], .055)


@art(-3.8, -4.4, 3.8, 1, "A dung beetle rolling the sun uphill, as the river people always said it did.")
def sunscarab(p):
    M, S, G, P = p.paints
    for i in range(20):
        a = i * TAU / 20
        p.leaf([(-1.4 + 1.35 * math.cos(a), -2.2 + 1.35 * math.sin(a)), (-1.4 + 1.6 * math.cos(a), -2.2 + 1.6 * math.sin(a)), (-1.4 + 1.95 * math.cos(a), -2.2 + 1.95 * math.sin(a))], .15, G if i % 2 else S, line=.03)
    p.ball(-1.4, -2.2, 1.35, G, line=.058), p.stroke(oval(1.05, 1.05, n=60) + [-1.4, -2.2], .034), p.device(-1.4, -2.2, .75, M)
    for x, tx, ty in ((.6, -.35, -1.4), (1.1, .35, -.2), (1.8, 1.6, .2), (2.4, 2.8, .35)):
        p.strap(smooth([(x, -1.0), ((x + tx) / 2 + .35, (ty - 1.0) / 2 - .1), (tx, ty)], 20), lambda u: .13 - .06 * u, mix(M, p.t.ink, .3), line=.034)
    blob(p, [(.35, -1.0), (.7, -1.85), (1.6, -2.1), (2.6, -1.5), (2.9, -.6), (2.2, -.35), (1.0, -.45)], M, bevel=.6, relief=.45)
    pen(p, [(1.05, -1.95), (1.25, -1.2), (1.1, -.5)], .055)
    for k in range(3):
        pen(p, [(1.45 + .1 * k, -1.85 + .25 * k), (2.1 + .1 * k, -1.4 + .22 * k), (2.6, -.85 + .15 * k)], .036)
    p.area(smooth([(.45, -1.35), (.0, -1.25), (-.2, -.95), (.05, -.7), (.5, -.75)], 34, True), mix(M, p.t.ink, .2), bevel=.15, relief=.14), eye(p, .15, -1.05, .08, -1)
    p.area(np.concatenate([smooth([(-3.5, -.1), (-1.5, .0), (.8, .25), (3.4, .65)], 40), [(3.4, .85), (-3.5, .85)]]), mix(P, G, .35), bevel=.12, relief=.1)


# --------------------------------------------------------------------------
# Ashlanders
# --------------------------------------------------------------------------

@art(-4.6, -4.6, 4.6, 1.2, "Fumaroles: chimneys the ground builds for itself.")
def lavavents(p):
    M, S, G, P = p.paints
    st, smoke, fire = mix(mix(P, S, .5), p.t.ink, .1), mix(P, S, .2), mix(M, G, .45)
    for x, h, s in ((-2.6, 1.3, 1), (.1, 2.3, -1), (2.5, 1.6, 1)):
        y = -h
        scrollcloud(p, [(x, y - .75, .26, s), (x + .25 * s, y - 1.2, .34, -s), (x - .1 * s, y - 1.7, .38, s)], smoke)
        for k in (-.18, .02, .2):
            p.strap(smooth([(x + k, y + .05), (x + k - .08, y - .25), (x + k + .05, y - .55 + abs(k))], 14), lambda u: .10 * np.sin(np.clip(u, 0, 1) ** .6 * 3.1) + .015, G if k > 0 else M, line=.028)
        w = .55 + .14 * h
        r_ = p.rng.uniform(-.05, .05, 12)
        t = np.linspace(0, 1, 6)
        L = np.stack([x - w * 1.5 + (w * 1.5 - .34) * t ** .6 + r_[:6], .3 + (y - .3) * t], 1)
        R = np.stack([x + w * 1.5 - (w * 1.5 - .34) * t ** .6 + r_[6:], .3 + (y - .3) * t], 1)
        p.area(np.concatenate([L, R[::-1]]), st, bevel=.25, relief=.2, line=.056)
        p.ball(x, y, .36, mix(fire, p.t.ink, .2), ry=.13, line=.05)
        p.strap(smooth([(x + .1, y + .05), (x - .08, y * .6), (x + .16, y * .25), (x, .3)], 30), lambda u: .07 + .05 * np.sin(u * 9) ** 2, fire, line=.036)
        for k in range(3):
            pen(p, [(x - .3 - .12 * k, y * (.7 - .2 * k)), (x - .2 - .12 * k, y * (.62 - .2 * k)), (x - .28 - .14 * k, y * (.52 - .2 * k))], .04, 8)
    q = smooth([(-3.9, .55), (-1.6, .35), (.4, .65), (2.3, .4), (4.1, .6)], 60)
    p.strap(q, lambda u: .15 + .05 * np.sin(u * 20), fire, line=.044), p.stroke(q[4:-4], tapered(len(q) - 8, .07), G)
    for x in (-3.5, -1.2, 1.3, 3.5):
        rock(p, x, .85, .32, .26, st)


@art(-4.6, -3.6, 4.8, 1.1, "Ribs like the frame of a boat. Camps have been pitched inside them.")
def bonefield(p):
    M, S, G, P = p.paints
    bone = mix(P, WHITE, .45)
    spine = smooth([(-2.0, -1.4), (-.6, -2.3), (1.2, -2.4), (2.8, -1.4), (4.1, .1)], 70)
    for i in range(7):                                           # far ribs
        a = spine[8 + 7 * i]
        p.strap(smooth([a, a + [.55, .5], a + [.60, (.2 - a[1]) * .62], (a[0] + .30, .15)], 24), lambda u: .11 - .06 * u, mix(bone, S, .35), line=.036)
    for q in spine[2::5]:
        p.ball(q[0], q[1], .23, bone, ry=.20, line=.042), p.leaf([q, q + [.05, -.28], q + [.16, -.50]], .09, bone, line=.03)
    for i in range(7):
        a = spine[6 + 7 * i]
        p.strap(smooth([a, a + [-.70, .45], a + [-.85, (.4 - a[1]) * .6], (a[0] - .45, .5)], 30), lambda u: .15 - .09 * u, bone, line=.048)
    p.area(smooth([(-2.2, -1.5), (-2.7, -1.75), (-3.4, -1.35), (-4.2, -.55), (-4.3, -.1), (-3.6, .0), (-2.8, -.2), (-2.2, -.65)], 80, True), bone, bevel=.3, relief=.25)
    p.ball(-2.95, -1.0, .27, p.t.ink, ry=.22, line=.03), p.leaf([(-3.95, -.55), (-3.75, -.55), (-3.55, -.68)], .09, p.t.ink, line=0)
    p.strap(smooth([(-2.6, -1.6), (-2.1, -2.3), (-2.5, -3.1)], 24), lambda u: .22 * np.clip(1 - u, 0, 1) ** .7 + .02, bone)
    tooth_row(p, even([(-4.15, -.08), (-3.5, .02), (-2.9, -.14)], 9), .17, bone, -1)
    p.area(np.concatenate([smooth([(-4.4, .5), (-2.6, .15), (-.6, .42), (1.2, .22), (3.0, .45), (4.6, .25)], 50), [(4.6, .7), (-4.4, .75)]]), mix(P, G, .4), bevel=.15, relief=.12)
    p.strap([(.7, .3), (.7, -.9)], .03, S, line=.02), flag(p, .7, -.8, .55, M, 1, .12)
    tuft(p, -1.6, .35), tuft(p, 2.6, .4)


@art(-4.6, -3.8, 3.8, 1, "A scorpion the size of a tent, painted by someone who had to share one.")
def scorpion(p):
    M, S, G, P = p.paints
    c = mix(M, p.t.ink, .1)
    q = smooth([(1.2, -.9), (2.5, -.9), (3.1, -1.9), (2.4, -2.9), (1.1, -3.0)], 60)
    for i, o in enumerate(even(q, 9)):
        p.ball(o[0], o[1], .38 - .012 * i, c if i % 2 else mix(c, G, .25), line=.048)
    p.ball(.95, -2.95, .32, mix(c, G, .3)), p.strap(smooth([(.75, -3.1), (.2, -3.05), (.05, -2.45)], 18), lambda u: .13 * np.clip(1 - u, 0, 1) + .02, G)
    for k, x in enumerate((-1.0, -.3, .4, 1.1)):
        for f, y in ((.8, .05), (1, .35)):
            tx = x + (-.75 + .5 * k) * f
            p.strap(smooth([(x, -.7), ((x + tx) / 2 + (-.25 + .18 * k), -1.25 * f), (tx, y)], 20), lambda u: .11 - .06 * u, mix(c, p.t.ink, .25 if f < 1 else 0), line=.034)
    for i, x in enumerate((1.25, .85, .4, -.1, -.65)):
        p.area(oval(.52, .52 + .045 * i, 2.4) + [x, -.75], c if i % 2 else mix(c, G, .25), bevel=.25, relief=.24)
    blob(p, [(-.7, -1.3), (-1.4, -1.25), (-1.8, -.75), (-1.4, -.25), (-.7, -.2)], c, 50, bevel=.4, relief=.32)
    for x, y in ((-1.45, -1.05), (-1.25, -1.12)):
        eye(p, x, y, .08, -1)
    for dy, tone in ((-.55, .22), (.15, 0)):
        k = mix(c, p.t.ink, tone)
        p.strap(smooth([(-1.5, -.7 + dy * .4), (-2.2, -1.2 + dy), (-2.9, -.75 + dy)], 26), lambda u: .19 - .03 * u, k)
        P2 = lambda z: move(z, -3.0, -.75 + dy)
        p.area(P2(smooth([(.25, .1), (-.4, .42), (-1.1, .25), (-1.45, -.05), (-.8, .05), (-.3, -.02)], 40, True)), k, bevel=.18, relief=.16)
        p.area(P2(smooth([(.25, -.05), (-.2, -.50), (-.9, -.45), (-1.4, -.15), (-.8, -.15), (-.3, -.02)], 40, True)), k, bevel=.18, relief=.16)
    p.strap(curl(-.55, -.8, .30, .05, 0, 1.4, 30), .05, G, line=.024)
    ground(p, -3.6, 3.0, .45)


@art(-4.2, -4.6, 4.8, .9, "The smoke wolf. Behind the shoulders there is less of it every time you look.")
def smokewolf(p):
    M, S, G, P = p.paints
    c, sm = mix(S, p.t.ink, .25), mix(P, S, .35)
    tails = [([(-.2, -1.7), (1.4, -2.4), (2.8, -1.9), (4.4, -2.5)], .50), ([(-.2, -1.5), (1.5, -1.5), (3.0, -1.0), (4.5, -1.5)], .48), ([(-.4, -2.0), (.8, -3.0), (2.2, -3.0), (3.5, -3.7)], .36), ([(.0, -1.2), (1.4, -.8), (2.4, -.3), (3.9, -.5)], .32)]
    for i, (pts, w) in enumerate(tails):
        p.strap(smooth(pts, 60), lambda u, w=w: w * np.clip(1 - u, 0, 1) ** .7 + .015, mix(sm, c, .25 * (i % 2)), hatch=.8)
    for x, y, r, k in ((1.9, -2.35, .32, 1), (2.9, -1.3, .28, -1), (2.0, -.75, .24, 1), (1.4, -3.15, .26, -1)):
        coil(p, x, y, r, k, sm, .24)
    for x, k in ((-.5, .3), (-1.35, 0)):
        limb(p, x, -1.5, .27, mix(c, p.t.ink, k), G, 3, -.08)
    blob(p, [(-1.9, -1.7), (-1.5, -2.6), (-.5, -2.7), (.6, -2.2), (.9, -1.5), (.2, -1.05), (-1.0, -.9), (-1.7, -1.1)], c, bevel=.6, relief=.45)
    for k in range(7):
        a = np.array([-1.0 + .13 * k, -2.85 + .28 * k])
        p.leaf(smooth([a, a + [.42, .02], a + [.85, .22]], 14), .19, sm if k % 2 else c, line=.036)
    p.area(smooth([(-1.2, -2.9), (-1.75, -3.35), (-2.2, -3.1), (-3.25, -2.7), (-3.3, -2.45), (-2.5, -2.3), (-1.9, -1.9), (-1.2, -1.6)], 80, True), c, bevel=.36, relief=.28)
    p.area(smooth([(-3.0, -2.4), (-2.5, -2.05), (-1.9, -1.95), (-2.2, -2.3)], 24, True), c, bevel=.08, relief=.07)
    tooth_row(p, even([(-3.1, -2.45), (-2.7, -2.38), (-2.3, -2.27)], 6), .13, WHITE, -1)
    for x in (-1.75, -1.4):
        p.leaf([(x, -3.1), (x + .10, -3.6), (x + .22, -4.0)], .19, c)
    p.ball(-3.25, -2.65, .10, p.t.ink, line=0), p.ball(-2.25, -2.85, .11, G, line=.036), p.ball(-2.28, -2.85, .045, p.t.ink, line=0)
    ground(p, -2.6, .8)


# --------------------------------------------------------------------------
# Kingdom of Anvil
# --------------------------------------------------------------------------

@art(-3.6, -5, 3.6, 1.6, "The tide abbot, after the sea monk of the old bestiaries. It blesses boats, or counts them.")
def tideabbot(p):
    M, S, G, P = p.paints
    skin = mix(P, M, .35)
    p.strap(smooth([(.3, -.2), (1.4, .3), (2.3, -.3), (2.6, -1.4)], 40), lambda u: .75 - .55 * u, M)
    fluke(p, (2.6, -1.3), -1.5, .95, S)
    blob(p, [(-1.5, .6), (-1.35, -1.4), (-.8, -2.8), (.6, -2.8), (1.2, -1.4), (1.4, .6)], M, bevel=.8, relief=.6)
    q = [(0, -2.4), (-.1, -1.2), (-.05, .6)]
    p.area(np.concatenate([[(-.45, -2.5), (.35, -2.5)], [(.55, .7), (-.75, .7)]]), mix(P, WHITE, .3), bevel=.08, relief=.05)
    for r in range(6):
        for i in range(3):
            x, y = -.42 + .34 * i + .17 * (r % 2) - .02 * r, -2.1 + .42 * r
            p.stroke(np.stack([x + .15 * np.cos(t := np.linspace(0, math.pi, 9)), y + .14 * np.sin(t)], 1), .034)
    for s in (-1, 1):                                            # sleeves that are fins
        p.leaf(smooth([(s * .8 - .1, -2.2), (s * 1.6 - .1, -1.5), (s * 2.0 - .1, -.6 if s > 0 else -2.3)], 26), .50, S, 3, line=.05)
    p.area(smooth([(-1.0, -2.6), (-1.15, -3.7), (-.3, -4.6), (.55, -4.0), (.85, -2.7), (0, -2.35)], 80, True), M, bevel=.4, relief=.32)
    p.area(smooth([(-.95, -2.95), (-1.0, -3.6), (-.5, -4.0), (.05, -3.6), (.10, -2.9), (-.4, -2.65)], 60, True), skin, bevel=.2, relief=.16)
    for x in (-.72, -.22):
        eye(p, x, -3.42, .12, -1)
    pen(p, [(-.8, -3.0), (-.45, -3.1), (-.1, -2.98)], .06), p.stroke([(-.5, -3.3), (-.52, -3.2)], .05), p.stroke([(-.42, -3.3), (-.40, -3.2)], .05)
    for x in (-.85, -.05):
        pen(p, [(x, -2.95), (x * 1.3 - .1, -2.7), (x * 1.5 - .1, -2.35)], .04)
    p.strap([(-2.1, .7), (-2.2, -3.4)], .07, G)
    shell(p, -2.2, -3.4, .75, G, S)
    p.strap(smooth([(-.55, -2.35), (0, -1.75), (.45, -2.35)], 20), .05, G, line=.026), p.ball(-.02, -1.75, .14, S)
    sea(p, .55, -3.2, 3.2, foam=((-1.4, .9), (1.4, .9)))


@art(-4, -3.8, 4, 1.2, "A hermit crab that prefers wine jars. Divers knock before lifting one.")
def jarcrab(p):
    M, S, G, P = p.paints
    clay = mix(S, P, .25)
    J = lambda q: move(q, 1.0, -1.6, 1, 1, .5)
    t = np.linspace(0, 1, 40)
    side = np.stack([-1.6 + 3.6 * t, .35 + .82 * np.sin(np.clip(t * 1.15, 0, 1) * math.pi) ** .8 * (1 - .15 * t)], 1)
    for s in (-1, 1):
        p.strap(J(smooth([(-1.45, s * .3), (-1.35, s * .95), (-.6, s * 1.02)], 24)), .11, clay)
    p.area(J(np.concatenate([side, (side * [1, -1])[::-1]])), clay, bevel=.7, relief=.55)
    for a, c in ((.34, M), (.44, None), (.62, M)):
        q = np.linspace(-1, 1, 20)
        w = .35 + .82 * math.sin(min(1, a * 1.15) * math.pi) ** .8 * (1 - .15 * a)
        p.stroke(J(np.stack([-1.6 + 3.6 * a + .18 * (1 - q ** 2), q * w * .96], 1)), .11 if c else .04, c)
    for k in range(3):
        o = J(np.array([(.95, -.45 + .45 * k)]))[0]
        p.stroke(curl(o[0], o[1], .20, .04, 0, 1.4, 28), .045, G)
    p.area(J(oval(.20, .55) + [-1.62, 0]), mix(p.t.ink, S, .2), relief=0, line=.06)
    for k, (tx, ty) in enumerate(((-.4, .35), (-1.2, .4), (-3.1, .35), (-3.6, -.1))):
        p.strap(smooth([(-1.0, -1.7), ((tx - 1.0) / 2 - .2, -1.5 - .1 * k), (tx, ty)], 24), lambda u: .15 - .08 * u, mix(M, p.t.ink, .12 * (k % 2)), line=.036)
    blob(p, [(-.7, -2.3), (-1.5, -2.5), (-2.1, -2.0), (-1.9, -1.4), (-1.1, -1.3), (-.6, -1.6)], M, 60, bevel=.4, relief=.32)
    for x, y in ((-1.75, -3.0), (-1.3, -3.15)):
        p.strap([(x + .15, -2.35), (x, y)], .055, M, line=.03), eye(p, x, y, .14, -1)
    for (x, y), s in (((-2.6, -1.25), 1.0), ((-2.2, -.7), .7)):
        p.strap(smooth([(-1.7, -1.6), (x + .5 * s, y + .1), (x, y)], 18), .16 * s + .04, M)
        p.area(move(smooth([(.3, .15), (-.4, .45), (-1.1, .15), (-.5, .08), (0, -.05)], 34, True), x, y, s), M, bevel=.14, relief=.13)
        p.area(move(smooth([(.3, 0), (-.1, -.55), (-.9, -.55), (-1.15, -.05), (-.55, -.1), (0, -.05)], 34, True), x, y, s), M, bevel=.16, relief=.15)
    pen(p, [(-1.95, -1.8), (-1.6, -1.68), (-1.3, -1.8)], .045)
    ground(p, -3.7, 3.3, .45, 2)
    for x in (2.7, 3.1, -2.6):
        p.ball(x, .62, .10, G, ry=.07, line=.026)


@art(-5.2, -4.2, 6, 1.6, "The island that is asleep. Sailors light fires on it exactly once.")
def isleback(p):
    M, S, G, P = p.paints
    green = mix(M, (104, 122, 70), .6)
    p.strap(smooth([(2.8, .5), (3.9, .1), (4.4, -.8)], 30), lambda u: .5 - .3 * u, M), fluke(p, (4.4, -.7), -1.5, 1.0, S)
    for x, w, h in ((-.4, .8, 1.5), (.9, .7, 1.1)):
        peak(p, x, -1.35, w, h, mix(P, S, .25))
    for x, y, c in ((-1.6, -1.35, S), (-1.15, -1.5, G), (1.75, -1.35, S)):
        p.area(rect(x - .22, y - .35, x + .22, y + .1), mix(P, WHITE, .3), bevel=.04, relief=.04, line=.034), p.area([(x - .30, y - .33), (x, y - .68), (x + .30, y - .33)], c, bevel=.07, relief=.07, line=.036)
        p.stroke([(x, y + .05), (x, y - .14)], .08)
    p.stroke([(-1.05, -2.1), (-1.0, -2.35), (-1.12, -2.6)], .035)
    blob(p, [(-4.3, -.1), (-4.0, -1.0), (-3.0, -1.35), (-1.5, -1.45), (.5, -1.5), (2.2, -1.15), (3.4, -.1), (3.4, 1.1), (-3.6, 1.1)], M, 130, bevel=.9, relief=.65)
    p.area(smooth([(-2.6, -1.2), (-1.9, -1.55), (0, -1.65), (1.8, -1.4), (2.6, -.95), (1.6, -.75), (.8, -1.0), (0, -.7), (-.9, -.95), (-1.7, -.72)], 90, True), green, bevel=.14, relief=.12)
    for x, y, s in ((-2.1, -1.2, .75), (.2, -1.05, .85), (1.35, -1.05, .8), (2.2, -.95, .65), (-.6, -1.1, .6)):
        tree(p, x, y, s, mix(green, p.t.ink, .12))
    pen(p, [(-3.75, -.55), (-3.4, -.42), (-3.05, -.55)], .07)     # an eye, closed
    for k in (-.2, 0, .2):
        p.stroke([(-3.4 + k, -.44), (-3.4 + k * 1.2, -.30)], .036)
    pen(p, [(-4.3, .10), (-3.5, .22), (-2.6, .05)], .07)
    for k in range(5):
        pen(p, [(-1.8 + .8 * k, -.35), (-1.5 + .8 * k, .0), (-1.7 + .8 * k, .30)], .045)
    sea(p, .42, -4.9, 4.9, foam=((-4.1, 1.0), (3.2, 1.0)))


# --------------------------------------------------------------------------
# West Navy
# --------------------------------------------------------------------------

@art(-4.4, -3.6, 4.4, 4.2, "The compass ray. Pilots say the point always knows; they do not say what.")
def compassray(p):
    M, S, G, P = p.paints
    tail = smooth([(0, 1.6), (.3, 2.5), (-.35, 3.2), (.15, 4.0)], 50)
    p.strap(tail, lambda u: .20 * np.clip(1 - u, 0, 1) + .02, M)
    half = smooth([(0, -2.5), (.45, -2.35), (1.2, -1.9), (2.6, -1.35), (4.1, -.3), (3.0, -.05), (1.7, .7), (.7, 1.75), (0, 1.9)], 90)
    p.area(np.concatenate([half, (half * [-1, 1])[::-1]]), M, bevel=1.0, relief=.55, line=.062)
    for s in (-1, 1):
        p.strap(smooth([(s * .55, -2.2), (s * .8, -2.8), (s * .45, -3.2)], 18), lambda u: .20 - .10 * u, M)
        p.ball(s * .95, -1.9, .15, G, line=.04), p.ball(s * .95, -1.93, .06, p.t.ink, line=0)
        for k in range(4):
            pen(p, [(s * (2.0 + .35 * k), -1.1 + .2 * k), (s * (2.2 + .35 * k), -.55 + .13 * k), (s * (1.95 + .35 * k), -.05 + .02 * k)], .036)
        for k in range(3):
            pen(p, [(s * .30, 1.05 + .2 * k), (s * .55, 1.0 + .2 * k), (s * .75, .85 + .2 * k)], .034, 8)
    p.area(oval(1.25, 1.25) + [0, -.45], mix(P, WHITE, .3), bevel=.08, relief=.05, line=.05)
    for n, tn, long, w, c in ((8, 1 / 16, .75, .12, S), (4, 1 / 8, .95, .17, S), (4, 0, 1.2, .22, M)):
        for i in range(n):
            a = (tn + i / n) * TAU
            u, v = np.array([math.sin(a), -math.cos(a)]), np.array([math.cos(a), math.sin(a)])
            o = np.array([0, -.45])
            for s, cc in ((-1, mix(P, WHITE, .5)), (1, c)):
                p.area([o, o + u * long * .28 + s * v * w, o + u * long], cc, bevel=.04, relief=.03, line=.030)
    p.ball(0, -.45, .17, G, line=.034)
    p.area(np.array([(-.16, 0), (0, -.36), (.16, 0)]) + [0, -1.72], G, bevel=.05, relief=.05)
    for x, y, w in ((-3.0, 1.8, .9), (2.7, 2.3, 1.0), (-1.9, 3.1, .8)):
        pen(p, [(x - w, y), (x - w * .3, y - .10), (x + w * .3, y + .06), (x + w, y - .04)], .05)


@art(-4.8, -5.4, 4.8, 1.6, "The ship that is still late. Its lamp is lit but the crew are moths.")
def ghostship(p):
    M, S, G, P = p.paints
    wood, cloth = mix(S, p.t.ink, .30), mix(P, S, .15)
    p.strap([(-3.0, -1.0), (-4.5, -1.9)], .07, wood)
    for x, top, bend in ((-1.6, -4.0, -.2), (.5, -4.8, .1), (2.4, -3.2, .25)):
        mast(p, x, -.8, top, .10, bend, wood)
        for k in (-1, 1):
            p.stroke([(x + bend * .9, top + .2), (x + k * .9, -1.0)], .022)
    for x, y, w, h in ((-1.7, -3.5, .95, 1.6), (.55, -4.3, .85, 1.1), (.5, -3.0, 1.15, 1.6), (2.55, -2.8, .7, 1.2)):
        n = 11
        q = np.linspace(-1, 1, n)
        low = [(x + v * w * .95, y + h * (.55 + .45 * abs(math.sin(i * 2.4 + x * 3)))) for i, v in enumerate(q)]
        hole = [oval(.13, .20, n=20) + [x - w * .35, y + h * .30], oval(.10, .13, n=20) + [x + w * .4, y + h * .38]]
        p.area([(x - w, y), (x + w, y)] + low[::-1], cloth, holes=hole, bevel=.2, relief=.10, line=.044)
        p.strap([(x - w - .12, y), (x + w + .12, y + .04)], .055, wood, line=.03)
    p.strap(smooth([(-1.0, -1.2), (-.2, -.95), (1.4, -1.9), (3.3, -1.7)], 40), .02, S, line=.02)
    T, K = hull(p, [(-3.4, -1.2), (-2.3, -.85), (.6, -.75), (2.0, -1.25), (3.6, -2.0)], [(-3.0, .3), (-1.4, .7), (1.2, .75), (3.2, .3)], wood, 5)
    for x, y, r in ((-1.2, .02, .34), (1.6, -.15, .28)):         # stove in, with ribs showing
        a = np.arange(9) * TAU / 9
        p.area(np.stack([x + r * (1 + .3 * (np.arange(9) % 2)) * np.cos(a), y + r * .75 * np.sin(a)], 1), mix(p.t.ink, S, .1), relief=0, hatch=0)
        for k in (-.12, .12):
            p.stroke([(x + k, y - r * .7), (x + k * 1.4, y + r * .6)], .05, P)
    p.strap([(3.55, -1.9), (3.6, -2.75)], .04, wood, line=.024), p.ball(3.6, -2.95, .22, G, ry=.27)
    for i in range(8):
        a = i * TAU / 8
        p.stroke([(3.6 + .36 * math.cos(a), -2.95 + .40 * math.sin(a)), (3.6 + .62 * math.cos(a), -2.95 + .66 * math.sin(a))], [.04, .012])
    for x, y, s in ((3.0, -3.7, .22), (4.2, -3.5, .18), (3.9, -4.1, .15), (-.6, -1.8, .18)):
        for k in (-1, 1):
            p.leaf([(x, y), (x + k * s * .8, y - s * .5), (x + k * s * 1.5, y - s * .1)], s * .5, P, line=.024)
    sea(p, .32, -4.3, 4.5)
    scrollcloud(p, [(-3.6, .55, .28, 1), (-3.0, .62, .24, -1), (3.0, .60, .26, 1), (3.6, .55, .30, -1)], mix(P, WHITE, .5))


@art(-4.6, -2.4, 4.6, 2.6, "A whirlpool, with what remains of a careful plan.")
def maelstrom(p):
    M, S, G, P = p.paints
    blue, pale = mix(p.t.water, M, .25), mix(P, WHITE, .5)
    p.area(oval(4.2, 2.0), blue, bevel=.5, relief=.2, line=.056)
    for k in range(3):                                           # three arms winding in
        t = np.linspace(0, 1, 150)
        r, a = 1 - .93 * t, k * TAU / 3 + t * 1.6 * TAU
        q = np.stack([4.0 * r * np.cos(a), 1.9 * r * np.sin(a) + .35 * t], 1)
        p.strap(q, lambda u: .20 - .16 * u, pale if k else mix(pale, blue, .4), line=.036, hatch=.6)
        r2, a2 = r * .97, a + .75
        p.stroke(np.stack([3.9 * r2 * np.cos(a2), 1.85 * r2 * np.sin(a2) + .35 * t], 1)[4:-20], tapered(126, .055))
    p.ball(0, .36, .52, mix(p.t.ink, M, .25), ry=.22, line=.044)
    T, K = hull(p, move([(-.9, -.3), (0, -.12), (.95, -.4)], 1.7, -.65, 1, 1, .5), move([(-.7, .2), (0, .38), (.7, .15)], 1.7, -.65, 1, 1, .5), mix(G, S, .5), 3, n=30)
    p.strap(move([(0, -.1), (.1, -1.35)], 1.7, -.65, 1, 1, .5), .05, S, line=.028), p.area(move([(.12, -1.25), (.85, -.4), (.05, -.35)], 1.7, -.65, 1, 1, .5), pale, bevel=.12, relief=.1)
    for x, y, tn in ((-2.0, -.55, .4), (-1.2, .95, -.5)):
        p.area(move(oval(.32, .22, 3), x, y, 1, 1, tn), mix(G, S, .4), bevel=.12, relief=.12)
        for k in (-.14, .14):
            p.stroke(move([(k, -.2), (k, .2)], x, y, 1, 1, tn), .04)
    fish(p, 2.4, .85, .42, -1, M, G, .3)


# --------------------------------------------------------------------------
# Kingdom of Kvatch
# --------------------------------------------------------------------------

@art(-5, -4.8, 3.6, 1, "A hare in armour riding a snail to war, as monks drew when the abbot was away.")
def lancehare(p):
    M, S, G, P = p.paints
    skin, fur, steel = mix(S, P, .3), mix(G, P, .35), mix(S, P, .5)
    p.area(smooth([(-2.6, -.1), (-1.8, -.5), (.5, -.6), (2.0, -.45), (3.3, .1), (1.2, .22), (-2.0, .2)], 70, True), skin, bevel=.25, relief=.2)
    p.strap(smooth([(-1.5, -.3), (-2.3, -.7), (-2.5, -1.4)], 22), lambda u: .36 - .1 * u, skin)
    for k in (-.14, .14):
        q = [(-2.5 + k, -1.5), (-2.75 + k * 2.4, -2.15)]
        p.strap(q, .045, skin, line=.026), p.ball(*q[1], .09, skin, line=.03)
    p.ball(-2.62, -1.45, .06, p.t.ink, line=0)
    p.ball(.95, -1.45, 1.15, M, line=.056), p.stroke(curl(.95, -1.45, 1.05, .10, 1.0, 2.1, 110), np.linspace(.075, .035, 110))
    p.strap(smooth([(-2.35, -1.05), (-1.3, -1.7), (-.55, -2.1)], 18), .04, G, line=.022)
    p.strap(smooth([(.0, -2.0), (-.45, -1.4), (-.35, -.85)], 18), .19, steel), p.leaf([(-.3, -.85), (-.6, -.80), (-.95, -.75)], .14, steel)
    blob(p, [(-.4, -1.9), (-.45, -2.8), (.1, -3.1), (.6, -2.7), (.65, -1.9), (.1, -1.7)], steel, 50, bevel=.3, relief=.25)
    for y in (-2.45, -2.15):
        pen(p, [(-.4, y), (.1, y + .1), (.6, y)], .04)
    for x, l in ((.35, .25), (.05, -.05)):
        p.leaf(smooth([(x, -3.6), (x + l, -4.15), (x + l * 1.8, -4.7)], 20), .17, fur)
    p.area(smooth([(.35, -3.05), (.4, -3.6), (0, -3.8), (-.45, -3.5), (-.65, -3.2), (-.4, -3.0), (0, -2.9)], 50, True), fur, bevel=.25, relief=.2)
    eye(p, -.12, -3.42, .10, -1), p.ball(-.62, -3.22, .05, p.t.ink, line=0)
    for k in (-.1, .05):
        p.stroke([(-.5, -3.15), (-.95, -3.2 + k * 2)], .02)
    p.strap([(1.9, -1.75), (-4.3, -3.25)], lambda u: .09 - .03 * u, mix(G, P, .2)), p.area([(-4.2, -3.38), (-4.9, -3.40), (-4.28, -3.05)], steel, bevel=.05, relief=.05)
    flag(p, -3.6, -2.95, .9, M, 1, .16)
    p.strap(smooth([(.35, -2.75), (.55, -2.3), (.1, -2.2)], 14), .14, steel)
    q = np.linspace(0, 1, 20)
    side = np.stack([.42 * (1 - q ** 2.6), -.45 + 1.0 * q], 1)
    out = np.concatenate([[(-.42, -.45)], side, side[::-1] * [-1, 1]]) + [-.75, -2.25]
    p.area(out, G, bevel=.09, relief=.09), p.device(-.75, -2.28, .30, M)
    ground(p, -2.9, 3.2, .3, 2)


@art(-3.6, -4.8, 3.6, 1, "A gargoyle on its corner, pretending it has always been there.")
def gargoyle(p):
    M, S, G, P = p.paints
    st = mix(P, S, .42)
    for s in (-1, 1):                                            # leathery wings
        q = np.array([(.4, -2.6), (1.2, -3.9), (2.0, -4.2), (3.1, -3.4), (3.3, -1.7), (2.6, -2.1), (2.2, -1.2), (1.6, -1.8), (1.1, -1.1), (.6, -1.5)]) * [s, 1]
        p.area(q, mix(st, M, .2), bevel=.12, relief=.08, line=.055)
        for e in ((3.3, -1.7), (2.2, -1.2), (1.1, -1.1)):
            p.strap([(s * 1.95, -4.05), (s * e[0], e[1])], lambda u: .07 - .04 * u, st, line=.03)
        p.leaf([(s * 2.0, -4.1), (s * 2.05, -4.4), (s * 1.95, -4.7)], .08, st)
    p.strap(smooth([(.9, -.5), (1.9, -.6), (2.4, .1), (2.0, .55)], 24), lambda u: .16 - .09 * u, st)
    blob(p, [(-.95, -.5), (-.9, -2.0), (-.55, -2.7), (.55, -2.7), (.9, -2.0), (.95, -.5), (0, -.3)], st, bevel=.6, relief=.45)
    for k in range(3):
        pen(p, [(-.4, -1.9 + .33 * k), (0, -1.8 + .33 * k), (.4, -1.9 + .33 * k)], .042)
    for s in (-1, 1):
        p.strap(smooth([(s * .85, -.9), (s * 1.45, -1.3), (s * 1.2, -.35)], 24), .29, st)
        p.strap(smooth([(s * .75, -2.4), (s * .95, -1.4), (s * .55, -.35)], 24), .20, st)
        for k in (-.18, 0, .18):
            p.leaf([(s * .55 + k, -.42), (s * .55 + k * 1.2, -.2), (s * .55 + k * 1.3, .1)], .08, st, line=.03), p.leaf([(s * 1.25 + k, -.40), (s * 1.28 + k * 1.2, -.2), (s * 1.28 + k * 1.3, .05)], .08, st, line=.03)
        p.leaf(smooth([(s * .5, -3.25), (s * 1.0, -3.45), (s * 1.25, -3.2)], 16), .22, st)
        p.strap(smooth([(s * .3, -3.7), (s * .55, -4.2), (s * .35, -4.55)], 16), lambda u: .14 * np.clip(1 - u, 0, 1) + .02, G)
    blob(p, [(-.6, -2.9), (-.62, -3.5), (0, -3.85), (.62, -3.5), (.6, -2.9), (0, -2.5)], st, 60, bevel=.35, relief=.28)
    for s in (-1, 1):
        p.ball(s * .27, -3.3, .13, G, line=.04), p.ball(s * .27, -3.28, .05, p.t.ink, line=0), p.stroke([(s * .08, -3.42), (s * .5, -3.6)], .09)
        p.area([(s * .2, -2.88), (s * .27, -3.1), (s * .34, -2.88)], WHITE, bevel=.03, relief=.03, line=.026, hatch=0)
    p.ball(0, -3.08, .13, st, ry=.09, line=.036), pen(p, [(-.42, -2.92), (0, -2.8), (.42, -2.92)], .06)
    for w, y in ((1.75, .1), (2.0, .42)):
        p.area(rect(-w, y - .02, w, y + .32), mix(P, S, .18), bevel=.07, relief=.08)
    for x in np.linspace(-1.5, 1.5, 7):
        p.ball(x, .26, .08, G, line=.026)


@art(-4.4, -3.8, 3.6, .8, "The iron boar wears what the knights left behind.")
def ironboar(p):
    M, S, G, P = p.paints
    fur, steel = mix(S, p.t.ink, .2), mix(S, P, .55)
    p.strap(np.concatenate([[(1.7, -1.9)], curl(2.15, -2.1, .28, .07, math.pi * .8, 1.3, 24)]), .06, fur, line=.03)
    for i, x in enumerate(np.linspace(-1.4, 1.2, 12)):
        p.leaf([(x, -2.5), (x + .12, -2.95 - .15 * (i % 2)), (x + .38, -3.3 - .15 * (i % 2))], .13, mix(fur, M, .4 * (i % 2)), line=.03)
    body(p, fur, G, (-2.85, -2.75, -2.35), 1.45, -.85, .24)
    for k, (x, w, h) in enumerate(((1.05, .62, .78), (.35, .66, .88), (-.40, .70, .96))):   # plates
        p.area(smooth([(x - w, -1.75), (x - w * .8, -1.75 - h * .8), (x, -1.80 - h), (x + w * .8, -1.75 - h * .75), (x + w * .8, -1.45), (x, -1.2), (x - w * .8, -1.35)], 50, True), steel if k != 1 else mix(steel, M, .5), bevel=.18, relief=.16)
        for a in (-1.55, -2.1):
            p.ball(x + w * .55, a, .07, G, line=.024)
    p.area(smooth([(-1.0, -2.6), (-1.9, -2.55), (-2.7, -1.95), (-3.5, -1.45), (-3.55, -1.05), (-2.8, -.85), (-1.8, -.80), (-1.0, -1.1)], 80, True), fur, bevel=.42, relief=.32)
    p.area(smooth([(-1.55, -2.55), (-2.2, -2.42), (-3.05, -1.75), (-2.75, -1.60), (-2.1, -1.9), (-1.5, -1.95)], 50, True), steel, bevel=.1, relief=.1)
    p.area([(-2.25, -2.45), (-2.65, -3.05), (-2.55, -2.15)], G, bevel=.06, relief=.07)
    p.ball(-3.52, -1.25, .17, mix(M, P, .3), ry=.26)
    for y in (-1.35, -1.17):
        p.ball(-3.56, y, .035, p.t.ink, line=0)
    for x in (-3.0, -2.7):
        p.strap(smooth([(x, -.98), (x - .35, -1.1), (x - .38, -1.65)], 18), lambda u: .11 * np.clip(1 - u, 0, 1) + .015, WHITE)
    p.leaf([(-1.5, -2.4), (-1.3, -2.85), (-1.45, -3.2)], .20, fur), eye(p, -2.3, -1.70, .10, -1)
    p.strap(smooth([(-1.35, -2.6), (-1.55, -1.7), (-1.3, -.95)], 20), .10, M)
    ground(p, -2.9, 2.5)


# --------------------------------------------------------------------------
# Kingdom of Sutch
# --------------------------------------------------------------------------

def crystal(p, x, y, w, h, lean, c):
    """A six-sided spar, bright on the left."""
    t = np.array([lean, 0])
    a, b, d, e, f, g = (x - w, y), (x - w, y - h * .72) + t * .72, (x, y - h) + t, (x + w, y - h * .66) + t * .7, (x + w, y), (x + w * .15, y)
    m = (x + w * .15, y - h * .60) + t * .65
    p.area([a, b, m, g], mix(c, WHITE, .4), bevel=.05, relief=.05, line=.04), p.area([g, m, e, f], mix(c, p.t.ink, .10), bevel=.05, relief=.05, line=.04, shade=.12)
    p.area([b, d, m], mix(c, WHITE, .65), bevel=.04, relief=.04, line=.036, hatch=.3), p.area([d, e, m], c, bevel=.04, relief=.04, line=.036)


@art(-4.2, -4, 4.2, 1, "The salt lion, maned in rock crystal. It licks caravans, and then they are smaller.")
def saltlion(p):
    M, S, G, P = p.paints
    fur, salt = mix(M, P, .30), mix(S, P, .5)
    q = smooth([(1.7, -1.7), (2.7, -1.5), (3.2, -2.4), (2.8, -3.0)], 30)
    p.strap(q, lambda u: .13 - .05 * u, fur)
    for l in (-.15, .05, .2):
        crystal(p, 2.8 + l, -2.9, .10, .55, l, salt)
    body(p, fur, mix(S, p.t.ink, .3), (-2.4, -2.0, -2.15), 1.6, -.95, .27, 3)
    for i in range(22):                                          # the mane
        a = i * TAU / 11 + (.28 if i > 10 else 0)
        r0, r1 = (.75, 1.55) if i < 11 else (.55, 1.12)
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        o = np.array([-1.75, -2.35])
        for s, c in ((-1, mix(salt, WHITE, .5)), (1, mix(salt, S, .4))):
            p.area([o + u * r0, o + u * r0 + s * v * .24, o + u * (r1 - .22) + s * v * .20, o + u * r1], c, bevel=.05, relief=.05, line=.036)
    p.area(smooth([(-1.0, -2.4), (-1.35, -3.05), (-2.05, -3.05), (-2.5, -2.6), (-2.75, -2.0), (-2.2, -1.65), (-1.4, -1.75)], 70, True), fur, bevel=.4, relief=.3)
    for x in (-2.0, -1.3):
        p.ball(x, -3.0, .19, fur, line=.04)
    p.area([(-2.80, -2.30), (-2.45, -2.36), (-2.55, -2.10)], mix(S, p.t.ink, .5), bevel=.04, relief=.04, line=.03)
    eye(p, -2.18, -2.52, .10, -1), pen(p, [(-2.55, -2.1), (-2.45, -1.92), (-2.05, -1.95)], .05), pen(p, [(-2.4, -2.72), (-2.15, -2.76), (-1.95, -2.64)], .07)
    p.leaf(smooth([(-2.55, -1.95), (-2.7, -1.7), (-2.65, -1.45)], 12), .10, mix((190, 96, 74), P, .3), line=.03)
    for x, w in ((-3.2, .5), (3.2, .6), (.0, .7)):
        p.area([(x - w, .35), (x - w * .5, .12), (x + w * .5, .12), (x + w, .35), (x + w * .3, .52), (x - w * .6, .5)], mix(P, WHITE, .5), bevel=.06, relief=.05, line=.036)
    ground(p, -2.8, 2.8, .05, 1)


@art(-3.8, -4.6, 3.8, 1.1, "Salt that has been left alone.")
def crystals(p):
    M, S, G, P = p.paints
    a, b = mix(S, P, .35), mix(M, P, .45)
    for x, w, h, l, c in ((-1.6, .38, 2.6, -.9, a), (1.7, .40, 2.8, .9, b), (-.75, .42, 3.6, -.5, b), (.85, .42, 3.4, .45, a), (.05, .55, 4.4, .05, a), (-2.3, .30, 1.4, -.9, b), (2.4, .30, 1.6, .9, a),
                          (-1.2, .34, 1.9, -.25, a), (1.25, .32, 1.7, .3, b), (.45, .30, 1.4, .1, b), (-.45, .30, 1.5, -.1, a)):
        crystal(p, x, .4, w, h, l, c)
    p.area(np.concatenate([smooth([(-3.4, .7), (-2.4, .25), (-1.0, .42), (.4, .25), (1.8, .42), (2.7, .28), (3.4, .7)], 60), [(2.6, .9), (-2.6, .9)]]), mix(P, WHITE, .3), bevel=.15, relief=.12)
    for x, y in ((-2.9, -2.6), (2.9, -3.1), (-1.9, -3.9), (1.6, -4.1)):
        for k in range(4):
            c = k * math.pi / 4
            r = .26 if k % 2 == 0 else .13
            p.stroke([(x - r * math.cos(c), y - r * math.sin(c)), (x + r * math.cos(c), y + r * math.sin(c))], .035)


@art(-3.4, -5, 3.8, 1, "The well wyrm. The water has been excellent since it moved in.")
def wellwyrm(p):
    M, S, G, P = p.paints
    st, c = mix(P, S, .3), mix(S, M, .25)
    wood = mix(G, S, .5)
    for x in (-1.35, 1.35):
        p.area(rect(x - .13, -3.9, x + .13, -1.2), wood, bevel=.05, relief=.06)
    p.strap([(-1.35, -3.1), (1.35, -3.1)], .09, wood), p.stroke([(.6, -3.05), (.6, -2.3)], .045)
    for k in range(4):
        p.strap([(.45 + .1 * k, -3.2), (.45 + .1 * k, -3.0)], .045, P, line=.022)
    p.area([(.32, -2.3), (.88, -2.3), (.80, -1.75), (.40, -1.75)], wood, bevel=.06, relief=.07)
    p.area([(-1.9, -3.8), (0, -4.75), (1.9, -3.8), (1.65, -3.6), (0, -4.4), (-1.65, -3.6)], M, bevel=.08, relief=.09)
    p.area(oval(1.5, .32) + [0, -1.45], mix(p.t.ink, S, .2), relief=0, hatch=0)
    neck = smooth([(-.5, -1.2), (-.7, -2.2), (-.1, -2.6), (-.55, -3.0)], 50)
    p.strap(neck, lambda u: .36 - .13 * u, c), scales(p, neck, lambda u: .36 - .13 * u, .22, .02, .85)
    p.area(move(smooth([(.35, .1), (.3, -.3), (-.1, -.38), (-.75, -.12), (-.95, .05), (-.7, .16), (0, .26)], 50, True), -.65, -2.95), c, bevel=.2, relief=.16)
    eye(p, -.78, -3.08, .085, -1), pen(p, [(-1.5, -2.85), (-1.1, -2.78), (-.75, -2.82)], .04)
    for k in (-.05, .18):
        p.strap(smooth([(-.45 + k, -3.2), (-.25 + k, -3.5), (.05 + k, -3.55)], 12), lambda u: .07 * np.clip(1 - u, 0, 1) + .015, G, line=.026)
    box, inside = p.shape(rect(-1.6, -1.4, 1.6, .5))
    _, x, _ = p.window(-1.6, -1.4, 1.6, .5)
    p.lay(box, inside, .9 * np.sqrt(np.clip(1.05 - (x / 1.6) ** 2, 0, 1)), st, angle=.05)
    for r in range(5):
        y = -1.38 + .38 * r
        p.stroke([(-1.55, y), (1.55, y)], .028)
        for k in np.arange(-1.35 + .27 * (r % 2), 1.5, .54):
            p.stroke([(k, y), (k, y + .36)], .026)
    p.strap(smooth([(-1.72, -1.38), (0, -1.12), (1.72, -1.38)], 30), .15, mix(st, WHITE, .2))
    tail = smooth([(1.5, -1.35), (2.1, -1.1), (1.7, -.3), (2.4, .25), (3.2, -.05), (3.2, -.6)], 60)
    p.strap(tail, lambda u: .27 * np.clip(1 - u, 0, 1) ** .7 + .03, c), scales(p, tail, lambda u: .27 * np.clip(1 - u, 0, 1) ** .7 + .03, .2, .03, .8)
    ground(p, -2.9, 3.4, .55, 2), tuft(p, -2.3, .5)


# --------------------------------------------------------------------------
# Kingdom of the Reach
# --------------------------------------------------------------------------

@art(-4.2, -4.4, 3.4, .8, "The bell ram. In fog the shepherds follow the sound, and so does the fog.")
def bellram(p):
    M, S, G, P = p.paints
    wool, skin = mix(P, WHITE, .3), mix(S, p.t.ink, .25)
    for x in (-1.0, 1.0):
        limb(p, x, -1.2, .19, mix(skin, p.t.ink, .2), p.t.ink)
    for x in (-1.35, .65):
        limb(p, x, -1.2, .21, skin, p.t.ink)
    rows = [(-1.6 + .5 * i, -1.35 + .06 * (i % 2), .42) for i in range(7)] + [(-1.7 + .52 * i, -1.9, .44) for i in range(7)] + [(-1.35 + .5 * i, -2.4 - .12 * math.sin(i / 5 * 3.1), .42) for i in range(6)]
    billow(p, rows, wool, line=.05)
    for i, (x, y, r) in enumerate(rows):
        p.stroke(curl(x, y, r * .55, r * .12, i * 1.3, (1 if i % 2 else -1) * 1.2, 24), .036)
    p.area(smooth([(-1.5, -2.75), (-2.1, -3.0), (-2.6, -2.7), (-3.0, -1.95), (-2.75, -1.65), (-2.2, -1.75), (-1.6, -2.0)], 60, True), skin, bevel=.3, relief=.24)
    billow(p, [(-1.75, -2.95, .26), (-2.1, -3.1, .24), (-1.45, -2.75, .26)], wool, line=.04)
    c = curl(-1.55, -2.45, .92, .20, -1.9, 1.15, 70)
    p.strap(c, lambda u: .27 - .17 * u, G, line=.052)
    for i in range(5, 62, 6):
        n = normals(c)[i]
        w = .25 - .16 * i / 70
        p.stroke([c[i] - n * w, c[i] + n * w], .032)
    eye(p, -2.45, -2.45, .10, -1), p.ball(-2.9, -1.95, .04, p.t.ink, line=0), pen(p, [(-2.9, -1.78), (-2.65, -1.80), (-2.45, -1.92)], .04)
    for (x, y), s in (((-1.55, -1.45), .42), ((-.75, -2.05), .30), ((-2.25, -3.45), .0)):
        if s:
            p.stroke([(x, y - .45 * s - .22), (x, y - .4 * s)], .04)
            q = np.linspace(0, 1, 20)
            sd = np.stack([s * (.28 + .20 * q ** .5 + .32 * q ** 4), y - .5 * s + 1.25 * s * q], 1)
            p.ball(x, y + .82 * s, .13 * s + .03, S, line=.03), p.area(np.concatenate([sd, (sd * [-1, 1])[::-1]]) + [x, 0], mix(G, M, .25), bevel=.2 * s, relief=.18 * s), p.stroke([(x - s * .5, y + .35 * s), (x + s * .5, y + .35 * s)], .03)
    for k in (.55, .85):
        a = np.linspace(2.5, 3.6, 14)
        p.stroke(np.stack([-1.7 + 1.9 * k * np.cos(a) - .6, -1.2 + 1.3 * k * np.sin(a)], 1), tapered(14, .045))
    ground(p, -2.8, 2.4)


@art(-4.8, -3.8, 4.8, 2, "A toll bridge. The toll is taken by whoever lives beneath.")
def tollbridge(p):
    M, S, G, P = p.paints
    st, moss = mix(P, S, .3), mix((104, 122, 70), S, .35)
    t = np.linspace(-1, 1, 50)
    top, under = np.stack([4.3 * t, -.35 - 1.5 * np.cos(t * math.pi / 2)], 1), np.stack([2.3 * np.cos(np.linspace(0, math.pi, 40)), .75 - 1.75 * np.sin(np.linspace(0, math.pi, 40))], 1)
    p.area(np.concatenate([under, [(-2.3, .9), (2.3, .9)]]), mix(p.t.ink, M, .25), relief=0, hatch=0)
    skin = mix(moss, P, .15)                                     # the householder
    p.area(smooth([(-1.2, .8), (-1.15, -.05), (-.5, -.55), (.4, -.5), (1.1, .1), (1.2, .8)], 60, True), skin, bevel=.4, relief=.3)
    for x in (-.45, .35):
        p.ball(x, .02, .19, G, line=.044), p.ball(x - .04, .04, .07, p.t.ink, line=0), pen(p, [(x - .28, -.22), (x, -.30), (x + .28, -.18)], .08)
    p.leaf([(-.05, .02), (-.18, .32), (-.10, .55)], .19, mix(skin, M, .25))
    for s in (-1, 1):
        p.leaf(smooth([(s * 1.0, .1), (s * 1.5, -.1), (s * 1.75, -.35)], 14), .19, skin)
        for k in range(4):
            p.strap([(s * 1.95 - s * .15 * k, .85), (s * 1.95 - s * .15 * k, .42)], .085, skin, line=.034)
    p.area(np.concatenate([top, [(4.3, .9), (2.3, .9)], under, [(-2.3, .9), (-4.3, .9)]]), st, bevel=.08, relief=.08, line=.054)
    for a in np.linspace(.08, math.pi - .08, 13):
        p.stroke([(2.32 * math.cos(a), .75 - 1.77 * math.sin(a)), (2.72 * math.cos(a), .75 - 2.12 * math.sin(a))], .034)
    for s in (-1, 1):
        for y in (-.1, .3, .65):
            p.stroke([(s * 2.6, y), (s * 4.2, y)], .026)
        for x, y in ((3.0, -.1), (3.7, -.1), (3.35, .3), (4.0, .3), (3.0, .65), (3.7, .65)):
            p.stroke([(s * x, y), (s * x, y + .32)], .024)
    p.strap(top + [0, -.10], .15, mix(st, WHITE, .2))
    for i in range(3, 50, 7):
        p.area(rect(top[i][0] - .16, top[i][1] - .62, top[i][0] + .16, top[i][1] - .12), st, bevel=.05, relief=.06)
    for x, y in ((-3.3, -.85), (-1.7, -1.65), (2.6, -1.25)):
        billow(p, [(x - .2, y + .05, .17), (x, y, .20), (x + .22, y + .05, .16)], moss, line=.03)
    p.strap([(.6, -1.9), (.6, -3.3)], .055, mix(G, S, .5), line=.03), p.area(rect(.05, -3.5, 1.15, -2.9), mix(G, P, .3), bevel=.05, relief=.06)
    p.ball(.6, -3.2, .17, G, line=.034), p.stroke([(.15, -3.2), (.33, -3.2)], .04), p.stroke([(.87, -3.2), (1.05, -3.2)], .04)
    sea(p, .82, -4.5, 4.5)


@art(-3.8, -3.2, 3.8, 1.2, "The silver mole. Miners leave it the last candle of every shift.")
def silvermole(p):
    M, S, G, P = p.paints
    fur, earth = mix(M, P, .2), mix(S, G, .3)
    blob(p, [(-1.6, .2), (-1.7, -1.2), (-1.0, -2.2), (.6, -2.4), (2.0, -1.6), (2.4, .2)], fur, bevel=.9, relief=.65)
    for k in range(16):
        x, y = -.9 + .42 * (k % 7), -1.75 + .42 * (k // 7) + .05 * (k % 3)
        pen(p, [(x, y), (x + .14, y + .06), (x + .24, y + .20)], .04, 8)
    p.area(smooth([(-1.0, -1.9), (-1.9, -1.6), (-3.0, -.95), (-3.1, -.7), (-2.0, -.55), (-1.1, -.5)], 60, True), fur, bevel=.35, relief=.28)
    p.ball(-3.08, -.85, .19, mix((190, 96, 74), P, .35), line=.04)
    for k in (-.2, 0, .2):
        p.stroke([(-2.75, -.8), (-3.35, -.45 + k)], .02), p.stroke([(-2.75, -.9), (-3.3, -1.25 + k)], .02)
    p.ball(-1.85, -1.22, .055, p.t.ink, line=0), pen(p, [(-2.7, -.66), (-2.3, -.60), (-1.95, -.70)], .04)
    p.area(smooth([(-1.9, -1.62), (-1.75, -2.15), (-1.1, -2.35), (-.7, -1.95), (-1.2, -1.7)], 40, True), G, bevel=.15, relief=.14)      # a helmet with a candle
    p.strap([(-1.45, -2.2), (-1.5, -2.6)], .09, mix(P, WHITE, .5), line=.03), p.leaf([(-1.5, -2.62), (-1.56, -2.8), (-1.48, -3.0)], .09, M, line=.026)
    for x, y, tn in ((-1.5, -.15, .35), (1.0, .05, 0)):
        p.ball(x, y, .42, mix(fur, P, .3), ry=.33)
        for k in range(4):
            a = tn + 1.9 + .42 * k
            p.strap([(x + .3 * math.cos(a), y + .25 * math.sin(a)), (x + .95 * math.cos(a), y + .80 * math.sin(a))], lambda u: .11 * np.clip(1 - u, 0, 1) + .02, mix(P, WHITE, .4), line=.034)
    p.area(np.concatenate([smooth([(-3.4, .75), (-2.4, .35), (-1.4, .55), (-.2, .25), (1.2, .5), (2.4, .1), (3.4, .75)], 60), [(3.4, .95), (-3.4, .95)]]), earth, bevel=.2, relief=.16)
    for x, y, r in ((-2.2, .55, .20), (-.4, .50, .24), (.5, .62, .16), (2.0, .48, .22), (2.75, .62, .14)):
        a = np.arange(7) * TAU / 7
        p.area(np.stack([x + r * (1 + .2 * np.sin(a * 3 + x)) * np.cos(a), y + r * .8 * np.sin(a)], 1), mix(P, WHITE, .6), bevel=.06, relief=.07, line=.034)
        p.stroke([(x - r * .3, y - r * .3), (x + r * .1, y + r * .1)], .03)


# --------------------------------------------------------------------------
# Nord clans
# --------------------------------------------------------------------------

@art(-4.6, -4.4, 3.8, .9, "A mammoth in its winter coat.")
def mammoth(p):
    M, S, G, P = p.paints
    c, dark, ivory = M, mix(M, p.t.ink, .28), mix(P, WHITE, .5)
    for x in (-.7, 1.2):
        limb(p, x, -1.3, .42, dark, G, 0, .03)
    blob(p, [(-1.9, -1.6), (-1.7, -2.9), (-.7, -3.35), (.7, -2.9), (2.1, -2.3), (2.4, -1.3), (1.4, -.8), (-1.2, -.8)], c, bevel=.9, relief=.65)
    for x in (-1.3, 1.75):
        limb(p, x, -1.3, .46, c, G, 0, .02)
    for r in range(3):                                           # the coat, in ranks
        for k in range(10 - r):
            x = -1.6 + .42 * k + .2 * (r % 2)
            y = (-1.25, -1.75, -2.25)[r] - .25 * math.sin((x + 1.6) * .75)
            p.leaf([(x, y - .25), (x + .04, y + .15), (x - .04, y + .62)], .23, (dark, c, mix(c, G, .25))[(k + r) % 3], line=.03)
    trunk = smooth([(-2.6, -2.2), (-3.2, -1.4), (-3.1, -.6), (-3.5, -.15), (-3.95, -.45)], 60)
    p.strap(trunk, lambda u: .42 - .28 * u, c)
    for i in range(14, 54, 6):
        n, w = normals(trunk)[i], .40 - .28 * i / 60
        pen(p, [trunk[i] - n * w, trunk[i] + (trunk[i + 1] - trunk[i]) * 1.2, trunk[i] + n * w], .03, 8)
    blob(p, [(-2.95, -2.4), (-2.75, -3.5), (-2.1, -4.05), (-1.4, -3.5), (-1.3, -2.4), (-2.0, -1.75), (-2.6, -1.8)], c, bevel=.5, relief=.4)
    for k in range(5):
        p.leaf([(-2.45 + .2 * k, -3.9), (-2.45 + .24 * k, -3.55), (-2.4 + .27 * k, -3.15)], .14, dark if k % 2 else c, line=.03)
    p.area(smooth([(-1.55, -3.0), (-1.1, -2.95), (-1.05, -2.3), (-1.4, -2.0), (-1.65, -2.4)], 40, True), dark, bevel=.14, relief=.12)
    for dx, tone in ((.35, .15), (0, 0)):
        p.strap(smooth([(-2.3 + dx, -1.95), (-2.6 + dx, -.95), (-3.5 + dx, -.75), (-4.2 + dx, -1.4), (-4.1 + dx, -2.1)], 50), lambda u: .19 * np.clip(1 - u, 0, 1) ** .6 + .02, mix(ivory, S, tone))
    eye(p, -2.45, -2.65, .10, -1)
    p.strap(smooth([(2.3, -1.8), (2.65, -1.4), (2.6, -.8)], 16), lambda u: .10 - .04 * u, dark)
    ground(p, -2.9, 3.1)


@art(-5.6, -4.4, 5.6, 1, "Two ravens. One remembers things and the other corrects it.")
def ravens(p):
    M, S, G, P = p.paints
    dark, mid = mix(S, p.t.ink, .65), mix(S, p.t.ink, .35)
    p.strap(smooth([(-4.4, .15), (-1.6, .3), (1.4, .05), (4.4, .35)], 40), lambda u: .22 - .05 * u, mix(G, S, .55))
    p.strap(smooth([(1.8, .15), (2.4, -.5), (3.2, -.7)], 20), lambda u: .12 - .07 * u, mix(G, S, .55))
    def raven(x, y, s, way, turn, gape):
        Q = lambda q: move(q, x, y, s, way, turn)
        for k in range(3):
            p.leaf(Q(smooth([(1.0, -.7), (1.6, -.25 + .12 * k), (2.2 - .1 * k, .15 + .16 * k)], 14)), .19 * s, dark if k % 2 else mid)
        p.area(Q(smooth([(-.95, -1.75), (-.3, -1.9), (.7, -1.4), (1.35, -.6), (.7, -.15), (-.3, -.2), (-.95, -.8)], 70, True)), dark, bevel=.5 * s, relief=.4 * s)
        for k in range(5):
            p.leaf(Q(smooth([(-.35 + .10 * k, -1.45 + .17 * k), (.45 + .08 * k, -1.05 + .17 * k), (1.55 - .12 * k, -.35 + .10 * k)], 16)), .17 * s, mid if k % 2 else dark, line=.034)
        p.area(Q(smooth([(-.35, -1.6), (-.35, -2.2), (-.8, -2.5), (-1.3, -2.25), (-1.35, -1.8), (-.95, -1.35)], 50, True)), dark, bevel=.3 * s, relief=.25 * s)
        p.area(Q([(-1.22, -2.28), (-2.05, -2.15 - gape), (-2.15, -2.0 - gape), (-1.3, -2.02)]), G, bevel=.06, relief=.07), p.area(Q([(-1.28, -2.0), (-1.95, -1.92 + gape), (-1.28, -1.80)]), mix(G, S, .4), bevel=.05, relief=.05)
        e = Q([(-1.0, -2.2)])[0]
        p.ball(*e, .095 * s, G, line=.03), p.ball(*e, .045 * s, p.t.ink, line=0)
        for k in range(4):
            p.leaf(Q([(-.95 + .1 * k, -1.5), (-1.02 + .1 * k, -1.3), (-.98 + .12 * k, -1.02)]), .08 * s, mid, line=.024)
        for f in (-.05, .3):
            q = Q([(f, -.25), (f, .08)])
            p.strap(q, .055 * s, G, line=.026)
            for d in (-.18, 0, .16):
                p.stroke([q[1], q[1] + [d, .14]], .05, G)
    raven(-2.25, .10, 1.15, -1, -.12, .16)
    raven(2.35, .05, 1.05, 1, .10, .0)
    triskele(p, .1, -3.7, .42, M, G)


@art(-5, -3.8, 5, 1.2, "A sleeping giant. The path goes round it by common consent.")
def sleepinggiant(p):
    M, S, G, P = p.paints
    turf, st, fir = mix((112, 124, 76), S, .3), mix(P, S, .4), mix(S, (78, 98, 72), .55)
    for x, y, s in ((-.2, -1.75, .8), (.45, -2.05, 1.0), (1.2, -2.1, .85), (1.9, -1.85, .7)):
        tree(p, x, y, s, fir, "fir")
    blob(p, [(-1.9, .6), (-1.5, -.9), (-.3, -1.85), (1.2, -2.25), (2.5, -1.8), (3.5, -.8), (4.4, .6)], turf, 120, bevel=1.0, relief=.7)
    p.strap(smooth([(-.9, -1.0), (.3, -.7), (.9, .1), (.0, .55), (-1.4, .55)], 50), lambda u: .42 - .12 * u, mix(st, turf, .35))
    for k in range(4):
        p.strap([(-1.5 + .02 * k, .22 + .16 * k), (-2.0 - .05 * (k % 2), .24 + .16 * k)], .085, st, line=.034)
    p.area(smooth([(-1.5, .75), (-1.4, -.3), (-1.9, -1.0), (-2.9, -1.15), (-3.6, -.75), (-3.75, -.35), (-4.15, .0), (-3.8, .15), (-3.85, .5), (-3.4, .8)], 110, True), st, bevel=.45, relief=.35)
    for k, (x, y) in enumerate(((-3.7, .45), (-3.4, .55), (-3.1, .55), (-2.8, .5), (-2.5, .45), (-2.2, .4))):     # a beard of roots and grass
        p.leaf(smooth([(x, y - .1), (x + .02, y + .2), (x + .1 * (-1) ** k, y + .5)], 12), .18, turf if k % 2 else mix(turf, M, .3), line=.032)
    billow(p, [(-3.1, -1.15, .27), (-2.6, -1.35, .33), (-2.0, -1.2, .33), (-1.6, -.8, .30)], turf, line=.04)
    tree(p, -2.35, -1.35, .75, fir, "fir")
    pen(p, [(-3.35, -.32), (-3.0, -.20), (-2.65, -.34)], .08), pen(p, [(-3.5, -.58), (-3.0, -.74), (-2.55, -.58)], .11)
    pen(p, [(-3.8, .32), (-3.45, .28), (-3.2, .36)], .06), p.ball(-3.95, .06, .05, p.t.ink, line=0)
    p.strap(curl(-1.95, -.15, .24, .06, .5, 1.0, 24), .07, st, line=.034)
    for k in range(3):
        c = curl(-4.35 - .02 * k, -.6 - .55 * k, .15 + .05 * k, .04, math.pi / 2, 1.2, 24)
        p.stroke(c, .045)
    rock(p, 3.0, .75, .4, .35, st), rock(p, 1.6, .8, .3, .25, st), ground(p, -4.4, 4.6, .82, 2)


# --------------------------------------------------------------------------
# Reachmen
# --------------------------------------------------------------------------

@art(-5, -5.2, 5, 1, "The antlered owl, which the hill people do not discuss with visitors.")
def hornowl(p):
    M, S, G, P = p.paints
    c, pale, horn = mix(S, P, .15), mix(P, WHITE, .15), mix(G, P, .25)
    for s in (-1, 1):
        q = smooth([(s * .35, -3.3), (s * .8, -4.0), (s * 1.7, -4.2), (s * 2.3, -4.9)], 40)
        p.strap(q, lambda u: .13 - .08 * u, horn)
        for i, dx, dy in ((12, .05, -.75), (22, .15, -.75), (29, .75, .05)):
            p.strap(smooth([q[i], q[i] + [s * dx * .5, dy * .6], q[i] + [s * dx, dy]], 12), lambda u: .08 - .055 * u, horn, line=.032)
        wing(p, s * .65, -2.35, 1.12, s, .55, (S, mix(M, P, .15), c), 7)
    for k in (-.35, 0, .35):
        p.leaf([(k, -.8), (k * 1.3, -.2), (k * 1.6, .4)], .24, c)
    blob(p, [(-.9, -1.6), (-.85, -2.9), (0, -3.55), (.85, -2.9), (.9, -1.6), (0, -.45)], c, bevel=.6, relief=.45)
    triskele(p, 0, -1.55, .55, M, G)
    for s in (-1, 1):
        p.ball(s * .38, -2.80, .40, pale, line=.044), p.stroke(curl(s * .38, -2.80, .34, .22, 0, s * 1.0, 30), .03), p.ball(s * .38, -2.80, .19, G, line=.036), p.ball(s * .38, -2.80, .09, p.t.ink, line=0)
        for k in (-.13, .0, .13):
            p.leaf([(s * .38 + k, -.68), (s * .38 + k, -.42), (s * .38 + k * 1.2, -.18)], .07, G, line=.026)
    p.area([(-.11, -2.65), (.11, -2.65), (0, -2.25)], G, bevel=.05, relief=.06)
    p.strap(smooth([(-1.6, -.10), (0, -.22), (1.7, -.05)], 24), .11, mix(G, S, .55))


@art(-3.8, -3.8, 3.8, 1.2, "Bog lights. Each is somebody's shortcut.")
def wisps(p):
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .5)
    for x, h, k in ((-2.9, 2.2, -.3), (-2.55, 1.5, .2), (2.8, 2.4, .3), (2.4, 1.6, -.2), (3.1, 1.3, .3)):
        q = smooth([(x, .5), (x + k * .3, .5 - h * .6), (x + k, .5 - h)], 18)
        p.strap(q, .045, M, line=.026), p.strap([q[-1], q[-1] + [k * .1, -.45]], .11, mix(S, p.t.ink, .2), line=.03)
    for x, y, r, w in ((-1.35, -1.3, .42, 1), (.35, -2.4, .52, -1), (1.45, -.9, .36, 1)):
        for i in range(12):
            a = i * TAU / 12
            p.stroke([(x + r * 1.35 * math.cos(a), y + r * 1.35 * math.sin(a)), (x + r * (1.75 + .2 * (i % 2)) * math.cos(a), y + r * (1.75 + .2 * (i % 2)) * math.sin(a))], [.04, .012])
        p.strap(smooth([(x, y + r * .4), (x + .25 * w, y + r * 1.8), (x - .15 * w, y + r * 2.7), (x + .12 * w, y + r * 3.6)], 30), lambda u, r=r: r * .62 * np.clip(1 - u, 0, 1) ** .8 + .015, mix(G, pale, .4), line=.036, hatch=.5)
        p.ball(x, y, r, mix(G, pale, .35), line=.046, hatch=.5), p.stroke(curl(x, y, r * .72, r * .12, 0, w * 1.5, 40), np.linspace(.055, .028, 40), M)
    p.area(oval(3.2, .42) + [0, .55], mix(p.t.water, S, .2), bevel=.2, relief=.08, line=.046)
    for x, w in ((-1.4, .6), (.3, .8), (1.5, .5)):
        pen(p, [(x - w, .52), (x, .48), (x + w, .52)], .045), pen(p, [(x - w * .5, .72), (x, .70), (x + w * .5, .72)], .034)
    for x in (-2.2, -.6, .9, 2.1):
        billow(p, [(x - .18, .9, .15), (x, .85, .19), (x + .19, .9, .15)], mix(M, P, .1), line=.03)


@art(-4.2, -4.8, 3.8, .9, "A horse woven from willow for the turn of the year. Every village's is said to be the smaller one.")
def wickerhorse(p):
    M, S, G, P = p.paints
    osier, dark = mix(G, P, .15), mix(S, G, .3)
    parts = [smooth([(-1.7, -1.5), (-1.3, -2.3), (0, -2.2), (1.4, -2.4), (1.9, -1.6), (1.3, -.95), (-.1, -.85), (-1.4, -1.0)], 110, True),
             smooth([(-.8, -2.2), (-1.2, -3.2), (-1.8, -4.0), (-2.3, -3.9), (-3.3, -3.0), (-3.3, -2.65), (-2.9, -2.6), (-2.2, -2.95), (-2.0, -2.2), (-1.7, -1.5)], 110, True)]
    for x, k in ((-1.0, .2), (1.45, .15), (-1.4, 0), (1.05, 0)):
        for d in (-.14, 0, .14):
            p.strap(smooth([(x + d * 1.4, -1.2), (x + d * .5, -.6), (x + d, .05)], 16), .062, mix(osier, dark, k * 3 + .2 * (d == 0)), line=.028)
        for y in (-.75, -.35, -.05):
            p.strap([(x - .24, y), (x + .24, y - .04)], .05, dark, line=.024)
    for q in parts:
        box, inside = p.area(q, osier, bevel=.4, relief=.26, line=.06)
        _, x, y = p.window(*q.min(0), *q.max(0))
        u, v = x / .20, y / .16                                  # basket weave
        over = (np.floor(u) + np.floor(v)) % 2 == 0
        tint(p, box, over & (inside > .05), osier, dark)
        ink_on(p, box, ((np.abs(v - np.round(v)) < .11) | ((np.abs(u - np.round(u)) < .08) & over)) * (inside > .04) * .8)
        p.strap(np.concatenate([q, q[:2]]), .065, dark, line=.028)
    for k in range(8):                                           # ribbons and grass for a mane
        a = np.array([-1.75 + .13 * k, -3.95 + .27 * k])
        p.strap(smooth([a, a + [.42, -.12], a + [.72, .22 + .05 * (k % 2)]], 14), lambda u: .075 * np.clip(1.1 - u, 0, 1), (M, S, G)[k % 3], line=.026)
    for k in range(5):
        p.strap(smooth([(1.8, -1.9), (2.5, -2.0 + .15 * k), (2.7 + .1 * k, -1.0 + .15 * k)], 18), lambda u: .08 * np.clip(1.1 - u, 0, 1), (M, G, S)[k % 3], line=.026)
    for x in (-1.95, -1.65):
        p.leaf([(x, -3.9), (x + .06, -4.25), (x + .14, -4.6)], .12, dark)
    p.ball(-2.55, -3.35, .17, M, line=.044), p.ball(-2.55, -3.35, .06, G, line=.02)
    for i, x in enumerate(np.linspace(-1.1, 1.4, 6)):
        p.ball(x, -2.35 + .06 * math.sin(i * 2), .15, (M, mix(P, WHITE, .3))[i % 2], line=.032), p.ball(x, -2.35 + .06 * math.sin(i * 2), .055, G, line=.02)
    ground(p, -2.7, 2.7, .12)


# --------------------------------------------------------------------------
# Republic of Dragonstar
# --------------------------------------------------------------------------

@art(-8.2, -4.6, 8.2, 2.2, "The rukh of the travellers' tales, taking an elephant home.")
def rukh(p):
    M, S, G, P = p.paints
    for s in (1, -1):
        wing(p, s * .35, -1.9, 2.15, s, .78, (M, G, mix(S, P, .1)), 11)
    for k in range(6):
        p.leaf(smooth([(.2 * (k - 2.5) * .4, -.9), ((k - 2.5) * .28, -.1), ((k - 2.5) * .46, .75)], 16), .26, (S, G)[k % 2])
    blob(p, [(-.75, -1.6), (-.55, -2.5), (.55, -2.5), (.75, -1.6), (.4, -.7), (-.4, -.7)], mix(S, P, .1), bevel=.5, relief=.38)
    for r in range(3):
        for i in range(4 - r % 2):
            x = (i - (3 - r % 2) / 2) * .32
            p.leaf([(x, -1.95 + .33 * r), (x, -1.75 + .33 * r), (x, -1.45 + .33 * r)], .13, G if (i + r) % 2 else mix(P, G, .3), line=.026)
    p.strap(smooth([(0, -2.3), (-.1, -2.9), (-.35, -3.3)], 18), lambda u: .42 - .10 * u, mix(S, P, .1)), p.ball(-.42, -3.4, .37, mix(S, P, .1))
    p.area(smooth([(-.62, -3.62), (-1.05, -3.55), (-1.30, -3.15), (-1.0, -3.28), (-.60, -3.22)], 34, True), G, bevel=.09, relief=.1), eye(p, -.52, -3.48, .10, -1)
    for k in range(4):
        p.leaf(smooth([(-.25, -3.65), (.1 + .12 * k, -3.95 + .18 * k), (.55 + .06 * k, -3.95 + .30 * k)], 14), .10, M if k % 2 else G, line=.028)
    c = mix(P, p.t.ink, .25)                                     # the elephant
    for x in (-.55, .55):
        p.strap([(x, 1.1), (x * 1.05, 1.75)], .17, c)
    blob(p, [(-.8, .95), (-.5, .45), (.4, .4), (.95, .8), (.8, 1.35), (-.5, 1.35)], c, 50, bevel=.4, relief=.3)
    p.ball(-.95, .85, .38, c), p.strap(smooth([(-1.2, .95), (-1.5, 1.35), (-1.35, 1.8)], 16), lambda u: .14 - .07 * u, c), p.leaf([(-.85, .6), (-.62, .85), (-.68, 1.15)], .2, mix(c, M, .2)), p.ball(-1.08, .78, .05, p.t.ink, line=0)
    p.strap(smooth([(-1.12, 1.05), (-1.4, 1.15), (-1.62, 1.0)], 10), lambda u: .06 * np.clip(1 - u, 0, 1) + .012, WHITE, line=.024)
    for s in (-1, 1):
        p.strap([(s * .3, -.8), (s * .35, .15)], .12, G)
        for k in (-.28, 0, .28):
            p.strap(smooth([(s * .35, .12), (s * .35 + k, .35), (s * .35 + k * .9, .70)], 12), lambda u: .09 * np.clip(1.1 - u, 0, 1), G, line=.03)


@art(-4, -5.2, 3.8, 1, "The horse that came out of the lamp. Nobody had wished for a horse.")
def lampsmoke(p):
    M, S, G, P = p.paints
    sm = mix(P, WHITE, .3)
    for pts, w in (([(.5, -2.2), (1.7, -2.5), (2.5, -1.7), (3.4, -2.1)], .34), ([(.6, -1.9), (1.6, -1.7), (2.2, -1.2), (3.1, -1.35)], .26)):
        p.strap(smooth(pts, 50), lambda u, w=w: w * np.clip(1 - u, 0, 1) ** .7 + .015, mix(sm, S, .15))
    q = smooth([(-2.05, -.65), (-2.6, -1.3), (-1.7, -1.75), (-.5, -1.45), (.3, -2.2)], 70)
    p.strap(q, lambda u: .06 + .62 * np.clip(u, 0, 1) ** 1.6, sm)
    for x in (-.35, .15):                                        # forelegs, not yet finished
        p.strap(smooth([(x, -2.1), (x - .85, -2.35), (x - 1.1, -1.8)], 20), lambda u: .20 - .12 * u, sm)
        p.stroke(curl(x - 1.05, -1.66, .15, .03, -math.pi / 2, 1.2, 20), .04)
    horse(p, .25, -2.1, 1.25, -1, sm, M)
    for x, y, r, k in ((.75, -2.05, .40, 1), (-.25, -1.75, .32, -1), (1.35, -2.45, .30, -1), (-2.35, -1.75, .22, 1)):
        p.ball(x, y, r, sm, line=.04, hatch=.6), p.stroke(curl(x, y, r * .72, r * .12, math.pi / 2, k * 1.4, 36), np.linspace(.05, .026, 36))
    p.area(smooth([(-2.35, -.72), (-1.6, -.35), (-.8, -.72), (.6, -.78), (1.4, -.35), (1.1, .15), (0, .32), (-1.0, .15), (-1.9, -.38)], 90, True), G, bevel=.3, relief=.26)
    p.strap(np.concatenate([smooth([(1.2, -.5), (2.1, -.75), (2.4, -.1), (1.8, .15)], 30), curl(1.75, .0, .16, .04, math.pi / 2, 1.0, 16)[1:]]), .09, G)
    p.area([(-.35, .3), (.55, .3), (.85, .62), (-.65, .62)], G, bevel=.07, relief=.08)
    p.area(oval(.5, .16) + [-.05, -.78], G, bevel=.07, relief=.07), p.area(move([(-.35, 0), (0, -.4), (.35, 0)], -.05, -.82), S, bevel=.08, relief=.08), p.ball(-.05, -1.25, .08, G, line=.026)
    for k in np.linspace(-.8, .95, 6):
        p.area(star8(k, -.22 + .1 * k * k, .13, .5), M, relief=0, line=.026)
    ground(p, -2.6, 2.8, .7, 2)


@art(-4.2, -4.8, 4, .9, "The sail fox crosses the sands by raising its ears.")
def sailfox(p):
    M, S, G, P = p.paints
    fur, pale = mix(G, S, .30), mix(P, WHITE, .4)
    q = smooth([(1.4, -1.5), (2.4, -1.3), (3.1, -1.9), (3.5, -2.8)], 40)
    p.strap(q, lambda u: .18 + .32 * np.sin(np.clip(u, 0, 1) ** 1.2 * math.pi) , fur), p.leaf([q[-9], q[-3], q[-1] + [.05, -.25]], .22, pale)
    for x, k, tone in ((-1.2, -.9, .2), (1.2, .85, .2), (-.8, -.95, 0), (1.45, .55, 0)):       # at full stretch
        p.strap(smooth([(x, -1.25), (x + k * .5, -.75), (x + k, -.15)], 20), lambda u: .20 - .11 * u, mix(fur, p.t.ink, tone)), p.ball(x + k - .06, -.10, .12, mix(S, p.t.ink, .4), ry=.08, line=.03)
    blob(p, [(-1.6, -1.6), (-1.0, -2.0), (.2, -1.9), (1.4, -1.95), (1.8, -1.4), (.9, -1.0), (-.8, -.95)], fur, bevel=.45, relief=.35)
    for (tip, foot, back), c in ((((-.9, -4.6), (-1.75, -2.4), (.55, -3.1)), mix(M, P, .25)), (((-2.35, -4.5), (-2.2, -2.5), (-1.0, -3.0)), M)):   # ears like lateen sails
        lo, hi, bk = np.array(foot), np.array(tip), np.array(back)
        e = np.concatenate([smooth([lo, (lo + hi) / 2 + [-.22, 0], hi], 20), smooth([hi, (hi + bk) / 2 + [.28, -.05], bk], 20), smooth([bk, (bk + lo) / 2 + [.0, .12], lo], 16)])
        bellied(p, e, c, .45, 4)
        p.strap(smooth([lo, (lo + hi) / 2 + [-.22, 0], hi], 24), lambda u: .10 - .05 * u, fur)
        p.stroke([bk, (-1.3, -1.9)], .026)
    p.area(smooth([(-1.2, -2.0), (-1.6, -2.55), (-2.3, -2.6), (-2.75, -2.2), (-3.5, -1.85), (-3.4, -1.65), (-2.6, -1.6), (-1.8, -1.45), (-1.2, -1.5)], 80, True), fur, bevel=.3, relief=.25)
    p.area(smooth([(-3.4, -1.75), (-2.7, -1.85), (-2.0, -1.65), (-1.6, -1.45), (-2.4, -1.52), (-3.2, -1.62)], 40, True), pale, relief=.04, bevel=.05, line=.03)
    p.ball(-3.48, -1.80, .09, p.t.ink, line=0), eye(p, -2.45, -2.15, .10, -1)
    p.strap(smooth([(-1.35, -2.1), (-1.45, -1.7), (-1.15, -1.25)], 14), .08, M, line=.03), p.area(star8(-1.4, -1.35, .17, .6), G, bevel=.04, relief=.04, line=.028)
    for a, b, y in ((-3.6, 1.0, .15), (-1.6, 3.4, .38), (-2.8, .8, .60)):
        pen(p, [(a, y), ((a + b) / 2, y - .16), (b, y + .02)], .055)
    for y in (-2.6, -2.1, -.7):
        pen(p, [(2.4, y + .3), (3.0, y + .22), (3.7, y + .3)], .036)


# --------------------------------------------------------------------------
# Small towns: the same bestiary by quill
# --------------------------------------------------------------------------

def sketch(f):
    SKETCHES[f.__name__[4:]] = f
    return f


ripples, shade = fillers.ripples, fillers.shade


def earth(q, half, y=.5):
    q.line(smooth([(-half, y + .04), (0, y - .03), (half, y + .03)], 24), .065)


def ring(q, x, y, r, w=.08, c=None, ry=None):
    t = np.linspace(-.3, TAU, 40)
    q.line(np.stack([x + r * np.cos(t), y + (ry or r) * np.sin(t)], 1), w, c)


@sketch
def pen_moth(q):
    for s in (-1, 1):
        q.line(smooth([(s * .08, -.4), (s * .7, -1.2), (s * 1.6, -1.1), (s * 1.3, -.2), (s * .1, -.05)], 40), .085)
        q.line(smooth([(s * .1, .0), (s * 1.0, .15), (s * .95, .85), (s * .45, .8), (s * .08, .3)], 34), .08)
        ring(q, s * 1.0, -.65, .20, .06, q.t.accent), ring(q, s * .62, .42, .13, .055, q.t.accent)
        q.line(smooth([(s * .04, -.5), (s * .2, -.95), (s * .5, -1.25)], 12), .05)
    q.line([(0, -.5), (0, .75)], .17)


@sketch
def pen_snail(q):
    q.line(curl(.25, -.35, .78, .07, 1.2, 2.2, 90), .085, q.t.accent)
    q.line(smooth([(-1.0, -.55), (-.95, .1), (-.4, .42), (.8, .45), (1.7, .5)], 40), .09)
    q.line(smooth([(-1.0, -.55), (-1.35, -.5), (-1.4, .1), (-1.0, .48), (1.7, .52)], 40), .09)
    for dx in (-.32, -.05):
        q.line([(-1.15, -.55), (-1.15 + dx, -1.05)], .055), q.dot(-1.15 + dx, -1.08, .07)
    earth(q, 1.9, .66)


@sketch
def pen_owl(q):
    q.line(smooth([(-.55, -1.35), (-.72, -.4), (-.45, .35), (0, .5), (.45, .35), (.72, -.4), (.55, -1.35)], 50), .09)
    q.line([(-.55, -1.35), (-.25, -1.12), (.25, -1.12), (.55, -1.35)], .085)
    for s in (-1, 1):
        ring(q, s * .27, -.78, .23, .07), q.dot(s * .27, -.78, .09, q.t.accent)
        q.line(smooth([(s * .62, -.4), (s * .35, -.1), (s * .4, .3)], 14), .065)
    q.line([(-.07, -.62), (0, -.42), (.07, -.62)], .06)
    for y in (-.15, .08, .28):
        for x in (-.16, .06):
            q.line([(x, y), (x + .06, y + .09), (x + .13, y)], .045, q.t.accent)
    q.line([(-1.3, .56), (1.3, .5)], .12)


@sketch
def pen_hare(q):
    q.line(smooth([(1.1, .4), (1.2, -.3), (.5, -.72), (-.2, -.5), (-.55, -.75), (-1.05, -.5), (-.95, -.25), (-.55, -.1), (-.45, .4)], 60), .09)
    for x, l in ((-.55, .15), (-.38, .42)):
        q.line(smooth([(x, -.72), (x + l * .3 - .06, -1.2), (x + l, -1.6), (x + l * .7 + .14, -1.15), (x + .16, -.68)], 24), .07)
    q.dot(-.78, -.48, .055), ring(q, 1.22, .05, .14, .06, q.t.accent)
    q.line(smooth([(.4, .42), (.35, .0), (.75, -.2), (1.0, .1)], 20), .075), q.line([(-.45, .42), (-.75, .42)], .08), q.line([(.35, .43), (1.1, .42)], .08)
    earth(q, 1.7, .58)


@sketch
def pen_ram(q):
    pts = []
    for i in range(12):
        a = i * TAU / 12
        t = np.linspace(a - .30, a + .30, 7)
        pts += [((.85 + .13 * math.cos((u - a) / .30 * 1.57)) * math.cos(u) * 1.08 + .3, (.52 + .13 * math.cos((u - a) / .30 * 1.57)) * math.sin(u) - .45) for u in t]
    q.line(pts + pts[:1], .08)
    q.line(smooth([(-.55, -.85), (-1.0, -.75), (-1.35, -.2), (-1.1, -.05), (-.6, -.3)], 26), .085), q.dot(-1.0, -.45, .055)
    q.line(curl(-.55, -.62, .34, .05, -1.8, 1.4, 40), .085, q.t.accent)
    for x in (-.3, .0, .7, 1.0):
        q.line([(x, .05), (x - .02, .5)], .085)
    q.line([(-.75, -.12), (-.85, .18), (-.6, .18), (-.7, -.12)], .055, q.t.accent)
    earth(q, 1.6, .56)


@sketch
def pen_heron(q):
    q.line(smooth([(.9, -.2), (.3, -.75), (-.3, -.6), (-.15, -.1), (.5, -.05), (.9, -.2)], 40), .085)
    q.line(smooth([(-.3, -.55), (-.65, -.9), (-.3, -1.3), (-.6, -1.65)], 26), .09)
    q.line([(-.62, -1.68), (-1.35, -1.5)], .075), q.line(smooth([(-.6, -1.72), (-.3, -1.78), (.0, -1.65)], 10), .05, q.t.accent), q.dot(-.62, -1.64, .10)
    for x in (.12, .36):
        q.line([(x, -.05), (x + .05, .3), (x - .02, .68)], .05)
    shade(q, [(.1 + .17 * k, -.55 + .06 * k, .28) for k in range(4)], -.2, .05, q.t.accent)
    ripples(q, .74, 1.3)


@sketch
def pen_beetle(q):
    ring(q, 0, .05, .62, .09, None, .78), q.line([(0, -.62), (0, .82)], .07)
    q.line(smooth([(-.5, -.45), (0, -.62), (.5, -.45)], 14), .08), ring(q, 0, -.85, .26, .08)
    for s in (-1, 1):
        q.line(smooth([(s * .12, -1.05), (s * .5, -1.35), (s * .25, -1.75)], 16), .085, q.t.accent)
        for y, d in ((-.35, -.35), (.1, .05), (.5, .45)):
            q.line([(s * .58, y), (s * .98, y + d * .6 - .1), (s * 1.2, y + d + .15)], .065)
        for y in (-.1, .2, .5):
            q.dot(s * .3, y, .06, q.t.accent)


@sketch
def pen_tortoise(q):
    t = np.linspace(math.pi, TAU, 40)
    q.line(np.stack([.2 + 1.0 * np.cos(t), .15 + 1.0 * np.sin(t)], 1), .09), q.line([(-.85, .16), (1.25, .16)], .085)
    q.line(smooth([(-.8, .0), (-1.2, -.35), (-1.6, -.25), (-1.55, .0), (-1.15, .08), (-.8, .16)], 26), .085), q.dot(-1.35, -.18, .05)
    for x in (-.5, .75):
        q.line([(x, .2), (x - .05, .5), (x + .28, .5), (x + .26, .2)], .075)
    for r in range(3):
        w = math.sqrt(1 - ((r + .7) * .26) ** 2)
        q.line([(.2 - w, .15 - (r + .7) * .26), (.2 + w, .15 - (r + .7) * .26)], .05, q.t.accent)
        for k in np.arange(-w + .2 + .15 * (r % 2), w, .34):
            q.line([(.2 + k, .15 - (r + .7) * .26), (.2 + k, .37 - (r + .7) * .26)], .045, q.t.accent)
    q.line(smooth([(.2, -.92), (.35, -1.15), (.15, -1.35), (.35, -1.6)], 16), .06), earth(q, 1.7, .6)


@sketch
def pen_comet(q):
    a = np.arange(11) * TAU / 10
    r = np.where(np.arange(11) % 2, .28, .62)
    q.line(np.stack([-1.0 + r * np.cos(a), r * np.sin(a)], 1), .08)
    for i, k in enumerate((-.9, -.45, 0, .45, .9)):
        q.line(smooth([(-.5, k * .28), (.6, k * .5 - .12), (1.9 - .3 * abs(k), k * .75)], 24), .075, q.t.accent if i % 2 else None)


@sketch
def pen_ribs(q):
    q.line(smooth([(-1.0, -.55), (0, -1.05), (1.1, -.6), (1.8, .3)], 40), .11)
    for x, y in ((-.6, -.78), (-.15, -1.0), (.3, -1.0), (.75, -.85), (1.15, -.55)):
        q.line(smooth([(x, y), (x - .38, y + .45), (x - .25, .45)], 20), .075)
    q.line(smooth([(-1.0, -.6), (-1.5, -.55), (-2.0, .0), (-1.75, .22), (-1.1, -.05), (-1.0, -.6)], 34), .085), q.dot(-1.35, -.28, .10, q.t.accent)
    q.line(smooth([(-1.2, -.62), (-1.0, -1.0), (-1.25, -1.35)], 12), .08), earth(q, 2.1, .5)


@sketch
def pen_obelisk(q):
    q.line([(-.42, .45), (-.30, -1.35), (0, -1.75), (.30, -1.35), (.42, .45)], .095), q.line([(-.30, -1.35), (.30, -1.35)], .06)
    q.line([(-.75, .45), (.75, .45), (.75, .65), (-.75, .65), (-.75, .45)], .08)
    for y, k in ((-1.0, 0), (-.6, 1), (-.2, 2), (.15, 0)):
        if k == 0:
            ring(q, 0, y, .11, .05, q.t.accent)
        elif k == 1:
            q.line([(-.13, y + .08), (0, y - .1), (.13, y + .08)], .06, q.t.accent)
        else:
            q.line([(-.14, y), (.14, y)], .06, q.t.accent), q.line([(0, y - .12), (0, y + .12)], .06, q.t.accent)
    shade(q, [(.27 + .02 * k, -1.1 + .32 * k, .2) for k in range(5)], .1), earth(q, 1.5, .76)


@sketch
def pen_whirl(q):
    t = np.linspace(0, 1, 170)
    a = t * 6 * TAU
    w = .10 + 1.0 * t ** 1.2
    q.line(np.stack([.15 * np.sin(t * 5) + w * np.cos(a), .5 - 2.1 * t + .17 * w * np.sin(a)], 1), .075)
    for x, y in ((-1.0, -.4), (1.0, -.7), (.75, .0)):
        q.line(smooth([(x, y), (x + .14, y - .12), (x + .30, y - .02)], 8), .06, q.t.accent)
    for s in (-1, 1):
        q.line(smooth([(s * .2, .58), (s * .8, .66), (s * 1.3, .54)], 14), .06)


@sketch
def pen_raven(q):
    q.line(smooth([(-1.25, -.72), (-.8, -.98), (-.4, -.75), (.4, -.45), (1.4, .28), (.6, .12), (-.2, .1), (-.65, -.25), (-.75, -.6), (-1.25, -.72)], 70), .09)
    q.dot(-.75, -.78, .06, q.t.accent)
    for k in range(4):
        q.line(smooth([(-.35 + .12 * k, -.48 + .06 * k), (.2 + .1 * k, -.28 + .07 * k), (.85 + .04 * k, .06 + .02 * k)], 14), .075)
    for x in (-.1, .15):
        q.line([(x, .1), (x, .45)], .06)
    q.line(smooth([(-1.4, .5), (0, .46), (1.4, .58)], 20), .12)


@sketch
def pen_scorpion(q):
    for i, x in enumerate((-.45, -.1, .22, .5)):
        ring(q, x, .05, .24 - .025 * i, .07)
    q.line(smooth([(.7, .05), (1.25, .0), (1.45, -.6), (1.0, -1.15), (.5, -1.05)], 34), .13), q.line(smooth([(.5, -1.05), (.3, -.95), (.32, -.7)], 10), .07, q.t.accent)
    for s in (-1, 1):
        q.line(smooth([(-.6, .05 + s * .12), (-1.0, .05 + s * .42), (-1.25, .05 + s * .3)], 14), .08), q.line(smooth([(-1.6, .02 + s * .22), (-1.25, .05 + s * .48), (-1.2, .05 + s * .2), (-1.55, .05 + s * .36)], 16), .07, q.t.accent)
    for x in (-.35, 0, .3):
        q.line([(x, .25), (x - .15, .55), (x - .1, .72)], .055)


@sketch
def pen_bell(q):
    q.line(smooth([(-.18, -1.15), (-.38, -.75), (-.42, -.2), (-.78, .12)], 24), .09), q.line(smooth([(.18, -1.15), (.38, -.75), (.42, -.2), (.78, .12)], 24), .09)
    q.line(smooth([(-.18, -1.15), (0, -1.25), (.18, -1.15)], 10), .08), q.line(smooth([(-.78, .12), (0, .24), (.78, .12)], 20), .09), q.dot(0, .34, .13, q.t.accent)
    ring(q, 0, -1.4, .12, .06), q.line([(-1.2, -1.58), (1.2, -1.55)], .11), q.line([(-.44, -.25), (.44, -.25)], .055, q.t.accent)
    for s in (-1, 1):
        q.line([(s * 1.05, -1.56), (s * 1.12, .65)], .10)
        for r in (.95,):
            q.line(smooth([(s * .82, -.55), (s * .92, -.32), (s * .88, -.08)], 8), .045, q.t.accent)
    earth(q, 1.6, .7)


@sketch
def pen_moon(q):
    a, b = np.linspace(-1.9, 1.9, 40) + math.pi, np.linspace(1.45, -1.45, 40) + math.pi
    q.line(np.concatenate([np.stack([.9 * np.cos(a), .9 * np.sin(a)], 1), np.stack([.32 + .82 * np.cos(b), .84 * np.sin(b)], 1)]), .085)
    q.dot(-.55, -.2, .06), q.line(smooth([(-.5, .02), (-.32, .12), (-.48, .18)], 8), .05), q.line(smooth([(-.52, .36), (-.38, .40), (-.28, .32)], 8), .055, q.t.accent)
    for x, y, r in ((.65, -.35, .22), (1.15, .35, .16), (.45, .5, .13)):
        for k in range(3):
            c = k * math.pi / 3 + .2
            q.line([(x - r * math.cos(c), y - r * math.sin(c)), (x + r * math.cos(c), y + r * math.sin(c))], .05, q.t.accent)


@sketch
def pen_isle(q):
    q.line(smooth([(-1.9, .4), (-1.85, -.15), (-1.2, -.42), (.3, -.45), (1.2, -.05), (1.6, .1), (1.85, -.35)], 60), .10)
    q.line(smooth([(1.85, -.35), (1.55, -.65), (1.4, -.6)], 10), .08), q.line(smooth([(1.85, -.35), (2.15, -.7), (2.35, -.6)], 10), .08), q.line(smooth([(1.85, -.3), (1.9, .1), (1.7, .4)], 12), .08)
    q.line(smooth([(-1.6, -.02), (-1.45, .05), (-1.3, -.02)], 8), .06)
    for x, h in ((-.7, .55), (.25, .7)):
        q.line([(x, -.45), (x, -.45 - h * .5)], .06), ring(q, x, -.45 - h * .85, h * .32, .07, q.t.accent)
    q.line([(-.4, -.46), (-.4, -.78), (-.2, -1.0), (.0, -.78), (.0, -.46)], .07)
    ripples(q, .48, 2.1)


@sketch
def pen_fox(q):
    q.line(smooth([(-.7, -.35), (.1, -.5), (.8, -.35), (1.3, -.7), (1.9, -.6), (1.4, -.25), (.95, .0)], 44), .09)
    q.line(smooth([(-1.0, .0), (-.2, .08), (.95, .0)], 24), .085)
    q.line([(-.75, -.4), (-1.15, -.45), (-1.75, -.05), (-1.0, .02)], .085), q.dot(-1.2, -.22, .05)
    for x in (-1.1, -.75):
        q.line([(x, -.42), (x + .02, -1.45), (x + .52, -.62)], .075, None), shade(q, [(x + .10, -1.1, .35), (x + .22, -.95, .25)], 0, .05, q.t.accent)
    for x, dx in ((-.7, -.4), (-.45, -.3), (.65, .35), (.85, .5)):
        q.line([(x, .05), (x + dx, .5)], .075)
    earth(q, 1.8, .58)


# --------------------------------------------------------------------------
# Who uses what: (official maps, small towns)
# --------------------------------------------------------------------------

POOLS = dict(
    plain=("cockatrice chartworm crossroads comet moonferry lancehare", "moth owl hare comet moon isle"),
    imperial=("threehound brokenarch standard crossroads comet", "raven bell obelisk comet"),
    hlaalu=("kilntortoise pursetoad ledgerowl jarcrab crossroads", "tortoise owl snail moon"),
    redoran=("cinderheron helmbeetle dustdevil lavavents bonefield", "heron beetle whirl ribs"),
    telvanni=("inkmoth lampsnail bottletree chartworm moonferry", "moth snail beetle moon"),
    indoril=("rainweigher cloudelephant hourbird comet", "heron moon bell comet"),
    temple=("obelisk bellshrine waxpilgrim rainweigher", "obelisk bell moon moth"),
    dres=("sicklemantis reedox sunscarab scorpion", "beetle heron scorpion obelisk"),
    ashlander=("lavavents bonefield scorpion smokewolf dustdevil cinderheron", "ribs scorpion whirl beetle"),
    anvil=("tideabbot jarcrab isleback moonferry maelstrom", "isle heron snail moon"),
    navy=("compassray ghostship maelstrom isleback comet", "isle comet moon raven"),
    kvatch=("lancehare gargoyle ironboar standard cockatrice", "hare raven owl snail"),
    sutch=("saltlion crystals wellwyrm gargoyle crossroads", "tortoise fox owl bell"),
    reach=("bellram tollbridge silvermole ravens crystals", "ram raven bell owl"),
    nord=("mammoth ravens sleepinggiant bellram smokewolf", "raven ram ribs hare"),
    reachmen=("hornowl wisps wickerhorse ravens sleepinggiant", "owl hare ram moth"),
    dragonstar=("rukh lampsmoke sailfox saltlion moonferry", "fox moon scorpion comet"),
)
POOLS = {k: (tuple(a.split()), tuple(b.split())) for k, (a, b) in POOLS.items()}

# From here on fillers.py holds both sets.
fillers.FILLERS.update(FILLERS)
fillers.SKETCHES.update(SKETCHES)
for _who, (_fine, _plain) in POOLS.items():
    fillers.POOLS[_who] = fillers.POOLS[_who][0] + _fine, fillers.POOLS[_who][1] + _plain
