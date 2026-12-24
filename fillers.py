"""Pictures for the empty parts of a map: sea beasts, ships, skies and things on land.

Old map makers disliked bare paper. Each drawing here follows something that was really put
on maps, or in the art of the peoples the headers are borrowed from (see SOURCES), and is
engraved and coloured by `cartouche.Plate` just as the headers are. Small towns get a few
strokes of the quill instead. POOLS at the end says which alignment uses which.

bestiary.py adds a second set: import it, and FILLERS, SKETCHES and POOLS here hold both.
`choose_fillers` in wikimap.py puts them on the maps. To draw every one of both sets as a picture:

    python fillers.py [folder]
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import colovia  # noqa: F401  (these two add their alignments to THEMES)
import skyrim  # noqa: F401
from cartouche import TAU, Plate, curl, oval, smooth, volute
from headers import Quill, beast, dolphin, lotus, mix, mushroom, rect, star8, triskele
from themes import THEMES, seeded, smoothstep

FILLERS, SKETCHES = {}, {}
WHITE = (255, 252, 242)


def art(x0, y0, x1, y1):
    """Register an engraved drawing and the room it needs."""
    def keep(f):
        FILLERS[f.__name__.rstrip("_")] = f, (x0, y0, x1, y1)
        return f
    return keep


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------

def even(pts, n):
    """The same curve as n points, equally far apart."""
    p = np.asarray(pts, np.float64)
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    q = np.linspace(0, run[-1], n)
    return np.stack([np.interp(q, run, p[:, 0]), np.interp(q, run, p[:, 1])], 1)


def normals(p):
    d = np.gradient(np.asarray(p, np.float64), axis=0)
    return np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]


def move(q, x=0.0, y=0.0, s=1.0, way=1, turn=0.0):
    """Points placed at (x, y), scaled, mirrored when `way` is -1, and turned."""
    q = np.asarray(q, np.float64) * s
    c, n = math.cos(turn), math.sin(turn)
    return np.stack([x + way * (q[:, 0] * c - q[:, 1] * n), y + q[:, 0] * n + q[:, 1] * c], 1)


def blob(p, pts, colour, n=90, **k):
    """A rounded body through a few points."""
    k.setdefault("bevel", .55)
    k.setdefault("relief", .42)
    return p.area(smooth(pts, n, True), colour, **k)


def tapered(n, w, head=.25, tail=.4):
    """Pen widths that swell and die away."""
    t = np.linspace(0, 1, n)
    return w * np.clip(np.minimum((t + .02) / head, (1.02 - t) / tail), .12, 1)


def pen(p, pts, w=.045, n=30, colour=None, **k):
    p.stroke(smooth(pts, n), tapered(len(smooth(pts, n)), w, **k), colour)


def eye(p, x, y, r=.13, way=1):
    p.ball(x, y, r, mix(p.paints[3], WHITE, .6), line=.036, hatch=0)
    p.ball(x + way * r * .2, y, r * .48, p.t.ink, line=0)


def ink_on(p, box, a, colour=None):
    """Ink laid where `a` is 1, only on what is already drawn."""
    a = np.clip(a, 0, 1)[..., None] * (p.a[box] > .3)[..., None]
    c = p.ink if colour is None else np.array(colour, np.float32) / 255
    p.rgb[box] = p.rgb[box] * (1 - a) + c * a


def tint(p, box, on, was, colour):
    """Recolour part of a shape, leaving its engraving alone."""
    was, colour = np.array(was, np.float32) / 255, np.array(colour, np.float32) / 255
    ink = np.clip((was.mean() - p.rgb[box].mean(2)) / max(.05, was.mean() - p.ink.mean()) * 1.6 - .25, 0, 1)
    new = np.clip(p.rgb[box] + (colour - was) * (1 - ink)[..., None], 0, 1)
    p.rgb[box] = np.where((on & (p.a[box] > .3))[..., None], new, p.rgb[box])


def scales(p, spine, half, size, u0=0.0, u1=1.0, line=.022, edge=.05):
    """Rows of overlapping scales along a body. `half` as for Plate.strap."""
    wide = half if callable(half) else (lambda u: half + 0 * u)
    box, u, d, L = p.along(spine, float(np.max(wide(np.linspace(0, 1, 50)))))
    s, r, h = u * L, size * .58, size * .52
    done, ink = np.zeros(u.shape, bool), np.zeros(u.shape, np.float32)
    low = np.floor((s - r) / h) + 1
    for j in range(4):                                           # the first row to cover each point lies on top
        k = low + j
        off = (k % 2) * .5
        dd = d - (np.round(d / size - off) + off) * size
        q = np.hypot(s - k * h, dd)
        here = (q < r) & ~done
        ink = np.where(here, np.clip((line - (r - q)) * p.q + .5, 0, 1), ink)
        done |= here
    ink_on(p, box, ink * (np.abs(d) < wide(u) - edge) * (u > u0) * (u < u1) * .85)


def sea(p, y, x0, x1, rows=3, amp=.06, cut=True, foam=()):
    """The waterline: everything under it is hidden, and ripples are cut below."""
    crest = lambda x: y + amp * np.sin(x * 3.1 + .7) + amp * .5 * np.sin(x * 5.3)
    if cut:
        yy, xx = np.mgrid[0:p.h, 0:p.w].astype(np.float32)
        p.a *= 1 - np.clip((yy / p.q + p.y0 - crest(xx / p.q + p.x0)) * p.q + .5, 0, 1)
    mid, half = (x0 + x1) / 2, (x1 - x0) / 2
    for r in range(rows + 1):
        reach = half * (1 - .13 * r) if r else half
        x = mid - reach + p.rng.uniform(0, .3) * (r > 0)
        while x < mid + reach - .25:
            long = p.rng.uniform(1.0, 2.2) if r == 0 else p.rng.uniform(.5, 1.6)
            q = np.linspace(x, min(x + long, mid + reach), 26)
            p.stroke(np.stack([q, crest(q + r * 1.3) + r * .20 + p.rng.uniform(-.02, .02)], 1), tapered(26, .055 - .008 * r))
            x += long + (p.rng.uniform(-.1, .10) if r == 0 else p.rng.uniform(.15, .8))
    for fx, s in foam:                                           # spray where something breaks the surface
        bumps = [(fx + k * .17 * s + p.rng.uniform(-.03, .03), y + .02 - .09 * s * (1 - abs(k) / 3), s * (.15 - .025 * abs(k))) for k in (-2, -1, 0, 1, 2)]
        billow(p, bumps, mix(p.paints[3], WHITE, .6), floor=y + .05, line=.030, hatch=.3)


def billow(p, bumps, colour, floor=None, line=.044, **k):
    """A bank of cloud: bumps (x, y, r) run together into one shape."""
    b = np.array(bumps, np.float64)
    r = b[:, 2:3]
    box, x, y = p.window(*(b[:, :2] - r).min(0), *(b[:, :2] + r).max(0))
    inside, height = np.full(x.shape, -9, np.float32), np.zeros(x.shape, np.float32)
    for bx, by, br in bumps:
        d = np.hypot(x - bx, y - by)
        near = br - d > inside
        inside = np.where(near, br - d, inside)
        height = np.maximum(height, .62 * np.sqrt(np.clip(br ** 2 - d ** 2, 0, None)))
    if floor is not None:
        inside = np.minimum(inside, floor + .05 * np.sin(x * 2.3) - y)
    k.setdefault("hatch", .85)
    p.lay(box, inside, height, colour, line=line, **k)


def cumulus(p, x, y, w, colour, seed_h=1.0):
    """A heaped cloud, flat underneath, in three ranks."""
    n = max(4, round(w / .62))
    for rank, (up, k, tint) in enumerate(((.95, .62, .30), (.52, .86, .14), (.10, 1.0, 0))):
        m = max(3, round(n * k))
        xs = np.linspace(-1, 1, m) * w / 2 * k
        bumps = [(x + v + p.rng.uniform(-.08, .08), y - (up + .35 * (1 - (v / (w / 2)) ** 2)) * seed_h + p.rng.uniform(-.07, .07), p.rng.uniform(.42, .60)) for v in xs]
        billow(p, bumps, mix(colour, p.t.ink, tint * .5), floor=y + .02)
        for bx, by, br in bumps[::2] if rank < 2 else ():
            pen(p, curl(bx + .04, by + .06, br * .55, br * .22, -.4, .55, 18), .030)
    for k in range(3):
        a = w * (.34 - .07 * k)
        pen(p, [(x - a, y + .16 + .13 * k), (x, y + .20 + .13 * k), (x + a * .8, y + .15 + .13 * k)], .040 - .008 * k)


def scrollcloud(p, curls, colour, tails=(), half=.60):
    """Eastern cloud: round heads, each with a spiral cut in it, over streaming tails."""
    for pts, w in tails:
        p.strap(smooth(pts, 50), lambda u, w=w: w * np.clip(1 - u, 0, 1) ** .7 + .02, colour, line=.040, hatch=.7)
    billow(p, [(x, y, r) for x, y, r, _ in curls], colour, hatch=.6)
    for x, y, r, way in curls:
        p.stroke(curl(x, y, r * .78, r * .14, math.pi / 2, way * 1.35, 50), np.linspace(.050, .026, 50))


def bellied(p, outline, colour, deep=.55, seams=0, stripes=None, **k):
    """A sail full of wind."""
    q = np.asarray(outline, np.float64)
    box, inside = p.shape(q)
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    _, x, y = p.window(x0, y0, x1, y1)
    v, w = (x - (x0 + x1) / 2) / ((x1 - x0) / 2), (y - (y0 + y1) / 2) / ((y1 - y0) / 2)
    height = deep * np.sqrt(np.clip(1.15 - .8 * v ** 2 - .35 * w ** 2, .02, None))
    k.setdefault("hatch", .75)
    p.lay(box, inside, height, colour, **k)
    if stripes:
        n, other = stripes
        on = (np.floor((v * (1 + .10 * w) + 1) / 2 * n) % 2 == 1) & (inside > .03)
        p.rgb[box] = np.where(on[..., None], p.rgb[box] * (np.array(other, np.float32) / np.maximum(np.array(colour, np.float32), 1)), p.rgb[box])
    if seams:
        u = (v * (1 + .10 * w) + 1) / 2 * seams
        ink_on(p, box, (np.abs(u - np.round(u)) * (x1 - x0) / seams < .013) * (inside > .02) * .75)
    return box, inside


def square_sail(x, y, w, h, belly=.28, lean=0.0):
    """Outline of a square sail hung from a yard centred at (x, y)."""
    t = np.linspace(-1, 1, 24)
    v = np.linspace(0, 1, 16)
    foot = np.stack([x + lean + t * w * 1.06, y + h - belly * (1 - t ** 2)], 1)[::-1]
    side = lambda s: np.stack([x + lean * v + s * (w * (1 + .06 * v) + .10 * np.sin(v * math.pi)), y + h * v], 1)
    return np.concatenate([[(x - w, y), (x + w, y)], side(1), foot, side(-1)[::-1]])


def flag(p, x, y, long, colour, way=1, half=.17, split=True):
    q = np.linspace(0, 1, 26)
    mid = y + .13 * np.sin(q * 6.5) + .06 * q
    w = half * (1 - .45 * q)
    end = [(x + way * long * (.80 if split else 1.12), mid[-1])]
    p.area(np.concatenate([np.stack([x + way * long * q, mid - w], 1), end, np.stack([x + way * long * q, mid + w], 1)[::-1]]), colour, bevel=.05, relief=.04, line=.034)


def hull(p, top, keel, colour, planks=4, band=None, n=70, nails=False):
    """A planked hull between its rail and its keel, both from one end to the other."""
    T, K = even(smooth(top, 80), n), even(smooth(keel, 80), n)
    box, inside = p.shape(np.concatenate([T, K[::-1]]))
    _, _, y = p.window(*np.concatenate([T, K]).min(0), *np.concatenate([T, K]).max(0))
    lo, hi = T[:, 1].min(), K[:, 1].max()
    p.lay(box, inside, .55 * np.sqrt(np.clip(1 - ((y - lo) / (hi - lo)) ** 2 * .9, 0, 1)), colour, line=.056, angle=1.2)
    if band is not None:
        p.area(np.concatenate([T, (T * .76 + K * .24)[::-1]]), band, bevel=.06, relief=.06, line=.036)
    for i in range(1, planks):
        k = i / planks if band is None else .24 + .76 * i / planks
        p.stroke((T * (1 - k) + K * k)[1:-1], .026)
        if nails:
            for q in (T * (1 - k) + K * k)[4:-4:5]:
                p.ball(q[0], q[1] - .05, .022, p.t.ink, line=0)
    return T, K


def mast(p, x, y0, y1, w=.075, lean=0.0, colour=None):
    p.strap([(x, y0), (x + lean, y1)], lambda u: w * (1 - .4 * u), colour or mix(p.paints[2], p.paints[1], .55), line=.034)


def oars(p, xs, y, dx, dy, blade=.07):
    wood = mix(p.paints[2], p.paints[1], .4)
    for x in xs:
        p.strap([(x, y), (x + dx, y + dy)], .030, wood, line=.024)
        p.leaf([(x + dx * .70, y + dy * .70), (x + dx * .9, y + dy * .9), (x + dx * 1.12, y + dy * 1.12)], blade, wood, line=.026)


def tooth_row(p, pts, size, colour, side=1):
    """Pointed teeth or spines standing along a curve."""
    o = normals(pts)
    for i in range(1, len(pts) - 1):
        d = (pts[i + 1] - pts[i - 1]) / max(1e-6, np.hypot(*(pts[i + 1] - pts[i - 1])))
        s = size[i] if np.ndim(size) else size
        p.area([pts[i] - d * s * .42, pts[i] + o[i] * side * s, pts[i] + d * s * .42], colour, bevel=.05, relief=.04, line=.028, hatch=.5)


def fluke(p, at, turn, s, colour, lobes=3):
    """A fish's or whale's tail, opening in the direction `turn`."""
    for k in (-1, 1):
        a = turn + k * .28
        b = turn + k * .95
        x, y = at
        p.leaf(smooth([(x, y), (x + s * .5 * math.cos(a), y + s * .5 * math.sin(a)), (x + s * 1.05 * math.cos(b), y + s * 1.05 * math.sin(b))], 20), .24 * s, colour, lobes)


def fish(p, x, y, s, way, body, fin, turn=0.0, size=.16):
    """A plain fish swimming, its nose at way * s from (x, y)."""
    P = lambda q: move(q, x, y, s, way, turn)
    line = P([(-.95, 0), (-.5, .02), (0, 0), (.5, -.02), (1.0, 0)])
    end = P([(-.9, 0), (-1.5, 0)])
    fluke(p, end[0], math.atan2(*(end[1] - end[0])[::-1]), .55 * s, fin, 2)
    p.leaf(smooth(P([(.25, -.25), (-.05, -.56), (-.40, -.52)]), 14), .15 * s, fin, 2)
    p.leaf(smooth(P([(.05, .22), (-.20, .52), (-.45, .50)]), 14), .11 * s, fin, 2)
    half = lambda u: s * .36 * np.clip(np.sin(np.clip(u, 0, 1) ** .85 * math.pi * .93 + .10), .05, 1) ** .8
    q = smooth(line, 40)
    p.strap(q, half, body, line=.042)
    scales(p, q[::-1], lambda u: half(1 - u), size * s, .30, .92)
    pen(p, P([(.52, -.27), (.42, 0), (.50, .26)]), .038)
    e = P([(.70, -.07)])[0]
    eye(p, e[0], e[1], .075 * s, way)


def tree(p, x, y, s, colour, kind="round"):
    trunk = mix(p.paints[2], p.t.ink, .30)
    p.strap([(x, y), (x + .02, y - .42 * s)], .055 * s, trunk, line=.028)
    if kind == "fir":
        for k in range(3):
            w, b = s * (.36 - .08 * k), y - s * (.26 + .30 * k)
            p.area([(x - w, b), (x - w * .4, b + .05 * s), (x, b - .02), (x + w * .4, b + .05 * s), (x + w, b), (x, b - .52 * s)], colour, bevel=.09, relief=.09, line=.034)
    else:
        billow(p, [(x - .16 * s, y - .50 * s, .19 * s), (x + .16 * s, y - .52 * s, .19 * s), (x, y - .72 * s, .22 * s), (x, y - .50 * s, .2 * s)], colour, line=.034)


def peak(p, x, y, w, h, colour, snow=None, lean=.12, rough=.05):
    """A mountain as engravers drew them, lit on the left and hatched down the right."""
    rng, t = p.rng, np.linspace(0, 1, 14)
    wob = lambda: np.concatenate([[0], rng.uniform(-rough, rough, 12), [0]])
    top = np.array([x + lean * w, y - h])
    left = np.stack([x - w + (top[0] - x + w) * t ** 1.15 + wob(), y - h * t + wob()], 1)
    right = np.stack([top[0] + (x + w - top[0]) * t ** .88 + wob(), y - h * (1 - t) + wob()], 1)
    ridge = np.stack([top[0] + (x + .12 * w - top[0]) * t + .10 * w * np.sin(t * 9) * t, y - h * (1 - t)], 1)
    p.area(np.concatenate([left, right[1:]]), colour, bevel=.10, relief=.05, line=.052, hatch=.3)
    p.area(np.concatenate([ridge, right[::-1]]), mix(colour, p.t.ink, .22), relief=0, hatch=1, shade=.30, line=0, angle=.35)
    if snow is not None:
        k = 5
        zig = [left[-k], left[-k] + [.12 * w, .06 * h], left[-k + 1] + [.16 * w, .10 * h], ridge[k] + [0, .02 * h], right[k - 2] + [-.08 * w, .10 * h], right[k - 1] + [-.05 * w, 0], right[k - 1]]
        p.area(np.concatenate([zig, right[:k - 1][::-1], left[-k + 1:][::-1]]), snow, relief=.03, bevel=.06, line=.036, hatch=.4)
    for i in range(3):                                           # gullies
        q = .25 + .22 * i
        a = left[int(q * 13)]
        pen(p, [a + [.12 * w, .02], a + [.17 * w, .13 * h], a + [.15 * w, .24 * h]], .034)
    pen(p, ridge, .040)


def knotted(p, pts, half, colour, gap=.035, **k):
    """A long body that passes over and under itself by turns."""
    pts = np.asarray(pts, np.float64)
    n, hits = len(pts), []
    a, d = pts[:-1], np.diff(pts, axis=0)
    for i in range(n - 1):
        j = np.arange(i + 3, n - 1)
        if not len(j):
            break
        den = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
        w = a[j] - a[i]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        t, u = (w[:, 0] * d[j, 1] - w[:, 1] * d[j, 0]) / den, (w[:, 0] * d[i, 1] - w[:, 1] * d[i, 0]) / den
        for m in np.nonzero((t >= 0) & (t < 1) & (u >= 0) & (u < 1))[0]:
            hits += [i + t[m], j[m] + u[m]]
    hits = sorted(hits)
    cuts = [0] + [int((u + v) / 2) for u, v in zip(hits, hits[1:])] + [n - 1]
    whole = lambda u: half(u) if callable(half) else half + 0 * u
    box, _, _ = p.window(*(pts.min(0) - .5), *(pts.max(0) + .5))
    parts = []
    for c0, c1 in zip(cuts, cuts[1:]):
        inside, height = np.full((p.h, p.w), -9, np.float32), np.zeros((p.h, p.w), np.float32)
        reach = float(np.max(whole(np.linspace(c0, c1, 9) / (n - 1)))) + .10
        b, u, e, _ = p.along(pts[c0:c1 + 1], reach)
        w = whole((c0 + u * (c1 - c0)) / (n - 1))
        inside[b] = w - np.abs(e)
        height[b] = .75 * w * np.sqrt(np.clip(1 - (e / np.maximum(w, 1e-3)) ** 2, 0, 1))
        parts.append((inside, height))
    out, high = np.full((p.h, p.w), -9, np.float32), np.zeros((p.h, p.w), np.float32)
    for i, (inside, height) in enumerate(parts):
        if i % 2:
            for j in range(0, len(parts), 2):
                if abs(i - j) > 1:
                    inside = np.where(parts[j][0] > -gap - .05, np.minimum(inside, -parts[j][0] - gap), inside)
        high = np.where(inside > out, height, high)
        out = np.maximum(out, inside)
    p.lay(box, out[box], high[box], colour, **k)


def rock(p, x, y, w, h, colour):
    rng, t = p.rng, np.linspace(math.pi, TAU, 13)
    r = rng.uniform(.84, 1.12, 13)
    p.area(np.stack([x + w * r * np.cos(t), y + h * r * np.sin(t)], 1), colour, bevel=.22, relief=.20)
    for k in range(3):
        u = rng.uniform(-.5, .5)
        pen(p, [(x + u * w, y - h * .72), (x + u * w + .08, y - h * .4), (x + u * w + .02, y - h * .12)], .034)


def horse(p, x, y, s, way, colour, mane, turn=0.0):
    """A horse's head and neck; (x, y) is the foot of the neck."""
    P = lambda q: move(q, x, y, s, way, turn)
    for q in np.linspace(0, 1, 7):
        a = np.array([-.52 + .55 * q ** 1.5, -.25 - 1.30 * q])
        p.leaf(smooth(P([a + [.10, 0], a + [-.28, .02], a + [-.46, .30]]), 14), .15 * s, mane, line=.032)
    p.leaf(P([(.12, -1.52), (.10, -1.78), (.20, -2.02)]), .11 * s, colour, line=.034)
    p.area(P(smooth([(-.62, .30), (-.55, -.45), (-.28, -1.15), (.08, -1.62), (.42, -1.60), (.74, -1.28), (1.12, -.92), (1.20, -.70), (1.02, -.56), (.74, -.72), (.46, -.74), (.36, -.44), (.50, .02), (.66, .40)], 90, True)), colour, bevel=.26 * s, relief=.24 * s)
    q = P([(.50, -1.30), (1.06, -.82), (.92, -.66), (.70, -.78), (.40, -1.0), (.30, -.80)])
    eye(p, *q[0], .085 * s, way)
    p.ball(*q[1], .035 * s, p.t.ink, line=0)
    pen(p, [q[2] + [way * .10 * s, 0], q[2], q[3]], .034)
    pen(p, [q[4], q[5], q[5] + [way * .12 * s, .10 * s]], .036)


# --------------------------------------------------------------------------
# The printed atlases of Europe
# --------------------------------------------------------------------------

@art(-5.6, -5, 5.6, 1.6)
def whale(p):
    """A tusked, twin-spouting whale with a ruff."""
    M, S, G, P = p.paints
    skin, pale = mix(M, S, .12), mix(P, WHITE, .5)
    for x in (-1.95, -1.35):                                     # two spouts, falling back in curls
        for k in (-1, -.45, .45, 1):
            q = smooth([(x, -1.9), (x + k * .12, -3.0), (x + k * .42, -3.75), (x + k * .85, -3.55), (x + k * .92, -3.05)], 40)
            p.strap(q, lambda u: .085 - .055 * u, pale, line=.030)
    p.strap(smooth([(2.4, .5), (3.6, .0), (4.15, -.85), (4.05, -1.75)], 40), lambda u: .62 - .40 * u, skin)
    fluke(p, (4.05, -1.65), -math.pi / 2, 1.25, S)
    p.area(smooth([(-4.35, .05), (-3.6, .62), (-1.8, .8), (-1.4, .1), (-2.4, -.1)], 50, True), mix(skin, p.t.ink, .15), bevel=.3, relief=.25)
    p.area(smooth([(-4.0, -.40), (-3.0, .22), (-1.9, .30), (-1.7, -.5), (-3.0, -.8)], 40, True), mix(S, p.t.ink, .35), relief=0)
    low = even([(-4.05, .02), (-3.3, .26), (-2.5, .30), (-1.8, .24)], 8)
    tooth_row(p, low, .24, pale)
    blob(p, [(-4.35, -.45), (-4.30, -1.05), (-3.55, -1.45), (-2.8, -2.0), (-1.5, -2.35), (.3, -2.05), (1.9, -1.25), (3.0, -.3), (3.2, .9), (-1.2, .9), (-1.75, -.05), (-2.6, -.22), (-3.6, -.18)], skin, 140, bevel=1.0, relief=.72)
    tooth_row(p, even([(-4.1, -.28), (-3.4, -.17), (-2.6, -.22), (-1.9, -.12)], 9), .20, pale, -1)
    for x in (-3.75, -3.2):                                      # tusks
        p.strap(smooth([(x, -.35), (x - .12, .15), (x - .52, .52)], 20), lambda u: .15 * (1 - u) + .015, pale)
    for i in range(9):                                           # the ruff
        a = -1.9 + i * .27
        o = np.array([-1.25 + .55 * math.cos(a), -.75 + 1.25 * math.sin(a)])
        p.leaf(smooth([o, o + [.38, .06 - .1 * i / 9], o + [.80, .30]], 16), .19, S if i % 2 else G, 2)
    for k in range(4):                                           # folds along the belly
        pen(p, [(-.4 + .15 * k, .05 - .0 * k), (.8 + .25 * k, -.10 - .28 * k), (2.1 + .1 * k, -.02 - .22 * k)], .042)
    p.leaf(smooth([(-1.75, -.05), (-1.1, .30), (-.25, .28)], 18), .34, S, 3, line=.045)
    eye(p, -2.45, -1.15, .22, -1)
    pen(p, [(-2.85, -1.42), (-2.45, -1.55), (-2.05, -1.32)], .10)
    sea(p, .42, -5.0, 5.0, foam=((-4.2, 1.1), (3.2, 1.0)))


@art(-5.8, -4, 5.4, 1.5)
def serpent(p):
    """A great worm rising out of the water in loops."""
    M, S, G, P = p.paints
    skin = mix(M, G, .15)
    for x, r, w in ((3.9, .62, .26), (2.25, 1.0, .40), (.1, 1.35, .52)):
        t = np.linspace(-.25, math.pi + .25, 50)
        q = np.stack([x + r * np.cos(t), .5 - 1.55 * r * np.sin(t)], 1)
        o = even(q, 15) + normals(even(q, 15)) * -w * .85
        for a, n in zip(o[2:-2], (-normals(even(q, 15)))[2:-2]):
            p.leaf([a, a + n * .22 * r + [.06, 0], a + n * .42 * r + [.18 * r, 0]], .13 * r + .03, S, line=.030)
        p.strap(q, w, skin)
        scales(p, q, w, .30 * r + .06)
    p.strap(smooth([(4.95, .6), (5.0, .0), (4.75, -.55), (5.05, -.95)], 24), lambda u: .17 * (1 - u) + .02, skin)
    neck = smooth([(-1.75, .7), (-2.0, -.6), (-2.95, -1.35), (-3.0, -2.35), (-3.55, -2.75)], 70)
    o = even(neck, 14)
    for a, n in zip(o[2:-1], -normals(o)[2:-1]):
        p.leaf([a + n * .36, a + n * .62 + [.05, 0], a + n * .86 + [.22, .12]], .17, S, line=.030)
    p.strap(neck, lambda u: .56 - .20 * u, skin)
    scales(p, neck, lambda u: .56 - .20 * u, .30, 0, .86)
    beast(p, -3.75, -2.80, 1.12, -1, skin, G, .10)
    sea(p, .40, -4.6, 5.3, foam=((-1.8, 1.2), (1.4, .9), (-1.2, .8), (3.2, .8)))


def rigged(p, x, foot, tops, colour, flagged=None, mark=None):
    """A mast with square sails: `tops` are (y of the yard, half width, height) from the lowest up."""
    head = tops[-1][0] - .45
    mast(p, x, foot, head, .09)
    for i, (y, w, h) in enumerate(tops):
        p.strap([(x - w - .16, y), (x + w + .16, y)], .055, mix(p.paints[2], p.paints[1], .5), line=.030)
        bellied(p, square_sail(x, y + .04, w, h, .26, -.10), colour, seams=5)
        if i == 0 and mark:
            mark(x - .1, y + h * .46, min(w, h) * .40)
    if flagged:
        flag(p, x, head + .1, 1.0, flagged, -1)


@art(-5.2, -6.4, 5.2, 1.5)
def galleon(p):
    """A high-sterned ship under full sail."""
    M, S, G, P = p.paints
    wood, cloth = mix(G, S, .50), mix(P, WHITE, .45)
    p.strap([(-2.9, -1.05), (-4.75, -2.25)], lambda u: .10 - .05 * u, wood)              # bowsprit
    bellied(p, [(-4.45, -1.95), (-3.35, -1.25), (-3.45, -.45), (-4.5, -1.0)], cloth, .3, 3)
    for a, b in (((-4.7, -2.2), (-1.85, -4.55)), ((-3.6, -1.5), (-1.85, -3.0)), ((3.9, -1.9), (2.55, -3.9))):
        p.stroke([a, b], .026)
    flag(p, 3.85, -3.15, 1.0, M, 1, .30)
    p.strap([(3.75, -1.7), (3.85, -3.5)], .045, wood)
    # The mizzen carries a slanting sail.
    mast(p, 2.45, -1.6, -4.25)
    bellied(p, smooth([(1.35, -2.0), (1.75, -2.9), (3.05, -4.35)], 20).tolist() + smooth([(3.05, -4.35), (3.15, -3.1), (2.95, -1.95), (1.35, -2.0)], 24).tolist(), cloth, .35, 4)
    p.strap([(1.15, -1.75), (3.2, -4.55)], .05, wood, line=.030)
    flag(p, 2.45, -4.15, .8, S, -1)
    rigged(p, .55, -1.1, ((-3.25, 1.30, 1.75), (-4.55, .92, 1.15), (-5.35, .55, .72)), cloth, M, lambda x, y, r: p.device(x, y, r, M))
    rigged(p, -1.75, -1.2, ((-2.95, .98, 1.40), (-4.05, .70, .95)), cloth, S)
    hull(p, [(-3.35, -1.30), (-2.6, -1.05), (-1.6, -.92), (.8, -.90), (1.5, -1.45), (2.6, -1.75), (3.95, -2.25)], [(-3.0, .3), (-1.6, .7), (.8, .8), (2.6, .6), (3.45, .2)], wood, 5, M)
    p.area([(2.15, -1.62), (3.95, -2.25), (3.80, -1.35), (2.2, -.98)], S, bevel=.06, relief=.06)       # the stern gallery
    for x in (2.45, 2.9, 3.35):
        y = -1.30 - (x - 2.45) * .30
        p.area(move(rect(-.13, -.17, .13, .17), x, y, turn=-.25), G, bevel=.04, relief=.04, line=.034)
    for x in np.linspace(-2.2, 1.7, 6):                          # gun ports
        p.area(rect(x - .13, -.30, x + .13, -.06), mix(M, p.t.ink, .55), relief=0, hatch=0, line=.036)
        p.ball(x, -.18, .06, G, line=.024)
    for x0, top in ((-1.75, -2.9), (.55, -3.2)):                 # shrouds
        for dx in (-.42, .42):
            p.stroke([(x0 + dx, -.98), (x0, top)], .020)
    sea(p, .30, -4.4, 4.6, foam=((-3.0, 1.2),))


@art(-6.6, -3.2, 3.2, 3)
def windhead(p):
    """A wind with puffed cheeks, blowing out of a cloud."""
    M, S, G, P = p.paints
    skin, pale = mix(P, M, .16), mix(P, WHITE, .4)
    billow(p, [(1.3, -.9, .85), (2.0, -.1, .8), (1.75, .9, .85), (.8, 1.5, .8), (-.3, 1.75, .65), (1.2, .3, .9)], mix(pale, S, .16))
    p.area(smooth([(1.0, -1.2), (.2, -1.75), (-.75, -1.55), (-1.12, -1.0), (-1.06, -.68), (-1.30, -.36), (-1.52, -.06), (-1.30, .06), (-1.18, .08), (-1.36, .20), (-1.52, .30), (-1.36, .42), (-1.24, .50), (-1.30, .78), (-.95, 1.10), (-.2, 1.20), (.75, .95), (1.25, .1)], 150, True), skin, bevel=.40, relief=.26)
    box, x, y = p.window(-1.15, -.35, .15, .95)                  # the cheek
    e = np.hypot((x + .52) / .60, (y - .34) / .56)
    p.lay(box, (1 - e) * .56, .46 * np.sqrt(np.clip(1 - e ** 2, 0, 1)), mix(skin, M, .22), line=0, hatch=.8)
    p.stroke(curl(-.52, .34, .56, .50, -1.2, .52, 30), tapered(30, .036))
    p.leaf([(-1.02, -.60), (-.80, -.70), (-.52, -.58)], .13, WHITE, line=.036, hatch=0)
    p.ball(-.84, -.62, .065, p.t.ink, line=0)
    pen(p, [(-1.12, -.86), (-.78, -1.08), (-.40, -.90)], .12)
    pen(p, [(-1.32, .02), (-1.14, -.10), (-1.04, .04)], .05)
    pen(p, [(-1.44, .30), (-1.20, .30)], .06, 8)
    hair = mix(G, S, .30)
    for x, y, r, a, t in ((.95, .55, .44, 2.6, 1.2), (1.10, -.10, .48, 2.9, -1.2), (.95, -.85, .50, 3.0, 1.2), (.35, -1.45, .50, 2.2, 1.3), (-.45, -1.72, .42, 2.0, 1.3), (-1.0, -1.42, .30, 1.5, 1.2), (.35, -.70, .34, 2.8, 1.2)):
        p.strap(np.concatenate([[(x + r * 1.05, y + r * .55)], curl(x, y, r, r * .22, a - 2.2, t, 44)]), lambda u, r=r: r * (.30 - .14 * u), hair, line=.036)
        p.stroke(curl(x, y, r * .98, r * .26, a - 2.2, t, 36), .020)
    billow(p, [(.9, 2.0, .62), (0, 2.12, .55), (-.75, 1.72, .48), (1.7, 1.62, .55)], pale)
    for bx, by in ((.9, 2.0), (0, 2.1), (1.7, 1.6)):
        pen(p, curl(bx, by, .34, .12, -.4, .55, 18), .030)
    for i, a in enumerate(np.linspace(-.30, .30, 9)):            # breath
        long = 4.3 - 3.2 * abs(a) - .35 * (i % 2)
        q = np.linspace(0, 1, 30)
        p.stroke(np.stack([-1.72 - long * q, .30 + (.10 + long * q) * math.tan(a) + .05 * np.sin(q * 7 + i)], 1), tapered(30, .055, .10, .7))
    for x, y, k in ((-5.3, -.85, 1), (-5.55, .25, -1), (-5.15, 1.35, -1)):
        p.stroke(curl(x, y, .34, .08, k * math.pi / 2, k * 1.1, 36), np.linspace(.055, .025, 36))


@art(-4.4, -3, 4.4, 1.5)
def clouds(p):
    """Heaped clouds, flat underneath."""
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .45)
    cumulus(p, 1.55, -.55, 3.6, mix(pale, S, .22), .95)
    cumulus(p, -.75, .55, 5.6, pale, 1.15)


@art(-4.6, -3.8, 5, 1.6)
def seahog(p):
    """The sea hog: a tusked swine before, a fish behind."""
    M, S, G, P = p.paints
    skin, pale = mix(M, P, .12), mix(P, WHITE, .5)
    tail = smooth([(.6, -.55), (2.2, -.65), (3.35, -.15), (4.05, -.85), (3.85, -1.75)], 70)
    p.strap(tail, lambda u: 1.12 * np.clip(1 - u, 0, 1) ** .75 + .12, mix(S, M, .25))
    scales(p, tail, lambda u: 1.12 * np.clip(1 - u, 0, 1) ** .75 + .12, .38, .06, .95)
    fluke(p, (3.85, -1.65), -1.75, 1.15, S)
    for i, x in enumerate(np.linspace(-1.9, 1.7, 11)):           # bristles
        y = -1.72 + .06 * (x + .4) ** 2 + (.12 if i % 2 else 0)
        p.leaf([(x, y + .3), (x + .10, y - .25), (x + .38, y - .62)], .14, G if i % 2 else S, line=.032)
    blob(p, [(-3.4, -.75), (-3.15, -1.15), (-2.5, -1.45), (-1.3, -1.72), (.2, -1.65), (1.3, -1.35), (1.6, .3), (.2, .75), (-1.6, .6), (-2.5, .15), (-3.3, -.05)], skin, 120, bevel=.85, relief=.6)
    p.ball(-3.42, -.42, .30, mix(skin, S, .35), ry=.42)          # snout
    for y in (-.56, -.32):
        p.ball(-3.50, y, .055, p.t.ink, line=0)
    for x in (-2.75, -2.40):
        p.strap(smooth([(x, .0), (x - .35, -.08), (x - .48, -.60)], 18), lambda u: .11 * (1 - u) + .015, pale)
    pen(p, [(-3.25, .02), (-2.6, .10), (-2.05, -.12)], .06)
    p.leaf(smooth([(-1.75, -1.35), (-1.45, -1.95), (-1.85, -2.45)], 16), .30, skin, line=.045)
    p.leaf(smooth([(-1.55, -1.2), (-1.0, -1.45), (-.80, -.95)], 16), .28, skin, line=.045)
    eye(p, -2.35, -.92, .15, -1)
    for x, k in ((-1.35, 1), (.55, 1)):                          # webbed feet
        p.strap(smooth([(x, .1), (x - .15, .75), (x - .55, 1.0)], 18), .22, skin)
        for d in (-.32, 0, .3):
            p.leaf([(x - .45, .92), (x - .75, 1.0 + d * .4), (x - 1.05, 1.02 + d)], .10, S, line=.028)
    for k in range(3):                                           # eyes along its flank, as Olaus gave it
        eye(p, -.55 + .72 * k, -.45 + .10 * (k % 2), .13, -1)
    for i in range(6):                                           # weed where the hog leaves off
        y = -1.30 + .33 * i
        p.leaf(smooth([(1.25, y), (1.65, y + .02), (2.10, y + .22)], 14), .20, G if i % 2 else S, 2)
    sea(p, .72, -4.0, 4.4, 3, foam=((-1.7, .9), (.4, .9)))


@art(-5, -3.4, 5, .9)
def hills(p):
    """A range of engraved mountains with woods at the foot."""
    M, S, G, P = p.paints
    stone, green = mix(P, M, .30), mix(M, (104, 122, 66), .5)
    for x, w, h in ((-1.7, 1.25, 2.1), (1.6, 1.35, 2.4), (0, 1.5, 2.85), (-3.0, 1.15, 1.5), (3.05, 1.25, 1.65), (-.9, 1.1, 1.35), (1.1, 1.2, 1.15)):
        peak(p, x, .0 + (.18 if h < 1.7 else 0), w, h, stone)
    for x, s in ((-3.9, .8), (-3.45, .95), (-2.2, .85), (-1.8, .7), (.1, .9), (.5, .75), (2.2, .85), (2.6, .95), (3.9, .8), (4.25, .7)):
        tree(p, x, .42 + .12 * math.sin(x * 5), s, green)
    for x in (-3.0, -.8, 1.4, 3.3):
        pen(p, [(x - .55, .58), (x, .53), (x + .5, .60)], .040)


# --------------------------------------------------------------------------
# Rome
# --------------------------------------------------------------------------

@art(-5.8, -4.6, 5.2, 1.6)
def trireme(p):
    """A war galley with a ram, an eye and a bank of oars."""
    M, S, G, P = p.paints
    wood, cloth = mix(G, S, .30), mix(P, WHITE, .4)
    for a in ((-1.75, -3.55), (2.15, -3.55), (.2, -3.95)):
        p.stroke([a, (3.7, -1.35)], .022)
        p.stroke([a, (-3.6, -1.1)], .022)
    mast(p, .2, -.8, -4.0, .10)
    p.strap([(-1.75, -3.55), (2.15, -3.55)], .07, wood, line=.032)
    bellied(p, square_sail(.2, -3.5, 1.72, 2.3, .34, -.18), cloth, .7, 0, (7, M))
    p.area(oval(.62, .62) + [.05, -2.45], cloth, bevel=.05, relief=.03, line=.036)
    p.device(.05, -2.45, .50, M)
    for k in range(4):                                           # the fan at the stern
        p.strap(smooth([(3.55, -.85), (4.45, -1.5 - .1 * k), (4.55 - .1 * k, -2.35 - .2 * k), (3.95 - .22 * k, -2.65 - .12 * k)], 34), lambda u: .13 - .08 * u, (G, M)[k % 2], line=.036)
    p.strap(smooth([(-3.6, -.75), (-4.15, -1.35), (-4.05, -2.0), (-3.65, -2.05), (-3.65, -1.75)], 36), lambda u: .20 - .11 * u, wood)
    hull(p, [(-3.9, -.95), (-2.6, -.78), (0, -.72), (2.5, -.82), (3.85, -1.35)], [(-4.4, .25), (-2.4, .45), (0, .5), (2.4, .4), (3.5, -.1)], wood, 4, M)
    p.area([(-4.1, -.15), (-5.35, .02), (-5.45, .16), (-5.35, .30), (-4.0, .38)], mix(G, P, .2), bevel=.10, relief=.10)
    for k in (-.09, .14):
        p.stroke([(-4.2, .10 + k), (-5.3, .14 + k * .4)], .030)
    for x in np.linspace(-2.45, 2.95, 9):                        # shields on the rail
        p.ball(x, -.88, .25, G if round(x * 3) % 2 else S, line=.040)
        p.ball(x, -.88, .08, P, line=.024)
    p.leaf([(-3.85, -.32), (-3.45, -.42), (-2.98, -.28)], .20, WHITE, hatch=0)
    p.ball(-3.45, -.34, .10, p.t.ink, line=0)
    oars(p, np.linspace(-2.5, 2.9, 14), -.18, -.42, .98)
    sea(p, .55, -5.2, 4.6, foam=((-5.0, .9),))


@art(-3.4, -3.9, 5.0, 2.2)
def hippocamp(p):
    """Half horse and half fish, as on the floors of Roman baths."""
    M, S, G, P = p.paints
    skin = mix(P, WHITE, .25)
    tail = smooth([(-.9, .35), (.3, .95), (1.75, .75), (2.75, -.15), (3.55, -.45), (3.75, -1.35), (3.35, -2.1)], 110)
    half = lambda u: .86 * np.clip(1 - u, 0, 1) ** .8 + .11
    o, n = even(tail, 30), normals(even(tail, 30))
    for i in range(3, 22):
        w = float(half(i / 29))
        p.leaf([o[i] + n[i] * w * .7, o[i] + n[i] * (w + .18), o[i] + n[i] * (w + .34) + (o[i + 1] - o[i]) * .7], .14, S, line=.030)
    p.strap(tail, half, M)
    scales(p, tail, half, .34, .04, .9)
    fluke(p, tail[-1], -2.05, 1.0, S)
    for dx, dy in ((0, 0), (.45, .28)):                          # forelegs with fins for hooves
        p.strap(smooth([(-1.0 + dx, .15 + dy), (-1.85 + dx, -.15 + dy), (-2.25 + dx, .40 + dy), (-2.05 + dx, .78 + dy)], 30), lambda u: .27 - .13 * u, mix(skin, p.t.ink, .08 * (dx == 0)))
        for a in (2.2, 1.6, 1.0):
            x, y = -2.05 + dx, .74 + dy
            p.leaf([(x, y), (x + .28 * math.cos(a), y + .28 * math.sin(a)), (x + .56 * math.cos(a), y + .56 * math.sin(a))], .12, S, line=.030)
    blob(p, [(-1.65, -.55), (-1.0, -.95), (-.15, -.6), (.15, .5), (-.35, 1.1), (-1.1, .85), (-1.6, .15)], skin, bevel=.6, relief=.45)
    for k in range(5):                                           # leaves where the horse becomes fish
        a = np.array([-.10 - .05 * k, -.35 + .36 * k])
        p.leaf(smooth([a, a + [.38, .08], a + [.72, .30]], 14), .19, G if k % 2 else S, 2)
    horse(p, -.95, -.55, 1.30, -1, skin, M)
    band = smooth([(-1.80, -.28), (-1.05, -.02), (-.15, -.32)], 30)   # a collar hides where they join
    p.strap(band, .15, G, line=.040)
    for q in band[2::4]:
        p.ball(q[0], q[1], .075, S, line=.024)
    for x, y, w in ((-1.6, 1.75, 1.0), (.6, 1.95, 1.4), (2.6, 1.6, 1.0)):
        pen(p, [(x - w, y), (x - w * .3, y - .10), (x + w * .3, y + .06), (x + w, y - .04)], .050)


@art(-5.2, -3.2, 5.4, 1.6)
def aqueduct(p):
    """Arches striding across a valley."""
    M, S, G, P = p.paints
    stone, green = mix(P, G, .30), mix(S, (104, 122, 66), .6)
    for x, w, h in ((-3.9, 1.0, 1.2), (3.9, 1.1, 1.35), (2.7, .9, .9), (-2.8, .9, .8)):
        peak(p, x, .14, w, h + .5, mix(P, S, .25))
    ground = lambda x: .75 - .062 * x * x * .55
    xs = np.linspace(-3.9, 3.9, 9)
    step = xs[1] - xs[0]
    holes = []
    for tier, (y0, y1) in enumerate(((-1.05, None), (-2.0, -1.2))):
        n = 8 if tier == 0 else 16
        for i in range(n):
            w = 7.8 / n
            c = -3.9 + (i + .5) * w
            r = w * .36
            t = np.linspace(math.pi, TAU, 18)
            foot = (ground(c) + .4) if y1 is None else y1
            holes.append(np.concatenate([np.stack([c + r * np.cos(t), y0 + r + r * np.sin(t)], 1), [(c + r, foot), (c - r, foot)]]))
    xx = np.linspace(-4.1, 4.1, 30)
    outline = np.concatenate([[(-4.1, -2.25), (4.1, -2.25)], np.stack([xx, ground(xx)], 1)[::-1]])
    p.area(outline, stone, holes=holes, bevel=.07, relief=.08, hatch=.8, line=.046)
    q = np.linspace(-4.9, 4.9, 60)
    p.area(np.concatenate([np.stack([q, ground(q) - .03], 1), np.stack([q, np.maximum(ground(q), .1) + .16 + .10 * np.sin(q * 2.1)], 1)[::-1]]), mix(green, P, .35), bevel=.10, relief=.08, line=.036)
    for y in (-1.12, -2.10, -2.28):
        p.area(rect(-4.2, y - .07, 4.2, y + .05), mix(stone, WHITE, .2), bevel=.04, relief=.05, line=.030)
    for c in xs:                                                 # courses on the piers
        for y in np.arange(-.45, ground(c) - .1, .26):
            p.stroke([(c - .11, y), (c + .11, y)], .022)
    for x, s in ((-3.2, .9), (-1.0, .8), (-.5, .95), (1.6, .85), (3.4, .9)):
        tree(p, x, ground(x) + .28, s, green)
    q = np.linspace(0, 1, 30)
    for d in (-.22, .22):                                        # a stream through the middle
        p.stroke(np.stack([.1 + d * (1 + q) + .12 * np.sin(q * 6), .74 + .42 * q], 1), tapered(30, .045))


# --------------------------------------------------------------------------
# Venice and the south
# --------------------------------------------------------------------------

def lateen(p, x, y, w, h, colour, **k):
    """A three-cornered sail on a long slanting yard; its peak is up and to the right."""
    lo, hi = np.array([x - w * .52, y - h * .16]), np.array([x + w * .46, y - h])
    luff = smooth([lo, (lo + hi) / 2 + [-.05 * w, -.02 * h], hi], 24)
    leech = smooth([hi, (x + w * .62, y - h * .45), (x + w * .50, y)], 24)
    foot = smooth([(x + w * .50, y), (x, y - .10 * h), lo], 20)
    bellied(p, np.concatenate([luff, leech, foot]), colour, .5, **k)
    d = (hi - lo) * .06
    p.strap([lo - d, hi + d], lambda u: .035 + .045 * np.sin(u * math.pi), mix(p.paints[2], p.paints[1], .5), line=.030)


@art(-5, -5, 5, 1.6)
def roundship(p):
    """A fat merchantman with two slanting sails and bales on deck."""
    M, S, G, P = p.paints
    wood, cloth = mix(G, S, .55), mix(P, WHITE, .35)
    for x, h, k in ((-1.7, 3.55, 1), (1.65, 2.75, 0)):
        mast(p, x, -.6, -h - .25, .10)
        flag(p, x, -h - .10, .95, S if k else M, -1)
    for i, x in enumerate((-2.9, -2.1, -.4, .3, 1.0, 2.6)):      # cargo
        c = (S, M, G)[i % 3]
        p.area(smooth([(x - .42, -.75), (x - .38, -1.35 - .12 * (i % 2)), (x + .36, -1.38 - .12 * (i % 2)), (x + .42, -.75)], 40, True), c, bevel=.18, relief=.16)
        p.stroke([(x, -1.42 - .10 * (i % 2)), (x, -.8)], .034)
        p.stroke([(x - .38, -1.08), (x + .38, -1.08)], .034)
    lateen(p, 1.75, -1.15, 2.7, 2.55, cloth, stripes=(8, G))
    lateen(p, -1.55, -1.10, 3.6, 3.35, cloth, stripes=(10, M))
    p.area(oval(.52, .52) + [-1.05, -2.15], G, bevel=.10, relief=.10)
    p.device(-1.05, -2.15, .40, mix(M, p.t.ink, .3))
    T, K = hull(p, [(-4.05, -1.75), (-3.3, -1.02), (-1.6, -.72), (1.4, -.72), (3.1, -1.10), (3.95, -2.0)], [(-3.2, .25), (-1.6, .75), (1.4, .75), (3.0, .2)], wood, 5, M)
    volute(p, -4.05, -1.98, .27, math.pi / 2, -1.2, G)
    for x in np.linspace(-2.6, 2.6, 9):                          # coins along the strake
        p.ball(x, -.56 - .035 * abs(x), .115, G, line=.028)
    p.strap([(3.15, -1.75), (4.05, .85)], .055, wood)            # the steering oar
    p.leaf([(3.70, -.10), (3.95, .5), (4.15, 1.0)], .20, wood)
    sea(p, .35, -4.4, 4.6, foam=((-3.2, 1.1),))


# --------------------------------------------------------------------------
# Sea charts
# --------------------------------------------------------------------------

@art(-5.2, -4.4, 6.4, 1.3)
def dolphins(p):
    """A pair leaping."""
    M, S, G, P = p.paints
    dolphin(p, 3.45, -2.0, 1.0, -1, mix(M, S, .30), G)
    dolphin(p, -1.8, -.75, 1.5, -1, M, S)
    sea(p, .35, -4.3, 4.3, foam=((1.7, .9), (-3.6, 1.0)))


@art(-5.6, -3.6, 5.6, 3.6)
def lobster(p):
    """The many-footed one: a lobster as long as a ship."""
    M, S, G, P = p.paints
    shell_, pale = mix(S, M, .10), mix(P, S, .35)
    for s in (-1, 1):
        for k, (x, dx) in enumerate(((-.9, -.75), (-.3, -.25), (.3, .30), (.9, .80))):   # legs
            q = smooth([(x, s * .45), (x + dx * .5, s * 1.35), (x + dx * 1.15, s * 1.75), (x + dx * 1.5, s * 2.35)], 26)
            p.strap(q, lambda u: .105 - .075 * u, shell_, line=.032)
        p.stroke(smooth([(-1.9, s * .22), (-2.7, s * .75), (-3.6, s * .45), (-5.1, s * 1.05)], 50), np.linspace(.070, .020, len(smooth([(0, 0)] * 4, 50))))
        p.stroke(smooth([(-1.9, s * .12), (-2.6, s * .28), (-3.2, s * .10)], 30), np.linspace(.050, .016, len(smooth([(0, 0)] * 3, 30))))
        arm = smooth([(-1.0, s * .55), (-1.35, s * 1.55), (-2.3, s * 1.95)], 24)
        p.strap(arm, lambda u: .20 + .07 * np.sin(u * 9) ** 2, shell_)
        P2 = lambda q: move(np.array(q) * [1, s], -2.35, s * 1.95, 1.0, 1, 0)
        p.area(P2(smooth([(.15, .28), (-.7, .72), (-1.6, .55), (-2.15, .10), (-1.45, .22), (-.85, .10), (-.25, -.05)], 60, True)), shell_, bevel=.3, relief=.28)
        p.area(P2(smooth([(.18, .10), (-.35, -.42), (-1.15, -.55), (-1.95, -.20), (-1.2, -.12), (-.6, .06), (-.1, .20)], 60, True)), mix(shell_, p.t.ink, .10), bevel=.24, relief=.24)
        for t in np.linspace(-1.75, -.85, 5):
            q = P2([(t, .20)])[0]
            p.ball(q[0], q[1], .055, pale, line=.022)
    for i, a in enumerate((-.95, .95, -.48, .48, 0)):            # tail fan
        p.leaf([(3.35, 0), (3.95, .75 * math.sin(a)), (4.35 + .3 * math.cos(a), 1.45 * math.sin(a))], .34, G if i % 2 else S, line=.045)
    for i in range(6, -1, -1):
        x, r = 1.05 + i * .40, .74 - .055 * i
        p.area(oval(.40, r, 2.3) + [x, 0], shell_, bevel=.22, relief=.22)
        for s in (-1, 1):
            p.area([(x - .10, s * r * .85), (x + .28, s * (r + .20)), (x + .26, s * r * .72)], shell_, bevel=.05, relief=.05, line=.034)
    blob(p, [(-2.1, 0), (-1.55, -.34), (-.6, -.82), (.6, -.80), (1.25, -.45), (1.25, .45), (.6, .80), (-.6, .82), (-1.55, .34)], shell_, bevel=.7, relief=.5)
    pen(p, [(-1.3, 0), (0, .03), (1.15, 0)], .045)
    pen(p, [(-.1, -.72), (.30, -.3), (.36, 0), (.30, .3), (-.1, .72)], .055)
    for s in (-1, 1):
        eye(p, -1.55, s * .30, .12, -1)
        for x, y in ((-.7, .42), (.65, .38), (-.3, .18), (.85, .15)):
            p.ball(x, s * y, .05, pale, line=.022)


@art(-3.8, -7.3, 3.8, 1.5)
def lighthouse(p):
    """A tower with a fire on it, for the end of a cape."""
    M, S, G, P = p.paints
    stone = mix(P, WHITE, .35)
    for i, a in enumerate(np.linspace(-math.pi * .97, -math.pi * .03, 13)):
        r = 2.6 if i % 2 else 2.0
        p.stroke([(.85 * math.cos(a), -4.45 + .85 * math.sin(a)), (r * math.cos(a), -4.45 + r * math.sin(a))], tapered(2, .06)[::1] * [1, .3], mix(G, S, .4))
    for x, w, h in ((-1.7, 1.1, .85), (1.6, 1.2, 1.0), (0, 1.7, 1.15)):
        rock(p, x, .6, w, h, mix(P, M, .35))
    for y0, y1, w0, w1 in ((-.35, -2.1, .95, .80), (-2.1, -3.2, .68, .58), (-3.2, -3.9, .46, .42)):
        box, inside = p.shape([(-w1, y1), (w1, y1), (w0, y0), (-w0, y0)])
        _, x, _ = p.window(-w0, y1, w0, y0)
        p.lay(box, inside, .55 * np.sqrt(np.clip(1 - (x / w0) ** 2, 0, 1)), stone, angle=.05)
        for i, y in enumerate(np.arange(y0 - .22, y1 + .1, -.24)):
            p.stroke([(-w0 + .08, y), (w0 - .10, y)], .020)
            for x in np.arange(-w0 + .22 + .16 * (i % 2), w0 - .15, .34):
                p.stroke([(x, y), (x, y + .22)], .018)
        p.area(rect(-w1 - .16, y1 - .10, w1 + .16, y1 + .08), M, bevel=.05, relief=.07, line=.040)
    for y in (-1.45, -2.75):
        t = np.linspace(math.pi, TAU, 12)
        p.area(np.concatenate([np.stack([.14 * np.cos(t), y + .14 * np.sin(t)], 1), [(.14, y + .28), (-.14, y + .28)]]), mix(M, p.t.ink, .5), relief=0, hatch=0, line=.038)
    p.area(rect(-.22, -.80, .22, -.33), S, bevel=.05, relief=.05)
    p.area([(-.42, -3.98), (.42, -3.98), (.55, -4.3), (-.55, -4.3)], G, bevel=.07, relief=.08)
    for k, (w, h, c) in enumerate(((.42, 1.05, S), (.28, .75, G), (.14, .45, WHITE))):
        p.area(smooth([(-w, -4.45), (-w * .75, -4.45 - h * .5), (-w * .10, -4.45 - h * .62), (w * .10, -4.38 - h), (w * .55, -4.45 - h * .55), (w, -4.42), (0, -4.25)], 50, True), c, bevel=.1, relief=.06, line=.040 if k == 0 else .024, hatch=.3)
    sea(p, .55, -3.4, 3.4, foam=((-2.6, 1.2), (2.7, 1.2)))


@art(-5.6, -3.2, 4.6, 2.4)
def swordfish(p):
    """The ziphius, armed before and behind."""
    M, S, G, P = p.paints
    spine = smooth([(-2.3, -.15), (-1.0, -.42), (.8, -.30), (2.3, .25), (3.3, -.10)], 70)
    half = lambda u: 1.02 * np.sin(np.clip(u, 0, 1) ** .62 * math.pi * .93 + .12) ** .85 + .05
    p.strap(smooth([(-1.9, -.12), (-3.6, .05), (-5.2, .10)], 30), lambda u: .20 * (1 - u) + .02, mix(P, G, .35))
    for t in np.linspace(-4.7, -2.9, 9):
        for s in (-1, 1):
            p.stroke([(t, .06 + s * .07), (t + .05, .06 + s * .22)], .035)
    for i, x in enumerate(np.linspace(-1.35, 1.35, 9)):          # a sail of spines
        h = 1.0 + .85 * math.sin((i + 1) / 10 * math.pi)
        p.leaf(smooth([(x, -.95), (x + .22, -1.0 - h * .55), (x + .62, -.95 - h)], 16), .22, S if i % 2 else mix(S, G, .5), line=.038)
    fluke(p, (3.2, -.05), .0, 1.35, S)
    p.leaf(smooth([(-.7, .4), (-.45, 1.15), (.25, 1.65)], 18), .30, S, 3)
    p.leaf(smooth([(1.2, .4), (1.55, .95), (2.05, 1.15)], 18), .20, S, 2)
    p.strap(spine, half, M)
    box, u, d, _ = p.along(spine, 1.1)                           # bands across the back, a pale belly
    tint(p, box, (d < -.28 * half(u)) & (np.abs(d) < half(u)), M, mix(P, WHITE, .2))
    ink_on(p, box, np.clip((.045 - np.abs(((u * 11) % 1) - .5) * .16) * 90, 0, 1) * (d > -.1) * (d < half(u) - .03) * (u > .36) * (u < .95) * .8)
    pen(p, [(-1.15, -1.05), (-1.42, -.45), (-1.10, .40)], .060)
    pen(p, [(-2.35, .12), (-1.95, .16), (-1.65, .02)], .055)
    eye(p, -1.80, -.42, .17, -1)
    for x, y, w in ((-3.4, 1.3, .9), (-1.0, 2.05, 1.2), (2.4, 1.85, 1.1)):
        pen(p, [(x - w, y), (x - w * .3, y - .10), (x + w * .3, y + .06), (x + w, y - .04)], .050)


# --------------------------------------------------------------------------
# Japan
# --------------------------------------------------------------------------

@art(-4.8, -3.8, 5, 1.6)
def breaker(p):
    """A great wave with claws of foam."""
    M, S, G, P = p.paints
    blue, pale = mix(S, p.t.water, .55), mix(P, WHITE, .65)
    for x, h, k in ((3.2, 1.3, .25), (2.0, .8, .45)):            # lesser swells behind
        p.area(np.concatenate([smooth([(x - 1.9, .5), (x - .6, .5 - h * .75), (x, .5 - h), (x + .7, .5 - h * .6), (x + 1.7, .5)], 40), [(x - 1.9, .52)]]), mix(blue, pale, k), bevel=.2, relief=.14)
    back = smooth([(4.0, .75), (2.4, .35), (1.0, -.55), (.1, -2.0), (-1.2, -2.95), (-2.6, -2.75), (-3.35, -1.95)], 90)
    under = smooth([(-3.35, -1.95), (-2.5, -2.05), (-1.65, -1.65), (-1.35, -.85), (-1.9, -.05), (-3.1, .45), (-4.3, .75)], 70)
    p.area(np.concatenate([back, under]), blue, bevel=.5, relief=.35, line=.060)
    n = len(under)
    for k in np.linspace(.12, .88, 8):                           # the water drawn up in bands
        b = even(back, n)[::-1]
        q = (under * (1 - k) + b * k)[6:-4]
        p.stroke(q, tapered(len(q), .085 if round(k * 8) % 2 else .045, .2, .3), pale if round(k * 8) % 2 else None)
    crest = even(np.concatenate([back[30:], under[1:30]]), 24)
    for i in range(10, 22):                                      # claws, only where it falls
        a, d = crest[i], -normals(crest)[i]
        k = .85 * math.sin((i - 9) / 13 * math.pi) + .15
        q = smooth([a, a + d * k * .55 + [-.10 * k, 0], a + d * k * .85 + [-.02, .22 * k], a + d * k * .80 + [.16 * k, .42 * k]], 22)
        p.strap(q, lambda u, k=k: (.05 + .13 * k) * (1.02 - u), pale, line=.034, hatch=.4)
    heads = [(a[0], a[1], .20 + .13 * float(smoothstep(np.float64(i), 0, 11)) - .010 * max(0, i - 14)) for i, a in enumerate(crest)]
    billow(p, heads, pale, hatch=.35, line=.038)
    for i, (x, y, r_) in enumerate(heads[1::2]):
        p.stroke(curl(x, y, r_ * .74, r_ * .16, math.pi * .6, (1 if i < 7 else -1) * 1.2, 34), np.linspace(.042, .022, 34))
    for i in range(26):                                          # spray
        a, r = p.rng.uniform(math.pi * .95, math.pi * 1.6), p.rng.uniform(1.6, 2.6)
        x, y = -2.0 + r * math.cos(a), -1.6 + r * math.sin(a) * .9
        if y > -3.6 and x > -4.6:
            p.ball(x, y, p.rng.uniform(.035, .075), pale, line=.024, hatch=0)
    scrollcloud(p, [(-3.3, .55, .34, 1), (-2.6, .62, .30, -1), (-1.9, .42, .32, 1), (1.4, .55, .30, -1), (2.1, .60, .34, 1), (2.9, .62, .28, -1)], pale)
    sea(p, .70, -4.4, 4.5, 2)


@art(-6, -4, 6, 3.7)
def ryu(p):
    """A horned, whiskered dragon winding through cloud."""
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .55)
    q = smooth([(-2.9, -1.9), (-1.7, -2.15), (-1.0, -1.1), (-1.7, .3), (-1.0, 1.55), (.6, 1.45), (1.35, .1), (1.6, -1.45), (2.9, -2.0), (3.95, -1.0), (3.6, .35), (4.4, 1.3), (5.1, .75)], 240)
    half = lambda u: .52 * np.clip(1.02 - u, 0, 1) ** .55 * (1 - .25 * np.exp(-(u / .06) ** 2)) + .03
    scrollcloud(p, [(3.1, .9, .55, 1), (2.4, 1.15, .48, -1), (3.7, 1.35, .42, -1), (3.0, 1.55, .42, 1)], pale, [([(3.4, 1.3), (4.4, 1.9), (5.4, 1.75)], .20)])
    o, n = even(q, 64), normals(even(q, 64))
    for i in range(3, 60):                                       # flames down its back
        w = float(half(i / 63))
        a, d = o[i] + n[i] * w * .8, (o[i + 1] - o[i - 1]) / 2
        p.leaf([a, a + n[i] * .20 + d * .5, a + n[i] * (.24 + w * .4) + d * 1.8], .12, S if i % 2 else G, line=.026)
    for at, turn, way in ((15, 2.4, 1), (27, .9, 1), (40, .3, 1), (47, 1.9, 1)):   # legs with claws
        a = o[at]
        k = a + np.array([math.cos(turn), math.sin(turn)]) * .85
        f = k + np.array([math.cos(turn + 1.0 * way), math.sin(turn + 1.0 * way)]) * .70
        p.strap(smooth([a, k, f], 26), lambda u: .24 - .11 * u, M)
        for c in (-.75, -.1, .55):
            d = turn + 1.0 * way + c
            p.strap(smooth([f, f + np.array([math.cos(d), math.sin(d)]) * .32, f + np.array([math.cos(d + .7), math.sin(d + .7)]) * .52], 14), lambda u: .085 * (1 - u) + .012, G, line=.028)
    p.strap(q, half, M)
    scales(p, q, lambda u: half(u), .27, .03, .97)
    box, u, d, _ = p.along(q, .6)
    tint(p, box, (d < -.42 * half(u)) & (np.abs(d) < half(u)) & (u > .02), M, mix(G, P, .3))
    for k in (-1, 0, 1):
        p.leaf(smooth([q[-1], q[-1] + [.35, .10 + .20 * k], q[-1] + [.60, -.10 + .38 * k]], 14), .15, S if k else G, line=.030)
    for i, (dx, dy) in enumerate(((1.25, -.55), (1.45, -.10), (1.30, .35), (1.0, .75))):   # mane
        p.leaf(smooth([(-3.2, -1.85), (-3.2 + dx * .55, -1.85 + dy * .8 - .1), (-3.2 + dx, -1.85 + dy)], 18), .20, S if i % 2 else G, line=.034)
    for y in (0, .16):                                           # antlers
        h = smooth([(-3.35, -2.35 + y), (-2.75, -2.75 + y), (-2.35, -3.35 + y * 2)], 20)
        p.strap(h, lambda u: .10 - .07 * u, G, line=.032)
        p.strap([h[10], h[10] + [-.05, -.42]], lambda u: .06 - .04 * u, G, line=.028)
    p.area(move(smooth([(.0, .25), (.95, .18), (1.35, .30), (1.15, .52), (.3, .58)], 40, True), -3.2, -1.80, 1, -1), mix(M, p.t.ink, .15), bevel=.16, relief=.12)
    p.area(move(smooth([(-.35, .30), (-.40, -.35), (.05, -.62), (.50, -.46), (.95, -.42), (1.30, -.52), (1.55, -.25), (1.45, .02), (.95, .08), (.35, .22)], 90, True), -3.2, -1.80, 1, -1), M, bevel=.28, relief=.22)
    tooth_row(p, even([(-3.6, -1.68), (-4.1, -1.70), (-4.6, -1.74)], 6), .13, pale, 1)
    for s in (-1, 1):                                            # whiskers
        w = smooth([(-4.55, -1.95), (-5.1, -1.85 + .35 * s), (-5.55, -2.1 + .75 * s), (-5.25, -2.2 + 1.25 * s)], 40)
        p.stroke(w, np.linspace(.065, .02, len(w)))
    p.ball(-4.55, -2.18, .13, S, line=.034)
    eye(p, -3.62, -2.05, .15, -1)
    pen(p, [(-3.95, -2.22), (-3.62, -2.32), (-3.25, -2.12)], .10)
    p.ball(-5.05, -.2, .34, mix(P, WHITE, .5))                   # the pearl it follows
    for a in (-2.4, -1.6, -.8):
        p.leaf([(-5.05 + .30 * math.cos(a), -.2 + .30 * math.sin(a)), (-5.05 + .5 * math.cos(a - .2), -.2 + .5 * math.sin(a - .2)), (-5.05 + .8 * math.cos(a), -.2 + .8 * math.sin(a))], .12, S, line=.026)
    scrollcloud(p, [(-.9, .35, .52, 1), (-1.65, .75, .48, -1), (-.25, .72, .44, -1), (-.95, 1.05, .46, 1)], pale, [([(-1.3, .95), (-2.7, 1.45), (-4.1, 1.2)], .24)])
    scrollcloud(p, [(1.55, -1.15, .46, -1), (2.2, -.9, .40, 1), (1.0, -.85, .40, 1)], pale, [([(1.3, -.8), (.4, -.45), (-.35, -.62)], .16)])


@art(-4.8, -5.4, 5.6, 1.6)
def seagoing(p):
    """A coasting junk of the inner sea, with one tall sail."""
    M, S, G, P = p.paints
    wood, cloth = mix(G, S, .40), mix(P, WHITE, .5)
    mast(p, .25, -.7, -4.75, .12)
    p.strap([(-1.9, -4.35), (2.35, -4.35)], .09, wood)
    for x in (-1.85, 2.3):
        p.stroke([(x, -4.3), (3.6, -1.6)], .024)
    p.stroke([(.25, -4.75), (-3.95, -1.35)], .030)
    bellied(p, square_sail(.22, -4.28, 1.95, 3.15, .16, 0), cloth, .55, 0)
    for i in range(1, 6):                                        # strips laced side by side
        x = -1.73 + i * .65
        p.stroke([(x, -4.22), (x + .02 * (i - 3), -1.35)], .026)
        for y in np.arange(-4.05, -1.4, .24):
            p.stroke([(x - .06, y), (x + .06, y + .08)], .026)
    p.area(oval(.72, .72) + [.22, -2.95], M, relief=0, hatch=.3, line=.040)
    p.device(.22, -2.95, .56, cloth)
    p.area([(1.7, -1.35), (3.35, -1.65), (3.35, -.75), (1.7, -.65)], mix(P, G, .35), bevel=.05, relief=.05)       # the cabin
    for x in np.linspace(1.95, 3.1, 5):
        p.stroke([(x, -1.30 - (x - 1.7) * .16), (x, -.75)], .030)
    p.area([(1.45, -1.32), (3.6, -1.72), (3.55, -1.95), (1.55, -1.55)], M, bevel=.07, relief=.08)
    hull(p, [(-4.1, -1.55), (-3.2, -.88), (-1.4, -.58), (1.6, -.62), (3.1, -1.05), (4.1, -1.95)], [(-3.6, .1), (-1.8, .62), (1.4, .68), (3.35, .15)], wood, 4, S)
    q = np.linspace(-2.4, 1.5, 20)                               # lattice along the side
    for a, b in zip(q, q[1:]):
        for s in (0, 1):
            p.stroke([(a, -.50 + .28 * s), (b, -.22 - .28 * s)], .026, mix(P, WHITE, .3))
    p.area([(-4.1, -1.62), (-4.42, -1.85), (-4.2, -1.0), (-3.75, -.35), (-3.6, -.55)], M, bevel=.07, relief=.08)
    p.area([(3.55, -1.0), (4.15, -1.2), (4.25, .9), (3.5, .9)], wood, bevel=.06, relief=.06)
    flag(p, 3.95, -2.85, .9, M, 1, .22)
    p.strap([(3.95, -1.85), (3.95, -3.1)], .04, wood)
    sea(p, .32, -4.4, 4.5, foam=((-3.5, 1.1),))


@art(-5.4, -1.8, 5.4, 1.8)
def kasumi(p):
    """Bands of mist with round ends, as they drift over painted screens."""
    M, S, G, P = p.paints
    pale, warm = mix(P, WHITE, .5), mix(P, G, .40)
    for x0, x1, y, h, c in ((-1.2, 4.8, -1.05, .34, warm), (-4.8, 1.9, -.45, .40, pale), (-2.9, 3.4, .28, .36, warm), (-.6, 5.0, .92, .32, pale), (-4.2, -.2, 1.05, .26, pale)):
        t = np.linspace(-math.pi / 2, math.pi / 2, 16)
        p.area(np.concatenate([np.stack([x1 - h + h * np.cos(t), y + h * np.sin(t)], 1), np.stack([x0 + h - h * np.cos(t), y - h * np.sin(t)], 1)]), c, bevel=h, relief=h * .5, line=.046, hatch=.7)
        for k in (-.40, .05):
            a, b = x0 + h * 1.5 + abs(k), x1 - h * 1.8 - .9 * abs(k + .3)
            pen(p, [(a, y + k * h), ((a + b) / 2, y + k * h + .015), (b, y + k * h)], .032)
        for i in range(int((x1 - x0) / .16)):                    # flecks of gold leaf
            fx, fy, r = p.rng.uniform(x0 + h, x1 - h), y + p.rng.uniform(-.6, .7) * h, p.rng.uniform(.025, .060)
            p.area(np.array([(-r, 0), (0, -r), (r, .2 * r), (0, r)]) + [fx, fy], G, relief=0, hatch=0, line=.010)


@art(-5.4, -4.2, 5.4, 1.4)
def sacredpeak(p):
    """A lone snow-topped cone over mist and pines."""
    M, S, G, P = p.paints
    pale, pine = mix(P, WHITE, .6), mix(S, (96, 112, 70), .55)
    q = np.linspace(0, 1, 40)
    side = np.stack([.42 + 3.9 * q ** 1.55, -3.6 + 4.0 * q ** .86], 1)
    cone = np.concatenate([side[::-1] * [-1, 1], [(-.2, -3.48), (.05, -3.66), (.22, -3.50)], side])
    p.area(cone, mix(M, P, .22), bevel=.14, relief=.09, line=.056)
    p.area(np.concatenate([[(.12, -3.55), (.35, -2.2), (.2, -1.2), (.75, .4)], side[::-1]]), mix(M, p.t.ink, .12), relief=0, line=0, hatch=1, shade=.24, angle=.45)
    zig = [(-1.40, -1.72), (-1.24, -1.88), (-1.12, -1.35), (-.78, -1.85), (-.50, -1.10), (-.15, -1.80), (.18, -1.15), (.48, -1.80), (.80, -1.30), (1.02, -1.88), (1.22, -1.52), (1.40, -1.72)]
    k = side[side[:, 1] < -1.72]
    p.area(np.concatenate([k[::-1] * [-1, 1], [(-.2, -3.48), (.05, -3.66), (.22, -3.50)], k, zig[::-1]]), pale, bevel=.07, relief=.05, line=.040, hatch=.5)
    for x0, y0 in ((-.9, -.9), (-.2, -.7), (.6, -.9), (1.3, -1.0), (-1.7, -1.1)):
        pen(p, [(x0, y0), (x0 * 1.35, y0 + .45), (x0 * 1.75, y0 + .85)], .040)
    scrollcloud(p, [(2.35, -1.55, .36, 1), (3.0, -1.50, .30, -1), (1.8, -1.35, .30, -1)], pale, [([(2.3, -1.3), (3.6, -1.15), (4.8, -1.3)], .20), ([(2.2, -1.35), (1.2, -1.2), (.3, -1.32)], .12)])
    scrollcloud(p, [(-3.1, -.35, .42, -1), (-2.35, -.25, .36, 1), (-3.75, -.10, .34, 1)], pale, [([(-3.0, -.05), (-1.4, .15), (.2, .0)], .24), ([(-3.3, -.05), (-4.4, .10), (-5.1, -.05)], .18)])
    for x, y, s, lean in ((-3.6, .95, 1.0, .5), (-2.5, 1.05, .8, -.4), (2.4, 1.0, .85, .45), (3.6, .9, 1.1, -.5)):   # wind-bent pines
        t = smooth([(x, y), (x + .22 * lean, y - .5 * s), (x - .15 * lean, y - .95 * s), (x + .30 * lean, y - 1.45 * s)], 30)
        p.strap(t, lambda u, s=s: s * (.105 - .065 * u), mix(S, p.t.ink, .35), line=.032)
        for at, dx, w in ((14, -.45, .42), (20, .48, .46), (len(t) - 1, .02, .44)):
            cx, cy = t[at] + [dx * s, -.02]
            p.stroke([t[at], (cx, cy + .06)], .05)
            billow(p, [(cx - w * s * .6, cy, .16 * s), (cx, cy - .07 * s, .21 * s), (cx + w * s * .6, cy, .16 * s)], pine, floor=cy + .09 * s, line=.036)
    for x in (-3.6, -2.4, 2.5, 3.7):
        pen(p, [(x - .7, 1.12), (x, 1.02), (x + .75, 1.13)], .055)


@art(-4.6, -3, 5.6, 2.3)
def longtail(p):
    """The old turtle, so old that weed trails behind it."""
    M, S, G, P = p.paints
    skin, weed = mix(S, P, .25), mix(S, (96, 112, 70), .6)
    for k in range(9):
        y0 = .02 + .10 * k - .25
        q = smooth([(1.7, y0), (2.7, y0 - .55 + .12 * k), (3.7, y0 - .15 + .06 * k), (4.6 + .35 * math.sin(k * 2.1), y0 - .85 + .20 * k)], 40)
        p.strap(q, lambda u: .13 * np.clip(1 - u, 0, 1) ** .7 + .015, weed if k % 2 else mix(weed, P, .35), line=.030)
    for x, y, a in ((-1.55, .45, 2.35), (1.0, .55, 1.15), (-.75, .60, 1.9)):             # flippers
        e = np.array([x + 1.15 * math.cos(a), y + 1.0 * math.sin(a)])
        p.leaf(smooth([(x, y), ((x + e[0]) / 2 - .1, (y + e[1]) / 2), e, e + [-.35, .10]], 24), .32, skin, line=.045)
    p.strap(smooth([(-1.7, .15), (-2.5, .0), (-3.0, -.55)], 24), lambda u: .42 - .10 * u, skin)
    p.area(smooth([(-2.65, -.75), (-3.0, -1.18), (-3.6, -1.10), (-4.0, -.70), (-3.75, -.42), (-3.2, -.30), (-2.75, -.35)], 60, True), skin, bevel=.3, relief=.24)
    eye(p, -3.42, -.82, .11, -1)
    pen(p, [(-3.92, -.62), (-3.5, -.56), (-3.2, -.66)], .045)
    for k in range(3):
        pen(p, [(-2.0 - .25 * k, -.22 - .10 * k), (-1.95 - .28 * k, .10 - .1 * k), (-2.05 - .28 * k, .38 - .14 * k)], .034)
    t = np.linspace(math.pi, TAU, 60)
    dome = np.stack([2.15 * np.cos(t), .35 + 2.05 * np.sin(t) * (1 - .06 * np.cos(t))], 1)
    p.area(np.concatenate([dome, [(1.6, .62), (-1.6, .62)]]), M, bevel=1.1, relief=.75)
    cells = [((0, -.95), .62), ((-.98, -.62), .55), ((.98, -.62), .55), ((-.52, .0), .46), ((.52, .0), .46), ((-1.45, -.0), .36), ((1.45, -.0), .36)]
    for (x, y), r in cells:                                      # six-sided plates, one within another
        for f, w in ((1, .050), (.62, .030), (.30, .030)):
            a = np.arange(7) * TAU / 6
            p.stroke(np.stack([x + r * f * np.cos(a), y + r * f * .92 * np.sin(a)], 1), w, None if f != .62 else mix(G, P, .3))
    rim = smooth([(-2.2, .32), (-1.2, .62), (0, .70), (1.2, .62), (2.2, .32)], 40)
    p.strap(rim, .16, G)
    for q in rim[3:-2:4]:
        p.stroke([q + [0, -.13], q + [.02, .13]], .032)
    for x, y, w in ((-3.2, 1.25, .8), (.2, 1.45, 1.2), (3.4, 1.3, 1.0)):
        pen(p, [(x - w, y), (x - w * .3, y - .10), (x + w * .3, y + .06), (x + w, y - .04)], .050)


# --------------------------------------------------------------------------
# Art Nouveau: things that drift, coil and sprout
# --------------------------------------------------------------------------

@art(-3.4, -3.4, 3.6, 4.6)
def medusa(p):
    """A jellyfish trailing whiplash tentacles."""
    M, S, G, P = p.paints
    for i, x in enumerate(np.linspace(-1.5, 1.5, 9)):
        w, end = .28 + .18 * math.sin(i * 1.9), 2.6 + 1.2 * math.sin(i * 1.3 + .6) ** 2
        s = 1 if i % 2 else -1
        q = smooth([(x, -.6), (x + s * w, .4), (x - s * w * 1.1, 1.3), (x + s * w * 1.3 + .1 * x, 2.1), (x * 1.25, end)], 60)
        q = np.concatenate([q, curl(q[-1][0] + s * .24, q[-1][1], .24, .05, math.pi if s > 0 else 0, -s * 1.3, 30)[1:]])
        p.strap(q, lambda u: .095 - .065 * u, (S, G, M)[i % 3], line=.030)
    for i, x in enumerate((-.62, .62, 0)):                       # frilled arms
        s = -1 if x < 0 else 1
        q = smooth([(x * .6, -.7), (x + s * .15, .35), (x * .6, 1.2), (x + s * .1, 2.05)], 40)
        for k in range(3, len(q) - 2, 4):
            for d in (-1, 1):
                p.ball(q[k][0] + d * .15 * (1 - k / len(q)), q[k][1], .15 * (1 - .6 * k / len(q)), mix(P, M, .22), line=.026)
        p.strap(q, lambda u: .13 - .09 * u, mix(P, M, .35), line=.030)
    t = np.linspace(math.pi, TAU, 70)
    bell = np.stack([2.1 * np.cos(t), -.75 + 2.15 * np.sin(t)], 1)
    lobes = np.concatenate([np.stack([1.84 - .52 * k + .26 * np.cos(a := np.linspace(0, math.pi, 9)), -.75 + .30 * np.sin(a)], 1) for k in range(8)])
    p.area(np.concatenate([bell, lobes]), M, bevel=1.2, relief=.85)
    for k in (-.78, -.40, 0, .40, .78):                          # ribs, and a pattern of drops between
        q = np.linspace(.12, 1, 24)
        p.stroke(np.stack([2.05 * k * np.sin(q * math.pi / 2), -.75 - 2.05 * np.cos(q * math.pi / 2)], 1), tapered(24, .060, .5, .2))
    for x, y, s in ((-1.18, -1.35, .30), (-.40, -1.65, .36), (.40, -1.65, .36), (1.18, -1.35, .30)):
        p.leaf([(x * .72, y - s), (x * .92, y), (x, y + s)], .14, G, line=.030)
        p.ball(x * 1.02, y + s + .18, .07, mix(P, G, .3), line=.024)
    p.strap(np.stack([2.08 * np.cos(t2 := np.linspace(0, math.pi, 40)), -.78 + .10 * np.sin(t2)], 1), .085, G, line=.034)
    for x, y, r in ((-2.7, .6, .10), (-2.9, 1.1, .06), (2.7, 1.5, .10), (2.95, 1.0, .06), (2.6, .5, .05)):
        p.ball(x, y, r, P, line=.030, hatch=.2)


@art(-5.2, -4.2, 5.2, 2.6)
def kraken(p):
    """A many-armed thing, its arms curling like tendrils."""
    M, S, G, P = p.paints
    pale = mix(P, G, .25)
    arms = [([(-.5, .1), (-1.8, 1.1), (-3.1, .9), (-3.75, -.1)], .62, 1, .40), ([(.5, .1), (1.8, 1.1), (3.1, .9), (3.75, -.1)], .62, -1, .40),
            ([(-.6, -.2), (-1.9, .1), (-2.5, -.9), (-2.3, -1.9)], .55, -1, .36), ([(.6, -.2), (1.9, .1), (2.5, -.9), (2.3, -1.9)], .55, 1, .36),
            ([(-.3, .3), (-1.0, 1.2), (-2.0, 1.75)], .40, 1, .34), ([(.3, .3), (1.0, 1.2), (2.0, 1.75)], .40, -1, .34), ([(-.1, .3), (-.35, 1.2), (-.45, 1.75)], .34, -1, .32), ([(.15, .3), (.45, 1.1), (.75, 1.6)], .34, 1, .32)]
    for pts, r, way, w in arms:
        q = smooth(pts, 60)
        d = q[-1] - q[-3]
        a = math.atan2(d[1], d[0])
        c = q[-1] + r * np.array([math.cos(a + way * math.pi / 2), math.sin(a + way * math.pi / 2)])
        q = even(np.concatenate([q, curl(c[0], c[1], r, r * .16, a - way * math.pi / 2, way * 1.45, 60)[1:]]), 120)
        half = lambda u, w=w: w * np.clip(1 - u, 0, 1) ** .8 + .035
        o = normals(q) * -way
        for i in range(14, 112, 5):                              # suckers along the inside
            e = float(half(i / 119))
            p.ball(*(q[i] + o[i] * e * .95), .05 + e * .30, pale, line=.026)
        p.strap(q, half, mix(M, p.t.ink, .08) if w < .35 else M)
    p.area(smooth([(-1.15, .15), (-1.05, -.65), (-1.45, -1.6), (-1.15, -2.9), (.1, -3.75), (1.2, -2.8), (1.45, -1.6), (1.05, -.65), (1.15, .15), (0, .62)], 120, True), M, bevel=1.0, relief=.75)
    for x, y, r in ((-.55, -2.6, .20), (.25, -3.0, .15), (.65, -2.35, .22), (-.15, -2.05, .16), (-.85, -1.75, .13), (.8, -1.65, .12)):
        p.ball(x, y, r, mix(G, M, .3), line=.032, ry=r * 1.2)
    for s in (-1, 1):
        p.area(smooth([(s * .18, -.72), (s * .55, -1.08), (s * .98, -.70), (s * .60, -.42)], 40, True), G, bevel=.10, relief=.08)
        p.area(oval(.10, .25) + [s * .58, -.74], p.t.ink, relief=0, line=0)
        pen(p, [(s * .12, -.98), (s * .55, -1.30), (s * 1.02, -.98)], .085)
    pen(p, [(-.28, -.12), (0, .02), (.28, -.12)], .05)


@art(-4.6, -5, 4.6, 1.5)
def toadstools(p):
    """An islet where toadstools have grown as high as towers."""
    M, S, G, P = p.paints
    stem = mix(P, G, .30)
    green = mix(S, G, .12)
    for x, s, h, c in ((-2.75, 1.0, .7, G), (2.5, 1.15, .75, G), (-1.45, 1.55, 1.3, S), (1.55, 1.35, 1.15, S)):
        mushroom(p, x, .25, s * 1.35, .18 * (1 if x > 0 else -1), c if c is not S else mix(S, M, .35), stem, mix(P, G, .3) if c is G else G)
    p.strap(smooth([(-.15, .4), (-.45, -1.0), (.15, -2.1), (0, -3.1)], 60), lambda u: .52 - .24 * u + .22 * np.exp(-(u / .16) ** 2), stem)
    for a, b in ((-.28, .1), (.05, .22)):
        pen(p, [(a, .2), (a - .32, -1.0), (b + .1, -2.2)], .036)
    for x, y in ((-.33, -.75), (-.02, -1.55), (.10, -2.3)):      # lit windows
        p.ball(x, y, .12, G, ry=.19, line=.044, hatch=.2)
    t = np.linspace(math.pi, TAU, 60)
    cap = np.concatenate([np.stack([2.05 * np.cos(t), -3.0 + 1.55 * np.sin(t) * (1 - .12 * np.cos(t * 1) ** 2)], 1), smooth([(2.05, -3.0), (1.6, -2.72), (0, -2.90), (-1.6, -2.72), (-2.05, -3.0)], 40)])
    p.area(cap, M, bevel=.8, relief=.62)
    for x in np.linspace(-1.7, 1.7, 15):
        p.stroke([(x, -2.80 - .0 * x), (x * .80, -2.98)], .030)
    for x, y, r in ((-1.15, -3.45, .20), (-.35, -4.05, .24), (.55, -3.65, .19), (1.25, -3.40, .15), (.35, -4.30, .11), (-.45, -3.35, .13)):
        p.ball(x, y, r, G, line=.032, ry=r * .85)
    rock(p, 0, .75, 3.6, .72, mix(P, S, .45))
    for x, way, r in ((-3.3, -1, .42), (3.35, 1, .42), (-2.2, 1, .30), (2.35, -1, .30), (.9, 1, .26), (-.8, -1, .26)):   # tendrils
        a = np.array([x * .82, .45])
        c = curl(x + way * .1, -.05 - r * .3, r, r * .16, math.pi / 2, way * -1.45, 50)
        p.strap(np.concatenate([[a], c]), lambda u: .085 - .05 * u, green, line=.030)
    for i in range(16):                                          # spores
        p.ball(p.rng.uniform(-3.6, 3.6), p.rng.uniform(-4.6, -1.2), p.rng.uniform(.03, .055), G, line=.02)
    sea(p, .62, -4.2, 4.2)


@art(-4.6, -3.2, 4.4, 2.4)
def nautilus(p):
    """A chambered shell with its owner looking out."""
    M, S, G, P = p.paints
    cream = mix(P, WHITE, .4)
    for i, (a, long) in enumerate(((2.55, 2.0), (2.80, 2.3), (3.05, 2.45), (3.30, 2.35), (3.55, 2.0), (2.3, 1.6))):
        s = 1 if i % 2 else -1
        o = np.array([-1.15, .85])
        d, e = np.array([math.cos(a), -math.sin(a) * -1 * -1]), np.array([math.sin(a), math.cos(a)])
        q = smooth([o, o + d * long * .4 + e * .22 * s, o + d * long * .75 - e * .22 * s, o + d * long + e * .15 * s], 40)
        q = np.concatenate([q, curl(q[-1][0], q[-1][1] - .19, .19, .05, math.pi / 2, 1.2, 22)[1:]])
        p.strap(q, lambda u: .15 - .10 * u, (M, S)[i % 2], line=.032)
    # The shell is one spiral strap, broad at its mouth.
    t = np.linspace(0, 1, 170)
    r, a = 1.62 * (.10 / 1.62) ** t, 2.35 - t * 2.35 * TAU
    spine = np.stack([.75 + r * np.cos(a), -.35 + r * np.sin(a)], 1)
    run = lambda i: (1 - (.10 / 1.62) ** (i / 169)) / (1 - .10 / 1.62)     # distance along it
    half = lambda u: .82 * (1 - (1 - .10 / 1.62) * u) + .03
    box, u, d, L = p.along(spine[::-1], 1.0)
    p.area(smooth([(-1.85, .45), (-1.55, 1.35), (-.55, 1.75), (.1, 1.1), (-.7, .1)], 60, True), mix(M, P, .25), bevel=.4, relief=.3)
    eye(p, -1.12, .92, .19, -1)
    p.ball(.75, -.35, .95, cream, line=0)
    for c0, c1 in ((85, 170), (0, 92)):                          # inner turns first, the outer one over them
        seg = spine[c0:c1][::-1]
        k0, k1 = run(c0), run(c1 - 1)
        p.strap(seg, lambda v, k0=k0, k1=k1: half(k1 + (k0 - k1) * v), cream, line=.050)
    box, u, d, L = p.along(spine, .95)
    w = half(u)
    on = (np.abs(d) < w) & (((u * 9 + .10 * np.abs(d / w)) % 1) < .46) & (d > -w * .25) & (u > .12) & (u < .80)
    tint(p, box, on, cream, mix(S, M, .3))
    for i in range(6, 98, 6):                                    # the edges of the chambers
        n = normals(spine)[i]
        e = float(half(run(i))) * .92
        pen(p, [spine[i] - n * e * .92, spine[i] + n * 0 + (spine[i + 3] - spine[i]) * 1.2, spine[i] + n * e * .92], .034, 14)
    for x, y, q in ((-3.4, -1.0, .11), (-3.0, -1.5, .07), (-2.55, -1.15, .055), (-3.2, -2.0, .05)):
        p.ball(x, y, q, P, line=.030, hatch=.2)


# --------------------------------------------------------------------------
# India
# --------------------------------------------------------------------------

@art(-5, -3.8, 5, 2.5)
def makara(p):
    """The river beast of temple gates: trunk, jaws, and a tail that turns to leaves."""
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .5)
    body = smooth([(-1.6, -.45), (-.2, -.05), (1.35, .30), (2.75, -.15), (3.3, -1.3), (2.6, -2.35), (1.6, -2.1), (1.55, -1.45)], 120)
    half = lambda u: .92 * np.clip(1 - u, 0, 1) ** .62 + .10
    o, n = even(body, 40), normals(even(body, 40))
    for i in range(6, 38, 2):                                    # leaves all along its back
        w = float(half(i / 39))
        a, d = o[i] - n[i] * w * .8, (o[i + 1] - o[i - 1])
        p.leaf(smooth([a, a - n[i] * .38 + d * .4, a - n[i] * .62 + d * 1.6], 14), .20, (G, S)[i // 2 % 2], 2, line=.032)
    p.strap(body, half, M)
    scales(p, body, half, .36, .08, .92)
    for k, (dx, dy) in enumerate(((.0, .62), (.52, .48), (-.45, .42), (.62, -.05))):
        p.leaf(smooth([body[-1], body[-1] + [dx * .5, dy * .7], body[-1] + [dx, dy]], 14), .19, (S, G)[k % 2], 2, line=.032)
    for x, y in ((-.9, .35), (1.0, .85)):                        # short clawed legs
        p.strap(smooth([(x, y), (x - .25, y + .55), (x - .10, y + .95)], 20), lambda u: .27 - .10 * u, M)
        for d in (-.32, -.05, .22):
            p.leaf([(x - .10, y + .88), (x - .20 + d * .5, y + 1.05), (x - .28 + d, y + 1.18)], .08, G, line=.028)
    # The head: lower jaw, gape, then upper jaw running out into a trunk.
    p.area(smooth([(-1.5, .1), (-2.4, .55), (-3.4, .75), (-3.7, .55), (-2.9, .20), (-2.0, -.25)], 60, True), M, bevel=.22, relief=.18)
    p.area(smooth([(-1.4, -.5), (-2.4, .30), (-3.35, .55), (-2.7, -.35), (-1.9, -.75)], 50, True), mix(S, p.t.ink, .25), relief=0, hatch=0)
    p.leaf(smooth([(-1.9, -.05), (-2.6, .10), (-3.1, .30), (-3.55, .12)], 20), .11, mix(M, P, .3), line=.030)
    tooth_row(p, even([(-3.45, .60), (-2.7, .36), (-2.1, .05)], 7), .20, pale, 1)
    trunk = smooth([(-1.3, -1.0), (-2.4, -1.05), (-3.35, -.80), (-3.95, -1.25), (-4.15, -2.1), (-3.6, -2.6), (-3.15, -2.25), (-3.4, -1.95)], 90)
    p.strap(trunk, lambda u: .62 * np.clip(1 - u, 0, 1) ** .85 + .11, M)
    for i in range(24, 76, 6):
        nn, e = normals(trunk)[i], .62 * (1 - i / 89) ** .85 + .08
        pen(p, [trunk[i] - nn * e * .8, trunk[i] + (trunk[i + 2] - trunk[i]), trunk[i] + nn * e * .8], .030, 10)
    tooth_row(p, even([(-3.15, -.32), (-2.5, -.42), (-1.85, -.40)], 6), .22, pale, -1)
    p.strap(smooth([(-3.0, -.45), (-3.5, -.25), (-3.85, -.45)], 16), lambda u: .10 * (1 - u) + .015, pale)
    for k in range(6):                                           # a collar of leaves
        a = -1.9 + k * .62
        c = np.array([-1.25, -.55])
        e = np.array([math.cos(a), math.sin(a)])
        p.leaf(smooth([c + e * .35, c + e * .75 + [.12, 0], c + e * 1.10 + [.30, .05]], 14), .24, (G, S)[k % 2], 2)
    p.ball(-1.35, -.55, .42, M, line=.045)
    p.leaf(smooth([(-1.35, -1.25), (-.95, -1.75), (-.35, -1.65)], 16), .22, M)          # ear
    p.strap(smooth([(-1.65, -1.45), (-1.55, -2.15), (-1.05, -2.45)], 16), lambda u: .13 * (1 - u) + .02, G)
    eye(p, -1.95, -1.12, .19, -1)
    pen(p, [(-2.35, -1.28), (-1.95, -1.52), (-1.50, -1.22)], .085)
    for x, w in ((-2.6, 1.2), (.2, 1.4), (2.8, 1.2)):
        pen(p, [(x - w, 1.72), (x - w * .3, 1.62), (x + w * .3, 1.78), (x + w, 1.68)], .050)


@art(-5.2, -4.6, 5, 1.6)
def peacockbarge(p):
    """A pleasure barge with a peacock's head and a canopy."""
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .4)
    for i, a in enumerate(np.linspace(-1.35, -.15, 6)):          # its train, over the stern
        o = np.array([3.1, -.9])
        e = o + np.array([math.cos(a), math.sin(a)]) * (1.75 - .06 * i)
        q = smooth([o, (o + e) / 2 + [-.12, -.10], e], 26)
        p.leaf(np.concatenate([q, [e + (e - o) * .10]]), .24, mix(M, S, .25 * (i % 2)), 4)
        p.ball(e[0] - .15 * math.cos(a), e[1] - .15 * math.sin(a), .16, G, line=.030)
        p.ball(e[0] - .15 * math.cos(a), e[1] - .15 * math.sin(a), .08, M, line=.024)
    p.area(rect(-1.55, -1.0, 1.75, -.55), mix(M, P, .4), relief=0, hatch=.5)
    for x in (-1.45, -.38, .58, 1.65):                           # the pavilion
        p.strap([(x, -.6), (x, -2.35)], .085, pale, line=.034)
        for y in (-.75, -2.2):
            p.ball(x, y, .13, G, ry=.08, line=.028)
    for a, b in ((-1.45, -.38), (-.38, .58), (.58, 1.65)):       # cusped arches and curtains
        c, r = (a + b) / 2, (b - a) / 2
        p.area(np.concatenate([[(a, -2.4)], smooth([(a, -2.0), (c - r * .55, -2.12), (c, -2.36), (c + r * .55, -2.12), (b, -2.0)], 24), [(b, -2.4)]]), G, bevel=.05, relief=.05, line=.034)
    p.area([(-1.85, -2.36), (2.05, -2.36), (1.80, -2.62), (-1.60, -2.62)], M, bevel=.07, relief=.08)
    for x in np.linspace(-1.7, 1.9, 13):
        p.ball(x, -2.30, .06, pale, line=.022)
    t = np.linspace(0, 1, 30)
    side = np.stack([1.02 * np.sin(math.pi * (.5 + .5 * t) ** 1.25) ** .8 * (1 - t * .25) + .02, -2.6 - 1.05 * t ** .9], 1)
    p.area(np.concatenate([side + [.1, 0], side[::-1] * [-1, 1] + [.1, 0]]), S, bevel=.6, relief=.45)
    for k in (-.55, 0, .55):
        p.stroke(np.stack([.1 + k * side[:, 0], side[:, 1]], 1), tapered(30, .040, .1, .4))
    p.strap([(.1, -3.55), (.1, -4.15)], lambda u: .10 * (1 - u) + .02, G)
    p.ball(.1, -3.80, .13, G, line=.030)
    for x in (-1.45, 1.65):
        p.area(np.array([(-.22, 0), (0, -.55), (.22, 0)]) + [x, -2.62], G, bevel=.08, relief=.08)
        flag(p, x, -3.35, .55, M, 1, .12)
        p.stroke([(x, -3.1), (x, -3.5)], .036)
    neck = smooth([(-2.9, -.2), (-3.75, -.85), (-3.55, -1.95), (-4.05, -2.6)], 60)
    p.strap(neck, lambda u: .46 - .24 * u, M)
    scales(p, neck, lambda u: .46 - .24 * u, .22, .05, .85)
    p.ball(-4.12, -2.70, .33, M, line=.045)
    p.area([(-4.38, -2.86), (-4.98, -2.55), (-4.40, -2.50)], G, bevel=.06, relief=.06)
    eye(p, -4.18, -2.78, .10, -1)
    for a in (-2.0, -1.6, -1.2):
        e = np.array([-4.05 + .75 * math.cos(a), -2.95 + .75 * math.sin(a)])
        p.stroke([(-4.05, -2.98), e], .036)
        p.ball(*e, .085, G, line=.026)
    hull(p, [(-3.35, -.75), (-2.2, -.50), (0, -.42), (2.0, -.52), (3.6, -1.25)], [(-3.0, .4), (-1.5, .75), (1.4, .75), (3.2, .15)], mix(P, G, .45), 4, S)
    for i, x in enumerate(np.linspace(-2.5, 2.7, 9)):
        lotus(p, x, .12 - .02 * abs(x) + (.02 if i % 2 else 0), .26, M if i % 2 else G, P)
    oars(p, (-1.9, -.9, .1, 1.1, 2.1), -.22, -.35, 1.05, .08)
    sea(p, .52, -4.2, 4.5)


@art(-5, -2.8, 5, 2)
def lotuspool(p):
    """Lotus and fishes, as the water is painted on pilgrims' maps."""
    M, S, G, P = p.paints
    green = mix(M, (96, 122, 74), .65)
    for x, y, w in ((-3.6, .35, .95), (-1.3, .75, 1.15), (1.5, .55, 1.1), (3.7, .30, .9), (.2, 1.35, .8), (-2.8, 1.35, .75), (2.9, 1.30, .8)):   # pads
        t = np.linspace(.35, TAU - .05, 50)
        p.area(np.concatenate([[(x, y)], np.stack([x + w * np.cos(t - .9), y + w * .34 * np.sin(t - .9)], 1)]), green, bevel=.10, relief=.07, line=.044, hatch=.6)
        for a in np.arange(0, TAU, TAU / 9):
            p.stroke([(x + .15 * w * math.cos(a), y + .05 * w * math.sin(a)), (x + .78 * w * math.cos(a), y + .27 * w * math.sin(a))], [.034, .014])
    for x, y, top, r, c, b in ((-2.75, .55, -.95, .78, M, P), (.15, .65, -1.35, 1.05, G, M), (2.7, .45, -.80, .82, M, P)):
        p.strap(smooth([(x + .15, y + .1), (x - .12, (y + top) / 2), (x, top + .1)], 24), .070, green, line=.030)
        lotus(p, x, top, r, c, b)
    for x, y, top in ((-1.35, .7, -.55), (1.55, .5, -.45), (4.0, .3, -.35), (-4.1, .3, -.30)):   # buds
        p.strap(smooth([(x, y), (x + .10, (y + top) / 2), (x, top)], 20), .050, green, line=.028)
        for k in (-1, 1, 0):
            p.leaf([(x, top + .08), (x + k * .13, top - .22), (x + k * .05, top - .58)], .14, (G, M)[k == 0], line=.032)
    fish(p, -1.2, 1.60, .52, 1, mix(S, G, .3), M)
    fish(p, 1.65, 1.42, .46, -1, mix(S, G, .3), M)
    for x, y, w in ((-3.6, .85, .6), (3.6, .85, .6), (0, 1.02, .5), (-4.3, 1.45, .4), (4.3, 1.4, .4)):
        pen(p, [(x - w, y), (x, y - .06), (x + w, y)], .044)


@art(-5, -4.6, 5, 1.6)
def sunrise(p):
    """The sun with a face, coming up out of cloud."""
    M, S, G, P = p.paints
    pale, gold = mix(P, WHITE, .5), mix(G, S, .15)
    o = np.array([0, -.75])
    for i in range(32):                                          # straight rays and waving ones by turns
        a = i * TAU / 32
        if math.sin(a) > .30:                                    # the cloud hides these
            continue
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        t = np.linspace(0, 1, 24)[:, None]
        if i % 2:
            q = o + u * (1.55 + 1.35 * t) + v * .15 * np.sin(t * 9)
            p.strap(q, lambda k: .15 * (1 - k) + .015, S if i % 4 == 1 else M, line=.034)
        else:
            p.area([o + u * 1.4 - v * .22, o + u * (3.45 if i % 4 == 0 else 3.0), o + u * 1.4 + v * .22], gold if i % 4 else M, bevel=.10, relief=.08, line=.040)
    p.area(oval(1.75, 1.75) + o, G, bevel=.18, relief=.16, line=.060)
    p.area(oval(1.42, 1.42) + o, mix(P, G, .45), bevel=.9, relief=.55, line=.044)
    for s in (-1, 1):
        p.leaf(smooth([(s * .22, -.95), (s * .55, -1.10), (s * .92, -.93)], 14), .13, WHITE, line=.040, hatch=0)
        p.ball(s * .55, -1.0, .085, p.t.ink, line=0)
        pen(p, [(s * .12, -1.20), (s * .55, -1.50), (s * 1.02, -1.20)], .090)
        p.ball(s * .82, -.42, .20, mix((190, 96, 74), P, .45), line=0, hatch=.5)
    pen(p, [(.10, -1.18), (.06, -.72), (.22, -.55), (-.02, -.46), (-.16, -.54)], .050)
    p.area(smooth([(-.38, -.18), (-.12, -.26), (0, -.22), (.12, -.26), (.38, -.18), (0, .02)], 40, True), mix((176, 84, 66), P, .20), bevel=.06, relief=.05, line=.032)
    lotus(p, 0, -1.78, .30, M, G)
    scrollcloud(p, [(-2.6, .55, .62, -1), (-1.7, .35, .58, 1), (2.6, .55, .62, 1), (1.7, .35, .58, -1), (-.75, .62, .56, -1), (.75, .62, .56, 1), (0, .80, .52, 1), (-3.4, .85, .44, 1), (3.4, .85, .44, -1)], pale,
                [([(-3.0, 1.05), (-4.0, 1.25), (-4.8, 1.05)], .18), ([(3.0, 1.05), (4.0, 1.25), (4.8, 1.05)], .18)])


@art(-3.6, -4.6, 3.6, 2.2)
def naga(p):
    """A hooded serpent of many heads, coiled."""
    M, S, G, P = p.paints
    pale = mix(P, WHITE, .35)
    tail = smooth([(1.9, 1.2), (2.9, .95), (3.15, .2), (2.7, -.25), (2.35, .1)], 40)
    p.strap(tail, lambda u: .32 * (1 - u) + .03, M)
    for k, (y, w) in enumerate(((1.15, 2.45), (.62, 2.0), (.14, 1.55))):                 # coils, the lowest first
        t = np.linspace(-.10, math.pi + .10, 60)
        q = np.stack([w * np.cos(t), y + .30 * np.sin(t)], 1)
        b = np.stack([w * .96 * np.cos(-t), y - .16 + .28 * np.sin(-t)], 1)
        p.strap(b, .34, mix(M, p.t.ink, .25))
        p.strap(q, .40, M)
        scales(p, q, .40, .28)
    neck = smooth([(.5, .1), (.35, -.6), (0, -1.3), (0, -2.0)], 50)
    for x, top, s in ((-2.05, -2.05, .78), (2.05, -2.05, .78), (-1.15, -2.85, .92), (1.15, -2.85, .92), (0, -3.3, 1.12)):   # five hoods
        q = smooth([(x * .10, -.5), (x * .55, -1.15), (x * .95, top + .75), (x, top + .05)], 50)
        p.strap(q, lambda u, s=s: s * (.26 + .42 * np.exp(-((u - .72) / .20) ** 2)), M)
        box, u, d, _ = p.along(q, .9)
        w = s * (.26 + .42 * np.exp(-((u - .72) / .20) ** 2))
        tint(p, box, np.abs(d) < w * .52, M, pale)
        rung = np.abs(((u * 17) % 1) - .5) > .43
        ink_on(p, box, (rung & (np.abs(d) < w * .52)) * .8)
        ink_on(p, box, np.clip((.022 - np.abs(np.abs(d) - w * .52)) * p.q + .5, 0, 1) * (u < .97))
        p.area(smooth([(x - .30 * s, top + .02), (x - .26 * s, top - .32 * s), (x, top - .50 * s), (x + .26 * s, top - .32 * s), (x + .30 * s, top + .02), (x, top + .30 * s)], 50, True), M, bevel=.22 * s, relief=.18 * s)
        for k in (-1, 1):
            p.ball(x + k * .15 * s, top - .10 * s, .075 * s, mix(P, WHITE, .5), line=.028)
            p.ball(x + k * .15 * s, top - .09 * s, .034 * s, p.t.ink, line=0)
        p.stroke([(x, top + .28 * s), (x, top + .48 * s)], .034, S)
        for k in (-1, 1):
            p.stroke([(x, top + .47 * s), (x + k * .10 * s, top + .60 * s)], .028, S)
        lotus(p, x, top - .50 * s, .20 * s, G, S)
    p.ball(0, -1.18, .22, G, line=.040)


# --------------------------------------------------------------------------
# Mesopotamia
# --------------------------------------------------------------------------

@art(-5.4, -3.6, 6.2, 1.8)
def timberboat(p):
    """A horse-headed boat towing logs, from the palace walls of Assyria."""
    M, S, G, P = p.paints
    wood, skin = mix(G, S, .30), mix(P, M, .25)
    for k, y in enumerate((.12, .34)):                           # logs in tow
        p.strap([(3.6 + .25 * k, y), (5.75 - .2 * k, y)], .13, mix(G, P, .2))
        p.ball(5.75 - .2 * k, y, .13, P, ry=.13, line=.030)
        p.stroke([(3.05, -.45), (3.6 + .25 * k, y)], .030)
    for i, x in enumerate((-1.75, -.55, .65, 1.85)):             # rowers in pointed caps
        p.strap(smooth([(x, -.35), (x + .10, -1.0), (x, -1.35)], 16), lambda u: .30 - .06 * u, (M, S)[i % 2], line=.040)
        for k in (-.95, -.75):
            p.stroke([(x - .20, k), (x + .32, k + .02)], .030)
        p.ball(x - .06, -1.62, .22, skin, line=.036)
        p.area(smooth([(x - .28, -1.62), (x - .34, -1.28), (x - .10, -1.18), (x + .02, -1.42)], 24, True), mix(S, p.t.ink, .5), bevel=.06, relief=.05, line=.030)      # beard
        p.area([(x - .27, -1.70), (x + .20, -1.74), (x + .12, -2.02), (x + .02, -2.30), (x - .16, -2.02)], G, bevel=.07, relief=.07, line=.036)
        p.ball(x - .14, -1.62, .035, p.t.ink, line=0)
        p.strap(smooth([(x - .02, -1.15), (x - .38, -.92), (x - .72, -1.0)], 14), .085, skin, line=.030)
        p.strap([(x - .78, -1.28), (x - .10, .75)], .040, wood, line=.026)
        p.leaf([(x - .28, .20), (x - .16, .55), (x - .05, .95)], .12, wood, line=.028)
    hull(p, [(-3.35, -.95), (-2.6, -.50), (0, -.36), (2.4, -.45), (3.2, -.95)], [(-3.0, .15), (-1.6, .62), (1.4, .62), (2.9, .15)], wood, 4, M)
    for x in np.linspace(-2.3, 2.3, 8):
        rose = .12
        p.ball(x, -.30, rose, G, line=.026)
        p.ball(x, -.30, .04, p.t.ink, line=0)
    horse(p, -3.15, -.55, .98, -1, wood, M)
    q = smooth([(3.0, -.55), (3.45, -1.25), (3.35, -2.0)], 24)   # the stern ends in a fish's tail
    p.strap(q, lambda u: .28 - .13 * u, wood)
    fluke(p, q[-1], -1.65, .85, M)
    p.strap([(q[8][0] - .2, q[8][1]), (q[8][0] + .22, q[8][1] + .05)], .07, G, line=.028)
    sea(p, .42, -4.6, 5.9, foam=((-3.1, .9),))
    for x, w in ((-3.6, 1), (-1.6, -1), (1.0, 1), (3.4, -1)):    # water is drawn with coils
        p.stroke(curl(x, 1.25, .24, .05, 0, w * 1.4, 30), np.linspace(.050, .024, 30))


@art(-5.2, -3.4, 5.4, 2.6)
def shoal(p):
    """River water as it was carved: combed streams that end in coils, full of fish."""
    M, S, G, P = p.paints
    water = mix(mix(p.t.water, S, .25), P, .30)
    for i, (y, x0, x1) in enumerate(((-1.9, -2.9, 3.4), (-1.0, -4.3, 4.1), (0, -3.7, 4.5), (1.0, -4.5, 3.7), (1.9, -3.3, 2.9))):
        t = np.linspace(x0, x1, 90)
        w = lambda o: np.stack([t, y + o + .16 * np.sin(t * 1.6 + i * 1.3)], 1)
        p.area(np.concatenate([w(-.30), w(.30)[::-1]]), water, bevel=.25, relief=.10, line=.044, hatch=.45)
        for e, way in ((0, -1), (-1, 1)):
            cx, cy = w(0)[e] + [way * .10, .0]
            p.ball(cx, cy, .40, water, line=.040, hatch=.5)
            p.stroke(curl(cx, cy, .33, .06, 0, way * 1.6, 44), np.linspace(.052, .026, 44))
        for o in (-.17, 0, .17):
            p.stroke(w(o)[6:-6], tapered(78, .034, .08, .08))
    fish(p, -1.9, -1.0, 1.0, -1, M, G, .08)
    fish(p, 2.1, .02, 1.12, -1, mix(G, P, .15), M, -.06)
    fish(p, -.9, 1.25, .92, 1, mix(S, P, .2), G, -.05)
    x, y = 1.35, -1.72                                           # a crab
    for s in (-1, 1):
        for k in range(4):
            a = .35 + .38 * k
            p.strap(smooth([(x + s * .42, y + .05), (x + s * (.85 + .05 * k), y - .28 + .30 * k), (x + s * (.98 - .06 * k), y + .08 + .28 * k)], 16), lambda u: .070 - .045 * u, M, line=.028)
        p.strap(smooth([(x + s * .35, y - .15), (x + s * .72, y - .48), (x + s * .52, y - .78)], 16), .09, M, line=.030)
        for d in (-.15, .13):
            p.leaf([(x + s * .52, y - .72), (x + s * (.42 + d), y - .95), (x + s * (.30 + d * .6), y - 1.18)], .10, M, line=.030)
    p.area(oval(.58, .42, 2.3) + [x, y], M, bevel=.25, relief=.22)
    for s in (-1, 1):
        p.ball(x + s * .17, y - .36, .075, P, line=.028)
    q = smooth([(-4.2, .3), (-3.4, -.25), (-2.6, .35), (-1.8, -.05), (-1.15, .25)], 70)       # and an eel
    p.strap(q, lambda u: .20 * np.clip(1 - u, 0, 1) ** .6 + .03, mix(S, p.t.ink, .15))
    eye(p, -4.12, .20, .07, -1)


# --------------------------------------------------------------------------
# Egypt
# --------------------------------------------------------------------------

@art(-5.8, -2.6, 5.6, 1.8)
def crocodile(p):
    """The lord of the river, basking."""
    M, S, G, P = p.paints
    skin, pale = mix(M, G, .15), mix(P, WHITE, .35)
    tail = smooth([(1.5, -.2), (3.0, .0), (4.1, .35), (4.9, .0), (5.0, -.75), (4.4, -.85)], 80)
    half = lambda u: .72 * np.clip(1 - u, 0, 1) ** .8 + .06
    o, n = even(tail, 24), normals(even(tail, 24))
    for i in range(1, 21):
        w = float(half(i / 23))
        a, d = o[i] + n[i] * w * .8, o[i + 1] - o[i]
        p.area([a - d * .6, a + n[i] * (.36 - .010 * i) + d * .9, a + d * .6], S, bevel=.06, relief=.06, line=.034)
    for x, s in ((-1.6, .9), (1.6, .9)):                         # the far legs
        p.strap(smooth([(x + .35, .2), (x + .75, .65), (x + .45, 1.05)], 18), .20, mix(skin, p.t.ink, .3))
    p.strap(tail, half, skin)
    blob(p, [(-2.4, -.35), (-1.6, -.80), (0, -1.0), (1.5, -.88), (2.1, -.3), (1.7, .55), (0, .78), (-1.6, .62), (-2.3, .25)], skin, bevel=.75, relief=.5)
    back = even([(-2.2, -.52), (-1.2, -.93), (0, -1.02), (1.2, -.95), (2.1, -.72)], 13)
    tooth_row(p, back, .36, S, 1 if normals(back)[6][1] < 0 else -1)
    for r in range(3):                                           # plates along its side
        for i in range(9 - r):
            x = -1.55 + .40 * i + .20 * (r % 2)
            p.area(np.array([(-.15, 0), (0, -.12), (.15, 0), (0, .12)]) + [x, -.52 + .30 * r + .03 * abs(x)], mix(G, P, .2) if (i + r) % 2 else mix(skin, P, .3), bevel=.05, relief=.05, line=.028)
    for x in (-1.75, 1.25):
        p.strap(smooth([(x, .15), (x + .42, .70), (x + .02, 1.12)], 20), lambda u: .28 - .08 * u, skin)
        for d in (-.42, -.14, .14):
            p.leaf([(x + .02, 1.08), (x - .10 + d, 1.18), (x - .22 + d * 1.6, 1.28)], .085, G, line=.028)
    p.area(smooth([(-2.0, .0), (-2.9, .42), (-4.2, .55), (-5.25, .42), (-5.15, .28), (-4.0, .25), (-2.8, .0)], 70, True), skin, bevel=.2, relief=.18)
    p.area(smooth([(-2.4, -.10), (-3.6, .20), (-5.0, .32), (-4.0, -.10), (-2.9, -.32)], 40, True), mix(S, p.t.ink, .35), relief=0, hatch=0)
    low, up = even([(-5.0, .34), (-4.0, .24), (-3.0, .06)], 10), even([(-5.1, -.35), (-4.0, -.22), (-2.9, -.16)], 11)
    tooth_row(p, low, .15, pale, 1)
    p.area(smooth([(-1.9, .1), (-2.0, -.75), (-2.65, -1.05), (-3.15, -.70), (-4.3, -.58), (-5.0, -.78), (-5.40, -.55), (-5.25, -.30), (-4.0, -.18), (-2.85, -.12), (-2.4, .12)], 110, True), skin, bevel=.32, relief=.28)
    tooth_row(p, up, .16, pale, -1)
    p.ball(-2.62, -.92, .24, skin, line=.044)
    eye(p, -2.68, -.95, .14, -1)
    p.ball(-5.15, -.62, .055, p.t.ink, line=0)
    for x, y, w in ((-3.4, 1.35, 1.4), (.3, 1.55, 1.9), (3.7, 1.25, 1.2)):
        pen(p, [(x - w, y), (x - w * .2, y - .07), (x + w, y)], .050)


def umbel(p, x, y, s, turn=0.0, colour=None, n=9):
    """A papyrus head."""
    M, S, G, P = p.paints
    for i in sorted(range(n), key=lambda i: -abs(i - (n - 1) / 2)):
        a = turn + (i / (n - 1) - .5) * 2.1
        e = np.array([math.sin(a), -math.cos(a)])
        p.leaf([(x, y), (x + e[0] * s * .55, y + e[1] * s * .5), (x + e[0] * s, y + e[1] * s * .92)], .11 * s, (colour or M) if i % 2 else G, line=.028)
    for k in (-1, 0, 1):
        a = turn + k * .55
        p.leaf([(x, y + .02), (x + math.sin(a) * s * .25, y - math.cos(a) * s * .25), (x + math.sin(a) * s * .48, y - math.cos(a) * s * .46)], .11 * s, S, line=.028)


@art(-5.8, -4.6, 5.8, 1.6)
def reedboat(p):
    """A barque of bundled reeds with a striped cabin."""
    M, S, G, P = p.paints
    reed, cloth = mix(G, M, .30), mix(P, WHITE, .4)
    mast(p, -.95, -.5, -4.0, .09)
    for a in ((-3.7, -1.5), (3.6, -1.5)):
        p.stroke([(-.95, -3.95), a], .024)
    p.strap([(-2.75, -3.65), (.85, -3.65)], .065, S, line=.030)
    bellied(p, square_sail(-.95, -3.6, 1.7, 2.1, .12), cloth, .55, 0, (9, mix(M, G, .3)))
    p.strap(np.stack([np.linspace(-2.8, .9, 20), -1.55 + .05 * np.sin(np.linspace(0, 3.1, 20))], 1), .055, S, line=.030)
    top = [(-4.35, -2.5), (-4.1, -1.35), (-3.0, -.62), (-1.0, -.35), (1.0, -.35), (3.0, -.62), (4.1, -1.35), (4.35, -2.5)]
    low = [(-4.75, -2.45), (-4.65, -1.0), (-3.4, .10), (-1.2, .62), (1.2, .62), (3.4, .10), (4.65, -1.0), (4.75, -2.45)]
    T, K = hull(p, top, low, reed, 6, n=90)
    for i in range(4, 88, 7):                                    # lashings
        p.strap([T[i], (T[i] + K[i]) / 2 + [0, .02], K[i]], .055, S if i % 2 else P, line=.026)
    umbel(p, -4.55, -2.42, 1.0, -.25)
    umbel(p, 4.55, -2.42, 1.0, .25)
    p.area(rect(.95, -1.65, 2.75, -.42), cloth, bevel=.05, relief=.04)
    for i in range(3):
        for j in range(4):
            if (i + j) % 2:
                p.area(rect(1.05 + j * .40, -1.58 + i * .37, 1.05 + (j + 1) * .40, -1.58 + (i + 1) * .37), (M, S)[i % 2], relief=0, hatch=.4, line=.024)
    p.area(np.concatenate([smooth([(.75, -1.62), (1.1, -1.98), (1.85, -2.10), (2.6, -1.98), (2.95, -1.62)], 30), [(2.95, -1.55), (.75, -1.55)]]), G, bevel=.10, relief=.10)
    p.strap([(3.35, -1.95), (4.15, .85)], .050, S, line=.028)
    p.leaf([(3.85, -.15), (4.05, .45), (4.22, 1.0)], .18, S)
    eye(p, -3.72, -.60, .17, -1)
    pen(p, [(-3.98, -.82), (-3.62, -.90), (-3.30, -.66)], .05)
    sea(p, .42, -4.6, 4.8)


@art(-4, -3.2, 4.2, 1.9)
def riverhorse(p):
    """A hippopotamus with the river's flowers painted on its flank."""
    M, S, G, P = p.paints
    skin = mix(p.t.water, M, .35)
    for x in (-1.1, 1.75):
        p.strap([(x, .2), (x + .02, 1.25)], .34, mix(skin, p.t.ink, .28))
    blob(p, [(-2.0, -.9), (-1.0, -1.75), (.6, -1.95), (2.2, -1.55), (2.95, -.5), (2.75, .55), (1.4, .95), (-.6, .95), (-1.9, .45)], skin, 130, bevel=1.1, relief=.75)
    for x in (-1.65, 2.25):
        p.area(smooth([(x - .42, .2), (x - .40, 1.10), (x - .48, 1.38), (x + .42, 1.38), (x + .38, 1.05), (x + .44, .2)], 50, True), skin, bevel=.28, relief=.24)
        for k in (-.22, 0, .22):
            p.stroke([(x + k, 1.20), (x + k - .02, 1.37)], .045)
    p.strap(smooth([(2.85, -.75), (3.2, -.55), (3.15, -.05)], 16), lambda u: .10 - .05 * u, skin)
    blob(p, [(-1.35, -.2), (-1.4, -1.35), (-2.0, -1.75), (-2.7, -1.45), (-3.45, -.95), (-3.65, -.25), (-3.25, .28), (-2.4, .35), (-1.7, .25)], skin, 110, bevel=.6, relief=.45)
    for x in (-2.15, -1.65):
        p.leaf([(x, -1.62), (x + .06, -1.88), (x + .02, -2.15)], .15, skin, line=.040)
    eye(p, -2.45, -1.20, .15, -1)
    for y in (-.86, -.66):
        p.ball(-3.38 + (y + .86) * -.2, y, .07, p.t.ink, line=0)
    pen(p, [(-3.62, -.10), (-3.0, .06), (-2.2, -.12)], .055)
    for x in (-3.25, -2.75):
        p.area([(x - .08, .02), (x, .24), (x + .08, .02)], WHITE, bevel=.03, relief=.03, line=.026, hatch=0)
    dark = mix(S, p.t.ink, .25)
    for x, y, s, turn in ((.55, -.35, .85, 0), (1.85, -.55, .62, .35), (-.60, -.60, .60, -.3)):       # painted lotus on stems
        p.stroke(smooth([(x + .1, .72), (x - .06 + turn * .2, (y + .72) / 2), (x, y)], 20), .050, dark)
        for k in (-.75, -.38, 0, .38, .75):
            a = turn + k
            e = np.array([math.sin(a), -math.cos(a)]) * s
            m, o = np.array([x, y]) + e * .5, np.array([math.cos(a), math.sin(a)]) * s * .11
            p.stroke(smooth([(x, y), m + o, (x + e[0], y + e[1]), m - o, (x, y)], 26), .034, dark)
    for x, s in ((-3.2, .7), (3.3, .85)):
        for k in (-.28, 0, .30):
            p.strap(smooth([(x + k * .4, 1.45), (x + k * .8, .9), (x + k * 1.5, 1.45 - 1.15 * s)], 14), lambda u: .06 * (1 - u) + .015, M, line=.026)
    pen(p, [(-3.7, 1.52), (0, 1.46), (3.8, 1.54)], .055)


@art(-4.8, -4.6, 4.6, 1.8)
def reeds(p):
    """Papyrus standing in the marsh, and a wading bird."""
    M, S, G, P = p.paints
    pale, dark = mix(P, WHITE, .55), mix(S, p.t.ink, .45)
    for x, h, lean, s in ((-2.8, 2.4, -.35, .75), (-2.0, 3.4, -.25, .95), (-1.1, 3.9, -.05, 1.05), (-3.35, 1.5, -.25, .55), (2.9, 2.9, .30, .85), (2.2, 2.1, .10, .70)):
        q = smooth([(x, .75), (x + lean * .4, .75 - h * .5), (x + lean, .75 - h)], 30)
        p.strap(q, lambda u: .080 - .025 * u, M, line=.030)
        umbel(p, q[-1][0], q[-1][1] + .05, s, lean * .7)
    for x, k in ((-2.4, -1), (-1.5, 1), (2.5, 1), (-.6, -1), (3.0, -1)):
        p.leaf(smooth([(x, .8), (x + k * .10, .0), (x + k * .55, -.75)], 18), .13, mix(M, G, .3), line=.032)
    for x, dx in ((.95, -.05), (1.35, .12)):                     # the bird: legs, body, neck, bill
        p.strap(smooth([(x, -.5), (x + dx, .15), (x - .02, .95)], 20), .045, dark, line=.022)
        for k in (-.30, -.05, .18):
            p.stroke([(x, .93), (x + k - .05, 1.04)], .045, dark)
    for k in range(4):
        p.leaf(smooth([(1.75, -.95), (2.2, -.70 + .10 * k), (2.45 - .08 * k, -.35 + .14 * k)], 14), .14, dark, line=.030)
    blob(p, [(.35, -1.25), (.95, -1.65), (1.75, -1.25), (2.15, -.75), (1.45, -.45), (.70, -.60)], pale, 70, bevel=.45, relief=.35)
    for k in range(3):
        p.leaf(smooth([(.95 + .1 * k, -1.30 + .20 * k), (1.45 + .1 * k, -1.12 + .18 * k), (2.0, -.80 + .12 * k)], 16), .15, mix(pale, S, .12 * k), line=.032)
    neck = smooth([(.60, -1.15), (.20, -1.65), (.62, -2.25), (.30, -2.75)], 40)
    p.strap(neck, lambda u: .19 - .06 * u, dark)
    p.ball(.24, -2.82, .22, dark, line=.030)
    p.strap(smooth([(.10, -2.88), (-.35, -2.78), (-.72, -2.32)], 24), lambda u: .080 - .055 * u, dark, line=.022)
    p.ball(.18, -2.87, .055, G, line=.02)
    for y, a, b in ((.80, -3.3, -.3), (.82, 1.8, 3.4), (1.06, -2.6, 2.6), (1.30, -1.6, 1.9)):
        pen(p, [(a, y), ((a + b) / 2, y - .06), (b, y)], .050)


# --------------------------------------------------------------------------
# The steppe
# --------------------------------------------------------------------------

def tent(p, x, y, s, wall, felt_, trimc):
    """A round felt tent."""
    t = np.linspace(0, 1, 24)
    r = 1.15 * s
    side = np.stack([x + r - (r - .22 * s) * t ** 1.15, y - .78 * s - .85 * s * np.sin(t * math.pi / 2)], 1)
    roof = np.concatenate([side, (side * [-1, 1] + [2 * x, 0])[::-1]])
    box, inside = p.shape(rect(x - r * .97, y - .80 * s, x + r * .97, y))
    _, px, _ = p.window(x - r * .97, y - .80 * s, x + r * .97, y)
    p.lay(box, inside, .6 * s * np.sqrt(np.clip(1 - ((px - x) / r) ** 2, 0, 1)), wall)
    p.area(rect(x - r * .98, y - .66 * s, x + r * .98, y - .46 * s), trimc, bevel=.04, relief=.04, line=.030)
    n = 11
    for i in range(n):
        u = (i - (n - 1) / 2) / (n / 2) * r * .95
        p.area(np.array([(-.08, .08), (0, -.08), (.08, .08)]) * s + [x + u, y - .56 * s], mix(p.paints[3], WHITE, .3), relief=0, hatch=0, line=.020)
    p.area(roof, felt_, bevel=.4 * s, relief=.32 * s)
    for k in (-.62, -.25, .25, .62):
        p.stroke([(x + k * r, y - .84 * s - .0), (x + k * .35 * s, y - 1.60 * s)], .030)
    p.area(oval(.26 * s, .11 * s) + [x, y - 1.65 * s], trimc, bevel=.05, relief=.05, line=.034)
    p.area(rect(x - .24 * s, y - .74 * s, x + .24 * s, y), trimc, bevel=.05, relief=.05)
    p.stroke([(x, y - .70 * s), (x, y - .04)], .030)
    for k in (-1, 1):
        c = curl(x + k * .12 * s, y - .42 * s, .08 * s, .02 * s, math.pi / 2, k * 1.1, 16)
        p.stroke(c, .024)


@art(-5, -3.8, 5, 1.3)
def camp(p):
    """Felt tents, smoke and a horse-tail standard."""
    M, S, G, P = p.paints
    felt_ = mix(P, WHITE, .35)
    for x0, y0, way in ((-1.0, -1.95, 1), (2.75, -1.5, -1)):
        q = np.concatenate([smooth([(x0, y0), (x0 + way * .25, y0 - .5), (x0 - way * .05, y0 - 1.0)], 24), curl(x0 + way * .22, y0 - 1.12, .30, .07, math.pi * (1 if way > 0 else 0), way * 1.25, 34)])
        p.strap(q, lambda u: .05 + .06 * u, mix(P, S, .25), line=.028)
    tent(p, 2.75, .10, .95, mix(P, M, .3), felt_, M)
    tent(p, -3.2, .25, .85, mix(P, S, .3), mix(P, G, .3), S)
    tent(p, -.95, .55, 1.42, mix(P, M, .22), felt_, M)
    p.strap([(1.05, .70), (1.05, -2.95)], .050, mix(S, G, .5), line=.028)
    p.ball(1.05, -3.05, .15, G, line=.030)
    for k in (-1, 1):                                            # horns on the standard
        p.strap(curl(1.05 + k * .25, -2.78, .24, .06, math.pi if k > 0 else 0, k * .9, 24), lambda u: .06 - .03 * u, G, line=.026)
    for k in np.linspace(-1, 1, 7):
        p.strap(smooth([(1.05, -2.55), (1.05 + k * .16, -2.1), (1.05 + k * .24 + .08, -1.55)], 14), lambda u: .05 * (1 - u) + .012, (M, S)[int(abs(k * 3)) % 2], line=.022)
    p.ball(1.05, -2.58, .13, M, line=.030)
    for x, y, w in ((-3.4, .52, 1.2), (.6, .86, 1.9), (3.5, .40, 1.1)):
        pen(p, [(x - w, y), (x, y - .05), (x + w, y + .02)], .055)
    for x, y in ((-2.1, .75), (2.2, .72), (3.9, .62), (-4.2, .70)):
        for k in (-.16, 0, .17):
            p.stroke([(x + k * .4, y), (x + k, y - .28)], [.045, .015])


@art(-4.4, -3.6, 4.6, 2)
def stag(p):
    """The flying stag of the gold-workers, its antlers rolling along its back."""
    M, S, G, P = p.paints
    skin, horn = mix(M, G, .22), mix(G, P, .15)
    beam = smooth([(-2.35, -1.55), (-1.4, -1.95), (.2, -1.75), (1.9, -1.55), (3.1, -1.35)], 60)
    for i, u in enumerate((.12, .30, .48, .66, .84)):            # one S-shaped tine after another
        a = beam[int(u * (len(beam) - 1))]
        r = .47 - .045 * i
        c = curl(a[0] + r * .45, a[1] - r * 1.35, r, r * .18, math.pi * .95, 1.35, 46)
        p.strap(np.concatenate([[a], c]), lambda k, r=r: r * (.30 - .16 * k), horn, line=.036)
    a = np.array([-2.5, -1.6])
    p.strap(np.concatenate([[a], curl(-2.95, -2.25, .40, .08, .9, -1.25, 40)]), lambda k: .12 - .06 * k, horn, line=.036)
    p.strap(beam, lambda u: .15 - .08 * u, horn, line=.040)
    for pts in ([(1.9, .1), (2.6, .75), (1.5, 1.05), (.35, 1.10)], [(-1.2, .3), (-1.55, .95), (-.5, 1.25), (.55, 1.32)]):   # legs folded under
        q = smooth(pts, 40)
        p.strap(q, lambda u: .33 - .20 * u, skin)
        p.area(move([(-.05, -.13), (.42, -.10), (.50, .10), (-.05, .13)], q[-1][0], q[-1][1]) if pts[0][0] < 0 else move([(-.05, -.13), (.42, -.10), (.50, .10), (-.05, .13)], q[-1][0], q[-1][1], 1, -1), S, bevel=.06, relief=.06, line=.036)
    blob(p, [(-1.7, -.55), (-.7, -.75), (.8, -.62), (2.0, -.95), (2.75, -.35), (2.45, .45), (1.4, .55), (.1, .40), (-1.0, .75), (-1.75, .35)], skin, 130, bevel=.65, relief=.5)
    p.leaf(smooth([(2.6, -.6), (3.0, -.95), (3.05, -1.25)], 12), .14, skin)
    p.area(smooth([(-1.0, -.55), (-1.75, -1.0), (-2.15, -1.62), (-2.6, -1.72), (-3.15, -1.45), (-3.85, -1.10), (-3.92, -.85), (-3.55, -.75), (-2.85, -.90), (-2.45, -.55), (-2.0, .25), (-1.3, .65)], 120, True), skin, bevel=.36, relief=.3)
    p.leaf(smooth([(-2.05, -1.42), (-1.55, -1.45), (-1.15, -1.15)], 14), .16, S, line=.036)
    eye(p, -2.85, -1.32, .12, -1)
    p.ball(-3.75, -1.0, .045, p.t.ink, line=0)
    pen(p, [(-3.85, -.86), (-3.45, -.90), (-3.15, -1.02)], .040)
    for x, y, r, k, c in ((1.95, -.2, .52, 1, G), (-.62, .05, .44, -1, G)):             # shoulder and haunch are spirals
        p.strap(curl(x, y, r, r * .15, math.pi / 2, k * 1.5, 54), lambda u, r=r: r * (.17 - .08 * u), c, line=.028)
    for k in range(4):
        pen(p, [(.25 + .26 * k, -.50), (.15 + .26 * k, -.10), (.28 + .26 * k, .26)], .040)


@art(-5, -3, 5, 2.6)
def ashcloud(p):
    """A rolling cloud of dust and ash, drawn with rams' horns."""
    M, S, G, P = p.paints
    pale, dun = mix(P, WHITE, .2), mix(P, S, .35)
    scrollcloud(p, [(-2.2, -1.1, .85, 1), (-.7, -1.6, 1.0, -1), (.95, -1.4, .95, 1), (2.4, -.85, .80, -1)], dun, [([(2.0, -.3), (3.6, -.55), (4.7, -.25)], .30)])
    scrollcloud(p, [(-3.1, -.25, .70, -1), (-1.75, -.10, .80, 1), (-.2, -.15, .85, -1), (1.35, -.05, .80, 1), (2.75, .10, .60, -1)], pale, [([(-2.5, .3), (-3.8, .65), (-4.8, .40)], .28), ([(2.0, .45), (3.5, .75), (4.6, .55)], .22)])
    for i in range(26):                                          # it falls slantwise
        x, y = p.rng.uniform(-3.3, 3.2), p.rng.uniform(.95, 2.0)
        if i % 3:
            pen(p, [(x, y), (x - .10, y + .18), (x - .24, y + .36)], .045, 8)
        else:
            p.ball(x, y, p.rng.uniform(.045, .085), M, line=.024)


@art(-4.8, -5.8, 4.8, 1.2)
def firemount(p):
    """A mountain that burns."""
    M, S, G, P = p.paints
    stone, smoke = mix(mix(P, S, .45), p.t.ink, .10), mix(P, S, .30)
    scrollcloud(p, [(.15, -3.15, .42, 1), (-.25, -3.65, .52, -1), (.55, -3.85, .55, 1), (-.45, -4.45, .62, 1), (.55, -4.65, .66, -1), (1.45, -4.35, .52, 1), (2.2, -4.55, .42, -1)], smoke, [([(1.4, -4.4), (2.8, -4.35), (4.2, -4.75)], .30)])
    for a, h in ((-.55, .75), (-.15, 1.05), (.25, .85), (.65, .6)):                      # flames at the lip
        p.strap(smooth([(a * .55, -2.35), (a * .85 - .06, -2.45 - h * .4), (a * .75 + .10, -2.45 - h * .7), (a * .75, -2.45 - h * 1.1)], 24), lambda u: .02 + .17 * np.sin(np.clip(u, 0, 1) ** .6 * math.pi), (M, G)[int(a * 10) % 2], line=.036, hatch=.4)
    t = np.linspace(0, 1, 16)
    rough = p.rng.uniform(-.05, .05, (2, 16))
    left = np.stack([-.62 - 3.4 * t ** 1.35 + rough[0], -2.35 + 2.85 * t], 1)
    right = np.stack([.62 + 3.4 * t ** 1.35 + rough[1], -2.40 + 2.90 * t], 1)
    lip = smooth([(-.62, -2.35), (-.3, -2.20), (.1, -2.32), (.62, -2.40)], 14)
    p.area(np.concatenate([left[::-1], lip, right]), stone, bevel=.14, relief=.08, line=.056)
    p.area(np.concatenate([[(.35, -2.35), (.55, -1.2), (.35, -.4), (.95, .5)], right[::-1]]), mix(stone, p.t.ink, .2), relief=0, line=0, shade=.28, angle=.45)
    fire = mix(M, G, .45)
    for pts, w in (([(-.05, -2.28), (-.25, -1.5), (.15, -.75), (-.15, .45)], .17), ([(-.20, -1.45), (-.95, -.75), (-1.15, .10), (-1.75, .48)], .12), ([(.08, -.9), (.95, -.35), (1.35, .48)], .11), ([(.3, -2.3), (.75, -1.55), (1.45, -.95), (1.7, -.35)], .09)):
        q = smooth(pts, 40)
        p.strap(q, lambda u, w=w: w * (.75 + .30 * np.sin(u * 13) ** 2), fire, line=.040, hatch=.5)
        p.stroke(q[2:-2], tapered(len(q) - 4, w * .55), G)
    for x, y in ((-1.4, -.9), (-2.3, .05), (1.9, -.5), (2.7, .15), (-2.9, .3), (-.65, -1.6)):
        pen(p, [(x, y), (x * 1.10, y + .28), (x * 1.24, y + .45)], .044)
    for i in range(12):
        a, r = p.rng.uniform(-2.6, -.5), p.rng.uniform(.7, 1.6)
        p.ball(r * math.cos(a), -2.3 + r * math.sin(a), p.rng.uniform(.03, .07), M, line=.024)
    for x, w in ((-3.4, 1.1), (3.4, 1.1), (0, 1.5)):
        pen(p, [(x - w, .72), (x, .66), (x + w, .74)], .050)


# --------------------------------------------------------------------------
# The old kingdoms of the west
# --------------------------------------------------------------------------

@art(-4.8, -5, 5, 1.5)
def cog(p):
    """A cog with a castle at each end."""
    M, S, G, P = p.paints
    wood, cloth = mix(G, S, .45), mix(P, WHITE, .4)
    for x in (-3.4, 3.2):
        p.stroke([(0, -4.25), (x, -1.9)], .026)
    mast(p, 0, -.7, -4.25, .13)
    p.area([(-.42, -4.55), (.42, -4.55), (.30, -4.1), (-.30, -4.1)], wood, bevel=.07, relief=.08)
    flag(p, 0, -4.72, 1.5, M, 1, .17)
    p.strap([(-1.95, -3.75), (1.95, -3.75)], .08, wood)
    bellied(p, square_sail(0, -3.7, 1.75, 2.45, .30, .10), cloth, .7, 0, (2, M))
    q = np.linspace(0, 1, 20)
    side = np.stack([.52 * (1 - q ** 2.6), -.55 + 1.2 * q], 1)
    out = np.concatenate([[(-.52, -.55)], side, side[::-1] * [-1, 1]]) + [.05, -2.6]
    p.area(out, G, bevel=.09, relief=.09)
    p.device(.05, -2.68, .36, mix(M, p.t.ink, .3))
    for x0, x1, y in ((-3.95, -2.2, -1.55), (1.95, 3.95, -1.80)):                        # the castles
        p.area(rect(x0 + .15, y, x1 - .15, y + .85), mix(wood, P, .15), bevel=.05, relief=.05)
        for x in np.linspace(x0 + .35, x1 - .35, 5):
            p.stroke([(x, y + .05), (x, y + .80)], .028)
        for x in np.linspace(x0 + .17, x1 - .17, 5):
            p.area(rect(x - .15, y - .36, x + .15, y + .02), wood, bevel=.04, relief=.05, line=.038)
        p.area(rect(x0, y - .06, x1, y + .10), M, bevel=.05, relief=.06, line=.038)
    hull(p, [(-4.05, -1.25), (-2.9, -.88), (-1.2, -.68), (1.2, -.68), (2.9, -.90), (4.0, -1.45)], [(-3.0, .2), (-1.4, .75), (1.4, .75), (3.0, .2)], wood, 5, nails=True)
    for i, x in enumerate(np.linspace(-1.75, 1.6, 6)):           # shields hung out
        sh = np.concatenate([[(-.21, -.24)], np.stack([.21 * (1 - q ** 2.6), -.24 + .56 * q], 1), (np.stack([.21 * (1 - q ** 2.6), -.24 + .56 * q], 1) * [-1, 1])[::-1]])
        p.area(sh + [x, -.58], (M, G, S)[i % 3], bevel=.06, relief=.06, line=.036)
    sea(p, .30, -4.2, 4.4, foam=((-3.0, 1.1),))


@art(-4.6, -4.8, 4.6, 1.5)
def keep(p):
    """A castle on its hill, for land with nothing on it."""
    M, S, G, P = p.paints
    stone, green = mix(P, WHITE, .15), mix(S, (108, 122, 70), .55)
    hill = smooth([(-4.2, .85), (-3.0, .35), (-1.8, -.45), (-.4, -.80), (1.2, -.70), (2.5, -.05), (4.2, .85)], 60)
    def tower(x, w, y0, y1, roof):
        box, inside = p.shape(rect(x - w, y1, x + w, y0))
        _, px, _ = p.window(x - w, y1, x + w, y0)
        p.lay(box, inside, .75 * w * np.sqrt(np.clip(1 - ((px - x) / w) ** 2, 0, 1)), stone, angle=.05, gap=.10)
        for i, y in enumerate(np.arange(y1 + .25, y0, .30)):
            for k in np.arange(-w + .15 + .14 * (i % 2), w - .12, .30):
                p.stroke([(x + k, y), (x + k + .13, y)], .020)
        p.stroke([(x, (y0 + y1) / 2 - .16), (x, (y0 + y1) / 2 + .14)], .085)
        if roof:
            p.area([(x - w - .12, y1 + .04), (x + .02, y1 - 1.9 * w), (x + w + .12, y1 + .04)], M, bevel=.22, relief=.2)
            p.stroke([(x + .02, y1 - 1.9 * w), (x + .02, y1 - 1.9 * w - .55)], .034)
            flag(p, x + .02, y1 - 1.9 * w - .48, .55, G, 1, .12)
        else:
            for k in np.linspace(-w, w, 4):
                p.area(rect(x + k - .10, y1 - .28, x + k + .10, y1 + .02), stone, bevel=.04, relief=.04, line=.036)
            p.area(rect(x - w - .12, y1 - .02, x + w + .12, y1 + .14), stone, bevel=.05, relief=.06, line=.038)
    tower(.15, .62, -.3, -3.0, False)
    p.stroke([(.15, -3.2), (.15, -4.2)], .040)
    flag(p, .15, -4.05, .95, M, 1, .17)
    tower(-1.75, .40, .1, -2.0, True)
    tower(1.95, .42, .1, -1.85, True)
    for x in np.linspace(-1.3, 1.5, 8):
        p.area(rect(x - .12, -1.52, x + .12, -1.22), stone, bevel=.04, relief=.04, line=.034)
    p.area(rect(-1.42, -1.26, 1.60, .1), stone, bevel=.05, relief=.04, hatch=.6)
    for i, y in enumerate(np.arange(-1.02, -.3, .24)):
        for x in np.arange(-1.25 + .22 * (i % 2), 1.45, .46):
            p.stroke([(x, y), (x + .22, y)], .020)
    t = np.linspace(math.pi, TAU, 16)
    p.area(np.concatenate([np.stack([.12 + .34 * np.cos(t), -.92 + .34 * np.sin(t)], 1), [(.46, .1), (-.22, .1)]]), mix(M, p.t.ink, .55), relief=0, hatch=0)
    for k in (-.18, 0, .18):
        p.stroke([(.12 + k, -1.2), (.12 + k, -.4)], .024, mix(G, P, .2))
    tower(-.62, .30, .1, -1.55, False)
    tower(.86, .30, .1, -1.55, False)
    p.area(np.concatenate([hill, [(4.0, 1.05), (2, 1.12), (-2, 1.10), (-4.0, 1.05)]]), green, bevel=.35, relief=.24)
    q = np.linspace(0, 1, 30)
    road = np.stack([.12 + .9 * np.sin(q * 5.2) * q, -.72 + 1.72 * q], 1)
    p.strap(road, lambda u: .10 + .12 * u, mix(P, G, .3), round_=0, line=.030, hatch=0)
    for x, y, s in ((-3.2, .75, .85), (-2.55, .55, .75), (-2.1, .85, .7), (2.7, .60, .8), (3.3, .80, .7), (2.2, .85, .65)):
        tree(p, x, y, s, mix(green, p.t.ink, .15))


# --------------------------------------------------------------------------
# Norse
# --------------------------------------------------------------------------

@art(-5.4, -5, 5.4, 1.5)
def longship(p):
    """A dragon ship under a chequered sail, as on the picture stones of Gotland."""
    M, S, G, P = p.paints
    wood, cloth = mix(S, G, .50), mix(P, WHITE, .25)
    for x in (-3.5, 3.5):
        p.stroke([(0, -4.35), (x, -1.2)], .026)
    mast(p, 0, -.5, -4.35, .11)
    p.area(move([(-.30, 0), (.42, -.10), (.55, -.42), (.20, -.30), (-.30, -.32)], 0, -4.32), G, bevel=.05, relief=.05, line=.036)      # the vane
    p.strap([(-2.35, -3.95), (2.35, -3.95)], .085, wood)
    sail = square_sail(0, -3.9, 2.15, 2.35, .20)
    box, inside = bellied(p, sail, cloth, .65)
    _, x, y = p.window(*sail.min(0), *sail.max(0))
    u, v = (x + y * .95) / .62, (x - y * .95) / .62
    tint(p, box, ((np.floor(u) + np.floor(v)) % 2 == 0) & (inside > .10), cloth, M)
    for c in (u, v):
        ink_on(p, box, (np.abs(c - np.round(c)) < .035) * (inside > .02) * .8)
    p.lines(sail, .10, width=.030)
    for i, x in enumerate(np.linspace(-1.9, 1.9, 7)):            # sheets braided under the sail
        p.stroke([(x, -1.62), (x + .28, -1.15), (x * .8, -.55)], .028)
        p.stroke([(x, -1.62), (x - .28, -1.15), (x * .8, -.55)], .028)
        p.ball(x + .0, -1.15, .06, G, line=.024) if i % 2 else None
    oars(p, np.linspace(-2.6, 2.4, 9), -.18, -.38, 1.0)
    stem = smooth([(-2.9, -.05), (-3.95, -.55), (-4.15, -1.5), (-3.95, -2.25)], 40)
    p.strap(stem, lambda u: .30 - .12 * u, wood)
    beast(p, -4.22, -2.45, .72, -1, M, G, .05)
    stern = np.concatenate([smooth([(2.9, -.05), (3.95, -.55), (4.2, -1.5), (3.95, -2.3)], 40), curl(3.62, -2.32, .34, .08, 0, -1.35, 36)])
    p.strap(stern, lambda u: .30 - .20 * u, wood)
    hull(p, [(-3.75, -.95), (-2.4, -.62), (0, -.50), (2.4, -.62), (3.75, -.95)], [(-3.55, .05), (-1.8, .55), (0, .62), (1.8, .55), (3.55, .05)], wood, 4, nails=True)
    for i, x in enumerate(np.linspace(-2.65, 2.65, 10)):
        y = -.58 - .022 * x * x
        c = (M, mix(P, G, .25), S)[i % 3]
        p.ball(x, y, .32, c, line=.044, hatch=.6)
        for a in (0, 1, 2):
            p.stroke([(x + .11 * math.cos(a * 2.1), y + .11 * math.sin(a * 2.1)), (x + .29 * math.cos(a * 2.1), y + .29 * math.sin(a * 2.1))], .030)
        p.ball(x, y, .10, G, line=.028)
    sea(p, .38, -4.6, 4.7, foam=((-3.6, 1.0),))


@art(-6.2, -2.8, 6.2, 2.8)
def knotserpent(p):
    """The serpent that lies round the world, tied up in itself."""
    M, S, G, P = p.paints
    t = np.linspace(-.55 * math.pi, 6.55 * math.pi, 420)
    q = np.stack([(t - 3 * math.pi) * .375 - 1.45 * np.sin(t), -1.45 * np.cos(t)], 1)
    thin = np.stack([(t - 3 * math.pi) * .36, .78 * np.sin(t * 1.0 + .4)], 1)
    p.strap(thin[40:-40], lambda u: .02 + .09 * np.clip(np.sin(u * math.pi), 0, 1) ** .4, G, line=.034)
    half = lambda u: .30 - .17 * u
    knotted(p, q, half, M, line=.050)
    box, u, d, _ = p.along(q, .4)
    ink_on(p, box, 0 * d)
    for i in range(14, 400, 9):                                  # beads down its back, where it is on top
        w = float(half(i / 419))
        n = normals(q)[i]
        c = q[i]
        near = np.hypot(*(q - c).T)
        others = near[np.abs(np.arange(len(q)) - i) > 25].min()
        if others > w + .36:
            p.ball(c[0], c[1], w * .30, mix(P, G, .3), line=.024)
    h = q[0]
    beast(p, h[0] - .55, h[1] + .10, .92, -1, M, G, .10)
    e = q[-1]
    p.leaf(smooth([e, e + [.35, .25], e + [.80, .10]], 14), .18, G, 2)
    for k, (x, y, r, w) in enumerate(((-4.3, 1.9, .30, 1), (4.3, -1.8, .30, -1), (4.4, 1.8, .24, 1))):
        p.strap(curl(x, y, r, r * .18, 0, w * 1.4, 36), lambda u, r=r: r * (.24 - .12 * u), S, line=.028)


@art(-5, -4, 5, 1.2)
def firs(p):
    """Snowy fells with fir woods below."""
    M, S, G, P = p.paints
    snow, stone, fir = mix(P, WHITE, .7), mix(P, S, .45), mix(S, (78, 98, 72), .55)
    for x, w, h in ((-1.6, 1.45, 2.6), (1.9, 1.5, 2.9), (.1, 1.65, 3.4), (-3.2, 1.25, 1.7), (3.5, 1.2, 1.75)):
        peak(p, x, .1, w, h, stone, snow)
    for x, y, s in sorted([(-4.2, .55, .9), (-3.6, .75, 1.1), (-2.9, .5, .85), (-2.3, .8, 1.15), (-1.5, .55, .9), (-.8, .85, 1.2), (0, .6, .95), (.7, .85, 1.1), (1.5, .55, .9), (2.2, .8, 1.15), (3.0, .55, .95), (3.7, .8, 1.1), (4.3, .55, .8)], key=lambda q: q[1]):
        tree(p, x, y, s, fir, "fir")
    for x in (-3.2, 0, 3.1):
        pen(p, [(x - 1.1, .95), (x, .90), (x + 1.1, .97)], .045)


@art(-4.6, -3.4, 4.8, 1.8)
def rosmarus(p):
    """The great tusked walrus of the ice."""
    M, S, G, P = p.paints
    skin, ivory, ice = mix(M, P, .10), mix(P, WHITE, .6), mix(mix(P, WHITE, .5), p.t.water, .30)
    p.area([(-3.6, .75), (-2.9, .35), (-1.0, .55), (.8, .30), (2.6, .45), (4.0, .35), (4.4, .95), (3.0, 1.35), (.6, 1.22), (-1.6, 1.42), (-3.3, 1.20)], ice, bevel=.20, relief=.18)
    for a, b in (((-2.4, .75), (-1.9, 1.2)), ((1.4, .7), (1.1, 1.1)), ((3.0, .75), (3.2, 1.15))):
        p.stroke([a, b], .034)
    for k, a in enumerate((.15, -.35)):                          # hind flippers
        p.leaf(smooth([(3.0, .1), (3.6, .1 + .3 * math.sin(a)), (4.25, .05 + .9 * math.sin(a))], 16), .30, mix(skin, S, .3), 3)
    blob(p, [(-2.3, -.8), (-1.7, -1.9), (-.8, -2.1), (.6, -1.55), (2.0, -.80), (3.2, -.10), (3.1, .40), (1.6, .62), (-.6, .62), (-1.9, .35)], skin, 130, bevel=.95, relief=.7)
    for k in range(4):                                           # folds
        pen(p, [(-1.05 + .42 * k, -1.95 + .27 * k), (-.62 + .42 * k, -1.1 + .22 * k), (-.9 + .42 * k, -.1 + .10 * k)], .055)
    p.leaf(smooth([(-1.0, -.1), (-1.35, .45), (-2.0, .72)], 18), .36, skin, 3, line=.05)
    p.area(smooth([(-1.6, -1.25), (-1.75, -2.25), (-2.45, -2.70), (-3.2, -2.35), (-3.60, -1.70), (-3.2, -1.2), (-2.4, -.95)], 90, True), skin, bevel=.45, relief=.36)
    for x in (-3.15, -2.60):
        p.strap(smooth([(x, -1.4), (x - .05, -.5), (x + .22, .30)], 26), lambda u: .15 * np.clip(1 - u, 0, 1) ** .6 + .015, ivory)
    for x, y in ((-3.30, -1.55), (-2.72, -1.50)):
        p.ball(x, y, .36, mix(skin, P, .30), ry=.31)
        for k in range(5):
            a = .35 + .42 * k if x > -3 else 1.2 + .42 * k
            p.stroke([(x + .16 * math.cos(a), y + .12 * math.sin(a)), (x + .55 * math.cos(a), y + .48 * math.sin(a))], [.035, .012])
            p.ball(x + .16 * math.cos(a), y + .12 * math.sin(a), .024, p.t.ink, line=0)
    p.ball(-3.05, -1.85, .12, mix(S, p.t.ink, .4), ry=.08, line=.026)
    eye(p, -2.72, -2.08, .12, -1)
    pen(p, [(-3.0, -2.25), (-2.70, -2.34), (-2.40, -2.15)], .06)
    sea(p, 1.05, -4.2, 4.6, 2)


# --------------------------------------------------------------------------
# Celts and Picts
# --------------------------------------------------------------------------

@art(-4.6, -3, 4.6, 2.6)
def symbolbeast(p):
    """The swimming beast of the carved stones, with scrolls for feet."""
    M, S, G, P = p.paints
    cream = mix(P, WHITE, .2)
    def limb(pts, r, way, w, turn):
        q = smooth(pts, 40)
        c = curl(q[-1][0] + r * math.cos(turn), q[-1][1] + r * math.sin(turn), r, r * .16, turn + math.pi, way * 1.6, 50)
        p.strap(np.concatenate([q, c[1:]]), lambda u: w * (1 - .70 * u), M, line=.048)
    limb([(-1.1, -.55), (-1.25, .6), (-.95, 1.35)], .36, -1, .30, .2)
    limb([(1.45, -.60), (1.80, .55), (2.2, 1.30)], .38, -1, .32, .2)
    limb([(1.7, -.80), (3.0, -.35), (3.45, .35)], .34, -1, .26, .2)
    body = smooth([(2.75, -.70), (1.2, -1.05), (-.3, -1.0), (-1.55, -.95), (-2.35, -1.15), (-2.95, -.75), (-3.15, .10), (-3.35, .95)], 120)
    half = lambda u: .10 + .06 * u + .74 * np.exp(-((u - .30) / .20) ** 2) + .18 * np.exp(-((u - .72) / .10) ** 2)
    crest = np.concatenate([smooth([(-2.45, -1.45), (-1.7, -2.15), (-.4, -2.10), (.6, -1.95)], 50), curl(.62, -2.25, .30, .06, math.pi / 2, -1.35, 40)[1:]])
    p.strap(crest, lambda u: .20 - .12 * u, G, line=.044)
    p.strap(body, half, M, line=.056)
    box, u, d, _ = p.along(body, 1.0)                            # a line inside the outline, as the carvers cut it
    ink_on(p, box, np.clip((.018 - np.abs(np.abs(d) - half(u) + .13)) * p.q + .5, 0, 1) * (u > .06) * (u < .97))
    triskele(p, .95, -.95, .56, cream, G)
    for x, y, r, k in ((-.35, -.98, .38, 1), (1.85, -.86, .22, -1), (-1.3, -.95, .28, -1)):
        p.strap(curl(x, y, r, r * .16, 0, k * 1.6, 44), lambda v, r=r: r * (.19 - .08 * v), cream, line=.026)
    p.strap(curl(3.05, -1.10, .36, .06, math.pi * .75, 1.4, 40), lambda u: .12 - .07 * u, M, line=.040)      # tail
    eye(p, -2.68, -.98, .15, -1)
    pen(p, [(-3.28, .92), (-3.05, .35), (-2.88, -.25)], .045)
    for x, y, w in ((-2.0, 2.2, 1.3), (1.2, 2.35, 1.5), (3.4, 1.75, .8)):
        pen(p, [(x - w, y), (x - w * .3, y - .10), (x + w * .3, y + .06), (x + w, y - .04)], .050)


@art(-4.6, -4.6, 4.6, 1.5)
def currach(p):
    """A boat of hides stretched over withies."""
    M, S, G, P = p.paints
    hide_, wood, cloth = mix(S, G, .35), mix(G, S, .30), mix(P, WHITE, .15)
    mast(p, .1, -.4, -3.75, .10)
    for x in (-3.2, 3.1):
        p.stroke([(.1, -3.7), (x, -.95)], .026)
    p.strap([(-1.7, -3.35), (1.9, -3.35)], .065, wood, line=.030)
    sail = square_sail(.1, -3.3, 1.6, 2.15, .22)
    bellied(p, sail, cloth, .65, 4)
    triskele(p, .1, -2.30, .78, M, G)
    for x, c, d in ((-1.95, M, S), (1.95, S, M)):                # someone fore and aft, hooded and bearded
        p.strap(smooth([(x + .06, -.35), (x + .12, -.95), (x, -1.30)], 16), lambda u: .38 - .10 * u, c, line=.040)
        p.strap(smooth([(x - .02, -1.10), (x - .22, -.82), (x + .28, -.70)], 14), .09, mix(c, p.t.ink, .15), line=.030)
        p.area(smooth([(x + .30, -1.18), (x + .36, -1.62), (x + .22, -1.98), (x - .06, -1.98), (x - .24, -1.80), (x - .12, -1.25)], 40, True), d, bevel=.14, relief=.13, line=.040)
        p.ball(x - .12, -1.58, .20, mix(P, (196, 128, 92), .45), line=.034)
        p.area(smooth([(x - .32, -1.54), (x - .36, -1.22), (x - .14, -1.12), (x + .04, -1.38), (x - .08, -1.46)], 26, True), mix(G, S, .6), bevel=.06, relief=.05, line=.030)
        p.ball(x - .20, -1.63, .030, p.t.ink, line=0)
    p.strap([(-1.45, -1.25), (-2.55, 1.0)], .045, wood, line=.026)
    p.leaf([(-2.15, .15), (-2.35, .6), (-2.60, 1.1)], .16, wood)
    T, K = hull(p, [(-3.55, -1.45), (-2.8, -.80), (-1.0, -.45), (1.0, -.45), (2.8, -.75), (3.45, -1.25)], [(-3.3, -.2), (-2.0, .60), (0, .85), (2.0, .60), (3.25, -.1)], hide_, 1)
    p.strap(T, .095, wood)
    for i in range(6, 66, 8):                                    # ribs showing through the hide
        q = np.linspace(.12, .98, 12)[:, None]
        p.stroke(T[i] * (1 - q) + K[i] * q + np.concatenate([.10 * np.sin(q * math.pi) * (1 if i > 35 else -1), 0 * q], 1), .034)
    for k in (.36, .68):
        line = T * (1 - k) + K * k
        for a, b in zip(line[2:-3:3], line[3:-2:3]):             # seams
            p.stroke([a, b], .040, mix(P, G, .2))
    for i in range(4, 68, 4):
        p.stroke([T[i] + [-.05, -.10], T[i] + [.05, .14]], .036, mix(P, G, .2))
    sea(p, .42, -4.0, 4.0, foam=((-3.0, .9),))


@art(-4.8, -3.2, 4.8, 1.4)
def stones(p):
    """A ring of standing stones cut with spirals."""
    M, S, G, P = p.paints
    grey, turf = mix(P, S, .22), mix(M, P, .25)
    p.area(oval(4.3, .78) + [0, .35], turf, bevel=.30, relief=.16, line=.044, hatch=.7)
    p.stroke(np.concatenate([oval(2.6, .38), oval(2.6, .38)[:1]]) + [0, .28], .026)
    def menhir(x, y, w, h, lean, mark):
        q = smooth([(x - w, y), (x - w * .95 + lean * .4, y - h * .6), (x - w * .55 + lean, y - h * .97), (x + w * .25 + lean, y - h * 1.03), (x + w * .85 + lean * .7, y - h * .72), (x + w, y)], 44)
        p.area(np.concatenate([q, [(x + w * .5, y + .10), (x - w * .6, y + .09)]]), mix(grey, WHITE, .1 * (h > 1.5)), bevel=.24, relief=.20, line=.054)
        for k in range(3):
            a = p.rng.uniform(-.6, .5)
            pen(p, [(x + a * w, y - h * (.2 + .2 * k)), (x + (a + .18) * w, y - h * (.24 + .2 * k))], .030, 8)
        if mark:
            c = (x + lean * .6, y - h * .58)
            if mark == 3:
                triskele(p, *c, w * .78, M, G)
            else:
                p.strap(curl(*c, w * .55, w * .10, 0, mark * 1.7, 44), lambda u, w=w: w * (.10 - .04 * u), M, line=.024)
        for k in np.linspace(-w * 1.1, w * 1.1, 6):
            p.stroke([(x + k, y + .10), (x + k * 1.12, y - .16)], [.044, .014])
    for a in ((-1.5, -.18, .28, 1.0, .05, 0), (-.5, -.28, .26, .95, -.04, 0), (.55, -.28, .28, 1.05, .05, 0), (1.55, -.18, .28, .95, -.05, 0), (-2.55, -.02, .36, 1.45, .08, 0), (2.6, -.02, .36, 1.40, -.08, 0),
              (-3.35, .32, .46, 1.95, .10, -1), (3.4, .32, .48, 1.85, -.12, 1), (-2.05, .72, .52, 2.35, -.10, 1), (2.0, .72, .54, 2.25, .10, -1), (0, .92, .74, 2.95, .06, 3)):
        menhir(*a)


@art(-4.4, -2.6, 4.4, 2.2)
def salmon(p):
    """The wise fish, leaping."""
    M, S, G, P = p.paints
    cream = mix(P, WHITE, .2)
    body = smooth([(-3.3, .15), (-2.1, -.75), (-.3, -1.05), (1.4, -.55), (2.5, .55)], 100)
    half = lambda u: .10 + .78 * np.sin(np.clip(u, 0, 1) ** .75 * math.pi * .92 + .15) ** .9
    for pts, w in (([(-.7, -1.7), (.05, -2.25), (.75, -2.05)], .28), ([(1.35, -1.05), (1.8, -1.35), (2.1, -1.1)], .14), ([(-1.2, -.45), (-.95, .55), (-.35, 1.0)], .22), ([(.8, -.35), (1.1, .60), (1.6, .95)], .18)):
        p.leaf(smooth(pts, 18), w, S, 3, line=.044)
    fluke(p, body[-1], .85, 1.15, S)
    p.strap(body, half, M, line=.056)
    scales(p, body, half, .34, .34, .95)
    box, u, d, _ = p.along(body, 1.0)
    ink_on(p, box, np.clip((.018 - np.abs(np.abs(d) - half(u) + .11)) * p.q + .5, 0, 1) * (u > .05) * (u < .97))
    p.strap(curl(-1.72, -.72, .44, .07, -1.0, 1.7, 48), lambda u: .080 - .035 * u, cream, line=.026)       # gill
    eye(p, -2.58, -.42, .15, -1)
    pen(p, [(-3.28, .20), (-2.85, .10), (-2.5, .18)], .055)
    p.strap(smooth([(-3.2, .22), (-3.4, .12), (-3.5, -.08)], 12), lambda u: .07 * (1 - u) + .015, M, line=.030)
    for x, y, r, k in ((-2.9, 1.45, .34, 1), (-2.1, 1.60, .28, -1), (2.3, 1.75, .30, -1), (3.1, 1.60, .34, 1)):       # it breaks the water in coils
        p.strap(np.concatenate([curl(x, y, r, r * .16, math.pi / 2, k * 1.5, 40)]), lambda u, r=r: r * (.20 - .10 * u), cream, line=.028)
    for x, y, w in ((-2.5, 1.95, 1.3), (.2, 1.75, 1.2), (2.7, 2.0, 1.2)):
        pen(p, [(x - w, y), (x - w * .3, y - .08), (x + w * .3, y + .05), (x + w, y - .03)], .050)


# --------------------------------------------------------------------------
# Moorish Spain, Arabia and Persia
# --------------------------------------------------------------------------

@art(-5.4, -5.4, 5.4, 1.5)
def dhow(p):
    """A sewn ship with a raking stem and a great slanting sail."""
    M, S, G, P = p.paints
    wood, cloth = mix(G, S, .45), mix(P, WHITE, .45)
    mast(p, -.6, -.6, -4.05, .12, -.25)
    mast(p, 2.5, -.9, -3.0, .09, -.15)
    p.stroke([(-.85, -4.0), (-4.3, -1.15)], .026)
    lateen(p, 2.75, -1.25, 2.3, 2.2, cloth, stripes=(6, S))
    lateen(p, -.55, -1.0, 4.5, 3.9, cloth, seams=9)
    p.area(star8(.35, -2.35, .58, .72), M, bevel=.07, relief=.06, line=.036)
    p.area(star8(.35, -2.35, .30, .70, TAU / 32), G, relief=0, hatch=0, line=.026)
    flag(p, -.85, -4.15, 1.0, M, -1, .15)
    T, K = hull(p, [(-4.75, -1.65), (-3.4, -.85), (-1.2, -.55), (1.2, -.62), (2.6, -1.15), (3.9, -1.55)], [(-3.0, .35), (-1.4, .72), (1.2, .72), (3.0, .35), (3.6, .0)], wood, 5, S)
    p.area([(2.1, -1.0), (3.9, -1.55), (3.75, -.65), (2.15, -.25)], mix(wood, P, .2), bevel=.06, relief=.06)
    for k in range(3):                                           # little arched windows
        x, y = 2.45 + .48 * k, -.72 - .13 * k
        t = np.linspace(math.pi, TAU, 12)
        p.area(np.concatenate([np.stack([x + .14 * np.cos(t), y + .14 * np.sin(t)], 1), [(x + .14, y + .20), (x - .14, y + .22)]]), M, relief=0, hatch=0, line=.034)
    for i in range(3, 50, 3):                                    # stitches
        q = T[i] * .42 + K[i] * .58
        p.stroke([q + [-.05, -.10], q + [.05, .10]], .036, mix(P, WHITE, .2))
        p.stroke([q + [.05, -.10], q + [-.05, .10]], .036, mix(P, WHITE, .2))
    p.ball(-4.75, -1.72, .15, G, line=.032)
    p.strap([(3.75, -1.35), (4.1, .8)], .05, wood, line=.028)
    p.area([(3.72, -.5), (4.22, -.42), (4.32, .8), (3.72, .8)], wood, bevel=.06, relief=.06)
    sea(p, .32, -4.6, 4.8, foam=((-2.9, 1.1),))


def camel(p, x, y, s, colour, pack, cloth):
    """A laden camel walking to the left, its feet at height y."""
    M, S, G, P = p.paints
    Q = lambda q: move(q, x, y, s)
    dark = mix(colour, p.t.ink, .25)
    legs = lambda pts, c: [p.strap(smooth(Q(q), 26), lambda u: s * (.20 - .12 * u + .05 * np.exp(-((u - .52) / .10) ** 2)), c, line=.036) for q in pts]
    legs([[(-.75, -1.5), (-.55, -.85), (-.35, -.05)], [(1.0, -1.5), (.80, -.85), (1.15, -.05)]], dark)
    p.strap(smooth(Q([(1.35, -2.0), (1.62, -1.6), (1.55, -1.1)]), 14), s * .05, colour, line=.028)
    p.strap(smooth(Q([(-.75, -1.95), (-1.35, -1.55), (-1.75, -2.05), (-1.85, -2.85)]), 40), lambda u: s * (.34 - .17 * u), colour)
    blob(p, Q([(-1.1, -1.95), (-.6, -2.3), (0, -2.85), (.45, -2.80), (.95, -2.25), (1.4, -1.95), (1.25, -1.45), (.3, -1.28), (-.8, -1.38)]), colour, 90, bevel=.5 * s, relief=.4 * s)
    legs([[(-.90, -1.55), (-1.05, -.85), (-1.20, -.05)], [(1.15, -1.6), (1.32, -.85), (.95 + .75, -.05)]], colour)
    for fx in (-1.20, -.35, 1.15, 1.70):
        p.ball(*Q([(fx - .06, -.02)])[0], .15 * s, dark, ry=.09 * s, line=.032)
    p.area(smooth(Q([(-1.62, -2.92), (-1.85, -3.18), (-2.25, -3.12), (-2.68, -2.88), (-2.72, -2.68), (-2.3, -2.62), (-1.95, -2.62)]), 50, True), colour, bevel=.17 * s, relief=.15 * s)
    p.leaf(Q([(-1.72, -3.05), (-1.60, -3.24), (-1.42, -3.28)]), .08 * s, colour, line=.030)
    e = Q([(-2.08, -2.98), (-2.62, -2.80), (-2.35, -2.76)])
    p.ball(*e[0], .05 * s, p.t.ink, line=0)
    p.stroke([e[1] + [0, .06 * s], e[2] + [0, .06 * s]], .034)
    p.stroke(Q([(-2.35, -2.62), (-2.20, -3.12)]), .045, M)       # bridle
    saddle = Q(smooth([(-.62, -2.35), (0, -2.95), (.45, -2.90), (.98, -2.30), (.85, -1.45), (.2, -1.35), (-.5, -1.50)], 60, True))
    p.area(saddle, cloth, bevel=.12 * s, relief=.10 * s)
    for k in np.linspace(-.42, .78, 6):
        p.ball(*Q([(k, -1.42)])[0], .065 * s, G, line=.022)
    for dx, dy, w, h, c in ((-.18, -2.25, .40, .38, pack), (.52, -2.20, .40, .40, mix(G, P, .2)), (.16, -2.88, .46, .30, pack)):
        p.area(oval(w * s, h * s, 3) + Q([(dx, dy)])[0], c, bevel=.18 * s, relief=.16 * s)
        a, b = Q([(dx - w * .9, dy), (dx + w * .9, dy)]), Q([(dx, dy - h * .9), (dx, dy + h * .9)])
        p.stroke(a, .034), p.stroke(b, .034)


@art(-5.4, -4, 5.6, 1.3)
def caravan(p):
    """Laden camels, as on the road across the Catalan atlas."""
    M, S, G, P = p.paints
    tan = mix(G, P, .30)
    q = smooth([(-5.0, .75), (-3.2, .35), (-1.0, .80), (1.2, .42), (3.4, .80), (5.2, .45)], 60)
    for d in (.0, .24):
        p.stroke(q + [0, d], tapered(len(q), .050))
    camel(p, 3.05, .55, .98, mix(tan, S, .18), S, M)
    camel(p, -2.05, .55, 1.12, tan, M, S)
    p.stroke(smooth([(-.55, -1.35), (-.1, -1.0), (.42, -2.25)], 16), .030)


def palm(p, x, y, s, lean=0.0):
    M, S, G, P = p.paints
    green = mix(M, (92, 120, 70), .5)
    q = smooth([(x, y), (x + lean * .35 * s, y - 1.2 * s), (x + lean * s, y - 2.4 * s)], 40)
    p.strap(q, lambda u: s * (.17 - .06 * u), mix(G, S, .35))
    for i in range(3, 39, 4):
        w = s * (.17 - .06 * i / 40)
        pen(p, [q[i] + [-w * .85, -.05 * s], q[i] + [0, .05 * s], q[i] + [w * .85, -.05 * s]], .034, 8)
    top = q[-1]
    for a, long in ((-2.95, 1.25), (-.20, 1.25), (-2.45, 1.3), (-.70, 1.3), (-1.95, 1.15), (-1.20, 1.15), (3.0, 1.0), (.15, 1.0)):
        e = np.array([math.cos(a), math.sin(a)]) * long * s
        fr = smooth([top, top + e * .55 + [0, -.22 * s], top + e * .95 + [0, .10 * s], top + e * 1.05 + [0, .42 * s]], 24)
        p.leaf(fr, .19 * s, green, 6, line=.034)
    for k in (-.16, .02, .18):
        p.ball(top[0] + k * s, top[1] + .16 * s, .11 * s, mix(S, G, .4), line=.028)


@art(-5.2, -4.6, 5.4, 1.5)
def oasis(p):
    """Palms and a domed well-house in the sand."""
    M, S, G, P = p.paints
    sand, wall = mix(G, P, .45), mix(P, WHITE, .45)
    for x, w, h in ((-2.9, 1.6, .85), (2.9, 1.7, 1.0)):
        t = np.linspace(-1, 1, 30)
        p.area(np.concatenate([np.stack([x + w * t, .35 - h * np.exp(-(t * 1.7) ** 2) * (1 + .25 * t)], 1), [(x + w, .45), (x - w, .45)]]), sand, bevel=.3, relief=.2, line=.046)
    palm(p, -2.35, .50, 1.35, -.30)
    palm(p, 2.7, .55, 1.15, .35)
    p.area(rect(-1.15, -1.25, 1.35, .45), wall, bevel=.06, relief=.05, hatch=.6)
    for i in range(5):
        p.area(rect(-1.05 + .5 * i, -1.62, -.75 + .5 * i, -1.3), wall, bevel=.04, relief=.04, line=.036)
    t = np.linspace(-.20 * math.pi, 1.20 * math.pi, 44)
    p.area(np.stack([.10 + .98 * np.cos(t), -2.0 - .95 * np.sin(t)], 1), M, bevel=.6, relief=.5)
    p.strap([(.10, -2.90), (.10, -3.50)], .035, G, line=.024)
    for y, r in ((-3.0, .11), (-3.22, .08)):
        p.ball(.10, y, r, G, line=.028)
    p.area(rect(-1.25, -1.40, 1.45, -1.18), G, bevel=.05, relief=.06, line=.038)
    a = np.linspace(-.24 * math.pi, 1.24 * math.pi, 34)          # a horseshoe door in a tiled frame
    p.area(rect(-.55, -1.12, .75, .45), S, relief=0, hatch=.3)
    p.area(np.concatenate([np.stack([.10 + .46 * np.cos(a), -.52 - .46 * np.sin(a)], 1), [(-.22, .45), (.42, .45)]]), mix(M, p.t.ink, .55), relief=0, hatch=0)
    for x in (-.85, 1.05):
        p.area(star8(x, -.62, .22, .72), M, bevel=.05, relief=.04, line=.030)
        p.ball(x, -.62, .07, G, line=.022)
    p.area(oval(1.75, .30, 2.4) + [-.1, .85], mix(p.t.water, WHITE, .2), bevel=.10, relief=-.06, line=.050)
    for x, y, w in ((-.6, .80, .6), (.5, .92, .55)):
        pen(p, [(x - w, y), (x, y - .04), (x + w, y)], .034)
    for x, y in ((-1.95, .80), (1.75, .85), (-1.6, 1.05), (3.6, .75)):
        for k in (-.22, -.07, .08, .22):
            p.strap(smooth([(x + k * .3, y + .1), (x + k * .7, y - .18), (x + k * 1.3, y - .42)], 10), lambda u: .045 * (1 - u) + .012, mix(M, (92, 120, 70), .5), line=.024)


@art(-5.4, -2.8, 5.4, 2.6)
def chicloud(p):
    """The ribbon cloud of Persian painters."""
    M, S, G, P = p.paints
    pale, warm = mix(P, WHITE, .6), mix(P, S, .28)
    for x, y, s, way, c in ((2.2, -1.0, .85, -1, warm), (-1.9, .55, 1.15, 1, pale)):
        Q = lambda q: move(q, x, y, s, way)
        trails = (([(.3, .15), (1.3, .42), (2.4, .02), (3.5, .30), (4.6, .10)], .27), ([(.5, .42), (1.5, .74), (2.5, .42), (3.3, .62)], .17), ([(-.3, .20), (-1.2, .42), (-2.1, .16)], .22))
        for pts, w in trails:
            q = smooth(Q(pts), 70)
            p.strap(q, lambda u, w=w, s=s: s * w * np.clip(1 - u, 0, 1) ** .55 * (1 + .18 * np.sin(u * 16)) + .015, c, line=.044, hatch=.7)
            p.stroke(q[8:-14], tapered(len(q) - 22, .040 * s, .1, .6), M)
        heads = [(Q([(a, b_)])[0], r_ * s, k * way) for a, b_, r_, k in ((-.66, .14, .38, -1), (.66, .10, .38, 1), (0, -.14, .56, 1))]
        for e, r_, k in heads:                                   # each head has a curl in the second colour
            p.ball(e[0], e[1], r_, c, line=.046, hatch=.6)
            p.stroke(curl(e[0], e[1], r_ * .74, r_ * .14, math.pi / 2, k * 1.4, 44), np.linspace(.055, .026, 44) * s ** .5, M if r_ > .42 * s else None)


# --------------------------------------------------------------------------
# Small towns: the quill again. Units are about a letter's height, as in headers.py.
# --------------------------------------------------------------------------

def sketch(f):
    SKETCHES[f.__name__[4:]] = f
    return f


def ripples(q, y, half, rows=2):
    for k in range(rows):
        a = half * (1 - .28 * k)
        t = np.linspace(-a, a, 40)
        for x0 in np.arange(-a, a - .5, .95 + .15 * k):
            u = np.linspace(x0, x0 + .72, 12)
            q.line(np.stack([u, y + .24 * k + .05 * np.sin((u - x0) / .72 * TAU)], 1), .060)


def loop(q, pts, w=.08, n=60, colour=None):
    q.line(smooth(pts, n, True).tolist() + [smooth(pts, n, True)[0].tolist()], w, colour)


def shade(q, pts, slant=.18, w=.045, colour=None):
    """Short slanting strokes hanging from a line."""
    for x, y, long in pts:
        q.line([(x, y), (x - slant * long / .4, y + long)], w, colour)


@sketch
def ink_boat(q):
    """A fishing boat."""
    q.line(smooth([(-1.3, -.25), (-.9, .30), (0, .42), (.9, .30), (1.35, -.35)], 40), .10)
    q.line(smooth([(-1.3, -.25), (0, -.05), (1.35, -.35)], 30), .08)
    q.line([(0, -.06), (.02, -1.9)], .085)
    q.line(smooth([(.10, -1.8), (.85, -1.1), (1.0, -.42)], 24), .08)
    q.line([(.10, -.42), (1.0, -.42)], .075)
    q.line(smooth([(-.10, -1.6), (-.5, -1.0), (-.75, -.45)], 20), .07)
    q.line([(-.75, -.45), (-.10, -.45)], .07)
    shade(q, [(.35 + .16 * k, -1.35 + .20 * k, .42) for k in range(4)], colour=q.t.accent)
    q.line([(.02, -1.9), (.45, -1.8), (.02, -1.68)], .06, q.t.accent)
    ripples(q, .52, 1.8)


@sketch
def ink_galley(q):
    """A row of oars under one square sail."""
    q.line(smooth([(-1.8, -.30), (-1.4, .25), (0, .35), (1.3, .22), (1.75, -.25), (2.0, -.85), (1.7, -1.0)], 60), .10)
    q.line(smooth([(-1.8, -.30), (0, -.10), (1.7, -.22)], 30), .08)
    q.line([(-1.8, -.30), (-2.25, .18), (-1.45, .22)], .08)
    q.line([(.1, -.1), (.1, -1.75)], .08)
    q.line([(-.8, -1.6), (1.0, -1.6)], .09)
    q.line(smooth([(-.75, -1.6), (-.85, -1.0), (-.7, -.5)], 14), .07)
    q.line(smooth([(.95, -1.6), (1.05, -1.0), (.9, -.5)], 14), .07)
    q.line(smooth([(-.7, -.5), (.1, -.68), (.9, -.5)], 14), .07)
    for x in (-.4, .05, .5):
        q.line([(x, -1.55), (x - .02, -.62)], .11, q.t.accent)
    for x in np.linspace(-1.2, 1.2, 8):
        q.line([(x, .08), (x - .22, .68)], .055)
    q.dot(-1.45, -.05, .07)
    ripples(q, .74, 2.1)


@sketch
def ink_dragonship(q):
    """A dragon ship."""
    q.line(np.concatenate([curl(-1.75, -1.15, .22, .05, math.pi / 2, -1.1, 20)[::-1], smooth([(-1.72, -.90), (-1.62, -.20), (-1.0, .30), (0, .42), (1.0, .30), (1.62, -.2), (1.75, -.95)], 50), curl(1.55, -.98, .20, .05, 0, -1.1, 20)]), .10)
    q.line(smooth([(-1.5, -.15), (0, .0), (1.5, -.15)], 30), .07)
    q.line([(0, 0), (0, -1.9)], .085)
    q.line([(-.95, -1.72), (.95, -1.72)], .09)
    q.line([(-.92, -1.7), (-1.0, -.62), (1.0, -.62), (.92, -1.7)], .07)
    for k in np.linspace(-.6, .6, 4):
        q.line([(k - .32, -1.68), (k + .32, -.66)], .05, q.t.accent)
        q.line([(k + .32, -1.68), (k - .32, -.66)], .05, q.t.accent)
    for x in np.linspace(-1.1, 1.1, 6):
        t = np.linspace(0, TAU, 14)
        q.line(np.stack([x + .15 * np.cos(t), .08 + .15 * np.sin(t)], 1), .06, q.t.accent if round(x * 10) % 2 else None)
    ripples(q, .58, 2.0)


@sketch
def ink_lateen(q):
    """A slanting sail."""
    q.line(smooth([(-1.5, -.45), (-.9, .25), (0, .38), (1.0, .28), (1.4, -.30)], 40), .10)
    q.line(smooth([(-1.5, -.45), (0, -.05), (1.4, -.30)], 30), .08)
    q.line([(-.15, -.08), (-.2, -1.55)], .08)
    q.line([(-1.15, -.55), (.85, -2.0)], .10)
    q.line(smooth([(.85, -2.0), (1.05, -1.2), (.80, -.50)], 20), .075)
    q.line(smooth([(.80, -.50), (-.1, -.45), (-1.15, -.55)], 20), .075)
    shade(q, [(.80 - .22 * k, -1.62 + .16 * k, .55) for k in range(5)], .10, colour=q.t.accent)
    ripples(q, .52, 1.8)


@sketch
def ink_fish(q):
    """One fish."""
    q.line(smooth([(-1.1, 0), (-.5, -.42), (.3, -.32), (.95, .02), (1.45, -.38)], 40), .09)
    q.line(smooth([(-1.1, 0), (-.5, .40), (.3, .32), (.95, .02), (1.45, .42)], 40), .09)
    q.line(smooth([(1.45, -.38), (1.25, .02), (1.45, .42)], 12), .07)
    q.line(smooth([(-.55, -.36), (-.42, 0), (-.55, .36)], 14), .06)
    q.dot(-.78, -.06, .065)
    for x, y in ((-.2, -.14), (.1, -.10), (.4, -.06), (-.05, .10), (.25, .10)):
        q.line(smooth([(x, y - .09), (x + .10, y), (x, y + .09)], 8), .05, q.t.accent)
    q.line(smooth([(-.15, -.40), (.15, -.68), (.42, -.34)], 14), .06)
    ripples(q, .82, 1.4, 1)


@sketch
def ink_whale(q):
    """A whale, as described by somebody's cousin."""
    q.line(smooth([(-1.6, .35), (-1.7, -.2), (-1.0, -.72), (.0, -.62), (.9, -.05), (1.45, .10), (1.7, -.45)], 60), .10)
    q.line(smooth([(1.7, -.45), (1.35, -.85), (1.15, -.80)], 12), .09)
    q.line(smooth([(1.7, -.45), (2.0, -.90), (2.25, -.82)], 12), .09)
    q.line(smooth([(1.7, -.40), (1.75, .05), (1.55, .38)], 14), .08)
    q.line(smooth([(-1.62, .10), (-1.1, .18), (-.7, .0)], 16), .07)
    q.dot(-.95, -.22, .08)
    for s in (-1, 1):
        q.line(np.concatenate([[(-.75, -.80)], smooth([(-.75 + s * .05, -1.15), (-.75 + s * .22, -1.45), (-.75 + s * .50, -1.22)], 16)]), .065, q.t.accent)
    shade(q, [(-.2 + .22 * k, -.10 + .07 * k, .34 - .03 * k) for k in range(5)])
    ripples(q, .42, 2.0)


@sketch
def ink_worm(q):
    """A sea serpent in three humps."""
    for x, r in ((-.35, .62), (.75, .46), (1.6, .30)):
        t = np.linspace(math.pi, TAU, 30)
        for k in (1, .58):
            q.line(np.stack([x + r * k * np.cos(t), .35 + 1.35 * r * k * np.sin(t)], 1), .085)
        shade(q, [(x + r * .8 * math.cos(a), .35 + 1.35 * r * .95 * math.sin(a), .16) for a in np.linspace(-2.4, -.7, 4)], 0, colour=q.t.accent)
    q.line(smooth([(-1.15, .35), (-1.35, -.35), (-1.85, -.65), (-1.75, -1.15), (-2.1, -1.35), (-2.6, -1.12), (-2.15, -1.02)], 50), .09)
    q.line(smooth([(-1.55, .35), (-1.65, -.1), (-2.1, -.45), (-2.15, -1.02)], 30), .085)
    q.dot(-2.05, -1.18, .055)
    q.line([(-2.6, -1.10), (-2.85, -1.0)], .05, q.t.accent)
    ripples(q, .46, 2.1)


@sketch
def ink_cloud(q):
    """A cloud in one line."""
    pts = [(-1.6, .3)]
    for x, y, r in ((-1.25, .05, .38), (-.65, -.28, .46), (.10, -.42, .52), (.80, -.18, .42), (1.35, .10, .32)):
        t = np.linspace(math.pi * .98, TAU * 1.0, 16)
        pts += np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1).tolist()
    q.line(pts + [(1.6, .3)], .09)
    q.line(smooth([(-1.6, .3), (0, .38), (1.6, .3)], 24), .08)
    for x, y in ((-.45, .02), (.35, -.05), (1.0, .08)):
        q.line(curl(x, y, .20, .06, 0, .8, 16), .055, q.t.accent)
    for k in range(2):
        q.line([(-.9 + .2 * k, .56 + .16 * k), (.9 - .2 * k, .55 + .16 * k)], .05)


@sketch
def ink_scroll(q):
    """Curled cloud, for hands that learned from eastern or painted things."""
    for x, y, r, w in ((-.9, 0, .42, 1), (-.1, -.32, .52, -1), (.75, -.02, .40, 1)):
        q.line(curl(x, y, r, r * .15, math.pi / 2, w * 1.5, 50), .09, q.t.accent if r > .5 else None)
    q.line(smooth([(-1.0, .42), (-1.7, .52), (-2.4, .30)], 20), .08)
    q.line(smooth([(.7, .38), (1.5, .52), (2.3, .28)], 20), .08)
    q.line(smooth([(-.9, .62), (.1, .55), (1.1, .66)], 20), .06)


@sketch
def ink_gulls(q):
    """Birds a long way off."""
    for x, y, s in ((-1.2, .1, .42), (-.2, -.45, .55), (.75, .05, .38), (1.4, -.55, .30), (.2, .50, .30)):
        q.line(smooth([(x - s, y - s * .25), (x - s * .45, y - s * .55), (x, y)], 14), .075)
        q.line(smooth([(x, y), (x + s * .45, y - s * .60), (x + s, y - s * .20)], 14), .075, q.t.accent if s == .55 else None)


@sketch
def ink_peaks(q):
    """Molehill mountains."""
    for x, w, h in ((-.1, .85, 1.35), (-1.2, .65, .90), (1.1, .70, 1.0)):
        q.line(smooth([(x - w, .4), (x - w * .35, .4 - h * .62), (x, .4 - h)], 16), .09)
        q.line(smooth([(x, .4 - h), (x + w * .30, .4 - h * .55), (x + w, .4)], 16), .09)
        shade(q, [(x + w * (.05 + .16 * k), .4 - h * (.86 - .17 * k), h * .30) for k in range(5)], .06, .05, q.t.accent)
    q.line([(-1.9, .55), (-.6, .50)], .055)
    q.line([(.2, .58), (1.9, .52)], .055)


@sketch
def ink_firs(q):
    """A stand of firs."""
    for x, y, s in ((-1.0, .3, .8), (0, .4, 1.1), (.95, .28, .85), (-.5, .55, .7), (1.6, .5, .6)):
        q.line([(x, y + .12), (x, y - 1.25 * s)], .06)
        for k in range(4):
            w, v = s * (.42 - .085 * k), y - s * (.10 + .30 * k)
            q.line([(x - w, v + .10), (x, v - .14 * s), (x + w, v + .10)], .070, q.t.accent if k % 2 else None)


@sketch
def ink_reeds(q):
    """Rushes at the water's edge."""
    for x, h, lean in ((-.9, 1.2, -.25), (-.5, 1.6, -.10), (-.05, 1.85, .05), (.45, 1.45, .15), (.9, 1.1, .30)):
        s = smooth([(x, .45), (x + lean * .4, .45 - h * .55), (x + lean, .45 - h)], 16)
        q.line(s, .065)
        for a in (-.7, -.35, 0, .35, .7):
            q.line([s[-1], s[-1] + [.34 * math.sin(a + lean), -.34 * math.cos(a + lean)]], .055, q.t.accent)
    for x, k in ((-.7, -1), (.2, 1), (.65, 1)):
        q.line(smooth([(x, .45), (x + k * .12, -.1), (x + k * .42, -.45)], 14), .07)
    ripples(q, .58, 1.4)


@sketch
def ink_tents(q):
    """A camp."""
    for x, y, s in ((-.85, .4, .85), (.85, .45, 1.05)):
        q.line([(x - .72 * s, y), (x - .70 * s, y - .48 * s)], .08)
        q.line([(x + .72 * s, y), (x + .70 * s, y - .48 * s)], .08)
        q.line(smooth([(x - .80 * s, y - .45 * s), (x - .45 * s, y - .92 * s), (x, y - 1.08 * s), (x + .45 * s, y - .92 * s), (x + .80 * s, y - .45 * s)], 28), .09)
        q.line([(x - .80 * s, y - .46 * s), (x + .80 * s, y - .46 * s)], .065, q.t.accent)
        q.line([(x - .72 * s, y), (x + .72 * s, y)], .08)
        q.line([(x - .15 * s, y), (x - .15 * s, y - .36 * s), (x + .15 * s, y - .36 * s), (x + .15 * s, y)], .06)
        q.line(np.concatenate([[(x, y - 1.1 * s)], smooth([(x + .08, y - 1.35 * s), (x - .10, y - 1.60 * s), (x + .10, y - 1.85 * s)], 14)]), .05)
    q.line([(-1.9, .62), (1.9, .60)], .06)


@sketch
def ink_sun(q):
    """The sun with a face."""
    t = np.linspace(0, TAU * 1.03, 50)
    q.line(np.stack([.55 * np.cos(t), .55 * np.sin(t)], 1), .09)
    for i in range(16):
        a = i * TAU / 16
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        k = np.linspace(.70, 1.05 if i % 2 else 1.30, 10)[:, None]
        q.line(u * k + (v * .05 * np.sin(k * 18) if i % 2 else 0), .07, q.t.accent if i % 2 else None)
    for s in (-1, 1):
        q.dot(s * .20, -.10, .06)
        q.line(smooth([(s * .08, -.26), (s * .22, -.32), (s * .34, -.24)], 8), .05)
    q.line(smooth([(.0, -.08), (-.06, .10), (.04, .12)], 8), .05)
    q.line(smooth([(-.20, .24), (0, .33), (.20, .24)], 10), .06, q.t.accent)


@sketch
def ink_palms(q):
    """Two palms."""
    for x, h, lean in ((-.45, 1.7, -.30), (.50, 1.35, .28)):
        s = smooth([(x, .5), (x + lean * .3, .5 - h * .5), (x + lean, .5 - h)], 20)
        q.line(s, .12)
        for a, l in ((-2.9, .62), (-2.4, .66), (-1.9, .55), (-1.25, .55), (-.75, .66), (-.25, .62)):
            e = s[-1] + np.array([math.cos(a), math.sin(a)]) * l
            fr = smooth([s[-1], (s[-1] + e) / 2 + [0, -.12], e, e + [.02, .22]], 16)
            q.line(fr, .07)
            for m in fr[4::3]:
                q.line([m, m + [.02, .17]], .05, q.t.accent)
    q.line(smooth([(-1.3, .55), (0, .48), (1.4, .58)], 20), .065)


@sketch
def ink_menhirs(q):
    """Standing stones."""
    for x, w, h, lean in ((-1.25, .20, .85, .08), (-.55, .26, 1.25, -.05), (.25, .30, 1.45, .06), (1.05, .22, .95, -.08)):
        q.line(smooth([(x - w, .45), (x - w * .9 + lean, .45 - h * .7), (x + lean, .45 - h), (x + w + lean * .6, .45 - h * .65), (x + w, .45)], 34), .09)
        shade(q, [(x + w * .62 + lean * .5, .45 - h * (.70 - .17 * k), .20) for k in range(4)], .12)
        if h > 1.2:
            q.line(curl(x + lean * .5, .45 - h * .55, w * .55, .03, 0, 1.4, 24), .055, q.t.accent)
    q.line(smooth([(-1.8, .52), (0, .56), (1.7, .50)], 24), .07)


@sketch
def ink_caps(q):
    """Toadstools and what they shed."""
    for x, y, s in ((-.75, .5, .85), (.15, .5, 1.35), (.95, .5, .70)):
        t = np.linspace(math.pi, TAU, 24)
        top = y - .85 * s
        q.line(np.concatenate([np.stack([x + .55 * s * np.cos(t), top + .55 * s * np.sin(t)], 1), smooth([(x + .55 * s, top), (x, top + .12 * s), (x - .55 * s, top)], 14)]), .09)
        q.line([(x - .09 * s, top + .10 * s), (x - .12 * s, y)], .07)
        q.line([(x + .09 * s, top + .10 * s), (x + .13 * s, y)], .07)
        for dx, dy in ((-.24, -.18), (.04, -.32), (.27, -.15)):
            q.dot(x + dx * s, top + dy * s, .07 * s, q.t.accent)
    for i in range(9):
        q.dot(q.rng.uniform(-1.4, 1.5), q.rng.uniform(-1.6, -.9), .035, q.t.accent)
    q.line(smooth([(-1.5, .55), (0, .50), (1.5, .56)], 20), .07)


# --------------------------------------------------------------------------
# Where each drawing comes from, and who uses what: (official maps, small towns)
# --------------------------------------------------------------------------

SOURCES = dict(
    whale="Carta Marina, 1539, and Ortelius's Islandia, 1590: tusked whales with two spouts",
    serpent="Carta Marina: the worm off the coast of Norway",
    galleon="ships on Dutch printed maps of about 1600",
    windhead="wind heads round the edge of printed world maps from the 1480s on",
    clouds="cloud borders of printed world maps",
    seahog="the sea hog of Carta Marina, copied by Ortelius, with eyes along its flank",
    hills="mountains as rows of shaded molehills on printed atlases",
    trireme="war galleys of Roman reliefs and the Nile mosaic of Palestrina",
    hippocamp="Roman bath mosaics",
    aqueduct="Roman aqueducts",
    roundship="Venetian round ships with two lateen sails",
    dolphins="dolphins of printed sea charts, as already on the nautical header",
    lobster="the polypus of Carta Marina, drawn as a giant lobster",
    lighthouse="harbour lights on portolan charts",
    swordfish="the ziphius and saw-snouted fish of printed bestiaries and maps",
    breaker="claw-footed waves of Japanese prints",
    ryu="dragons in cloud on Japanese screens",
    seagoing="single-sailed coasting ships of Edo period sea-route maps",
    kasumi="gold mist bands of Japanese screens and picture maps",
    sacredpeak="snow-capped mountain and pines of Edo period panoramic maps",
    longtail="the long-lived turtle trailing weed, a Japanese emblem of long life",
    medusa="Art Nouveau plates of sea creatures",
    kraken="Art Nouveau, after the giant polypus of the north",
    toadstools="Art Nouveau, matching the whiplash header",
    nautilus="Art Nouveau shell work",
    makara="the makara of Indian temple gateways",
    peacockbarge="Indian river barges with a peacock prow",
    lotuspool="water with lotus and fish on Indian painted maps",
    sunrise="sun faces of Indian and Near Eastern painting",
    naga="many-hooded serpents of Indian shrines",
    timberboat="Khorsabad relief of cedar being shipped: horse-headed boats towing logs",
    shoal="Khorsabad relief: water in combed waves with fish and crabs",
    crocodile="the Nile mosaic of Palestrina",
    reedboat="papyrus boats of Egyptian tomb painting and the Palestrina mosaic",
    riverhorse="blue faience hippopotamuses painted with lotus",
    reeds="papyrus thickets with birds in Egyptian tomb painting",
    camp="felt tents of the steppe",
    stag="recumbent gold stags of the Scythians",
    ashcloud="steppe ram's-horn ornament",
    firemount="burning mountains on Carta Marina and Islandia (Hekla)",
    cog="cogs on the seals of medieval ports",
    keep="towns drawn as little castles on medieval maps",
    longship="Gotland picture stones: chequered sail and braided sheets",
    knotserpent="serpent ornament of rune stones",
    firs="mountains and forests of Carta Marina",
    rosmarus="the rosmarus of Carta Marina",
    symbolbeast="the swimming beast of Pictish symbol stones",
    currach="hide boats of Ireland and Scotland",
    stones="stone circles, with the spirals of carved stones",
    salmon="the salmon of Pictish symbol stones",
    dhow="sewn ships of the Arabian Sea in Arabic manuscripts",
    caravan="the camel caravan of the Catalan Atlas, 1375",
    oasis="date palms on the Madaba map, with the arches of the horseshoe header",
    chicloud="ribbon clouds of Persian painting",
)

POOLS = dict(
    plain=("whale serpent galleon windhead clouds seahog hills lobster", "boat whale worm cloud gulls peaks fish sun"),
    imperial=("trireme hippocamp aqueduct windhead clouds dolphins", "galley fish cloud gulls peaks sun"),
    hlaalu=("roundship windhead dhow clouds dolphins lighthouse caravan", "lateen fish cloud gulls palms reeds"),
    redoran=("breaker ryu seagoing kasumi sacredpeak longtail firemount", "scroll fish peaks boat gulls worm"),
    telvanni=("medusa kraken toadstools nautilus serpent", "caps scroll fish worm cloud"),
    indoril=("makara peacockbarge lotuspool sunrise naga", "sun fish reeds scroll boat"),
    temple=("naga timberboat shoal sunrise makara ashcloud", "sun fish scroll reeds peaks"),
    dres=("crocodile reedboat riverhorse reeds shoal timberboat", "reeds boat fish palms sun"),
    ashlander=("camp stag ashcloud firemount shoal", "tents peaks scroll sun fish"),
    anvil=("dolphins lighthouse galleon hippocamp whale windhead roundship swordfish", "lateen boat gulls fish whale cloud"),
    navy=("swordfish lobster galleon dolphins lighthouse whale windhead", "boat galley gulls whale fish cloud"),
    kvatch=("keep cog hills trireme serpent clouds", "galley peaks cloud gulls worm"),
    sutch=("cog keep seahog hills windhead whale", "boat peaks cloud gulls whale"),
    reach=("firs longship knotserpent stones rosmarus keep", "dragonship firs peaks menhirs fish"),
    nord=("longship knotserpent rosmarus firs whale serpent", "dragonship firs peaks worm whale"),
    reachmen=("symbolbeast currach stones salmon firs", "menhirs firs fish scroll worm"),
    dragonstar=("dhow caravan oasis chicloud lighthouse", "lateen palms scroll fish gulls"),
)
POOLS = {k: (tuple(a.split()), tuple(b.split())) for k, (a, b) in POOLS.items()}

# Where a drawing belongs, in either set. SEA ones have water of their own drawn round them,
# SKY ones can go over anything empty, and all the others stand on land.
SEA = set("""whale serpent galleon seahog trireme hippocamp roundship dolphins lobster lighthouse swordfish breaker seagoing longtail
    medusa kraken toadstools nautilus makara peacockbarge lotuspool timberboat shoal reedboat cog longship knotserpent rosmarus
    symbolbeast currach salmon dhow boat galley dragonship lateen fish worm
    tideabbot isleback compassray ghostship maelstrom isle""".split())
SKY = set("""windhead clouds ryu kasumi sunrise ashcloud chicloud cloud scroll gulls sun
    comet moonferry inkmoth rainweigher cloudelephant rukh moth moon""".split())


def place(name):
    return "sea" if name in SEA else "sky" if name in SKY else "land"


# --------------------------------------------------------------------------
# Making the pictures
# --------------------------------------------------------------------------

def trim(im, pad):
    """Cut a picture down to what is drawn on it."""
    x0, y0, x1, y1 = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    out = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    out.paste(im.crop((x0, y0, x1, y1)), (pad, pad))
    return out


def engraved(name, theme, g=100, seed=None):
    """An engraved filler on a clear ground, with g pixels to the unit (most are 8 to 10 units wide)."""
    draw, (x0, y0, x1, y1) = FILLERS[name]
    fine = 2 if g < 70 else 1.5
    p = Plate(x0, y0, x1, y1, g * fine, theme, seeded(name, "filler", seed))
    draw(p)
    return trim(p.picture(round(p.w / fine), round(p.h / fine)), 6)


def sketched(name, theme, e=160, seed=None):
    """A quill filler on a clear ground, with e pixels to the unit (most are 3 to 5 units wide)."""
    k = 2
    im = Image.new("RGBA", (round(6.4 * e * k), round(4.4 * e * k)), tuple(theme.ink) + (0,))
    q = Quill(ImageDraw.Draw(im), 3.2 * e * k, 2.6 * e * k, e * k, theme, seeded(name, "filler", seed))
    SKETCHES[name](q)
    return trim(im.resize((im.width // k, im.height // k), Image.LANCZOS), 6)


def main(folder="fillers"):
    """Every filler in the colours of every alignment that uses it."""
    for who, (fine, plain) in POOLS.items():
        for kind, names, draw in (("official", fine, engraved), ("small towns", plain, sketched)):
            out = Path(folder) / kind / who
            out.mkdir(parents=True, exist_ok=True)
            for name in names:
                draw(name, THEMES[who]).save(out / f"{name}.png", optimize=True)
        print(f"{who}: {len(fine)} engraved, {len(plain)} by quill")


if __name__ == "__main__":
    import bestiary                                              # adds its set to the module it imports, so draw from there
    bestiary.fillers.main(*sys.argv[1:2])
