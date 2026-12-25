"""The big titles of the main maps, and the clouds that lie over whatever isn't built.

Both are cut and coloured with cartouche.py's engraving tools, so they match the other
headers. Everything here is an original design in the spirit of the place. Morrowind has a
burning mountain, two moons, tall fungi, paper lanterns and a nameplate of insect shell; the
Kingdom of Anvil a harbour town at sunset, held up by sea-horses; the Reach a hold on its mesa
under the northern lights, with stags and ram's horns; Skyrim its great mountain, longhalls,
longships and mammoths; Cyrodiil its capital on the lake, with columns, laurel and war galleys;
Tamriel a globe with the continent on it, under the sun, the moons and the star signs, and a badge
for each of its nine provinces. SCENES at the end lists them.

Positions are in "g", as in cartouche.py. The middle of the nameplate is (0, 0).
"""
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import fillers
import wikimap as wm
from cartouche import Plate, curl, oval, smooth, volute
from themes import blur, noise, seeded, smoothstep

RED, DARK, BONE, GOLD, ASH = (158, 50, 32), (66, 27, 25), (222, 197, 148), (222, 162, 62), (134, 112, 98)
DUSK, MOSS, EMBER = (126, 88, 104), (112, 118, 78), (226, 98, 34)

# Cyrodiil's lettering. The font may not be passed on with the tool, so another stands in for it until it is put in fonts/.
PETROCK = "KingthingsPetrock" if (wm.HERE / "fonts" / "KingthingsPetrock.ttf").exists() else "UncialAntiqua"


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


# --------------------------------------------------------------------------
# Clouds
# --------------------------------------------------------------------------

def billow(p, lobes, colour, curls=3, line=.045, **k):
    """One cloud from round lobes (x, y, r): scalloped outline, shaded folds, a few curls of the pen."""
    a = np.asarray(lobes, np.float64)
    r = a[:, 2]
    box, x, y = p.window((a[:, 0] - r).min(), (a[:, 1] - r).min(), (a[:, 0] + r).max(), (a[:, 1] + r).max())
    inside, height = np.full(x.shape, -9, np.float32), np.zeros(x.shape, np.float32)
    for cx, cy, q in a:
        far = np.hypot(x - cx, y - cy)
        inside = np.maximum(inside, q - far)
        height = np.maximum(height, .62 * np.sqrt(np.maximum(q * q - far * far, 0)))
    low, high = (a[:, 1] - r).min(), (a[:, 1] + r).max()
    k.setdefault("shade", .30 * smoothstep((y - low) / (high - low), .55, 1.05))
    p.lay(box, inside, height, colour, line=line, gap=k.pop("gap", .13), **k)
    for i in np.argsort(-r)[:curls]:                             # each big lobe rolls up on itself
        cx, cy, q = a[i]
        side = 1 if cx >= a[:, 0].mean() else -1
        c = curl(cx, cy + q * .05, q * .74, q * .16, -math.pi / 2 - side * .9, side * 1.15, 40)
        p.stroke(c, np.linspace(line * .35, line * 1.0, 40) * np.sin(np.linspace(.25, math.pi - .1, 40)) + line * .15)


def heap(rng, x, y, w, h):
    """Lobes for a heaped cloud with a flattish foot, centred on (x, y)."""
    n = max(4, int(round(w / h * 3.2)))
    out = []
    for i in range(n):
        u = (i + .5) / n * 2 - 1
        r = h * (.30 + .24 * (1 - u * u)) * rng.uniform(.82, 1.2)
        out.append((x + u * (w / 2 - r * .8), y + h * .30 - r * .55 - h * .34 * (1 - u * u) * rng.uniform(.7, 1.1), r))
    for i in range(max(2, n - 2)):
        u = (i + .5) / max(2, n - 2) * 2 - 1
        r = h * rng.uniform(.24, .32)
        out.append((x + u * (w / 2 - r * 1.3), y + h * .30 - r * .35, r))
    return out


def cloud_cover(pw, ph, empty, shut, f, theme, rng, thin=False):
    """Clouds over the parts of a map where `empty` is 1, keeping off `shut`. Returns an RGBA picture.

    Both masks may be small; `f` is the size of the lettering in pixels. `thin` ones are
    smaller and leave gaps, to look through.
    """
    g = (.95 if thin else 1.25) * f
    p = Plate(0, 0, pw / g, ph / g, g, theme, rng)
    h, w = empty.shape
    k = w / pw
    depth = cv2.distanceTransform((empty > .5).astype(np.uint8), cv2.DIST_L2, 5) / k / g
    table = cv2.integral(shut.astype(np.float32))
    white, grey = (255, 252, 246), (232, 224, 214)

    def clear(x, y, a, b):
        x0, x1 = (int(np.clip(v * g * k, 0, w)) for v in (x - a, x + a))
        y0, y1 = (int(np.clip(v * g * k, 0, h)) for v in (y - b, y + b))
        return table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0] < 1

    count, step = 0, 1.30
    for j in range(-1, int(ph / g / step) + 2):                  # from the back to the front
        x = rng.uniform(-3, 0)
        while x < pw / g + 2:
            y = (j + rng.uniform(-.25, .25)) * step
            a, b = int(np.clip(y * g * k, 0, h - 1)), int(np.clip(x * g * k, 0, w - 1))
            d = depth[a, b]
            wide = rng.uniform(3.4, 6.0) if d > 2.2 else min(rng.uniform(2.0, 3.6), 1.3 + 1.6 * d)      # small ones at the edge don't hide the land
            if d > .25:
                for _ in range(3):                               # a smaller one may fit where a big one doesn't
                    tall = wide * rng.uniform(.44, .56)
                    if clear(x, y, wide * .52, tall * .60):
                        far = float(np.clip(d / 7, 0, 1))
                        billow(p, heap(rng, x, y, wide, tall), mix(white, grey, .15 + .6 * rng.random()), 2 if wide > 3 else 1, line=.036, wash=1.0,
                               hatch=.62 - .18 * far, gap=.15)
                        count += 1
                        break
                    wide *= .62
            x += wide * rng.uniform(.62, .86)
    for _ in range(0 if thin else 80):                                          # plug what the rows left open
        bare = (cv2.resize(p.a, (w, h), interpolation=cv2.INTER_AREA) < .5) & (empty > .5) & (shut == 0)
        room = cv2.distanceTransform(np.pad(bare.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] / k / g
        a, b = np.unravel_index(int(room.argmax()), room.shape)
        if room[a, b] < .28:
            break
        tall = float(np.clip(1.9 * room[a, b], .7, 2.4))
        for shrink in (1, .8, .62, .5):
            if clear(b / k / g, a / k / g, tall * shrink * 1.0, tall * shrink * .60):
                break
        billow(p, heap(rng, b / k / g, a / k / g, 1.9 * tall * shrink, tall * shrink), mix(white, grey, .4), 1, line=.036, wash=1.0, hatch=.5, gap=.15)
        shut = shut.copy()
        cv2.circle(shut, (int(b), int(a)), max(2, int(.3 * tall * k * g)), 1, -1)     # never the same spot twice
        count += 1
    # The ink pales away from the edge, so a wide bank of them stays behind the map.
    deep = cv2.resize(np.clip(depth / 9, 0, 1).astype(np.float32), (p.w, p.h), interpolation=cv2.INTER_LINEAR)
    rgb = 1 - (1 - p.rgb) * (.80 - .38 * blur(deep, g))[..., None]
    im = np.dstack([rgb, np.clip(p.a * 1.3, 0, 1)])
    return Image.fromarray(np.uint8(np.clip(im[:ph, :pw], 0, 1) * 255 + .5), "RGBA"), count


# --------------------------------------------------------------------------
# The scene behind the nameplate
# --------------------------------------------------------------------------

def moon(p, x, y, r, colour):
    box, px, py = p.window(x - r, y - r, x + r, y + r)
    far = np.hypot(px - x, py - y)
    h = .55 * np.sqrt(np.maximum(r * r - far * far, 0))
    spots = []
    for _ in range(60):
        a, d, s = p.rng.uniform(0, 6.28), r * math.sqrt(p.rng.uniform(0, .72)), r * p.rng.uniform(.07, .22)
        if len(spots) > 9 or any(math.hypot(d * math.cos(a) - u, d * math.sin(a) - v) < 1.5 * (s + w) for u, v, w in spots):
            continue
        spots.append((d * math.cos(a), d * math.sin(a), s))
        q = np.hypot(px - x - d * math.cos(a), py - y - d * math.sin(a)) / s
        h += .30 * s * (np.exp(-((q - 1) / .3) ** 2) - .8 * (q < 1))
    dark = .55 * smoothstep((px - x) * .75 + (py - y) * .6, r * .05, r * .95)
    p.lay(box, r - far, h, colour, shade=dark, line=.05)


def mountain(p, peak=-8.5):
    rng = p.rng
    n = 60
    half = []
    for side in (-1, 1):
        t = np.linspace(0, 1, n)
        x = side * (1.25 + 14.0 * t ** 1.22)
        y = peak + 7.6 * t ** .86 + .20 * np.sin(t * 21 + side) * t + .30 * noise(rng, 2, n, 6, 3)[0] * (t > .04)
        half.append(np.stack([x, y], 1))
    crater = np.array([(-.75, peak + .26), (-.3, peak + .10), (.25, peak + .30), (.8, peak + .14)])
    outline = np.concatenate([half[0][::-1], crater, half[1]])
    box, inside = p.shape(outline)
    _, px, py = p.window(*outline.min(0), *outline.max(0))
    down = np.maximum(py - peak + .9, .05)
    a = px / down                                                # ridges run out from the summit
    wob = a + .10 * noise(rng, *px.shape, 1.6 * p.q, 3)
    ridge = np.abs(np.sin(wob * 5.2)) * .6 + np.abs(np.sin(wob * 11 + 1)) * .3 + .12 * noise(rng, *px.shape, .5 * p.q, 3)
    heat = np.exp(-np.clip(py - peak, 0, None) / 2.0)[..., None]
    colour = np.array(ASH, np.float32) * (1 - heat * .75) + np.array(RED, np.float32) * heat * .75
    p.lay(box, inside, ridge * np.minimum(down, 5) * .24, colour, shade=.10, line=.065)
    # Fire in the crater, and running down the gullies.
    runs = ((-.35, -2.6, 5.6), (.30, 1.3, 6.2), (.62, 4.7, 6.4), (-.62, -5.8, 6.0), (.0, -.6, 3.6))
    for x0, x1, fall in runs:
        t = np.linspace(0, 1, 46)
        x = x0 + (x1 - x0) * t ** 1.2 + .22 * np.sin(t * 13 + x1) * t ** .5
        y = peak + .25 + fall * t
        w = (.30 - .17 * t) * (1 + .3 * np.sin(t * 17 + x0 * 9))
        line = np.stack([x, y], 1)
        p.stroke(line, w + .13)
        p.stroke(line, w, EMBER)
        p.stroke(line[:34], w[:34] * .42, (250, 196, 92))
        if fall > 5:                                             # a branch
            i = 20
            b = np.stack([x[i] + np.sign(x1) * 1.3 * t, y[i] + 2.2 * t + .10 * np.sin(t * 12)], 1)
            p.stroke(b, .17 - .10 * t)
            p.stroke(b, .10 - .07 * t, EMBER)
    p.area([(-1.05, peak + .06), (-.6, peak - .16), (0, peak - .05), (.6, peak - .20), (1.05, peak + .06), (.7, peak + .42), (0, peak + .52), (-.7, peak + .42)], (250, 180, 70), relief=.05)


def plume(p, peak=-8.5):
    """Smoke going up and spreading to both sides, lit red from below."""
    rng, smoke = p.rng, (238, 222, 194)
    y = peak - .1
    sets = []
    for side in (-1, 1):                                         # drifting off, thinner and thinner
        for x, dy, w, h, red in ((7.6, 1.75, 3.2, 1.05, .0), (6.0, 2.35, 4.2, 1.6, .05), (3.6, 2.75, 4.6, 2.2, .13)):
            sets.append((heap(rng, side * x, y - dy, w, h), red))
    sets.append((heap(rng, 0, y - 2.85, 5.6, 2.4), .20))
    sets.append(([(-1.05, y - 1.80, .82), (1.0, y - 1.90, .86), (0, y - 2.05, .98), (-.5, y - 1.4, .7), (.55, y - 1.4, .7)], .42))
    sets.append(([(-.55, y - .95, .60), (.55, y - 1.05, .64), (0, y - .60, .62)], .68))
    for lobes, red in sets:
        billow(p, lobes, mix(smoke, (196, 92, 58), red), 3, line=.05)
    for _ in range(46):                                          # sparks
        a, d = rng.normal(0, .62), rng.uniform(.9, 4.6)
        x, yy = math.sin(a) * d * 1.5, y - math.cos(a) * d * .55 + rng.uniform(0, 1.2)
        p.ball(x, yy, rng.uniform(.035, .085), EMBER if rng.random() < .7 else GOLD, line=.018)


def fungus(p, x, foot, tall, wide, cap, lean=0.0, windows=0):
    """A mushroom as tall as a tower. With `windows` somebody lives in it."""
    top = foot - tall
    X = x + lean
    stem = smooth([(x - lean * .4, foot), (x + lean * .1, foot - tall * .35), (X - lean * .1, foot - tall * .7), (X, top + wide * .10)], 40)
    thick = wide * .135
    p.strap(stem, lambda u: thick * (1.75 - 1.15 * np.sin(np.clip(u, 0, 1) * math.pi / 2) + .25 * (u > .9)), mix(BONE, ASH, .18), angle=1.45, gap=.10)
    for k in range(3):                                           # roots
        q = (k - 1) * thick * 1.6
        p.strap(smooth([(x - lean * .4 + q * .3, foot - .5), (x - lean * .4 + q * .9, foot - .15), (x - lean * .4 + q * 1.7, foot + .05)], 14), lambda u: thick * .55 * (1 - .8 * u), mix(BONE, ASH, .25), line=.035)
    # The gills, seen from a little below.
    under = oval(wide * .93, wide * .20) + [X, top + wide * .02]
    p.area(under, mix(cap, DARK, .45), relief=.02, shade=.25)
    for v in np.linspace(-.94, .94, 19):
        p.stroke([(X + v * .2 * wide, top + wide * .08), (X + v * wide * .90, top + wide * (.02 + .185 * math.sqrt(1 - v * v)))], .026, mix(BONE, cap, .35))
    # The cap: a hood that droops at the rim.
    t = np.linspace(-1, 1, 70)
    dome = np.stack([X + t * wide, top + wide * .06 - wide * .66 * (1 - np.abs(t) ** 2.3) ** .62 + wide * .02 * np.sin(t * 9)], 1)
    rim = np.stack([X + t[::-1] * wide, top + wide * (.06 + .035 * np.abs(np.sin(t * 12)) - .10 * (1 - t * t))], 1)
    outline = np.concatenate([dome, rim])
    box, inside = p.shape(outline)
    _, px, py = p.window(*outline.min(0), *outline.max(0))
    u, v = (px - X) / wide, (py - top) / wide
    height = wide * .52 * np.sqrt(np.clip(1 - u * u - np.clip(v + .05, -1, 0) ** 2 * 1.4, 0, 1))
    fold = u / np.sqrt(np.clip(1.02 - np.clip(-v / .66, 0, 1) ** 2, .05, 1))     # ribs run from the crown to the rim
    height += .045 * wide * np.abs(np.cos(fold * 10)) ** .5
    ring = np.sin((-v + .30 * u * u) * 30 + 1.5 * np.sin(fold * 5))
    paint = np.array(cap, np.float32) * (1 + .13 * ring - .22 * smoothstep(-v, .05, .60))[..., None]
    paint = paint + (np.array(mix(BONE, cap, .25), np.float32) - paint) * (.55 * np.exp(-((v - .02 + .12 * u * u) / .07) ** 2))[..., None]
    p.lay(box, inside, height, paint, line=.06)
    for i in range(9):                                           # threads trailing from the rim
        a = (i - 4) / 4.4 + p.rng.uniform(-.06, .06)
        long = wide * p.rng.uniform(.16, .52) * (.5 + .5 * abs(a))
        x0, y0 = X + a * wide * .95, top + wide * (.13 - .07 * a * a)
        q = np.linspace(0, 1, 14)
        p.stroke(np.stack([x0 + .05 * wide * np.sin(q * 4 + i), y0 + long * q], 1), np.linspace(.055, .02, 14), mix(cap, DARK, .45))
        p.ball(x0 + .05 * wide * math.sin(4 + i), y0 + long, .045, GOLD, line=.018)
    at = lambda q: stem[int(q * (len(stem) - 1))]
    for i in range(windows):
        cx, cy = at(.30 + .22 * i)
        p.area(oval(thick * .34, thick * .55) + [cx + thick * (.25 if i % 2 else -.2), cy], (250, 200, 96), bevel=.05, relief=-.05, line=.045, hatch=0)
    if windows:                                                  # a ledge, and shelves growing from the stem
        for q, side in ((.36, 1), (.62, -1)):
            cx, cy = at(q)
            r = thick * 1.7
            s = np.linspace(0, math.pi, 20)
            p.area(np.stack([cx + side * thick * .9 + r * np.cos(s) * .9, cy - r * .55 * np.sin(s)], 1), cap, bevel=.12, relief=.12, line=.045)


def dome_house(p, x, foot, tall, wide):
    """A tower of rounded storeys under a pointed dome."""
    wall = mix(BONE, (178, 128, 84), .55)
    y = foot
    for i, k in enumerate((1.0, .80, .60)):
        h, w = tall * (.30 - .04 * i), wide * k
        box, inside = p.shape([(x - w, y), (x - w * .93, y - h), (x + w * .93, y - h), (x + w, y)])
        _, px, _ = p.window(x - w, y - h, x + w, y)
        p.lay(box, inside, w * .8 * np.sqrt(np.clip(1 - ((px - x) / w) ** 2, 0, 1)), wall, angle=1.5, line=.045)
        for v in (-.45, .15, .62)[:3 - (i > 1)]:
            p.area(oval(.10, .19) + [x + v * w, y - h * .45], (250, 196, 92) if (i + (v > 0)) % 2 else DARK, relief=0, bevel=.03, line=.03, hatch=0)
        y -= h
        p.area(oval(w * 1.10, .10, 3) + [x, y], RED, bevel=.06, relief=.06, line=.035)
    w = wide * .56
    t = np.linspace(0, 1, 24)
    prof = w * (1 + .16 * np.sin(t * math.pi)) * (1 - t ** 1.9) ** .75
    right = np.stack([x + prof, y - t * tall * .26], 1)
    left = np.stack([x - prof, y - t * tall * .26], 1)
    onion = np.concatenate([left, right[::-1]])
    box, inside = p.shape(onion)
    _, px, _ = p.window(*onion.min(0), *onion.max(0))
    p.lay(box, inside, w * .8 * np.sqrt(np.clip(1 - ((px - x) / w / 1.2) ** 2, 0, 1)), RED, line=.05)
    p.stroke([(x, y - tall * .24), (x, y - tall * .40)], [.09, .03])
    p.ball(x, y - tall * .33, .085, GOLD)


# --------------------------------------------------------------------------
# The nameplate
# --------------------------------------------------------------------------

def shell_end(p, side):
    """Overlapping plates like an insect's tail, with a pair of mandibles."""
    s = side
    for up in (-1, 1):
        horn = smooth([(s * 17.6, up * 1.1), (s * 19.9, up * 2.55), (s * 21.5, up * 1.9), (s * 21.75, up * .55)], 60)
        p.strap(horn, lambda u: .52 * (1 - u) ** .75 + .03, BONE, line=.06, gap=.10)
        for q in (.28, .44, .58):                                # barbs
            x, y = horn[int(q * 59)]
            p.leaf([(x, y), (x + s * .12, y + up * .40), (x + s * .42, y + up * .72)], .12, BONE, line=.035)
    for i, (x, h) in enumerate(((19.0, 1.30), (18.05, 1.88), (17.0, 2.42), (15.8, 2.92))):
        colour = mix((188, 134, 78), (112, 62, 36), .15 + .55 * (i % 2))
        for up in (-1, 1):                                       # a thorn at each corner
            p.leaf(smooth([(s * (x - .1), up * (h - .35)), (s * (x + .45), up * (h + .25)), (s * (x + 1.0), up * (h + .55))], 14), .20, BONE, line=.045)
        plate = oval(1.62, h, 1.72) + [s * x, 0]
        box, inside = p.shape(plate)
        _, px, py = p.window(*plate.min(0), *plate.max(0))
        away = np.arctan2(py, (px - s * (x - 2.6)) * s)          # grooves fan out from where it is joined
        ribs = .10 * np.abs(np.cos(away * 7.5)) ** .6
        p.lay(box, inside, .55 * np.sqrt(np.clip(1 - ((px - s * x) / 1.55) ** 2 * .9 - (py / h) ** 2 * .5, 0, 1)) + ribs, colour, line=.075)
        p.lines(plate, .15, width=.050, colour=(92, 34, 22))
        p.lines(plate, .25, width=.030, colour=(92, 34, 22))


def nameplate(p):
    a, b = 15.6, 3.0
    for i in range(23):                                          # a crest of spines along the top, teeth below
        x = (i - 11) * 1.30
        tall = .62 + .45 * (i % 2)
        for up in (-1, 1):
            y = up * (b * (1 - (abs(x) / a) ** 5) ** (1 / 5) - .14)
            h = tall * (1 if up < 0 else .62)
            p.area([(x - .34, y), (x - .10, y + up * h * .55), (x + .05, y + up * h), (x + .16, y + up * h * .5), (x + .34, y)], BONE if i % 2 else RED, bevel=.14, relief=.14, line=.045)
    ring = oval(a, b, 5.0, 400)
    hole = oval(a - .72, b - .62, 5.0, 400)
    box, inside = p.area(ring, mix(GOLD, (150, 96, 46), .45), holes=[hole], bevel=.24, relief=.24, line=.08)
    field = oval(a - .64, b - .54, 5.0, 400)
    box, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    glow = np.exp(-(px / 9.5) ** 2 - (py / 2.0) ** 2)[..., None]
    lacquer = np.array(DARK, np.float32) * (1 - glow * .72) + np.array((150, 44, 26), np.float32) * glow * .72
    grain = .020 * np.sin(px * 5 + 1.6 * np.sin(py * 2.3 + px * .7)) + .03 * noise(p.rng, *px.shape, .8 * p.q, 3)
    p.lay(box, inside, grain, lacquer, shade=.32 * np.exp(-np.clip(inside, 0, None) / .22), line=.06, wash=1.0, gap=.09, hatch=.5)
    p.lines(field, .20, width=.045, colour=GOLD)
    p.lines(field, .31, width=.022, colour=GOLD)
    # Studs and slashes round the rim, in place of writing.
    mid = oval(a - .36, b - .31, 5.0, 1600)
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
    n = 104
    for i in range(n):
        q = i / n * run[-1]
        o = np.array([np.interp(q, run, mid[:, k]) for k in (0, 1)])
        e = np.array([np.interp(q + .1, run, mid[:, k]) for k in (0, 1)]) - o
        e = e / max(1e-6, np.hypot(*e))
        s = np.array([-e[1], e[0]])
        if i % 4 == 0:
            p.ball(*o, .125, RED, line=.03)
        elif i % 4 == 2:
            p.stroke([o - s * .15, o + s * .15], .055), p.stroke([o - s * .15 + e * .11, o + s * .02 + e * .11], .045)
        else:
            p.stroke([o - s * .13 - e * .09, o + s * .13 + e * .09], [.065, .03])


def lettering(p, text, wide, tall, face, plain=False):
    """The name in raised gold on a dark edge: in capitals, the first and last larger, or `plain` as it is written."""
    size = 400
    big, small = (ImageFont.truetype(str(face), v) for v in (round(size * 1.34), size))
    im = Image.new("L", (size * 14, size * 3))
    d, x, base = ImageDraw.Draw(im), size // 2, round(size * 1.75)
    letters = text.upper()
    if plain:
        d.text((x, base), text, font=big, fill=255, anchor="ls")
        letters = ""
    for i, c in enumerate(letters):
        end = i in (0, len(letters) - 1)
        font = big if end else small
        d.text((x, base + (size * .125 if end else 0)), c, font=font, fill=255, anchor="ls")
        x += d.textlength(c, font=font) + size * (-.05 if i == 0 else .05 if c in "OR" else .09)
    im = im.crop(im.getbbox())
    k = min(wide * p.q / im.width, tall * p.q / im.height)
    pad = int(.5 * p.q)
    m = np.pad(np.asarray(im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS), np.float32) / 255, pad)
    fat = lambda v: cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(v * p.q)) + 1,) * 2))
    y = .04
    p.raised(fat(.20), .07, y + .10, (26, 10, 10), relief=0, line=0, wash=1.0, hatch=0)
    p.raised(fat(.10), 0, y, (196, 74, 34), relief=.03, line=.03, wash=1.0, hatch=0)
    letter = fat(.02)
    v = np.linspace(0, 1, letter.shape[0], dtype=np.float32)[:, None, None]
    gold = np.array((255, 226, 150), np.float32) * (1 - v) + np.array((226, 138, 44), np.float32) * v
    p.raised(letter, 0, y, np.broadcast_to(gold, letter.shape + (3,)), relief=.13, line=.034, wash=1.0, hatch=.35)


def ribbon(p, text, y, half, face):
    """A strip of parchment for the small line above the name."""
    h = .66
    s = np.linspace(-1, 1, 60)
    arc = lambda u: y + .42 * u * u
    for side in (-1, 1):                                         # the ends, folded behind
        t = np.linspace(0, 1, 30)
        x = side * (half - .75 + 2.6 * t)
        c = arc(1.0) + .46 + .16 * np.sin(t * 4)
        end = np.concatenate([np.stack([x, c - h * .92], 1), [(x[-1] - side * .55, c[-1])], np.stack([x, c + h * .92], 1)[::-1]])
        p.area(end, mix(BONE, RED, .28), bevel=.10, relief=.06, shade=.10)
        p.area([(side * half, arc(1) + h), (side * (half - .75), arc(1) + h), (side * (half - .75), arc(1) + h + .42)], DARK, relief=0)
    band = np.concatenate([np.stack([s * half, arc(s) - h], 1), np.stack([s * half, arc(s) + h], 1)[::-1]])
    p.area(band, (240, 220, 176), bevel=.12, relief=.08, hatch=.5, line=.06)
    for o in (-1, 1):
        p.stroke(np.stack([s * (half - .12), arc(s) + o * (h - .15)], 1), .05, RED)
    font = ImageFont.truetype(str(face), round(1.16 * p.q))
    d = ImageDraw.Draw(Image.new("L", (8, 8)))
    gap = .035 * p.q
    room, wide = (2 * half - .7) * p.q, d.textlength(text, font=font) + gap * (len(text) - 1)
    if wide > room:                                              # a wide font has to be set smaller
        font, gap = ImageFont.truetype(str(face), round(1.16 * p.q * room / wide)), gap * room / wide
    x = -(d.textlength(text, font=font) + gap * (len(text) - 1)) / 2
    for c in text:                                               # each letter turned to follow the bend
        w = d.textlength(c, font=font)
        at = (x + w / 2) / p.q
        n = int(2.4 * p.q)
        im = Image.new("L", (n, n))
        ImageDraw.Draw(im).text((n / 2, n / 2 + .30 * p.q), c, font=font, fill=255, anchor="ms")
        im = im.rotate(-math.degrees(math.atan(.84 * at / half / half)), Image.BICUBIC)
        a = (np.asarray(im, np.float32) / 255)[..., None]
        r, q = int((arc(at / half) - p.y0) * p.q - n / 2), int((at - p.x0) * p.q - n / 2)
        part = p.rgb[r:r + n, q:q + n]
        part[:] = part * (1 - a) + np.array((112, 24, 18), np.float32) / 255 * a
        x += w + gap


def lantern(p, x, y, drop, r, colour):
    """A paper lantern on a cord."""
    c = y + drop + r * 1.1
    p.strap([(x, y), (x + .03, y + drop * .5), (x, c - r)], .045, DARK, line=.02)
    body = oval(r * .92, r * 1.05, 2.5) + [x, c]
    box, inside = p.shape(body)
    _, px, py = p.window(*body.min(0), *body.max(0))
    u = np.clip((px - x) / (r * .92 * np.sqrt(np.clip(1 - ((py - c) / r / 1.12) ** 2, .1, 1))), -1, 1)
    lit = np.exp(-((px - x) ** 2 + (py - c - r * .15) ** 2) / (r * .62) ** 2)[..., None]
    paper = np.array(colour, np.float32) * (1 - lit) + np.array((255, 214, 120), np.float32) * lit
    p.lay(box, inside, .05 * np.abs(np.cos(np.arcsin(u) * 4)) + .25 * r * np.sqrt(np.clip(1 - u * u, 0, 1)), paper, line=.05, hatch=.5, gap=.10)
    for v in (-.66, -.33, 0, .33, .66):
        t = np.linspace(-1, 1, 24)
        p.stroke(np.stack([x + r * .92 * v * np.sqrt(1 - (t * .98) ** 2), c + t * r * 1.03], 1), .026)
    for up in (-1, 1):
        p.area(oval(r * .50, r * .16, 3) + [x, c + up * r * 1.02], DARK, bevel=.06, relief=.06, line=.03)
    p.ball(x, c + r * 1.28, r * .13, GOLD, line=.03)
    for v in (-.12, 0, .12):
        p.stroke([(x + v * r * .5, c + r * 1.35), (x + v * r * 1.6, c + r * 1.95)], [.045, .02], RED)


def scarab(p, x, y, s):
    """A beetle with its wings out, to close the plate below."""
    for side in (-1, 1):
        for i, (a, long, c) in enumerate(((.16, 3.0, RED), (-.10, 2.75, GOLD), (-.38, 2.25, (76, 116, 112)))):
            t = np.linspace(0, 1, 20)
            th = a + .50 * t
            pts = np.stack([x + side * (.35 * s + long * s * t * np.cos(th * .8)), y - s * .15 - long * s * t * np.sin(th - .35) * .9], 1)
            p.leaf(pts, .36 * s, c, 0, line=.05)
            p.stroke(pts[2:-3], .022)
        for q in (.05, .45, .85):                                # legs
            p.strap(smooth([(x + side * .4 * s, y + q * s * .7), (x + side * (1.0 + .1 * q) * s, y + (q * .8 + .12) * s), (x + side * (1.05 - .1 * q) * s, y + (q * .8 + .62) * s)], 16), lambda u: .070 * s * (1.2 - .8 * u), DARK, line=.022)
    p.ball(x, y + .28 * s, .62 * s, (76, 116, 112), ry=.88 * s, line=.06)
    p.stroke([(x, y - .35 * s), (x, y + 1.12 * s)], .045)
    for k in (-1, 1):
        t = np.linspace(-.8, .8, 16)
        p.stroke(np.stack([x + k * .33 * s * np.sqrt(1 - t * t), y + .28 * s + t * .86 * s], 1), .024)
    p.ball(x, y - .52 * s, .50 * s, RED, ry=.30 * s, line=.055)
    p.ball(x, y - .90 * s, .27 * s, DARK, ry=.22 * s, line=.045)
    for k in (-1, 1):
        p.stroke(smooth([(x + k * .12 * s, y - 1.02 * s), (x + k * .36 * s, y - 1.30 * s), (x + k * .20 * s, y - 1.48 * s)], 14), np.linspace(.09, .03, len(smooth([(0, 0), (1, 1), (2, 1)], 14))))
    p.ball(x, y - .52 * s, .15 * s, (250, 200, 96), line=.03)


def morrowind(p, name, over, fonts):
    rng = p.rng
    peak = -8.5
    for i in range(72):                                          # rays of light from the fire
        a = -math.pi / 2 + (i - 35.5) / 35.5 * 1.62
        r0, r1 = .9, 6.4 + 2.2 * (i % 2) - 1.2 * (i % 3 == 0)
        pts = [(math.cos(a) * r * 1.55, peak + .6 + math.sin(a) * r * .60) for r in (r0, (r0 + r1) / 2, r1)]
        p.stroke(pts, [.02, .065, .012], mix(RED, GOLD, .35 + .3 * (i % 2)))
    moon(p, -9.9, -8.9, 1.75, (204, 120, 88))
    moon(p, 9.5, -9.6, 1.0, (232, 214, 184))
    plume(p, peak)
    mountain(p, peak)
    for x, s in ((-12.6, 1), (12.9, 1)):                         # haze along its foot
        billow(p, heap(rng, x, -3.6, 6.4, 2.5), (236, 222, 196), 3)
    fungus(p, -19.4, -1.2, 4.7, 1.75, MOSS, -.25)
    fungus(p, -13.2, -2.2, 3.5, 1.25, (176, 108, 70), .25)
    fungus(p, -16.5, -1.8, 7.3, 2.75, DUSK, .30, 3)
    fungus(p, 19.5, -1.2, 5.2, 1.85, (176, 108, 70), .25)
    fungus(p, 13.3, -2.2, 3.1, 1.15, MOSS, -.15)
    fungus(p, 16.6, -1.8, 6.6, 2.45, mix(RED, DUSK, .35), -.30, 3)
    dome_house(p, -9.7, -2.4, 4.3, 1.05)
    dome_house(p, 9.9, -2.4, 4.7, 1.12)
    dome_house(p, -7.5, -2.4, 2.9, .75)
    dome_house(p, 7.7, -2.4, 3.1, .80)
    for x, w in ((-20.2, 3.4), (20.3, 3.4), (-17.2, 4.2), (17.3, 4.4), (-13.4, 3.6), (13.5, 3.8)):
        billow(p, heap(rng, x, -1.6 if abs(x) > 19 else -2.75, w, 1.6), (244, 230, 202), 2)
    for x, drop, r, c in ((-13.3, .35, .72, (206, 96, 48)), (-10.3, .75, .60, (214, 160, 84)), (-7.5, .25, .52, (150, 110, 130)),
                          (13.3, .35, .72, (206, 96, 48)), (10.3, .75, .60, (214, 160, 84)), (7.5, .25, .52, (150, 110, 130))):
        lantern(p, x, 2.75, drop, r, c)
    for s in (-1, 1):
        shell_end(p, s)
    nameplate(p)
    lettering(p, name, 27.4, 4.15, fonts / "Pelagiad.ttf")
    ribbon(p, over, -3.95, 5.6, fonts / "Pelagiad.ttf")
    scarab(p, 0, 3.95, 1.05)


# --------------------------------------------------------------------------
# The Kingdom of Anvil
# --------------------------------------------------------------------------

SEA, DEEP, TILE, STONE, CREAM = (86, 146, 152), (12, 62, 76), (190, 88, 52), (226, 208, 172), (246, 236, 208)
PINE, OCHRE = (84, 104, 66), (206, 166, 104)


def paste(p, name, x, foot, wide, flip=False):
    """One of the fillers' engravings, standing on `foot`."""
    im = fillers.engraved(name, p.t, 60)
    k = wide * p.q / im.width
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    q = np.asarray(im, np.float32) / 255
    top, left = int((foot - p.y0) * p.q) - im.height, int((x - p.x0) * p.q - im.width / 2)
    part = slice(max(0, top), min(p.h, top + im.height)), slice(max(0, left), min(p.w, left + im.width))
    q = q[part[0].start - top:part[0].stop - top, part[1].start - left:part[1].stop - left]
    a, under = np.clip(q[..., 3:] * 1.25, 0, 1), p.a[part][..., None]
    total = a + under * (1 - a)
    p.rgb[part] = (q[..., :3] * a + p.rgb[part] * under * (1 - a)) / np.maximum(total, 1e-4)
    p.a[part] = total[..., 0]


def breakers(p, y, x0, x1, step, high, colour, turn=0.0):
    """A row of curling waves, all rolling the same way."""
    n = max(2, round((x1 - x0) / step))
    step = (x1 - x0) / n
    top = []
    for i in range(n):
        x = x0 + i * step
        for u, v in ((0, .0), (.22, .16), (.45, .52), (.62, .86), (.80, 1.0), (.98, .90), (1.06, .62), (.96, .50), (.86, .56), (.84, .34), (.90, .12)):
            top.append((x + u * step, y - high * v * (1 + .12 * math.sin(i * 1.7 + turn))))
    u = np.linspace(1, -1, 80)                                   # its ends turn up, so the sea has a rounded foot
    keel = np.stack([(x0 + x1) / 2 + u * (x1 - x0) / 2, y + 1.7 * (1 - np.abs(u) ** 7) ** .8], 1)
    outline = np.concatenate([smooth(top, len(top) * 5), keel])
    box, inside = p.shape(outline)
    _, px, py = p.window(*outline.min(0), *outline.max(0))
    lift = .10 * np.sin((py - y) * 9 + .8 * np.sin(px * 2.2 + turn))
    p.lay(box, inside, lift, colour, shade=.12 * smoothstep(py, y, y + 1.2), line=.05, angle=1.5)
    for i in range(n):                                           # foam in the crook, and a line up the back
        x, h = x0 + i * step, high * (1 + .12 * math.sin(i * 1.7 + turn))
        for u, v, q in ((1.02, .50, .075), (1.10, .36, .055), (.95, .33, .045)):
            p.ball(x + u * step, y - h * v, q * high * 1.6, CREAM, line=.02)
        p.stroke(smooth([(x + .18 * step, y + .05), (x + .50 * step, y - h * .36), (x + .74 * step, y - h * .74)], 16), np.linspace(.015, .05, len(smooth([(0, 0), (1, 1), (2, 1)], 16))), CREAM)


def house(p, x, foot, w, h, wall, roof, side=1):
    """A house with a tiled roof, its gable to one side."""
    p.area([(x - w, foot), (x - w, foot - h), (x + w, foot - h), (x + w, foot)], wall, relief=.02, line=.04, angle=1.5, shade=.05)
    g = x + side * w * .45                                       # the gable end
    p.area([(g - w * .55, foot), (g - w * .55, foot - h), (g, foot - h - w * .62), (g + w * .55, foot - h), (g + w * .55, foot)], mix(wall, CREAM, .4), relief=.03, line=.04)
    far = x - side * w * 1.08
    roofing = [(g, foot - h - w * .80), (g - side * w * .66, foot - h + .05), (far, foot - h + .05), (far + side * w * .30, foot - h - w * .80)]
    box, inside = p.shape(roofing)
    _, px, _ = p.window(*np.min(roofing, 0), *np.max(roofing, 0))
    p.lay(box, inside, .05 * np.abs(np.sin(px * 12)), roof, line=.045, hatch=.7)
    p.stroke([(g - side * w * .66, foot - h + .06), (g, foot - h - w * .80), (g + side * w * .66, foot - h + .06)], .085, mix(roof, DARK, .35))
    p.area(oval(w * .11, h * .15) + [g, foot - h * .62], DARK, relief=0, line=.02, hatch=0)
    for u in (.55, 1.05):
        q = g - side * w * u
        if h > .7 and u > .8:
            p.area(oval(w * .09, h * .13, 4) + [q, foot - h * .60], (250, 204, 110), relief=0, line=.025, hatch=0)


def keep(p, x, foot, w, h, roof=None):
    """A round stone tower, with battlements or a cone of tiles."""
    box, inside = p.shape([(x - w, foot), (x - w * .92, foot - h), (x + w * .92, foot - h), (x + w, foot)])
    _, px, py = p.window(x - w, foot - h, x + w, foot)
    p.lay(box, inside, w * .75 * np.sqrt(np.clip(1 - ((px - x) / w) ** 2, 0, 1)) + .012 * np.sin(py * 22), STONE, angle=1.5, line=.045)
    p.area([(x - w * 1.15, foot - h), (x - w * 1.15, foot - h - .30 * w), (x + w * 1.15, foot - h - .30 * w), (x + w * 1.15, foot - h)], STONE, relief=.05, line=.04)
    top = foot - h - .30 * w
    if roof:
        t = np.linspace(-1, 1, 20)
        cone = np.concatenate([np.stack([x + t * w * 1.28, top + .10 * w * (1 - t * t)], 1), [(x, top - w * 2.1)]])
        box, inside = p.shape(cone)
        _, px, _ = p.window(*cone.min(0), *cone.max(0))
        p.lay(box, inside, w * .9 * np.sqrt(np.clip(1 - ((px - x) / w / 1.3) ** 2, 0, 1)), roof, line=.05)
        p.stroke([(x, top - w * 2.0), (x, top - w * 3.0)], .045)
        p.area(smooth([(x, top - w * 3.0), (x + w * .8, top - w * 2.95), (x + w * 1.5, top - w * 2.72), (x + w * .8, top - w * 2.62), (x, top - w * 2.55)], 20), (24, 104, 116), relief=.03, line=.03)
    else:
        for i in range(4):
            u = x + (i - 1.5) * w * .66
            p.area([(u - w * .19, top), (u - w * .19, top - w * .38), (u + w * .19, top - w * .38), (u + w * .19, top)], STONE, relief=.03, line=.035)
    for v in (.35, .70):
        p.area(oval(w * .13, w * .30) + [x - w * .1, foot - h * v], DARK, relief=0, line=.025, hatch=0)


def cypress(p, x, foot, h):
    t = np.linspace(0, 1, 24)
    half = h * .115 * np.sin(np.clip(t * .96 + .04, 0, 1) * math.pi) ** .75 * (1.25 - .7 * t)
    p.stroke([(x, foot), (x, foot - h * .12)], .10)
    left, right = np.stack([x - half, foot - h * (.06 + .94 * t)], 1), np.stack([x + half, foot - h * (.06 + .94 * t)], 1)
    p.area(np.concatenate([left, right[::-1]]), PINE, bevel=h * .08, relief=h * .09, line=.045)


def umbrella(p, x, foot, h, lean=0.0):
    """A stone pine."""
    trunk = smooth([(x, foot), (x + lean * .3, foot - h * .4), (x + lean, foot - h * .82)], 20)
    p.strap(trunk, lambda u: h * .030 * (1.4 - .5 * u), (128, 86, 58), line=.035)
    for u in (-1, 1):
        p.strap(smooth([(x + lean * .75, foot - h * .62), (x + lean + u * h * .14, foot - h * .76), (x + lean + u * h * .24, foot - h * .86)], 12), h * .014, (128, 86, 58), line=.03)
    X, Y = x + lean, foot - h * .90
    billow(p, [(X - h * .27, Y, h * .10), (X + h * .27, Y, h * .10), (X - h * .14, Y - h * .05, h * .12), (X + h * .14, Y - h * .05, h * .12), (X, Y - h * .08, h * .13), (X, Y + h * .01, h * .10)], PINE, 0, line=.045)


def sunset(p, x, y, r):
    for i in range(60):
        a = -math.pi * (i + .5) / 60
        far = r * (2.35 + .55 * (i % 2) + .25 * math.sin(i * 2.1))
        pts = [(x + math.cos(a) * d * 1.75, y + math.sin(a) * d * .49) for d in (r * .5, (r + far) / 2, far)]
        p.stroke(pts, [.03, .085, .012], mix(GOLD, TILE, .25 + .5 * (i % 2)))
    p.ball(x, y, r, (244, 190, 92), line=.07, hatch=.35)
    for k in (.80, .60):
        p.stroke(oval(r * k, r * k, 2, 90) + [x, y], .03, mix(GOLD, TILE, .4))


def town(p):
    """Houses climbing to the castle, behind a sea wall."""
    rng = p.rng
    hill = smooth([(-13.5, -1.6), (-10.5, -3.1), (-7.4, -4.6), (-3.6, -6.0), (0, -6.4), (3.8, -5.9), (7.6, -4.5), (10.6, -3.0), (13.6, -1.6)], 60)
    p.area(hill, OCHRE, bevel=.8, relief=.35, line=.06)
    top = lambda x: float(np.interp(x, hill[:, 0], hill[:, 1]))
    # The castle: a hall between towers.
    keep(p, -2.0, top(-2) + .3, .50, 2.2, TILE)
    keep(p, 2.0, top(2) + .3, .50, 2.2, TILE)
    p.area([(-1.7, top(0) + .5), (-1.7, top(0) - 1.35), (1.7, top(0) - 1.35), (1.7, top(0) + .5)], STONE, relief=.04, line=.05, angle=1.5)
    for i in range(6):
        u = (i - 2.5) * .56
        p.area([(u - .17, top(0) - 1.33), (u - .17, top(0) - 1.62), (u + .17, top(0) - 1.62), (u + .17, top(0) - 1.33)], STONE, relief=.03, line=.035)
    keep(p, 0, top(0) + .3, .74, 2.75, TILE)
    walls = (STONE, (236, 214, 178), (222, 186, 148), CREAM)
    for x, h in ((-10.9, 2.5), (-6.6, 2.7), (6.9, 2.8), (11.0, 2.4)):
        cypress(p, x, top(x) + .35, h)
    for level, (n, wide, down) in enumerate(((7, 5.2, .75), (10, 8.0, 1.35), (13, 10.6, 1.75))):
        for i in range(n):
            x = (i / (n - 1) * 2 - 1) * wide + rng.uniform(-.14, .14)
            if level == 0 and abs(x) < 1.1:
                continue
            foot = min(-1.6, top(x) + down)
            house(p, x, foot, rng.uniform(.50, .66), rng.uniform(.62, 1.0), walls[int(rng.integers(4))], mix(TILE, (160, 62, 40), rng.uniform(0, .7)), 1 if x < 0 else -1)
    keep(p, -4.4, top(-4.4) + .9, .34, 2.0, (24, 104, 116))      # a chapel or two
    keep(p, 5.2, top(5.2) + 1.0, .34, 1.9, (24, 104, 116))
    # The sea wall, with its towers and a water gate.
    p.area([(-12.4, -1.2), (-12.4, -2.95), (12.4, -2.95), (12.4, -1.2)], mix(STONE, OCHRE, .25), relief=.02, line=.05, angle=1.5)
    for i in range(40):
        u = -12.1 + i * .62
        p.area([(u - .16, -2.92), (u - .16, -3.20), (u + .16, -3.20), (u + .16, -2.92)], STONE, relief=.02, line=.03)
    for x in (-12.4, -8.6, 8.6, 12.4):
        keep(p, x, -1.3, .52, 2.15)


def anchor(p, x, y, s):
    """An iron anchor on a short cable."""
    iron = (92, 104, 110)
    p.strap(smooth([(x, y - .9 * s), (x + .08 * s, y - .45 * s), (x, y - .1 * s)], 14), .055, STONE, line=.02)
    ring = oval(.20 * s, .20 * s, 2, 60) + [x, y + .08 * s]
    p.area(ring, iron, holes=[oval(.11 * s, .11 * s, 2, 40) + [x, y + .08 * s]], relief=.05, bevel=.05, line=.03)
    p.strap([(x, y + .25 * s), (x, y + 1.0 * s), (x, y + 1.75 * s)], lambda u: .10 * s * (.8 + .5 * u), iron, line=.035)
    p.strap([(x - .45 * s, y + .48 * s), (x, y + .48 * s), (x + .45 * s, y + .48 * s)], .075 * s, (150, 102, 62), line=.03)
    for k in (-1, 1):
        p.strap(smooth([(x, y + 1.78 * s), (x + k * .45 * s, y + 1.66 * s), (x + k * .74 * s, y + 1.20 * s)], 20), lambda u: .10 * s * (1.2 - .5 * u), iron, line=.035)
        p.area([(x + k * .52 * s, y + 1.28 * s), (x + k * .80 * s, y + .92 * s), (x + k * .94 * s, y + 1.34 * s)], iron, relief=.05, bevel=.06, line=.035)


def scallop(p, x, y, r, colour):
    """A scallop shell, hinge up, carrying the device."""
    t = np.linspace(-.12, math.pi + .12, 90)
    edge = r * (1 + .045 * np.cos((t - math.pi / 2) * 18))
    fan = np.stack([x + edge * np.cos(t), y + edge * np.sin(t) * .92], 1)
    shape = np.concatenate([fan, [(x - r * .34, y - r * .46), (x + r * .34, y - r * .46)]])
    for k in (-1, 1):
        p.area([(x, y - r * .30), (x + k * r * .62, y - r * .56), (x + k * r * .56, y - r * .12)], mix(colour, TILE, .3), relief=.05, line=.05)
    box, inside = p.shape(shape)
    _, px, py = p.window(*shape.min(0), *shape.max(0))
    a, far = np.arctan2(px - x, py - y + r * .55), np.hypot(px - x, py - y + r * .55) / r
    height = .30 * r * np.sqrt(np.clip(1 - ((far - .75) / .95) ** 2, 0, 1)) + .055 * r * np.abs(np.cos(a * 9.5)) ** .6 * np.clip(far * 1.2, 0, 1)
    tone = np.array(colour, np.float32) + (np.array(TILE, np.float32) - np.array(colour, np.float32)) * (.42 * (.5 + .5 * np.sin(far * 15)) * np.clip(far, 0, 1))[..., None]
    p.lay(box, inside, height, tone, line=.06, hatch=.8)


def pearls(p, x0, x1, y, sag, r):
    """A string of pearls hung between two points."""
    x = np.linspace(x0, x1, 200)
    line = np.stack([x, y + sag * (1 - ((x - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)], 1)
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    n = max(3, round(run[-1] / (2.15 * r)))
    for i in range(n + 1):
        q = i / n * run[-1]
        big = r * (1.45 if i == n // 2 else 1)
        p.ball(np.interp(q, run, line[:, 0]), np.interp(q, run, line[:, 1]), big, (240, 226, 198), line=.026)


def sea_plate(p):
    """The nameplate: deep water in a frame of rope, on curling scrollwork."""
    a, b = 15.4, 2.95
    coral = (204, 108, 74)
    for s in (-1, 1):
        for up in (-1, 1):
            volute(p, s * (a + .55), up * 1.72, 1.12, (0 if s < 0 else math.pi) + up * s * .7, s * up * 1.30, coral, eye=GOLD)
    for i in range(27):                                          # little shells along the rim
        x = (i - 13) * 1.02
        for up in (-1, 1):
            y = up * (b * (1 - (abs(x) / a) ** 3.4) ** (1 / 3.4) - .02)
            r = .34 if i % 2 else .24
            p.ball(x, y + up * .06, r, coral if i % 2 else CREAM, line=.04)
            if i % 2:
                for v in (-.5, 0, .5):
                    p.stroke([(x, y), (x + v * r * 1.2, y + up * r * .95)], .022)
    p.area(oval(a, b, 3.4, 400), (218, 192, 140), bevel=.34, relief=.34, line=.08)
    mid = oval(a - .32, b - .32, 3.4, 1600)
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
    n = 150
    for i in range(n):                                           # the lay of the rope
        q = i / n * run[-1]
        o = np.array([np.interp(q, run, mid[:, k]) for k in (0, 1)])
        e = np.array([np.interp(min(run[-1], q + .1), run, mid[:, k]) - np.interp(max(0, q - .1), run, mid[:, k]) for k in (0, 1)])
        e = e / max(1e-6, np.hypot(*e))
        w = np.array([-e[1], e[0]])
        p.stroke(smooth([o - w * .27 - e * .17, o - w * .06 - e * .02, o + w * .06 + e * .02, o + w * .27 + e * .17], 10), .050)
    field = oval(a - .66, b - .64, 3.4, 400)
    box, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    glow = np.exp(-(px / 9.5) ** 2 - (py / 1.9) ** 2)[..., None]
    water = np.array(DEEP, np.float32) * (1 - glow * .75) + np.array((26, 122, 134), np.float32) * glow * .75
    swell = .035 * np.sin(py * 13 + 1.3 * np.sin(px * 1.1) + .8 * np.sin(px * 2.9))
    p.lay(box, inside, swell, water, shade=.30 * np.exp(-np.clip(inside, 0, None) / .22), line=.06, wash=1.0, gap=.09, hatch=.5)
    p.lines(field, .18, width=.045, colour=GOLD)
    p.lines(field, .29, width=.022, colour=GOLD)


def anvil(p, name, over, fonts):
    rng, face = p.rng, fonts / f"{PETROCK}.ttf"
    sunset(p, 0, -6.3, 3.7)
    for x, y, w, h in ((-19.5, -9.6, 7.0, 1.9), (-12.6, -8.4, 4.4, 1.3), (12.0, -10.0, 5.2, 1.5), (21.6, -8.0, 6.2, 1.7)):
        billow(p, heap(rng, x, y, w, h), mix(CREAM, (238, 196, 150), .25), 3)
    for x, y, s in ((-9.3, -8.9, .62), (-7.6, -9.7, .45), (8.2, -9.2, .6), (9.8, -8.5, .42), (6.4, -10.4, .38), (-22.6, -6.6, .5), (20.0, -5.6, .4)):
        for k in (-1, 1):                                        # gulls
            c = smooth([(x, y), (x + k * .45 * s, y - .42 * s), (x + k * 1.05 * s, y - .22 * s), (x + k * 1.5 * s, y + .06 * s)], 18)
            p.stroke(c, np.linspace(.10, .02, len(c)))
    breakers(p, -2.6, -26.5, 26.5, 1.9, .55, mix(SEA, CREAM, .30), 1)
    town(p)
    umbrella(p, -13.2, -1.6, 3.7, -.3)
    umbrella(p, 13.0, -1.6, 4.1, .35)
    paste(p, "lighthouse", 17.4, -1.25, 6.4)
    paste(p, "roundship", 23.6, -1.75, 4.6)
    paste(p, "galleon", -18.6, -1.35, 8.6)
    breakers(p, -1.75, -26.2, 26.2, 1.7, .62, mix(SEA, CREAM, .12), 2)
    breakers(p, -1.0, -25.4, 25.4, 1.9, .70, SEA, 3)
    for s in (-1, 1):
        for x, k in ((11.9, 1.0), (8.8, .80)):
            anchor(p, s * x, 3.25 - (.10 if x > 10 else -.05), k)
    paste(p, "hippocamp", 21.3, 4.0, 9.0)
    paste(p, "hippocamp", -21.3, 4.0, 9.0, True)
    for s in (-1, 1):
        x0, x1 = sorted((s * 1.5, s * 7.6))
        pearls(p, x0, x1, 2.85, 1.15, .135)
    sea_plate(p)
    lettering(p, name, 26.0, 4.05, face, plain=True)
    ribbon(p, over, -3.85, 7.0, face)
    scallop(p, 0, 3.55, 1.55, (240, 206, 166))
    p.device(0, 3.90, .95, (20, 74, 88), relief=.05)


# --------------------------------------------------------------------------
# The Reach
# --------------------------------------------------------------------------

SLATE, BRONZE, HORN, GRANITE, SAGE, SNOW = (44, 58, 78), (178, 128, 66), (214, 192, 152), (150, 148, 142), (122, 134, 92), (246, 246, 242)


def lights(p):
    """The northern lights: curtains of upright strokes along a wandering line."""
    for y0, tall, wave, hue, turn in ((-8.4, 3.6, 1.1, (120, 178, 146), 0.4), (-7.4, 2.9, .9, (92, 150, 164), 2.1), (-6.7, 2.2, .8, (156, 132, 176), 4.0)):
        for i in range(250):
            u = i / 249 * 2 - 1
            x = u * 20.5
            y = y0 + wave * math.sin(u * 5.2 + turn) + .35 * math.sin(u * 13 + turn * 2) + 1.6 * u * u
            long = tall * (.62 + .38 * math.sin(u * 23 + turn) * math.sin(u * 7.1)) * (1 - .55 * abs(u) ** 3)
            c = mix(hue, p.t.paper, .10 + .35 * (i % 3) / 2)
            p.stroke([(x + .10 * long, y - long), (x + .04 * long, y - long * .45), (x, y)], [.012, .055, .085], c)


def peak(p, x, foot, w, h, seed):
    """A mountain with snow on it."""
    rng = np.random.default_rng(seed)
    n = 26
    rough = lambda k: k * (rng.random(n) - .5) * np.sin(np.linspace(0, math.pi, n))
    t = np.linspace(0, 1, n)
    left = np.stack([x - w * (1 - t) + rough(.22), foot - h * t ** 1.15 + rough(.30)], 1)
    right = np.stack([x + w * t + rough(.22), foot - h * (1 - t) ** 1.15 + rough(.30)], 1)
    outline = np.concatenate([left, right[1:]])
    box, inside = p.shape(outline)
    _, px, py = p.window(*outline.min(0), *outline.max(0))
    a = (px - x) / np.maximum(py - (foot - h) + .5, .1)
    ridge = (np.abs(np.sin(a * 3.4 + seed)) * .6 + np.abs(np.sin(a * 7.5 + .6 * np.sin(py * 2))) * .3) * np.minimum(py - (foot - h) + .4, 2.6) * .32
    down = (py - (foot - h)) / h
    snow = down + .16 * np.sin(a * 11 + seed) + .07 * np.sin(a * 27) < .42
    colour = np.where(snow[..., None], np.array(SNOW, np.float32), np.array(mix(GRANITE, (112, 126, 146), .5), np.float32))
    p.lay(box, inside, ridge, colour, line=.055, hatch=.85)


def mesa(p, x, foot, w, h, seed, top=SAGE, falls=None):
    """A flat-topped rock with sheer sides, grass on its back. Returns the height of its top."""
    rng = np.random.default_rng(seed)
    n = 18
    t = np.linspace(0, 1, n)
    left = np.stack([x - w * (1.0 - .16 * t + .05 * np.sin(t * 9 + seed)) , foot - h * t], 1)
    right = np.stack([x + w * (1.0 - .16 * t[::-1] + .05 * np.sin(t[::-1] * 8 + seed * 2)), foot - h * t[::-1]], 1)
    outline = np.concatenate([left, right])
    box, inside = p.shape(outline)
    _, px, py = p.window(*outline.min(0), *outline.max(0))
    lean = px + .12 * np.sin(py * 2.4 + px * .8)
    pillars = .30 * np.abs(np.sin(lean * 2.9 + seed)) ** .7 + .14 * np.abs(np.sin(lean * 7.3)) + .05 * noise(rng, *px.shape, .35 * p.q, 3)
    ledge = .10 * np.sin((py + .10 * np.sin(px * 3)) * 5.2)
    p.lay(box, inside, pillars + ledge, mix(GRANITE, (176, 152, 118), .45), line=.06, angle=1.35, hatch=1.0)
    cap = oval(w * .88, .34, 2.6) + [x, foot - h]
    p.area(cap, top, bevel=.16, relief=.12, line=.05)
    if falls is not None:
        q = x + falls * w
        for i in range(11):
            u = (i - 5) / 5
            yy = np.linspace(foot - h - .02, foot - .02, 16)
            p.stroke(np.stack([q + .30 * u * (1 + .25 * np.linspace(0, 1, 16)) + .03 * np.sin(yy * 6 + i), yy], 1), .085, SNOW if i % 3 else (120, 160, 186))
        billow(p, [(q - .45, foot - .05, .26), (q + .45, foot - .05, .26), (q, foot - .15, .34), (q - .2, foot + .05, .22), (q + .25, foot + .05, .22)], SNOW, 0, line=.035)
    return foot - h


def juniper(p, x, foot, h, lean):
    """A twisted old tree with its leaves in clumps."""
    trunk = smooth([(x, foot), (x + lean * .7, foot - h * .30), (x + lean * .2, foot - h * .55), (x + lean, foot - h * .80)], 26)
    p.strap(trunk, lambda u: h * .055 * (1.5 - u), (126, 98, 74), line=.04, gap=.08)
    p.strap(smooth([(x + lean * .4, foot - h * .45), (x - lean * .5, foot - h * .62), (x - lean * .9, foot - h * .70)], 14), lambda u: h * .030 * (1.3 - u), (126, 98, 74), line=.035)
    for cx, cy, k in ((x - lean * .95, foot - h * .76, .15), (x + lean, foot - h * .88, .20), (x + lean * 1.9, foot - h * .74, .13)):
        billow(p, [(cx - h * k, cy, h * k * .62), (cx + h * k, cy, h * k * .62), (cx, cy - h * k * .45, h * k * .80), (cx, cy + h * k * .15, h * k * .6)], (98, 116, 78), 0, line=.045)


def ram_horn(p, x, y, r, s):
    """A great ringed horn curling back on itself, `s` telling which side it is on."""
    t = np.linspace(0, 1, 120)
    a = -math.pi * .5 + s * t * 2 * math.pi * 1.32
    far = r * (1 - .66 * t ** .9)
    line = np.stack([x + s * r * .15 + far * np.cos(a), y + far * np.sin(a) * 1.04], 1)
    wide = lambda u: r * (.36 - .27 * np.clip(u, 0, 1) ** .8)
    box, u, d, L = p.along(line, r * .42)
    w = np.maximum(wide(u), 1e-3)
    v = np.clip(d / w, -1, 1)
    height = .75 * w * np.sqrt(1 - v * v) + .055 * r * np.abs(np.sin(u * 44 + .9 * v * v)) ** .5
    colour = np.array(HORN, np.float32) * (1 - .34 * np.clip(1 - u * 2.6, 0, 1))[..., None]
    p.lay(box, w - np.abs(d), height, colour, line=.065, hatch=.9)


def plait(p, path, half, step, a, b):
    """Two strands woven along a closed path, over and under by turns."""
    path = np.concatenate([path, path[:1]])
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    n = int(round(run[-1] / step / 2)) * 2
    q = np.linspace(0, run[-1], n * 12 + 1)
    o = np.stack([np.interp(q, run, path[:, k]) for k in (0, 1)], 1)
    e = np.gradient(o, axis=0)
    e /= np.maximum(np.hypot(*e.T), 1e-6)[:, None]
    side = np.stack([-e[:, 1], e[:, 0]], 1)
    wave = np.sin(np.arange(len(q)) / 12 * math.pi)[:, None] * half
    strands = (o + side * wave, a), (o - side * wave, b)

    def piece(line, colour, i, j):
        part = line[max(0, i):j]
        if len(part) > 2:
            p.stroke(part, .215)
            p.stroke(part, .135, colour)
            p.stroke(part - side[max(0, i):j] * .030, .030, mix(colour, SNOW, .55))
    for line, colour in strands:
        piece(line, colour, 0, len(q))
    for k in range(n + 1):                                       # where they cross, first one is on top, then the other
        line, colour = strands[k % 2]
        piece(line, colour, k * 12 - 4, k * 12 + 5)


def axe(p, x, y, long, turn, s):
    """A bearded axe, leaning by `turn`."""
    c, d = math.cos(turn), math.sin(turn)
    at = lambda u, v: (x + s * (u * d + v * c), y - u * c + v * d)
    p.strap([at(-long * .5, 0), at(0, .03), at(long * .5, 0)], .085, (124, 88, 58), line=.03)
    blade = smooth([at(long * .46, .05), at(long * .50, .55), at(long * .60, .95), at(long * .30, 1.10), at(long * .04, .92), at(long * .22, .50), at(long * .26, .05)], 60, True)
    p.area(blade, (158, 170, 180), bevel=.18, relief=.14, line=.05)
    p.stroke([at(long * .40, .18), at(long * .36, .52), at(long * .34, .82)], [.05, .03, .02])


def sprig(p, x, y, long, s):
    """Juniper with its berries, laid sideways."""
    t = np.linspace(0, 1, 40)
    stem = np.stack([x + s * long * t, y + .55 * np.sin(t * math.pi) + .12 * np.sin(t * 9)], 1)
    p.stroke(stem, np.linspace(.10, .03, 40), (110, 82, 58))
    for i in range(3, 40, 2):
        for k in (-1, 1):
            a = math.pi * (0 if s > 0 else 1) + k * s * 1.0
            q = stem[i]
            tip = q + np.array([math.cos(a), math.sin(a)]) * (.62 - .35 * t[i])
            p.leaf([q, (q + tip) / 2 + [0, .03 * k], tip], .085, (96, 118, 82) if (i // 2 + k) % 3 else (130, 146, 100), line=.028)
    for i in (7, 13, 20, 27, 34):
        p.ball(stem[i][0], stem[i][1] + .16 * (-1) ** i, .135, (74, 92, 138), line=.03)


def rune_stone(p):
    """The nameplate: a slab of slate in a plaited frame, between ram's horns."""
    a, b = 13.4, 2.95
    rng = p.rng
    for s in (-1, 1):
        ram_horn(p, s * (a + .8), -.45, 2.35, s)
    t = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    slab = oval(a, b, 6.5, 400)
    chip = 1 + .012 * noise(rng, 2, 400, 9, 3)[0] - .020 * (noise(rng, 2, 400, 14, 2)[0] > .55)
    box, inside = p.shape(slab * np.stack([1 + (chip - 1) * .35, chip], 1))
    _, px, py = p.window(*(slab.min(0) - .05), *(slab.max(0) + .05))
    p.area(slab * np.stack([1 + (chip - 1) * .35, chip], 1), mix(GRANITE, BRONZE, .18), bevel=.30, relief=.26, line=.08)
    plait(p, oval(a - .52, b - .50, 6.5, 1400), .235, .86, BRONZE, HORN)
    field = oval(a - 1.02, b - .98, 6.5, 400)
    box, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    glow = np.exp(-(px / 8.5) ** 2 - (py / 1.7) ** 2)[..., None]
    stone = np.array((30, 38, 54), np.float32) * (1 - glow * .7) + np.array((66, 92, 122), np.float32) * glow * .7
    cleft = .05 * noise(rng, *px.shape, .7 * p.q, 4) + .03 * np.abs(np.sin(py * 7 + 1.4 * np.sin(px * .7) + px * .35)) ** .5
    p.lay(box, inside, cleft, stone, shade=.34 * np.exp(-np.clip(inside, 0, None) / .20), line=.07, wash=1.0, gap=.09, hatch=.5)
    for s in (-1, 1):
        for up in (-1, 1):                                       # iron at the corners
            x, y = s * (a - .72), up * (b - .66)
            p.ball(x, y, .46, (92, 100, 112), line=.05)
            p.ball(x, y, .20, BRONZE, line=.03)


def reach(p, name, over, fonts):
    rng = p.rng
    lights(p)
    for x, w, h, k in ((-15.5, 4.6, 5.6, 3), (15.0, 4.9, 6.2, 5), (-9.4, 4.4, 7.0, 7), (9.6, 4.6, 6.6, 11), (-20.0, 3.4, 3.8, 13), (20.2, 3.4, 3.6, 17)):
        peak(p, x, -2.0, w, h, k)
    for x, y, w, h in ((-18.2, -3.9, 6.0, 1.6), (18.4, -3.8, 6.2, 1.6), (-6.0, -4.6, 5.0, 1.5), (6.2, -4.5, 5.0, 1.5)):
        billow(p, heap(rng, x, y, w, h), (236, 234, 226), 3)
    # The hold on its mesa, with the river coming over the edge.
    top = mesa(p, 0, -1.7, 6.3, 3.6, 2, falls=-.66)
    slate, thatch = (92, 104, 124), (168, 128, 78)
    walls = (GRANITE, (206, 190, 160), (184, 170, 146))
    keep(p, -1.55, top + .10, .42, 2.5, slate)
    keep(p, 1.55, top + .10, .42, 2.5, slate)
    house(p, 0, top + .12, 1.35, 1.35, (206, 190, 160), slate, 1)
    keep(p, .15, top + .15, .58, 3.1, slate)
    for i, x in enumerate((-3.3, -2.35, 2.45, 3.4, 4.35, -1.35, 1.25, .1)):
        house(p, x, top + (.24 if i < 5 else .36), .50 + .06 * (i % 3), .58 + .10 * (i % 2), walls[i % 3], thatch if i % 2 else slate, 1 if x < 0 else -1)
    for x in (-5.0, 5.05):
        juniper(p, x, top + .15, 1.7, .35 if x < 0 else -.35)
    # Lesser mesas: a stone circle on one and a broken tower on the other.
    left = mesa(p, -10.9, -1.6, 3.5, 2.2, 5)
    right = mesa(p, 10.9, -1.6, 3.5, 2.5, 8)
    paste(p, "stones", -10.8, left + .42, 5.0)
    keep(p, 10.2, right + .12, .72, 2.3)
    p.area([(11.0, right + .10), (11.0, right - 1.1), (11.3, right - .8), (11.7, right - 1.0), (12.1, right - .45), (12.6, right - .55), (12.8, right + .10)], GRANITE, relief=.05, line=.045)
    juniper(p, 13.4, right + .1, 1.9, -.4)
    juniper(p, 8.4, right + .1, 1.3, .3)
    juniper(p, -15.7, -1.5, 3.3, .75)
    juniper(p, 15.9, -1.5, 3.1, -.70)
    for x, y, k in ((-4.6, -8.6, .62), (-3.2, -9.5, .45), (4.4, -9.4, .6), (5.8, -8.7, .42), (2.9, -10.3, .36), (-12.6, -9.4, .4), (13.2, -9.9, .42)):
        for q in (-1, 1):                                        # ravens
            c = smooth([(x, y), (x + q * .50 * k, y - .40 * k), (x + q * 1.05 * k, y - .30 * k), (x + q * 1.6 * k, y + .10 * k)], 18)
            p.stroke(c, np.linspace(.17, .03, len(c)), (30, 32, 40))
        p.stroke([(x, y - .10 * k), (x + .02, y + .30 * k)], [.20 * k + .05, .06], (30, 32, 40))
    for x, w in ((-21.0, 4.2), (21.0, 4.2), (-18.0, 4.6), (18.0, 4.6), (-14.3, 4.4), (14.3, 4.4)):
        billow(p, heap(rng, x, -1.25, w, 1.5), (240, 238, 230), 2)
    paste(p, "stag", -19.0, 3.9, 8.0)
    paste(p, "stag", 19.0, 3.9, 8.0, True)
    for s in (-1, 1):
        axe(p, s * 1.75, 3.05, 4.4, math.pi - .95, s)
        sprig(p, s * 2.3, 3.10, 5.0, s)
        for x, long in ((8.6, 1.0), (9.7, 1.5), (10.8, 1.0)):    # bronze drops on cords
            p.stroke([(s * x, 2.75), (s * x, 2.9 + long)], .05, (80, 62, 48))
            p.ball(s * x, 2.95 + long * .55, .14, (74, 92, 138), line=.03)
            p.leaf([(s * x, 2.85 + long), (s * x, 3.25 + long), (s * x, 3.75 + long)], .20, BRONZE, line=.045)
    rune_stone(p)
    lettering(p, name, 22.4, 3.65, fonts / "Balgruf.ttf", plain=True)
    ribbon(p, over, -3.85, 7.1, fonts / "Balgruf.ttf")
    p.ball(0, 3.75, 1.55, (124, 88, 58), line=.08, hatch=.6)     # a round shield
    p.area(oval(1.55, 1.55) + [0, 3.75], BRONZE, holes=[oval(1.27, 1.27) + [0, 3.75]], bevel=.12, relief=.12, line=.05)
    for i in range(12):
        p.ball(1.41 * math.cos(i * math.pi / 6), 3.75 + 1.41 * math.sin(i * math.pi / 6), .075, HORN, line=.02)
    p.area(oval(1.20, 1.20) + [0, 3.75], SLATE, relief=.05, bevel=.10, line=.04, hatch=.4)
    for i in range(3):                                           # three spirals running into one another
        a = -math.pi / 2 + i * 2 * math.pi / 3
        x, y = .52 * math.cos(a), 3.75 + .52 * math.sin(a)
        c = curl(x, y, .42, .07, a + math.pi * .80, 1.6, 60)
        p.stroke(np.concatenate([[(0, 3.75)], c]), np.linspace(.15, .07, 61), HORN)


# --------------------------------------------------------------------------
# Skyrim
# --------------------------------------------------------------------------

TIMBER, PITCH, STEEL, ICE, FIR = (150, 104, 66), (62, 40, 30), (140, 154, 168), (206, 224, 234), (78, 100, 80)


def fir(p, x, foot, h):
    p.stroke([(x, foot), (x, foot - h * .2)], .09, PITCH)
    for n in range(4):
        w, y = h * (.27 - .05 * n), foot - h * (.10 + .20 * n)
        pts = [(x - w, y), (x - w * .45, y - h * .16), (x, y - h * .34), (x + w * .45, y - h * .16), (x + w, y), (x + w * .5, y + h * .035), (x, y - h * .01), (x - w * .5, y + h * .035)]
        p.area(pts, FIR, bevel=.12, relief=.12, line=.04)
        p.area([(x - w * .55, y - h * .13), (x, y - h * .34), (x + w * .42, y - h * .16), (x + w * .10, y - h * .19), (x - w * .12, y - h * .14)], SNOW, relief=.03, line=.02, hatch=.3)


def stave_hall(p, x, foot, w, s):
    """A timber longhall seen from its end: one steep snowy roof over another, with crossed boards at the peaks."""
    wood, thatch, lit = (128, 88, 58), (104, 74, 56), (250, 196, 96)

    def gable(cx, y, W, wall, roof, door):
        box, inside = p.shape([(cx - W, y), (cx - W, y - wall), (cx, y - wall - roof), (cx + W, y - wall), (cx + W, y)])
        _, px, _ = p.window(cx - W, y - wall - roof, cx + W, y)
        p.lay(box, inside, .05 * np.abs(np.sin((px - cx) * 8)), wood, line=.05, angle=1.5)
        if door:
            p.area([(cx - W * .22, y), (cx - W * .22, y - wall * .9), (cx, y - wall * 1.25), (cx + W * .22, y - wall * .9), (cx + W * .22, y)], lit, relief=.02, line=.05, hatch=.2)
        p.ball(cx, y - wall - roof * .42, W * .13, lit, line=.04, hatch=0)
        for q in (-1, 1):                                        # the roof's edge comes down well past the wall
            a, b = np.array([cx + q * W * 1.38, y - wall + roof * .40]), np.array([cx, y - wall - roof * 1.06])
            n = np.array([0, -.30 * W])
            p.area([a, b, b + n, a + n * .75], thatch, bevel=.08, relief=.06, line=.05)
            p.area([a + n * .55, b + n * .60, b + n * 1.25, a + n * 1.0], SNOW, bevel=.06, relief=.05, line=.035, hatch=.25)
        for q in (-1, 1):
            c = np.array([cx, y - wall - roof * 1.06 - .22 * W])
            p.strap(np.array([c + [q * .10 * W, .16 * W], c, c + [-q * .26 * W, -.44 * W]]), .055 * W, wood, line=.035)

    for q in (-1, 1):                                            # low wings at either side
        gable(x + q * w * .92, foot, w * .42, w * .30, w * .46, False)
    gable(x, foot - w * .75, w * .44, w * .42, w * .62, False)
    gable(x, foot, w * .70, w * .52, w * .80, True)


def dragon(p, x, y, k, s):
    """A dragon on the wing, small against the mountain."""
    dark = (74, 70, 76)
    at = lambda *q: [(x + s * u * k, y + v * k) for u, v in q]
    for far in (1, 0):
        t = (lambda u, v: (-.62 * u + .10, .86 * v)) if far else (lambda u, v: (u, v))
        wing = smooth(at(*(t(u, v) for u, v in ((-.10, -.05), (.25, -1.35), (1.05, -2.25)))), 14)
        edge = at(*(t(u, v) for u, v in ((2.45, -1.85), (1.90, -1.40), (2.25, -.95), (1.55, -.75), (1.55, -.22), (1.0, -.26), (.62, .14))))
        p.area(np.concatenate([wing, edge]), mix(dark, (150, 112, 92), .55 - .3 * far), bevel=.10, relief=.08, line=.05)
        for q in (1, 3, 5):
            p.stroke([wing[6], edge[q]], [.05, .02])
    p.strap(smooth(at((-1.75, -.62), (-1.25, -.55), (-.75, -.15), (-.10, .08), (.60, .12), (1.30, -.10), (1.95, .12), (2.55, -.12)), 60), lambda u: k * (.05 + .20 * np.exp(-((u - .42) / .17) ** 2) + .05 * (u < .5)), dark, line=.045)
    p.area(at((-1.62, -.78), (-1.95, -.76), (-2.40, -.55), (-1.95, -.50), (-2.25, -.38), (-1.62, -.44)), dark, bevel=.06, relief=.06, line=.045)
    p.stroke(at((-1.62, -.74), (-1.35, -1.00)), [.07, .02]), p.ball(*at((-1.82, -.64))[0], .035 * k + .02, EMBER, line=.01)
    p.area(at((2.50, -.14), (2.85, -.42), (2.80, -.02)), dark, relief=.03, line=.04)


def prow(p, x, y, s):
    """A dragon's head carved on the end of a beam."""
    at = lambda *q: [(x + s * u, y + v) for u, v in q]
    neck = smooth(at((-.6, 1.5), (.9, 1.75), (2.2, 1.0), (2.35, -.5), (1.75, -1.7), (2.1, -2.65)), 80)
    p.strap(neck, lambda u: .78 - .30 * u, TIMBER, line=.075)
    for i in range(6, 76, 6):                                    # scales down its back
        a, b = neck[i], neck[i + 3]
        e = (b - a) / max(1e-6, np.hypot(*(b - a)))
        n = np.array([-e[1], e[0]]) * -s * (.78 - .30 * i / 80)
        p.area([a + n * .92, (a + b) / 2 + n * 1.45, b + n * .92], (176, 72, 44), bevel=.08, relief=.07, line=.04)
        p.stroke(smooth([a + n * .75, a + e * .22, a - n * .75], 12), .045)
    X, Y = 2.15, -2.75
    jaw = at((X - .35, Y + .52), (X + .5, Y + .62), (X + 1.25, Y + .52), (X + 1.75, Y + .30), (X + 1.0, Y + .28), (X + .35, Y + .20))
    p.area(jaw, TIMBER, bevel=.14, relief=.14, line=.06)
    p.area(at((X + .5, Y + .30), (X + 1.45, Y + .02), (X + 1.60, Y + .32), (X + .9, Y + .36)), (150, 40, 30), relief=0, line=.03)
    skull = smooth(at((X - .55, Y + .45), (X - .62, Y - .25), (X - .05, Y - .68), (X + .55, Y - .58), (X + 1.15, Y - .36), (X + 1.75, Y - .42), (X + 1.95, Y - .08), (X + 1.55, Y + .10), (X + .8, Y + .10), (X + .25, Y + .25)), 90, True)
    p.area(skull, TIMBER, bevel=.30, relief=.26, line=.075)
    for u in (.75, 1.10, 1.45):                                  # teeth
        p.area(at((X + u - .10, Y + .10), (X + u, Y + .38), (X + u + .10, Y + .10)), HORN, relief=.03, line=.03)
    p.ball(*at((X + .42, Y - .20))[0], .17, GOLD, line=.045), p.ball(*at((X + .46, Y - .20))[0], .06, PITCH, line=0)
    for q in (0, .34):                                           # ears and a swept crest
        p.leaf(smooth(at((X - .15 - q, Y - .50), (X - .70 - q, Y - .95), (X - 1.45 - q, Y - .92)), 20), .17, (176, 72, 44), line=.045)
    p.ball(*at((X + 1.72, Y - .22))[0], .07, PITCH, line=.02)


def timbers(p):
    """The nameplate: tarred planks in an iron-bound frame, with snow on top and ice below."""
    a, b, rng = 14.4, 2.95, p.rng
    for s in (-1, 1):
        prow(p, s * (a + .1), .45, s)
    x = -a + 1.0
    while x < a - .8:                                            # icicles
        long, w = rng.uniform(.35, 1.0) * (1.35 if rng.random() < .25 else 1), rng.uniform(.13, .24)
        if abs(x) > 1.9:
            p.area([(x - w, b - .25), (x - w * .35, b + long * .55), (x, b + long), (x + w * .45, b + long * .45), (x + w, b - .25)], ICE, bevel=.12, relief=.13, line=.035, hatch=.5)
        x += w * 2 + rng.uniform(.02, .30)
    p.area(oval(a, b, 7, 400), (112, 78, 52), bevel=.30, relief=.28, line=.085)
    plait(p, oval(a - .50, b - .48, 7, 1400), .22, .84, STEEL, (196, 148, 88))
    field = oval(a - .98, b - .94, 7, 400)
    box, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    row = np.floor(py / .70 + .5)
    glow = np.exp(-(px / 9.0) ** 2 - (py / 1.8) ** 2)[..., None]
    wood = np.array((44, 27, 21), np.float32) * (1 - glow * .7) + np.array((112, 58, 34), np.float32) * glow * .7
    wood = wood * (1 + .10 * np.sin(row * 2.7 + 1))[..., None]
    grain = .030 * np.sin(py * 26 + 2.2 * np.sin(px * .55 + row * 2.1) + row * 1.7) - .10 * np.exp(-((py / .70 + .5 - np.round(py / .70 + .5)) / .06) ** 2)
    p.lay(box, inside, grain, wood, shade=.32 * np.exp(-np.clip(inside, 0, None) / .20), line=.07, wash=1.0, gap=.10, hatch=.5, angle=1.5)
    for s in (-1, 1):                                            # iron straps
        for x in (a - .75,):
            for up in (-1, 1):
                p.ball(s * x, up * (b - .70), .42, (96, 104, 114), line=.05), p.ball(s * x, up * (b - .70), .17, (196, 148, 88), line=.03)
    t = np.linspace(-1, 1, 90)                                   # drifted snow
    top = -b - .12 - .26 * np.abs(np.sin(t * 7.3 + .6)) ** .7 - .12 * np.sin(t * 3.1)
    low = -b + .16 + .13 * np.sin(t * 17) + .10 * np.sin(t * 29)
    p.area(np.concatenate([np.stack([t * (a - .7), top], 1), np.stack([t * (a - .7), low], 1)[::-1]]), SNOW, bevel=.22, relief=.20, line=.05, hatch=.5)


def skyrim(p, name, over, fonts):
    rng = p.rng
    lights(p)
    for x, w, h, k in ((-19.8, 3.8, 4.0, 23), (19.9, 3.8, 4.2, 29), (-14.2, 4.6, 5.8, 31), (14.0, 4.7, 5.6, 37), (-7.6, 5.0, 6.9, 41), (7.9, 5.0, 6.6, 43)):
        peak(p, x, -1.9, w, h, k)
    peak(p, 0, -1.7, 7.4, 10.2, 47)                              # the Throat of the World
    for x, y, w, h in ((-4.9, -5.4, 5.6, 1.5), (5.4, -6.3, 5.0, 1.4), (-16.5, -4.6, 5.4, 1.5), (16.8, -4.5, 5.6, 1.5)):
        billow(p, heap(rng, x, y, w, h), (238, 240, 238), 3)
    dragon(p, 4.7, -9.3, 1.25, 1)
    for x, y, k in ((-6.4, -9.8, .5), (-7.9, -9.1, .38), (-4.9, -10.7, .34), (11.2, -9.6, .42)):
        for q in (-1, 1):
            c = smooth([(x, y), (x + q * .50 * k, y - .40 * k), (x + q * 1.05 * k, y - .30 * k), (x + q * 1.6 * k, y + .10 * k)], 18)
            p.stroke(c, np.linspace(.15, .03, len(c)), (30, 32, 40))
    for x, h in ((-13.6, 2.3), (-12.7, 2.9), (-5.9, 2.5), (-5.0, 3.1), (-3.9, 2.3), (4.0, 2.4), (5.0, 3.0), (6.0, 2.4), (12.7, 2.8), (13.7, 2.2), (-2.8, 1.8), (2.9, 1.9)):
        fir(p, x, -2.3, h)
    stave_hall(p, -9.3, -2.2, 2.55, -1)
    stave_hall(p, 9.3, -2.2, 2.55, 1)
    for x, h in ((-11.9, 1.8), (-6.7, 1.9), (6.8, 1.8), (11.9, 1.9)):
        fir(p, x, -2.0, h)
    cold = (112, 146, 166)
    breakers(p, -2.0, -23.2, -13.0, 1.7, .50, mix(cold, SNOW, .3), 1), breakers(p, -2.0, 13.0, 23.2, 1.7, .50, mix(cold, SNOW, .3), 4)
    paste(p, "longship", -18.6, -1.2, 6.6)
    paste(p, "longship", 18.6, -1.2, 6.6, True)
    breakers(p, -1.2, -23.0, -13.4, 1.6, .58, cold, 2), breakers(p, -1.2, 13.4, 23.0, 1.6, .58, cold, 5)
    paste(p, "mammoth", -20.6, 4.2, 6.6)
    paste(p, "mammoth", 20.6, 4.2, 6.6, True)
    for s in (-1, 1):                                            # two swords
        c, d = math.cos(.98), math.sin(.98)
        at = lambda u, v: (s * (.2 + u * d + v * c), 2.6 + u * c - v * d)
        p.area([at(1.0, -.17), at(3.6, -.12), at(4.15, 0), at(3.6, .12), at(1.0, .17)], STEEL, bevel=.12, relief=.10, line=.045)
        p.stroke([at(1.1, 0), at(3.5, 0)], .035)
    timbers(p)
    lettering(p, name.upper(), 23.0, 3.70, fonts / "Balgruf.ttf", plain=True)
    ribbon(p, over, -3.95, 5.6, fonts / "Balgruf.ttf")
    p.ball(0, 3.75, 1.55, TIMBER, line=.08, hatch=.6)
    p.area(oval(1.55, 1.55) + [0, 3.75], STEEL, holes=[oval(1.25, 1.25) + [0, 3.75]], bevel=.12, relief=.12, line=.05)
    for i in range(8):                                           # painted in quarters
        a = np.linspace(i * math.pi / 4, (i + 1) * math.pi / 4, 12)
        p.area(np.concatenate([[(0, 3.75)], np.stack([1.2 * np.cos(a), 3.75 + 1.2 * np.sin(a)], 1)]), (160, 58, 38) if i % 2 else HORN, relief=.02, line=.035, hatch=.4)
    p.ball(0, 3.75, .46, STEEL, line=.06), p.ball(0, 3.75, .17, (196, 148, 88), line=.03)
    for i in range(12):
        p.ball(1.40 * math.cos(i * math.pi / 6), 3.75 + 1.40 * math.sin(i * math.pi / 6), .07, HORN, line=.02)


MARBLE = (232, 226, 214)


def fluted(p, x, foot, h, w):
    """A marble column with a bowl of fire on it."""
    top = foot - h
    box, inside = p.shape([(x - w, foot), (x - w * .86, top), (x + w * .86, top), (x + w, foot)])
    _, px, _ = p.window(x - w, top, x + w, foot)
    p.lay(box, inside, w * .6 * np.sqrt(np.clip(1 - ((px - x) / w) ** 2, 0, 1)) + .035 * np.abs(np.sin((px - x) / w * 9.4)), MARBLE, line=.06, angle=1.5)
    for y, k, tall in ((foot, 1.45, .34), (foot - .34, 1.22, .26), (top + .28, 1.20, .28), (top, 1.50, .30)):
        p.area([(x - w * k, y), (x - w * k, y - tall), (x + w * k, y - tall), (x + w * k, y)], MARBLE, relief=.06, line=.05)
    for s in (-1, 1):
        volute(p, x + s * w * 1.25, top + .22, .40, math.pi / 2 - s * math.pi / 2, s * 1.2, GOLD, eye=GOLD)
    y = top - .30
    for dx, tall, c in ((-.34, 1.0, EMBER), (.34, 1.05, EMBER), (0, 1.75, EMBER), (-.12, 1.0, (250, 178, 66)), (.14, .9, (250, 178, 66)), (0, .62, (255, 232, 160))):
        q = smooth([(x + dx * w * 2 - .26, y - .45), (x + dx * w * 2 - .20, y - .45 - tall * .5), (x + dx * w * 2.4, y - .45 - tall), (x + dx * w * 2 + .20, y - .45 - tall * .5), (x + dx * w * 2 + .26, y - .45)], 40)
        p.area(q, c, relief=.03, line=.035, hatch=.2)
    bowl = np.concatenate([[(x - 1.6 * w, y - .52)], np.stack([x + 1.6 * w * np.cos(np.linspace(math.pi, 0, 20)), y - .52 + .52 * np.sin(np.linspace(math.pi, 0, 20))], 1)])
    p.area(bowl, GOLD, bevel=.15, relief=.12, line=.055)


def laurel(p, path, n, size, way=1):
    """A garland: pairs of leaves along a stem, with berries."""
    line = np.asarray(smooth(path, 200))
    p.stroke(line, .06, (74, 84, 40))
    for i in range(n):
        j = int((i + .5) / n * 196)
        o, d = line[j], line[j + 3] - line[j]
        d = d / max(1e-6, np.hypot(*d)) * way
        for q in (-1, 1):
            e = np.array([d[0] * .80 - q * d[1] * .62, d[1] * .80 + q * d[0] * .62])
            p.leaf([o, o + e * size * .5 + d * size * .06, o + e * size + d * size * .16], size * .20, (112, 130, 62) if (i + q) % 3 else (142, 152, 78), line=.035)
        if i % 3 == 1:
            p.ball(*(o + np.array([-d[1], d[0]]) * size * .2), size * .11, RED, line=.025)


def white_tower(p, x, foot, h):
    """A slender tower of pale stone in tiers, ribbed, with a crown of spires."""
    pale = (240, 236, 226)
    y = foot
    for w0, w1, tall in ((1.55, 1.30, .20), (1.12, .86, .42), (.78, .62, .20)):
        t = h * tall
        box, inside = p.shape([(x - w0, y), (x - w1, y - t), (x + w1, y - t), (x + w0, y)])
        _, px, py = p.window(x - w0, y - t, x + w0, y)
        p.lay(box, inside, w0 * .55 * np.sqrt(np.clip(1 - ((px - x) / w0) ** 2, 0, 1)) + .04 * np.abs(np.sin((px - x) / w0 * 7.9)), pale, line=.055, angle=1.5, hatch=.55)
        for v in np.arange(.5, t - .2, .62):
            for u in (-.42, 0, .42):
                p.area(oval(w1 * .07, .15) + [x + u * w1, y - v], (70, 78, 96), relief=0, line=0, hatch=0)
        y -= t
        p.area([(x - w1 * 1.18, y + .10), (x - w1 * 1.26, y - .12), (x + w1 * 1.26, y - .12), (x + w1 * 1.18, y + .10)], GOLD, relief=.06, line=.045)
        for i in range(5):                                       # fins round each ledge
            u = (i - 2) / 2
            p.area([(x + u * w1 * 1.1 - .09, y - .10), (x + u * w1 * 1.18, y - .10 - (.62 - .22 * abs(u)) * w1 ** .5), (x + u * w1 * 1.1 + .09, y - .10)], pale, relief=.03, line=.035)
    p.area([(x - .46, y - .1), (x - .30, y - h * .07), (x, y - h * .20), (x + .30, y - h * .07), (x + .46, y - .1)], pale, bevel=.2, relief=.16, line=.05)
    p.ball(x, y - h * .20, .13, GOLD, line=.03)


def capital(p):
    """The city on its island: ringed walls, domes and roofs round the tower."""
    rng = p.rng
    white_tower(p, 0, -5.3, 7.0)
    for r, y0, n, k in ((3.4, -6.4, 9, .9), (5.4, -5.8, 13, 1.0), (7.2, -5.2, 17, 1.05)):
        for i in range(n):
            u = i / (n - 1) * 2 - 1
            x, y = u * r + rng.uniform(-.10, .10), y0 + .75 * u * u
            if r < 4 and abs(x) < 1.7:
                continue
            if i % 4 == 2:                                       # a temple's dome
                w = .44 * k
                p.area([(x - w, y), (x - w, y - .75), (x + w, y - .75), (x + w, y)], MARBLE, relief=.03, line=.045)
                t = np.linspace(math.pi, 0, 24)
                p.area(np.stack([x + w * 1.05 * np.cos(t), y - .75 - w * 1.15 * np.sin(t)], 1), (90, 132, 128), bevel=w, relief=w * .7, line=.05)
                p.stroke([(x, y - .75 - w * 1.1), (x, y - .85 - w * 1.7)], .05)
            else:
                house(p, x, y, .46 * k, rng.uniform(.62, .95) * k, mix(MARBLE, (228, 206, 170), rng.random()), mix(TILE, (160, 62, 40), rng.random() * .6), 1 if x < 0 else -1)
    p.area([(-8.4, -2.6), (-8.4, -4.55), (8.4, -4.55), (8.4, -2.6)], MARBLE, relief=.02, line=.05, angle=1.5)
    for i in range(28):
        u = -8.15 + i * .604
        p.area([(u - .16, -4.52), (u - .16, -4.78), (u + .16, -4.78), (u + .16, -4.52)], MARBLE, relief=.02, line=.03)
    for x in (-8.4, -5.6, -2.8, 2.8, 5.6, 8.4):
        keep(p, x, -2.7, .50, 2.55, TILE if abs(x) > 5 else None)


def bridge(p, x0, x1, y):
    """A long bridge on round arches."""
    n = max(2, round(abs(x1 - x0) / 1.5))
    x0, x1 = sorted((x0, x1))
    w = (x1 - x0) / n
    holes = []
    for i in range(n):
        t = np.linspace(math.pi, 0, 16)
        c = x0 + (i + .5) * w
        holes.append(np.concatenate([np.stack([c + .34 * w * np.cos(t), y - .30 - .34 * w * np.sin(t)], 1), [(c + .34 * w, y + .6), (c - .34 * w, y + .6)]]))
    p.area([(x0, y + .55), (x0, y - 1.02), (x1, y - 1.02), (x1, y + .55)], MARBLE, holes=holes, relief=.03, line=.05, angle=1.5)
    p.area([(x0, y - .98), (x0, y - 1.20), (x1, y - 1.20), (x1, y - .98)], mix(MARBLE, OCHRE, .3), relief=.04, line=.04)


def imperial_plate(p):
    """The nameplate: dark red porphyry in a gilt frame with a running key pattern."""
    a, b = 13.0, 2.95
    box = smooth_corner
    p.area(box(a, b, .55), GOLD, bevel=.30, relief=.24, line=.08)
    p.area(box(a - .34, b - .34, .42), MARBLE, relief=.03, line=.05)
    for up in (-1, 1):                                           # the key pattern
        n, w = 40, (2 * a - 2.0) / 40
        for i in range(n):
            x, y, h = -a + 1.0 + i * w, up * (b - .58), .17
            p.stroke(np.array([(x, y + h), (x, y - h), (x + w * .74, y - h), (x + w * .74, y + h * .45), (x + w * .36, y + h * .45), (x + w * .36, y - h * .1)]), .034, (120, 34, 30))
            p.stroke(np.array([(x, y + h), (x + w, y + h)]), .034, (120, 34, 30))
    field = box(a - .72, b - .84, .22)
    shape, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    vein = noise(p.rng, *px.shape, 1.2 * p.q, 5)
    vein = np.exp(-(vein / .05) ** 2)[..., None] * .20
    glow = np.exp(-(px / 9) ** 2 - (py / 1.8) ** 2)[..., None]
    stone = np.array((74, 18, 26), np.float32) * (1 - glow) + np.array((128, 34, 40), np.float32) * glow
    p.lay(shape, inside, 0 * px, stone * (1 - vein) + np.array((214, 150, 130), np.float32) * vein, shade=.30 * np.exp(-np.clip(inside, 0, None) / .20), line=.06, wash=1.0, gap=.09, hatch=.4)
    p.lines(field, .16, width=.045, colour=GOLD)


def smooth_corner(a, b, c):
    """A box from -a, -b to a, b whose corners are cut in, as on a Roman tablet."""
    out = []
    for sx, sy, start in ((1, -1, 0), (1, 1, 1), (-1, 1, 0), (-1, -1, 1)):
        t = np.linspace(0, math.pi / 2, 10)
        arc = np.stack([sx * (a - c * np.cos(t)), sy * (b - c * np.sin(t))], 1)
        out.append(arc[::-1] if start else arc)
    return np.concatenate(out)


def cyrodiil(p, name, over, fonts):
    rng, face = p.rng, fonts / f"{PETROCK}.ttf"
    sunset(p, 0, -9.3, 3.9)
    for x, w, h, k in ((-22.6, 3.6, 3.4, 3), (-18.4, 4.2, 4.6, 5), (-13.6, 3.8, 3.5, 7), (13.8, 3.9, 3.7, 11), (18.6, 4.3, 4.8, 13), (22.8, 3.5, 3.3, 17)):
        peak(p, x, -2.2, w, h, k)
    for x, y, w, h in ((-15.6, -8.6, 6.4, 1.7), (-8.8, -10.0, 4.6, 1.3), (9.4, -9.6, 5.0, 1.5), (16.8, -8.4, 6.0, 1.6)):
        billow(p, heap(rng, x, y, w, h), mix(CREAM, (238, 196, 150), .25), 3)
    for x, y, s in ((-5.4, -9.0, .5), (-6.5, -8.2, .4), (5.2, -8.4, .5), (6.3, -9.2, .36), (4.3, -10.2, .34)):
        for k in (-1, 1):
            c = smooth([(x, y), (x + k * .45 * s, y - .42 * s), (x + k * 1.05 * s, y - .22 * s), (x + k * 1.5 * s, y + .06 * s)], 18)
            p.stroke(c, np.linspace(.10, .02, len(c)))
    # Colovia's hills on the left, the Nibenay's trees on the right.
    p.area(smooth([(-25.6, -1.2), (-23.5, -3.2), (-20.4, -3.7), (-17.4, -2.9), (-14.8, -1.2)], 50), (170, 164, 96), bevel=.8, relief=.35, line=.06)
    p.area(smooth([(25.6, -1.2), (23.5, -3.1), (20.4, -3.5), (17.2, -2.8), (14.8, -1.2)], 50), (128, 148, 84), bevel=.8, relief=.35, line=.06)
    for x, foot, h in ((-23.6, -2.8, 2.6), (-22.8, -2.7, 3.2), (-18.0, -2.7, 2.9), (-17.2, -2.5, 2.3)):
        cypress(p, x, foot, h)
    house(p, -20.6, -2.7, 1.0, 1.0, CREAM, TILE, 1), house(p, -19.3, -2.6, .7, .8, STONE, TILE, 1)
    for x, foot, h in ((23.6, -2.5, 3.0), (17.6, -2.4, 2.6), (20.6, -2.9, 3.6), (22.1, -2.3, 2.5), (19.0, -2.4, 2.7)):
        umbrella(p, x, foot, h, .1)
    lake = (92, 138, 150)
    breakers(p, -2.5, -16.6, 16.6, 1.8, .34, mix(lake, CREAM, .30), 1)
    bridge(p, -16.4, -8.4, -2.9), bridge(p, 8.4, 16.4, -2.9)
    capital(p)
    breakers(p, -1.7, -25.0, 25.0, 1.8, .42, mix(lake, CREAM, .14), 2)
    paste(p, "trireme", -20.4, -.55, 8.4)
    paste(p, "trireme", 20.4, -.55, 8.4, True)
    breakers(p, -.45, -24.6, 24.6, 1.8, .50, lake, 3)
    for s in (-1, 1):
        fluted(p, s * 14.4, 3.75, 6.6, .74)
        laurel(p, [(s * 16.3, 1.5), (s * 19.2, 3.5), (s * 22.6, 3.0), (s * 24.6, 1.6)], 13, 1.05)
        volute(p, s * 24.7, 1.3, .62, 0 if s < 0 else math.pi, s * 1.3, GOLD, eye=RED)
    imperial_plate(p)
    lettering(p, name, 24.0, 4.15, face, plain=True)
    ribbon(p, over, -3.75, 5.6, face)
    p.ball(0, 3.55, 1.30, (128, 34, 40), line=.07, hatch=.5)
    p.area(oval(1.30, 1.30) + [0, 3.55], GOLD, holes=[oval(1.04, 1.04) + [0, 3.55]], bevel=.1, relief=.1, line=.05)
    for i in range(16):                                          # a star of eight long rays and eight short
        a, long = i * math.pi / 8, .90 if i % 2 == 0 else .55
        c, d = math.cos(a), math.sin(a)
        p.area([(-.16 * d, 3.55 + .16 * c), (long * c, 3.55 + long * d), (.16 * d, 3.55 - .16 * c)], GOLD if i % 2 == 0 else CREAM, relief=.03, line=.03)
    p.ball(0, 3.55, .22, CREAM, line=.04)
    for s in (-1, 1):
        laurel(p, [(s * 1.5, 4.25), (s * 3.2, 4.35), (s * 5.2, 3.75), (s * 6.6, 3.25)], 8, .82)


# --------------------------------------------------------------------------
# Tamriel
# --------------------------------------------------------------------------

BRASS, NIGHT, LAPIS = (206, 156, 72), (26, 36, 74), (30, 58, 108)
GLOBE = json.loads((wm.HERE / "data" / "globe.json").read_text(encoding="utf-8"))
# The provinces as an old colourist would tell them apart, in the order of data/globe.json.
TINTS = ((146, 160, 176), (222, 172, 98), (238, 238, 232), (172, 98, 84), (206, 106, 84), (98, 122, 78), (232, 204, 128), (132, 160, 88), (196, 178, 208))
# Star signs, one for each of the thirteen: stars from 0 to 1 across and down, and which are joined.
SIGNS = (
    (((.5, 0), (.5, .35), (.1, .5), (.9, .3), (.3, 1), (.75, .95)), ((0, 1), (1, 2), (1, 3), (1, 4), (1, 5))),
    (((.2, 0), (.2, .55), (.2, 1), (.65, .3), (.6, .7), (.9, 1)), ((0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (1, 4))),
    (((0, .2), (.3, 0), (.5, .3), (.8, .4), (.6, .8), (1, 1)), ((0, 1), (1, 2), (2, 3), (2, 4), (4, 5))),
    (((0, .8), (.25, .4), (.5, .7), (.7, .2), (1, .4)), ((0, 1), (1, 2), (2, 3), (3, 4))),
    (((.5, 0), (.2, .4), (.8, .4), (0, 1), (1, 1)), ((0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4))),
    (((0, .3), (.25, 0), (.4, .4), (.9, .4), (.45, 1), (.95, 1)), ((0, 1), (1, 2), (2, 3), (2, 4), (3, 5))),
    (((.1, .1), (.5, .3), (.9, .0), (.8, .7), (.2, .75), (.5, 1)), ((0, 1), (1, 2), (2, 3), (3, 5), (5, 4), (4, 0))),
    (((.5, 0), (.5, .5), (.1, .8), (.9, .8), (.5, 1)), ((0, 1), (1, 2), (1, 3), (2, 4), (3, 4))),
    (((.2, 0), (.8, .1), (1, .6), (.55, 1), (.05, .6)), ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0))),
    (((0, .5), (.35, .1), (.7, .1), (1, .5), (.7, .9), (.35, .9)), ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0))),
    (((.1, 0), (.35, .5), (.1, 1), (.9, 0), (.65, .5), (.9, 1)), ((0, 1), (1, 2), (3, 4), (4, 5), (1, 4))),
    (((.3, 0), (.8, .25), (.4, .5), (.9, .8), (.2, 1)), ((0, 1), (1, 2), (2, 3), (3, 4))),
)


def star(p, x, y, r, colour, n=4, turn=0.0, thin=.24, **k):
    a = turn - math.pi / 2 + np.arange(2 * n) * math.pi / n
    far = np.where(np.arange(2 * n) % 2, r * thin, r)
    k.setdefault("line", .02)
    p.area(np.stack([x + far * np.cos(a), y + far * np.sin(a)], 1), colour, relief=.03, bevel=.05, hatch=.2, **k)


def heavens(p, x, y, a, b, deep):
    """The sky as an arch, from sunrise on the left to the night on the right, with the star signs in it."""
    rng = p.rng
    t = np.linspace(math.pi, 0, 240)
    arch = lambda d: np.stack([x + (a - d) * np.cos(t), y - (b - d) * np.sin(t)], 1)
    ring = lambda d, e: np.concatenate([arch(d), arch(e)[::-1]])
    for i in range(121):                                         # light, going out beyond it
        q = math.pi * (1 - i / 120)
        o, e = np.array([math.cos(q), -math.sin(q)]), .55 + .55 * (i % 2) + .35 * (i % 10 == 0)
        c = np.array([x + (a + .12) * o[0], y + (b + .12) * o[1]])
        p.stroke([c, c + o * e * .5, c + o * e], [.03, .07, .012], mix(GOLD, TILE, .2 + .5 * (i % 2)))
    p.area(ring(-.12, deep + .12), BRASS, bevel=.14, relief=.12, line=.07)
    band = ring(.20, deep - .20)
    box, inside = p.shape(band)
    _, px, py = p.window(*band.min(0), *band.max(0))
    u = np.arctan2((y - py) / b, (px - x) / a) / math.pi         # 1 at sunrise, 0 at night
    hues = ((0, (22, 26, 58)), (.40, NIGHT), (.60, (38, 74, 122)), (.74, (92, 140, 160)), (.86, (232, 176, 112)), (1, (212, 104, 62)))
    sky = np.stack([np.interp(u, [h[0] for h in hues], [h[1][k] for h in hues]) for k in range(3)], -1).astype(np.float32)
    p.lay(box, inside, 0 * px, sky, shade=.16 * np.exp(-np.clip(inside, 0, None) / .16), line=.05, wash=1.0, gap=.10, hatch=.6)
    p.lines(band, .13, width=.035, colour=GOLD)
    spot = lambda v, d: (x + (a - d) * math.cos(math.pi * v), y - (b - d) * math.sin(math.pi * v))
    for i in range(190):                                         # small stars, fewer towards the day
        v, d = rng.uniform(.03, .80), rng.uniform(.55, deep - .55)
        if rng.random() > v * 1.1:
            p.ball(*spot(v, d), rng.uniform(.025, .055), CREAM, line=0, hatch=0)
    at = (.135, .195, .255, .315, .375, .425, .575, .625, .685, .745, .800, .850)
    for v, (stars, joined) in zip(at, SIGNS):
        cx, cy = spot(v, deep / 2)
        turn = (.5 - v) * math.pi * .8
        c, s = math.cos(turn), math.sin(turn)
        q = [(cx + (m * c - n * s) * 1.5, cy + (m * s + n * c) * 1.5) for m, n in ((m - .5, n - .5) for m, n in stars)]
        for i, j in joined:
            p.stroke([q[i], q[j]], .035, (246, 214, 138))
        for i, o in enumerate(q):
            star(p, *o, .30 if i % 3 == 0 else .21, (255, 240, 190))


def daystar(p, x, y, r):
    """The sun, with straight and waving rays by turns."""
    for i in range(24):
        a = i * math.pi / 12
        o, w = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        c = np.array([x, y])
        if i % 2:
            t = np.linspace(0, 1, 22)[:, None]
            p.strap(c + o * r * (.9 + .95 * t) + w * r * .10 * np.sin(t * 7), lambda u: r * .11 * (1 - u) + .01, (236, 122, 52), line=.035)
        else:
            p.area([c + o * r * .9 - w * r * .17, c + o * r * 1.75, c + o * r * .9 + w * r * .17], (250, 200, 92), relief=.05, line=.04)
    p.ball(x, y, r, (250, 196, 88), line=.06, hatch=.5)
    p.stroke(oval(r * .80, r * .80, 2, 90) + [x, y], .035, TILE)
    star(p, x, y, r * .66, (255, 226, 146), 8, 0, .52)


def continent(size=2048):
    """The provinces as a picture of numbers, 0 for sea, round the middle of the globe's map. Also its scale, pixels to a cell."""
    k, (mx, my) = size / 400, GLOBE["middle"]
    at = lambda q: np.int32(np.round([((x - mx) * k + size / 2, (my - y) * k + size / 2) for x, y in q]))
    m = np.zeros((size, size), np.uint8)
    for i, parts in enumerate(GLOBE["provinces"].values(), 1):
        for q in parts:
            cv2.fillPoly(m, [at(q)], i)
    m = np.where(m == 0, cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7))), m)     # no slits along the borders
    for q in GLOBE["lakes"]:
        cv2.fillPoly(m, [at(q)], 0)
    return m, k


def globe(p, x, y, r, tilt=.20, nod=-.06, degree=.545):
    """A library globe with the continent on it, seen from in front. `degree` is how many degrees a cell takes up."""
    m, k = continent()
    box, px, py = p.window(x - r, y - r, x + r, y + r)
    X, Y = (px - x) / r, (y - py) / r
    far = np.hypot(X, Y)
    Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    a, b = X * math.cos(tilt) - Y * math.sin(tilt), X * math.sin(tilt) + Y * math.cos(tilt)      # the axis leans
    b, c = b * math.cos(nod) - Z * math.sin(nod), b * math.sin(nod) + Z * math.cos(nod)
    lon, lat = np.degrees(np.arctan2(a, c)), np.degrees(np.arcsin(np.clip(b, -1, 1)))
    u, v = np.float32(lon / degree * k + m.shape[1] / 2), np.float32(-lat / degree * k + m.shape[0] / 2)
    look = lambda q: cv2.remap(np.float32(q), u, v, cv2.INTER_LINEAR, borderValue=0)
    # Smoothed one by one, so that borders stay sharp at any size.
    each = np.stack([look(blur(np.float32(m == i), 1.6)) for i in range(len(TINTS) + 1)], -1)
    which = each.argmax(-1) * (each.sum(-1) > .5)
    dry = which > 0
    q = p.q
    out = cv2.distanceTransform(np.uint8(~dry), cv2.DIST_L2, 5) / q
    sea = np.array((94, 146, 158), np.float32) * (1 - .16 * np.exp(-out / .30))[..., None]
    paint = np.where(dry[..., None], np.array(((0, 0, 0),) + TINTS, np.float32)[which], sea)
    height = .34 * r * Z + .03 * blur(np.float32(dry), .05 * q)
    dark = .30 * smoothstep(X * .72 - Y * .62, .62, 1.02)
    p.lay(box, (1 - far) * r, height, paint, shade=dark, line=.07, hatch=.72, wash=1.0, gap=.10)
    ink = np.zeros(far.shape, np.float32)
    lines = lambda d, w: np.clip((w / 2 - np.abs(d)) * q + .5, 0, 1)
    for f in (lon, lat):                                         # meridians and parallels, every 15 degrees
        gy, gx = np.gradient(f)
        slope = np.maximum(np.hypot(gx, gy), 1e-4)
        off = np.abs((f / 15 + .5) % 1 - .5) * 15 / slope / q
        ink = np.maximum(ink, .42 * lines(off, .028) * (np.abs(lat) < 76) * (slope < 15))
    for d, w, s in ((.13, .030, .75), (.25, .022, .55), (.39, .016, .40)):                        # the sea lined along the shore
        ink = np.maximum(ink, s * lines(out - d, w) * ~dry)
    edge = np.zeros(dry.shape, np.uint8)
    for i in range(len(TINTS) + 1):
        edge |= cv2.morphologyEx(np.uint8(which == i), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ink = np.maximum(ink, .70 * blur(np.float32(edge), .6))
    ink = np.maximum(ink, lines(np.where(dry, cv2.distanceTransform(np.uint8(dry), cv2.DIST_L2, 5) / q, out), .055))
    ink = (np.clip(ink, 0, 1) * (far < .985))[..., None]
    p.rgb[box] = p.rgb[box] * (1 - ink) + p.ink * ink
    glint = (np.exp(-((X + .46) ** 2 + (Y - .56) ** 2) / .030) * .42 * (far < 1))[..., None]
    p.rgb[box] = p.rgb[box] * (1 - glint) + glint
    # The brass meridian it hangs in, marked in degrees.
    ring = oval(r + .72, r + .72) + [x, y]
    p.area(ring, BRASS, holes=[oval(r + .16, r + .16) + [x, y]], bevel=.20, relief=.18, line=.07)
    for i in range(120):
        t = i * math.pi / 60
        o = np.array([math.cos(t), math.sin(t)])
        p.stroke([[x, y] + o * (r + .24), [x, y] + o * (r + (.56 if i % 5 == 0 else .40))], .05 if i % 5 == 0 else .03)
    for s in (-1, 1):                                            # the pins of the axis
        o = np.array([math.sin(tilt), -math.cos(tilt)]) * s
        w = np.array([-o[1], o[0]])
        c = np.array([x, y])
        p.area([c + o * (r - .10) - w * .16, c + o * (r + .95) - w * .16, c + o * (r + .95) + w * .16, c + o * (r - .10) + w * .16], GOLD, relief=.08, line=.04)
        p.ball(*(c + o * (r + 1.10)), .26, RED, line=.045)


def fire_mountain(p, x, foot, w, h):
    """The Red Mountain, small, with its smoke blowing off to the side."""
    top = foot - h
    for cx, cy, a, b, red in ((x + 3.4, top - 1.55, 2.6, .9, .05), (x + 1.7, top - 1.45, 2.6, 1.3, .20), (x + .25, top - .75, 1.5, 1.1, .5)):
        billow(p, heap(p.rng, cx, cy, a, b), mix((238, 222, 194), (196, 92, 58), red), 2, line=.045)
    t = np.linspace(0, 1, 24)
    left = np.stack([x - w + (w - .45) * t ** .72, foot - h * t ** 1.25 + .10 * np.sin(t * 23)], 1)
    right = np.stack([x + w - (w - .45) * t[::-1] ** .72, foot - h * t[::-1] ** 1.25 + .10 * np.sin(t[::-1] * 19)], 1)
    outline = np.concatenate([left, right])
    box, inside = p.shape(outline)
    _, px, py = p.window(*outline.min(0), *outline.max(0))
    a = (px - x) / np.maximum(py - top + .7, .1)
    heat = np.exp(-np.clip(py - top, 0, None) / 1.1)[..., None]
    p.lay(box, inside, (np.abs(np.sin(a * 4.4)) * .6 + np.abs(np.sin(a * 9 + 1)) * .3) * np.minimum(py - top + .5, 2.5) * .26, np.array(ASH, np.float32) * (1 - heat * .8) + np.array(RED, np.float32) * heat * .8, line=.055)
    for x1, fall in ((-1.3, .80), (.15, .62), (1.5, .86)):
        q = np.linspace(0, 1, 30)
        run = np.stack([x + x1 * q ** 1.2 + .12 * np.sin(q * 13 + x1), top + .05 + fall * h * q], 1)
        wide = .17 - .10 * q
        p.stroke(run, wide + .10), p.stroke(run, wide, EMBER), p.stroke(run[:20], wide[:20] * .4, (250, 196, 92))
    p.area(oval(.50, .13) + [x, top + .02], (250, 180, 70), relief=.03, line=.04)


def great_tree(p, x, foot, h):
    """One of Valenwood's giants, with lit windows in its trunk."""
    bark = (134, 98, 66)
    for s in (-1, 1):
        for reach, up in ((.34, .10), (.20, .04)):
            p.strap(smooth([(x + s * h * .03, foot - h * .22), (x + s * h * .10, foot - h * up), (x + s * h * reach, foot + .05)], 16), lambda u: h * .045 * (1.1 - .8 * u), bark, line=.04)
        p.strap(smooth([(x, foot - h * .45), (x + s * h * .13, foot - h * .60), (x + s * h * .28, foot - h * .68)], 16), lambda u: h * .035 * (1.2 - .6 * u), bark, line=.04)
    p.strap(smooth([(x, foot), (x + h * .02, foot - h * .35), (x, foot - h * .75)], 24), lambda u: h * .085 * (1.25 - .6 * u), bark, line=.05)
    for dx, dy in ((-.02, .16), (.03, .27), (-.01, .39)):
        p.area(oval(h * .016, h * .026) + [x + dx * h, foot - dy * h], (250, 204, 110), relief=0, line=.03, hatch=0)
    for cx, cy, a, b, c in ((-.27, .72, .40, .24, (96, 116, 66)), (.28, .74, .42, .25, (96, 116, 66)), (0, .90, .56, .30, (112, 134, 72)), (-.02, .72, .40, .19, (124, 146, 80))):
        billow(p, heap(p.rng, x + cx * h, foot - cy * h, a * h, b * h), c, 1, line=.045)


def dunes(p, x, foot, w, h, colour=(228, 186, 116)):
    t = np.linspace(-1, 1, 40)
    crest = foot - h * np.exp(-(t * 1.7) ** 2) * (1 + .3 * t)
    p.area(np.concatenate([np.stack([x + w * t, crest], 1), [(x + w, foot + .4), (x - w, foot + .4)]]), colour, bevel=.5, relief=.3, line=.05)
    for k in (.25, .5):
        p.stroke(np.stack([x + w * t[14:32], crest[14:32] + h * k], 1), np.sin(np.linspace(.1, 3.0, 18)) * .04 + .005, mix(colour, TILE, .5))


def desert_hall(p, x, foot, w):
    """A white hall under a blue-green dome, with a slim tower to each side."""
    for s in (-1, 1):
        q = x + s * w * 1.45
        p.area([(q - .20, foot), (q - .16, foot - 2.9 * w), (q + .16, foot - 2.9 * w), (q + .20, foot)], CREAM, relief=.08, bevel=.15, line=.045, angle=1.5)
        p.area(oval(.30, .10, 3) + [q, foot - 2.3 * w], GOLD, relief=.04, line=.035)
        p.area(smooth([(q - .24, foot - 2.88 * w), (q - .20, foot - 3.15 * w), (q, foot - 3.62 * w), (q + .20, foot - 3.15 * w), (q + .24, foot - 2.88 * w)], 24), (54, 128, 128), bevel=.2, relief=.15, line=.045)
    p.area([(x - w, foot), (x - w, foot - 1.25 * w), (x + w, foot - 1.25 * w), (x + w, foot)], CREAM, relief=.04, line=.05, angle=1.5)
    p.area([(x - w * 1.08, foot - 1.2 * w), (x - w * 1.08, foot - 1.4 * w), (x + w * 1.08, foot - 1.4 * w), (x + w * 1.08, foot - 1.2 * w)], GOLD, relief=.05, line=.04)
    t = np.linspace(0, 1, 26)
    half = w * .80 * (1 + .20 * np.sin(t * math.pi)) * (1 - t ** 2.2) ** .62
    dome = np.concatenate([np.stack([x - half, foot - 1.38 * w - t * 1.55 * w], 1), np.stack([x + half, foot - 1.38 * w - t * 1.55 * w], 1)[::-1]])
    p.area(dome, (54, 128, 128), bevel=w * .8, relief=w * .55, line=.055)
    p.stroke([(x, foot - 2.9 * w), (x, foot - 3.45 * w)], [.08, .03])
    p.ball(x, foot - 3.12 * w, .10, GOLD, line=.03)
    for v in (-.62, 0, .62):
        a = np.linspace(math.pi, 0, 14)
        r = w * (.24 if v == 0 else .17)
        p.area(np.concatenate([np.stack([x + v * w + r * np.cos(a), foot - .62 * w - r * 1.3 * np.sin(a)], 1), [(x + v * w + r, foot), (x + v * w - r, foot)]]), mix(DARK, (54, 128, 128), .25), relief=0, line=.035, hatch=0)


def reeds(p, x, foot, n, h):
    for i in range(n):
        u = (i - (n - 1) / 2) * .27
        long, lean = h * p.rng.uniform(.65, 1.0), .16 * u + p.rng.uniform(-.15, .15)
        stalk = smooth([(x + u, foot), (x + u + lean * .4, foot - long * .5), (x + u + lean, foot - long)], 14)
        if i % 2:
            p.strap(stalk, lambda q: .075 * (1 - q) + .012, (104, 130, 74), line=.03)
        else:
            p.stroke(stalk, .055, (84, 104, 56))
            p.strap([stalk[-1] + [0, .42], stalk[-1] + [0, .2], stalk[-1]], .085, (128, 80, 48), line=.03)


def dial(p, x, y, r, south=False):
    """A round boss at each end of the nameplate: a compass, and an astrolabe."""
    p.area(oval(r, r) + [x, y], BRASS, bevel=.28, relief=.24, line=.08)
    p.ball(x, y, r * .80, (240, 226, 188) if not south else NIGHT, line=.05, hatch=.12)
    for i in range(48):
        a = i * math.pi / 24
        o = np.array([math.cos(a), math.sin(a)])
        p.stroke([[x, y] + o * r * .82, [x, y] + o * r * (.94 if i % 4 == 0 else .89)], .05 if i % 4 == 0 else .03)
    if south:
        for k, dx, dy in ((.60, 0, .10), (.36, 0, .28)):
            p.stroke(oval(r * k, r * k, 2, 90).tolist() + [[r * k, 0]] + np.array([x + dx * r, y - dy * r]), .045, GOLD)
        for i in range(8):                                       # its pointers end in flames, one to a star
            a = i * math.pi / 4 + .3
            o = np.array([math.cos(a), math.sin(a)])
            p.leaf([[x, y] + o * r * .30, [x, y] + o * r * .52 + np.array([-o[1], o[0]]) * .08, [x, y] + o * r * .72], r * .07, GOLD, line=.028)
        a = -.62
        o, w = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        p.area([[x, y] - o * r * .90 - w * .07, [x, y] - w * .15, [x, y] + o * r * .90 - w * .07, [x, y] + o * r * .98, [x, y] + o * r * .90 + w * .07, [x, y] + w * .15, [x, y] - o * r * .90 + w * .07, [x, y] - o * r * .98], BRASS, relief=.06, line=.045)
    else:
        for long, turn, c in ((.46, math.pi / 8, BRASS), (.60, math.pi / 4, LAPIS), (.76, 0, RED)):
            for i in range(8 if turn == math.pi / 8 else 4):
                a = turn + i * (math.pi / 4 if turn == math.pi / 8 else math.pi / 2)
                o, w = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
                for s in (-1, 1):                                # each point light on one side, dark on the other
                    p.area([[x, y], [x, y] + (o + s * w) * r * .115, [x, y] + o * r * long], c if s > 0 else CREAM, relief=.02, line=.028, hatch=.3)
    p.ball(x, y, r * .11, GOLD, line=.04)


def atlas_plate(p):
    """The nameplate: lapis under a map's own net of lines, in a brass frame with a map's own scale round it."""
    a, b = 13.7, 2.95
    for s in (-1, 1):
        for up in (-1, 1):
            volute(p, s * (a + .9), up * 2.55, .95, (0 if s < 0 else math.pi) - up * s * .3, s * up * 1.25, BRASS, eye=RED)
    p.area(smooth_corner(a, b, .55), BRASS, bevel=.30, relief=.26, line=.08)
    scale = smooth_corner(a - .33, b - .33, .42)
    p.area(scale, CREAM, relief=.02, line=.05, hatch=.2)
    n, w = 38, (2 * a - 2.1) / 38
    for up in (-1, 1):                                           # degrees, dark and light by turns
        y = up * (b - .57)
        for i in range(0, n, 2):
            q = -a + 1.05 + (i + (up > 0)) * w
            p.area([(q, y - .13), (q + w, y - .13), (q + w, y + .13), (q, y + .13)], (44, 34, 38), relief=0, line=0, hatch=0)
        p.stroke([(-a + 1.05, y - .14), (a - 1.05, y - .14)], .03), p.stroke([(-a + 1.05, y + .14), (a - 1.05, y + .14)], .03)
    field = smooth_corner(a - .74, b - .84, .22)
    box, inside = p.shape(field)
    _, px, py = p.window(*field.min(0), *field.max(0))
    glow = np.exp(-(px / 9) ** 2 - (py / 1.8) ** 2)[..., None]
    stone = np.array((18, 28, 66), np.float32) * (1 - glow) + np.array((38, 74, 132), np.float32) * glow
    fleck = np.clip(noise(p.rng, *px.shape, .16 * p.q, 2) - 1.9, 0, 1)[..., None]                # gold in the stone
    net = np.zeros(px.shape, np.float32)
    for v in np.arange(-6, 7):                                   # meridians bend outwards, parallels bend down
        net = np.maximum(net, np.clip((.018 - np.abs(px - v * 2.1 * (1 - .035 * py * py))) * p.q + .5, 0, 1))
    for v in (-1.5, -.5, .5, 1.5):
        net = np.maximum(net, np.clip((.018 - np.abs(py - v * (1.05 - .0012 * px * px))) * p.q + .5, 0, 1))
    stone = stone + (np.array((150, 170, 196), np.float32) - stone) * (net * .34)[..., None]
    p.lay(box, inside, 0 * px, stone * (1 - fleck) + np.array((222, 176, 92), np.float32) * fleck, shade=.30 * np.exp(-np.clip(inside, 0, None) / .20), line=.06, wash=1.0, gap=.09, hatch=.4)
    p.lines(field, .16, width=.045, colour=GOLD)


def badge(p, x, y, r, who):
    """An enamelled badge for a province."""
    ground = {"Summerset": (74, 138, 150), "High Rock": (70, 92, 142), "Hammerfell": (190, 88, 44), "Skyrim": (76, 98, 122), "Cyrodiil": (134, 34, 40), "Morrowind": (92, 50, 62), "Valenwood": (66, 104, 62),
              "Elsweyr": (88, 62, 112), "Black Marsh": (38, 96, 88)}[who]
    p.area(oval(r, r) + [x, y], GOLD, bevel=.13, relief=.12, line=.055)
    p.ball(x, y, r * .82, ground, line=.045, hatch=.35)
    at = lambda *q: [(x + a * r, y + b * r) for a, b in q]
    flat = dict(relief=.03, bevel=.06, line=.032, hatch=.4)
    if who == "Cyrodiil":                                        # the star of its own title
        for i in range(16):
            a, long = i * math.pi / 8, .70 if i % 2 == 0 else .44
            c, d = math.cos(a), math.sin(a)
            p.area(at((-.12 * d, .12 * c), (long * c, long * d), (.12 * d, -.12 * c)), GOLD if i % 2 == 0 else CREAM, relief=.03, line=.03)
        p.ball(x, y, r * .17, CREAM, line=.035)
    elif who == "Summerset":                                     # a gull over the waves
        for s in (-1, 1):
            p.strap(smooth(at((0, .02), (s * .26, -.34), (s * .66, -.22)), 18), lambda u: r * .105 * (1.1 - u) + .01, CREAM, line=.03)
        p.leaf(at((0, -.20), (.0, .02), (0, .26)), r * .10, CREAM, line=.03)
        for k in (.34, .52):
            t = np.linspace(-.50, .50, 30)
            p.stroke(np.stack([x + t * r * (1.2 - k * .6), y + (k + .05 * np.sin(t * 18)) * r], 1), .045, CREAM)
    elif who == "High Rock":                                     # a castle
        p.area(at((-.50, .48), (-.50, -.12), (-.38, -.12), (-.38, .0), (-.24, .0), (-.24, -.52), (-.13, -.52), (-.13, -.40), (-.05, -.40), (-.05, -.52), (.05, -.52), (.05, -.40), (.13, -.40), (.13, -.52), (.24, -.52), (.24, .0),
                  (.38, .0), (.38, -.12), (.50, -.12), (.50, .48)), CREAM, **flat)
        p.area(at((-.11, .48), (-.11, .22), (0, .10), (.11, .22), (.11, .48)), ground, relief=0, line=.025, hatch=0)
    elif who == "Hammerfell":                                    # a curved sword under a sun
        p.ball(x - .26 * r, y - .28 * r, r * .20, GOLD, line=.03)
        t = np.linspace(0, 1, 30)
        back, edge = smooth(at((-.36, .42), (.20, .34), (.62, -.32)), 30), smooth(at((-.30, .24), (.16, .10), (.62, -.32)), 30)
        p.area(np.concatenate([back, edge[::-1]]), CREAM, **flat)
        p.strap(at((-.40, .16), (-.34, .34), (-.28, .54)), r * .05, GOLD, line=.025)
        p.strap(at((-.36, .34), (-.50, .40), (-.62, .38)), r * .06, GOLD, line=.025)
    elif who == "Skyrim":                                        # a snowy mountain
        p.area(at((-.66, .42), (-.30, -.10), (-.20, .02), (.06, -.56), (.34, -.04), (.42, -.12), (.68, .42)), (150, 158, 164), **flat)
        p.area(at((-.13, -.15), (.06, -.56), (.27, -.16), (.17, -.04), (.10, -.18), (.0, .06), (-.05, -.10)), SNOW, relief=0, line=.025, hatch=0)
    elif who == "Morrowind":                                     # a mushroom tower
        p.strap(at((-.03, .55), (.03, .2), (0, -.12)), lambda u: r * .10 * (1.3 - .5 * u), BONE, line=.03)
        t = np.linspace(math.pi, 0, 24)
        p.area(np.stack([x + .58 * r * np.cos(t), y - (.02 + .46 * np.sin(t) ** .8) * r], 1), (206, 96, 58), relief=.10, bevel=.2, line=.035)
        for v in (-.38, -.16, .16, .38):
            p.stroke(at((v, .0), (v * 1.06, .20)), [.05, .02], BONE)
    elif who == "Valenwood":                                     # a tree
        p.strap(at((0, .60), (0, .2), (0, -.1)), lambda u: r * .10 * (1.5 - .8 * u), (164, 116, 74), line=.03)
        for a, b, k in ((-.30, .02, .24), (.30, .02, .24), (-.16, -.28, .26), (.18, -.28, .26), (0, -.04, .24)):
            p.ball(x + a * r, y + b * r, k * r, (150, 176, 92), line=.03, hatch=.6)
    elif who == "Elsweyr":                                       # both moons, new
        for a, b, k in ((-.12, .04, .54), (.36, -.32, .24)):
            t = np.linspace(.32 * math.pi, 1.68 * math.pi, 40)
            c = math.cos(.32 * math.pi)
            inner = np.stack([.42 + .72 * np.cos(np.linspace(1.24 * math.pi, .76 * math.pi, 30)) + .16, .86 * np.sin(np.linspace(1.24 * math.pi, .76 * math.pi, 30)) * 1.42], 1)
            p.area(np.concatenate([np.stack([np.cos(t), np.sin(t)], 1), inner]) * k * r + [x + a * r, y + b * r], (250, 224, 158) if k > .3 else (232, 150, 112), **flat)
    else:                                                        # a lizard's track of reeds
        for a, lean, long in ((-.34, -.14, .72), (-.12, -.04, 1.0), (.12, .06, .92), (.34, .16, .66)):
            p.stroke(at((a * .5, .56), (a * .8, .1), (a + lean * .5, .56 - long)), .055, (176, 196, 118))
            p.strap(at((a * .93 + lean * .3, .56 - long * .72), (a + lean * .5, .56 - long * .92), (a + lean * .6, .52 - long * 1.04)), r * .075, (214, 160, 92), line=.028)
        p.stroke(at((-.46, .52), (0, .60), (.46, .52)), .05, (176, 196, 118))


def tamriel(p, name, over, fonts):
    rng = p.rng
    heavens(p, 0, -1.6, 22.2, 13.0, 3.3)
    daystar(p, -20.1, -6.9, 1.75)
    moon(p, 18.6, -9.0, 1.95, (204, 120, 88))
    moon(p, 21.6, -6.2, 1.05, (232, 214, 184))
    # The land under it, from the deserts and castles of the west to the jungles and marshes of the east.
    peak(p, -13.4, -2.6, 3.0, 3.6, 5), peak(p, -8.0, -2.6, 3.7, 6.2, 13), peak(p, -10.9, -2.4, 2.7, 4.2, 3)
    fire_mountain(p, 8.2, -2.6, 4.0, 4.9)
    for x, y, w, h in ((-12.4, -7.6, 3.6, 1.1), (12.9, -8.9, 3.0, .9)):
        billow(p, heap(rng, x, y, w, h), mix(CREAM, (238, 196, 150), .25), 2)
    great_tree(p, 15.6, -2.3, 5.6)
    fungus(p, 11.6, -2.2, 3.7, 1.35, (176, 108, 70), .15)
    fungus(p, 13.0, -2.0, 2.5, .95, DUSK, -.10)
    dunes(p, -18.6, -1.8, 4.6, 1.5), dunes(p, -14.6, -1.7, 3.4, 1.2, (214, 166, 98))
    desert_hall(p, -17.9, -2.6, 1.05)
    fillers.palm(p, -20.4, -2.2, 1.0, -.25), fillers.palm(p, -15.4, -2.1, .85, .25)
    p.area(smooth([(-14.6, -1.2), (-13.2, -2.9), (-11.3, -3.6), (-9.6, -3.0), (-7.8, -1.2)], 50), (150, 158, 98), bevel=.8, relief=.35, line=.06)
    keep(p, -12.4, -2.9, .42, 1.8, (70, 92, 142)), keep(p, -10.2, -2.9, .42, 1.8, (70, 92, 142))
    p.area([(-12.2, -2.7), (-12.2, -4.2), (-10.4, -4.2), (-10.4, -2.7)], STONE, relief=.03, line=.045, angle=1.5)
    keep(p, -11.3, -2.8, .56, 2.5, (70, 92, 142))
    p.area(smooth([(21.8, -1.0), (20.0, -2.2), (17.6, -2.6), (14.4, -2.2), (11.4, -2.0), (9.0, -1.2)], 50), (112, 138, 82), bevel=.7, relief=.3, line=.06)
    reeds(p, 19.2, -1.7, 9, 2.5), reeds(p, 17.7, -1.6, 5, 1.5)
    # The sea round it all.
    water = (92, 138, 150)
    breakers(p, -1.5, -24.6, -11.0, 1.7, .40, mix(water, CREAM, .16), 2), breakers(p, -1.5, 11.0, 24.6, 1.7, .40, mix(water, CREAM, .16), 2)
    paste(p, "galleon", -21.6, -.2, 5.6)
    paste(p, "serpent", 21.4, -.1, 6.2, True)
    breakers(p, -.25, -25.0, -11.0, 1.7, .50, water, 3), breakers(p, -.25, 11.0, 25.0, 1.7, .50, water, 3)
    globe(p, 0, -9.75, 4.75)
    who = ("Summerset", "High Rock", "Hammerfell", "Skyrim", "Cyrodiil", "Morrowind", "Valenwood", "Elsweyr", "Black Marsh")
    for i, q in enumerate(who):                                  # nine badges on a chain
        x, y = (i - 4) * 2.75, 4.35 - .06 * (i - 4) ** 2 * .5
        if i < 8:
            pearls(p, x, x + 2.75, y - .45, .55, .085)
        p.strap([(x, 2.8), (x, 3.2), (x, y - .8)], .07, GOLD, line=.03)
    for s in (-1, 1):
        dial(p, s * 15.7, 0, 2.55, s > 0)
    atlas_plate(p)
    lettering(p, name, 23.6, 3.55, fonts / "IMFellFrenchCanon.ttf")
    ribbon(p, over, -3.75, 5.9, fonts / "IMFellEnglish-Italic.ttf")
    for i, q in enumerate(who):
        badge(p, (i - 4) * 2.75, 4.35 - .03 * (i - 4) ** 2 + (.12 if i == 4 else 0), 1.45 if i == 4 else 1.05, q)


# name of the map: (the drawing; left, top, right and foot of it; where the map's frame passes behind it)
SCENES = {"Morrowind": (morrowind, (-22.2, -13.7, 22.2, 6.0), 4.3), "Kingdom of Anvil": (anvil, (-27, -12.0, 27, 5.5), 4.1),
          "The Reach": (reach, (-23.4, -12.6, 23.4, 5.6), 4.1), "Skyrim": (skyrim, (-24.2, -13.0, 24.2, 5.6), 4.1),
          "Cyrodiil": (cyrodiil, (-26, -14.0, 26, 5.4), 4.0), "Tamriel": (tamriel, (-26, -16.4, 26, 6.1), 4.0)}
PLATE = (-16, -5, 32, 8.3)  # the nameplate with its ribbon: x, y, width and height


def draw_masthead(name, over, g, theme, rng, fonts):
    """The whole title as an RGBA picture, `g` pixels to the unit."""
    draw, box, _ = SCENES[name]
    fine = 1.5
    p = Plate(*box, g * fine, theme, rng)
    draw(p, name, over, fonts)
    p.a = np.clip(p.a * 1.3, 0, 1)                               # body colour rather than a wash
    im = p.picture(round(p.w / fine), round(p.h / fine))
    # It stands a little off the sheet.
    a = np.asarray(im.getchannel("A"), np.float32) / 255
    cast = blur(np.roll(a, (round(.16 * g), round(.12 * g)), (0, 1)), .16 * g) * .34
    under = np.zeros(a.shape + (4,), np.float32)
    under[..., :3], under[..., 3] = np.array((54, 30, 16)), cast * 255
    out = Image.fromarray(np.uint8(under), "RGBA")
    out.alpha_composite(im)
    return out


if __name__ == "__main__":
    import sys
    from themes import THEMES
    who, over, theme = dict(anvil=("Kingdom of Anvil", "The Province of Cyrodiil", "anvil"), reach=("The Reach", "The Province of Skyrim", "reach"), skyrim=("Skyrim", "The Province of", "nord"), cyrodiil=("Cyrodiil", "The Province of", "imperial"), tamriel=("Tamriel", "Starry Heart of Dawn's Beauty", "plain")).get(sys.argv[2] if len(sys.argv) > 2 else "", ("Morrowind", "The Province of", "plain"))
    im = draw_masthead(who, over, 45, THEMES[theme], seeded("x", "masthead"), wm.HERE / "fonts")
    back = Image.new("RGBA", im.size, THEMES[theme].paper + (255,))
    back.alpha_composite(im)
    back.convert("RGB").save(sys.argv[1])
