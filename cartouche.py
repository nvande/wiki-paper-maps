"""Title ornaments in the manner of old printed maps.

Everything is built the way a copperplate was: shapes are modelled in low relief, their
shadows are cut as hatched lines that swell where it is darker, the outline is heavier on
the shaded side, and thin watercolour is laid over by hand.

Positions are in "g", a unit that follows the size of the title, with the centre of the
lettering at (0, 0).
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from themes import blur, noise, smoothstep

TAU = 2 * math.pi

# Colours a colourist would have to hand: main, second, small accents and the panel.
PAINTS = dict(
    plain=((150, 120, 84), (146, 66, 44), (206, 164, 84), (240, 224, 186)),
    hlaalu=((112, 128, 74), (170, 84, 40), (218, 172, 66), (246, 230, 178)),
    redoran=((168, 62, 44), (112, 84, 66), (214, 156, 84), (238, 210, 172)),
    telvanni=((124, 98, 142), (112, 132, 92), (196, 134, 74), (228, 218, 188)),
    indoril=((74, 106, 160), (188, 150, 72), (222, 188, 104), (240, 236, 218)),
    temple=((136, 58, 70), (104, 112, 118), (206, 154, 76), (238, 228, 208)),
    imperial=((166, 50, 50), (72, 88, 132), (214, 174, 90), (248, 240, 214)),
    dres=((112, 124, 90), (128, 92, 58), (190, 160, 100), (222, 216, 194)),
    ashlander=((158, 72, 40), (70, 116, 114), (222, 178, 112), (220, 184, 138)),
)


def paints_for(theme):
    """The theme's paints, with a city's own colour, let down with a little white, for the second."""
    main, second, gold, panel = PAINTS[theme.name]
    return main, tuple(.82 * v + 42 for v in theme.city) if theme.city else second, gold, panel


def curl(cx, cy, r0, r1, a0, turns, n=70):
    """A spiral from radius r0 at angle a0 inwards to r1. Positive turns run clockwise."""
    t = np.linspace(0, 1, n)
    r = r0 * (r1 / r0) ** t
    a = a0 + turns * TAU * t
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def oval(a, b, p=2.0, n=240):
    """A superellipse: p=2 is an ellipse, more is squarer."""
    t = np.linspace(0, TAU, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return np.stack([a * np.sign(c) * np.abs(c) ** (2 / p), b * np.sign(s) * np.abs(s) ** (2 / p)], 1)


def smooth(points, n=60, closed=False):
    """A soft curve through a few points (Catmull-Rom)."""
    p = np.asarray(points, np.float64)
    q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, max(3, n // (len(q) - 3)), endpoint=False)[:, None]
        a, b, c, d = q[i - 1:i + 3]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.concatenate(out)
    return out if closed else np.concatenate([out, p[-1:]])


class Plate:
    """An engraved, hand-coloured picture under construction."""

    def __init__(self, x0, y0, x1, y1, q, theme, rng):
        self.x0, self.y0, self.q, self.t, self.rng = x0, y0, q, theme, rng
        self.w, self.h = int(math.ceil((x1 - x0) * q)), int(math.ceil((y1 - y0) * q))
        self.rgb = np.zeros((self.h, self.w, 3), np.float32)
        self.a = np.zeros((self.h, self.w), np.float32)
        self.ink = np.array(theme.ink, np.float32) / 255
        # Old colour: greyed a little, and gone over to the tint of the paper.
        paper = np.array(theme.paper, np.float32)
        self.paints = tuple(tuple(float(v) for v in (.80 * (.86 * np.array(c) + .14 * np.mean(c)) + .20 * paper * (.55 if i < 2 else .95)))
                            for i, c in enumerate(paints_for(theme)))
        # A slow wander, so that no two hatched lines run quite parallel.
        self.wander = noise(rng, self.h, self.w, q * 1.6, 3).astype(np.float32)
        self.pool = noise(rng, self.h, self.w, q * .7, 4).astype(np.float32)

    # -- shapes -----------------------------------------------------------

    def window(self, x0, y0, x1, y1, pad=.12):
        lo = lambda v, o, top: int(min(max(0, (v - pad - o) * self.q), top - 3))
        hi = lambda v, o, top: int(min(top, max(3, (v + pad - o) * self.q + 1)))
        ax, ay = lo(x0, self.x0, self.w), lo(y0, self.y0, self.h)
        box = (slice(ay, max(ay + 3, hi(y1, self.y0, self.h))), slice(ax, max(ax + 3, hi(x1, self.x0, self.w))))
        yy, xx = np.mgrid[box].astype(np.float32)
        return box, xx / self.q + self.x0, yy / self.q + self.y0

    def shape(self, outline, holes=()):
        """Distance inside a polygon, less any holes in it."""
        p = np.asarray(outline, np.float64)
        box, x, _ = self.window(*p.min(0), *p.max(0))
        m = np.zeros(x.shape, np.uint8)
        corner = np.array([box[1].start, box[0].start]) / self.q + [self.x0, self.y0]
        for k, poly in enumerate([p] + [np.asarray(h) for h in holes]):
            cv2.fillPoly(m, [np.int32(np.round((poly - corner) * self.q * 16))], 0 if k else 1, cv2.LINE_8, 4)
        return box, self.inside(m)

    def inside(self, m):
        d = cv2.distanceTransform(np.uint8(m), cv2.DIST_L2, 5) - cv2.distanceTransform(np.uint8(1 - m), cv2.DIST_L2, 5)
        return blur(d.astype(np.float32), .8) / self.q

    def along(self, pts, reach):
        """Position along a curve (0 to 1), signed offset across it, and its length."""
        p = np.asarray(pts, np.float32)
        box, x, y = self.window(p[:, 0].min() - reach, p[:, 1].min() - reach, p[:, 0].max() + reach, p[:, 1].max() + reach)
        best, s, d, run = np.full(x.shape, 1e9, np.float32), np.zeros_like(x), np.zeros_like(x), 0.0
        for a, b in zip(p, p[1:]):
            step = float(np.hypot(*(b - a)))
            if step < 1e-6:
                continue
            ux, uy = (b - a) / step
            t = np.clip((x - a[0]) * ux + (y - a[1]) * uy, 0, step)
            side = (x - a[0]) * uy - (y - a[1]) * ux
            dist = np.hypot(x - a[0] - ux * t, y - a[1] - uy * t)
            near = dist < best
            best, s, d = np.where(near, dist, best), np.where(near, run + t, s), np.where(near, np.copysign(dist, side), d)
            run += step
        return box, s / run, d, run

    # -- cutting and colouring -------------------------------------------

    def lay(self, box, inside, height, colour, shade=0.0, line=.052, wash=.86, angle=.9, gap=.115, hatch=1.0):
        """Cut one shape into the plate and colour it.

        `height` is its relief in g, `shade` extra darkness from 0 to 1.
        """
        q, yx = self.q, np.mgrid[box].astype(np.float32)
        height = np.broadcast_to(np.asarray(height, np.float32), inside.shape)
        gy, gx = np.gradient(height * q)
        light = (gx * .50 + gy * .62 + .61) / np.sqrt(gx ** 2 + gy ** 2 + 1)
        tone = np.clip((.60 - light) / .62, 0, 1) + shade
        wander = self.wander[box] * .55

        def cut(turn, dark):
            """Parallel lines, as wide as the shadow is dark."""
            p = (yx[1] * math.cos(turn) + yx[0] * math.sin(turn)) / (gap * q) + wander
            saw = np.abs(p - np.floor(p) - .5) * 2
            return np.clip((dark - saw) * gap * q * .5 + .5, 0, 1) * (dark > .05)

        ink = np.maximum(cut(angle, np.clip(tone * 1.02, 0, .86) * hatch), cut(angle + 1.25, np.clip((tone - .48) * 1.2, 0, .7) * hatch))
        # The outline swells on the side away from the light.
        ey, ex = np.gradient(inside * q)
        if line:
            weight = line * (1 + .25 * self.pool[box] + .95 * np.clip(-(ex * .6 + ey * .75), -.4, 1))
            ink = np.maximum(ink, np.clip((weight - inside) * q + .5, 0, 1))
        cover = np.clip(inside * q + .5, 0, 1)
        paint = np.array(colour, np.float32) / 255
        # Watercolour: uneven, and darker where it pooled along the edges.
        paint = paint * (1 + .075 * self.pool[box] + .42 * np.clip(light - .61, -.6, .4)
                         - .17 * np.exp(-np.clip(inside, 0, None) / .07))[..., None]
        paint = np.clip(paint, 0, 1)
        ink = ink[..., None]
        rgb = paint * (1 - ink) + self.ink * ink
        # Rubbed thin in places, so the sheet shows through.
        thin = wash * (1 - .30 * smoothstep(self.wander[box] + .5 * self.pool[box], .15, 1.5) - .06)
        a = (cover * (thin + (1 - thin) * ink[..., 0] * .97))[..., None]
        under = self.a[box][..., None]
        # What lies beneath doesn't show through: a shape covers the lines behind it.
        solid = cover[..., None]
        keep = under * (1 - solid)
        total = a + keep
        self.rgb[box] = (rgb * a + self.rgb[box] * keep) / np.maximum(total, 1e-4)
        self.a[box] = total[..., 0]

    def cast(self, box, inside, reach=.16, dark=.55):
        """Hatched shadow thrown on whatever is already there, down and to the right."""
        off = int(reach * self.q)
        m = np.zeros((self.h + 2 * off, self.w + 2 * off), np.float32)
        ys, xs = box
        m[ys.start + off:ys.start + off + inside.shape[0], xs.start + off:xs.start + off + inside.shape[1]] = inside > 0
        m = m[:self.h, :self.w]
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32) if m.any() else (0, 0)
        saw = np.abs(((yy - xx * .35) / (.10 * self.q) + self.wander * .5) % 1 - .5) * 2
        ink = np.clip((dark - saw) * .05 * self.q + .5, 0, 1) * m * (self.a > .02)
        self.rgb = self.rgb * (1 - ink[..., None]) + self.ink * ink[..., None]
        self.a = np.maximum(self.a, ink * self.a)

    def area(self, outline, colour, holes=(), relief=.10, bevel=.16, **k):
        """A flat piece with a rounded edge."""
        box, inside = self.shape(outline, holes)
        self.lay(box, inside, relief * np.sqrt(np.clip(1 - (1 - np.clip(inside / bevel, 0, 1)) ** 2, 0, 1)), colour, **k)
        return box, inside

    def strap(self, pts, half, colour, round_=.75, taper=None, shade=None, **k):
        """A strip following a curve; `half` is its half width, or a function of 0..1."""
        wide = half if callable(half) else (lambda u: half + 0 * u)
        reach = float(np.max(wide(np.linspace(0, 1, 50)))) + .05
        box, u, d, _ = self.along(pts, reach)
        w = np.maximum(wide(u), 1e-3)
        v = np.clip(d / w, -1, 1)
        height = round_ * w * np.sqrt(1 - v ** 2)
        self.lay(box, w - np.abs(d), height, colour, shade=shade(u, v) if shade else 0.0, **k)

    def leaf(self, pts, half, colour, lobes=0, **k):
        """An acanthus-like leaf: a swelling blade with a midrib and lobed edges."""
        box, u, d, L = self.along(pts, half * 1.25)
        swell = np.clip(np.sin(np.clip(u, 0, 1) ** .72 * math.pi), 0, 1) ** .8
        cut = 1.0 - (.34 * np.abs(np.sin(lobes * math.pi * (u - np.abs(d) / L * .7))) ** .6 * (u < .96) if lobes else 0)
        w = np.maximum(half * swell * cut * (1.12 if lobes else 1), 1e-3)
        v = np.clip(d / w, -1, 1)
        height = half * (.75 * np.sqrt(1 - v ** 2) - .55 * np.exp(-(d / (half * .16)) ** 2))
        if lobes:
            height += half * .16 * np.cos(2 * lobes * math.pi * (u - np.abs(d) / L * .7))
        k.setdefault("line", .040)
        self.lay(box, w - np.abs(d), height, colour, **k)

    def ball(self, x, y, r, colour, ry=None, **k):
        ry = ry or r
        box, px, py = self.window(x - r, y - ry, x + r, y + ry)
        e = np.hypot((px - x) / r, (py - y) / ry)
        k.setdefault("line", .040)
        self.lay(box, (1 - e) * min(r, ry), min(r, ry) * .9 * np.sqrt(np.clip(1 - e ** 2, 0, 1)), colour, **k)

    def stroke(self, pts, widths, colour=None):
        """A pen stroke whose width changes along its length."""
        p = np.asarray(pts, np.float64)
        w = np.broadcast_to(np.asarray(widths, np.float64), (len(p),))
        reach = float(w.max())
        box, x, _ = self.window(*(p.min(0) - reach), *(p.max(0) + reach))
        m = np.zeros(x.shape, np.uint8)
        corner = np.array([box[1].start, box[0].start]) / self.q + [self.x0, self.y0]
        z = np.int32(np.round((p - corner) * self.q * 16))
        for i in range(len(z) - 1):
            cv2.line(m, tuple(int(v) for v in z[i]), tuple(int(v) for v in z[i + 1]), 255,
                     max(1, int(round((w[i] + w[i + 1]) * self.q / 2))), cv2.LINE_AA, 4)
        a = (m.astype(np.float32) / 255)[..., None]
        c = self.ink if colour is None else np.array(colour, np.float32) / 255
        under = self.a[box][..., None]
        total = a + under * (1 - a)
        self.rgb[box] = (c * a + self.rgb[box] * under * (1 - a)) / np.maximum(total, 1e-4)
        self.a[box] = total[..., 0]

    def lines(self, outline, *insets, width=.035, colour=None):
        """Fine lines running round inside an outline."""
        box, inside = self.shape(outline)
        c = self.ink if colour is None else np.array(colour, np.float32) / 255
        for at in insets:
            a = np.clip((width / 2 - np.abs(inside - at)) * self.q + .5, 0, 1)[..., None]
            self.rgb[box] = self.rgb[box] * (1 - a) + c * a
            self.a[box] = np.maximum(self.a[box], a[..., 0])

    def raised(self, mask, x, y, colour, relief=.07, **k):
        """A picture mask (device or letter) centred at (x, y), carved in relief."""
        h, w = mask.shape
        cx, cy = int((x - self.x0) * self.q - w / 2), int((y - self.y0) * self.q - h / 2)
        if cx < 0 or cy < 0 or cx + w > self.w or cy + h > self.h:
            return
        inside = self.inside(mask > .5)
        self.lay((slice(cy, cy + h), slice(cx, cx + w)), inside,
                 relief * np.clip(inside / .06, 0, 1), colour, **k)

    def device(self, x, y, r, colour, **k):
        """The alignment's crest or device."""
        n = max(12, int(r * 2 * self.q))
        im = Image.new("L", (n, n), 0)

        class Flat:
            ink, accent, second, paper = 255, 0, 0, 0
        self.t.motif(ImageDraw.Draw(im), n / 2, n / 2, n * .48, Flat)
        k.setdefault("line", .016)
        k.setdefault("hatch", .25)
        k.setdefault("wash", 1.0)
        self.raised(np.asarray(im, np.float32) / 255, x, y, colour, **k)

    def picture(self, w, h):
        out = np.dstack([self.rgb * self.a[..., None], self.a])
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
        out[..., :3] /= np.maximum(out[..., 3:], 1e-4)
        return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255 + .5), "RGBA")


# --------------------------------------------------------------------------
# The ornaments. Each is given half the width and height of the lettering.
# --------------------------------------------------------------------------

def volute(p, x, y, r, a0, turns, colour, wide=.24, eye=None):
    """A strap that rolls up into a scroll."""
    p.strap(curl(x, y, r, r * .20, a0, turns), lambda u: wide * r * (1.25 - .75 * u), colour,
            shade=lambda u, v: .16 * u)
    p.ball(x, y, r * .25, eye or colour)


def shell(p, x, y, r, colour, back, up=-1, n=7):
    """A palmette: a fan of leaves over a pair of small scrolls."""
    order = sorted(range(n), key=lambda i: -abs(i - (n - 1) / 2))
    for i in order:
        a = (i - (n - 1) / 2) / ((n - 1) / 2)
        long = r * (1.0 - .30 * a * a)
        ang = up * math.pi / 2 + a * 1.25 * (-up)
        q = np.linspace(0, 1, 16)
        bend = ang + a * .5 * q * (-up)
        pts = np.stack([x + long * q * np.cos(bend), y + long * q * np.sin(bend)], 1)
        p.leaf(pts, r * .17, colour if i % 2 else back)
    p.ball(x, y + up * r * .05, r * .20, colour)


def strapwork(p, w, h):
    """A coloured cartouche of cut and curled strapwork, as on the Dutch atlases."""
    main, second, gold, panel = p.paints
    a, b = w + .95, h + .72
    # Behind: a cut-out plate with lobes, in the second colour.
    t = np.linspace(0, TAU, 400, endpoint=False)
    base = oval(a + .95, b + .80, 2.7, 400)
    lobes = 1 + (.085 * np.cos(t * 8) + .035 * np.cos(t * 16)) * np.array(1.0)
    p.area(base * np.stack([1 + (lobes - 1) * .55, lobes], 1), second, bevel=.22, relief=.14)
    for sx in (-1, 1):
        for sy in (-1, 1):
            # Leaves breaking out from behind the corners.
            x, y = sx * (a + .25), sy * (b + .05)
            p.leaf(smooth([(x - sx * .2, y - sy * .1), (x + sx * .7, y + sy * .20), (x + sx * 1.25, y + sy * .75)], 24), .30, gold, 3)
        p.leaf(smooth([(sx * (a + .3), 0), (sx * (a + 1.0), -.05), (sx * (a + 1.75), .10)], 20), .27, gold, 2)
    ring, hole = oval(a + .52, b + .50, 2.9), oval(a, b, 2.9)
    p.area(ring, main, holes=[hole], bevel=.20, relief=.17)
    p.area(oval(a + .07, b + .07, 2.9), panel, relief=.0, hatch=0, wash=.55)
    p.lines(oval(a, b, 2.9), .14, width=.030)
    for sx in (-1, 1):
        for sy in (-1, 1):
            volute(p, sx * (a * .90 + .30), sy * (b + .42), .62, (math.pi if sx > 0 else 0) + (.55 * sx * sy), sx * sy * 1.35, main, eye=gold)
        volute(p, sx * (a + .66), -.46, .40, math.pi / 2, -sx * 1.2, main, eye=gold)
        volute(p, sx * (a + .66), .46, .40, -math.pi / 2, sx * 1.2, main, eye=gold)
        for x in (.42, ):                                        # studs along the frame
            for sy in (-1, 1):
                p.ball(sx * a * x, sy * (b + .26), .10, gold)
    shell(p, 0, -b - .28, 1.05, gold, second)
    shell(p, 0, b + .30, .70, gold, second, up=1, n=5)
    p.ball(0, b + .30 + .92, .10, gold)


def tablet(p, w, h):
    """A tablet in a border of coloured scrollwork, like the frame of a world map."""
    main, second, gold, panel = p.paints
    a, b, T = w + .62, h + .50, 1.10
    rect = lambda x, y: [(-x, -y), (x, -y), (x, y), (-x, y)]
    p.area(rect(a + T + .16, b + T + .16), gold, bevel=.10, relief=.10)
    p.area(rect(a + T, b + T), main, relief=0, hatch=0, wash=.94)
    # A vine running round the border, curling alternately to each side.
    cream = tuple(int(v * .35 + c * .65) for v, c in zip(gold, panel))
    n = 0
    for (x0, y0), (x1, y1) in (((-a, -b - T / 2), (a, -b - T / 2)), ((a, b + T / 2), (-a, b + T / 2)),
                               ((-a - T / 2, b), (-a - T / 2, -b)), ((a + T / 2, -b), (a + T / 2, b))):
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        count = max(2, round(L / 1.15))
        step = L / count
        at = lambda s, o: np.stack([x0 + ux * s - uy * o, y0 + uy * s + ux * o], -1)
        s = np.linspace(.05, L - .05, 40 * count)
        p.strap(at(s, .20 * np.sin(s / step * math.pi)), .050, cream, line=.024, hatch=.6)
        for i in range(count):
            side = 1 if i % 2 else -1
            m = (i + .5) * step
            c = curl(0, 0, .29, .07, math.pi * .95 * side, 1.15 * side, 40)
            p.strap(at(m + c[:, 0], -side * .13 + c[:, 1]), lambda u: .060 - .025 * u, cream, line=.024, hatch=.6)
            p.ball(*at(np.float64(m), np.float64(-side * .13)), .085, second if i % 2 else gold, line=.024)
            for k in (-1, 1):
                q = np.linspace(0, 1, 12)
                p.leaf(at(m + k * (.20 + .30 * q), side * (.16 + .22 * np.sin(q * 2.2))), .085,
                       second if (i + n) % 2 else gold, line=.024, hatch=.6)
        n += 1
    for sx in (-1, 1):                                           # roundels at the corners
        for sy in (-1, 1):
            x, y = sx * (a + T / 2), sy * (b + T / 2)
            p.ball(x, y, .86, second, line=.05, hatch=.5)
            p.area(oval(.68, .68) + [x, y], panel, bevel=.06, relief=.05)
            p.device(x, y, .52, main)
    p.area(rect(a + .16, b + .16), gold, bevel=.08, relief=.10)
    p.area(rect(a, b), panel, relief=0, hatch=0, wash=.62)
    p.lines(rect(a, b), .13, .20, width=.026)


def ribbon_scroll(p, w, h):
    """The name on an unfurled ribbon under a crest."""
    main, second, gold, panel = p.paints
    a, b = w + .85, h + .62
    dip = .20
    # The band bows very slightly, enough to look like cloth rather than a box.
    s = np.linspace(-1, 1, 60)
    bow = dip * (1 - s ** 2)
    dark = tuple(int(v * .62) for v in panel)
    for sx in (-1, 1):
        x0, y0 = sx * a, dip * .2 + .62
        # The end beyond the fold, waving, with a swallow tail.
        u = np.linspace(0, 1, 40)
        cx, cy = x0 - sx * .95 + sx * u * 3.1, y0 + .30 * np.sin(u * 4.6 + .4)
        half = b * .94
        top = np.stack([cx, cy - half], 1)
        low = np.stack([cx, cy + half], 1)
        notch = np.array([[cx[-1] - sx * .85, cy[-1]]])
        box, inside = p.shape(np.concatenate([top, notch, low[::-1]]))
        _, px, _ = p.window(*np.concatenate([top, low]).min(0), *np.concatenate([top, low]).max(0))
        wave = np.clip((px - cx[0]) / (cx[-1] - cx[0]), 0, 1)
        p.lay(box, inside, .34 * np.sin(wave * 6.4 + (1.2 if sx > 0 else 3.6)), panel,
              shade=.42 * np.exp(-((wave - .25) / .13) ** 2))
        for o in (-1, 1):
            p.stroke(np.stack([cx[4:-1], cy[4:-1] + o * (half - .20)], 1), .035, None)
        # The fold itself, in shadow.
        p.area([(x0, b - .02), (x0 - sx * .95, b - .02), (x0 - sx * .95, y0 + half + .30 * math.sin(.4)), (x0 - sx * .5, b + .35)],
               dark, relief=0, shade=.62)
    outline = np.concatenate([np.stack([s * a, -b + bow - dip], 1), np.stack([s * a, b + bow - dip], 1)[::-1]])
    box, inside = p.shape(outline)
    _, px, _ = p.window(*outline.min(0), *outline.max(0))
    e = np.abs(px) / a
    p.lay(box, inside, .55 * np.sqrt(np.clip(1 - np.clip((e - .86) / .16, 0, 1) ** 2, 0, 1)), panel, wash=.84)
    for o in (-1, 1):                                            # a coloured edge along it
        for at, wd, c in ((.20, .13, main), (.10, .03, None), (.30, .03, None)):
            p.stroke(np.stack([s * (a - .06), o * (b - at) + bow - dip], 1), wd, c)
    # A crest over the middle, between two leaves.
    y = -b - dip - .55
    for sx in (-1, 1):
        for k, (dx, dy, wd, c) in enumerate(((2.35, .30, .30, main), (1.95, -.38, .27, gold), (1.25, -.85, .24, main))):
            p.leaf(smooth([(sx * .35, y + .15), (sx * (dx * .55), y + dy * .4 - .20), (sx * dx, y + dy + .10)], 24), wd, c, 3)
        volute(p, sx * 1.02, y + .42, .36, -math.pi / 2, sx * 1.2, gold)
    p.area(oval(.86, 1.0, 2.3) + [0, y - .10], gold, bevel=.16, relief=.16)
    p.area(oval(.66, .80, 2.3) + [0, y - .10], main, bevel=.08, relief=.06, hatch=.5)
    p.device(0, y - .10, .62, panel)


def parchment_scroll(p, w, h):
    """The name written on a curling sheet of parchment."""
    main, second, gold, panel = p.paints
    a, b, rng = w + 1.25, h + .72, p.rng
    n = 70
    edge = lambda: .085 * noise(rng, 2, n, 5, 3)[0]
    y = np.linspace(-b, b, n)
    left, right = -a + edge() + .10 * np.cos(y * 1.3), a + edge() - .10 * np.cos(y * 1.1 + .5)
    sheet = np.concatenate([np.stack([left, y], 1), np.stack([right, y], 1)[::-1]])
    box, inside = p.shape(sheet)
    _, px, py = p.window(*sheet.min(0), *sheet.max(0))
    # It springs up towards the rolls and at the sides.
    height = .50 * (np.abs(px) / a) ** 9
    shade = .50 * np.exp(-(py + b - .18) / .16) * (py > -b) + .22 * np.exp(-(b - py) / .16)
    p.lay(box, inside, height, panel, shade=np.clip(shade, 0, .75), wash=.84, angle=1.45)
    for k in range(5):                                           # nicks along the edges
        sx, yy = rng.choice([-1, 1]), rng.uniform(-b * .7, b * .7)
        p.stroke([(sx * a, yy), (sx * (a - .20), yy + .05), (sx * (a - rng.uniform(.3, .5)), yy + .02)], [.05, .03, .012])
    for sy in (-1, 1):                                           # the rolls
        r, over = .40, .38
        yy = sy * (b + .12)
        s = np.linspace(-1, 1, 60)
        up, lo = yy - r + .025 * np.sin(s * 5 + sy), yy + r + .025 * np.sin(s * 6 + 1)
        roll = np.concatenate([np.stack([s * (a + over), up], 1), np.stack([s * (a + over), lo], 1)[::-1]])
        box, inside = p.shape(roll)
        _, px, py = p.window(*roll.min(0), *roll.max(0))
        v = np.clip((py - yy) / r, -1, 1)
        p.lay(box, inside, r * 1.0 * np.sqrt(1 - v ** 2), panel, wash=.90, angle=1.52, gap=.10)
        for sx in (-1, 1):                                       # seen end on, the parchment winds round
            x = sx * (a + over)
            p.ball(x, yy, .20, tuple(int(v * .80) for v in panel), ry=r, shade=.10)
            c = curl(0, 0, .86, .16, sx * .6, 2.1 * sx, 60)
            p.stroke(np.stack([x + c[:, 0] * .20, yy + c[:, 1] * r], 1), .036)
        # A cord tied round each roll, in the alignment's colour.
    for sx in (-1, 1):
        x = sx * a * .72
        p.strap([(x - .06, -b - .54), (x + .02, -b - .12), (x + .10, b * 0 - b + .30)], .10, main)
        p.ball(x + .02, -b - .10, .17, main)
        for k in (-1, 1):
            p.strap(smooth([(x + .02, -b), (x + k * .22, -b + .30), (x + k * .30, -b + .62)], 20), lambda u: .070 * (1 - .3 * u), main)


def portal(p, w, h):
    """An architectural frame, as on engraved title pages."""
    main, second, gold, panel = p.paints
    a, b, cw = w + .55, h + .48, .62
    stone = tuple(int(.62 * v + .38 * c) for v, c in zip(panel, main))
    W = a + 2 * cw + .30
    rect = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    p.area(rect(-a - .10, -b, a + .10, b), panel, relief=0, hatch=0, wash=.60)
    p.lines(rect(-a, -b, a, b), .14, .22, width=.026)
    for sx in (-1, 1):                                           # columns
        x = sx * (a + cw)
        box, inside = p.shape([(x - .33, -b + .42), (x + .33, -b + .42), (x + .39, b - .32), (x - .39, b - .32)])
        _, px, _ = p.window(x - .39, -b + .42, x + .39, b - .32)
        v = np.clip((px - x) / .40, -1, 1)
        flute = np.arcsin(v) * 5.5
        p.lay(box, inside, .40 * np.sqrt(1 - v ** 2) + .035 * np.abs(np.cos(flute)), stone, angle=0.02, gap=.09)
        p.area(rect(x - .56, b - .34, x + .56, b - .16), stone, bevel=.09, relief=.09)
        p.area(rect(x - .64, b - .18, x + .64, b + .04), stone, bevel=.08, relief=.08)
        for k in (-1, 1):                                        # leaves and scrolls of the capital
            p.leaf(smooth([(x, -b + .50), (x + k * .26, -b + .34), (x + k * .50, -b + .30)], 14), .16, gold)
            volute(p, x + k * .36, -b + .16, .23, -math.pi / 2, k * 1.2, gold)
        p.leaf([(x, -b + .52), (x, -b + .30), (x, -b + .02)], .17, gold)
    y = -b - .02
    p.area(rect(-W, y - .24, W, y + .02), stone, bevel=.08, relief=.08)
    p.area(rect(-W + .10, y - .80, W - .10, y - .22), main, bevel=.05, relief=.03, hatch=.7)
    n = max(3, int(2 * W / 1.25))
    for i in range(n):                                           # a frieze of leaves and studs
        x = (i - (n - 1) / 2) * (2 * W - .5) / n
        p.ball(x, y - .51, .13, gold)
        for k in (-1, 1):
            p.leaf([(x + k * .14, y - .51), (x + k * .32, y - .58), (x + k * .50, y - .47)], .085, gold, line=.028)
    p.area(rect(-W - .16, y - 1.02, W + .16, y - .78), stone, bevel=.08, relief=.10)
    top, rise = y - 1.02, min(1.75, .32 * W + .35)
    # A pediment broken in the middle to hold the crest.
    for sx in (-1, 1):
        q = np.linspace(0, 1, 30)
        line = np.stack([sx * (W + .10 - q * (W - .72)), top - .10 - rise * .80 * (.35 * q + .65 * q ** 1.7)], 1)
        p.area(np.concatenate([line, [(sx * .82, top), (sx * (W + .10), top)]]), panel, relief=.0, shade=.16)
        p.strap(line, .15, stone)
        volute(p, sx * .86, top - .10 - rise * .80 - .02, .36, math.pi * (.5 if sx > 0 else .5), sx * 1.25, stone, wide=.42, eye=gold)
        x = sx * (W - .22)
        p.area(rect(x - .22, top - .40, x + .22, top + .02), stone, bevel=.06, relief=.06)
        p.ball(x, top - .66, .28, gold)
        p.ball(x, top - 1.0, .10, gold)
    p.area(rect(-.86, top - 1.30, .86, top + .02), stone, bevel=.08, relief=.06)
    p.area(oval(.62, .74, 2.3) + [0, top - .82], gold, bevel=.14, relief=.14)
    p.area(oval(.48, .60, 2.3) + [0, top - .82], main, relief=.05, bevel=.07, hatch=.5)
    p.device(0, top - .82, .46, panel)
    p.area(rect(-W - .06, b + .02, W + .06, b + .28), stone, bevel=.08, relief=.09)
    p.area(rect(-W - .30, b + .26, W + .30, b + .56), stone, bevel=.09, relief=.10)


def wreath(p, w, h):
    """Two laurel boughs tied with a ribbon."""
    main, second, gold, panel = p.paints
    a, b = w * 1.10 + 1.15, h * 1.16 + 1.05
    green = tuple(int(.55 * v + .45 * g) for v, g in zip(second if p.t.name not in ("hlaalu", "dres") else main, (104, 122, 66)))
    pale = tuple(int(.62 * v + .38 * g) for v, g in zip(green, panel))
    p.area(oval(a, b, 2.5), panel, relief=0, hatch=0, wash=.45, line=.0)
    for sx in (-1, 1):
        t = np.linspace(math.pi / 2 - .06, -math.pi / 2 + .055, 220)
        c, s = np.cos(t), np.sin(t)
        bough = np.stack([sx * a * np.sign(c) * np.abs(c) ** (2 / 2.5), b * np.sign(s) * np.abs(s) ** (2 / 2.5)], 1)
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(bough, axis=0).T))])
        at = lambda q: np.array([np.interp(q, run, bough[:, 0]), np.interp(q, run, bough[:, 1])])
        p.strap(bough, lambda u: .085 - .05 * u, second, line=.03)
        n = int(run[-1] / .46)
        for i in range(n + 1):
            q = i / n * run[-1] * .985
            o, f = at(q), at(min(run[-1], q + .25)) - at(max(0, q - .25))
            ang, small = math.atan2(f[1], f[0]), 1 - .30 * (i / n) ** 2
            for side in (-1, 1):
                jit = p.rng.uniform(-.10, .10)
                long, turn = .84 * small, side * (.62 + jit)
                u = np.linspace(0, 1, 12)
                th = ang + turn * (1.15 - .75 * u)
                d = np.stack([np.cumsum(np.cos(th)), np.cumsum(np.sin(th))], 1) * long / 12
                p.leaf(o + d, .165 * small, green if (i + side) % 3 else pale, line=.034)
            if i % 3 == 1 and i < n - 1:
                k = 1 if i % 2 else -1
                p.ball(*(o + np.array([math.cos(ang + 1.5 * k), math.sin(ang + 1.5 * k)]) * .26), .10, main if p.t.name != "hlaalu" else gold)
    # The ribbon that ties them.
    for sx in (-1, 1):
        p.strap(smooth([(0, b), (sx * .55, b + .55), (sx * 1.15, b + .45), (sx * 1.75, b + .85)], 40), lambda u: .19 + .10 * u, main, round_=.35,
                shade=lambda u, v: .30 * np.sin(u * 9) ** 2)
        p.strap(smooth([(0, b), (sx * .50, b - .42), (sx * 1.05, b - .22), (sx * .72, b + .16), (0, b + .02)], 50), lambda u: .20 + .05 * np.sin(u * 6), main, round_=.35,
                shade=lambda u, v: .30 * np.sin(u * 7) ** 2)
    p.ball(0, b, .23, main, ry=.20)
    p.area(oval(.60, .60) + [0, -b - .02], gold, bevel=.14, relief=.14)
    p.area(oval(.46, .46) + [0, -b - .02], main, relief=.05, bevel=.07, hatch=.5)
    p.device(0, -b - .02, .46, panel)


def flourish(p, w, h, both=True):
    """A writing master's penwork: looping strokes above and below."""
    main, second, gold, panel = p.paints
    for sy in ((-1, 1) if both else (1,)):
        y = sy * (h + .78)
        for sx in (-1, 1):
            reach = w + .55
            for size0, size1, loops, lean, k in ((.74, .20, max(2, round(reach / 1.45)), .0, 1.0), (.40, .12, max(2, round(reach / 1.0)), .20, .55)):
                t = np.linspace(0, 1, 100 * loops)
                size = (size0 + (size1 - size0) * t ** .8) * smoothstep(t, -.05, .10)
                th = t * loops * TAU
                x = sx * (.30 + t * (reach - .30) + size * 1.30 * np.sin(th))
                yy = y + sy * (lean + size * (1 - np.cos(th)) * .72 - .22 * np.sin(t * math.pi))
                line = np.stack([x, yy], 1)
                # It ends in a curl with a heavy dot, like a pen pressed down and lifted.
                end = line[-1]
                r = .34 * k + .05
                tail = curl(end[0] + sx * .02, end[1] - sy * r, r, r * .22, sy * math.pi / 2, -sx * sy * 1.25, 60)
                line = np.concatenate([line, tail])
                d = np.gradient(line, axis=0)
                down = d[:, 1] / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
                fat = np.clip(down * .8 + d[:, 0] / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6) * .35, 0, 1)
                weight = np.convolve(np.pad(.026 + .135 * k * fat, 4, mode="edge"), np.ones(9) / 9, "valid")
                p.stroke(line, weight)
                p.ball(*tail[-1], .085 * (k * .5 + .5), main if k == 1 else gold, line=.026)
        for sx in (-1, 1):
            p.leaf(smooth([(sx * .10, y), (sx * .55, y - sy * .20), (sx * 1.05, y + sy * .02)], 20), .20, main, 2, line=.034)
        p.area([(-.24, y), (0, y - .30), (.24, y), (0, y + .30)], gold, bevel=.12, relief=.12, line=.040)


def initial(p, x, y, r, letter):
    """A decorated capital in a square block of foliage. `letter` is its mask."""
    main, second, gold, panel = p.paints
    rect = lambda k: [(x - k, y - k), (x + k, y - k), (x + k, y + k), (x - k, y + k)]
    p.area(rect(r), gold, bevel=.10, relief=.10, line=.06)
    p.area(rect(r - .17), main, relief=0, hatch=0, wash=.96, line=.045)
    k = r - .24
    cream = tuple(int(v * .4 + c * .6) for v, c in zip(gold, panel))
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy, R = x + sx * k * .52, y + sy * k * .52, k * .43
            p.strap(curl(cx, cy, R, R * .20, math.atan2(-sy, -sx), sx * sy * 1.45, 60), lambda u: k * (.052 - .022 * u), cream, line=.024, hatch=.6)
            p.ball(cx, cy, k * .085, second, line=.026)
            for j, q in enumerate((.9, 2.2, 3.5, 4.8)):
                a = math.atan2(sy, sx) + sx * sy * (q - 2.8)
                o = np.array([cx + R * .82 * math.cos(a), cy + R * .82 * math.sin(a)])
                e = np.array([math.cos(a + .8 * sx * sy), math.sin(a + .8 * sx * sy)]) * k * .27
                p.leaf([o, o + e * .55, o + e], k * .080, second if j % 2 else cream, line=.024, hatch=.6)
    p.lines(rect(r - .17), .07, width=.026, colour=cream)
    # A dark edge round the letter lifts it off the foliage.
    solid = np.pad(letter, 24)
    grown = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(.11 * p.q) + 1,) * 2))
    p.raised(grown, x, y, tuple(v * .45 for v in main), relief=0, line=0, wash=1.0, hatch=0)
    p.raised(solid, x, y, panel, relief=.10, line=.035, wash=1.0, hatch=.5)


# name: (drawing, room it needs beyond the lettering on the left, top, right and bottom)
ORNAMENTS = dict(
    strapwork=(strapwork, (2.75, 2.35, 2.75, 2.12)),
    tablet=(tablet, (2.10, 1.98, 2.10, 1.98)),
    ribbon=(ribbon_scroll, (3.05, 2.65, 3.05, 1.75)),
    parchment=(parchment_scroll, (1.88, 1.30, 1.88, 1.30)),
    portal=(portal, (2.36, 3.45, 2.36, 1.10)),
    wreath=(wreath, (1.95, 1.80, 1.95, 2.20)),
    flourish=(flourish, (1.05, 2.10, 1.05, 2.10)),
    swash=(lambda p, w, h: flourish(p, w, h, False), (1.05, .10, 1.05, 2.10)),
)


def reach(design, w, h):
    """How far an ornament reaches past lettering of this size, in g."""
    l, t, r, b = ORNAMENTS[design][1]
    if design in ("wreath", "torc", "runestone"):                                     # an oval has to clear the corners
        l, r, t, b = l + w * .05, r + w * .05, t + h * .08, b + h * .08
    return l, t, r, b


def engrave(design, w, h, g, theme, rng, letter=None):
    """Draw an ornament for lettering w by h (in g), with g pixels to the unit.

    Returns the picture and where the lettering's corner falls in it, in pixels.
    """
    fine = 2 if g < 70 else 1.5                                  # drawn larger, then reduced
    if design == "initial":
        l = t = r = b = .12
    else:
        l, t, r, b = (v + .12 for v in reach(design, w, h))
    p = Plate(-w / 2 - l, -h / 2 - t, w / 2 + r, h / 2 + b, g * fine, theme, rng)
    if design == "initial":
        initial(p, 0, 0, w / 2, letter(int(w * .76 * g * fine)))
    else:
        ORNAMENTS[design][0](p, w / 2, h / 2)
    return p.picture(max(1, round(p.w / fine)), max(1, round(p.h / fine))), l * g, t * g
