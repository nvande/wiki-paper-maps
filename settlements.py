"""
settlements.py - signs for towns, a set for each province, after what is built there.

    sign("hammerfell", "city", d, w, h, T)      # d: ImageDraw, w x h: its size, T: a theme

`sign` in atlas.py hands settlements on to this. Pen drawings in a box from -1 to 1, y downwards. Paper and ink are the
theme's; roofs and walls keep their province's own colours, so nine provinces can share one sheet.
KINDS are the ranks every province has; GREAT are the cities with a sign of their own, and their provinces.
"""
import math

import numpy as np

KINDS = ("city", "town", "village", "hamlet")
GREAT = {"Solitude": "skyrim", "Almalexia": "morrowind", "Vivec": "morrowind", "Imperial City": "cyrodiil", "Wayrest": "high rock", "Sentinel": "hammerfell",
         "Falinesti": "valenwood", "Senchal": "elsweyr", "Lilmoth": "black marsh", "Alinor": "summerset"}
CALLED = {"Haafingar": "Solitude",       # as Project Tamriel's plan of Skyrim has it
          "Mournhold": "Almalexia"}      # its heart, and all of it that can be visited so far
SEA = (120, 158, 170)


def great(name, province):
    """The city whose own sign this place gets, or None."""
    name = CALLED.get(name, name)
    return name if GREAT.get(name) == province else None


class Pencil:
    """Shapes with an inked outline and a shaded right side, as the light comes from the left."""

    def __init__(self, d, w, T, fine=1.0):
        self.d, self.c, self.r, self.T = d, w / 2, w * .485, T
        self.dx = self.dy = 0.0
        self.k = max(1, round(w * .034 * fine))

    # -- plumbing
    def at(self, pts):
        return [(self.c + (x + self.dx) * self.r, self.c + (y + self.dy) * self.r) for x, y in pts]

    def tone(self, c, k=1.0):
        """A colour as it would print on this paper; `k` darkens it."""
        if c is None:
            return self.T.ink
        c = [(.86 * v + .14 * p) * k for v, p in zip(c, self.T.paper)]
        return tuple(int(min(255, v)) for v in c)

    def fill(self, pts, c, k=1.0):
        self.d.polygon(self.at(pts), fill=self.tone(c, k))

    def line(self, pts, w=1.0, c=None):
        w = max(1, round(self.k * w))
        p = self.at(pts)
        self.d.line(p, fill=self.tone(c), width=w, joint="curve")
        if w > 2:
            for x, y in (p[0], p[-1]):
                self.d.ellipse([x - w / 2 + .5, y - w / 2 + .5, x + w / 2 - .5, y + w / 2 - .5], fill=self.tone(c))

    def shape(self, pts, c, w=1.0, k=1.0):
        pts = list(pts)
        self.fill(pts, c, k)
        self.line(pts + pts[:1], w)

    def ball(self, x, y, r, c, w=1.0, ry=None):
        self.shape([(x + r * math.cos(t), y + (ry or r) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 40)[:-1]], c, w)

    # -- masonry
    def box(self, x, y, w, h, c, shade=.34, w1=None):
        """A wall standing on (x, y), `w` wide at the foot and `w1` at the top."""
        a, b = w / 2, (w if w1 is None else w1) / 2
        pts = [(x - a, y), (x - b, y - h), (x + b, y - h), (x + a, y)]
        self.fill(pts, c)
        if shade:
            self.fill([(x + a - w * shade, y), (x + b - 2 * b * shade, y - h), (x + b, y - h), (x + a, y)], c, .80)
        self.line(pts + pts[:1])

    def peak(self, x, y, w, h, c, dip=0.0, lean=0.0):
        """A pointed roof; `dip` draws its sides in."""
        t = np.linspace(0, 1, 9)
        side = lambda s: [(x + s * w / 2 * (1 - u) + lean * u - s * dip * w * math.sin(u * math.pi) * .5, y - h * u) for u in t]
        l, r = side(-1), side(1)
        self.fill(l + r[::-1], c)
        self.fill([(x + w * .10, y)] + [(x + lean, y - h)] + r[::-1], c, .76)
        self.line(l + r[::-1] + l[:1])

    def dome(self, x, y, w, h, c, onion=0.0, tip=.0):
        """A dome; `onion` lets it bulge, `tip` draws it out to a point."""
        t = np.linspace(0, math.pi / 2, 14)
        half = [(math.cos(u) * (1 + onion * math.sin(2 * u)), math.sin(u) + tip * max(0, u - 1.1) ** 1.5) for u in t]
        half[-1] = (0, half[-1][1])
        r = [(x + a * w / 2, y - b * h) for a, b in half]
        l = [(x - a * w / 2, y - b * h) for a, b in half]
        self.fill(l + r[::-1], c)
        self.fill([(x + (p - x) * .30, q) for p, q in r] + r[::-1], c, .78)
        self.line(l + r[::-1] + l[:1])
        return r[-1][1]

    def house(self, x, y, w, h, wall, roof, rise, eave=.18, dip=0.0):
        """Gable end to the front."""
        self.box(x, y, w, h, wall)
        self.peak(x, y - h, w * (1 + eave * 2), rise, roof, dip)

    def long(self, x, y, w, h, wall, roof, rise, over=.06, cut=.12):
        """Long side to the front."""
        self.box(x, y, w, h, wall, .22)
        a, b = w / 2 + over, w / 2 - cut
        pts = [(x - a, y - h), (x - b, y - h - rise), (x + b, y - h - rise), (x + a, y - h)]
        self.fill(pts, roof)
        self.fill([(x + a - .30 * w, y - h), (x + b - .24 * w, y - h - rise), (x + b, y - h - rise), (x + a, y - h)], roof, .80)
        self.line(pts + pts[:1])

    def tower(self, x, y, w, h, wall, roof, rise, eave=.22, dip=0.0):
        self.box(x, y, w, h, wall)
        self.peak(x, y - h, w * (1 + eave * 2), rise, roof, dip)

    def merlons(self, x0, x1, y, n, c, tall=.07):
        """A crenellated edge from x0 to x1 whose foot is at y."""
        s = (x1 - x0) / (2 * n - 1)
        pts = [(x0, y)]
        for i in range(n):
            a = x0 + 2 * i * s
            pts += [(a, y - tall), (a + s, y - tall)] + ([(a + s, y), (a + 2 * s, y)] if i < n - 1 else [])
        pts += [(x1, y), (x1, y + .03), (x0, y + .03)]
        self.fill(pts, c)
        self.line(pts[:-2])

    def wall(self, x0, x1, y, h, c, n=9, tall=.08):
        self.box((x0 + x1) / 2, y, x1 - x0, h, c, .18)
        self.merlons(x0, x1, y - h, n, c, tall)

    def gate(self, x, y, w, h, point=False, c=None):
        """An opening with a round or a pointed head."""
        t = np.linspace(0, math.pi, 13)
        head = [(x - w / 2 * math.cos(u), y - h + w / 2 - w / 2 * math.sin(u) * (1.0 if not point else 1.35 - .35 * abs(math.cos(u)))) for u in t]
        self.fill([(x - w / 2, y)] + head + [(x + w / 2, y)], c)

    def slit(self, x, y, w=.05, h=.13):
        self.gate(x, y, w, h)

    def flag(self, x, y, h, c, s=1):
        self.line([(x, y), (x, y - h)], .7)
        self.shape([(x, y - h), (x + s * h * .75, y - h * .80), (x, y - h * .55)], c, .55)

    def water(self, y, x0=-.95, x1=.95, deep=.24, rows=2):
        """A strip of sea under a town, its near edge rounded."""
        t = np.linspace(0, math.pi, 24)
        m, r = (x0 + x1) / 2, (x1 - x0) / 2
        self.fill([(m - r * math.cos(u), y + deep * math.sin(u) ** .7) for u in t], SEA)
        for i in range(rows):
            v = y + deep * (.32 + .40 * i)
            q = r * (.80 - .24 * i)
            u = np.linspace(-1, 1, 41)
            self.line([(m + q * a, v + .022 * math.sin(a * q * 22 + i * 2)) for a in u], .65, (62, 96, 112))

    def smooth(self, pts, n=8):
        p = np.array([pts[0]] + list(pts) + [pts[-1]], float)
        out = []
        for i in range(1, len(p) - 2):
            for u in np.linspace(0, 1, n, endpoint=False):
                a, b, c, d = p[i - 1:i + 3]
                out.append(tuple(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3)))
        return out + [tuple(p[-2])]

    def limb(self, pts, w0, w1, c, w=1.0):
        """A branch or root along a curve, `w0` thick at its start and `w1` at its end."""
        q = np.array(self.smooth(pts))
        t = np.gradient(q, axis=0)
        n = np.stack([-t[:, 1], t[:, 0]], 1) / np.maximum(np.hypot(*t.T), 1e-6)[:, None] * np.linspace(w0, w1, len(q))[:, None] / 2
        a, b = [tuple(v) for v in q + n], [tuple(v) for v in q - n]
        lee = a if (q + n)[:, 0].mean() + (q + n)[:, 1].mean() > (q - n)[:, 0].mean() + (q - n)[:, 1].mean() else b
        self.fill(a + b[::-1], c)
        self.fill(lee + [tuple(v) for v in q[::-1]], c, .80)
        self.line(a + b[::-1], w)

    def crown(self, x, y, w, h, c, lobes=9, seed=1):
        """A mass of leaves with a scalloped edge."""
        rng = np.random.default_rng(seed)
        turn = rng.uniform(0, 1)
        pts = [(x + w / 2 * math.cos(a) * (1 + .10 * abs(math.sin(lobes * a / 2 + turn))), y + h / 2 * math.sin(a) * (1 + .16 * abs(math.sin(lobes * a / 2 + turn)))) for a in np.linspace(0, 2 * math.pi, 120)[:-1]]
        self.fill(pts, c, .74)
        self.fill([(x - .05 * w + (p - x) * .86, y - .09 * h + (q - y) * .80) for p, q in pts], c)
        self.line(pts + pts[:1])


# --------------------------------------------------------------------------
# Skyrim: steep thatch and shingle over timber, crossed beams on the gables, rough stone
# --------------------------------------------------------------------------
THATCH, SLATE, WOOD, STONE = (186, 148, 84), (104, 116, 128), (134, 92, 58), (176, 174, 166)


def horns(p, x, y, s, w=1.2):
    for q in (-1, 1):
        p.line([(x - q * .07 * s, y + .12 * s), (x + q * .22 * s, y - .26 * s)], w)


def nord(p, x, y, s, roof=THATCH):
    """A longhouse from its corner: the gable with crossed beams in front, the long roof running back."""
    a, b, far = x - 1.02 * s, x - .02 * s, x + .98 * s           # the gable's two corners, and the far end
    m, eave, top, up = (a + b) / 2, y - .52 * s, y - 1.52 * s, .10 * s
    horns(p, m + far - b, top - up * .4, s * .85)
    p.shape([(b, y), (b, eave), (far, eave - up), (far, y - up)], WOOD, 1, .82)
    p.shape([(b, y), (b, y - .17 * s), (far, y - .17 * s - up), (far, y - up)], STONE, .7, .86)
    p.shape([(a, y), (a, eave), (m, top + .06 * s), (b, eave), (b, y)], WOOD)
    p.shape([(a, y), (a, y - .17 * s), (b, y - .17 * s), (b, y)], STONE, .7)
    horns(p, m, top, s)
    p.shape([(m, top), (m + far - b + .06 * s, top - up), (far + .22 * s, eave + .10 * s - up), (b + .20 * s, eave + .16 * s)], roof, 1, .88)
    for u in (.36, .68):
        p.line([(m + (far - b) * u, top - up * u + .06 * s), (b + .20 * s + (far - b) * u, eave + .12 * s - up * u)], .5)
    p.shape([(m, top - .02 * s), (a - .20 * s, eave + .16 * s), (a - .02 * s, eave + .20 * s), (m, top + .34 * s), (b + .02 * s, eave + .20 * s), (b + .20 * s, eave + .16 * s)], roof)
    p.gate(m, y, .32 * s, .56 * s)


def hall(p, y, w, h):
    """A jarl's hall: a long slate roof, and before it a tall gable with a second one on its shoulders."""
    p.box(0, y, w, .36 * h, WOOD, .2), p.box(0, y, w * 1.04, .11 * h, STONE, .2)
    a, t = w * .60, y - .36 * h
    for q in (-1, 1):
        horns(p, q * w * .44, t - .34 * h, .42 * h, 1.0)
    pts = [(-a, t + .05 * h), (-w * .45, t - .34 * h), (w * .45, t - .34 * h), (a, t + .05 * h)]
    p.fill(pts, SLATE), p.fill([(w * .28, t + .05 * h), (w * .24, t - .34 * h)] + pts[2:], SLATE, .80), p.line(pts + pts[:1])
    horns(p, 0, y - 1.12 * h, .50 * h, 1.2)
    p.box(0, y - .55 * h, w * .30, .20 * h, WOOD), p.peak(0, y - .70 * h, w * .48, .44 * h, SLATE)
    p.box(0, y, w * .44, .36 * h, WOOD), p.peak(0, y - .32 * h, w * .66, .42 * h, SLATE)
    p.shape([(-w * .13, y - .37 * h), (0, y - .60 * h), (w * .13, y - .37 * h)], WOOD, .7)
    p.gate(0, y, w * .16, .26 * h)


def skyrim(p, kind):
    if kind == "hamlet":
        nord(p, 0, .72, .82)
    elif kind == "village":
        nord(p, -.34, .32, .52, SLATE), nord(p, .28, .84, .60)
    elif kind == "town":
        hall(p, .42, 1.10, 1.04), nord(p, -.50, .86, .42), nord(p, .52, .86, .42)
    else:
        p.shape([(-.80, .62), (-.60, .06), (-.40, -.06), (.40, -.08), (.62, .08), (.82, .62)], STONE, 1, .88)      # the keep's own hill
        hall(p, .02, .82, .80)
        nord(p, -.50, .56, .24), nord(p, .50, .56, .24), nord(p, 0, .52, .24)
        p.box(0, .92, 1.62, .34, STONE, .15)
        for x in np.linspace(-.72, .72, 13):                     # sharpened stakes on the wall
            p.shape([(x - .055, .62), (x - .055, .50), (x, .42), (x + .055, .50), (x + .055, .62)], WOOD, .6)
        for x in (-.82, .82):
            p.tower(x, .94, .28, .52, STONE, THATCH, .30)
        p.gate(0, .92, .28, .30)


def solitude(p):
    """The city on its great arch of rock, over the river: the Blue Palace, round towers, the windmill."""
    rock = (150, 146, 138)
    p.water(.70, -.98, .98, .26)
    p.box(-.44, -.10, .20, .42, STONE), p.peak(-.44, -.52, .30, .34, SLATE)       # the emperor's tower
    p.box(-.70, -.08, .24, .22, STONE), p.peak(-.70, -.30, .34, .26, SLATE)
    for q in range(4):                                           # sails
        a = math.radians(24 + 90 * q)
        u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        m = (-.08, -.50)
        p.shape([(m[0] + u[0] * l + v[0] * o, m[1] + u[1] * l + v[1] * o) for l, o in ((.06, 0), (.34, 0), (.34, .09), (.09, .09))], (232, 222, 196), .5)
    p.box(-.08, -.08, .26, .36, STONE, w1=.18), p.dome(-.08, -.44, .20, .12, SLATE), p.ball(-.08, -.50, .035, None)
    blue = (74, 112, 158)
    p.box(.50, -.08, .60, .30, STONE), p.box(.50, -.36, .30, .14, STONE)
    for x in (.22, .78):
        p.box(x, -.08, .17, .42, STONE), p.peak(x, -.50, .26, .26, blue)
    y = p.dome(.50, -.48, .40, .26, blue, .12, .4)
    p.line([(.50, y), (.50, y - .12)], .8)
    for x in (.38, .50, .62):
        p.slit(x, -.12, .06, .16)
    arch = [(.52, .80), (.44, .52), (.26, .34), (0, .27), (-.24, .33), (-.40, .50), (-.46, .80)]
    edge = p.smooth([(-.86, .80), (-.92, .50), (-.80, .28), (-.96, .02), (-.90, -.10)]) + p.smooth([(-.50, -.13), (.10, -.10), (.60, -.13), (.94, -.10)]) + p.smooth([(.98, .04), (.84, .26), (.96, .50), (.86, .80)]) + p.smooth(arch)
    p.fill(edge, rock)
    p.fill(p.smooth([(.70, -.08), (.94, -.10), (.98, .04), (.84, .26), (.96, .50), (.86, .80), (.62, .80), (.66, .30)]), rock, .78)
    p.line(edge + edge[:1])
    for q in (((-.74, .10), (-.64, .30), (-.68, .58)), ((-.30, .06), (-.34, .20)), ((.18, .04), (.24, .18)), ((.60, .12), (.70, .34), (.66, .60)), ((-.02, .02), (-.04, .14))):
        p.line(p.smooth(q), .6)
    p.line([(.02, .80), (.24, .80)], 2.2, WOOD), p.line([(.12, .76), (.12, .56)], .7), p.shape([(.13, .57), (.26, .72), (.13, .72)], (232, 222, 196), .5)


# --------------------------------------------------------------------------
# Morrowind: rounded adobe with flat roofs, shell domes, pierced temple towers
# --------------------------------------------------------------------------
ADOBE, SHELL, ASH, PATINA, GOLD = (206, 178, 130), (158, 104, 78), (150, 132, 112), (92, 140, 116), (212, 164, 66)


def adobe(p, x, y, s, door=1):
    """A block with sloping sides, a rounded parapet and beam ends under it."""
    p.box(x, y, 1.5 * s, .95 * s, ADOBE, w1=1.22 * s)
    r = [(x - .72 * s, y - .95 * s), (x - .74 * s, y - 1.13 * s), (x - .64 * s, y - 1.20 * s), (x + .64 * s, y - 1.20 * s), (x + .74 * s, y - 1.13 * s), (x + .72 * s, y - .95 * s)]
    p.shape(r, ADOBE, 1, .90)
    for q in (-.40, -.13, .13, .40):
        p.line([(x + q * s, y - .86 * s), (x + q * s, y - .78 * s)], .8)
    if door:
        p.gate(x, y, .34 * s, .58 * s)


def shell(p, x, y, w, h, c=SHELL):
    """A Redoran back: a ribbed crab shell of a roof."""
    p.dome(x, y, w, h, c, .06)
    for q in (-.52, 0, .52):
        p.line([(x + q * w / 2 * math.cos(u) * 1.25, y - h * math.sin(u)) for u in np.linspace(.12, 1.40, 8)], .55)
    p.line([(x + w / 2 * 1.10 * math.cos(u), y - .06 * h + .10 * h * math.sin(u)) for u in np.linspace(0, math.pi, 12)], .6)


def velothi(p, x, y, w, h, roof=PATINA, tall=.24):
    """A temple tower: battered walls, a pointed window, a finned dome with a spike."""
    p.box(x, y, w, h, ASH, w1=w * .76)
    p.box(x, y - h, w * .98, .07, ASH, .3)
    top = p.dome(x, y - h - .07, w * .80, tall, roof, .10, .35)
    p.line([(x, top + .02), (x, top - .13)], 1.0)
    p.gate(x, y - h * .34, w * .24, h * .40, True)


def morrowind(p, kind):
    if kind == "hamlet":
        adobe(p, 0, .72, .84)
    elif kind == "village":
        p.box(-.40, .42, .78, .30, ADOBE, w1=.68), shell(p, -.40, .13, .88, .48), p.gate(-.40, .42, .20, .30)
        adobe(p, .38, .84, .60)
    elif kind == "town":
        velothi(p, .02, .60, .52, .92, PATINA, .30)
        p.box(-.56, .84, .68, .26, ADOBE, w1=.58), shell(p, -.56, .59, .78, .42), p.gate(-.56, .84, .18, .26)
        adobe(p, .56, .86, .46)
    else:
        velothi(p, -.50, .50, .34, .74), velothi(p, .50, .50, .34, .74), velothi(p, 0, .44, .52, .92, GOLD, .28)
        adobe(p, -.28, .62, .26), adobe(p, .30, .62, .26)
        p.box(0, .92, 1.80, .32, ASH, .15, 1.66)
        p.box(0, .62, 1.76, .08, ADOBE, .15)
        for x in (-.86, -.36, .36, .86):
            p.box(x, .94, .20, .46, ASH, w1=.15), p.dome(x, .48, .20, .12, SHELL, 0, .5)
        p.gate(0, .92, .30, .36, True)


def almalexia(p):
    """Green spires round a golden temple, basalt arches in the wall, a river before it."""
    dark = (112, 106, 112)
    p.water(.72, -.96, .96, .26)
    for x, y, h in ((-.72, .44, .62), (.72, .44, .62), (-.44, .34, .92), (.44, .34, .92)):
        p.box(x, y, .18, h, ADOBE, w1=.13), p.box(x, y - h, .20, .06, GOLD, .3)
        p.peak(x, y - h - .06, .20, .40, PATINA, .16)
    p.box(0, .40, .74, .50, ADOBE, w1=.66), p.box(0, -.10, .78, .07, GOLD, .3)
    p.box(0, -.17, .50, .16, ADOBE)
    top = p.dome(0, -.32, .62, .42, GOLD, .12, .5)
    for q in (-.5, 0, .5):
        p.line([(q * .31 * math.cos(u) * 1.35, -.32 - .42 * math.sin(u)) for u in np.linspace(.1, 1.35, 8)], .55)
    p.line([(0, top + .02), (0, -.98)], 1.0)
    for x in (-.17, 0, .17):
        p.gate(x, .24, .10, .26, True)
    p.box(0, .82, 1.84, .40, dark, .15, 1.76), p.box(0, .43, 1.80, .06, PATINA, .15)
    for x in (-.70, -.42, .42, .70):
        p.gate(x, .82, .17, .26, True, (74, 66, 72))
    for x in (-.24, .24):
        p.box(x, .86, .17, .58, dark, w1=.14), p.peak(x, .28, .19, .22, PATINA, .14)
    p.gate(0, .82, .26, .34, True)


def canton(p, x, y, w, c=ADOBE, dome=True):
    """One of Vivec's islands: three stepped tiers and a domed plaza."""
    h = w * .20
    for i in range(3):
        a = w * (1 - .22 * i)
        p.box(x, y - i * h, a, h, c, .26, a * .90)
        n = 5 - i
        for q in np.linspace(-.36, .36, n):
            p.gate(x + q * a, y - i * h - h * .16, a * .055, h * .52)
    if dome:
        p.dome(x, y - 3 * h, w * .40, w * .19, (124, 134, 120), 0, .3)
    return y - 3 * h


def vivec(p):
    """Cantons in the bay under the hanging moonlet, the god's palace behind."""
    p.water(.60, -.98, .98, .38)
    rock = p.smooth([(-.22, -0.77), (-.10, -0.96), (.16, -1.01), (.38, -0.89), (.42, -0.69), (.26, -0.55), (0, -0.53), (-.17, -0.62), (-.22, -0.77)])
    p.fill(rock, (150, 130, 118)), p.fill(p.smooth([(.20, -1.00), (.38, -0.89), (.42, -0.69), (.26, -0.55), (0, -0.53), (.20, -0.67), (.27, -0.83), (.20, -1.00)]), (150, 130, 118), .78), p.line(rock)
    for x, y, q in ((.0, -0.83, .06), (.17, -0.71, .05), (.13, -0.89, .03), (-.10, -0.71, .03)):
        p.ball(x, y, q, (112, 96, 88), .6)
    top = canton(p, 0, .44, 1.0, dome=False)
    p.box(0, top, .34, .14, ADOBE, w1=.28), p.dome(0, top - .14, .30, .17, GOLD, .08, .35)
    p.fill([(-.08, .44), (-.04, top), (.04, top), (.08, .44)], (236, 218, 178)), p.line([(-.08, .44), (-.04, top)], .6), p.line([(.08, .44), (.04, top)], .6)
    for i in range(1, 8):
        u = i / 8
        p.line([(-.08 + .04 * u, .44 + (top - .44) * u), (.08 - .04 * u, .44 + (top - .44) * u)], .4)
    canton(p, -.56, .70, .80), canton(p, .56, .70, .80)
    p.line([(-.16, .60), (.16, .60)], 2.6), p.line([(-.16, .60), (.16, .60)], 1.1, ADOBE)
    p.shape([(-.14, .80), (.14, .80), (.08, .88), (-.08, .88)], WOOD, .6)


# --------------------------------------------------------------------------
# Cyrodiil: white stone, red tiles, a chapel with a tall steeple, round towers
# --------------------------------------------------------------------------
WHITE, TILE = (228, 220, 202), (178, 78, 52)


def villa(p, x, y, s):
    """A tiled house, its long side to the front, with a gabled porch and a chimney."""
    p.box(x + .52 * s, y - 1.0 * s, .20 * s, .50 * s, STONE)
    p.long(x, y, 1.7 * s, .66 * s, WHITE, TILE, .58 * s, .12 * s, .30 * s)
    p.box(x - .28 * s, y, .60 * s, .66 * s, WHITE), p.peak(x - .28 * s, y - .64 * s, .84 * s, .56 * s, TILE)
    p.gate(x - .28 * s, y, .24 * s, .46 * s), p.fill([(x + .28 * s, y - .22 * s), (x + .28 * s, y - .44 * s), (x + .52 * s, y - .44 * s), (x + .52 * s, y - .22 * s)], None)


def chapel(p, x, y, s):
    """The nave to one side, the steeple over the door."""
    p.long(x + .42 * s, y, .92 * s, .52 * s, WHITE, TILE, .40 * s, .05 * s, .10 * s)
    for q in (.30, .52, .74):
        p.slit(x + q * s, y - .14 * s, .09 * s, .28 * s)
    p.tower(x - .14 * s, y, .42 * s, 1.0 * s, WHITE, (96, 104, 122), .92 * s, .14)
    p.gate(x - .14 * s, y, .17 * s, .32 * s, True), p.ball(x - .14 * s, y - .66 * s, .09 * s, (90, 130, 170), .7)


def cyrodiil(p, kind):
    if kind == "hamlet":
        villa(p, 0, .66, .86)
    elif kind == "village":
        villa(p, -.36, .34, .50), villa(p, .30, .82, .60)
    elif kind == "town":
        chapel(p, -.06, .52, .82), villa(p, -.52, .86, .42), villa(p, .50, .86, .42)
    else:
        p.box(.30, .42, .60, .80, WHITE), p.merlons(-.02, .62, -.38, 5, WHITE, .10)
        for x in (.02, .60):
            p.box(x, .42, .20, .96, WHITE), p.merlons(x - .13, x + .13, -.54, 3, WHITE, .09)
        p.flag(.30, -.44, .34, TILE)
        p.slit(.30, .02, .08, .20), p.slit(.18, -.08), p.slit(.42, -.08)
        chapel(p, -.40, .50, .66)
        for x in (-.66, .24, .60):
            p.house(x, .66, .26, .18, WHITE, TILE, .20)
        p.wall(-.84, .84, .92, .30, WHITE, 11)
        for x in (-.80, .80):
            p.box(x, .94, .28, .56, WHITE), p.merlons(x - .17, x + .17, .38, 3, WHITE, .10)
        p.box(0, .92, .40, .42, WHITE), p.merlons(-.22, .22, .50, 4, WHITE, .08), p.gate(0, .92, .22, .30)


def imperial_city(p):
    """The White-Gold Tower in its ring of districts, on the island in Lake Rumare."""
    lake = [(.98 * math.cos(t), .50 + .46 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 60)]
    p.fill(lake, SEA)
    for y, q in ((.88, .42), (.80, .68)):
        p.line([(q * a, y + .035 * (1 - a * a) + .014 * math.sin(a * 14)) for a in np.linspace(-1, 1, 41)], .55, (62, 96, 112))
    ring = lambda a, b, y, n=48: [(a * math.cos(t), y + b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n)[:-1]]
    p.shape(ring(.86, .35, .46), (150, 162, 112))
    for i in range(7):                                           # the far wall
        a = math.pi + math.pi * i / 6
        x, y = .80 * math.cos(a), .42 + .29 * math.sin(a)
        p.box(x, y, .11, .20, WHITE), p.dome(x, y - .20, .13, .09, WHITE)
    for x, y in ((-.52, .32), (.52, .32), (-.30, .25), (.30, .25), (-.64, .46), (.64, .46)):
        p.house(x, y, .17, .10, WHITE, TILE, .13)
    p.shape([(-.30, .40), (-.24, .20), (.24, .20), (.30, .40)], WHITE, .9)       # the tower
    p.box(0, .26, .40, .16, WHITE), p.box(0, .12, .26, .78, WHITE, .36, .20)
    p.box(0, -.64, .32, .08, WHITE, .3)
    for q in (-1, 1):
        p.shape([(q * .10, -.40), (q * .22, -.64), (q * .22, -.76), (q * .13, -.70), (q * .10, -.60)], WHITE, .7)
        p.shape([(q * .12, .12), (q * .22, .12), (q * .115, -.24)], WHITE, .7)
    p.peak(0, -.72, .20, .28, WHITE, .10)
    for y in (-.34, -.10):
        p.line([(-.115, y), (.115, y)], .55)
    for y in (-.44, -.20, .06):
        p.slit(0, y, .035, .10)
    for x, y in ((-.44, .56), (.44, .56), (-.22, .62), (.22, .62), (0, .58)):
        p.house(x, y, .18, .11, WHITE, TILE, .14)
    n = 10                                                       # the near wall
    for i in range(n):
        (x0, y0), (x1, y1) = ((.86 * math.cos(math.pi * j / n), .48 + .35 * math.sin(math.pi * j / n)) for j in (i, i + 1))
        p.shape([(x0, y0), (x0, y0 - .13), (x1, y1 - .13), (x1, y1)], WHITE, .8, .94 if i > 4 else .82)
    for i in range(0, n + 1, 2):
        x, y = .86 * math.cos(math.pi * i / n), .49 + .35 * math.sin(math.pi * i / n)
        p.box(x, y, .12, .22, WHITE), p.dome(x, y - .22, .14, .10, WHITE)
    p.gate(0, .83, .10, .13)


# --------------------------------------------------------------------------
# High Rock: tall half-timbered gables, blue slate, turrets like candle snuffers
# --------------------------------------------------------------------------
PLASTER, BLUE, BEAM, GREY = (230, 216, 184), (82, 104, 146), (96, 66, 46), (186, 184, 180)


def breton(p, x, y, s, roof=BLUE):
    """Narrow and tall, the upper floor jutting out over a stone one."""
    p.box(x, y, .96 * s, .50 * s, GREY)
    p.box(x, y - .50 * s, 1.16 * s, .58 * s, PLASTER, .28)
    a, b, t, u = x - .54 * s, x + .54 * s, y - 1.04 * s, y - .54 * s
    for q in ((a, u, x - .18 * s, t), (b, u, x + .18 * s, t), (x - .18 * s, u, x - .18 * s, t), (x + .18 * s, u, x + .18 * s, t)):
        p.line([q[:2], q[2:]], .75, BEAM)
    p.peak(x, y - 1.06 * s, 1.44 * s, 1.12 * s, roof, .05)
    p.gate(x, y, .30 * s, .40 * s), p.fill([(x - .10 * s, y - 1.26 * s), (x - .10 * s, y - 1.46 * s), (x + .10 * s, y - 1.46 * s), (x + .10 * s, y - 1.26 * s)], None)


def turret(p, x, y, w, h, rise, c=GREY, flag=None):
    """A round tower that widens under a tall cone."""
    if flag:
        p.flag(x, y - h - .10 - rise + .03, .20, flag)
    p.box(x, y, w, h, c)
    p.shape([(x - w / 2, y - h + .04), (x - .68 * w, y - h - .03), (x - .68 * w, y - h - .11), (x + .68 * w, y - h - .11), (x + .68 * w, y - h - .03), (x + w / 2, y - h + .04)], c, .9)
    p.peak(x, y - h - .10, 1.62 * w, rise, BLUE, .04)
    p.slit(x, y - h * .62, .05, .13)


def high_rock(p, kind):
    if kind == "hamlet":
        breton(p, 0, .80, .76)
    elif kind == "village":
        breton(p, -.42, .52, .52), breton(p, .38, .88, .60)
    elif kind == "town":
        turret(p, 0, .56, .30, .84, .56)
        breton(p, -.56, .88, .48), breton(p, .56, .88, .48)
    else:
        red = (160, 52, 44)
        p.box(0, .40, .56, .62, GREY), p.merlons(-.28, .28, -.22, 5, GREY)
        turret(p, 0, -.14, .20, .20, .40, flag=red)
        turret(p, -.34, .46, .22, .76, .44), turret(p, .34, .46, .22, .76, .44)
        p.gate(0, .20, .14, .28, True)
        for x in (-.60, .60, -.16, .18):
            breton(p, x, .74, .22)
        p.wall(-.84, .84, .92, .28, GREY, 11)
        for x in (-.80, .80):
            turret(p, x, .94, .22, .44, .34)
        p.box(0, .92, .36, .36, GREY), p.merlons(-.20, .20, .56, 4, GREY), p.gate(0, .92, .20, .28, True)


def wayrest(p):
    """The castle over the bay: a rose window between twin spires, and masts at the quay."""
    red = (160, 52, 44)
    p.water(.66, -.98, .98, .30)
    turret(p, -.70, .40, .20, .56, .38), turret(p, .70, .40, .20, .56, .38)
    p.box(0, .36, .92, .52, GREY)
    p.long(0, -.10, .92, .06, GREY, BLUE, .20, .03, .06)
    for q in (-1, 1):
        for i in (0, 1):                                         # flying buttresses
            p.line([(q * (.60 - .10 * i), .36), (q * (.60 - .10 * i), .06 - .12 * i), (q * .42, -.06 - .10 * i)], .9)
        turret(p, q * .30, .40, .24, .96, .46, flag=red)
    p.box(0, .40, .38, .62, GREY), p.peak(0, -.20, .46, .36, BLUE)
    p.ball(0, -.02, .125, (112, 150, 186), .9)
    for i in range(6):
        a = math.pi * i / 3
        p.line([(0, -.02), (.115 * math.cos(a), -.02 + .115 * math.sin(a))], .45)
    p.gate(0, .42, .18, .28, True)
    for x in (-.56, .56):
        breton(p, x, .56, .20)
    p.wall(-.90, .90, .74, .24, GREY, 13, .07)
    for x in (-.88, .88):
        p.box(x, .76, .16, .36, GREY), p.peak(x, .40, .24, .22, BLUE)
    p.gate(0, .74, .22, .20)
    for x, s in ((-.46, .20), (.44, .20)):                       # ships
        p.line([(x, .84), (x, .56)], .8), p.shape([(x + .02, .58), (x + s * .72, .76), (x + .02, .76)], (240, 232, 208), .6)
        p.shape([(x - s * .7, .80), (x + s * .8, .80), (x + s * .5, .90), (x - s * .5, .90)], WOOD, .7)


# --------------------------------------------------------------------------
# Hammerfell: flat-roofed sandstone, domes, minarets, horseshoe arches, awnings
# --------------------------------------------------------------------------
SAND, TEAL, AWN = (226, 188, 128), (58, 134, 138), (182, 66, 48)


def horseshoe(p, x, y, w, h, c=None):
    r = w * .60
    t = np.linspace(-.45, math.pi + .45, 18)
    p.fill([(x - w * .42, y), (x - w * .42, y - h + r)] + [(x - r * math.cos(u), y - h + r - r * math.sin(u)) for u in t] + [(x + w * .42, y - h + r), (x + w * .42, y)], c)


def redguard(p, x, y, s, dome=None, awning=True):
    """A cube with a stepped parapet, maybe a dome behind it."""
    if dome:
        p.dome(x, y - 1.0 * s, .90 * s, .56 * s, dome, .10, .5)
    p.box(x, y, 1.44 * s, 1.0 * s, SAND)
    w = .72 * s
    top = [(x - w, y - 1.0 * s), (x - w, y - 1.22 * s), (x - w + .26 * s, y - 1.22 * s), (x - w + .26 * s, y - 1.08 * s), (x + w - .26 * s, y - 1.08 * s), (x + w - .26 * s, y - 1.22 * s), (x + w, y - 1.22 * s), (x + w, y - 1.0 * s)]
    p.fill(top, SAND), p.line(top)
    horseshoe(p, x - .22 * s, y, .34 * s, .60 * s)
    p.fill([(x + .28 * s, y - .56 * s), (x + .28 * s, y - .78 * s), (x + .48 * s, y - .78 * s), (x + .48 * s, y - .56 * s)], None)
    if awning:
        p.shape([(x + .10 * s, y - .46 * s), (x + .66 * s, y - .46 * s), (x + .86 * s, y - .20 * s), (x + .22 * s, y - .20 * s)], AWN, .8)


def minaret(p, x, y, w, h, c=TEAL):
    p.box(x, y, w, h, SAND, w1=w * .84)
    p.box(x, y - h, w * 1.5, .06, SAND, .3), p.box(x, y - h - .06, w * .72, .12, SAND)
    t = p.dome(x, y - h - .18, w * 1.06, .15, c, .22, .8)
    p.line([(x, t + .02), (x, t - .08)], .8)
    p.slit(x, y - h * .60, .045, .13)


def palm(p, x, y, h):
    p.line(p.smooth([(x, y), (x + .04 * h, y - .5 * h), (x + .14 * h, y - h)]), 1.5)
    for a in (-1.25, -.65, .65, 1.25, 0):
        p.line(p.smooth([(x + .14 * h, y - h), (x + .14 * h + .26 * h * math.sin(a), y - h - .20 * h * math.cos(a)), (x + .14 * h + .46 * h * math.sin(a), y - h - .02 * h * math.cos(a) + .05 * h)]), 1.5, (74, 112, 62))


def hammerfell(p, kind):
    if kind == "hamlet":
        redguard(p, 0, .72, .84)
    elif kind == "village":
        palm(p, .62, .34, .84), redguard(p, -.34, .40, .52, TEAL, False), redguard(p, .28, .86, .60)
    elif kind == "town":
        minaret(p, .30, .60, .24, 1.0), redguard(p, -.22, .56, .58, TEAL, False)
        redguard(p, -.56, .88, .42), redguard(p, .54, .88, .44)
    else:
        minaret(p, -.60, .50, .19, .94), minaret(p, .60, .50, .19, .94)
        p.box(0, .50, .78, .58, SAND), p.box(0, -.08, .54, .14, SAND)
        t = p.dome(0, -.22, .60, .40, TEAL, .12, .6)
        p.line([(0, t + .02), (0, t - .10)], .9)
        for x in (-.24, 0, .24):
            horseshoe(p, x, .28, .13, .26)
        for x in (-.44, .44, 0):
            redguard(p, x, .72, .24, None, False)
        p.wall(-.86, .86, .92, .30, SAND, 10, .09)
        for x in (-.82, .82):
            p.box(x, .94, .28, .52, SAND, w1=.24), p.merlons(x - .14, x + .14, .42, 3, SAND, .09)
        p.box(0, .92, .42, .42, SAND, w1=.38), p.merlons(-.20, .20, .50, 3, SAND, .08), horseshoe(p, 0, .92, .22, .32)


def sentinel(p):
    """Samaruik palace: a great gold dome among four minarets, stairs down to the Iliac Bay."""
    p.water(.70, -.98, .98, .28)
    minaret(p, -.50, .20, .15, .82, GOLD), minaret(p, .50, .20, .15, .82, GOLD)
    p.box(0, .34, 1.0, .46, SAND)
    for x in (-.36, .36):
        p.box(x, -.12, .26, .07, SAND), p.dome(x, -.19, .28, .18, TEAL, .14, .6)
    p.box(0, -.12, .50, .20, SAND)
    for x in (-.15, 0, .15):
        p.slit(x, -.15, .06, .13)
    t = p.dome(0, -.32, .60, .44, GOLD, .16, .7)
    for q in (-.5, 0, .5):
        p.line([(q * .30 * math.cos(u) * 1.4, -.32 - .44 * math.sin(u)) for u in np.linspace(.1, 1.35, 8)], .5)
    p.line([(0, t + .02), (0, max(-1.0, t - .12))], .9)
    for x in (-.40, -.24, .24, .40):
        horseshoe(p, x, .26, .10, .24)
    p.shape([(-.17, .34), (-.17, -.12), (.17, -.12), (.17, .34)], SAND, .9), horseshoe(p, 0, .34, .18, .36)
    minaret(p, -.80, .54, .19, .90, TEAL), minaret(p, .80, .54, .19, .90, TEAL)
    for x in (-.54, .54):
        redguard(p, x, .58, .24, None, False)
    p.wall(-.92, .92, .78, .26, SAND, 13, .08)
    p.shape([(-.12, .34), (.12, .34), (.26, .82), (-.26, .82)], (240, 214, 164), .9)
    for i in range(1, 6):
        u = i / 6
        p.line([(-.12 - .14 * u, .34 + .48 * u), (.12 + .14 * u, .34 + .48 * u)], .5)


# --------------------------------------------------------------------------
# Valenwood: pods and leaf roofs grown on graht-oaks, nothing cut or quarried
# --------------------------------------------------------------------------
LEAF, BARK, POD, DARKLEAF = (112, 142, 68), (142, 104, 68), (206, 172, 112), (78, 116, 62)


def pod(p, x, y, s, hang=False):
    """A gourd of a hut under a leaf folded to a point."""
    if hang:
        p.line([(x, y - 1.6 * s), (x, y - 2.3 * s)], .8)
    side = [(.0, 0), (.42, -.02), (.62, -.34), (.56, -.74), (.30, -1.0)]
    r = p.smooth([(x + a * s, y + b * s) for a, b in side])
    l = [(2 * x - a, b) for a, b in r]
    p.fill(l + r[::-1], POD), p.fill([(x + (a - x) * .35, b) for a, b in r] + r[::-1], POD, .80), p.line(l + r[::-1])
    leaf = p.smooth([(x - .88 * s, y - .56 * s), (x - .50 * s, y - .98 * s), (x - .16 * s, y - 1.44 * s), (x + .16 * s, y - 1.92 * s)]) + p.smooth([(x + .20 * s, y - 1.48 * s), (x + .52 * s, y - 1.0 * s), (x + .88 * s, y - .56 * s), (x + .44 * s, y - .74 * s), (x, y - .68 * s), (x - .44 * s, y - .74 * s)])
    p.fill(leaf, LEAF), p.fill([(x + .08 * s, y - .70 * s), (x + .16 * s, y - 1.92 * s), (x + .20 * s, y - 1.48 * s), (x + .52 * s, y - 1.0 * s), (x + .88 * s, y - .56 * s), (x + .44 * s, y - .74 * s)], LEAF, .76)
    p.line(leaf + leaf[:1]), p.line([(x + .14 * s, y - 1.80 * s), (x, y - .74 * s)], .5)
    p.ball(x, y - .30 * s, .17 * s, None, .1, .24 * s)


def trunk(p, x, y, w, h, foot=1.9):
    """A trunk that spreads into roots."""
    r = p.smooth([(x + w * .5, y - h), (x + w * .42, y - h * .5), (x + w * .60, y - h * .16), (x + w * foot * .62, y)])
    l = [(2 * x - a, b) for a, b in r]
    root = [(x + w * .30, y - .03), (x + w * .16, y - h * .10), (x, y), (x - w * .16, y - h * .10), (x - w * .30, y - .03)]
    p.fill(l + root[::-1] + r[::-1], BARK), p.fill([(x + w * .10, y - h), (x + w * .10, y - h * .12)] + root[:1] + r[::-1], BARK, .78)
    p.line(l + root[::-1] + r[::-1])
    for q in (-.16, .06):
        p.line([(x + q * w, y - h * .22), (x + q * w * .8, y - h * .86)], .5)


def ledge(p, x, y, w):
    p.shape([(x - w / 2, y), (x + w / 2, y), (x + w * .36, y + .08), (x - w * .36, y + .08)], BARK, .9)


def valenwood(p, kind):
    if kind == "hamlet":
        p.limb([(-.80, .92), (-.36, .72), (0, .78), (.36, .70), (.80, .60)], .20, .10, BARK, .8), pod(p, 0, .72, .82)
    elif kind == "village":
        pod(p, -.42, .40, .56), pod(p, .38, .84, .64)
    elif kind == "town":
        trunk(p, 0, .88, .34, 1.10), p.crown(0, -.46, 1.50, .86, LEAF, 11)
        ledge(p, -.40, .30, .56), ledge(p, .44, .46, .56)
        pod(p, -.46, .30, .38), pod(p, .50, .46, .38), p.gate(0, .84, .16, .28)
    else:
        for x, h, s in ((-.60, .84, 3), (.62, .76, 5)):
            trunk(p, x, .84, .22, h), p.crown(x, .84 - h - .14, .84, .58, DARKLEAF, 9, s)
        trunk(p, 0, .92, .46, 1.20), p.crown(0, -.56, 1.36, .82, LEAF, 12, 2)
        ledge(p, -.36, .14, .50), ledge(p, .38, -.02, .46), ledge(p, .42, .52, .50), ledge(p, -.46, .60, .46)
        p.line(p.smooth([(-.62, .16), (-.20, .24), (.20, .14), (.56, .0)]), .7)
        pod(p, -.42, .14, .30), pod(p, .42, -.02, .30), pod(p, .50, .52, .30), pod(p, -.52, .60, .30)
        p.gate(0, .88, .22, .36), p.slit(-.06, .40, .06, .13), p.slit(.08, .20, .06, .13)


def falinesti(p):
    """The walking city: a graht-oak a mile high striding on its roots, lit platforms up its trunk."""
    for q in ([(-.10, .30), (-.44, .26), (-.62, .54), (-.90, .94)], [(.10, .30), (.42, .24), (.64, .50), (.88, .94)], [(-.06, .32), (-.26, .54), (-.24, .74), (-.44, .94)],
              [(.08, .32), (.24, .54), (.36, .70), (.36, .94)], [(0, .32), (.03, .60), (-.05, .90)]):
        p.limb(q, .22, .07, BARK)
    p.crown(-.50, -.36, .90, .60, DARKLEAF, 9, 4), p.crown(.52, -.38, .90, .60, DARKLEAF, 9, 6)
    r = p.smooth([(.20, -.40), (.17, -.10), (.22, .20), (.34, .40), (.12, .46)])
    l = [(-a, b) for a, b in r]
    p.fill(l + r[::-1], BARK), p.fill([(.06, -.40), (.06, .45)] + r[::-1], BARK, .78), p.line(l + r[::-1])
    p.crown(0, -.62, 1.24, .72, (150, 158, 66), 13, 2)
    for x, y, w in ((-.36, -.02, .46), (.36, .02, .46), (-.32, .28, .36), (.34, .30, .36)):
        ledge(p, x, y, w)
    pod(p, -.42, -.02, .24), pod(p, .42, .02, .24), pod(p, -.38, .28, .19), pod(p, .40, .30, .19)
    pod(p, -.30, -.46, .22), pod(p, .30, -.46, .22), pod(p, 0, -.54, .26)
    for x, y in ((-.05, -.02), (.07, .12), (-.07, .24)):
        p.fill([(x - .035, y), (x - .035, y - .09), (x + .035, y - .09), (x + .035, y)], (250, 214, 120)), p.line([(x - .035, y), (x - .035, y - .09), (x + .035, y - .09), (x + .035, y), (x - .035, y)], .5)


# --------------------------------------------------------------------------
# Elsweyr: round walls, tiered roofs with lifted eaves, moons on the finials
# --------------------------------------------------------------------------
CLAY, CORAL, PLUM = (232, 198, 140), (200, 100, 58), (130, 78, 112)


def eaves(p, x, y, w, h, c, neck=.22):
    """A roof that sweeps down and turns up at its corners."""
    r = p.smooth([(x + neck * w / 2, y - h), (x + .34 * w / 2, y - .52 * h), (x + .72 * w / 2, y - .14 * h), (x + 1.02 * w / 2, y - .22 * h)])
    low = p.smooth([(x + 1.02 * w / 2, y - .22 * h), (x + .74 * w / 2, y + .04 * h), (x, y + .08 * h)])
    l, low_l = [(2 * x - a, b) for a, b in r], [(2 * x - a, b) for a, b in low]
    pts = l + low_l + low[::-1] + r[::-1]
    p.fill(pts, c), p.fill([(x + .08 * w, y - h * .98), (x + .14 * w, y + .06 * h)] + low[::-1] + r[::-1], c, .77), p.line(pts + pts[:1])


def moons(p, x, y, s):
    """A crescent, horns up, with the smaller moon in it."""
    t = np.linspace(-.25, math.pi + .25, 16)
    p.fill([(x + s * math.cos(u), y - s + s * math.sin(u)) for u in t] + [(x + .74 * s * math.cos(u), y - 1.28 * s + .86 * s * math.sin(u)) for u in t[::-1]], None)
    p.ball(x, y - 1.35 * s, .26 * s, GOLD, .5)


def khajiit(p, x, y, s, c=CORAL, finial=True):
    """A drum of a house under a swept roof."""
    p.box(x, y, 1.10 * s, .74 * s, CLAY, w1=1.18 * s)
    eaves(p, x, y - .72 * s, 1.80 * s, .82 * s, c)
    if finial:
        p.line([(x, y - 1.52 * s), (x, y - 1.72 * s)], .9), p.ball(x, y - 1.76 * s, .09 * s, GOLD, .7)
    p.gate(x, y, .34 * s, .54 * s, True), p.ball(x - .36 * s, y - .36 * s, .08 * s, None, .1), p.ball(x + .36 * s, y - .36 * s, .08 * s, None, .1)


def pagoda(p, x, y, w, floors, h, c=CORAL, shrink=.76, s=.08):
    """Roofs one over another, the moons on top."""
    for i in range(floors):
        a = w * shrink ** i
        p.box(x, y, a * .66, h * .52, CLAY), p.gate(x, y - .02, a * .13, h * .34, True)
        for q in (-.21, .21):
            p.slit(x + q * a, y - h * .12, a * .07, h * .22)
        eaves(p, x, y - h * .50, a, h * .56, c if i % 2 == 0 else PLUM, .40 if i < floors - 1 else .12)
        y -= h * .94
    p.line([(x, y - .02), (x, y - .09)], 1.0), moons(p, x, y - .07, s)
    return y


def elsweyr(p, kind):
    if kind == "hamlet":
        khajiit(p, 0, .78, .84)
    elif kind == "village":
        khajiit(p, -.40, .38, .54, PLUM), khajiit(p, .36, .84, .62)
    elif kind == "town":
        pagoda(p, 0, .52, 1.06, 2, .60, s=.10), khajiit(p, -.56, .86, .42, PLUM), khajiit(p, .56, .86, .42, PLUM)
    else:
        for x in (-.56, .56):
            p.box(x, .46, .26, .54, CLAY), p.dome(x, -.08, .36, .26, PLUM, .20, .8), p.line([(x, -.40), (x, -.50)], .8), p.ball(x, -.50, .035, GOLD, .5), p.slit(x, .20, .07, .18)
        pagoda(p, 0, .48, 1.0, 3, .48, s=.085)
        for x in (-.42, .42, 0):
            khajiit(p, x, .74, .25, CORAL, False)
        p.box(0, .92, 1.74, .28, CLAY, .15, 1.66)
        p.line([(-.84, .66), (.84, .66)], 1.8, CORAL), p.line([(-.84, .62), (.84, .62)], .7), p.line([(-.84, .695), (.84, .695)], .7)
        for x in (-.84, .84):
            p.box(x, .94, .24, .38, CLAY), eaves(p, x, .56, .36, .26, CORAL, .10)
        p.box(0, .92, .34, .34, CLAY), eaves(p, 0, .58, .56, .20, PLUM, .40), p.gate(0, .92, .20, .28, True)


def senchal(p):
    """The palace on its cliff, stairs down through three walls to the harbour, both moons over it."""
    p.ball(-.66, -.62, .22, (196, 112, 88), .8), p.ball(-.34, -.86, .10, (236, 226, 200), .7)
    p.water(.68, -.98, .98, .30)
    p.box(.10, -.02, .58, .30, CLAY)
    for x in (-.24, .44):
        p.box(x, .02, .18, .40, CLAY), p.dome(x, -.38, .26, .20, PLUM, .20, .8), p.line([(x, -.62), (x, -.70)], .7)
    p.box(.10, -.30, .40, .14, CLAY), eaves(p, .10, -.42, .62, .14, CORAL, .5)
    t = p.dome(.10, -.50, .36, .26, GOLD, .20, .8)
    moons(p, .10, t - .0, .075)
    p.gate(-.06, -.06, .08, .18, True), p.gate(.26, -.06, .08, .18, True), p.gate(.10, -.04, .11, .22, True)
    rock = (190, 152, 108)                                       # the terraces, each with its wall and roofs
    for i, (y, a, b, h) in enumerate(((.26, -.56, .70, .28), (.52, -.74, .82, .26), (.78, -.92, .94, .26))):
        edge = [(a, y), (a + .08, y - h), (b - .08, y - h), (b, y)]
        p.shape(edge, rock, 1, .96)
        p.merlons(a + .07, b - .07, y - h, 9 + 2 * i, CLAY, .055)
        for x in ((-.32, .52), (-.50, .26, .62), (-.66, -.36, .34, .68))[i]:
            khajiit(p, x, y - .01, .13, CORAL if (i + round(x * 10)) % 2 else PLUM, False)
    steps = [(.05, -.02), (.15, -.02), (.17, .26), (.10, .52), (.10, .80), (-.12, .80), (-.10, .52), (.02, .26)]
    p.shape(steps, (246, 226, 184), .8)
    for u in np.linspace(.04, .76, 10):
        x0, x1 = np.interp(u, (-.02, .26, .52, .80), (.05, .02, -.10, -.12)), np.interp(u, (-.02, .26, .52, .80), (.15, .17, .10, .10))
        p.line([(x0, u), (x1, u)], .4)
    p.line([(-.46, .88), (-.46, .62)], .8), p.shape([(-.44, .64), (-.24, .80), (-.44, .82)], CORAL, .6), p.shape([(-.62, .85), (-.24, .85), (-.32, .94), (-.54, .94)], WOOD, .7)


# --------------------------------------------------------------------------
# Black Marsh: reed and mud huts on stilts over the water, xanmeers of old stone
# --------------------------------------------------------------------------
REED, MUD, MOSS, OLD = (184, 162, 94), (160, 126, 88), (104, 126, 76), (156, 160, 136)


def stilts(p, x, y, s, c=REED):
    """A round hut on poles; the thatch hangs low and shaggy."""
    for q in (-.52, -.18, .18, .52):
        p.line([(x + q * s, y), (x + q * s * .92, y - .50 * s)], 1.1, None)
    p.line([(x - .52 * s, y - .06 * s), (x - .18 * s, y - .42 * s)], .6)
    p.shape([(x - .82 * s, y - .46 * s), (x + .82 * s, y - .46 * s), (x + .76 * s, y - .58 * s), (x - .76 * s, y - .58 * s)], WOOD, .9)
    p.box(x, y - .57 * s, .98 * s, .46 * s, MUD, w1=.90 * s)
    r = [(x + .08 * s, y - 1.90 * s)] + p.smooth([(x + .12 * s, y - 1.82 * s), (x + .44 * s, y - 1.56 * s), (x + .70 * s, y - 1.20 * s), (x + .84 * s, y - .86 * s)])
    l = [(2 * x - a, b) for a, b in r]
    n = 9
    hem = [(x + .84 * s - 1.68 * s * i / n, y - (.86 if i % 2 == 0 else .96) * s) for i in range(n + 1)]
    pts = l[::-1] + r + hem
    p.fill(pts, c), p.fill([(x + .20 * s, y - 1.80 * s)] + r + hem[:4], c, .77), p.line(pts + pts[:1])
    for q in (-.44, 0, .44):
        p.line([(x + q * .5 * s, y - 1.56 * s), (x + q * s, y - 1.06 * s)], .5)
    p.gate(x, y - .57 * s, .30 * s, .36 * s)


def marsh(p, y, x0, x1):
    p.water(y, x0, x1, .15, 1)


def reeds(p, x, y, h):
    for a, k in ((-.22, .8), (0, 1), (.2, .7)):
        p.line([(x, y), (x + a * h, y - k * h)], .8, MOSS), p.line([(x + a * h * .8, y - k * h * .8), (x + a * h, y - k * h)], 1.5, BARK)


def xanmeer(p, x, y, w, tiers, h):
    """A stepped pyramid with a stair up the middle and moss on its ledges."""
    for i in range(tiers):
        a = w * (1 - i * .74 / tiers)
        p.box(x, y - i * h, a, h, OLD, .24, a * .92)
        for q in (-.40, -.26, .30, .42):
            if i < tiers - 1:
                p.line([(x + q * a, y - (i + 1) * h + .01), (x + q * a, y - (i + 1) * h + h * (.30 + .3 * ((i + round(q * 9)) % 2)))], 1.5, MOSS)
    t = y - tiers * h
    p.box(x, t, w * .22, h * .9, OLD), p.box(x, t - h * .9, w * .30, h * .24, OLD, .2)
    p.gate(x, t, w * .10, h * .62)
    p.shape([(x - w * .11, y), (x - w * .055, t), (x + w * .055, t), (x + w * .11, y)], (196, 196, 170), .8)
    for i in range(1, tiers * 2):
        u = i / (tiers * 2)
        q = w * (.11 - .055 * u)
        p.line([(x - q, y - u * tiers * h), (x + q, y - u * tiers * h)], .45)
    return t - h * 1.14


def black_marsh(p, kind):
    if kind == "hamlet":
        marsh(p, .72, -.86, .86), stilts(p, 0, .82, .86), reeds(p, .78, .84, .44)
    elif kind == "village":
        marsh(p, .74, -.96, .96), stilts(p, -.42, .48, .54), stilts(p, .36, .86, .64), reeds(p, -.50, .88, .36)
    elif kind == "town":
        marsh(p, .76, -.98, .98), xanmeer(p, 0, .56, 1.16, 3, .24)
        stilts(p, -.58, .88, .44), stilts(p, .58, .88, .44)
    else:
        marsh(p, .78, -1.0, 1.0)
        xanmeer(p, 0, .56, 1.62, 5, .215)
        for x, y, s in ((-.40, .74, .30), (.42, .74, .30), (-.76, .92, .36), (.76, .92, .36), (0, .92, .34)):
            stilts(p, x, y, s)
        p.line([(-.62, .74), (-.12, .74)], 1.4), p.line([(.12, .74), (.62, .74)], 1.4)


def lilmoth(p):
    """The Hist over a town on stilts, with an old Imperial villa sinking beside it."""
    p.water(.64, -.98, .98, .34)
    p.wall(-.94, .94, .52, .22, OLD, 13, .07)
    p.crown(-.42, -.40, .80, .52, MOSS, 8, 3), p.crown(.46, -.42, .80, .52, MOSS, 8, 5)
    for q in ([(0, .14), (-.18, -.14), (-.42, -.30)], [(0, .14), (.20, -.16), (.44, -.32)]):
        p.limb(q, .18, .08, (176, 142, 108))
    r = p.smooth([(.10, -.40), (.12, -.04), (.16, .26), (.36, .50), (.44, .64)])
    l = [(-a, b) for a, b in r]
    hist = (176, 142, 108)
    p.fill(l + [(-.16, .56), (0, .66), (.16, .56)] + r[::-1], hist), p.fill([(.03, -.40), (.04, .60), (.16, .56)] + r[::-1], hist, .78), p.line(l + [(-.16, .56), (0, .66), (.16, .56)] + r[::-1])
    p.line(p.smooth([(-.04, .40), (-.05, .10), (-.02, -.20)]), .6)
    p.crown(0, -.62, 1.06, .62, (128, 146, 78), 11, 2)
    for x, y, h in ((-.62, -.18, .22), (-.30, -.18, .18), (.32, -.20, .20), (.64, -.20, .24), (-.14, -.34, .16), (.16, -.34, .14)):
        p.line(p.smooth([(x, y), (x + .02, y + h / 2), (x, y + h)]), .8)      # hanging moss
    a = math.radians(-13)                                        # the villa, leaning
    turn = lambda pts: [(.62 + x * math.cos(a) - y * math.sin(a), .70 + x * math.sin(a) + y * math.cos(a)) for x, y in pts]
    p.shape(turn([(-.20, .02), (-.20, -.24), (.22, -.24), (.22, .08)]), WHITE), p.shape(turn([(-.28, -.24), (0, -.46), (.30, -.24)]), TILE)
    for x in (-.10, .02, .14):
        p.fill(turn([(x - .03, -.04), (x - .03, -.17), (x + .03, -.17), (x + .03, -.04)]), None)
    p.fill([(.34, .72), (.92, .66), (.92, .80), (.34, .84)], SEA)
    p.line([(.36, .73), (.50, .71), (.64, .735), (.80, .70), (.90, .71)], .7, (62, 96, 112))
    stilts(p, -.72, .80, .34), stilts(p, -.32, .92, .38), stilts(p, .14, .92, .34)
    p.line([(-.62, .745), (.02, .745)], 1.3)


# --------------------------------------------------------------------------
# Summerset: white needles, swept eaves like wings, blue glass and gold
# --------------------------------------------------------------------------
PEARL, GLASS, AZURE = (240, 236, 226), (150, 196, 212), (88, 134, 176)


def spire(p, x, y, w, h, roof=AZURE, rise=.5, fins=True, bands=1):
    """A tower that narrows upwards into a needle, with wing-like fins at its foot."""
    if fins:
        for q in (-1, 1):
            wing = p.smooth([(x + q * w * .40, y - h * .52), (x + q * w * .72, y - h * .30), (x + q * w * 1.12, y)]) + [(x + q * w * .40, y)]
            p.shape(wing, PEARL, .8, .96 if q < 0 else .82)
    p.box(x, y, w, h, PEARL, w1=w * .62)
    p.shape([(x - w * .31, y - h + .03), (x - w * .56, y - h - .05), (x + w * .56, y - h - .05), (x + w * .31, y - h + .03)], GOLD, .8)
    p.peak(x, y - h - .05, w * .84, rise, roof, .20)
    for i in range(bands):
        p.gate(x, y - h * (.24 + .34 * i), w * .20, h * .22, True)


def altmer(p, x, y, s, c=AZURE):
    """A pavilion: pointed arch, swept roof ending in a needle."""
    p.box(x, y, 1.04 * s, .70 * s, PEARL)
    r = p.smooth([(x + .05 * s, y - 2.0 * s), (x + .12 * s, y - 1.50 * s), (x + .38 * s, y - 1.02 * s), (x + .92 * s, y - .76 * s)])
    low = [(x + .92 * s, y - .76 * s), (x + .52 * s, y - .66 * s)]
    pts = [(2 * x - a, b) for a, b in r] + [(2 * x - a, b) for a, b in low] + low[::-1] + r[::-1]
    p.fill(pts, c), p.fill([(x + .04 * s, y - 1.9 * s), (x + .16 * s, y - .66 * s)] + low[::-1] + r[::-1], c, .78), p.line(pts + pts[:1])
    p.line([(x - .52 * s, y - .60 * s), (x + .52 * s, y - .60 * s)], .9, GOLD)
    p.gate(x, y, .34 * s, .56 * s, True)
    for q in (-.36, .36):
        p.gate(x + q * s, y - .10 * s, .13 * s, .36 * s, True, GLASS), p.gate(x + q * s, y - .10 * s, .08 * s, .30 * s, True)


def summerset(p, kind):
    if kind == "hamlet":
        altmer(p, 0, .80, .82)
    elif kind == "village":
        altmer(p, -.42, .46, .56), altmer(p, .38, .86, .62)
    elif kind == "town":
        spire(p, 0, .60, .40, .84, AZURE, .62, True, 2), altmer(p, -.58, .88, .42), altmer(p, .58, .88, .42)
    else:
        spire(p, -.54, .50, .24, .62, AZURE, .46), spire(p, .54, .50, .24, .62, AZURE, .46)
        for q in (-1, 1):                                        # bridges
            t = np.linspace(0, 1, 12)
            p.line([(q * (.10 + .36 * u), .16 - .10 * math.sin(u * math.pi)) for u in t], 2.2), p.line([(q * (.10 + .36 * u), .16 - .10 * math.sin(u * math.pi)) for u in t], .9, PEARL)
        spire(p, 0, .50, .36, .88, GLASS, .56, True, 2)
        for x in (-.32, .32):
            altmer(p, x, .74, .25)
        p.box(0, .92, 1.70, .24, PEARL, .15)
        for x in np.linspace(-.72, .72, 9):
            if abs(x) > .2:
                p.gate(x, .92, .11, .17, True, GLASS)
        p.line([(-.85, .68), (.85, .68)], 1.6, GOLD)
        for x in (-.84, .84):
            spire(p, x, .94, .20, .36, AZURE, .34, False, 0)
        p.shape([(-.20, .92), (-.20, .66), (0, .44), (.20, .66), (.20, .92)], PEARL), p.gate(0, .92, .22, .34, True)


def alinor(p):
    """The crystal-like tower with insect wings of coloured glass, over woven ramparts."""
    p.water(.72, -.96, .96, .26)
    tints = ((214, 158, 180), (222, 202, 138), (150, 200, 178), (142, 176, 218))
    for q in (-1, 1):
        for i, (tip, a, b) in enumerate((((.74, -.66), .02, -.26), ((.92, -.30), .20, -.10), ((.90, .04), .36, .08))):
            m = lambda x, y: (q * x, y)
            wing = p.smooth([m(.08, a), m(tip[0] * .52, tip[1] - .02 + (.04 if i else .10)), m(*tip)]) + p.smooth([m(tip[0] * .96, tip[1] + .12), m(tip[0] * .56, (tip[1] + a) / 2 + .16), m(.08, a + .14)])
            p.shape(wing, tints[i], .85, 1.0 if q < 0 else .90)
            p.line([m(.08, a + .06), m(tip[0] * .92, tip[1] + .05)], .45)
            for u in (.45, .70):
                x, y = .08 + (tip[0] * .92 - .08) * u, a + .06 + (tip[1] - a) * u
                p.line([m(x, y), m(x - .02, y + .11)], .4)
    spire(p, -.56, .54, .17, .50, AZURE, .40, False), spire(p, .56, .54, .17, .50, AZURE, .40, False)
    spire(p, -.32, .52, .17, .68, AZURE, .44, False), spire(p, .32, .52, .17, .68, AZURE, .44, False)
    p.box(0, .56, .34, 1.02, PEARL, .36, .18)
    p.shape([(-.09, -.42), (-.17, -.50), (0, -.98), (.17, -.50), (.09, -.42)], GLASS), p.line([(0, -.96), (0, -.44)], .5), p.fill([(.02, -.90), (.02, -.44), (.08, -.44), (.15, -.50)], GLASS, .80), p.line([(-.17, -.50), (0, -.98), (.17, -.50), (.09, -.42), (-.09, -.42), (-.17, -.50)])
    for y, w in ((.10, .125), (-.18, .10)):
        p.line([(-w, y), (w, y)], 1.6, GOLD)
    p.gate(0, .02, .075, .16, True, AZURE), p.gate(0, -.24, .06, .13, True, AZURE)
    p.box(0, .82, 1.80, .34, PEARL, .15, 1.72)
    t = np.linspace(-.86, .86, 90)                               # the woven wall
    for s in (0, math.pi):
        p.line([(x, .62 + .07 * math.sin(x * 15 + s)) for x in t], .7, AZURE)
    p.line([(-.87, .48), (.87, .48)], 1.4, GOLD)
    for x in (-.88, .88):
        spire(p, x, .84, .17, .40, AZURE, .32, False, 0)
    p.shape([(-.19, .82), (-.19, .56), (0, .30), (.19, .56), (.19, .82)], PEARL), p.gate(0, .82, .20, .34, True)


class Extent:
    """Stands in for an ImageDraw and only notes how far a drawing reaches."""

    def __init__(self):
        self.x, self.y = [], []

    def polygon(self, pts, **_):
        self.x += [q[0] for q in pts]
        self.y += [q[1] for q in pts]

    def line(self, pts, width=1, **_):
        for s in (-width / 2, width / 2):
            self.polygon([(x + s, y + s) for x, y in pts])

    def ellipse(self, box, **_):
        self.polygon([box[:2], box[2:]])


SETS = {"skyrim": skyrim, "morrowind": morrowind, "cyrodiil": cyrodiil, "high rock": high_rock, "hammerfell": hammerfell, "valenwood": valenwood, "elsweyr": elsweyr, "black marsh": black_marsh, "summerset": summerset}
CITIES = {"Solitude": solitude, "Almalexia": almalexia, "Vivec": vivec, "Imperial City": imperial_city, "Wayrest": wayrest, "Sentinel": sentinel, "Falinesti": falinesti, "Senchal": senchal, "Lilmoth": lilmoth, "Alinor": alinor}


def sign(province, kind, d, w, h, T):
    """Draw a settlement's sign. `kind` is one of KINDS, or the name of one of the GREAT cities."""
    fine = .50 if kind in CITIES else dict(city=.62, town=.80, village=.95, hamlet=1.12)[kind]
    draw = CITIES[kind] if kind in CITIES else lambda p: SETS[province](p, kind)
    seen = Extent()
    draw(Pencil(seen, 200, T, fine))                             # once for its size, once to fit the box exactly
    x0, y0, x1, y1 = ((v - 100) / 97 for v in (min(seen.x), min(seen.y), max(seen.x), max(seen.y)))
    p = Pencil(d, w, T, fine)
    p.dx, p.dy = -(x0 + x1) / 2, -(y0 + y1) / 2
    p.r *= min(1.12, 1.98 / max(x1 - x0, y1 - y0))
    draw(p)
