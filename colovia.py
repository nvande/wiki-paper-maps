"""Alignments of Project Cyrodiil: the kingdoms of Colovia and the West Navy.

They join the Morrowind ones in themes.py and cartouche.py. The devices are generic ones
that suit each place, not the crests on the wiki's banners.
"""
import math

import numpy as np

from cartouche import PAINTS
from themes import (HANDS, HANGINGS, KEYWORDS, SEALS, SECTIONS, SHAPES, THEMES, Seal, Theme, disc, letter, mix, north,
                    polar, star)


def width(v):
    return max(1, round(v))


# --------------------------------------------------------------------------
# Anvil: the richest port on the Abecean, so it draws like the sea-chart makers
# --------------------------------------------------------------------------

def motif_anvil(d, cx, cy, r, T):
    """A trident standing in the waves."""
    w = width(r * .11)
    d.line([(cx, cy - r * .30), (cx, cy + r * .92)], fill=T.ink, width=w)
    # The fork: two curved outer prongs and a straight middle one.
    for s in (-1, 1):
        pts = [(cx + s * r * .46 * math.sin(t) ** .8, cy + r * .02 - r * .62 * (1 - math.cos(t)) / 1.35) for t in np.linspace(0.02, 1.9, 24)]
        d.line(pts, fill=T.ink, width=w, joint="curve")
        x, y = pts[-1]
        d.polygon([(x - r * .15, y + r * .06), (x + s * r * .02, y - r * .30), (x + r * .15, y + r * .06)], fill=T.ink)
    d.polygon([(cx - r * .17, cy - r * .50), (cx, cy - r * .98), (cx + r * .17, cy - r * .50)], fill=T.ink)
    d.line([(cx, cy - r * .55), (cx, cy)], fill=T.ink, width=w)
    d.line([(cx - r * .20, cy + r * .20), (cx + r * .20, cy + r * .20)], fill=T.ink, width=w)
    for k, y in enumerate((.44, .70)):
        for s in (-1, 1):
            pts = [(cx + s * r * (.20 + .66 * t * (1 - .22 * k)), cy + r * (y + .085 * math.sin(t * 3 * math.pi))) for t in np.linspace(0, 1, 26)]
            d.line(pts, fill=T.accent, width=width(r * .09), joint="curve")


def tile_anvil(d, w, h, T, n):
    """The running wave of southern mosaics."""
    y = h * .84
    d.line([(0, y), (w, y)], fill=T.ink, width=width(h * .08))
    pts = []
    for t in np.linspace(0, 1, 46):                              # a crest curling over
        a = math.pi * (1.0 + 1.75 * t)
        q = h * (.40 - .27 * t)
        pts.append((w * .60 + q * math.cos(a) * 1.05, h * .44 + q * math.sin(a)))
    d.line([(0, y), (w * .14, h * .74), (w * .22, h * .56)] + pts, fill=T.accent if n % 2 else T.ink, width=width(h * .13), joint="curve")


def compass_anvil(d, cx, cy, r, T, font):
    """A portolan rose: thirty-two winds in the chart makers' colours."""
    pale, full = mix(T.paper, (255, 255, 255), .35), r
    r *= .90                                                     # room for the N
    disc(d, cx, cy, r * .70, pale, T.ink, r * .022)
    disc(d, cx, cy, r * .64, None, T.ink, r * .010)
    for i in range(64):
        if i % 2:
            d.polygon([polar(cx, cy, r * .645, (i - .5) / 64), polar(cx, cy, r * .695, (i - .5) / 64), polar(cx, cy, r * .695, (i + .5) / 64),
                       polar(cx, cy, r * .645, (i + .5) / 64)], fill=T.ink)
    for i in range(32):
        d.line([(cx, cy), polar(cx, cy, r * .64, i / 32)], fill=mix(T.ink, pale, .45), width=width(r * .006))
    sea, coral = mix(T.accent, pale, .30), mix(T.second, pale, .22)
    star(d, cx, cy, 8, r * .47, r * .10, .0625, mix(T.ink, pale, .35), pale, T.ink, r * .007)
    star(d, cx, cy, 4, r * .56, r * .13, .125, sea, pale, T.ink, r * .008)
    star(d, cx, cy, 4, r * .66, r * .14, 0, coral, pale, T.ink, r * .010)
    disc(d, cx, cy, r * .115, T.accent, T.ink, r * .014)
    disc(d, cx, cy, r * .055, pale, T.ink, r * .010)
    # North carries a small flower of three leaves, east a cross-bar.
    x, y = cx, cy - r * .70
    d.polygon([(x - r * .045, y), (x, y - r * .17), (x + r * .045, y)], fill=T.accent, outline=T.ink)
    for s in (-1, 1):
        d.polygon([(x + s * r * .02, y), (x + s * r * .13, y - r * .10), (x + s * r * .10, y - r * .01)], fill=T.accent, outline=T.ink)
    north(d, cx, cy, full, T, font, .15, at=1.0)


def pearls(hang, s):
    """A sea-silk ribbon between two cords strung with pearls."""
    hem = np.array(s.trim, np.float32) / 255

    def edge(rgb, height, u, v, along, d):
        on = np.exp(-((np.abs(v) - .80) / .06) ** 4)[..., None]
        return rgb * (1 - on) + hem * on, height + .006 * on[..., 0]

    t = np.linspace(0, 1, 34)
    for x, long, sway in ((-.44, 1.34, -.08), (.42, 1.22, .09)):
        line = np.stack([x * (.6 + .4 * t) + sway * np.sin(t * math.pi), .25 + (long - .25) * t], 1)
        hang.cord(line, .026, (150, 132, 96), (92, 78, 54), shine=.2)
        run = np.linspace(.80, long, 6)
        for k, y in enumerate(run):
            size = .046 + .012 * k * .6 + (.026 if k == 5 else 0)
            hang.dome(float(np.interp(y, line[:, 1], line[:, 0])), float(y), size, size, (232, 226, 214), 1.0, 40, lift=.014)
    ribbon = np.stack([.03 * np.sin(t * 4), .25 + 1.36 * t], 1)
    hang.band(ribbon, .215, "swallow", s.tail, "silk", edge, 1.0, .20)


# --------------------------------------------------------------------------
# The West Navy
# --------------------------------------------------------------------------

def motif_navy(d, cx, cy, r, T):
    """A plain anchor."""
    w = width(r * .15)
    disc(d, cx, cy - r * .74, r * .20, None, T.ink, r * .11)
    d.line([(cx, cy - r * .54), (cx, cy + r * .78)], fill=T.ink, width=w)
    d.line([(cx - r * .42, cy - r * .30), (cx + r * .42, cy - r * .30)], fill=T.accent, width=width(r * .14))
    d.arc([cx - r * .74, cy - r * .62, cx + r * .74, cy + r * .86], 22, 158, fill=T.ink, width=w)
    for s in (-1, 1):
        x, y = cx + s * r * .70, cy + r * .36
        d.polygon([(x - s * r * .30, y + r * .06), (x + s * r * .10, y - r * .30), (x + s * r * .14, y + r * .22)], fill=T.ink)
    d.polygon([(cx - r * .14, cy + r * .76), (cx, cy + r * .98), (cx + r * .14, cy + r * .76)], fill=T.ink)


def tile_navy(d, w, h, T, n):
    """Laid rope."""
    d.rectangle([0, h * .24, w, h * .78], fill=T.paper)
    for k in (-1, 0, 1):
        x = k * w
        pts = [(x + w * (.02 + .95 * t), h * (.76 - .50 * (t * t * (3 - 2 * t)))) for t in np.linspace(0, 1, 16)]
        d.line(pts, fill=T.ink, width=width(h * .10), joint="curve")
        d.line([(px + w * .42, py) for px, py in pts], fill=T.second, width=width(h * .07), joint="curve")
    for y in (.22, .80):
        d.line([(0, h * y), (w, h * y)], fill=T.ink, width=width(h * .07))


def compass_navy(d, cx, cy, r, T, font):
    """A ship's wheel."""
    pale = mix(T.paper, (255, 255, 255), .30)
    for i in range(8):
        a = i / 8
        d.line([polar(cx, cy, r * .16, a), polar(cx, cy, r * .74, a)], fill=T.ink, width=width(r * .055))
        d.line([polar(cx, cy, r * .16, a), polar(cx, cy, r * .73, a)], fill=T.accent if i == 0 else T.second, width=width(r * .026))
        disc(d, *polar(cx, cy, r * .74, a), r * .038, T.accent if i == 0 else T.second, T.ink, r * .012)
    disc(d, cx, cy, r * .62, None, T.ink, r * .115)
    disc(d, cx, cy, r * .604, None, T.second, r * .075)
    for i in range(16):
        disc(d, *polar(cx, cy, r * .565, (i + .5) / 16), r * .013, T.ink)
    disc(d, cx, cy, r * .40, pale, T.ink, r * .016)
    for i in range(32):
        d.line([polar(cx, cy, r * (.34 if i % 4 == 0 else .365), i / 32), polar(cx, cy, r * .40, i / 32)], fill=T.ink, width=width(r * .010))
    star(d, cx, cy, 8, r * .24, r * .06, .0625, T.second, pale, T.ink, r * .007)
    star(d, cx, cy, 4, r * .34, r * .075, 0, T.accent, pale, T.ink, r * .009)
    letter(d, cx, cy - r * .99, "N", font(r * .20), T, r, "mt", T.accent)


def ropes(hang, s):
    """Tarred rope ends through a brass ring."""
    from themes import fray
    q = np.linspace(0, 1, 34)
    for x, long, sway in ((-.16, 1.62, -.13), (.17, 1.46, .13)):
        line = np.stack([x * (.35 + .9 * q) + sway * np.sin(q * math.pi), .25 + (long - .25) * q], 1)
        fray(hang, line[-1], line[-1] - line[-4], s.tail, s.trim, 60, .16)
        hang.cord(line, .072, s.tail, s.trim, .8, .10)
        for k in range(4):                                       # whipping, to stop it unlaying
            y = long - .20 + k * .026
            cx = float(np.interp(y, line[:, 1], line[:, 0]))
            b = np.linspace(-1, 1, 9)
            hang.cord(np.stack([cx + b * .085, y + .014 * (1 - b ** 2)], 1), .015, (214, 206, 186), (150, 140, 118), shine=.2, lift=.006)
    a = np.linspace(0, 2 * math.pi, 60)
    ring = np.stack([.205 * np.sin(a), 1.00 + .150 * np.cos(a)], 1)
    hang.band(ring, .040, "straight", (186, 144, 66), "leather", None, .0)
    for t in (3.6, 4.0, 4.4):
        hang.dome(.205 * math.sin(t), 1.00 + .150 * math.cos(t), .030, .024, (240, 208, 132), 1.0, 50, lift=.002)


# --------------------------------------------------------------------------
# Kvatch: warrior-saints, mercenary companies and schools of war
# --------------------------------------------------------------------------

def motif_kvatch(d, cx, cy, r, T):
    """Two spears crossed behind a round shield."""
    for s in (-1, 1):
        a, b = (cx - s * r * .70, cy + r * .84), (cx + s * r * .58, cy - r * .62)
        d.line([a, b], fill=T.ink, width=width(r * .10))
        n = math.hypot(b[0] - a[0], b[1] - a[1])
        ux, uy = (b[0] - a[0]) / n, (b[1] - a[1]) / n
        p = lambda f, g: (b[0] + ux * r * f - uy * r * g, b[1] + uy * r * f + ux * r * g)
        d.polygon([p(-.14, 0), p(.04, .15), p(.42, 0), p(.04, -.15)], fill=T.ink)
    disc(d, cx, cy + r * .10, r * .52, T.paper, T.ink, r * .11)
    disc(d, cx, cy + r * .10, r * .36, None, T.accent, r * .07)
    disc(d, cx, cy + r * .10, r * .13, T.ink)
    for i in range(8):
        disc(d, *polar(cx, cy + r * .10, r * .435, i / 8), r * .035, T.ink)


def tile_kvatch(d, w, h, T, n):
    """Spear heads, up and down by turns."""
    y0, y1 = (h * .12, h * .88) if n % 2 else (h * .88, h * .12)
    m = (y0 + y1) / 2 + (y1 - y0) * .12
    d.polygon([(w * .5, y0), (w * .82, m), (w * .5, y1), (w * .18, m)], fill=T.accent if n % 2 else T.ink)
    d.line([(w * .5, y0), (w * .5, y1)], fill=T.paper, width=width(h * .06))
    for x in (0, w):
        disc(d, x, h * .5, h * .08, T.ink)


def compass_kvatch(d, cx, cy, r, T, font):
    """A riveted round shield with four spears."""
    full, r = r, r * .90
    for i in range(4):
        tip = polar(cx, cy, r * .80, i / 4)
        d.line([(cx, cy), polar(cx, cy, r * .66, i / 4)], fill=T.ink, width=width(r * .045))
        d.polygon([tip, polar(cx, cy, r * .67, i / 4 - .020), polar(cx, cy, r * .60, i / 4), polar(cx, cy, r * .67, i / 4 + .020)],
                  fill=T.accent if i == 0 else T.second, outline=T.ink)
    disc(d, cx, cy, r * .56, mix(T.accent, T.paper, .12), T.ink, r * .024)
    disc(d, cx, cy, r * .47, T.paper, T.ink, r * .016)
    for i in range(16):
        disc(d, *polar(cx, cy, r * .515, (i + .5) / 16), r * .020, T.paper, T.ink, r * .008)
    for i in range(8):
        d.line([polar(cx, cy, r * .16, (i + .5) / 8), polar(cx, cy, r * .46, (i + .5) / 8)], fill=mix(T.ink, T.paper, .5), width=width(r * .012))
    star(d, cx, cy, 4, r * .44, r * .10, 0, T.ink, T.paper, T.ink, r * .010)
    disc(d, cx, cy, r * .13, T.second, T.ink, r * .020)
    disc(d, cx, cy, r * .05, T.paper, T.ink, r * .010)
    north(d, cx, cy, full, T, font, .17, at=1.0)


def pennon(hang, s):
    """A lance pennon on a tied leather lace."""
    pale = np.array(s.trim, np.float32) / 255

    def bars(rgb, height, u, v, along, d):
        on = np.clip((.17 - np.abs(v)) / .03 + .5, 0, 1)[..., None]
        for at in (.62, .68):
            on = np.maximum(on, np.clip((.012 - np.abs(u - at)) / .004 + .5, 0, 1)[..., None])
        return rgb * (1 - on) + pale * on, height + .006 * on[..., 0]

    t = np.linspace(0, 1, 30)
    hang.band(np.stack([.05 * np.sin(t * 3.4), .25 + 1.50 * t], 1), .30, "swallow", s.tail, "silk", bars, 1.25, .46)
    for side in (-1, 1):
        lace = np.stack([side * (.34 + .10 * np.sin(t * 2.6)), .25 + 1.02 * t], 1)
        hang.band(lace, .034, "straight", (96, 62, 38), "leather", None, .1)
        hang.dome(float(lace[-1][0]), 1.27, .052, .070, (150, 142, 128), .9, 46, metal=True)


# --------------------------------------------------------------------------
# Sutch: salt, stone and pilgrims on the Hammerfell border
# --------------------------------------------------------------------------

def motif_sutch(d, cx, cy, r, T):
    """A cut crystal of salt."""
    top, foot = [(-.34, -.56), (0, -.98), (.34, -.56)], [(.34, .56), (0, .98), (-.34, .56)]
    side = [(.80, -.26), (.80, .30)]
    out = [top[0], top[1], top[2], side[0], side[1], foot[0], foot[1], foot[2], (-.80, .30), (-.80, -.26)]
    P = lambda q: [(cx + x * r, cy + y * r) for x, y in q]
    d.polygon(P(out), fill=T.paper)
    d.polygon(P([(-.34, -.56), (0, -.30), (0, .74), (-.34, .56)]), fill=T.accent)
    d.polygon(P([(.34, -.56), (.80, -.26), (.80, .30), (.34, .56)]), fill=T.accent)
    w = width(r * .075)
    d.line(P(out + out[:2]), fill=T.ink, width=w, joint="curve")
    for a, b in (((-.34, -.56), (0, -.30)), ((.34, -.56), (0, -.30)), ((0, -.30), (0, .98)), ((-.34, -.56), (-.34, .56)), ((.34, -.56), (.34, .56)),
                 ((-.34, .56), (0, .74)), ((.34, .56), (0, .74))):
        d.line(P([a, b]), fill=T.ink, width=max(1, round(r * .055)))


def tile_sutch(d, w, h, T, n):
    """Stepped courses of masonry."""
    s = [(0, .84), (.16, .84), (.16, .62), (.33, .62), (.33, .38), (.67, .38), (.67, .62), (.84, .62), (.84, .84), (1, .84)]
    d.polygon([(w * x, h * y) for x, y in s] + [(w, h * .92), (0, h * .92)], fill=T.accent if n % 2 else T.ink)
    q = h * .11
    d.polygon([(w * .5, h * .22 - q), (w * .5 + q, h * .22), (w * .5, h * .22 + q), (w * .5 - q, h * .22)], fill=T.ink)


def compass_sutch(d, cx, cy, r, T, font):
    """Two squares laid across each other, as on border tilework."""
    pale = mix(T.paper, (255, 255, 255), .35)
    for k, fill in ((.70, T.accent), (.62, pale)):
        for turn in (0, .125):
            d.polygon([polar(cx, cy, r * k, turn + i / 4) for i in range(4)], fill=fill, outline=T.ink)
    for turn in (0, .125):
        p = [polar(cx, cy, r * .70, turn + i / 4) for i in range(5)]
        d.line(p, fill=T.ink, width=width(r * .018), joint="curve")
    disc(d, cx, cy, r * .415, None, T.ink, r * .012)
    star(d, cx, cy, 8, r * .40, r * .15, .0625, T.second, pale, T.ink, r * .009)
    star(d, cx, cy, 4, r * .58, r * .11, 0, T.ink, pale, T.ink, r * .010)
    d.polygon([(cx, cy), polar(cx, cy, r * .58, 0), polar(cx, cy, r * .11, -.125)], fill=T.accent, outline=T.ink)
    d.polygon([polar(cx, cy, r * .09, i / 4) for i in range(4)], fill=pale, outline=T.ink)
    north(d, cx, cy, r, T, font, .18, at=1.0)


def crystals(hang, s):
    """Lumps of rock salt knotted into a braided cord."""
    t = np.linspace(0, 1, 34)
    for i, (x, long, sway) in enumerate(((-.34, 1.24, -.08), (.02, 1.52, .05), (.36, 1.32, .09))):
        line = np.stack([x * (.55 + .45 * t) + sway * np.sin(t * math.pi), .25 + (long - .25) * t], 1)
        hang.cord(line, .036, s.tail, s.trim, .4, .12)
        for k, y in enumerate((long - .30, long - .02) if i != 1 else (long - .46, long - .20, long)):
            big = .066 + .020 * (y > long - .1)
            hang.gem(float(np.interp(y, line[:, 1], line[:, 0])), y, big, big * 1.25, (232, 222, 214) if (i + k) % 2 else (226, 190, 172))


for t in (
    Theme("anvil", "Kingdom of Anvil", (234, 222, 192), (24, 42, 54), (14, 92, 104), (180, 90, 56), (116, 166, 170),
          dict(caps=("AlmendraSC", 1.08), head=("AlmendraSC", 1.02), text=("GoudyBookletter1911", 1.06), italic=("Redressed", 1.02)),
          ("vellum", "laid", "parchment"), ("worn", "deckle", "burnt"), ("map", "quarters", "letter"),
          dict(salt=4, tide=3, ring=2, blot=1), "waves", "disc", "wavy", border="fine",
          wash=(1.0, .5, 9.0), clouds=.8, burn=.45, motif=motif_anvil, tile=tile_anvil, compass=compass_anvil, pitch=1.25),
    Theme("navy", "West Navy", (229, 225, 208), (28, 32, 46), (34, 58, 116), (168, 126, 50), (128, 156, 178),
          dict(caps=("IMFellGreatPrimerSC", 1), head=("IMFellGreatPrimerSC", .98), text=("SortsMillGoudy", 1.02), italic=("IMFellFrenchCanon", 1)),
          ("weave", "laid", "ledger"), ("cut", "worn"), ("map", "roll", "quarters"),
          dict(salt=4, tide=2, grease=2, blot=2), "waves", "square", "thick", border="rule",
          wash=(.8, -1.0, 5.0), clouds=.55, burn=.25, motif=motif_navy, tile=tile_navy, compass=compass_navy, pitch=.95),
    Theme("kvatch", "Kingdom of Kvatch", (225, 204, 166), (46, 26, 20), (128, 28, 34), (92, 88, 66), (138, 156, 146),
          dict(caps=("NewRocker", .92), head=("NewRocker", .86), text=("Cardo", .94), italic=("Simonetta", 1)),
          ("parchment", "hide", "laid"), ("worn", "burnt", "torn"), ("letter", "roll", "quarters"),
          dict(rust=4, grease=2, tide=1, scorch=1), "lines", "shield", "thick",
          wash=(.95, 1.0, 9.0), clouds=1.0, burn=.85, motif=motif_kvatch, tile=tile_kvatch, compass=compass_kvatch, pitch=1.0),
    Theme("sutch", "Kingdom of Sutch", (233, 222, 203), (54, 40, 32), (164, 80, 36), (104, 126, 134), (140, 168, 170),
          dict(caps=("ModernAntiqua", .88), head=("ModernAntiqua", .82), text=("Kurale", .93), italic=("Macondo", 1.02)),
          ("laid", "papyrus", "weave"), ("worn", "torn", "deckle"), ("letter", "map", "roll"),
          dict(salt=5, tide=1, foxing=1, grease=1), "stipple", "diamond", "dots", border="double",
          wash=(.85, 1.5, 9.0), clouds=.85, burn=.5, motif=motif_sutch, tile=tile_sutch, compass=compass_sutch, pitch=1.3),
):
    THEMES[t.name] = t

HANDS.update(anvil=("HomemadeApple", .84, "CedarvilleCursive", 1.12), navy=("ArchitectsDaughter", 1.0, "ArchitectsDaughter", .88),
             kvatch=("RockSalt", .72, "Rancho", 1.08), sutch=("NanumPenScript", 1.35, "NanumPenScript", 1.24))

SECTIONS.update({name: tuple(tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for c in colours.split()) for name, colours in dict(
    anvil="0e6070 b0502a 2f5aa0 7a6a10 8a3a7c 35733c a82840 40484e",
    navy="26428e 96680e a02a30 2c6e58 74409a 0e7090 a8501c 40444e",
    kvatch="8a1e26 5c6420 2a5a8e 9a5a10 74347e 1e6e66 a83a66 443630",
    sutch="a04a1c 3a6a80 6a6c18 98304a 6e4494 1c7060 9a6a10 44382e").items()})

SEALS.update(
    anvil=Seal((18, 96, 106), (38, 82, 128), (222, 190, 120), "scallop", "beaded", "pearls", 1.62, .7, .90),
    navy=Seal((30, 48, 104), (120, 92, 58), (62, 46, 32), "round", "rope", "ropes", 1.72, .6, .92),
    kvatch=Seal((122, 22, 28), (122, 30, 34), (212, 188, 132), "octagon", "notched", "pennon", 1.78, .8, .92),
    sutch=Seal((176, 92, 44), (158, 132, 96), (96, 76, 54), "hexagon", "plain", "crystals", 1.64, 1.1, .90),
)

PAINTS.update(
    anvil=((66, 126, 134), (186, 104, 72), (216, 176, 98), (244, 234, 206)),
    navy=((62, 84, 134), (150, 122, 78), (206, 166, 86), (240, 236, 218)),
    kvatch=((146, 56, 54), (108, 104, 78), (204, 160, 92), (238, 218, 180)),
    sutch=((184, 110, 66), (112, 138, 146), (218, 182, 118), (244, 234, 214)),
)

SHAPES.update(
    scallop=lambda a: np.stack([(.735 + .045 * np.cos(12 * a)) * np.cos(a), (.735 + .045 * np.cos(12 * a)) * np.sin(a)], 1),
    octagon=lambda a: np.array([[.77 * math.cos(math.pi * (i + .5) / 4), .77 * math.sin(math.pi * (i + .5) / 4)] for i in range(8)]),
    hexagon=lambda a: np.array([[.80 * math.sin(math.pi * i / 3), -.80 * math.cos(math.pi * i / 3)] for i in range(6)]),
)
HANGINGS.update(pearls=pearls, ropes=ropes, pennon=pennon, crystals=crystals)
# The longer names go first, or "West Imperial Navy" would be taken for plain Imperial.
KEYWORDS[:0] = [("anvil", "anvil"), ("conomorus", "anvil"), ("west navy", "navy"), ("west imperial navy", "navy"),
                ("kvatch", "kvatch"), ("kvetchi", "kvatch"), ("sutch", "sutch")]
