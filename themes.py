"""Looks for each alignment: paper, ink, lettering, frames, compasses and stains.

A theme fixes what makes an alignment recognisable. Within it, `Variation`
picks folds, stains, tears and tints from the theme's own pools, seeded on the
name of the place, so two towns of one House are related but never identical.
The ornaments are original designs, not copies of the emblems in the games.
"""
import hashlib
import math
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image, ImageDraw

SS = 3                      # ornaments are drawn this much larger, then reduced


@dataclass
class Theme:
    name: str
    title: str
    paper: tuple
    ink: tuple
    accent: tuple           # headings and numbers
    second: tuple           # ornaments
    water: tuple
    fonts: dict             # caps, head, text, italic: (file, size factor)
    texture: tuple          # surfaces and edges, the most typical first
    edge: tuple
    folds: tuple
    stains: dict            # kind: weight
    sea: str                # how open water is drawn
    medallion: str
    heading: str            # line under section headings
    border: str = ""        # line near the edge of the sheet
    wash: tuple = (0.9, 0.5, 9.0)       # colour strength and tint of the land
    clouds: float = 1.0     # how blotchy the paper is
    burn: float = 1.0
    motif: object = None
    tile: object = None
    compass: object = None
    pitch: float = 1.2      # how wide a tile of the frame is, against its height
    rustic: bool = False    # a cheap copy by an ordinary hand, for small places
    city: tuple = ()        # the city's own colour, if it is one
    region: tuple = ()      # and the region's, for its name in the header


FELL = dict(caps=("IMFellDoublePicaSC-Regular", 1), head=("IMFellDoublePicaSC-Regular", 1),
            text=("IMFellEnglish-Regular", 1), italic=("IMFellEnglish-Italic", 1))


def seeded(slug, part, seed=None):
    """A random stream that depends only on the place, the purpose and --seed."""
    key = f"{slug}|{part}|{'' if seed is None else seed}".encode("utf8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


# --------------------------------------------------------------------------
# Drawing helpers. All take an ImageDraw and work in its pixels.
# --------------------------------------------------------------------------

def polar(cx, cy, r, a):
    """Angle in turns, clockwise from north."""
    a = a * 2 * math.pi
    return cx + r * math.sin(a), cy - r * math.cos(a)


def disc(d, cx, cy, r, fill=None, line=None, width=1):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=line, width=max(1, round(width)))


def star(d, cx, cy, points, length, waist, turn, dark, light, line, width=1):
    """Faceted star: each arm half dark, half light."""
    half = 0.5 / points
    for i in range(points):
        a = turn + i / points
        tip = polar(cx, cy, length, a)
        for side, fill in ((-1, dark), (1, light)):
            d.polygon([(cx, cy), tip, polar(cx, cy, waist, a + side * half)], fill=fill)
            d.line([(cx, cy), tip, polar(cx, cy, waist, a + side * half), (cx, cy)], fill=line,
                   width=max(1, round(width)))


def ribbon(d, pts, w0, w1, fill):
    """A stroke through pts whose width runs from w0 to w1."""
    n = len(pts)
    for i in range(n - 1):
        w = w0 + (w1 - w0) * i / (n - 1)
        d.line([pts[i], pts[i + 1]], fill=fill, width=max(1, round(w)))
        disc(d, *pts[i], w / 2, fill)


# --------------------------------------------------------------------------
# Motifs: a small device for corners, rules and the watermark
# --------------------------------------------------------------------------

def motif_plain(d, cx, cy, r, T):
    d.polygon([(cx - r, cy), (cx, cy - r), (cx + r, cy), (cx, cy + r)], fill=T.paper, outline=T.ink,
              width=max(1, round(r * .06)))
    q = r * .5
    d.polygon([(cx - q, cy), (cx, cy - q), (cx + q, cy), (cx, cy + q)], fill=T.accent)


def motif_hlaalu(d, cx, cy, r, T):
    """A merchant's balance on a coin."""
    disc(d, cx, cy, r, T.paper, T.ink, r * .10)
    disc(d, cx, cy, r * .82, None, T.accent, r * .05)
    w = max(1, round(r * .09))
    d.line([(cx, cy - r * .55), (cx, cy + r * .5)], fill=T.ink, width=w)
    d.line([(cx - r * .52, cy - r * .36), (cx + r * .52, cy - r * .36)], fill=T.ink, width=w)
    d.line([(cx - r * .25, cy + r * .52), (cx + r * .25, cy + r * .52)], fill=T.ink, width=w)
    for s in (-1, 1):
        x = cx + s * r * .48
        d.line([(x - r * .2, cy + r * .1), (x, cy - r * .36), (x + r * .2, cy + r * .1)], fill=T.ink,
               width=max(1, w // 2))
        d.pieslice([x - r * .24, cy - r * .14, x + r * .24, cy + r * .3], 0, 180, fill=T.accent)


def motif_redoran(d, cx, cy, r, T):
    """A ribbed, shell-plated shield."""
    out = [(-.72, -.8), (0, -1), (.72, -.8), (.82, -.05), (.5, .6), (0, 1), (-.5, .6), (-.82, -.05)]
    d.polygon([(cx + x * r, cy + y * r) for x, y in out], fill=T.ink)
    d.polygon([(cx + x * r * .8, cy + y * r * .8) for x, y in out], fill=T.accent)
    w = max(1, round(r * .08))
    d.line([(cx, cy - r * .8), (cx, cy + r * .8)], fill=T.ink, width=w)
    for k in (-.42, -.02, .38):
        d.line([(cx - r * .64, cy + (k - .18) * r), (cx, cy + (k + .1) * r), (cx + r * .64, cy + (k - .18) * r)],
               fill=T.ink, width=w)


def motif_telvanni(d, cx, cy, r, T):
    """A wizard's tower grown from a mushroom: hooded cap, twisted stem, lit windows."""
    k = max(1, round(r * .07))
    stem = [(-.12, -.1), (-.2, .25), (-.1, .55), (-.34, .97), (.38, .97), (.16, .6), (.24, .28), (.12, -.1)]
    d.polygon([(cx + x * r, cy + y * r) for x, y in stem], fill=T.paper)
    d.line([(cx + x * r, cy + y * r) for x, y in stem], fill=T.ink, width=k, joint="curve")
    for x, y in ((.02, .3), (.0, .62)):
        d.ellipse([cx + (x - .05) * r, cy + (y - .09) * r, cx + (x + .05) * r, cy + (y + .09) * r], fill=T.accent)
    t = np.linspace(0, 1, 24)
    left = [(-.92 * (1 - q) ** .55 * (1 - .12 * q) + .16 * q ** 2, -.05 - .93 * q ** 1.25) for q in t]
    right = [(.92 * (1 - q) ** .62 + .16 * q ** 2, -.05 - .93 * q ** 1.05) for q in t[::-1]]
    cap = [(cx + x * r, cy + y * r) for x, y in left + right]
    under = [(cx + r * .92 * math.cos(a), cy - r * .05 + r * .2 * math.sin(a)) for a in np.linspace(0, math.pi, 20)]
    d.polygon(cap + under, fill=T.second)
    d.line(cap + under + cap[:1], fill=T.ink, width=k, joint="curve")
    for x in np.linspace(-.74, .74, 9):                          # gills
        d.line([(cx + x * r, cy + r * (-.05 + .19 * math.sqrt(1 - x * x))), (cx + x * r * .45, cy - r * .02)],
               fill=T.ink, width=max(1, round(r * .04)))


def motif_indoril(d, cx, cy, r, T):
    """A sun carried on two lifted wings."""
    for s in (-1, 1):
        for i, (l, up) in enumerate(((1.0, .62), (.92, .3), (.78, .02), (.6, -.2))):
            tip = (cx + s * r * l, cy - r * up)
            root = (cx + s * r * .16, cy + r * (.05 + i * .11))
            low = (cx + s * r * (l * .62), cy - r * up * .45 + r * .2)
            d.polygon([root, tip, low], fill=T.accent if i % 2 == 0 else T.ink)
    for i in range(12):
        d.line([polar(cx, cy, r * .3, i / 12), polar(cx, cy, r * (.56 if i % 2 else .7), i / 12)],
               fill=T.second, width=max(1, round(r * .07)))
    disc(d, cx, cy, r * .28, T.second, T.ink, r * .06)


def motif_temple(d, cx, cy, r, T):
    """Three linked rings around a flame."""
    for i in range(3):
        x, y = polar(cx, cy, r * .42, i / 3)
        disc(d, x, y, r * .5, None, T.ink, r * .15)
        disc(d, x, y, r * .47, None, T.accent if i else T.second, r * .08)
    d.polygon([(cx, cy - r * .3), (cx + r * .16, cy + r * .05), (cx, cy + r * .24), (cx - r * .16, cy + r * .05)],
              fill=T.accent, outline=T.ink)


def motif_imperial(d, cx, cy, r, T):
    """A squared rosette of eight points."""
    q = r * .74
    d.rectangle([cx - q, cy - q, cx + q, cy + q], fill=T.paper, outline=T.ink, width=max(1, round(r * .1)))
    star(d, cx, cy, 4, r * .62, r * .2, .125, T.second, T.paper, T.ink, r * .03)
    star(d, cx, cy, 4, r * .7, r * .2, 0, T.accent, T.paper, T.ink, r * .03)
    disc(d, cx, cy, r * .13, T.paper, T.ink, r * .05)


def motif_dres(d, cx, cy, r, T):
    """An hourglass of grain between barbs."""
    d.polygon([(cx - r * .5, cy - r * .72), (cx + r * .5, cy - r * .72), (cx, cy)], fill=T.second, outline=T.ink)
    d.polygon([(cx - r * .5, cy + r * .72), (cx + r * .5, cy + r * .72), (cx, cy)], fill=T.ink)
    for y in (-.78, .78):
        d.line([(cx - r * .62, cy + y * r), (cx + r * .62, cy + y * r)], fill=T.ink, width=max(1, round(r * .14)))
    for s in (-1, 1):
        d.polygon([(cx + s * r * .28, cy - r * .2), (cx + s * r, cy), (cx + s * r * .28, cy + r * .2),
                   (cx + s * r * .5, cy)], fill=T.ink)


def motif_ashlander(d, cx, cy, r, T):
    """A hand-painted sun spiral."""
    for i in range(9):
        d.line([polar(cx, cy, r * .68, i / 9 + .02), polar(cx, cy, r * (.98 - .06 * (i % 3)), i / 9)],
               fill=T.accent, width=max(1, round(r * .13)))
    pts = [polar(cx, cy, r * .55 * (1 - t * .92), t * 2.1) for t in np.linspace(0, 1, 60)]
    ribbon(d, pts, r * .15, r * .09, T.ink)


# --------------------------------------------------------------------------
# Frame tiles: one repeat, outer edge at the top. `n` counts the repeats.
# --------------------------------------------------------------------------

def tile_plain(d, w, h, T, n):
    d.rectangle([0, h * .3, w / 2, h * .78], fill=T.ink)


def tile_hlaalu(d, w, h, T, n):
    disc(d, w / 2, h * .52, h * .36, T.accent if n % 2 else T.paper, T.ink, h * .09)
    disc(d, w / 2, h * .52, h * .12, T.ink)
    for x in (0, w):
        disc(d, x, h * .52, h * .09, T.ink)


def tile_redoran(d, w, h, T, n):
    fill = T.accent if n % 2 else T.second
    d.polygon([(0, h), (0, h * .5), (w * .5, h * .06), (w, h * .5), (w, h)], fill=fill, outline=T.ink,
              width=max(1, round(h * .08)))
    d.line([(w * .5, h * .1), (w * .5, h)], fill=T.ink, width=max(1, round(h * .06)))
    d.line([(w * .12, h * .92), (w * .5, h * .5), (w * .88, h * .92)], fill=T.ink, width=max(1, round(h * .06)))


def tile_telvanni(d, w, h, T, n):
    pts = [(w * t, h * (.52 + .27 * math.sin(2 * math.pi * t))) for t in np.linspace(-.05, 1.05, 60)]
    ribbon(d, pts, h * .15, h * .15, T.ink)
    for x, up in ((.25, -1), (.75, 1)):
        c = [polar(w * x, h * (.52 + up * .04), h * .24 * (1 - t * .85), up * .5 + t * 1.3 + (n % 2) * .1)
             for t in np.linspace(0, 1, 30)]
        ribbon(d, c, h * .1, h * .05, T.second)
        disc(d, w * (x + .22), h * (.52 + up * .26), h * .06, T.accent)


def tile_indoril(d, w, h, T, n):
    for i, x in enumerate((0, .5)):
        a = w * x
        d.polygon([(a, h * .95), (a + w * .12, h * .35), (a + w * .62, h * .08), (a + w * .5, h * .62),
                   (a + w * .2, h * .95)], fill=T.accent if i else T.paper, outline=T.ink,
                  width=max(1, round(h * .06)))
        d.line([(a + w * .08, h * .9), (a + w * .56, h * .14)], fill=T.second, width=max(1, round(h * .06)))


def tile_temple(d, w, h, T, n):
    k = max(1, round(h * .08))
    d.polygon([(w * .08, h), (w * .08, h * .5), (w * .25, h * .2), (w * .5, h * .02), (w * .75, h * .2),
               (w * .92, h * .5), (w * .92, h)], fill=T.paper, outline=T.ink, width=k)
    d.polygon([(w * .28, h), (w * .28, h * .6), (w * .5, h * .3), (w * .72, h * .6), (w * .72, h)],
              fill=T.second if n % 3 else T.accent)
    disc(d, 0, h * .22, h * .09, T.ink)
    disc(d, w, h * .22, h * .09, T.ink)


def tile_imperial(d, w, h, T, n):
    k = max(1, round(h * .12))
    y0, y1 = h * .16, h * .88
    d.line([(0, y1), (w * .82, y1), (w * .82, y0 + h * .02), (w * .2, y0 + h * .02), (w * .2, h * .62),
            (w * .54, h * .62), (w * .54, h * .42)], fill=T.ink, width=k, joint="curve")
    d.line([(w * .82, y1), (w, y1)], fill=T.ink, width=k)


def tile_dres(d, w, h, T, n):
    d.line([(0, h * .72), (w, h * .72)], fill=T.ink, width=max(1, round(h * .1)))
    d.polygon([(w * .06, h * .7), (w * .34, h * .08), (w * .30, h * .45), (w * .46, h * .7)], fill=T.ink)
    q = h * .19
    x, y = w * .74, h * .46
    d.polygon([(x - q, y), (x, y - q * 1.4), (x + q, y), (x, y + q * 1.4)],
              fill=T.second if n % 2 else T.accent, outline=T.ink)


def tile_ashlander(d, w, h, T, n):
    k = max(1, round(h * .13))
    d.line([(0, h * .82), (w * .5, h * .24), (w, h * .82)], fill=T.accent if n % 2 else T.ink, width=k)
    disc(d, w * .5, h * .74, h * .11, T.second)
    d.line([(0, h * .1), (0, h * .4)], fill=T.ink, width=max(1, round(h * .1)))
    d.line([(w, h * .1), (w, h * .4)], fill=T.ink, width=max(1, round(h * .1)))


# --------------------------------------------------------------------------
# Compasses. `r` is the full reach, including the letter N.
# --------------------------------------------------------------------------

def letter(d, x, y, text, font, T, r, anchor, colour=None):
    """A compass letter, dark enough to read; `halo` lifts it off the map."""
    dark = legible(colour or T.ink, T.paper, 6.5)
    d.text((x, y), text, font=font, fill=dark, anchor=anchor, stroke_width=max(1, round(r * .004)), stroke_fill=dark)


def halo(im, T, reach, strength=.82):
    """Put a soft, thin, paper-coloured edge behind everything drawn on `im`."""
    a = np.asarray(im.getchannel("A"), np.float32) / 255
    k = 2 * max(1, round(reach)) + 1
    grown = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    edge = np.clip(blur(grown, max(.5, reach * .45)), 0, 1) * strength
    pale = tuple(int(c + (255 - c) * .55) for c in T.paper)
    under = Image.new("RGBA", im.size, pale + (0,))
    under.putalpha(Image.fromarray((edge * 255).astype(np.uint8)))
    under.alpha_composite(im)
    return under


def north(d, cx, cy, r, T, font, size=.30, at=.97):
    letter(d, cx, cy - r * min(at, .945), "N", font(r * size * 1.08), T, r, "mt", T.accent)


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def compass_plain(d, cx, cy, r, T, font):
    for k, w in ((.62, .03), (.57, .012), (.3, .012)):
        disc(d, cx, cy, r * k, None, T.ink, r * w)
    for i in range(72):
        d.line([polar(cx, cy, r * (.57 if i % 2 else .54), i / 72), polar(cx, cy, r * .62, i / 72)],
               fill=T.ink, width=max(1, round(r * .012)))
    star(d, cx, cy, 4, r * .5, r * .13, .125, mix(T.ink, T.paper, .4), T.paper, T.ink, r * .01)
    star(d, cx, cy, 4, r * .72, r * .14, 0, T.ink, T.paper, T.ink, r * .01)
    d.polygon([(cx, cy), polar(cx, cy, r * .72, 0), polar(cx, cy, r * .14, -.125)], fill=T.accent)
    north(d, cx, cy, r, T, font, .24)


def compass_hlaalu(d, cx, cy, r, T, font):
    """A struck coin with a milled edge."""
    for i in range(36):
        disc(d, *polar(cx, cy, r * .66, i / 36), r * .045, T.ink)
    disc(d, cx, cy, r * .66, mix(T.accent, T.paper, .55), T.ink, r * .025)
    disc(d, cx, cy, r * .54, T.paper, T.ink, r * .02)
    for i in range(24):
        disc(d, *polar(cx, cy, r * .6, i / 24), r * .016, T.ink)
    star(d, cx, cy, 8, r * .36, r * .15, .0625, T.accent, T.paper, T.ink, r * .01)
    star(d, cx, cy, 4, r * .52, r * .13, 0, T.ink, T.paper, T.ink, r * .01)
    disc(d, cx, cy, r * .13, T.accent, T.ink, r * .02)
    q = r * .055
    d.rectangle([cx - q, cy - q, cx + q, cy + q], fill=T.paper, outline=T.ink, width=max(1, round(r * .012)))
    north(d, cx, cy, r, T, font, .24)


def compass_redoran(d, cx, cy, r, T, font):
    """Crossed spears over a round shield."""
    disc(d, cx, cy, r * .5, mix(T.accent, T.paper, .35), T.ink, r * .06)
    disc(d, cx, cy, r * .36, T.paper, T.ink, r * .025)
    for i in range(12):
        disc(d, *polar(cx, cy, r * .43, (i + .5) / 12), r * .022, T.ink)
    for i in range(4):
        a = i / 4
        reach = .76 if i == 0 else .7
        d.line([(cx, cy), polar(cx, cy, r * .52, a)], fill=T.ink, width=max(1, round(r * .05)))
        tip, base = polar(cx, cy, r * reach, a), polar(cx, cy, r * .42, a)
        side = [(base[0] + s * r * .11 * math.cos(a * 2 * math.pi), base[1] + s * r * .11 * math.sin(a * 2 * math.pi))
                for s in (-1, 1)]
        low = polar(cx, cy, r * .34, a)
        d.polygon([tip, side[0], low, side[1]], fill=T.accent if i == 0 else T.second)
        d.line([tip, side[0], low, side[1], tip], fill=T.ink, width=max(1, round(r * .025)))
        d.line([tip, low], fill=T.ink, width=max(1, round(r * .018)))
    disc(d, cx, cy, r * .11, T.accent, T.ink, r * .03)
    north(d, cx, cy, r, T, font, .22, .99)


def compass_telvanni(d, cx, cy, r, T, font):
    """Tendrils curling out of a spore, with one straight stem for north."""
    ring = [polar(cx, cy, r * (.60 + .018 * math.sin(t * 9 * 2 * math.pi)), t) for t in np.linspace(0, 1, 220)]
    d.line(ring, fill=T.ink, width=max(1, round(r * .02)), joint="curve")
    for i in range(27):
        disc(d, *polar(cx, cy, r * (.52 + .03 * math.sin(i * 2.4)), i / 27), r * .011, T.second)
    for i in range(1, 8):                                        # tendrils end in a spiral
        major = i % 2 == 0
        a, reach = i / 8, r * (.62 if major else .40)
        hook = 1 if i < 4 else -1
        stem = [polar(cx, cy, reach * t, a + hook * .035 * math.sin(t * math.pi)) for t in np.linspace(.1, 1, 24)]
        q = reach * (.17 if major else .16)
        end = polar(*stem[-1], q, a + hook * .25)
        coil = [polar(*end, q * (1 - .82 * t), a - hook * .25 + hook * 1.5 * t) for t in np.linspace(0, 1, 36)]
        ribbon(d, stem + coil, r * (.10 if major else .065), r * .014, T.ink)
        if major:
            ribbon(d, stem[3:], r * .04, r * .012, T.second)
    ribbon(d, [polar(cx, cy, r * k, .006 * math.sin(k * 14)) for k in np.linspace(.1, .74, 30)], r * .13, r * .012, T.ink)
    ribbon(d, [polar(cx, cy, r * k, .006 * math.sin(k * 14)) for k in np.linspace(.16, .66, 26)], r * .06, r * .012, T.accent)
    disc(d, cx, cy, r * .15, T.second, T.ink, r * .025)
    for i in range(6):
        disc(d, *polar(cx, cy, r * .09, i / 6), r * .022, T.paper)
    disc(d, cx, cy, r * .03, T.paper)
    north(d, cx, cy, r, T, font, .24, .99)


def compass_indoril(d, cx, cy, r, T, font):
    """A sunburst, its rays by turns straight and waving."""
    for i in range(32):
        a = i / 32
        if i % 2:
            pts = [polar(cx, cy, r * (.24 + .3 * t), a + .008 * math.sin(t * 9)) for t in np.linspace(0, 1, 16)]
            ribbon(d, pts, r * .03, r * .008, T.second)
        else:
            reach = .72 if i % 8 == 0 else .58 if i % 4 == 0 else .46
            d.polygon([polar(cx, cy, r * .2, a - .014), polar(cx, cy, r * reach, a), polar(cx, cy, r * .2, a + .014)],
                      fill=T.accent if i % 8 == 0 else T.ink)
    disc(d, cx, cy, r * .62, None, T.accent, r * .012)
    disc(d, cx, cy, r * .24, T.second, T.ink, r * .025)
    disc(d, cx, cy, r * .16, T.paper, T.ink, r * .015)
    motif_indoril(d, cx, cy, r * .13, T)
    north(d, cx, cy, r, T, font, .23)


def compass_temple(d, cx, cy, r, T, font):
    """A lamp-lit wheel: three rings linked, pointed arches, and a flame to the north."""
    disc(d, cx, cy, r * .62, None, T.ink, r * .03)
    disc(d, cx, cy, r * .57, None, T.accent, r * .012)
    for i in range(24):                                          # a ring of pointed arches
        a = i / 24
        p = [polar(cx, cy, r * .46, a - .017), polar(cx, cy, r * .50, a - .017), polar(cx, cy, r * .55, a),
             polar(cx, cy, r * .50, a + .017), polar(cx, cy, r * .46, a + .017)]
        d.polygon(p, fill=T.second if i % 6 else T.accent, outline=T.ink)
    disc(d, cx, cy, r * .44, T.paper, T.ink, r * .02)
    for i in range(3):
        x, y = polar(cx, cy, r * .17, i / 3)
        disc(d, x, y, r * .21, None, T.ink, r * .055)
        disc(d, x, y, r * .197, None, T.accent if i else T.second, r * .028)
    disc(d, cx, cy, r * .055, T.accent, T.ink, r * .015)
    for i in range(1, 4):
        x, y = polar(cx, cy, r * .67, i / 4)
        disc(d, x, y, r * .045, T.second, T.ink, r * .015)
    flame = [(0, -.80), (.045, -.70), (.085, -.61), (.07, -.53), (0, -.49), (-.07, -.53), (-.085, -.61), (-.035, -.69)]
    d.polygon([(cx + x * r, cy + y * r) for x, y in flame], fill=T.accent, outline=T.ink)
    d.polygon([(cx + x * r * .5, cy + (y + .55) * r * .5 - .55 * r) for x, y in flame], fill=T.paper)
    north(d, cx, cy, r, T, font, .19, 1.0)


def compass_imperial(d, cx, cy, r, T, font):
    """A surveyor's rose: exact divisions and all four letters."""
    for k, w in ((.7, .014), (.66, .03), (.56, .012), (.28, .012)):
        disc(d, cx, cy, r * k, None, T.ink, r * w)
    for i in range(120):
        inner = .58 if i % 10 == 0 else .605 if i % 5 == 0 else .625
        d.line([polar(cx, cy, r * inner, i / 120), polar(cx, cy, r * .65, i / 120)], fill=T.ink,
               width=max(1, round(r * .009)))
    star(d, cx, cy, 8, r * .4, r * .1, .0625, mix(T.ink, T.paper, .55), T.paper, T.ink, r * .007)
    star(d, cx, cy, 4, r * .48, r * .11, .125, T.second, T.paper, T.ink, r * .008)
    star(d, cx, cy, 4, r * .64, r * .12, 0, T.accent, T.paper, T.ink, r * .01)
    disc(d, cx, cy, r * .07, T.paper, T.ink, r * .02)
    f = font(r * .2)
    for i, c in enumerate("NESW"):
        letter(d, *polar(cx, cy, r * .84, i / 4), c, f, T, r, "mm", T.accent if i == 0 else None)


def compass_dres(d, cx, cy, r, T, font):
    """Sickles swung about an hourglass, and a barb for north."""
    disc(d, cx, cy, r * .6, None, T.ink, r * .02)
    for i in range(32):
        a = i / 32
        d.line([polar(cx, cy, r * .6, a), polar(cx, cy, r * (.64 if i % 4 else .67), a + .012)], fill=T.ink,
               width=max(1, round(r * .014)))
    for i in range(4):                                           # thin curved blades between the points
        a = i / 4 + .06
        outer = [polar(cx, cy, r * (.54 - .10 * t), a + .20 * t) for t in np.linspace(0, 1, 24)]
        inner = [polar(cx, cy, r * (.54 - .10 * t - .10 * math.sin(t * math.pi) ** .8), a + .20 * t)
                 for t in np.linspace(1, 0, 24)]
        d.polygon(outer + inner, fill=mix(T.second, T.ink, .25), outline=T.ink)
    for i in range(4):
        a, reach = i / 4, (.74 if i == 0 else .62)
        col = T.accent if i == 0 else T.ink
        d.polygon([polar(cx, cy, r * .24, a - .05), polar(cx, cy, r * .40, a - .018), polar(cx, cy, r * reach, a),
                   polar(cx, cy, r * .40, a + .018), polar(cx, cy, r * .24, a + .05)], fill=col)
        for k in (.44, .53):
            for side in (-1, 1):                                 # barbs
                d.polygon([polar(cx, cy, r * k, a), polar(cx, cy, r * (k - .07), a + side * .035),
                           polar(cx, cy, r * (k - .035), a)], fill=col)
    disc(d, cx, cy, r * .26, T.paper, T.ink, r * .03)
    motif_dres(d, cx, cy, r * .2, T)
    north(d, cx, cy, r, T, font, .24, .99)


def compass_ashlander(d, cx, cy, r, T, font):
    """Painted by hand: a sun, a ring of dots, and one arrow."""
    ring = [polar(cx, cy, r * (.44 + .012 * math.sin(t * 19)), t) for t in np.linspace(-.02, .97, 120)]
    ribbon(d, ring, r * .05, r * .025, T.ink)
    for i in range(20):
        if i % 5:
            disc(d, *polar(cx, cy, r * .55, i / 20), r * .028, T.accent)
    for i in range(1, 4):                                        # three strokes for each lesser quarter
        for off, k in ((-.028, .60), (0, .68), (.028, .60)):
            ribbon(d, [polar(cx, cy, r * q, i / 4 + off) for q in np.linspace(.5, k, 6)], r * .035, r * .022, T.ink)
    ribbon(d, [polar(cx, cy, r * k, 0) for k in np.linspace(.25, .6, 8)], r * .07, r * .07, T.accent)
    d.polygon([polar(cx, cy, r * .76, 0), polar(cx, cy, r * .52, -.045), polar(cx, cy, r * .57, 0),
               polar(cx, cy, r * .52, .045)], fill=T.accent)
    motif_ashlander(d, cx, cy, r * .3, T)
    north(d, cx, cy, r, T, font, .24, .99)


# --------------------------------------------------------------------------
# The themes
# --------------------------------------------------------------------------

THEMES = {t.name: t for t in (
    Theme("plain", "Unaligned", (229, 208, 166), (52, 33, 20), (128, 38, 22), (112, 84, 56), (142, 160, 148),
          FELL, ("parchment", "laid", "weave", "papyrus"), ("burnt", "worn", "torn", "deckle"), ("map", "quarters", "letter", "crumple"),
          dict(tide=3, ring=1, blot=1, foxing=2, grease=1), "lines", "disc", "line",
          motif=motif_plain, tile=tile_plain, compass=compass_plain),
    Theme("hlaalu", "House Hlaalu", (233, 211, 152), (58, 40, 18), (126, 78, 10), (78, 96, 48), (146, 168, 146),
          dict(caps=("EagleLake", .78), head=("EagleLake", .72), text=("IMFellEnglish-Regular", 1),
               italic=("Quintessential", 1)),
          ("ledger", "parchment", "laid"), ("worn", "burnt", "deckle"), ("letter", "quarters", "map"),
          dict(ring=4, blot=3, tide=1, foxing=1), "waves", "coin", "double",
          wash=(1.0, -0.5, 13.0), clouds=.8, burn=.55,
          motif=motif_hlaalu, tile=tile_hlaalu, compass=compass_hlaalu),
    Theme("redoran", "House Redoran", (220, 184, 144), (54, 22, 14), (148, 28, 16), (128, 82, 62), (150, 154, 144),
          dict(caps=("GermaniaOne", 1), head=("GermaniaOne", .95), text=("Texturina", .92),
               italic=("Texturina", .85)),
          ("weave", "parchment", "hide"), ("torn", "burnt"), ("quarters", "roll", "crumple"),
          dict(ash=4, rust=3, scorch=2, tide=1), "lines", "shield", "thick",
          wash=(.8, 3.0, 9.0), clouds=1.2, burn=1.25,
          motif=motif_redoran, tile=tile_redoran, compass=compass_redoran),
    Theme("telvanni", "House Telvanni", (206, 192, 158), (48, 34, 38), (118, 58, 26), (104, 76, 126), (124, 156, 150),
          dict(caps=("UncialAntiqua", .8), head=("UncialAntiqua", .76), text=("Almendra", 1.05),
               italic=("Quintessential", 1)),
          ("fungal", "parchment", "vellum"), ("eaten", "torn"), ("roll", "crumple", "letter"),
          dict(spores=5, mould=3, tide=2, potion=2), "ripples", "spore", "wavy",
          wash=(1.15, 1.5, 6.0), clouds=1.7, burn=.5,
          motif=motif_telvanni, tile=tile_telvanni, compass=compass_telvanni),
    Theme("indoril", "House Indoril", (227, 224, 210), (26, 34, 64), (32, 66, 132), (184, 142, 58), (132, 168, 194),
          dict(caps=("CinzelDecorative-Bold", .82), head=("CinzelDecorative-Bold", .72),
               text=("CormorantGaramond-SemiBold", 1.08), italic=("Quintessential", 1)),
          ("vellum", "laid", "parchment"), ("deckle", "worn"), ("letter", "roll", "quarters"),
          dict(tide=2, foxing=2, bloom=2), "lines", "sun", "fine", border="fine",
          wash=(.75, -1.0, 4.0), clouds=.6, burn=.25,
          motif=motif_indoril, tile=tile_indoril, compass=compass_indoril),
    Theme("temple", "Tribunal Temple", (222, 212, 194), (42, 32, 32), (142, 78, 14), (108, 34, 46), (148, 164, 166),
          dict(caps=("Metamorphous", .82), head=("Metamorphous", .76), text=("Caudex", .93),
               italic=("Fondamento", .95)),
          ("vellum", "parchment", "weave"), ("deckle", "burnt", "worn"), ("quarters", "letter", "map"),
          dict(ash=3, scorch=2, tide=2), "stipple", "disc", "dots", border="double",
          wash=(.7, 1.0, 7.0), clouds=1.1, burn=.7,
          motif=motif_temple, tile=tile_temple, compass=compass_temple),
    Theme("imperial", "Imperial", (240, 231, 208), (32, 28, 34), (152, 22, 28), (58, 66, 104), (140, 170, 184),
          dict(caps=("Cinzel-Bold", .84), head=("Cinzel-Bold", .76), text=("EBGaramond-Medium", 1.03),
               italic=("EBGaramond-Medium", 1)),
          ("laid", "ledger", "vellum"), ("cut", "worn"), ("map", "quarters", "letter"),
          dict(blot=3, ring=2, foxing=2), "waves", "square", "line", border="rule",
          wash=(.8, 0.0, 6.0), clouds=.45, burn=.12,
          motif=motif_imperial, tile=tile_imperial, compass=compass_imperial),
    Theme("dres", "House Dres", (204, 198, 180), (38, 38, 36), (96, 62, 24), (112, 122, 84), (136, 150, 146),
          dict(caps=("PirataOne", 1.05), head=("PirataOne", 1), text=("Gupter", 1.04),
               italic=("GrenzeGotisch", 1.05)),
          ("papyrus", "weave", "parchment"), ("torn", "worn"), ("roll", "letter", "crumple"),
          dict(salt=4, mud=3, tide=2, foxing=1), "stipple", "diamond", "barbed",
          wash=(.7, -1.0, 6.0), clouds=1.2, burn=.7,
          motif=motif_dres, tile=tile_dres, compass=compass_dres),
    Theme("ashlander", "Ashlanders", (200, 160, 116), (46, 24, 12), (140, 42, 12), (44, 88, 90), (138, 150, 138),
          dict(caps=("Risque", .95), head=("Risque", .95), text=("KottaOne", .95),
               italic=("MacondoSwashCaps", 1)),
          ("hide", "weave", "parchment"), ("hide", "torn"), ("roll", "none", "crumple"),
          dict(soot=4, grease=3, ash=2, scorch=2), "stipple", "daub", "zigzag", border="stitch",
          wash=(.8, 2.0, 9.0), clouds=1.9, burn=.8,
          motif=motif_ashlander, tile=tile_ashlander, compass=compass_ashlander),
)}

# --------------------------------------------------------------------------
# Small places: the same alignment, drawn cheaply by hand
# --------------------------------------------------------------------------

# The hand each alignment's folk write in: (title, title size, text, text size).
HANDS = dict(hlaalu=("MarckScript", 1.05, "Kalam", .84), redoran=("Mansalva", .95, "Mansalva", .86),
             telvanni=("JimNightshade", 1.2, "JimNightshade", 1.14), indoril=("BadScript", 1.0, "BadScript", .92),
             temple=("Julee", 1.12, "Julee", 1.04), imperial=("LaBelleAurore", 1.12, "NothingYouCouldDo", .84),
             dres=("CoveredByYourGrace", 1.15, "CoveredByYourGrace", 1.05),
             ashlander=("JustMeAgainDownHere", 1.25, "JustMeAgainDownHere", 1.16),
             plain=("Caveat", 1.2, "Caveat", 1.16))


def by_hand(theme):
    """The theme as a villager might manage it: poorer paper, thinner colour, no finery."""
    title, a, text, b = HANDS[theme.name]
    poorer = dict(vellum="parchment", laid="parchment", ledger="parchment", cut="torn", deckle="worn")

    def swap(pool):
        return tuple(dict.fromkeys(poorer.get(k, k) for k in pool))

    return replace(theme, rustic=True, texture=swap(theme.texture), edge=swap(theme.edge) + ("torn",) * (len(swap(theme.edge)) < 2),
                   fonts=dict(caps=(title, a), head=(title, a * .92), text=(text, b), italic=(text, b), num=(text, b * 1.06)),
                   wash=(theme.wash[0] * .7,) + theme.wash[1:], clouds=theme.clouds * 1.25, border="",
                   heading="scrawl", medallion="scrawl")


def compass_by_hand(d, cx, cy, r, T, font):
    """Two strokes, an arrowhead and a letter."""
    def stroke(a, b, w0, w1, col, bend=.02):
        t = np.linspace(0, 1, 18)
        dx, dy = b[0] - a[0], b[1] - a[1]
        ribbon(d, [(cx + r * (a[0] + dx * q - dy * bend * math.sin(q * 3.1)),
                    cy + r * (a[1] + dy * q + dx * bend * math.sin(q * 3.1))) for q in t], r * w0, r * w1, col)

    stroke((.01, .62), (-.01, -.44), .045, .055, T.ink, .03)
    stroke((-.47, .06), (.49, .02), .035, .05, T.ink, -.04)
    stroke((-.005, -.56), (-.16, -.27), .05, .04, T.accent)
    stroke((-.01, -.57), (.14, -.29), .055, .035, T.accent)
    for a, b in (((-.40, -.02), (-.41, .13)), ((.41, -.05), (.42, .10)), ((-.08, .55), (.09, .56))):
        stroke(a, b, .035, .03, T.ink)
    north(d, cx, cy, r, T, font, .40, .97)


# One colour per section of the key, in order: used to fill the markers on the map.
SECTIONS = {name: tuple(tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for c in colours.split()) for name, colours in dict(
    plain="a63422 2a5f9c 55761f 7a449c 966010 12736f ab3272 454242",
    hlaalu="995208 23659a 47761f ac3228 7644a0 0c7566 a33a72 514a34",
    redoran="b01c10 1f5e92 6c7410 7e3484 a85a08 10706a a8246a 4a3430",
    telvanni="7444a4 9c5418 327650 b03050 2264a0 7a680a 9c3a94 463e3a",
    indoril="2250a4 a06400 9e2a5a 1f7a62 7442ae 527518 b04424 40496a",
    temple="9c2840 a0600c 30609a 45763a 7a4696 127678 b44a18 4e4646",
    imperial="b01e26 2a4e9a 33753a 966205 7a3696 0e7484 b03478 42444e",
    dres="86581c 34689a 5e7c24 a8302a 70489a 1a7a6e a63c72 40403c",
    ashlander="a82a10 186a80 646a08 74307e 9c5208 10664e a01e5c 3e2a20").items()}


# For keys that need more colours than their theme has: deep and bright ones, since the themes'
# own lie in between. All are dark enough for a pale number.
SPARE = tuple(tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for c in
              "14245c c8188c 123e1e c85400 4c0f1e 1476c4 3e1660 2c8630 4e2c08 d01838 06403f 68727e 8c5cd8 7c7c00".split())


def luminance(c):
    c = [v / 255 for v in c]
    c = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def legible(colour, paper, ratio=4.3):
    """The same hue, darkened until lettering in it reads well on this paper."""
    ground = luminance([v * .92 for v in paper]) + .05
    while ground / (luminance(colour) + .05) < ratio:
        colour = tuple(v * .97 for v in colour)
    return tuple(int(v) for v in colour)


# Every city has a colour of its own, whatever its alignment.
CITY_COLOURS = {name: tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for name, c in {
    "narsis": "8e1f63", "bal foyen": "0f6e4e", "hlerynhul": "6f7410", "othmura": "4650a0", "balmora": "1a6c98",
    "necrom": "5a3c78", "almas thirr": "1f8038", "molag mar": "bc2014", "vivec": "0a56b4",
    "old ebonheart": "7a22aa", "firewatch": "c25a08", "ebonheart": "1a2c66", "caldera": "33561c",
    "port telvannis": "067480", "llothanis": "b8205c", "sadrith mora": "9a6c00",
    "akamora": "561238", "ald'ruhn": "52545c", "anvil": "c8503c", "karthwasten": "9a4e90", "dragonstar": "2a36c4"}.items()}


def city_colour(name):
    """The colour of a city, or for one not listed, a colour unlike any that is, picked by its name."""
    if name.lower() in CITY_COLOURS:
        return CITY_COLOURS[name.lower()]

    def lab(c):
        return cv2.cvtColor(np.float32([[c]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]

    grid = [(r, g, b) for r in range(16, 200, 26) for g in range(16, 150, 26) for b in range(16, 200, 26)]
    grid = [c for c in grid if np.hypot(*lab(c)[1:]) > 28 and 24 < lab(c)[0] < 50]
    taken = [lab(c) for c in CITY_COLOURS.values()]
    grid.sort(key=lambda c: -min(float(np.linalg.norm(lab(c) - t)) for t in taken))
    return grid[int(seeded(name.lower(), "city").integers(60))]


def in_city_colour(theme, name):
    """The theme with a city's own colour for its accents. Paper, ink and ornament stay the alignment's."""
    own = legible(city_colour(name), theme.paper)
    return replace(theme, accent=own, city=own)


def muted(colour, keep):
    """The same hue and lightness with only part of the colour's strength."""
    lab = cv2.cvtColor(np.float32([[colour]]) / 255, cv2.COLOR_RGB2LAB)
    lab[..., 1:] *= keep
    return tuple(int(round(float(v) * 255)) for v in np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0], 0, 1))


def key_colours(theme, count):
    """`count` colours for the parts of a key: the theme's own, then spare ones unlike any before them."""
    def seen(c):                                                 # as the eye has it, and as printed on this paper
        return cv2.cvtColor(np.float32([[legible(c, theme.paper)]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]
    out, spare = list(SECTIONS[theme.name]), list(SPARE)
    while len(out) < count and spare:
        used = [seen(c) for c in out]
        out.append(max(spare, key=lambda c: min(float(np.linalg.norm(seen(c) - u)) for u in used)))
        spare.remove(out[-1])
    return tuple(out)


KEYWORDS = [("hlaalu", "hlaalu"), ("redoran", "redoran"), ("telvanni", "telvanni"), ("indoril", "indoril"),
            ("dres", "dres"), ("temple", "temple"), ("ordinator", "temple"), ("imperial", "imperial"),
            ("empire", "imperial"), ("legion", "imperial"), ("east empire", "imperial"), ("skaal", "nord"),
            ("ashlander", "ashlander"), ("shinathi", "ashlander")]


def theme_for(alignment):
    """Theme named by an Alignment field, taking the first faction mentioned."""
    text = (alignment or "").lower()
    hits = [(text.find(k), v) for k, v in KEYWORDS if k in text]
    return THEMES[min(hits)[1]] if hits else None


# --------------------------------------------------------------------------
# Paper
# --------------------------------------------------------------------------

@dataclass
class Variation:
    """What differs between places that share a theme."""
    tint: np.ndarray
    texture: str
    edge: str
    fold: str
    crease: float           # how hard it was folded
    stains: list
    clouds: float
    cell: float
    grain: float
    burn: float
    rough: float
    tears: int
    fade: float             # bleaching from one side
    fade_from: float
    flip: int
    watermark: float


# Accidents that can befall any map, whoever drew it.
COMMON = ("tide", "damp", "foxing", "grease", "scorch", "blot", "bloom")


def vary(theme, town, seed=None, sheet=None):
    """Choose the variation for a town. All of its sheets match, apart from stains and folds."""
    r = seeded(town, "variation", seed)

    def pick(pool):                                              # the typical choice about half the time
        odds = np.array([1.0] + [1.0 / max(1, len(pool) - 1)] * (len(pool) - 1))
        return str(r.choice(pool, p=odds / odds.sum()))

    kinds = list(theme.stains)
    odds = np.array([theme.stains[k] for k in kinds], float)

    def accidents(r):
        out = [str(k) for k in r.choice(kinds, int(r.integers(2, 6)), p=odds / odds.sum())]
        if "ring" in out:                                        # one cup mark per map, never more
            out = [k for k in out if k != "ring"] + ["ring"]
        return out + [str(k) for k in r.choice(COMMON, int(r.integers(1, 4)), replace=False)]

    stains, folding = accidents(r), None
    if sheet and sheet != town:                                  # each sheet has had its own life
        stains = accidents(seeded(sheet, "accidents", seed))
        folding = seeded(sheet, "folding", seed)
    age = r.uniform(-1, 1)                                       # fresh and pale, or old and brown
    warm = r.uniform(-1, 1)
    tint = 1 + np.array([.060, .066, .072]) * -age + np.array([.012, -.004, -.055]) * warm \
        + np.array([0, -.02, -.075]) * max(age, 0)
    out = Variation(
        tint=np.clip(tint, .8, 1.07), texture=pick(theme.texture), edge=pick(theme.edge),
        fold=str(r.choice(theme.folds)), crease=float(r.uniform(.7, 1.9)), stains=stains,
        clouds=theme.clouds * r.uniform(.6, 2.1), cell=r.uniform(.07, .36), grain=r.uniform(.8, 1.6),
        burn=theme.burn * r.uniform(.45, 1.5), rough=r.uniform(.7, 1.25), tears=int(r.integers(2, 16)),
        fade=float(r.uniform(0, .10)), fade_from=float(r.uniform(0, 2 * math.pi)),
        flip=int(r.integers(0, 2)), watermark=float(r.uniform(-.04, .04)))
    if folding is not None:
        out.fold, out.crease = str(folding.choice(theme.folds)), float(folding.uniform(.7, 1.9))
    return out


def noise(rng, h, w, cell, octaves=4):
    """Smooth fractal noise in -1..1."""
    out, amp, total = np.zeros((h, w), np.float32), 1.0, 0.0
    for _ in range(octaves):
        gh, gw = max(2, int(h / cell) + 2), max(2, int(w / cell) + 2)
        g = rng.uniform(-1, 1, (gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
        cell = max(2, cell / 2)
    return out / total * 1.6


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), max(s, .3))


def smoothstep(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def texture(kind, rng, h, w, xx, yy, u):
    """The surface of the material itself, as a small change in tone."""
    fine = blur(rng.normal(0, 1, (h, w)).astype(np.float32), 0.9) * .028

    def fibres(count, spread, lo, hi, weight, angle=0.0):
        f = np.zeros((h, w), np.float32)
        for _ in range(int(count * h * w / 9000)):
            x, y, a = rng.uniform(0, w), rng.uniform(0, h), angle + rng.normal(0, spread)
            n = rng.uniform(lo, hi) * max(u, .5)
            cv2.line(f, (int(x), int(y)), (int(x + n * math.cos(a)), int(y + n * math.sin(a))),
                     float(rng.uniform(-1, 1)), 1, cv2.LINE_AA)
        return blur(f, .8) * weight

    if kind == "ledger":                                         # smooth, with faint feint ruling
        gap = 46 * u
        rule = np.exp(-((np.mod(yy + 3 * noise(rng, h, w, 500 * u, 2), gap) - gap / 2) / max(1, 1.1 * u)) ** 2)
        return fine * .8 + fibres(.6, .4, 15, 50, .025) - .05 * rule
    if kind == "laid":                                           # mould marks of good rag paper
        laid = np.sin(yy * 2 * math.pi / max(3.2, 6 * u)) * .013
        gap = 170 * u
        chain = np.exp(-((np.mod(xx + 2 * noise(rng, h, w, 400 * u, 2), gap) - gap / 2) / max(1, 1.6 * u)) ** 2)
        return fine * .6 + laid + .028 * chain
    if kind == "weave":                                          # coarse cloth
        p = max(4.5, 9 * u)
        j = noise(rng, h, w, 90 * u, 3) * 1.4
        a, b = np.sin((xx + j) * 2 * math.pi / p), np.sin((yy + j) * 2 * math.pi / p)
        slub = blur(rng.normal(0, 1, (h, 1)).astype(np.float32), 1.2) + blur(rng.normal(0, 1, (1, w)).astype(np.float32), 1.2)
        return fine + .034 * a * b + .02 * np.maximum(a, b) + .03 * slub
    if kind == "papyrus":                                        # strips laid crosswise
        a = cv2.resize(rng.normal(0, 1, (max(2, int(h / (34 * u))), 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        b = cv2.resize(rng.normal(0, 1, (1, max(2, int(w / (40 * u))))).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        return fine + .022 * blur(a, 1.5) + .018 * blur(b, 1.5) + fibres(2.2, .03, 40, 160, .045) \
            + fibres(1.4, .03, 30, 110, .03, math.pi / 2)
    if kind == "fungal":                                         # growth rings and flowing grain
        warp = noise(rng, h, w, 700 * u, 3)
        rings = np.sin((yy * .012 / u + warp * 9 + xx * .002 / u) * 2.2)
        pores = blur((rng.random((h, w)) > .9985).astype(np.float32), 1.6 * max(u, .6))
        return fine + .035 * rings + .02 * np.sin(warp * 42) - .55 * pores
    if kind == "vellum":                                         # clouded skin, almost no grain
        veins = np.abs(noise(rng, h, w, 520 * u, 4))
        return fine * .45 + .03 * noise(rng, h, w, 300 * u, 3) - .035 * np.exp(-(veins / .02) ** 2)
    if kind == "hide":                                           # pores, creases and scars
        pores = blur((rng.random((h, w)) > .994).astype(np.float32), 1.1)
        veins = np.abs(noise(rng, h, w, 230 * u, 5))
        return fine * 1.3 - .25 * pores - .09 * np.exp(-(veins / .025) ** 2) + .05 * noise(rng, h, w, 60 * u, 3)
    return fine + fibres(1, .5, 15, 60, .03)                     # parchment


def folds(kind, rng, h, w, xx, yy, u):
    wob = noise(rng, h, w, 300 * u, 3) * 5 * u
    out = np.zeros((h, w), np.float32)

    def crease(d, k=1.0):
        s = float(rng.choice([-1, 1]))
        d = d * s
        return k * (np.exp(-(d / (3 * u)) ** 2) - .9 * np.exp(-((d - 6 * u) / (5 * u)) ** 2)
                    - .25 * np.exp(-(np.abs(d) / (60 * u))))

    grid = dict(map=((.25, .5, .75), (.5,)), quarters=((.5,), (.5,)), letter=((), (1 / 3, 2 / 3))).get(kind)
    if grid:
        turn = bool(rng.integers(0, 2)) and kind == "letter"
        for f in grid[1 if turn else 0]:
            out += crease(xx - w * (f + rng.normal(0, .006)) + wob)
        for f in grid[0 if turn else 1]:
            out += crease(yy - h * (f + rng.normal(0, .006)) + wob)
    elif kind == "roll":                                         # kept rolled: soft bands across
        turns = rng.uniform(5, 9)
        phase = xx / w * turns * 2 * math.pi + rng.uniform(0, 6)
        out += .55 * np.sin(phase) * (.4 + .6 * np.abs(xx / w - .5) * 2)
        for f in rng.uniform(.05, .95, 3):
            out += crease(xx - w * f + wob, .45)
    elif kind == "crumple":                                      # screwed up and flattened again
        for _ in range(int(rng.integers(9, 16))):
            a, px, py = rng.uniform(0, math.pi), rng.uniform(0, w), rng.uniform(0, h)
            across = (xx - px) * math.sin(a) - (yy - py) * math.cos(a)
            along = (xx - px) * math.cos(a) + (yy - py) * math.sin(a)
            reach = rng.uniform(.12, .4) * w
            out += crease(across + wob * 2.5, .6) * np.exp(-(along / reach) ** 4)
    return out * .07 * (.75 + .5 * noise(rng, h, w, 180 * u, 3))


def stain(kind, rgb, rng, u, margin, theme, avoid=(), header=None):
    """Add one mark. Strengths stay low enough to read through."""
    h, w = rgb.shape[:2]
    size = max(h, w)
    cx, cy = rng.uniform(.04, .96) * w, rng.uniform(.04, .96) * h
    if kind in ("blot", "scorch", "rust", "soot", "mud"):        # dark marks stay off the lettering
        clear = .05 * size
        for _ in range(40):
            if not any(x - clear < cx < x + a + clear and y - clear < cy < y + b + clear for x, y, a, b in avoid):
                break
            cx, cy = rng.uniform(.03, .97) * w, rng.uniform(.03, .97) * h

    def window(r):
        x0, x1 = int(max(0, cx - r)), int(min(w, cx + r))
        y0, y1 = int(max(0, cy - r)), int(min(h, cy + r))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return (slice(y0, y1), slice(x0, x1)), xx - cx, yy - cy

    def tint(box, a, colour, strength):
        """Multiply towards a colour where a is 1."""
        c = np.array(colour, np.float32)
        rgb[box] *= 1 - np.clip(a, 0, 1)[..., None] * strength * (1 - c)

    if kind == "damp":                                           # wet once along one side or corner
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, 2 * math.pi)
        reach = rng.uniform(.10, .26)
        far = .5 * (abs(math.cos(a)) * w + abs(math.sin(a)) * h)
        dist = far - ((xx - w / 2) * math.cos(a) + (yy - h / 2) * math.sin(a))    # 0 at that edge
        q = dist / size + .06 * noise(rng, h, w, .16 * size, 4) - reach
        box = (slice(0, h), slice(0, w))
        tint(box, (q < 0) * (.35 + .65 * smoothstep(q, -reach * .8, 0)), (.42, .25, .05), .09)
        for k, back in ((.09, 0), (.05, .018), (.03, .04)):      # it dried in stages
            tint(box, np.exp(-((q + back) / .0016) ** 2), (.35, .18, 0), k)
    elif kind in ("tide", "potion", "bloom", "grease", "mould", "mud"):
        r = rng.uniform(.04, .17) * size
        box, dx, dy = window(r * 1.6)
        n = noise(rng, *dx.shape, r * .8, 4)
        q = np.hypot(dx, dy * rng.uniform(.8, 1.25)) / r + n * .24
        rim, body = np.exp(-((q - 1) / .02) ** 2), (q < 1) * smoothstep(q, .1, 1)
        if kind == "tide":
            tint(box, body * .5 + rim, (.42, .2, 0), .08)
        elif kind == "potion":
            c = [(.35, .75, .45), (.55, .35, .8), (.75, .45, .2)][rng.integers(3)]
            tint(box, (q < 1) * .55 + rim * .9, c, .15)
        elif kind == "bloom":
            rgb[box] += ((q < 1) * smoothstep(q, .3, 1) * .045 + rim * -.05)[..., None]
        elif kind == "grease":
            tint(box, 1 - smoothstep(q, .6, 1.05), (.62, .45, .18), .15)
        elif kind == "mould":
            tint(box, (1 - smoothstep(q, .5, 1.1)) * smoothstep(noise(rng, *dx.shape, 18 * u, 3), -.1, .6),
                 (.42, .5, .4), .15)
        else:
            tint(box, (1 - smoothstep(q, .7, 1.02)) * (.55 + .45 * smoothstep(noise(rng, *dx.shape, 30 * u, 4), -.3, .4)),
                 (.45, .33, .2), .19)
    elif kind == "ring":                                         # the foot of a cup
        r = rng.uniform(.044, .068) * size
        x, y, a, b = header or (-9 * size, 0, 0, 0)
        for _ in range(300):                                     # put down near an edge, and never on the title
            far, along = rng.uniform(.35, 1.45) * r, rng.uniform(0, 2 * (w + h))
            if along < 2 * w:
                cx, cy = along % w, far if along < w else h - far
            else:
                cx, cy = far if along < 2 * w + h else w - far, (along - 2 * w) % h
            if math.hypot(max(x - cx, 0, cx - x - a), max(y - cy, 0, cy - y - b)) > r * 1.12 + 12 * u:
                break
        else:
            return
        box, dx, dy = window(r * 1.25)
        q, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        gap = smoothstep(np.cos(a - rng.uniform(0, 6)) + .3 * noise(rng, *dx.shape, r, 3), -.95, -.1)
        line = np.exp(-((q - r) / (6.5 * u)) ** 2) + .45 * np.exp(-((q - r * .94) / (4.5 * u)) ** 2)
        tint(box, line * gap + .1 * (q < r), (.5, .2, .2) if rng.random() < .6 else (.5, .33, .15), .28)
    elif kind in ("blot", "rust", "foxing", "spores", "salt"):
        spread = rng.uniform(.03, .09) * size * (1.7 if kind in ("foxing", "salt") else 1)
        box, dx, dy = window(spread * 1.8)
        a = np.zeros(dx.shape, np.float32)
        count = dict(blot=14, rust=26, foxing=60, spores=170, salt=220)[kind]
        top = dict(blot=13, rust=8, foxing=6, spores=4.5, salt=4)[kind] * u
        oy, ox = box[0].start, box[1].start
        for i in range(count):
            t, k = rng.uniform(0, 2 * math.pi), abs(rng.normal(0, .55)) * spread
            size_i = top * (rng.uniform(.8, 1.4) if i == 0 else rng.uniform(.12, .75) ** 1.4)
            x, y = cx + k * math.cos(t) - ox, cy + k * math.sin(t) - oy
            cv2.circle(a, (int(x), int(y)), max(1, int(round(size_i))), float(rng.uniform(.5, 1)), -1, cv2.LINE_AA)
        a = blur(a, dict(blot=.7, rust=1.2, foxing=2.2, spores=.8, salt=1.0)[kind] * max(u, .5))
        if kind == "salt":
            haze = np.exp(-(np.hypot(dx, dy) / spread) ** 2) * .05
            rgb[box] += (a * .10 + haze)[..., None]
        elif kind == "spores":
            haze = np.exp(-(np.hypot(dx, dy) / (spread * .8)) ** 2)
            tint(box, haze, [c / 255 for c in theme.second], .11)
            tint(box, a, [c / 255 * .8 for c in theme.second], .38)
        else:
            tint(box, a, dict(blot=[c / 255 for c in theme.ink], rust=(.48, .14, .05), foxing=(.62, .4, .18))[kind],
                 dict(blot=.42, rust=.32, foxing=.25)[kind])
    elif kind in ("ash", "soot"):                                # a hand's smear
        r = rng.uniform(.06, .13) * size
        box, dx, dy = window(r * 1.5)
        t = rng.uniform(0, math.pi)
        p, q = dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)
        shape = np.exp(-(p / r) ** 2 - (q / (r * .32)) ** 2)
        streak = cv2.GaussianBlur(noise(rng, *dx.shape, 26 * u, 3), (0, 0), 2)
        tint(box, shape * smoothstep(streak, -.5, .6), (.3, .28, .28), .20 if kind == "soot" else .15)
    elif kind == "scorch":                                       # a spark, or a candle held too near
        r = rng.uniform(.008, .018) * size
        box, dx, dy = window(r * 4)
        q = np.hypot(dx, dy) / r + .3 * noise(rng, *dx.shape, r, 3)
        tint(box, np.exp(-np.clip(q - .3, 0, None) * 1.3), (.3, .13, .03), .36)


# --------------------------------------------------------------------------
# Wax seals, which only a metropolis has. Every alignment presses its own shape and rim
# into the wax, and hangs its own material from it (or nothing).
# --------------------------------------------------------------------------

@dataclass
class Seal:
    wax: tuple
    tail: tuple             # main colour of whatever hangs from it
    trim: tuple             # and its second colour
    shape: str              # outline of the die
    rim: str                # what runs round the edge of the impression
    hang: str               # ribbons, cords, straps...
    below: float            # how far everything reaches under the centre, in radii
    ragged: float = 1.0     # how untidily the wax has spread
    device: float = 1.0     # size of the alignment's device


SEALS = dict(
    hlaalu=Seal((172, 104, 18), (84, 104, 50), (52, 66, 30), "round", "milled", "swallowtails", 1.66),
    imperial=Seal((160, 20, 26), (46, 56, 104), (196, 160, 82), "round", "beaded", "guards", 1.74, .55, .94),
    indoril=Seal((30, 66, 142), (178, 132, 48), (238, 212, 140), "oval", "rays", "stole", 1.86, .6, .92),
    temple=Seal((118, 28, 46), (166, 106, 36), (96, 54, 18), "trefoil", "rope", "tassels", 1.86, .7, .86),
    redoran=Seal((150, 28, 16), (104, 66, 42), (58, 34, 22), "shield", "riveted", "strap", 1.70, .8, .78),
    telvanni=Seal((98, 60, 134), (124, 74, 36), (80, 48, 24), "round", "ripples", "none", 1.42, 2.6, .98),
    dres=Seal((74, 82, 58), (158, 130, 84), (92, 70, 40), "square", "notched", "twine", 1.52, 1.0, .88),
    ashlander=Seal((140, 48, 18), (92, 58, 34), (226, 212, 180), "lump", "thumbed", "thongs", 1.80, 2.0, 1.0),
    plain=Seal((142, 36, 26), (214, 196, 156), (120, 98, 66), "round", "plain", "tongue", 1.62, 1.3, .92),
)


SHAPES, RIMS, HANGINGS = {}, {}, {}                              # more of each, added by other modules


def seal_outline(shape):
    """The die's outline in seal radii, centred on (0, 0)."""
    a = np.linspace(0, 2 * math.pi, 181)[:-1]
    if shape in SHAPES:
        return SHAPES[shape](a)
    if shape == "oval":
        return np.stack([.64 * np.cos(a), .82 * np.sin(a)], 1)
    if shape == "square":
        p = 5.0
        q = .69 / (np.abs(np.cos(a)) ** p + np.abs(np.sin(a)) ** p) ** (1 / p)
        turn = .07
        return np.stack([q * np.cos(a + turn), q * np.sin(a + turn)], 1)
    if shape == "shield":
        pts = [(-.66, -.70), (0, -.80), (.66, -.70), (.72, -.10), (.50, .46), (0, .86), (-.50, .46), (-.72, -.10)]
        return np.array(pts)
    if shape == "lump":
        q = .73 + .035 * np.sin(2 * a + .6) + .03 * np.sin(3 * a + 2) + .015 * np.sin(5 * a)
        return np.stack([q * np.cos(a), q * np.sin(a)], 1)
    return np.stack([.75 * np.cos(a), .75 * np.sin(a)], 1)


class Hanging:
    """The things that hang from a seal, modelled as lit relief rather than drawn flat.

    Positions are in seal radii from the seal's centre. Pieces are laid one over another,
    and each casts a small shadow on what is already there.
    """

    def __init__(self, r, n, tall, k, rng):
        self.R, self.o, self.rng = r * k, n * k, rng
        self.h, self.w = tall * k, 2 * n * k
        self.rgb = np.zeros((self.h, self.w, 3), np.float32)
        self.a = np.zeros((self.h, self.w), np.float32)

    # -- plumbing ---------------------------------------------------------

    def crop(self, x0, y0, x1, y1, pad=.06):
        """A window of the canvas: its slices and the coordinates of its pixels."""
        lo = lambda v, top: int(min(max(0, (v - pad) * self.R + self.o), top - 2))
        hi = lambda v, top: int(max(2, min(top, (v + pad) * self.R + self.o + 1)))
        ax, ay = lo(x0, self.w), lo(y0, self.h)
        box = (slice(ay, max(ay + 2, hi(y1, self.h))), slice(ax, max(ax + 2, hi(x1, self.w))))
        yy, xx = np.mgrid[box].astype(np.float32)
        return box, (xx - self.o) / self.R, (yy - self.o) / self.R

    def swept(self, pts, reach):
        """Coordinates along and across a curve, for the pixels within `reach` of it."""
        p = np.asarray(pts, np.float32)
        box, x, y = self.crop(p[:, 0].min() - reach, p[:, 1].min() - reach, p[:, 0].max() + reach, p[:, 1].max() + reach)
        best = np.full(x.shape, 1e9, np.float32)
        s, d, run = np.zeros_like(x), np.zeros_like(x), 0.0
        for i, (a, b) in enumerate(zip(p, p[1:])):
            step = float(np.hypot(*(b - a)))
            ux, uy = (b - a) / step
            t = (x - a[0]) * ux + (y - a[1]) * uy
            c = np.clip(t, None if i == 0 else 0, None if i == len(p) - 2 else step)
            side = (x - a[0]) * uy - (y - a[1]) * ux
            dist = np.hypot(t - c, side)
            near = dist < best
            best = np.where(near, dist, best)
            s, d = np.where(near, run + c, s), np.where(near, np.copysign(np.hypot(t - c, side), side), d)
            run += step
        return box, s, d, run

    def cover(self, inside):
        """Antialiased coverage from a distance inside the edge."""
        return np.clip(inside * self.R + .5, 0, 1)

    def lit(self, colour, height, gloss=.15, power=30, base=.40):
        """Light a relief (in radii) from the upper left, like the wax."""
        gy, gx = np.gradient(height * self.R)
        norm = np.sqrt(gx ** 2 + gy ** 2 + 1)
        diffuse = np.clip((gx * .50 + gy * .62 + .61) / norm, 0, 1)
        shine = np.clip((gx * .28 + gy * .35 + .895) / norm, 0, 1) ** power
        return colour * (base + 1.0 * diffuse[..., None]) + (gloss * shine)[..., None] * (colour * .5 + .5)

    def put(self, box, alpha, rgb, lift=.02):
        """Lay one piece over the rest, with its shadow."""
        g = int(lift * 5 * self.R) + 2
        sy, sx = box
        big = (slice(max(0, sy.start - g), min(self.h, sy.stop + g)), slice(max(0, sx.start - g), min(self.w, sx.stop + g)))
        cast = np.zeros((big[0].stop - big[0].start, big[1].stop - big[1].start), np.float32)
        off = int(lift * .8 * self.R)
        yy, xx = sy.start - big[0].start + off, sx.start - big[1].start + off
        part = cast[yy:yy + alpha.shape[0], xx:xx + alpha.shape[1]]
        part[:] = alpha[:part.shape[0], :part.shape[1]]
        self.rgb[big] *= (1 - .55 * blur(cast, max(.8, lift * self.R)))[..., None]
        a, under = alpha[..., None], self.a[box][..., None]
        total = a + under * (1 - a)
        self.rgb[box] = (np.clip(rgb, 0, 1) * a + self.rgb[box] * under * (1 - a)) / np.maximum(total, 1e-4)
        self.a[box] = total[..., 0]

    def grain(self, shape, scale, octaves=3):
        return noise(self.rng, shape[0], shape[1], max(1.5, scale * self.R), octaves)

    def streaks(self, across, along, fine, long):
        """Noise drawn out into fibres: looked up by position across and along."""
        table = blur(np.pad(self.rng.normal(0, 1, (256, 256)), 8, "wrap").astype(np.float32), .8)[8:-8, 8:-8]
        table /= table.std()
        return cv2.remap(table, (across / fine % 255).astype(np.float32), (along / long % 255).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    # -- cloth, leather and parchment -------------------------------------

    def band(self, pts, half, cut, colour, kind="silk", paint=None, folds=1.0, notch=.3, lift=.03):
        """A flat strip along a curve. `paint(colour, height, u, v, s, d)` adds decoration."""
        rng = self.rng
        box, s, d, L = self.swept(pts, half * 1.6)
        wide = half * (1 + .05 * np.sin(s * 5 + rng.uniform(0, 6)) * folds)
        v = d / wide
        end = dict(swallow=L - notch * (1 - np.abs(v)), point=L - notch * np.abs(v)).get(cut, L + 0 * v)
        ragged = dict(silk=.0035, leather=.003, parchment=.020)[kind]
        rows = np.interp(np.clip(v, -1.2, 1.2), np.linspace(-1.2, 1.2, 90),
                         blur(rng.normal(0, 1, (1, 90)).astype(np.float32), .7)[0] * ragged)
        if kind == "parchment":
            rows += .035 * np.sin(v * 3.1 + 1) + .018 * np.sin(v * 7.3)
        sides = self.streaks(s, 0 * s, .05, 1) * dict(silk=.0015, leather=.0025, parchment=.003)[kind]
        inside = np.minimum(wide - np.abs(d) + sides, end + rows - s)
        alpha = self.cover(inside)

        # Cloth ripples as it hangs: soft diagonal waves, deeper lower down.
        a, b, c = rng.uniform(0, 2 * math.pi, 3)
        slack = folds * smoothstep(s, .4, L)
        height = slack * (.052 * np.sin(s * 8.5 + v * 1.0 + a) + .022 * np.sin(s * 14 - v * 1.7 + b)
                          + .045 * np.sin(v * 2.5 + s * 2.6 + c))
        rgb = np.ones(s.shape + (3,), np.float32) * np.array(colour, np.float32) / 255
        if kind == "silk":
            height += .0006 * np.sin(s * 2 * math.pi / .017) + .0007 * self.streaks(d, s, .008, .5)
            height -= .012 * np.exp(-np.clip(inside, -.01, None) / .012)                               # rolled selvedge
            rgb *= (1 + .05 * self.streaks(d, s, .009, .8) + .05 * self.grain(s.shape, .25))[..., None]
        elif kind == "leather":
            height += .035 * np.sqrt(np.clip(inside / .05, 0, 1))
            height += .0045 * self.grain(s.shape, .035, 3) + .006 * self.grain(s.shape, .16, 2)
            wear = .5 + .5 * self.grain(s.shape, .30, 3)
            rgb *= (.80 + .34 * wear - .30 * np.exp(-np.clip(inside, 0, None) / .035))[..., None]
        else:
            height += .0010 * self.grain(s.shape, .05, 3) + .05 * np.clip(np.abs(v) - .6, 0, 1) ** 2
            rgb *= (1 + .07 * self.grain(s.shape, .14, 4) + .03 * self.streaks(d, s, .012, .12)
                    - .30 * np.exp(-np.clip(inside, 0, None) / .022))[..., None]
        if paint:
            rgb, height = paint(rgb, height, s / L, v, s, d)
        look = dict(silk=(.12, 14, .16), leather=(.20, 16, .34), parchment=(.04, 10, .44))[kind]
        out = self.lit(rgb, height, *look)
        if kind == "silk":
            # Satin catches the light in a broad soft band wherever it turns towards it.
            gy, _ = np.gradient(blur(height, .02 * self.R) * self.R)
            out += (.34 * np.exp(-((gy - .24) / .13) ** 2) * slack)[..., None] * (rgb * .80 + .20)
        self.put(box, alpha, out, lift)

    def cord(self, pts, thick, colour, second, fuzz=0.0, shine=.18, lift=.03):
        """A cord of twisted plies, each made of fine fibres."""
        box, s, d, L = self.swept(pts, thick * 1.8)
        e = np.clip(d / thick, -1, 1)
        turn = s / (thick * 3.1) * math.pi + np.arcsin(e) * .95
        ply = np.abs(np.sin(turn))
        inside = np.minimum(thick * (.86 + .14 * np.abs(np.sin(s / (thick * 3.1) * math.pi + 1.45 * np.sign(d)))) - np.abs(d),
                            np.minimum(L - s, s + .02))
        height = thick * (.75 * np.sqrt(np.clip(1 - e ** 2, 0, 1)) + .55 * np.sqrt(ply))
        fibre = self.streaks(turn * thick, s + d * 1.4, .010, .30)
        height += thick * .05 * fibre
        which = (np.floor(turn / math.pi) % 2)[..., None]
        rgb = (np.array(colour, np.float32) * (1 - which) + (np.array(colour, np.float32) * .62 + np.array(second, np.float32) * .38) * which) / 255
        rgb = rgb * (1 + .13 * fibre + .08 * self.streaks(turn, s, .3, .2))[..., None] * (.42 + .58 * np.sqrt(ply))[..., None]
        self.put(box, self.cover(inside), self.lit(rgb, height, shine, 14, .36), lift)
        if fuzz:                                                 # loose hairs standing off it
            p, hairs = np.asarray(pts, np.float32), []
            for _ in range(int(fuzz * 60 * L)):
                i = self.rng.integers(1, len(p) - 1)
                along = (p[i + 1] - p[i - 1]) / max(1e-6, float(np.hypot(*(p[i + 1] - p[i - 1]))))
                side = self.rng.choice([-1, 1]) * np.array([along[1], -along[0]])
                a, reach = p[i] + side * thick * .8, self.rng.uniform(.03, .09)
                mid = a + along * reach * .6 + side * reach * .22
                hairs.append(([a, mid, mid + along * reach * .4 + side * reach * self.rng.uniform(-.1, .3)],
                              np.array(colour) * self.rng.uniform(.75, 1.2)))
            self.threads(hairs, .0045, lift=.004)

    def threads(self, strands, width, lift=.02):
        """Many single threads: a list of (points, colour or a colour for each point)."""
        everything = np.concatenate([np.asarray(p, np.float32) for p, _ in strands])
        box, x, _ = self.crop(*everything.min(0), *everything.max(0))
        layer = np.zeros(x.shape + (3,), np.uint8)
        layer[:] = np.uint8(np.clip(np.mean([np.mean(np.atleast_2d(c), 0) for _, c in strands], 0), 0, 255))
        mask = np.zeros(x.shape, np.uint8)
        corner = np.array([box[1].start, box[0].start]) - self.o
        w = max(1, round(width * self.R))
        for p, c in strands:
            q = np.int32(np.round((np.asarray(p, np.float32) * self.R - corner) * 16))
            c = np.broadcast_to(np.atleast_2d(np.asarray(c, np.float32)), (len(q), 3))
            for i in range(len(q) - 1):
                a, b = tuple(int(v) for v in q[i]), tuple(int(v) for v in q[i + 1])
                cv2.line(layer, a, b, tuple(float(min(255, max(0, v))) for v in (c[i] + c[i + 1]) / 2), w, cv2.LINE_AA, 4)
                cv2.line(mask, a, b, 255, w, cv2.LINE_AA, 4)
        self.put(box, mask.astype(np.float32) / 255, layer.astype(np.float32) / 255, lift)

    def skirt(self, x, y, lean, top, foot, long, colour, second, count, width=.011):
        """A bundle of threads hanging from a point, lit as one round body."""
        rng, strands = self.rng, []
        order = np.concatenate([rng.uniform(-1, 1, count // 2) * 1.0, rng.uniform(-.93, .93, count - count // 2)])
        for i, v in enumerate(order):
            reach = long * (1 - .05 * v * v + rng.normal(0, .022))
            t = np.linspace(0, 1, 12)
            bow = rng.normal(0, .012)
            spread = top + (foot - top) * t ** .75
            px = x + lean * t * long + v * spread + bow * np.sin(t * 4 + rng.uniform(0, 6)) * t + rng.normal(0, .008) * t
            depth = .30 + .70 * i / count                        # the ones underneath are in shade
            body = np.clip(.52 + .50 * math.sqrt(max(0, 1 - v * v)) - .34 * v, .25, 1.3)
            along = .62 + .45 * np.exp(-((t - .30 - .06 * v) / .20) ** 2) + .16 * t
            base = np.array(colour if rng.random() < .74 else second, np.float32) * rng.uniform(.82, 1.18)
            strands.append((np.stack([px, y + reach * t], 1), base * (depth * body * along * 1.25)[:, None]))
        self.threads(strands, width)

    # -- small hard things -------------------------------------------------

    def dome(self, x, y, w, h, colour, gloss=.8, power=60, veins=None, metal=False, lift=.025):
        """A bead or a stud."""
        box, px, py = self.crop(x - w, y - h, x + w, y + h)
        q = np.hypot((px - x) / w, (py - y) / h)
        height = min(w, h) * np.sqrt(np.clip(1 - q ** 2, 0, 1)) * (.55 if metal else .9)
        rgb = np.ones(px.shape + (3,), np.float32) * np.array(colour, np.float32) / 255
        rgb *= (1 + .10 * self.grain(px.shape, .05, 3))[..., None]
        if veins:
            crack = np.exp(-(self.grain(px.shape, .05, 3) / .10) ** 2)[..., None]
            rgb = rgb * (1 - .7 * crack) + np.array(veins, np.float32) / 255 * .7 * crack
        if metal:                                                # reflects sky above and dark below
            up = -(py - y) / h * .8 - (px - x) / w * .4
            rgb *= (.62 + .55 * smoothstep(up, -.5, .7) - .35 * np.exp(-((up + .15) / .16) ** 2))[..., None]
        out = self.lit(rgb, height, gloss, power, .26)
        out *= (1 - .45 * smoothstep(q, .72, 1.0))[..., None]
        self.put(box, self.cover((1 - q) * min(w, h)), out, lift)

    def gem(self, x, y, w, h, colour):
        """A rough crystal with flat faces."""
        box, px, py = self.crop(x - w, y - h, x + w, y + h)
        u, v = (px - x) / w, (py - y) / h
        t = self.rng.uniform(-.35, .35)
        u, v = u * math.cos(t) - v * math.sin(t), u * math.sin(t) + v * math.cos(t)
        faces = [(math.cos(a), math.sin(a), b) for a, b in zip(np.arange(6) * math.pi / 3 + .4, self.rng.uniform(.72, .95, 6))]
        inside = np.min([b - (u * i + v * j) for i, j, b in faces], 0)
        height = np.minimum(np.min([1.25 * (b - (u * i + v * j)) for i, j, b in faces], 0), .62 + .10 * u - .14 * v) * min(w, h)
        rgb = np.ones(px.shape + (3,), np.float32) * np.array(colour, np.float32) / 255 * (1 + .10 * self.grain(px.shape, .05, 3))[..., None]
        self.put(box, self.cover(inside * min(w, h)), self.lit(rgb, height, .75, 30, .34), .02)

    def stitches(self, pts, colour, long=.055, gap=.030, thick=.013):
        """A row of waxed thread sewn along a curve."""
        p = np.asarray(pts, np.float32)
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        at = lambda q: np.array([np.interp(q, run, p[:, 0]), np.interp(q, run, p[:, 1])])
        q = gap
        while q + long < run[-1]:
            a, b = at(q), at(q + long)
            for hole in (a, b):                                  # the awl's holes pull the leather in
                box, x, y = self.crop(*(hole - .02), *(hole + .02), pad=.01)
                pit = np.exp(-(np.hypot(x - hole[0], y - hole[1]) / .014) ** 2)
                self.rgb[box] *= (1 - .75 * pit)[..., None]
            self.cord([a, (a + b) / 2, b], thick, colour, colour, shine=.12, lift=.007)
            q += long + gap


def hang_from_seal(hang, s):
    """Whatever hangs from this alignment's seal."""
    if s.hang in HANGINGS:
        return HANGINGS[s.hang](hang, s)
    rng, main, trim = hang.rng, s.tail, s.trim
    shade = lambda c, k: tuple(min(255, v * k) for v in c)

    def fall(x, lean, long, sway=.03, start=.25, n=26):
        """The line something follows as it hangs."""
        t = np.linspace(0, 1, n)
        return np.stack([x + math.sin(lean) * long * t + sway * np.sin(t * 4.2 + x * 5), start + (math.cos(lean) * long - start) * t], 1)

    if s.hang == "swallowtails":
        def edge(rgb, height, u, v, along, d):                   # a woven stripe near each edge
            on = np.exp(-((np.abs(v) - .74) / .055) ** 4)[..., None]
            height = height + .006 * on[..., 0] * (1 + .5 * np.sin(along * 2 * math.pi / .030))
            return rgb * (1 - on) + np.array(trim, np.float32) / 255 * on, height
        for side, k in ((-1, .92), (1, 1.05)):
            hang.band(fall(side * .16, side * .28, 1.60 + .06 * side, .03 * side), .265, "swallow", shade(main, k), "silk", edge, 1.0, .24)
    elif s.hang == "guards":                                     # three stiff ribbons with bullion fringes
        def stripes(rgb, height, u, v, along, d):
            gold = np.array(trim, np.float32) / 255
            for at, w in ((0, .26), (.86, .075)):
                on = np.clip((w - np.abs(np.abs(v) - at)) / .03 + .5, 0, 1)[..., None]
                cord = .5 + .5 * np.sin((along + (np.abs(d) if at else d) * .9) * 2 * math.pi / .030)
                rgb = rgb * (1 - on) + gold * (.72 + .50 * cord)[..., None] * on
                height = height + on[..., 0] * (.008 + .008 * cord)
            return rgb, height
        for x, lean, long, k in ((-.30, -.20, 1.44, .92), (.30, .20, 1.44, .96), (0, 0, 1.58, 1.05)):
            line = fall(x, lean, long, .012)
            tip, way = line[-1], line[-1] - line[-2]
            slope = way[0] / way[1]
            strands = []
            for i, v in enumerate(np.linspace(-.97, .97, 34)):
                t = np.linspace(0, 1, 7)
                a = tip + np.array([v * .195, -v * .195 * slope - .015])
                down = .135 + rng.normal(0, .006)
                bright = (.75 + .35 * np.sin(t * 40 + i)) * rng.uniform(.75, 1.2) * (.8 + .35 * math.cos(i * 1.4))
                strands.append((np.stack([a[0] + slope * down * t + .010 * np.sin(t * 3 + i * 2) * t, a[1] + down * t], 1),
                                np.array(trim, np.float32) * bright[:, None]))
            hang.threads(strands, .013)
            hang.band(line, .200, "straight", shade(main, k), "silk", stripes, .55)
    elif s.hang == "stole":                                      # one broad embroidered band, like a priest's
        def sewn(rgb, height, u, v, along, d):
            thread = np.array(trim, np.float32) / 255
            on = np.zeros_like(u)
            for at, w in ((.86, .055), (.68, .022)):
                on = np.maximum(on, np.clip((w - np.abs(np.abs(v) - at)) / .025 + .5, 0, 1) * (u < .985))
            for at, w in ((.715, .010), (.770, .020), (.825, .010)):
                on = np.maximum(on, np.clip((w - np.abs(u - at)) / .006 + .5, 0, 1) * (np.abs(v) < .86))
            for at in (-.40, 0, .40):
                on = np.maximum(on, np.clip((1 - np.abs(v - at) / .155 - np.abs(u - .655) / .040) * 5 + .5, 0, 1))
            satin = .5 + .5 * np.sin((along * .8 + d) * 2 * math.pi / .022)
            rgb = rgb * (1 - on[..., None]) + thread * (.70 + .55 * satin)[..., None] * on[..., None]
            return rgb, height + on * (.012 + .005 * satin)
        hang.band(fall(0, .03, 1.80, .02), .39, "point", main, "silk", sewn, .85, .16)
    elif s.hang == "tassels":                                    # two silk cords, knotted and tasselled
        for x, long, sway in ((-.40, 1.22, -.09), (.36, 1.08, .10)):
            t = np.linspace(0, 1, 40)
            line = np.stack([x * (.45 + .55 * t) + sway * np.sin(t * math.pi), .25 + (long - .25) * t], 1)
            hang.cord(line, .052, main, trim, shine=.30)
            lean = float(line[-1][0] - line[-4][0]) * .8
            hang.skirt(x, long + .12, lean, .070, .175, .60, main, trim, 330)
            # The head: threads drawn over a ball and bound under it.
            w, h = .112, .125
            box, px, py = hang.crop(x - w, long - .03, x + w, long + h * 2)
            ex, ey = (px - x) / w, (py - long - h * .8) / h
            q = np.hypot(ex, ey)
            fan = ex / np.sqrt(np.clip(1 - ey ** 2, .06, 1))
            lines = hang.streaks(fan, ey, .045, 1.4)
            height = w * np.sqrt(np.clip(1 - q ** 2, 0, 1)) + .004 * lines
            rgb = np.array(main, np.float32) / 255 * (1 + .20 * lines)[..., None]
            hang.put(box, hang.cover((1 - q) * w), hang.lit(rgb, height, .30, 12, .32), .03)
            for i in range(5):                                   # the binding
                y = long + .175 + i * .019
                bow = np.linspace(-1, 1, 11)
                hang.cord(np.stack([x + bow * (.080 + .002 * i), y + .016 * (1 - bow ** 2)], 1), .0125, shade(trim, 1.5), main, shine=.35, lift=.006)
            hang.cord(np.stack([x + np.linspace(-.062, .062, 9), long + .005 + .02 * (1 - np.linspace(-1, 1, 9) ** 2)], 1), .024, main, trim, shine=.3, lift=.012)
    elif s.hang == "strap":                                      # a leather strap, stitched and studded
        line = fall(0, -.05, 1.64, .012)
        def worn(rgb, height, u, v, along, d):
            groove = np.exp(-((np.abs(v) - .90) / .025) ** 2) + np.exp(-((np.abs(v) - .52) / .022) ** 2)
            return rgb * (1 - .38 * groove)[..., None], height - .010 * groove
        hang.band(line, .33, "straight", shade(main, 1.05), "leather", worn, .22)
        for side in (-1, 1):
            hang.stitches(line[8:] * [1, .965] + [side * .235, 0], (214, 188, 146))
        for y in (1.22, 1.46):
            x = float(np.interp(y, line[:, 1], line[:, 0]))
            hang.dome(x, y, .098, .098, (74, 58, 40), .3, 20, metal=True, lift=.02)
            hang.dome(x - .004, y - .005, .076, .076, (176, 148, 104), 1.0, 46, metal=True, lift=.008)
    elif s.hang == "twine":                                      # hemp wound across the back, ends left loose
        q = np.linspace(0, 1, 40)
        for x0, y0, x1, y1 in ((-1.14, -.34, 1.10, .40), (-1.08, .44, 1.15, -.30)):
            line = np.stack([x0 + (x1 - x0) * q, y0 + (y1 - y0) * q + .02 * np.sin(q * 9)], 1)
            for tip, way in ((line[0], line[0] - line[2]), (line[-1], line[-1] - line[-3])):
                fray(hang, tip, way, main, trim, 26, .12)
            hang.cord(line, .046, main, trim, 1.0, .08)
        for x, long, sway in ((-.30, 1.32, -.09), (.05, 1.14, .06), (.34, 1.38, .10)):
            line = np.stack([x * (.55 + .45 * q) + sway * np.sin(q * math.pi), .25 + (long - .25) * q], 1)
            fray(hang, line[-1], line[-1] - line[-4], main, trim, 60, .17)
            hang.cord(line, .046, main, trim, 1.2, .08)
    elif s.hang == "thongs":                                     # hide laces with bone, turquoise and a feather
        q = np.linspace(0, 1, 40)
        for i, (x, long, sway) in enumerate(((-.46, 1.30, -.08), (-.06, 1.44, .05), (.40, 1.22, .10))):
            line = np.stack([x * (.55 + .45 * q) + sway * np.sin(q * math.pi), .25 + (long - .25) * q], 1)
            if i == 1:
                feather(hang, line[-1] + [0, -.02], .52)
            hang.band(line, .030, "straight", shade(main, 1.1), "leather", None, .1)
            for j, (y, kind) in enumerate(((long - .36, "bone"), (long - .22, "stone"), (long - .08, "bone"))):
                bx = float(np.interp(y, line[:, 1], line[:, 0]))
                if kind == "stone":
                    hang.dome(bx, y, .078, .066, (52, 138, 134), .75, 60, (58, 40, 26))
                elif i != 2 or j:
                    hang.dome(bx, y, .070 + .012 * (j == 2), .064 + .030 * (j == 2), trim, .45, 34, (150, 118, 78))
    elif s.hang == "tongue":                                     # a strip of the parchment itself
        def writing(rgb, height, u, v, along, d):
            ink = np.zeros_like(u)
            for i in range(6):
                a, b, c = rng.uniform(0, 6, 3)
                line = .545 + i * .066
                wave = (.0085 * np.sin(v * 47 + a + 1.6 * np.sin(v * 11 + b)) * (.55 + .45 * np.sin(v * 17 + b))
                        - .013 * np.clip(np.sin(v * 13 + c), .75, 1) + .004 * v)
                pen = .0040 + .0030 * np.abs(np.sin(v * 47 + a + .8))
                gap = np.clip(3 * np.abs(np.sin(v * 4.1 + c)) - .3, 0, 1) * (np.abs(v + .06 * (i == 5)) < (.72 if i < 5 else .40))
                ink = np.maximum(ink, np.clip((pen - np.abs(u - line - wave)) / .003 + .5, 0, 1) * gap)
            ink = ink * (.72 + .2 * hang.grain(u.shape, .05, 2))
            return rgb * (1 - ink[..., None]) + np.array((58, 38, 24), np.float32) / 255 * ink[..., None], height
        hang.band(fall(.02, .07, 1.60, .03), .245, "straight", main, "parchment", writing, .75)


def fray(hang, tip, way, colour, second, count, long):
    """The untwisted end of a piece of twine."""
    rng, way = hang.rng, np.asarray(way) / max(1e-6, float(np.hypot(*way)))
    side, strands = np.array([way[1], -way[0]]), []
    for i in range(count):
        a, reach = rng.normal(0, .34), long * rng.uniform(.55, 1.1)
        t = np.linspace(0, 1, 7)[:, None]
        p = tip - way * .03 + side * rng.uniform(-.035, .035) + way * reach * t + side * (math.sin(a) * reach * t ** 1.4 + .012 * np.sin(t * 5 + i))
        strands.append((p, np.array(colour if i % 3 else second, np.float32) * rng.uniform(.6, 1.2) * (.6 + .4 * i / count)))
    hang.threads(strands, .008, .012)


def feather(hang, at, long):
    """A small feather, pale with a dark tip."""
    rng, t = hang.rng, np.linspace(0, 1, 22)
    quill = np.stack([at[0] + .14 * t ** 2, at[1] + long * t], 1)
    down = []                                                    # fluff where it is tied
    for i in range(70):
        b, side = rng.uniform(.10, .30), rng.choice([-1, 1])
        p, reach = np.array([np.interp(b, t, quill[:, 0]), np.interp(b, t, quill[:, 1])]), rng.uniform(.05, .11)
        w = np.linspace(0, 1, 6)
        down.append((np.stack([p[0] + side * reach * w, p[1] + reach * (.5 * w + .5 * w ** 2) + .012 * np.sin(w * 6 + i)], 1),
                     np.array((222, 212, 192)) * rng.uniform(.72, 1.08)))
    hang.threads(down, .005, .01)
    box, s, d, L = hang.swept(quill, .16)
    u, side = s / L, np.sign(d)
    vane = np.where(d < 0, .095, .070) * np.clip(np.sin(np.clip((u - .12) / .92, 0, 1) ** .62 * math.pi), 0, None) ** .7
    barb = (s - np.abs(d) * 1.25) + .006 * side
    splits = np.zeros_like(u)                                    # places where the barbs have parted
    for q, which in ((.42, 1), (.60, -1), (.74, 1)):
        splits += (side == which) * .030 * np.exp(-((barb / L - q) / .012) ** 2) * (np.abs(d) > .02)
    edge = .006 * hang.streaks(barb, 0 * barb, .012, 1)
    inside = vane - np.abs(d) + edge - splits
    fine = np.sin(barb * 2 * math.pi / .017)
    height = .035 * np.sqrt(np.clip(np.abs(d) / .09, 0, 1)) * -1 + .0030 * fine
    dark = smoothstep(barb / L + .03 * hang.streaks(barb, d, .02, .1), .58, .66)[..., None]
    rgb = (np.array((234, 225, 204), np.float32) * (1 - dark) + np.array((62, 44, 34), np.float32) * dark) / 255
    rgb = rgb * (1 + .06 * fine + .06 * hang.streaks(barb, d, .010, .3))[..., None]
    hang.put(box, hang.cover(inside), hang.lit(rgb, height, .10, 12, .42), .02)
    hang.cord(quill[:-2], .009, (206, 184, 146), (170, 140, 100), shine=.3, lift=.006)


def draw_seal(rgb, cx, cy, r, theme):
    """A pressed wax seal, drawn onto the finished sheet.

    It is the same for every place of one alignment. It reaches r above (cx, cy) and
    `below` radii under it.
    """
    s = SEALS[theme.name]
    wax = np.array(s.wax, np.float32) / 255
    k = 2                                                        # drawn at twice the size
    n = int(r * 1.6)
    size = (2 * n + 1) * k
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = (xx / k - n) / r, (yy / k - n) / r
    q, t = np.hypot(dx, dy), np.arctan2(dy, dx)
    rng = seeded(theme.name, "seal")

    def lay(layer, alpha, x, y):
        h, w = alpha.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(rgb.shape[1], x + w), min(rgb.shape[0], y + h)
        a = alpha[y0 - y:y1 - y, x0 - x:x1 - x, None]
        part = layer if np.ndim(layer) == 1 else layer[y0 - y:y1 - y, x0 - x:x1 - x]
        rgb[y0:y1, x0:x1] = rgb[y0:y1, x0:x1] * (1 - a) + part * a

    dark = np.array([.10, .06, .03], np.float32)
    if s.hang != "none":
        tall = n + int(r * (s.below + .25))
        hang = Hanging(r, n, tall, k, seeded(theme.name, "hangings"))
        hang_from_seal(hang, s)
        solid = cv2.resize(hang.a, (2 * n, tall), interpolation=cv2.INTER_AREA)
        cloth = cv2.resize(hang.rgb * hang.a[..., None], (2 * n, tall), interpolation=cv2.INTER_AREA)
        cloth = cloth / np.maximum(solid, 1e-4)[..., None]
        x, y = int(cx) - n, int(cy) - n
        # It lies on the paper: dark where it touches, softer further out.
        lay(dark, blur(solid, r * .018) * .40, x + int(r * .018), y + int(r * .022))
        lay(dark, blur(solid, r * .055) * .34, x + int(r * .05), y + int(r * .065))
        lay(cloth, solid, x, y)

    # Signed distance to the die's outline, positive inside, in radii.
    if s.shape == "trefoil":
        inside = np.zeros((size, size), np.uint8)
        for i in range(3):
            ox, oy = polar(0, 0, .37, i / 3)
            inside |= (np.hypot(dx - ox, dy - oy) < .47).astype(np.uint8)
    else:
        inside = np.zeros((size, size), np.uint8)
        pts = (seal_outline(s.shape) * r + n) * k
        cv2.fillPoly(inside, [np.int32(np.round(pts * 16))], 1, cv2.LINE_8, 4)
    sd = (cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)) / (r * k)
    sd = blur(sd.astype(np.float32), r * .012 * k)

    # The puddle of wax around it, spread differently for each alignment.
    a, b, c = rng.uniform(0, 2 * math.pi, 3)
    wobble = s.ragged * (.030 * np.sin(3 * t + a) + .022 * np.sin(5 * t + b) + .010 * np.sin(11 * t + c))
    for _ in range(3):
        at, w, up = rng.uniform(0, 2 * math.pi), rng.uniform(.16, .30), rng.uniform(.035, .07)
        wobble += s.ragged * up * np.exp(-(np.angle(np.exp(1j * (t - at))) / w) ** 2)
    if s.rim == "thumbed":                                       # pressed out with the thumbs
        wobble += .05 * np.abs(np.sin(4.5 * t + .4)) - .02
    if s.shape == "shield":
        wobble *= .7
    out_w = sd + .155 + wobble                                   # distance in from the wax's own edge
    if s.hang == "none":                                         # it ran down the page before it set
        for x0, y1, w in ((-.46, 1.10, .085), (-.20, 1.34, .105), (.12, 1.05, .075), (.42, 1.22, .095)):
            path = np.hypot(dx - x0 - .02 * np.sin(dy * 5), np.maximum(dy - y1, 0) + np.minimum(dy - .3, 0))
            bulb = np.hypot(dx - x0, (dy - y1) / 1.15)
            run = np.maximum(w * (.72 + .28 * smoothstep(dy, .6, y1)) - path, w * 1.32 - bulb)
            out_w = np.maximum(out_w, run)
    height = .17 * np.sqrt(np.clip(1 - (1 - np.clip(out_w / .20, 0, 1)) ** 2, 0, 1))

    def ring(at, wide, up):
        return up * np.exp(-((sd - at) / wide) ** 2)

    around = lambda count: np.angle(np.exp(1j * (t * count))) / count      # to the nearest of `count` spokes

    if s.rim == "ripples":
        height += ring(-.02, .05, .04) - .055 * smoothstep(sd, .02, .10)
        height += .020 * np.sin((sd + .02 * np.sin(7 * t)) * 52) * (sd > .02) * (1 - smoothstep(sd, .22, .30))
    elif s.rim == "thumbed":
        height -= .085 * smoothstep(sd, -.02, .26)
        height += .035 * np.sin(4.5 * t + .4) ** 2 * np.exp(-((sd + .02) / .09) ** 2)
    else:
        lift = dict(riveted=.075).get(s.rim, .055)
        height += ring(-.02, .055, lift) - .075 * smoothstep(sd, .02, .075)
    if s.rim in RIMS:
        height += RIMS[s.rim](sd, q, t)
    elif s.rim == "milled":                                        # like the edge of a coin
        reeds = np.cos(t * 64)
        height += .026 * reeds * np.exp(-((sd + .015) / .045) ** 2)
        height += ring(.115, .013, .03) + ring(.150, .010, .018)
    elif s.rim == "beaded":
        for at, count, w in ((.055, 44, .017), (.215, 26, .0)):
            if w:
                height += .038 * np.exp(-((sd - at) ** 2 + (q * around(count)) ** 2) / (2 * w * w))
        height += ring(.105, .012, .032) + ring(.195, .010, .022)
        height += .026 * np.exp(-((sd - .150) / .026) ** 2) * (np.cos(t * 30 + sd * 60) > .1)      # laurel
    elif s.rim == "rays":
        reach = .085 + .055 * (np.cos(t * 28) > 0)
        width = np.abs(np.cos(t * 14)) ** 1.5
        height += .034 * width * (sd > .02) * (1 - smoothstep(sd, reach - .015, reach + .015))
        height += ring(.170, .011, .026)
    elif s.rim == "rope":
        height += ring(.075, .034, .034) * (.62 + .38 * np.sin(t * 44 + sd * 70))
        height += ring(.145, .009, .018)
    elif s.rim == "riveted":
        for px, py in ((-.50, -.52), (.50, -.52), (-.55, -.02), (.55, -.02), (0, .64), (0, -.62)):
            height += .055 * np.exp(-(((dx - px) ** 2 + (dy - py) ** 2) / .034 ** 2) ** 2)
    elif s.rim == "notched":
        side = np.where(np.abs(dx) > np.abs(dy), dy, dx)
        height += .030 * (np.sin(side * 44) > .2) * (sd > .03) * (sd < .095)
        height += ring(.125, .011, .026)
    elif s.rim == "plain":
        height += ring(.12, .012, .026)

    m = int(r * 1.16 * s.device) * k
    bare = Theme(**{**theme.__dict__, "paper": (0,) * 3, "ink": (255,) * 3, "accent": (190,) * 3, "second": (150,) * 3})
    face = Image.new("RGB", (m, m), (0, 0, 0))
    theme.motif(ImageDraw.Draw(face), m / 2, m / 2, m * .47, bare)
    face = np.asarray(face.convert("L"), np.float32) / 255
    face = blur(face, max(.8, r * .011 * k)) * .065
    ox, oy = (size - m) // 2, (size - m) // 2 - (int(.03 * r * k) if s.shape == "shield" else 0)
    height[oy:oy + m, ox:ox + m] += face * (sd[oy:oy + m, ox:ox + m] > .10)
    height += .006 * s.ragged ** .5 * noise(rng, size, size, r * .3 * k, 3)
    height = blur(height.astype(np.float32), max(.7, r * .008 * k))

    gy, gx = np.gradient(height * r * k)
    norm = np.sqrt(gx ** 2 + gy ** 2 + 1)
    light = np.array([-.50, -.62, .61], np.float32)              # from the upper left
    diffuse = np.clip((-gx * light[0] - gy * light[1] + light[2]) / norm, 0, 1)
    half = np.array([-.28, -.35, .895], np.float32)
    gloss = np.clip((-gx * half[0] - gy * half[1] + half[2]) / norm, 0, 1) ** 38
    skin = wax * (.34 + .98 * diffuse[..., None]) + gloss[..., None] * .20 * (wax * .4 + .6)
    alpha = smoothstep(out_w, -.004, .016)
    out = (2 * n + 1, 2 * n + 1)
    skin = cv2.resize(np.clip(skin, 0, 1).astype(np.float32), out, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha.astype(np.float32), out, interpolation=cv2.INTER_AREA)
    x, y = int(cx) - n, int(cy) - n
    lay(dark, blur(alpha, r * .05) * .55, x + int(r * .05), y + int(r * .07))
    lay(skin, alpha, x, y)


def make_paper(theme, var, slug, h, w, margin, seed=None, avoid=(), header=None):
    """The blank sheet as float RGB 0..1, and its alpha.

    `avoid` lists the boxes (x, y, w, h) that will hold lettering, and `header` is the title's.
    """
    u, t = max(w, h) / 4096, margin / 92
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = seeded(slug, "surface", seed)
    base = np.array(theme.paper, np.float32) / 255 * var.tint.astype(np.float32)
    tone = .055 * var.clouds * noise(rng, h, w, w * var.cell, 5) + .02 * noise(rng, h, w, 24, 3)
    tone += texture(var.texture, rng, h, w, xx, yy, u) * var.grain
    tone += folds(var.fold, seeded(slug, "folds", seed), h, w, xx, yy, u) * var.crease
    tone += var.fade * ((xx / w - .5) * math.cos(var.fade_from) + (yy / h - .5) * math.sin(var.fade_from))
    rgb = base * (1 + tone[..., None] * np.array([1.0, 1.1, 1.35], np.float32))

    rng = seeded(slug, "stains", seed)
    clean = rgb.copy()
    for kind in var.stains:
        stain(kind, rgb, rng, u, margin, theme, avoid, header)
    rgb = np.maximum(rgb, clean * .68)                           # overlaps never build up to black

    # The edge of the sheet. Nothing reaches past the margin.
    rng = seeded(slug, "edge", seed)
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    long, short = noise(rng, h, w, 260 * t, 3), noise(rng, h, w, 30 * t, 3)
    k = var.edge
    lift, a, b = dict(burnt=(16, 12, 7), torn=(17, 11, 10), worn=(10, 6, 3), deckle=(11, 4, 7), cut=(6, 1.5, 1.2),
                      eaten=(12, 7, 4), hide=(22, 9, 2))[k]
    rough = t * var.rough * (lift + a * long + b * short)
    if k == "hide":                                              # an uneven skin with drawn-in sides
        rough += t * 16 * noise(rng, h, w, 900 * t, 2) + t * 10 * np.exp(-np.minimum(xx, w - xx) * np.minimum(yy, h - yy) / (240 * t) ** 2)
    nicks = dict(cut=1, deckle=3, worn=var.tears // 2, eaten=26 + var.tears * 2).get(k, var.tears)
    for _ in range(nicks):
        side, p = rng.integers(4), rng.uniform(.03, .97)
        cx, cy = [(p * w, 0), (p * w, h), (0, p * h), (w, p * h)][side]
        r = t * (rng.uniform(14, 34) if k == "eaten" else rng.uniform(25, 60))
        y0, y1, x0, x1 = (int(v) for v in (max(0, cy - 4 * r), min(h, cy + 4 * r), max(0, cx - 4 * r), min(w, cx + 4 * r)))
        d2 = ((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / r ** 2
        rough[y0:y1, x0:x1] += t * (30 * (d2 < 1.6) if k == "eaten" else 26 * np.exp(-d2))
    inside = edge - np.minimum(rough, margin * .72)
    alpha = np.clip(inside / 1.8 + .5, 0, 1)
    q = np.clip(inside, 0, None)
    burn = np.exp(-q / (13 * t)) * .75 + np.exp(-q / (80 * t)) * .28
    burn *= var.burn * (1 + .35 * noise(rng, h, w, 120 * u, 3))
    burn = np.maximum(burn, .32 * np.exp(-q / (3 * t)))          # every edge catches a little shade
    rgb *= 1 - np.clip(burn, 0, .92)[..., None] * np.array([.72, .88, 1.0], np.float32)
    vign = ((xx / w - .5) ** 2 + (yy / h - .5) ** 2) * .28 * min(1.0, .4 + var.burn)
    rgb *= 1 - vign[..., None] * np.array([.8, 1.0, 1.3], np.float32)
    return np.clip(rgb, 0, 1), alpha
