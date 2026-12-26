"""Weathering: what a map's home region has done to it.

A last pass over the finished sheet, and another over its banner, as the two are separate
objects that aged on their own. Each region's weather table on the
wiki says how much sun, rain, fog, ash and snow it gets, and its description gives the
colour of its dirt and anything else that would mark paper. Things that wouldn't weather,
like a wax seal, are put on afterwards.
"""
import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

from themes import blur, noise, seeded, smoothstep


@dataclass
class Climate:
    """How strongly a place marks its maps, each from 0 to 1."""
    name: str = ""
    sun: float = 0.0
    wet: float = 0.0
    damp: float = 0.0       # fog and still, humid air
    ash: float = 0.0
    snow: float = 0.0
    dirt: float = 0.35
    soil: tuple = (120, 98, 70)
    singe: float = 0.0
    leaf: float = 0.0       # leaves pressed and rotted against the sheet
    moss: float = 0.0
    salt: float = 0.0       # sea spray
    sulphur: float = 0.0


# Weather on the wiki: clear, cloudy, foggy, overcast, rain, thunder, ash, blight, snow and
# blizzard, in percent. Then the colour of the ground and what else the place would do.
def _(weather, soil, **marks):
    return weather, dict(marks, soil=soil)


REGIONS = {
    # Narsis district
    "Shipal-Shin": _((60, 20, 10, 5, 3, 2, 0, 0, 0, 0), (146, 82, 50), dirt=.95),                       # red soil, cliffs
    "Coronati Basin": _((15, 45, 10, 10, 15, 5, 0, 0, 0, 0), (184, 128, 52), dirt=.75, moss=.15),        # yellow-orange, mangroves
    "Othreleth Woods": _((25, 35, 5, 10, 15, 5, 5, 0, 0, 0), (138, 78, 38), dirt=.65, leaf=1.0),         # eternal autumn
    # Velothis district
    "Armun Ashlands": _((40, 15, 15, 10, 5, 0, 15, 0, 0, 0), (112, 104, 98), dirt=.35, singe=.60),       # deep volcanic ash
    "Roth Roryn": _((35, 25, 5, 15, 15, 5, 0, 0, 0, 0), (156, 120, 80), dirt=.80),                       # dry canyons, badlands
    "Velothi Mountains": _((10, 15, 15, 25, 5, 5, 0, 0, 20, 5), (112, 104, 98), dirt=.30),               # snowcapped
    "Clambering Moor": _((5, 25, 35, 20, 10, 5, 0, 0, 0, 0), (118, 92, 66), dirt=.55, moss=.30),
    # Mournhold district
    "Aanthirin": _((35, 25, 5, 15, 15, 5, 0, 0, 0, 0), (146, 104, 54), dirt=.60, moss=.30, leaf=.35),    # lush orange-green
    "Lan Orethan": _((20, 50, 10, 0, 15, 5, 0, 0, 0, 0), (94, 74, 48), dirt=.80, moss=.55, leaf=.70),    # lowland forest
    "Mephalan Vales": _((15, 15, 15, 20, 20, 15, 0, 0, 0, 0), (106, 100, 82), dirt=.45, moss=.45, damp=.35),  # humid, rocky
    "Nedothril": _((20, 25, 10, 20, 20, 5, 0, 0, 0, 0), (122, 104, 70), dirt=.50, salt=.45, moss=.15),
    "Orethan Fields": _((25, 15, 10, 25, 25, 0, 0, 0, 0, 0), (130, 106, 68), dirt=.70, moss=.15),
    "Sacred Lands": _((35, 10, 0, 40, 10, 5, 0, 0, 0, 0), (114, 98, 72), dirt=.45, salt=.55),            # dour, cold coast
    "Sundered Scar": _((5, 25, 15, 30, 20, 5, 0, 0, 0, 0), (104, 92, 62), dirt=.60, singe=.45, ash=.35, sulphur=.9),
    # Telvannis district
    "Boethiah's Spine": _((20, 15, 20, 25, 10, 10, 0, 0, 0, 0), (118, 110, 96), dirt=.55),
    "Dagon Urul": _((5, 15, 40, 15, 15, 5, 5, 0, 0, 0), (80, 74, 72), dirt=.45, singe=.50, ash=.55, salt=.35),  # dormant volcano
    "Molag Ruhn": _((50, 20, 10, 10, 5, 5, 0, 0, 0, 0), (128, 106, 64), dirt=.55, moss=.15),
    "Telvanni Isles": _((5, 25, 10, 25, 25, 10, 0, 0, 0, 0), (110, 98, 82), dirt=.40, moss=.40, damp=.30, salt=.45),
    # Its storms are a quest's doing, so this is its usual weather.
    "Saros Archipelago": _((25, 35, 10, 10, 15, 5, 0, 0, 0, 0), (84, 76, 70), dirt=.40, singe=.40, ash=.30, salt=.60, sulphur=.3),
    # Vvardenfell
    "Ascadian Isles": _((45, 45, 0, 0, 5, 5, 0, 0, 0, 0), (134, 102, 60), dirt=.60, moss=.20, leaf=.25),    # rich, green farmland
    "Ashlands": _((10, 25, 10, 25, 0, 0, 30, 0, 0, 0), (106, 96, 90), dirt=.35, singe=.55),               # ash desert
    "Azura's Coast": _((25, 45, 10, 10, 5, 5, 0, 0, 0, 0), (120, 108, 92), dirt=.40, salt=.60),            # bare rocky islands
    "Bitter Coast": _((10, 60, 10, 0, 10, 10, 0, 0, 0, 0), (84, 78, 52), dirt=.60, damp=.70, moss=.65, salt=.30, wet=.70),  # humid swamp
    "Grazelands": _((30, 40, 5, 5, 10, 10, 0, 0, 0, 0), (158, 130, 76), dirt=.60),                        # dry yellow pasture
    "Molag Amur": _((5, 15, 35, 25, 0, 0, 20, 0, 0, 0), (76, 70, 68), dirt=.45, singe=.65),               # dark volcanic rock and cinder
    "Red Mountain": _((0, 0, 0, 15, 0, 0, 35, 50, 0, 0), (110, 62, 50), dirt=.55, singe=.80),             # blighted; its table is a guess
    "Sheogorad": _((15, 40, 10, 15, 10, 10, 0, 0, 0, 0), (118, 110, 98), dirt=.35, salt=.65),              # wild northern islands
    "West Gash": _((15, 30, 15, 20, 10, 10, 0, 0, 0, 0), (142, 116, 84), dirt=.65),                       # rocky scrub
    # Tribunal and Bloodmoon. A city has no soil to speak of; Solstheim's regions differ most in their snow.
    "Almalexia": _((25, 35, 5, 10, 20, 5, 0, 0, 0, 0), (138, 116, 78), dirt=.45, leaf=.20, moss=.10),
    # Cyrodiil: Colovia
    "Strident Coast": _((70, 15, 0, 0, 5, 10, 0, 0, 0, 0), (176, 140, 88), dirt=.50, salt=.45),          # sunny farmland by the sea
    "Brennan Bluffs": _((65, 20, 0, 5, 5, 5, 0, 0, 0, 0), (180, 132, 88), dirt=.85),                     # arid, rocky hills
    "Dasek Marsh": _((10, 15, 5, 20, 45, 5, 0, 0, 0, 0), (92, 80, 52), dirt=.60, damp=.65, moss=.65, leaf=.35),  # hot mangrove swamp
    "Stirk Isle": _((50, 15, 5, 5, 20, 5, 0, 0, 0, 0), (160, 124, 78), dirt=.40, salt=.55, damp=.25, moss=.15),  # tropical island
    # Skyrim: the Reach and its neighbours. Only the Sundered Hills have a weather table so far;
    # the others' figures are guesses from the lie of the land.
    "Druadach Highlands": _((20, 30, 15, 20, 5, 0, 0, 0, 10, 0), (132, 112, 88), dirt=.60, moss=.15),       # mesas and high passes
    "Lorchwuir Heath": _((30, 30, 15, 15, 10, 0, 0, 0, 0, 0), (126, 106, 72), dirt=.65, moss=.25),          # wide open heath
    "Vorndgad Forest": _((20, 25, 20, 15, 15, 0, 0, 0, 5, 0), (96, 82, 58), dirt=.55, moss=.50, leaf=.55, damp=.35),  # deep forest
    "Midkarth": _((25, 30, 15, 15, 10, 0, 0, 0, 5, 0), (124, 114, 100), dirt=.55, moss=.20),
    "Sundered Hills": _((30, 30, 20, 15, 5, 0, 0, 0, 0, 0), (122, 108, 86), dirt=.60, moss=.15),
    # Planned
    "Deshaan Plains": _((50, 40, 0, 5, 5, 0, 0, 0, 0, 0), (158, 134, 92), dirt=.55, salt=.60),
}

# For a region that isn't listed: what the words on its page suggest.
WORDS = (
    (r"volcan|lava|scorched|burnt", dict(singe=.45, ash=.30)),
    (r"\bash(en|y|lands?|-)?\b", dict(ash=.40)),
    (r"sulph|sulf", dict(sulphur=.7)),
    (r"forest|woods|woodland|jungle", dict(leaf=.6, moss=.35, dirt=.7)),
    (r"swamp|marsh|humid|damp|mangrove|bog", dict(damp=.5, moss=.45, wet=.5)),
    (r"coast|island|\bsea\b|shore", dict(salt=.45)),
    (r"\bsalty?\b", dict(salt=.6)),
    (r"desert|badlands|canyon|\bdry\b|arid", dict(dirt=.8, sun=.6)),
    (r"snow|tundra|glaci|frozen|ice", dict(snow=.6)),
    (r"pasture|grassland|plains|farm", dict(dirt=.5)),
)
EARTHS = (("red", (146, 82, 50)), ("orange", (176, 116, 54)), ("yellow", (184, 140, 66)), ("brown", (122, 88, 56)),
          ("grey", (112, 106, 100)), ("gray", (112, 106, 100)), ("black", (72, 66, 64)), ("white", (176, 168, 152)))


def from_weather(name, weather, marks):
    """Turn percentages into marks. Full strength is about the most any region gets."""
    clear, cloudy, foggy, overcast, rain, thunder, ash, blight, snow, blizzard = weather
    got = dict(sun=clear / 60, wet=(rain + 1.2 * thunder) / 40, damp=foggy / 45, ash=(ash + blight) / 15, snow=(snow + 2 * blizzard) / 30)
    for k, v in marks.items():
        got[k] = v if k in ("soil", "dirt") else max(got.get(k, 0), v)
    return Climate(name, **{k: v if k == "soil" else float(np.clip(v, 0, 1)) for k, v in got.items()})


def read_region(name, text, guess=False):
    """A climate from the text of a region's own page, or None if it has no weather table.

    `guess` goes by the description alone when there is no table.
    """
    order = "Clear Cloudy Foggy Overcast Rain Thunder Ash Blight Snow Blizzard".split()
    found = {}
    for k in order:
        hit = re.search(rf"\b{k}\b\W{{0,6}}(\d{{1,3}})\s*(?:\(\d+\)\s*)?%", text)
        found[k] = int(hit[1]) if hit else 0
    if not 80 <= sum(found.values()) <= 120:
        if not guess:
            return None
        found = dict(zip(order, (25, 27, 12, 15, 12, 5, 3, 0, 1, 0)))    # what the regions have on average
    marks = {}
    lead = text[:6000]
    for words, does in WORDS:
        if len(re.findall(words, lead, re.I)) >= 2:
            for k, v in does.items():
                marks[k] = max(v, marks.get(k, 0))
    ground = re.search(r"\b(red|orange|yellow|brown|gr[ae]y|black|white)\w*(?:-\w+)?\s+(?:\w+\s+)?(?:soil|dirt|earth|ground|cliffs|canyons|landscape|sand|dust|rocks?)", lead, re.I)
    if ground:
        marks["soil"] = dict(EARTHS)[ground[1].lower()]
    return from_weather(name, [found[k] for k in order], marks)


def climate_of(region, look_up=None, guess=False):
    """The climate for a page's Region field. `look_up(name)` returns a region page's text.

    With `guess` there is always one, if only from the words in the region's name.
    """
    plain = lambda s: re.sub(r"[^a-z]", "", s.lower())
    here = [(plain(region).find(plain(k)), k) for k in REGIONS]
    here = sorted((at, k) for at, k in here if at >= 0)          # the first one named
    if here:
        return from_weather(here[0][1], *REGIONS[here[0][1]])
    if region and look_up:
        name = re.split(r"[,(/;]| and ", region)[0].strip()
        text = look_up(name) or (f"{name}. " * 2 if guess else "")
        return read_region(name, text, guess) if text else None
    return None


# The hue each thing about a region leans to, in degrees round the Lab colour wheel: dry sun to
# ochre, rain to blue, fog to grey-green, ash to violet, fire to red, dead leaves to rust...
LEANINGS = dict(sun=80, wet=265, damp=165, ash=315, snow=240, singe=20, leaf=50, moss=135, salt=215, sulphur=102)


def _traits(c):
    earth = cv2.cvtColor(np.float32([[c.soil]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]
    return [getattr(c, k) for k in LEANINGS] + [float(np.hypot(*earth[1:])) / 60], math.degrees(math.atan2(earth[2], earth[1]))


_known = [from_weather(k, *v) for k, v in REGIONS.items()]
_usual = np.mean([_traits(c)[0] for c in _known], 0), np.std([_traits(c)[0] for c in _known], 0) + .05


def _character(c):
    """What sets a region apart from the usual: (hue in degrees, how bright a place it is, how pale its soil)."""
    values, earth = _traits(c)
    more = np.clip((np.array(values) - _usual[0]) / _usual[1], 0, 3) + .02
    turn = np.radians(list(LEANINGS.values()) + [earth])
    hue = math.degrees(math.atan2((more * np.sin(turn)).sum(), (more * np.cos(turn)).sum())) % 360
    return hue, c.sun - .6 * c.ash - .5 * c.singe - .4 * c.wet - .3 * c.damp + .4 * c.snow, float(np.dot(c.soil, (.30, .59, .11)))


_hues = sorted(_character(c)[0] for c in _known)
_lights = sorted(_character(c)[1] for c in _known)
_soils = sorted(_character(c)[2] for c in _known)


def _in_reach(light, hue, rich):
    """An RGB colour as rich as asked, from 0 to 1, of what can be shown at that lightness and hue."""
    a = math.radians(hue)
    for chroma in np.arange(60, 4, -1.0):                        # the strongest that isn't cut off
        rgb = cv2.cvtColor(np.float32([[[light, chroma * math.cos(a), chroma * math.sin(a)]]]), cv2.COLOR_LAB2RGB)[0, 0]
        if .001 < rgb.min() and rgb.max() < .999:
            break
    chroma *= rich
    return cv2.cvtColor(np.float32([[[light, chroma * math.cos(a), chroma * math.sin(a)]]]), cv2.COLOR_LAB2RGB)[0, 0]


# Equal steps round the wheel don't look equal: teals blur together where reds don't. So
# hues are measured out by how far apart the colours look.
_ring = np.float32([_in_reach(36, h, 1) for h in range(0, 361, 3)])
_ring = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cv2.cvtColor(_ring[None], cv2.COLOR_RGB2LAB)[0], axis=0), axis=1))])
_ring /= _ring[-1]


def region_colour(climate):
    """A colour for a region's name that follows from its weather and description.

    Hues are spread so that the listed regions lie evenly round the wheel, in the order their
    character puts them. One that isn't listed falls between those it is most like.
    """
    hue, light, soil = _character(climate)
    n = len(_hues)
    turn = 1 / n * float(np.interp(hue, [_hues[-1] - 360] + _hues + [_hues[0] + 360], np.arange(-1, n + 1)))
    if climate.name not in REGIONS:                              # two alike shouldn't come out the same
        turn += float(seeded(climate.name.lower(), "region").uniform(-.45, .45)) / n
    even = np.linspace(0, 1, n)
    bright, rich = float(np.interp(light, _lights, even)), float(np.interp(soil, _soils, even))
    start = float(np.interp(_hues[0], range(0, 361, 3), _ring))
    hue = float(np.interp((turn + start) % 1, _ring, range(0, 361, 3)))
    rgb = _in_reach(28 + 15 * bright, hue, .72 + .28 * rich)
    return tuple(int(round(float(v) * 255)) for v in np.clip(rgb, 0, 1))


# --------------------------------------------------------------------------
# The pass itself
# --------------------------------------------------------------------------

class Sheet:
    """A finished picture being worn down. Lengths are in units of 1/4096 of its long side."""

    def __init__(self, picture, rng, calm, unit=None):
        a = np.asarray(picture, np.float32) / 255
        self.rgb, self.alpha = a[..., :3].copy(), a[..., 3].copy()
        self.h, self.w = self.alpha.shape
        self.u = unit or max(self.h, self.w) / 4096
        # A smaller thing collects fewer marks.
        self.share = min(1.0, self.h * self.w / (self.u * self.u * 4096 * 2300))
        self.rng = rng
        self.deep = cv2.distanceTransform(np.uint8(np.pad(self.alpha > .5, 1)), cv2.DIST_L2, 5)[1:-1, 1:-1] / self.u
        self.calm = calm                                         # 1 on open paper, less over lettering

    def field(self, cell, octaves=3, stretch=1.0, turn=0.0):
        """Smooth noise in about -1..1; `stretch` draws it out along a direction."""
        small = max(1, int(cell * self.u / 10))
        h, w = self.h // small + 2, self.w // small + 2
        if stretch == 1.0:
            n = noise(self.rng, h, w, cell * self.u / small, octaves)
        else:
            side = int(math.hypot(h, w)) + 4
            n = noise(self.rng, side, int(side / stretch) + 4, cell * self.u / small, octaves)
            n = cv2.resize(n, (side, side), interpolation=cv2.INTER_CUBIC)
            m = cv2.getRotationMatrix2D((side / 2, side / 2), math.degrees(turn), 1)
            m[:, 2] += [w / 2 - side / 2, h / 2 - side / 2]
            n = cv2.warpAffine(n, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        return n[:self.h, :self.w] if small == 1 else cv2.resize(n, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def film(self, mask, colour, strength, box=None):
        """Stain: ink and paper both darken towards a colour, so lettering keeps its contrast."""
        box = box or (slice(None), slice(None))
        a = (mask * strength)[..., None]
        self.rgb[box] *= 1 - np.clip(a, 0, 1) * (1 - np.array(colour, np.float32))

    def veil(self, mask, colour, strength, box=None):
        """Dust or frost lying on top, thinner where there is lettering to read."""
        box = box or (slice(None), slice(None))
        a = np.clip(mask * strength * self.calm[box], 0, 1)[..., None]
        self.rgb[box] = self.rgb[box] * (1 - a) + np.array(colour, np.float32) * a

    def spot(self, x, y, reach):
        """The window round a point, with offsets from it in units."""
        px, py, r = x * self.w, y * self.h, reach * self.u
        x0, x1 = int(np.clip(px - r, 0, self.w - 2)), int(np.clip(px + r + 1, 2, self.w))
        y0, y1 = int(np.clip(py - r, 0, self.h - 2)), int(np.clip(py + r + 1, 2, self.h))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return (slice(y0, y1), slice(x0, x1)), (xx - px) / self.u, (yy - py) / self.u

    def rim(self, wander=.10):
        """A random place near the edge."""
        side, p, q = self.rng.integers(4), self.rng.uniform(.02, .98), abs(self.rng.normal(0, wander))
        return [(p, q), (p, 1 - q), (q, p), (1 - q, p)][side]

    def specks(self, count, low, high, near=None):
        """Little round flecks as a mask. `near` is (x, y, spread) for a cluster."""
        m = np.zeros((self.h, self.w), np.float32)
        for _ in range(int(count)):
            if near:
                x, y = near[0] + self.rng.normal(0, near[2]), near[1] + self.rng.normal(0, near[2] * self.w / self.h)
            else:
                x, y = self.rng.random(2)
            r = (low + (high - low) * self.rng.random() ** 3) * self.u
            cv2.circle(m, (int(x * self.w * 8), int(y * self.h * 8)), max(4, int(r * 8)), float(self.rng.uniform(.35, 1)), -1, cv2.LINE_AA, 3)
        return blur(m, .7)

    # -- what happens to every map ----------------------------------------

    def handled(self, k):
        """Years of being opened, held and put away."""
        rng = self.rng
        # Crumpled a little: soft facets with a light from the upper left.
        hills = sum(a * np.abs(self.field(c, 2)) for c, a in ((620, 1.0), (260, .45)))
        gy, gx = np.gradient(blur(hills, 2 * self.u))
        slope = (gx * .6 + gy * .8) / max(1e-6, float(np.std(gx) + np.std(gy)))
        self.rgb *= 1 + (.020 * k * np.clip(slope, -3, 3) + .035 * k * self.field(900, 4))[..., None]
        # Fine tooth, and grey-brown grime where hands and tables touched it.
        self.rgb *= 1 + (.018 * k * self.field(12, 2))[..., None]
        grime = self.field(260, 4)
        self.film(np.exp(-self.deep / 150) * (.65 + .5 * grime), (.50, .40, .29), .34 * k)
        self.film(smoothstep(grime + .4 * self.field(60, 3), .25, 1.1), (.58, .48, .36), .11 * k)
        # Ink rubbed thin along the raised parts.
        q = max(1, int(24 * self.u))
        tiny = cv2.resize(self.rgb, (self.w // q + 1, self.h // q + 1), interpolation=cv2.INTER_AREA)
        around = cv2.resize(blur(tiny, 1.5), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        worn = smoothstep(self.field(420, 3), .10, .75) * smoothstep(self.field(9, 2) + .5 * self.field(40, 2), .05, .8)
        a = (worn * .50 * k * self.calm ** 3)[..., None] * (around > self.rgb)
        self.rgb = self.rgb * (1 - a) + around * a
        self.film(self.specks(260 * k * self.share, 1.2, 4.5), (.34, .25, .17), .42 * k)
        # A few hard little creases, light on one side and dark on the other.
        for _ in range(int(round(7 * k * max(.15, self.share)))):
            x, y = self.rim(.16)
            t, long, bend = rng.uniform(0, math.pi), rng.uniform(90, 300), rng.uniform(-.0012, .0012)
            box, dx, dy = self.spot(x, y, long)
            p, d = dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)
            d = d + bend * p * p
            fade = np.clip(1 - np.abs(p) / long, 0, 1) ** .7
            self.rgb[box] *= 1 + ((np.exp(-((d + 2.6) / 2.4) ** 2) * .07 - np.exp(-((d - 1.2) / 2.0) ** 2) * .13) * fade * k)[..., None]

    # -- what the region does ---------------------------------------------

    def sunned(self, k):
        """Bleached from one side, toasted at the edges."""
        rng, a = self.rng, self.rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        lit = ((xx / self.w - .5) * math.cos(a) + (yy / self.h - .5) * math.sin(a)) + .5 + .10 * self.field(1300, 3)
        lit = smoothstep(lit, .05, 1.05)
        if k > .45 and self.share > .3:                                              # something lay on it for a season
            cx, cy = .5 + .28 * math.cos(a), .5 + .28 * math.sin(a)
            t, hw, hh = rng.uniform(-.35, .35), rng.uniform(380, 640), rng.uniform(260, 420)
            dx, dy = (xx - cx * self.w) / self.u, (yy - cy * self.h) / self.u
            p, q = dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)
            inside = np.minimum(hw - np.abs(p), hh - np.abs(q)) + 5 * self.field(140, 2)
            lit = lit * (1 - .60 * smoothstep(inside, -9, 9))
        grey = self.rgb.mean(2, keepdims=True)
        b = (lit * k)[..., None]
        self.rgb = self.rgb + (grey - self.rgb) * .22 * b        # colours fade first
        self.rgb += (1 - self.rgb) * b * np.array((.150, .128, .070), np.float32) * self.calm[..., None] ** .5
        self.film(np.exp(-self.deep / 230) * (.8 + .4 * self.field(300, 3)), (.80, .56, .24), .30 * k)

    def rained_on(self, k):
        """Tide lines soaked in from the sides, and drops that dried."""
        rng = self.rng
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        soaked = np.zeros((self.h, self.w), np.float32)
        for _ in range(1 + int(round(2.4 * k * self.share))):
            a = rng.uniform(0, 2 * math.pi)
            far = .5 * (abs(math.cos(a)) * self.w + abs(math.sin(a)) * self.h)
            mid = rng.uniform(-.35, .35) * self.w
            along = -(xx - self.w / 2) * math.sin(a) + (yy - self.h / 2) * math.cos(a) - mid
            dist = (far - ((xx - self.w / 2) * math.cos(a) + (yy - self.h / 2) * math.sin(a))) / self.u
            reach = rng.uniform(170, 460) * np.exp(-(along / self.u / rng.uniform(500, 1100)) ** 2)
            q = dist + 90 * self.field(420, 4) - reach
            wet = q < 0
            soaked = np.maximum(soaked, wet * smoothstep(-q, 0, 60))
            self.film(wet * (.30 + .70 * np.exp(np.clip(q, -900, 0) / 70)), (.60, .43, .22), .17 * k)
            for at, w, s in ((0, 3.2, .34), (26, 2.4, .17), (62, 3.0, .12)):  # it dried in stages
                self.film(np.exp(-((q + at + 5 * at / 60 * self.field(90, 2)) / w) ** 2), (.46, .30, .13), s * k)
        # Wet ink spreads, and wet paper dries wavy.
        a = (soaked * .55 * k)[..., None]
        self.rgb = self.rgb * (1 - a) + blur(self.rgb, 1.5 * self.u) * a
        self.rgb *= 1 + (soaked * .032 * k * np.sin(self.field(260, 2) * 9))[..., None]
        for _ in range(int(2 + (8 + 46 * k) * self.share)):
            x, y = rng.random(2)
            r = 7 + 34 * rng.random() ** 2.2
            box, dx, dy = self.spot(x, y, r * 1.5)
            q = np.hypot(dx, dy * rng.uniform(.9, 1.12)) / r + .10 * np.sin(np.arctan2(dy, dx) * 3 + rng.uniform(0, 6))
            self.film(np.exp(-((q - 1) / (.5 / r + .035)) ** 2) + .22 * (q < 1), (.52, .37, .20), rng.uniform(.10, .26) * k ** .7, box)

    def mildewed(self, k):
        """Grey-green speckling where it never quite dried."""
        patch = smoothstep(self.field(520, 3) + .95 * np.exp(-self.deep / 300), .38, 1.15)
        spots = smoothstep(self.field(15, 2), .28, .62) * .8 + smoothstep(self.field(42, 3), .15, .9) * .45
        self.film(patch * spots, (.40, .42, .32), .42 * k)
        self.film(patch, (.74, .77, .64), .20 * k)

    def ashen(self, k):
        """A film of fine ash, gathered along the edges and drifted by the wind."""
        rng = self.rng
        drift = self.field(150, 4, 7.0, rng.uniform(-.5, .5))
        lying = .30 + .45 * smoothstep(drift + .5 * self.field(700, 3), -.1, 1.0) + .75 * np.exp(-self.deep / 170)
        grey = self.rgb.mean(2, keepdims=True)
        self.rgb += (grey * np.array((1.0, .985, .97), np.float32) - self.rgb) * (.36 * k)  # it takes the colour out
        self.veil(lying, (.60, .575, .55), .24 * k)
        self.film(np.exp(-self.deep / 260) * (.7 + .5 * drift), (.42, .39, .37), .30 * k)
        self.film(self.specks(620 * k * self.share, .9, 4.2), (.15, .13, .12), .60 * k)

    def singed(self, k):
        """Scorched along the edges, with a few marks from embers."""
        rng = self.rng
        lick = self.field(330, 3)
        d = self.deep + 26 * self.field(46, 3)
        far = 1 + 1.1 * smoothstep(lick, -.1, .9)                # some stretches took more heat
        self.film(np.exp(-np.clip(d, 0, None) / (105 * far)), (.40, .22, .08), .62 * k)
        self.film(np.exp(-np.clip(d, 0, None) / (24 * far)), (.07, .045, .03), .96 * k)
        gone = k * 13 * far + 7 * self.field(24, 3)              # and burnt away a little
        self.alpha *= np.clip((self.deep - gone) * self.u / 1.6 + .5, 0, 1)
        for _ in range(int(round(9 * k * max(.25, self.share)))):
            x, y = self.rim(.06)
            r = rng.uniform(5, 17)
            box, dx, dy = self.spot(x, y, r * 6)
            q = np.hypot(dx, dy) / r + .28 * noise(rng, *dx.shape, max(3, r * self.u), 3)
            self.film(np.exp(-np.clip(q - .8, 0, None) / 1.1), (.42, .22, .07), .55 * k ** .5, box)
            self.film(np.exp(-np.clip(q - .6, 0, None) / .22), (.05, .035, .03), .85 * k ** .5, box)

    def dirtied(self, k, soil):
        """The local ground, rubbed in."""
        rng, c = self.rng, np.array(soil, np.float32) / 255
        dust = self.field(480, 4)
        self.film(.42 + .55 * smoothstep(dust, -.2, .9), c ** .55, .30 * k)      # an overall cast
        self.film(np.exp(-self.deep / 210) * (.75 + .5 * dust), c, .55 * k)
        self.veil(smoothstep(dust + .6 * self.field(34, 3), .35, 1.3), c * 1.05, .17 * k)
        for _ in range(int(round(6 * k * max(.3, self.share)))):                       # smears
            x, y = self.rim(.13)
            r, t = rng.uniform(70, 200), rng.uniform(0, math.pi)
            box, dx, dy = self.spot(x, y, r * 1.7)
            p, q = dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)
            shape = np.exp(-(p / r) ** 2 - (q / (r * .38)) ** 2)
            rough = noise(rng, *dx.shape, max(3, 15 * self.u), 3)
            self.film(shape * smoothstep(rough + shape * .5, -.2, .9), c * .85, .42 * k, box)
        for _ in range(int(round(3 * k * max(.4, self.share)))):                       # and splashes
            x, y = self.rim(.045)
            self.film(self.specks(38 * max(.3, self.share), 1.5, 11, (x, y, .022)), c * .72, .52 * k)

    def leafed(self, k):
        """Tannin prints of leaves that lay on it."""
        rng = self.rng
        for _ in range(int(round(4 * k * max(.25, self.share)))):
            x, y = self.rim(.09)
            long, t = rng.uniform(75, 135), rng.uniform(0, 2 * math.pi)
            box, dx, dy = self.spot(x, y, long * 1.25)
            p, d = dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)
            v = np.clip((p / long + 1) / 2, 0, 1)
            d = d + .0016 * p * p * rng.choice([-1, 1])
            half = long * .46 * np.clip(np.sin(math.pi * v ** .78), 0, 1) ** .9
            half = half * (1 + .10 * np.sin(v * 44) * (v > .1)) + 5 * noise(rng, *dx.shape, max(3, 24 * self.u), 2)
            inside = half - np.abs(d)
            body = smoothstep(inside, -2, 5)
            veins = np.exp(-(d / 2.4) ** 2) + .55 * np.exp(-((np.abs(np.sin((p - np.abs(d) * .9) / long * 14)) * 9) / 2.2) ** 2)
            patchy = .55 + .45 * smoothstep(noise(rng, *dx.shape, max(3, 40 * self.u), 3), -.6, .5)
            self.film(body * patchy * (.42 + .30 * veins) + .75 * np.exp(-(inside / 4) ** 2) * patchy, (.52, .30, .12), .50 * k ** .5, box)
            self.film(np.exp(-(d / 3.2) ** 2) * (p < -long * .9) * (p > -long * 1.2), (.5, .3, .12), .4 * k, box)

    def mossed(self, k):
        patch = smoothstep(self.field(360, 4) + .9 * np.exp(-self.deep / 170), .42, 1.2)
        self.film(patch * (.7 + .4 * self.field(24, 3)), (.46, .54, .27), .54 * k)

    def salted(self, k):
        """Sea spray: pale wandering crusts and a scatter of grains."""
        for _ in range(1 + int(round(2 * k))):
            q = self.field(700, 4) * 420 + self.deep - self.rng.uniform(120, 330)
            here = smoothstep(self.field(800, 2), -.1, .6)
            self.veil(np.exp(-(q / 5) ** 2) * here * (.6 + .5 * self.field(18, 2)), (.95, .93, .88), .50 * k * min(1, .15 + self.share))   # cloth hardly crusts
            self.veil((q < 0) * np.exp(np.clip(q, -600, 0) / 60) * here, (.93, .91, .86), .13 * k)
        self.veil(self.specks(420 * k * self.share, .9, 3.2), (.97, .96, .92), .60 * k)

    def sulphured(self, k):
        patch = smoothstep(self.field(420, 4) + .5 * np.exp(-self.deep / 260), .15, 1.0)
        self.film(patch, (.90, .80, .28), .32 * k)
        self.film(np.exp(-((patch - .5) / .05) ** 2), (.72, .58, .18), .17 * k)

    def frosted(self, k):
        """Rime creeping in from the edges, over paper gone cold."""
        rng = self.rng
        grey = self.rgb.mean(2, keepdims=True)
        self.rgb += (grey - self.rgb) * .22 * k
        self.film(np.ones_like(self.deep), (.84, .93, 1.0), .42 * k)
        near = np.exp(-self.deep / 170)
        self.veil(near * (.75 + .5 * self.field(120, 4)), (.90, .95, .99), .50 * k)
        half = 2 if self.u > .7 else 1                           # the crystals, on a coarser plate
        ice = np.zeros((self.h // half, self.w // half), np.uint8)
        unit = self.u / half

        def grow(x, y, a, long, wide, depth):
            n = max(3, int(long / 9))
            for i in range(n):
                a += rng.normal(0, .02)
                x1, y1 = x + math.cos(a) * long / n * unit, y + math.sin(a) * long / n * unit
                cv2.line(ice, (int(x * 8), int(y * 8)), (int(x1 * 8), int(y1 * 8)), int(255 * min(1, wide)), max(1, int(round(wide * 2.2 * unit))), cv2.LINE_AA, 3)
                x, y = x1, y1
                if depth and i:
                    for side in (-1, 1):
                        if rng.random() < .8:
                            grow(x, y, a + side * 1.05, (long * .42 * (1 - i / n) + 3) * rng.uniform(.5, 1.1), wide * .7, depth - 1)

        corners = [(rng.uniform(.0, 1), rng.uniform(.0, 1)) for _ in range(3)]
        rims = np.argwhere((self.deep > 2) & (self.deep < 9))
        for _ in range(int(900 * k * max(.10, self.share))):
            py, px = rims[rng.integers(len(rims))]
            cx, cy = corners[rng.integers(3)]                    # thicker towards a few places
            if rng.random() < .10 + math.hypot(px / self.w - cx, py / self.h - cy) * .9:
                continue
            a = math.atan2(self.h / 2 - py, self.w / 2 - px) + rng.normal(0, .5)
            grow(px / half, py / half, a, 22 + 150 * rng.random() ** 2.2, rng.uniform(.45, .9), 2)
        ice = cv2.resize(blur(ice.astype(np.float32) / 255, .6), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        ice *= .35 + .65 * np.exp(-self.deep / 260)
        self.rgb *= 1 - (.13 * k * np.roll(ice, int(2 * self.u) + 1, (0, 1)))[..., None]
        self.veil(blur(ice, 5 * self.u), (.93, .97, 1.0), .45 * k ** .5)
        self.veil(ice, (.97, .99, 1.0), .60 * k ** .5)


def weather(picture, climate, name, lettering=(), seed=None, strength=1.0, unit=None):
    """Wear one finished object. Returns its colours and alpha as floats.

    `unit` sets the size of the marks, in pixels, for something smaller than a whole map.
    """
    h, w = picture.height, picture.width
    calm = np.ones((h, w), np.float32)
    for x, y, bw, bh in lettering:
        calm[int(max(0, y)):int(y + bh), int(max(0, x)):int(x + bw)] = .40
    q = 16
    calm = cv2.resize(blur(cv2.resize(calm, (w // q + 1, h // q + 1), interpolation=cv2.INTER_AREA), 3), (w, h), interpolation=cv2.INTER_LINEAR)
    s, c = Sheet(picture, seeded(name, "weather", seed), calm, unit), climate or Climate()
    k = float(np.clip(strength, 0, 2))
    before = s.rgb.copy()
    # Old wear first, then what soaked in, then what settled on top.
    s.handled(k)
    for amount, does in ((c.sun, s.sunned), (c.moss, s.mossed), (c.damp, s.mildewed), (c.sulphur, s.sulphured), (c.wet, s.rained_on), (c.leaf, s.leafed)):
        if amount > .05:
            does(amount * k)
    if c.dirt > .05:
        s.dirtied(c.dirt * k, c.soil)
    for amount, does in ((c.salt, s.salted), (c.ash, s.ashen)):
        if amount > .05:
            does(amount * k)
    # However much piles up, the middle of the sheet stays bright enough to read.
    floor = before * .70 * smoothstep(s.deep, 20, 260)[..., None]
    s.rgb = np.maximum(s.rgb, floor)
    for amount, does in ((c.snow, s.frosted), (c.singe, s.singed)):
        if amount > .05:
            does(amount * k)
    # Lettering is ink darker than the paper round it: keep most of that difference.
    def around(a):
        n = max(1, int(14 * s.u))
        tiny = cv2.resize(a, (w // n + 1, h // n + 1), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.dilate(tiny, np.ones((3, 3))), (w, h), interpolation=cv2.INTER_LINEAR)

    old, new = before.mean(2), s.rgb.mean(2)
    was = np.clip(old / np.maximum(around(old), .05), 0, 1)
    now = np.clip(new / np.maximum(around(new), .05), 0, 1)
    ink = smoothstep(1 - was, .22, .5) * smoothstep(1 - calm, .12, .45)
    keep = np.minimum(1, (was + .10) / np.maximum(now, .02))
    s.rgb *= (1 - ink * (1 - keep))[..., None]
    return np.clip(s.rgb, 0, 1), np.clip(s.alpha, 0, 1)


def describe(c):
    """A few words for the log."""
    if c is None:
        return "ordinary wear"
    words = dict(sun="sun-bleached", wet="rained on", damp="mildewed", ash="ashen", snow="frosted", singe="singed", leaf="leaf-stained",
                 moss="mossy", salt="salt-stained", sulphur="sulphur-stained", dirt="dirt")
    found = sorted(((getattr(c, k), v) for k, v in words.items() if getattr(c, k) >= .3), reverse=True)
    return f"{c.name}: " + ", ".join(v for _, v in found[:5])
