#!/usr/bin/env python3
"""
wikimap.py - turn UESP "Tamriel Rebuilt" location maps into aged paper maps
and package them as a map pack for Wayfarer's Atlas (OpenMW) or
Map and Compass (MWSE).

    python wikimap.py "Bal Foyen"
    python wikimap.py "Bal Foyen" Teyn "Old Ebonheart" --pack "TR Town Maps"
    python wikimap.py --html page.html --image map.jpg "Bal Foyen"      # offline

See README.md for the marker editor and all of the options.
"""
import argparse, base64, http.client, io, itertools, json, math, re, shutil, ssl, struct, subprocess, sys, time
import urllib.error, urllib.parse, urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path

import certifi
import cv2
import numpy as np
from bs4 import BeautifulSoup, NavigableString
from PIL import Image, ImageDraw, ImageFont

import bestiary                                                  # noqa: F401 (it adds to fillers)
import fillers
from cartouche import ORNAMENTS, engrave, reach
from compasses import grand_compass, rhumbs, rough_compass
from headers import DOODLES, POOLS, TALL, Quill
import colovia, skyrim                                           # noqa: F401 (they add their themes)
from crests import find_crest
from weather import climate_of, describe, region_colour, weather
from themes import (SEALS, SS, THEMES, blur, by_hand, compass_by_hand, disc, draw_seal, halo, in_city_colour, key_colours, legible, make_paper, muted, noise, polar, seeded, smoothstep,
                    theme_for, vary)

HERE = Path(__file__).resolve().parent
WIKI = "https://en.uesp.net/wiki/"
USER_AGENT = "wikimap.py/1.0 (personal Morrowind paper-map generator)"



def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# Wiki: fetching and parsing
# --------------------------------------------------------------------------

@dataclass
class WikiMap:
    title: str
    region: str
    image_url: str
    page_url: str
    slug: str
    key: list = field(default_factory=list)      # [(label, name), ...]
    groups: dict = field(default_factory=dict)   # {first label: heading above it}
    marks: list = field(default_factory=list)    # numbers layered on with HTML
    banner_url: str = ""
    alignment: str = ""
    skip: bool = False
    section: int = 0
    parts: list = field(default_factory=list)    # all the views on this sheet, as WikiMaps
    rustic: bool = False                         # small places get a cheap hand-drawn map
    one_line: bool = False                       # room for the whole name in one row
    metropolis: bool = False                     # the largest cities get a wax seal
    sources: list = field(default_factory=list)  # other pictures that this one is put together from
    city: bool = False                           # cities of any size have a colour of their own
    town: str = ""                               # page name, shared by all maps of a place
    district: str = ""                           # what this map shows, if not the whole town
    quarter: str = ""                            # the part of a city whose own page this is from
    combined: bool = False                       # the parts keep keys (and numbers) of their own


_last_request = 0.0


RETRY_AFTER = (5, 20)       # seconds to wait before trying a failed download again


def passing(e):
    """Whether a download failed in a way that may be over in a moment."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code in (408, 429) or e.code >= 500
    return not isinstance(getattr(e, "reason", e), ssl.SSLCertVerificationError)


def fetch(url, cache, refresh=False):
    """GET with an on-disk cache, a pause between requests, and more tries if the wiki stalls."""
    global _last_request
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / re.sub(r"[^\w.-]+", "_", url.split("://", 1)[1])
    if path.exists() and not refresh:
        return path.read_bytes()
    time.sleep(max(0.0, 2.0 - (time.time() - _last_request)))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    # pyenv and python.org builds on macOS often have no certificate store of their own.
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(certifi.where())
    for wait in RETRY_AFTER + (None,):
        try:
            with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
                data = r.read()
            break
        except (OSError, http.client.HTTPException) as e:        # timeouts and lost connections among them
            if wait is None or not passing(e):
                raise
            log(f"  download failed ({e}); trying again in {wait} seconds")
            time.sleep(wait)
        finally:
            _last_request = time.time()
    path.write_bytes(data)
    return data


# Where the pages of each part of the world are kept: Tamriel Rebuilt, the base game,
# Project Cyrodiil, Skyrim: Home of the Nords, and the base game's two expansions.
PROVINCES = dict(rebuilt="Tamriel_Rebuilt:", morrowind="Morrowind:", cyrodiil="Project_Tamriel:Cyrodiil/",
                 skyrim="Project_Tamriel:Skyrim/", tribunal="Tribunal:", bloodmoon="Bloodmoon:")
# The expansions' settlements, with their tiers. Their lists on the wiki have no headings to go by, and nothing will be added to them.
EXPANSIONS = dict(tribunal={"Mournhold": 2}, bloodmoon={"Raven Rock": 5, "Skaal Village": 6, "Thirsk": 6, "Fort Frostmoth": 7})
MOURNHOLD = ("Temple Courtyard", "Godsreach", "Great Bazaar", "Plaza Brindisi Dorom", "Royal Palace")      # its parts have pages of their own
NOT_FREE = ("TR-map-Mournhold.jpg",)                             # a scan of the map that came with the game, which is Bethesda's


def page_url(name, province="rebuilt"):
    if name.startswith(("http://", "https://")):
        return name.split("#")[0]
    if name.lower().startswith(("cyrodiil/", "skyrim/")):
        province, name = name.split("/", 1)
        province = province.lower()
    if ":" not in name:
        name = PROVINCES[province] + name
    return WIKI + urllib.parse.quote(name.replace(" ", "_"), safe=":/_(),'")


def province_of(url):
    there = urllib.parse.unquote(url).lower()
    return next((q for q in PROVINCES if "/" + PROVINCES[q].lower() in there), "rebuilt")


def plain_name(name):
    """A page name for people: "Vivec_(city)" is simply Vivec."""
    return re.sub(r"\s*\((city|town|village|place)\)$", "", name.replace("_", " "))


def squash(name):
    """For comparing names, so that Aldruhn finds Ald'ruhn."""
    return re.sub(r"[^a-z0-9]", "", plain_name(name).lower())


def full_size(src):
    """Turn a MediaWiki thumbnail URL into the URL of the original upload."""
    if src.startswith("//"):
        src = "https:" + src
    m = re.match(r"(.*)/thumb/(.+)/[^/]*px-[^/]+$", src)
    return f"{m[1]}/{m[2]}" if m else src


KEY_LINE = re.compile(r"^(\d{1,3}[a-z]?|[A-Z]\d{0,2})\s*[.):\u2013-]\s*(\S.*)$")
KEY_LOOSE = re.compile(r"^(\d{1,3})\s+([^\W\d].*)$")
KEY_BARE = re.compile(r"^(\d{1,3}[a-z]?)\s*[.):]?$")
# Not marker icons, nor the shop plans of single floors on the canton pages.
MAP_IMG = re.compile(r"(?<!-icon)-map-(?![^/]*[_ ]Services\.)", re.I)
BANNER_IMG = re.compile(r"-banner-", re.I)
# Places nobody would have drawn and sold a map of.
UNDERGROUND = re.compile(r"(?<![a-z])(sewers?|catacombs?|crypts?|tombs?|burials?|underworks|undercroft|underground|"
                         r"tunnels?|dungeons?|caves?|caverns?|grotto(e?s)?)(?![a-z])", re.I)
BLOCKS = {"p", "div", "table", "tbody", "tr", "td", "th", "caption", "ul", "ol", "li",
          "dl", "dt", "dd", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6", "center"}


# --- numbers layered over the image with HTML ------------------------------

def css_of(node):
    out = {}
    for part in (node.get("style") or "").split(";"):
        k, sep, v = part.partition(":")
        if sep:
            out[k.strip().lower()] = v.replace("!important", "").strip().lower()
    if "margin" in out:
        v = out["margin"].split()
        out.setdefault("margin-top", v[0])
        out.setdefault("margin-left", v[3] if len(v) > 3 else v[min(1, len(v) - 1)])
    if "inset" in out:
        v = out["inset"].split()
        out.setdefault("top", v[0])
        out.setdefault("left", v[3] if len(v) > 3 else v[min(1, len(v) - 1)])
    return out


def css_len(value, base):
    """A CSS length in pixels (px, %, em and calc), or None for auto."""
    if not value or value == "auto":
        return None
    unit = {"px": 1.0, "%": base / 100.0, "em": 12.7, "rem": 12.7, "pt": 4 / 3, "": 1.0}
    expr = re.sub(r"(\d*\.?\d+)\s*(px|%|rem|em|pt|)",
                  lambda m: f"({float(m[1]) * unit[m[2]]:.6f})", value.replace("calc", ""))
    if not re.fullmatch(r"[\d\s.()+*/-]+", expr):
        return None
    try:
        return float(eval(expr, {"__builtins__": {}}))           # digits and operators only
    except (SyntaxError, ZeroDivisionError, TypeError):
        return None


def number_attr(node, name):
    m = re.match(r"\s*(\d+)", str(node.get(name) or ""))
    return float(m[1]) if m else None


def read_overlay(img):
    """Numbers positioned over a map image by HTML, as fractions of its width.

    Returns (marks, wrapper). Each mark is dict(n, x, y, name).
    """
    dw = number_attr(img, "width")
    if dw is None:
        m = re.search(r"/(\d+)px-", img.get("src") or "")
        dw = float(m[1]) if m else None
    if not dw:
        return [], None
    dh = number_attr(img, "height") or dw

    def placed(node):
        return css_of(node).get("position") == "absolute"

    # The wrapper is the closest ancestor that also holds the layered elements.
    wrap = None
    for a in img.parents:
        if a.name in ("body", "html", "[document]") or a.get("id") == "mw-content-text":
            break
        if sum(placed(n) for n in a.find_all(True)) >= 2:
            wrap = a
            break
    if wrap is None:
        return [], None

    def chain(node):
        """The node and its ancestors, up to but not including the wrapper."""
        while node is not None and node is not wrap:
            yield node
            node = node.parent

    def box(node):
        """Size of the block that a node's percentages refer to."""
        for a in node.parents:
            if a is wrap or a is None:
                break
            c = css_of(a)
            if c.get("position") in ("absolute", "relative"):
                w, h = css_len(c.get("width"), dw), css_len(c.get("height"), dh)
                if w and "%" not in c.get("width", ""):
                    return w, h or dh
        return dw, dh

    def locate(node):
        x = y = 0.0
        while node is not None and node is not wrap:
            c = css_of(node)
            bw, bh = box(node)
            w, h = css_len(c.get("width"), bw) or 0, css_len(c.get("height"), bh) or 0
            if c.get("position") in ("absolute", "relative"):
                left, top = css_len(c.get("left"), bw), css_len(c.get("top"), bh)
                right, bottom = css_len(c.get("right"), bw), css_len(c.get("bottom"), bh)
                absolute = c["position"] == "absolute"
                if left is not None:
                    x += left
                elif right is not None:
                    x += bw - right - w if absolute else -right
                if top is not None:
                    y += top
                elif bottom is not None:
                    y += bh - bottom - h if absolute else -bottom
            x += css_len(c.get("margin-left"), bw) or 0
            y += css_len(c.get("margin-top"), bw) or 0
            t = re.search(r"translate\(([^,)]+)(?:,([^)]+))?\)", c.get("transform", ""))
            if t:
                x += css_len(t[1].strip(), w) or 0
                y += css_len((t[2] or "0").strip(), h) or 0
            node = node.parent
        return x, y

    def centre(icon):
        x, y = locate(icon)
        w, h = number_attr(icon, "width") or 0, number_attr(icon, "height") or 0
        for a in icon.parents:                                   # icon centred in a wider box
            if a is wrap:
                break
            c = css_of(a)
            aw = css_len(c.get("width"), dw)
            if c.get("text-align") == "center" and aw and aw > w:
                return x + aw / 2, y + h / 2
        return x + w / 2, y + h / 2

    def over_map(node):
        return any(placed(a) for a in chain(node))

    ox, oy = locate(img)
    marks, icon, bare = [], None, []
    for n in list(wrap.descendants):
        if n is img:
            continue
        if getattr(n, "name", None) == "img" and over_map(n):
            link = n.find_parent("a")
            title = (link.get("title") if link else None) or n.get("title") or n.get("alt") or ""
            holder = next((a["title"] for a in chain(n.parent) if a.get("title")), "")
            icon = dict(xy=centre(n), name=title or holder)
            if "-icon-" in (n.get("src") or ""):
                bare.append(dict(icon, words=[]))
        elif type(n) is NavigableString and over_map(n.parent):
            text = re.sub(r"\s+", " ", str(n)).strip().rstrip(".):")
            if not re.fullmatch(r"\d{1,3}[a-z]?|[A-Z]", text):
                if bare and text:
                    bare[-1]["words"].append(text)
                continue
            title = next((a["title"] for a in chain(n.parent) if a.get("title")), "")
            x, y = icon["xy"] if icon else locate(n.parent)
            marks.append(dict(n=text, x=(x - ox) / dw, y=(y - oy) / dw,
                              name=(icon or {}).get("name") or title))
            icon = None
    if not marks:                                                # icons without numbers: number them
        for b in bare:
            name = " ".join(b["words"]) or re.sub(r"^(File:|(Project[ _]Tamriel|Tamriel[ _]Rebuilt|Morrowind):(\w+/)?)", "", b["name"])
            if len(name) > 1 and not re.search(r"\.(png|gif|jpg|svg)$", name, re.I):
                marks.append(dict(x=(b["xy"][0] - ox) / dw, y=(b["xy"][1] - oy) / dw, name=name, bare=True))
        marks.sort(key=lambda k: (round(k["y"] * 6), k["x"]))    # in reading order
        for i, k in enumerate(marks, 1):
            k["n"] = str(i)
    inside = [k for k in marks if -0.02 <= k["x"] <= 1.02 and -0.02 <= k["y"] <= dh / dw + 0.02]
    spots = {(round(k["x"], 3), round(k["y"], 3)) for k in inside}
    if len(inside) < 2 or len(inside) < 0.8 * len(marks) or len(spots) < 0.5 * len(inside):
        return [], wrap                                          # positions not understood
    return inside, wrap


def lift_overlay(img):
    """Read the layered numbers, then remove them so they don't pollute the key."""
    marks, wrap = read_overlay(img)
    if wrap is not None:
        for n in wrap.find_all(True):
            if n.decomposed or n is img or any(d is img for d in n.descendants):
                continue
            if css_of(n).get("position") == "absolute":
                n.decompose()
        if not marks:
            log("note: this map has layered elements whose positions weren't understood")
            return None
    return marks


def page_events(body):
    """Flatten a page to ("img", src), ("head", text) and ("line", number, text)."""
    events, buf, number = [], [], [None]

    def flush():
        text = re.sub(r"\s+", " ", "".join(buf)).strip()
        buf.clear()
        if text:
            events.append(("line", number[0], text))
            number[0] = None

    def walk(node, counter=None):
        for c in node.children:
            if isinstance(c, NavigableString):
                if type(c) is NavigableString:                   # not comments
                    buf.append(str(c))
                continue
            if c.name in ("style", "script") or "mw-editsection" in (c.get("class") or []):
                continue
            if c.name == "img":
                src = next((c[a] for a in ("src", "data-src") if MAP_IMG.search(c.get(a) or "") or c.get(a) and c.get("data-map")), None)
                if src:
                    flush()
                    events.append(("img", src, c))
                continue
            if c.name in ("h1", "h2"):
                flush()
                walk(c)
                text = re.sub(r"\s+", " ", "".join(buf)).strip()
                buf.clear()
                events.append(("head", text))
                continue
            block = c.name in BLOCKS
            if block:
                flush()
            if c.name == "ol":
                try:
                    walk(c, [int(c.get("start") or 1)])
                except ValueError:
                    walk(c, [1])
            elif c.name == "li" and counter is not None:
                if (c.get("value") or "").isdigit():
                    counter[0] = int(c["value"])
                number[0] = str(counter[0])
                counter[0] += 1
                walk(c)
                flush()
                number[0] = None
            else:
                walk(c, counter)
            if block:
                flush()

    walk(body)
    flush()
    return events


def key_from(events):
    """Pull "number, name" pairs out of a run of events."""
    return key_and_groups(events)[0]


CANTONS = dict(F="Foreign Quarter", H="Hlaalu", R="Redoran", A="Arena", T="Telvanni", D="St. Delyn", O="St. Olms",
               M="Temple", P="Palace of Vivec")


def key_and_groups(events):
    """The key, plus district headings such as "Market Quarter" within it."""
    pairs, pending = [], None
    heads, lone = [], []                                         # heading runs, and what they precede
    for ev in events:
        if ev[0] != "line":
            if ev[0] == "head":
                lone.append(ev[1])
            continue
        _, num, text = ev
        m = KEY_LINE.match(text) or (KEY_LOOSE.match(text) if num is None else None)
        if m:
            label, name, pending = m[1], m[2], None
        elif num is not None:
            label, name, pending = num, text, None
        elif KEY_BARE.match(text):                               # number in a cell of its own
            pending = KEY_BARE.match(text)[1]
            continue
        elif pending:
            label, name, pending = pending, text, None
        else:
            lone.append(text)
            continue
        if lone:
            heads.append((label, lone))
            lone = []
        # Several entries run together on one line: "1. Temple 2. Tavern".
        while label.isdigit():
            nxt = str(int(label) + 1)
            parts = re.split(r"\s+%s\s*[.):]\s*" % nxt, name, maxsplit=1)
            if len(parts) < 2:
                break
            pairs.append((label, parts[0]))
            label, name = nxt, parts[1]
        pairs.append((label, name))
    seen = {}
    for label, name in pairs:
        seen.setdefault(label, name.strip())
    key = list(seen.items())
    if key and all(k.isdigit() for k, _ in key):
        key.sort(key=lambda k: int(k[0]))
    # A heading counts when it alone stands between two entries. A table that lists all
    # its headings in one row gives a single run, which can't be matched to columns.
    groups = {lab: run[-1].rstrip(":") for i, (lab, run) in enumerate(heads)
              if (i == 0 or len(run) == 1) and len(run[-1]) <= 40}
    coded = [k for k, _ in key if re.match(r"[A-Z]\d", k)]
    if len(coded) > 9 and len(coded) == len(key):                # Vivec's go by canton: F1, F2, H1...
        first = {}
        for k in coded:
            first.setdefault(k[0], k)
        return sorted(key, key=lambda q: (list(first).index(q[0][0]), int(q[0][1:]))), \
            {k: CANTONS.get(letter, letter) for letter, k in first.items()}
    if len(groups) != len(heads):
        return key, {}
    kept, last = {}, None                                        # "Buildings (cont.)" is no new section
    for lab, head in groups.items():
        head = re.sub(r"\s*\(cont(inued|'d|d)?\.?\)\s*$", "", head, flags=re.I).rstrip(" :")
        if head.lower() != last:
            kept[lab], last = head, head.lower()
    return key, kept if len(kept) > 1 else {}


# Whose places these are, where Skyrim's pages leave it blank.
SKYRIM_FOLK = {"Mairager": "Reachmen", "Merduibh": "Reachmen", "Gilded-Shield Estate": "Kingdom of the Reach"}


def odd_map(body):
    """Mark a map with a file name of its own kind, such as "Screenshot (1).png".

    It counts if it is the one big picture under the heading "Maps".
    """
    head = next((h for h in body.find_all(["h2", "h3"]) if re.match(r"\s*maps?\s*($|\[)", h.get_text(" "), re.I)), None)
    big = []
    for el in head.find_all_next(["h2", "img"]) if head else []:
        if el.name == "h2":
            break
        if "-icon-" not in (el.get("src") or "-icon-") and "-logo-" not in el["src"] and (number_attr(el, "width") or 0) >= 200:
            big.append(el)
    if len(big) == 1:
        big[0]["data-map"] = "1"


def is_underground(img, url, title):
    """Whether a map's file name or the heading above it says sewers, catacombs and so on."""
    if UNDERGROUND.search(title):                                # the page itself was asked for
        return False
    stem = urllib.parse.unquote(url.rsplit("/", 1)[-1]).rsplit(".", 1)[0].replace("_", " ")
    stem = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)              # OldEbonheartSewers
    head = img.find_previous(["h2", "h3", "h4"])
    return bool(UNDERGROUND.search(stem) or (head and UNDERGROUND.search(head.get_text(" "))))


KEY_CAPTION = re.compile(r"^(?:map\s*)?key\s*[-\u2013\u2014:]\s*(\S.{1,48})$", re.I)
SMALL = 10                  # a map with this many entries or fewer looks for company
FULL = 60                   # entries on a combined sheet, at most
LONG_KEY = 20               # a key without sections and with more entries than this changes colour...
BAND = 10                   # ...every so many of them
HAND_INK = 0.87             # how solid the title, compass and fillers are on a hand-drawn map
FILL_COLOUR = 0.7           # how much of its colour a filled marker keeps; 1 is as vivid as the key


def quarter_links(html, url):
    """Pages holding the maps of a city's quarters, as [(name, url)].

    Cities in Cyrodiil have one overview on their own page, and under Maps a list of links
    such as "Garden Quarter - Maps" that lead to the #Maps section of other pages.
    """
    body = BeautifulSoup(html, "html.parser").select_one("#mw-content-text")
    found = {}
    for a in body.find_all("a", href=True) if body else []:
        there, _, anchor = a["href"].partition("#")
        there = urllib.parse.urljoin(url, there)
        if re.match(r"maps?$", anchor, re.I) and there != url and province_of(there) == province_of(url) \
                and "redlink=1" not in there and re.search(r"/wiki/", there):
            found.setdefault(there, urllib.parse.unquote(there.rsplit("/", 1)[-1]).split(":")[-1].replace("_", " "))
    return [(name, there) for there, name in found.items()]


def canton_pages(args):
    """The pages of Vivec's cantons, from the list of places."""
    try:
        return [(plain_name(name), page_url(name, "morrowind")) for name, _, part, there in list_places(args, "morrowind") if part and there]
    except Exception as e:
        log(f"  couldn't read the list of cantons ({e})")
        return []


def join_vivec(maps, name):
    """Canton pages have no infobox: their house is in the name, and the rest is Vivec's."""
    for m in maps:
        for q in [m] + m.parts:
            q.region = q.region or "Ascadian Isles"
            q.alignment = q.alignment or (name if theme_for(name) else "Tribunal Temple")
    return join_city(maps, "Vivec", name)


def join_mournhold(maps, name=""):
    """The pages of Tribunal's city don't say where it is or whose: it is the heart of Almalexia, and the Temple's."""
    for m in maps:
        for q in [m] + m.parts:
            q.region, q.alignment = "Almalexia", "Tribunal Temple"
    return join_city(maps, "Mournhold", name) if name else maps


PAPER, WRITING = (198, 222, 232), (30, 36, 46)                   # blue, green, red


def on_paper(img, writing=True):
    """A plan cut out against black, as Mournhold's are, laid on light paper. The white writing and lines beside it turn to
    ink, or go. Returns the picture and where the plan itself is."""
    grey = img.max(2)
    n, part, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8(grey > 26), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    light = np.bincount(part.ravel(), (grey > 150).ravel(), n) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > .0022 * grey.size and light[i] < .5]
    keep = np.uint8(np.isin(part, big))
    rim = cv2.dilate(keep, np.ones((13, 13), np.uint8)) & np.uint8((grey > 10) & (cv2.dilate(np.uint8(grey > 110), np.ones((5, 5), np.uint8)) == 0))
    keep = cv2.morphologyEx(keep | cv2.morphologyEx(rim, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))      # dark walls too
    m, area, size, _ = cv2.connectedComponentsWithStats(np.uint8(keep == 0))
    keep[(area > 0) & (size[area, cv2.CC_STAT_AREA] < .01 * grey.size)] = 1     # what is dark inside a building stays
    ink = (grey.astype(np.float32) / 255 * writing)[..., None]
    paper = np.array(PAPER, np.float32) * (1 - ink) + np.array(WRITING, np.float32) * ink
    k = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), .8)[..., None]
    return np.uint8(np.clip(img * k + paper * (1 - k), 0, 255)), keep > 0


def mournhold_part(img, keyed):
    """One of Mournhold's parts. A plan with a key needs no writing beside it. The others keep theirs, but for the legend and
    the signature in their corners, and get bare paper at the sides, so that the compass finds a place clear of it."""
    if keyed:
        return on_paper(img, False)[0]
    img, (h, w) = img.copy(), img.shape[:2]
    legend = img[:int(.10 * h), int(.87 * w):]
    if np.median(legend) < 8 and (legend.max(2) > 150).any() and (cv2.cvtColor(legend, cv2.COLOR_BGR2HSV)[..., 1][legend.max(2) > 200] > 150).mean() > .1:
        legend[:] = 0                                            # the yellow square of "Doorway"
    img[int(.93 * h):, int(.70 * w):] = 0
    out = on_paper(img)[0]
    side = int(.20 * w)
    return cv2.copyMakeBorder(out, int(.03 * h), int(.03 * h), side, side, cv2.BORDER_CONSTANT, value=PAPER)


def mournhold_whole(plans):
    """The city as one picture, from the plans of its five parts, {name: picture}, set out as on the wiki's small TR-map-Mournhold_02."""
    S = 5                                                        # to one pixel of that one
    where = {"Temple Courtyard": (79, 2, 375, 188), "Godsreach": (8, 162, 195, 306), "Great Bazaar": (256, 162, 440, 306),
             "Plaza Brindisi Dorom": (126, 272, 326, 406), "Royal Palace": (202, 194, 249, 250)}
    names = {"Temple Courtyard": (92, 10, "Temple"), "Godsreach": (42, 140, "Godsreach"), "Great Bazaar": (404, 146, "Great Bazaar"),
             "Plaza Brindisi Dorom": (386, 372, "Plaza|Brindisi Dorom"), "Royal Palace": (412, 98, "Royal Palace")}
    out = Image.new("RGB", (452 * S, 424 * S), PAPER[::-1])
    d = ImageDraw.Draw(out)
    for line in (((141, 147), (101, 187)), ((311, 147), (351, 187)), ((99, 281), (166, 304)), ((349, 281), (284, 304)), ((226, 184), (226, 198)), ((226, 246), (226, 276)),
                 ((250, 196), (376, 104))):                      # the gates lead across; and a line to the palace
        d.line([(x * S, y * S) for x, y in line], fill=WRITING[::-1], width=S if line[0] != (250, 196) else 2)
    for name, (x0, y0, x1, y1) in where.items():
        img = plans[name]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        blue, green, red = (img[..., i].astype(int) for i in range(3))
        mark = (hsv[..., 1] > 150) & (hsv[..., 2] > 150)         # doors and people
        mark |= (red > 90) & (green < 45) & (blue < 45) & (cv2.dilate(np.uint8((blue > 170) & (green > 170)), np.ones((15, 15))) > 0)      # figures...
        mark |= (np.minimum(blue, green) > 135) & (blue - red > 12) & (hsv[..., 1] < 120)         # ...and the glow round them
        mark |= cv2.morphologyEx(np.uint8(img.min(2) > 215), cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)) > 0 if name.startswith("Plaza") else False
        clean = cv2.inpaint(img, cv2.dilate(np.uint8(mark), np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA)
        flat, there = on_paper(clean, False)
        n, part, stats, mid = cv2.connectedComponentsWithStats(np.uint8(there))
        h, w = there.shape                                       # the palace's plan shows its halls too; the courtyard is in the middle
        i = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA] if name != "Royal Palace" else -np.hypot(mid[i][0] - w * .53, mid[i][1] - h * .47))
        x, y, a, b = stats[i, :4]
        cut = lambda q, how: cv2.resize(q[y:y + b, x:x + a], ((x1 - x0) * S, (y1 - y0) * S), interpolation=how)
        out.paste(Image.fromarray(cut(flat, cv2.INTER_AREA)[..., ::-1]), (x0 * S, y0 * S), Image.fromarray(cut(np.uint8(part == i) * 255, cv2.INTER_LINEAR)))
    font = ImageFont.truetype(str(HERE / "fonts" / "IMFellEnglish-Regular.ttf"), 13 * S)
    for x, y, text in names.values():
        for k, line in enumerate(text.split("|")):
            d.text((x * S, (y + 13 * k) * S), line, font=font, fill=WRITING[::-1], anchor="mm")
    return np.asarray(out)[..., ::-1].copy()


def join_city(maps, city, page_title):
    """Make the maps on a quarter's page belong to its city.

    They take the city's name, and with it the paper, header and the rest that all maps of
    one place share. The quarter becomes the subtitle.
    """
    part = re.sub(r"^%s\s+" % re.escape(city), "", page_title, flags=re.I).strip() or page_title
    for m in maps:
        for q in m.parts if m.combined else []:                  # the views on a shared sheet
            q.district = part if q.district in ("", page_title) else q.district
        m.title, m.town, m.quarter = city, city.replace(" ", "_"), part
        if m.combined:
            m.slug = f"{city} {part}".replace(" ", "_")
            m.district = part
        else:
            more = "" if m.district.lower() in ("", part.lower(), page_title.lower()) else m.district
            m.district = f"{part}, {more}" if more else part
            m.slug = f"{city} {part} {more}".strip().replace(" ", "_")
    return maps


def city_of(m, tiers):
    """The city a page's map belongs to, going by a file name like PC3-map-Anvil_Garden_Quarter."""
    stem = urllib.parse.unquote(m.image_url.rsplit("/", 1)[-1]).rsplit(".", 1)[0]
    stem = re.split(r"-map-", stem, flags=re.I)[-1].replace("_", " ").lower()
    title = m.page_url and urllib.parse.unquote(m.page_url.rsplit("/", 1)[-1]).split(":")[-1].replace("_", " ").lower()
    for name, tier in sorted(tiers.items(), key=lambda q: -len(q[0])):
        if tier <= 4 and stem.startswith(name + " ") and title != name:
            return " ".join(w.capitalize() for w in name.split())
    return ""


def district_of(events, image_url, town):
    """The part of town a map shows, from its key's caption or else its file name."""
    for ev in events:
        m = ev[0] == "line" and KEY_CAPTION.match(ev[2])
        if m:
            return "" if m[1].strip().lower() == town.lower() else m[1].strip()
    stem = urllib.parse.unquote(image_url.rsplit("/", 1)[-1]).rsplit(".", 1)[0]
    stem = re.split(r"-map-", stem, flags=re.I)[-1]
    stem = re.sub(r"^(town|city|place)[-_ ]", "", stem, flags=re.I)
    stem = re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", re.sub(r"[-_]", " ", stem))
    rest = re.sub(r"^%s\b[\s,]*" % re.escape(town), "", stem, flags=re.I).strip()
    return " ".join(w if w[:1].isupper() else w.capitalize() for w in rest.split())


def combine_small(maps, town):
    """Give very short maps a companion, so a town doesn't need a sheet for three numbers.

    The smallest map joins the next smallest until none is small or the sheets are full.
    """
    def size(m):
        return sum(len(q.key) for q in m.parts) if m.combined else len(m.key)

    order = {id(m): i for i, m in enumerate(maps)}
    while True:
        able = sorted((m for m in maps if m.key and (m.combined or not m.parts)), key=size)
        if len(able) < 2 or size(able[0]) > SMALL or size(able[0]) + size(able[1]) > FULL:
            return maps
        a, b = able[:2]
        parts = sorted((q for m in (a, b) for q in (m.parts or [m])), key=lambda q: order[id(q)])
        if len(parts) > 4:
            return maps
        new = WikiMap(town, a.region, parts[0].image_url, a.page_url, "", key=parts[0].key,
                      banner_url=a.banner_url, alignment=a.alignment, parts=parts, combined=True)
        order[id(new)] = order[id(parts[0])]
        maps = sorted([m for m in maps if m is not a and m is not b] + [new], key=lambda m: order[id(m)])


def share_sheets(maps, limit=120):
    """Put views that share one key onto one sheet.

    A town too big for one picture is shown as several with a single key after the last
    (or the first), so a view without a key of its own belongs with its neighbour.
    """
    out, waiting = [], []
    for m in maps:
        last = out[-1] if out else None
        if last and last.key and m.key == last.key and m.section == last.section and not waiting:
            last.parts = (last.parts or [last]) + [m]
        elif not m.key:
            waiting.append(m)
        else:
            if waiting and len(waiting) < 4 and len(m.key) <= limit and all(w.section == m.section for w in waiting):
                m.parts = waiting + [m]
            else:
                out += waiting
            waiting = []
            out.append(m)
    return out + waiting


def parse_page(html, url, underground=False, merge=True):
    """Return the maps on a location page, in page order, each with its key."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("#mw-content-text") or soup
    slug = urllib.parse.unquote(url.rsplit("/", 1)[-1]).split(":", 1)[-1]
    if province_of(url) in ("morrowind", *EXPANSIONS):
        slug = plain_name(slug).replace(" ", "_")
    title = slug.replace("_", " ")

    def field_of(name):
        """A value from the infobox."""
        for row in body.find_all("tr"):
            text = re.sub(r"\s+", " ", row.get_text(" ")).strip()
            hit = re.match(name + r" ?: ?(.{2,120})$", text)
            if hit:
                return re.sub(r"\s*,?\s*\[[-\d, ]+\]$", "", hit[1].strip())  # drop cell coordinates
        return ""

    region, alignment = field_of("Region"), field_of("Alignment")
    if not alignment:                                            # camps have no such field
        lead = " ".join(p.get_text(" ") for p in body.find_all("p", limit=4))
        if re.search(r"\b(Ashlander|Shinathi)", lead) or re.search(r"\b(Ashlander|Shinathi) Camp", title):
            alignment = "Ashlanders"

        elif province_of(url) == "skyrim":
            alignment = SKYRIM_FOLK.get(title, "")

    if title == "Vivec":                                         # "Various", but it is the Temple's city
        alignment = "Tribunal Temple"

    flag = next((i["src"] for i in body.find_all("img") if BANNER_IMG.search(i.get("src") or "")), "")
    banner = full_size(urllib.parse.urljoin(url, flag)) if flag else ""

    if not any(MAP_IMG.search(i.get(a) or "") for i in body.find_all("img") for a in ("src", "data-src")):
        odd_map(body)

    # Layered numbers have to come out before the text of the page is read.
    marks = {id(i): lift_overlay(i) for i in body.find_all("img")
             if not i.decomposed and (i.get("data-map") or MAP_IMG.search(i.get("src") or ""))}
    events = page_events(body)
    pics = [i for i, e in enumerate(events) if e[0] == "img" and not full_size(e[1]).endswith(NOT_FREE)]
    heads = [i for i, e in enumerate(events) if e[0] == "head"]
    maps = []
    for n, i in enumerate(pics):
        start = max([h for h in heads if h < i], default=0)
        ends = [h for h in heads if h > i and not re.search(r"\b(key|legend)\b", events[h][1], re.I)]
        stop = min(ends + pics[n + 1:n + 2] + [len(events)])
        m = WikiMap(title, region, full_size(urllib.parse.urljoin(url, events[i][1])), url, slug)
        m.banner_url, m.alignment = banner, alignment
        m.marks = marks.get(id(events[i][2]), [])
        m.key, m.groups = key_and_groups(events[i:stop])
        if len(m.key) < 2:                                       # a key placed above its map
            m.key, m.groups = key_and_groups(events[max([start] + pics[:n][-1:]):i])
        if len(m.key) >= 2 and m.marks and m.marks[0].get("bare"):  # icons only decorate a map that has a key
            m.marks = []
        if len(m.key) < 2:
            m.key, m.groups = [], {}
            names = {}
            for k in m.marks:                                    # no key: use the marker titles
                name = re.sub(r"^%s\s*[,:]\s*" % re.escape(title), "", k["name"])
                if name and not re.search(r"\.(png|jpg|svg)$|^File:", name, re.I):
                    names.setdefault(k["n"], name)
            m.key = sorted(names.items(), key=lambda k: (len(k[0]), k[0]))
        m.section = start
        m.district = district_of(events[i:stop], m.image_url, title)
        m.skip = not underground and is_underground(events[i][2], m.image_url, title)
        maps.append(m)
    skipped = [m for m in maps if m.skip]
    maps = [m for m in maps if not m.skip]
    if merge:
        maps = share_sheets(maps)

    # Several maps on one page: tell them apart by district.
    town = slug
    if len(maps) > 1:
        for m in maps:
            stem = urllib.parse.unquote(m.image_url.rsplit("/", 1)[-1])
            m.slug = re.split(r"-map-", stem.rsplit(".", 1)[0], flags=re.I)[-1].replace(" ", "_")
        if merge:
            maps = combine_small(maps, title)
        for m in maps:
            if m.combined:
                for n, q in enumerate(m.parts):
                    q.district = q.district or (title if n == 0 else f"View {n + 1}")
                m.district = " and ".join(q.district for q in m.parts) if len(m.parts) < 3 else \
                    ", ".join(q.district for q in m.parts[:-1]) + " and " + m.parts[-1].district
                m.slug = town + "_" + re.sub(r"\W+", "_", m.district).strip("_")
    else:
        for m in maps:
            m.district = ""
    for m in maps:
        m.town = town
        if province_of(url) == "bloodmoon":                      # stars that send the reader to a note on the page
            m.key = [(n, name.rstrip("* ")) for n, name in m.key]
    return maps, skipped


# The wiki's tiers of settlement, for when its list can't be read. Anything else is small.
TIERS = {"narsis": 2, "necrom": 2, "old ebonheart": 2,
         "almas thirr": 3, "bal foyen": 3, "firewatch": 3, "port telvannis": 3}
ROMAN = dict(I=1, II=2, III=3, IV=4, V=5, VI=6, VII=7, VIII=8, IX=9, X=10)


SMALLEST_CITY = 4                                                # Tier V, towns, and below have no colour of their own
LAST_TIER = 7                                                    # outposts; --all stops there
CYRODIIL_TIERS = {"anvil": 2, "brina cross": 5, "charach": 5, "archad": 6, "hal sadek": 6, "marav": 6, "thresvy": 6,
                  "salthearth": 7, "talgiana orchard": 7, "fort heath": 7, "fort telodrach": 7}
MORROWIND_TIERS = {"vivec": 2, "ald'ruhn": 3, "balmora": 3, "caldera": 3, "ebonheart": 3, "molag mar": 3, "sadrith mora": 3}
SKYRIM_TIERS = {"karthwasten": 2, "dragonstar": 4, "karthgad": 5, "haimtir": 6, "ruari": 6}
# Only Tamriel Rebuilt's list has tiers, so the other lists' headings are matched to them.
KINDS = dict(
    cyrodiil=(("metropolis", 2), ("small cit", 4), ("cities", 3), ("towns", 5), ("villages", 6), ("other settlements", 7),
              ("outposts", 7), ("forts", 7)),
    skyrim=(("metropolis", 2), ("cities", 3), ("small cit", 4), ("towns", 5), ("villages", 6), ("other settlements", 7),
            ("major camps", 7), ("outposts", 7), ("forts", 7)),
    # Vvardenfell's "towns" are its cities, the seats of the Great Houses.
    morrowind=(("vivec city", 2), ("towns", 3), ("villages", 6), ("imperial forts", 7), ("house strongholds", 7), ("ashlander camps", 7)),
)


def list_places(args, province="rebuilt"):
    """The settlements on the wiki's list, in its order: (page name, tier, is part of a city, page exists)."""
    if province in EXPANSIONS:
        return [(name, tier, False, True) for name, tier in EXPANSIONS[province].items()]
    soup = BeautifulSoup(fetch(page_url("Places", province), Path(args.cache), args.refresh), "html.parser")
    places, now, seen, city = [], None, set(), False
    for el in soup.find_all(["h1", "h2", "h3", "h4", "li", "a"]):
        if el.name not in ("li", "a"):
            text = re.sub(r"\s*\[\s*edit\s*\]", "", el.get_text(" ")).strip().lower()
            if province in KINDS and el.name == "h4":            # Major Camps, within Ashlander Camps
                continue
            hit = re.search(r"\(\s*tier\s+([ivx]+)\s*\)", text)
            now = ROMAN.get(hit[1].upper()) if hit else None
            if province in KINDS and el.name == "h3":
                now = next((tier for word, tier in KINDS[province] if text.startswith(word)), None)
            city = text.startswith("vivec city")
            continue
        if el.name == "li":
            link = el.find("a", href=True)
        else:                                                    # Vvardenfell's list has no bullets, only names in bold
            bold = el.find_parent(["b", "strong"]) or el.find(["b", "strong"])
            ours = PROVINCES[province] in urllib.parse.unquote(el.get("href") or "")
            link = el if bold and ours and not el.find_parent("li") else None
        if now is None or not link:
            continue
        there = "redlink=1" not in link["href"]                  # False if the page isn't written yet
        name = urllib.parse.unquote(link["href"].rsplit(":", 1)[-1]).split("#")[0].split("&")[0].replace("_", " ")
        name = re.sub(r"^(Cyrodiil|Skyrim)/", "", name)
        if name.lower() not in seen:
            part = city and plain_name(name) != "Vivec"
            seen.add(name.lower())
            places.append((name, now, part or bool(el.find_parent("li")), there))
    if not places:
        raise RuntimeError("no settlements found on the page")
    return places


_tiers = {}


def settlement_tiers(args, province="rebuilt"):
    """{lower-case name: tier} from the wiki's list of places."""
    spare = dict(cyrodiil=CYRODIIL_TIERS, morrowind=MORROWIND_TIERS, skyrim=SKYRIM_TIERS).get(province, TIERS)
    if province in EXPANSIONS:
        return {name.lower(): tier for name, tier in EXPANSIONS[province].items()}
    if args.html:                                                # working offline
        return spare
    if province not in _tiers:
        try:
            # A district listed under its city is no metropolis, but no village either.
            _tiers[province] = {**spare, **{plain_name(name).lower(): max(tier, 3) if part else tier
                                            for name, tier, part, _ in list_places(args, province)}}
        except Exception as e:
            log(f"note: couldn't read the wiki's list of places ({e}); using the built-in one")
            _tiers[province] = spare
    return _tiers[province]


def find_page(name, args):
    """The page for a name typed on the command line, whichever part of the world it is in."""
    if name.lower().startswith(("cyrodiil/", "skyrim/")) or ":" in name or args.html and args.province == "all":
        return page_url(name)
    where = list(PROVINCES) if args.province == "all" else [args.province]
    if args.html:
        return page_url(name, where[0])
    known = []
    for province in where:                                       # on a list, whatever its exact spelling
        try:
            known += [(squash(page), page_url(page, province)) for page, _, _, there in list_places(args, province) if there]
        except Exception:
            pass
    short = squash(name)
    hits = [url for page, url in known if page == short] or [url for page, url in known if len(short) > 4 and page.startswith(short)]
    if hits:
        return hits[0]
    for province in where:                                       # a quarter, say, is on none of them
        try:
            url = page_url(name, province)
            fetch(url, Path(args.cache), args.refresh)
            return url
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    raise RuntimeError("no page of that name for Tamriel Rebuilt, Morrowind, Cyrodiil or Skyrim" if len(where) > 1
                       else f"no page of that name for {where[0]}")


def rescue_key(m, html, args):
    """No key recognised: try keys/<Town>.txt, and save the markup for a look."""
    side = Path(args.markers)
    side.mkdir(parents=True, exist_ok=True)
    text = html.decode("utf8", "replace")
    at = text.find("-map-")
    dump = side / f"{m.slug}.key-debug.txt"
    dump.write_text(text[max(0, at - 1500):at + 12000], "utf8")
    if m.key:
        log(f"  that part of the page is saved in {dump}")
        return
    log(f"{m.title}: no key recognised on the page (its markup is saved in {dump})")
    for folder in (Path("keys"), HERE / "keys"):
        f = folder / f"{m.slug}.txt"
        if f.exists():
            m.key = key_from([("line", None, " ".join(l.split()))
                              for l in f.read_text("utf8").splitlines() if l.strip()])
            log(f"  using the {len(m.key)} entries in {f}")
            return


# --------------------------------------------------------------------------
# Markers: where each number sits on the source image
# --------------------------------------------------------------------------

def lettering_masks(img):
    """Binary views in which map lettering tends to stand alone."""
    lo, hi = img.min(axis=2), img.max(axis=2)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    vivid = (hsv[..., 1] > 170) & (hsv[..., 2] > 150)
    hue = hsv[..., 0]
    yield lo > 200                                               # white
    yield lo > 160                                               # white, thin or blurred
    yield hi < 60                                                # black
    yield vivid & ((hue < 9) | (hue > 171))                      # red
    yield vivid & (hue >= 18) & (hue <= 36)                      # yellow
    yield vivid & (hue > 36) & (hue < 90)                        # green
    yield vivid & (hue >= 90) & (hue <= 171)                     # blue to purple
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):            # lighter or darker than around it
        diff = cv2.morphologyEx(gray, op, k)
        yield diff > 90
        yield diff > 60


def glyph_groups(mask, widest=1.3):
    """Digit-like shapes of one common height in a mask, joined into numbers.

    Returns (label image, [[(id, x, y, w, h), ...], ...], common height).
    """
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    glyphs = [(i, *(int(v) for v in st[i, :4])) for i in range(1, n)
              if 7 <= st[i, 3] <= 44 and 1 <= st[i, 2] <= widest * st[i, 3]]
    if not glyphs:
        return lbl, [], 0
    # Digits share one height, so keep the most common one.
    hs = np.array([g[4] for g in glyphs])
    top = max(range(7, 45), key=lambda t: (np.abs(hs - t) <= 1).sum())
    glyphs = sorted((g for g in glyphs if abs(g[4] - top) <= max(2, top * 0.2)), key=lambda g: g[1])
    groups = []
    for g in glyphs:
        for q in groups:
            e = q[-1]
            if g[1] - (e[1] + e[3]) <= top * 0.45 and abs(g[2] - e[2]) <= max(2, top * 0.2) and len(q) < 3:
                q.append(g)
                break
        else:
            groups.append([g])
    return lbl, groups, top


@dataclass
class Printed:
    """Numbers that are part of the source image."""
    ink: np.ndarray         # 0..1, how strongly each pixel belongs to a digit
    halo: np.ndarray        # the area around the digits
    height: float           # digit height in source pixels
    count: int
    erase: np.ndarray       # captions printed on the picture, to be removed
    colour: object = None   # of the lettering, in Lab
    lost: list = field(default_factory=list)   # numbers in the key that were not found


def captions(mask, top):
    """Lines of words in the same lettering as the numbers, such as a title."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    parts = sorted((tuple(int(v) for v in st[i, :4]) + (i,) for i in range(1, n)
                    if 0.45 * top <= st[i, 3] <= 1.9 * top and st[i, 2] <= 6 * top), key=lambda g: g[0])
    lines = []
    for g in parts:
        for line in lines:
            e = line[-1]
            if -0.3 * top <= g[0] - (e[0] + e[2]) <= 1.3 * top and \
                    min(g[1] + g[3], e[1] + e[3]) - max(g[1], e[1]) > 0.35 * min(g[3], e[3]):
                line.append(g)
                break
        else:
            lines.append([g])
    ids, area = np.zeros(n, bool), np.zeros(mask.shape, np.uint8)
    for line in lines:
        wide = line[-1][0] + line[-1][2] - line[0][0]
        if len(line) >= 6 or (len(line) >= 4 and wide > 5 * top):
            ids[[g[4] for g in line]] = True
            y0, y1 = min(g[1] for g in line), max(g[1] + g[3] for g in line)
            pad = max(2, round(top * 0.3))
            area[max(0, y0 - pad):y1 + pad, max(0, line[0][0] - pad):line[0][0] + wide + pad] = 1
    return ids[lbl], area


def lettering_colours(lab, most=16):
    """Colours that small marks on the picture keep repeating, the likeliest lettering first.

    Whatever sets lettering off, lightness or hue, it is one colour that turns up all over the
    map in thin strokes, each unlike the ground just around it.
    """
    soft = [cv2.medianBlur(np.uint8(np.clip(lab[..., i] * a + b, 0, 255)), 15).astype(np.float32) for i, a, b in ((0, 2.55, 0), (1, 1, 128), (2, 1, 128))]
    ground = np.dstack([soft[0] / 2.55, soft[1] - 128, soft[2] - 128])
    apart = np.linalg.norm(lab - ground, axis=2) > 20
    step = 5
    bins = np.int32(np.floor((lab + (0, 128, 128)) / step)).clip(0, 51)
    code = bins[..., 0] * 2704 + bins[..., 1] * 52 + bins[..., 2]
    marks = np.bincount(code[apart], minlength=52 * 2704).astype(np.float32).reshape(52, 52, 52)
    every = np.bincount(code.ravel(), minlength=52 * 2704).astype(np.float32).reshape(52, 52, 52)

    def pool(a):                                                 # neighbouring bins count together
        for axis in range(3):
            a = a + np.roll(a, 1, axis) + np.roll(a, -1, axis)
        return a

    marks, every = pool(marks), pool(every)
    # A colour that is also spread over whole areas belongs to the scenery.
    worth = marks * (marks / np.maximum(every, 1)) ** 2
    out = []
    while len(out) < most:
        i = np.unravel_index(int(worth.argmax()), worth.shape)
        if worth[i] < 25:
            break
        c = (np.array(i, np.float32) + 0.5) * step - (0, 128, 128)
        near = apart & (np.linalg.norm(lab - c, axis=2) < 9)
        if near.any():
            out.append(np.median(lab[near], 0))
        a, b, d = (slice(max(0, v - 2), v + 3) for v in i)
        worth[a, b, d] = 0
    return out


def colour_masks(lab, c):
    """Views of the picture showing only what is lettered in the colour `c`, strict ones first."""
    dist = np.linalg.norm(lab - c, axis=2)
    for d in (14, 22, 32, 42):
        yield dist < d
    full = float(np.hypot(c[1], c[2]))
    if full > 22:                                                # by hue alone, whatever light and blur did to it
        along = (lab[..., 1] * c[1] + lab[..., 2] * c[2]) / full
        across = np.abs(lab[..., 1] * c[2] - lab[..., 2] * c[1]) / full
        for part in (0.7, 0.5, 0.36):
            yield (along > part * full) & (across < 0.45 * along)


# Lettering of many kinds, for telling whether a shape could be a given digit.
SAMPLES = ("ElMessiri", "Pangolin", "PatrickHand", "GermaniaOne", "Neuton", "Cardo", "Caudex", "Gupter", "Kurale", "Balthazar")
CELL = 20
_letters = {}


def in_cell(shape):
    """A shape brought to a common size, as a vector ready for comparing."""
    h, w = shape.shape
    w = max(2, min(CELL, round(w * CELL / h)))
    a = cv2.resize(shape.astype(np.float32), (w, CELL), interpolation=cv2.INTER_AREA if h > CELL else cv2.INTER_LINEAR)
    out = np.zeros((CELL, CELL + 4), np.float32)
    x = (CELL + 4 - w) // 2
    out[:, x:x + w] = a
    out = blur(out, 0.9).ravel()
    out -= out.mean()
    return out / (np.linalg.norm(out) + 1e-6)


def letter_samples(c):
    """How one character of a key looks in different kinds of lettering, one to a row."""
    if c not in _letters:
        rows = []

        def add(a):
            ys, xs = np.nonzero(a > 100)
            if len(ys):
                rows.append(in_cell(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] / 255))

        for name in SAMPLES:
            im = Image.new("L", (90, 90))
            ImageDraw.Draw(im).text((20, 10), c, font=ImageFont.truetype(str(HERE / "fonts" / f"{name}.ttf"), 48), fill=255)
            add(np.asarray(im))
        for face, thick in itertools.product((cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN), (3, 6)):
            a = np.zeros((90, 90), np.uint8)
            cv2.putText(a, c, (20, 70), face, 3.6 if face == cv2.FONT_HERSHEY_PLAIN else 1.8, 255, thick, cv2.LINE_AA)
            add(a)
        _letters[c] = np.array(rows)
    return _letters[c]


@dataclass
class Shape:
    """Something the size of a number, seen in one view of the picture."""
    box: tuple              # x0, y0, x1, y1
    ink: np.ndarray         # its strokes, within the box
    likeness: dict          # {label: how much it looks like that number, up to 1}

    @property
    def best(self):
        return max(self.likeness.values(), default=0.0)


def digit_shapes(mask, most=4000):
    """Every shape in a mask that could be a digit by its size: (label image, [(id, x, y, w, h)])."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    x, y, w, h, area = st.T
    ok = (h >= 7) & (h <= 44) & (w <= 2.9 * h) & (area < 0.80 * w * h + 8) & (area > 0.10 * w * h)
    ok[0] = False
    ids = np.nonzero(ok)[0]
    return lbl, [] if len(ids) > most else [(int(i), *(int(v) for v in st[i, :4])) for i in ids]


def read_shapes(mask, labels, top, off):
    """The numbers of a height of about `top` in a mask, as Shapes compared with the key's labels.

    `off` is how far each pixel is from the lettering's colour. Real lettering is all of that
    colour, with none of it just outside the strokes, so shapes that aren't count for less.
    """
    lbl, glyphs = digit_shapes(mask)
    give = max(2, top * 0.22)
    glyphs = sorted((g for g in glyphs if abs(g[4] - top) <= give), key=lambda g: g[1])
    groups = []
    for g in glyphs:
        for q in groups:
            e = q[-1]
            if -0.2 * top <= g[1] - (e[1] + e[3]) <= top * 0.45 and abs(g[2] + g[4] / 2 - e[2] - e[4] / 2) <= give and len(q) < 3:
                q.append(g)
                break
        else:
            groups.append([g])
    chars = sorted({c for l in labels for c in l})
    lengths = {len(l) for l in labels}
    out = []
    for q in groups:
        x0, y0 = min(g[1] for g in q), min(g[2] for g in q)
        x1, y1 = max(g[1] + g[3] for g in q), max(g[2] + g[4] for g in q)
        ink = np.isin(lbl[y0:y1, x0:x1], [g[0] for g in q])
        cells = []
        for _, x, y, w, h in q:
            parts = max(1, round(w / (0.72 * top)) if w > 0.95 * top else 1)      # digits may touch
            one = ink[y - y0:y - y0 + h, x - x0:x - x0 + w]
            cells += [in_cell(one[:, w * i // parts:max(w * (i + 1) // parts, w * i // parts + 1)]) for i in range(parts)]
        if len(cells) not in lengths:
            continue
        a, b, c, d = max(0, y0 - 3), y1 + 3, max(0, x0 - 3), x1 + 3
        full = np.pad(ink, ((y0 - a, 3), (x0 - c, 3)))[:off.shape[0] - a, :off.shape[1] - c].astype(np.uint8)
        ring = (cv2.dilate(full, np.ones((5, 5), np.uint8)) > 0) & (cv2.dilate(full, np.ones((3, 3), np.uint8)) == 0)
        inner = float(np.median(off[y0:y1, x0:x1][ink]))
        clear = (float(np.median(off[a:b, c:d][ring])) if ring.any() else 0) - inner
        doubt = 0.30 * float(np.clip(1 - clear / 40, 0, 1)) + 0.15 * float(np.clip((inner - 16) / 30, 0, 1))
        near = np.array([[float((letter_samples(t) @ v).max()) for t in chars] for v in cells])
        like = {l: float(np.mean([near[i, chars.index(t)] for i, t in enumerate(l)])) - doubt for l in labels if len(l) == len(cells)}
        out.append(Shape((x0, y0, x1, y1), ink, like))
    return out


def lettering_heights(masks, labels, most=3):
    """The heights that digit-like shapes in these views share, the commonest first."""
    votes = np.zeros(60)
    chars = np.vstack([letter_samples(c) for c in sorted({c for l in labels for c in l} - {"1"}) or ["1"]])
    for mask in masks:
        lbl, glyphs = digit_shapes(mask, 1500)
        if not glyphs:
            continue
        cells = np.array([in_cell(lbl[y:y + h, x:x + w] == i) for i, x, y, w, h in glyphs])
        like = (cells @ chars.T).max(1)
        for g, v in zip(glyphs, like):
            votes[g[4]] += max(0.0, v - 0.62) ** 2 / len(glyphs) ** 0.25
    votes = votes + 0.8 * (np.roll(votes, 1) + np.roll(votes, -1))
    votes *= np.minimum(1, np.arange(60) / 12)                   # the tiniest blobs look like anything
    out = []
    while len(out) < most and votes.max() > 0:
        out.append(int(votes.argmax()))
        votes[max(0, round(out[-1] * 0.85)):round(out[-1] * 1.15) + 1] = 0
    return out


def settle(shapes, labels, least=0.55):
    """Choose between overlapping shapes and match them to the key: (shapes kept, {label: likeness})."""
    kept = []
    for s in sorted(shapes, key=lambda s: -s.best - 0.10 * len(max(s.likeness, key=s.likeness.get))):
        x0, y0, x1, y1 = s.box
        if s.best > least and all(x1 < b[0] or x0 > b[2] or y1 < b[1] or y0 > b[3] for b in (k.box for k in kept)):
            kept.append(s)
    pairs = sorted(((v, l, i) for i, s in enumerate(kept) for l, v in s.likeness.items() if v > least), reverse=True)
    found, used = {}, set()
    for v, l, i in pairs:
        if l not in found and i not in used:
            found[l] = v
            used.add(i)
    # A number may stand on a map twice, but only if it plainly is that number.
    def plain(s):
        return s.best > 0.84 and set(max(s.likeness, key=s.likeness.get)) - set("1Il")
    return [s for i, s in enumerate(kept) if i in used or plain(s)], found


def find_printed(img, labels, like=None):
    """Locate printed numbers so they can be re-inked exactly where they are.

    They may stand out by lightness or only by hue, over ground that changes from one to
    the next. So the picture is viewed by each colour that could be its lettering, strictly
    and loosely, and the colour whose shapes read most like the key's numbers wins. `like`
    is the result from another view of the town, whose lettering should match.
    """
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    colours = [like.colour] if like else []
    for mask in lettering_masks(img):                            # the usual ones: white, black, red...
        lbl, glyphs = digit_shapes(mask, 1500)
        if len(glyphs) >= 0.3 * len(labels):
            colours.append(np.median(lab[np.isin(lbl, [g[0] for g in glyphs])], 0))
    colours += lettering_colours(lab) + [np.float32(v) for v in ((97, 0, 0), (4, 0, 0))]
    tried, best, score = [], None, 0.0
    for c in colours:
        if any(np.linalg.norm(c - o) < 7 for o in tried) or like and np.linalg.norm(c - like.colour) > 30:
            continue
        tried.append(c)
        masks = list(colour_masks(lab, c))
        off = np.linalg.norm(lab - c, axis=2)
        for top in lettering_heights(masks, labels):
            if like and not 0.65 <= top / like.height <= 1.5:
                continue
            shapes = [s for mask in masks for s in read_shapes(mask, labels, top, off)]
            kept, found = settle(shapes, labels)
            # The surest ones give the exact height, and the rest are judged again by that.
            sure = [s.box[3] - s.box[1] for s in kept if s.best > 0.72 and set(max(s.likeness, key=s.likeness.get)) - {"1"}]
            if len(sure) > 2:
                tall = float(np.median(sure))
                for s in shapes:
                    wrong = 1.1 * max(0.0, abs(s.box[3] - s.box[1] - tall) - 1) / tall
                    s.likeness = {l: v - wrong for l, v in s.likeness.items()}
                kept, found = settle(shapes, labels, 0.42)
            worth = sum(max(0.0, v - 0.5) * 2 for v in found.values()) / len(labels)
            worth -= 0.10 * max(0, len(kept) - len(found)) / len(labels)
            # Among thousands of scraps of texture some will look like any number.
            worth -= 0.06 * max(0.0, math.log2(max(1, len(shapes)) / (len(masks) * len(labels))))
            if worth > score:
                score, best = worth, (kept, found, top, c, masks)
    if best is None or score < (0.30 if like else 0.36):
        return None
    kept, found, top, c, masks = best
    core = np.zeros(lab.shape[:2], np.uint8)
    for s in kept:
        x0, y0, x1, y1 = s.box
        core[y0:y1, x0:x1] |= s.ink
    words = np.zeros(core.shape, np.uint8)
    for mask in masks[:3]:
        words |= captions(mask & ~(cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0), top)[1]
    return trace_printed(img, lab, core, top, c, words, len(kept), sorted(set(labels) - set(found), key=labels.index))


def trace_printed(img, lab, core, top, colour, words, count, lost):
    """The strokes in `core` as a Printed: how much of each pixel is ink, going by the ground right there."""
    close = cv2.dilate(core, np.ones((3, 3), np.uint8))
    under = cv2.inpaint(img, cv2.dilate(core, np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_TELEA)
    under = cv2.cvtColor(under.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    axis = colour - under
    ink = ((lab - under) * axis).sum(2) / np.maximum((axis ** 2).sum(2), 15 ** 2)
    ink = np.maximum(ink, 0.85 * core)                           # never lose a stroke that was found
    reach = 2 * max(1, round(top * 0.14)) + 3
    halo = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    return Printed(np.clip(ink, 0, 1).astype(np.float32) * close, halo.astype(np.float32),
                   float(top), count, words.astype(np.float32), colour, lost)


def ink_printed(plate, printed, colour):
    """Draw the original digits in dark ink on a pale halo, over the redrawn map."""
    ph, pw = plate.shape[:2]
    s = pw / printed.ink.shape[1]
    halo = cv2.resize(printed.halo, (pw, ph), interpolation=cv2.INTER_LINEAR)
    halo = smoothstep(blur(halo, 0.8 * max(s, 0.7)), 0.15, 0.75)
    ink = cv2.resize(printed.ink, (pw, ph), interpolation=cv2.INTER_CUBIC)
    ink = smoothstep(blur(ink, 0.35 * max(s, 0.7)), 0.3, 0.68)
    plate = plate * (1 - 0.9 * halo[..., None]) + 1.06 * 0.9 * halo[..., None]
    return plate * (1 - 0.95 * ink[..., None]) + colour * 0.95 * ink[..., None]


# --------------------------------------------------------------------------
# Several views on one sheet
# --------------------------------------------------------------------------

def as_strip(imgs):
    """Join views left to right at one height. Returns the strip and each view's box."""
    if len(imgs) == 1:
        h, w = imgs[0].shape[:2]
        return imgs[0], [(0, 0, w, h)]
    imgs = [i[2:-2, 2:-2] for i in imgs]                         # screenshots often have a border line
    tall = max(i.shape[0] for i in imgs)
    out, boxes, x = [], [], 0
    for i in imgs:
        k = tall / i.shape[0]
        i = cv2.resize(i, (round(i.shape[1] * k), tall), interpolation=cv2.INTER_CUBIC) if k > 1 else i
        boxes.append((x, 0, i.shape[1], tall))
        out += [i, np.zeros((tall, 12, 3), np.uint8)]
        x += i.shape[1] + 12
    return np.hstack(out[:-1]), boxes


def arrange(boxes, stacked, gap):
    """New places for the views, `gap` apart: a row, or a column at one common width."""
    out, at = [], 0
    wide = max(b[2] for b in boxes)
    for _, _, w, h in boxes:
        if stacked:
            h = round(h * wide / w)
            out.append((0, at, wide, h))
            at += h + gap
        else:
            out.append((at, 0, w, h))
            at += w + gap
    return out, ((wide, at - gap) if stacked else (at - gap, boxes[0][3]))


def rearrange(a, old, new, size):
    """Move views to their new places, running their edges on into the gaps."""
    w, h = size
    out = np.zeros((h, w) + a.shape[2:], a.dtype)
    for i, ((x, y, bw, bh), (nx, ny, nw, nh)) in enumerate(zip(old, new)):
        part = cv2.resize(a[y:y + bh, x:x + bw], (nw, nh), interpolation=cv2.INTER_LINEAR) \
            if (bw, bh) != (nw, nh) else a[y:y + bh, x:x + bw]
        out[ny:ny + nh, nx:nx + nw] = part
        if i + 1 < len(new):
            ax, ay = new[i + 1][:2]
            if ax > nx:
                mid = (nx + nw + ax) // 2
                out[:, nx + nw:mid] = part[:, -1:]
                out[:, mid:ax] = cv2.resize(a[:, old[i + 1][0]:old[i + 1][0] + 1], (1, h)).reshape((h, 1) + a.shape[2:])
            else:
                out[ny + nh:ay] = part[-1:]
    return out


def ocr_markers(img, labels):
    """Best-effort reading of the printed numbers. Needs tesseract on PATH."""
    if not shutil.which("tesseract"):
        return []
    wanted, best = set(labels), []
    for mask in lettering_masks(img):
        lbl, groups, top = glyph_groups(mask)
        if not groups:
            continue
        if len(groups) > 1500:                                   # texture, not lettering
            continue

        # Copy each number onto a clean contact sheet and read that.
        cell_h, cell_w, per = 96, 220, 5
        def read(png, psm):
            r = subprocess.run(["tesseract", "-", "-", "--psm", psm, "--dpi", "150", "-c",
                                "tessedit_char_whitelist=0123456789", "tsv"],
                               input=cv2.imencode(".png", png)[1].tobytes(), capture_output=True)
            for line in r.stdout.decode("utf8", "ignore").splitlines()[1:]:
                c = line.split("\t")
                if len(c) >= 12 and c[11].strip().isdigit():
                    x, y, bw, bh = (int(v) for v in c[6:10])
                    yield c[11].strip(), float(c[10]), x + bw // 2, y + bh // 2

        votes = [{} for _ in groups]
        def vote(j, text, conf):
            if text in wanted and len(text) == len(groups[j]):
                votes[j][text] = votes[j].get(text, 0) + conf

        cells = []
        for q in groups:
            x0, y0 = min(g[1] for g in q), min(g[2] for g in q)
            x1, y1 = max(g[1] + g[3] for g in q), max(g[2] + g[4] for g in q)
            crop = np.isin(lbl[y0:y1, x0:x1], [g[0] for g in q]).astype(np.uint8) * 255
            k = 48 / (y1 - y0)
            crop = cv2.resize(crop, (max(1, min(cell_w - 40, round((x1 - x0) * k))), 48),
                              interpolation=cv2.INTER_CUBIC)
            crop = np.where(cv2.GaussianBlur(crop, (0, 0), 2.2) > 110, 0, 255).astype(np.uint8)
            cell = np.full((cell_h, cell_w), 255, np.uint8)
            cell[24:72, 20:20 + crop.shape[1]] = crop
            cells.append(cell)
        for start in range(0, len(cells), 60):
            chunk = cells[start:start + 60]
            chunk += [np.full_like(cells[0], 255)] * (-len(chunk) % per)
            sheet = np.vstack([np.hstack(chunk[i:i + per]) for i in range(0, len(chunk), per)])
            for psm in ("6", "11"):
                for text, conf, x, y in read(sheet, psm):
                    j = start + y // cell_h * per + x // cell_w
                    if j < len(groups):
                        vote(j, text, conf)
        if sum(bool(v) for v in votes) < 0.2 * len(labels):
            continue
        if len(groups) <= 4 * len(labels):                       # re-read the doubtful ones singly
            for j, v in enumerate(votes):
                if sum(v.values()) < 150:
                    for psm in ("7", "8"):
                        for text, conf, _, _ in read(cells[j], psm):
                            vote(j, text, conf)

        found = {}
        for q, v in zip(groups, votes):
            if not v or max(v.values()) < 60 or max(v.values()) < 0.65 * sum(v.values()):
                continue
            t = max(v, key=v.get)
            a0, b0 = min(g[1] for g in q), min(g[2] for g in q)
            a1, b1 = max(g[1] + g[3] for g in q), max(g[2] + g[4] for g in q)
            found.setdefault(t, {})[(a0, b0)] = dict(
                n=t, x=float(a0 + a1) / 2, y=float(b0 + b1) / 2, w=float(a1 - a0), h=float(b1 - b0))
        # A number read in two different places is a guess, so leave it to the editor.
        sure = [next(iter(v.values())) for v in found.values() if len(v) == 1]
        if len(sure) > len(best):
            best = sure
    return best if len(best) >= max(2, 0.25 * len(labels)) else []


def write_editor(path, img, m, data):
    key = m.key
    if m.combined:                                               # numbers repeat, so name the view too
        key = [(f"{i + 1}:{k}", f"{n} ({q.district})") for i, q in enumerate(m.parts) for k, n in q.key]
        data = dict(data, markers=[dict(k, n=f"{k.get('view', 0) + 1}:{k['n']}") for k in data.get("markers", [])])
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    page = (HERE / "editor.html").read_text("utf8")
    payload = json.dumps(dict(
        slug=m.slug, title=m.title, key=key, data=data,
        image="data:image/jpeg;base64," + base64.b64encode(jpg).decode()))
    path.write_text(page.replace("/*DATA*/null", payload.replace("</", "<\\/")), "utf8")


# --------------------------------------------------------------------------
# Redrawing the aerial view as ink and wash
# --------------------------------------------------------------------------

def auto_water(img, lab, rough):
    """Find water by its habits rather than by one colour.

    Seen from above it is the smoothest large area, and less yellow and red than land
    in the same light, whether it is bright blue or the near-black of a deep river.
    """
    h, w = img.shape[:2]
    warmth = lab[..., 2] + 1.2 * np.maximum(lab[..., 1], 0)
    calm = blur(rough, 2) < max(4.5, 0.55 * float(np.median(rough)))
    if calm.mean() < 0.01:
        return np.zeros((h, w), bool)

    # Seed: big calm areas whose warmth is well below the land's.
    land = float(np.median(warmth[~calm])) if (~calm).mean() > 0.05 else float(np.percentile(warmth, 70))
    best = None
    for drop in (3.2, 5, 8, 12, 18):
        seed = (calm & (warmth < land - drop)).astype(np.uint8)
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(seed)
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > h * w * 0.004]
        if not big:
            break
        core = np.isin(lbl, big)
        spread = lab[core].std(0)
        # Take the loosest rule that still gives one consistent colour.
        if spread[0] < 7 and spread[1] < 4 and spread[2] < 4.5 and np.median(lab[core][:, 1]) < 4:
            best = core
            break
    # Shadows are dark and smooth too, but thin and ragged. Water has room to stand in.
    room = cv2.distanceTransform(cv2.morphologyEx(best.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
                                 cv2.DIST_L2, 5) if best is not None else None
    if best is None or np.percentile(room[best], 90) < 0.02 * math.sqrt(h * w):
        best = None

    if best is None:
        return np.zeros((h, w), bool)

    # Learn the colour, then let it run into canals, shallows and gaps between boats.
    mean = np.median(lab[best], 0)
    scale = np.maximum(lab[best].std(0), (3.2, 1.0, 1.1))
    dist = np.sqrt((((lab - mean) / scale) ** 2).sum(2))
    near = (dist < 3.1) & (warmth < (float(np.median(warmth[best])) + land) / 2)
    near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | best.astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(near)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < h * w * 0.0006:
            continue
        part = lbl == i
        keep[i] = best[part].mean() > 0.12 or np.median(dist[part]) < 1.7 \
            or (area > h * w * 0.0012 and np.median(rough[part]) < 9)
    out = keep[lbl]
    # Plainly blue pools and streams count too, whatever the main water looks like.
    blue = ((lab[..., 2] < min(1.5, land - 7)) & (lab[..., 1] < -1.5)).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(blue)
    keep = st[:, cv2.CC_STAT_AREA] > h * w * 0.0004
    keep[0] = False
    return out | keep[lbl]


def find_water(img, spec):
    """Boolean water mask at source resolution."""
    h, w = img.shape[:2]
    if spec == "none":
        return np.zeros((h, w), bool)
    lab = cv2.cvtColor(cv2.medianBlur(img, 7).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rough = np.sqrt(np.maximum(cv2.blur(gray ** 2, (9, 9)) - cv2.blur(gray, (9, 9)) ** 2, 0))

    if spec != "auto":
        mask = np.zeros((h, w), bool)
        for part in spec.split(","):
            hexcol, _, tol = part.partition(":")
            c = hexcol.strip().lstrip("#")
            bgr = np.array([[[int(c[i:i + 2], 16) / 255 for i in (4, 2, 0)]]], np.float32)
            ref = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0]
            d = (lab - ref) * np.array([0.6, 1, 1], np.float32)
            mask |= np.linalg.norm(d, axis=2) < float(tol or 9)
    else:
        mask = auto_water(img, lab, rough)

    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < h * w * 0.0004:
            m[lbl == i] = 0
    return m.astype(bool)


def open_water(rng, style, dist, lu):
    """Marks on open water, 0..1, from the distance to the shore."""
    h, w = dist.shape
    out = np.zeros((h, w), np.float32)

    def contours(count, first, gap, grow, strength, fade):
        at = first * lu
        gap *= lu
        for i in range(count):
            np.maximum(out, np.exp(-((dist - at) / max(0.9, 1.25 * lu)) ** 2) * (strength * fade ** i), out=out)
            at += gap
            gap *= grow

    if style == "stipple":                                       # dots thinning out to sea
        c = max(4.0, 6.5 * lu)
        gy, gx = np.mgrid[0:int(h / c), 0:int(w / c)]
        y = np.clip((gy + rng.random(gy.shape)) * c, 0, h - 1).astype(int)
        x = np.clip((gx + rng.random(gx.shape)) * c, 0, w - 1).astype(int)
        near = dist[y, x]
        on = (rng.random(near.shape) < 0.03 + 0.95 * np.exp(-near / (34 * lu))) & (near > 3 * lu)
        out[y[on], x[on]] = 1
        out = np.clip(blur(out, 0.95 * max(lu, 0.8)) * 6.5 * max(lu, 0.8) ** 2, 0, 0.85)
        contours(1, 7, 1, 1, 0.5, 1)
    elif style == "waves":                                       # shore lines, then small swells
        contours(3, 8, 9, 1.25, 0.55, 0.72)
        sx, sy = 120 * lu, 62 * lu
        marks = np.zeros((h, w), np.uint8)
        for j in range(int(h / sy) + 1):
            for i in range(int(w / sx) + 1):
                cx = (i + (j % 2) * 0.5 + rng.uniform(-0.2, 0.2)) * sx
                cy = (j + rng.uniform(-0.2, 0.2)) * sy
                if not (0 <= cx < w and 0 <= cy < h) or dist[int(cy), int(cx)] < 48 * lu or rng.random() < 0.25:
                    continue
                half = rng.uniform(13, 24) * lu
                t = np.linspace(-1, 1, 15)
                pts = np.stack([cx + t * half, cy - np.abs(np.sin(t * math.pi)) * 5.5 * lu], 1)
                cv2.polylines(marks, [np.int32(pts * 16)], False, 255, max(1, round(1.6 * lu)), cv2.LINE_AA, 4)
        out = np.maximum(out, marks.astype(np.float32) / 255 * 0.6)
    elif style == "ripples":                                     # restless, uneven rings
        dist = dist + noise(rng, h, w, 150 * lu, 3) * 15 * lu
        contours(12, 10, 13, 1.07, 0.55, 0.88)
    else:                                                        # engraver's lines, fading from shore
        contours(9, 9, 9, 1.2, 0.62, 0.8)
    return out


def draw_plate(rng, img, water, pw, ph, theme):
    """Return (multiply RGB layer 0..1) for the map picture itself."""
    s = pw / img.shape[1]
    big = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
    s = max(s, 0.9)
    # A slight wobble keeps straight edges from looking computer-made.
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    amp = (2.6 if theme.rustic else 1.1) * max(1.0, s)           # an unsteadier hand
    dx, dy = noise(rng, ph, pw, 70, 2) * amp, noise(rng, ph, pw, 70, 2) * amp

    def wobble(a):
        return cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    big = wobble(big)
    wm = blur(cv2.resize(water.astype(np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR), 1.6 * s)
    wm = wobble(wm)
    sea = smoothstep(wm, 0.42, 0.58)

    lab = cv2.cvtColor(big.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L = lab[..., 0] / 100

    # Land tone: even out the lighting, keep local shape, soften the texture.
    soft = cv2.bilateralFilter(L, 0, 0.09, 2.6 * s)
    land = 1 - sea
    wsum = blur(land, 60 * s) + 1e-3
    mean = blur(soft * land, 60 * s) / wsum
    dev = np.sqrt(blur((soft - mean) ** 2 * land, 60 * s) / wsum) + 0.035
    # Lines use a tighter neighbourhood, so roofs beside a cliff still get their outlines.
    reach = 22 * s
    wsum2 = blur(land, reach) + 1e-3
    mean2 = blur(soft * land, reach) / wsum2
    dev2 = np.sqrt(blur((soft - mean2) ** 2 * land, reach) / wsum2) + 0.018
    z = (soft - mean) / dev
    shade = 0.36 * smoothstep(-z, -0.5, 2.6) - 0.07 * smoothstep(z, 0.5, 2.5)

    # Pen lines (extended difference of Gaussians).
    p, g = 22.0, 0.75 * s
    dog = (1 + p) * blur(soft, g) - p * blur(soft, g * 1.6)
    dogn = (dog - mean2) / dev2
    lines = 1 - np.where(dogn > -1.0, 1, 1 + np.tanh(0.6 * (dogn + 1.0)))
    press = 0.82 + 0.3 * noise(rng, ph, pw, 40, 3)              # uneven pen pressure
    lines = np.clip(lines * press, 0, 1)

    # Fade specks: grain in the source, not something a pen would draw.
    dots = (lines > 0.22).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(dots, connectivity=8)
    long = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    weight = np.clip((long / (9.0 * s) - 0.55) / 0.9, 0.12, 1).astype(np.float32)
    weight[0] = 1
    fade = weight[lbl]
    lines *= np.minimum(fade, cv2.erode(fade, np.ones((3, 3), np.uint8)))

    # Hatching only in the real shadows.
    hatch = (np.sin((xx + yy) * 2 * math.pi / (11 * max(0.6, pw / 2300)) + noise(rng, ph, pw, 90, 2)) > 0.35).astype(np.float32)
    lines = np.maximum(lines, blur(hatch, 0.7) * smoothstep(-z, 1.1, 2.0) * 0.5)

    # Watercolour: the original hues, calmed down and pooled.
    ab = np.dstack([blur(lab[..., 1], 5 * s), blur(lab[..., 2], 5 * s)])
    ab_mean = (ab * land[..., None]).sum((0, 1)) / (land.sum() + 1)
    ab = np.clip((ab - ab_mean) * theme.wash[0], (-9, -14), (6, 14))
    wash = np.dstack([np.full((ph, pw), 91, np.float32), ab[..., 0] + theme.wash[1], ab[..., 1] + theme.wash[2]])
    wash = np.clip(cv2.cvtColor(wash.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)

    ink = np.array(theme.ink, np.float32) / 255
    sepia = 0.62 * ink + 0.32 * np.array([1.0, 0.72, 0.44], np.float32)
    lu = max(0.55, pw / 2300)
    out = wash * (1 - shade[..., None] * (1 - sepia))
    bleed = 1 + 0.05 * noise(rng, ph, pw, 160, 4)
    out *= bleed[..., None]

    if water.any():
        # Ships, piers and lettering are small islands; ignore them for contours.
        solid = (wm > 0.5).astype(np.uint8)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(1 - solid)
        small = np.array([i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < pw * ph * 0.0012])
        open_sea = solid.copy()
        if len(small):
            open_sea[np.isin(lbl, small)] = 1
        dist = cv2.distanceTransform(cv2.copyMakeBorder(open_sea, 1, 1, 1, 1, cv2.BORDER_REPLICATE),
                                     cv2.DIST_L2, 5)[1:-1, 1:-1]
        dist = blur(dist, 2.0) + noise(rng, ph, pw, 60, 2) * 1.6 * lu
        tint = np.minimum(1.0, np.array(theme.water, np.float32) / np.array(theme.paper, np.float32))
        depth = 0.42 + 0.50 * np.exp(-dist / (55 * lu)) + 0.10 * noise(rng, ph, pw, 220, 4)
        sea_rgb = 1 - np.clip(depth, 0, 1)[..., None] * (1 - tint)
        rip = open_water(rng, theme.sea, dist, lu)
        rip *= (0.8 + 0.5 * noise(rng, ph, pw, 50, 2)) * open_sea
        sea_rgb *= 1 - np.clip(rip, 0, 1)[..., None] * (1 - (ink * 0.5 + 0.16))
        out = out * land[..., None] + sea_rgb * sea[..., None]
        coast = np.exp(-((wm - 0.5) / 0.17) ** 2) * press
        lines = np.maximum(lines * land, np.clip(coast, 0, 1) * 0.95)

    out *= 1 - np.clip(lines, 0, 1)[..., None] * 0.88 * (1 - ink)
    return np.clip(out, 0, 1.06), sea


# --------------------------------------------------------------------------
# Lettering and ornament
# --------------------------------------------------------------------------

class Pen:
    """Draws lettering and ornament, in a theme, on a transparent sheet."""
    def __init__(self, w, h, theme, seal=False):
        self.seal = seal
        self.im = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        self.d = ImageDraw.Draw(self.im)
        self.t = theme
        self.rim = 0.25 * U if theme.rustic else RIM

    def font(self, kind, size):
        name, k = self.t.fonts.get(kind, ("EBGaramond-SemiBold", 1))
        return ImageFont.truetype(str(HERE / "fonts" / f"{name}.ttf"), max(4, int(size * k)))

    def fit(self, text, kind, size, width):
        while size > 10 and self.d.textlength(text, self.font(kind, size)) > width:
            size *= 0.94
        return self.font(kind, size)

    def sprite(self, w, h, draw):
        """Draw at a larger size and reduce, for smooth edges. `draw` gets (d, w, h)."""
        w, h = max(1, round(w)), max(1, round(h))
        im = Image.new("RGBA", (w * SS, h * SS), self.t.ink + (0,))
        draw(ImageDraw.Draw(im), w * SS, h * SS)
        return im.resize((w, h), Image.LANCZOS)

    def stamp(self, im, x, y):
        self.im.alpha_composite(im, (max(0, round(x)), max(0, round(y))))

    def motif(self, cx, cy, r):
        self.stamp(self.sprite(2 * r, 2 * r, lambda d, w, h: self.t.motif(d, w / 2, h / 2, w * 0.48, self.t)),
                   cx - r, cy - r)

    def scrawl(self, x, y, w, e, colour, width=2.6):
        """A line drawn without a ruler."""
        n, a = max(8, int(w / (7 * e))), (x * 0.37 + y * 0.61) % 6.28
        pts = [(x + w * i / n, y + e * (2.6 * math.sin(a + i * 0.16) + 1.1 * math.sin(a * 3 + i * 0.55)) - 3 * e * i / n)
               for i in range(n + 1)]
        for i in range(n):
            k = width * e * (0.75 + 0.35 * math.sin(a + i * 0.3)) * min(1, (n - i) / (n * 0.25) + 0.35)
            self.d.line([pts[i], pts[i + 1]], fill=colour, width=max(1, round(k)))

    def wing(self, x, y, reach, e):
        """A short line running outwards from beside the region's name."""
        if self.t.rustic:
            return self.scrawl(min(x, x + reach), y, abs(reach), e, self.t.ink, 2.8)
        self.d.polygon([(x, y - 2.4 * e), (x + reach, y), (x, y + 2.4 * e)], fill=self.t.ink)
        r = 5 * e
        self.d.polygon([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], fill=self.t.accent)

    def rule(self, cx, y, half, e=1.0):
        """Tapered rule with the theme's device in the middle."""
        if self.t.rustic:
            return self.scrawl(cx - half * 0.8, y, half * 1.6, e, self.t.ink, 3.2)
        gap = 24 * e
        for sx in (-1, 1):
            self.d.polygon([(cx + sx * gap, y - 2.6 * e), (cx + sx * half, y), (cx + sx * gap, y + 2.6 * e)],
                           fill=self.t.ink)
        self.motif(cx, y, 21 * e)

    def frame(self, x0, y0, x1, y1, e, flip):
        """Neatlines around the map with the theme's pattern running between them."""
        if self.t.rustic:
            return
        t, d = self.t, self.d

        def ring(out, width):
            out *= e
            d.rectangle([x0 - out, y0 - out, x1 + out, y1 + out], outline=t.ink, width=max(1, round(width * e)))

        band, inner = 23 * e, 5 * e
        for sides, length in (((0, 2), x1 - x0), ((1, 3), y1 - y0)):
            wide = band * dict(plain=3.4, hlaalu=1.15, redoran=1.05, telvanni=2.6, indoril=1.5, temple=0.95,
                               imperial=1.1, dres=1.5, ashlander=1.0).get(t.name, t.pitch)
            n = max(3, round(length / wide))
            n += n % 2 == 0                                      # symmetrical ends
            step = length / n
            tiles = [self.sprite(math.ceil(step) + 1, band, lambda d, w, h, k=k: t.tile(d, w, h, t, k + flip))
                     for k in range(6)]
            for side in sides:
                turned = [q.rotate(-90 * side, expand=True) for q in tiles]
                for i in range(n):
                    a = i * step
                    x, y = ((x0 + a, y0 - inner - band), (x1 + inner, y0 + a),
                            (x1 - a - step, y1 + inner), (x0 - inner - band, y1 - a - step))[side]
                    self.stamp(turned[i % 6], x, y)
        ring(32, 4.5)
        ring(4, 3)
        if t.name in ("imperial", "indoril", "temple", "anvil", "navy", "dragonstar"):
            ring(37, 1.5)
        for x in (x0 - 17 * e, x1 + 17 * e):
            for y in (y0 - 17 * e, y1 + 17 * e):
                r = 25 * e
                if t.name not in ("plain", "hlaalu", "imperial", "reach"):    # an open device needs a ground
                    self.stamp(self.sprite(2 * r, 2 * r, lambda d, w, h: disc(
                        d, w / 2, h / 2, w * 0.47, t.paper, t.ink, w * 0.035)), x - r, y - r)
                    self.motif(x, y, r * 0.78)
                else:
                    self.motif(x, y, r)

    def border(self, w, h, e):
        """A line near the edge of the sheet, for alignments that finish their maps."""
        t, d, inset = self.t, self.d, 52 * e
        box = [inset, inset, w - inset, h - inset]
        if t.border == "stitch":
            long, gap = 26 * e, 17 * e
            for length, place in ((w - 2 * inset, lambda a, b, s: [inset + a, s, inset + b, s]),
                                  (h - 2 * inset, lambda a, b, s: [s, inset + a, s, inset + b])):
                across = h if length > h - 2 * inset - 1 and place(0, 1, 5)[1] == 5 else w
                for s in (inset, across - inset):
                    a = 0.0
                    while a + long <= length:
                        d.line(place(a, a + long, s), fill=t.ink + (190,), width=max(1, round(5 * e)))
                        a += long + gap
        elif t.border:
            shade = t.ink + (150,)
            d.rectangle(box, outline=shade, width=max(1, round((3 if t.border == "rule" else 1.6) * e)))
            if t.border in ("double", "rule"):
                q = 8 * e
                d.rectangle([box[0] + q, box[1] + q, box[2] - q, box[3] - q], outline=shade,
                            width=max(1, round(1.3 * e)))

    def compass(self, cx, cy, r):
        font = "num" if self.t.name in ("redoran", "dres") and not self.t.rustic else "caps"
        rose = self.sprite(2 * r, 2 * r, lambda d, w, h: (compass_by_hand if self.t.rustic else self.t.compass)(
            d, w / 2, h / 2, w / 2, self.t, lambda size: self.font(font, size)))
        self.stamp(halo(rose, self.t, r * 0.027), cx - r, cy - r)

    def heading(self, x, y, w, e, colour=None):
        """The line under a section heading."""
        t, d, style = self.t, self.d, self.t.heading
        col = (colour or t.accent) + (190,)
        k = lambda v: max(1, round(v * e))
        if style == "scrawl":
            self.scrawl(x, y, w * 0.86, e, col)
        elif style == "double":
            d.line([x, y - 2 * e, x + w, y - 2 * e], fill=col, width=k(2))
            d.line([x, y + 2.5 * e, x + w, y + 2.5 * e], fill=col, width=k(1))
        elif style == "thick":
            d.polygon([(x, y - 3 * e), (x + w, y - 0.8 * e), (x + w, y + 0.8 * e), (x, y + 3 * e)], fill=col)
        elif style in ("wavy", "zigzag"):
            step, up = (9 * e, 2.6 * e) if style == "wavy" else (7 * e, 3.4 * e)
            n = max(2, int(w / step))
            if style == "wavy":
                pts = [(x + i * step / 5, y + up * math.sin(i / 5 * math.pi)) for i in range(n * 5)]
            else:
                pts = [(x + i * step, y + (up if i % 2 else -up)) for i in range(n + 1)]
            d.line(pts, fill=col, width=k(2))
        elif style == "dots":
            for i in range(int(w / (9 * e)) + 1):
                r = (2.6 if i % 3 == 0 else 1.4) * e
                d.ellipse([x + i * 9 * e - r, y - r, x + i * 9 * e + r, y + r], fill=col)
        elif style == "barbed":
            d.line([x, y, x + w, y], fill=col, width=k(1.6))
            for i in range(1, int(w / (30 * e))):
                a = x + i * 30 * e
                d.line([a - 4 * e, y - 5 * e, a + 4 * e, y + 5 * e], fill=col, width=k(1.6))
        else:
            d.line([x, y, x + w, y], fill=col, width=k(1 if style == "fine" else 1.7))

    def medallion(self, x, y, r, label, colour=None):
        """A numbered marker: pale, or filled with a section's colour.

        By hand it is only an outline and a number in that colour, with bare paper inside.
        """
        t = self.t
        line, text = t.ink, t.accent
        if t.rustic and colour:
            line = text = legible(colour, t.paper)
            colour = None
        elif colour:
            colour = muted(colour, FILL_COLOUR)
        pale = tuple(int(c + (255 - c) * 0.72) for c in t.paper)
        ground = (colour or tuple(int(c + (255 - c) * 0.42) for c in t.paper)) + (255,)

        if t.rustic:
            ground = (255, 255, 255, 255)                        # comes out as the bare paper there

        def shape(d, w, h):
            c, q, k = w / 2, w * 0.46, max(1, round(w * 0.055))
            if t.medallion == "shield":
                pts = [(c - q * .92, c - q * .86), (c, c - q), (c + q * .92, c - q * .86), (c + q * .92, c + q * .25),
                       (c, c + q * 1.04), (c - q * .92, c + q * .25)]
                d.polygon(pts, fill=ground)
                d.line(pts + pts[:2], fill=line, width=k, joint="curve")
            elif t.medallion == "square":
                d.rectangle([c - q * .9, c - q * .9, c + q * .9, c + q * .9], fill=ground, outline=line, width=k)
            elif t.medallion == "diamond":
                pts = [(c, c - q * 1.06), (c + q * .8, c - q * .55), (c + q * 1.06, c), (c + q * .8, c + q * .55),
                       (c, c + q * 1.06), (c - q * .8, c + q * .55), (c - q * 1.06, c), (c - q * .8, c - q * .55)]
                d.polygon(pts, fill=ground)
                d.line(pts + pts[:2], fill=line, width=k, joint="curve")
            elif t.medallion == "sun":
                for i in range(16):
                    d.polygon([polar(c, c, q * .8, (i - .4) / 16), polar(c, c, q * 1.06, i / 16),
                               polar(c, c, q * .8, (i + .4) / 16)], fill=t.second)
                disc(d, c, c, q * .88, ground, line, k * .8)
            elif t.medallion in ("spore", "daub", "scrawl"):
                lobes, amp = (7, .05) if t.medallion == "spore" else (2, .05) if t.medallion == "scrawl" else (3, .045)
                a0 = (sum(map(ord, label)) * 37 % 100) / 100
                pts = [polar(c, c, q * (.95 + amp * math.sin((a + a0) * lobes * 2 * math.pi)), a)
                       for a in np.linspace(0, 1, 61)]
                d.polygon(pts, fill=ground)
                d.line(pts, fill=t.second if t.medallion == "spore" and not colour else line, width=round(k * (1.7 if t.rustic else 1.25)), joint="curve")
            else:
                disc(d, c, c, q, ground, line, k)
                if t.medallion == "coin":
                    disc(d, c, c, q * .84, None, pale if colour else t.accent, k * .5)

        self.stamp(self.sprite(2.12 * r, 2.12 * r, shape), x - 1.06 * r, y - 1.06 * r)
        if not label:
            return
        tight = {"shield": 0.93, "coin": 0.93, "sun": 0.93}.get(t.medallion, 1)
        f = self.font("num", r * tight * (1.32 if len(label) < 3 else 0.95))
        b = self.d.textbbox((0, 0), label, font=f)
        up = r * 0.07 if t.medallion == "shield" else 0
        self.d.text((x - (b[0] + b[2]) / 2, y - up - (b[1] + b[3]) / 2), label, font=f, fill=pale if colour else text)


# --------------------------------------------------------------------------
# Layout: search for the sheet that needs the least zooming
# --------------------------------------------------------------------------
#
# Everything is planned in "type" units (U = one em of key lettering = 40) and
# only then given a resolution. The key's sections may go in a band over the
# map, in a panel beside it, or both. Every arrangement is scored by how big
# the lettering, the marker numbers and the map come out when the whole sheet
# is fitted to a screen, so wasted paper always costs points.

U = 40.0
STEP = 1.2                  # line spacing, in ems
MARGIN = 2.5 * U
RIM = 0.95 * U              # the frame drawn around the map
GAP = 1.15 * U              # between the map, the band and the panel
COLGAP = 1.0 * U
NUMGAP = 0.38 * U
SEAL_LINES = 8.8            # height kept for the seal, in lines
KEY_ZOOM = 2.0              # how much larger than usual a short key may be lettered
KEY_SHARE = 0.62            # of the height beside the map that an enlarged key may take
SPLIT_BONUS = 0.88          # below 1 favours a key both above and beside the map


@dataclass
class Item:
    label: str              # None for a section heading
    lines: list
    tall: float             # height in lines
    wide: float             # width of the text
    num: float = 0.0        # width of the number
    section: int = 0
    seal: bool = False      # room kept for the wax seal


def key_sections(m):
    """[(heading or None, [(label, name), ...]), ...]"""
    if m.combined:
        return [(q.district, q.key) for q in m.parts]
    out = []
    for label, name in m.key:
        if label in m.groups or not out:
            head = m.groups.get(label)
            if head and head.isupper():                          # small capitals look better mixed
                head = " ".join(w.capitalize() for w in head.split())
            out.append((head, []))
        out[-1][1].append((label, name))
    return out


def make_items(pen, sections, wrap):
    """Measure the key, breaking names wider than `wrap` over two or more lines."""
    f, nf, hf = pen.font("text", U), pen.font("num", U * 0.9), pen.font("head", U * 1.1)
    out = []
    for part, (head, entries) in enumerate(sections):
        items = []
        if head:
            items.append(Item(None, [head], 1.45, pen.d.textlength(head, hf), section=part))
        for label, name in entries:
            lines = [""]
            for word in name.split():
                trial = (lines[-1] + " " + word).strip()
                if lines[-1] and pen.d.textlength(trial, f) > wrap:
                    lines.append(word)
                else:
                    lines[-1] = trial
            items.append(Item(label, lines, float(len(lines)),
                              max(pen.d.textlength(l, f) for l in lines),
                              pen.d.textlength(label, nf), part))
        out.append(items)
    if out and pen.seal:                              # the seal closes the key
        out[-1].append(Item("", [], SEAL_LINES, 6.5 * U, seal=True))
    return out


def flow(items, height):
    """Pour items into columns of the given height (in lines)."""
    cols, cur, used = [], [], 0.0
    for i, it in enumerate(items):
        lead = 0.55 if it.label is None and cur else 0.0
        need = lead + it.tall
        if it.label is None:                                     # keep a heading with its entries
            need += sum(n.tall for n in items[i + 1:i + 3])
        if cur and used + need > height + 1e-6:
            cols.append(cur)
            cur, used, lead = [], 0.0, 0.0
        cur.append(it)
        used += lead + it.tall
    return cols + [cur] if cur else cols


def col_height(col):
    return sum(it.tall + (0.55 if it.label is None and i else 0) for i, it in enumerate(col))


def col_width(col):
    num = max([it.num for it in col] or [0])
    return num + NUMGAP + max(it.wide for it in col)


@dataclass
class Columns:
    cols: list
    tall: float             # lines
    wide: float             # units, including the gaps


def balanced(items):
    """{number of columns: the shortest arrangement that uses that many}"""
    out = {}
    if not items:
        return out
    total = col_height(items)
    for n in range(1, 25):
        lo, hi = total / n - 2, total + 1
        while hi - lo > 0.2:
            mid = (lo + hi) / 2
            if len(flow(items, mid)) <= n:
                hi = mid
            else:
                lo = mid
        cols = flow(items, hi)
        if len(cols) < n:
            break
        out[n] = Columns(cols, max(map(col_height, cols)),
                         sum(map(col_width, cols)) + COLGAP * (n - 1))
    return out


# Ways to set out the town's name, picked by the name itself from its alignment's POOLS. In
# all of them the region comes first, in the second colour, and below it the name and the
# district ("subtitle") go together in the title's lettering and colour.
ENGRAVED = tuple(k for k in ORNAMENTS if k != "swash") + ("initial",)
HANDWRITTEN = ("plain",     # just the region and the name
               "underlined",    # a line under the name
               "overline",  # a line between region and name
               "ledger",    # "Name: District" under a long line, all set to one side
               "stacked",   # one word to a line
               "winged",    # "Name - District", under a line broken by the region
               ) + tuple(DOODLES)                                # or a few strokes of ornament
HEADERS = ENGRAVED + HANDWRITTEN
OVERHANG = 0.55 * U         # how far the banner sticks out past the top of the sheet
INSET = 1.9 * U             # and how far in from the side it lies


@dataclass
class TitleBlock:
    w: float; h: float
    size: float             # lettering size
    banner: float           # banner height, 0 for none
    aside: float = 0.0      # room kept clear for the banner, on the outer side
    design: str = "flourish"


def set_header(pen, m, design, size, width=0.0):
    """Set out a header in units. Returns (width, height, things to draw).

    The same function measures it for the layout and places it for the drawing, when
    `width` is the room it really has.
    """
    region = m.region
    second = max(1.45 * U, 0.40 * size)                          # the region's own lettering
    district = m.quarter if m.combined else m.district           # a shared sheet letters these on its views
    if design in ENGRAVED:
        return set_engraved(pen, m, design, size, region, district)
    doodle = DOODLES.get(design)
    if (design == "stacked" and len(m.title.split()) < 2) or (not region and design in ("winged", "overline")):
        design = "underlined"
    things, y = [], 0.0
    rows = m.title.split() if design == "stacked" else [m.title]
    if design == "stacked":
        size *= 0.88
    caps, italic = pen.font("caps", size), pen.font("italic", second)

    def run(t, font):
        return pen.d.textlength(t, font=font)

    name_w = max(run(t, caps) for t in rows)
    region_w = run(region, italic) if region else 0

    # The district: on the name's own line in some designs, else beneath it.
    small, below, joined = 0.52 * size, [], ""
    if district:
        joint = {"ledger": ": ", "winged": " \u2013 "}.get(design)
        if joint and name_w + run(joint + district, pen.font("caps", small)) <= 30 * U:
            joined = joint + district
        else:
            room = max(1.15 * name_w, 13 * U)
            below, words = [district], district.split()
            if run(district, pen.font("caps", max(small, 1.5 * U))) > room and len(words) > 1:
                below = min(([" ".join(words[:i]), " ".join(words[i:])] for i in range(1, len(words))),
                            key=lambda q: max(run(t, caps) for t in q))
            while small > 1.2 * U and max(run(t, pen.font("caps", small)) for t in below) > room:
                small *= 0.95
    little = pen.font("caps", small)
    joined_w = run(joined, little) if joined else 0
    wide = max([name_w + joined_w, region_w + (5.5 * U if design == "winged" else 0), 7 * U]
               + [run(t, little) for t in below]) + 0.3 * U
    if design == "ledger":                                       # fills whatever room it is given
        wide = max(wide + 1.5 * U, min(width, wide + 9 * U))
    left = design == "ledger"

    def text(t, font, kind, sz, colour, gap, x=None, anchor="ms"):
        """One line of lettering, moving y down past it."""
        nonlocal y
        box = pen.d.textbbox((0, 0), t, font=font, anchor="ls")
        y += gap - box[1]
        things.append(("text", x if x is not None else 0.0 if left else wide / 2, y, t, kind, sz, colour,
                       "ls" if left else anchor))
        y += max(0, box[3])

    def rule(gap, kind="rule"):
        nonlocal y
        y += gap
        half = wide / 2 if kind == "line" else min(wide * 0.48, 9 * U)
        things.append((kind, wide / 2, y, half))
        y += 0.55 * U if kind == "rule" else 0.12 * U

    def name():
        for i, t in enumerate(rows):
            start = 0.0 if left else (wide - name_w - joined_w) / 2
            text(t, caps, "caps", size, "ink", 0.16 * size if i else 0, start if joined else None,
                 "ls" if joined else "ms")
        if joined:
            things.append(("text", start + name_w, things[-1][2], joined, "caps", small, "ink", "ls"))
        for t in below:
            text(t, little, "caps", small, "ink", 0.50 * U)

    def place(gap):
        if region:
            text(region, italic, "italic", second, "region", gap)

    def scribble(gap, after):
        nonlocal y
        tall = doodle[2] * 1.15 * U
        y += gap + tall
        things.append(("doodle", wide / 2, y, min(wide * 0.46, 8.5 * U)))
        y += tall + after

    # The region always comes first, above the name.
    if doodle:
        place(0)
        if doodle[1]:
            scribble(0.45 * U if region else 0, 0.55 * U)
        else:
            y += 0.60 * U if region else 0
        name()
        if not doodle[1]:
            scribble(0.60 * U, 0)
    elif design == "winged":
        place(0)
        near, line = region_w / 2 + 0.6 * U, things[-1][2]
        for side in (-1, 1):
            things.append(("wing", wide / 2 + side * near, line, side * (wide / 2 - near)))
        y += 0.75 * U
        name()
    elif design == "ledger":
        place(0)
        if region:
            rule(0.5 * U, "line")
            y += 0.45 * U
        name()
    elif design in ("plain", "underlined"):
        place(0)
        y += 0.60 * U if region else 0
        name()
        if design == "underlined":
            rule(0.75 * U)
    else:
        place(0)
        if region:
            rule(0.75 * U)
            y += 0.35 * U
        name()
    return wide, y, things


def set_engraved(pen, m, design, size, region, district):
    """The same as set_header, for the headers with an engraved ornament."""
    second = max(1.5 * U, 0.41 * size)
    g = size / 2.7                                               # the ornament's own unit
    d = pen.d
    caps, italic = pen.font("caps", size), pen.font("italic", second)
    words = m.title.split()
    rows = [m.title]
    if len(words) > 1 and design in TALL and not m.one_line:
        # A tall frame takes a long name better in two lines.
        cut = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
        rows = [" ".join(words[:cut]), " ".join(words[cut:])]
    if design == "initial":
        rows = [m.title[1:].lstrip()] if len(m.title) > 1 else [m.title]
    small = 0.52 * size
    below = []
    if district:
        parts, room = district.split(), max(1.25 * max(d.textlength(t, font=caps) for t in rows), 11 * U)
        below = [district]
        if d.textlength(district, font=pen.font("caps", small)) > room and len(parts) > 1:
            below = min(([" ".join(parts[:i]), " ".join(parts[i:])] for i in range(1, len(parts))),
                        key=lambda q: max(d.textlength(t, font=caps) for t in q))
        while small > 1.2 * U and max(d.textlength(t, font=pen.font("caps", small)) for t in below) > room:
            small *= 0.95
    little = pen.font("caps", small)

    # The lettering on its own, measured to its ink.
    lines, y = [], 0.0
    for i, (t, font, sz) in enumerate([(t, caps, size) for t in rows] + [(t, little, small) for t in below]):
        box = d.textbbox((0, 0), t, font=font, anchor="ls")
        y += (0.20 * size if i < len(rows) else 0.42 * U + 0.10 * size) * (i > 0) - box[1]
        lines.append((t, sz, y, box[0], box[2]))
        y += max(0, box[3])
    w, h = max(x1 - x0 for *_, x0, x1 in lines), y
    low = d.textbbox((0, 0), region, font=italic, anchor="ls") if region else (0, 0, 0, 0)

    top = max(0, low[3]) - low[1] if region else 0               # the region's own height

    if design == "initial":
        extra = top + 1.55 * U if region else 0                  # with a stroke of penwork under it
        side = max(1.72 * size, h + extra)
        x, start = side + 0.20 * size, (side - h - extra) / 2
        wide = max(w, low[2] - low[0])
        things = [("ornament", 0.0, 0.0, side, side, g)]
        if region:
            things.append(("text", x, start - low[1], region, "italic", second, "region", "ls"))
            things.append(("swash", x + 0.45 * U, start + top + 0.05 * U, max(4 * U, wide - 0.9 * U), 0.02 * U, 0.55 * U))
        things += [("text", x - x0, start + extra + at, t, "caps", sz, "ink", "ls") for t, sz, at, x0, _ in lines]
        return x + wide, side, things

    w = max(w, 5.5 * g)
    l, t, r, b = (v * g for v in reach(design, w / g, h / g))
    wide = l + w + r
    full = max(wide, low[2] - low[0])
    down = top + (0.05 if design == "flourish" else 0.35) * U if region else 0
    x = (full - wide) / 2 + l
    things = [("text", full / 2, -low[1], region, "italic", second, "region", "ms")] if region else []
    things.append(("ornament", x, down + t, w, h, g))
    things += [("text", x + w / 2 - (x0 + x1) / 2, down + t + at, q, "caps", sz, "ink", "ls") for q, sz, at, x0, x1 in lines]
    tall = down + t + h + b
    return full, tall, things


def carved(pen, letter):
    """A capital as a mask of a given size, for the decorated initial."""
    def draw(n):
        font = pen.font("caps", n * 1.2)
        x0, y0, x1, y1 = font.getbbox(letter)
        im = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4))
        ImageDraw.Draw(im).text((2 - x0, 2 - y0), letter, font=font, fill=255)
        k = n / max(im.size)
        return np.asarray(im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS), np.float32) / 255
    return draw


def title_blocks(pen, m, banner, design, sizes=None):
    out = []
    for size in sizes or (3.6 * U, 2.7 * U) + ((2.1 * U,) if design in ENGRAVED else ()):
        w, h, _ = set_header(pen, m, design, size)
        if banner is None:
            out.append(TitleBlock(w + 0.3 * U, h, size, 0, 0, design))
            continue
        aspect = banner.width / banner.height
        for bh in (9 * U, 10.5 * U, 12 * U) if aspect < 1.5 else (3.5 * U, 5 * U):
            # The banner starts above the sheet and runs down across the margin.
            aside = max(0, INSET + bh * aspect - MARGIN) + 0.9 * U
            drop = max(0, bh - OVERHANG - MARGIN) + 0.35 * U
            out.append(TitleBlock(w + aside + 0.3 * U, max(h, drop), size, bh, aside, design))
    return out


def draw_header(pen, m, tb, box, k, corner, rng):
    """Draw a header in `box`, given in units, clear of the banner's corner."""
    t = pen.t
    bx, by, bw, bh = box
    bx, bw = bx + (tb.aside if corner == "left" else 0), bw - tb.aside
    w, h, things = set_header(Pen(8, 8, t), m, tb.design, tb.size, bw)
    ox, oy = bx + (bw - w) / 2, by + max(0, bh - h) / 2
    if tb.design == "ledger" and corner == "left":
        ox = bx
    for kind, x, y, *rest in things:
        x, y = (ox + x) * k, (oy + y) * k
        if kind == "text":
            words, face, size, colour, anchor = rest
            pen.d.text((x, y), words, font=pen.font(face, size * k), fill=getattr(t, colour), anchor=anchor)
        elif kind == "rule":
            pen.rule(x, y, rest[0] * k, k)
        elif kind == "doodle":
            e = 1.15 * U * k
            half, tall, fine = rest[0] * k + e, 1.1 * e, 3       # drawn larger, for smooth edges
            sheet = Image.new("RGBA", (int(2 * half * fine), int(2 * tall * fine)), t.ink + (0,))
            DOODLES[tb.design][0](Quill(ImageDraw.Draw(sheet), half * fine, tall * fine, e * fine, t, rng), rest[0] * k / e)
            size = max(1, round(2 * half)), max(1, round(2 * tall))
            alpha = sheet.getchannel("A").resize(size, Image.LANCZOS)
            sheet = sheet.convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
            sheet.putalpha(alpha)
            pen.stamp(sheet, x - half, y - tall)
        elif kind == "line":
            pen.heading(x - rest[0] * k, y, 2 * rest[0] * k, k * 1.5, t.ink)
        elif kind == "wing":
            pen.wing(x, y - 0.42 * U * k, rest[0] * k, k)
        elif kind in ("ornament", "swash"):
            tw, th, g = rest
            im, left, top = engrave(tb.design if kind == "ornament" else kind, tw / g, th / g, g * k, t, rng,
                                    carved(pen, m.title[0]))
            pen.stamp(im, x - left, y - top)


def is_plain_box(banner):
    """Whether a banner picture is just a rectangle, with no shape of its own."""
    solid = np.asarray(banner.getchannel("A")) > 127
    return solid.mean() > 0.985


def tear(cloth, rng):
    """Give a rectangular piece of cloth worn sides and a torn, fraying foot."""
    q = np.asarray(cloth, np.float32).copy()
    x0, y0, x1, y1 = cloth.getchannel("A").point(lambda v: 255 * (v > 127)).getbbox()
    w, h = x1 - x0, y1 - y0
    one = min(w, h) / 100                                        # a hundredth of its width

    def wander(n, coarse, fine):
        slow, quick = noise(rng, 2, n, 26 * one, 3)[0], noise(rng, 2, n, 3.2 * one, 2)[0]
        return coarse * slow + fine * quick

    left, right = ((1.3 + wander(h, 1.1, 0.55)) * one for _ in range(2))
    top, foot = (0.9 + wander(w, 0.6, 0.45)) * one, (4.6 + wander(w, 2.6, 1.1)) * one
    for _ in range(int(rng.integers(3, 6))):                     # nicks, mostly low down
        at, wide, deep = rng.random(), rng.uniform(0.8, 2.2) * one, rng.uniform(3, 8) * one
        side = rng.choice(["foot", "foot", "left", "right"])
        line = dict(foot=foot, left=left, right=right)[side]
        c = (at if side == "foot" else 0.35 + 0.65 * at) * len(line)
        line += deep * np.clip(1 - np.abs(np.arange(len(line)) - c) / wide, 0, 1)
    for _ in range(int(rng.integers(16, 28))):                   # threads left hanging from it
        c, half = int(rng.integers(0, w)), max(1, round(0.16 * one))
        foot[max(0, c - half):c + half] -= rng.uniform(1.0, 4.6) * one
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inside = np.minimum(np.minimum(xx - left[:, None], w - 1 - xx - right[:, None]),
                        np.minimum(yy - top[None], h - 1 - yy - np.maximum(foot, 0)[None]))
    part = q[y0:y1, x0:x1]
    part[..., :3] *= (1 - 0.30 * np.exp(-np.clip(inside, 0, None) / (1.1 * one)))[..., None]
    part[..., 3] *= np.clip(inside / 1.6 + 0.5, 0, 1)
    return Image.fromarray(np.uint8(np.clip(q + 0.5, 0, 255)), "RGBA")


def lay_banner(sheet, banner, height, corner, over, inset, wear=None):
    """Lay the banner near a corner of the finished sheet, sticking out over the top.

    It is an object of its own, so it keeps its own colours and casts a shadow. Returns
    the sheet on a canvas made larger to hold the part that sticks out.
    """
    W, H = sheet.width, sheet.height + over
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(sheet, (0, over))
    w = max(1, round(banner.width * height / banner.height))
    cloth = banner.resize((w, max(1, round(height))), Image.LANCZOS)
    q = np.asarray(cloth, np.float32).copy()
    yy, xx = np.mgrid[0:cloth.height, 0:w].astype(np.float32)
    fold = np.sin(xx / w * 15 + 1.1 * np.sin(yy / height * 3.1)) * (0.35 + 0.65 * yy / height)
    weave = np.sin(xx * 2 * math.pi / max(3, height / 130)) * np.sin(yy * 2 * math.pi / max(3, height / 130))
    q[..., :3] *= (1 + 0.075 * fold + 0.05 * weave)[..., None]
    cloth = Image.fromarray(np.uint8(np.clip(q + 0.5, 0, 255)), "RGBA")
    if wear:
        cloth = wear(cloth)
    x, y = inset if corner == "left" else W - w - inset, 1
    # A tight shadow where it touches and a wider one from the light above left.
    f = height / 100
    pad = int(9 * f) + 2
    a = np.pad(np.asarray(cloth.getchannel("A"), np.float32) / 255, pad)

    def cast(dx, dy, soft):
        return blur(cv2.warpAffine(a, np.float32([[1, 0, dx * f], [0, 1, dy * f]]), a.shape[::-1]), soft * f)

    dark = (1 - 0.42 * cast(0.5, 0.6, 0.9)) * (1 - 0.34 * cast(1.8, 2.4, 3.0))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + cloth.height + pad)
    out = np.array(canvas, np.float32)
    out[y0:y1, x0:x1, :3] *= dark[y0 - y + pad:y1 - y + pad, x0 - x + pad:x1 - x + pad, None]
    canvas = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGBA")
    canvas.alpha_composite(cloth, (x, y))
    return canvas


@dataclass
class Plan:
    W: float; H: float
    x: float; y: float; pw: float; ph: float                     # the map picture
    title: TitleBlock
    title_at: tuple
    band: object = None; band_box: tuple = None                  # Columns and (x, y, w, h)
    panel: object = None; panel_box: tuple = None
    r: float = 0.0                                               # medallion radius
    corner: str = ""                                             # where the banner lies
    over: float = 0.0                                            # how far it sticks out
    seal: tuple = None                                           # (x, y, radius), on a map without a key
    waste: float = 0.0
    cost: float = 0.0
    zoom: float = 1.0                                            # the key's lettering, against its usual size


def enlarge_key(p, up, side):
    """Letter a short key larger to fill its place in a finished plan, though never to rival the title."""
    most, fits = min(KEY_ZOOM, 0.5 * p.title.size / U), []
    for name, options, box, share in (("band", up, p.band_box, 1), ("panel", side, p.panel_box, KEY_SHARE)):
        if getattr(p, name):
            z, _, cols = max((min(0.94 * box[2] / c.wide, share * box[3] / (c.tall * STEP * U), most), -n, c) for n, c in options.items())
            fits.append((z, name, cols))
    zoom = min((z for z, _, _ in fits), default=1.0)
    if zoom > 1.06:
        p.zoom = zoom
        for _, name, cols in fits:
            setattr(p, name, cols)
    return p


def medallion_radius(pw, near):
    """Largest radius (in units) the marker density allows, near the key's type size."""
    return float(np.clip(0.42 * near * pw, 0.40 * U, 0.62 * U))


def enough(ratio):
    """Needed size over actual size. Past comfortable reading size, bigger gains little."""
    return max(ratio, 0.55 + 0.3 * ratio)


def showpiece(pen, m, aspect, banner, design):
    """The layout of a map without a key: a big picture in the middle, the title above it."""
    pw = 60 * U * math.sqrt(aspect)
    ph = pw / aspect
    mw, mh = pw + 2 * pen.rim, ph + 2 * pen.rim + 0.75 * U
    m.one_line = aspect > 1.2
    # A seal goes to the right of the title, across from the banner, and needs room there.
    room, below = (7.4 * U, SEALS[pen.t.name].below) if m.metropolis else (0, 0)
    # As large a title as leaves the map its due, and a banner about as deep.
    best, score = None, -1e18
    for tb in title_blocks(pen, m, banner, design, [6.4 * U * 0.93 ** i for i in range(18)]):
        w, h, _ = set_header(pen, m, design, tb.size)
        drop = tb.h - h                                          # the banner hangs lower than the title
        worth = tb.size / U - 9 * max(0, tb.h / (0.23 * ph) - 1) - 9 * max(0, (w + 2 * max(tb.aside, room)) / (0.94 * mw) - 1) \
            - 0.35 * drop / U + 0.12 * tb.banner / U
        if worth > score:
            best, score = tb, worth
    tb = best
    wide = tb.w - tb.aside
    iw = max(mw, wide + 2 * max(tb.aside, room))
    head = max(tb.h, 8 * U) if m.metropolis else tb.h
    top = MARGIN + head + 1.0 * U
    middle = MARGIN + iw / 2
    seal = None
    if m.metropolis:
        high, low, right = 1.65 * U, top - 0.35 * U, MARGIN + iw - 0.4 * U     # inside the border, clear of the frame
        r = min((low - high) / (1 + below), (right - middle - wide / 2 - 0.7 * U) / 2.1, 4.2 * U)
        seal = right - 1.05 * r, (high + low + (1 - below) * r) / 2, r
    # draw_header leaves room for the banner on the left, so start that much further out.
    return Plan(iw + 2 * MARGIN, top + mh + MARGIN, middle - pw / 2, top + pen.rim, pw, ph, tb,
                (middle - (tb.w + tb.aside) / 2, MARGIN, tb.w, head),
                r=0.5 * U, seal=seal, corner="left" if tb.banner else "", over=OVERHANG if tb.banner else 0)


def make_plan(pen, m, aspect, near, banner, screen, glyph=None, design="flourish"):
    if not m.key:
        return showpiece(pen, m, aspect, banner, design)
    sections = key_sections(m)
    names = [n for _, entries in sections for _, n in entries]
    longest = max([pen.d.textlength(n, pen.font("text", U)) for n in names] or [0])
    wraps = {longest + 1}
    if m.key:
        lens = [pen.d.textlength(n, pen.font("text", U)) for n in names]
        wraps |= {max(6 * U, float(np.percentile(lens, q)) + 1) for q in (70, 88)}
    titles = title_blocks(pen, m, banner, design)
    sizes = [10 * U * 1.055 ** i for i in range(48)]
    best, best_cost = None, 1e18

    for wrap in sorted(wraps):
        parts = make_items(pen, sections, wrap)
        flat = [it for p in parts for it in p]
        broken = sum(len(it.lines) > 1 for it in flat) / max(1, len(flat))
        if len(parts) > 1:                                       # split between sections only
            cuts = [sum(len(p) for p in parts[:i]) for i in range(len(parts) + 1)]
        else:
            cuts = sorted({round(len(flat) * i / 14) for i in range(15) if not 0 < i < 4})
        for cut in cuts:
            up, side = balanced(flat[:cut]), balanced(flat[cut:])
            for tb in titles:
                for title_up in (False, True):
                    for full in (False, True):                   # band over the map, or right across
                        if not up and not title_up and full:
                            continue
                        for pw in sizes:
                            p = try_plan(pw, pw / aspect, up, side, tb, title_up, full, pen.rim)
                            if p is None:
                                continue
                            p.r = medallion_radius(pw, near)
                            s = min(screen[0] / p.W, screen[1] / (p.H + p.over))
                            # Drawn numbers scale with their medallions, printed ones with the map.
                            num = glyph * pw * 1.35 if glyph else p.r * 1.2
                            cost = (enough(15 / (U * s)) + 0.55 * enough(12 / (num * s))
                                    + 0.8 * 800 / (math.sqrt(pw * p.ph) * s)) * (1 + 0.8 * p.waste)
                            cost *= 1 + 0.2 * broken             # names on one line scan faster
                            if title_up and not p.band:          # a title alone in a long strip
                                strip = p.W - 2 * MARGIN if full else pw + 2 * pen.rim
                                cost *= 1 + 0.16 * max(0, 1 - tb.w / strip)
                            if len(parts) > 2 and p.band and p.panel:
                                cost *= SPLIT_BONUS              # sections read best spread around the map
                            cost *= 1.10 if tb.size < 2.5 * U else 1.04 if tb.size < 3 * U else 1
                            cost *= 1 - 0.004 * min(tb.banner / U, 10)
                            if cost < best_cost:
                                best, best_cost, keys = p, cost, (up, side)
                                p.cost = cost
    return enlarge_key(best, *keys) if best else None


def try_plan(pw, ph, up, side, tb, title_up, full, rim=RIM):
    """Lay one arrangement out, or return None if it doesn't hold together."""
    mw, mh = pw + 2 * rim, ph + 2 * rim + 0.75 * U               # with the credit line below
    line = STEP * U

    def pick_panel(room):
        for n in side:                                           # fewest columns that fit
            if side[n].tall * line <= room:
                return side[n]
        return None

    def pick_band(room):
        fit = [c for c in up.values() if c.wide <= room]
        return min(fit, key=lambda c: (round(c.tall, 1), c.wide)) if fit else None

    has_panel = bool(side) or not title_up
    has_band = bool(up) or title_up
    lead = tb.w + 1.6 * U if title_up else 0                     # title at the head of the band
    head = tb.h + 0.7 * U if not title_up else 0                 # title at the head of the panel

    def panel_for(height):
        if not has_panel:
            return None, 0.0
        cols = None
        if side:
            cols = pick_panel(height - head)
            if cols is None:
                return None, -1.0
        elif height < tb.h:
            return None, -1.0
        return cols, max(cols.wide if cols else 0, 0 if title_up else tb.w)

    def band_for(width):
        if not has_band:
            return None, 0.0
        cols = None
        if up:
            cols = pick_band(width - lead)
            if cols is None:
                return None, -1.0
        elif width < tb.w:
            return None, -1.0
        return cols, max(cols.tall * line if cols else 0, tb.h if title_up else 0)

    if tb.banner and full and has_band and not title_up:         # the key would run under the banner
        return None
    if full:
        panel, pwide = panel_for(mh)
        if pwide < 0:
            return None
        iw = mw + (GAP + pwide if has_panel else 0)
        band, btall = band_for(iw)
        if btall < 0:
            return None
        bw, py, pt = iw, btall + GAP if has_band else 0, mh
    else:
        band, btall = band_for(mw)
        if btall < 0:
            return None
        pt = mh + (btall + GAP if has_band else 0)
        panel, pwide = panel_for(pt)
        if pwide < 0:
            return None
        iw = mw + (GAP + pwide if has_panel else 0)
        bw, py = mw, 0
    my = btall + GAP if has_band else 0
    ih = my + mh

    ink = mw * mh + tb.w * tb.h
    for c in (band, panel):
        if c:
            ink += sum(col_width(k) * col_height(k) * line for k in c.cols) \
                + COLGAP * sum(col_height(k) * line for k in c.cols[1:])
    waste = max(0.0, 1 - ink / (iw * ih))
    x, y = MARGIN, MARGIN
    px = x + mw + GAP
    return Plan(iw + 2 * MARGIN, ih + 2 * MARGIN, x + rim, y + my + rim, pw, ph, tb,
                (x, y, tb.w if band else bw, btall) if title_up else (px, y + py, pwide, tb.h),
                band, (x + lead, y, bw - lead, btall) if band else None,
                panel, (px, y + py + head, pwide, pt - head) if has_panel else None,
                corner=("left" if title_up else "right") if tb.banner else "", over=OVERHANG if tb.banner else 0,
                waste=waste)


def resolution(plan, src_w, args):
    """Pixels per unit: enough for the lettering, the numbers and the source image."""
    want = max(args.type_size / U, 0.72 * args.type_size / (plan.r * 1.2),
               min(1.0, 1.3 * args.type_size / U) * min(src_w / plan.pw, 1.6))
    k = min(want, args.max_size / max(plan.W, plan.H + plan.over))
    # Textures are padded to powers of two, so grow into space that is paid for anyway.
    W, H = plan.W * k, (plan.H + plan.over) * k
    return k * min(pot(int(W)) / W, pot(int(H)) / H)


def place_name(pen, text, size, view, plate, points, reach):
    """Find a quiet spot for a district's name, in a corner if possible.

    Returns its lines as (x, y, text, size) and its box, in the picture's pixels.
    """
    vx, vy, vw, vh = view
    words, best = text.split(), None
    grey = 1 - np.clip(plate[vy:vy + vh, vx:vx + vw].mean(2), 0, 1)
    k = max(1, round(vw / 260))                                  # judge on a small copy
    small = cv2.resize(grey, (vw // k, vh // k), interpolation=cv2.INTER_AREA)
    busy = np.abs(small - blur(small, 6)) * 3 + small
    table = cv2.integral(busy.astype(np.float32))
    pts = np.array([(x - vx, y - vy) for x, y in points if vx <= x <= vx + vw and vy <= y <= vy + vh]).reshape(-1, 2)

    splits = [[text]] + [[" ".join(words[:i]), " ".join(words[i:])] for i in range(1, len(words))]
    for lines in splits:
        for shrink in (1, 0.85, 0.7):
            f = size * shrink
            font = pen.font("caps", f)
            wide = max(pen.d.textlength(l, font=font) for l in lines)
            w, h = wide + 1.0 * f, len(lines) * 1.12 * f + 0.55 * f
            if w > vw * 0.62:
                continue
            edge = 0.45 * f
            xs = np.linspace(edge, max(edge, vw - w - edge), 13)
            ys = np.linspace(edge, max(edge, vh - h - edge), 11)
            for x in xs:
                for y in ys:
                    a, b, c, d = (int(v / k) for v in (y, y + h, x, x + w))
                    b, d = min(b, table.shape[0] - 1), min(d, table.shape[1] - 1)
                    ink = (table[b, d] - table[a, d] - table[b, c] + table[a, c]) / max(1, (b - a) * (d - c))
                    hit = 0
                    if len(pts):
                        hit = int(((pts[:, 0] > x - reach) & (pts[:, 0] < x + w + reach) &
                                   (pts[:, 1] > y - reach) & (pts[:, 1] < y + h + reach)).sum())
                    side = min(x - xs[0], xs[-1] - x) / vw + min(y - ys[0], ys[-1] - y) / vh
                    cost = 4 * hit + ink + 1.1 * side + 0.5 * (1 - shrink) + 0.05 * (len(lines) - 1)
                    if best is None or cost < best[0]:
                        best = (cost, x, y, w, h, f, lines)
    if best is None:
        return None
    _, x, y, w, h, f, lines = best
    x, y = x + vx, y + vy
    return dict(box=(x, y, w, h), size=f,
                lines=[(x + w / 2, y + (0.98 + 1.12 * i) * f, l, f) for i, l in enumerate(lines)])


def leave_uncoloured(plate, sea, name, view, rng):
    """Let the drawing fade out to bare paper around a name, as if left for the lettering."""
    ph, pw = sea.shape
    x, y, w, h = name["box"]
    f = name["size"]
    pad = int(2.4 * f)
    vx, vy, vw, vh = view
    x0, x1 = int(max(vx, x - pad)), int(min(vx + vw, x + w + pad))
    y0, y1 = int(max(vy, y - pad)), int(min(vy + vh, y + h + pad))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    # Distance outside a rounded box, roughened so that the edge looks brushed.
    dx = np.maximum(np.abs(xx - (x + w / 2)) - (w / 2 - 0.45 * f), 0)
    dy = np.maximum(np.abs(yy - (y + h / 2)) - (h / 2 - 0.45 * f), 0)
    out = np.hypot(dx, dy) / f + 0.30 * noise(rng, y1 - y0, x1 - x0, 1.7 * f, 3)
    clear = 0.96 * (1 - smoothstep(out, 0.15, 1.75))
    box = (slice(y0, y1), slice(x0, x1))
    plate[box] = plate[box] * (1 - clear[..., None]) + clear[..., None]
    sea[box] *= 1 - clear


def fade_edges(plate, sea, view, f, rng):
    """Let a drawing run out into bare paper instead of stopping at a frame."""
    vx, vy, vw, vh = view
    yy, xx = np.mgrid[0:vh, 0:vw].astype(np.float32)
    a, b = np.minimum(xx, vw - 1 - xx), np.minimum(yy, vh - 1 - yy)
    # Rounded corners: near one, both edges count together.
    reach = 3.4 * f
    near = reach - np.hypot(np.maximum(reach - a, 0), np.maximum(reach - b, 0))
    edge = near / f + 0.95 * noise(rng, vh, vw, 5.5 * f, 4) + 0.30 * noise(rng, vh, vw, 0.9 * f, 2)
    keep = smoothstep(edge, 0.75, 2.9)
    box = (slice(vy, vy + vh), slice(vx, vx + vw))
    plate[box] = plate[box] * keep[..., None] + 1 - keep[..., None]
    sea[box] *= keep


def spread(points, w, h, r):
    """Nudge apart medallions that would overlap, keeping each near its place."""
    if len(points) < 2:
        return points
    home = np.array(points, np.float64)
    p = home + np.random.default_rng(1).normal(0, 0.01, home.shape)
    for _ in range(150):
        d = p[:, None] - p[None]
        dist = np.linalg.norm(d, axis=2) + np.eye(len(p)) * 1e9
        push = np.clip(2.12 * r - dist, 0, None)
        p += (d / dist[..., None] * push[..., None]).sum(1) * 0.3
        off = p - home
        far = np.linalg.norm(off, axis=1, keepdims=True)
        p = home + off * np.minimum(1, 1.3 * r / np.maximum(far, 1e-6))
        p = np.clip(p, r + 2, [w - r - 2, h - r - 2])
    return [tuple(q) for q in p]


def nearest_gap(markers, src_w):
    """Typical distance between neighbouring markers, as a fraction of map width."""
    if len(markers) < 3:
        return 0.2
    p = np.array([(k["x"], k["y"]) for k in markers], np.float64)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(d, 1e9)
    return float(np.percentile(d.min(1), 30)) / src_w


def built_up(img, water):
    """Where a picture shows things people made, from 0 to 1, on a copy 480 pixels long.

    Buildings, walls, streets and boats are full of straight edges and hard corners. Open
    water, bare ground and rock have few, or only crooked ones.
    """
    k = 960 / max(img.shape[:2])
    size = (max(2, round(img.shape[1] * k)), max(2, round(img.shape[0] * k)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    wet = cv2.resize(water.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    grey = cv2.bilateralFilter(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 7, 30, 5)
    open_sea = smoothstep(blur(wet, 2), 0.90, 1.0)               # ripples are not boats, though boats still show
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    edge = np.hypot(gx, gy) * (1 - 0.75 * open_sea)
    # Ruler-straight strokes, each counted by its length: rock breaks up into scraps.
    level = float(np.percentile(edge, 80))
    found = cv2.HoughLinesP(cv2.Canny(grey, max(12.0, 0.5 * level), max(28.0, 1.1 * level)), 1, math.pi / 180, 14, minLineLength=13, maxLineGap=2)
    lines, square = np.zeros(grey.shape, np.float32), np.zeros(grey.shape + (4,), np.float32)
    for x0, y0, x1, y1 in (found.reshape(-1, 4) if found is not None else ()):
        long, turn = math.hypot(x1 - x0, y1 - y0), math.atan2(y1 - y0, x1 - x0) % math.pi
        cv2.line(lines, (int(x0), int(y0)), (int(x1), int(y1)), min(1.0, (long / 26) ** 1.5), 2)
        layer = square[..., int(turn / math.pi * 4 + 0.5) % 4].copy()
        cv2.line(layer, (int(x0), int(y0)), (int(x1), int(y1)), min(1.0, long / 26), 3)
        square[..., int(turn / math.pi * 4 + 0.5) % 4] = layer
    # Walls meet at right angles.
    each = [blur(square[..., n], 7) for n in range(4)]
    corner = np.sqrt(each[0] * each[2]) + np.sqrt(each[1] * each[3])
    part = lambda a, q: np.clip(a / max(1e-3, float(np.percentile(a, q))), 0, 1)
    out = 0.50 * part(blur(lines, 12), 85) ** 0.7 + 0.35 * part(blur(corner, 8), 85) ** 0.7 + 0.15 * part(blur(edge, 8), 90)
    out += 0.60 * part(blur(edge, 5), 92) * smoothstep(blur(wet, 14), 0.45, 0.8) * (1 - open_sea)  # boats and piers
    return cv2.resize(np.clip(out, 0, 1), (max(1, size[0] // 2), max(1, size[1] // 2)), interpolation=cv2.INTER_AREA)


def grand_place(img, water, printed, pw, ph, spots, spare=None):
    """The best place for a big compass, as (x, y, radius) on the map.

    It belongs in a corner, over as little of the town as possible. Where it can't stand
    clear it runs off the side or the foot of the map, which hides less, but never so far that its north
    is lost. `spare` is how far it may stick out over the paper round a map without a frame.
    """
    town = built_up(img, water)
    if printed:                                                  # nor may it hide a number
        town = np.maximum(town, 1.6 * smoothstep(blur(cv2.resize((printed.halo > 0).astype(np.float32), town.shape[::-1], interpolation=cv2.INTER_AREA), 1.5), 0.02, 0.2))
    h, w = town.shape
    k = w / pw
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    full, best = 0.165 * min(pw, ph), None
    middle = town[int(h * .2):int(h * .8), int(w * .2):int(w * .8)]
    crowded = max(0.15, float(np.percentile(middle, 70)))
    for shrink in (1.0, 0.9, 0.8, 0.7):
        rr = full * shrink
        if spare is None:                                        # clear of the frame, or plainly cut by it
            aside, foot = (1.14, 1.7, 2.4, 0.62, 0.50, 0.38), (1.14, 1.7, 0.45, 0.25, 0.05)
        else:
            free = max(0.55, 1.10 - spare / rr)
            aside, foot = (1.14, 1.7, 2.4, (1.14 + free) / 2, free), (1.14, 1.7, (1.14 + free) / 2, free)
        for side in (1, -1):
            for low in (False, True):
                for a in aside:
                    for b in foot if low else (1.36, 1.9):
                        cx, cy = pw - a * rr if side == 1 else a * rr, ph - b * rr if low else b * rr
                        far = np.hypot(xx - cx * k, yy - cy * k) / (rr * k)
                        under = (far < 1.02).astype(np.float32)
                        if not low or b > 1:                     # and the crest over the N
                            under = np.maximum(under, (np.abs(xx - cx * k) < 0.30 * rr * k) & (np.abs(yy - (cy - 1.1 * rr) * k) < 0.12 * rr * k))
                        hidden = town * under
                        # All that it covers, measured against a whole compass laid on a crowded street.
                        cost = 2.2 * float(hidden.sum()) / (math.pi * (full * k) ** 2 * crowded)
                        cost += 0.8 * float((hidden > 0.55).sum()) / max(1.0, float(under.sum()))
                        cost += 2.0 * sum(math.hypot(x - cx, y - cy) < 1.12 * rr for x, y in spots)
                        cost += 0.10 * max(0, a - 1.14) + 0.10 * max(0, b - (1.14 if low else 1.36))      # a corner looks best
                        gone = 0.16 * (a < 1) + 0.20 * (low and b < 1) + 0.06 * (low and b < 0.2)
                        cost += (gone if spare is None else 0) + 0.90 * (1 - shrink) + 0.02 * low + 0.01 * (side == -1)
                        if best is None or cost < best[0]:
                            best = cost, cx, cy, rr
    return best[1:]


def draw_grand(pen, m, place, x0, y0, pw, ph, rng):
    """The compass over the map, with its sailing lines."""
    cx, cy, rr = place
    t = pen.t
    if m.rustic:
        fine, side = 2, int(2.5 * rr)
        im = Image.new("RGBA", (side * fine, side * fine), t.ink + (0,))
        q = Quill(ImageDraw.Draw(im), side * fine / 2, side * fine / 2, rr / 5 * fine, t, rng)
        rough_compass(q, lambda name, x, y, size: q.d.text((q.cx + x * q.e, q.y + y * q.e), name, font=pen.font("caps", size * q.e),
                                                          fill=t.accent if name == "N" else t.ink, anchor="mm"))
        alpha = im.getchannel("A").resize((side, side), Image.LANCZOS)
        im = im.convert("RGBa").resize((side, side), Image.LANCZOS).convert("RGBA")
        im.putalpha(alpha)
    else:
        pen.stamp(rhumbs(pw, ph, cx, cy, rr * 1.02, t), x0, y0)
        im = grand_compass(rr, t, rng, lambda name, n: carved(pen, name)(n))
    # The frame cuts it off, or on a map without one the edge of the sheet.
    room = pen.im.size if m.rustic else (pw, ph)
    left, top = (round(cx - im.width / 2), round(cy - im.height / 2)) if not m.rustic else (round(x0 + cx - im.width / 2), round(y0 + cy - im.height / 2))
    im = im.crop((max(0, -left), max(0, -top), min(im.width, room[0] - left), min(im.height, room[1] - top)))
    pen.stamp(im, max(0, left) + (0 if m.rustic else x0), max(0, top) + (0 if m.rustic else y0))


def empty_parts(img, water, plate, sea, views, taken):
    """What of the map must stay in view, as two masks on a copy 480 pixels long.

    The first is for pictures of the sea and the second for those on land: each is 1 where
    such a picture may not go. `taken` lists circles (x, y, r) that are already spoken for.
    """
    ph, pw = sea.shape
    k = 480 / max(pw, ph)
    size = max(2, round(pw * k)), max(2, round(ph * k))
    wet = cv2.resize(sea, size, interpolation=cv2.INTER_AREA)
    town = cv2.resize(built_up(img, water), size, interpolation=cv2.INTER_LINEAR)
    # Rock, trees and paths aren't built, but they are drawn. Open water's own ripples don't count.
    fine = max(1.0, 0.8 / k)
    grey = np.clip(plate.mean(2), 0, 1)
    drawn = np.clip((blur(grey, 3 * fine) - blur(grey, 0.4 * fine) - 0.03) / 0.12, 0, 1)
    drawn = blur(cv2.resize(drawn, size, interpolation=cv2.INTER_AREA), 2.2) * (1 - smoothstep(wet, 0.90, 1.0))
    near = lambda mask, r: cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    full = (town > 0.30) | (drawn > 0.17)
    keep = np.ones(full.shape, bool)
    edge = 0.022 * 480
    for x, y, w, h in views:
        keep[int(y * k + edge):int((y + h) * k - edge), int(x * k + edge):int((x + w) * k - edge)] = False
    yy, xx = np.ogrid[:size[1], :size[0]]
    for x, y, r in taken:
        keep |= np.hypot(xx - x * k, yy - y * k) < r * k + 4
    land, wide = near(wet < 0.97, 3), near(wet > 0.03, 3)
    return (full | keep | land), (full | keep | wide), k


def choose_fillers(rng, theme, rustic, at_sea, on_land, k, most):
    """Pictures for the empty parts of a map, as [(name, x, y, pixels to a unit)].

    A picture is only used where all of it fits over open water or bare ground at a decent
    size, so a map with no such place gets none, and a second or third needs more room than
    the first. `rng` settles which ones are tried first.
    """
    draw = fillers.sketched if rustic else fillers.engraved
    pool = list(fillers.POOLS[theme.name][rustic])
    pool = [pool[i] for i in rng.permutation(len(pool))]
    short = min(at_sea.shape)
    shapes = {}
    for name in pool:                                            # each one's outline, without its gaps
        a = np.asarray(draw(name, theme, 14).getchannel("A"), np.float32) / 255
        ys, xs = np.nonzero(a > 0.2)
        a = (a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0.2).astype(np.uint8)
        a = cv2.copyMakeBorder(a, 8, 8, 8, 8, cv2.BORDER_CONSTANT)
        shapes[name] = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))[8:-8, 8:-8].astype(np.float32)
    # The emptier the map, the more it can take.
    free = float(((~at_sea) | (~on_land)).mean())
    most = min(most, 1 if free < 0.10 else 2 if free < 0.28 else 3)
    out, at_sea, on_land = [], at_sea.copy(), on_land.copy()
    round_ = 0.014 * short                                       # bare ground to be left round each
    while len(out) < most:
        best, least = None, (0.16, 0.20, 0.24)[len(out)]
        for turn, name in enumerate(pool):
            shape, where = shapes[name], fillers.place(name)
            for part in ("sea", "land") if where == "sky" else (where,):
                block = at_sea if part == "sea" else on_land
                for size in (0.27, 0.24, 0.22, 0.20, 0.18, 0.16):    # of the map's shorter side, going by area
                    if size < least:
                        break
                    s = size * short / math.sqrt(shape.shape[0] * shape.shape[1])
                    w, h = (max(3, round(v * s)) for v in shape.shape[::-1])
                    kernel = (cv2.resize(shape, (w, h), interpolation=cv2.INTER_AREA) > 0.3).astype(np.uint8)
                    q = max(2, round(round_))
                    kernel = cv2.dilate(cv2.copyMakeBorder(kernel, q, q, q, q, cv2.BORDER_CONSTANT),
                                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1, 2 * q + 1))).astype(np.float32)
                    pad = max(kernel.shape)
                    hit = cv2.filter2D(cv2.copyMakeBorder(block.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=1),
                                       cv2.CV_32F, kernel)[pad:-pad, pad:-pad]
                    fits = (hit < 0.5).astype(np.uint8)
                    if not fits.any():
                        continue
                    # In the middle of the gap, not tucked against something.
                    room = cv2.distanceTransform(cv2.copyMakeBorder(fits, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    y, x = np.unravel_index(int(room.argmax()), room.shape)
                    worth = size / 0.27 - 0.035 * turn + 0.15 * min(1, float(room[y, x]) / (0.10 * short)) - 0.08 * (where == "sky")
                    if best is None or worth > best[0]:
                        best = worth, name, x, y, 14 * s, (w, h)
                    break                                        # smaller ones of it fit too, but add nothing
        if best is None:
            break
        _, name, x, y, unit, (w, h) = best
        out.append((name, x / k, y / k, unit / k))
        pool.remove(name)
        yy, xx = np.ogrid[:at_sea.shape[0], :at_sea.shape[1]]
        gap = 0.20 * short                                       # they are not a crowd
        close = np.hypot(np.maximum(abs(xx - x) - w / 2, 0), np.maximum(abs(yy - y) - h / 2, 0)) < gap
        at_sea |= close
        on_land |= close
    return out


def compose(m, img, boxes, data, args, banner=None, printed=None):
    rng = seeded(m.slug, "drawing", args.seed)
    theme = THEMES[args.theme] if args.theme != "auto" else theme_for(m.alignment) or THEMES["plain"]
    if m.rustic:
        theme = by_hand(theme)
    elif args.official_crests:
        crest = find_crest(theme.name, None if args.html else lambda url: fetch(url, Path(args.cache), args.refresh),
                           args.crests, log)
        if crest:
            theme = replace(theme, motif=crest)
    plain = theme                                                # fillers keep to the alignment's colours
    if m.city:
        theme = in_city_colour(theme, m.town.replace("_", " ") or m.title)
    if m.region:                                                 # its name has the colour of its land and weather
        theme = replace(theme, region=legible(region_colour(climate_for(m.region, args, province_of(m.page_url), True)), theme.paper))
        log(f"  region colour: #{bytes(theme.region).hex()}")
    var = vary(theme, m.town or m.slug, args.seed, m.slug)
    pool = POOLS[theme.name][m.rustic]
    known = HANDWRITTEN if m.rustic else ENGRAVED
    design = pool[int(seeded(m.town or m.slug, "header", args.seed).integers(len(pool)))]
    if args.header in known:
        design = args.header
    elif args.header != "auto":
        log(f"  {args.header} is not a header for {'small towns' if m.rustic else 'official maps'}, so using its usual one")
    log(f"  header: {design}")
    if m.city:
        log(f"  city colour: #{bytes(theme.city).hex()}")
    log(f"  theme: {theme.title}{', cheap hand-drawn copy' if m.rustic else ''}" + ("" if args.theme != "auto" else f" (alignment: {m.alignment or 'not given'})")
        + f"; {dict(none='unfolded', map='map-folded', quarters='folded in four', letter='folded in three', roll='rolled', crumple='crumpled')[var.fold]} {var.texture}, {', '.join(sorted(set(var.stains)))}")
    # Numbers printed on the source are part of the picture: keep them, draw none on top.
    markers = data.get("markers", [])
    img = img.copy()
    sh, sw = img.shape[:2]

    # Lift the original lettering out before redrawing.
    if markers and not data.get("clean"):
        mask = np.zeros((sh, sw), np.uint8)
        for k in markers:
            x, y = k["x"], k["y"]
            hw = k.get("w", sw * 0.017) / 2 + 3
            hh = k.get("h", sw * 0.013) / 2 + 3
            cv2.rectangle(mask, (int(x - hw), int(y - hh)), (int(x + hw), int(y + hh)), 255, -1)
        img = cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)
    if printed:                                                  # re-inked on the finished drawing
        img = cv2.inpaint(img, ((printed.halo > 0) | (printed.erase > 0)).astype(np.uint8), 4, cv2.INPAINT_TELEA)

    spec = args.water or data.get("water") or "auto"
    water = np.zeros((sh, sw), bool)
    for x, y, w, h in boxes:                                     # each view has its own light
        water[y:y + h, x:x + w] = find_water(img[y:y + h, x:x + w], spec)
    log(f"  water: {water.mean():.0%} of the picture ({spec})")

    try:
        a, b = (float(v) for v in args.screen.split(":"))
    except ValueError:
        raise RuntimeError("--screen must look like 16:9")
    screen = (1080 * a / b, 1080)
    if banner:
        # Hung dead straight on an official map. On a cheap one somebody just laid it down,
        # though all of a town's maps agree.
        lean = seeded(m.town or m.slug, "banner", args.seed)
        tilt = float(lean.choice([-1, 1]) * lean.uniform(1.2, 3.6)) if m.rustic else 0.0
        big, box = max(1, round(900 / max(banner.size))), is_plain_box(banner)
        room = Image.new("RGBA", (banner.width + 4, banner.height + 4), (0, 0, 0, 0))
        room.paste(banner, (2, 2))
        cloth = room.resize((room.width * big, room.height * big), Image.BICUBIC)
        if big > 1:                                              # round off the enlarged pixels
            shape = blur(np.asarray(cloth.getchannel("A"), np.float32) / 255, 0.75 * big)
            q = np.asarray(cloth, np.float32)
            solid = blur((q[..., 3] > 128).astype(np.float32), 0.75 * big) + 1e-3
            bled = np.dstack([blur(q[..., c] * (q[..., 3] > 128), 0.75 * big) / solid for c in range(3)])
            inner = blur((q[..., 3] > 250).astype(np.float32), 0.5 * big)[..., None]
            rgb = q[..., :3] * inner + bled * (1 - inner)
            q = np.dstack([rgb, 255 * smoothstep(shape, 0.36, 0.64)])
            cloth = Image.fromarray(np.clip(q + 0.5, 0, 255).astype(np.uint8), "RGBA")
        if box:                                                  # some of the wiki's are bare rectangles
            cloth = tear(cloth, seeded(m.town or m.slug, "torn banner", args.seed))
        banner = cloth.rotate(tilt, Image.BICUBIC, expand=True) if tilt else cloth
        banner = banner.crop(banner.getchannel("A").point(lambda v: 255 * (v > 8)).getbbox())

    def plan_for(size, markers, glyph):
        return make_plan(Pen(8, 8, theme, m.metropolis), m, size[0] / size[1], nearest_gap(markers, size[0]), banner, screen,
                         glyph / size[0] if printed else None if markers else 0.011, design)

    if len(boxes) == 1:
        plan = plan_for((sw, sh), markers, printed.height if printed else 0)
    else:
        choices = []
        for stacked in (False, True):
            gap = round(0.03 * sw)
            for _ in range(3):                                   # leave just enough for two frames
                new, size = arrange(boxes, stacked, gap)
                shrink = new[0][3] / boxes[0][3]
                moved = []
                for q in markers:
                    i = max(j for j, b in enumerate(boxes) if q["x"] >= b[0] or j == 0)
                    (ox, oy, ow, _), (nx, ny, nw, _) = boxes[i], new[i]
                    moved.append(dict(q, x=nx + (q["x"] - ox) * nw / ow, y=ny + (q["y"] - oy) * nw / ow))
                plan = plan_for(size, moved, printed.height * shrink if printed else 0)
                if plan is None:
                    break
                gap = round((0.3 * U if m.rustic else 2 * RIM + 0.35 * U) * size[0] / plan.pw)
            if plan:                                             # views read naturally side by side
                choices.append((plan.cost * (1.06 if stacked else 1), stacked, plan, new, size, moved))
        plan = None
        if choices:
            _, stacked, plan, new, size, markers = min(choices, key=lambda c: c[0])
            img, (sw, sh) = rearrange(img, boxes, new, size), size
            water = rearrange(water.astype(np.uint8), boxes, new, size) > 0
            if printed:
                printed = Printed(*(rearrange(q, boxes, new, size) for q in (printed.ink, printed.halo)),
                                  printed.height, printed.count, printed.erase, printed.colour)
                gaps = np.ones((sh, sw), np.float32)
                for x, y, w, h in new:
                    gaps[y:y + h, x:x + w] = 0
                printed.ink[gaps > 0] = printed.halo[gaps > 0] = 0
            boxes = new
            log(f"  {len(boxes)} views, {'one above the other' if stacked else 'side by side'}")
    if plan is None:
        raise RuntimeError("no layout fits this key")
    k = resolution(plan, sw, args)
    over = math.ceil(plan.over * k)
    W, H = min(args.max_size, int(plan.W * k)), min(args.max_size - over, int(plan.H * k))
    f, e = U * k, k                                              # type size, ornament scale
    x0, y0, pw, ph = (int(round(v * k)) for v in (plan.x, plan.y, plan.pw, plan.ph))
    where = " and ".join(t for t, c in (("above", plan.band), ("beside", plan.panel)) if c)
    log(f"  sheet {W}x{H}, map {pw}x{ph}, key {where or 'none'}, "
        f"lettering {f:.0f}px, {plan.waste:.0%} unused")
    if f < 20:
        log("  the lettering is small; a larger --max-size gives a sharper sheet")

    lettering = [tuple(v * k for v in b) for b in (plan.band_box, plan.panel_box, plan.title_at) if b]
    rgb, alpha = make_paper(theme, var, m.slug, H, W, MARGIN * k, args.seed, lettering, lettering[-1])
    plate, sea = draw_plate(rng, img, water, pw, ph, theme)
    if m.rustic:                                                 # thinner colour, and no frame
        plate = 1 - (1 - plate) * 0.88
        for i, b in enumerate(boxes):
            view = tuple(int(round(v * pw / sw)) for v in b) if len(boxes) > 1 else (0, 0, pw, ph)
            view = view[:2] + (min(view[2], pw - view[0]), min(view[3], ph - view[1]))
            fade_edges(plate, sea, view, f, seeded(m.slug, f"fade{i}", args.seed))

    # With several sections, markers and key take one colour per section. Numbers built into
    # an image can only be coloured as a whole, which is what a combined sheet needs.
    sections = key_sections(m)
    # A long key without sections changes colour every so many entries instead.
    split = m.combined or sum(bool(h) for h, _ in sections) > 1
    banded = bool(markers) and not split and len(m.key) > LONG_KEY
    if banded:
        part_of = {(0, label): i // BAND for i, (label, _) in enumerate(m.key)}
    else:
        part_of = {(i if m.combined else 0, label): i for i, (_, entries) in enumerate(sections) for label, _ in entries}
    count = max(part_of.values(), default=0) + 1
    fills = key_colours(theme, count) if m.combined or markers and split or banded else None

    def fill_for(part):
        return fills[part % len(fills)] if fills and part is not None else None

    def ink_for(part):
        return legible(fill_for(part), theme.paper) if fills and part is not None else theme.accent

    views = [tuple(int(round(v * pw / sw)) for v in b) for b in boxes]
    if len(views) == 1:
        views = [(0, 0, pw, ph)]
    if printed:
        tone = np.empty((ph, pw, 3), np.float32)
        tone[:] = theme.ink
        if m.combined:
            for i, (vx, vy, vw, vh) in enumerate(views):
                tone[vy:vy + vh, vx:vx + vw] = legible(fill_for(i), theme.paper, 6)
        plate = ink_printed(plate, printed, tone / 255 * (1 if m.combined else 0.8))
    names = []
    if m.combined:                                               # letter each district onto its view
        dots = [(q["x"] * pw / sw, q["y"] * pw / sw) for q in markers]
        if printed:
            n, _, _, mid = cv2.connectedComponentsWithStats((printed.halo > 0).astype(np.uint8))
            dots += [(x * pw / sw, y * pw / sw) for x, y in mid[1:n]]
        for part, view in zip(m.parts, views):
            name = place_name(Pen(8, 8, theme), part.district, 1.9 * f, view, plate, dots, 0.8 * f)
            if name:
                leave_uncoloured(plate, sea, name, view, seeded(m.slug, part.district, args.seed))
            names.append(name or dict(lines=[], box=(-9e9, 0, 0, 0)))
    blank = np.ones((ph, pw), bool)
    for vx, vy, vw, vh in views:
        blank[vy:vy + vh, vx:vx + vw] = False
    plate[blank] = 1
    sea[blank] = 0
    big = None if m.key else grand_place(img, water, printed, pw, ph, [(q["x"] * pw / sw, q["y"] * pw / sw) for q in markers],
                                          0.85 * MARGIN * k if m.rustic else None)
    if big:                                                      # the drawing stops short of the compass
        cx, cy, rr = big
        yy, xx = np.ogrid[:ph, :pw]
        near = smoothstep(np.hypot(xx - cx, yy - cy) / rr, 1.16, 0.90)[..., None]
        plate = plate + (1 - plate) * near * (0.55 if m.rustic else 0.80)
    bare = rgb.copy()
    rgb[y0:y0 + ph, x0:x0 + pw] *= plate

    # The theme's device, very faintly, behind the longest stretch of the key.
    if (plan.panel_box or plan.band_box) and not m.rustic:
        bx, by, bw, bh = (v * k for v in plan.panel_box or plan.band_box)
        size = int(min(bw, bh) * 0.82)
        if size > 120:
            mark = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
            theme.motif(ImageDraw.Draw(mark), size, size, size * 0.96, theme)
            mark = mark.resize((size, size), Image.LANCZOS).rotate(var.watermark * 57, Image.BICUBIC)
            q = np.asarray(mark, np.float32) / 255
            depth = q[..., 3] * (1 - q[..., :3].mean(2)) * (0.06 if theme.name == "plain" else 0.11)
            yy, xx = int(by + (bh - size) / 2), int(bx + (bw - size) / 2)
            rgb[yy:yy + size, xx:xx + size] *= 1 - depth[..., None]

    pen = Pen(W, H, theme)
    d = pen.d

    def by_pen(draw):
        """Draw something with `draw(pen)`; on a hand-drawn map its ink is thinner and lets the paper through."""
        if not m.rustic:
            return draw(pen)
        sheet = Pen(W, H, theme)
        draw(sheet)
        sheet.im.putalpha(sheet.im.getchannel("A").point(lambda v: round(v * HAND_INK)))
        pen.im.alpha_composite(sheet.im)

    pen.border(W, H, e)
    for vx, vy, vw, vh in views:
        pen.frame(x0 + vx, y0 + vy, min(x0 + vx + vw, x0 + pw), min(y0 + vy + vh, y0 + ph), e, var.flip)
    for i, name in enumerate(names):
        for x, y, text, size in name["lines"]:
            d.text((x0 + x, y0 + y), text, font=pen.font("caps", size), fill=ink_for(i), anchor="ms")
    scale, r = pw / sw, plan.r * k
    if fills:
        log(f"  colours: {count} {f'groups of {BAND}' if banded else 'sections'}" + (
            f" share {len(fills)} colours, so some repeat" if count > len(fills) else ", one each"))
    spots = spread([(q["x"] * scale, q["y"] * scale) for q in markers], pw, ph, r)
    for (mx, my), q in zip(spots, markers):
        pen.medallion(x0 + mx, y0 + my, r, str(q["n"]), fill_for(part_of.get((q.get("view", 0), str(q["n"])))))

    by_pen(lambda pen: draw_header(pen, m, plan.title, plan.title_at, k, plan.corner, seeded(m.town or m.slug, "ornament", args.seed)))

    if big:
        by_pen(lambda pen: draw_grand(pen, m, big, x0, y0, pw, ph, seeded(m.town or m.slug, "compass", args.seed)))

    # The key.
    kz, kf = k * plan.zoom, f * plan.zoom                        # a short key is larger than the rest
    tf, nf, hf = pen.font("text", kf), pen.font("num", kf * 0.9), pen.font("head", kf * 1.1)

    seal = []

    def set_columns(c, box):
        """Draw columns spaced across the box; return the depth used."""
        bx, by, bw, bh = (v * k for v in box)
        line, gap = STEP * kf, 0.0
        line = min(line * 1.14, max(line, (bh - 0.1 * f) / c.tall))    # open up to fill the height
        if c is plan.panel and plan.zoom > 1:                    # and more so when there is plenty of it
            gap = 0.9 * (kf - f)
            line = max(line, min(1.4 * STEP * kf, (KEY_SHARE * bh - gap) / c.tall))
            by, bh = by + gap, bh - gap
        wide = [col_width(q) * kz for q in c.cols]
        spare = bw - sum(wide)
        between = min(spare / max(1, len(wide) - 1), 3.2 * kf) if len(wide) > 1 else 0
        x = bx + (spare - between * (len(wide) - 1)) / 2
        for q, w in zip(c.cols, wide):
            y, num, left = by, max([it.num for it in q] or [0]) * kz, x
            for i, it in enumerate(q):
                if it.seal:                                      # at the foot of the last column
                    foot = by + bh
                    y += 0.5 * line
                    below = SEALS[theme.name].below
                    r = min((foot - y) / (1 + below), w * 0.43, 4.1 * f)
                    seal.append((x + w / 2, foot - below * r, r))
                    break
                if it.label is None:
                    y += 0.55 * line if i else 0
                    tint = ink_for(None if banded else it.section)
                    d.text((x, y + 0.88 * line), it.lines[0], font=hf, fill=tint, anchor="ls")
                    pen.heading(x, y + 1.15 * line, w, e * plan.zoom, tint)
                else:
                    if m.rustic:                                 # nobody ruled any lines
                        off = seeded(it.label + it.lines[0], "jitter").random(2)
                        x = left + 0.16 * kf * (off[0] - 0.5)
                        y += 0.10 * kf * (off[1] - 0.5)
                    d.text((x + num, y + 0.78 * line), it.label, font=nf, fill=ink_for(part_of.get((0, it.label)) if banded else it.section), anchor="rs")
                    for j, text in enumerate(it.lines):
                        d.text((x + num + NUMGAP * kz, y + (j + 0.78) * line), text, font=tf,
                               fill=theme.ink, anchor="ls")
                y += it.tall * line
            x = left + w + between
        return c.tall * line + gap

    if plan.band:
        set_columns(plan.band, plan.band_box)
    room = None
    if plan.panel_box:
        bx, by, bw, bh = (v * k for v in plan.panel_box)
        used = set_columns(plan.panel, plan.panel_box) + f if plan.panel else 0
        room = (bx, by + used, bw, (seal[0][1] - seal[0][2] - f if seal else by + bh) - by - used)

    if plan.seal:                                                # no key: beside the title
        seal.append(tuple(v * k for v in plan.seal))

    # Compass: in space left at the foot of the panel, or else a quiet map corner.
    taken = [(*q, 1.5 * r) for q in spots]                       # places on the map that are used
    if big:
        taken.append((big[0], big[1], 1.25 * big[2]))
    elif room and min(room[3], room[2]) > 6 * f:
        rr = min(room[3] * 0.48, room[2] * 0.48, 9 * f)
        by_pen(lambda pen: pen.compass(room[0] + room[2] / 2, room[1] + room[3] / 2, rr))
    else:
        def look(rr, across, down):
            """(cost, x, y) of the quietest of these places on the map."""
            busy = []
            for cx, cy in ((cx, cy) for cx in across for cy in down):
                a, b, c, g = (int(max(0, v)) for v in (cy - rr, cy + rr, cx - rr, cx + rr))
                hits = sum(math.hypot(sx - cx, sy - cy) < rr + r for sx, sy in spots)
                hits += 3 * any(bx - rr < cx < bx + bw + rr and by - rr < cy < by + bh + rr
                                for bx, by, bw, bh in (q["box"] for q in names))
                if printed:
                    hits += printed.halo[int(a / scale):int(b / scale), int(c / scale):int(g / scale)].any()
                busy.append((hits * 2 + 1 - sea[a:b, c:g].mean(), cx, cy))
            return min(busy)

        rr = min(pw, ph) * 0.085
        cost, cx, cy = look(rr, (rr * 1.2, pw - rr * 1.2), (rr * 1.2, ph - rr * 1.2))
        if cost >= 1.5:                                          # corners all taken: anywhere free of numbers
            rr *= 0.8
            cost, cx, cy = look(rr, np.linspace(rr * 1.4, pw - rr * 1.4, 40), np.linspace(rr * 1.4, ph - rr * 1.4, 28))
        if cost < 1.5:
            by_pen(lambda pen: pen.compass(x0 + cx, y0 + cy, rr))
            taken.append((cx, cy, 1.15 * rr))

    # Pictures for what is still empty. Always the same ones for the same map.
    if args.fillers:
        at_sea, on_land, small = empty_parts(img, water, plate, sea, views, taken)
        for q in names:                                          # clear of the districts' names
            bx, by, bw, bh = (int(v * small) for v in q["box"])
            for mask in (at_sea, on_land):
                if bx >= 0:
                    mask[max(0, by - 5):by + bh + 5, max(0, bx - 5):bx + bw + 5] = True
        if printed:                                              # and of numbers in the picture
            digits = cv2.resize(printed.halo, at_sea.shape[::-1], interpolation=cv2.INTER_AREA) > 0.02
            digits = cv2.dilate(digits.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            at_sea |= digits
            on_land |= digits
        for vx, vy, vw, vh in views if m.key else ():            # a view whose numbers weren't found may have them anywhere
            a, b, c, g = (int(v * small) for v in (vy, vy + vh, vx, vx + vw))
            if not any(vx <= x <= vx + vw and vy <= y <= vy + vh for x, y in spots) and not (printed and digits[a:b, c:g].any()):
                at_sea[a:b + 1, c:g + 1] = on_land[a:b + 1, c:g + 1] = True
        chosen = choose_fillers(seeded(m.slug, "fillers", args.seed), plain, m.rustic, at_sea, on_land, small, args.fillers)
        for name, cx, cy, unit in chosen:
            im = (fillers.sketched if m.rustic else fillers.engraved)(name, plain, unit)
            left, top = round(x0 + cx - im.width / 2), round(y0 + cy - im.height / 2)
            soft = 0.10 * min(im.size)                           # the drawing stops short of it
            pad = int(2.5 * soft)
            shape = np.pad(np.asarray(im.getchannel("A"), np.float32) / 255, pad)
            clear = smoothstep(blur(shape, soft), 0.02, 0.45)
            ax, ay = max(x0, left - pad), max(y0, top - pad)
            bx, by = min(x0 + pw, left - pad + clear.shape[1]), min(y0 + ph, top - pad + clear.shape[0])
            clear = clear[ay - top + pad:by - top + pad, ax - left + pad:bx - left + pad, None] * (0.55 if m.rustic else 0.70)
            rgb[ay:by, ax:bx] = rgb[ay:by, ax:bx] * (1 - clear) + bare[ay:by, ax:bx] * clear
            by_pen(lambda pen: pen.stamp(im, left, top))
        log(f"  fillers: {', '.join(q[0] for q in chosen) or 'none, as there is no empty space'}")

    credit = "Redrawn from a map by the UESPWiki (uesp.net) \u2013 CC BY-SA 2.5"
    d.text((1.75 * f, H - 1.75 * f), credit, font=pen.font("italic", 0.6 * f), fill=theme.ink + (33,), anchor="ls")

    # Print the ink: slightly uneven, never perfectly opaque, paper grain showing.
    ink = np.asarray(pen.im, np.float32) / 255
    a = ink[..., 3:] * (0.92 + 0.08 * noise(rng, H, W, 14, 3))[..., None]
    rgb = rgb * (1 - a) + ink[..., :3] * 0.98 * a
    # Ink and wash can only darken a sheet. The palest anything gets is the bare paper there,
    # so markers, glows and panels are patches of paper, never white.
    rgb = np.minimum(rgb, bare)
    rgba = np.dstack([np.clip(rgb, 0, 1), alpha])
    sheet = Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA")

    # What the region has done to it. The paper and the banner are separate things, so each
    # weathers by itself before one is laid on the other.
    if args.weathering > 0:
        climate = climate_for(args.region or m.region, args, province_of(m.page_url))
        log(f"  weathering: {describe(climate)}")

        def wear(thing, part="", boxes=(), unit=None):
            colours, clear = weather(thing, climate, m.slug + part, boxes, args.seed, args.weathering, unit)
            return Image.fromarray((np.dstack([colours, clear]) * 255 + 0.5).astype(np.uint8), "RGBA")

        sheet = wear(sheet, boxes=lettering)
    else:
        wear = None
    if plan.corner:
        fine = 0.5 * max(W, H) / 4096
        sheet = lay_banner(sheet, banner, plan.title.banner * k, plan.corner, over, round(INSET * k),
                           wear and (lambda cloth: wear(cloth, "|banner", unit=fine)))

    # Then the things weather doesn't touch.
    up = sheet.height - H                                        # the banner made it taller
    q = np.asarray(sheet, np.float32) / 255
    rgb, alpha = q[..., :3].copy(), q[..., 3]
    for sx, sy, r in seal[:1]:
        draw_seal(rgb, sx, sy + up, r, theme)
    return Image.fromarray((np.dstack([np.clip(rgb, 0, 1), alpha]) * 255 + 0.5).astype(np.uint8), "RGBA")


_region_pages = {}


def climate_for(region, args, province="rebuilt", guess=False):
    """The climate of a region: from the built-in list, or else from its page."""
    def look_up(name):
        if args.html:
            return ""
        if (name, province) not in _region_pages:
            try:
                page = fetch(page_url(name, province), Path(args.cache), args.refresh)
                _region_pages[name, province] = BeautifulSoup(page, "html.parser").get_text(" ")
            except Exception as e:                               # wear it a little anyway
                log(f"  no page for the region {name} ({e})")
                _region_pages[name, province] = ""
        return _region_pages[name, province]
    return climate_of(region, look_up, guess)


# --------------------------------------------------------------------------
# Packaging
# --------------------------------------------------------------------------

def pot(n):
    return 1 << (n - 1).bit_length()


def dxt5(rgba):
    """Compress an RGBA uint8 array (sides a multiple of 4) to DXT5 blocks."""
    h, w = rgba.shape[:2]
    out = []
    for y in range(0, h, 128):                                   # strips keep memory use low
        strip = rgba[y:y + 128]
        px = strip.reshape(len(strip) // 4, 4, w // 4, 4, 4).swapaxes(1, 2).reshape(-1, 16, 4)
        n = len(px)
        block = np.zeros(n, dtype=[("a0", "u1"), ("a1", "u1"), ("ai", "u1", 6),
                                   ("c0", "<u2"), ("c1", "<u2"), ("ci", "<u4")])
        al = px[..., 3].astype(np.float32)
        hi, lo = al.max(1), al.min(1)
        block["a0"], block["a1"] = hi, lo
        step = np.rint((hi[:, None] - al) / np.maximum(hi - lo, 1)[:, None] * 7).astype(int)
        code = np.array([0, 2, 3, 4, 5, 6, 7, 1], np.uint64)[step]
        bits = (code << (np.arange(16, dtype=np.uint64) * np.uint64(3))).sum(1).astype("<u8")
        block["ai"] = bits.view("u1").reshape(n, 8)[:, :6]

        # End points: the extremes along the block's main colour axis.
        c = px[..., :3].astype(np.float32)
        mean = c.mean(1, keepdims=True)
        d = c - mean
        cov = np.einsum("nki,nkj->nij", d, d)
        axis = np.ones((n, 3), np.float32)
        for _ in range(6):
            axis = np.einsum("nij,nj->ni", cov, axis)
            axis /= np.linalg.norm(axis, axis=1, keepdims=True) + 1e-6
        t = np.einsum("nki,ni->nk", d, axis)
        q = np.array([31, 63, 31], np.float32)
        def pack(v):
            i = np.rint(np.clip(mean[:, 0] + axis * v[:, None], 0, 255) / 255 * q).astype(int)
            return i[:, 0] << 11 | i[:, 1] << 5 | i[:, 2]
        def unpack(v):
            return np.stack([v >> 11, v >> 5 & 63, v & 31], 1) / q * 255
        e0, e1 = pack(t.max(1)), pack(t.min(1))
        e0, e1 = np.maximum(e0, e1), np.minimum(e0, e1)
        p0, p1 = unpack(e0), unpack(e1)
        pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1).astype(np.float32)
        pick = ((c[:, :, None] - pal[:, None]) ** 2).sum(3).argmin(2).astype(np.uint64)
        block["c0"], block["c1"] = e0, e1
        block["ci"] = (pick << (np.arange(16, dtype=np.uint64) * np.uint64(2))).sum(1)
        out.append(block.tobytes())
    head = struct.pack("<4s7I44x2I4s5I5I", b"DDS ", 124, 0x81007, h, w, w * h, 0, 0,
                       32, 4, b"DXT5", 0, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0)
    return head + b"".join(out)


def save_texture(sheet, path):
    """Power-of-two canvas, artwork at top left, transparent elsewhere."""
    canvas = Image.new("RGBA", (pot(sheet.width), pot(sheet.height)), (0, 0, 0, 0))
    canvas.paste(sheet, (0, 0))
    if path.suffix == ".dds":
        path.write_bytes(dxt5(np.asarray(canvas)))
    else:
        canvas.save(path)


def lua(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def write_pack(folder, prefix):
    """Rebuild maps.lua from every map generated into this pack so far."""
    items = json.loads((folder / "pack.json").read_text("utf8"))
    out = ["return {"]
    for ident, it in sorted(items.items()):
        out += [f"\t[{lua(ident)}] = {{",
                f"\t\tname = {lua(it['name'])},",
                f"\t\tpath = {lua(prefix + it['file'])},",
                f"\t\twidth = {it['width']},",
                f"\t\theight = {it['height']},",
                "\t},"]
    out.append("}")
    (folder / "maps.lua").write_text("\n".join(out) + "\n", "utf8")
    cred = ["The maps in this folder are adapted from images on the UESPWiki (https://uesp.net),",
            "used under CC BY-SA 2.5 (https://creativecommons.org/licenses/by-sa/2.5/).",
            "The adapted maps are released under the same licence.", ""]
    cred += [f"- {it['name']}: {it['source']}\n  original image: " + "\n  and: ".join(it.get("images") or [it["image"]])
             + (f"\n  banner: {it['banner']}" if it.get("banner") else "") for it in items.values()]
    (folder / "CREDITS.txt").write_text("\n".join(cred) + "\n", "utf8")


def forget(folder, prefix, page, images, keep=None):
    """Drop maps of this wiki page made from these images by an earlier run, other than `keep`."""
    man = folder / "pack.json"
    items = json.loads(man.read_text("utf8")) if man.exists() else {}
    gone = [k for k, it in items.items() if k != keep and it["source"] == page and images & set(it.get("images") or [it["image"]])]
    for k in gone:
        (folder / items.pop(k)["file"]).unlink(missing_ok=True)
    if gone:
        man.write_text(json.dumps(items, indent=1), "utf8")
        write_pack(folder, prefix)
        log(f"  removed {len(gone)} made by an earlier run from the pack")


def load_banner(m, args):
    """The page's banner as a trimmed RGBA image, or None."""
    if args.no_banner or not (args.banner or (m.banner_url and not args.image)):
        return None
    try:
        raw = Path(args.banner).read_bytes() if args.banner \
            else fetch(m.banner_url, Path(args.cache), args.refresh)
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        return im.crop(im.getchannel("A").getbbox() or (0, 0) + im.size)
    except Exception as e:                                       # decoration only, so carry on
        log(f"  banner skipped: {e}")
        return None


def process(m, imgs, args, folder, prefix):
    name = m.title + (f", {m.district}" if m.district else "")
    count = sum(len(entries) for _, entries in key_sections(m))
    log(f"{name}: " + " and ".join(f"{i.shape[1]}x{i.shape[0]}" for i in imgs) + f" source, {count} key entries")
    img, boxes = as_strip(imgs)
    trim = 2 if len(imgs) > 1 else 0
    parts = m.parts or [m]
    side = Path(args.markers)
    side.mkdir(parents=True, exist_ok=True)
    js, ed = side / f"{m.slug}.json", side / f"{m.slug}.editor.html"
    saved = json.loads(js.read_text("utf8")) if js.exists() else {}
    for k in saved.get("markers", []):                           # "2:14" is number 14 on view 2
        if m.combined and ":" in str(k["n"]):
            view, k["n"] = str(k["n"]).split(":", 1)
            k["view"] = int(view) - 1
    use = {k: v for k, v in saved.items() if k != "markers"}
    use["markers"] = []

    # A shared key covers all the views at once; on a combined sheet each view has its own.
    whole = (0, 0, img.shape[1], img.shape[0])
    if m.combined:
        areas = [(b, [q], [k for k, _ in q.key]) for b, q in zip(boxes, parts)]
    else:
        areas = [(whole, parts, [k for k, _ in m.key])]
    printed = style = None
    if len(areas) > 1 and not args.redraw_numbers:               # learn the lettering where there's most
        (x0, y0, w, h), members, labels = max(areas, key=lambda a: len(a[2]))
        if not any(q.marks is None or q.marks for q in members):
            style = find_printed(img[y0:y0 + h, x0:x0 + w], labels)
    for view, (box, members, labels) in enumerate(areas):
        x0, y0, w, h = box
        crop = img[y0:y0 + h, x0:x0 + w]
        where = f"{members[0].district}: " if m.combined else ""
        layered = any(q.marks is None or q.marks for q in members)
        mine = [k for k in saved.get("markers", []) if k.get("view", 0) == view]
        found = []
        if mine and (layered or args.redraw_numbers):
            found = mine
            log(f"  numbers: {where}{len({str(k['n']) for k in mine})} from {js}")
        elif layered:
            for q in members:
                i = parts.index(q)
                src, (bx, _, bw, _) = imgs[i].shape[1], boxes[i]
                k = bw / (src - 2 * trim)
                found += [dict(n=a["n"], x=round(bx + (a["x"] * src - trim) * k, 1),
                               y=round((a["y"] * src - trim) * k, 1)) for a in q.marks or []]
            log(f"  numbers: {where}layered on the page with HTML, so drawing all {len(found)}" if found
                else f"  numbers: {where}positions unknown; place them in {ed}")
            use["clean"] = True
        elif args.redraw_numbers and labels:
            found = [] if args.no_ocr else ocr_markers(crop, labels)
            for k in found:
                k["x"], k["y"] = k["x"] + x0, k["y"] + y0
            found.sort(key=lambda k: labels.index(k["n"]))
            log(f"  numbers: {where}read {len(found)} of {len(labels)} from the image to redraw")
        elif labels:
            one = (find_printed(crop, labels, style) if style else None) or find_printed(crop, labels)
            log(f"  numbers: {where}built into the image, so none added"
                + (f" ({one.count} re-inked in place)" if one else ""))
            if one is None:
                log("  note: they couldn't be told apart from the map, so they may look faint; "
                    "--redraw-numbers replaces them")
            else:
                if one.lost:
                    log(f"  note: {where}not found in the image: {', '.join(one.lost)}. They may look faint; "
                        "--redraw-numbers draws them all anew")
                if printed is None:
                    blank = np.zeros(img.shape[:2], np.float32)
                    printed = Printed(blank.copy(), blank.copy(), 1e9, 0, blank.copy())
                for a, b in ((printed.ink, one.ink), (printed.halo, one.halo), (printed.erase, one.erase)):
                    a[y0:y0 + h, x0:x0 + w] = b
                printed.height = min(printed.height, one.height)
                printed.count += one.count
        if found or layered or args.redraw_numbers:
            left = [l for l in labels if l not in {str(k["n"]) for k in found}]
            if left:
                log(f"           {where}not placed: {', '.join(left)}. Place them in {ed}")
        use["markers"] += [dict(k, view=view) for k in found]
    write_editor(ed, img, m, use)
    sheet = compose(m, img, boxes, use, args, load_banner(m, args), printed)

    folder.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "", m.slug.replace(" ", "_")) or "map"
    file = f"{safe}.{args.format}"
    save_texture(sheet, folder / file)
    prev = Path(args.previews)
    prev.mkdir(parents=True, exist_ok=True)
    sheet.save(prev / f"{safe}.png")
    ident, images = "uesp_tr_" + safe.lower(), [q.image_url for q in parts]
    forget(folder, prefix, m.page_url, set(images), keep=ident)
    images += [u for q in parts for u in q.sources]
    man = folder / "pack.json"
    items = json.loads(man.read_text("utf8")) if man.exists() else {}
    items[ident] = dict(name=m.title + (f": {m.district}" if m.district else ""), file=file, width=sheet.width,
                                            height=sheet.height, source=m.page_url, image=images[0], images=images,
                                            banner="" if args.no_banner else m.banner_url)
    man.write_text(json.dumps(items, indent=1), "utf8")
    write_pack(folder, prefix)
    log(f"  wrote {folder / file}")


def main():
    ap = argparse.ArgumentParser(description="Paper maps from UESP pages.")
    ap.add_argument("pages", nargs="*", help='location names ("Bal Foyen") or wiki page URLs')
    ap.add_argument("-all", "--all", action="store_true",
                    help="every settlement on the wiki's lists that has a map, down to outposts (Tier VII)")
    ap.add_argument("--province", choices=["all"] + list(PROVINCES), default="all",
                    help="only Tamriel Rebuilt (rebuilt), the base game (morrowind) or its expansions (tribunal, bloodmoon), "
                         "Project Cyrodiil (cyrodiil) or Skyrim: Home of the Nords (skyrim)")
    ap.add_argument("--missing", action="store_true", help="skip towns that are already in the pack")
    ap.add_argument("--pack", default="UESP Paper Maps", help="name of the map pack folder")
    ap.add_argument("--out", default="output", help="mod folder to write (default: output)")
    ap.add_argument("--target", choices=["openmw", "mwse"], default="openmw")
    ap.add_argument("--path-prefix", help="override the folder part of `path` in maps.lua")
    ap.add_argument("--format", choices=["dds", "tga", "png"], default="dds")
    ap.add_argument("--type-size", type=int, default=32,
                    help="lettering size in pixels that sets the resolution (default 32)")
    ap.add_argument("--max-size", type=int, default=4096, help="longest side allowed (default 4096)")
    ap.add_argument("--screen", default="16:9", help="screen shape to fit the sheet to (default 16:9)")
    ap.add_argument("--banner", help="use this image as the banner")
    ap.add_argument("--no-banner", action="store_true", help="leave the banner out")
    ap.add_argument("--water", help='"auto", "none", or colours such as "#5a6b78:12,#40505a"')
    ap.add_argument("--markers", default="markers", help="folder for marker files and editors")
    ap.add_argument("--previews", default="previews", help="folder for PNG previews")
    ap.add_argument("--include-underground", action="store_true",
                    help="also make maps of sewers, catacombs and the like")
    ap.add_argument("--redraw-numbers", action="store_true",
                    help="replace numbers built into the image with drawn markers")
    ap.add_argument("--no-ocr", action="store_true", help="do not try to read the printed numbers")
    ap.add_argument("--theme", choices=["auto"] + list(THEMES), default="auto",
                    help="style to use (default: from the page's Alignment)")
    ap.add_argument("--seed", type=int, help="change the paper's stains, tears and folds")
    ap.add_argument("--official-crests", action="store_true", help="use crests read from the wiki's pictures (rough)")
    ap.add_argument("--crests", default="crests", help="folder with your own crest pictures, e.g. redoran.png")
    ap.add_argument("--weathering", type=float, default=1.0, metavar="0-2", help="how worn the maps are (0 for none, default 1)")
    ap.add_argument("--region", help="weather the maps as if from this region")
    ap.add_argument("--cache", default=".wikicache")
    ap.add_argument("--refresh", action="store_true", help="download again instead of using the cache")
    ap.add_argument("--html", help="use a saved copy of the wiki page (one page only)")
    ap.add_argument("--image", action="append",
                    help="use a local copy of the map image (one page only; repeat for several views)")
    ap.add_argument("--style", choices=["auto", "official", "rustic"], default="auto",
                    help="finely made or cheap maps (default: rustic for Tier IV and below)")
    ap.add_argument("--header", choices=("auto",) + HEADERS, default="auto",
                    help="how the title is set out (default: picked by the town's name from its alignment's own)")
    ap.add_argument("--fillers", type=int, choices=range(4), default=3, metavar="0-3",
                    help="most pictures to put in a map's empty parts (default 3; 0 for none)")
    ap.add_argument("--separate", action="store_true", help="never put several views on one sheet")
    args = ap.parse_args()
    if args.all and (args.pages or args.html or args.image or args.banner):
        ap.error("--all makes every town, so it can't be combined with town names, --html, --image or --banner")
    if not args.pages and not args.all:
        ap.error("name at least one town, or use --all")
    if (args.html or args.image) and len(args.pages) > 1:
        ap.error("--html and --image work with a single page")
    if args.max_size not in (2048, 4096, 8192):
        ap.error("--max-size must be 2048, 4096 or 8192")

    root = "Wayfarers Atlas Maps" if args.target == "openmw" else "MWSE/mods/Map and Compass"
    folder = Path(args.out) / root / args.pack
    prefix = args.path_prefix if args.path_prefix is not None else f"{root}/{args.pack}/"
    pages, absent, unread = args.pages, [], []
    if args.all:
        places = []
        for q in PROVINCES if args.province == "all" else [args.province]:
            try:
                found = [(PROVINCES[q] + name, tier, part, there) for name, tier, part, there in list_places(args, q)
                         if tier <= LAST_TIER and not part]
                places += found
                log(f"{q}: {len(found)} settlements listed")
            except Exception as e:                               # the other lists may be fine
                unread.append((q, e))
                log(f"{q}: couldn't read the wiki's list of settlements ({e}), so leaving it out")
        if not places:
            sys.exit("None of the wiki's lists of settlements could be read")
        pages = [name for name, _, _, there in places if there]
        absent = [re.split("[:/]", name)[-1] for name, _, _, there in places if not there]
        log(f"{len(pages)} settlements to look at. Stop with Ctrl+C; --missing carries on from there.")
    man = folder / "pack.json"
    have = {it["source"] for it in json.loads(man.read_text("utf8")).values()} if args.missing and man.exists() else set()

    made, already, bare, failed, stopped, done = [], [], list(absent), [], False, set()
    for n, page in enumerate(pages, 1):
        name = plain_name(re.split("[:/]", page)[-1]) if args.all else page
        if args.all:
            log(f"\n[{n}/{len(pages)}] {name}")
        try:
            url = page_url(page) if args.all else find_page(page, args)
            if url in done:                                      # came with its city
                log("  made with its city")
                continue
            count = make_page(url, args, folder, prefix, have, done, failed)
            if count is None:
                already.append(name)
                log("  already in the pack")
            elif count:
                made.append((name, count))
            else:
                bare.append(name)
                log("  no suitable map on its page")
        except KeyboardInterrupt:
            stopped = True
            log("\nstopped")
            break
        except Exception as e:
            failed.append((name, e))
            log(f"{name}: FAILED - {e}")
    if args.all:
        total = sum(c for _, c in made)
        log(f"\n{total} map{'s' * (total != 1)} of {len(made)} settlement{'s' * (len(made) != 1)} in {folder}")
        if already:
            log(f"already in the pack: {len(already)}")
        if bare:
            log(f"no suitable map on the wiki ({len(bare)}): {', '.join(bare)}")
        if unread:
            log("lists that couldn't be read: " + ", ".join(f"{q} ({e})" for q, e in unread))
        if failed:
            log(f"failed ({len(failed)}), worth another try with --all --missing:")
            for name, e in failed:
                log(f"  {name}: {e}")
    sys.exit(1 if failed or stopped or unread else 0)


def make_page(url, args, folder, prefix, have=frozenset(), done=None, trouble=None):
    """Make the maps on one wiki page, and on those of a city's quarters.

    Returns how many there were, or None if all of them were in the pack (`have`) already.
    """
    done = set() if done is None else done
    html = Path(args.html).read_bytes() if args.html else fetch(url, Path(args.cache), args.refresh)
    tiers = settlement_tiers(args, province_of(url))
    where, me = province_of(url), plain_name(urllib.parse.unquote(url.rsplit("/", 1)[-1]).split(":")[-1])
    vivec, mournhold = where == "morrowind" and me == "Vivec", where == "tribunal" and me == "Mournhold"
    cantons = canton_pages(args) if where == "morrowind" and not args.html else []
    quarters = [] if args.html else [(q, page_url(q, "tribunal")) for q in MOURNHOLD] if mournhold else quarter_links(html, url) if where in ("cyrodiil", "skyrim") else cantons if vivec else []
    done.add(url)
    count = None if url in have else 0
    if url not in have:
        maps, skipped = parse_page(html, url, args.include_underground, not args.separate)
        city = city_of(maps[0], tiers) if maps and where in ("cyrodiil", "skyrim") else ""
        if city:                                                 # a quarter, asked for by itself
            join_city(maps, city, me)
        elif any(url == q for _, q in cantons):
            join_vivec(maps, me)
        elif where == "tribunal":
            join_mournhold(maps, "" if mournhold else me)
        count = make_maps(maps, skipped, html, url, args, folder, prefix, tiers, bool(quarters) and not vivec)
    for name, there in quarters:
        done.add(there)
        if there in have:
            continue
        try:
            log(f"  {name}:")
            page = fetch(there, Path(args.cache), args.refresh)
            maps, skipped = parse_page(page, there, args.include_underground, not args.separate)
            join_vivec(maps, name) if vivec else join_mournhold(maps, name) if mournhold else join_city(maps, me, name)
            # A canton's page has plans of single floors too; only those with a key are wanted.
            count = (count or 0) + make_maps(maps, skipped, page, there, args, folder, prefix, tiers, not vivec, vivec)
        except Exception as e:                                   # the other quarters may be fine
            log(f"  {name}: FAILED - {e}")
            done.discard(there)
            if trouble is not None:
                trouble.append((name, e))
    return count


def make_maps(maps, skipped, html, url, args, folder, prefix, tiers, keyless=False, strict=False):
    """Draw the maps read from a page.

    `keyless` allows a city's overview, which has no key, and `strict` insists on one.
    """
    for m in skipped:
        log(f"{m.title}: skipping {urllib.parse.unquote(m.image_url.rsplit('/', 1)[-1])} (underground)")
    forget(folder, prefix, url, {m.image_url for m in skipped})
    for m in maps:
        tier = tiers.get(m.town.replace("_", " ").lower(), 99)
        m.city = tier <= SMALLEST_CITY
        m.metropolis = tier == 2 and args.style != "rustic"
        m.rustic = args.style == "rustic" or (args.style == "auto" and tier >= 4)
    if not maps and not skipped and not args.all and not keyless and not strict:
        raise RuntimeError("no map image found on this page")
    if args.image:
        maps = maps[:1]
        if maps and len(args.image) > 1 and not maps[0].parts:
            maps[0].parts = [maps[0]] * len(args.image)
    count = 0
    for m in maps:
        parts = m.parts or [m]
        if not m.key and strict and not (Path("keys") / f"{m.slug}.txt").exists():
            log(f"  leaving out {urllib.parse.unquote(m.image_url.rsplit('/', 1)[-1])}: it has no key")
            continue
        if not m.key or any(q.marks is None for q in parts):
            rescue_key(m, html, args)
        if (args.all or strict) and not m.key and not keyless:                               # a locator or the like, not a town plan
            log(f"  leaving out {urllib.parse.unquote(m.image_url.rsplit('/', 1)[-1])}: it has no key")
            continue
        imgs = []
        for n, q in enumerate(parts):
            if args.image and n >= len(args.image):
                break
            raw = Path(args.image[n]).read_bytes() if args.image \
                else fetch(q.image_url, Path(args.cache), args.refresh)
            imgs.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
            if imgs[-1] is None:
                raise RuntimeError(f"could not read the image {q.image_url}")
            if province_of(url) == "tribunal" and m.key == [] and q.image_url.endswith("Mournhold_02.jpg"):
                every, _ = zip(*(parse_page(fetch(page_url(p, "tribunal"), Path(args.cache), args.refresh), page_url(p, "tribunal")) for p in MOURNHOLD))
                q.sources = [v[0].image_url for v in every]
                imgs[-1] = mournhold_whole({p: cv2.imdecode(np.frombuffer(fetch(u, Path(args.cache), args.refresh), np.uint8), cv2.IMREAD_COLOR) for p, u in zip(MOURNHOLD, q.sources)})
            elif province_of(url) == "tribunal":
                imgs[-1] = mournhold_part(imgs[-1], bool(m.key))
        process(m, imgs, args, folder, prefix)
        count += 1
    return count


if __name__ == "__main__":
    main()
