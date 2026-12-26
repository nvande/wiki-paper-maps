#!/usr/bin/env python3
"""
bundle.py - the mod as separate downloads, for those who don't play with everything.

    python bundle.py            # from the finished atlas in output/, into build/downloads/

Run wikimap.py and build_atlas.py first. The base game's file works alone, and the others are added to it: Tamriel
Rebuilt, Project Cyrodiil and Skyrim: Home of the Nords. No two of them hold the same file, so they can go into one
folder or into one each. The base file has the scripts and the data of the whole atlas; `split.lua` in it says what belongs
to which part, and viewer/mod/scripts/TamrielAtlas/parts.lua takes out what isn't installed. output/ is left as it is.
"""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import build_atlas
from themes import blur

HERE = Path(__file__).resolve().parent
NAME = "Tamrielic Cartographers Atlas"
TEXTURES, SCRIPTS, PACKS, PACK = "textures/TamrielAtlas", "scripts/TamrielAtlas", "Wayfarers Atlas Maps", "UESP Paper Maps"
# id: (title of the download, how its wiki pages begin, the maps of the atlas that everything of it hangs from)
OPTIONS = dict(stand_in=False, tiles=False, released=False, sample_places=False, pack=None, blank_towns=False, overlay_places=True, town_previews=None, no_regions=False,
               redraw=None, max_size=4096, web_size=2048, theme=None, header="auto", weathering=1.0, fillers=3, cache=str(HERE / ".wikicache"))     # as in build_atlas.py
PARTS = {"base": ("Base Game and DLC", ("Morrowind:", "Tribunal:", "Bloodmoon:"), ()),
         "rebuilt": ("Tamriel Rebuilt", "Tamriel_Rebuilt:", ("east", "west")),
         "cyrodiil": ("Project Cyrodiil", "Project_Tamriel:Cyrodiil/", ("cyrodiil",)),
         "skyrim": ("Skyrim Home of the Nords", "Project_Tamriel:Skyrim/", ("skyrim",))}


def pack_of(part):
    return PACK if part == "base" else f"{PACK} - {PARTS[part][0]}"


def divide(data, pack):
    """({map: part}, {map of the base file: {part: names of its places there}}, {town: a map of its own part})."""
    maps, belongs = data["maps"], {}
    source = {f"{PACKS}/{PACK}/{v['file']}": v["source"].split("/wiki/")[1] for v in pack.values()}
    whose = lambda page: next(p for p, (_, start, _) in PARTS.items() if page.startswith(start))
    for i, m in maps.items():
        page = source.get(m["texture"]["path"])
        if page:
            belongs[i] = whose(page)
            continue
        up = i
        while up and not any(up in tops for _, _, tops in PARTS.values()):
            up = maps[up].get("parent")
        belongs[i] = next((p for p, (_, _, tops) in PARTS.items() if up in tops), "base")
    sections = json.loads((HERE / "data" / "morrowind.json").read_text("utf8"))["sections"]
    places = {}
    for i, m in maps.items():
        if belongs[i] != "base" or i == data["root"]:            # all of Tamriel's cities stay on Tamriel's map
            continue
        (x0, y0, x1, y1), at = m.get("cells") or (0, 0, 0, 0), m.get("plate")
        for p in m.get("points") or []:
            x, y = x0 + (p["x"] - at["x"]) / at["w"] * (x1 - x0), y1 - (p["y"] - at["y"]) / at["h"] * (y1 - y0)
            n = build_atlas.section_at(sections, x, y)
            part = belongs[p["target"]] if p.get("target") else belongs[sections[n - 1]["id"]] if n else "base"
            if part != "base":
                places.setdefault(i, {}).setdefault(part, []).append(p)
    homes = {}
    for i, m in maps.items():
        if m.get("parent") and belongs[m["parent"]] != belongs[i] and belongs[i] == "base":
            first = (m.get("set") or [i])[0]
            homes[i] = next(k for k in reversed(list(maps)) if belongs[k] == "base" and k != data["root"] and any(p.get("target") == first for p in maps[k].get("points") or []))
    return belongs, places, homes


def pictures(q):
    """The paths of all textures named in a piece of the data."""
    if isinstance(q, dict):
        return ({q["path"]} if "path" in q else set()).union(*map(pictures, q.values()))
    return set().union(*map(pictures, q)) if isinstance(q, list) else set()


def without(ident, names):
    """A sheet as it is without some places: the file of its texture. The engraver leaves bare paper round every name and sign,
    also where the pieces lie that a part brings. Here the drawing goes on under them; all else is the same, line by line."""
    class Found(Exception):
        pass

    class Listen(build_atlas.Atlas):
        def put(self, s, name, title, parent, work, lay=None, border=None, worlds=("morrowind",)):
            if name == ident:
                self.found = s, work, border, worlds
                raise Found

    last = build_atlas.WORK / "options.json"                     # drawn with the options of the last build
    args = build_atlas.argparse.Namespace(**OPTIONS)
    for k, v in (json.loads(last.read_text("utf8")) if last.exists() else {}).items():
        setattr(args, k, v)
    a = Listen(args, draft=True)
    try:
        a.gather()
    except Found:
        pass
    s, work, border, worlds = a.found
    usual = s.options

    def options(*q, **k):                                        # not over the preview of the real sheet
        o = usual(*q, **k)
        o.out = str(build_atlas.WORK / "alone" / "png")
        return o
    s.options = options
    mark = hashlib.sha256(repr((s.made_from(*worlds), sorted(names), ident)).encode()).hexdigest()[:12]
    file = build_atlas.WORK / "alone" / f"{ident}-{mark}.dds"
    if file.exists():
        return file
    print(f"drawing {ident} without {len(names)} places", flush=True)
    finish = s.a.finish                                          # `caught` would have it drawn twice
    with build_atlas.caught(s.a, s.wm, border):
        class Chart(s.a.Chart):
            bare = True

            def draw(self, plate, sea, img, theme):
                plate, sea = super().draw(plate, sea, img, theme)
                ph, pw = sea.shape
                f = self.small * pw / (60 * (pw / ph) ** .5)
                parts = {n: Image.new("RGBA", (pw, ph), theme.ink + (0,)) for n in ("all", "stay", "print")}
                pieces = [(p.name, q) for p, _, _, _, qs in self.tokens for q in qs]
                taken = {id(q[0]) for _, q in pieces}
                other = [q[:3] for q in self.names if id(q[0]) not in taken]          # names of lands, and the legend
                for to, what in (("all", [q for _, q in pieces] + other), ("stay", [q for n, q in pieces if n not in names] + other), ("print", other)):
                    for im, x, y in what:
                        parts[to].alpha_composite(im, (x, y))

                def bared(im):                                   # as in atlas.py
                    grown = im.getchannel("A").filter(ImageFilter.MaxFilter(2 * max(1, round((.10 if self.crags is None else .17) * f)) + 1))
                    return np.clip(blur(np.asarray(grown, np.float32) / 255, .10 * f) * 1.1, 0, 1)[..., None] * .86
                q = np.asarray(parts["print"], np.float32) / 255
                ink = q[..., 3:] * .94
                was, now = bared(parts["all"]), bared(parts["stay"])
                plate = ((plate - q[..., :3] * ink) / (1 - ink) - was) / (1 - was)
                plate = plate + (1 - plate) * now
                return np.clip(plate * (1 - ink) + q[..., :3] * ink, 0, 1), sea
        s.a.Chart, s.a.finish = Chart, finish
        sheet = work()[0]
    file.parent.mkdir(exist_ok=True)
    fresh = file.with_suffix(".new.dds")
    s.wm.save_texture(sheet, fresh)
    fresh.replace(file)
    return file


def write(out, made):
    mod, data = build_atlas.MOD, made["data"]
    pack = json.loads((mod / PACKS / PACK / "pack.json").read_text("utf8"))
    belongs, places, homes = divide(data, pack)
    files = {p: {} for p in PARTS}                               # path in the zip: a file, or its text
    whose = {}
    for i, m in data["maps"].items():
        guests = {id(q): p for p, qs in places.get(i, {}).items() for q in qs}
        for q in m.get("points") or []:
            for t in pictures(q):
                whose[t] = guests.get(id(q), belongs[i])
        for q in m.get("areas") or []:
            for t in pictures(q):                                # a light goes with what it opens
                whose[t] = belongs[i] if belongs[i] != "base" else belongs[q["target"]]
        whose[m["texture"]["path"]] = belongs[i]
    for t in pictures(data["marks"]):
        whose[t] = "base"
    for t, part in whose.items():
        if not t.startswith(PACKS):
            files[part][t] = mod / t

    alone = {}                                                   # the base file's own pictures of the maps that others add to
    for i, by in places.items():
        (part, qs), = by.items()                                 # so far only Tamriel Rebuilt does
        was = data["maps"][i]["texture"]
        path = was["path"].replace(".dds", "_alone.dds")
        files["base"][path] = without(i, {q["name"] for q in qs})
        files[part][was["path"]] = files["base"].pop(was["path"])
        alone.setdefault(part, {})[i] = {**was, "path": path}

    credits = re.split(r"\n(?=- )", (mod / PACKS / PACK / "CREDITS.txt").read_text("utf8").rstrip("\n"))
    for part, (title, start, _) in PARTS.items():                # each a pack of its own for Wayfarer's Atlas too
        mine = {k: v for k, v in pack.items() if v["source"].split("/wiki/")[1].startswith(start)}
        folder = f"{PACKS}/{pack_of(part)}"
        for v in mine.values():
            files[part][f"{folder}/{v['file']}"] = mod / PACKS / PACK / v["file"]
        rows = "".join(f"\t[{build_atlas.lua(k)}] = {{\n\t\tname = {build_atlas.lua(v['name'])},\n\t\tpath = {build_atlas.lua(folder + '/' + v['file'])},\n\t\twidth = {v['width']},\n\t\theight = {v['height']},\n\t}},\n"
                       for k, v in sorted(mine.items()))
        files[part][f"{folder}/maps.lua"] = "return {\n" + rows + "}\n"
        kept = [c for c in credits[1:] if c.split("\n")[0].split("/wiki/")[-1].startswith(start)]
        assert len(kept) >= len({v["source"] for v in mine.values()}), f"credits of {title} are missing"
        files[part][f"{folder}/CREDITS.txt"] = "\n".join([credits[0]] + kept) + "\n"
        if part != "base":
            files[part][f"{TEXTURES}/parts/{part}.txt"] = f"{title}, for the {NAME}. The base file looks for this one.\n"
            files[part][f"{TEXTURES}/parts/{part}-credits.txt"] = (mod / TEXTURES / "CREDITS.txt").read_text("utf8")

    split = dict(parts={p: dict(mark=f"{TEXTURES}/parts/{p}.txt", maps=[i for i, q in belongs.items() if q == p],
                                places={i: [q["name"] for q in ps[p]] for i, ps in places.items() if p in ps}, alone=alone.get(p, {})) for p in PARTS if p != "base"}, homes=homes)
    moved = {f"{PACKS}/{PACK}/{v['file']}": f"{PACKS}/{pack_of(p)}/{v['file']}" for v in pack.values()
             for p, (_, start, _) in PARTS.items() if v["source"].split("/wiki/")[1].startswith(start)}
    text = build_atlas.data_lua(made)
    for was, now in moved.items():
        text = text.replace(f'"{was}"', f'"{now}"')
    base = files["base"]
    for f in (HERE / "viewer" / "mod").rglob("*"):
        if f.is_file() and f.name != ".DS_Store":
            base[f.relative_to(HERE / "viewer" / "mod").as_posix()] = f
    base[f"{SCRIPTS}/data.lua"] = text
    base[f"{SCRIPTS}/split.lua"] = "-- Written by bundle.py, for parts.lua.\nreturn " + build_atlas.lua(split) + "\n"
    base[f"{TEXTURES}/CREDITS.txt"] = mod / TEXTURES / "CREDITS.txt"

    every = [f for q in files.values() for f in q]
    assert len(every) == len(set(every)), "two downloads hold the same file"
    lost = [f for q in files.values() for f, at in q.items() if isinstance(at, Path) and not at.exists()]
    assert not lost, f"not in output/: {lost[:5]}"
    out.mkdir(parents=True, exist_ok=True)
    for part, (title, _, _) in PARTS.items():
        to = out / f"{NAME} - {title}.zip"
        with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name, at in sorted(files[part].items()):
                z.write(at, name) if isinstance(at, Path) else z.writestr(name, at)
        n = [i for i, p in belongs.items() if p == part]
        towns = sum("Atlas Maps" in data["maps"][i]["texture"]["path"] for i in n)
        print(f"{to.name}: {to.stat().st_size / 1e6:.0f} MB, {len(n) - towns} large maps, {towns} town maps", flush=True)
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=build_atlas.WORK / "downloads", help="folder for the zips")
    args = ap.parse_args()
    at = build_atlas.WORK / "atlas.json"
    if not at.exists():
        raise SystemExit("There is no finished atlas yet: run python build_atlas.py first.")
    write(args.out, json.loads(at.read_text("utf8")))
