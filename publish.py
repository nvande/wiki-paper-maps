#!/usr/bin/env python3
"""
publish.py - the atlas as a website that opens fast.

    python publish.py            # from the finished atlas in test-page/, into build/site/

Run build_atlas.py first. The testing page takes every picture whole; here

- a sheet or town map becomes a small preview and, at each step of sharpness, a grid of tiles, so that the map is there at
  once and only what is in view is fetched, no sharper than the screen can show;
- the signs and highlights of a map are also put on one small picture, its pack, so that they all come together.
  The full picture of a sign is only fetched once somebody zooms in on it.

viewer/web/host.js puts them on the page. Tiles and packs carry a hash of what they were made from in their names: a browser
never mixes two builds, and only what changed is made again. docs/atlas.md says how the site is published.
"""
import argparse, hashlib, json, os, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import build_atlas

TILE = 512                  # side of a tile, and most for the longest side of a preview
SIGN, GLOW = 0.3, 160       # size of a sign in the pack to its full one, and longest side of a highlight there
GAP = 2                     # clear pixels between the pictures of a pack
RECIPE = "2"                # change it when the same picture should come out differently
CREDIT = """<footer><small>Maps adapted from <a href="https://en.uesp.net/">UESPWiki</a>, <a href="https://creativecommons.org/licenses/by-sa/2.5/">CC BY-SA 2.5</a>, \
and released under the same licence. <a href="CREDITS.txt">Full credits</a></small></footer>
"""


def steps(w, h):
    """The sizes a picture is kept in, from the preview to the full one."""
    out = [(w, h)]
    while max(out[0]) > TILE:
        w, h = out[0]
        out.insert(0, (max(1, round(w / 2)), max(1, round(h / 2))))
    return out


def mark(*parts):
    h = hashlib.sha256(repr((RECIPE, TILE, SIGN, GLOW, GAP)).encode())
    for p in parts:
        h.update(p if isinstance(p, bytes) else repr(p).encode())
    return h.hexdigest()[:10]


def cut(file, name, site):
    """Preview and tiles of one large picture. Returns {"at": folder, "steps": [[w, h], ...]}; the tiles of step n are n_column_row.webp."""
    at = f"tiles/{name}-{mark(file.read_bytes())}"
    with Image.open(file) as im:
        sizes = steps(*im.size)
        if not (site / at / "done").exists():
            im = im.convert("RGBA")
            im = im if im.getextrema()[3][0] < 255 else im.convert("RGB")
            (site / at).mkdir(parents=True, exist_ok=True)
            for n, (w, h) in enumerate(sizes):
                small = im if (w, h) == im.size else im.resize((w, h), Image.LANCZOS)
                for y in range(0, h, TILE):
                    for x in range(0, w, TILE):
                        small.crop((x, y, min(w, x + TILE), min(h, y + TILE))).save(
                            site / at / f"{n}_{x // TILE}_{y // TILE}.webp", quality=82 if n else 50, method=4)
            (site / at / "done").touch()
    return dict(at=at, steps=[list(s) for s in sizes])


def pack(name, files, site):
    """Small copies of `files`, {picture: (file, is it a highlight)}, on one sheet. Returns its path and {picture: [x, y, w, h, full w, full h]}."""
    small, full = {}, {}
    for p, (file, glow) in files.items():
        with Image.open(file) as im:
            full[p] = im.size
            k = min(1, GLOW / max(im.size)) if glow else SIGN
            small[p] = im.convert("RGBA").resize([max(1, round(v * k)) for v in im.size], Image.LANCZOS)
    wide = max([round(sum((q.width + GAP) * (q.height + GAP) for q in small.values()) ** .5 * 1.1)] + [q.width for q in small.values()])
    x = y = row = 0
    spots = {}
    for p, q in sorted(small.items(), key=lambda t: (-t[1].height, t[0])):
        if x + q.width > wide:
            x, y, row = 0, y + row + GAP, 0
        spots[p] = [x, y, *q.size, *full[p]]
        x, row = x + q.width + GAP, max(row, q.height)
    path = f"packs/{name}-{mark(*(f.read_bytes() for f, _ in files.values()), sorted(spots.items()))}.webp"
    if not (site / path).exists():
        sheet = Image.new("RGBA", (wide, y + row))
        for p, q in small.items():
            sheet.paste(q, spots[p][:2])
        (site / path).parent.mkdir(parents=True, exist_ok=True)
        part = site / (path + ".part")
        sheet.save(part, "WEBP", quality=60, alpha_quality=50, method=6)
        part.replace(site / path)
    return path, spots


def first(made, place="Old Ebonheart"):
    """The map that the page opens on: core.lua's `home`, for the place that page.html starts at."""
    maps, at = made["data"]["maps"], next((p for p in made["places"] if p["name"] == place), None)
    m = maps[made["data"]["root"]]
    while at and m.get("grid") and m.get("cells"):
        c, g = m["cells"], m["grid"]
        x, y = (at["x"] - c[0]) / (c[2] - c[0]) * g["w"], (c[3] - at["y"]) / (c[3] - c[1]) * g["h"]
        if not (0 <= x < g["w"] and 0 <= y < g["h"]):
            break
        row = g["rows"][int(y)]
        n = next((row[i + 1] for i in range(0, len(row), 2) if int(x) < row[i]), 0)
        inner = maps.get(m["areas"][n - 1].get("target")) if n else None
        if not inner or inner.get("parent") != m["id"]:
            break
        m = inner
    return m["id"]


def cuts(made, page, site):
    """Put all pictures into `site`. Returns its tiles and packs, as host.js wants to know of them."""
    pictures, tiles, packs, keep = made["pictures"], {}, {}, set()
    big = {m["texture"]["path"]: i for i, m in made["data"]["maps"].items()}
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for p, t in zip(big, pool.map(lambda q: cut(page / pictures[q[0]], q[1], site), big.items())):
            tiles[pictures[p]] = t
            keep.add(Path(t["at"]).name)
        jobs = {}
        for i, m in made["data"]["maps"].items():
            mine = {a["light"]["texture"]["path"]: True for a in m.get("areas") or [] if a.get("light")}
            for q in m.get("points") or []:
                mine.update({t["path"]: False for t in ((q.get("piece") or {}).get("still"), (q.get("piece") or {}).get("lit")) if t})
            mine = {pictures[p]: (page / pictures[p], glow) for p, glow in mine.items()}
            if mine:
                jobs[i] = pool.submit(pack, i, mine, site)
        for i, job in jobs.items():
            path, spots = job.result()
            keep.add(Path(path).name)
            packs[i] = dict(at=path, spots=spots)
    for old in [*(site / "tiles").glob("*"), *(site / "packs").glob("*")]:       # of earlier builds
        if old.name not in keep:
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    shutil.rmtree(site / "img", ignore_errors=True)
    (site / "img").mkdir(parents=True)
    for p in pictures.values():
        if p not in tiles:
            shutil.copyfile(page / p, site / p)
    return tiles, packs


def index(made, tiles, packs, site, credits=()):
    """The page itself, for pictures that are there."""
    pictures = made["pictures"]
    build_atlas.write_page({**made, "tiles": tiles, "packs": packs}, site)
    (site / "body.html").unlink()
    home, html = first(made), (site / "index.html").read_text("utf8")
    urls = [tiles[pictures[made["data"]["maps"][home]["texture"]["path"]]]["at"] + "/0_0_0.webp"] + ([packs[home]["at"]] if home in packs else [])
    ahead = "".join(f'<link rel="preload" as="image" href="{u}" fetchpriority="high">\n' for u in urls)
    for spot, new in (("<title>", ahead), ('<script src="https://', CREDIT)):
        if html.count(spot) != 1:
            raise SystemExit(f"page.html should have {spot} once")
        html = html.replace(spot, new + spot)
    (site / "index.html").write_text(html, "utf8")
    (site / "CREDITS.txt").write_text("\n".join(f.read_text("utf8") for f in credits), "utf8")
    (site / ".nojekyll").touch()                                 # GitHub hands the files on as they are


def publish(made, page, site, credits=()):
    index(made, *cuts(made, page, site), site, credits)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=build_atlas.WORK / "site", help="folder for the website")
    args = ap.parse_args()
    at = build_atlas.WORK / "atlas.json"
    credits = [f for f in (build_atlas.MOD / build_atlas.TEXTURES / "CREDITS.txt", build_atlas.pack_of(argparse.Namespace(pack=None)) / "CREDITS.txt") if f.exists()]
    if not at.exists() or not credits:
        raise SystemExit("There is no finished atlas yet: run python build_atlas.py first.")
    publish(json.loads(at.read_text("utf8")), build_atlas.PAGE, args.out, credits)
    files = [f for f in args.out.rglob("*") if f.is_file() and ".git" not in f.parts]
    print(f"site: {args.out} ({len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
