#!/usr/bin/env python3
"""Tests for publish.py: python tests/test_publish.py"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import publish


def test_tiles_make_up_the_picture():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        x, y = np.meshgrid(np.linspace(0, 255, 1300), np.linspace(0, 255, 700))
        whole = Image.fromarray(np.dstack([x, y, x / 2]).astype(np.uint8))
        whole.save(tmp / "a.webp", quality=95)
        t = publish.cut(tmp / "a.webp", "a", tmp)
        assert t["steps"] == [[325, 175], [650, 350], [1300, 700]]
        assert t == publish.cut(tmp / "a.webp", "a", tmp)
        for n, (w, h) in enumerate(t["steps"]):
            got = Image.new("RGB", (w, h))
            for f in (tmp / t["at"]).glob(f"{n}_*.webp"):
                c, r = map(int, f.stem.split("_")[1:])
                got.paste(Image.open(f).convert("RGB"), (c * publish.TILE, r * publish.TILE))
            assert np.abs(np.asarray(got, float) - np.asarray(whole.resize((w, h)), float)).mean() < 4, n


def test_a_pack_holds_every_sign_once():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = {}
        for i in range(30):
            Image.new("RGBA", (90 + 13 * i, 60 + 7 * (i % 5)), (200, 20, 20, 255)).save(tmp / f"{i}.webp")
            files[f"img/{i}.webp"] = tmp / f"{i}.webp", i % 7 == 0
        path, spots = publish.pack("m", files, tmp)
        size, taken = Image.open(tmp / path).size, np.zeros((4000, 4000), int)
        assert spots.keys() == files.keys()
        for x, y, w, h, *_ in spots.values():
            assert x + w <= size[0] and y + h <= size[1]
            taken[y:y + h, x:x + w] += 1
        assert taken.max() == 1


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name[5:].replace("_", " "))
