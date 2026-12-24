"""Made-up tiles, for trying atlas.py without the wiki.

The places in data/sample-places.json are real, with the coordinates UESP's map gives them. The ground under
them is noise. It is served through the same addresses, zoom levels and JPEG tiles as the real
thing, so everything but the picture itself is put to the test. Sheets made this way say so.
"""
import json
import urllib.parse
from pathlib import Path

import cv2
import numpy as np

SAMPLE = Path(__file__).resolve().parent / "data" / "sample-places.json"
TABLE = np.random.default_rng(7).uniform(-1, 1, (512, 512)).astype(np.float32)


def smooth_noise(x, y, cell, turn):
    """Value noise at any point of an endless plane."""
    u, v = x / cell + 37.1 * turn, y / cell + 11.7 * turn
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
    t = lambda p, q: TABLE[(q % 512), (p % 512)]
    return (t(i, j) * (1 - a) + t(i + 1, j) * a) * (1 - b) + (t(i, j + 1) * (1 - a) + t(i + 1, j + 1) * a) * b


class StandIn:
    note = "TEST SHEET \u2013 real places, invented terrain"

    def __init__(self):
        rows = json.loads(SAMPLE.read_text("utf8"))
        self.rows, self.regions = rows["places"], rows["regions"]
        self.spots = {w: np.array([(q[1], q[2]) for q in v]) / 8192 for w, v in self.rows.items()}

    def get(self, url):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if q.get("action") == ["get_locs"]:
            return json.dumps(dict(locations=[dict(name=n, x=x, y=y, iconType=i, displayLevel=l, visible=1) for n, x, y, i, l in self.rows[q["world"][0]]])).encode()
        name = urllib.parse.unquote(url.rsplit("/", 1)[-1]).split(":")[-1].replace("_", " ")
        if name not in self.regions:
            raise RuntimeError(f"the sample has no region {name}, only {', '.join(self.regions)}")
        r = self.regions[name]
        return ("<div id='mw-content-text'>" + "".join(f"<a href='https://gamemap.uesp.net/ptr/?world=tamrielrebuilt&centeron={urllib.parse.quote_plus(n)}'>map</a>" for n in r["mapped"])
                + "".join(f"<a href='/wiki/x'>{n}</a>" for n in r["linked"]) + "</div>").encode()

    def tile(self, world, z, tx, ty):
        size = 128 / 2 ** z
        at = (np.arange(256) + .5) / 256 * size
        x, y = np.meshgrid(world.left + tx * size + at, world.top - ty * size - at)
        near = np.full(x.shape, 1e9)
        for px, py in self.spots[str(world.id)]:
            near = np.minimum(near, np.hypot(x - px, y - py))
        built = near + 2.0 * smooth_noise(x, y, 6, 9) < 11       # beyond this nobody has made anything
        if not built.any():
            return None
        px = size / 256
        high = 1.05 * np.exp(-(near / 3.6) ** 2) - .42
        amp, cell = .62, 13.0
        for k in range(12):
            if cell < 1.5 * px:
                break
            high = high + amp * smooth_noise(x, y, cell, k)
            amp, cell = amp * .54, cell / 2
        gy, gx = np.gradient(high / px)
        light = np.clip(.62 + .16 * gx + .16 * gy, .25, 1.15)[..., None]
        kind = np.clip(smooth_noise(x, y, 17, 21) * 1.6 + .5, 0, 1)[..., None]
        damp = np.clip(smooth_noise(x, y, 9, 25) * 1.8 + .4, 0, 1)[..., None]
        land = (np.array((70, 108, 92)) * damp + np.array((74, 118, 142)) * (1 - damp)) * kind + np.array((104, 112, 122)) * (1 - kind)
        sea = np.array((104, 84, 58)) + 10 * smooth_noise(x, y, 5, 30)[..., None]
        out = np.where(high[..., None] > 0, land * light * 1.35, sea)
        out[~built] = 0
        return cv2.imencode(".jpg", np.uint8(np.clip(out, 0, 255)), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
