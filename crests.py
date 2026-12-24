"""Official crests, lifted from the pictures on the wiki.

The picture may be a clean insignia or a painted banner. Either way the emblem is reduced
to a stencil, which is then pressed into the wax or drawn in the map's own ink. If a
picture can't be read cleanly the theme keeps its built-in device.
"""
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGES = "https://images.uesp.net/"
# Insignia where the wiki has one, otherwise the faction's Morrowind or Tamriel Rebuilt
# banner. Hlaalu's scales are generic, and nothing suitable exists for Dres (the ESO banner
# is from another era), the Ashlanders or unaligned towns, so those keep their devices.
CRESTS = dict(
    redoran="1/1b/MW-misc-House_Redoran.png",
    telvanni="0/0d/MW-misc-House_Telvanni.png",
    indoril="1/18/TR3-banner-House_Indoril.png",
    temple="9/91/MW-banner-Temple.png",
    imperial="b/b9/MW-banner-Imperial.png",
)


def soft(a, r):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(.3, r))


def otsu(a):
    q = np.uint8(np.clip(a / max(1e-6, float(a.max())) * 255, 0, 255))
    cut, _ = cv2.threshold(q.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cut / 255 * float(a.max())


def pieces(on, smallest):
    """Drop specks smaller than a share of the picture."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stat[1:, cv2.CC_STAT_AREA] >= smallest * on.size
    return keep[lab], lab, stat


def from_insignia(rgb, solid):
    """A picture that is nothing but the emblem, on a clear or plain ground."""
    lab = cv2.cvtColor((rgb / 255).astype(np.float32), cv2.COLOR_RGB2LAB)
    if solid.mean() > .97:                                       # a plain ground: whatever joins the edge
        rim = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        ground = np.median(rim, 0)
        if (np.linalg.norm(rim - ground, axis=1) < 5).mean() < .95:
            return None                                          # cloth, not a flat ground
        plain = np.uint8(np.linalg.norm(lab - ground, axis=2) < 25)
        _, parts = cv2.connectedComponents(np.pad(plain, 1, constant_values=1), connectivity=4)
        solid = parts[1:-1, 1:-1] != parts[0, 0]
    if not solid.any():
        return None
    # Two tones inside it are plates and the lines between them: the larger tone stands up.
    tone = lab[..., 0]
    low, high = np.percentile(tone[solid], (4, 96))
    if high - low < 9:
        return solid
    up = tone > (low + high) / 2
    return solid & (up if up[solid].mean() >= .5 else ~up)


def from_banner(rgb, solid):
    """The emblem painted on a banner."""
    ys, xs = np.nonzero(solid)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x1 - x0, y1 - y0
    box = (slice(y0 + int(h * .08), y1 - int(h * .08)), slice(x0 + int(w * .10), x1 - int(w * .10)))
    lab = cv2.cvtColor((rgb[box] / 255).astype(np.float32), cv2.COLOR_RGB2LAB)
    inside = solid[box] & (cv2.erode(solid.astype(np.uint8), np.ones((3, 3)), iterations=max(1, w // 40))[box] > 0)
    if inside.mean() < .4:
        return None
    lab = np.dstack([soft(lab[..., c], w / 160) for c in range(3)])
    # The cloth is the commonest colour; folds and dirt change its lightness more than its hue.
    q = np.int32(lab[inside] / 8)
    _, back, count = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    cloth = np.median(lab[inside][back.reshape(-1) == count.argmax()], 0)
    far = np.sqrt((.6 * (lab[..., 0] - cloth[0])) ** 2 + (lab[..., 1] - cloth[1]) ** 2 + (lab[..., 2] - cloth[2]) ** 2) * inside
    if np.percentile(far[inside], 97) < 14:
        return None                                              # nothing painted on it
    cut = max(9.0, otsu(far * (far < np.percentile(far, 99.5))))
    on, parts, stat = pieces((far > cut) & inside, .0008)
    # Hems, stripes and fringes hug the edges or run right across. The emblem doesn't.
    H, W = on.shape
    for i in range(1, len(stat)):
        x, y, bw, bh, _ = stat[i]
        middle = y + bh / 2
        if (bw > .96 * W and bh < .12 * H) or (bh > .85 * H and bw < .2 * W) or middle < .06 * H or middle > .94 * H \
                or ((x <= 1 or x + bw >= W - 1) and bw < .18 * W):
            on &= parts != i
    if not on.any():
        return None
    ys, xs = np.nonzero(on)
    if on[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean() > .85:
        # A solid block, so the design is in the shades within it.
        spots = lab[on].astype(np.float32)
        _, tone, mid = cv2.kmeans(spots, 2, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
        if np.linalg.norm(mid[0] - mid[1]) > 8:
            common = int(np.bincount(tone[:, 0]).argmax())
            on[on] = tone[:, 0] == common
    return on


def stencil(picture):
    """The emblem in a picture as a tidy square-pixelled mask from 0 to 1, or None."""
    cv2.setRNGSeed(1)                                            # the same reading every time
    im = picture.convert("RGBA")
    if max(im.size) > 900:
        im.thumbnail((900, 900), Image.LANCZOS)
    a = np.asarray(im)
    solid, rgb = a[..., 3] > 127, a[..., :3].astype(np.float32)
    if min(a.shape[:2]) < 24 or not solid.any():
        return None
    ys, xs = np.nonzero(solid)
    filled = solid[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean()
    on = None
    if filled < .80 or solid.mean() > .97:                       # a banner fills its own outline
        on = from_insignia(rgb, solid)
    if on is None or not .03 < on.mean() < .75:
        on = from_banner(rgb, solid)
    if on is None or not on.any():
        return None
    on, _, stat = pieces(on, .0004)
    ys, xs = np.nonzero(on)
    if len(ys) == 0:
        return None
    on = on[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = on.shape
    # Too full is a patch of cloth and too scattered is dirt; neither is an emblem.
    if min(h, w) < 16 or not .08 < on.mean() < .92 or len(stat) > 90:
        return None
    k = 640 / max(h, w)
    pad = 12
    big = cv2.resize(on.astype(np.float32), (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_LINEAR)
    big = soft(np.pad(big, pad), .55 * k)                        # round off the source's pixels
    return np.clip((big - .5) * 6 + .5, 0, 1).astype(np.float32)


def as_motif(mask):
    """A drawing routine like the built-in devices, stamping the stencil in ink."""
    h, w = mask.shape
    sheet = Image.fromarray(np.uint8(mask * 255 + .5), "L")
    # As large as fits the circle the device is given, judged by the emblem's own corners.
    ys, xs = np.nonzero(mask > .5)
    span = float(np.hypot(xs - w / 2, ys - h / 2).max())

    def motif(d, cx, cy, r, theme):
        k = r * 1.02 / span
        size = (max(1, round(w * k)), max(1, round(h * k)))
        d.bitmap((round(cx - size[0] / 2), round(cy - size[1] / 2)), sheet.resize(size, Image.LANCZOS), fill=theme.ink)
    return motif


def find_crest(name, fetch, folder, log):
    """A drawing routine for an alignment's official crest, or None to use the built-in one.

    A picture put in `folder` as e.g. redoran.png is used before the wiki's.
    `fetch(url)` returns bytes, or is None to stay offline.
    """
    own = next((p for e in ("png", "webp", "jpg") for p in [Path(folder) / f"{name}.{e}"] if p.exists()), None)
    if own is None and (fetch is None or name not in CRESTS):
        return None
    where = own or CRESTS[name].rsplit("/", 1)[1]
    try:
        mask = stencil(Image.open(io.BytesIO(own.read_bytes() if own else fetch(IMAGES + CRESTS[name]))))
    except Exception as e:                                       # decoration only, so carry on
        log(f"  crest: {where} unavailable ({e}), using the built-in device")
        return None
    if mask is None:
        log(f"  crest: couldn't make out an emblem in {where}, using the built-in device")
        return None
    log(f"  crest: {where}")
    seen = Path(folder) / "read"
    seen.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(255 - mask * 255), "L").save(seen / f"{name}.png")
    return as_motif(mask)
