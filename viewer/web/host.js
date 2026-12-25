// Puts what the shim paints on the page, and turns the browser's events into the game's.
const Host = {
  roots: new Map(), images: new Map(), logs: [], stage: null, scale: 1,

  paint(id, text) {
    const d = JSON.parse(text);
    let n = this.roots.get(id);
    n = this.draw(n, d, id);
    this.roots.set(id, n);
    if (d.name === 'window' && !n.parentNode) this.stage.append(n);
  },
  destroy(id) { const n = this.roots.get(id); if (n) { n.remove(); this.roots.delete(id); } },

  draw(n, d, id) {
    const url = d.t === 'Image' ? ATLAS.pictures[d.img] || '' : '', cut = Sharp.of(url), tag = cut ? 'CANVAS' : d.t === 'Image' ? 'IMG' : 'DIV';
    if (!n || n.tagName !== tag) { n = document.createElement(tag); n.draggable = false; }
    n.dataset.el = id; n.dataset.k = d.k;
    if (d.name) n.dataset.name = d.name;
    n.className = 'w ' + d.t.toLowerCase() + (d.c ? ' ' + d.c : '') + (d.row ? ' row' : '') + (d.mid ? ' mid' : '');
    const s = n.style, p = d.p || [0, 0], rp = d.rp || [0, 0], z = d.s || [0, 0], rz = d.rs || [0, 0], a = d.a || [0, 0];
    const own = d.t === 'Text' || d.t === 'Container' || d.t === 'Flex' && !d.fix;      // sized by what is in it
    const set = (k, v) => { if (s[k] !== v) s[k] = v; };
    set('left', `calc(${rp[0] * 100}% + ${p[0]}px)`); set('top', `calc(${rp[1] * 100}% + ${p[1]}px)`);
    if (!/window|title|body|corner/.test(d.c || '') || d.c === 'window') {
      set('width', own ? '' : `calc(${rz[0] * 100}% + ${z[0]}px)`); set('height', own ? '' : `calc(${rz[1] * 100}% + ${z[1]}px)`);
    }
    set('transform', a[0] || a[1] ? `translate(${-a[0] * 100}%, ${-a[1] * 100}%)` : '');
    set('opacity', d.al == null ? '' : String(d.al)); set('display', d.hid ? 'none' : '');
    if (d.t === 'Image') {
      if (cut) { Sharp.place(n, url, p, z); return n; }
      if (n.dataset.src !== url) { n.dataset.src = url; n.src = url; n.alt = ''; }
      return n;
    }
    if (d.t === 'Text') { if (n.textContent !== (d.txt || '')) n.textContent = d.txt || ''; set('fontSize', d.sz ? d.sz + 'px' : ''); return n; }
    const kids = (d.ch || []).map((c, i) => c.el ? this.roots.get(c.el) : this.draw(this.old(n, c, id), c, id));
    kids.forEach((c, i) => { if (n.childNodes[i] !== c) n.insertBefore(c, n.childNodes[i] || null); });
    while (n.childNodes.length > kids.length) n.lastChild.remove();
    return n;
  },
  // The widget drawn here last time, so that a held one isn't replaced under the cursor. Pictures go by what they show.
  old(n, c, id) {
    const mine = [...n.childNodes].filter(q => q.dataset.el === String(id) && !q.taken);
    const hit = c.name ? mine.find(q => q.dataset.name === c.name) : c.img ? mine.find(q => q.dataset.src === ATLAS.pictures[c.img]) : mine.find(q => q.dataset.k === c.k && !q.dataset.name && q.tagName === 'DIV');
    if (hit) { hit.taken = true; queueMicrotask(() => { hit.taken = false; }); }
    return hit;
  },

  at(e) { const r = this.stage.getBoundingClientRect(); return [(e.clientX - r.left) / this.scale, (e.clientY - r.top) / this.scale]; },
  corner(id, k) {
    const n = this.stage.querySelector(`[data-el="${id}"][data-k="${k}"]`) || this.roots.get(id);
    const r = n.getBoundingClientRect(), o = this.stage.getBoundingClientRect();
    return [(r.left - o.left) / this.scale, (r.top - o.top) / this.scale];
  },
  log(kind, text) { this.logs.push([kind, text]); if (this.logs.length > 200) this.logs.shift(); if (this.onlog) this.onlog(kind, text); },
};

// Pictures of the published page (see publish.py): there at once as a blurred copy, then sharper where one looks.
// The testing page has neither tiles nor packs, and takes its pictures whole.
const Sharp = {
  SIDE: 512, AT_ONCE: 8, KEEP: 160,
  shown: new Set(), got: new Map(), asked: new Map(), failed: new Map(), wanted: [], due: false,

  /** What there is of a picture: `base`, the blurred copy, and `steps`, each with its size and tiles. */
  of(url) {
    if (!this.all) {
      this.all = new Map();
      for (const [u, t] of Object.entries(ATLAS.tiles || {}))
        this.all.set(u, { base: { url: `${t.at}/0_0_0.webp` }, steps: t.steps.map(([w, h], n) => ({ w, h, tile: (x, y) => `${t.at}/${n}_${x}_${y}.webp`, side: this.SIDE })) });
      for (const p of Object.values(ATLAS.packs || {})) for (const [u, [x, y, w, h, W, H]] of Object.entries(p.spots))
        this.all.set(u, { base: { url: p.at, x, y, w, h }, steps: [{ w, h }, { w: W, h: H, tile: () => u, side: Math.max(W, H), sign: true }] });
    }
    return this.all.get(url);
  },

  place(n, url, p, size) {
    if (n.dataset.src !== url) { n.dataset.src = url; n.step = null; n.of = this.of(url); }
    n.at = p; n.size = size;
    this.shown.add(n);
    this.soon();
  },
  soon() { if (!this.due) { this.due = true; requestAnimationFrame(() => { this.due = false; this.look(); }); } },

  /** Every picture in the sharpness that its size on the screen asks for, and a list of the tiles that are missing, middle first. */
  look() {
    const k = Host.scale * (devicePixelRatio || 1), wanted = [], boxes = new Map();
    for (const n of this.shown) {
      if (!n.isConnected) { this.shown.delete(n); n.width = n.height = 0; n.step = null; continue; }      // some browsers are slow to give the memory back
      const steps = n.of.steps, wide = n.size[0] * k;
      let s = n.step ?? 0;
      while (s < steps.length - 1 && wide > steps[s].w * 1.1) s++;
      while (s > 0 && wide < steps[s - 1].w * .9) s--;
      if (s !== n.step) this.turn(n, s);
      if (!s) { if (!this.got.has(n.of.base.url)) this.ask(n.of.base.url, 'high'); continue; }
      if (!this.got.has(n.of.base.url)) this.ask(n.of.base.url, 'high');
      const t = steps[s], q = n.size[0] / t.w, r = n.size[1] / t.h, box = n.parentNode;
      if (!boxes.has(box)) boxes.set(box, [box.clientWidth, box.clientHeight]);
      const [W, H] = boxes.get(box), [X, Y] = n.at;
      for (let y = Math.max(0, Math.floor(-Y / r / t.side)) * t.side; y < t.h && y * r + Y < H; y += t.side) {
        for (let x = Math.max(0, Math.floor(-X / q / t.side)) * t.side; x < t.w && x * q + X < W; x += t.side) {
          const u = t.tile(x / t.side, y / t.side);
          if (n.has.has(u)) continue;
          const w = Math.min(t.side, t.w - x), h = Math.min(t.side, t.h - y);
          wanted.push({ u, far: Math.hypot(X + (x + w / 2) * q - W / 2, Y + (y + h / 2) * r - H / 2) + (t.sign ? 1e5 : 0) });      // the ground before the signs
        }
      }
    }
    this.wanted = wanted.sort((a, b) => a.far - b.far).map(w => w.u);
    this.next();
  },

  /** Another sharpness: what is there already is stretched to it, and the tiles that are known go on top. */
  turn(n, s) {
    const { w, h } = n.of.steps[s];
    let old = null;
    if (n.step != null && n.painted) { old = document.createElement('canvas'); old.width = n.width; old.height = n.height; old.getContext('2d').drawImage(n, 0, 0); }
    n.width = w; n.height = h; n.step = s; n.has = new Set();
    const g = n.getContext('2d'); g.imageSmoothingQuality = 'high';
    if (old) { g.drawImage(old, 0, 0, w, h); old.width = old.height = 0; } else { n.painted = false; this.blur(n); }
    this.fill(n);
  },
  blur(n) {
    const b = n.of.base, im = this.got.get(b.url);
    if (!im) return;
    const g = n.getContext('2d');
    g.clearRect(0, 0, n.width, n.height);
    g.drawImage(im, b.x || 0, b.y || 0, b.w || im.naturalWidth, b.h || im.naturalHeight, 0, 0, n.width, n.height);
    n.painted = true;
  },
  fill(n) {
    if (!n.step) return;
    const t = n.of.steps[n.step], g = n.getContext('2d');
    for (let y = 0; y < t.h; y += t.side) {
      for (let x = 0; x < t.w; x += t.side) {
        const u = t.tile(x / t.side, y / t.side), im = this.got.get(u);
        if (!im || n.has.has(u)) continue;
        g.clearRect(x, y, im.naturalWidth, im.naturalHeight); g.drawImage(im, x, y);      // cleared first, or see-through parts would show the blurred copy
        n.has.add(u); n.painted = true;
      }
    }
  },

  ask(u, priority) {
    if (this.asked.has(u) || (this.failed.get(u) || 0) > 2) return;
    const im = new Image();
    im.fetchPriority = priority;
    this.asked.set(u, im);
    im.onload = () => { this.asked.delete(u); this.failed.delete(u); this.came(u, im); };
    im.onerror = () => { this.asked.delete(u); const n = (this.failed.get(u) || 0) + 1; this.failed.set(u, n); setTimeout(() => this.soon(), 600 * n); };
    im.src = u;
  },
  came(u, im) {
    this.got.set(u, im);
    for (const n of this.shown) {
      if (n.step == null) continue;
      if (n.of.base.url === u && !n.painted) this.blur(n);
      this.fill(n);
    }
    // The previews and packs stay; of the tiles only the latest, as the browser has the others at hand.
    const tiles = [...this.got.keys()].filter(q => !this.bases.has(q));
    for (const q of tiles.slice(0, Math.max(0, tiles.length - this.KEEP))) this.got.delete(q);
    this.next();
  },
  get bases() { const all = new Set([...this.all.values()].map(p => p.base.url)); Object.defineProperty(this, 'bases', { value: all }); return all; },

  next() {
    if ([...this.shown].some(n => !this.got.has(n.of.base.url) && !this.failed.has(n.of.base.url))) return;      // all of the map before any of it is sharp
    for (const u of this.wanted) { if (this.asked.size >= this.AT_ONCE) return; if (!this.got.has(u)) this.ask(u, 'auto'); }
    if (this.asked.size) return;
    // Nothing left to do here, so the blurred copies of the maps next door: a click then has something to show at once.
    for (const u of this.near()) { if (this.asked.size >= 4) return; if (!this.got.has(u)) this.ask(u, 'low'); }
  },
  near() {
    const maps = ATLAS.data.maps, here = maps[JSON.parse(globalThis.Game ? Game.state() : '{}').map], out = new Set();
    if (!here) return out;
    for (const id of [here.parent, ...[...here.areas || [], ...here.points || []].map(q => q.target), ...here.set || []]) {
      const m = maps[id], t = m && ATLAS.tiles[ATLAS.pictures[m.texture.path]], p = ATLAS.packs[id];
      if (t) out.add(`${t.at}/0_0_0.webp`);
      if (p) out.add(p.at);
    }
    return out;
  },
};
