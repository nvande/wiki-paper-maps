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
    const tag = d.t === 'Image' ? 'IMG' : 'DIV';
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
      const url = ATLAS.pictures[d.img] || '';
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
