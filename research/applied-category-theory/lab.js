/* wassaw.io — shared toys for the applied category theory entries: rewriting, terms, graphs, animation.  No libraries.  Needs chart.js. */
const L = (() => {
  const { el } = V;
  const $ = id => document.getElementById(id);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const C = { s1: "#3987e5", s2: "#d95926", s3: "#199e70", s4: "#c98500", text: "#e9ecef", muted: "#99a3ab", dim: "#6d777e", line: "#3d464d", bg: "#0c0e10", surface: "#14171a", accent: "#8ec7c1" };
  const rng = s => () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const shuffle = (a, r) => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  /* ---- small controls ---- */
  const btn = (txt, fn, o = {}) => { const b = document.createElement("button"); b.type = "button"; b.className = "chip" + (o.cls ? " " + o.cls : ""); b.innerHTML = (o.dot ? `<span class="dot" style="color:${o.dot}"></span>` : "") + txt; b.onclick = fn; if (o.title) b.title = o.title; return b; };
  // One choice out of several.
  function pick(box, items, cb, start = 0) {
    const bs = items.map((it, i) => btn(it.label ?? it, () => set(i)));
    const set = (i, quiet) => { bs.forEach((b, j) => b.setAttribute("aria-pressed", i === j)); if (!quiet) cb(items[i].value ?? i, i); };
    bs.forEach(b => box.appendChild(b)); set(start); return { set, bs };
  }
  // Any number of switches.
  function toggles(box, items, cb) {
    const on = items.map(it => it.on !== false);
    const bs = items.map((it, i) => btn(it.label, () => { on[i] = !on[i]; show(); cb(on, i); }, { dot: it.color || C.accent }));
    const show = () => bs.forEach((b, i) => b.setAttribute("aria-pressed", on[i]));
    bs.forEach(b => box.appendChild(b)); show(); cb(on, -1);
    return { on, set(v) { v.forEach((x, i) => on[i] = x); show(); cb(on, -1); } };
  }
  function slider(box, o, cb) {
    const d = document.createElement("label"); d.className = "slider";
    d.innerHTML = `<span class="slabel">${o.label}</span><input type="range" min="${o.min}" max="${o.max}" step="${o.step ?? 1}" value="${o.value}"><span class="val"></span>`;
    const i = d.querySelector("input"), v = d.querySelector(".val"), f = o.fmt || (x => x);
    const go = () => { v.textContent = f(+i.value); cb(+i.value); };
    i.oninput = go; box.appendChild(d); go();
    return { get value() { return +i.value; }, set(x) { i.value = x; go(); }, max(m) { i.max = m; if (+i.value > m) i.value = m; go(); } };
  }
  // Play, step and scrub through n steps.  draw(k) paints step k.
  function player(box, o) {
    let k = o.start ?? 0, t = null, n = o.n;
    const play = btn("Play", () => t ? stop() : run()), back = btn("Back", () => { stop(); go(k - 1); }), step = btn("Step", () => { stop(); go(k + 1); });
    const s = document.createElement("input"); s.type = "range"; s.min = 0; s.max = n; s.value = k; s.className = "scrub"; s.setAttribute("aria-label", "step"); s.oninput = () => { stop(); go(+s.value); };
    const stop = () => { clearInterval(t); t = null; play.textContent = "Play"; };
    const run = () => { if (k >= n) go(0); play.textContent = "Pause"; t = setInterval(() => { if (k >= n) { if (o.loop) go(0); else stop(); } else go(k + 1); }, o.ms || 800); };
    const go = x => { k = Math.max(0, Math.min(n, x)); s.value = k; o.draw(k); };
    [play, back, step, s].forEach(x => box.appendChild(x)); go(k);
    if (o.auto && !still) { const io = new IntersectionObserver(e => { if (e[0].isIntersecting) { io.disconnect(); if (!t) run(); } }, { threshold: .6 }); io.observe(box); }
    return { go, stop, run, get k() { return k; }, reset(m, at = 0) { stop(); n = m; s.max = m; go(at); } };
  }
  // Calls f(seconds) every frame while the element is on screen.  With reduced motion it draws one frame.
  function loop(node, f) {
    let on = false, t0 = null, acc = 0; if (still) { f(0.8, 0); return { pause() {}, play() {} }; }
    let held = false;
    const tick = t => { if (!on || held) { t0 = null; return; } if (t0 != null) { const dt = Math.min(.05, (t - t0) / 1000); acc += dt; f(acc, dt); } t0 = t; requestAnimationFrame(tick); };
    new IntersectionObserver(e => { const v = e[0].isIntersecting; if (v && !on) { on = true; requestAnimationFrame(tick); } else if (!v) on = false; }).observe(node);
    f(0, 0); return { pause() { held = true; }, play() { if (held) { held = false; if (on) requestAnimationFrame(tick); } }, get held() { return held; } };
  }

  /* ---- words and rewriting ---- */
  const rules = (list, both = true) => list.flatMap(([a, b]) => both ? [[a, b], [b, a]] : [[a, b]]);
  function steps(w, R, max = 12) {
    const out = []; R.forEach(([a, b], r) => { for (let i = w.indexOf(a); i >= 0; i = w.indexOf(a, i + 1)) { const v = w.slice(0, i) + b + w.slice(i + a.length); if (v.length <= max && v !== w) out.push([v, i, r]); } }); return out;
  }
  function bfs(s, R, max = 12, cap = 20000, stop) {
    const d = new Map([[s, 0]]), from = new Map(), q = [s];
    for (let h = 0; h < q.length && d.size < cap; h++) { if (q[h] === stop) break; for (const [v, i, r] of steps(q[h], R, max)) if (!d.has(v)) { d.set(v, d.get(q[h]) + 1); from.set(v, [q[h], i, r]); q.push(v); } }
    return { d, from, order: q };
  }
  function path(s, t, R, max = 12, cap) { const { d, from } = bfs(s, R, max, cap, t); if (!d.has(t)) return null; const p = [t]; while (p[0] !== s) p.unshift(from.get(p[0])[0]); return p; }
  function allShortest(s, t, R, max = 12) {
    const f = bfs(s, R, max).d, b = bfs(t, R.map(([x, y]) => [y, x]), max).d; if (!f.has(t)) return []; const D = f.get(t), out = [];
    (function go(p) { const w = p[p.length - 1]; if (w === t) return out.push(p); const seen = new Set(); for (const [v] of steps(w, R, max)) if (!seen.has(v) && f.get(v) === p.length && b.get(v) === D - p.length) { seen.add(v); go([...p, v]); } })([s]); return out;
  }

  /* ---- union-find ---- */
  const uf = () => { const p = new Map(); const find = x => { if (!p.has(x)) p.set(x, x); while (p.get(x) !== x) { p.set(x, p.get(p.get(x))); x = p.get(x); } return x; }; return { find, union(a, b) { a = find(a); b = find(b); if (a === b) return false; p.set(b, a); return true; }, same: (a, b) => find(a) === find(b), groups() { const g = new Map(); for (const x of p.keys()) { const r = find(x); g.has(r) ? g.get(r).push(x) : g.set(r, [x]); } return [...g.values()]; } }; };

  /* ---- terms: a variable is a string, an operation is [left, right] ---- */
  const isv = t => typeof t === "string";
  const show = (t, top = true) => isv(t) ? t : (top ? "" : "(") + show(t[0], false) + "∘" + show(t[1], false) + (top ? "" : ")");
  function parse(s) {
    s = s.replace(/\s/g, "").replace(/[.*·]/g, "∘"); let i = 0;
    const atom = () => { if (s[i] === "(") { i++; const t = expr(); if (s[i++] !== ")") throw Error("missing )"); return t; } const m = /^[A-Za-z][0-9′']*/.exec(s.slice(i)); if (!m) throw Error("expected a letter or ("); i += m[0].length; return m[0]; };
    const expr = () => { let t = atom(); if (s[i] === "∘") { i++; t = [t, atom()]; if (s[i] === "∘") throw Error("add parentheses"); } return t; };
    const t = expr(); if (i < s.length) throw Error("unexpected " + s[i]); return t;
  }
  const vars = (t, out = new Set()) => { isv(t) ? out.add(t) : t.forEach(x => vars(x, out)); return out; };
  const subst = (t, m) => isv(t) ? (t in m ? m[t] : t) : [subst(t[0], m), subst(t[1], m)];
  const size = t => isv(t) ? 1 : size(t[0]) + size(t[1]);
  function unify(a, b) {
    const m = {}; const walk = t => { while (isv(t) && t in m) t = m[t]; return t; };
    const occ = (v, t) => { t = walk(t); return isv(t) ? t === v : occ(v, t[0]) || occ(v, t[1]); };
    const go = (x, y) => { x = walk(x); y = walk(y); if (x === y) return true; if (isv(x)) return occ(x, y) ? false : (m[x] = y, true); if (isv(y)) return go(y, x); return go(x[0], y[0]) && go(x[1], y[1]); };
    if (!go(a, b)) return null; const full = t => { t = walk(t); return isv(t) ? t : [full(t[0]), full(t[1])]; }; return { map: Object.fromEntries(Object.keys(m).map(k => [k, full(k)])), term: full(a) };
  }
  // Draws a binary tree.  Returns positions so callers can add to it.
  function tree(svg, t, o) {
    const g = el("g"), pos = []; let x = 0; const dx = o.dx || 34, dy = o.dy || 44;
    const place = (u, d, p) => { const n = { t: u, d, p }; if (isv(u) || u.leaf) { n.x = o.x + x++ * dx; } else { const a = place(u[0], d + 1, p + "0"), b = place(u[1], d + 1, p + "1"); n.x = (a.x + b.x) / 2; n.kids = [a, b]; } n.y = o.y + d * dy; pos.push(n); return n; };
    const root = place(t, 0, ""); pos.forEach(n => (n.kids || []).forEach(k => g.appendChild(el("line", { stroke: C.line, x1: n.x, y1: n.y, x2: k.x, y2: k.y }))));
    pos.forEach(n => { const c = o.color ? o.color(n) : null; g.appendChild(el("circle", { cx: n.x, cy: n.y, r: n.kids ? 9 : 12, fill: c || (n.kids ? C.line : C.surface), stroke: c || C.dim })); g.appendChild(el("text", { class: "nlabel", x: n.x, y: n.y + 4, "text-anchor": "middle" }, n.kids ? "∘" : n.t)); });
    svg.appendChild(g); return { root, pos, width: x * dx };
  }

  /* ---- graphs ---- */
  let uid = 0;
  function arrows(svg) { const id = "ar" + (++uid), d = el("defs"); for (const [k, c] of [["", C.dim], ["h", C.accent], ["b", C.s2], ["g", C.s3], ["u", C.s1]]) { const m = el("marker", { id: id + k, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }); m.appendChild(el("path", { d: "M0,1 L10,5 L0,9 z", fill: c })); d.appendChild(m); } svg.appendChild(d); return k => `url(#${id}${k || ""})`; }
  function layout(nodes, edges, o) {
    const r = rng(o.seed || 1), ix = new Map(nodes.map((n, i) => [n.id, i])), W = o.W, H = o.H, px = o.padx || 46, py = o.pady || 26;
    nodes.forEach((n, i) => { if (n.x == null) { const a = 2.399963 * i, q = (o.spread || 16) * Math.sqrt(i + .5); n.x = W / 2 + q * Math.cos(a) * (W / H) ** .5 + r(); n.y = H / 2 + q * Math.sin(a) + r(); } n.vx = n.vy = 0; });
    const E = edges.map(e => [ix.get(e.a), ix.get(e.b), e.len || o.len || 70]), N = o.iter ?? 320, ch = o.charge || 1500;
    for (let k = 0; k < N; k++) { const c = 1 - k / N;
      for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) { const a = nodes[i], b = nodes[j]; let dx = a.x - b.x, dy = (a.y - b.y) * (o.box ? 1.6 : 1); const q = dx * dx + dy * dy + 20, f = ch / q; const s = Math.sqrt(q); dx *= f / s; dy *= f / s; a.vx += dx; a.vy += dy; b.vx -= dx; b.vy -= dy; }
      for (const [i, j, l] of E) { const a = nodes[i], b = nodes[j], dx = b.x - a.x, dy = b.y - a.y, s = Math.hypot(dx, dy) || 1, f = (s - l) / s * (o.k || .07); a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f; }
      for (const n of nodes) { n.vx += (W / 2 - n.x) * (o.pull || .012); n.vy += (H / 2 - n.y) * (o.pull || .012) * (W / H); if (!n.fixed) { n.x += Math.max(-14, Math.min(14, n.vx)) * c; n.y += Math.max(-14, Math.min(14, n.vy)) * c; } n.vx *= .55; n.vy *= .55; n.x = Math.max(px, Math.min(W - px, n.x)); n.y = Math.max(py, Math.min(H - py, n.y)); } }
    return nodes;
  }
  // nodes: {id,label,color,r,x,y,hint}   edges: {a,b,label,dir,color,dash,w,kind}   o: W,H,box,drag,hover,click,iter
  function graph(svg, o) {
    const { nodes, edges } = o, by = new Map(nodes.map(n => [n.id, n])); if (o.iter !== 0) layout(nodes, edges, o);
    svg.textContent = ""; svg.setAttribute("viewBox", `0 0 ${o.W} ${o.H}`); const ref = arrows(svg), ge = el("g"), gl = el("g"), gn = el("g"), gt = el("g"); [ge, gl, gn, gt].forEach(g => svg.appendChild(g));
    const bw = n => Math.max(26, String(n.label ?? n.id).length * 7.1 + 16), bh = 24;
    const cut = (a, b) => { const dx = b.x - a.x, dy = b.y - a.y, s = Math.hypot(dx, dy) || 1; if (!o.box && !b.box) { const r = (b.r || 7) + 3; return [b.x - dx / s * r, b.y - dy / s * r]; } const w = bw(b) / 2 + 3, h = bh / 2 + 3, t = Math.min(w / (Math.abs(dx) || 1e-9), h / (Math.abs(dy) || 1e-9)); return [b.x - dx * t, b.y - dy * t]; };
    const draw = () => { edges.forEach(e => { const a = by.get(e.a), b = by.get(e.b), [x2, y2] = cut(a, b), [x1, y1] = cut(b, a); const bend = e.bend || 0, mx = (x1 + x2) / 2 - (y2 - y1) * bend, my = (y1 + y2) / 2 + (x2 - x1) * bend; e.p.setAttribute("d", `M${x1.toFixed(1)},${y1.toFixed(1)} Q${mx.toFixed(1)},${my.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`); if (e.tx) { e.tx.setAttribute("x", (mx + (x1 + x2) / 2) / 2); e.tx.setAttribute("y", (my + (y1 + y2) / 2) / 2 - 5); } });
      nodes.forEach(n => n.g.setAttribute("transform", `translate(${n.x.toFixed(1)},${n.y.toFixed(1)})`)); };
    edges.forEach(e => { e.p = el("path", { class: "edge", fill: "none", stroke: e.color || C.line, "stroke-width": e.w || 1.4 }); if (e.dash) e.p.setAttribute("stroke-dasharray", e.dash); if (e.dir) e.p.setAttribute("marker-end", ref(e.kind)); ge.appendChild(e.p); if (e.label) { e.tx = el("text", { class: "elabel", "text-anchor": "middle" }, e.label); gl.appendChild(e.tx); } });
    nodes.forEach(n => { n.g = el("g", { class: "gnode" }); const lab = String(n.label ?? n.id);
      if (o.box || n.box) { const w = bw(n); n.s = el("rect", { x: -w / 2, y: -bh / 2, width: w, height: bh, rx: 4, fill: n.fill || C.bg, stroke: n.color || C.line, "stroke-width": 1.5 }); n.g.appendChild(n.s); n.tl = el("text", { class: "nlabel", "text-anchor": "middle", y: 4 }, lab); n.g.appendChild(n.tl); }
      else { n.s = el("circle", { r: n.r || 7, fill: n.color || C.dim, stroke: C.surface, "stroke-width": 2 }); n.g.appendChild(n.s); if (n.label) { n.tl = el("text", { class: "nlabel", "text-anchor": "middle", y: -(n.r || 7) - 5 }, n.label); n.g.appendChild(n.tl); } }
      gn.appendChild(n.g); if (n.hint || o.hover) { n.g.addEventListener("mouseenter", () => { gt.textContent = ""; const h = o.hint ? o.hint(n) : n.hint; if (h) V.tip(gt, n.x, n.y - 24, [].concat(h), o.W); o.hover && o.hover(n); }); n.g.addEventListener("mouseleave", () => { gt.textContent = ""; o.hover && o.hover(null); }); }
      if (o.click) { n.g.style.cursor = "pointer"; n.g.setAttribute("tabindex", 0); n.g.setAttribute("role", "button"); n.g.setAttribute("aria-label", lab); n.g.addEventListener("click", () => { if (!n.moved) o.click(n); }); n.g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); o.click(n); } }); }
      if (o.drag !== false) { let on = false; n.g.addEventListener("pointerdown", e => { if (e.pointerType === "touch") return; on = true; n.moved = false; n.g.setPointerCapture(e.pointerId); }); n.g.addEventListener("pointermove", e => { if (!on) return; const b = svg.getBoundingClientRect(); n.x = (e.clientX - b.left) / b.width * o.W; n.y = (e.clientY - b.top) / b.height * o.H; n.moved = true; gt.textContent = ""; draw(); }); n.g.addEventListener("pointerup", () => { on = false; setTimeout(() => n.moved = false, 0); }); } });
    draw();
    return { nodes, edges, by, draw, paint(fn, fe) { nodes.forEach(n => { const c = fn(n) || {}; n.s.setAttribute(o.box || n.box ? "stroke" : "fill", c.color || n.color || (o.box || n.box ? C.line : C.dim)); if (c.fill) n.s.setAttribute("fill", c.fill); else if (o.box || n.box) n.s.setAttribute("fill", n.fill || C.bg); n.g.setAttribute("opacity", c.o ?? 1); }); if (fe) edges.forEach(e => { const c = fe(e) || {}; e.p.setAttribute("stroke", c.color || e.color || C.line); e.p.setAttribute("stroke-width", c.w || e.w || 1.4); e.p.setAttribute("opacity", c.o ?? 1); if (e.dir) e.p.setAttribute("marker-end", ref(c.kind ?? e.kind)); if (e.tx) e.tx.setAttribute("opacity", c.o ?? 1); }); } };
  }
  // A hover layer for bar, dot and cell marks.
  function hint(svg, mark, lines, W, at) { mark.addEventListener("mouseenter", () => { svg.querySelectorAll("g.tip").forEach(t => t.remove()); const [x, y] = at; V.tip(svg, x, y, lines, W); }); mark.addEventListener("mouseleave", () => svg.querySelectorAll("g.tip").forEach(t => t.remove())); }
  // Horizontal bars with the value at the end.  rows: [label, value, color?, hint?]
  function bars(svg, rows, o = {}) {
    const W = o.W || 720, l = o.l || 190, h = o.h || 28, H = rows.length * h + (o.axis ? 30 : 8), mx = o.max || Math.max(...rows.map(r => r[1])) || 1, f = o.fmt || (v => v); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.textContent = "";
    rows.forEach((r, i) => { const y = i * h + 4, w = Math.max(1.5, r[1] / mx * (W - l - (o.r || 78))); svg.appendChild(el("text", { class: "blabel", x: l - 10, y: y + h / 2 + 1, "text-anchor": "end" }, r[0])); const b = el("rect", { x: l, y: y + 3, width: w, height: h - 11, rx: 3, fill: r[2] || C.s1 }); svg.appendChild(b); svg.appendChild(el("text", { class: "bval", x: l + w + 7, y: y + h / 2 + 1 }, f(r[1]))); if (r[3]) hint(svg, b, [].concat(r[3]), W, [l + w / 2, y + h + 14]); });
  }
  const legend = (box, items) => { const d = document.createElement("div"); d.className = "legend"; d.innerHTML = items.map(([c, t, shape]) => `<span><i class="${shape || ""}" style="background:${c}"></i>${t}</span>`).join(""); box.appendChild(d); return d; };
  return { $, C, still, rng, shuffle, esc, btn, pick, toggles, slider, player, loop, rules, steps, bfs, path, allShortest, uf, isv, show, parse, vars, subst, size, unify, tree, arrows, layout, graph, hint, bars, legend };
})();
