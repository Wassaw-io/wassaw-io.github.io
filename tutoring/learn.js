/* wassaw.io — shared parts for the tutoring lessons: level tabs, quizzes, drawing, controls, small simulations.
   No libraries.  Needs chart.js. */
const T = (() => {
  const { el } = V, $ = id => typeof id === "string" ? document.getElementById(id) : id;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const small = matchMedia("(max-width: 560px)").matches;
  const C = { blue: "#3987e5", orange: "#d95926", green: "#199e70", gold: "#c98500", text: "#e9ecef", muted: "#99a3ab", dim: "#6d777e", line: "#3d464d", grid: "#262c31", bg: "#0c0e10", surface: "#14171a", accent: "#8ec7c1" };

  /* ---- numbers ---- */
  const rng = s => () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const randn = r => { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
  const range = (n, f = i => i) => Array.from({ length: n }, (_, i) => f(i));
  const sum = a => a.reduce((s, v) => s + v, 0), mean = a => a.length ? sum(a) / a.length : 0;
  const sd = a => { const m = mean(a); return Math.sqrt(sum(a.map(v => (v - m) ** 2)) / Math.max(1, a.length - 1)); };
  const quant = (a, q) => { const b = a.slice().sort((x, y) => x - y), i = q * (b.length - 1), k = Math.floor(i); return b[k] + (b[Math.min(k + 1, b.length - 1)] - b[k]) * (i - k); };
  const corr = (a, b) => { const x = mean(a), y = mean(b); let p = 0, q = 0, r = 0; a.forEach((v, i) => { p += (v - x) * (b[i] - y); q += (v - x) ** 2; r += (b[i] - y) ** 2; }); return q && r ? p / Math.sqrt(q * r) : 0; };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const shuffle = (a, r) => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const num = v => Math.round(v).toLocaleString("en-US");

  /* ---- drawing ---- */
  // A pen draws on one svg in viewBox units.  On a phone the box is narrower, so text stays readable.
  function pen(id, o = {}) {
    const svg = $(id), W = small ? (o.w || 420) : (o.W || 720), H = small ? (o.h || o.H || 320) : (o.H || 320);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); if (!svg.hasAttribute("role")) svg.setAttribute("role", "img");
    const add = (t, a, s) => { const e = el(t, a, s); p.to.appendChild(e); return e; }, f = v => +(+v).toFixed(2);
    const p = {
      svg, W, H, to: svg, small,
      clear() { svg.textContent = ""; p.to = svg; return p; },
      group(a = {}) { const g = el("g", a); p.to.appendChild(g); return g; },
      into(g, fn) { const was = p.to; p.to = g; fn(); p.to = was; return g; },
      line: (x1, y1, x2, y2, c = C.line, w = 1.5, a = {}) => add("line", { x1: f(x1), y1: f(y1), x2: f(x2), y2: f(y2), stroke: c, "stroke-width": w, ...a }),
      dot: (x, y, r, c = C.blue, a = {}) => add("circle", { cx: f(x), cy: f(y), r, fill: c, ...a }),
      ring: (x, y, r, c = C.blue, w = 2, a = {}) => add("circle", { cx: f(x), cy: f(y), r: f(r), fill: "none", stroke: c, "stroke-width": w, ...a }),
      rect: (x, y, w, h, c = C.blue, a = {}) => add("rect", { x: f(x), y: f(y), width: f(Math.max(0, w)), height: f(Math.max(0, h)), fill: c, ...a }),
      text(x, y, s, o = {}) { const { c = C.muted, size = 12.5, at = "start", serif, sans, bold, ...a } = o; return add("text", { x: f(x), y: f(y), fill: c, "font-size": size, "text-anchor": at, "font-family": serif ? "var(--serif)" : sans ? "var(--sans)" : "var(--mono)", ...(bold ? { "font-weight": 600 } : {}), ...a }, s); },
      path: (d, c = C.blue, w = 2, a = {}) => add("path", { d, fill: "none", stroke: c, "stroke-width": w, "stroke-linejoin": "round", "stroke-linecap": "round", ...a }),
      poly: (pts, c, w, a = {}) => p.path(pts.map((q, i) => (i ? "L" : "M") + f(q[0]) + "," + f(q[1])).join(" ") + (a.close ? " Z" : ""), c, w, (({ close, ...b }) => b)(a)),
      arrow(x1, y1, x2, y2, c = C.muted, w = 2, a = {}) {
        const d = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / d, uy = (y2 - y1) / d, h = Math.min(4 + 2.4 * w, d * .6), g = p.group(a);
        p.into(g, () => { p.line(x1, y1, x2 - ux * h * .8, y2 - uy * h * .8, c, w); p.path(`M${f(x2)},${f(y2)} L${f(x2 - ux * h - uy * h * .5)},${f(y2 - uy * h + ux * h * .5)} L${f(x2 - ux * h + uy * h * .5)},${f(y2 - uy * h - ux * h * .5)} Z`, "none", 0, { fill: c }); }); return g;
      },
      tip(x, y, lines) { svg.querySelectorAll("g.tip").forEach(t => t.remove()); if (lines) V.tip(svg, x, y, [].concat(lines), W); },
      // Shows a tooltip while the mark is under the pointer or has focus.
      hint(mark, x, y, lines) { mark.addEventListener("mouseenter", () => p.tip(x, y, lines)); mark.addEventListener("mouseleave", () => p.tip()); return mark; }
    };
    return p;
  }
  // Gridlines, ticks and axis names.  Returns scales and plotting calls in data units.
  function axes(p, o) {
    const m = { l: 52, r: 18, t: 28, b: 44, ...(o.m || {}) }, X = V.scale(o.x[0], o.x[1], m.l, p.W - m.r), Y = V.scale(o.y[0], o.y[1], p.H - m.b, m.t);
    const yt = o.yt || V.ticks(o.y[0], o.y[1], 4), xt = o.xt || V.ticks(o.x[0], o.x[1], small ? 4 : 6), yf = o.yf || (v => v), xf = o.xf || (v => v);
    yt.forEach(v => { p.line(m.l, Y(v), p.W - m.r, Y(v), C.grid, 1); p.text(m.l - 8, Y(v) + 4, yf(v), { at: "end", size: 11.5, c: "#7f888f" }); });
    xt.forEach(v => p.text(X(v), p.H - m.b + 18, xf(v), { at: "middle", size: 11.5, c: "#7f888f" }));
    if (o.xl) p.text((m.l + p.W - m.r) / 2, p.H - 5, o.xl, { at: "middle", size: 11.5, c: "#7f888f" });
    if (o.yl) p.text(Math.max(0, m.l - 46), m.t - 13, o.yl, { size: 11.5, c: "#7f888f" });
    const P = pts => pts.map(q => [X(q[0]), Y(q[1])]);
    return {
      X, Y, m, x0: m.l, x1: p.W - m.r, y0: p.H - m.b, y1: m.t,
      line: (pts, c, w = 2, a) => p.poly(P(pts), c, w, a),
      area: (pts, c, op = .18, base = o.y[0]) => p.poly([[X(pts[0][0]), Y(base)], ...P(pts), [X(pts[pts.length - 1][0]), Y(base)]], "none", 0, { close: 1, fill: c, opacity: op }),
      dot: (x, y, r, c, a) => p.dot(X(x), Y(y), r, c, a),
      v: (x, c = C.muted, dash = "4 4", w = 1.5) => p.line(X(x), m.t, X(x), p.H - m.b, c, w, dash ? { "stroke-dasharray": dash } : {}),
      h: (y, c = C.muted, dash = "4 4", w = 1.5) => p.line(m.l, Y(y), p.W - m.r, Y(y), c, w, dash ? { "stroke-dasharray": dash } : {}),
      label: (x, y, s, a) => p.text(X(x), Y(y), s, a)
    };
  }
  // An image made of square pixels.  f(i, j) returns [r, g, b].
  function pixels(canvas, w, h, f) { const c = $(canvas); c.width = w; c.height = h; const k = c.getContext("2d"), d = k.createImageData(w, h); for (let j = 0, q = 0; j < h; j++) for (let i = 0; i < w; i++, q += 4) { const v = f(i, j); d.data[q] = v[0]; d.data[q + 1] = v[1]; d.data[q + 2] = v[2]; d.data[q + 3] = 255; } k.putImageData(d, 0, 0); }
  const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
  const mix = (a, b, t) => { const p = hex(a), q = hex(b); t = clamp(t, 0, 1); return p.map((v, i) => Math.round(v + (q[i] - v) * t)); };
  const css = a => `rgb(${a.join(",")})`;

  /* ---- controls ---- */
  function button(box, label, fn, o = {}) { const b = document.createElement("button"); b.type = "button"; b.className = "chip" + (o.cls ? " " + o.cls : ""); b.innerHTML = label; b.onclick = () => fn(b); $(box).appendChild(b); return b; }
  function choose(box, items, cb, start = 0) {
    const bs = items.map((it, i) => button(box, it.label ?? it, () => set(i)));
    const set = (i, quiet) => { bs.forEach((b, j) => b.setAttribute("aria-pressed", i === j)); api.i = i; api.value = items[i].value ?? i; if (!quiet) cb(api.value, i); };
    const api = { set, bs, i: start, value: items[start].value ?? start }; set(start, true); return api;
  }
  function toggle(box, label, on, cb) { const b = button(box, `<span class="dot"></span>${label}`, () => { api.on = !api.on; show(); cb(api.on); }); const show = () => b.setAttribute("aria-pressed", api.on); const api = { on, b, set(v) { api.on = v; show(); } }; show(); return api; }
  function slider(box, o, cb) {
    const d = document.createElement("label"); d.className = "slider"; d.innerHTML = `<span class="slabel">${o.label}</span><input type="range" min="${o.min}" max="${o.max}" step="${o.step ?? 1}" value="${o.value}"><span class="val"></span>`;
    const i = d.querySelector("input"), v = d.querySelector(".val"), f = o.fmt || (x => x), show = () => v.textContent = f(+i.value);
    i.oninput = () => { show(); cb(+i.value); }; $(box).appendChild(d); show();
    return { get value() { return +i.value; }, set(x, quiet) { i.value = x; show(); if (!quiet) cb(+i.value); }, input: i, el: d };
  }
  // A Play button that calls step() every ms until step returns false.
  function player(box, o) {
    let t = null; const b = button(box, o.label || "Play", () => t ? stop() : go(), { cls: "go" });
    const stop = () => { clearInterval(t); t = null; b.textContent = o.label || "Play"; };
    const go = () => { if (o.before) o.before(); b.textContent = "Pause"; t = setInterval(() => { if (o.step() === false) stop(); }, o.ms || 400); };
    return { stop, go, b, get on() { return !!t; } };
  }
  // Calls f(seconds, dt) every frame while the node is on screen.  With reduced motion it draws single frames.
  function loop(node, f, o = {}) {
    node = node.svg || $(node); let on = false, held = !!o.held, last = null, acc = 0;
    const tick = t => { if (!on || held) { last = null; return; } if (last != null) { const dt = Math.min(.05, (t - last) / 1000); acc += dt; f(acc, dt); } last = t; requestAnimationFrame(tick); };
    const api = { get held() { return held; }, get t() { return acc; }, reset() { acc = 0; f(0, 0); }, pause() { held = true; }, play() { if (held) { held = false; if (on) requestAnimationFrame(tick); } }, poke() { f(acc, 0); } };
    if (still && !o.held) { held = true; acc = o.at ?? .8; }
    new IntersectionObserver(e => { const v = e[e.length - 1].isIntersecting; if (v && !on) { on = true; if (!held) requestAnimationFrame(tick); } else if (!v) on = false; }).observe(node); f(acc, 0);
    if (o.box) { const b = button(o.box, held ? "Play" : "Pause", () => { held ? api.play() : api.pause(); b.textContent = held ? "Play" : "Pause"; }, { cls: "go" }); }
    return api;
  }
  // Pointer dragging in viewBox units.  grab(x, y) returns whatever move() should receive, or null.
  function drag(p, o) {
    const at = e => { const r = p.svg.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * p.W, (e.clientY - r.top) / r.height * p.H]; }; let k = null;
    p.svg.style.touchAction = o.touch || "pan-y"; p.svg.style.cursor = o.cursor || "grab";
    p.svg.addEventListener("pointerdown", e => { const [x, y] = at(e); k = o.grab(x, y); if (k != null && k !== false) { try { p.svg.setPointerCapture(e.pointerId); } catch (_) { } e.preventDefault(); } });
    p.svg.addEventListener("pointermove", e => { if (k != null && k !== false) o.move(k, ...at(e)); });
    const end = () => { if (k != null && k !== false && o.end) o.end(k); k = null; }; p.svg.addEventListener("pointerup", end); p.svg.addEventListener("pointercancel", end);
  }
  const say = (id, h) => { $(id).innerHTML = h; };
  const read = (id, items) => V.readout($(id), items);
  const legend = (id, items) => { $(id).innerHTML = items.map(([c, t, k]) => `<span><i class="${k || ""}" style="${k === "dash" ? "border-color" : "background"}:${c}"></i>${t}</span>`).join(""); };

  /* ---- page parts: level tabs, background tabs, quizzes ---- */
  const store = { get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch (_) { } } };
  function tabs(box, key, cls) {
    const ps = [...box.children].filter(n => n.dataset && n.dataset.name); if (ps.length < 2) return; const bar = document.createElement("div"); bar.className = "tabs " + cls; bar.setAttribute("role", "tablist"); bar.setAttribute("aria-label", box.getAttribute("aria-label") || "");
    const bs = ps.map((p, i) => { const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "tab"); b.id = "tab-" + p.id; b.setAttribute("aria-controls", p.id); b.innerHTML = p.dataset.name; b.onclick = () => { set(i); if (key) store.set(key, p.id); }; p.setAttribute("role", "tabpanel"); p.setAttribute("aria-labelledby", b.id); bar.appendChild(b); return b; });
    const set = i => { bs.forEach((b, j) => { b.setAttribute("aria-selected", i === j); b.tabIndex = i === j ? 0 : -1; ps[j].hidden = i !== j; }); };
    bar.addEventListener("keydown", e => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (!d) return; const i = (bs.findIndex(b => b.getAttribute("aria-selected") === "true") + d + bs.length) % bs.length; bs[i].click(); bs[i].focus(); });
    box.insertBefore(bar, ps[0]); box.classList.add("tabbed"); const want = [location.hash.slice(1), key && store.get(key)].map(h => ps.findIndex(p => p.id === h)).find(i => i >= 0); set(want ?? 0);
    addEventListener("hashchange", () => { const i = ps.findIndex(p => p.id === location.hash.slice(1)); if (i >= 0) set(i); });
  }
  document.querySelectorAll(".levels").forEach(b => tabs(b, "level", "lv"));
  document.querySelectorAll(".lens").forEach(b => tabs(b, "lens", "ln"));
  document.querySelectorAll(".quiz").forEach(q => { const out = q.querySelector(".a"), bs = [...q.querySelectorAll("button")]; bs.forEach(b => b.addEventListener("click", () => { bs.forEach(c => { c.classList.remove("ok", "no"); c.setAttribute("aria-pressed", c === b); }); const ok = b.hasAttribute("data-ok"); b.classList.add(ok ? "ok" : "no"); out.hidden = false; out.innerHTML = `<strong>${ok ? "Yes." : "Not quite."}</strong>  ` + b.dataset.say; if (window.renderMathInElement) renderMathInElement(out, MATH); })); });

  return { $, C, still, small, rng, randn, range, sum, mean, sd, quant, corr, clamp, shuffle, num, pen, axes, pixels, hex, mix, css, button, choose, toggle, slider, player, loop, drag, say, read, legend };
})();
var MATH = { delimiters: [{ left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }], throwOnError: false };
