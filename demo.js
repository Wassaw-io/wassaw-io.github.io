/* wassaw.io — helpers for the interactive demos: seeded random numbers, canvases, animation, controls.  No libraries. */
const Demo = (() => {
  const $ = id => document.getElementById(id);
  // mulberry32, so a demo gives the same run for the same seed
  const rng = seed => { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
  const normal = r => { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
  const calm = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fmt = (v, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

  // Redraws when the width changes, so text keeps its size on a phone.
  function onWidth(el, cb) {
    let last = 0;
    const go = () => { const w = Math.round(clamp(el.clientWidth || 680, 280, 900)); if (w !== last) { last = w; cb(w); } };
    go();
    new ResizeObserver(go).observe(el);
  }
  // An SVG whose drawing units are screen pixels.  render(svg, W, H) runs again when the width changes.
  function chart(id, H, render) {
    const svg = $(id); let W = 0;
    const draw = () => { if (!W) return; const h = typeof H === "function" ? H(W) : H; svg.setAttribute("viewBox", `0 0 ${W} ${h}`); render(svg, W, h); };
    onWidth(svg.parentElement.clientWidth ? svg : svg.parentElement, w => { W = w; draw(); });
    return draw;
  }
  // A canvas whose drawing units are screen pixels, sharp on dense screens.
  function canvas(id, H, render) {
    const c = $(id), g = c.getContext("2d"), o = { c, g, W: 0, H: 0 };
    o.draw = () => { if (o.W) render(g, o.W, o.H); };
    onWidth(c.parentElement, () => {
      const st = getComputedStyle(c.parentElement);
      o.W = Math.max(240, c.parentElement.clientWidth - parseFloat(st.paddingLeft) - parseFloat(st.paddingRight));
      o.H = typeof H === "function" ? H(o.W) : H;
      const d = Math.min(3, window.devicePixelRatio || 1);
      c.style.height = o.H + "px"; c.width = Math.round(o.W * d); c.height = Math.round(o.H * d);
      g.setTransform(d, 0, 0, d, 0, 0); o.draw();
    });
    o.at = e => { const r = c.getBoundingClientRect(), t = e.touches ? e.touches[0] || e.changedTouches[0] : e; return [(t.clientX - r.left) / r.width * o.W, (t.clientY - r.top) / r.height * o.H]; };
    return o;
  }
  // Animation that runs only while the element is on screen.
  function loop(el, step) {
    let on = false, seen = false, id = 0, last = 0;
    const tick = t => { id = 0; if (!on || !seen) return; const dt = Math.min(0.1, (t - last) / 1000); last = t; step(dt); kick(); };
    const kick = () => { if (on && seen && !id) id = requestAnimationFrame(tick); };
    const wake = () => { last = performance.now(); kick(); };
    new IntersectionObserver(es => { seen = es[es.length - 1].isIntersecting; wake(); }).observe(el);
    return { start() { on = true; wake(); }, stop() { on = false; }, get on() { return on; } };
  }
  // Range input with its value printed beside it.
  function slide(id, show, cb) {
    const s = $(id), out = $(id + "-v");
    const go = fire => { const v = +s.value; if (out) out.textContent = show(v); if (fire) cb(v); };
    s.addEventListener("input", () => go(true)); go(false);
    return { get v() { return +s.value; }, set v(x) { s.value = x; go(true); }, el: s };
  }
  // A row of buttons where one is pressed at a time.
  function pick(boxId, cb) {
    const bs = [...$(boxId).querySelectorAll("button")];
    const set = v => { bs.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === v))); cb(v); };
    bs.forEach(b => b.addEventListener("click", () => set(b.dataset.v)));
    const cur = bs.find(b => b.getAttribute("aria-pressed") === "true") || bs[0];
    return { set, get v() { return bs.find(b => b.getAttribute("aria-pressed") === "true").dataset.v; }, first: cur.dataset.v };
  }
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  // base64 text to a typed array
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  return { $, rng, normal, calm, clamp, fmt, onWidth, chart, canvas, loop, slide, pick, esc, bytes,
    S: ["#3987e5", "#d95926", "#199e70", "#c98500"], ink: "#e9ecef", mute: "#99a3ab", dim: "#6d777e", line: "#262c31", accent: "#8ec7c1" };
})();
