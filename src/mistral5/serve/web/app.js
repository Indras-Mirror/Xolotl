"use strict";
/* The Console view: the dashboard (model, slots, live numbers). It registers with shell.js, which calls start() when the view is shown and
   stop() when it is hidden; everything that runs on its own (the log stream, the animation frames, the saver) lives between the two. */
(globalThis.BTViews ??= {}).console = (() => {
const { $, clamp, num, fmt, clock, gib, esc, html, text, storeGet, storeSet, tail, stats, nice, lines, poly, area, baseLine, spark, miniChart, hoverChart, big, dur, cached, usd, heatAt, heatTop } = BTConsoleKit;
const { link, bar, kv, drawSlots, ctxHistory, lastList, cacheList, drawReq } = BTConsolePanes;
const apiKey = () => BTLock.key();
let M = null;          // the last combined state snapshot
let active = false;    // shown: the only time anything here draws or runs

/* ---- fields the page draws once the server sends them. Each is read only through ahead(); until it arrives, its panel is
   hidden or shows what the server sends now, never a made-up figure. Keyed by where the field lives. ---- */
const PENDING = {
  hardware: ["ram_bw_gbs"],                              // RAM bandwidth, measured while serving
};
const ahead = (o, k) => o == null ? undefined : o[k];

let gid = 0;
// a hardware chart: filled line between lo and hi; `limit` draws a dashed line at the top
function sbChart(a, lo, hi, accent, limit) {
  const id = `sbg${++gid}`, tint = accent ? "255,122,61" : "154,164,173";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="rgba(${tint},.16)"/><stop offset="1" stop-color="rgba(${tint},.02)"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--basalt-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
/* ---- session figures ---- */
const uptime = () => num(M?.started) && M.started > 0 ? dur(Date.now() - M.started * 1000) : "-";
function drawTotals(t) {
  const n = t && num(t.requests) ? t : null;
  const cost = n && num(n.cost_usd) && n.cost_usd > 0 ? `<b>${usd(n.cost_usd)}</b> · ` : "";
  html($("#totals"), n ? `${cost}<b>${esc(BTI18N.t('totals.line', { requests: fmt(n.requests), prompt: big(n.prompt), output: big(n.written) }))}</b>` : "");
  const tip = n ? BTI18N.t('totals.tip', { since: new Date((n.since || 0) * 1000).toLocaleDateString(BTI18N.tag), prompt: fmt(n.prompt), reused: fmt(n.reused), reading: dur(n.prompt_ms), generating: dur(n.decode_ms) }) : "";
  const ci = n ? (n.cost_input_per_million || 0) : 0;
  const cachePrices = n && ((n.cost_cache_write_per_million != null && n.cost_cache_write_per_million !== ci) || (n.cost_cache_hit_per_million != null && n.cost_cache_hit_per_million !== ci));
  const pricing = n && (ci || n.cost_output_per_million) ? BTI18N.t(cachePrices ? 'totals.pricingCache' : 'totals.pricingBase', { input: ci, output: n.cost_output_per_million, write: n.cost_cache_write_per_million ?? ci, hit: n.cost_cache_hit_per_million ?? ci }) : "";
  $("#totals").title = (tip + (pricing ? `\n${pricing}` : "")) || BTI18N.t('totals.pricingAndTotals');
  lastTotals = t;
  $("#totals").onclick = () => openPricing();
}



/* ---- Speed: each figure is a number and one 60 s chart. Best, the cache, the last prompt and the prefix hit are in the number's
   tooltip and in Requests; the per-slot lines are in Slots ---- */
function drawHero(live, hist, reqs, best, slots, total) {
  const generating = live.state === "generating", reading = live.state === "reading";
  // the live rate while generating, else the newest finished request's that has one
  const r = reqs[0], rd = reqs.find(x => num(x.decode_tok_s)), last = rd ? rd.decode_tok_s : null;
  const liveDec = generating && num(live.tok_s), dec = liveDec ? live.tok_s : last;
  // the live figure is the last 2 s summed over the pool, the idle one a single request's own rate: the qualifiers say which
  html($("#dec-k"), `${esc(BTI18N.t('hero.decode'))}${!liveDec && last != null ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : liveDec ? `${total > 1 ? `<span>${esc(BTI18N.t('hero.allSlots'))}</span>` : ""}<span>${esc(BTI18N.t('hero.last2s'))}</span>` : ""}`);
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);
  $("#dec-v").style.color = liveDec ? heatAt(Math.max(.56, clamp(dec / heatTop(best.decode && best.decode.tok_s, dec), 0, 1))) : "";
  html($("#dec-chart"), miniChart(tail(hist.tok_s), liveDec ? "var(--accent)" : "var(--fg-2)", liveDec ? "rgba(255,122,61,.14)" : "rgba(154,164,173,.08)", dec));
  hoverChart($("#dec-chart"), tail(hist.tok_s));
  const bd = best.decode, bp = bestRead(best, reqs), conv = M.conversation;
  const act = slots.filter(x => x.is_processing).length;
  text($("#dec-sub"), total > 1 ? act ? BTI18N.t('hero.slotsBusy', { total, active: act }) : BTI18N.t('hero.slotsIdle', { total }) : act ? BTI18N.t('hero.oneSlotBusy') : BTI18N.t('hero.oneSlotIdle'));
  $("#dec-v").title = [bd ? BTI18N.t('hero.bestDecodeTitle', { rate: fmt(bd.tok_s, 1), id: bd.id, tokens: fmt(bd.output_tokens), time: clock(bd.time * 1000) }) : "",
    cached(conv, live) ? BTI18N.t('hero.chatCachedLine', { n: conv.parked, gib: gib(conv.bytes) }) : ""].filter(Boolean).join("\n");

  // the live read rate while reading, else the newest finished request's that really read its prompt (a follow-up that read a
  // few tokens past its cache has no meaningful rate)
  const rp = reqs.find(realRead), lastPre = rp ? readRate(rp) : null;
  const livePre = reading && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : lastPre;
  html($("#pre-k"), `${esc(BTI18N.t('hero.prefill'))}${!livePre && lastPre != null ? `<span>${rp === reqs[0] ? esc(BTI18N.t('hero.prefillLastRequest')) : esc(BTI18N.t('hero.lastRead'))}</span>` : ""}`);
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  $("#pre-v").classList.toggle("idle", !livePre);
  $("#pre-v").style.color = livePre ? heatAt(Math.max(.56, clamp(pre / heatTop(bp && bp.tok_s, pre), 0, 1))) : "";
  const pa = tail(hist.prefill_tok_s_mean).map(v => v > 0 ? v : v === 0 ? 0 : null);
  html($("#pre-chart"), miniChart(pa, livePre ? "var(--accent)" : "var(--fg-2)", "rgba(154,164,173,.08)", pre));
  hoverChart($("#pre-chart"), pa);
  const lp = r && num(r.prompt_tokens) ? { tokens: fmt(r.prompt_tokens), seconds: num(r.prompt_ms) ? (r.prompt_ms / 1000).toFixed(2) : null } : null;
  const hit = r && r.prompt_tokens > 0 && num(r.reused) ? Math.round(r.reused / r.prompt_tokens * 100) : null;
  text($("#pre-sub"), lp ? BTI18N.t(lp.seconds != null ? (hit != null ? 'hero.lastPromptTimedCached' : 'hero.lastPromptTimed') : (hit != null ? 'hero.lastPromptPlainCached' : 'hero.lastPromptPlain'), { ...lp, pct: hit }) : "");
  $("#pre-v").title = [lp ? BTI18N.t(lp.seconds != null ? 'hero.lastPromptTitleTimed' : 'hero.lastPromptTitlePlain', lp) : "", hit != null ? BTI18N.t('hero.prefixCacheHitLine', { pct: hit }) : "",
    bp ? BTI18N.t('hero.bestPrefillTitle', { rate: fmt(bp.tok_s), id: bp.id, tokens: fmt(bp.read_tokens) }) : ""].filter(Boolean).join("\n");
}

/* ---- the expert map. Its cells fill the column. Without a per-expert map from the server (PENDING) it is the last request's lookup
   split drawn as cells: one cell per 1/N of the lookups, in tier order, static until the next request. A dense model's weights
   are drawn the same way, by bytes. With a map, each cell is a slice of the model's (layer, expert) pairs, 576 of them: colour for the slowest tier serving over a
   quarter of its lookups, a light outline for a lookup off the GPUs in the last second; the heat drawn over it is the routing. Cells change only when the data does. ---- */
const T_VRAM = "var(--t-vram)", T_PEER = "var(--t-peer)", T_CPU = "var(--t-cpu)", T_SSD = "var(--warn)";
const TIERS = ["t0", "t1", "t2", "t3"], SPLIT_CELLS = 640;
let mapKey = "", easeSeq = 0;
const MAP_CELLS = 576;   // the engine's map: every model's experts (or a dense model's weights) over 576 cells
const MAP_SHAPES = [72, 64, 48, 36, 32, 24, 18, 16, 12];   // column counts that make a full block of 576
let mapCols = 36;   // the drawn block's columns: each row is a band of layers, top to bottom
function mapLayout(N, W, H, g = 2, pad = 0) {
  if (N === MAP_CELLS) {   // a full block in the shape whose cells come out largest for the panel (pad: columns kept free on the left)
    let best = null;
    for (const c of MAP_SHAPES) {
      const r = N / c, wW = W / (c + .5 + pad) - g, wH = ((H - r * g * .87) / (r * .75 + .25)) / 1.1547, w = Math.max(3, Math.min(wW, wH));
      if (!best || w > best.w + .01 || (Math.abs(w - best.w) <= .01 && c === 36)) best = { c, r, w, h: w * 1.1547 };
    }
    return best;
  }
  let best = null;
  for (let c = 8; c <= 90; c++) {
    const w = W / (c + .5) - g, r = Math.ceil(N / c), h = w * 1.1547, need = r * (h * .75 + g * .87) + h * .25;
    if (w > 3 && need <= H && (!best || w > best.w)) best = { c, r, w, h };
  }
  return best || { c: 40, r: Math.ceil(N / 40), w: 8, h: 9.2 };
}
function snapMap() {
  easeSeq++;
  const el = $("#exp-map");
  el.classList.remove("eased");
  if (typeof el.getAnimations === "function") {
    const anims = el.getAnimations({ subtree: true });
    if (Array.isArray(anims)) for (const a of anims) a.cancel();
  }
}
function easeMap() {
  const seq = ++easeSeq, el = $("#exp-map");
  el.classList.remove("eased");
  if (!active || document.hidden) return;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (seq === easeSeq && active && !document.hidden) el.classList.add("eased");
  }));
}
function buildMap(N, pad = 0) {
  const el = $("#exp-map"), W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return false;
  const key = `${N}|${W}x${H}|${pad}`;
  if (key === mapKey) return true;
  mapKey = key;
  const { c, r, w, h } = mapLayout(N, W, H, 2, pad), g = 2, sx = w + g, sy = h * .75 + g * .87;
  mapCols = c;
  const usedW = c * sx + sx / 2 - g, usedH = r * sy + h * .25, ox = 1 + pad * sx, oy = (H - usedH) / 2;   // flush left with the text above, centred in the height
  const pts = (cx, cy) => [0, 1, 2, 3, 4, 5].map(k => { const a = Math.PI / 3 * k - Math.PI / 2; return `${(cx + Math.cos(a) * h / 2).toFixed(1)},${(cy + Math.sin(a) * h / 2).toFixed(1)}`; }).join(" ");
  let p = "";
  const xs = new Float32Array(N), ys = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const row = Math.floor(i / c), col = i % c;
    xs[i] = ox + w / 2 + col * sx + (row % 2 ? sx / 2 : 0); ys[i] = oy + h / 2 + row * sy;
    p += `<polygon points="${pts(xs[i], ys[i])}"/>`;
  }
  snapMap();     // a rebuilt map paints at once; only later changes ease
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${p}</svg><canvas class="act" aria-hidden="true"></canvas>`;
  actGeom(el.lastElementChild, W, H, xs, ys, h / 2, sx);
  easeMap();
  return true;
}
// cls[i], op[i]: each cell's class and fill opacity ("" keeps the stylesheet's)
function paintMap(cls, op, pad = 0) {
  if (document.hidden || !buildMap(cls.length, pad)) return;
  $("#exp-map").querySelectorAll("polygon").forEach((el, i) => {
    if (el.getAttribute("class") !== cls[i]) el.setAttribute("class", cls[i]);
    if (el.style.fillOpacity !== op[i]) el.style.fillOpacity = op[i];
  });
}
// a tier split as cells: largest remainder, so the cells add up to n; no split leaves every cell an outline
function splitCells(tiers, n) {
  const tot = tiers.reduce((a, t) => a + (t[2] || 0), 0);
  if (!tot) return Array(n).fill("off");
  const share = tiers.map(t => (t[2] || 0) / tot * n), whole = share.map(Math.floor);
  let left = n - whole.reduce((a, b) => a + b, 0);
  share.map((c, i) => [c - Math.floor(c), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { whole[i]++; left--; } });
  return whole.flatMap((k, i) => Array(k).fill(`${tiers[i][3]} flat`));
}
function drawSplit(tiers, tip) {
  const cls = splitCells(tiers, SPLIT_CELLS);
  paintMap(cls, cls.map(() => ""));
  $("#exp-map").title = tip;
}
function drawExpertMap(map) {
  const per = Math.max(1, Math.round(map.total / map.tier.length));
  // the stone: each cell's tier at a low opacity, lifted by its recent lookups against the typical cell's
  const med = [...map.recent].sort((a, b) => a - b)[map.recent.length >> 1] || 1;
  paintMap(map.tier.map(t => TIERS[t] || "t2"), map.recent.map(v => (.14 + .26 * (1 - Math.exp(-(v || 0) / med / 6))).toFixed(2)));
  XA.sweep = null;
  actFeed(map.routed);
  $("#exp-map").title = BTI18N.t('experts.mapTitle', { cells: fmt(map.tier.length), total: fmt(map.total), per: fmt(per) });
}

/* ---- the experts at work: a canvas over the cells draws the routing in every mode, over the tier colours. Each cell's lookups a second
   (the server's map, once a second, the sum of its experts') set its heat, which rises fast and cools slowly in the ember scale of the decode
   number; between frames each cell sparks at its own measured rate (scaled down so the whole map sparks ~90 times a
   second at most), and the busiest cells send out a hex ripple. Only drawn while there is heat, paused in a hidden tab;
   prefers-reduced-motion keeps the heat and drops the sparks and ripples, one still frame a second. ---- */
const XA = { sweep: null, cv: null, W: 0, H: 0, xs: null, ys: null, R: 0, sx: 0, rate: null, base: 0, scale: 1, heat: null, spark: null, rip: [], raf: 0, last: 0, spr: 0 };
function actGeom(cv, W, H, xs, ys, R, sx) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  cv.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  const n = xs.length, keep = XA.heat && XA.heat.length === n;
  Object.assign(XA, { cv, W, H, xs, ys, R, sx, rip: [] });
  if (!keep) { XA.heat = new Float32Array(n); XA.spark = new Float32Array(n); XA.rate = null; }
  actKick();
}
// rates: each cell's lookups a second, or null when there is no map
function actFeed(rates) {
  if (!XA.cv) return;
  if (!rates || rates.length !== XA.heat.length) { XA.rate = null; XA.rip = []; actKick(); return; }
  XA.rate = Float32Array.from(rates, v => v > 0 ? v : 0);
  // the scale: from the quieter cells (the 30th percentile) to the busy end (the 97th), so a cell glows for being busier than
  // most, not for being looked up at all (a cell sums a cluster of experts: nearly every one is)
  const all = Array.from(XA.rate).sort((a, b) => a - b), on = all.filter(v => v > 0);
  XA.base = all.length ? all[Math.floor(all.length * .3)] : 0;
  XA.scale = Math.max(1, (all.length ? all[Math.min(all.length - 1, Math.floor(all.length * .97))] : 0) - XA.base);
  XA.spr = on.reduce((a, b) => a + b, 0);
  if (still()) { for (let i = 0; i < XA.heat.length; i++) XA.heat[i] = actTarget(i); XA.spark.fill(0); actFrame(0); return; }
  actKick();
}
// a cell's heat for its rate: 0 at the quieter cells, 1 at the busy end
const actTarget = i => XA.rate ? Math.min(1, Math.max(0, XA.rate[i] - XA.base) / XA.scale) : 0;
function actKick() {
  if (document.hidden) return;
  if (XA.raf || still()) { if (still() && XA.cv) actFrame(0); return; }
  XA.last = performance.now();
  XA.raf = requestAnimationFrame(actLoop);
}
function actLoop(now) {
  XA.raf = 0;
  if (!active || !XA.cv || !XA.cv.isConnected) return;
  const dt = Math.min(.1, (now - XA.last) / 1000);
  if (document.hidden) { XA.last = now; XA.raf = requestAnimationFrame(actLoop); return; }
  if (dt < .022) { XA.raf = requestAnimationFrame(actLoop); return; }   // ~45 frames a second is plenty
  XA.last = now;
  const busy = actFrame(dt);
  if (busy) XA.raf = requestAnimationFrame(actLoop);
}
function actHex(g, x, y, R) {
  g.beginPath();
  for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k - Math.PI / 2, px = x + Math.cos(a) * R, py = y + Math.sin(a) * R; k ? g.lineTo(px, py) : g.moveTo(px, py); }
  g.closePath();
}
// one frame, dt seconds after the last (0: a still frame); true while anything is left to draw
function sweepFrame(dt) {
  // the forward pass a row at a time: each row a band of layers, top to bottom; the row being read lights whole, the ones
  // above fade behind it. One pass shown per sweep, quicker as decode is (log scale)
  const g = XA.cv.getContext("2d"), n = XA.heat.length, R = XA.R, sw = XA.sweep, rows = Math.ceil(n / mapCols);
  g.clearRect(0, 0, XA.W, XA.H);
  const period = clamp(3.4 - .5 * Math.log2(Math.max(1, sw.tps) / 25), 1.6, 3.4);
  const row0 = Math.floor(sw.pos) % rows;
  if (sw.on && dt) { sw.pos += dt * rows / period * (sw.slow[row0] ? .3 : 1); if (sw.pos >= rows) sw.pos -= rows; }
  const row = Math.floor(sw.pos) % rows, band = sw.prefill ? 3 : 1, down = 1 - Math.exp(-dt / (period / rows * 3.2));   // a trail of a few rows
  let busy = sw.on;
  for (let i = 0; i < n; i++) {
    let d = row - Math.floor(i / mapCols); if (d < 0) d += rows;
    const t = sw.on && d < band ? 1 : 0;
    let h = XA.heat[i]; h = t > h ? t : h + (t - h) * down; XA.heat[i] = h;
    if (h > .01) busy = true;
    if (h < .04) continue;
    const col = heatAt(.3 + .5 * h);
    g.globalAlpha = Math.min(1, h * 1.05); g.fillStyle = col; actHex(g, XA.xs[i], XA.ys[i], R * .96); g.fill();
    if (h > .6) { g.globalAlpha = (h - .6) * .5; g.lineWidth = 1; g.strokeStyle = heatAt(.86); actHex(g, XA.xs[i], XA.ys[i], R * .96); g.stroke(); }
  }
  g.globalAlpha = 1;
  return busy;
}
function actFrame(dt) {
  if (XA.sweep) return sweepFrame(dt);
  const g = XA.cv.getContext("2d"), n = XA.heat.length, R = XA.R, rate = XA.rate;
  g.clearRect(0, 0, XA.W, XA.H);
  const up = 1 - Math.exp(-dt / .25), down = 1 - Math.exp(-dt / 1.4), fade = Math.exp(-dt / .28);
  // sparks: Poisson at each cell's own rate, all of them scaled to ~90 a second at most
  const k = rate && XA.spr > 0 ? Math.min(1, 70 / XA.spr) : 0;
  let busy = false;
  for (let i = 0; i < n; i++) {
    const t = actTarget(i);
    let h = XA.heat[i];
    if (dt) h += (t - h) * (t > h ? up : down);
    XA.heat[i] = h;
    let s = XA.spark[i] * (dt ? fade : 1);
    if (dt && k && rate[i] > 0 && Math.random() < rate[i] * k * dt) {
      s = 1;
      if (t > .6 && XA.rip.length < 10 && Math.random() < .12) XA.rip.push({ i, a: 0 });
    }
    XA.spark[i] = s;
    const v = Math.max(h, s * .9);
    if (v > .01) busy = true;
    if (v < .04) continue;
    // the cell: the ember scale by heat, a spark lifts it toward gold
    const col = heatAt(.3 + .56 * Math.min(1, h + s * .45));
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = Math.min(1, v * 1.15);
    g.fillStyle = col;
    actHex(g, XA.xs[i], XA.ys[i], R * .96); g.fill();
    g.globalCompositeOperation = "lighter";
    if (s > .3) { g.globalAlpha = (s - .3) * .8; g.fillStyle = heatAt(.9); actHex(g, XA.xs[i], XA.ys[i], R * .5); g.fill(); }
    // the glow: a wider, faint hex around the hot ones
    if (v > .5) { g.globalAlpha = (v - .5) * .3; g.fillStyle = col; actHex(g, XA.xs[i], XA.ys[i], R * 2); g.fill(); }
  }
  g.globalCompositeOperation = "lighter";
  // the ripples: an ember hex outline that widens and fades over ~0.9 s
  g.lineWidth = 1;
  XA.rip = XA.rip.filter(r => (r.a += dt / .9) < 1);
  for (const r of XA.rip) {
    g.globalAlpha = .28 * (1 - r.a) * (1 - r.a);
    g.strokeStyle = heatAt(.7 + .16 * (1 - r.a));
    actHex(g, XA.xs[r.i], XA.ys[r.i], R * (1.1 + r.a * 2.4)); g.stroke();
  }
  g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  return busy || XA.rip.length > 0 || (rate != null && XA.spr > 0);
}
new ResizeObserver(() => { mapKey = ""; if (M) draw(); }).observe($("#exp-map"));
// the column reads like decode and prefill: the first tier is the figure, the others and the held count are the line under it.
// ram: the CPU swatch drawn as the map draws a RAM cell (dark with an outline)
const swatch = (t, ram, inner) => `<span class="sw${ram && t[3] !== "t0" && t[3] !== "t1" ? " ram" : ""}" style="--c:${t[1]}">${inner}</span>`;
function legend(tiers, ram, value, unit, extra) {
  const [first, ...rest] = tiers;
  html($("#exp-v"), `${first[2] == null || first[4] ? "-" : esc(value(first[2]))}<small>${unit ? `${esc(unit)} ` : ""}${swatch(first, ram, esc(first[0]))}</small>`);
  html($("#exp-leg"), [...rest.map(t => swatch(t, ram, `${esc(t[0])} <b>${t[2] == null || t[4] ? "-" : esc(value(t[2]) + (unit ? ` ${unit}` : ""))}</b>`)),
    ...(extra ? [`<span>${esc(extra)}</span>`] : [])].join(""));   // the entries are spaced by the legend's gap, no separator
}
function drawExperts(eng, r, peers) {
  // a dense model has no experts: the column says where its weights live, and flags any that are off the GPU
  const wmap = M.experts_map && M.experts_map.kind === "weights" ? M.experts_map : null, dense = wmap || num(eng.host_weight_bytes);
  html($("#exp-h"), `${esc(dense ? BTI18N.t('experts.weights') : BTI18N.t('experts.experts'))}${!dense && r ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : ""}`);
  if (dense) { actFeed(null); return drawWeights(eng, wmap); }
  // the tier split of the last request's routed lookups; the peer tier shows only when the engine reports it, the SSD tier and
  // the warning only while experts are read from the SSD. Every expert in VRAM: no lookup ledger exists, and the split is all VRAM
  const resident = !eng.spill && num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 && eng.expert_slots >= eng.expert_total;
  const peer = r && num(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill, ssd = spill ? (r && num(r.ssd_share) ? r.ssd_share : hit == null ? null : 0) : 0;
  const tiers = [["VRAM", T_VRAM, hit == null ? null : hit * (1 - (peer || 0)), "t0"]];
  if (peer != null) tiers.push([peers > 1 ? BTI18N.t('experts.peerCards', { n: peers }) : peers === 1 ? BTI18N.t('experts.peerCard') : BTI18N.t('experts.overPcie'), T_PEER, peer, "t1"]);
  tiers.push(["CPU", T_CPU, hit == null ? null : Math.max(0, (1 - hit) * (1 - (peer || 0)) - (ssd || 0)), "t2"]);
  if (spill) tiers.push(["SSD", T_SSD, ssd, "t3"]);
  $(".exp").classList.toggle("spill", !!spill);
  const held = num(eng.expert_slots) && num(eng.expert_total) ? BTI18N.t('experts.heldLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) }) : "";
  $("#exp-leg").title = [spill ? BTI18N.t('experts.ssdInUse') : resident ? BTI18N.t('experts.allInVram') : BTI18N.t('experts.whereLastRequestLookupsServed'), held].filter(Boolean).join("\n");
  legend(tiers, !!M.experts_map, x => `${(x * 100).toFixed(1)}%`, "", "");
  const map = M.experts_map;
  const gb = spill ? (spill.bytes / 1024 ** 3).toFixed(1) : "";
  html($("#exp-key"), spill ? `<span class="warn"><b>${esc(BTI18N.t('experts.ssdLine', { n: spill.experts, gib: gb }))}</b></span>`
    : map ? `<span>${esc(BTI18N.t('experts.shownLine', { shown: fmt(map.tier.length), total: fmt(map.total), per: fmt(Math.max(1, Math.round(map.total / map.tier.length))) }))}</span>`
    : `<span>${held ? esc(BTI18N.t('experts.heldInVramLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) })) : ""}</span><span>${resident ? esc(BTI18N.t('experts.allInVram')) : hit == null ? (r ? esc(BTI18N.t('experts.noLookupsReported')) : esc(BTI18N.t('experts.noRequestYet'))) : esc(BTI18N.t('experts.lastRequestLookups'))}</span>`);
  if (map) return drawExpertMap(map);
  actFeed(null);
  drawSplit(tiers, hit == null ? "" : [BTI18N.t('experts.splitTitle', { cells: SPLIT_CELLS }), held].filter(Boolean).join("\n"));
}
// the weights of a dense model, drawn like the experts: where they sit (VRAM, RAM, SSD), by bytes. The token embedding and the
// vision encoder kept in RAM on purpose count in the RAM tier; weights spilled to RAM or the SSD add a warning
function drawWeights(eng, wmap) {
  const B = n => num(n) && n > 0 ? n : 0, G = n => `${(n / 1024 ** 3).toFixed(1)}`;
  const spillRam = B(eng.host_weight_bytes), ssd = eng.spill ? B(eng.spill.bytes) : 0, emb = B(eng.host_embedding_bytes), vis = B(eng.host_vision_bytes);
  const gpu = num(eng.gpu_weight_bytes) ? eng.gpu_weight_bytes : null, ram = spillRam + emb + vis, bad = spillRam > 0 || ssd > 0;
  const tiers = [["VRAM", T_VRAM, gpu || 0, "t0", gpu == null], ["RAM", T_CPU, ram, "t2", false]];
  if (ssd > 0) tiers.push(["SSD", T_SSD, ssd, "t3", false]);
  $(".exp").classList.toggle("spill", bad);
  $("#exp-leg").title = ssd > 0 ? BTI18N.t('experts.ssdInUse') : spillRam > 0 ? BTI18N.t('experts.ramInUse') : BTI18N.t('experts.onTheGpu');
  const warn = ssd > 0 ? BTI18N.t('experts.weightsOnSsd', { gib: G(ssd) }) : BTI18N.t('experts.weightsInRam', { gib: G(spillRam) });
  legend(tiers, false, G, BTI18N.t('ui.gibAmount', { n: "" }).trim(), "");
  html($("#exp-key"), bad ? `<span class="warn"><b>${warn}</b> · ${esc(BTI18N.t('experts.slowerDecode'))}</span>` : "");
  if (!wmap) { XA.sweep = null; return drawSplit(tiers, BTI18N.t('experts.weightsSplitTitle', { cells: SPLIT_CELLS })); }
  // the weights in 576 slices, layer by layer, each where most of its bytes live; a forward pass sweeps them while a slot runs
  paintMap(wmap.tier.map(t => TIERS[t] || "t2"), wmap.tier.map(() => ".16"));
  const slots = M.slots || [], on = slots.some(s => s.is_processing), prefill = slots.some(s => s.is_processing && s.state === "prefill");
  const live = M.live || {}, tps = num(live.tok_s) && live.tok_s > 0 ? live.tok_s : 60;
  // a row is slow where most of its slices live in RAM or on the SSD
  const slow = Array.from({ length: Math.ceil(wmap.tier.length / mapCols) }, (_, r) => wmap.tier.slice(r * mapCols, (r + 1) * mapCols).filter(t => t >= 2).length * 2 > mapCols);
  if (!XA.sweep) XA.sweep = { pos: 0 };
  Object.assign(XA.sweep, { on, prefill, tps, slow });
  XA.rate = null; XA.rip = [];
  actKick();
  $("#exp-map").title = BTI18N.t('experts.weightsMapTitle');
}

/* ---- tabs: Requests | Stats | Slots | Hardware | Logs (keys 1-5 and L; #tab=req|stats|slots|hw|logs opens one) ---- */
const TABS = ["req", "stats", "slots", "hw", "logs"];
const fromHash = (/tab=(\w+)/.exec(location.hash) || [])[1];
let tab = (t => TABS.includes(t) ? t : "req")(fromHash || storeGet("basalt.tab3"));
function setTab(t) {
  if (!TABS.includes(t)) return;
  tab = t; storeSet("basalt.tab3", tab);
  draw(); drawPanes();
}
$("#tabs").addEventListener("click", e => { const b = e.target.closest("button[data-t]"); if (b) setTab(b.dataset.t); });
const onKey = e => {
  if (e.target.closest("input, textarea, .top") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k >= "1" && k <= "5") setTab(TABS[+k - 1]);
  else if (k === "l") setTab("logs");
};
$("#ticker").addEventListener("click", () => setTab("logs"));
function drawTabs(live, reqs, slots, total, G) {
  const n = live.queued || 0, active = slots.filter(s => s.is_processing).length;
  // while a slot runs, busy over all; otherwise the slot count, in grey
  const T = [["req", BTI18N.t('tabs.requests'), n ? BTI18N.t('tabs.queuedBadge', { n }) : reqs.length ? String(reqs.length) : "", n ? "hot" : ""],
    ["stats", BTI18N.t('tabs.stats'), "", ""],
    ["slots", BTI18N.t('tabs.slots'), active ? (total > 1 ? BTI18N.t('tabs.activeOf', { active, total }) : BTI18N.t('tabs.oneActive')) : total > 1 ? "" : BTI18N.t('tabs.oneSlot'), active ? "hot" : ""],
    ["hw", BTI18N.t('tabs.hardware'), G.length ? BTI18N.t(G.length === 1 ? 'tabs.gpuOne' : 'tabs.gpus', { n: G.length }) : "", ""],
    ["logs", BTI18N.t('tabs.logs'), warnCount ? BTI18N.t('tabs.warnBadge', { n: warnCount }) : logCount ? fmt(logCount) : "", warnCount ? "warn" : ""]];
  html($("#tabs"), T.map(t => `<button type="button" role="tab" data-t="${t[0]}" aria-selected="${t[0] === tab}">`
    + `<span>${esc(t[1])}</span>${t[2] ? `<em class="${t[3]}">${esc(t[2])}</em>` : ""}</button>`).join(""));
  $("#tabs").lastElementChild.title = warnCount ? BTI18N.t('tabs.logLinesWarnings', { n: fmt(logCount), warnings: warnCount }) : BTI18N.t('tabs.logLines', { n: fmt(logCount) });
}
function drawPanes() {
  TABS.forEach(t => { $(`#p-${t}`).hidden = t !== tab; });
  $("#lfilter").hidden = tab !== "logs"; if (tab !== "logs") $("#jump").hidden = true;
  if (tab === "logs" && follow) logEl.scrollTop = logEl.scrollHeight;   // a hidden log cannot scroll; catch up when shown
}

function sessionList(t) {
  const n = t && num(t.requests) ? t : null;
  const since = n && num(n.since) && n.since > 0
    ? BTI18N.date(n.since * 1000, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "-";
  return `<h3>${esc(BTI18N.t('requests.totals'))}</h3><dl class="kv">`
    + (n ? kv(esc(BTI18N.t('requests.requestsServed')), fmt(n.requests)) + kv(esc(BTI18N.t('requests.tokensWritten')), fmt(n.written)) + kv(esc(BTI18N.t('requests.promptTokens')), fmt(n.prompt)) + kv(esc(BTI18N.t('requests.reusedFromCache')), fmt(n.reused))
      + kv(esc(BTI18N.t('requests.timeReading')), esc(dur(n.prompt_ms))) + kv(esc(BTI18N.t('requests.timeGenerating')), esc(dur(n.decode_ms)))
      + kv(esc(BTI18N.t('requests.averageDecode')), n.decode_ms > 0 ? `${(n.written / (n.decode_ms / 1000)).toFixed(1)} <span class="u">tok/s</span>` : "-")
      + kv(esc(BTI18N.t('requests.averageRead')), n.prompt_ms > 0 ? `${fmt((n.prompt - n.reused) / (n.prompt_ms / 1000))} <span class="u">tok/s</span>` : "-")
      + kv(esc(BTI18N.t('requests.countingSince')), esc(since)) : kv(esc(BTI18N.t('requests.requestsServed')), "-")) + `</dl>`;
}
// Stats: the tokens of the recent requests, the last request with the best since the server started, and the totals
function drawStats(live, reqs) {
  html($("#p-stats"), `<div class="stats-tab"><div class="rq-side chart">${ctxHistory(reqs)}</div><div class="rq-side fixed">${lastList(reqs, M.best || {})}${cacheList(M.conversation, live)}</div>`
    + `<div class="rq-side fixed">${sessionList(M.totals)}</div></div>`);
}

/* ---- Hardware: 1-2 cards get the rich columns, 3-4 the compact ones, 5+ a table; the System column at the right ---- */
const sbRow = (k, v, u, st) => `<div class="sb-row"><span class="k">${k}</span>${st ? `<span class="st">${st}</span>` : ""}<span class="num">${v}${u ? `<span class="u">${u}</span>` : ""}</span></div>`;
const r0 = v => num(v) ? String(Math.round(v)) : "-";
function sbLoad(h, now, label = esc(BTI18N.t('hardware.load'))) {
  const s = stats(h);
  return `<div class="sb-met">${sbRow(label, num(now) ? `${Math.round(now)}%` : "-", "", s ? esc(BTI18N.t('hardware.minAvg', { min: Math.round(s.min), avg: Math.round(s.avg) })) : "")}${sbChart(h, 0, 100, true)}</div>`;
}
function sbPower(h, now, lim) {
  const s = stats(h), top = num(lim) && lim > 0 ? lim : Math.max(1, s ? s.max : 1);
  return `<div class="sb-met">${sbRow(esc(BTI18N.t('hardware.power')), `${r0(now)}${num(lim) ? ` / ${Math.round(lim)}` : ""}`, "W", s ? esc(BTI18N.t('hardware.avgW', { avg: Math.round(s.avg) })) : "")}${sbChart(h, 0, top, false, num(lim))}</div>`;
}
function sbTemp(h, now) {
  const s = stats(h), lo = Math.min(40, s ? Math.floor(s.min) - 5 : 40), hi = Math.max(85, s ? Math.ceil(s.max) + 5 : 85);
  return `<div class="sb-met">${sbRow(esc(BTI18N.t('hardware.temp')), r0(now), "°C", s ? esc(BTI18N.t('hardware.minMaxTemp', { min: Math.round(s.min), max: Math.round(s.max) })) : "")}${sbChart(h, lo, hi, false)}</div>`;
}
const gpuMeta = g => `${num(g.temp) ? `<b>${Math.round(g.temp)}</b> °C` : ""}${num(g.temp) && link(g) ? " · " : ""}${esc(link(g))}`;
const vramRow = g => `<div class="sb-met">${sbRow(esc(BTI18N.t('hardware.vram')), num(g.mem_used) ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-", "GiB")}${bar(num(g.mem_total) ? g.mem_used / g.mem_total : 0)}</div>`;
function sbGpu(g, h, name, short, foot) {
  return `<div class="gpu"><div class="gh" title="${esc(name)}"><span class="gn">${esc(short || name)}</span><span class="gm">${gpuMeta(g)}</span></div>`
    + vramRow(g) + `<div class="gch">${sbLoad(tail(h.util), g.util)}${sbPower(tail(h.power), g.power, g.power_limit)}${sbTemp(tail(h.temp), g.temp)}</div>`
    + (foot ? `<div class="gfoot" title="${esc(BTI18N.t('hardware.gpuFootTitle'))}">${foot}</div>` : "") + `</div>`;
}
function sbTable(G, H, names) {
  let h = `<div class="sb-tbl"><div class="h l">${esc(BTI18N.t('hardware.thGpu'))}</div><div class="h">${esc(BTI18N.t('hardware.thLoad'))}</div><div class="h">${esc(BTI18N.t('hardware.thVramGib'))}</div><div class="h">${esc(BTI18N.t('hardware.thPowerW'))}</div><div class="h">${esc(BTI18N.t('hardware.thTempC'))}</div><div class="h">${esc(BTI18N.t('hardware.thLink'))}</div>`;
  G.forEach(g => {
    h += `<div class="t">${esc(names(g))}</div><div class="c">${num(g.util) ? `${Math.round(g.util)}%` : "-"}</div>`
      + `<div class="c">${gib(g.mem_used)}<span class="u">/${gib(g.mem_total)}</span></div>`
      + `<div class="c">${r0(g.power)}<span class="u">/${r0(g.power_limit)}</span></div><div class="c">${r0(g.temp)}</div><div class="c dim">${esc(link(g))}</div>`;
  });
  // the mean load and total power of all cards, sample by sample
  const series = k => tail(H[0] ? H[0][k] : []).map((_, i) => {
    const v = H.map(x => tail(x[k])[i]).filter(num);
    return v.length ? v.reduce((t, x) => t + x, 0) / (k === "util" ? v.length : 1) : null;
  });
  const sum = k => G.reduce((t, g) => t + (num(g[k]) ? g[k] : 0), 0);
  const load = G.filter(g => num(g.util)), mean = load.length ? load.reduce((t, g) => t + g.util, 0) / load.length : null;
  return h + `</div><div class="gpu agg"><div class="gh"><span class="gn">${esc(BTI18N.t('hardware.allGpus', { n: G.length }))}</span></div><div class="gch">`
    + sbLoad(series("util"), mean, esc(BTI18N.t('hardware.meanLoad'))) + sbPower(series("power"), sum("power"), sum("power_limit") || null) + `</div></div>`;
}
// a labelled stacked bar: each segment's name and value sit under its start; one too narrow for its label keeps only a tooltip.
// The last segment (Free) keeps its label: when it would not fit after the others it sits at the right end, and the labels
// before it give way to it
function labelledBar(parts, T, px) {
  let at = 0;
  const segs = parts.map(p => { const w = p[2] / T * 100, c = { ...p, at, w }; at += w; return c; });
  const need = c => (Math.max(c[0].length, 4) * 7 + 10) / px * 100;
  const place = limit => {
    let end = -1;
    segs.forEach((c, i) => {
      const n = need(c), last = i === segs.length - 1, cap = last ? 101 : limit;
      c.x = c.at + n > cap ? Math.max(cap - n, end) : c.at;          // a label may slide left by a hair to make room
      c.show = c.at >= end && c.x + n <= cap && c.at - c.x <= 2; c.right = !c.show && last && c.at + c.w >= 99.9 && 100 - n >= end;
      if (c.show) end = c.x + n;
    });
  };
  place(101);
  const tail = segs[segs.length - 1];
  if (tail && !tail.show && !tail.right && tail.at + tail.w >= 99.9) place(100 - need(tail));   // make room for it at the right end
  return `<div class="lbar"><div class="sbar">${segs.map(c => `<i style="width:${c.w.toFixed(2)}%;background:${c[1]}" title="${esc(BTI18N.t('hardware.segmentTitle', { name: c[0], gib: gib(c[2]) }))}"></i>`).join("")}</div>`
    + `<div class="lb">${segs.filter(c => c.show || c.right).map(c => `<span style="${c.right ? "right:0;align-items:flex-end" : `left:${c.x.toFixed(2)}%`}"><em>${esc(c[0])}</em><b>${gib(c[2])}</b></span>`).join("")}</div></div>`;
}
// the expert slots, the KV cache (when the engine says) and the rest in use: weights, workspaces, other processes
const VP = () => [["experts", BTI18N.t('ui.experts'), "var(--t-vram)"], ["kv", "KV", "var(--glass)"], ["other", BTI18N.t('ui.other'), "var(--fg-2)"]];
function vramSplit(g, px) {
  const v = g.vram_parts, T = g.mem_total || 1;
  if (!v) return bar(g.mem_used / T);
  const parts = VP().filter(p => v[p[0]] > 0).map(p => [p[1], p[2], v[p[0]]]).concat([[BTI18N.t('hardware.free'), "var(--basalt-800)", Math.max(0, T - g.mem_used)]]);
  return labelledBar(parts, T, px);
}
const mb = v => num(v) ? v >= 1000 ? `${(v / 1000).toFixed(1)} GB/s` : `${Math.round(v)} MB/s` : "-";
// stat cells: label above value, in a grid; a cell whose field is missing is left out
const cells = rows => `<dl class="cells">${rows.filter(Boolean).map(r => `<div${r[2] ? ` title="${esc(r[2])}"` : ""}><dt>${r[0]}</dt><dd>${r[1]}</dd></div>`).join("")}</dl>`;
const when = (v, row) => v == null ? null : row;
function gpuDetail(g) {
  const sm = g.sm_clock, mem = g.mem_clock, h2d = g.h2d_gbps, held = g.expert_slots, thr = g.throttle;
  return cells([when(sm, [esc(BTI18N.t('hardware.smClock')), `${fmt(sm)} <span class="u">MHz</span>`]), when(mem, [esc(BTI18N.t('hardware.memoryClock')), `${fmt(mem)} <span class="u">MHz</span>`]),
    link(g) ? [esc(BTI18N.t('hardware.pcieLink')), esc(link(g))] : null,
    when(h2d, [esc(BTI18N.t('hardware.hostToGpu')), `${h2d} <span class="u">GB/s</span>`, BTI18N.t('hardware.measuredHostToDevice')]),
    [esc(BTI18N.t('hardware.trafficIn')), mb(g.pcie_rx_mb)], [esc(BTI18N.t('hardware.trafficOut')), mb(g.pcie_tx_mb)],
    when(held, [esc(BTI18N.t('hardware.expertsHeld')), fmt(held)]), when(thr, [esc(BTI18N.t('hardware.throttling')), thr || esc(BTI18N.t('hardware.throttleNone'))])]);
}
function gpuRich(g, h, name, cls) {
  return `<div class="gpu ${cls}"><div class="gh"><span class="gn">${esc(name)}</span><span class="gm">${gpuMeta(g)}</span></div>`
    + `<div class="gch3">${sbLoad(tail(h.util), g.util)}${sbPower(tail(h.power), g.power, g.power_limit)}${sbTemp(tail(h.temp), g.temp)}</div>`
    + `<section class="vb"><h4>${esc(BTI18N.t('hardware.vram'))} <span>${gib(g.mem_used)} / ${gib(g.mem_total)} GiB</span></h4>${vramSplit(g, cls === "one" ? 960 : 455)}</section>${gpuDetail(g)}</div>`;
}
function gpuFoot(g) {
  const sm = g.sm_clock, h2d = g.h2d_gbps, held = g.expert_slots;
  return [num(sm) ? `${fmt(sm)} MHz` : "", num(h2d) ? `${h2d} GB/s` : "", num(held) ? big(held) : ""].filter(Boolean).join(" · ");
}
function drawHw(hw, st, hist, eng) {
  gid = 0;
  const G = hw.gpus || [], H = Object.fromEntries((hist.gpus || []).map(x => [x.index, x]));
  const named = Object.fromEntries((st.gpus || []).map(g => [g.index, shortGpu(g.name)]));
  const title = g => `GPU ${g.index} · ${named[g.index] || "GPU"}`;
  const gpus = !G.length ? `<div class="empty">${esc(BTI18N.t('hardware.noGpuReadings'))}</div>`
    : G.length > 4 ? `<div class="gtab">${sbTable(G, G.map(g => H[g.index] || {}), title)}</div>`
    : G.length <= 2 ? `<div class="gpus rich n${G.length}">${G.map(g => gpuRich(g, H[g.index] || {}, title(g), G.length === 1 ? "one" : "two")).join("")}</div>`
    : `<div class="gpus n${G.length}">${G.map(g => sbGpu(g, H[g.index] || {}, title(g), named[g.index], gpuFoot(g))).join("")}</div>`;
  const R = hw.ram_parts, T = hw.ram_total || 1, dh = hw.disk_hist, bw = ahead(hw, "ram_bw_gbs"), commit = eng.commit;
  const ccd = (hw.cpu_ccd || []).map((v, i) => `<div class="ccd"><span>CCD ${i}</span>${bar(num(v) ? v / 100 : 0)}<b>${num(v) ? `${Math.round(v)}%` : "-"}</b></div>`).join("");
  const ram = R ? labelledBar([[esc(BTI18N.t('hardware.experts')), "var(--t-cpu)", R.experts], [esc(BTI18N.t('hardware.other')), "var(--raised)", R.other],
    [esc(BTI18N.t('hardware.available')), "var(--basalt-800)", T - hw.ram_used]], T, 340) : bar(num(hw.ram_total) ? hw.ram_used / T : 0);
  const disk = dh ? `<div class="dsk">${spark(tail(dh), nice(Math.max(10, ...dh.filter(num))))}</div>` : "<span></span>";
  const held = num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 ? `${fmt(Math.min(eng.expert_slots, eng.expert_total))} <span class="u">of ${fmt(eng.expert_total)}</span>` : null;
  // four blocks spread over the column's height, so a block without its pending rows leaves no hole
  const sys = `<div class="blk"><h4 title="${esc(st.cpu_name || "")}">${esc(shortCpu(st.cpu_name) || "CPU")} <span>${num(hw.cpu) ? `${Math.round(hw.cpu)}%` : ""}</span></h4>${ccd}</div>`
    + `<div class="blk"><h4>RAM <span>${gib(hw.ram_used)} / ${gib(hw.ram_total)} GiB</span></h4>${ram}</div>`
    + `<div class="blk"><div class="srow"><span>${esc(BTI18N.t('hardware.read'))}</span>${disk}<b>${num(hw.disk_read_mb) ? hw.disk_read_mb.toFixed(1) : "-"} <span class="u">MB/s</span></b></div></div>`
    + cells([R ? [esc(BTI18N.t('hardware.pageCache')), `${gib(R.page_cache)} <span class="u">GiB</span>`] : null,
      when(bw, [esc(BTI18N.t('hardware.ramBandwidth')), `${bw} <span class="u">GB/s</span>`]), held ? [esc(BTI18N.t('hardware.expertsInVram')), held, BTI18N.t('hardware.expertsHeldInVram')] : null, [esc(BTI18N.t('hardware.uptime')), esc(uptime())],
      [esc(BTI18N.t('hardware.driver')), st.driver ? `${esc(st.driver)} <span class="u">CUDA ${esc(st.cuda || "-")}</span>` : "-"],
      eng.version ? ["Basalt-Ada", `${esc(eng.version)}${commit ? ` <span class="u">${esc(commit)}</span>` : ""}`] : null]);
  html($("#p-hw"), `<div class="hw"><div class="hw-g">${gpus}</div><div class="hw-s">${sys}</div></div>`);
}

/* ---- the no-model screen saver: a field of basalt column tops seen from above, on its own. A soft band of light crosses it every ~40 s,
   and now and then one column flares ember and cools back to stone over ~9 s. The mark's seven columns sit at the centre, its
   middle one ember. Canvas at 8 frames a second, skipped while the tab is hidden and stopped when a model loads;
   prefers-reduced-motion draws one still frame. ---- */
const SS = { on: false, timer: 0, cells: [], hot: [], mark: [], W: 0, H: 0, R: 19, t0: 0 };
const STONE = [[26, 32, 37], [34, 42, 49], [40, 49, 58], [44, 53, 62], [31, 38, 44]];
const mix = (a, b, f) => a.map((x, k) => Math.round(x + (b[k] - x) * f));
function saverLayout() {
  const c = $("#ss"), r = c.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
  SS.W = r.width; SS.H = r.height; c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
  c.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  const R = SS.R, w = R * Math.sqrt(3), sy = R * 1.5;
  SS.cells = [];
  for (let y = 0, row = 0; y < SS.H + R; y += sy, row++)
    for (let x = row % 2 ? w / 2 : 0; x < SS.W + w; x += w) SS.cells.push({ x, y, base: STONE[(row * 7 + Math.round(x / w) * 13) % STONE.length] });
  if (!SS.cells.length) return;
  // the mark: the cell nearest the centre and its six neighbours
  const near = (px, py) => SS.cells.reduce((b, c, i) => Math.hypot(c.x - px, c.y - py) < Math.hypot(SS.cells[b].x - px, SS.cells[b].y - py) ? i : b, 0);
  const m = SS.cells[near(SS.W / 2, SS.H * .44)];
  SS.mark = [near(m.x, m.y)].concat([0, 1, 2, 3, 4, 5].map(k => near(m.x + Math.cos(Math.PI / 3 * k) * w, m.y + Math.sin(Math.PI / 3 * k) * w)));
}
function hexPath(g, x, y, R) {
  g.beginPath();
  for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k - Math.PI / 2, px = x + Math.cos(a) * (R - 1.2), py = y + Math.sin(a) * (R - 1.2); k ? g.lineTo(px, py) : g.moveTo(px, py); }
  g.closePath();
}
function saverFrame(still) {
  const g = $("#ss").getContext("2d"), t = (performance.now() - SS.t0) / 1000;
  g.clearRect(0, 0, SS.W, SS.H);
  // the light band: along the diagonal, one crossing every 40 s
  const span = SS.W + SS.H, pos = still ? span * .35 : ((t / 40 + .3) % 1) * (span + 600) - 300;
  if (!still && SS.cells.length && Math.random() < .08 && SS.hot.length < 5) {
    const i = Math.floor(Math.random() * SS.cells.length);
    if (!SS.mark.includes(i)) SS.hot.push({ i, t });
  }
  SS.hot = SS.hot.filter(h => t - h.t < 9);
  const heat = new Map(SS.hot.map(h => [h.i, 1 - (t - h.t) / 9]));
  SS.cells.forEach((c, i) => {
    const d = (c.x + c.y) - pos, band = Math.exp(-(d * d) / (2 * 200 * 200));
    let col = mix(c.base, [92, 104, 116], band * .7);
    if (SS.mark.includes(i)) col = mix(col, [70, 82, 94], .75);
    const h = heat.get(i);
    if (h != null) col = h > .7 ? mix([242, 102, 43], [255, 181, 71], (h - .7) / .3) : mix(col, h > .35 ? [242, 102, 43] : [184, 64, 26], Math.min(1, h / .35));
    if (i === SS.mark[0]) col = [242, 102, 43];
    hexPath(g, c.x, c.y, SS.R); g.fillStyle = `rgb(${col})`; g.fill();
  });
}
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
function saverLoop() {
  if (!SS.on) return;
  if (!document.hidden) saverFrame(false);
  SS.timer = setTimeout(saverLoop, 125);   // 8 frames a second is plenty for a 40 s sweep and 9 s fades
}
function saver(on) {
  if (on === SS.on) return;
  SS.on = on; clearTimeout(SS.timer);
  if (!on) return;
  SS.t0 = performance.now(); SS.hot = [];
  saverLayout();
  if (still()) return saverFrame(true);
  saverLoop();
}
new ResizeObserver(() => { if (SS.on) { saverLayout(); saverFrame(true); } }).observe($(".hero"));

/* ---- the whole page ---- */
function draw() {
  if (!M || !active || document.hidden) return;
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || [];
  const total = (live.slots || {}).total || 1, slots = M.slots || [];
  const models = M.models || [];
  const listed = live.models ? M.loaded_requests : reqs;     // the Requests tab: with several models loaded, all of theirs
  const none = models.length > 0 && !models.some(m => (m.status.value === "loaded" && m.parked_mib == null) || m.status.value === "loading");
  drawTotals(M.totals);
  // no model: the screen saver takes the hero, with one line on how to load one
  $(".hero").classList.toggle("empty", none);
  $("#none").hidden = !none;
  if (none && !$("#ss")) html($("#none"), `<canvas id="ss" aria-hidden="true"></canvas>`);
  saver(none);
  drawHero(live, hist, reqs, M.best || {}, slots, total);
  if (!none) drawExperts(eng, reqs[0], Math.max(0, ((M.hardware || {}).gpus || []).length - 1));
  drawTabs(live, listed, slots, total, (M.hardware || {}).gpus || []);
  // only the open pane is drawn; the others are drawn when opened
  if (tab === "req") drawReq(live, listed, total);
  else if (tab === "stats") drawStats(live, reqs);
  else if (tab === "slots") drawSlots(slots, slots.map(s => tail((hist.slot_tok_s || [])[s.id])), reqs, total);
  else if (tab === "hw") drawHw(M.hardware || {}, M.hardware_static || {}, hist, eng);
}

/* ---- logs: a level class per line, a warning count, the footer ticker, a filter ---- */
// the engine's long conversation cache lines, shortened for the panel (the log and the API keep the raw line)
function shortLog(msg) {
  const k = n => n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : String(n), g = b => BTI18N.t('ui.gibAmount', { n: (b / 1024 ** 3).toFixed(1) });
  let m = /conversation cache: parked (\d+) tokens in [\d.]+ ms; parked=(\d+) bytes=(\d+)/.exec(msg);
  if (m) return BTI18N.t('logs.parkedLine', { tokens: k(+m[1]), cached: m[2], gib: g(+m[3]) });
  m = /conversation cache: restored (\d+) tokens \(\w+\) in ([\d.]+) ms/.exec(msg);
  return m ? BTI18N.t('logs.restoredLine', { tokens: k(+m[1]), ms: Math.round(+m[2]) }) : msg;
}
const logEl = $("#log"), MAXLOG = 400;
let logCount = 0, warnCount = 0, follow = true;
let logRaw = [];        // the entries on screen as the server sent them: a language switch redraws the lines from these
let logNote = null;     // the note shown in place of lines: a dictionary key (see clearLog), or null
let logConn = "connecting";   // the log stream's last status, for the status line
const srcTag = s => s === "srv" ? BTI18N.t('ui.server') : s === "eng" ? BTI18N.t('ui.engine') : s;
function lineEl(e) {
  const d = document.createElement("div");
  d.className = e.lvl === "info" ? "" : e.lvl;
  const t = document.createElement("i"); t.textContent = clock(e.t * 1000);
  const s = document.createElement("u"); s.textContent = srcTag(e.src);
  const m = document.createElement("span"); m.textContent = shortLog(e.msg);
  d.append(t, s, m); d.title = e.msg;
  return d;
}
function append(lines) {
  if (!lines || !lines.length) return;
  logEl.querySelector(".empty")?.remove();
  logEl.append(...lines.map(lineEl));
  logRaw.push(...lines);
  while (logEl.childElementCount > MAXLOG) { logEl.firstChild.remove(); logRaw.shift(); }
  logNote = null;
  logCount += lines.length; warnCount += lines.filter(l => l.lvl === "warn" || l.lvl === "err").length;
  const z = lines[lines.length - 1];
  lastLogLine = z; drawTicker();
  $("#ticker").dataset.lvl = z.lvl;
  if (follow) logEl.scrollTop = logEl.scrollHeight;
  draw();
}
logEl.addEventListener("scroll", () => { follow = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 12; $("#jump").hidden = follow; });
$("#jump").onclick = () => { follow = true; logEl.scrollTop = logEl.scrollHeight; $("#jump").hidden = true; };
$("#lfilter").addEventListener("click", e => {
  const b = e.target.closest("button[data-f]"); if (!b) return;
  $("#lfilter").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
  logEl.classList.toggle("warnonly", b.dataset.f === "warn");
  if (follow) logEl.scrollTop = logEl.scrollHeight;
});
// the footer's newest line, and the log itself: the entries, or the note that stands in for them
let lastLogLine = null;
const drawTicker = () => text($("#ticker-t"), lastLogLine ? `${clock(lastLogLine.t * 1000)}  ${srcTag(lastLogLine.src)}  ${shortLog(lastLogLine.msg)}` : "");
function drawLogNote() {
  const d = document.createElement("div"); d.className = "empty"; d.textContent = BTI18N.t(logNote); logEl.replaceChildren(d);
}
function clearLog(noteKey) {
  logCount = 0; warnCount = 0; logRaw = []; logNote = noteKey; lastLogLine = null;
  drawLogNote(); drawTicker();
  $("#ticker").dataset.lvl = "";
}

/* ---- streamed logs (stream() is topbar.js's; the state stream is the shell's, handed to state() below) ---- */
let lastLog = null, logInstance = null;
const connectLogs = stream(() => "api/logs/stream" + (lastLog === null ? "" :
  `?after=${lastLog}&instance=${encodeURIComponent(logInstance)}`), data => {
  const reset = data.reset || (logInstance !== null && logInstance !== data.instance_id);
  if (reset) {
    clearLog('ui.serverRestarted'); lastLog = null;
  }
  logInstance = data.instance_id;
  if (data.dropped) append([{ t: Date.now() / 1000, src: "srv", lvl: "warn", msg: BTI18N.t('ui.logLinesDropped') }]);
  const fresh = (data.lines || []).filter(line => lastLog === null || line.id > lastLog);
  append(fresh);
  lastLog = data.next;
  if (!logCount && !reset) clearLog('ui.noLogLinesYet');
  if (reset && !fresh.length && !data.dropped) draw();
}, state => { logConn = state; drawLogStatus(); }, apiKey);
const drawLogStatus = () => text($("#log-status"), { connecting: BTI18N.t('ui.connecting'), locked: BTI18N.t('ui.apiKeyRequired'),
  live: BTI18N.t('ui.live'), offline: BTI18N.t('ui.disconnectedRetrying') }[logConn]);

/* ---- pricing dialog ---- */
/* ---- support: the footer heart opens a quiet dialog of links; it never opens by itself ---- */
function openSupport() {
  let d = $("#support-dlg");
  if (!d) {
    d = document.createElement("dialog"); d.id = "support-dlg"; d.className = "price";
    const out = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 3h7v7M13 3 5 11" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const link = (href, name, note) => `<a class="support-link" href="${href}" target="_blank" rel="noopener noreferrer"><b>${name}</b><span data-i18n="${note}"></span>${out}</a>`;
    d.innerHTML = `<form method="dialog"><div class="price-head"><h3 data-i18n="support.title"></h3><p><span data-i18n="support.ledeFree"></span> <span data-i18n="support.ledeSponsorship"></span></p></div><div class="support-links">${link("https://github.com/sponsors/jesdga95", "GitHub Sponsors", "support.monthlyOrOneTime")}${link("https://ko-fi.com/jesdga", "Ko-fi", "support.oneTime")}${link("https://paypal.me/jesdga", "PayPal", "support.oneTime")}</div><p class="support-alt"><span data-i18n="support.altBefore"></span> <a href="https://github.com/jesdga95/basalt/blob/main/docs/community.md" target="_blank" rel="noopener noreferrer" data-i18n="support.altLinkText"></a> <span data-i18n="support.altAfter"></span></p><div class="price-foot"><span class="grow"></span><button type="submit" class="price-ghost" data-i18n="support.close"></button></div></form>`;
    BTI18N.apply(d);
    document.body.append(d);
    d.onclick = e => { if (e.target === d) d.close(); };
  }
  d.showModal();
}
$("#support").onclick = openSupport;

let lastTotals = null;
const priceVal = id => { const v = $(id).value.trim(); return v === "" ? null : Math.max(0, parseFloat(v) || 0); };
// the dialog's live figure: the same formula as serve/totals.py, from the counts and the rates as typed
function pricePreview() {
  const t = lastTotals || {}, inp = priceVal("#p-in") ?? 0, out = priceVal("#p-out") ?? 0;
  const cw = priceVal("#p-cw") ?? inp, ch = priceVal("#p-ch") ?? inp;
  const given = t.prompt || 0, held = Math.min(t.reused || 0, given);
  const cost = ((given - held) * cw + held * ch + (t.written || 0) * out) / 1e6;
  $("#p-cost").textContent = usd(cost);
  for (const id of ["#p-cw", "#p-ch"]) $(id).placeholder = String(inp);
}
function openPricing() {
  let d = $("#pricing-dlg");
  if (!d) {
    d = document.createElement("dialog"); d.id = "pricing-dlg"; d.className = "price";
    const field = (id, label, ph = "") => `<label class="price-f"><span data-i18n="${label}"></span><span class="price-in"><i>$</i>`
      + `<input id="${id}" type="number" inputmode="decimal" step="any" min="0" placeholder="${ph}" autocomplete="off"></span></label>`;
    d.innerHTML = `<form method="dialog" id="p-form"><div class="price-head"><h3 data-i18n="pricing.title"></h3><p data-i18n="pricing.lede"></p></div><div class="price-sum"><div class="cost" id="p-cost">$0</div><div class="meta" id="p-meta"></div></div><div class="price-since" id="p-since"></div><div class="price-grid">${field("p-in", "pricing.input", "0")}${field("p-out", "pricing.output", "0")}${field("p-cw", "pricing.cacheWrite")}${field("p-ch", "pricing.cacheHit")}<div class="price-note" data-i18n="pricing.note"></div></div><div class="price-foot"><button type="button" class="price-reset" id="p-reset" data-i18n="pricing.resetTotals"></button><span class="price-msg" id="p-msg"></span><span class="grow"></span><button type="button" class="price-ghost" id="p-close" data-i18n="pricing.cancel"></button><button type="submit" class="price-save" data-i18n="pricing.save"></button></div></form>`;
    BTI18N.apply(d);
    document.body.append(d);
    $("#p-form").onsubmit = e => { e.preventDefault(); savePricing(); };
    $("#p-close").onclick = () => d.close();
    $("#p-reset").onclick = resetTotals;
    d.addEventListener("input", pricePreview);
    d.onclick = e => { if (e.target === d) d.close(); };
  }
  const t = lastTotals || {}, ci = t.cost_input_per_million || 0;
  $("#p-in").value = ci || "";
  $("#p-out").value = t.cost_output_per_million || "";
  $("#p-cw").value = t.cost_cache_write_per_million != null && t.cost_cache_write_per_million !== ci ? t.cost_cache_write_per_million : "";
  $("#p-ch").value = t.cost_cache_hit_per_million != null && t.cost_cache_hit_per_million !== ci ? t.cost_cache_hit_per_million : "";
  sinceNow = false;
  const reset = $("#p-reset"); resetLabel(reset, 'pricing.resetTotals'); reset.classList.remove("armed");
  priceMsg("");
  drawPricing();
  pricePreview();
  d.showModal();
  $("#p-in").focus();
}
// the summary card's right side, two lines: requests, then tokens in and out, short (2.4M, 1.28B)
const short = v => v >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}K` : String(v);
const priceMeta = t => `<b>${esc(BTI18N.t('pricing.metaRequests', { n: short(t.requests || 0) }))}</b><br><b>${esc(BTI18N.t('pricing.metaPromptOutput', { prompt: short(t.prompt || 0), output: short(t.written || 0) }))}</b>`;
// the dialog's message: { key, params } said in the language shown now, { text } a server's own words, "" nothing
let priceSay = "", priceKind = "", sinceNow = false;
function priceMsg(say, kind = "") {
  priceSay = say; priceKind = kind;
  const m = $("#p-msg");
  m.textContent = !say ? "" : say.key ? BTI18N.t(say.key, say.params) : say.text;
  m.className = "price-msg" + (kind ? " " + kind : "");
}
// what the open dialog shows of the totals and the date: redrawn on a language switch with the rest
function drawPricing() {
  const t = lastTotals || {};
  html($("#p-meta"), priceMeta(t));
  $("#p-since").textContent = sinceNow ? BTI18N.t('ui.countingSinceNow')
    : t.since ? BTI18N.t('pricing.countingSinceLine', { date: new Date(t.since * 1000).toLocaleDateString(BTI18N.tag, { day: "numeric", month: "short", year: "numeric" }) }) : "";
}
const resetLabel = (b, key) => { b.setAttribute("data-i18n", key); BTI18N.apply(b); };
const authHeaders = () => ({ "Content-Type": "application/json", ...(apiKey() ? { Authorization: `Bearer ${apiKey()}` } : {}) });
async function savePricing() {
  const body = { cost_input_per_million: priceVal("#p-in") ?? 0, cost_output_per_million: priceVal("#p-out") ?? 0,
                 cost_cache_write_per_million: priceVal("#p-cw"), cost_cache_hit_per_million: priceVal("#p-ch") };
  try {
    const r = await fetch("api/pricing", { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return priceMsg(d.error?.message ? { text: d.error.message } : { key: 'ui.errorStatus', params: { status: r.status } }, "err");
    $("#pricing-dlg").close();
  } catch (e) { priceMsg({ text: e.message }, "err"); }
}
// two clicks: the first arms it (and says what it does), the second resets
async function resetTotals() {
  const b = $("#p-reset");
  if (!b.classList.contains("armed")) {
    b.classList.add("armed"); resetLabel(b, 'ui.clickAgainToReset');
    priceMsg({ key: 'ui.currentTotalsKeptInPrevJson' });
    clearTimeout(b._t); b._t = setTimeout(() => { b.classList.remove("armed"); resetLabel(b, 'ui.resetTotals'); priceMsg(""); }, 4000);
    return;
  }
  clearTimeout(b._t); b.classList.remove("armed"); resetLabel(b, 'ui.resetTotals');
  try {
    const r = await fetch("api/totals-reset", { method: "POST", headers: authHeaders(), body: "{}" });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return priceMsg(d.error?.message ? { text: d.error.message } : { key: 'ui.errorStatus', params: { status: r.status } }, "err");
    priceMsg({ key: 'ui.totalsReset' }, "ok");
    lastTotals = { ...(lastTotals || {}), requests: 0, prompt: 0, reused: 0, written: 0, since: Date.now() / 1000 };
    sinceNow = true; drawPricing(); pricePreview();
  } catch (e) { priceMsg({ text: e.message }, "err"); }
}

/* ---- a language switch: every string on this view is read from state at draw time, so redraw from it. The static markup was
   re-applied by BTI18N already; what is left is what this file builds: the page, the log, and the two dialogs when they exist ---- */
BTI18N.onChange(() => {
  drawLogStatus();
  // the log lines are rebuilt from their entries (source tags and shortened cache lines are translated); the scroll position stays
  const top = logEl.scrollTop;
  if (logNote) drawLogNote(); else if (logRaw.length) logEl.replaceChildren(...logRaw.map(lineEl));
  if (follow) logEl.scrollTop = logEl.scrollHeight; else logEl.scrollTop = top;
  drawTicker();
  if (active) { drawPanes(); draw(); }
  if ($("#pricing-dlg")) {
    const b = $("#p-reset");
    if (b.classList.contains("armed")) resetLabel(b, 'ui.clickAgainToReset');
    drawPricing(); pricePreview(); priceMsg(priceSay, priceKind);
  }
});

// hiding drops the map's transitions so a background tab cannot pile up unfinished ones; returning snaps to the latest state and re-eases
function onVisibility() {
  if (!active) return;
  if (document.hidden) {
    snapMap();
    if (XA.raf) { cancelAnimationFrame(XA.raf); XA.raf = 0; }
    return;
  }
  snapMap();
  draw();
  if (tab === "logs" && follow) logEl.scrollTop = logEl.scrollHeight;
  if (mapKey) easeMap();
}
/* ---- the shell's three calls ---- */
// shown: draw what the bar already holds and open the log stream (it resumes after the last line it took)
function start() {
  active = true;
  document.addEventListener("keydown", onKey);
  document.addEventListener("visibilitychange", onVisibility);
  M = BTBar.snapshot();
  snapMap();
  drawPanes(); draw();
  if (mapKey) easeMap();
  connectLogs();
}
// hidden: close the stream, stop the frames and the saver; the DOM and the log lines stay as they are
function stop() {
  active = false;
  document.removeEventListener("keydown", onKey);
  document.removeEventListener("visibilitychange", onVisibility);
  snapMap();
  connectLogs.stop();
  if (XA.raf) { cancelAnimationFrame(XA.raf); XA.raf = 0; }
  saver(false);
}
// the shell's state stream, while shown: null when the server is locked or offline
function state(data) { M = data; if (data) draw(); }
// the key was accepted: the log stream starts over with it
function unlocked() { connectLogs(); }
return { start, stop, state, unlocked };
})();
