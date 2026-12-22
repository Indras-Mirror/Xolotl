"use strict";
/* The Console's Slots and Requests pane builders: they turn the server's numbers into markup. Loaded after console-kit.js. */
const BTConsolePanes = (() => {
const { $, clamp, num, fmt, p2, clock, gib, esc, html, kt, lim, tick, API, tail, stats, busyStats, nice, lines, poly, baseLine, spark, big, dur, cached } = BTConsoleKit;
/* ---- Slots: 1 slot is one card across the panel, 2 side by side, 4 a 2x2 grid; past 4, two columns of compact rows ---- */
const link = g => num(g.pcie_gen_max ?? g.pcie_gen) ? `Gen${g.pcie_gen_max ?? g.pcie_gen}${num(g.pcie_width) ? ` x${g.pcie_width}` : ""}` : "";
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const kc = n => n >= 1e6 ? `${n / 1048576 >= 10 ? Math.round(n / 1048576) : +(n / 1048576).toFixed(1)}M` : kt(n).replace("k", "K");
const kn = n => n >= 1e6 ? kc(n) : kt(n);   // a slot's context: 262k, 1M from a million up
const pctOf = (a, b) => b ? Math.round(a / b * 100) : 0;
const slotWord = s => !s.is_processing ? BTI18N.t('slots.idle') : s.state === "prefill" ? BTI18N.t('slots.reading') : BTI18N.t('slots.decoding');

const accept = s => s.drafts_offered > 20 ? Math.round(s.drafts_accepted / s.drafts_offered * 100) : null;
const prefixHit = s => num(s.reused) && s.prompt_tokens > 0 ? Math.round(s.reused / s.prompt_tokens * 100) : null;
const drafts = s => num(s.drafts_offered) || num(s.draft_len);     // a model with no drafting has no figures to show
// a slot's requests; a request the server did not place in a slot ran in the only one
const mine = (reqs, s) => reqs.filter(r => r.slot === s.id || (r.slot == null && s.id === 0));
function slotRows(rows, series, all = rows) {
  if (all === rows && rows.length > 4) {   // past 4 slots, two columns of compact rows
    const h = Math.ceil(rows.length / 2);
    return `<div class="sl2">${slotRows(rows.slice(0, h), series, all)}${slotRows(rows.slice(h), series, all)}</div>`;
  }
  const dense = all.length > 4, max = nice(Math.max(20, ...rows.flatMap(s => series[s.id].filter(num))));
  let h = `<div class="sl${dense ? " dense" : ""}"><div class="rw h"><span style="grid-column:1" title="${esc(BTI18N.t('slots.idleFiguresTitle'))}">${esc(BTI18N.t('slots.slot'))}</span><span class="e" style="grid-column:2">${esc(BTI18N.t('slots.tokS'))}</span><span class="sk" style="grid-column:3">${esc(BTI18N.t('slots.last60s'))}</span><span class="e" style="grid-column:4">${esc(BTI18N.t('slots.outputTok'))}</span><span class="e cx" style="grid-column:5">${esc(BTI18N.t('slots.context'))}</span><span class="e" style="grid-column:6" title="${esc(BTI18N.t('ui.draftAcceptanceNote'))}">${esc(BTI18N.t('slots.accept'))}</span></div>`;
  rows.forEach(s => {
    const a = series[s.id], st = busyStats(a), api = API[s.api] || s.api || "", acc = accept(s), hit = prefixHit(s);
    const pre = s.state === "prefill", run = s.is_processing;
    const rate = !run ? "-" : pre ? (num(s.prefill_done) && s.prompt_tokens ? `${Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100))}%` : "…") : fmt(s.tok_s);
    h += `<div class="rw${run ? "" : " idle"}"><span class="p nm" style="grid-column:1" title="${esc(BTI18N.t('slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}">${esc(BTI18N.t('slots.slotNamed', { n: s.id + 1 }))}${dense ? `<span class="u"> · </span><span class="${run ? "api hot" : "api"}">${esc(api)}</span>` : ""}</span>`
      + `<span class="p rate e" style="grid-column:2">${rate}</span>${spark(a, max)}`
      + `<span class="p e" style="grid-column:4">${run ? `${fmt(s.generated)}${num(s.max_tokens) ? `<span class="u">/${lim(s.max_tokens)}</span>${bar(s.generated / s.max_tokens)}` : ""}` : "-"}</span>`
      + `<span class="p e cx" style="grid-column:5">${kn(s.ctx_used || 0)}<span class="u">/${kn(s.n_ctx || 0)}</span>${bar(s.n_ctx ? s.ctx_used / s.n_ctx : 0)}</span>`
      + `<span class="p e" style="grid-column:6">${acc != null ? `${acc}<span class="u">%</span>` : "-"}</span>`
      + (dense ? "" : `<span class="s" style="grid-column:1">${run ? esc(api) : esc(BTI18N.t('slots.idle'))}</span>`
        + `<span class="s e" style="grid-column:2">${pre ? esc(BTI18N.t('slots.read')) : st ? esc(BTI18N.t('slots.avgRate', { n: Math.round(st.avg) })) : ""}</span>`
        + `<span class="s e" style="grid-column:4">${num(s.ttft_s) ? esc(BTI18N.t('slots.ttft', { n: s.ttft_s.toFixed(1) })) : ""}</span>`
        + `<span class="s e cx" style="grid-column:5">${hit != null ? esc(BTI18N.t('slots.hitPct', { pct: hit })) : ""}</span>`
        + `<span class="s e" style="grid-column:6">${num(s.draft_len) ? esc(BTI18N.t('slots.draftLen', { n: s.draft_len.toFixed(1) })) : ""}</span>`) + `</div>`;
  });
  return h + `</div>`;
}
const seg = parts => `<div class="sbar">${parts.map(p => `<i style="width:${(clamp(p[1], 0, 1) * 100).toFixed(2)}%;background:${p[0]}"></i>`).join("")}</div>`;
const ep = p => String(p || "-").replace("/v1/", "").replace("chat/completions", "chat");
const kv = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
const kvs = rows => `<dl class="kv sm">${rows.filter(Boolean).map(r => kv(r[0], r[1])).join("")}</dl>`;
// each section: heading, the headline figure, its graphic right under it, then the rows that detail it. A row whose field the
// server does not send yet (PENDING) is left out
// an idle slot keeps its context and drafting counts but no request figures; those come from its last request
function settled(s, last) {
  if (s.is_processing || !last) return s;
  return { ...s, prompt_tokens: last.prompt_tokens, reused: last.reused, generated: last.output_tokens, ttft_s: last.ttft_s,
           draft_len: s.draft_len ?? last.draft_len, drafts_offered: s.drafts_offered ?? last.drafts_offered,
           drafts_accepted: s.drafts_accepted ?? last.drafts_accepted };
}
function slotParts(s) {
  const prompt = s.prompt_tokens || 0, cachedTok = clamp(s.reused || 0, 0, prompt), read = prompt - cachedTok, gen = s.generated || 0;
  const n = s.n_ctx || 1, used = s.ctx_used || 0, known = cachedTok + read + gen, k = known > 0 ? Math.min(1, used / known) : 0;
  return { n, used, cached: cachedTok * k, read: read * k, gen: gen * k, other: Math.max(0, used - known * k) };
}
function slotSections(slot, series, reqs, size) {
  const last = mine(reqs, slot)[0] || null, s = settled(slot, last);
  const run = s.is_processing, st = busyStats(series), acc = accept(s), now = Date.now() / 1000;
  const C = slotParts(s), hit = s.hit;
  const started = s.started, path = s.path, readMs = run ? s.prompt_ms : last ? last.prompt_ms : null;
  const pct = v => `${(v * 100).toFixed(1)}%`, per = v => num(v) ? `${big(v)} <span class="u">/ s</span>` : "-";
  const rate = run ? s.tok_s : last && num(last.decode_tok_s) ? last.decode_tok_s : st ? st.avg : null;
  const head = (h, fig) => `<h4>${h}</h4><div class="big">${fig}</div>`;
  const where = run ? path : last ? last.path : null, reading = run && s.state === "prefill";
  const prompt = s.prompt_tokens;
  // a slot reading its prompt shows how much it has read; a decoding one its rate
  const fig = reading ? `${num(s.prefill_done) && s.prompt_tokens ? Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100)) + "%" : "-"}<small>${esc(BTI18N.t('slots.readSmall'))}</small>`
    : `${num(rate) ? fmt(rate, 1) : "-"}<small>tok/s</small>`;
  const request = `<section><h4>${run ? esc(BTI18N.t('slots.currentRequest')) : esc(BTI18N.t('slots.lastRequest'))}</h4><div class="xl${run ? " hot" : ""}">${fig}</div>`
    + kvs([[esc(BTI18N.t('slots.output')), run && num(s.max_tokens) ? `${fmt(s.generated)} <span class="u">/ ${lim(s.max_tokens)}</span>` : run ? fmt(s.generated) : last ? `${fmt(last.output_tokens)} <span class="u">tok</span>` : "-"],
      [esc(BTI18N.t('slots.prompt')), num(prompt) && prompt > 0 ? `${fmt(prompt)} <span class="u">tok</span>` : "-"],
      ["TTFT", num(s.ttft_s) ? esc(BTI18N.t('ui.seconds', { n: s.ttft_s.toFixed(1) })) : "-"],
      run ? (num(started) ? [esc(BTI18N.t('slots.elapsed')), esc(dur((now - started) * 1000))] : null) : [esc(BTI18N.t('slots.duration')), last && num(last.duration_s) ? esc(BTI18N.t('ui.seconds', { n: last.duration_s.toFixed(1) })) : "-"]])
    + `</section>`;
  const context = `<section>${head(esc(BTI18N.t('slots.context')), `<b>${kc(C.used)}</b><span class="u"> / ${kc(C.n)} · ${pctOf(C.used, C.n)}%</span>`)}`
    + `<div class="vis">${seg([["var(--fg-2)", C.cached / C.n], ["var(--fg-3)", (C.read + C.other) / C.n], ["var(--accent)", C.gen / C.n]])}</div>`
    + kvs([[esc(BTI18N.t('slots.cacheHit')), prefixHit(s) != null ? `${prefixHit(s)}%` : "-"],
      [esc(BTI18N.t('slots.cachedPrefix')), kc(Math.round(C.cached))], [esc(BTI18N.t('slots.promptRead')), kc(Math.round(C.read + C.other))],
      num(readMs) ? [esc(BTI18N.t('slots.readTime')), esc(BTI18N.t('ui.seconds', { n: (readMs / 1000).toFixed(2) }))] : null]) + `</section>`;
  const pos = s.accept_pos || [];
  const drafting = !drafts(s) ? "" : `<section>${head(esc(BTI18N.t('slots.drafting')), `<b>${acc != null ? `${acc}%` : "-"}</b><span class="u"> ${esc(BTI18N.t('slots.accepted'))}</span>`)}`
    + `<div class="vis grow">${pos.length ? `<div class="pos" title="${esc(BTI18N.t('slots.acceptanceTitle', { n: pos.length }))}">${pos.map((p, i) => `<i style="height:${(p * 100).toFixed(0)}%" title="${esc(BTI18N.t('slots.positionTitle', { n: i + 1, pct: Math.round(p * 100) }))}"></i>`).join("")}</div>` : ""}</div>`
    + kvs([[esc(BTI18N.t('slots.avgWindow')), num(s.draft_len) ? s.draft_len.toFixed(1) : "-"], [esc(BTI18N.t('slots.drafts')), num(s.drafts_offered) ? `${fmt(s.drafts_accepted)} <span class="u">/ ${fmt(s.drafts_offered)}</span>` : "-"],
      [esc(BTI18N.t('slots.tokensStep')), num(s.draft_len) && acc != null ? (1 + s.draft_len * acc / 100).toFixed(2) : "-"], [esc(BTI18N.t('slots.rejected')), num(s.drafts_offered) ? fmt(s.drafts_offered - s.drafts_accepted) : "-"]]) + `</section>`;
  const tiers = hit ? [["var(--t-vram)", hit.vram], ["var(--t-peer)", hit.peer || 0], ["var(--t-cpu)", hit.cpu]] : null;
  const experts = !hit ? "" : `<section>${head(esc(BTI18N.t('slots.expertLookups')), `<b>${pct(hit.vram)}</b><span class="u"> ${esc(BTI18N.t('slots.inVram'))}</span>`)}`
    + `<div class="vis grow">${size === "quarter" ? seg(tiers) : cellBlock(tiers)}</div>`
    + kvs([hit.peer != null ? [esc(BTI18N.t('slots.peerCard')), pct(hit.peer)] : null, [esc(BTI18N.t('slots.lookups')), per(hit.lookups_s)],
      hit.peer != null ? [esc(BTI18N.t('slots.overPcie')), per(hit.peer_s)] : null, [esc(BTI18N.t('slots.fromRam')), per(hit.ram_s)]]) + `</section>`;
  const H = mine(reqs, s).slice(0, 6);
  const history = `<section><h4>${esc(BTI18N.t('slots.recent'))}</h4>${H.length ? `<table class="mini"><thead><tr><th>${esc(BTI18N.t('slots.thTime'))}</th><th>${esc(BTI18N.t('slots.thEndpoint'))}</th><th class="r">${esc(BTI18N.t('slots.thOut'))}</th><th class="r">${esc(BTI18N.t('slots.tokS'))}</th></tr></thead><tbody>${H.map(r => `<tr><td>${clock(r.time * 1000)}</td><td class="dim">${esc(ep(r.path))}</td><td class="r">${fmt(r.output_tokens)}</td><td class="r">${num(r.decode_tok_s) ? r.decode_tok_s.toFixed(1) : "-"}</td></tr>`).join("")}</tbody></table>` : `<div class="dim">${esc(BTI18N.t('slots.noneYet'))}</div>`}</section>`;
  return { request, context, drafting, experts, history, where };
}
// a small block of hex cells in the tier colours, echoing the hero map: 60 cells, one per 1/60 of this slot's lookups
function cellBlock(parts) {
  const C = 15, R = 4, n = C * R, tot = parts.reduce((a, p) => a + p[1], 0) || 1;
  const k = parts.map(p => Math.round(p[1] / tot * n)); k[0] += n - k.reduce((a, b) => a + b, 0);
  const col = []; parts.forEach((p, i) => { for (let j = 0; j < k[i]; j++) col.push(p[0]); });
  const w = 10, h = w * 1.1547, sx = w + 1.6, sy = h * .75 + 1.4;
  let g = "";
  for (let r = 0, i = 0; r < R; r++) for (let c = 0; c < C; c++, i++) {
    const cx = w / 2 + c * sx + (r % 2 ? sx / 2 : 0), cy = h / 2 + r * sy;
    g += `<polygon points="${[0, 1, 2, 3, 4, 5].map(q => { const a = Math.PI / 3 * q - Math.PI / 2; return `${(cx + Math.cos(a) * h / 2).toFixed(1)},${(cy + Math.sin(a) * h / 2).toFixed(1)}`; }).join(" ")}" fill="${col[i]}"/>`;
  }
  return `<svg class="cb" viewBox="0 0 ${(C * sx + sx / 2).toFixed(1)} ${((R - 1) * sy + h).toFixed(1)}" preserveAspectRatio="xMinYMax meet" aria-hidden="true">${g}</svg>`;
}
// the one chart that spans a card: the slot's decode rate over 60 s; tokens accepted per window as faint ticks under it (PENDING)
function slotStrip(s, series, max) {
  const A = tail(s.accept_hist || []).map(v => v > 0 ? v : null), amax = Math.max(1, ...A.filter(num));
  const y = v => 100 - 6 - Math.min(v, max) / max * 90;
  const ticks = A.map((v, i) => v == null ? "" : `<line x1="${(i / (A.length - 1) * 100).toFixed(2)}" x2="${(i / (A.length - 1) * 100).toFixed(2)}" y1="100" y2="${(100 - v / amax * 22).toFixed(1)}" stroke="var(--basalt-500)" stroke-width="1" vector-effect="non-scaling-stroke"/>`).join("");
  const run = s.is_processing, line = lines(series, y).map(p => poly(p, `stroke="${run ? "var(--accent)" : "var(--fg-3)"}" stroke-width="1.4"`)).join("");
  const a = stats(A);
  return `<div class="strip"><div class="sh"><span>${esc(BTI18N.t('slots.decodeLast60Max', { max: tick(max) }))}</span><span>${a ? esc(BTI18N.t('slots.avgTokWindow', { avg: a.avg.toFixed(2) })) : ""}</span></div>`
    + `<div class="sc"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${baseLine}${ticks}${line}</svg></div></div>`;
}
function slotCard(s, series, reqs, max, size, want) {
  const run = s.is_processing, X = slotSections(s, series, reqs, size), gap = "<section></section>";
  // "Slot 1 · OpenAI · chat", the API name in orange while the slot runs, then the request's endpoint; the state word is the tooltip
  const head = `<header title="${esc(BTI18N.t('slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}"><b>${esc(BTI18N.t('slots.slotNamed', { n: s.id + 1 }))}</b><span class="sep">·</span><span class="${run ? "hot" : ""}">${esc(API[s.api] || s.api || slotWord(s))}</span>`
    + `${X.where ? `<span class="sep">·</span><span>${esc(ep(X.where))}</span>` : ""}</header>`;
  // a section another slot shows and this one lacks keeps its column, empty, so the cards line up
  const body = X.request + X.context + (want.draft ? X.drafting || gap : "") + (want.hit ? X.experts || gap : "") + (size === "full" ? X.history : "");
  return `<article class="scard ${size}${run ? "" : " idle"}">${head}<div class="secs" style="--secs:${want.cols}">${body}</div>${size === "quarter" ? "" : slotStrip(s, series, max)}</article>`;
}
// no slot is up (no model, a load, sleep): the cards' layout, quiet
function slotsDown(total) {
  const n = Math.min(Math.max(1, total), 4), size = n === 1 ? "full" : n === 2 ? "half" : "quarter";
  const card = k => `<article class="scard ${size} idle"><header><b>${esc(BTI18N.t('slots.slotNamed', { n: k + 1 }))}</b></header><div class="secs" style="--secs:repeat(2, minmax(0, 1fr))">`
    + `<section><h4>${esc(BTI18N.t('slots.lastRequest'))}</h4><div class="xl">-<small>tok/s</small></div></section>`
    + `<section><h4>${esc(BTI18N.t('slots.context'))}</h4><div class="big"><b>-</b></div><div class="vis">${seg([])}</div></section></div></article>`;
  return `<div class="sdown"><div class="scards n${n}">${Array.from({ length: n }, (_, k) => card(k)).join("")}</div></div>`;
}
// with many slots only the busy ones and those that ran in the last 60 s are listed, the rest being idle capacity
function drawSlots(all, allSeries, reqs, total) {
  const slots = all.filter((s, k) => total <= 4 || s.is_processing || allSeries[k].some(x => x > 0)), series = [];
  all.forEach((s, k) => { series[s.id] = allSeries[k]; });
  const n = slots.length;
  if (!all.length) return html($("#p-slots"), slotsDown(total));
  if (!n) return html($("#p-slots"), `<div class="sidle"><b>${esc(BTI18N.t('slots.noSlotsInUse'))}</b><span> ${esc(BTI18N.t('slots.slotsAvailable', { total }))}</span></div>`);
  if (n > 4) return html($("#p-slots"), slotRows(slots, series));
  // the strips' axis covers each card's number too, so an idle strip's axis is not under it
  const shown = slots.map(s => s.is_processing ? s.tok_s : (mine(reqs, s)[0] || {}).decode_tok_s).filter(num);
  const max = nice(Math.max(20, ...shown, ...series.flatMap(a => a.filter(num)))), size = n === 1 ? "full" : n === 2 ? "half" : "quarter";
  // one column per section any slot shows
  const draft = slots.some(drafts), hit = slots.some(s => s.hit != null);
  const want = { draft, hit, cols: `repeat(${2 + draft + hit}, minmax(0, 1fr))${size === "full" ? " minmax(0, 1.3fr)" : ""}` };
  html($("#p-slots"), `<div class="scards n${n}">${slots.map(s => slotCard(s, series[s.id], reqs, max, size, want)).join("")}</div>`);
}

/* ---- Requests: queue and history | tokens per request | last and best, cache | totals ---- */
// with several models loaded, live.models holds each one's own run and the table names each row's model
function requestsPane(live, reqs, multi) {
  const rows = [], many = Array.isArray(live.models), busy = x => x.state === "reading" || x.state === "generating";
  const running = x => ({ t: Date.now() / 1000 - (x.elapsed_s || 0), id: BTI18N.t('requests.running'), model: x.model, path: "", out: x.generated, tps: x.tok_s, dur: x.elapsed_s, live: true });
  if (many) live.models.filter(busy).forEach(x => rows.push(running(x)));
  else if (!multi && busy(live)) rows.push(running(live));
  reqs.forEach(r => rows.push({ t: r.time, id: r.id, model: r.model, slot: r.slot, path: r.path, out: r.output_tokens, tps: r.decode_tok_s, dur: r.duration_s, finish: r.finish, r }));
  if (!rows.length) return `<div class="qnone">${esc(BTI18N.t('requests.noRequestsYet'))}</div>`;
  // a finished request keeps what its slot card showed: prompt and cache, prefill rate, TTFT, drafting and expert lookups;
  // the drafting and experts columns appear only when some request has them
  const draft = reqs.some(drafts), hit = reqs.some(r => num(r.hit_rate));
  // counts in the table read short: 16.7k, 1.2k, 167k, 1.2M (the exact count is in the cell's title)
  const kn = n => { const t = n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e5 ? `${Math.round(n / 1e3)}k` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(Math.round(n));
                    return n >= 1e3 ? `<span title="${fmt(n)}">${t}</span>` : t; };
  const th = (k, r) => `<th${r ? ` class="r"` : ""}>${esc(BTI18N.t(k))}</th>`, td = v => `<td class="r">${v}</td>`;
  // prefill is the rate the hero's "last read" uses, so a follow-up that read only a few tokens past its cache shows none
  const before = r => !r ? td("-") + td("-") + td("-") + td("-")
    : td(num(r.prompt_tokens) && r.prompt_tokens > 0 ? kn(r.prompt_tokens) : "-") + td(prefixHit(r) != null ? `${prefixHit(r)}%` : "-")
      + td(realRead(r) ? kn(readRate(r)) : "-") + td(num(r.ttft_s) ? esc(BTI18N.t('ui.seconds', { n: r.ttft_s.toFixed(1) })) : "-");
  const after = r => (draft ? td(r && accept(r) != null ? `${accept(r)}%` : "-") : "") + (hit ? td(r && num(r.hit_rate) ? `${(r.hit_rate * 100).toFixed(1)}%` : "-") : "");
  return `<table><thead><tr><th>${esc(BTI18N.t('requests.thTime'))}</th><th>${esc(BTI18N.t('requests.thId'))}</th>${many ? `<th>${esc(BTI18N.t('requests.thModel'))}</th>` : ""}${multi ? `<th>${esc(BTI18N.t('requests.thSlot'))}</th>` : ""}<th>${esc(BTI18N.t('requests.thEndpoint'))}</th><th class="r">${esc(BTI18N.t('requests.thDuration'))}</th>`
    + th('requests.thPrompt', 1) + th('requests.thCache', 1) + th('requests.thPrefill', 1) + th('requests.thTtft', 1)
    + `<th class="r">${esc(BTI18N.t('requests.thOutput'))}</th><th class="r">${esc(BTI18N.t('requests.thRate'))}</th>`
    + (draft ? th('requests.thDraft', 1) : "") + (hit ? th('requests.thExperts', 1) : "") + `</tr></thead><tbody>`
    + rows.map(r => {
      // a request that did not simply stop is marked on its id, with the reason
      const odd = r.finish && r.finish !== "stop" ? (r.finish === "error" ? "err" : "warn") : "";
      return `<tr${r.live ? ` class="live"` : ""}><td>${clock(r.t * 1000)}</td><td class="${odd}">${esc(r.id)}${odd ? ` · ${esc(r.finish)}` : ""}</td>`
        + (many ? `<td class="dim">${esc(r.model || "-")}</td>` : "")
        + (multi ? `<td class="dim">${num(r.slot) ? esc(BTI18N.t('requests.slotLabel', { n: r.slot + 1 })) : "-"}</td>` : "")
        + `<td>${r.live ? "-" : esc(ep(r.path))}</td><td class="r">${num(r.dur) ? esc(BTI18N.t('ui.seconds', { n: r.dur.toFixed(1) })) : "-"}</td>${before(r.r)}<td class="r">${num(r.out) ? kn(r.out) : "-"}</td><td class="r">${num(r.tps) ? r.tps.toFixed(1) : "-"}</td>${after(r.r)}</tr>`;
    }).join("") + `</tbody></table>`;
}
const mss = s => `${Math.floor(s / 60)}:${p2(Math.floor(s % 60))}`;
function queuePane(live) {
  const q = live.queue || [], n = live.queued || 0;
  if (!n && !q.length) return `<div class="qnone">${esc(BTI18N.t('requests.queueEmpty'))}</div>`;
  const toks = q.reduce((t, r) => t + (num(r.prompt_tokens) ? r.prompt_tokens : 0), 0);
  return `<div class="qsum"><span>${esc(BTI18N.t('requests.promptWaiting', { n: fmt(Math.max(n, q.length)) }))}</span><span>${esc(BTI18N.t('requests.tokToRead', { n: fmt(toks) }))}</span></div>`
    + `<table><thead><tr><th>${esc(BTI18N.t('requests.thApi'))}</th><th class="r">${esc(BTI18N.t('requests.thPromptTok'))}</th><th class="r">${esc(BTI18N.t('requests.thWaiting'))}</th></tr></thead><tbody>`
    + q.map(r => `<tr><td>${esc(API[r.api] || r.api || "-")}</td><td class="r">${num(r.prompt_tokens) ? fmt(r.prompt_tokens) : "-"}</td><td class="r">${mss(r.waited_s || 0)}</td></tr>`).join("")
    + `</tbody></table>`;
}
// stacked columns, one per recent request, oldest first: prompt read (the uncached part) / generated, scaled to the largest
function ctxHistory(reqs) {
  const h = reqs.slice(0, 24).reverse().map(r => ({ p: (r.prompt_tokens || 0) - clamp(r.reused || 0, 0, r.prompt_tokens || 0), g: r.output_tokens || 0 }));
  if (!h.length) return `<h3>${esc(BTI18N.t('requests.tokensPerRequest'))}</h3><div class="qnone">${esc(BTI18N.t('requests.noRequestsYet'))}</div>`;
  const W = 480, H = 100, step = W / h.length, bw = step * .62;
  const top = nice(Math.max(1, ...h.map(r => r.p + r.g)) / 1.15);
  let g = "";
  h.forEach((r, i) => {
    let y = H; const x = i * step + (step - bw) / 2;
    [["p", "rgba(154, 164, 173, .5)"], ["g", "var(--accent)"]].forEach(([k, col]) => {
      const hh = r[k] / top * H; y -= hh;
      g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${hh.toFixed(1)}" fill="${col}"/>`;
    });
  });
  return `<div class="cx-hist"><h3>${esc(BTI18N.t('requests.tokensPerRequest'))}<span>${esc(BTI18N.t('requests.lastN', { n: h.length }))}</span></h3>`
    + `<div class="lg"><span style="--c:rgba(154,164,173,.6)">${esc(BTI18N.t('requests.legendPromptRead'))}</span><span style="--c:var(--accent)">${esc(BTI18N.t('requests.legendGenerated'))}</span></div><div class="cx-chart">`
    + `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(BTI18N.t('requests.tokensPerRequest'))}">`
    + `<line x1="0" x2="${W}" y1="${H}" y2="${H}" stroke="var(--line)"/><line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="var(--line-soft)" stroke-dasharray="2 4"/>${g}</svg>`
    + `<span class="tk" style="top:0">${kc(top)}</span><span class="tk" style="top:50%">${kc(top / 2)}</span><span class="tk" style="top:100%">0</span>`
    + `<div class="xl"><span>${esc(BTI18N.t('requests.oldest'))}</span><span>${esc(BTI18N.t('requests.latest'))}</span></div></div></div>`;
}
function lastList(reqs, best) {
  const r = reqs[0], bd = best.decode, bp = bestRead(best, reqs);
  return `<h3>${esc(BTI18N.t('requests.lastRequest'))}</h3><dl class="kv">`
    + kv(esc(BTI18N.t('requests.prompt')), r && num(r.prompt_tokens) ? num(r.prompt_ms) ? esc(BTI18N.t('requests.promptTokensTimed', { tokens: fmt(r.prompt_tokens), seconds: (r.prompt_ms / 1000).toFixed(2) })) : esc(BTI18N.t('requests.promptTokensPlain', { tokens: fmt(r.prompt_tokens) })) : "-")
    + kv(esc(BTI18N.t('requests.prefixCacheHit')), r && r.prompt_tokens > 0 && num(r.reused) ? `${Math.round(r.reused / r.prompt_tokens * 100)}%` : "-")
    + kv(esc(BTI18N.t('requests.decode')), r && num(r.decode_tok_s) ? `${r.decode_tok_s.toFixed(1)} tok/s` : "-") + `</dl>`
    + `<h3>${esc(BTI18N.t('requests.bestSinceStarted'))}</h3><dl class="kv">`
    + (bd ? `<div title="${esc(BTI18N.t('requests.bestDecodeTitle', { id: bd.id, tokens: fmt(bd.output_tokens), time: clock(bd.time * 1000) }))}"><dt>${esc(BTI18N.t('requests.decode'))}</dt><dd>${fmt(bd.tok_s, 1)} tok/s</dd></div>` : kv(BTI18N.t('requests.decode'), "-"))
    + (bp ? `<div title="${esc(BTI18N.t('requests.bestPrefillTitle', { id: bp.id, tokens: fmt(bp.read_tokens), time: clock(bp.time * 1000) }) + (bp.recent ? `, ${esc(BTI18N.t('requests.fastestRecent'))}` : ""))}"><dt>${esc(BTI18N.t('requests.prefill'))}</dt><dd>${fmt(bp.tok_s)} tok/s</dd></div>` : kv(BTI18N.t('requests.prefill'), "-")) + `</dl>`;
}
function cacheList(conv, live) {
  const up = !["unloaded", "asleep", "loading"].includes(live.state) && conv, refused = up && num(conv.refused) && conv.refused > 0;
  if (!cached(conv, live) && !refused) return "";
  return `<h3>${esc(BTI18N.t('requests.conversationCache'))}</h3><dl class="kv">${cached(conv, live) ? kv(esc(BTI18N.t('requests.cached')), esc(BTI18N.t('requests.chatCachedLine', { n: conv.parked, gib: gib(conv.bytes) }))) : ""}`
    + (num(conv.evictions) && cached(conv, live) ? kv(esc(BTI18N.t('requests.evictedToMakeRoom')), fmt(conv.evictions)) : "")
    + (refused ? kv(esc(BTI18N.t('requests.parkingRefused')), fmt(conv.refused)) : "")
    + (num(conv.restored) && cached(conv, live) ? kv(esc(BTI18N.t('requests.lastRestore')), num(conv.restored_ms) ? esc(BTI18N.t('requests.restoredTimed', { tokens: fmt(conv.restored), ms: Math.round(conv.restored_ms) })) : esc(BTI18N.t('requests.restoredPlain', { tokens: fmt(conv.restored) }))) : "") + `</dl>`;
}
function drawReq(live, reqs, total) {
  html($("#p-req"), `<div class="rq"><div class="rq-main"><h3>${esc(BTI18N.t('requests.queue'))}</h3>${queuePane(live)}<h3>${esc(BTI18N.t('requests.recentRequests'))}</h3>${requestsPane(live, reqs, total > 1)}</div></div>`);
}
return { link, bar, kv, drawSlots, ctxHistory, lastList, cacheList, drawReq };
})();
