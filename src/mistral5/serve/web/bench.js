"use strict";
/* Bench: the rig's four fixtures (~/tools/bench.sh) run from the browser against the loaded model, then drawn as the Share card.
   One pass. The order is FIXED: conv, struct, prose,
   prefill. The drafter's proposal width carries state across requests, so a reordered or single-fixture run is not comparable.
   The pure parts (payloads, filler, report math, timings) are exported for node; BTBench.open(rig) is the panel. */

const BENCH_ORDER = ["conv", "struct", "prose", "prefill"];
const BENCH_PROMPTS = {
  conv: "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.",
  struct: 'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].',
  prose: "Write an essay on the Odyssey.",
};
const BENCH_PARAMS = { conv: [1200, 0.6], struct: [8192, 0], prose: [1200, 0.6] };
const BENCH_FILLER_CHARS = 32700;   // ~16.7k Qwen tokens, the size bench.sh reads from /etc/services

const benchPayload = (id, model) => ({ model, messages: [{ role: "user", content: BENCH_PROMPTS[id] }],
  max_tokens: BENCH_PARAMS[id][0], temperature: BENCH_PARAMS[id][1], chat_template_kwargs: { enable_thinking: false } });

/* The prefill filler: bench.sh repeats /etc/services (about 2.4 characters a token, 16.7k tokens for 40k characters), which a browser
   cannot read. This is a seeded stand-in of the same shape (names, port/proto, a short comment), the same text on every machine. */
function benchFiller(chars = BENCH_FILLER_CHARS) {
  let a = 20260910;
  const rnd = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const pick = l => l[Math.floor(rnd() * l.length)];
  const syl = ["ba", "ko", "ne", "tri", "su", "mx", "dh", "ra", "qu", "li", "vo", "ze", "pro", "net", "sync", "dat", "mon", "gw", "ssl", "rpc", "ftp", "smt", "ldap", "ntp", "x11"];
  const words = ["service", "gateway", "remote", "control", "protocol", "server", "agent", "daemon", "transfer", "session", "monitor", "relay", "name", "mail", "port", "bridge", "access", "message", "registry", "channel"];
  let out = "";
  while (out.length < chars) {
    let name = ""; for (let i = 0, n = 3 + Math.floor(rnd() * 3); i < n; i++) name += pick(syl);
    const port = 1 + Math.floor(rnd() * 65535), proto = rnd() < .5 ? "tcp" : "udp";
    out += `${name}\t\t${port}/${proto}\t\t# ${pick(words)}${rnd() < .5 ? " " + pick(words) : ""}\n`;
  }
  return out.slice(0, chars);
}
const benchPrefillPayload = (model, nonce) => ({ model, messages: [{ role: "user",
  content: `Document ${nonce}:\n` + benchFiller() + "\n\nIn one sentence, what is this document?" }],
  max_tokens: 32, temperature: 0, chat_template_kwargs: { enable_thinking: false } });
const benchBody = (id, model, nonce) => id === "prefill" ? benchPrefillPayload(model, nonce) : benchPayload(id, model);

/* bench.sh report(): len is tokens per verify pass (accepted drafts plus the target's own); acceptance alone misleads. Omitted
   without draft counters. */
function benchSpec(n, draftN, accepted) {
  if (!(draftN > 0) || !(n > accepted)) return null;
  return { acc: 100 * accepted / draftN, len: n / (n - accepted) };
}
/* One response's figures. The server's `timings` when it has them; per field, else usage over the wall clock (estimated). */
function benchTimings(resp, wallMs) {
  const t = (resp && resp.timings) || {}, u = (resp && resp.usage) || {}, ok = v => typeof v === "number" && Number.isFinite(v) && v > 0, s = wallMs / 1000;
  let est = false;
  const take = (v, fb) => { if (ok(v)) return v; est = true; return fb; };
  const n = ok(t.predicted_n) ? t.predicted_n : ok(u.completion_tokens) ? u.completion_tokens : 0;
  const promptN = ok(t.prompt_n) ? t.prompt_n : ok(u.prompt_tokens) ? u.prompt_tokens : 0;
  if (!n && !promptN) return null;
  const tps = take(t.predicted_per_second, n && s > 0 ? n / s : 0), promptTps = take(t.prompt_per_second, promptN && s > 0 ? promptN / s : 0);
  const dn = ok(t.draft_n) ? t.draft_n : 0, da = typeof t.draft_n_accepted === "number" ? t.draft_n_accepted : 0;
  return { n, tps, promptN, promptTps, draftN: dn, accepted: da, spec: benchSpec(n, dn, da), est: est || !resp.timings };
}
/* what a fixture keeps: generation rows read decode, prefill reads the prompt rate */
const benchRow = (id, T) => id === "prefill" ? { tps: T.promptTps, n: T.promptN, est: T.est }
  : { tps: T.tps, n: T.n, acc: T.spec ? T.spec.acc : null, len: T.spec ? T.spec.len : null, est: T.est };

if (typeof module !== "undefined") module.exports = { BENCH_ORDER, BENCH_PROMPTS, BENCH_PARAMS, benchPayload, benchFiller, benchPrefillPayload, benchBody, benchSpec, benchTimings, benchRow };

const BTBench = (typeof document === "undefined") ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const KEY = "basalt.bench";
  const ICON_CLOSE = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`;
  let host = null, getRig = null, run = null, returnTo = null, tick = 0;

  const key = () => { if (typeof BTLock !== "undefined" && BTLock) return BTLock.key() || ""; try { return sessionStorage.getItem("basalt.key") || ""; } catch (_) { return ""; } };
  const saved = () => { try { return JSON.parse(sessionStorage.getItem(KEY) || "null"); } catch (_) { return null; } };
  const save = r => { try { sessionStorage.setItem(KEY, JSON.stringify(r)); } catch (_) { /* private mode: the card still shows */ } };
  const fmt = (v, d = 0) => v == null ? "-" : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

  function rowHtml(id) {
    const s = run ? run.rows[id] : { state: "pending" };
    let out;
    if (s.state === "running") out = `<span class="bv">${((performance.now() - s.t0) / 1000).toFixed(1)} s</span>`;
    else if (s.state === "done" && s.r) out = `<span class="bv">${fmt(s.r.tps, id === "prefill" ? 0 : 1)}</span><span class="bu">tok/s</span>`;
    else out = `<span class="bw">${esc(t("bench." + (s.state === "done" ? "done" : s.state)))}</span>`;
    return `<div class="br" data-id="${id}" data-s="${s.state}"><span class="bl">${esc(t("bench." + id))}</span><span class="bo">${out}</span></div>`;
  }
  function panel() {
    const rig = getRig(), r = rig.ready;
    const phase = run && run.active ? t("bench.measuring") : "";
    const act = run && run.active ? `<button type="button" class="btn q" id="bn-cancel">${esc(t("bench.cancel"))}</button>`
      : `<button type="button" class="btn" id="bn-run"${r ? "" : ' aria-disabled="true"'}>${esc(t("bench.run"))}</button>`;
    const msg = run && run.msg ? t(run.msg.key, run.msg.params) : !r ? t("bench.noModel") : run && run.active ? phase : "";
    return `<div class="bnp" role="dialog" aria-modal="true" aria-label="${esc(t("topbar.bench"))}" tabindex="-1">`
      + `<div class="bh"><h2>${esc(t("bench.title"))}</h2><button type="button" class="xb" id="bn-close" aria-label="${esc(t("topbar.close"))}">${ICON_CLOSE}</button></div>`
      + `<dl class="bm"><dt>${esc(t("bench.model"))}</dt><dd>${esc(rig.model || "-")}</dd><dt>${esc(t("bench.gpu"))}</dt><dd>${esc(rig.gpu || "-")}</dd></dl>`
      + `<p class="bi">${esc(t("bench.intro"))}</p><div class="bt">${BENCH_ORDER.map(rowHtml).join("")}</div>`
      + `<div class="bf"><p class="bs" id="bn-msg" role="status">${esc(msg)}</p>${act}</div></div>`;
  }
  function draw() {
    if (!host) return;
    const f = document.activeElement, id = f && host.contains(f) ? f.id : "";
    host.innerHTML = panel();
    host.querySelector("#bn-close").onclick = close;
    const go = host.querySelector("#bn-run"), no = host.querySelector("#bn-cancel");
    if (go) go.onclick = start;
    if (no) no.onclick = cancel;
    const el = id && host.querySelector("#" + id);
    if (el) el.focus(); else if (!f || !host.contains(f)) host.querySelector(".bnp").focus();
  }
  // the running rows' timers only: the panel is not rebuilt, so focus and hover survive
  function tickRows() {
    if (!host || !run) return;
    for (const id of BENCH_ORDER) { const s = run.rows[id]; if (s.state === "running") { const e = host.querySelector(`.br[data-id="${id}"] .bv`); if (e) e.textContent = `${((performance.now() - s.t0) / 1000).toFixed(1)} s`; } }
  }
  function close() {
    if (!host) return;
    cancel(true);
    clearInterval(tick); host.remove(); host = null;
    document.removeEventListener("keydown", onKey, true);
    if (returnTo && document.contains(returnTo)) returnTo.focus();
  }
  function onKey(e) { if (e.key === "Escape" && host) { e.stopPropagation(); close(); } }
  function cancel(quiet) {
    if (!run || !run.active) return;
    run.active = false; run.ctl.abort();
    for (const id of BENCH_ORDER) run.rows[id] = { state: "pending" };
    run.msg = quiet === true ? null : { key: "bench.cancelled" };
    if (quiet !== true) draw();
  }

  async function post(id, model, nonce, ctl) {
    const t0 = performance.now(), k = key();
    const r = await fetch((typeof window !== "undefined" && window.BT_API_ORIGIN || "") + "v1/chat/completions", { method: "POST", signal: ctl.signal,
      headers: { "Content-Type": "application/json", ...(k ? { Authorization: `Bearer ${k}` } : {}) }, body: JSON.stringify(benchBody(id, model, nonce)) });
    const j = await r.json().catch(() => null);
    if (!r.ok || !j) throw new Error(j && j.error && j.error.message || `HTTP ${r.status}`);
    const T = benchTimings(j, performance.now() - t0);
    if (!T) throw new Error("empty response");
    return benchRow(id, T);
  }
  async function start() {
    const rig = getRig();
    if (!rig.ready) return;
    if (rig.busy) { run = { active: false, rows: Object.fromEntries(BENCH_ORDER.map(i => [i, { state: "pending" }])), msg: { key: "bench.waitIdle" } }; draw(); return; }
    const me = run = { active: true, ctl: new AbortController(), msg: "", rows: {} };
    const results = {};
    try {
      for (const id of BENCH_ORDER) me.rows[id] = { state: "pending" };
      for (const id of BENCH_ORDER) {
        me.rows[id] = { state: "running", t0: performance.now() }; draw();
        const r = await post(id, rig.model, Date.now(), me.ctl);
        me.rows[id] = { state: "done", r };
        results[id] = r;
      }
    } catch (e) {
      if (run !== me || !me.active) return;       // cancelled or closed
      me.active = false;
      for (const id of BENCH_ORDER) me.rows[id] = { state: "pending" };
      me.msg = { key: "bench.failed", params: { msg: e.message } };
      draw(); return;
    }
    me.active = false;
    const result = { model: rig.model, gpu: rig.gpu, cpu: rig.cpu, build: rig.build, rows: results, at: Date.now() };
    save(result);
    show(result);
  }
  function show(result) {
    clearInterval(tick); host && host.remove(); host = null;
    document.removeEventListener("keydown", onKey, true);
    BTShare.open({ bench: result, model: result.model, gpu: result.gpu, cpu: result.cpu, build: result.build, again: () => open(getRig, true) });
  }
  function open(rigFn, fresh) {
    close();
    getRig = rigFn;
    const prev = saved();
    if (prev && !fresh) { show(prev); return; }
    returnTo = document.activeElement;
    run = null;
    host = document.createElement("div"); host.className = "scrim";
    document.body.append(host);
    host.addEventListener("mousedown", e => { if (e.target === host) close(); });
    document.addEventListener("keydown", onKey, true);
    draw();
    tick = setInterval(tickRows, 200);
  }
  // a language switch: the panel redraws from its state (rows, message, focus); the result card is share.js's
  BTI18N.onChange(() => draw());
  return { open, close };
})();
