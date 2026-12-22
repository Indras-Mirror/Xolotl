"use strict";
/* The top bar, one copy for the Console and the Requests page: wordmark, the model control, Console / Requests with the count
   of running requests, Share (a menu: Best this session, Bench) and the "..." menu. Both menus are one popover style (.pp).
   The bar reads the state object streamed from api/state/stream: BTBar.follow opens the one stream for the whole shell. Each row of the model menu loads (POST v1/load) or unloads
   (POST v1/unload) its model and puts it to sleep or wakes it (POST sleep / wake naming it); the language list is BTI18N's switcher, and Share opens the best-since-start card or Bench (bench.js, the rig fixtures) over share.js's card. */

/* ---- helpers the console and the bench card both read ---- */
const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+CPU\s+@.*$/i, "").replace(/\s+Processor$/i, "").replace(/\s+/g, " ").trim();

/* ---- prompt reads: a request that read at least MIN_READ new tokens has a read rate worth showing; the headline, the best and
   its fallback all use that rule ---- */
const MIN_READ = 512;
const readOf = x => (x.prompt_tokens || 0) - (x.reused || 0);
const realRead = x => x.prompt_ms > 0 && readOf(x) >= MIN_READ;
const readRate = x => readOf(x) / (x.prompt_ms / 1000);
// the server's best prefill; without one, the fastest real read among the listed requests
function bestRead(best, reqs) {
  if (best.prefill) return best.prefill;
  const top = reqs.filter(realRead).sort((a, b) => readRate(b) - readRate(a))[0];
  return top ? { tok_s: readRate(top), id: top.id, read_tokens: readOf(top), time: top.time, recent: true } : null;
}

/* ---- a streamed endpoint (server-sent state or logs): one connection, retried every 2 s, key in the headers, never in the URL ---- */
function stream(path, receive, status, getKey) {
  let controller = null, retry = null, stopped = false, paused = false;
  function cancel() {
    clearTimeout(retry); retry = null;
    controller?.abort(); controller = null;
  }
  async function connect() {
    cancel();
    if (stopped || paused) return;
    const own = controller = new AbortController(), key = getKey();
    let reader;
    try {
      status("connecting");
      const r = await fetch(path(), { signal: own.signal, cache: "no-store", headers: key ? { Authorization: `Bearer ${key}` } : {} });
      if (own.signal.aborted) return;
      if (r.status === 401) { status("locked"); return; }
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      reader = r.body.getReader();
      const decoder = new TextDecoder(), parse = createLogParser(data => { receive(data); status("live"); });
      while (!own.signal.aborted) {
        const { value, done } = await reader.read();
        if (done) throw new Error("Connection closed");
        if (!own.signal.aborted) parse(decoder.decode(value, { stream: true }));
      }
    } catch (e) {
      if (own.signal.aborted) return;
      status("offline"); retry = setTimeout(connect, 2000);
    } finally {
      if (reader) { try { await reader.cancel(); } catch (_) {} reader.releaseLock(); }
    }
  }
  window.addEventListener("pagehide", () => { stopped = true; cancel(); });
  window.addEventListener("pageshow", () => { if (stopped) { stopped = false; connect(); } });
  // the returned function opens the stream (again); .stop() closes it until the next call
  const open = () => { paused = false; return connect(); };
  open.stop = () => { paused = true; cancel(); };
  return open;
}

const BTBar = (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const isNum = v => typeof v === "number" && Number.isFinite(v);
  const key = () => BTLock.key();
  const ICO = {
    copy: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 5.5V4.5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h1"/><rect x="5.5" y="5.5" width="8" height="8" rx="2"/></svg>`,
    check: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>`,
    sleep: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 8.5h4.5L2 14h4.5M8.5 5H12L8.5 9H12M13 2h2l-2 2.6h2"/></svg>`,
    power: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2v5.5"/><path d="M4.6 4.2a5 5 0 1 0 6.8 0"/></svg>`,
    eye: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="1.5"/><circle cx="8.5" cy="10" r="1.5"/><path d="m4 17 5-4 4 3 3-2.5 4 3.5"/></svg>`,   // the landing page's Images icon
    film: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6" width="13" height="12" rx="1.5"/><path d="m16 10.5 5-3v9l-5-3z"/></svg>`,   // and its Video icon
    globe: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M2 8h12"/><path d="M8 2c1.9 1.8 2.6 3.8 2.6 6S9.9 12.2 8 14c-1.9-1.8-2.6-3.8-2.6-6S6.1 3.8 8 2z"/></svg>`,
    dots: `<svg width="16" height="4" viewBox="0 0 16 4" aria-hidden="true"><circle cx="2" cy="2" r="1.5" fill="currentColor"/><circle cx="8" cy="2" r="1.5" fill="currentColor"/><circle cx="14" cy="2" r="1.5" fill="currentColor"/></svg>`,
  };

  let top = null, page = "console", M = null, locked = false, seen = false, lastName = "", last = "";
  let open = null, copied = false, copiedModel = null, copyTimer = 0, modelCopyTimer = 0;
  // a load or unload in flight: one post per click, the control says so until the models list shows it took (the model loading
  // or loaded, or no longer loaded); a failed post restores the controls and the bar says so
  let pending = null, failed = null;
  const ACT = () => ({ "v1/load": [t("ui.loadingEllipsis"), t("ui.loadFailed")], "v1/unload": [t("ui.unloading"), t("ui.unloadFailed")],
                       "sleep": [t("ui.goingToSleep"), t("ui.sleepFailed")], "wake": [t("ui.wakingUp"), t("ui.wakeFailed")] });

  function control(path, id) {
    if (pending) return;
    const p = pending = { path, id, ok: false };
    render();
    fetch(path, { method: "POST", headers: { "Content-Type": "application/json", ...(key() ? { Authorization: `Bearer ${key()}` } : {}) },
                  body: JSON.stringify({ model: id }) })   // every control names its model
      .then(async r => {
        if (!r.ok) throw new Error(await r.json().then(j => (j.error || {}).message, () => null) || `HTTP ${r.status}`);
        p.ok = true;           // the next reading of the models list settles it
      })
      .catch(e => { if (pending === p) pending = null; failed = { path, message: e.message, until: Date.now() + 8000 }; render(); });
  }
  // whether the models list shows the pending action took; a post that answered ok settles at the next reading anyway
  function settle(models) {
    if (!pending) return;
    const m = models.find(x => x.id === pending.id), v = m ? m.status.value : null;
    const took = pending.path === "v1/unload" ? v !== "loaded" : pending.path === "sleep" ? v === "loaded" && !!m.asleep
      : pending.path === "wake" ? v === "loaded" && !m.asleep : v === "loading" || (v === "loaded" && !m.asleep);
    if (took || pending.ok) pending = null;
  }

  const ICON = {
    zzz: '<svg viewBox="0 0 16 14" aria-hidden="true"><path d="M1 6.5h4.5L1 12h4.5M7.5 3.5H11L7.5 7.5H11M12.6 1h2.4l-2.4 2.8H15"/></svg>',
    ready: "",
  };
  const WORD = () => ({ loaded: t("ui.loaded"), unloaded: t("ui.load"), loading: t("ui.loading"), failed: t("ui.failed"), starting: t("ui.checking") });
  const rowWord = m => m.asleep && m.status.value === "loaded" ? t("ui.asleep") : WORD()[m.status.value] || m.status.value;
  const kt = n => n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : n >= 1024 ? `${Math.round(n / 1024)}k` : String(n);   // a context length: 32768 reads 32k, 1048576 1M

  // whether a model has a request running or waiting: its own counts with several models loaded, else the live figures, which
  // are the one loaded model's
  function rowBusy(m, live) {
    if (typeof m.running === "number") return m.running > 0 || m.queued > 0;
    return m.id === ((M && M.engine) || {}).model && (live.state === "reading" || live.state === "generating" || live.queued > 0);
  }

  // a model row's two icon buttons, each orange (on) while its state holds, its tooltip the action a click takes: power (loaded:
  // Unload, which asks for its check first; else Load) and sleep (asleep: Wake up; else Sleep, off while not loaded). While the
  // model serves, Unload and Sleep are off with the reason; while any load or control is in flight, every icon is off
  function rowView(m, v) {
    const st = m.status.value, loaded = st === "loaded", asleep = loaded && !!m.asleep;
    const pend = pending && pending.id === m.id ? pending.path : null, held = !!v.busy, busy = loaded && rowBusy(m, v.live || {});
    const why = busy ? t("models.requestRunningOrQueued") : "";
    const word = (path, label) => pend === path ? ACT()[path][0] : label;
    const power = loaded ? { act: "unrow", on: true, off: held || busy, title: why || word("v1/unload", t("topbar.unload")) }
      : { act: "rload", on: false, off: held || !(st === "unloaded" || (st === "failed" && !m.status.error)),
          title: st === "loading" ? t("ui.loading") : word("v1/load", t("ui.load")) };
    // a model parked in RAM wakes through a load, which swaps it in beside the others
    const sleep = asleep ? { act: "rwake", on: true, off: held || busy, title: why || (pend === "v1/load" || pend === "wake" ? ACT().wake[0] : t("topbar.wakeModel")) }
      : { act: "rsleep", on: false, off: held || !loaded || busy, title: loaded ? why || word("sleep", t("topbar.sleepModel")) : t("topbar.sleepModel") };
    return { power, sleep };
  }

  /* what the control shows: the model's name and a status word in the same line, in every state */
  function view() {
    if (!M) return { name: lastName, word: locked ? t("ui.locked") : seen ? t("ui.offline") : t("ui.connecting"), s: locked || seen ? "offline" : "idle", off: true, models: [] };
    const live = M.live || {}, eng = M.engine || {}, models = M.models || [];
    const ld = live.state === "loading" ? live.load || {} : null, weights = ld && ld.kind !== "wake";
    const up = M.startup && M.startup.state === "starting" ? M.startup : null;
    const none = models.length > 0 && !models.some(m => (m.status.value === "loaded" && m.parked_mib == null) || m.status.value === "loading");
    const busy = models.some(m => m.status.value === "loading" || m.status.value === "starting") || !!pending;
    const name = (models.find(m => m.status.value === "loading") || {}).id || eng.model || "";
    if (failed && Date.now() > failed.until) failed = null;
    let word = "", s = "", tip = "", icon = "";
    if (failed) { const f = ACT()[failed.path][1]; word = f; s = "offline"; tip = `${f}: ${failed.message}`; }
    else if (pending && pending.path === "v1/load") { word = t("ui.loading"); s = "loading"; }
    else if (up) { word = t("ui.checking"); s = "loading"; tip = t("ui.checkingModelsLine", { checked: up.checked, total: up.total }); }
    else if (weights) { word = isNum(ld.percent) ? `${ld.percent}%` : t("ui.loading"); s = "loading"; }
    else if (ld) { word = t("ui.wakingUp"); s = "loading"; }
    else if (none) { if (models.some(m => m.status.value === "failed")) { word = t("ui.loadFailed"); s = "offline"; } }
    // asleep while no loaded model is awake: with several loaded the shown one may sleep beside another that serves
    else if (live.state === "asleep" && !models.some(m => m.status.value === "loaded" && !m.asleep)) { word = t("ui.asleep"); s = "idle"; icon = "zzz"; }
    else { word = t("topbar.ready"); s = "online"; icon = "ready"; }   // ready: the picker's outline turns green (the word stays as its label)
    const refused = (M.startup && M.startup.failed) || [];
    if (refused.length) tip = refused.map(f => `${f.model}: ${f.error}`).join("\n");
    // two or more loaded (a model parked in RAM is not): the bar counts them instead of naming one
    const n = models.filter(m => m.status.value === "loaded" && m.parked_mib == null).length;
    return { name: none ? "" : n > 1 ? t("topbar.modelsLoaded", { n }) : name, word, s, tip, icon, models, live, busy, none, off: false,
             count: ((live.slots || {}).active) || 0 };
  }

  /* what the Bench panel and card show: the loaded model, the cards, the host and the engine build */
  // the engine build for the card: v0.7.2 · 4503d9a78a (the commit only when the engine knows it)
  const buildOf = e => [e.version ? (/^v/.test(String(e.version)) ? String(e.version) : `v${e.version}`) : "",
                        e.commit && e.commit !== "unknown" ? String(e.commit) : ""].filter(Boolean).join(" \u00b7 ");
  // the Share card's figures: the state's best decode and best prefill since the server started
  function shareData() {
    if (!M || !M.live) return null;
    const best = M.best || {}, dec = best.decode, pre = bestRead(best, M.requests || []);
    if (!(dec && isNum(dec.tok_s)) && !(pre && isNum(pre.tok_s))) return null;
    const r = rig();
    return { model: (M.engine || {}).model || lastName, dec: dec && isNum(dec.tok_s) ? Math.round(dec.tok_s) : null,
             pre: pre && isNum(pre.tok_s) ? Math.round(pre.tok_s) : null, gpu: r.gpu, cpu: r.cpu, build: r.build };
  }
  // ready: a model loaded and awake to run against; busy: a request reading, generating or waiting
  function rig() {
    const st = (M && M.hardware_static) || {}, hw = (M && M.hardware) || {}, live = (M && M.live) || {}, eng = (M && M.engine) || {};
    const gpu = (st.gpus || []).map(g => shortGpu(g.name)).filter(Boolean).join(" + ");
    const ram = isNum(hw.ram_total) && hw.ram_total > 0 ? `${Math.round(hw.ram_total / 1024 ** 3)} GB RAM` : "";
    const cpu = [shortCpu(st.cpu_name), ram].filter(Boolean).join("  /  ");
    const m = M && (M.models || []).find(x => x.status.value === "loaded" && !x.asleep);
    const busy = live.state === "reading" || live.state === "generating" || live.state === "loading" || live.queued > 0 || (((live.slots || {}).active) || 0) > 0;
    return { model: m ? m.id : "", ready: !!m && live.state !== "asleep", busy, gpu, cpu, build: buildOf(eng) };
  }

  /* ---- markup ---- */
  const pp = (cls, body, label, role = "menu") => `<div class="pp${cls}" role="${role}" aria-label="${esc(label)}">${body}</div>`;
  const ib = (id, b, icon) => `<button type="button" class="ib${b.on ? " on" : ""}" data-k="${b.act}:${esc(id)}" data-act="${b.act}" data-id="${esc(id)}"`
    + `${b.off ? ' aria-disabled="true"' : ""} title="${esc(b.title)}" aria-label="${esc(b.title)}">${icon}</button>`;
  function modelPop(v) {
    if (!v.models.length) return "";
    const rows = v.models.map(m => {
      const r = rowView(m, v), tip = m.status.error || rowWord(m);
      // the facts line, short: context, cards, then an icon for each input beyond text;
      // the KV type and slots go in the row's tooltip
      const c = m.xolotl || {}, ins = [...((m.architecture || {}).input_modalities || []), ...(c.video ? ["video"] : [])], f = (val, lab) => `<span><b>${esc(val)}</b>${lab ? ` ${esc(lab)}` : ""}</span>`;
      const facts = [m.context_length ? f(kt(m.context_length), "") : "",
        c.gpus ? f(String(c.gpus), t(c.gpus > 1 ? "topbar.factGpus" : "topbar.factGpu")) : "",
        ins.includes("image") || ins.includes("video") ? `<span class="mo">${ins.includes("image") ? `<i title="${esc(t("topbar.factVision"))}">${ICO.eye}</i>` : ""}${ins.includes("video") ? `<i title="${esc(t("topbar.factVideo"))}">${ICO.film}</i>` : ""}</span>` : ""].filter(Boolean).join("");
      const more = [c.kv ? `${t("topbar.factKv")} ${c.kv}` : "", c.slots ? `${c.slots} ${t("topbar.factSlots")}` : ""].filter(Boolean).join(" · ");
      const cp = copiedModel === m.id;
      // "Copied" lies over the facts line, which keeps its place, so the row does not move
      const done = cp ? `<span class="fx cp">${esc(t("topbar.copied"))}</span>` : "";
      const line = facts ? `<span class="fxw"><span class="fx${cp ? " gone" : ""}">${facts}</span>${done}</span>` : done;
      const power = ib(m.id, r.power, ICO.power);
      return `<div class="mi md" role="group" title="${esc([m.id, tip, more].filter(Boolean).join("\n"))}" aria-label="${esc(`${m.id}, ${tip}`)}">`
        + `<button type="button" class="tx${cp ? " ok" : ""}" data-k="rcopy:${esc(m.id)}" data-act="rcopy" data-id="${esc(m.id)}" title="${esc(t("topbar.copyModelTitle"))}" aria-label="${esc(`${m.id}, ${t("topbar.copyModelTitle")}`)}">`
        + `<span class="nm"><span>${esc(m.id)}</span><i class="ci">${cp ? ICO.check : ICO.copy}</i></span>${line}</button>${power}${ib(m.id, r.sleep, ICO.sleep)}</div>`;
    }).join("");
    return pp(" mdl", rows, t("topbar.models"), "dialog");
  }
  function morePop(v) {
    const langs = Object.keys(BTI18N.names).map(c => `<button type="button" class="mi lng" role="menuitemradio" aria-checked="${c === BTI18N.lang}" data-k="l:${c}" data-lang="${c}">`
      + `<span class="tx">${esc(BTI18N.names[c])}</span>${c === BTI18N.lang ? ICO.check : ""}</button>`).join("");
    return pp(" r", `<div class="lab">${esc(t("topbar.address"))}</div><div class="fld"><span>${esc(location.host)}</span>`
      + `<button type="button" data-k="copy" data-act="copy" class="${copied ? "ok" : ""}" aria-label="${esc(t("topbar.copyAddress"))}" title="${esc(t("topbar.copyAddress"))}">${copied ? ICO.check : ICO.copy}</button></div>`
      + `<div class="hr"></div><div class="lab">${ICO.globe}<span>${esc(t("topbar.language"))}</span></div><div style="height:6px"></div>${langs}`, t("topbar.menu"));
  }
  function sharePop(v) {
    const can = !v.off && !v.none && !!shareData();
    return pp(" r sm", `<button type="button" class="mi" data-k="s:best" data-act="best"${can ? "" : ` disabled title="${esc(t("topbar.shareNeeds"))}"`}><span class="tx">${esc(t("topbar.bestSession"))}</span></button>`
      + `<button type="button" class="mi" data-k="s:bench" data-act="bench"><span class="tx">${esc(t("topbar.bench"))}</span></button>`, t("topbar.share"));
  }
  function markup() {
    if (locked && !M) return `<a class="brand" href="./" data-view="console" data-k="brand"><img src="web/mark.svg" alt=""><span class="wordmark">Xolotl-Ada</span></a><span class="sep"></span><span class="locked">${esc(t("ui.locked"))}</span>`;
    const v = view();
    if (v.name) lastName = v.name;
    const nm = v.name || (v.off ? lastName : "");
    const name = nm ? `<span class="mn${v.off ? " off" : ""}">${esc(nm)}</span>` : v.off ? "" : `<span class="mn off">${esc(t("topbar.selectModel"))}</span>`;
    // asleep reads as an icon, ready as the picker's green outline (the word stays as the label); every other state keeps its word
    const word = v.icon === "ready" ? `<span class="sr">${esc(v.word)}</span>`
      : v.icon ? `<span class="stx ic" data-s="${v.s}" role="img" aria-label="${esc(v.word)}" title="${esc(v.word)}">${ICON[v.icon]}</span>`
      : v.word ? `<span class="stx" data-s="${v.s}">${nm || !v.off ? "· " : ""}${esc(v.word)}</span>` : "";
    const modelBtn = `<button type="button" class="t btn q mdl" data-s="${v.icon || ""}" data-k="model" data-dd="model" aria-haspopup="dialog" aria-expanded="${open === "model"}"${v.off || !v.models.length ? " disabled" : ""}${v.tip ? ` title="${esc(v.tip)}"` : ""}>${name}${word}</button>`;
    const n = !v.off && v.count > 0 ? `<span class="cnt">${v.count}</span>` : "";
    const cur = p => p === page ? ' aria-current="page"' : "";
    return `<a class="brand" href="./" data-view="console" data-k="brand"><img src="web/mark.svg" alt=""><span class="wordmark">Xolotl-Ada</span></a><span class="sep"></span>`
      + `<div class="dd"${open === "model" ? " data-open" : ""}>${modelBtn}${open === "model" ? modelPop(v) : ""}</div><span class="grow"></span>`
      + `<nav class="nav" aria-label="${esc(t("topbar.pages"))}"><a href="./" data-view="console"${cur("console")}>${esc(t("topbar.console"))}</a><a href="api-monitor" data-view="requests"${cur("requests")}>${esc(t("topbar.requests"))}${n}</a>`
      + `<button type="button" class="chatnav" data-act="chat" aria-expanded="${typeof BTChat !== "undefined" && !!BTChat && BTChat.isOpen()}" aria-controls="chat">${esc(t("topbar.chat"))}</button></nav>`
      + `<span class="sep"></span><div class="dd"${open === "share" ? " data-open" : ""}><button type="button" class="btn" data-k="share" data-dd="share" aria-haspopup="menu" aria-expanded="${open === "share"}">${esc(t("topbar.share"))}</button>${open === "share" ? sharePop(v) : ""}</div>`
      + `<div class="dd"${open === "more" ? " data-open" : ""}><button type="button" class="t dots btn q" data-k="more" data-dd="more" aria-haspopup="menu" aria-expanded="${open === "more"}" aria-label="${esc(t("topbar.menu"))}">${ICO.dots}</button>${open === "more" ? morePop(v) : ""}</div>`;
  }

  function render() {
    if (!top) return;
    const h = markup();
    if (h === last) return;
    last = h;
    const was = document.activeElement && top.contains(document.activeElement) ? document.activeElement.dataset.k : null;
    top.innerHTML = h;
    if (was) { const el = top.querySelector(`[data-k="${CSS.escape(was)}"]`); if (el && !el.disabled) el.focus(); }
  }
  function closeAll() { if (open) { open = null; render(); } }

  function copyText(text) {
    return (async () => {
      try { if (navigator.clipboard && isSecureContext) { await navigator.clipboard.writeText(text); return true; } } catch (_) { /* below */ }
      const ta = document.createElement("textarea"); ta.value = text; ta.style.cssText = "position:fixed;opacity:0"; document.body.append(ta); ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
      ta.remove();
      return ok;
    })();
  }

  function onClick(e) {
    const el = e.target.closest("[data-dd],[data-lang],[data-act]");
    if (!el) { if (!e.target.closest(".pp")) closeAll(); return; }
    if (el.getAttribute("aria-disabled") === "true" || el.disabled) return;
    if (el.dataset.dd) { open = open === el.dataset.dd ? null : el.dataset.dd; render(); if (open) { const f = top.querySelector(".pp [aria-checked=true]:not(:disabled), .pp button.mi:not(:disabled), .pp .ib:not([aria-disabled])"); if (f) f.focus(); } return; }
    // a language pick closes the menu like any other pick; the switch then redraws the console in place
    if (el.dataset.lang) { open = null; BTI18N.setLang(el.dataset.lang); render(); return; }
    const a = el.dataset.act, id = el.dataset.id;
    // a row's icon: the menu closes and the post goes (an unload is undone by loading again, so it does not ask)
    if (a === "unrow" || a === "rload" || a === "rsleep" || a === "rwake") {
      const m = M && (M.models || []).find(x => x.id === id);
      open = null; render();
      if (m) control(a === "unrow" ? "v1/unload" : a === "rload" || m.parked_mib != null ? "v1/load" : a === "rsleep" ? "sleep" : "wake", id);
    }
    else if (a === "copy") {
      copyText(location.host).then(ok => { if (!ok) return; copied = true; render(); clearTimeout(copyTimer); copyTimer = setTimeout(() => { copied = false; render(); }, 1500); });
    }
    else if (a === "rcopy") {
      copyText(id).then(ok => { if (!ok) return; copiedModel = id; render(); clearTimeout(modelCopyTimer); modelCopyTimer = setTimeout(() => { copiedModel = null; render(); }, 1500); });
    }
    else if (a === "chat") { open = null; render(); BTChat.toggle(); }
    else if (a === "best") { const d = shareData(); if (d) { open = null; render(); BTShare.open(d); } }
    else if (a === "bench") { open = null; render(); BTBench.open(rig); }
  }
  function onKey(e) {
    if (e.key === "Escape") { if (open) { const k = open; closeAll(); const b = top.querySelector(`[data-dd="${k}"]`); if (b) b.focus(); } return; }
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && open) {
      // the menu's items and the model rows' icons, in order; an icon that can't act keeps its place so its reason is read
      const items = [...top.querySelectorAll(".pp button.mi:not(:disabled), .pp .mi.md button.tx, .pp .ib")], i = items.indexOf(document.activeElement);
      if (!items.length) return;
      e.preventDefault();
      items[(i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
    }
  }

  function init(el, which) {
    top = el; page = which;
    el.addEventListener("click", onClick);
  // the path was taken at dispatch: a click on a row the bar then redrew still counts as inside
    document.addEventListener("click", e => { if (!e.composedPath().includes(top)) closeAll(); });
    document.addEventListener("keydown", onKey);
    render();
  }
  // the state object, as streamed; null when the server is offline or locked
  function update(state, isLocked) {
    M = state; locked = !!isLocked; seen = true;
    if (M) settle(M.models || []);
    render();
  }
  // the page the bar marks as current (the shell calls it on every switch)
  function setPage(which) { if (which === page) return; page = which; render(); }
  // a language switch: the bar redraws from its state (an open menu in place, the focused item keeping focus)
  BTI18N.onChange(() => { last = ""; render(); });
  // the one state stream for every view: the bar takes each state, then onState(data) hands it to the view on screen (null when
  // the server is locked or offline). Opens it; the returned function opens it again, e.g. once a key is accepted.
  function follow(onState) {
    const connect = stream(() => "api/state/stream", data => { BTLock.hide(); update(data); if (onState) onState(data); },
      s => { if (s === "locked" || s === "offline") { if (s === "locked") BTLock.show(!!key()); else BTLock.hide(); update(null, s === "locked"); if (onState) onState(null); } }, key);
    connect();
    return connect;
  }
  // the model the chat talks to: the one loaded and awake, else the engine's current
  function model() {
    if (!M) return "";
    const m = (M.models || []).find(x => x.status.value === "loaded" && !x.asleep);
    return m ? m.id : (M.engine || {}).model || "";
  }
  return { init, update, setPage, rig, follow, control, model, snapshot: () => M, copy: copyText, refresh: () => render(), settle, rowView, state: () => ({ pending, failed: failed && { ...failed, text: `${ACT()[failed.path][1]}: ${failed.message}` } }) };
})();
