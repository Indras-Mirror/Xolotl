"use strict";
/* The chat drawer: a test bench for the loaded model, one conversation streamed from POST v1/chat/completions.
   It opens from the right under the top bar, over the page. Messages, the two settings and the open state live in
   sessionStorage so a reload keeps them. Model text is rendered by marked with raw HTML
   escaped (see CHAT_MD). */

const CHAT_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const chatEsc = s => String(s ?? "").replace(/[&<>"']/g, c => CHAT_ESC[c]);

/* ---- the renderer: text in, escaped markup out ---- */
const CHAT_COPY = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 5.5V4.5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h1"/><rect x="5.5" y="5.5" width="8" height="8" rx="2"/></svg>`;
// Markdown goes through marked (serve/web/marked.js, MIT, vendored as published). Raw HTML in the model's text is shown
// as text, links open only http(s), images show their alt text, headings of any level draw as one bold line.
const CHAT_MD = (() => {
  const { Marked } = typeof marked !== "undefined" ? marked : require("./marked.js");
  const md = new Marked({ gfm: true, breaks: true, async: false });
  md.use({ renderer: {
    html: tok => chatEsc(tok.text),
    image: tok => chatEsc(tok.text || ""),
    heading(tok) { return `<p class="hd"><strong>${this.parser.parseInline(tok.tokens)}</strong></p>`; },
    link(tok) {
      const text = this.parser.parseInline(tok.tokens);
      return /^https?:\/\//i.test(tok.href) ? `<a href="${chatEsc(tok.href)}" target="_blank" rel="noopener noreferrer">${text}</a>` : text;
    },
    code(tok) {
      const lang = (tok.lang || "").split(/\s/)[0];
      return `<div class="cc"><div class="cch"><span>${chatEsc(lang)}</span><button type="button" data-copy aria-label="${chatEsc(md.copyLabel)}" title="${chatEsc(md.copyLabel)}">${CHAT_COPY}</button></div><pre><code>${chatEsc(tok.text)}</code></pre></div>`;
    },
    table(tok) { return `<div class="tw">${this.constructor.prototype.table.call(this, tok)}</div>`; },
  } });
  return md;
})();
function chatRender(src, copyLabel = "Copy code") {
  CHAT_MD.copyLabel = copyLabel;
  return CHAT_MD.parse(String(src ?? "").replace(/\r\n?/g, "\n"));
}
// a reply's thinking and its answer: the stream's reasoning_content, else a leading <think> block in the text
function chatSplit(m) {
  let think = m.reasoning || "", body = m.content || "", closed = true;
  const open = /^\s*<think>/.exec(body);
  if (open && !think) {
    const end = body.indexOf("</think>");
    closed = end >= 0;
    think = body.slice(open[0].length, closed ? end : body.length).trim();
    body = closed ? body.slice(end + 8).replace(/^\s+/, "") : "";
  } else if (think) closed = !!body;
  return { think, body, closed };
}
// the SSE reader: feed text, get each data payload; "[DONE]" is reported as null
function chatFrames(onData) {
  let buf = "";
  return chunk => {
    buf += chunk;
    let i;
    while ((i = buf.search(/\r?\n\r?\n/)) >= 0) {
      const frame = buf.slice(0, i); buf = buf.slice(i).replace(/^\r?\n\r?\n/, "");
      const data = frame.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).replace(/^ /, "")).join("\n");
      if (data) onData(data === "[DONE]" ? null : JSON.parse(data));
    }
  };
}
/* ---- Salty: a short system prompt and three read-only tools the model calls. live_state is built here from the console's
   state object (the snapshot below, every configured model's status and rate) plus what the server was started with from
   /api/salty/config (the --config file and the command line); search_docs and read_doc ask /api/docs/search and
   /api/docs/read. With Salty off a request carries no system message and no tools. ---- */
const chatOk = v => typeof v === "number" && Number.isFinite(v);
const chatPos = v => chatOk(v) && v > 0;
const chatTxt = v => typeof v === "string" && v.trim() !== "" && v !== "undefined" && v !== "null" ? v.trim() : "";
// a configured model's status as one word or phrase: loading, loaded, asleep, parked in RAM, unloaded, starting, failed
function chatStatus(m) {
  const s = (m && m.status) || {}, val = chatTxt(s.value);
  if (val !== "loading" && chatOk(m.parked_mib)) return `parked in RAM${chatPos(m.parked_mib) ? ` (${(m.parked_mib / 1024).toFixed(1)} GiB)` : ""}`;
  if (val === "loaded" && m.asleep === true) return "asleep";
  if (val === "failed") return `failed${chatTxt(s.error) ? ` (${chatClip(s.error, 160)})` : ""}`;
  return val || "unknown";
}
// a finished request in short: tokens out and rate, prompt and cache hit
function chatReq(r) {
  const p = [chatPos(r.output_tokens) && `${r.output_tokens} tokens out${chatPos(r.decode_tok_s) ? ` at ${r.decode_tok_s.toFixed(1)} tok/s` : ""}`,
    chatPos(r.prompt_tokens) && `prompt ${r.prompt_tokens} tokens${chatOk(r.reused) ? ` (${Math.round(r.reused / r.prompt_tokens * 100)}% cached)` : ""}`].filter(Boolean);
  return p.join(", ");
}
// the figures of the console's state object (and the saved Bench result) that the snapshot may name; a field that is not
// there is left out. `chat`: the model the chat talks to
function chatSnapshotInput(M, benchRaw, time, chat) {
  const v = { time: chatTxt(time), chat: chatTxt(chat) };
  if (!M || typeof M !== "object") return v;
  const eng = M.engine || {}, live = M.live || {}, best = M.best || {}, hw = M.hardware || {}, st = M.hardware_static || {};
  const reqs = Array.isArray(M.requests) ? M.requests : [], r = reqs[0];
  v.version = chatTxt(String(eng.version ?? "")); v.commit = eng.commit === "unknown" ? "" : chatTxt(String(eng.commit ?? ""));
  v.model = chatTxt(eng.model); v.quant = chatTxt(eng.quant);
  const names = (st.gpus || []).map(g => chatTxt(g && g.name).replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, ""));
  const mib = b => chatOk(b) ? b / 1048576 : null;
  v.gpus = (hw.gpus || []).map((g, i) => ({ name: names[i] || "", index: chatOk(g.index) ? g.index : null, usedMib: mib(g.mem_used), totalMib: mib(g.mem_total),
    expertsMib: g.vram_parts ? mib(g.vram_parts.experts) : null, kvMib: g.vram_parts ? mib(g.vram_parts.kv) : null }));
  if (!v.gpus.length) v.gpus = names.filter(Boolean).map(name => ({ name }));
  v.cards = typeof eng.cards === "string" && eng.cards ? eng.cards.split(";").length : null;
  v.ctx = chatPos(eng.max_context) ? eng.max_context : null;
  const sl = live.slots || {};
  v.slotsTotal = chatPos(sl.total) ? sl.total : null;
  v.slotsBusy = Array.isArray(M.slots) ? M.slots.filter(x => x && x.is_processing).length : chatOk(sl.active) ? sl.active : null;
  // several loaded: live.tok_s is the sum over them; each one's own run is in live.models, its requests in loaded_requests
  const runs = Array.isArray(live.models) ? live.models.filter(x => x && chatTxt(x.model)) : null;
  const own = runs && runs.find(x => x.model === v.model);
  v.several = !!runs;
  v.combined = runs && chatPos(live.tok_s) ? live.tok_s : null;
  const shownRate = runs ? own && own.tok_s : live.tok_s;
  const real = x => x && x.prompt_ms > 0 && (x.prompt_tokens || 0) - (x.reused || 0) >= 512;
  const rate = x => ((x.prompt_tokens || 0) - (x.reused || 0)) / (x.prompt_ms / 1000);
  v.decode = chatPos(shownRate) ? shownRate : r && chatPos(r.decode_tok_s) ? r.decode_tok_s : null;
  v.decodeBest = best.decode && chatPos(best.decode.tok_s) ? best.decode.tok_s : null;
  const rp = reqs.find(real);
  v.prefill = chatPos(live.prefill_tok_s_mean) && (own || live).state === "reading" ? live.prefill_tok_s_mean : rp ? rate(rp) : null;
  const top = reqs.filter(real).sort((a, b) => rate(b) - rate(a))[0];
  v.prefillBest = best.prefill && chatPos(best.prefill.tok_s) ? best.prefill.tok_s : top ? rate(top) : null;
  if (r && chatPos(r.prompt_tokens)) v.lastPrompt = { tokens: r.prompt_tokens, cachedPct: chatOk(r.reused) ? Math.round(r.reused / r.prompt_tokens * 100) : null };
  // every configured model: its status, cards, context, slots and its own rate
  const recent = runs && Array.isArray(M.loaded_requests) ? M.loaded_requests : [];
  v.models = (Array.isArray(M.models) ? M.models : []).filter(m => m && chatTxt(m.id)).map(m => {
    const c = m.xolotl || {}, run = runs && runs.find(x => x.model === m.id);
    return { id: m.id, status: chatStatus(m), state: run && (run.state === "reading" || run.state === "generating") ? run.state : "",
      gpuIds: Array.isArray(c.gpu_ids) ? c.gpu_ids.filter(chatOk) : [], ctx: chatPos(m.context_length) ? m.context_length : null,
      slots: chatPos(c.slots) ? c.slots : null, running: chatOk(m.running) ? m.running : null, queued: chatOk(m.queued) ? m.queued : null,
      rate: run && chatPos(run.tok_s) ? run.tok_s : null };
  });
  // several loaded: the newest requests of all of them, two at most of each model
  const seen = {};
  v.recent = recent.filter(x => x && chatTxt(x.model) && (seen[x.model] = (seen[x.model] || 0) + 1) <= 2)
    .map(x => chatReq(x) && `${x.model}: ${chatReq(x)}`).filter(Boolean);
  // expert tiers of the last request, as the console's legend reckons them
  const resident = !eng.spill && chatPos(eng.expert_slots) && chatPos(eng.expert_total) && eng.expert_slots >= eng.expert_total;
  const peer = r && chatOk(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && chatOk(r.hit_rate) ? r.hit_rate : null;
  if (hit != null && !(M.experts_map && M.experts_map.kind === "weights")) {
    const ssd = eng.spill && r && chatOk(r.ssd_share) ? r.ssd_share : 0;
    v.tiers = { vram: hit * (1 - (peer || 0)) * 100, peer: peer == null ? null : peer * 100, cpu: Math.max(0, (1 - hit) * (1 - (peer || 0)) - ssd) * 100, ssd: eng.spill ? ssd * 100 : null };
  }
  if (benchRaw) {
    try {
      const b = typeof benchRaw === "string" ? JSON.parse(benchRaw) : benchRaw;
      if (b && typeof b === "object" && b.rows && typeof b.rows === "object") v.bench = b;
    } catch (_) { /* a damaged copy is left out */ }
  }
  return v;
}
function chatSnapshot(v) {
  v = v || {};
  const n = (x, d = 0) => x.toFixed(d), gib = mib => `${(mib / 1024).toFixed(1)}`;
  const L = [`Live server state${chatTxt(v.time) ? ` (as of ${chatTxt(v.time)})` : ""}`];
  const ver = [chatTxt(v.version) && (/^v/.test(v.version) ? v.version : `v${v.version}`), chatTxt(v.commit) && `commit ${v.commit}`].filter(Boolean).join(", ");
  if (ver) L.push(`Xolotl: ${ver}`);
  const gpus = Array.isArray(v.gpus) ? v.gpus : [];
  const gp = gpus.map(g => {
    const nm = `${chatOk(g && g.index) ? `GPU ${g.index} ` : ""}${chatTxt(g && g.name) || "GPU"}`;
    const split = [chatOk(g && g.expertsMib) && `experts ${gib(g.expertsMib)}`, chatOk(g && g.kvMib) && `KV cache ${gib(g.kvMib)}`].filter(Boolean).join(", ");
    return chatPos(g && g.totalMib) && chatOk(g.usedMib) ? `${nm} (${gib(g.usedMib)} of ${gib(g.totalMib)} GiB VRAM used${split ? `, of which ${split} GiB` : ""})` : chatTxt(g && g.name) ? nm : "";
  }).filter(Boolean);
  if (gp.length) L.push(`GPUs (${gp.length}): ${gp.join("; ")}`);
  const peer = v.tiers && chatPos(v.tiers.peer);
  if (gp.length > 1) L.push(peer ? "More than one card: a peer card served expert lookups in the last request" : chatPos(v.cards) ? `More than one card visible, ${v.cards} in use by the engine` : "");
  if (chatTxt(v.chat)) L.push(`The chat talks to: ${v.chat}`);
  // one line per configured model; with one loaded, the loaded one is described below and the others listed here
  const models = Array.isArray(v.models) ? v.models : [];
  const line = m => {
    const name = gpus.length > 1 ? id => { const g = gpus.find(x => x && x.index === id); return g && chatTxt(g.name) ? ` ${g.name}` : ""; } : () => "";
    const p = [m.status, chatTxt(m.state), m.gpuIds && m.gpuIds.length ? `${m.gpuIds.length > 1 ? "GPUs" : "GPU"} ${m.gpuIds.map(id => `${id}${name(id)}`).join(" + ")}` : "",
      chatPos(m.ctx) && `context ${m.ctx}`,
      (chatPos(m.slots) || chatOk(m.running)) && [chatPos(m.slots) && `${m.slots} slot${m.slots === 1 ? "" : "s"}`, chatOk(m.running) && `${m.running} running, ${chatOk(m.queued) ? m.queued : 0} queued`].filter(Boolean).join(": "),
      chatPos(m.rate) && `decode ${n(m.rate, 1)} tok/s`].filter(Boolean);
    return `- ${m.id}: ${p.join(", ")}`;
  };
  const listed = v.several ? models : models.filter(m => m.id !== v.model);
  if (listed.length) L.push(v.several ? `Models (${models.length} configured):` : "Other configured models:", ...listed.map(line));
  if (v.several) L.push(chatPos(v.combined) ? `Combined decode of all loaded models: ${n(v.combined, 1)} tok/s` : "");
  const mdl = chatTxt(v.model) && `${v.model}${chatTxt(v.quant) ? ` (${v.quant})` : ""}`;
  if (mdl) L.push(v.several ? `Details of the model the console shows, ${mdl}:` : `Loaded model: ${mdl}`);
  const ctx = [chatPos(v.ctx) && `context ${v.ctx} tokens`, chatPos(v.slotsTotal) && `${v.slotsTotal} slot${v.slotsTotal === 1 ? "" : "s"}${chatOk(v.slotsBusy) ? ` (${v.slotsBusy} busy)` : ""}`].filter(Boolean);
  if (ctx.length) L.push(`Context and slots: ${ctx.join(", ")}`);
  const rates = (lab, now, best, d) => {
    const p = [chatPos(now) && `recent ${n(now, d)} tok/s`, chatPos(best) && `best ${n(best, d)} tok/s`].filter(Boolean);
    if (p.length) L.push(`${lab}: ${p.join(", ")}`);
  };
  rates("Decode", v.decode, v.decodeBest, 1);
  rates("Prefill", v.prefill, v.prefillBest, 0);
  const lp = v.lastPrompt;
  if (lp && chatPos(lp.tokens)) L.push(`Last prompt: ${lp.tokens} tokens${chatOk(lp.cachedPct) ? `, ${lp.cachedPct}% cached` : ""}`);
  const t = v.tiers;
  if (t) {
    const p = [chatOk(t.vram) && `VRAM ${n(t.vram)}%`, chatOk(t.peer) && `peer card ${n(t.peer)}%`, chatOk(t.cpu) && `CPU/RAM ${n(t.cpu)}%`, chatPos(t.ssd) && `SSD ${n(t.ssd)}%`].filter(Boolean);
    if (p.length) L.push(`Expert lookups of the last request: ${p.join(", ")}`);
  }
  if (v.several && Array.isArray(v.recent) && v.recent.length) L.push("Recent requests of the loaded models, newest first:", ...v.recent.map(x => `- ${x}`));
  const b = v.bench && v.bench.rows;
  if (b && typeof b === "object") {
    const nm = { conv: "conv", struct: "struct", prose: "prose", prefill: "prefill" };
    const p = Object.keys(nm).filter(k => b[k] && chatPos(b[k].tps)).map(k => `${nm[k]} ${n(b[k].tps, k === "prefill" ? 0 : 1)} tok/s`);
    if (p.length) L.push(`Last Bench (thinking off${chatTxt(v.bench.model) ? `, ${v.bench.model}` : ""}): ${p.join(", ")}`);
  }
  return L.filter(Boolean).join("\n");
}
const SALTY_PROMPT = [
  "You are Salty, the assistant built into Xolotl's web console. Xolotl is an LLM inference server.",
  "Be friendly and a little playful, without emoji.",
  "Use your tools. Call live_state before answering anything about this server, its model or its speed. Call search_docs and read_doc before explaining a feature or suggesting configuration, and do not answer those from memory.",
  "Suggest config changes as a JSON snippet of the model entry, using only keys you saw in the docs or in the server's config file and command line, which live_state shows.",
  "If the tools do not show it, say you do not know.",
  "For questions about yourself, the chat, the Benchmark or the Requests page, read console.md.",
  "You get at most 6 rounds of tool calls per question. Plan them: call several tools in one round when you can. When the budget runs out you will be told, and then you answer from what you have.",
  "Keep answers short."].join("\n\n");
const SALTY_TOOLS = [
  { type: "function", function: { name: "live_state", description: "The live state of this server: version, GPUs and VRAM, every configured model with its status, cards, slots, own decode speed and recent requests, the combined decode speed, the model the chat talks to, the shown model's context, slots, decode and prefill speed, last prompt and expert tier shares, the last Benchmark, and the whole config file and command line the server was started with.", parameters: { type: "object", properties: {} } } },
  { type: "function", function: { name: "search_docs", description: "Search Xolotl's documentation. Returns the top sections as path#heading with a short snippet.", parameters: { type: "object", properties: { query: { type: "string", description: "Words to search for" } }, required: ["query"] } } },
  { type: "function", function: { name: "read_doc", description: "Read one documentation page, or only the section under a heading.", parameters: { type: "object", properties: { path: { type: "string", description: "Page path relative to docs/, for example configuration/gpus.md" }, section: { type: "string", description: "Heading text of one section" } }, required: ["path"] } } }];
const SALTY_MAX_ROUNDS = 6;
// sent as the last message of the request after the final tool round, which offers no tools: the model answers from what it has
const SALTY_LAST_ROUND = "Tool budget used up. Answer the question now from the tool results above, without calling any tools. If something is still unknown, say so.";
// what the request offers: nothing with Salty off
const chatTools = on => on ? SALTY_TOOLS : undefined;
// the conversation as sent. Off: user and assistant text only, so no tool call or result is ever orphaned. On: the one system
// message, then every turn in OpenAI format; a call without all its results (a stopped round) is sent as plain text.
function chatMessages(msgs, on) {
  const out = on ? [{ role: "system", content: SALTY_PROMPT }] : [];
  let allowedToolIds = null;
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m.role === "user") {
      allowedToolIds = null;
      out.push({ role: "user", content: m.content });
    } else if (m.role === "assistant") {
      const calls = Array.isArray(m.tool_calls) ? m.tool_calls : [];
      const got = new Set(); for (let j = i + 1; j < msgs.length && msgs[j].role === "tool"; j++) got.add(msgs[j].tool_call_id);
      if (on && calls.length && calls.every(c => got.has(c.id))) {
        out.push({ role: "assistant", content: m.content || "", tool_calls: calls.map(c => ({ id: c.id, type: "function", function: { name: c.function.name, arguments: c.function.arguments } })) });
        allowedToolIds = new Set(calls.map(c => c.id));
      } else {
        allowedToolIds = null;
        if (calls.length && !m.content) continue;
        out.push({ role: "assistant", content: m.content || "" });
      }
    } else if (m.role === "tool") {
      if (on && allowedToolIds && allowedToolIds.has(m.tool_call_id)) {
        out.push({ role: "tool", tool_call_id: m.tool_call_id, content: m.content });
        allowedToolIds.delete(m.tool_call_id);
      }
    } else {
      allowedToolIds = null;
    }
  }
  return out;
}
// streamed tool_calls arrive in pieces, keyed by index: the id and name once, the arguments in fragments
function chatToolDeltas(acc, parts) {
  for (const p of parts || []) {
    const i = Number.isInteger(p.index) ? p.index : 0, e = acc[i] || (acc[i] = { id: "", type: "function", function: { name: "", arguments: "" } }), fn = p.function || {};
    if (p.id) e.id = p.id;
    if (fn.name && !e.function.name) e.function.name = fn.name;
    if (fn.arguments) e.function.arguments += fn.arguments;
  }
  return acc;
}
const chatCalls = acc => acc.filter(Boolean).map((c, i) => ({ ...c, id: c.id || `call_${i}` }));
// the tool loop: one streamed response per round; while it ends in tool_calls, run them and ask again, at most `max` rounds
async function chatRun({ msgs, on, stream, exec, max = SALTY_MAX_ROUNDS, capText, failText, change }) {
  for (let round = 0; ; round++) {
    const m = { role: "assistant", content: "", reasoning: "", stats: null };
    msgs.push(m);
    let res;
    const last = on && round >= max, sent = chatMessages(msgs.slice(0, -1), on);
    if (last) sent.push({ role: "system", content: SALTY_LAST_ROUND });
    try { res = await stream(m, sent, last); }
    catch (e) {
      if (e && e.name === "AbortError") m.stopped = true; else m.error = failText ? failText(e) : String(e && e.message || e);
      return "stopped";
    }
    const calls = on && res && res.finish === "tool_calls" ? res.calls || [] : [];
    if (!calls.length) return "done";
    if (last) { m.error = capText; return "capped"; }        // offered no tools and still called one
    m.tool_calls = calls;
    for (let i = 0; i < calls.length; i++) {
      let content;
      try { content = await exec(calls[i]); }
      catch (e) {
        if (!e || e.name !== "AbortError") content = `Error: ${e && e.message || e}`;
        else { for (const c of calls.slice(i)) msgs.push({ role: "tool", tool_call_id: c.id, content: "Stopped." }); m.stopped = true; return "stopped"; }
      }
      msgs.push({ role: "tool", tool_call_id: calls[i].id, content: String(content ?? "") });
      if (change) change();
    }
  }
}
// the tool results, as text for the model
// `cfg`: /api/salty/config's answer (the config file as written and the command line, no secrets), or { error }
function chatLiveState(snapshot, cfg) {
  cfg = cfg || {};
  const word = w => /[\s"']/.test(w) ? JSON.stringify(w) : w;
  const cli = Array.isArray(cfg.command_line) ? `Command line: ${cfg.command_line.length ? cfg.command_line.map(w => word(String(w))).join(" ") : "(no flags)"}` : "";
  const c = cfg.config && typeof cfg.config === "object" ? `Config file${chatTxt(cfg.config_path) ? ` ${cfg.config_path}` : ""}, as written:\n${JSON.stringify(cfg.config)}`
    : cli ? "Started without a config file." : `Server settings: not available (${chatTxt(cfg.error) || "unknown"})`;
  return [snapshot, c, cli].filter(Boolean).join("\n\n");
}
const chatSearchText = r => (r && r.results && r.results.length) ? r.results.map(x => `${x.path}#${x.heading}\n${x.snippet}`).join("\n\n") : "No matching documentation sections.";
const chatToolArgs = c => { try { const a = JSON.parse(c.function.arguments || "{}"); return a && typeof a === "object" ? a : {}; } catch (_) { return null; } };
const chatClip = (s, n) => { s = String(s ?? ""); return s.length > n ? `${s.slice(0, n)}...` : s; };
const chatTokens = text => Math.ceil(String(text || "").length / 4);
if (typeof module !== "undefined") module.exports = { chatEsc, chatRender, chatSplit, chatFrames, chatSnapshotInput, chatSnapshot, chatMessages, chatTokens, chatTools, chatToolDeltas, chatCalls, chatRun,
  chatLiveState, chatSearchText, chatToolArgs, chatClip, SALTY_PROMPT, SALTY_TOOLS, SALTY_MAX_ROUNDS, SALTY_LAST_ROUND };

const BTChat = typeof document === "undefined" ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const KEY = "xolotl.chat";
  const get = k => { try { return sessionStorage.getItem(k); } catch (_) { return null; } };
  const put = (k, v) => { try { sessionStorage.setItem(k, v); } catch (_) { /* private mode */ } };
  let S = { msgs: [], think: true, ctx: false, open: false, draft: "" };
  try { Object.assign(S, JSON.parse(get(KEY) || "{}")); } catch (_) { /* a damaged copy starts fresh */ }
  if (!Array.isArray(S.msgs)) S.msgs = [];
  S.ctx = S.ctx === true;
  S.open = false;                                 // a load or refresh never opens the drawer
  const save = () => put(KEY, JSON.stringify(S));
  let root, log, ta, ctl = null, streaming = false, streamingSalty = false;
  let sending = "";       // the model a reply under way goes to: every round of it names this one, whatever loads meanwhile
  let picking = false;    // the header's model menu is open
  // with several loaded, the models the chat can talk to: every loaded one, asleep included (a request wakes it), none parked in RAM
  const choices = () => { const M = BTBar.snapshot(); return M ? (M.models || []).filter(m => m.status.value === "loaded" && m.parked_mib == null) : []; };
  // the model the chat sends to: the one picked while it stays loaded, else the first loaded and awake
  const target = () => (S.pick && choices().some(m => m.id === S.pick) ? S.pick : BTBar.model());
  const CHECK = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>`;
  // the top bar's sleep icon, lit as on its model rows: an asleep model's mark (the row's label says it)
  const ZZZ = `<svg class="ic zz" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 8.5h4.5L2 14h4.5M8.5 5H12L8.5 9H12M13 2h2l-2 2.6h2"/></svg>`;

  const num = (v, d) => BTI18N.num(v, d);
  function statLine(s) {
    if (!s) return "";
    const p = [];
    if (s.tokens != null) p.push(t("chat.statTokens", { n: num(s.tokens, 0) }));
    if (s.rate != null) p.push(t("chat.statRate", { n: num(s.rate, 1) }));
    if (s.ttft != null) p.push(t("chat.statTtft", { n: num(Math.round(s.ttft), 0) }));
    return p.join(" · ");
  }
  const TOOL_VIEW = 2000;
  // tool calls drawn like an agent harness: an icon per tool, the verb, its argument, a short outcome; a thread line joins a run
  const TICON = {
    work: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2l6 3-6 3-6-3z"/><path d="M2 8l6 3 6-3"/><path d="M2 11l6 3 6-3"/></svg>',
    think: '<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5a3 3 0 1 0-6 .1 4 4 0 0 0-2.5 5.8 4 4 0 0 0 .5 6.6A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 6 .1 4 4 0 0 1 2.5 5.8 4 4 0 0 1-.5 6.6A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/></svg>',
    live_state: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 8h2.5l1.5-4 3 8 1.5-4H14"/></svg>',
    search_docs: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.25"/><path d="M10.2 10.2L13.5 13.5"/></svg>',
    read_doc: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2h5.5L12 4.5V14H4z"/><path d="M9.5 2v2.5H12M6 8h4M6 10.5h4"/></svg>',
    other: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M5.5 4L2 8l3.5 4M10.5 4L14 8l-3.5 4"/></svg>'
  };
  function toolParts(c) {
    const a = chatToolArgs(c) || {}, n = c.function.name;
    if (n === "live_state") return { verb: t("chat.tvState"), arg: "" };
    if (n === "search_docs") return { verb: t("chat.tvSearch"), arg: String(a.query ?? "") };
    if (n === "read_doc") return { verb: t("chat.tvRead"), arg: `docs/${a.path ?? ""}` + (a.section ? ` · ${a.section}` : "") };
    return { verb: n, arg: "" };
  }
  function toolOutcome(c, res) {
    if (!res) return { cls: "run", text: t("chat.tsRunning") };
    const x = String(res.content || "");
    if (/^(Error|Stopped)/.test(x)) return { cls: "bad", text: t(/^Stopped/.test(x) ? "chat.stopped" : "chat.tsError") };
    return null;
  }
  function toolHtml(c, i, res, ri) {
    const open = res && res.open, p = toolParts(c), o = toolOutcome(c, res);
    return `<div class="tc${open ? " open" : ""}"><button type="button" class="tch" data-tl="${ri}" aria-expanded="${!!open}"${res ? "" : " disabled"}>`
      + `<span class="ti">${TICON[c.function.name] || TICON.other}</span><span class="tv">${chatEsc(p.verb)}</span>`
      + (p.arg ? `<span class="ta">${chatEsc(p.arg)}</span>` : "") + (o ? (o.cls === "run" ? HEXRUN() : `<span class="to ${o.cls}">${chatEsc(o.text)}</span>`) : "") + `</button>`
      + (open ? `<pre class="tr">${chatEsc(chatClip(res.content, TOOL_VIEW))}</pre>` : "") + `</div>`;
  }
  // a turn is the run of assistant and tool messages between two user messages, drawn as one assistant bubble
  // three small hexagons in a wave: the one progress mark for a live step (the word stays for screen readers)
  const HEXRUN = () => `<span class="hx" role="img" aria-label="${chatEsc(t("chat.tsRunning"))}">`
    + `<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M5 .8l3.6 2.1v4.2L5 9.2 1.4 7.1V2.9z"/></svg>`.repeat(3) + `</span>`;
  const turnCache = new WeakMap();
  const localeSig = () => `${BTI18N.lang || ""}\0${BTI18N.tag || ""}\0${t("chat.copyCode")}\0${t("chat.thinking")}\0${t("chat.worked")}\0${t("chat.stopped")}\0${t("chat.tvState")}\0${t("chat.tvSearch")}\0${t("chat.tvRead")}\0${t("chat.tsError")}\0${t("chat.statTokens", { n: "0" })}\0${t("chat.statRate", { n: "0" })}\0${t("chat.statTtft", { n: "0" })}`;
  function turnSnapshot(g, loc) {
    const first = S.msgs[g[0]];
    if (g.length === 1 && first.role === "user") {
      return { user: true, idx: g[0], content: first.content, loc, numFn: BTI18N.num };
    }
    const lastIdx = g[g.length - 1], items = [];
    for (let k = 0; k < g.length; k++) {
      const i = g[k], m = S.msgs[i], st = m.stats, calls = Array.isArray(m.tool_calls) ? m.tool_calls : null;
      let csnap = null;
      if (calls && calls.length) {
        csnap = [];
        for (let ci = 0; ci < calls.length; ci++) {
          const c = calls[ci];
          const ri = S.msgs.findIndex((x, j) => j > i && x.role === "tool" && x.tool_call_id === c.id);
          if (ri < 0 || ri > lastIdx) return null;
          const res = S.msgs[ri];
          csnap.push({ id: c.id, name: c.function && c.function.name, args: c.function && c.function.arguments, ri, res, resOpen: !!res.open, resContent: res.content });
        }
      }
      items.push({
        i, m, role: m.role, content: m.content, reasoning: m.reasoning, toolCallId: m.tool_call_id,
        open: !!m.open, wopen: !!m.wopen, error: m.error, stopped: !!m.stopped,
        hasStats: !!st, stTokens: st ? st.tokens : undefined, stRate: st ? st.rate : undefined, stTtft: st ? st.ttft : undefined,
        calls: csnap,
      });
    }
    return { user: false, loc, numFn: BTI18N.num, items };
  }
  function turnMatches(snap, g, loc) {
    if (snap.loc !== loc || snap.numFn !== BTI18N.num) return false;
    const first = S.msgs[g[0]];
    if (snap.user) return g.length === 1 && first.role === "user" && snap.idx === g[0] && snap.content === first.content;
    const items = snap.items;
    if (items.length !== g.length) return false;
    for (let k = 0; k < items.length; k++) {
      const s = items[k], i = g[k], m = S.msgs[i];
      if (s.i !== i || s.m !== m || s.role !== m.role || s.content !== m.content || s.reasoning !== m.reasoning || s.toolCallId !== m.tool_call_id
        || s.open !== !!m.open || s.wopen !== !!m.wopen || s.error !== m.error || s.stopped !== !!m.stopped) return false;
      const st = m.stats;
      if (s.hasStats !== !!st || (st && (s.stTokens !== st.tokens || s.stRate !== st.rate || s.stTtft !== st.ttft))) return false;
      const calls = Array.isArray(m.tool_calls) ? m.tool_calls : null;
      const clen = calls ? calls.length : 0;
      if ((s.calls ? s.calls.length : 0) !== clen) return false;
      if (clen) {
        for (let ci = 0; ci < clen; ci++) {
          const c = calls[ci], cs = s.calls[ci], res = S.msgs[cs.ri];
          if (c.id !== cs.id || (c.function && c.function.name) !== cs.name || (c.function && c.function.arguments) !== cs.args
            || !res || res !== cs.res || res.role !== "tool" || res.tool_call_id !== c.id
            || cs.resOpen !== !!res.open || cs.resContent !== res.content) return false;
        }
      }
    }
    return true;
  }
  function renderTurn(g, first, lastIdx, live) {
    if (first.role === "user") return `<div class="cm u"><div class="bb">${chatRender(first.content, t("chat.copyCode"))}</div></div>`;
    const asst = g.filter(i => S.msgs[i].role === "assistant");
    const tooled = asst.some(i => (S.msgs[i].tool_calls || []).length);
    // the answer is the body of the last round that called no tools; with tools, everything before it folds into one Working block
    const ans = asst.length && !(S.msgs[asst[asst.length - 1]].tool_calls || []).length ? asst[asst.length - 1] : -1;
    let h = "", st = "", tail = null, work = "";
    // a live Salty turn shows only "Working" until its answer text starts, so it never flashes Thinking first
    if (live && streamingSalty && (ans < 0 || !chatSplit(S.msgs[ans]).body)) {
      // the row names what is happening now: a tool still waiting for its result, else Thinking
      const m = S.msgs[asst[asst.length - 1]];
      const pending = (m && m.tool_calls || []).find(c => !S.msgs.some(x => x.role === "tool" && x.tool_call_id === c.id));
      const name = pending ? pending.function.name : "think";
      const verb = t({ think: "chat.tpThink", live_state: "chat.tpState", search_docs: "chat.tpSearch", read_doc: "chat.tpRead" }[name] || "chat.tpThink");
      const err = m && m.error ? `<p class="er">${chatEsc(m.error)}</p>` : "";
      return `<div class="cm a"><div class="bb"><div class="tch wkl"><span class="ti">${TICON[name] || TICON.think}</span>`
        + `<span class="tv">${chatEsc(verb)}</span>${HEXRUN()}</div>${err}</div></div>`;
    }
    const thinkRow = (i, m, sp, run) => `<div class="tc${m.open ? " open" : ""}"><button type="button" class="tch" data-th="${i}" aria-expanded="${!!m.open}">`
      + `<span class="ti">${TICON.think}</span><span class="tv">${chatEsc(t("chat.thinking"))}</span>`
      + (run ? HEXRUN() : "") + `</button>`
      + (m.open ? `<div class="tb">${chatRender(sp.think, t("chat.copyCode"))}</div>` : "") + `</div>`;
    for (const i of asst) {
      const m = S.msgs[i], sp = chatSplit(m), isAns = i === ans;
      tail = m;
      const thinkingNow = live && i === lastIdx && !sp.body && !(m.tool_calls || []).length;
      if (!tooled) {                                           // plain chat: the Thinking row, then the answer
        if (sp.think) h += `<div class="tth">${thinkRow(i, m, sp, thinkingNow)}</div>`;
        if (sp.body) h += chatRender(sp.body, t("chat.copyCode"));
      } else {
        if (sp.think) work += thinkRow(i, m, sp, thinkingNow);
        if (sp.body) { if (isAns) h += chatRender(sp.body, t("chat.copyCode")); else work += `<div class="wtx">${chatRender(sp.body, t("chat.copyCode"))}</div>`; }
        for (const c of m.tool_calls || []) {
          const ri = S.msgs.findIndex((x, j) => j > i && x.role === "tool" && x.tool_call_id === c.id);
          work += toolHtml(c, i, ri >= 0 ? S.msgs[ri] : null, ri);
        }
      }
      if (m.error) h += `<p class="er">${chatEsc(m.error)}</p>`;
      else if (m.stopped && !live) h += `<p class="mu">${chatEsc(t("chat.stopped"))}</p>`;
    }
    if (work) {
      const open = !!first.wopen;
      const wk = `<div class="wk${open ? " open" : ""}"><button type="button" class="tch wkh" data-wk="${g[0]}" aria-expanded="${open}">`
        + `<span class="ti">${TICON.work}</span><span class="tv">${chatEsc(t("chat.worked"))}</span>`
        + `<span class="chev" aria-hidden="true"></span></button>`
        + (open ? `<div class="tth wkb">${work}</div>` : "") + `</div>`;
      h = wk + h;
    }
    if (!live && tail) st = statLine(tail.stats);
    return `<div class="cm a">${h ? `<div class="bb">${h}</div>` : ""}${st ? `<div class="st">${chatEsc(st)}</div>` : ""}</div>`;
  }
  function msgHtml(g, loc) {
    const first = S.msgs[g[0]];
    const lastIdx = g[g.length - 1], live = first.role !== "user" && streaming && lastIdx === S.msgs.length - 1;
    if (live) turnCache.delete(first);
    else if (loc !== undefined) {
      const hit = turnCache.get(first);
      if (hit && turnMatches(hit.snap, g, loc)) return hit.html;
    }
    const html = renderTurn(g, first, lastIdx, live);
    if (!live && loc !== undefined) {
      const snap = turnSnapshot(g, loc);
      if (snap) turnCache.set(first, { snap, html });
      else turnCache.delete(first);
    }
    return html;
  }
  function turns() {
    const out = [];
    S.msgs.forEach((m, i) => { if (m.role === "user" || !out.length || S.msgs[out[out.length - 1][0]].role === "user") out.push([i]); else out[out.length - 1].push(i); });
    return out;
  }
  let frame = 0;
  // each turn is one element; only a turn whose markup changed is replaced, so a live Working row keeps its animation
  const tpl = document.createElement("template"), drawn = new WeakMap();
  function patch(parts) {
    parts.forEach((h, i) => {
      const old = log.children[i];
      if (old && drawn.get(old) === h) return;
      tpl.innerHTML = h;
      const el = tpl.content.firstElementChild;
      drawn.set(el, h);
      if (old) old.replaceWith(el); else log.appendChild(el);
    });
    while (log.children.length > parts.length) log.lastElementChild.remove();
  }
  function draw(follow = true) {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const near = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
      const loc = S.msgs.length ? localeSig() : "";
      patch(S.msgs.length ? turns().map(g => msgHtml(g, loc)) : [`<p class="nil">${chatEsc(t("chat.empty"))}</p>`]);
      if (follow && near) log.scrollTop = log.scrollHeight;
      usage(); buddy();
    });
  }
  const key = () => (typeof BTLock !== "undefined" && BTLock ? BTLock.key() : get("xolotl.key")) || "";
  const auth = () => key() ? { Authorization: `Bearer ${key()}` } : {};
  // Salty needs the docs the server ships: without them its toggle is off and says why
  let docsErr = "";
  function probeDocs() {
    fetch("api/docs/search?q=xolotl", { headers: auth() }).then(async r => {
      docsErr = r.status === 503 ? await r.json().then(j => (j.error || {}).message || "docs not found", () => "docs not found") : "";
      if (root) chrome();
    }, () => {});
  }
  const on = () => S.ctx && !docsErr;
  async function getJson(url, signal) {
    const r = await fetch(url, { headers: auth(), signal });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error((j.error || {}).message || `HTTP ${r.status}`), { http: true });
    return j;
  }
  // run one tool call: live_state here, the docs tools against the server; a failure is the result the model reads
  async function runTool(c, signal) {
    const a = chatToolArgs(c);
    try {
      if (a === null) return "Error: the arguments were not valid JSON";
      if (c.function.name === "live_state") {
        const cfg = await getJson("api/salty/config", signal).catch(e => { if (e.name === "AbortError") throw e; return { error: e.message }; });
        return chatLiveState(snapshot(), cfg);
      }
      if (c.function.name === "search_docs") {
        const asked = [...S.msgs].reverse().find(m => m.role === "user");      // the model's query plus the user's latest message
        const q = `${String(a.query ?? "")} ${asked ? String(asked.content ?? "") : ""}`.trim();
        return chatSearchText(await getJson(`api/docs/search?q=${encodeURIComponent(q)}`, signal));
      }
      if (c.function.name === "read_doc") return (await getJson(`api/docs/read?path=${encodeURIComponent(String(a.path ?? ""))}${a.section ? `&section=${encodeURIComponent(String(a.section))}` : ""}`, signal)).content;
      return `Error: unknown tool ${c.function.name}`;
    } catch (e) {
      if (e.name === "AbortError") throw e;
      return `Error: ${e.message}`;
    }
  }
  const saltyTokens = chatTokens(SALTY_PROMPT) + chatTokens(JSON.stringify(SALTY_TOOLS));
  const kfmt = n => n >= 1e6 ? `${+(n / 1e6).toFixed(n % 1e6 ? 1 : 0)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n);
  // Salty the ninja, at the drawer's foot while Salty is on and the chat is empty: a tip, the next one on a click; the first
  // message sends him away (he fades out)
  const TIPS = ["chat.buddyHello", "chat.buddyTipSlow", "chat.buddyTipKv", "chat.buddyTipReads"];
  let tip = 0;
  function buddy() {
    const b = root.querySelector(".buddy"), show = on() && !S.msgs.length;
    b.classList.toggle("gone", !show); root.classList.toggle("buddy-on", show);
    const bub = b.querySelector(".bub"), text = t(TIPS[tip]);
    if (bub.textContent !== text) bub.textContent = text;
  }
  function nextTip() { tip = (tip + 1) % TIPS.length; buddy(); }
  function usage() {
    const el = root && root.querySelector(".cu"); if (!el) return;
    const max = chatSnapshotInput(BTBar.snapshot(), null, "").ctx;
    let used = S.msgs.reduce((a, m) => a + chatTokens(m.content) + (m.tool_calls || []).reduce((n, c) => n + chatTokens(c.function.arguments), 0), 0) + chatTokens(S.draft || "");
    if (on()) used += saltyTokens;
    el.textContent = max ? `~${kfmt(used)} / ${kfmt(max)}` : used ? `~${kfmt(used)}` : "";
  }
  const clock = () => { const d = new Date(), p = x => String(x).padStart(2, "0"); return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`; };
  const snapshot = () => chatSnapshot(chatSnapshotInput(BTBar.snapshot(), get("xolotl.bench"), clock(), sending || target()));
  function chrome() {
    buddy();                                          // Salty switched on or off: the ninja comes and goes with it
    const th = root.querySelector("[data-think]"), tl = t(S.think ? "chat.thinkOn" : "chat.thinkOff");
    th.title = tl; th.setAttribute("aria-label", tl);
    th.setAttribute("aria-pressed", String(S.think));
    root.querySelector("[data-send]").textContent = t(streaming ? "chat.stop" : "chat.send");
    root.querySelector("[data-send]").classList.toggle("q", streaming);
    const cx = root.querySelector("[data-ctx]"), cl = docsErr ? t("chat.ctxNoDocs", { reason: docsErr }) : t(S.ctx ? "chat.ctxOn" : "chat.ctxOff");
    cx.title = cl; cx.setAttribute("aria-label", cl); cx.setAttribute("aria-pressed", String(on())); cx.disabled = !!docsErr;
    const line = root.querySelector(".cx");
    line.hidden = !on();
    line.textContent = on() ? t("chat.ctxLine", { n: `~${saltyTokens >= 1000 ? `${(saltyTokens / 1000).toFixed(1)}k` : saltyTokens}` }) : "";
    header();
    usage();
  }
  // the model the chat sends to, kept current by the state stream; with several loaded it is a menu of them, shut while a reply streams
  function header() {
    const opts = choices(), many = opts.length > 1, model = streaming ? sending : target();
    const mdl = root.querySelector(".mdl"), pk = root.querySelector(".pk");
    mdl.hidden = many; pk.hidden = !many;
    if (!many || streaming) picking = false;
    mdl.textContent = many ? "" : model || t("chat.noModel");
    const label = chatEsc(t("chat.pickModel"));
    const h = !many ? "" : `<button type="button" class="pkb" data-pick aria-haspopup="menu" aria-expanded="${picking}" aria-label="${label}" title="${label}"${streaming ? " disabled" : ""}>`
      + `<span>${chatEsc(model)}</span><i class="chev" aria-hidden="true"></i></button>`
      + (picking ? `<div class="pp sm" role="menu" aria-label="${label}">${opts.map(m => `<button type="button" class="mi" role="menuitemradio" aria-checked="${m.id === model}" data-pm="${chatEsc(m.id)}"${m.asleep ? ` aria-label="${chatEsc(`${m.id}, ${t("ui.asleep")}`)}"` : ""}>`
        + `<span class="tx"><span>${chatEsc(m.id)}</span></span>${m.asleep ? ZZZ : ""}${m.id === model ? CHECK : ""}</button>`).join("")}</div>` : "");
    if (pk._h !== h) { pk.innerHTML = h; pk._h = h; }     // a frame that changes nothing keeps the menu's focus
  }
  // a state frame: a picked model that is no longer loaded gives way to the default, and the header follows
  function sync() {
    if (S.pick && BTBar.snapshot() && !choices().some(m => m.id === S.pick)) { S.pick = ""; save(); }
    if (root) header();
  }
  function pickMenu(open) {
    picking = open; header();
    const el = root.querySelector(open ? '.pk .mi[aria-checked="true"]' : ".pkb");
    if (el) el.focus();
  }

  // one streamed response into `m`: text, reasoning and tool_calls by index; resolves to how it ended
  async function streamOnce(m, messages, signal, tools) {
    const body = { model: sending, stream: true, stream_options: { include_usage: true }, messages,
      chat_template_kwargs: { enable_thinking: !!S.think } };
    if (tools) body.tools = tools;
    if (!S.think) body.reasoning_effort = "none";
    const t0 = performance.now(), acc = [];
    let first = 0, chunks = 0, usage = null, timings = null, end = 0, finish = null;
    try {
      const r = await fetch((typeof window !== "undefined" && window.BT_API_ORIGIN || "") + "v1/chat/completions", { method: "POST", signal,
        headers: { "Content-Type": "application/json", ...auth() }, body: JSON.stringify(body) });
      if (!r.ok || !r.body) {
        const msg = await r.json().then(j => (j.error || {}).message, () => null);
        throw new Error(msg || `HTTP ${r.status}`);
      }
      const reader = r.body.getReader(), dec = new TextDecoder();
      const feed = chatFrames(d => {
        if (!d) return;
        if (d.usage) usage = d.usage;
        if (d.timings) timings = d.timings;
        const ch = d.choices && d.choices[0];
        if (ch && ch.finish_reason) finish = ch.finish_reason;
        const dl = ch && ch.delta;
        if (!dl) return;
        if (dl.tool_calls) chatToolDeltas(acc, dl.tool_calls);
        const rc = dl.reasoning_content || dl.reasoning || "";
        if (!rc && !dl.content && !dl.tool_calls) return;
        if (!first) first = performance.now();
        end = performance.now(); chunks++;
        if (rc) m.reasoning += rc;
        if (dl.content) m.content += dl.content;
        draw();
      });
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        feed(dec.decode(value, { stream: true }));
      }
    } finally {
      const n = usage && usage.completion_tokens != null ? usage.completion_tokens : chunks;
      const s = {};
      if (n) s.tokens = n;
      if (timings && timings.predicted_per_second > 0) s.rate = timings.predicted_per_second;
      else if (first && end > first && n > 1) s.rate = (n - 1) / ((end - first) / 1000);
      if (timings && timings.prompt_ms >= 0) s.ttft = timings.prompt_ms; else if (first) s.ttft = first - t0;
      m.stats = Object.keys(s).length ? s : null;
    }
    return { finish, calls: chatCalls(acc) };
  }

  async function send() {
    if (streaming) { ctl?.abort(); return; }
    const model = target(), text = ta.value.trim();
    if (!text) return;
    if (!model) return;
    sending = model;
    S.msgs.push({ role: "user", content: text });
    ta.value = ""; S.draft = ""; resize();
    streaming = true; ctl = new AbortController();
    const signal = ctl.signal, salty = on();
    streamingSalty = salty;
    chrome(); draw();
    await chatRun({ msgs: S.msgs, on: salty, max: SALTY_MAX_ROUNDS,
      stream: (m, messages, last) => { draw(); return streamOnce(m, messages, signal, last ? undefined : chatTools(salty)); },
      exec: c => runTool(c, signal), change: () => draw(),
      capText: t("chat.toolsCap"), failText: e => t("chat.failed", { error: e.message }) });
    streaming = false; streamingSalty = false; ctl = null;
    save(); chrome(); draw();
  }

  function resize() { ta.style.height = "auto"; ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`; ta.style.overflowY = ta.scrollHeight > 160 ? "auto" : "hidden"; }
  function setOpen(v) {
    S.open = !!v; picking = false; root.classList.toggle("open", S.open); root.inert = !S.open; save();
    if (typeof BTBar !== "undefined") BTBar.refresh();
    if (S.open) { probeDocs(); chrome(); draw(); setTimeout(() => ta.focus(), 0); }
  }
  function newChat() { ctl?.abort(); S.msgs = []; S.draft = ""; ta.value = ""; resize(); save(); chrome(); draw(); ta.focus(); }

  function build() {
    root = document.createElement("aside");
    root.id = "chat"; root.inert = true; root.setAttribute("data-i18n-aria-label", "chat.title");
    root.innerHTML = `<div class="chd"><span class="mw"><span class="mdl"></span><span class="pk" hidden></span><span class="cx" hidden></span></span><span class="grow"></span>`
      + `<button type="button" class="x nw" data-new data-i18n-aria-label="chat.newChat" data-i18n-title="chat.newChat"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v10M3 8h10"/></svg></button>`
      + `<button type="button" class="x" data-close data-i18n-aria-label="chat.close" data-i18n-title="chat.close"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg></button>`
      + `</div><div class="clog" role="log" aria-live="off"></div>`
      + `<div class="buddy gone"><div class="bub"></div><button type="button" class="nin" data-buddy aria-label="Salty"><img src="web/salty.png" alt="" width="72" height="72"></button></div>`
      + `<div class="cin"><div class="cbox"><textarea rows="1" data-i18n-aria-label="chat.message" data-i18n-placeholder="chat.placeholder"></textarea></div><button type="button" class="btn sm" data-send></button></div><div class="copt"><button type="button" class="tg" data-think aria-pressed="true"><svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5a3 3 0 1 0-6 .1 4 4 0 0 0-2.5 5.8 4 4 0 0 0 .5 6.6A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 6 .1 4 4 0 0 1 2.5 5.8 4 4 0 0 1-.5 6.6A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/></svg><span data-i18n="chat.thinking"></span></button><button type="button" class="tg" data-ctx aria-pressed="false"><svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M19.48 9.21L22.11 10.72L22.11 13.76L19.48 15.27L16.85 13.76L16.85 10.72Z M15.74 15.69L18.37 17.20L18.37 20.24L15.74 21.75L13.12 20.24L13.12 17.20Z M8.26 15.69L10.88 17.20L10.88 20.24L8.26 21.75L5.63 20.24L5.63 17.20Z M4.52 9.21L7.15 10.72L7.15 13.76L4.52 15.27L1.89 13.76L1.89 10.72Z M8.26 2.73L10.88 4.24L10.88 7.28L8.26 8.79L5.63 7.28L5.63 4.24Z M15.74 2.73L18.37 4.24L18.37 7.28L15.74 8.79L13.12 7.28L13.12 4.24Z" stroke-linejoin="round"/><path d="M12.00 9.21L14.62 10.72L14.62 13.76L12.00 15.27L9.38 13.76L9.38 10.72Z" fill="currentColor" stroke-linejoin="round"/></svg><span>Salty</span></button><span class="grow"></span><span class="cu" data-i18n-title="chat.ctxUse"></span></div>`;
    document.body.append(root);
    BTI18N.apply(root);
    log = root.querySelector(".clog"); ta = root.querySelector("textarea");
    ta.value = S.draft || "";
    ta.addEventListener("input", () => { S.draft = ta.value; save(); resize(); usage(); });
    ta.addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!streaming) send(); }
    });
    root.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.hasAttribute("data-pick")) { if (!streaming) pickMenu(!picking); return; }
      if (b.dataset.pm != null) { if (!streaming) { S.pick = b.dataset.pm; save(); } pickMenu(false); return; }
      if (b.hasAttribute("data-send")) send();
      else if (b.hasAttribute("data-buddy")) nextTip();
      else if (b.hasAttribute("data-close")) setOpen(false);
      else if (b.hasAttribute("data-new")) newChat();
      else if (b.hasAttribute("data-think")) { S.think = !S.think; save(); chrome(); }
      else if (b.hasAttribute("data-ctx")) { if (!docsErr) { S.ctx = !S.ctx; save(); chrome(); } }
      else if (b.dataset.tl != null) { const m = S.msgs[+b.dataset.tl]; if (m) { m.open = !m.open; save(); draw(false); } }
      else if (b.dataset.th != null) { const m = S.msgs[+b.dataset.th]; if (m) { m.open = !m.open; save(); draw(false); } }
      else if (b.dataset.wk != null) { const m = S.msgs[+b.dataset.wk]; if (m) { m.wopen = !m.wopen; save(); draw(false); } }
      else if (b.hasAttribute("data-copy")) {
        const txt = b.closest(".cc").querySelector("code").textContent;
        BTBar.copy(txt).then(ok => { if (!ok) return; b.classList.add("ok"); setTimeout(() => b.classList.remove("ok"), 1200); });
      }
    });
    document.addEventListener("keydown", e => {
      if (picking && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
        const items = [...root.querySelectorAll(".pk .mi")], i = items.indexOf(document.activeElement);
        e.preventDefault();
        items[(i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
        return;
      }
      if (e.key !== "Escape" || !S.open) return;
      if (picking) { pickMenu(false); return; }          // Escape shuts the menu first, then the drawer
      setOpen(false);
    });
    // a click anywhere but the menu shuts it (the path was taken at dispatch: the button the click redrew still counts as inside)
    document.addEventListener("click", e => { if (picking && !e.composedPath().includes(root.querySelector(".pk"))) { picking = false; header(); } });
    resize();
    probeDocs();
  }
  // a language switch: the drawer's words (data-i18n) were re-applied by BTI18N; the controls and the turns redraw from the state
  // held here, so the draft, the messages, the scroll and a reply still streaming stay as they are
  BTI18N.onChange(() => { if (!root) return; chrome(); draw(false); });
  // an interrupted stream in a stored copy is a stopped reply
  S.msgs.forEach(m => { if (m.role === "assistant" && !m.stats && !m.error && !m.stopped && !m.content && !m.reasoning) m.stopped = true; });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
  return { toggle: () => setOpen(!S.open), isOpen: () => !!S.open, state: () => S, sync };
})();
