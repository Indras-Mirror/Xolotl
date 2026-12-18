// Core web app behavior (serve/web/app.js), run in Node with a small DOM + fetch harness.
//   node serve/test_web_app.js      (serve/test_web_app.py runs it too and skips when node is missing)
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const APP_SRC = fs.readFileSync(path.join(__dirname, "web", "app.js"), "utf8");

class El {
  constructor(tag = "div", id = "") {
    this.tagName = String(tag).toUpperCase();
    this.id = id;
    this.className = "";
    this.textContent = "";
    this.innerHTML = "";
    this.value = "";
    this.hidden = false;
    this.disabled = false;
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 0;
    this.scrollWidth = 0;
    this.clientWidth = 0;
    this.dataset = {};
    this.attrs = {};
    this.style = {};
    this.children = [];
    this.listeners = new Map();
    this.classList = {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      toggle(c, f) { if (f === undefined) { if (this._set.has(c)) this._set.delete(c); else this._set.add(c); } else if (f) this._set.add(c); else this._set.delete(c); },
      contains(c) { return this._set.has(c); },
    };
  }
  get firstChild() { return this.children[0] || (this._fc || (this._fc = new El("div"))); }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  appendChild(node) { this.children.push(node); return node; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  before() {}
  remove() {}
  focus() {}
  select() {}
  click() { if (this.onclick) this.onclick(); }
  querySelector(sel) {
    if (!this._q) this._q = new Map();
    if (!this._q.has(sel)) {
      const child = new El("span");
      if (sel === ".think") child.children = [new El("summary"), new El("div")];
      this._q.set(sel, child);
    }
    return this._q.get(sel);
  }
  querySelectorAll() { return []; }
  closest() { return this; }
}

function makeHarness(options = {}) {
  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, new El("div", id));
    return elements.get(id);
  };
  // Seed segmented controls used at top-level init
  getEl("s-thinking").children = ["none", "low", "medium", "high"].map((v) => {
    const b = new El("button"); b.dataset.v = v; b.setAttribute("aria-checked", String(v === "high")); return b;
  });
  getEl("s-busy").children = ["wait", "queue", "interject"].map((v) => {
    const b = new El("button"); b.dataset.v = v; b.setAttribute("aria-checked", String(v === "wait")); return b;
  });

  const timers = [];
  let nextTimerId = 1;
  const setTimeoutStub = (fn, ms) => {
    const entry = {id: nextTimerId++, fn, ms, cleared: false};
    timers.push(entry);
    return entry.id;
  };
  const clearTimeoutStub = (id) => {
    const entry = timers.find((t) => t.id === id);
    if (entry) entry.cleared = true;
  };

  const blobs = [];
  const clickedLinks = [];
  const origCreate = (tag) => {
    const el = new El(tag);
    if (String(tag).toLowerCase() === "a") {
      el.click = () => { clickedLinks.push({href: el.href, download: el.download}); };
    }
    return el;
  };

  const document = {
    documentElement: {dataset: {theme: "dark"}},
    body: new El("body"),
    getElementById: getEl,
    createElement: origCreate,
    querySelector: () => new El("div"),
    querySelectorAll: () => [],
    addEventListener: () => {},
  };

  const storage = new Map();
  const localStorage = {
    getItem(k) { return storage.has(k) ? storage.get(k) : null; },
    setItem(k, v) { storage.set(k, String(v)); },
  };

  const defaultFetch = async (url) => {
    if (url === "health") return {ok: true, status: 200, json: async () => ({model: "TestModel", images: false, image_generation: false})};
    if (url === "mcp") return {ok: true, status: 200, json: async () => ({servers: [], tools: 0})};
    return {ok: true, status: 200, json: async () => ({live: {state: "idle"}, hardware: {}, stats: {}, engine: {}})};
  };

  const ctx = vm.createContext({
    document,
    window: {addEventListener: () => {}},
    location: {search: "", hash: "", pathname: "/"},
    history: {replaceState: () => {}},
    localStorage,
    navigator: {clipboard: {writeText: async () => {}}},
    matchMedia: () => ({matches: false, addEventListener: () => {}}),
    getComputedStyle: () => ({getPropertyValue: () => "#fff"}),
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    performance: {now: () => 1000},
    fetch: options.fetch || defaultFetch,
    setTimeout: setTimeoutStub,
    clearTimeout: clearTimeoutStub,
    URL: {
      createObjectURL: (blob) => { blobs.push(blob); return `blob:${blobs.length}`; },
      revokeObjectURL: () => {},
    },
    Blob: class FakeBlob {
      constructor(parts, opts) { this.parts = parts; this.text = parts.join(""); this.type = (opts && opts.type) || ""; }
    },
    AbortController,
    TextDecoder,
    TextEncoder,
    Uint8Array,
    RegExp,
    Date,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    JSON,
    Promise,
    Error,
    URLSearchParams,
    innerHeight: 900,
    // Globals provided by sibling scripts loaded before app.js
    tr: (_k, fallback, vars) => {
      let s = typeof fallback === "string" ? fallback : (fallback && fallback.other) || "";
      if (vars) for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, String(v));
      return s;
    },
    StrataI18n: {lang: "en", LANGUAGES: [["en", "English"]], setLanguage: async () => {}},
    StrataPreview: {canPreview: () => false, kindOf: () => null, previewDoc: () => null, makeFrame: () => new El("iframe")},
    StrataMath: {reset: () => {}, apply: () => {}},
    StrataHistory: {},
    initChats: () => {},
    setChatList: async () => {},
    saveChat: () => {},
    renderSidebar: () => {},
    renderParent: () => {},
    renderUndoBar: () => {},
    clearUndo: () => {},
    syncActions: () => {},
    msgActions: () => null,
    closePanel: () => {},
    stillWriting: () => {},
    safeToolMedia: (u) => typeof u === "string" && u.startsWith("/tool-media/"),
    node: (tag, cls) => { const e = new El(tag); e.className = cls || ""; return e; },
    panel: null,
    sidebarOpen: false,
    setSidebar: () => {},
    console,
  });

  vm.runInContext(APP_SRC, ctx, {filename: "app.js"});
  return {ctx, elements, timers, blobs, clickedLinks};
}

function makeSseStream(chunks, onAbort) {
  const enc = new TextEncoder();
  let idx = 0;
  let aborted = false;
  return {
    getReader() {
      return {
        async read() {
          if (aborted) {
            const err = new Error("Aborted");
            err.name = "AbortError";
            throw err;
          }
          if (idx >= chunks.length) return {value: undefined, done: true};
          const item = chunks[idx++];
          return {value: typeof item === "string" ? enc.encode(item) : item, done: false};
        },
      };
    },
    abort() { aborted = true; if (onAbort) onAbort(); },
  };
}

const flush = () => new Promise((r) => setImmediate(r));

const tests = [
  async function markdown_horizontal_rules_and_crlf_and_4tick_fences() {
    const {ctx} = makeHarness();
    // 1. Horizontal rules with 4+ markers (old [\s\1]* failed on ---- / ***** / ____)
    assert.equal(ctx.blocks("---"), "<hr>");
    assert.equal(ctx.blocks("----"), "<hr>");
    assert.equal(ctx.blocks("*****"), "<hr>");
    assert.equal(ctx.blocks("_ _ _ _"), "<hr>");
    assert.equal(ctx.blocks("--- \u0001"), "<p>--- \u0001</p>");

    // 2. CRLF fenced code block must close properly instead of swallowing trailing prose
    const crlf = ctx.markdown("before\r\n```js\r\nconst x = 1;\r\n```\r\nafter");
    assert.match(crlf, /<p>before<\/p>/);
    assert.match(crlf, /<pre><code>const x = 1;<\/code><\/pre>/);
    assert.match(crlf, /<p>after<\/p>/);

    // 3. 4-backtick outer fence must contain inner 3-backtick fence cleanly
    const nested = ctx.markdown("````markdown\n```js\nlet a = 1;\n```\n````\noutside");
    assert.match(nested, /<span>markdown<\/span>/);
    assert.match(nested, /<pre><code>```js\nlet a = 1;\n```<\/code><\/pre>/);
    assert.match(nested, /<p>outside<\/p>/);
  },

  async function inline_placeholder_collision_and_balanced_parentheses_links() {
    const {ctx} = makeHarness();
    // Literal \u00000\u0000 must not turn into <code class="inline">undefined</code> or hijack code spans
    const nulOut = ctx.inline("keep \u00000\u0000 and `code`");
    assert.ok(!nulOut.includes("undefined"), `unexpected undefined in: ${nulOut}`);
    assert.ok(nulOut.includes('<code class="inline">code</code>'));
    assert.ok(nulOut.includes("keep \u00000\u0000 and "));

    // Balanced parentheses in URLs (e.g. Wikipedia links)
    const linkOut = ctx.inline("See [C](https://en.wikipedia.org/wiki/C_(programming_language)) now.");
    assert.ok(
      linkOut.includes('<a href="https://en.wikipedia.org/wiki/C_(programming_language)" target="_blank" rel="noopener noreferrer">C</a> now.'),
      `link truncated: ${linkOut}`
    );

    // Parenthesized ordinary link leaves outer ')' outside
    const wrapped = ctx.inline("(see [docs](https://example.com/a))");
    assert.ok(
      wrapped.includes('(see <a href="https://example.com/a" target="_blank" rel="noopener noreferrer">docs</a>)'),
      `wrapped link broken: ${wrapped}`
    );
  },

  async function assistant_messages_handles_null_text_and_string_arguments() {
    const {ctx} = makeHarness();
    const out = ctx.assistantMessages({
      role: "assistant",
      text: undefined,
      tools: [
        {id: "c1", name: "lookup", round: 0, at: 0, arguments: '{"q":"alpha"}', result: "ok", state: "done"},
        {id: "c2", name: "stat", round: 0, at: 0, arguments: {path: "."}, result: "ok2", state: "done"},
      ],
    });
    assert.equal(out.length, 3);
    assert.equal(out[0].role, "assistant");
    assert.equal(out[0].content, "");
    assert.equal(out[0].tool_calls[0].function.arguments, '{"q":"alpha"}');
    assert.equal(out[0].tool_calls[1].function.arguments, '{"path":"."}');
  },

  async function export_markdown_includes_attached_files_and_fences_tool_backticks() {
    const {ctx, elements, blobs} = makeHarness();
    await flush();
    vm.runInContext(`
      health = {model: ""};
      messages = [
        {role: "user", text: "Check this file", files: [{name: "a.md", text: "\`\`\`js\\n1\\n\`\`\`"}]},
        {role: "assistant", text: "Done", tools: [{server: "fs", tool: "read", ok: true, arguments: {path: "a.md"}, result: "\`\`\`txt\\nhello\\n\`\`\`"}]},
      ];
    `, ctx);
    elements.get("export-btn").click();
    assert.equal(blobs.length, 1);
    const md = blobs[0].text;
    assert.ok(md.includes("File: a.md"), `attached file missing from export: ${md}`);
    assert.ok(md.includes("````\n```txt\nhello\n```\n````"), `tool backticks not dynamically fenced: ${md}`);
    assert.ok(md.includes("## Assistant\n"), `empty model name fallback missing: ${md}`);
  },

  async function generate_reply_flushes_eof_line_skips_null_json_and_stops_after_cut() {
    // 1. Trailing SSE data line without final newline + split UTF-8 + non-object `data: null`
    const enc = new TextEncoder();
    const smile = enc.encode("😀");
    const prefix = enc.encode('data: {"choices":[{"delta":{"content":"hi ');
    const suffix = enc.encode('"}}]}\ndata: null\ndata: {"choices":[{"delta":{"content":"!"}}],"usage":{"completion_tokens":3}}');
    const chunk1 = new Uint8Array(prefix.length + 2);
    chunk1.set(prefix, 0);
    chunk1.set(smile.slice(0, 2), prefix.length);
    const chunk2 = new Uint8Array(2 + suffix.length);
    chunk2.set(smile.slice(2), 0);
    chunk2.set(suffix, 2);

    const {ctx} = makeHarness({
      fetch: async (url) => {
        if (url === "v1/chat/completions") {
          return {ok: true, status: 200, body: makeSseStream([chunk1, chunk2])};
        }
        return {ok: true, status: 200, json: async () => ({model: "M", servers: [], tools: 0, live: {state: "idle"}, hardware: {}, stats: {}, engine: {}})};
      },
    });
    await flush();
    vm.runInContext('messages = [{role: "user", text: "go", images: [], files: [], time: 1}];', ctx);
    await ctx.generateReply();
    const last1 = vm.runInContext("messages[messages.length - 1]", ctx);
    assert.equal(last1.error, undefined, `unexpected error: ${last1.error}`);
    assert.equal(last1.text, "hi 😀!");
    assert.ok(last1.meta && last1.meta.includes("3"), `EOF usage lost: ${last1.meta}`);

    // 2. Interjection cutAfterTool must not append trailing buffered tokens from the same chunk
    const {ctx: ctx2} = makeHarness({
      fetch: async (url, init) => {
        if (url === "v1/chat/completions") {
          const stream = makeSseStream([
            'data: {"strata_mcp":{"id":"t1","state":"running","name":"run"}}\n',
            'data: {"strata_mcp":{"id":"t1","state":"done","name":"run","ok":true,"result":"ok"}}\n' +
            'data: {"choices":[{"delta":{"content":"SHOULD_NOT_APPEAR"}}]}\n',
          ]);
          if (init && init.signal) init.signal.addEventListener("abort", () => stream.abort());
          return {ok: true, status: 200, body: stream};
        }
        return {ok: true, status: 200, json: async () => ({model: "M", servers: [], tools: 0, live: {state: "idle"}, hardware: {}, stats: {}, engine: {}})};
      },
    });
    await flush();
    // Intercept onTool to simulate user requesting interjection while tool is running
    vm.runInContext(`
      const _origOnTool = onTool;
      onTool = (m, x) => {
        _origOnTool(m, x);
        if (x.state === "running") requestCut();
      };
      messages = [{role: "user", text: "go", images: [], files: [], time: 1}];
    `, ctx2);
    await ctx2.generateReply();
    const last2 = vm.runInContext("messages[messages.length - 1]", ctx2);
    assert.equal(last2.interrupted, true);
    assert.equal(last2.stopped, true);
    assert.equal(last2.text, "", `post-cut buffered token leaked: ${last2.text}`);
  },

  async function load_health_ignores_non_ok_error_payload_and_retries() {
    let calls = 0;
    const {ctx, timers} = makeHarness({
      fetch: async (url) => {
        if (url === "health") {
          calls++;
          if (calls === 1) return {ok: true, status: 200, json: async () => ({model: "GoodModel", images: true, image_generation: false})};
          return {ok: false, status: 503, json: async () => ({error: "restarting"})};
        }
        return {ok: true, status: 200, json: async () => ({servers: [], tools: 0, live: {state: "idle"}, hardware: {}, stats: {}, engine: {}})};
      },
    });
    await flush();
    assert.equal(vm.runInContext("health.model", ctx), "GoodModel");
    const timersBefore = timers.length;
    await ctx.loadHealth();
    assert.equal(vm.runInContext("health.model", ctx), "GoodModel", "503 error payload must not overwrite health");
    assert.ok(timers.slice(timersBefore).some((t) => t.ms === 2000), "503 health response must schedule retry");
  },
];

(async () => {
  let failed = 0;
  for (const fn of tests) {
    try {
      await fn();
      console.log(`ok ${fn.name}`);
    } catch (e) {
      failed++;
      console.error(`FAIL ${fn.name}: ${e.stack || e}`);
    }
  }
  if (failed) process.exit(1);
})();
