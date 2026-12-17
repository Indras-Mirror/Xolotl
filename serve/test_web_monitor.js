// API Monitor client behavior (serve/web/monitor.js), run in Node with a small DOM + fetch harness.
//   node serve/test_web_monitor.js      (serve/test_monitor.py runs it too and skips when node is missing)
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const MONITOR_SRC = fs.readFileSync(path.join(__dirname, "web", "monitor.js"), "utf8");

class El {
  constructor(tag, id = "") {
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.textContent = "";
    this.value = "";
    this.hidden = false;
    this.disabled = false;
    this.dataset = {};
    this.attrs = {};
    this.children = [];
    this.focused = false;
    this.onclick = null;
    this.onsubmit = null;
    this.oninput = null;
    this.onchange = null;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  focus() { this.focused = true; }
}

function makeHarness(options = {}) {
  const ids = [
    "auth", "api-key", "error", "search", "filter", "requests", "selection", "no-selection",
    "detail-title", "detail-status", "detail-time", "detail-wall", "detail-load", "detail-queue",
    "detail-first", "detail-prompt", "detail-tokens", "detail-speed", "detail-format",
    "detail-error", "content", "content-note", "loaded", "model-state", "model", "count",
    "active", "wall", "speed", "load", "unload", "updated", "key", "theme", "copy",
  ];
  const elements = new Map(ids.map(id => [id, new El("div", id)]));
  elements.get("auth").hidden = true;
  elements.get("error").hidden = true;
  elements.get("selection").hidden = true;
  elements.get("detail-error").hidden = true;
  elements.get("filter").value = "all";
  elements.get("copy").textContent = "Copy";

  const paneButtons = ["input", "output", "reasoning", "response"].map((p, i) => {
    const b = new El("button");
    b.dataset.pane = p;
    b.setAttribute("aria-selected", String(i === 0));
    return b;
  });

  const timers = [];
  let nextTimerId = 1;
  const setTimeoutStub = (fn, ms) => {
    const entry = {id: nextTimerId++, fn, ms, cleared: false};
    timers.push(entry);
    return entry.id;
  };
  const clearTimeoutStub = (id) => {
    const entry = timers.find(t => t.id === id);
    if (entry) entry.cleared = true;
  };

  const makeStore = (throwing) => {
    const data = new Map();
    return {
      getItem(k) { if (throwing) throw new Error("SecurityError"); return data.has(k) ? data.get(k) : null; },
      setItem(k, v) { if (throwing) throw new Error("QuotaExceededError"); data.set(k, String(v)); },
    };
  };

  const document = {
    documentElement: {dataset: {theme: "dark"}},
    activeElement: null,
    getElementById: id => elements.get(id),
    createElement: tag => new El(tag),
    querySelectorAll: sel => sel === "[data-pane]" ? paneButtons : [],
  };

  const clipboardWrites = [];
  const context = vm.createContext({
    document,
    sessionStorage: options.sessionStorage || makeStore(Boolean(options.throwStorage)),
    localStorage: options.localStorage || makeStore(Boolean(options.throwStorage)),
    fetch: options.fetch,
    navigator: {clipboard: {writeText: async txt => { clipboardWrites.push(txt); }}},
    setTimeout: setTimeoutStub,
    clearTimeout: clearTimeoutStub,
    Date,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    JSON,
    Promise,
    Error,
    encodeURIComponent,
  });

  vm.runInContext(MONITOR_SRC, context, {filename: "monitor.js"});
  return {elements, document, timers, clipboardWrites, paneButtons, context};
}

const flush = () => new Promise(r => setImmediate(r));
const jsonRes = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => body,
});
const rawRes = (status, text) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => JSON.parse(text),
});

async function testRestrictedStorageDoesNotBreakInit() {
  let fetched = [];
  const h = makeHarness({
    throwStorage: true,
    fetch: async (url) => {
      fetched.push(url);
      if (url === "/v1/status") return jsonRes(200, {model: "m", activity: {in_flight: 0}});
      if (url === "/api/requests") return jsonRes(200, {loaded: true, auto_load: false, requests: []});
      throw new Error(`unexpected ${url}`);
    },
  });
  await flush();
  assert.equal(h.document.documentElement.dataset.theme, "dark");
  assert.equal(h.elements.get("loaded").textContent, "Loaded");
  assert.ok(fetched.includes("/v1/status"));
  // Toggling theme and submitting auth must not throw even when storage writes fail.
  h.elements.get("theme").onclick();
  assert.equal(h.document.documentElement.dataset.theme, "light");
  h.elements.get("api-key").value = "k";
  await h.elements.get("auth").onsubmit({preventDefault() {}});
  assert.equal(h.elements.get("auth").hidden, true);
  console.log("ok restricted_storage_does_not_break_init");
}

async function testNonJsonErrorsAndAuthPrompt() {
  let mode = "401-html";
  const h = makeHarness({
    fetch: async (url) => {
      if (mode === "401-html") return rawRes(401, "<html>Unauthorized</html>");
      if (mode === "502-empty") return rawRes(502, "");
      if (mode === "200-badjson") return rawRes(200, "not-json");
      if (url === "/v1/status") return jsonRes(200, {model: "m", activity: {in_flight: 0}});
      return jsonRes(200, {loaded: true, auto_load: false, requests: []});
    },
  });
  await flush();
  assert.equal(h.elements.get("auth").hidden, false, "non-JSON 401 must open auth form");
  assert.equal(h.elements.get("error").textContent, "HTTP 401");

  mode = "502-empty";
  await h.context.refresh();
  assert.equal(h.elements.get("error").textContent, "HTTP 502");

  mode = "200-badjson";
  await h.context.refresh();
  assert.equal(h.elements.get("error").textContent, "Invalid JSON response (HTTP 200)");
  console.log("ok non_json_errors_and_auth_prompt");
}

async function testFiniteMetricsClockSkewAndMissingModelSearch() {
  const futureStart = Date.now() / 1000 + 60;
  const h = makeHarness({
    fetch: async (url) => {
      if (url === "/v1/status") return jsonRes(200, {model: "m", activity: {in_flight: 1}});
      if (url === "/api/requests") {
        return jsonRes(200, {
          loaded: true,
          auto_load: false,
          requests: [
            {id: "req-1", path: "/v1/chat/completions", state: "generating", started_at: futureStart, stream: true},
            {id: "req-2", path: "/v1/chat/completions", state: "completed", started_at: NaN, wallclock_s: NaN, timings: {predicted_per_second: Infinity}},
          ],
        });
      }
      if (url === "/api/requests?id=req-1") {
        return jsonRes(200, {
          id: "req-1", path: "/v1/chat/completions", state: "generating",
          started_at: futureStart, load_s: NaN, queue_s: Infinity, first_token_s: undefined,
          timings: {predicted_per_second: NaN}, input: "{}", output: "",
        });
      }
      throw new Error(`unexpected ${url}`);
    },
  });
  await flush();
  assert.equal(h.elements.get("wall").textContent, "—");
  assert.equal(h.elements.get("speed").textContent, "—");

  // Missing r.model must not falsely match literal "undefined".
  h.elements.get("search").value = "undefined";
  h.elements.get("search").oninput();
  assert.equal(h.elements.get("requests").children.length, 1);
  assert.equal(h.elements.get("requests").children[0].className, "empty");

  // Selecting req-1 clamps negative clock-skew elapsed time to 0.00 s and renders non-finite timings as —.
  h.elements.get("search").value = "";
  h.elements.get("search").oninput();
  await h.elements.get("requests").children[0].onclick();
  assert.equal(h.elements.get("detail-wall").textContent, "0.00 s");
  assert.equal(h.elements.get("detail-load").textContent, "—");
  assert.equal(h.elements.get("detail-queue").textContent, "—");
  assert.equal(h.elements.get("detail-speed").textContent, "—");
  console.log("ok finite_metrics_clock_skew_and_missing_model_search");
}

async function testEvictedDetail404DoesNotDisconnectOrReject() {
  let detailMode = "ok";
  const h = makeHarness({
    fetch: async (url) => {
      if (url === "/v1/status") return jsonRes(200, {model: "m", activity: {in_flight: 0}});
      if (url === "/api/requests") {
        return jsonRes(200, {
          loaded: true,
          auto_load: false,
          requests: [
            {id: "req-1", path: "/v1/chat/completions", model: "m", state: "completed", started_at: 1700000000, wallclock_s: 1.2},
            {id: "req-2", path: "/v1/chat/completions", model: "m", state: "completed", started_at: 1700000001, wallclock_s: 0.8},
          ],
        });
      }
      if (url === "/api/requests?id=req-1") {
        if (detailMode === "404") return jsonRes(404, {error: {message: "not found"}});
        return jsonRes(200, {id: "req-1", path: "/v1/chat/completions", state: "completed", started_at: 1700000000, wallclock_s: 1.2, input: "first"});
      }
      if (url === "/api/requests?id=req-2") {
        return jsonRes(500, {error: {message: "detail failed"}});
      }
      throw new Error(`unexpected ${url}`);
    },
  });
  await flush();
  await h.elements.get("requests").children[0].onclick();
  assert.equal(h.elements.get("selection").hidden, false);
  assert.equal(h.elements.get("detail-title").textContent, "req-1 · /v1/chat/completions");

  // Evicted during refresh: must clear selection, stay Live, and keep Unload enabled.
  detailMode = "404";
  await h.context.refresh();
  assert.equal(h.elements.get("selection").hidden, true);
  assert.equal(h.elements.get("no-selection").hidden, false);
  assert.ok(h.elements.get("updated").textContent.startsWith("Live"), h.elements.get("updated").textContent);
  assert.equal(h.elements.get("unload").disabled, false);

  // Clicking a request whose detail fails with 500 must not leave old detail visible or reject unhandled.
  detailMode = "ok";
  await h.elements.get("requests").children[0].onclick();
  assert.equal(h.elements.get("selection").hidden, false);
  await h.elements.get("requests").children[1].onclick();
  assert.equal(h.elements.get("selection").hidden, true);
  assert.equal(h.elements.get("no-selection").hidden, false);
  assert.equal(h.elements.get("error").textContent, "detail failed");
  console.log("ok evicted_detail_404_does_not_disconnect_or_reject");
}

async function testAuthSubmitClearsStaleActionErrorAndRefreshOrdering() {
  let authed = false;
  let releaseFirstStatus = null;
  let statusCalls = 0;
  const h = makeHarness({
    fetch: async (url, init) => {
      if (url === "/load") {
        if (!authed) return jsonRes(401, {error: {message: "Unauthorized"}});
        return jsonRes(200, {ok: true});
      }
      if (url === "/v1/status") {
        statusCalls++;
        if (statusCalls === 1) return jsonRes(200, {model: "m", activity: {in_flight: 0}});
        if (statusCalls === 3) {
          // Hold an older refresh so a newer refresh finishes first.
          await new Promise(r => { releaseFirstStatus = r; });
          return jsonRes(200, {model: "stale-model", activity: {in_flight: 0}});
        }
        return jsonRes(200, {model: "fresh-model", activity: {in_flight: 0}});
      }
      if (url === "/api/requests") {
        return jsonRes(200, {loaded: authed, auto_load: false, requests: []});
      }
      throw new Error(`unexpected ${url}`);
    },
  });
  await flush();

  // Control fails with 401 -> sets actionError and opens #auth.
  await h.elements.get("load").onclick();
  assert.equal(h.elements.get("error").textContent, "Unauthorized");
  assert.equal(h.elements.get("auth").hidden, false);

  // Start slow refresh (#3) that will resolve late with "stale-model".
  const slowRefresh = h.context.refresh();
  await flush();

  // Submitting auth clears stale actionError and triggers a newer refresh (#4) returning "fresh-model".
  authed = true;
  h.elements.get("api-key").value = "valid-key";
  await h.elements.get("auth").onsubmit({preventDefault() {}});
  assert.equal(h.elements.get("error").hidden, true, "auth submit must clear stale control actionError");
  assert.equal(h.elements.get("model").textContent, "fresh-model");

  // Releasing the older refresh must NOT overwrite fresh state with stale-model.
  releaseFirstStatus();
  await slowRefresh;
  assert.equal(h.elements.get("model").textContent, "fresh-model");
  assert.equal(h.elements.get("error").hidden, true);
  console.log("ok auth_submit_clears_stale_action_error_and_refresh_ordering");
}

async function testCopyTimerResetsCleanly() {
  const h = makeHarness({
    fetch: async (url) => {
      if (url === "/v1/status") return jsonRes(200, {model: "m", activity: {in_flight: 0}});
      return jsonRes(200, {loaded: true, auto_load: false, requests: []});
    },
  });
  await flush();
  h.elements.get("content").textContent = "hello";
  await h.elements.get("copy").onclick();
  const firstCopyTimer = h.timers.filter(t => t.ms === 1500)[0];
  assert.ok(firstCopyTimer && !firstCopyTimer.cleared);
  await h.elements.get("copy").onclick();
  assert.equal(firstCopyTimer.cleared, true, "second copy click must clear earlier reset timer");
  const secondCopyTimer = h.timers.filter(t => t.ms === 1500)[1];
  assert.ok(secondCopyTimer && !secondCopyTimer.cleared);
  secondCopyTimer.fn();
  assert.equal(h.elements.get("copy").textContent, "Copy");
  console.log("ok copy_timer_resets_cleanly");
}

(async () => {
  await testRestrictedStorageDoesNotBreakInit();
  await testNonJsonErrorsAndAuthPrompt();
  await testFiniteMetricsClockSkewAndMissingModelSearch();
  await testEvictedDetail404DoesNotDisconnectOrReject();
  await testAuthSubmitClearsStaleActionErrorAndRefreshOrdering();
  await testCopyTimerResetsCleanly();
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
