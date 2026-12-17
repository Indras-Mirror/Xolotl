// The chat history's logic (serve/web/history.js) and the browser store behind the saved-chats list (serve/web/chatstore.js),
// run in Node. The store runs against a small stub of IndexedDB that is faithful where the code depends on it: a read's result
// is on the request and not on the store; a write the browser refuses fires abort on the transaction; a blocked open never
// resolves by itself; a database already at version 1 does not run onupgradeneeded; requests answer on a later tick.
// (The stub and its cases are from PR #1787 by Scotty-Hudson, rebuilt for the split modules.)
//   node serve/test_web_history.js      (serve/test_web_history.py runs it too and skips when node is missing)
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const H = require(path.join(__dirname, "web", "history.js"));
const {createChatStore} = require(path.join(__dirname, "web", "chatstore.js"));
const CHATS_UI_SRC = fs.readFileSync(path.join(__dirname, "web", "chats-ui.js"), "utf8");

const user = (text, extra = {}) => ({role: "user", text, time: 1, ...extra});
const bot = (text, extra = {}) => ({role: "assistant", text, time: 2, ...extra});
const tool = {id: "t1", name: "fs__read", result: "secret result", state: "done", round: 0, at: 0};
const convo = () => [user("q1", {images: [{kind: "image", name: "a.png", url: "data:image/png;base64,AAA"}], files: [{kind: "file", name: "n.txt", text: "notes"}]}),
                     bot("a1", {reasoning: "thoughts", tools: [tool], meta: "12 tokens", stopped: true, error: "x"}), user("q2"), bot("a2")];

const cases = {
  titles_and_groups() {
    assert.equal(H.chatTitle({title: "Mine", messages: []}), "Mine");
    assert.equal(H.chatTitle({title: "", messages: [user("  first line\nsecond")]}), "first line");
    assert.equal(H.chatTitle({title: "", messages: [user("x".repeat(100))]}).length, H.TITLE_MAX);
    assert.equal(H.chatTitle({title: "", messages: []}), "New chat");
    assert.equal(H.chatTitle({title: "", messages: []}, "Neuer Chat"), "Neuer Chat", "the caller's word for an unnamed chat");
    const now = Date.UTC(2026, 9, 26, 12), day = 86400000;
    const keys = [0, 0.4, 1.5, 5, 20, 40].map((d) => H.groupKey(now - d * day, now));
    assert.deepEqual(keys, ["today", "today", "yesterday", "week", "month", "older"]);
    const a = H.newChat(1, 0.5), b = H.newChat(2, 0.5);
    assert.notEqual(a.id, b.id); assert.deepEqual(a.messages, []);
  },
  filter_searches_titles_and_text() {
    const chats = [{id: "a", title: "the garden", time: 3, messages: [user("watering the tomatoes")]},
                   {id: "b", title: "a chat about code", time: 2, messages: [user("nothing here")]},
                   {id: "c", title: "tomatoes again", time: 1, messages: [user("a different question")]}];
    assert.deepEqual(H.filterChats(chats, "").map((c) => c.id), ["a", "b", "c"], "newest first");
    assert.deepEqual(H.filterChats(chats, " TOMATOES ").map((c) => c.id), ["a", "c"], "title or text, any case");
    assert.deepEqual(H.filterChats(chats, "nothing here").map((c) => c.id), ["b"]);
    assert.deepEqual(H.filterChats(chats, "zzz"), []);
    assert.deepEqual(chats.map((c) => c.id), ["a", "b", "c"], "the caller's list is not reordered");
  },
  clean_keeps_names_only() {
    const clean = H.cleanMessages(convo());
    assert.deepEqual(clean[0].images, [{name: "a.png"}]);
    assert.deepEqual(clean[0].files, [{name: "n.txt"}]);
    assert.ok(!JSON.stringify(clean).includes("data:image") && !JSON.stringify(clean).includes("notes"), "no contents in the browser's store");
    assert.equal(clean[1].text, "a1", "the text stays");
    assert.deepEqual(convo()[0].files, [{kind: "file", name: "n.txt", text: "notes"}], "a copy: the screen keeps its contents");
  },
  rewind_a_question() {
    const m = convo();
    const plan = H.rewind(m, 2);
    assert.deepEqual(plan.keep.map((x) => x.text), ["q1", "a1"]);
    assert.equal(plan.hidden, 2, "the question and its answer");
    assert.equal(plan.draft.text, "q2"); assert.equal(plan.draft.lost, 0);
    const first = H.rewind(m, 0);
    assert.deepEqual(first.keep, [], "the first question: nothing stays, the question goes to the box");
    assert.equal(first.draft.text, "q1"); assert.equal(first.hidden, 4);
    assert.deepEqual(first.draft.images, [{kind: "image", name: "a.png", url: "data:image/png;base64,AAA"}], "attachments with contents come back");
    assert.deepEqual(first.draft.files, [{kind: "file", name: "n.txt", text: "notes"}]);
    assert.equal(m.length, 4, "the list itself is not changed");
  },
  rewind_an_answer() {
    const plan = H.rewind(convo(), 1);
    assert.deepEqual(plan.keep.map((x) => x.text), ["q1", "a1"], "the answer stays and the list ends with it");
    assert.equal(plan.draft, null); assert.equal(plan.hidden, 2);
    assert.equal(H.rewind(convo(), 3).hidden, 0, "the last answer: nothing to hide");
    assert.equal(H.rewind(convo(), 9), null);
  },
  lost_attachments_are_counted() {
    const reloaded = H.cleanMessages(convo());
    assert.equal(H.lostAttachments(reloaded[0]), 2);
    assert.equal(H.lostAttachments(convo()[0]), 0);
    const plan = H.rewind(reloaded, 0);
    assert.equal(plan.draft.lost, 2); assert.deepEqual(plan.draft.images, []); assert.deepEqual(plan.draft.files, []);
    assert.equal(plan.draft.text, "q1", "the text still comes back");
  },
  regenerate_from_the_question() {
    const m = convo();
    assert.deepEqual(H.regenerate(m, 1).keep.map((x) => x.text), ["q1"]);
    assert.equal(H.regenerate(m, 1).hidden, 3);
    assert.deepEqual(H.regenerate(m, 3).keep.map((x) => x.text), ["q1", "a1", "q2"]);
    assert.deepEqual(H.regenerate(m, 2).keep.map((x) => x.text), ["q1", "a1", "q2"], "on the last question itself");
    assert.equal(H.regenerate([bot("orphan")], 0), null, "no question before it");
  },
  edit_an_answer() {
    const plan = H.editAnswer(convo(), 1, "corrected", "Edited");
    assert.equal(plan.keep.length, 2); assert.equal(plan.hidden, 2);
    const a = plan.keep[1];
    assert.deepEqual(a, {role: "assistant", text: "corrected", time: 2, meta: "Edited"}, "no thinking, tools, error, stop mark or stats");
    assert.equal(H.editAnswer(convo(), 0, "x"), null, "only an answer can be edited");
  },
  branch_is_a_copy_with_a_title_that_stays() {
    const original = {id: "c1", title: "", time: 1, messages: convo()};
    const plan = H.rewind(original.messages, 2);
    const b = H.branch(original, plan.keep, plan.keep.length, "Branch of q1", 5, 0.25);
    assert.deepEqual(b.messages.map((x) => x.text), ["q1", "a1"]);
    assert.equal(b.title, "Branch of q1"); assert.deepEqual(b.parent, {id: "c1", title: "q1"});
    assert.notEqual(b.id, "c1");
    b.messages[0].text = "changed"; b.messages[1].tools[0].result = "changed";
    assert.equal(original.messages[0].text, "q1", "the original is untouched");
    assert.equal(original.messages[1].tools[0].result, "secret result");
    assert.equal(H.chatTitle(H.branch(original, [], 0, "Branch of q1"), "x"), "Branch of q1", "a branch at the first message keeps its title");
  },
  history_group_title_filter_and_branch_edge_cases() {
    const now = Date.UTC(2026, 9, 26, 12), day = 86400000;
    assert.equal(H.groupKey(now + 1000, now), "today", "slight future clock skew stays in today, not week");
    assert.equal(H.groupKey(now + 3 * day, now), "today", "future timestamps stay in today");
    assert.equal(H.groupKey(NaN, now), "older", "invalid timestamps fall back to older");
    assert.equal(H.groupKey(undefined, now), "older");
    assert.equal(H.chatTitle({title: "   ", messages: [user("\n\n  First real line\nsecond")]}), "First real line",
                 "whitespace-only title and leading blank lines fall back to the first non-empty line");
    assert.equal(H.chatTitle({title: "   ", messages: [user("\n  \n")]}, "Untitled"), "Untitled");
    const sparse = [{id: "a", title: "old"}, {id: "b", title: "match me", time: 5, messages: [user("hi")]}];
    assert.deepEqual(H.filterChats(sparse, "").map((c) => c.id), ["b", "a"], "missing time sorts behind dated chats");
    assert.deepEqual(H.filterChats(sparse, "match").map((c) => c.id), ["b"], "missing messages array does not throw");
    const orig = {id: "c1", title: "Orig", time: 1, messages: convo()};
    assert.deepEqual(H.branch(orig, orig.messages, -1, "Empty", 5, 0.25).messages, [], "negative end produces empty branch");
  },
};

// ---------------------------------------------------------------- the stub IndexedDB
function makeIdb(hooks = {}, seed = {}) {
  const data = Object.assign({}, seed), stores = {}, calls = {open: 0, close: 0, upgradeneeded: 0, createObjectStore: 0};
  let current = null;
  const request = () => ({result: null, error: null, transaction: current, onsuccess: null, onerror: null});
  const store = {
    put(value) {
      if (hooks.putThrows) throw hooks.putThrows;
      const req = request();
      const tx = current;
      queueMicrotask(() => {
        if (hooks.quota || hooks.reqQuotaOnly) {
          req.error = {name: "QuotaExceededError"};
          req.onerror && req.onerror({target: req});
          if (hooks.reqQuotaOnly) { tx.onerror && tx.onerror({target: req}); tx.onabort && tx.onabort({target: tx}); }
          return;
        }
        if (hooks.abort) return;
        data[value.id] = value; req.result = value; req.onsuccess && req.onsuccess();
      });
      return req;
    },
    delete(key) {
      if (hooks.deleteThrows) throw hooks.deleteThrows;
      const req = request();
      queueMicrotask(() => { if (hooks.quota || hooks.reqQuotaOnly || hooks.abort) return; delete data[key]; req.result = true; req.onsuccess && req.onsuccess(); });
      return req;
    },
    getAll() {
      const req = request();
      queueMicrotask(() => { if (hooks.abort) return; req.result = Object.values(data); req.onsuccess && req.onsuccess(); });
      return req;
    },
  };
  const transaction = () => {
    if (hooks.txThrows) throw hooks.txThrows;
    const t = {error: null, oncomplete: null, onerror: null, onabort: null, objectStore: () => store};
    current = t;
    queueMicrotask(() => {
      if (hooks.reqQuotaOnly) return;
      if (hooks.quota || hooks.abort) { t.error = {name: hooks.quota ? "QuotaExceededError" : hooks.abort}; t.onabort && t.onabort(); }
      else if (t.oncomplete) t.oncomplete();
    });
    return t;
  };
  const db = {
    objectStoreNames: {contains: (n) => n in stores},
    createObjectStore: (n) => { calls.createObjectStore++; stores[n] = store; },
    close: () => { calls.close++; },
    onversionchange: null,
    onclose: null,
    transaction,
  };
  return {open: () => {
    calls.open++;
    if (hooks.throws) throw new Error("private mode");
    const r = {result: db, error: null, onupgradeneeded: null, onsuccess: null, onerror: null, onblocked: null};
    queueMicrotask(() => {
      if (hooks.blocked) { r.onblocked && r.onblocked(); return; }
      if (hooks.newDatabase !== false) { calls.upgradeneeded++; r.onupgradeneeded && r.onupgradeneeded(); }
      r.result = db; r.onsuccess && r.onsuccess();
    });
    return r;
  }, records: data, calls, db};
}
const wait = () => new Promise((r) => setTimeout(r, 10));
const mk = (hooks, seed) => {
  const idb = makeIdb(hooks, seed), problems = [];
  return {idb, problems, store: createChatStore({indexedDB: idb, onProblem: (k) => problems.push(k)})};
};
const chat = (id, extra = {}) => ({id, title: id, time: 1, messages: [user("hi " + id)], ...extra});

Object.assign(cases, {
  async store_fresh_database_creates_the_store_and_reads() {
    const a = mk({}, {c0: chat("c0"), c1: chat("c1")});
    assert.equal(await a.store.start(), true);
    assert.equal(a.idb.calls.upgradeneeded, 1); assert.equal(a.idb.calls.createObjectStore, 1);
    assert.deepEqual((await a.store.all()).map((c) => c.id).sort(), ["c0", "c1"], "the result is read from the request");
    assert.deepEqual(a.problems, []);
  },
  async store_put_and_remove_touch_one_record() {
    const a = mk({}, {c0: chat("c0")});
    await a.store.start();
    a.store.put(chat("c1", {title: "renamed"})); await wait();
    assert.equal(a.idb.records.c1.title, "renamed"); assert.ok(a.idb.records.c0, "the other record is not rewritten");
    a.store.remove("c0"); await wait();
    assert.ok(!("c0" in a.idb.records));
  },
  async store_private_mode_is_memory_only_and_says_so_once() {
    const a = mk({throws: true});
    assert.equal(await a.store.start(), false);
    assert.deepEqual(a.problems, ["memory"]);
    assert.deepEqual(await a.store.all(), []);
    a.store.put(chat("x")); a.store.remove("x");          // no store: nothing to do, nothing thrown
    await a.store.start();
    assert.deepEqual(a.problems, ["memory"], "told once, not on every try");
  },
  async store_missing_object_store_is_memory_only() {
    const a = mk({newDatabase: false});                  // a database already at version 1: no upgrade, no store
    assert.equal(await a.store.start(), false);
    assert.equal(a.idb.calls.createObjectStore, 0);
    assert.deepEqual(a.problems, ["memory"]);
  },
  async store_blocked_open_does_not_hang() {
    const a = mk({blocked: true});
    assert.equal(await a.store.start(), false);
    assert.deepEqual(a.problems, ["memory"]);
  },
  async store_full_storage_warns_once_with_its_own_message() {
    const a = mk({quota: true});
    await a.store.start();
    a.store.put(chat("big")); await wait();
    a.store.put(chat("big2")); await wait();
    assert.deepEqual(a.problems, ["quota"], "one warning, the quota one");
  },
  async store_another_failure_is_not_called_quota() {
    const a = mk({abort: "DataError"});
    await a.store.start();
    a.store.put(chat("bad")); await wait();
    assert.deepEqual(a.problems, ["failed"]);
  },
  async store_a_read_that_aborts_answers_empty() {
    const a = mk({abort: "DataError"}, {c0: chat("c0")});
    await a.store.start();
    assert.deepEqual(await a.store.all(), [], "no hang, no records");
  },
  async store_reuses_open_connection_and_deduplicates_start() {
    const a = mk({}, {c0: chat("c0")});
    assert.deepEqual(await Promise.all([a.store.start(), a.store.start()]), [true, true]);
    assert.equal(a.idb.calls.open, 1, "concurrent start() opens the database once");
    assert.equal(await a.store.start(), true);
    assert.equal(a.idb.calls.open, 1, "toggling the list back on reuses the open connection");
  },
  async store_closes_missing_store_and_handles_versionchange() {
    const missing = mk({newDatabase: false});
    assert.equal(await missing.store.start(), false);
    assert.equal(missing.idb.calls.close, 1, "a database missing the chats store is closed instead of leaked");

    const live = mk({}, {c0: chat("c0")});
    assert.equal(await live.store.start(), true);
    assert.equal(live.store.usable, true);
    assert.equal(typeof live.idb.db.onversionchange, "function");
    live.idb.db.onversionchange();
    assert.equal(live.idb.calls.close, 1, "versionchange closes the connection so other tabs are not blocked");
    assert.equal(live.store.usable, false);
    assert.equal(await live.store.start(), true, "start() can reopen after versionchange");
    assert.equal(live.idb.calls.open, 2);
  },
  async store_handles_sync_transaction_and_request_errors_without_throwing() {
    const invalidState = Object.assign(new Error("closing"), {name: "InvalidStateError"});
    const a1 = mk({});
    await a1.store.start();
    a1.idb.db.transaction = () => { throw invalidState; };
    assert.deepEqual(await a1.store.all(), [], "synchronous transaction throw on read resolves empty");
    assert.equal(a1.store.usable, false, "InvalidStateError on read clears dead db handle");

    const a2 = mk({});
    await a2.store.start();
    a2.idb.db.transaction = () => { throw invalidState; };
    a2.store.put(chat("x"));
    a2.store.remove("x");
    assert.equal(a2.store.usable, false, "InvalidStateError on write clears dead db handle");
    assert.deepEqual(a2.problems, ["failed"]);

    const a3 = mk({});
    await a3.store.start();
    a3.idb.db.transaction = () => { throw invalidState; };
    a3.store.remove("x");
    assert.equal(a3.store.usable, false, "InvalidStateError on remove clears dead db handle");
    assert.deepEqual(a3.problems, ["failed"]);

    const cloneErr = Object.assign(new Error("uncloneable"), {name: "DataCloneError"});
    const b = mk({putThrows: cloneErr});
    await b.store.start();
    b.store.put(chat("bad"));
    assert.equal(b.store.usable, true, "DataCloneError does not tear down a healthy connection");
    assert.deepEqual(b.problems, ["failed"]);

    const q = mk({reqQuotaOnly: true});
    await q.store.start();
    q.store.put(chat("big")); await wait();
    assert.deepEqual(q.problems, ["quota"], "request-level QuotaExceededError is reported as quota even if transaction.error is null");
  },
});

// ---------------------------------------------------------------- chats-ui.js DOM/state tests
function makeUiHarness(storeImpl, kvInit = {}) {
  function makeEl(tag = "div") {
    const listeners = {};
    const el = {
      tagName: tag.toUpperCase(),
      className: "",
      textContent: "",
      innerHTML: "",
      value: "",
      hidden: false,
      disabled: false,
      title: "",
      dataset: {},
      attrs: {},
      children: [],
      parentNode: null,
      setAttribute(k, v) { this.attrs[k] = String(v); },
      addEventListener(t, fn) { (listeners[t] ||= []).push(fn); },
      dispatch(t, ev = {}) { for (const fn of (listeners[t] || [])) fn(ev); },
      appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
      remove() {
        if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((x) => x !== this);
        this.parentNode = null;
      },
      replaceWith(n) { this._replacedBy = n; },
      before() {},
      focus() {},
      select() {},
      scrollIntoView() {},
      querySelector(sel) {
        if (sel === ".chat-item__title") return this._titleBtn || null;
        if (sel === ".history-panel, .history-editor") {
          return this.children.find((c) => c.className === "history-panel" || c.className === "history-editor") || null;
        }
        const idxMatch = /^\[data-i="(\d+)"\]$/.exec(sel);
        if (idxMatch) return this.children.find((c) => String(c.dataset.i) === idxMatch[1]) || null;
        if (sel === "button" || sel === "span" || sel === "label" || sel === "textarea" || sel === "p" || sel.startsWith("[data-edit")) {
          return (this._slots ||= {})[sel] ||= makeEl("button");
        }
        return null;
      },
      querySelectorAll() { return []; },
    };
    return el;
  }
  const els = {
    sidebar: makeEl("aside"),
    "new-btn": makeEl("button"),
    "sidebar-list": makeEl("div"),
    "sidebar-foot": makeEl("div"),
    "sidebar-toggle": makeEl("button"),
    "sidebar-new": makeEl("button"),
    "sidebar-search": makeEl("input"),
    "chat-parent": makeEl("div"),
    composer: makeEl("form"),
    input: makeEl("textarea"),
    chat: makeEl("div"),
  };
  const kv = Object.assign({}, kvInit);
  const toasts = [];
  let renderCount = 0, released = 0;
  const ctx = {
    StrataHistory: H,
    StrataChatStore: {createChatStore: () => storeImpl},
    document: {createElement: (t) => makeEl(t)},
    matchMedia: () => ({matches: false}),
    $: (id) => els[id] || null,
    esc: (s) => String(s),
    icon: (n) => `<svg>${n}</svg>`,
    tr: (_k, d) => (typeof d === "string" ? d : d.other),
    toast: (...args) => toasts.push(args),
    store: {get: (k, d) => (k in kv ? kv[k] : d), set: (k, v) => { kv[k] = v; }},
    settings: {chatList: false, chatEdit: true},
    messages: [],
    attachments: [],
    busy: null,
    pending: null,
    setBusy: () => {},
    renderChat: () => { renderCount++; },
    renderAttachments: () => {},
    autosize: () => {},
    generateReply: () => true,
    releasePending: () => { released++; },
    console, Date, Math,
  };
  vm.createContext(ctx);
  vm.runInContext(CHATS_UI_SRC, ctx, {filename: "chats-ui.js"});
  const read = (expr) => vm.runInContext(expr, ctx);
  return {ctx, els, kv, toasts, makeEl, read, get renderCount() { return renderCount; }, get released() { return released; }};
}

Object.assign(cases, {
  async ui_setChatList_ignores_stale_async_open_and_null_chat_calls() {
    let resolveFirstAll, resolveSecondAll;
    let allCalls = 0;
    const puts = [];
    const storeImpl = {
      start: () => Promise.resolve(true),
      all: () => new Promise((r) => {
        allCalls++;
        if (allCalls === 1) resolveFirstAll = r;
        else resolveSecondAll = r;
      }),
      put: (c) => puts.push(c),
      remove: () => {},
    };
    const h = makeUiHarness(storeImpl);
    h.ctx.messages = [user("keep me")];
    // Case 1: toggle off before chatStore.start() even finishes — openChats bails before calling all().
    const p0 = h.ctx.setChatList(true, true);
    assert.doesNotThrow(() => h.ctx.saveChat());
    assert.doesNotThrow(() => h.ctx.startChat());
    await h.ctx.setChatList(false, true);
    await p0;
    assert.equal(allCalls, 0, "stale openChats stops right after start() without calling all()");
    assert.deepEqual(h.ctx.messages.map((m) => m.text), ["keep me"]);

    // Case 2: toggle off while chatStore.all() is in flight — late resolution must not clobber off-mode chat.
    const p1 = h.ctx.setChatList(true, true);
    await wait();
    assert.equal(allCalls, 1);
    await h.ctx.setChatList(false, true);
    resolveFirstAll([{id: "stale", title: "Stale", time: 1, messages: [user("stale")]}]);
    await p1;
    assert.equal(h.read("listOn"), false);
    assert.equal(h.read("chat"), null);
    assert.deepEqual(h.ctx.messages.map((m) => m.text), ["keep me"], "stale openChats must not clobber off-mode messages");

    // Case 3: rapid toggle on -> off -> on where stale first all() resolves after fresh second all().
    allCalls = 0;
    const r1 = h.ctx.setChatList(true, false);
    await wait();
    await h.ctx.setChatList(false, false);
    const r2 = h.ctx.setChatList(true, false);
    await wait();
    resolveSecondAll([{id: "fresh", title: "Fresh", time: 2, messages: [user("fresh")]}]);
    await r2;
    resolveFirstAll([{id: "stale2", title: "Stale2", time: 1, messages: [user("stale2")]}]);
    await r1;
    assert.equal(h.read("chatId"), "fresh");
    assert.deepEqual(h.ctx.messages.map((m) => m.text), ["fresh"]);
  },
  async ui_openChats_handles_corrupted_records_and_non_array_stored_chat() {
    const storeImpl = {
      start: () => Promise.resolve(true),
      all: () => Promise.resolve([null, {id: "broken", title: "Broken", time: 5}]),
      put: () => {},
      remove: () => {},
    };
    const h = makeUiHarness(storeImpl, {chat: null});
    await h.ctx.setChatList(true, false);
    assert.equal(h.read("chatId"), "broken");
    assert.equal(Array.isArray(h.ctx.messages), true, "missing messages field on stored chat normalizes to an array");
    assert.equal(h.ctx.messages.length, 0);

    const emptyStore = {start: () => Promise.resolve(true), all: () => Promise.resolve([]), put: () => {}, remove: () => {}};
    const h2 = makeUiHarness(emptyStore, {chat: "not-an-array"});
    await h2.ctx.setChatList(true, false);
    assert.equal(Array.isArray(h2.ctx.messages), true, "non-array localStorage chat does not throw");
    assert.equal(h2.ctx.messages.length, 0);
  },
  async ui_delete_and_open_undo_respect_busy_listOn_and_panel_state() {
    const c1 = {id: "c1", title: "One", time: 2, messages: [user("q1"), bot("a1")]};
    const c2 = {id: "c2", title: "Two", time: 1, messages: [user("q2"), bot("a2")]};
    const puts = [];
    const storeImpl = {start: () => Promise.resolve(true), all: () => Promise.resolve([c1, c2]), put: (c) => puts.push(c), remove: () => {}};
    const h = makeUiHarness(storeImpl, {chatId: "c1"});
    await h.ctx.setChatList(true, false);
    h.ctx.deleteChat(h.read("chat"));
    assert.equal(h.read("chatId"), "c2");
    const undo = h.toasts[h.toasts.length - 1][4];

    // While busy, Undo must warn instead of switching chats mid-stream.
    h.ctx.busy = {msg: {}};
    undo.run();
    assert.equal(h.read("chatId"), "c2", "Undo does not switch chats while busy");
    assert.equal(h.toasts[h.toasts.length - 1][0], "warn");
    h.ctx.busy = null;

    // With a rewind panel open on c2, Undo must close panel and release pending before restoring c1.
    const msgEl = h.makeEl("div");
    msgEl.dataset.i = "1";
    h.els.chat.appendChild(msgEl);
    assert.equal(h.ctx.openRewind(1), true);
    assert.ok(h.read("panel") !== null);
    const releasedBefore = h.released;
    undo.run();
    assert.equal(h.read("chatId"), "c1", "Undo restores deleted open chat once idle");
    assert.equal(h.read("panel"), null, "Undo closes open panel instead of leaving it stuck");
    assert.equal(h.released, releasedBefore + 1);

    // Turning list off makes delete Undo and startChat Undo (openChat) no-ops.
    h.ctx.deleteChat(h.read("chat"));
    const undoOff = h.toasts[h.toasts.length - 1][4];
    await h.ctx.setChatList(false, false);
    undoOff.run();
    h.ctx.openChat("c2");
    assert.equal(h.read("chat"), null, "Undo and openChat do not reactivate chat when listOn is false");
  },
  async ui_renameChat_guards_double_click_ime_untouched_empty_and_deleted_blur() {
    const empty = {id: "e1", title: "", time: 2, messages: []};
    const named = {id: "n1", title: "Old", time: 1, messages: [user("hi")]};
    const puts = [];
    const storeImpl = {start: () => Promise.resolve(true), all: () => Promise.resolve([empty, named]), put: (c) => puts.push(c), remove: () => {}};
    const h = makeUiHarness(storeImpl, {chatId: "e1"});
    await h.ctx.setChatList(true, false);
    puts.length = 0;

    // Double-click when .chat-item__title is already gone must not throw.
    const emptyRow = h.makeEl("div");
    assert.doesNotThrow(() => h.ctx.renameChat(emptyRow, h.read("chats")[0]));

    // Blur without editing an empty chat must NOT freeze "New chat" as a custom title.
    const row1 = h.makeEl("div");
    const btn1 = h.makeEl("button");
    row1._titleBtn = btn1;
    const eRef = h.read("chats")[0];
    h.ctx.renameChat(row1, eRef);
    const input1 = btn1._replacedBy;
    input1.dispatch("blur");
    assert.equal(eRef.title, "", "untouched empty chat keeps auto-title instead of freezing 'New chat'");
    assert.equal(puts.length, 0);

    // IME Enter (isComposing: true) must not commit early; real Enter saves changed title.
    const row2 = h.makeEl("div");
    const btn2 = h.makeEl("button");
    row2._titleBtn = btn2;
    const nRef = h.read("chats")[1];
    h.ctx.renameChat(row2, nRef);
    const input2 = btn2._replacedBy;
    input2.value = "Draft";
    input2.dispatch("keydown", {key: "Enter", isComposing: true, preventDefault() {}});
    assert.equal(nRef.title, "Old", "IME composition Enter does not commit rename");
    input2.value = "Renamed";
    input2.dispatch("keydown", {key: "Enter", isComposing: false, preventDefault() {}});
    assert.equal(nRef.title, "Renamed");
    assert.equal(puts.length, 1);

    // Blur firing after the chat was deleted must NOT resurrect it in chatStore.
    puts.length = 0;
    const row3 = h.makeEl("div");
    const btn3 = h.makeEl("button");
    row3._titleBtn = btn3;
    h.ctx.renameChat(row3, nRef);
    const input3 = btn3._replacedBy;
    input3.value = "Ghost";
    h.ctx.deleteChat(nRef);
    input3.dispatch("blur");
    assert.equal(puts.filter((c) => c.id === "n1").length, 0, "deleted chat is not re-written on blur");
  },
  async ui_edit_and_rewind_enforce_role_dom_and_panel_index() {
    const c1 = {id: "c1", title: "One", time: 2, messages: [user("q1"), bot("a1")]};
    const storeImpl = {start: () => Promise.resolve(true), all: () => Promise.resolve([c1]), put: () => {}, remove: () => {}};
    const h = makeUiHarness(storeImpl, {chatId: "c1"});
    await h.ctx.setChatList(true, false);

    // Missing DOM element returns false without throwing.
    assert.equal(h.ctx.editAnswerAt(1), false);
    assert.equal(h.ctx.openRewind(0), false);

    // User message cannot open answer editor even when DOM element exists.
    const el0 = h.makeEl("div"); el0.dataset.i = "0";
    const el1 = h.makeEl("div"); el1.dataset.i = "1";
    h.els.chat.appendChild(el0);
    h.els.chat.appendChild(el1);
    assert.equal(h.ctx.editAnswerAt(0), false, "cannot edit a user message");
    assert.equal(h.read("panel"), null);

    // Rewind panel rejects mismatched index on rewindHere / branchHere.
    assert.equal(h.ctx.openRewind(1), true);
    assert.equal(h.ctx.rewindHere(0), false, "mismatched index rejected");
    assert.equal(h.ctx.branchHere(0), false, "mismatched index rejected");
    assert.equal(h.ctx.rewindHere(1), true);
  },
});

(async () => {
  const name = process.argv[2];
  const run = name ? [[name, cases[name]]] : Object.entries(cases);
  if (name && !cases[name]) throw new Error("unknown test " + name);
  for (const [n, fn] of run) { await fn(); console.log("ok " + n); }
})().catch((e) => { console.error(e); process.exitCode = 1; });
