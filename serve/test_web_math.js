// Chat math (serve/web/math.js + math-adapter.js + the vendored KaTeX), run in Node.
//   node serve/test_web_math.js      (serve/test_web_math.py runs it too and skips when node is missing)
//
// 1. where a formula starts and ends (prices, code, links, half-written formulas);
// 2. the Markdown step: the model's text is escaped, a formula's source only ever reaches the page escaped;
// 3. drawing: a stub adapter and a stub DOM (order, cache, stale answers, errors, size limit);
// 4. safety: the REAL vendored KaTeX with the adapter's options, fed hostile formulas.
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");

const web = path.join(__dirname, "web");
const math = require(path.join(web, "math.js"));
const {split} = math;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const unesc = (s) => s.replace(/&(amp|lt|gt|quot|#39);/g, (m, k) => ({amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'"}[k]));
const sources = (text) => split(text).filter((p) => p.source !== undefined).map((p) => [p.source, p.display]);

const cases = {
  split_delimiters() {
    assert.deepEqual(sources("a $x^2$ b"), [["x^2", false]]);
    assert.deepEqual(sources("a \\(x+1\\) b"), [["x+1", false]]);
    assert.deepEqual(sources("a $$\\int_0^1 f$$ b"), [["\\int_0^1 f", true]]);
    assert.deepEqual(sources("a \\[\\sum_i i\\] b"), [["\\sum_i i", true]]);
    assert.deepEqual(sources("$$\nx = 1\n$$"), [["\nx = 1\n", true]], "display math may span lines");
    assert.deepEqual(sources("$a$ and $b$"), [["a", false], ["b", false]]);
    // the text around a formula is kept whole
    assert.equal(split("a $x$ b").map((p) => p.raw).join(""), "a $x$ b");
  },
  split_not_math() {
    for (const text of ["It costs $5.", "$5 and $10", "from $5 to $10 each", "$ 5 $", "a $ b", "price: $1,000", "cost $5 USD, $6 EUR",
                        "no formula here", "\\$x\\$", "a \\( unfinished", "100$"]) {
      assert.deepEqual(sources(text), [], text);
    }
    assert.deepEqual(sources("`$x$` and ```\n$$y$$\n```"), [], "code is code");
    assert.deepEqual(sources("```js\nlet a = '$x$'\n```\n$z$"), [["z", false]], "a closed fence ends");
    assert.deepEqual(sources("~~~\n\\(a\\)\n~~~"), [], "tilde fences too");
    assert.deepEqual(sources("[x](https://example.com/$a$/b) $c$"), [["c", false]], "a link target is not math");
  },
  split_streaming() {
    const parts = split("see $$x^2 + ");
    assert.equal(parts.length, 2);
    assert.equal(parts[1].incomplete, true, "a formula still being written is plain text");
    assert.equal(parts[1].source, undefined);
    assert.equal(split("```\n$$never closed").filter((p) => p.source !== undefined).length, 0, "an open fence swallows the rest");
    for (const streaming of ["see $5 + ", "see $5 * ", "see $5/2", "see $5(x", "see $5*x"]) {
      const p = split(streaming);
      assert.equal(p[p.length - 1].incomplete, true, "streaming math stays incomplete: " + streaming);
    }
  },
  split_fences_links_and_prices() {
    // Backtick fences cannot contain backticks in their info string (CommonMark / app.js); tilde fences can.
    assert.deepEqual(sources("```a `` b``` gives $x^2$\nAnd $y^2$"), [["x^2", false], ["y^2", false]]);
    assert.deepEqual(sources("```$x$```\n$y$"), [["y", false]]);
    assert.deepEqual(sources("~~~`js`\n$x$\n~~~\n$y$"), [["y", false]]);
    assert.deepEqual(sources("```js\r\n$x$\r\n```\r\n```py\r\n$w$\r\n```\r\n$z$"), [["z", false]]);
    // Link targets with balanced parentheses (e.g. Wikipedia URLs) stay opaque; unclosed links stop at whitespace.
    assert.deepEqual(sources("[w](https://en.wikipedia.org/wiki/Foo_(bar)_$x$) $y$"), [["y", false]]);
    assert.deepEqual(sources("[w](https://example.com/a_(b_$x$_c)) $y$"), [["y", false]]);
    assert.deepEqual(sources("see [w](https://example.com/unclosed_(foo and $y$"), [["y", false]]);
    // Prices next to parenthesized/bracketed/dashed/slashed inline math do not steal the opening $.
    assert.deepEqual(sources("It costs $5 ($x+1$)"), [["x+1", false]]);
    assert.deepEqual(sources("It costs $5 [$x+1$]"), [["x+1", false]]);
    assert.deepEqual(sources("It costs $5—$x+1$"), [["x+1", false]]);
    assert.deepEqual(sources("It costs $5/$x$"), [["x", false]]);
    assert.deepEqual(sources("It costs $5 ($x$) and $y$"), [["x", false], ["y", false]]);
    // Genuine closed inline formulas near punctuation, primes, intervals, or leading digits stay math.
    assert.deepEqual(sources("符号$($和$)$"), [["(", false], [")", false]]);
    assert.deepEqual(sources("$[0, 1[$和$[1, 2]$"), [["[0, 1[", false], ["[1, 2]", false]]);
    assert.deepEqual(sources("$x'$-axis and $y$"), [["x'", false], ["y", false]]);
    assert.deepEqual(sources("$5!$ and $5, 6$ and $5 (x+1)$ and $5:3$ and $5/2$ and $5+x$"),
                     [["5!", false], ["5, 6", false], ["5 (x+1)", false], ["5:3", false], ["5/2", false], ["5+x", false]]);
    // Unclosed prices followed by prose punctuation or Markdown emphasis do not swallow the rest of the message.
    const boldFmt = (t) => esc(t).replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>");
    for (const [text, want] of [
      ["Costs $5 (tax) and **bold**", "<strong>bold</strong>"],
      ["It costs $5. **Great**", "<strong>Great</strong>"],
      ["It costs $5.50. **Great**", "<strong>Great</strong>"],
      ["(about $5) and **bold**", "<strong>bold</strong>"],
      ["Costs $5/month and **bold**", "<strong>bold</strong>"],
      ["Costs $5! **Great**", "<strong>Great</strong>"],
      ["Costs $5: **Great**", "<strong>Great</strong>"],
      ["Costs $5, **Great**", "<strong>Great</strong>"],
      ["Costs **$5** and **more**", "<strong>$5</strong> and <strong>more</strong>"],
      ["Costs *$5* and **more**", "<em>$5</em> and <strong>more</strong>"],
    ]) {
      assert.equal(split(text).some((p) => p.incomplete), false, "price should not be incomplete: " + text);
      assert.ok(math.markdown(text, boldFmt).includes(want), text + " -> " + math.markdown(text, boldFmt));
    }
  },
  markdown_escapes_everything() {
    const fmt = (t) => `<p>${esc(t)}</p>`;
    const html = math.markdown("hi <b>there</b> $x<y>\"'$ and <script>alert(1)</script>", fmt);
    assert.ok(html.includes("&lt;b&gt;there&lt;/b&gt;") && html.includes("&lt;script&gt;"), "the model's own tags are escaped");
    assert.ok(!/<script|<b>/.test(html), html);
    // the source sits in one attribute, URL-encoded, and as escaped text
    const m = /data-math="([^"]*)"/.exec(html);
    assert.ok(m, html);
    assert.equal(decodeURIComponent(unesc(m[1])), "x<y>\"'", "the attribute (as the browser reads it) holds the source");
    assert.ok(!m[1].includes("<") && !m[1].includes('"'));
    assert.ok(html.includes("$x&lt;y&gt;&quot;&#39;$"), "the visible fallback is the escaped source");
    // an attribute break-out in the source stays in the attribute
    const evil = math.markdown('$x" onmouseover="alert(1)$', fmt);
    assert.equal((evil.match(/<span/g) || []).length, 1);
    const tag = /<span ([^>]*)>/.exec(evil)[1];
    assert.deepEqual([...tag.matchAll(/(?:^|\s)([\w-]+)="/g)].map((x) => x[1]), ["class", "data-math", "data-display"], "no attribute of the model's");
  },
  markdown_keeps_source_text() {
    const text = "a $x$ and \\(y\\)";
    const seen = [];
    math.markdown(text, (t) => { seen.push(t); return t; });
    assert.equal(text, "a $x$ and \\(y\\)", "strings are values, but the function must also not need a copy");
    assert.ok(!/\$x\$|\\\(y\\\)/.test(seen[0]), "the Markdown step sees placeholders, not formulas");
    // a message that contains the placeholder word itself is not confused
    const html = math.markdown("STRATAMATHPLACEHOLDER0END and $x$", (t) => t);
    assert.ok(html.startsWith("STRATAMATHPLACEHOLDER0END and <span"), html);
  },
  async hydrate_with_a_stub_adapter() {
    const calls = [];
    class Slot {
      constructor(source, display) { this.dataset = {math: encodeURIComponent(source), display: display ? "1" : "0"}; this.children = []; this.title = ""; }
      replaceChildren(c) { this.children = [c]; }
    }
    const box = (slots) => ({querySelectorAll: () => slots, contains: (s) => slots.includes(s)});
    const mk = (tag) => ({tag, cloneNode() { return {tag, cloned: true}; }});
    globalThis.StrataMathAdapter = {
      async initialize() { calls.push("init"); },
      async render(source, {display}) {
        calls.push("render " + source);
        if (source === "bad") return {ok: false, reason: "invalid"};
        return {ok: true, element: mk(source)};
      },
    };
    math.reset();
    const a = new Slot("x", false), b = new Slot("bad", false), c = new Slot("x", true);
    const container = box([a, b, c]);
    math.hydrate(container);
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(calls, ["init", "render x", "render bad", "render x"], "one at a time, started once");
    assert.equal(a.children[0].tag, "x"); assert.equal(c.children[0].tag, "x");
    assert.equal(b.dataset.mathError, "invalid"); assert.ok(b.children.length === 0, "a bad formula stays source text");
    assert.match(b.title, /invalid/);
    // drawn before: placed at once (no flicker while an answer streams), without another render
    const again = new Slot("x", false);
    math.hydrate(box([again]));
    assert.equal(again.children[0].tag, "x", "placed synchronously from the cache");
    assert.equal(calls.length, 4);
    // an answer that was replaced while a formula was drawn does not get the old drawing
    const old = new Slot("slow", false);
    const stale = box([old]);
    globalThis.StrataMathAdapter.render = async (s) => { await new Promise((r) => setTimeout(r, 15)); return {ok: true, element: mk(s)}; };
    math.hydrate(stale);
    math.hydrate(box([])); // a different container is a different generation; the same container is bumped below
    stale._mathGeneration++;
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(old.children.length, 0, "stale generation ignored");
    // a formula over 16 KiB is not drawn, and no adapter means source text
    assert.deepEqual(await math.result("x".repeat(20000), false), {ok: false, reason: "limit"});
    math.reset(); delete globalThis.StrataMathAdapter;
    assert.deepEqual(await math.result("y", false), {ok: false, reason: "unavailable"});
    math.reset(); globalThis.StrataMathAdapter = {initialize: async () => { throw new Error("no engine"); }, render: async () => ({ok: true})};
    assert.deepEqual(await math.result("z", false), {ok: false, reason: "unavailable"}, "an engine that cannot start leaves the source");
    delete globalThis.StrataMathAdapter;
  },
  async retry_after_transient_unavailable_and_clear_timer() {
    const mk = (tag) => ({tag, cloneNode() { return {tag, cloned: true}; }});
    class Slot {
      constructor(source, display) { this.dataset = {math: encodeURIComponent(source), display: display ? "1" : "0"}; this.children = []; this.title = ""; }
      replaceChildren(c) { this.children = [c]; }
    }
    const box = (slots) => ({querySelectorAll: () => slots, contains: (s) => slots.includes(s)});

    // Missing adapter is transient: once registered, the same formula can be drawn without reset().
    math.reset();
    delete globalThis.StrataMathAdapter;
    assert.deepEqual(await math.result("a", false), {ok: false, reason: "unavailable"});

    // A transient initialize() failure does not poison later calls or pin "unavailable" in the cache,
    // and the 10 s initialization timer is cleared once initialize() settles.
    let initCalls = 0, renderCalls = 0;
    const activeTimers = new Set();
    const realSetTimeout = globalThis.setTimeout, realClearTimeout = globalThis.clearTimeout;
    globalThis.setTimeout = (fn, ms, ...args) => {
      const id = realSetTimeout(fn, ms, ...args);
      if (ms >= 1000) activeTimers.add(id);
      return id;
    };
    globalThis.clearTimeout = (id) => { activeTimers.delete(id); return realClearTimeout(id); };
    try {
      globalThis.StrataMathAdapter = {
        async initialize() {
          initCalls++;
          if (initCalls === 1) throw new Error("transient load error");
        },
        async render(source) {
          renderCalls++;
          if (source === "bad") return {ok: false, reason: "invalid"};
          return {ok: true, element: mk(source)};
        },
      };
      const slot = new Slot("a", false);
      math.hydrate(box([slot]));
      await new Promise((r) => realSetTimeout(r, 20));
      assert.equal(initCalls, 1, "missing-adapter result was not cached, so initialize() runs");
      assert.equal(slot.dataset.mathError, "unavailable");
      assert.equal(activeTimers.size, 0, "failed init must clear its deadline timer");

      // Re-hydrating after recovery retries initialize(), renders the same formula, and clears stale error state.
      math.hydrate(box([slot]));
      await new Promise((r) => realSetTimeout(r, 20));
      assert.equal(initCalls, 2);
      assert.equal(slot.children[0].tag, "a");
      assert.equal(slot.dataset.mathError, undefined);
      assert.equal(slot.title, "");
      assert.equal(activeTimers.size, 0, "successful init must clear its deadline timer");

      // Permanent invalid-formula results remain cached (rendered only once).
      const before = renderCalls;
      assert.deepEqual(await math.result("bad", false), {ok: false, reason: "invalid"});
      assert.deepEqual(await math.result("bad", false), {ok: false, reason: "invalid"});
      assert.equal(renderCalls, before + 1);
    } finally {
      globalThis.setTimeout = realSetTimeout;
      globalThis.clearTimeout = realClearTimeout;
      delete globalThis.StrataMathAdapter;
      math.reset();
    }
  },
  async adapter_initialize_cleans_up_and_reuses_css_on_retry() {
    const adapter = require(path.join(web, "math-adapter.js"));
    const headLinks = [];
    const origDoc = globalThis.document, origKatex = globalThis.katex, origScript = math.script;
    let cssMode = "fail", scriptMode = "fail", scriptCalls = 0;
    globalThis.document = {
      createElement(tag) {
        assert.equal(tag, "link");
        const el = {tag, dataset: {}, remove() { const idx = headLinks.indexOf(el); if (idx >= 0) headLinks.splice(idx, 1); }};
        return el;
      },
      querySelector(sel) {
        if (sel === "link[data-katex-ready]") return headLinks.find((l) => l.dataset.katexReady) || null;
        return null;
      },
      head: {
        append(el) {
          headLinks.push(el);
          queueMicrotask(() => {
            if (cssMode === "fail") el.onerror(new Error("css failed"));
            else el.onload();
          });
        },
      },
    };
    delete globalThis.katex;
    math.script = async () => {
      scriptCalls++;
      if (scriptMode === "fail") throw new Error("script failed");
      globalThis.katex = {};
    };
    try {
      await assert.rejects(() => adapter.initialize());
      assert.equal(headLinks.length, 0, "failed stylesheet link is removed from document.head");

      cssMode = "ok"; scriptMode = "fail";
      await assert.rejects(() => adapter.initialize());
      assert.equal(headLinks.length, 1, "loaded stylesheet stays marked ready even if script fails");
      assert.equal(headLinks[0].dataset.katexReady, "1");

      scriptMode = "ok";
      await adapter.initialize();
      assert.equal(headLinks.length, 1, "retry reuses the ready stylesheet instead of appending a duplicate");
      assert.equal(scriptCalls, 3);
    } finally {
      math.script = origScript;
      if (origDoc === undefined) delete globalThis.document; else globalThis.document = origDoc;
      if (origKatex === undefined) delete globalThis.katex; else globalThis.katex = origKatex;
    }
  },
  katex_options_are_the_safe_ones() {
    const {OPTIONS} = require(path.join(web, "math-adapter.js"));
    assert.equal(OPTIONS.trust, false, "no \\href, \\url, \\includegraphics, \\htmlClass ...");
    assert.equal(OPTIONS.throwOnError, true, "an error returns the source, not a red error box");
    assert.ok(OPTIONS.maxExpand <= 1000 && OPTIONS.maxSize <= 20, "macro loops and huge sizes are cut");
  },
  katex_hostile_input() {
    const katex = require(path.join(web, "vendor", "katex", "dist", "katex.min.js"));
    const {OPTIONS} = require(path.join(web, "math-adapter.js"));
    const draw = (src, display = false) => katex.renderToString(src, {...OPTIONS, displayMode: display, macros: {}});
    // with trust off these commands are not run: KaTeX draws the command's name in red, as text. There is no link, picture,
    // style, id, class or data attribute of the model's making in the result.
    const mathml = (h) => h.replace(/<annotation[^>]*>[\s\S]*?<\/annotation>/g, "");
    for (const [src, name] of [["\\href{javascript:alert(1)}{click}", "\\href"], ["\\url{javascript:alert(1)}", "\\url"],
                               ["\\href{https://example.com}{x}", "\\href"], ["\\includegraphics{https://example.com/p.png}", "\\includegraphics"],
                               ["\\htmlClass{evil}{b}", "\\htmlClass"], ["\\htmlId{evil}{b}", "\\htmlId"],
                               ["\\htmlStyle{color:red}{b}", "\\htmlStyle"], ["\\htmlData{evil=1}{b}", "\\htmlData"]]) {
      const html = mathml(draw(src));
      assert.ok(html.includes(`<mtext>${name}</mtext>`), src + " is drawn as its own name: " + html.slice(0, 200));
      assert.ok(!/<a\b|<img\b|href=|src=|javascript:|evil|id="|data-evil|color:red/i.test(html), src + " -> " + html);
    }
    for (const src of ["<img src=x onerror=alert(1)>", "\\text{<script>alert(1)</script>}", "a < b > c \\& d \" '",
                       "\\text{</span><img src=x onerror=alert(1)>}", "\\mathrm{javascript:alert(1)}", "x_{<svg onload=alert(1)>}"]) {
      const html = draw(src);
      // the output may contain the text, but only as text: no tag the model wrote exists
      assert.ok(!/<(img|script|svg|iframe|a)\b/i.test(html.replace(/<annotation[^>]*>[\s\S]*?<\/annotation>/g, "")), src + " -> " + html);
      const tags = (html.match(/<[a-zA-Z][^>]*>/g) || []).join(" ");
      assert.ok(!/\son\w+\s*=|javascript:|\ssrc\s*=|\shref\s*=/i.test(tags), "no event handler, link or source in any tag: " + src);
    }
    // the TeX source is kept in an <annotation> as escaped text, never as markup
    const kept = draw("<img src=x onerror=alert(1)>");
    assert.ok(!kept.includes("<img"), kept);
    // limits
    assert.throws(() => draw("\\def\\a{\\a\\a}\\a"), /expansion|Too many/i, "a macro loop is cut");
    const rule = mathml(draw("\\rule{100em}{100em}"));
    assert.ok(rule.includes("20em") && !rule.includes("100em"), "a huge rule is cut to maxSize");
    // macros are not shared between formulas
    draw("\\gdef\\foo{1}\\foo");
    assert.throws(() => draw("\\foo"), /Undefined control sequence/);
    // and a good formula still draws
    assert.match(draw("\\frac{a}{b} + \\sqrt{x}"), /class="katex"/);
  },
};

(async () => {
  const name = process.argv[2];
  const run = name ? [[name, cases[name]]] : Object.entries(cases);
  if (name && !cases[name]) throw new Error("unknown test " + name);
  for (const [n, fn] of run) { await fn(); console.log("ok " + n); }
})().catch((e) => { console.error(e); process.exitCode = 1; });
