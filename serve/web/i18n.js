// serve/web/i18n.js - the web page's translations.
//
// The English text sits in the code, next to the key:  tr("chat.rewind", "Rewind to here")  and
// tr("chat.hidden", {one: "{n} message hidden", other: "{n} messages hidden"}, {n: 3}).  Static page text is marked
// data-i18n="key" (also data-i18n-title, data-i18n-label, data-i18n-placeholder) and holds its English text in the HTML.
// So the page reads fine with no catalog at all.  Every other language is a catalog, serve/web/locales/<lang>.json
// (a flat {"key": "text"} object; a plural is {"one": "...", "other": "..."}, the CLDR names of the language).
// serve/test_web_i18n.py keeps the catalogs complete: same keys as the English text in the code, same {placeholders}.
//
// The language is the user's choice (About > Settings), kept in this browser.  Nothing is chosen for them from the
// browser's language: a page that is translated in part would mix two languages.
"use strict";
(function (root) {
  // [code, the language's own name].  A new language is a locales/<code>.json file plus one line here.
  const LANGUAGES = [["en", "English"], ["de", "Deutsch"], ["fr", "Français"], ["es", "Español"], ["ja", "日本語"], ["ko", "한국어"],
                     ["pt", "Português"], ["ru", "Русский"], ["zh", "中文"]];
  let lang = "en", catalog = null, rules = null, enRules = null, switchSeq = 0;

  const has = (o, k) => o != null && Object.prototype.hasOwnProperty.call(o, k);
  const pluralRulesFor = (code) => {
    try { return new Intl.PluralRules(code); } catch (e) { return null; }
  };
  const fill = (s, vars) => String(s).replace(/\{(\w+)\}/g, (m, k) => (vars && has(vars, k) && vars[k] != null ? String(vars[k]) : m));
  function pick(entry, vars, pr) {
    if (Array.isArray(entry)) return undefined;
    if (entry && typeof entry === "object") {
      const n = vars && vars.n != null ? Number(vars.n) : 1;
      let cat = "other";
      try {
        const active = pr || rules || pluralRulesFor(lang === "en" ? "en" : lang);
        if (active) cat = active.select(n);
      } catch (e) { /* other */ }
      if (has(entry, cat) && entry[cat] != null) return entry[cat];
      if (has(entry, "other") && entry.other != null) return entry.other;
      if (has(entry, "one") && entry.one != null) return entry.one;
      return undefined;
    }
    return entry;
  }
  // tr(key, english, vars): the catalog's text for the chosen language, else the English text in the code
  function tr(key, english, vars) {
    const own = catalog && has(catalog, key) ? catalog[key] : undefined;
    let text = own != null ? pick(own, vars, rules) : undefined;
    if (text == null) {
      if (!enRules) enRules = pluralRulesFor("en");
      text = pick(english, vars, enRules);
    }
    return fill(text == null ? key : text, vars);
  }

  // marked page text: the English text is read once from the HTML and kept, so switching back restores it
  const ATTRS = [["data-i18n", null], ["data-i18n-title", "title"], ["data-i18n-label", "aria-label"],
                 ["data-i18n-placeholder", "placeholder"]];
  function apply(scope) {
    const doc = scope || root.document;
    if (!doc || !doc.querySelectorAll) return;
    for (const [mark, attr] of ATTRS) {
      for (const el of doc.querySelectorAll(`[${mark}]`)) {
        const key = el.getAttribute(mark);
        const slot = "en_" + mark.replace(/[^a-z]/g, "");
        if (el.dataset[slot] === undefined) el.dataset[slot] = attr ? (el.getAttribute(attr) || "") : el.textContent;
        const text = tr(key, el.dataset[slot]);
        if (attr) el.setAttribute(attr, text); else el.textContent = text;
      }
    }
    if (root.document && root.document.documentElement) root.document.documentElement.lang = lang;
  }

  const known = (code) => LANGUAGES.some((l) => l[0] === code);
  // load a catalog; English, or a catalog that cannot be read, leaves the English text in the code
  async function setLanguage(code) {
    const seq = ++switchSeq;
    code = known(code) ? code : "en";
    let next = null;
    if (code !== "en") {
      try {
        const r = await root.fetch(`web/locales/${code}.json`);
        const j = r.ok ? await r.json() : null;
        if (j && typeof j === "object" && !Array.isArray(j)) next = j;
      } catch (e) { /* the English text stays */ }
      if (!next) code = "en";
    }
    if (seq !== switchSeq) return lang;
    lang = code; catalog = next; rules = pluralRulesFor(lang);
    apply();
    return lang;
  }

  const api = {LANGUAGES, tr, apply, setLanguage, get lang() { return lang; }, fill, pick};
  root.StrataI18n = api;
  root.tr = tr;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
