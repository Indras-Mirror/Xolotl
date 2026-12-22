/* Web UI language support.

   Each locale is a dictionary file (web/i18n-<code>.js) in the
   XOLOTL_LOCALES shape. Every dictionary is loaded with a classic
   <script> tag before this file; all of them run before the deferred
   app/monitor scripts, so BTI18N is ready when they start. This file
   selects the locale and builds BTI18N from its dictionary.

   The locale is the one stored in localStorage under xolotl-lang, else
   the browser's language when a dictionary exists for it, else English.
   The top bar's "..." menu (topbar.js) lists one language per dictionary,
   named by its name field; BTI18N.setLang stores the choice and switches in place, with no reload: every dictionary is already
   loaded, so it swaps the active one, sets <html lang> and <html dir>, re-applies the data-i18n markup and then tells each subscriber.

   The one "language changed" signal is BTI18N.onChange(fn): fn(code) runs after every switch, and returns an unsubscribe function.
   A module that builds markup from its own state subscribes once and redraws from that state (and its strings, read through t() at
   draw time, so nothing keeps a translated string across a switch). Static markup carries data-i18n instead; BTI18N.apply(root)
   fills a subtree, and runs over the whole page on every switch.

   Static labels opt in with data-i18n (text) or data-i18n-title /
   data-i18n-placeholder / data-i18n-aria-label (attributes). Dynamic
   strings go through BTI18N.t(key, params): one whole sentence per key
   with named {placeholders}, plain text only. Markup stays in the
   calling code, which passes the result through esc() before it goes
   into html; values are inserted into the sentence, so other languages
   can reorder words freely. */
'use strict';
(function () {
  var locales = window.XOLOTL_LOCALES || {};
  var tags = { en: 'en-US', ar: 'ar-u-nu-latn', es: 'es-ES', fr: 'fr-FR', it: 'it-IT', ko: 'ko-KR', ru: 'ru-RU', tr: 'tr-TR', zh: 'zh-CN' };
  // right-to-left languages: <html dir> follows the language, and the page's stylesheet mirrors its layout under [dir="rtl"]
  var rtl = { ar: true };
  var stored = localStorage.getItem('xolotl-lang');
  var browser = (navigator.language || '').toLowerCase().split('-')[0];
  var lang = locales[stored] ? stored : locales[browser] ? browser : 'en';
  var dict = locales[lang];
  var listeners = [];

  window.BTI18N = {
    lang: lang,
    tag: tags[lang],
    t: function (key, params) {
      var s = (dict.strings && dict.strings[key]) || key;
      if (params) s = s.replace(/\{(\w+)\}/g, function (m, k) { return params[k] != null ? params[k] : m; });
      return s;
    },
    stateLabel: function (state) {
      var label = dict.states && dict.states[state];
      if (label) return label;
      var base = state || 'idle';
      return base.charAt(0).toUpperCase() + base.slice(1);
    },
    num: function (v, digits) {
      return new Intl.NumberFormat(this.tag, { minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0 }).format(v);
    },
    date: function (ts, opts) { return new Date(ts).toLocaleDateString(this.tag, opts); },
    // the language list of the top bar's menu: one entry per loaded dictionary, named by the dictionary itself
    names: Object.keys(tags).filter(function (c) { return locales[c]; }).reduce(function (o, c) { o[c] = locales[c].name; return o; }, {}),
    onChange: function (fn) {
      listeners.push(fn);
      return function () { var i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
    },
    apply: function (root) { apply(root || document); },
    setLang: function (code) {
      if (!locales[code] || code === lang) return;
      localStorage.setItem('xolotl-lang', code);
      lang = code; dict = locales[code];
      window.BTI18N.lang = code; window.BTI18N.tag = tags[code];
      document.documentElement.lang = code;
      document.documentElement.dir = rtl[code] ? 'rtl' : 'ltr';
      apply(document);
      listeners.slice().forEach(function (fn) {
        try { fn(code); } catch (e) { console.error(e); }
      });
    }
  };

  // text and attributes of one element and of everything under it; the text of an element holding only text (or nothing) is replaced
  function apply(root) {
    var one = function (el, attr) {
      var key = el.getAttribute(attr);
      if (attr === 'data-i18n') {
        if (el.childNodes.length === 0 || (el.childNodes.length === 1 && el.firstChild.nodeType === 3)) el.textContent = window.BTI18N.t(key);
      } else el.setAttribute(attr.slice(10), window.BTI18N.t(key));
    };
    ['data-i18n', 'data-i18n-title', 'data-i18n-placeholder', 'data-i18n-aria-label'].forEach(function (attr) {
      if (root.nodeType === 1 && root.hasAttribute(attr)) one(root, attr);
      root.querySelectorAll('[' + attr + ']').forEach(function (el) { one(el, attr); });
    });
  }

  document.documentElement.lang = lang;
  document.documentElement.dir = rtl[lang] ? 'rtl' : 'ltr';
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', function () { apply(document); });
  else apply(document);
})();
