// serve/web/chatstore.js - the saved chats, kept in this browser (IndexedDB, database "strata", store "chats", one record per
// chat). Ported from PR #1787 by Scotty-Hudson. A chat can be several megabytes and localStorage holds about 5 MB for the whole
// page, so the chats live here and only small keys (which chat is open, the settings) stay in localStorage. Nothing goes to the
// server: the server has no endpoint for chats and never sees a title.
//
// Where the browser will not keep it (a private window, a blocked or full store) the list lives in memory for the visit, and
// onProblem(kind) tells the page once: "memory" (no store), "quota" (full), "failed" (a write the browser refused).
"use strict";
(function (root) {
  function createChatStore({indexedDB: idb = root.indexedDB, onProblem = () => {}} = {}) {
    let db = null, opening = null, told = false;
    const problem = (kind) => { if (!told) { told = true; onProblem(kind); } };
    const closeQuietly = (d) => { if (d && typeof d.close === "function") try { d.close(); } catch (_) {} };

    function open() {
      return new Promise((resolve) => {
        let r;
        try { r = idb.open("strata", 1); } catch (e) { resolve(null); return; }       // private mode: memory only
        r.onupgradeneeded = () => {
          const d = r.result;
          if (!d.objectStoreNames.contains("chats")) d.createObjectStore("chats", {keyPath: "id"});
        };
        // a database already at version 1 does not run onupgradeneeded, so the store may not be there
        r.onsuccess = () => {
          const d = r.result;
          if (!d || !d.objectStoreNames.contains("chats")) { closeQuietly(d); resolve(null); return; }
          d.onversionchange = () => { closeQuietly(d); if (db === d) db = null; };
          d.onclose = () => { if (db === d) db = null; };
          resolve(d);
        };
        r.onerror = () => resolve(null);
        r.onblocked = () => resolve(null);          // another tab holds an older version of the database
      });
    }
    // true when the store is there; false: memory only (and the page has been told)
    async function start() {
      if (db) return true;
      if (!opening) opening = open().finally(() => { opening = null; });
      db = await opening;
      if (!db) problem("memory");
      return !!db;
    }
    function all() {
      return new Promise((resolve) => {
        if (!db) { resolve([]); return; }
        let req;
        try {
          // the result is on the request, not on the store: reading it at oncomplete gives nothing
          req = db.transaction("chats", "readonly").objectStore("chats").getAll();
        } catch (e) {
          if (e && e.name === "InvalidStateError") db = null;
          resolve([]);
          return;
        }
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => resolve([]);
        if (req.transaction) req.transaction.onabort = () => resolve([]);        // an aborted read fires abort, not error: do not hang
      });
    }
    // a request that fails because the storage is full aborts the transaction, so it fires abort rather than error
    function watch(t, req) {
      const isQuota = (e) => {
        const err = (e && e.target && e.target.error) || (t && t.error) || (req && req.error);
        return !!(err && err.name === "QuotaExceededError");
      };
      const warn = (e) => problem(isQuota(e) ? "quota" : "failed");
      if (req) req.onerror = warn;
      t.onerror = warn; t.onabort = warn;
    }
    function write(op) {
      if (!db) return;
      try {
        const t = db.transaction("chats", "readwrite");
        const req = op(t.objectStore("chats"));
        watch(t, req);
      } catch (e) {
        if (e && e.name === "InvalidStateError") db = null;
        problem(e && e.name === "QuotaExceededError" ? "quota" : "failed");
      }
    }
    function put(chat) { write((s) => s.put(chat)); }     // one record per chat: not the whole list for one message
    function remove(id) { write((s) => s.delete(id)); }
    return {start, all, put, remove, get usable() { return !!db; }};
  }
  const api = {createChatStore};
  root.StrataChatStore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
