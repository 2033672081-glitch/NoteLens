/* IKAYAS OMR 10-Language Frontend i18n Engine (with Arabic RTL + score-LTR isolation) */
(function () {
  "use strict";

  const STORAGE_KEY = "ikayas_ui_lang";
  const SKIP_TEXT_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "CODE", "SVG", "CANVAS", "TEXTAREA"]);
  const SKIP_ATTR_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "SVG", "CANVAS"]);
  const SKIP_IDS = new Set([
    "uiLangSelect",
    "previewScoreHost",
    "previewSvgWrap",
    "activeTaskRunId",
  ]);
  const ATTRS = ["title", "placeholder", "aria-label", "alt", "data-tip"];
  const ZH_RE = /[\u4e00-\u9fff]/;

  const origTextMap = new WeakMap();
  const lastTextMap = new WeakMap();
  const origAttrMap = new WeakMap();
  const lastAttrMap = new WeakMap();

  const state = {
    lang: "zh-CN",
    meta: { code: "zh-CN", native_name: "简体中文", english_name: "Simplified Chinese", dir: "ltr" },
    languages: [],
    bundle: { phrases: {}, patterns: [], ui: {}, backend: {}, roster: {} },
    compiledPatterns: [],
    phraseMap: new Map(),
    applying: false,
    rafId: 0,
    pendingNodes: new Set(),
  };

  function _compileBundle(bundle) {
    state.bundle = bundle || { phrases: {}, patterns: [], ui: {}, backend: {}, roster: {} };
    const map = new Map();
    const sources = [state.bundle.phrases, state.bundle.ui, state.bundle.backend, state.bundle.roster];
    for (const src of sources) {
      if (!src || typeof src !== "object") continue;
      for (const [k, v] of Object.entries(src)) {
        if (typeof k === "string" && typeof v === "string" && k && v) {
          map.set(k, v);
        }
      }
    }
    state.phraseMap = map;

    const pats = [];
    if (Array.isArray(state.bundle.patterns)) {
      for (const pair of state.bundle.patterns) {
        if (!Array.isArray(pair) || pair.length !== 2) continue;
        try {
          pats.push([new RegExp(pair[0], "g"), String(pair[1])]);
        } catch (_e) {
          /* ignore bad regex */
        }
      }
    }
    state.compiledPatterns = pats;
  }

  const FILE_TOKEN_RE = /(?:[A-Za-z]:\\[^\n]+|[^\s"'「」『』()（）\[\]【】<>]+\.(?:pdf|musicxml|xml|mxl|zip|png|jpe?g|json|md|txt|svg)(?![A-Za-z0-9_]))/gi;

  function _maskProtectedTokens(text) {
    const tokens = [];
    const masked = text.replace(FILE_TOKEN_RE, (m) => {
      const idx = tokens.length;
      tokens.push(m);
      return `\uE000T${idx}\uE001`;
    });
    return { masked, tokens };
  }

  function _unmaskProtectedTokens(text, tokens) {
    if (!tokens.length) return text;
    return text.replace(/\uE000T(\d+)\uE001/g, (_m, i) => tokens[Number(i)] ?? "");
  }

  function translateText(raw) {
    if (typeof raw !== "string" || !raw) return raw;
    if (state.lang === "zh-CN") return raw;
    if (!ZH_RE.test(raw)) return raw;

    const lead = (raw.match(/^\s*/) || [""])[0];
    const trail = (raw.match(/\s*$/) || [""])[0];
    const core = raw.slice(lead.length, raw.length - trail.length);
    if (!core) return raw;

    // 1. Exact phrase lookup (normalized whitespace fallback too)
    if (state.phraseMap.has(core)) {
      return lead + state.phraseMap.get(core) + trail;
    }
    const norm = core.replace(/\s+/g, " ");
    if (norm !== core && state.phraseMap.has(norm)) {
      return lead + state.phraseMap.get(norm) + trail;
    }

    // Protect user filenames & Windows local paths from partial translation/mangling
    const { masked, tokens } = _maskProtectedTokens(core);
    if (!ZH_RE.test(masked)) return raw;

    // 2. Parameterized regex patterns
    let cur = masked;
    for (const [re, rep] of state.compiledPatterns) {
      if (!ZH_RE.test(cur)) break;
      re.lastIndex = 0;
      if (re.test(cur)) {
        re.lastIndex = 0;
        cur = cur.replace(re, rep);
      }
    }
    if (!ZH_RE.test(cur)) return lead + _unmaskProtectedTokens(cur, tokens) + trail;

    // 3. Compound segment lookup (splits on common UI delimiters without breaking numbers/paths)
    if (ZH_RE.test(cur)) {
      cur = cur
        .split(/(\s*·\s*| —— | — |；|：|: |，|（|）|\(|\)|\n)/)
        .map((seg) => {
          if (!seg || !ZH_RE.test(seg)) return seg;
          const sLead = (seg.match(/^\s*/) || [""])[0];
          const sTrail = (seg.match(/\s*$/) || [""])[0];
          const sCore = seg.slice(sLead.length, seg.length - sTrail.length);
          if (state.phraseMap.has(sCore)) {
            return sLead + state.phraseMap.get(sCore) + sTrail;
          }
          let sub = sCore;
          for (const [re, rep] of state.compiledPatterns) {
            if (!ZH_RE.test(sub)) break;
            re.lastIndex = 0;
            if (re.test(sub)) {
              re.lastIndex = 0;
              sub = sub.replace(re, rep);
            }
          }
          return sLead + sub + sTrail;
        })
        .join("");
      // Normalize CJK punctuation spacing in non-CJK scripts
      if (state.lang !== "zh-TW" && state.lang !== "ja") {
        cur = cur
          .replace(/（/g, " (")
          .replace(/）/g, ") ")
          .replace(/：/g, ": ")
          .replace(/；/g, "; ")
          .replace(/，/g, ", ")
          .replace(/。/g, ".")
          .replace(/「/g, '"')
          .replace(/」/g, '"')
          .replace(/【/g, "[")
          .replace(/】/g, "]")
          .replace(/\s{2,}/g, " ")
          .replace(/\s+([,.;:)])/g, "$1")
          .replace(/\(\s+/g, "(")
          .trim();
      }
    }

    return lead + _unmaskProtectedTokens(cur, tokens) + trail;
  }

  function _shouldSkipSubtree(el) {
    if (!el || el.nodeType !== 1) return true;
    if (el.id && SKIP_IDS.has(el.id)) return true;
    if (el.hasAttribute("data-i18n-skip")) return true;
    if (el.closest && el.closest("[data-i18n-skip], #uiLangSelect, #previewScoreHost, #previewSvgWrap")) return true;
    return false;
  }

  function _shouldSkipText(parent) {
    if (_shouldSkipSubtree(parent)) return true;
    if (SKIP_TEXT_TAGS.has(parent.tagName)) return true;
    return false;
  }

  function _shouldSkipAttr(el) {
    if (_shouldSkipSubtree(el)) return true;
    if (SKIP_ATTR_TAGS.has(el.tagName)) return true;
    return false;
  }

  function _applyTextNode(node) {
    if (!node || node.nodeType !== 3) return;
    const parent = node.parentElement;
    if (!parent || _shouldSkipText(parent)) return;
    const curVal = node.nodeValue || "";
    // For <pre> elements (e.g. #rosterResultPreview), only translate exact placeholder phrases, never full reports/code
    if (parent.tagName === "PRE") {
      const origPre = origTextMap.has(node) ? origTextMap.get(node) : curVal;
      const trimmedPre = origPre.trim();
      if (!origTextMap.has(node)) {
        if (!ZH_RE.test(trimmedPre) || !state.phraseMap.has(trimmedPre)) return;
        origTextMap.set(node, curVal);
        lastTextMap.set(node, curVal);
      } else {
        const lw = lastTextMap.get(node);
        if (curVal !== lw) {
          // App replaced <pre> with real report content — stop tracking as placeholder
          if (!state.phraseMap.has(curVal.trim())) {
            origTextMap.delete(node);
            lastTextMap.delete(node);
            return;
          }
          origTextMap.set(node, curVal);
        }
      }
      const srcPre = origTextMap.get(node);
      const nextPre = state.lang === "zh-CN" ? srcPre : translateText(srcPre);
      lastTextMap.set(node, nextPre);
      if (node.nodeValue !== nextPre) node.nodeValue = nextPre;
      return;
    }
    if (!origTextMap.has(node)) {
      if (!ZH_RE.test(curVal)) return;
      origTextMap.set(node, curVal);
      lastTextMap.set(node, curVal);
    } else {
      // Only refresh original source if app JS (NOT our own previous translation) mutated this text node
      const lastWritten = lastTextMap.get(node);
      if (curVal !== lastWritten && ZH_RE.test(curVal)) {
        origTextMap.set(node, curVal);
      }
    }
    const src = origTextMap.get(node);
    const next = state.lang === "zh-CN" ? src : translateText(src);
    lastTextMap.set(node, next);
    if (node.nodeValue !== next) {
      node.nodeValue = next;
    }
  }

  function _applyElementAttrs(el) {
    if (!el || el.nodeType !== 1 || _shouldSkipAttr(el)) return;
    let rec = origAttrMap.get(el);
    let lastRec = lastAttrMap.get(el);
    for (const attr of ATTRS) {
      if (!el.hasAttribute(attr)) continue;
      const curVal = el.getAttribute(attr) || "";
      if (!rec) {
        if (!ZH_RE.test(curVal)) continue;
        rec = {};
        lastRec = {};
        origAttrMap.set(el, rec);
        lastAttrMap.set(el, lastRec);
      }
      if (!(attr in rec)) {
        if (!ZH_RE.test(curVal)) continue;
        rec[attr] = curVal;
        lastRec[attr] = curVal;
      } else if (curVal !== lastRec[attr] && ZH_RE.test(curVal)) {
        rec[attr] = curVal;
      }
      const src = rec[attr];
      if (src == null) continue;
      const next = state.lang === "zh-CN" ? src : translateText(src);
      lastRec[attr] = next;
      if (curVal !== next) {
        el.setAttribute(attr, next);
      }
    }
    // Also handle <optgroup label="...">
    if (el.tagName === "OPTGROUP" && el.hasAttribute("label")) {
      const curLbl = el.getAttribute("label") || "";
      if (!rec && ZH_RE.test(curLbl)) {
        rec = {};
        lastRec = {};
        origAttrMap.set(el, rec);
        lastAttrMap.set(el, lastRec);
      }
      if (rec) {
        if (!("label" in rec) && ZH_RE.test(curLbl)) {
          rec.label = curLbl;
          lastRec.label = curLbl;
        } else if ("label" in rec && curLbl !== lastRec.label && ZH_RE.test(curLbl)) {
          rec.label = curLbl;
        }
        if ("label" in rec) {
          const next = state.lang === "zh-CN" ? rec.label : translateText(rec.label);
          lastRec.label = next;
          if (curLbl !== next) el.setAttribute("label", next);
        }
      }
    }
  }

  function translateSubtree(root) {
    if (!root) return;
    state.applying = true;
    try {
      if (root.nodeType === 3) {
        _applyTextNode(root);
        return;
      }
      if (root.nodeType === 1) {
        if (_shouldSkipSubtree(root)) return;
        _applyElementAttrs(root);
      }
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
      let n = walker.nextNode();
      while (n) {
        if (n.nodeType === 3) {
          _applyTextNode(n);
        } else if (n.nodeType === 1) {
          _applyElementAttrs(n);
        }
        n = walker.nextNode();
      }
      if (root === document.body) {
        const origDocTitle = document.documentElement.dataset.origTitle || document.title;
        document.documentElement.dataset.origTitle = origDocTitle;
        document.title = state.lang === "zh-CN" ? origDocTitle : translateText(origDocTitle);
      }
    } finally {
      state.applying = false;
    }
  }

  function _flushPending() {
    state.rafId = 0;
    if (state.pendingNodes.size === 0) return;
    const nodes = Array.from(state.pendingNodes);
    state.pendingNodes.clear();
    for (const nd of nodes) {
      if (nd && (nd === document.body || document.body.contains(nd))) {
        translateSubtree(nd);
      }
    }
  }

  function _scheduleNode(node) {
    if (state.lang === "zh-CN") return;
    state.pendingNodes.add(node);
    if (!state.rafId) {
      state.rafId = requestAnimationFrame(_flushPending);
    }
  }

  // Wrap fetch to automatically attach X-UI-Lang on same-origin /api/ requests
  const _origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    try {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      if (url.startsWith("/api/") || url.includes("://127.0.0.1") || url.includes("://localhost")) {
        const nextInit = init ? Object.assign({}, init) : {};
        const hdrs = new Headers(nextInit.headers || (input instanceof Request ? input.headers : undefined));
        if (!hdrs.has("X-UI-Lang")) {
          hdrs.set("X-UI-Lang", state.lang || "zh-CN");
        }
        nextInit.headers = hdrs;
        return _origFetch(input, nextInit);
      }
    } catch (_e) {
      /* fallback to original fetch */
    }
    return _origFetch(input, init);
  };

  // Wrap alert & confirm so dynamic dialogs match the chosen UI language
  const _origAlert = window.alert.bind(window);
  window.alert = function (msg) {
    return _origAlert(typeof msg === "string" ? translateText(msg) : msg);
  };
  const _origConfirm = window.confirm.bind(window);
  window.confirm = function (msg) {
    return _origConfirm(typeof msg === "string" ? translateText(msg) : msg);
  };

  function _applyDirection() {
    const dir = (state.meta && state.meta.dir) === "rtl" ? "rtl" : "ltr";
    document.documentElement.setAttribute("dir", dir);
    document.documentElement.setAttribute("lang", state.lang || "zh-CN");
  }

  async function setLanguage(langCode, { persist = true } = {}) {
    const code = String(langCode || "zh-CN").trim() || "zh-CN";
    try {
      localStorage.setItem(STORAGE_KEY, code);
    } catch (_e) {}

    if (persist) {
      try {
        await _origFetch("/api/i18n/lang", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lang: code }),
        });
      } catch (_e) {}
    }

    try {
      const res = await _origFetch(`/api/i18n/bundle/${encodeURIComponent(code)}`, { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        state.lang = data.lang || code;
        state.meta = data.meta || state.meta;
        _compileBundle(data);
      }
    } catch (_e) {
      state.lang = code;
    }

    _applyDirection();
    const sel = document.getElementById("uiLangSelect");
    if (sel && sel.value !== state.lang) {
      sel.value = state.lang;
    }
    translateSubtree(document.body);
    window.dispatchEvent(new CustomEvent("ikayas:langchange", { detail: { lang: state.lang, meta: state.meta } }));
    return state.lang;
  }

  async function init() {
    const sel = document.getElementById("uiLangSelect");
    let serverLang = "zh-CN";
    let langs = [];
    try {
      const res = await _origFetch("/api/i18n/languages");
      if (res.ok) {
        const data = await res.json();
        serverLang = data.current || "zh-CN";
        langs = Array.isArray(data.languages) ? data.languages : [];
        state.languages = langs;
      }
    } catch (_e) {}

    if (sel && langs.length) {
      sel.innerHTML = langs
        .map((l) => `<option value="${l.code}">${l.native_name}</option>`)
        .join("");
      sel.addEventListener("change", () => {
        setLanguage(sel.value, { persist: true });
      });
    }

    let initial = serverLang;
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved && langs.some((l) => l.code === saved)) {
        initial = saved;
      }
    } catch (_e) {}

    // Persist if localStorage differed from server default
    await setLanguage(initial, { persist: initial !== serverLang });

    // Start lightweight DOM MutationObserver for dynamic updates
    const obs = new MutationObserver((muts) => {
      if (state.applying || state.lang === "zh-CN") return;
      for (const m of muts) {
        if (m.type === "characterData") {
          _scheduleNode(m.target);
        } else if (m.type === "childList") {
          for (const nd of m.addedNodes) {
            if (nd.nodeType === 1 || nd.nodeType === 3) {
              _scheduleNode(nd);
            }
          }
        } else if (m.type === "attributes" && m.target && m.target.nodeType === 1) {
          _scheduleNode(m.target);
        }
      }
    });
    obs.observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
      attributes: true,
      attributeFilter: ["title", "placeholder", "aria-label", "data-tip"],
    });
  }

  window.IKAYAS_I18N = {
    get lang() { return state.lang; },
    get meta() { return state.meta; },
    t: translateText,
    setLanguage,
    translateSubtree,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
