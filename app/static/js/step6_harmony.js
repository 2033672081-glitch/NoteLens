/* ===== Step 6: Interactive Harmony Analysis Workbench (NoteLens) ===== */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const KEY_PALETTES = [
    { bg: "#dbeafe", fg: "#1e40af" }, // C
    { bg: "#fce7f3", fg: "#9d174d" }, // C#/Db
    { bg: "#fef3c7", fg: "#92400e" }, // D
    { bg: "#e0e7ff", fg: "#3730a3" }, // Eb
    { bg: "#dcfce7", fg: "#166534" }, // E
    { bg: "#d1fae5", fg: "#065f46" }, // F
    { bg: "#ede9fe", fg: "#5b21b6" }, // F#
    { bg: "#ffedd5", fg: "#9a3412" }, // G
    { bg: "#fae8ff", fg: "#86198f" }, // Ab
    { bg: "#ecfccb", fg: "#3f6212" }, // A
    { bg: "#cffafe", fg: "#155e75" }, // Bb
    { bg: "#ffe4e6", fg: "#9f1239" }, // B
  ];

  const KEY_CN = {
    "C major": "C大调", "C minor": "C小调",
    "Db major": "D♭大调", "C# minor": "C♯小调",
    "D major": "D大调", "D minor": "D小调",
    "Eb major": "E♭大调", "Eb minor": "E♭小调",
    "E major": "E大调", "E minor": "E小调",
    "F major": "F大调", "F minor": "F小调",
    "F# major": "F♯大调", "F# minor": "F♯小调",
    "G major": "G大调", "G minor": "G小调",
    "Ab major": "A♭大调", "G# minor": "G♯小调",
    "A major": "A大调", "A minor": "A小调",
    "Bb major": "B♭大调", "Bb minor": "B♭小调",
    "B major": "B大调", "B minor": "B小调",
  };

  const KEY_SHORT = {
    "C major": "C大", "C minor": "C小",
    "Db major": "D♭大", "C# minor": "C♯小",
    "D major": "D大", "D minor": "D小",
    "Eb major": "E♭大", "Eb minor": "E♭小",
    "E major": "E大", "E minor": "E小",
    "F major": "F大", "F minor": "F小",
    "F# major": "F♯大", "F# minor": "F♯小",
    "G major": "G大", "G minor": "G小",
    "Ab major": "A♭大", "G# minor": "G♯小",
    "A major": "A大", "A minor": "A小",
    "Bb major": "B♭大", "Bb minor": "B♭小",
    "B major": "B大", "B minor": "B小",
  };

  const state = {
    analysis: null,
    xmlUrl: "",
    score: null,
    soundFontLoaded: false,
    sfCache: null,
    totalPages: 0,
    zoom: 100,
    measures: [],       // [{index, page, leftPct, widthPct, svgX, svgW}]
    segmentsByMeas: {}, // measureIndex -> [{leftPct, frac, timeSec}]
    timeline: [],       // [{page, svgX, timeSec}]
    durationSec: 0,
    cursorSec: 0,
    playing: false,
    playSession: 0,
    audioCtx: null,
    rafId: 0,
    activeSources: [],
    streamOriginSec: 0,
    streamOriginCtx: 0,
    loadSeq: 0,
    zoomRafId: 0,
    pendingZoom: null,
    justDragged: false,
    layers: {
      keyRibbon: true,
      roman: true,
      tsd: false,
      symbol: true,
      commentary: true,
      notation: "western", // 'western' (V42) | 'sposobin' (V2)
    },
    activeMeasure: 1,
    lastHeroEvIdx: -1,
    lastPassageIdx: -1,
    lastNoteIdx: -1,
    lastNotation: "",
    inspectorTab: "comm",
    editingTarget: null,
    auditDossier: "",
    auditSystemPrompt: "",
    liveSyncTimer: null,
    liveSyncMtime: 0,
    liveSyncInFlight: false,
  };

  function resetStageDiffCache() {
    state.lastHeroEvIdx = -1;
    state.lastPassageIdx = -1;
    state.lastNoteIdx = -1;
    state.lastNotation = "";
  }

  function triggerMicroAnim(el, cls) {
    if (!el || !cls) return;
    el.classList.remove(
      "h6-anim-hero-fwd",
      "h6-anim-hero-back",
      "h6-anim-tape-fwd",
      "h6-anim-tape-back",
      "h6-anim-editorial"
    );
    void el.offsetWidth;
    el.classList.add(cls);
  }

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatSec(sec) {
    const t = Math.max(0, Math.floor(sec || 0));
    const m = String(Math.floor(t / 60)).padStart(2, "0");
    const s = String(t % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function prettifySym(sym, isModern = null) {
    const raw = String(sym || "");
    const modern = isModern === null ? (state.analysis?.style === "modern") : Boolean(isModern);
    if (modern) {
      // Zero cryptic shorthand in Modern mode: keep maj7, maj9, m11, m7(b5), dim7, aug, sus4 fully spelled out!
      return raw
        .replace(/#/g, "♯")
        .replace(/([A-G])b/g, "$1♭")
        .replace(/\(b(\d+)/g, "(♭$1")
        .replace(/,b(\d+)/g, ",♭$1");
    }
    return raw
      .replace(/#/g, "♯")
      .replace(/([A-G])b/g, "$1♭")
      .replace(/m7b5/g, "ø⁷")
      .replace(/dim7/g, "°⁷")
      .replace(/dim/g, "°")
      .replace(/maj7/g, "Δ⁷")
      .replace(/m7/g, "m⁷")
      .replace(/7/g, "⁷");
  }

  function syncLayersForStyle(style) {
    const isMod = style === "modern";
    state.layers.symbol = true;
    state.layers.roman = !isMod;
    if (isMod) state.layers.tsd = false;
    if ($("h6ToggleSymbol")) $("h6ToggleSymbol").checked = state.layers.symbol;
    if ($("h6ToggleRoman")) $("h6ToggleRoman").checked = state.layers.roman;
    if ($("h6ToggleTsd")) $("h6ToggleTsd").checked = state.layers.tsd;
  }

  function renderRomanHtml(rnRaw, notationMode) {
    let rn = String(rnRaw || "").trim();
    if (!rn) return "";
    if (rn === "Cad64" || rn === "V(64)" || rn === "K64") {
      return `K<span class="h6-fig"><span>6</span><span>4</span></span>`;
    }
    if (rn === "V(b64)" || rn === "Kb64") {
      return `K♭<span class="h6-fig"><span>6</span><span>4</span></span>`;
    }

    let head = rn;
    let slashTail = "";
    if (rn.includes("/")) {
      const idx = rn.indexOf("/");
      head = rn.slice(0, idx);
      slashTail = rn.slice(idx + 1);
    }

    let figHtml = "";
    const mFig = head.match(/(65|43|42|64|6|7|2)$/);
    if (mFig) {
      const f = mFig[1];
      head = head.slice(0, head.length - f.length);
      if (f === "65") {
        figHtml = notationMode === "sposobin"
          ? `<span class="h6-fig"><span>5</span><span>6</span></span>`
          : `<span class="h6-fig"><span>6</span><span>5</span></span>`;
      } else if (f === "43") {
        figHtml = notationMode === "sposobin"
          ? `<span class="h6-fig"><span>3</span><span>4</span></span>`
          : `<span class="h6-fig"><span>4</span><span>3</span></span>`;
      } else if (f === "42" || f === "2") {
        figHtml = notationMode === "sposobin"
          ? `<span class="h6-sup">2</span>`
          : `<span class="h6-fig"><span>4</span><span>2</span></span>`;
      } else if (f === "64") {
        figHtml = `<span class="h6-fig"><span>6</span><span>4</span></span>`;
      } else {
        figHtml = `<span class="h6-sup">${f}</span>`;
      }
    }

    head = head
      .replace(/^b/, "♭")
      .replace(/^#/, "♯")
      .replace(/o$/, "°")
      .replace(/%$/, "ø");

    const tailHtml = slashTail
      ? `<span class="h6-slash-tgt">/${escHtml(slashTail.replace(/^b/, "♭").replace(/^#/, "♯"))}</span>`
      : "";
    return `${escHtml(head)}${figHtml}${tailHtml}`;
  }

  function renderCommentaryTextHtml(rawText) {
    const s = String(rawText || "");
    if (!s) return "";
    // Replace {RomanToken} placeholders with styled Roman numeral chips, escaping all prose safely
    let out = "";
    let last = 0;
    const re = /\{([^{}]+)\}/g;
    let m;
    while ((m = re.exec(s)) !== null) {
      if (m.index > last) out += escHtml(s.slice(last, m.index));
      const tok = m[1].trim();
      out += `<span class="h6-comm-roman">${renderRomanHtml(tok, state.layers.notation)}</span>`;
      last = m.index + m[0].length;
    }
    if (last < s.length) out += escHtml(s.slice(last));
    return out;
  }

  function setInspectorTab(tab) {
    state.inspectorTab = tab === "susp" ? "susp" : "comm";
    $("h6TabCommBtn")?.classList.toggle("active", state.inspectorTab === "comm");
    $("h6TabSuspBtn")?.classList.toggle("active", state.inspectorTab === "susp");
    $("h6CommList")?.classList.toggle("hidden", state.inspectorTab !== "comm");
    $("h6SuspList")?.classList.toggle("hidden", state.inspectorTab !== "susp");
  }

  function hasCommentaryData(analysis) {
    const c = analysis && analysis.commentary;
    const fa = analysis && analysis.form_analysis;
    return Boolean(
      (c && ((c.form_sections && c.form_sections.length) ||
             (c.passages && c.passages.length) ||
             (c.notes && c.notes.length))) ||
      (fa && ((fa.macro_sections && fa.macro_sections.length) ||
              (fa.fine_sections && fa.fine_sections.length)))
    );
  }

  function renderCommentaryPanel() {
    const a = state.analysis;
    const listEl = $("h6CommList");
    const tabComm = $("h6TabCommBtn");
    const tabSusp = $("h6TabSuspBtn");
    if (!listEl) return;

    const comm = (a && a.commentary) || {};
    const fa = (a && a.form_analysis) || {};
    const forms = (fa.macro_sections && fa.macro_sections.length) ? fa.macro_sections : (comm.form_sections || []);
    const fineForms = fa.fine_sections || [];
    const passages = comm.passages || [];
    const notes = comm.notes || [];
    const suspN = ((a && a.suspicious_spans) || []).length;

    if (tabComm) tabComm.textContent = notes.length ? `和声解说 (${notes.length})` : "和声解说";
    if (tabSusp) tabSusp.textContent = suspN ? `疑难片段 (${suspN})` : "疑难片段";

    if (!forms.length && !fineForms.length && !passages.length && !notes.length) {
      listEl.innerHTML = `<div class="sub" style="font-size:11.5px;">暂无文字解说；可通过外部 Agent 三阶段联审生成曲式、段落导语与逐节说明</div>`;
      syncCommentaryToMeasure(state.activeMeasure || 1);
      return;
    }

    const parts = [];
    if (forms.length) {
      const ftBadge = fa.form_type_zh
        ? `<span class="h6-comm-form-chip" style="cursor:default;font-weight:600;opacity:0.92;">${escHtml(fa.form_type_zh)}</span>`
        : "";
      parts.push(
        `<div class="h6-comm-form-bar">` +
        ftBadge +
        forms.map((f) =>
          `<button type="button" class="h6-comm-form-chip" data-jump-meas="${f.start_measure}">${escHtml(f.label)} · m.${f.start_measure}–${f.end_measure}</button>`
        ).join("") +
        `</div>`
      );
    }
    if (fineForms.length && fineForms.length !== forms.length) {
      parts.push(
        `<div class="h6-comm-form-bar" style="margin-top:-2px;opacity:0.88;">` +
        fineForms.map((f) =>
          `<button type="button" class="h6-comm-form-chip" style="font-size:10.5px;padding:2px 7px;" data-jump-meas="${f.start_measure}">${escHtml(f.label)} · m.${f.start_measure}–${f.end_measure}</button>`
        ).join("") +
        `</div>`
      );
    }
    if (fa.rationale && !passages.length && !notes.length) {
      parts.push(`<div class="sub" style="font-size:11.5px;margin:4px 0 8px;line-height:1.55;">${escHtml(fa.rationale)}</div>`);
    }

    // Group notes under their containing passage (or flat if no passages)
    const usedNotes = new Set();
    passages.forEach((p, pIdx) => {
      const rangeStr = p.end_measure > p.start_measure ? `m.${p.start_measure}–${p.end_measure}` : `m.${p.start_measure}`;
      parts.push(
        `<div role="button" tabindex="0" class="h6-comm-passage-card" data-pidx="${pIdx}" data-jump-meas="${p.start_measure}">` +
          `<div class="h6-comm-p-head">` +
            `<span>${escHtml(p.title || rangeStr)}</span>` +
            `<span style="font-size:10.5px;color:var(--sp-ink-500);">${escHtml(rangeStr)}${p.key_summary ? " · " + escHtml(p.key_summary) : ""}</span>` +
          `</div>` +
          (p.intro ? `<div class="h6-comm-p-intro">${renderCommentaryTextHtml(p.intro)}</div>` : "") +
        `</div>`
      );
      notes.forEach((n, nIdx) => {
        if (n.measure >= p.start_measure && n.measure <= p.end_measure) {
          usedNotes.add(nIdx);
          const nRange = n.end_measure > n.measure ? `第 ${n.measure}–${n.end_measure} 小节` : `第 ${n.measure} 小节`;
          parts.push(
            `<div role="button" tabindex="0" class="h6-comm-note-item" data-nidx="${nIdx}" data-jump-meas="${n.measure}">` +
              `<div class="h6-comm-n-head">${escHtml(nRange)}</div>` +
              `<div class="h6-comm-n-body">${renderCommentaryTextHtml(n.text)}</div>` +
            `</div>`
          );
        }
      });
    });

    notes.forEach((n, nIdx) => {
      if (usedNotes.has(nIdx)) return;
      const nRange = n.end_measure > n.measure ? `第 ${n.measure}–${n.end_measure} 小节` : `第 ${n.measure} 小节`;
      parts.push(
        `<div role="button" tabindex="0" class="h6-comm-note-item" data-nidx="${nIdx}" data-jump-meas="${n.measure}">` +
          `<div class="h6-comm-n-head">${escHtml(nRange)}</div>` +
          `<div class="h6-comm-n-body">${renderCommentaryTextHtml(n.text)}</div>` +
        `</div>`
      );
    });

    listEl.innerHTML = parts.join("");
    listEl.querySelectorAll("[data-jump-meas]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mi = parseInt(btn.dataset.jumpMeas || "1", 10);
        scrollToMeasure(mi);
        // Also seek playback cursor to this measure start if timeline ready
        const segs = state.segmentsByMeas[mi];
        if (segs && segs.length && segs[0].timeSec != null) {
          seekToSec(segs[0].timeSec);
        }
      });
    });

    syncCommentaryToMeasure(state.activeMeasure || 1);
  }

  function toggleSettingsDrawer(forceOpen = null) {
    const drawer = $("h6SettingsDrawer");
    const backdrop = $("h6SettingsBackdrop");
    if (!drawer) return;
    const isOpen = forceOpen === null ? !drawer.classList.contains("is-open") : Boolean(forceOpen);
    drawer.classList.toggle("is-open", isOpen);
    drawer.setAttribute("aria-hidden", isOpen ? "false" : "true");
    if (backdrop) {
      backdrop.classList.toggle("hidden", !isOpen);
      backdrop.setAttribute("aria-hidden", isOpen ? "false" : "true");
    }
  }

  function resolveFuncBadge(ev) {
    if (!ev) return null;
    const fo = String(ev.func_override || "").toLowerCase();
    if (fo === "color") return { group: "color", label: "色彩" };
    if (fo === "passing") return { group: "passing", label: "经过" };
    const tsd = ev.tsd || {};
    if (!tsd.label) return null;
    const lbl = tsd.label === "K64" ? "K⁶₄" : tsd.label === "Kb64" ? "K♭⁶₄" : tsd.label;
    return { group: tsd.group || "T", label: lbl };
  }

  function findTimelinePosAtSec(sec) {
    const tl = state.timeline;
    if (!tl.length) {
      return { measureIndex: state.activeMeasure || 1, inMeasFrac: 0, idx: -1 };
    }
    let i = 0;
    while (i + 1 < tl.length && tl[i + 1].timeSec <= sec + 0.04) i++;
    const a = tl[i];
    const b = tl[i + 1];
    const mIdx = a.measureIndex || state.activeMeasure || 1;
    let inMeasFrac = Number(a.frac || 0);
    if (b && b.timeSec > a.timeSec + 0.001) {
      const sameMeas = b.measureIndex === mIdx && !(b.page < a.page || (b.page === a.page && b.svgX < a.svgX - 2));
      const targetFrac = sameMeas ? Number(b.frac || 0) : 1.0;
      const ratio = Math.max(0, Math.min(1, (sec - a.timeSec) / (b.timeSec - a.timeSec)));
      inMeasFrac = Math.max(0, Math.min(0.99, inMeasFrac + Math.max(0, targetFrac - inMeasFrac) * ratio));
    }
    return { measureIndex: mIdx, inMeasFrac, idx: i };
  }

  function findActiveEventIdx(measureIdx, cursorSec = null) {
    const evs = (state.analysis && state.analysis.events) || [];
    if (!evs.length) return -1;
    // Use repeat-aware (measureIndex, inMeasFrac) from timeline so repeats (Pass 2, D.S., Volta) rewind cleanly
    if (cursorSec != null && state.timeline.length) {
      const pos = findTimelinePosAtSec(cursorSec);
      const curM = pos.measureIndex || measureIdx;
      const curFrac = pos.inMeasFrac || 0;
      let best = -1;
      for (let i = 0; i < evs.length; i++) {
        const em = Number(evs[i].measure_index || 0);
        const ef = Number(evs[i].measure_frac || 0);
        if (em < curM || (em === curM && ef <= curFrac + 0.08)) {
          best = i;
        } else if (em > curM) {
          break;
        }
      }
      if (best >= 0) return best;
    }
    // Otherwise pick first event in measureIdx, or nearest preceding event
    const exact = evs.findIndex((e) => Number(e.measure_index) === measureIdx);
    if (exact >= 0) return exact;
    let prev = 0;
    for (let i = 0; i < evs.length; i++) {
      if (Number(evs[i].measure_index) <= measureIdx) prev = i;
      else break;
    }
    return prev;
  }

  function fitHeroTypography() {
    const heroMain = document.querySelector("#h6HeroCard .h6-hero-main");
    const rnEl = $("h6HeroRoman");
    const symEl = $("h6HeroSym");
    if (!heroMain || !rnEl) return;

    const availW = Math.max(180, heroMain.clientWidth - 6);
    // Reset to natural maximum sizes first, then scale down smoothly if text exceeds container width
    rnEl.style.fontSize = "42px";
    const rnW = rnEl.scrollWidth || 0;
    if (rnW > availW) {
      const scaled = Math.max(18, Math.floor(42 * (availW / rnW)));
      rnEl.style.fontSize = `${scaled}px`;
    } else if (symEl && symEl.textContent) {
      // If main + secondary sit nicely side-by-side when slightly scaled, gently balance them;
      // otherwise let flex-wrap place secondary cleanly on line 2 without crushing characters!
      symEl.style.fontSize = "22px";
      const symW = symEl.scrollWidth || 0;
      if (symW > availW) {
        const scaledS = Math.max(13, Math.floor(22 * (availW / symW)));
        symEl.style.fontSize = `${scaledS}px`;
      } else if (rnW + symW + 16 > availW && rnW + symW + 16 <= availW * 1.32) {
        const ratio = availW / (rnW + symW + 18);
        rnEl.style.fontSize = `${Math.max(24, Math.floor(42 * ratio))}px`;
        symEl.style.fontSize = `${Math.max(15, Math.floor(22 * ratio))}px`;
      }
    }
    if (symEl && symEl.textContent) {
      const symW2 = symEl.scrollWidth || 0;
      if (symW2 > availW) {
        const curFs = parseFloat(symEl.style.fontSize || "22") || 22;
        symEl.style.fontSize = `${Math.max(12.5, Math.floor(curFs * (availW / symW2)))}px`;
      }
    }
  }

  function syncHeroChordCard(measureIdx, explicitEvIdx = -1, cursorSec = null) {
    const a = state.analysis;
    const evs = (a && a.events) || [];
    const measBadge = $("h6LiveMeasBadge");
    if (measBadge) measBadge.textContent = `第 ${measureIdx} 小节`;

    const isModern = Boolean(a && a.style === "modern");
    const evIdx = explicitEvIdx >= 0 && explicitEvIdx < evs.length
      ? explicitEvIdx
      : findActiveEventIdx(measureIdx, cursorSec);
    const ev = evIdx >= 0 ? evs[evIdx] : null;

    const keyEl = $("h6HeroKey");
    const beatEl = $("h6HeroBeat");
    const rnEl = $("h6HeroRoman");
    const symEl = $("h6HeroSym");
    const funcEl = $("h6HeroFunc");
    const tapeEl = $("h6ProgTape");
    const countEl = $("h6ProgCount");
    const fillEl = $("h6ProgFill");
    const heroMain = document.querySelector("#h6HeroCard .h6-hero-main");

    if (!ev) {
      state.lastHeroEvIdx = -1;
      if (keyEl) keyEl.textContent = "待载入";
      if (beatEl) beatEl.textContent = `m.${measureIdx}`;
      if (rnEl) rnEl.textContent = "—";
      if (symEl) symEl.textContent = "载入总谱查看和声";
      if (funcEl) funcEl.innerHTML = "";
      if (tapeEl) tapeEl.innerHTML = "";
      if (countEl) countEl.textContent = "—";
      if (fillEl) fillEl.style.width = "0%";
      return;
    }

    // Avoid redundant DOM rebuilds & animation restarts during 60fps playback ticks
    const notationNow = state.layers.notation || "western";
    if (evIdx === state.lastHeroEvIdx && state.lastNotation === notationNow) {
      return;
    }
    const hadPrev = state.lastHeroEvIdx >= 0;
    const dir = !hadPrev || evIdx >= state.lastHeroEvIdx ? "fwd" : "back";
    state.lastHeroEvIdx = evIdx;

    const pal = KEY_PALETTES[(ev.key_pc || 0) % 12];
    if (keyEl) {
      keyEl.textContent = KEY_CN[ev.local_key] || ev.local_key || "";
      keyEl.style.background = pal.bg;
      keyEl.style.color = pal.fg;
    }
    if (beatEl) {
      beatEl.textContent = `m.${ev.measure_index} · 第 ${ev.beat_in_measure || 1} 拍`;
    }
    if (rnEl) {
      if (isModern) {
        rnEl.textContent = prettifySym(ev.chord_symbol, true) || "—";
      } else {
        rnEl.innerHTML = renderRomanHtml(ev.roman, notationNow) || "—";
      }
    }
    if (symEl) {
      symEl.textContent = isModern
        ? (ev.roman || KEY_CN[ev.local_key] || "")
        : (prettifySym(ev.chord_symbol, false) || "");
    }
    if (funcEl) {
      const badge = resolveFuncBadge(ev);
      funcEl.innerHTML = badge
        ? `<span class="h6-tsd-badge h6-tsd-${escHtml(badge.group)}">${escHtml(badge.label)}</span>`
        : "";
    }
    fitHeroTypography();
    if (hadPrev && heroMain) {
      triggerMicroAnim(heroMain, dir === "fwd" ? "h6-anim-hero-fwd" : "h6-anim-hero-back");
    }

    if (countEl) {
      countEl.textContent = `第 ${evIdx + 1} / ${evs.length} 和弦`;
    }
    if (fillEl) {
      const pct = evs.length > 0 ? Math.max(2, Math.min(100, ((evIdx + 1) / evs.length) * 100)) : 0;
      fillEl.style.width = `${pct.toFixed(1)}%`;
    }

    // Render responsive progression window: 5 chords normally, or 3 chords when current label is very long or pane is narrow
    if (tapeEl) {
      const curMainText = isModern ? prettifySym(ev.chord_symbol, true) : String(ev.roman || "");
      const tapeW = tapeEl.clientWidth || 360;
      const radius = (curMainText.length >= 10 || tapeW < 310) ? 1 : 2;
      const start = Math.max(0, evIdx - radius);
      const end = Math.min(evs.length - 1, evIdx + radius);
      const html = [];
      for (let i = start; i <= end; i++) {
        const ce = evs[i];
        const posCls = i < evIdx ? "is-past" : i === evIdx ? "is-current" : "is-future";
        const mainTextRaw = isModern ? prettifySym(ce.chord_symbol, true) : String(ce.roman || "");
        const longCls = mainTextRaw.length >= 10 ? " is-xlong" : (mainTextRaw.length >= 6 ? " is-long" : "");
        const rnHtml = isModern
          ? escHtml(mainTextRaw)
          : (renderRomanHtml(ce.roman, notationNow) || "—");
        const symText = isModern ? `m.${ce.measure_index}` : prettifySym(ce.chord_symbol, false);
        if (i > start) {
          const arrowCls = i === evIdx ? "h6-prog-arrow is-leading" : "h6-prog-arrow";
          html.push(`<span class="${arrowCls}">›</span>`);
        }
        html.push(
          `<div role="button" tabindex="0" class="h6-prog-chip ${posCls}${longCls}" data-tape-ev="${i}" data-tape-meas="${ce.measure_index}" title="m.${ce.measure_index} b${ce.beat_in_measure || 1} · ${escHtml(ce.roman || "")} (${escHtml(prettifySym(ce.chord_symbol, isModern))})">` +
            `<span class="h6-prog-chip-rn">${rnHtml}</span>` +
            `<span class="h6-prog-chip-sym">${escHtml(symText)}</span>` +
          `</div>`
        );
      }
      tapeEl.innerHTML = html.join("");
      if (hadPrev) {
        triggerMicroAnim(tapeEl, dir === "fwd" ? "h6-anim-tape-fwd" : "h6-anim-tape-back");
      }
      tapeEl.querySelectorAll(".h6-prog-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const tEv = parseInt(chip.dataset.tapeEv || "-1", 10);
          const tM = parseInt(chip.dataset.tapeMeas || "1", 10);
          scrollToMeasure(tM, tEv);
          if (tEv >= 0 && evs[tEv]) {
            const anc = resolveChordAnchor(evs[tEv]);
            if (anc && anc.timeSec != null) seekToSec(anc.timeSec);
          }
        });
      });
    }

    // Highlight active chord on score sticky bottom dock clearly
    const wrap = $("h6StageWrap");
    if (wrap) {
      wrap.querySelectorAll(".h6-chord-item.is-active").forEach((el) => el.classList.remove("is-active"));
      wrap.querySelectorAll(`.h6-chord-item[data-ev-idx="${evIdx}"]`).forEach((el) => el.classList.add("is-active"));
    }
  }

  function syncCommentaryToMeasure(measureIdx, explicitEvIdx = -1, cursorSec = null) {
    const mi = Math.max(1, parseInt(measureIdx || "1", 10) || 1);
    state.activeMeasure = mi;

    const panes = document.querySelector("#tabHarmony .sp-studio-panes");
    if (panes) {
      panes.classList.toggle("h6-stage-hidden", !state.layers.commentary);
    }

    const notationNow = state.layers.notation || "western";
    const notationChanged = state.lastNotation !== notationNow;
    syncHeroChordCard(mi, explicitEvIdx, cursorSec);

    const a = state.analysis;
    const comm = (a && a.commentary) || {};
    const fa = (a && a.form_analysis) || {};
    const forms = (fa.macro_sections && fa.macro_sections.length) ? fa.macro_sections : (comm.form_sections || []);
    const fineForms = fa.fine_sections || [];
    const passages = comm.passages || [];
    const notes = comm.notes || [];

    const curForm = forms.find((f) => mi >= f.start_measure && mi <= f.end_measure) || forms[0] || null;
    const curFine = fineForms.find((f) => mi >= f.start_measure && mi <= f.end_measure) || null;
    const curPassageIdx = passages.findIndex((p) => mi >= p.start_measure && mi <= p.end_measure);
    const resolvedPassageIdx = curPassageIdx >= 0 ? curPassageIdx : (passages.length ? 0 : -1);
    const curPassage = resolvedPassageIdx >= 0 ? passages[resolvedPassageIdx] : null;

    // Find exact containing note, otherwise latest note starting at or before mi
    let curNoteIdx = notes.findIndex((n) => mi >= n.measure && mi <= (n.end_measure || n.measure));
    if (curNoteIdx < 0 && notes.length) {
      for (let i = notes.length - 1; i >= 0; i--) {
        if (notes[i].measure <= mi) { curNoteIdx = i; break; }
      }
      if (curNoteIdx < 0) curNoteIdx = 0;
    }
    const curNote = curNoteIdx >= 0 ? notes[curNoteIdx] : null;

    const formEl = $("h6HeroForm");
    if (formEl) {
      let formTxt = "";
      if (curForm) {
        formTxt = `${curForm.label} · m.${curForm.start_measure}–${curForm.end_measure}`;
        if (curFine && curFine.label !== curForm.label) {
          formTxt = `${curForm.label} / ${curFine.label} · m.${curFine.start_measure}–${curFine.end_measure}`;
        }
      } else if (curFine) {
        formTxt = `${curFine.label} · m.${curFine.start_measure}–${curFine.end_measure}`;
      }
      formEl.textContent = formTxt;
      formEl.classList.toggle("hidden", !formEl.textContent);
    }

    const passageChanged = resolvedPassageIdx !== state.lastPassageIdx || notationChanged;
    if (passageChanged) {
      const hadPrevPassage = state.lastPassageIdx >= 0;
      state.lastPassageIdx = resolvedPassageIdx;
      const pHead = $("h6LivePassageHead");
      const pTitle = $("h6CommPassageTitle");
      const pKey = $("h6CommPassageKey");
      const pIntro = $("h6CommPassageIntro");
      if (pHead) pHead.classList.toggle("hidden", !curPassage);
      if (pTitle) {
        pTitle.textContent = curPassage
          ? `${curPassage.title}（m.${curPassage.start_measure}–${curPassage.end_measure}）`
          : "";
      }
      if (pKey) {
        pKey.textContent = curPassage && curPassage.key_summary ? curPassage.key_summary : "";
        pKey.classList.toggle("hidden", !pKey.textContent);
      }
      if (pIntro) {
        pIntro.innerHTML = curPassage && curPassage.intro ? renderCommentaryTextHtml(curPassage.intro) : "";
        pIntro.classList.toggle("hidden", !(curPassage && curPassage.intro));
      }
      if (hadPrevPassage && curPassage) {
        if (pHead) triggerMicroAnim(pHead, "h6-anim-editorial");
        if (pIntro && curPassage.intro) triggerMicroAnim(pIntro, "h6-anim-editorial");
      }
    }

    const noteChanged = curNoteIdx !== state.lastNoteIdx || notationChanged;
    if (noteChanged) {
      const hadPrevNote = state.lastNoteIdx >= 0;
      state.lastNoteIdx = curNoteIdx;
      const spot = $("h6LiveNoteSpotlight");
      if (spot) {
        spot.classList.toggle("hidden", !curNote);
        if (curNote) {
          const nBadge = $("h6CommNoteRange");
          if (nBadge) {
            nBadge.textContent = curNote.end_measure > curNote.measure
              ? `第 ${curNote.measure}–${curNote.end_measure} 小节说明`
              : `第 ${curNote.measure} 小节说明`;
          }
          const nText = $("h6CommNoteText");
          if (nText) nText.innerHTML = renderCommentaryTextHtml(curNote.text);
          spot.dataset.activeNoteIdx = String(curNoteIdx);
          if (hadPrevNote) triggerMicroAnim(spot, "h6-anim-editorial");
        }
      }
    }

    state.lastNotation = notationNow;

    // Highlight active passage & note in outline list
    const listEl = $("h6CommList");
    if (listEl && (passageChanged || noteChanged)) {
      listEl.querySelectorAll(".h6-comm-passage-card").forEach((el) => {
        el.classList.toggle("is-active", Number(el.dataset.pidx) === resolvedPassageIdx);
      });
      listEl.querySelectorAll(".h6-comm-note-item").forEach((el) => {
        el.classList.toggle("is-active", Number(el.dataset.nidx) === curNoteIdx);
      });
    }
  }

  function findMeasureAtSec(sec) {
    if (state.timeline.length) {
      return findTimelinePosAtSec(sec).measureIndex || state.activeMeasure || 1;
    }
    if (!state.measures.length) return state.activeMeasure || 1;
    let bestM = 1;
    let bestT = -1;
    for (const m of state.measures) {
      const segs = state.segmentsByMeas[m.index];
      if (!segs || !segs.length) continue;
      const t0 = segs[0].timeSec;
      if (t0 <= sec + 0.05 && t0 >= bestT) {
        bestT = t0;
        bestM = m.index;
      }
    }
    return bestM;
  }

  function findViewportFocalMeasure() {
    const wrap = $("h6StageWrap");
    if (!wrap || !state.measures.length) return state.activeMeasure || 1;
    const focalX = wrap.scrollLeft + wrap.clientWidth * 0.28;
    let bestM = 1;
    let bestD = Infinity;
    for (const m of state.measures) {
      const card = wrap.querySelector(`.h6-page-card[data-page="${m.page}"]`);
      if (!card) continue;
      const mx = card.offsetLeft + ((m.leftPct + m.widthPct * 0.5) / 100) * card.offsetWidth;
      const d = Math.abs(mx - focalX);
      if (d < bestD) { bestD = d; bestM = m.index; }
    }
    return bestM;
  }

  function setStatus(msg) {
    const el = $("h6StatusText");
    if (el) el.textContent = msg;
  }

  async function fetchEngineStatus() {
    try {
      const resp = await fetch("/api/step6/harmony/status");
      const data = await resp.json();
      if (!data || !data.ok) return;
      const pill = $("h6EnginePill");
      if (pill) {
        pill.textContent = data.bachi_ready
          ? (data.llm_ready ? "BACHI 神经网络 + AI 复核就绪" : "BACHI 神经网络（离线就绪）")
          : "轻量模板模式（未检出 BACHI 权重）";
      }
      const sel = $("h6ExampleSelect");
      if (sel && Array.isArray(data.examples)) {
        const prev = sel.value;
        sel.innerHTML = `<option value="">选择内置样例快速体验...</option>` +
          data.examples.map((ex) =>
            `<option value="${escHtml(ex.name)}">${escHtml(ex.stem)} (${ex.size_kb} KB)</option>`
          ).join("");
        if (prev) sel.value = prev;
      }
      const savedSel = $("h6SavedSelect");
      if (savedSel && Array.isArray(data.saved_analyses)) {
        const prevS = savedSel.value || (state.analysis ? state.analysis.analysis_id : "");
        savedSel.innerHTML = `<option value="">打开已存分析...</option>` +
          data.saved_analyses.map((item) => {
            const rawName = String(item.source_label || item.analysis_id);
            const shortName = rawName.length > 16 ? rawName.slice(0, 16) + "…" : rawName;
            const tag = item.has_commentary ? ` · ${item.notes_count || ""}解说` : "";
            const label = `${shortName} (${item.measures_count}m${tag})`;
            return `<option value="${escHtml(item.analysis_id)}" title="${escHtml(rawName)}">${escHtml(label)}</option>`;
          }).join("");
        if (prevS) savedSel.value = prevS;
      }
    } catch (_) {}
  }

  async function loadSavedAnalysisById(analysisId) {
    if (!analysisId) return;
    setStatus(`正在载入已存和声分析 [${analysisId}]...`);
    toggleBusy(true);
    try {
      const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(analysisId)}`);
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(`载入失败：${data.error || resp.statusText}`);
        return;
      }
      await loadAnalysisResult(data.analysis, data.xml_url, data.mtime || 0);
      if ($("h6SavedSelect")) $("h6SavedSelect").value = analysisId;
    } catch (err) {
      setStatus(`载入失败：${err?.message || err}`);
    } finally {
      toggleBusy(false);
    }
  }

  function getActiveRunId() {
    try {
      if (typeof activeTaskState !== "undefined" && activeTaskState && activeTaskState.runId) return activeTaskState.runId;
      if (typeof rosterCurrentRunId !== "undefined" && rosterCurrentRunId) return rosterCurrentRunId;
      if (typeof rosterStep4RunId !== "undefined" && rosterStep4RunId) return rosterStep4RunId;
      if (typeof rosterStep3RunId !== "undefined" && rosterStep3RunId) return rosterStep3RunId;
    } catch (_) {}
    return "";
  }

  async function runAnalysisFromPayload(payload) {
    setStatus("正在运行和声分析（实音抽取 + 神经推理 + 乐理规整 + Viterbi 对齐）...");
    toggleBusy(true);
    try {
      const resp = await fetch("/api/step6/harmony/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(`分析失败：${data.error || data.detail || resp.statusText}`);
        return;
      }
      await loadAnalysisResult(data.analysis, data.xml_url);
    } catch (err) {
      setStatus(`请求失败：${err?.message || err}`);
    } finally {
      toggleBusy(false);
    }
  }

  async function runUploadAnalyze(file) {
    if (!file) return;
    setStatus(`正在上传并分析「${file.name}」...`);
    toggleBusy(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("style", $("h6StyleSelect")?.value || "classical");
      fd.append("granularity", getSelectedGranularity());
      fd.append("key_granularity", $("h6KeyGranSelect")?.value || "macro");
      const resp = await fetch("/api/step6/harmony/upload_analyze", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(`分析失败：${data.error || data.detail || resp.statusText}`);
        return;
      }
      await loadAnalysisResult(data.analysis, data.xml_url);
    } catch (err) {
      setStatus(`上传分析失败：${err?.message || err}`);
    } finally {
      toggleBusy(false);
    }
  }

  function toggleBusy(busy) {
    ["h6AnalyzeBtn", "h6SyncRunBtn", "h6AgentAuditBtn", "h6AuditBtn", "h6UploadBtn"].forEach((id) => {
      const b = $(id);
      if (b) b.disabled = busy;
    });
  }

  function getSelectedGranularity() {
    const active = document.querySelector("#h6GranSeg .h6-seg-btn.active");
    return active ? active.dataset.gran || "standard" : "standard";
  }

  function setSelectedGranularity(gran) {
    document.querySelectorAll("#h6GranSeg .h6-seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.gran === gran);
    });
  }

  function stopLiveSyncWatcher() {
    if (state.liveSyncTimer) {
      clearInterval(state.liveSyncTimer);
      state.liveSyncTimer = null;
    }
    state.liveSyncInFlight = false;
  }

  function startLiveSyncWatcher(analysisId, initialMtime = 0) {
    stopLiveSyncWatcher();
    if (!analysisId) return;
    state.liveSyncMtime = Number(initialMtime) || 0;
    const poll = async () => {
      if (!state.analysis || state.analysis.analysis_id !== analysisId) return;
      if (state.liveSyncInFlight) return;
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      state.liveSyncInFlight = true;
      try {
        const url = `/api/step6/harmony/${encodeURIComponent(analysisId)}/watch?since_mtime=${encodeURIComponent(String(state.liveSyncMtime || 0))}`;
        const resp = await fetch(url, { cache: "no-store" });
        if (!resp.ok) return;
        const data = await resp.json();
        if (!data || !data.ok) return;
        if (typeof data.mtime === "number" && data.mtime > state.liveSyncMtime) {
          state.liveSyncMtime = data.mtime;
        }
        if (data.changed && data.analysis && state.analysis && state.analysis.analysis_id === analysisId) {
          const prevStyle = state.analysis.style || "classical";
          state.analysis = data.analysis;
          if ($("h6StyleSelect") && data.analysis.style) $("h6StyleSelect").value = data.analysis.style;
          if (prevStyle !== data.analysis.style) {
            syncLayersForStyle(data.analysis.style || "classical");
          }
          updateInspectorSummary();
          renderAllOverlayDocks();
          syncCommentaryToMeasure(state.activeMeasure || 1);
          const msg = data.live_status || `已实时同步外部 Agent 写回结果（共 ${(data.analysis.events || []).length} 个和弦）`;
          setStatus(msg);
          if ($("h6AuditBatchStatus")) $("h6AuditBatchStatus").textContent = msg;
        }
      } catch (_) {
        // Silent retry on next interval
      } finally {
        state.liveSyncInFlight = false;
      }
    };
    state.liveSyncTimer = setInterval(poll, 2000);
  }

  async function loadAnalysisResult(analysis, xmlUrl, initialMtime = 0) {
    const prevStyle = state.analysis ? state.analysis.style : null;
    state.analysis = analysis;
    state.activeMeasure = 1;
    resetStageDiffCache();
    if (xmlUrl) state.xmlUrl = xmlUrl;
    setSelectedGranularity(analysis.granularity || "standard");
    if ($("h6StyleSelect") && analysis.style) $("h6StyleSelect").value = analysis.style;
    if (prevStyle !== analysis.style) {
      syncLayersForStyle(analysis.style || "classical");
    }
    updateInspectorSummary();
    if (xmlUrl) {
      await loadScoreIntoWebMscore(xmlUrl);
    } else {
      renderAllOverlayDocks();
    }
    const meta = analysis.score_meta || {};
    const suspN = (analysis.suspicious_spans || []).length;
    setStatus(
      `已分析「${analysis.source_label || meta.title || "乐谱"}」：` +
      `${meta.parts_count || 0} 声部 · ${meta.measures_count || 0} 小节 · ` +
      `${(analysis.events || []).length} 个和弦 · 耗时 ${analysis.elapsed_sec || 0}s` +
      (suspN ? ` · 检出 ${suspN} 处疑难片段可复核` : "")
    );
    startLiveSyncWatcher(analysis.analysis_id, initialMtime);
  }

  function updateInspectorSummary() {
    const a = state.analysis;
    const sumEl = $("h6MetricsBox");
    const suspEl = $("h6SuspList");
    const auditBtn = $("h6AuditBtn");
    const expBtn = $("h6ExportJsonBtn");
    const reportRow = $("h6ReportActions");
    const htmlBtn = $("h6ExportReportHtmlBtn");
    const pdfBtn = $("h6ExportReportPdfBtn");
    if (!a) return;
    const meta = a.score_meta || {};
    const evs = a.events || [];
    const segs = a.key_segments || [];
    const susp = a.suspicious_spans || [];

    if (sumEl) {
      sumEl.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:6px;font-size:12px;">
          <div style="padding:6px 8px;border-radius:10px;background:rgba(255,255,255,0.75);border:1px solid rgba(15,58,74,0.08);">
            <div style="font-size:10.5px;color:var(--sp-ink-500);">规模</div>
            <strong>${meta.parts_count || 0} 轨 · ${meta.measures_count || 0} 小节</strong>
          </div>
          <div style="padding:6px 8px;border-radius:10px;background:rgba(255,255,255,0.75);border:1px solid rgba(15,58,74,0.08);">
            <div style="font-size:10.5px;color:var(--sp-ink-500);">和弦 / 调性段</div>
            <strong>${evs.length} 和弦 · ${segs.length} 调</strong>
          </div>
        </div>`;
    }

    const agentBtn = $("h6AgentAuditBtn");
    if (agentBtn) {
      agentBtn.disabled = false;
      agentBtn.textContent = susp.length
        ? `外部 Agent 分析（免 API · ${susp.length} 处）`
        : "外部 Agent 分析（免 API）";
    }
    if (auditBtn) {
      auditBtn.disabled = !susp.length;
      auditBtn.textContent = susp.length ? `API 自动复核 (${susp.length})` : "API 自动复核 (0)";
    }
    if (expBtn) {
      expBtn.href = `/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/export_json`;
      expBtn.classList.remove("hidden");
    }
    if (reportRow && htmlBtn && pdfBtn) {
      const aidEnc = encodeURIComponent(a.analysis_id);
      const rawTitle = String(meta.title || a.source_name || a.analysis_id || "report")
        .replace(/[\\/:*?"<>|\r\n]+/g, "_")
        .trim()
        .slice(0, 64) || "report";
      htmlBtn.href = `/api/step6/harmony/${aidEnc}/report/html`;
      pdfBtn.href = `/api/step6/harmony/${aidEnc}/report/pdf`;
      pdfBtn.setAttribute("download", `${rawTitle}_和声曲式分析报告.pdf`);
      reportRow.style.display = "grid";
    }

    if (suspEl) {
      if (!susp.length) {
        suspEl.innerHTML = `<div class="sub" style="font-size:11.5px;">未发现明显高风险片段</div>`;
      } else {
        suspEl.innerHTML = susp.map((s) => `
          <button type="button" class="h6-susp-item" data-jump-ev="${s.ev_idx}" data-jump-meas="${s.measure_start}">
            <div class="h6-susp-head">
              <span>m.${s.measure_start}${s.measure_end > s.measure_start ? "-" + s.measure_end : ""} · ${escHtml(s.roman || s.chord_symbol)}</span>
              <span style="font-size:10.5px;opacity:0.8;">${escHtml(prettifySym(s.chord_symbol))}</span>
            </div>
            <div class="h6-susp-reasons">${escHtml((s.reasons || []).join(" · "))}</div>
          </button>
        `).join("");
        suspEl.querySelectorAll(".h6-susp-item").forEach((btn) => {
          btn.addEventListener("click", () => {
            const mi = parseInt(btn.dataset.jumpMeas || "1", 10);
            const evIdx = parseInt(btn.dataset.jumpEv || "-1", 10);
            scrollToMeasure(mi, evIdx);
          });
        });
      }
    }

    resetStageDiffCache();
    renderCommentaryPanel();
    if (hasCommentaryData(a)) {
      setInspectorTab("comm");
    } else if (susp.length) {
      setInspectorTab("susp");
    }
  }

  async function loadScoreIntoWebMscore(xmlUrl) {
    const mySeq = ++state.loadSeq;
    stopPlayback({ reset: true });
    const wrap = $("h6StageWrap");
    if (!wrap) return;
    wrap.innerHTML = `<div class="sub" style="margin:auto;">正在使用 WebMscore 渲染总谱与音头坐标...</div>`;

    if (state.score) {
      const old = state.score;
      state.score = null;
      state.soundFontLoaded = false;
      try { await old.destroy(); } catch (_) {}
    }

    try {
      const resp = await fetch(xmlUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = new Uint8Array(await resp.arrayBuffer());
      let loadBytes = buf;
      let ext = "musicxml";
      if (buf.length >= 2 && buf[0] === 0x50 && buf[1] === 0x4b) {
        ext = "mxl";
      } else if (typeof prepareScrollMusicXml === "function") {
        const prep = prepareScrollMusicXml(buf);
        loadBytes = prep.bytes;
      }

      await WebMscore.ready;
      if (mySeq !== state.loadSeq) return;
      const sc = await WebMscore.load(ext, loadBytes.slice());
      if (mySeq !== state.loadSeq) {
        try { await sc.destroy(); } catch (_) {}
        return;
      }
      state.score = sc;
      state.totalPages = await sc.npages();
      await renderScorePagesAndPositions();
      updatePlaybackButtons();
    } catch (err) {
      if (mySeq !== state.loadSeq) return;
      wrap.innerHTML = `<div class="sub" style="margin:auto;color:#b91c1c;">谱面渲染失败：${escHtml(err?.message || err)}</div>`;
    }
  }

  async function renderScorePagesAndPositions() {
    const wrap = $("h6StageWrap");
    if (!wrap || !state.score) return;
    wrap.innerHTML = "";

    const strip = document.createElement("div");
    strip.className = "h6-strip";

    const cursorBar = document.createElement("div");
    cursorBar.id = "h6CursorBar";
    cursorBar.className = "h6-cursor-bar hidden";
    strip.appendChild(cursorBar);

    const pagesRow = document.createElement("div");
    pagesRow.className = "h6-pages-row";

    const stickyDock = document.createElement("div");
    stickyDock.className = "h6-sticky-dock";

    // Auto-fit initial zoom for tall multi-stave orchestral scores so multiple/all staves are readable immediately
    let autoFitComputed = false;
    let zoomRatio = state.zoom / 100;
    const availStageH = Math.max(240, (wrap.clientHeight || 480) - 135);
    for (let p = 0; p < state.totalPages; p++) {
      const rawSvg = await state.score.saveSvg(p, true);
      const card = document.createElement("div");
      card.className = "h6-page-card";
      card.dataset.page = String(p);

      const host = document.createElement("div");
      host.className = "h6-svg-host";
      host.innerHTML = rawSvg;
      const svg = host.querySelector("svg");
      let vbX = 0, vbY = 0, vbW = 1000, vbH = 800;
      if (svg) {
        const vb = (svg.getAttribute("viewBox") || "").trim().split(/\s+/).map(Number);
        if (vb.length === 4 && vb[2] > 0) {
          [vbX, vbY, vbW, vbH] = vb;
        }
        // Let CSS width:100%; height:auto drive crisp, lag-free vector zoom without WASM re-render
        svg.removeAttribute("width");
        svg.removeAttribute("height");
      }
      const baseW = Math.max(120, Math.round(vbW * 0.34));
      if (!autoFitComputed && vbW > 0 && vbH > 0) {
        autoFitComputed = true;
        const baseH = baseW * (vbH / vbW);
        if (baseH > availStageH * 1.3) {
          const fitPct = Math.max(32, Math.min(100, Math.round((availStageH / baseH) * 100)));
          state.zoom = fitPct;
          zoomRatio = fitPct / 100;
          if ($("h6ZoomRange")) $("h6ZoomRange").value = String(fitPct);
          if ($("h6ZoomLabel")) $("h6ZoomLabel").textContent = `${fitPct}%`;
        }
      }
      const dispW = Math.max(40, Math.round(baseW * zoomRatio));
      card.dataset.baseWidth = String(baseW);
      card.dataset.vbX = String(vbX);
      card.dataset.vbY = String(vbY);
      card.dataset.vbW = String(vbW);
      card.dataset.vbH = String(vbH);
      card.style.width = `${dispW}px`;

      card.appendChild(host);
      pagesRow.appendChild(card);

      const dock = document.createElement("div");
      dock.className = "h6-dock";
      dock.dataset.page = String(p);
      dock.dataset.baseWidth = String(baseW);
      dock.style.width = `${dispW}px`;
      stickyDock.appendChild(dock);
    }

    strip.appendChild(pagesRow);
    strip.appendChild(stickyDock);
    wrap.appendChild(strip);

    await extractExactPositions();
    renderAllOverlayDocks();
  }

  function applyZoomImmediate(pct, focalClientX = null, focalClientY = null) {
    const clamped = Math.max(10, Math.min(400, Math.round(pct)));
    state.zoom = clamped;
    if ($("h6ZoomRange")) $("h6ZoomRange").value = String(clamped);
    if ($("h6ZoomLabel")) $("h6ZoomLabel").textContent = `${clamped}%`;

    const wrap = $("h6StageWrap");
    if (!wrap) return;
    const pagesRow = wrap.querySelector(".h6-pages-row");
    const stickyDock = wrap.querySelector(".h6-sticky-dock");
    if (!pagesRow) return;

    const cards = pagesRow.querySelectorAll(".h6-page-card");
    const docks = stickyDock ? stickyDock.querySelectorAll(".h6-dock") : [];
    if (!cards.length) return;

    const cs = getComputedStyle(wrap);
    const padLeft = parseFloat(cs.paddingLeft || "0") || 0;
    const padTop = parseFloat(cs.paddingTop || "0") || 0;
    const dockH = stickyDock ? stickyDock.offsetHeight : 0;

    let ax = wrap.clientWidth / 2;
    let ay = Math.max(40, (wrap.clientHeight - dockH) / 2);
    if (focalClientX != null && focalClientY != null) {
      const rect = wrap.getBoundingClientRect();
      ax = Math.max(0, Math.min(wrap.clientWidth, focalClientX - rect.left));
      ay = Math.max(0, Math.min(wrap.clientHeight, focalClientY - rect.top));
    }

    const oldRowW = Math.max(1, pagesRow.offsetWidth);
    const oldRowH = Math.max(1, pagesRow.offsetHeight);
    const rx = (wrap.scrollLeft + ax - padLeft) / oldRowW;
    const ry = (wrap.scrollTop + ay - padTop) / oldRowH;

    const scale = clamped / 100;
    for (let i = 0; i < cards.length; i++) {
      const baseW = parseFloat(cards[i].dataset.baseWidth || "760") || 760;
      const wPx = `${Math.max(40, Math.round(baseW * scale))}px`;
      cards[i].style.width = wPx;
      if (docks[i]) docks[i].style.width = wPx;
    }

    const newRowW = pagesRow.offsetWidth;
    const newRowH = pagesRow.offsetHeight;
    wrap.scrollLeft = Math.max(0, rx * newRowW + padLeft - ax);
    wrap.scrollTop = Math.max(0, ry * newRowH + padTop - ay);

    if (state.timeline.length && !$("h6CursorBar")?.classList.contains("hidden")) {
      updateCursorVisual(false);
    }
    if (stickyDock) {
      const wasCompact = stickyDock.classList.contains("is-compact-zoom");
      const nowCompact = clamped < 55;
      stickyDock.classList.toggle("is-compact-zoom", nowCompact);
      if (wasCompact !== nowCompact) {
        // Font size changed across compact threshold: refresh cached natural widths
        stickyDock.querySelectorAll(".h6-chord-item").forEach((el) => { delete el.dataset.natW; });
      }
      layoutDockChords();
    }
  }

  function setZoomPercent(pct, focalClientX = null, focalClientY = null) {
    const clamped = Math.max(10, Math.min(400, Math.round(pct)));
    if ($("h6ZoomRange")) $("h6ZoomRange").value = String(clamped);
    if ($("h6ZoomLabel")) $("h6ZoomLabel").textContent = `${clamped}%`;
    state.pendingZoom = { pct: clamped, fx: focalClientX, fy: focalClientY };
    if (state.zoomRafId) return;
    state.zoomRafId = requestAnimationFrame(() => {
      state.zoomRafId = 0;
      const req = state.pendingZoom;
      state.pendingZoom = null;
      if (req) applyZoomImmediate(req.pct, req.fx, req.fy);
    });
  }

  async function extractExactPositions() {
    state.measures = [];
    state.segmentsByMeas = {};
    state.timeline = [];
    state.durationSec = 0;
    if (!state.score) return;

    const cards = $("h6StageWrap").querySelectorAll(".h6-page-card");
    let mpos = null;
    let spos = null;
    try { mpos = await state.score.measurePositions(); } catch (_) {}
    try { spos = await state.score.segmentPositions(); } catch (_) {}

    const firstCard = cards[0];
    const origVbW = firstCard ? (parseFloat(firstCard.dataset.vbW || "1000") || 1000) : 1000;

    const mposElToMeas = new Map();
    if (mpos && Array.isArray(mpos.elements)) {
      const posW = (mpos.pageSize && mpos.pageSize.width) || origVbW;
      const scaleX = origVbW / posW;
      mpos.elements.forEach((el, idx) => {
        const pIdx = el.page || 0;
        const c = cards[pIdx] || cards[0];
        if (!c) return;
        const vbX = parseFloat(c.dataset.vbX || "0") || 0;
        const vbW = parseFloat(c.dataset.vbW || "1000") || 1000;
        const leftPct = Math.max(0, Math.min(100, ((el.x * scaleX - vbX) / vbW) * 100));
        const widthPct = Math.max(0.2, Math.min(100 - leftPct, ((el.sx * scaleX) / vbW) * 100));
        const mIdx = idx + 1;
        mposElToMeas.set(el.id, mIdx);
        state.measures.push({
          index: mIdx,
          page: pIdx,
          leftPct,
          widthPct,
          svgX: el.x * scaleX,
          svgW: (el.sx || 0) * scaleX,
        });
      });
    }

    const usingMeasureFallback = !spos || !Array.isArray(spos.elements) || !Array.isArray(spos.events) || !spos.events.length;
    if (usingMeasureFallback) {
      spos = mpos;
    }

    if (spos && Array.isArray(spos.elements) && Array.isArray(spos.events) && spos.events.length) {
      const posW = (spos.pageSize && spos.pageSize.width) || origVbW;
      const scaleX = origVbW / posW;
      const elMap = new Map();
      for (const el of spos.elements) elMap.set(el.id, el);

      const pts = [];
      for (const ev of spos.events) {
        const el = elMap.get(ev.elid);
        if (!el) continue;
        const pIdx = el.page || 0;
        const c = cards[pIdx] || cards[0];
        if (!c) continue;
        const vbX = parseFloat(c.dataset.vbX || "0") || 0;
        const vbW = parseFloat(c.dataset.vbW || "1000") || 1000;
        const leftPct = Math.max(0, Math.min(100, ((el.x * scaleX - vbX) / vbW) * 100));
        const timeSec = (ev.position || 0) / 1000;
        const directMeas = usingMeasureFallback ? (mposElToMeas.get(el.id) || 0) : 0;
        pts.push({ page: pIdx, svgX: el.x * scaleX, leftPct, timeSec, measureIndex: directMeas });
      }
      pts.sort((a, b) => a.timeSec - b.timeSec || a.svgX - b.svgX);
      for (const pt of pts) {
        const prev = state.timeline[state.timeline.length - 1];
        if (!prev || Math.abs(pt.timeSec - prev.timeSec) > 0.005) {
          state.timeline.push(pt);
        }
      }

      // Bucket notehead columns into each measure (first pass only for X-anchoring) while tagging every timeline point for repeat-aware playback
      const measByPage = new Map();
      for (const m of state.measures) {
        if (!measByPage.has(m.page)) measByPage.set(m.page, []);
        measByPage.get(m.page).push(m);
      }
      const closedFirstPass = new Set();
      let prevHitM = -1;
      for (const pt of state.timeline) {
        let mIdx = pt.measureIndex || 0;
        if (!mIdx) {
          const pms = measByPage.get(pt.page) || [];
          // Prefer exact barline start match first (fixes IEEE-754 leftPct == prev.leftPct + prev.widthPct stealing next bar!)
          let hit = pms.find((m) => Math.abs(pt.leftPct - m.leftPct) < 1e-4);
          if (!hit) {
            hit = pms.find((m) => pt.leftPct >= m.leftPct - 1e-5 && pt.leftPct < m.leftPct + m.widthPct - 1e-5);
          }
          if (!hit && pms.length) {
            let bestM = pms[0];
            let bestD = Infinity;
            for (const m of pms) {
              const d = pt.leftPct < m.leftPct
                ? (m.leftPct - pt.leftPct)
                : (pt.leftPct - (m.leftPct + m.widthPct));
              if (d < bestD) { bestD = d; bestM = m; }
            }
            hit = bestM;
          }
          if (hit) mIdx = hit.index;
        }
        if (!mIdx) continue;
        pt.measureIndex = mIdx;
        if (prevHitM > 0 && prevHitM !== mIdx) {
          closedFirstPass.add(prevHitM);
        }
        prevHitM = mIdx;
        if (!closedFirstPass.has(mIdx)) {
          if (!state.segmentsByMeas[mIdx]) state.segmentsByMeas[mIdx] = [];
          state.segmentsByMeas[mIdx].push(pt);
        }
      }
      // Compute exact intra-measure beat fraction per contiguous pass run using next measure's true onset time
      let runStart = 0;
      while (runStart < state.timeline.length) {
        const mId = state.timeline[runStart].measureIndex;
        let runEnd = runStart;
        while (
          runEnd + 1 < state.timeline.length &&
          state.timeline[runEnd + 1].measureIndex === mId &&
          state.timeline[runEnd + 1].svgX >= state.timeline[runEnd].svgX - 2
        ) {
          runEnd++;
        }
        const count = runEnd - runStart + 1;
        const t0 = state.timeline[runStart].timeSec;
        const nxtPt = state.timeline[runEnd + 1];
        const hasForwardNext = nxtPt && nxtPt.timeSec > t0 + 0.05 && !(nxtPt.page < state.timeline[runEnd].page || (nxtPt.page === state.timeline[runEnd].page && nxtPt.svgX < state.timeline[runEnd].svgX - 2));
        if (count >= 2) {
          const fallbackSpan = Math.max(0.05, state.timeline[runEnd].timeSec - t0) * (count / Math.max(1, count - 0.5));
          const mDurSec = hasForwardNext ? Math.max(0.05, nxtPt.timeSec - t0) : fallbackSpan;
          for (let k = runStart; k <= runEnd; k++) {
            state.timeline[k].frac = Math.min(0.98, Math.max(0, (state.timeline[k].timeSec - t0) / mDurSec));
          }
        } else {
          state.timeline[runStart].frac = 0;
        }
        runStart = runEnd + 1;
      }

      if (state.timeline.length) {
        let metaDur = 0;
        try {
          const meta = await state.score.metadata();
          if (meta && meta.duration > 0) metaDur = Number(meta.duration) || 0;
        } catch (_) {}
        const lastT = state.timeline[state.timeline.length - 1].timeSec;
        state.durationSec = Math.max(lastT + 1.5, metaDur);

        // If WebMscore audio expands a full repeat (metaDur ~= 2x lastT) without duplicating events, mirror the repeat pass cleanly
        const hasBackwardJump = state.timeline.some((pt, idx) => {
          if (idx === 0) return false;
          const prev = state.timeline[idx - 1];
          return pt.page < prev.page || (pt.page === prev.page && pt.svgX < prev.svgX - 2);
        });
        if (!hasBackwardJump && metaDur > lastT * 1.72 && state.timeline.length >= 4) {
          const singlePassDur = metaDur / 2;
          const baseCopy = state.timeline.map((pt) => ({ ...pt }));
          for (const pt of baseCopy) {
            state.timeline.push({ ...pt, timeSec: pt.timeSec + singlePassDur });
          }
        }
      }
    }

    // Safety fallback: if WebMscore segment/measure events are unavailable, synthesize timeline from measures + metadata
    if (!state.timeline.length && state.measures.length) {
      let metaDur = 0;
      try {
        const meta = await state.score.metadata();
        if (meta && meta.duration > 0) metaDur = Number(meta.duration) || 0;
      } catch (_) {}
      const scoreMetaMeas = (state.analysis && state.analysis.score_meta && state.analysis.score_meta.measures) || [];
      const totalQb = scoreMetaMeas.length
        ? scoreMetaMeas.reduce((acc, x) => acc + (Number(x.dur_qb) || 2), 0)
        : state.measures.length * 2;
      const totalSec = metaDur > 1 ? metaDur : Math.max(10, totalQb * 0.5);
      const secPerQb = totalSec / Math.max(1, totalQb);
      let accQb = 0;
      state.measures.forEach((m, idx) => {
        const durQb = scoreMetaMeas[idx] ? (Number(scoreMetaMeas[idx].dur_qb) || 2) : 2;
        const timeSec = accQb * secPerQb;
        const pt = { page: m.page, svgX: m.svgX, leftPct: m.leftPct, timeSec, frac: 0, measureIndex: m.index };
        state.timeline.push(pt);
        state.segmentsByMeas[m.index] = [pt];
        accQb += durQb;
      });
      state.durationSec = totalSec;
    }

    const tl = $("h6TimeLabel");
    if (tl) tl.textContent = `${formatSec(state.cursorSec)} / ${formatSec(state.durationSec)}`;
  }

  function resolveChordAnchor(ev) {
    const m = state.measures.find((x) => x.index === ev.measure_index);
    if (!m) return null;
    const segs = state.segmentsByMeas[m.index] || [];
    const targetFrac = Math.max(0, Math.min(0.96, Number(ev.measure_frac || 0)));
    if (segs.length >= 2) {
      // Snap to nearest real notehead column in this measure when within reasonable beat tolerance
      let best = segs[0];
      let bestD = Math.abs((best.frac || 0) - targetFrac);
      for (const s of segs) {
        const d = Math.abs((s.frac || 0) - targetFrac);
        if (d < bestD) {
          best = s;
          bestD = d;
        }
      }
      if (bestD <= 0.16) {
        return { page: m.page, leftPct: best.leftPct, timeSec: best.timeSec };
      }
    } else if (segs.length === 1 && targetFrac <= 0.04) {
      return { page: m.page, leftPct: segs[0].leftPct, timeSec: segs[0].timeSec };
    }
    // Smooth proportional placement inside the measure box (so b1.5/b2/b2.5 never collapse onto b1!)
    const padLeft = m.widthPct * 0.06;
    const usable = Math.max(0.2, m.widthPct * 0.88);
    let interpTime = segs.length ? segs[0].timeSec : null;
    if (interpTime != null && targetFrac > 0.01) {
      const nextSegs = state.segmentsByMeas[m.index + 1];
      if (nextSegs && nextSegs.length && nextSegs[0].timeSec > interpTime + 0.05) {
        interpTime = interpTime + targetFrac * (nextSegs[0].timeSec - interpTime);
      }
    }
    return {
      page: m.page,
      leftPct: m.leftPct + padLeft + targetFrac * usable,
      timeSec: interpTime,
    };
  }

  function ensureDotPopover() {
    let pop = $("h6DotPopover");
    if (!pop) {
      pop = document.createElement("div");
      pop.id = "h6DotPopover";
      pop.className = "h6-dot-popover hidden";
      pop.innerHTML =
        `<span class="h6-dot-pop-stem" aria-hidden="true"></span>` +
        `<div class="h6-dot-pop-card">` +
          `<span id="h6DotPopMain" class="h6-dot-pop-main"></span>` +
          `<span id="h6DotPopMeta" class="h6-dot-pop-meta"></span>` +
        `</div>`;
      document.body.appendChild(pop);
    }
    return pop;
  }

  function showDotPopoverFor(el) {
    if (!el || !el.classList.contains("is-dot")) return;
    const pop = ensureDotPopover();
    const mainEl = $("h6DotPopMain");
    const metaEl = $("h6DotPopMeta");
    if (mainEl) mainEl.innerHTML = el.dataset.popHtml || escHtml(el.dataset.popText || "");
    if (metaEl) metaEl.textContent = el.dataset.popMeta || "";

    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const topY = rect.bottom + 1;

    pop.classList.remove("hidden");
    // Clamp horizontally within viewport so edge dots never clip off screen
    const popW = pop.offsetWidth || 120;
    const safeX = Math.max(popW / 2 + 8, Math.min(window.innerWidth - popW / 2 - 8, cx));
    pop.style.left = `${Math.round(safeX)}px`;
    pop.style.top = `${Math.round(topY)}px`;
    // If dot is very near bottom edge of window, flip slightly upward just below the dot or above if impossible
    const popH = pop.offsetHeight || 42;
    if (topY + popH > window.innerHeight - 6) {
      pop.style.top = `${Math.max(8, Math.round(rect.top - popH - 2))}px`;
    }
    el.classList.add("is-dot-open");
  }

  function hideDotPopover(el = null) {
    const pop = $("h6DotPopover");
    if (pop) pop.classList.add("hidden");
    if (el) {
      el.classList.remove("is-dot-open");
    } else {
      document.querySelectorAll(".h6-chord-item.is-dot-open").forEach((x) => x.classList.remove("is-dot-open"));
    }
  }

  function layoutDockChords() {
    const wrap = $("h6StageWrap");
    if (!wrap) return;
    hideDotPopover();
    const docks = wrap.querySelectorAll(".h6-dock");
    if (!docks.length) return;
    const GAP = 5;

    docks.forEach((dock) => {
      const dockW = dock.offsetWidth || parseFloat(dock.style.width || "0") || 0;
      if (dockW <= 20) return;
      const rows = dock.querySelectorAll(".h6-row-roman, .h6-row-tsd, .h6-row-sym");
      rows.forEach((row) => {
        const items = Array.from(row.querySelectorAll(".h6-chord-item"));
        if (!items.length) return;

        // First measure natural pill widths (removing is-dot temporarily only if not yet cached)
        const entries = items.map((el) => {
          const leftPct = parseFloat(el.style.left || "0") || 0;
          const x = (leftPct / 100) * dockW;
          let natW = parseFloat(el.dataset.natW || "0") || 0;
          if (!natW) {
            const wasDot = el.classList.contains("is-dot");
            if (wasDot) el.classList.remove("is-dot");
            natW = Math.ceil(el.scrollWidth || el.offsetWidth || 28);
            el.dataset.natW = String(natW);
            if (wasDot) el.classList.add("is-dot");
          }
          const prio = parseInt(el.dataset.prio || "2", 10);
          return { el, x, natW, prio, showFull: false };
        });

        // Sort by musical priority:
        //   0 = First chord in measure (downbeat anchor)
        //   1 = Half-bar strong beat (beat 3)
        //   2 = Other on-beats (beats 2, 4)
        //   3 = Off-beat / half-beat chords (b1.5, b2.5, b3.5, b4.5)
        // Within same priority, left-to-right order.
        const byPrio = entries.slice().sort((a, b) => a.prio - b.prio || a.x - b.x);
        const placed = []; // [{l, r}]

        for (const ent of byPrio) {
          const l = ent.x;
          const r = ent.x + ent.natW;
          let collides = false;
          for (let j = 0; j < placed.length; j++) {
            const p = placed[j];
            if (l < p.r + GAP && r + GAP > p.l) {
              collides = true;
              break;
            }
          }
          if (!collides) {
            ent.showFull = true;
            placed.push({ l, r });
          } else {
            ent.showFull = false;
          }
        }

        // Apply crisp single-line pill vs tidy interactive dot;
        // if a dot's exact notehead X falls inside a full pill's width, perch the dot cleanly on the top edge so it never covers text!
        for (const ent of entries) {
          const isDot = !ent.showFull;
          ent.el.classList.toggle("is-dot", isDot);
          let overPill = false;
          if (isDot) {
            for (let j = 0; j < placed.length; j++) {
              const p = placed[j];
              if (ent.x >= p.l - 5 && ent.x <= p.r + 5) {
                overPill = true;
                break;
              }
            }
          }
          ent.el.classList.toggle("is-dot-edge", overPill);
        }
      });
    });
  }

  function renderAllOverlayDocks() {
    const a = state.analysis;
    const stickyDock = $("h6StageWrap")?.querySelector(".h6-sticky-dock");
    if (stickyDock) {
      stickyDock.classList.toggle("is-compact-zoom", (state.zoom || 100) < 55);
    }
    const docks = $("h6StageWrap")?.querySelectorAll(".h6-dock") || [];
    docks.forEach((d) => { d.innerHTML = ""; });
    if (!a || !docks.length) return;

    const L = state.layers;
    const evs = a.events || [];
    const segs = a.key_segments || [];
    const suspSet = new Set((a.suspicious_spans || []).map((s) => s.ev_idx));

    const isModern = a.style === "modern";
    docks.forEach((dock) => {
      dock.classList.toggle("is-modern-mode", isModern);
      const pIdx = parseInt(dock.dataset.page || "0", 10);
      const pageMeasures = state.measures.filter((m) => m.page === pIdx);
      if (!pageMeasures.length) return;

      const addBarTicks = (rowEl) => {
        for (const m of pageMeasures) {
          const tk = document.createElement("span");
          tk.className = "h6-bar-tick";
          tk.style.left = `${m.leftPct}%`;
          rowEl.appendChild(tk);
        }
      };

      // 1. Key Ribbon Row
      if (L.keyRibbon) {
        const rowK = document.createElement("div");
        rowK.className = "h6-row h6-row-key";
        segs.forEach((seg, sIdx) => {
          const ms = pageMeasures.filter((m) => m.index >= seg.start_measure && m.index <= seg.end_measure);
          if (!ms.length) return;
          const x0 = ms[0].leftPct;
          const lastM = ms[ms.length - 1];
          const w = Math.max(1.2, (lastM.leftPct + lastM.widthPct) - x0);
          const pal = KEY_PALETTES[(seg.key_pc || 0) % 12];
          const el = document.createElement("div");
          el.className = "h6-key-seg";
          el.style.left = `${x0}%`;
          el.style.width = `calc(${w}% - 3px)`;
          el.style.background = pal.bg;
          el.style.color = pal.fg;
          el.title = `${KEY_CN[seg.local_key] || seg.local_key}（m.${seg.start_measure}–m.${seg.end_measure}）· 点击修改调性`;
          el.innerHTML = `<span class="h6-key-lbl">${escHtml(KEY_CN[seg.local_key] || seg.local_key)}</span>`;
          el.addEventListener("click", (e) => {
            if (state.justDragged) return;
            e.stopPropagation();
            openKeyEditor(sIdx, seg);
          });
          rowK.appendChild(el);
        });
        // Subtle blue indicator dots on measures that carry a commentary [说明]
        const commNotes = (a.commentary && a.commentary.notes) || [];
        commNotes.forEach((n) => {
          const m = pageMeasures.find((x) => x.index === n.measure);
          if (!m) return;
          const dot = document.createElement("span");
          dot.className = "h6-note-dot";
          dot.style.left = `${m.leftPct + Math.min(m.widthPct * 0.25, 1.5)}%`;
          dot.title = `第 ${n.measure}${n.end_measure > n.measure ? "–" + n.end_measure : ""} 小节说明：${n.text}`;
          dot.addEventListener("click", (e) => {
            if (state.justDragged) return;
            e.stopPropagation();
            scrollToMeasure(n.measure);
          });
          rowK.appendChild(dot);
        });
        dock.appendChild(rowK);
      }

      // Gather chords belonging to this page and compute musical display priority
      const pageChords = [];
      const firstEvInMeas = new Set();
      evs.forEach((ev, evIdx) => {
        const anchor = resolveChordAnchor(ev);
        if (!anchor || anchor.page !== pIdx) return;
        const mi = Number(ev.measure_index || 0);
        const isFirst = !firstEvInMeas.has(mi);
        if (isFirst) firstEvInMeas.add(mi);
        const bt = Number(ev.beat_in_measure || 1);
        const isOnBeat = Math.abs(bt - Math.round(bt)) < 0.05;
        let prio = 3; // off-beat (b1.5, b2.5, b3.5, b4.5)
        if (isFirst) prio = 0; // first chord of the measure (highest priority!)
        else if (isOnBeat && Math.round(bt) === 3) prio = 1; // strong half-bar beat
        else if (isOnBeat) prio = 2; // other integer on-beats (b2, b4)
        pageChords.push({ ev, evIdx, anchor, prio });
      });

      const attachDotHover = (item, popHtml, popMeta) => {
        item.dataset.popHtml = popHtml;
        item.dataset.popMeta = popMeta;
        item.addEventListener("mouseenter", () => showDotPopoverFor(item));
        item.addEventListener("mouseleave", () => hideDotPopover(item));
      };

      // 2. Roman Numeral Row (auto-prefixes key tag when Key Ribbon is toggled OFF!)
      if (L.roman) {
        const rowR = document.createElement("div");
        rowR.className = "h6-row h6-row-roman";
        addBarTicks(rowR);
        for (const { ev, evIdx, anchor, prio } of pageChords) {
          const item = document.createElement("div");
          item.className = "h6-chord-item";
          if (suspSet.has(evIdx)) item.classList.add("is-suspicious");
          if (ev.audited) item.classList.add("is-audited");
          item.dataset.evIdx = String(evIdx);
          item.dataset.prio = String(prio);
          item.style.left = `${anchor.leftPct}%`;
          const pal = KEY_PALETTES[(ev.key_pc || 0) % 12];
          const prefixHtml = !L.keyRibbon
            ? `<span class="h6-key-tag" style="background:${pal.bg};color:${pal.fg};">${escHtml(KEY_SHORT[ev.local_key] || ev.local_key || "")}</span>`
            : "";
          const rnMarkup = `<span class="h6-roman-text">${renderRomanHtml(ev.roman, L.notation)}</span>`;
          item.innerHTML = `${prefixHtml}${rnMarkup}`;
          item.title = `m.${ev.measure_index} b${ev.beat_in_measure} · ${ev.local_key || ""} · ${ev.roman || ""} (${prettifySym(ev.chord_symbol)}) · 点击编辑`;
          attachDotHover(item, rnMarkup, `m.${ev.measure_index} · b${ev.beat_in_measure}`);
          item.addEventListener("click", (e) => {
            if (state.justDragged) return;
            e.stopPropagation();
            hideDotPopover(item);
            if (anchor.timeSec != null) seekToSec(anchor.timeSec);
            openChordEditor(evIdx, ev);
          });
          rowR.appendChild(item);
        }
        dock.appendChild(rowR);
      }

      // 3. Optional T / S / D Functional Badge Row (supports honest 色彩 / 经过 overrides)
      if (L.tsd) {
        const rowT = document.createElement("div");
        rowT.className = "h6-row h6-row-tsd";
        addBarTicks(rowT);
        for (const { ev, evIdx, anchor, prio } of pageChords) {
          const fo = String(ev.func_override || "").toLowerCase();
          let grp = (ev.tsd && ev.tsd.group) || "T";
          let lbl = (ev.tsd && ev.tsd.label) || "";
          if (fo === "color") {
            grp = "color";
            lbl = "色彩";
          } else if (fo === "passing") {
            grp = "passing";
            lbl = "经过";
          } else {
            if (!lbl) continue;
            lbl = lbl === "K64" ? "K⁶₄" : lbl === "Kb64" ? "K♭⁶₄" : lbl;
          }
          const item = document.createElement("div");
          item.className = "h6-chord-item";
          item.dataset.evIdx = String(evIdx);
          item.dataset.prio = String(prio);
          item.style.left = `${anchor.leftPct}%`;
          const tsdMarkup = `<span class="h6-tsd-badge h6-tsd-${escHtml(grp)}">${escHtml(lbl)}</span>`;
          item.innerHTML = tsdMarkup;
          attachDotHover(item, tsdMarkup, `m.${ev.measure_index} · b${ev.beat_in_measure}`);
          item.addEventListener("click", (e) => {
            if (state.justDragged) return;
            e.stopPropagation();
            hideDotPopover(item);
            openChordEditor(evIdx, ev);
          });
          rowT.appendChild(item);
        }
        dock.appendChild(rowT);
      }

      // 4. Concert-Spelled Absolute Chord Symbol Row (never prefixed with key)
      if (L.symbol) {
        const rowS = document.createElement("div");
        rowS.className = "h6-row h6-row-sym";
        addBarTicks(rowS);
        for (const { ev, evIdx, anchor, prio } of pageChords) {
          const item = document.createElement("div");
          item.className = "h6-chord-item";
          if (isModern && suspSet.has(evIdx)) item.classList.add("is-suspicious");
          if (isModern && ev.audited) item.classList.add("is-audited");
          item.dataset.evIdx = String(evIdx);
          item.dataset.prio = String(prio);
          item.style.left = `${anchor.leftPct}%`;
          const dispSym = prettifySym(ev.chord_symbol, isModern);
          item.innerHTML = `<span class="h6-sym-text">${escHtml(dispSym)}</span>`;
          item.title = `m.${ev.measure_index} b${ev.beat_in_measure} · ${ev.local_key || ""} · ${dispSym} · 点击编辑`;
          attachDotHover(item, escHtml(dispSym), `m.${ev.measure_index} · b${ev.beat_in_measure}`);
          item.addEventListener("click", (e) => {
            if (state.justDragged) return;
            e.stopPropagation();
            hideDotPopover(item);
            if (anchor.timeSec != null) seekToSec(anchor.timeSec);
            openChordEditor(evIdx, ev);
          });
          rowS.appendChild(item);
        }
        dock.appendChild(rowS);
      }
    });

    // Preserve active-chord highlight on freshly rendered sticky dock
    const activeIdx = state.lastHeroEvIdx >= 0
      ? state.lastHeroEvIdx
      : findActiveEventIdx(state.activeMeasure || 1, state.cursorSec);
    if (activeIdx >= 0) {
      $("h6StageWrap")
        ?.querySelectorAll(`.h6-chord-item[data-ev-idx="${activeIdx}"]`)
        .forEach((el) => el.classList.add("is-active"));
    }
    layoutDockChords();
  }

  function scrollToMeasure(measureIdx, highlightEvIdx = -1) {
    const m = state.measures.find((x) => x.index === measureIdx);
    const wrap = $("h6StageWrap");
    if (!m || !wrap) return;
    const card = wrap.querySelector(`.h6-page-card[data-page="${m.page}"]`);
    if (!card) return;
    const targetX = card.offsetLeft + (m.leftPct / 100) * card.offsetWidth;
    wrap.scrollTo({ left: Math.max(0, targetX - wrap.clientWidth * 0.25), behavior: "smooth" });
    wrap.querySelectorAll(".h6-chord-item.is-active").forEach((el) => el.classList.remove("is-active"));
    if (highlightEvIdx >= 0) {
      wrap.querySelectorAll(`.h6-chord-item[data-ev-idx="${highlightEvIdx}"]`).forEach((el) => el.classList.add("is-active"));
    }
    syncCommentaryToMeasure(measureIdx, highlightEvIdx);
  }

  // ===== Offline SoundFont Playback =====
  async function ensureSoundFont() {
    if (!state.score || state.soundFontLoaded) return;
    if (!state.sfCache) {
      const r = await fetch("/static/soundfonts/MuseScore_General_HQ.sf3");
      if (!r.ok) throw new Error("音色库加载失败");
      state.sfCache = new Uint8Array(await r.arrayBuffer());
    }
    await state.score.setSoundFont(state.sfCache.slice());
    state.soundFontLoaded = true;
  }

  function timeToWrapX(sec) {
    const wrap = $("h6StageWrap");
    if (!wrap || !state.timeline.length) return 0;
    const tl = state.timeline;
    let i = 0;
    while (i + 1 < tl.length && tl[i + 1].timeSec <= sec) i++;
    const a = tl[i];
    const b = tl[i + 1];
    const cardA = wrap.querySelector(`.h6-page-card[data-page="${a.page}"]`);
    if (!cardA) return 0;
    const xA = cardA.offsetLeft + (a.leftPct / 100) * cardA.offsetWidth;
    if (!b || b.timeSec <= a.timeSec + 0.001) return xA;
    // Detect backward repeat jump (e.g. m.124 -> m.1) or cross-page jump: advance across measure a, then snap cleanly to b
    const isBackwardRepeat = b.page < a.page || (b.page === a.page && b.svgX < a.svgX - 2);
    if (isBackwardRepeat || b.page !== a.page) {
      const mA = a.measureIndex ? state.measures.find((m) => m.index === a.measureIndex) : null;
      if (mA) {
        const mEndX = cardA.offsetLeft + ((mA.leftPct + mA.widthPct) / 100) * cardA.offsetWidth;
        const ratio = Math.max(0, Math.min(1, (sec - a.timeSec) / (b.timeSec - a.timeSec)));
        return xA + Math.max(0, mEndX - xA) * ratio;
      }
      return xA;
    }
    const xB = cardA.offsetLeft + (b.leftPct / 100) * cardA.offsetWidth;
    const ratio = Math.max(0, Math.min(1, (sec - a.timeSec) / (b.timeSec - a.timeSec)));
    return xA + (xB - xA) * ratio;
  }

  function updateCursorVisual(autoFollow = false) {
    const bar = $("h6CursorBar");
    const wrap = $("h6StageWrap");
    const strip = wrap?.querySelector(".h6-strip");
    if (!bar || !wrap || !strip || !state.timeline.length) return;
    const x = timeToWrapX(state.cursorSec);
    bar.style.left = `${Math.round(x)}px`;
    bar.style.height = `${Math.max(180, strip.offsetHeight)}px`;
    bar.classList.remove("hidden");
    const tl = $("h6TimeLabel");
    if (tl) tl.textContent = `${formatSec(state.cursorSec)} / ${formatSec(state.durationSec)}`;
    const curM = findMeasureAtSec(state.cursorSec);
    if (curM) {
      syncCommentaryToMeasure(curM, -1, state.cursorSec);
    }
    if (autoFollow && state.playing) {
      const cs = getComputedStyle(wrap);
      const padLeft = parseFloat(cs.paddingLeft || "0") || 0;
      const viewX = x + padLeft;
      const vl = wrap.scrollLeft;
      const vr = vl + wrap.clientWidth;
      if (viewX > vr - 120 || viewX < vl + 40) {
        wrap.scrollLeft = Math.max(0, viewX - wrap.clientWidth * 0.25);
      }
    }
  }

  function seekToSec(sec) {
    const wasPlaying = state.playing;
    if (wasPlaying) stopPlayback({ reset: false });
    state.cursorSec = Math.max(0, Math.min(state.durationSec || 0, sec));
    updateCursorVisual(false);
    if (wasPlaying) startPlayback();
  }

  function updatePlaybackButtons() {
    const playBtn = $("h6PlayBtn");
    const stopBtn = $("h6StopBtn");
    const ready = Boolean(state.score && state.timeline.length);
    if (playBtn) {
      playBtn.disabled = !ready;
      playBtn.innerHTML = state.playing
        ? `<svg class="sp-ico" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>`
        : `<svg class="sp-ico" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>`;
    }
    if (stopBtn) stopBtn.disabled = !ready;
  }

  function stopPlayback(opts = {}) {
    state.playSession++;
    state.playing = false;
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = 0;
    }
    for (const src of state.activeSources) {
      try { src.stop(); } catch (_) {}
    }
    state.activeSources = [];
    if (opts.reset) {
      state.cursorSec = 0;
      const bar = $("h6CursorBar");
      if (bar) bar.classList.add("hidden");
    }
    updatePlaybackButtons();
    const tl = $("h6TimeLabel");
    if (tl) tl.textContent = `${formatSec(state.cursorSec)} / ${formatSec(state.durationSec)}`;
  }

  async function startPlayback() {
    if (!state.score || !state.timeline.length) return;
    if (state.playing) {
      stopPlayback({ reset: false });
      return;
    }
    const mySess = ++state.playSession;
    state.playing = true;
    updatePlaybackButtons();
    let batchFn = null;
    try {
      setStatus("正在准备离线音色库试听...");
      await ensureSoundFont();
      if (mySess !== state.playSession || !state.playing) return;
      if (!state.audioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        state.audioCtx = new AC({ sampleRate: 44100 });
      }
      if (state.audioCtx.state === "suspended") await state.audioCtx.resume();
      batchFn = await state.score.synthAudioBatch(state.cursorSec, 48);
      const first = await batchFn(false);
      if (mySess !== state.playSession || !state.playing) {
        try { await batchFn(true); } catch (_) {}
        return;
      }
      state.streamOriginSec = state.cursorSec;
      state.streamOriginCtx = state.audioCtx.currentTime + 0.08;
      let nextCtx = state.streamOriginCtx;
      let reachedEnd = false;

      const schedule = (results) => {
        if (!Array.isArray(results) || !results.length) { reachedEnd = true; return; }
        let frames = 0;
        const slices = [];
        for (const r of results) {
          if (r && r.chunk && r.chunk.byteLength >= 8) {
            const f = r.chunk.byteLength >> 3;
            slices.push({ buf: r.chunk.buffer, off: r.chunk.byteOffset, f });
            frames += f;
          }
          if (r && r.done) { reachedEnd = true; break; }
        }
        if (frames <= 0) return;
        const ab = state.audioCtx.createBuffer(2, frames, 44100);
        const L = ab.getChannelData(0), R = ab.getChannelData(1);
        let pos = 0;
        for (const s of slices) {
          const v = new Float32Array(s.buf, s.off, s.f * 2);
          L.set(v.subarray(0, s.f), pos);
          R.set(v.subarray(s.f, s.f * 2), pos);
          pos += s.f;
        }
        const node = state.audioCtx.createBufferSource();
        node.buffer = ab;
        node.connect(state.audioCtx.destination);
        const startAt = Math.max(nextCtx, state.audioCtx.currentTime + 0.02);
        node.start(startAt);
        nextCtx = startAt + ab.duration;
        state.activeSources.push(node);
        node.onended = () => {
          const idx = state.activeSources.indexOf(node);
          if (idx >= 0) state.activeSources.splice(idx, 1);
        };
      };

      schedule(first);
      setStatus("正在试听当前总谱（点击任意和弦可跳转或编辑）");

      const tick = () => {
        if (mySess !== state.playSession || !state.playing) return;
        const elapsed = Math.max(0, state.audioCtx.currentTime - state.streamOriginCtx);
        state.cursorSec = Math.min(state.durationSec, state.streamOriginSec + elapsed);
        updateCursorVisual(true);
        if (reachedEnd && state.audioCtx.currentTime >= nextCtx + 0.05) {
          stopPlayback({ reset: true });
          return;
        }
        state.rafId = requestAnimationFrame(tick);
      };
      state.rafId = requestAnimationFrame(tick);

      while (mySess === state.playSession && state.playing && !reachedEnd) {
        if (nextCtx - state.audioCtx.currentTime > 3.0) {
          await new Promise((r) => setTimeout(r, 150));
          continue;
        }
        const batch = await batchFn(false);
        if (mySess !== state.playSession || !state.playing) break;
        schedule(batch);
      }
      if (batchFn) { try { await batchFn(true); } catch (_) {} }
    } catch (err) {
      setStatus(`试听失败：${err?.message || err}`);
      stopPlayback({ reset: false });
    }
  }

  // ===== Inline Popover Editors & Agent Audit Modal =====
  function openKeyEditor(segIdx, seg) {
    state.editingTarget = { type: "key", segIdx };
    const modal = $("h6EditModal");
    const body = $("h6EditModalBody");
    const title = $("h6EditModalTitle");
    if (!modal || !body) return;
    title.textContent = `修改局部调性（m.${seg.start_measure} – m.${seg.end_measure}）`;
    const tonics = ["C", "C#", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
    const curTonic = (seg.local_key || "C major").split(" ")[0];
    body.innerHTML = `
      <div class="h6-pop-grid">
        <label class="h6-pop-field">主音
          <select id="h6EdKeyTonic">${tonics.map((t) => `<option value="${t}" ${t === curTonic ? "selected" : ""}>${t}</option>`).join("")}</select>
        </label>
        <label class="h6-pop-field">调式
          <select id="h6EdKeyMode">
            <option value="major" ${seg.key_mode === "major" ? "selected" : ""}>大调 (Major)</option>
            <option value="minor" ${seg.key_mode === "minor" ? "selected" : ""}>小调 (Minor)</option>
          </select>
        </label>
      </div>
      <div class="sub" style="font-size:11.5px;">保存后将自动重算该调性区间内的所有功能级数与 T/S/D 标记（不修改原始 MusicXML）。</div>`;
    modal.classList.remove("hidden");
  }

  function openChordEditor(evIdx, ev) {
    state.editingTarget = { type: "chord", evIdx };
    const modal = $("h6EditModal");
    const body = $("h6EditModalBody");
    const title = $("h6EditModalTitle");
    if (!modal || !body) return;
    title.textContent = `微调和弦（m.${ev.measure_index} · 第 ${ev.beat_in_measure} 拍）`;
    const pcs = ["C", "C#", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
    const quals = [
      ["M", "大三 (M)"], ["m", "小三 (m)"], ["o", "减三 (°)"], ["+", "增三 (+)"],
      ["D7", "属七 (7)"], ["m7", "小七 (m7)"], ["M7", "大七 (maj7)"],
      ["hdim7", "半减七 (ø7)"], ["dim7", "减七 (°7)"],
    ];
    const pcFlat = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
    const curR = ev.root_pc != null ? pcFlat[ev.root_pc % 12] : "C";
    const curB = ev.bass_pc != null ? pcFlat[ev.bass_pc % 12] : curR;
    const isModern = state.analysis?.style === "modern";
    body.innerHTML = `
      <div class="h6-pop-grid">
        <label class="h6-pop-field" style="grid-column:1 / -1;">完整现代和弦名（${isModern ? "直接修改将原样展示" : "可选，留空按根音与性质自动拼写"}）
          <input id="h6EdChordSymbol" type="text" placeholder="如 Emaj9 / C#m11 / F#9sus4 / G#7(#11) / Amaj7/E" value="${escHtml(isModern ? (ev.chord_symbol || "") : "")}" />
        </label>
        <label class="h6-pop-field">根音
          <select id="h6EdChordRoot">${pcs.map((p) => `<option value="${p}" ${p === curR ? "selected" : ""}>${p}</option>`).join("")}</select>
        </label>
        <label class="h6-pop-field">基础性质
          <select id="h6EdChordQual">${quals.map(([v, l]) => `<option value="${v}" ${v === ev.quality ? "selected" : ""}>${l}</option>`).join("")}</select>
        </label>
        <label class="h6-pop-field">低音（决定转位 / 斜线低音）
          <select id="h6EdChordBass">${pcs.map((p) => `<option value="${p}" ${p === curB ? "selected" : ""}>${p}</option>`).join("")}</select>
        </label>
        <label class="h6-pop-field">自定义级数（留空自动重算）
          <input id="h6EdChordRoman" type="text" placeholder="如 V65 / iiø42 / Cad64" value="" />
        </label>
      </div>`;
    modal.classList.remove("hidden");
  }

  async function saveEditorChanges() {
    const a = state.analysis;
    const tgt = state.editingTarget;
    if (!a || !tgt) return;
    const modal = $("h6EditModal");
    try {
      if (tgt.type === "key") {
        const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/edit_key`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            seg_index: tgt.segIdx,
            key_tonic: $("h6EdKeyTonic").value,
            key_mode: $("h6EdKeyMode").value,
          }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
        state.analysis = data.analysis;
      } else if (tgt.type === "chord") {
        const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/edit_chord`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ev_idx: tgt.evIdx,
            root: $("h6EdChordRoot").value,
            quality: $("h6EdChordQual").value,
            bass: $("h6EdChordBass").value,
            roman: $("h6EdChordRoman").value.trim(),
            chord_symbol: $("h6EdChordSymbol")?.value?.trim() || "",
          }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
        state.analysis = data.analysis;
      }
      modal.classList.add("hidden");
      updateInspectorSummary();
      renderAllOverlayDocks();
      setStatus("已保存人工微调并更新覆盖层（原始 MusicXML 保持不变）。");
    } catch (err) {
      setStatus(`保存失败：${err?.message || err}`);
    }
  }

  async function triggerSelectiveAudit(mode = "auto") {
    const a = state.analysis;
    if (!a) return;
    setStatus(mode === "agent"
      ? "正在生成外部 Agent 复核口令与前后 ±4 小节实音摘要..."
      : "正在执行疑难片段前后 ±4 小节定向复核...");
    toggleBusy(true);
    try {
      const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/audit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(`复核失败：${data.error || resp.statusText}`);
        return;
      }
      if (data.applied && data.analysis) {
        state.analysis = data.analysis;
        updateInspectorSummary();
        renderAllOverlayDocks();
        setStatus(data.message || "AI 复核已完成。");
      } else if (data.mode === "agent_dossier") {
        state.auditDossier = data.dossier || "";
        state.auditSystemPrompt = data.system_prompt || "";
        state.auditWebBatches = Array.isArray(data.web_batches) && data.web_batches.length
          ? data.web_batches
          : [{
            index: 1,
            total: 1,
            label: "第 1/1 批 · 全部摘要",
            expected_format: "patches",
            char_count: `${state.auditSystemPrompt}\n\n${state.auditDossier}`.length,
            text: `${state.auditSystemPrompt}\n\n${state.auditDossier}`,
          }];
        state.auditBatchIdx = 0;
        const modal = $("h6AuditModal");
        if ($("h6AuditModalHint") && data.message) {
          $("h6AuditModalHint").textContent = data.message;
        }
        if ($("h6AuditHandoffBox")) {
          $("h6AuditHandoffBox").value = data.handoff_prompt || "";
        }
        const sel = $("h6AuditBatchSelect");
        if (sel) {
          sel.innerHTML = "";
          state.auditWebBatches.forEach((b, idx) => {
            const opt = document.createElement("option");
            opt.value = String(idx);
            opt.textContent = `${b.label}（${Number(b.char_count || (b.text || "").length).toLocaleString()} 字）`;
            sel.appendChild(opt);
          });
          sel.value = "0";
        }
        renderSelectedAuditBatch(0);
        if ($("h6AuditPatchInput")) $("h6AuditPatchInput").value = "";
        if ($("h6AuditBatchStatus")) $("h6AuditBatchStatus").textContent = "";
        if (modal) modal.classList.remove("hidden");
        setStatus(data.message || "已生成外部 Agent 复核清单。");
      } else {
        setStatus(data.message || "复核完成。");
      }
    } catch (err) {
      setStatus(`复核异常：${err?.message || err}`);
    } finally {
      toggleBusy(false);
    }
  }

  function renderSelectedAuditBatch(idx) {
    const batches = state.auditWebBatches || [];
    if (!batches.length) return;
    const safeIdx = Math.max(0, Math.min(batches.length - 1, Number(idx) || 0));
    state.auditBatchIdx = safeIdx;
    const b = batches[safeIdx];
    const txt = b.text || "";
    const chars = txt.length;
    if ($("h6AuditDossierBox")) $("h6AuditDossierBox").value = txt;
    if ($("h6AuditBatchSelect")) $("h6AuditBatchSelect").value = String(safeIdx);
    const badge = $("h6AuditCharBadge");
    if (badge) {
      const ok = chars <= 12000;
      badge.textContent = `${chars.toLocaleString()} 字符 · ${ok ? "网页安全" : "偏长建议下载 .txt"}`;
      badge.style.background = ok ? "#e6f4ea" : "#fef3c7";
      badge.style.color = ok ? "#137333" : "#92400e";
    }
    const patchInput = $("h6AuditPatchInput");
    if (patchInput) {
      patchInput.placeholder = b.expected_format === "events"
        ? '粘贴当前批返回的 JSON，如 {"events": [{"measure": 1, "beat": 1.0, "chord_symbol": "Emaj9", "is_scale": false}]}'
        : '粘贴当前批返回的 JSON 补丁，如 {"patches": [{"ev_idx": 12, "root": "G", "quality": "D7", "bass": "D", "roman": "V43"}]}';
    }
  }

  function downloadFullAuditText() {
    const a = state.analysis;
    const batches = state.auditWebBatches || [];
    const fullText = batches.length > 1 && batches[0]?.expected_format === "events"
      ? batches.map((b) => `========== ${b.label} ==========\n${b.text}`).join("\n\n")
      : `${state.auditSystemPrompt || ""}\n\n${state.auditDossier || ""}`.trim();
    if (!fullText) return;
    const blob = new Blob([fullText], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `notelens_harmony_${(a && a.analysis_id) || "audit"}_full.txt`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus("已下载完整 .txt 文件，可直接上传至支持附件的网页大模型。");
  }

  async function refreshAnalysisFromDisk() {
    const a = state.analysis;
    if (!a) return;
    try {
      const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}`);
      const data = await resp.json();
      if (!resp.ok || !data.ok || !data.analysis) throw new Error(data.error || "刷新失败");
      state.analysis = data.analysis;
      if (typeof data.mtime === "number") state.liveSyncMtime = data.mtime;
      $("h6AuditModal")?.classList.add("hidden");
      updateInspectorSummary();
      renderAllOverlayDocks();
      setStatus(`已同步外部 Agent 写回的最新和声结果（共 ${(state.analysis.events || []).length} 个和弦）。`);
    } catch (err) {
      setStatus(`刷新同步失败：${err?.message || err}`);
    }
  }

  async function applyAgentAuditPatches() {
    const a = state.analysis;
    const raw = $("h6AuditPatchInput")?.value?.trim() || "";
    if (!a || !raw) return;
    const batches = state.auditWebBatches || [];
    const curBatch = batches[state.auditBatchIdx || 0] || null;
    const payload = { patches: raw };
    if (curBatch && curBatch.expected_format === "events") {
      if (curBatch.start_measure != null) payload.start_measure = curBatch.start_measure;
      if (curBatch.end_measure != null) payload.end_measure = curBatch.end_measure;
    }
    try {
      const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/apply_audit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "解析失败");
      state.analysis = data.analysis;
      updateInspectorSummary();
      renderAllOverlayDocks();
      const nextIdx = (state.auditBatchIdx || 0) + 1;
      if (batches.length > 1 && nextIdx < batches.length) {
        if ($("h6AuditPatchInput")) $("h6AuditPatchInput").value = "";
        renderSelectedAuditBatch(nextIdx);
        const msg = `已应用第 ${nextIdx}/${batches.length} 批（${data.applied_count || 0} 条），已自动切至第 ${nextIdx + 1}/${batches.length} 批。`;
        if ($("h6AuditBatchStatus")) $("h6AuditBatchStatus").textContent = msg;
        setStatus(msg);
      } else {
        $("h6AuditModal")?.classList.add("hidden");
        setStatus(`已应用 ${data.applied_count || 0} 条外部大模型返回结果。`);
      }
    } catch (err) {
      const msg = `应用失败：${err?.message || err}`;
      if ($("h6AuditBatchStatus")) $("h6AuditBatchStatus").textContent = msg;
      setStatus(msg);
    }
  }

  async function handleGranularitySwitch(gran) {
    setSelectedGranularity(gran);
    const a = state.analysis;
    if (!a) return;
    setStatus(`正在切换和声粒度为「${gran}」（仅重算 Viterbi，无需重跑模型）...`);
    try {
      const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/regranulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ granularity: gran }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "切换失败");
      state.analysis = data.analysis;
      updateInspectorSummary();
      renderAllOverlayDocks();
      setStatus(`已切换至「${gran}」档：共 ${(state.analysis.events || []).length} 个和弦（耗时 ${state.analysis.elapsed_sec || 0}s）。`);
    } catch (err) {
      setStatus(`切换粒度失败：${err?.message || err}`);
    }
  }

  async function handleStyleSwitch(newStyle) {
    const a = state.analysis;
    if (!a) {
      syncLayersForStyle(newStyle);
      return;
    }
    const label = newStyle === "modern" ? "其他 / 现代综合（完整展开记法）" : "古典与浪漫（功能和声）";
    setStatus(`正在切换为「${label}」（复用已有模型特征，无需重跑）...`);
    try {
      const resp = await fetch(`/api/step6/harmony/${encodeURIComponent(a.analysis_id)}/restyle`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ style: newStyle }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "切换失败");
      state.analysis = data.analysis;
      syncLayersForStyle(state.analysis.style || newStyle);
      updateInspectorSummary();
      renderAllOverlayDocks();
      setStatus(`已切换至「${label}」：共 ${(state.analysis.events || []).length} 个和弦（耗时 ${state.analysis.elapsed_sec || 0}s）。`);
    } catch (err) {
      setStatus(`切换和声体系失败：${err?.message || err}`);
    }
  }

  function bindEvents() {
    $("h6StyleSelect")?.addEventListener("change", (e) => {
      handleStyleSwitch(e.target.value || "classical");
    });
    $("h6SyncRunBtn")?.addEventListener("click", () => {
      const rid = getActiveRunId();
      if (!rid) {
        setStatus("当前没有打开的转录任务，请先在下拉框选内置样例，或上传本地 MusicXML 文件。");
        return;
      }
      runAnalysisFromPayload({
        run_id: rid,
        style: $("h6StyleSelect")?.value || "classical",
        granularity: getSelectedGranularity(),
        key_granularity: $("h6KeyGranSelect")?.value || "macro",
      });
    });

    $("h6AnalyzeBtn")?.addEventListener("click", () => {
      const ex = $("h6ExampleSelect")?.value || "";
      const rid = getActiveRunId();
      if (ex) {
        runAnalysisFromPayload({
          example_name: ex,
          style: $("h6StyleSelect")?.value || "classical",
          granularity: getSelectedGranularity(),
          key_granularity: $("h6KeyGranSelect")?.value || "macro",
        });
      } else if (rid) {
        runAnalysisFromPayload({
          run_id: rid,
          style: $("h6StyleSelect")?.value || "classical",
          granularity: getSelectedGranularity(),
          key_granularity: $("h6KeyGranSelect")?.value || "macro",
        });
      } else {
        $("h6FileInput")?.click();
      }
    });

    $("h6SavedSelect")?.addEventListener("change", () => {
      const aid = $("h6SavedSelect").value;
      if (aid) loadSavedAnalysisById(aid);
    });

    $("h6ExampleSelect")?.addEventListener("change", () => {
      const ex = $("h6ExampleSelect").value;
      if (!ex) return;
      runAnalysisFromPayload({
        example_name: ex,
        style: $("h6StyleSelect")?.value || "classical",
        granularity: getSelectedGranularity(),
        key_granularity: $("h6KeyGranSelect")?.value || "macro",
      });
    });

    $("h6UploadBtn")?.addEventListener("click", () => $("h6FileInput")?.click());
    $("h6FileInput")?.addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) runUploadAnalyze(f);
      e.target.value = "";
    });

    document.querySelectorAll("#h6GranSeg .h6-seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => handleGranularitySwitch(btn.dataset.gran));
    });

    // Instant client-side overlay layer toggles
    $("h6ToggleKeyRibbon")?.addEventListener("change", (e) => {
      state.layers.keyRibbon = e.target.checked;
      renderAllOverlayDocks();
    });
    $("h6ToggleRoman")?.addEventListener("change", (e) => {
      state.layers.roman = e.target.checked;
      renderAllOverlayDocks();
    });
    $("h6ToggleTsd")?.addEventListener("change", (e) => {
      state.layers.tsd = e.target.checked;
      renderAllOverlayDocks();
    });
    $("h6ToggleSymbol")?.addEventListener("change", (e) => {
      state.layers.symbol = e.target.checked;
      renderAllOverlayDocks();
    });
    $("h6ToggleCommentary")?.addEventListener("change", (e) => {
      state.layers.commentary = e.target.checked;
      syncCommentaryToMeasure(state.activeMeasure || 1);
    });
    $("h6SettingsToggleBtn")?.addEventListener("click", () => toggleSettingsDrawer());
    $("h6SettingsCloseBtn")?.addEventListener("click", () => toggleSettingsDrawer(false));
    $("h6SettingsBackdrop")?.addEventListener("click", () => toggleSettingsDrawer(false));
    $("h6TabCommBtn")?.addEventListener("click", () => setInspectorTab("comm"));
    $("h6TabSuspBtn")?.addEventListener("click", () => setInspectorTab("susp"));
    $("h6CommPrevBtn")?.addEventListener("click", () => {
      const notes = (state.analysis && state.analysis.commentary && state.analysis.commentary.notes) || [];
      if (!notes.length) return;
      const curIdx = parseInt($("h6LiveNoteSpotlight")?.dataset.activeNoteIdx || "0", 10) || 0;
      const nxt = Math.max(0, curIdx - 1);
      const mi = notes[nxt].measure;
      scrollToMeasure(mi);
      const segs = state.segmentsByMeas[mi];
      if (segs && segs.length && segs[0].timeSec != null) seekToSec(segs[0].timeSec);
    });
    $("h6CommNextBtn")?.addEventListener("click", () => {
      const notes = (state.analysis && state.analysis.commentary && state.analysis.commentary.notes) || [];
      if (!notes.length) return;
      const curIdx = parseInt($("h6LiveNoteSpotlight")?.dataset.activeNoteIdx || "0", 10) || 0;
      const nxt = Math.min(notes.length - 1, curIdx + 1);
      const mi = notes[nxt].measure;
      scrollToMeasure(mi);
      const segs = state.segmentsByMeas[mi];
      if (segs && segs.length && segs[0].timeSec != null) seekToSec(segs[0].timeSec);
    });
    document.querySelectorAll("#h6NotationSeg .h6-seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layers.notation = btn.dataset.not || "western";
        document.querySelectorAll("#h6NotationSeg .h6-seg-btn").forEach((b) =>
          b.classList.toggle("active", b.dataset.not === state.layers.notation)
        );
        renderAllOverlayDocks();
        resetStageDiffCache();
    renderCommentaryPanel();
      });
    });

    // Playback & Lag-Free Viewport-Centered Zoom
    $("h6PlayBtn")?.addEventListener("click", startPlayback);
    $("h6StopBtn")?.addEventListener("click", () => stopPlayback({ reset: true }));
    $("h6ZoomRange")?.addEventListener("input", (e) => {
      setZoomPercent(Number(e.target.value || 100));
    });
    $("h6ZoomOutBtn")?.addEventListener("click", () => {
      setZoomPercent((state.zoom || 100) - 15);
    });
    $("h6ZoomInBtn")?.addEventListener("click", () => {
      setZoomPercent((state.zoom || 100) + 15);
    });
    $("h6ZoomLabel")?.addEventListener("click", () => {
      setZoomPercent(100);
    });

    // 4-Way Mouse Drag Panning + Ctrl/Pinch Cursor-Centered Wheel Zoom + Click-to-Seek
    const stageWrap = $("h6StageWrap");
    if (stageWrap) {
      let dragging = false;
      let moved = false;
      let downX = 0;
      let downY = 0;
      let lastX = 0;
      let lastY = 0;

      stageWrap.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        dragging = true;
        moved = false;
        downX = e.clientX;
        downY = e.clientY;
        lastX = e.clientX;
        lastY = e.clientY;
        stageWrap.classList.add("dragging");
      });

      window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        if (Math.hypot(e.clientX - downX, e.clientY - downY) >= 4) {
          moved = true;
        }
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        stageWrap.scrollLeft -= dx;
        stageWrap.scrollTop -= dy;
      });

      const endDrag = (e) => {
        if (!dragging) return;
        dragging = false;
        stageWrap.classList.remove("dragging");
        if (moved) {
          state.justDragged = true;
          setTimeout(() => { state.justDragged = false; }, 0);
          return;
        }
        if (e && e.type === "mouseup" && e.target && e.target.closest) {
          const card = e.target.closest(".h6-page-card");
          if (card && state.timeline.length) {
            const p = parseInt(card.dataset.page || "0", 10);
            const rect = card.getBoundingClientRect();
            if (rect.width > 0) {
              const clickPct = ((e.clientX - rect.left) / rect.width) * 100;
              let best = null;
              let bestD = Infinity;
              for (const pt of state.timeline) {
                if (pt.page !== p) continue;
                const d = Math.abs(pt.leftPct - clickPct);
                if (d < bestD) { best = pt; bestD = d; }
              }
              if (best) seekToSec(best.timeSec);
            }
          }
        }
      };
      window.addEventListener("mouseup", endDrag);
      window.addEventListener("blur", endDrag);

      stageWrap.addEventListener("wheel", (e) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        setZoomPercent((state.zoom || 100) * factor, e.clientX, e.clientY);
      }, { passive: false });

      let scrollSyncTimer = 0;
      stageWrap.addEventListener("scroll", () => {
        hideDotPopover();
        if (state.playing || !state.analysis) return;
        if (scrollSyncTimer) return;
        scrollSyncTimer = setTimeout(() => {
          scrollSyncTimer = 0;
          const m = findViewportFocalMeasure();
          if (m && m !== state.activeMeasure) syncCommentaryToMeasure(m);
        }, 120);
      }, { passive: true });
    }

    // Keyboard shortcuts when Step 6 tab is active (Escape closes drawer, Space toggles playback)
    window.addEventListener("keydown", (e) => {
      if (document.body.dataset.view !== "harmony") return;
      if (e.key === "Escape") {
        if ($("h6SettingsDrawer")?.classList.contains("is-open")) {
          toggleSettingsDrawer(false);
        }
        return;
      }
      if (e.code !== "Space") return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
      if (!$("h6EditModal")?.classList.contains("hidden") || !$("h6AuditModal")?.classList.contains("hidden")) return;
      if (state.score && state.timeline.length) {
        e.preventDefault();
        startPlayback();
      }
    });

    // Re-fit hero typography & dock dots cleanly whenever window or right stage resizes
    if (typeof ResizeObserver !== "undefined") {
      const heroCard = $("h6HeroCard");
      if (heroCard) {
        new ResizeObserver(() => {
          fitHeroTypography();
        }).observe(heroCard);
      }
    }
    window.addEventListener("resize", () => {
      fitHeroTypography();
      layoutDockChords();
    });

    // Audit & Modal actions
    $("h6AgentAuditBtn")?.addEventListener("click", () => triggerSelectiveAudit("agent"));
    $("h6AuditBtn")?.addEventListener("click", () => triggerSelectiveAudit("api"));
    $("h6EditSaveBtn")?.addEventListener("click", saveEditorChanges);
    $("h6EditCancelBtn")?.addEventListener("click", () => $("h6EditModal")?.classList.add("hidden"));
    $("h6EditModal")?.addEventListener("click", (e) => {
      if (e.target === $("h6EditModal")) $("h6EditModal").classList.add("hidden");
    });
    $("h6AuditCloseBtn")?.addEventListener("click", () => $("h6AuditModal")?.classList.add("hidden"));
    $("h6AuditModal")?.addEventListener("click", (e) => {
      if (e.target === $("h6AuditModal")) $("h6AuditModal").classList.add("hidden");
    });
    $("h6AuditCopyHandoffBtn")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("h6AuditHandoffBox")?.value || "");
        setStatus("已复制桌面端 Agent 一键口令！粘贴给 Antigravity / Claude Code / Cursor / WorkBuddy 即可自动复核并写回。");
      } catch (_) {}
    });
    $("h6AuditRefreshBtn")?.addEventListener("click", refreshAnalysisFromDisk);
    $("h6AuditBatchSelect")?.addEventListener("change", (e) => {
      renderSelectedAuditBatch(Number(e.target.value || 0));
    });
    $("h6AuditCopyBtn")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("h6AuditDossierBox")?.value || "");
        const batches = state.auditWebBatches || [];
        const b = batches[state.auditBatchIdx || 0];
        setStatus(`已复制${b ? b.label : "当前批"}（${($("h6AuditDossierBox")?.value || "").length.toLocaleString()} 字符），粘贴到任意网页大模型即可。`);
      } catch (_) {}
    });
    $("h6AuditDownloadBtn")?.addEventListener("click", downloadFullAuditText);
    $("h6AuditApplyBtn")?.addEventListener("click", applyAgentAuditPatches);
  }

  let initialized = false;
  window.NoteLensStep6 = {
    onEnterTab(opts = {}) {
      if (!initialized) {
        initialized = true;
        bindEvents();
      }
      fetchEngineStatus();
      const rid = getActiveRunId();
      if (opts && opts.autoSync && rid && (!state.analysis || state.analysis.source_label !== rid)) {
        runAnalysisFromPayload({
          run_id: rid,
          style: $("h6StyleSelect")?.value || "classical",
          granularity: getSelectedGranularity(),
          key_granularity: $("h6KeyGranSelect")?.value || "macro",
        });
        return;
      }
      if (rid && !state.analysis) {
        setStatus(`检测到当前任务 [${rid}]，点击「同步当前任务总谱」即可开始和声分析，或选择内置样例体验。`);
      }
    },
    stopPlayback() {
      stopPlayback({ reset: false });
    },
  };
})();
