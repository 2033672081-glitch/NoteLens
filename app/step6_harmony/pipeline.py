"""Step 6 Harmony Analysis top-level orchestrator & non-destructive JSON store."""
from __future__ import annotations

import bisect
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.paths import PROJECT_ROOT, get_outputs_root
from app.step6_harmony.bachi_runner import (
    estimate_local_keys_offline,
    format_key_name,
    get_bachi_status,
    parse_note_pc,
    run_bachi_on_musicxml,
)
from app.step6_harmony.modern_harmony import apply_modern_harmony_analysis
from app.step6_harmony.nct_weighter import extract_score_meta, extract_weighted_notes
from app.step6_harmony.selective_audit import (
    apply_audit_patches,
    detect_suspicious_spans,
    run_llm_selective_audit,
)
from app.step6_harmony.theory_postprocess import (
    apply_key_aware_theory_rules,
    apply_theory_postprocess,
    resolve_functional_roman,
    respell_chord_symbols_from_xml,
    viterbi_align_and_smooth,
)


def get_step6_store_dir() -> Path:
    d = get_outputs_root() / "step6_harmony"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_builtin_examples() -> list[dict[str, Any]]:
    ex_dir = PROJECT_ROOT / "docs" / "examples"
    if not ex_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(ex_dir.glob("*.musicxml")):
        out.append({
            "name": p.name,
            "stem": p.stem,
            "size_kb": round(p.stat().st_size / 1024, 1),
        })
    return out


def list_saved_analyses(limit: int = 25) -> list[dict[str, Any]]:
    """List recently saved Step 6 analyses so users can reopen audited/commented scores in one click."""
    root = get_step6_store_dir()
    rows: list[tuple[float, dict[str, Any]]] = []
    for sub in root.iterdir():
        if not sub.is_dir():
            continue
        fp = sub / "harmony.json"
        if not fp.is_file():
            continue
        try:
            st = fp.stat()
            d = json.loads(fp.read_text(encoding="utf-8"))
            meta = d.get("score_meta") or {}
            comm = d.get("commentary") or {}
            has_comm = bool(
                (comm.get("form_sections") or [])
                or (comm.get("passages") or [])
                or (comm.get("notes") or [])
            )
            rows.append((st.st_mtime, {
                "analysis_id": str(d.get("analysis_id") or sub.name),
                "source_label": str(d.get("source_label") or meta.get("title") or sub.name),
                "measures_count": int(meta.get("measures_count") or 0),
                "parts_count": int(meta.get("parts_count") or 0),
                "events_count": len(d.get("events") or []),
                "has_commentary": has_comm,
                "notes_count": len(comm.get("notes") or []),
                "created_at": str(d.get("created_at") or ""),
            }))
        except Exception:
            continue
    rows.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in rows[:max(1, int(limit))]]


def resolve_harmony_engine_status() -> dict[str, Any]:
    from app.llm_config import load_config

    b_stat = get_bachi_status()
    cfg = load_config()
    llm_ready = bool(cfg.get("enabled") and str(cfg.get("api_key") or "").strip())
    return {
        **b_stat,
        "llm_ready": llm_ready,
        "llm_model": str(cfg.get("model") or cfg.get("vision_model") or "") if llm_ready else "",
        "examples": list_builtin_examples(),
        "saved_analyses": list_saved_analyses(),
    }


def _attach_keys_and_resolve(
    events: list[dict[str, Any]],
    key_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    def lookup_key(t: float) -> tuple[str, int, str]:
        for seg in key_segments:
            if seg["start_qb"] - 1e-4 <= t < seg["end_qb"] + 1e-4:
                return seg["local_key"], seg["key_pc"], seg["key_mode"]
        if key_segments:
            s0 = key_segments[-1]
            return s0["local_key"], s0["key_pc"], s0["key_mode"]
        return "C major", 0, "major"

    with_keys: list[dict[str, Any]] = []
    for ev in events:
        mid = 0.5 * (ev["onset_qb"] + ev["offset_qb"])
        kn, kpc, km = lookup_key(mid)
        with_keys.append({**ev, "local_key": kn, "key_pc": kpc, "key_mode": km})

    resolved: list[dict[str, Any]] = []
    for i, ev in enumerate(with_keys):
        nxt = with_keys[i + 1] if i + 1 < len(with_keys) else None
        rn, deg, ref_root = resolve_functional_roman(ev, nxt)
        new_inv = ev.get("inversion")
        if ev.get("quality") == "dim7" and ref_root is not None and ev.get("bass_pc") is not None:
            diff = (ev["bass_pc"] - ref_root) % 12
            new_inv = {0: 0, 3: 1, 6: 2, 9: 3}.get(diff, new_inv)
        final_root = ref_root if ev.get("quality") == "dim7" else ev.get("root_pc")
        resolved.append({**ev, "root_pc": final_root, "inversion": new_inv, "roman": rn, "degree": deg})
    return resolved


def _annotate_measure_positions(
    events: list[dict[str, Any]],
    measures: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach 1-based measure_index & beat_in_measure to every event for pixel-accurate UI placement."""
    m_onsets = [m["onset_qb"] for m in measures]
    out: list[dict[str, Any]] = []
    for e in events:
        t0 = e["onset_qb"]
        mi = max(0, bisect.bisect_right(m_onsets, t0 + 1e-4) - 1) if m_onsets else 0
        m_info = measures[mi] if measures else {"index": 1, "onset_qb": 0.0, "dur_qb": 4.0}
        beat_off = max(0.0, round(t0 - m_info["onset_qb"], 4))
        frac = min(0.98, beat_off / max(0.25, m_info["dur_qb"]))
        out.append({
            **e,
            "measure_index": m_info["index"],
            "beat_in_measure": round(beat_off + 1.0, 2),
            "measure_frac": round(frac, 4),
        })
    return out


def normalize_harmony_style(style: str | None) -> str:
    s = str(style or "classical").strip().lower()
    if s in ("classical", "romantic"):
        return "classical"
    return "modern"


def _run_style_pass(
    raw_chords: list[dict[str, Any]],
    pp_chords: list[dict[str, Any]],
    key_segments: list[dict[str, Any]],
    xml_p: Path,
    measures: list[dict[str, Any]],
    *,
    style: str,
    granularity: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    norm_style = normalize_harmony_style(style)
    if norm_style == "modern":
        base = raw_chords or pp_chords
        with_keys = _attach_keys_and_resolve(base, key_segments)
        mod_events, mod_stats = apply_modern_harmony_analysis(
            with_keys, xml_p, granularity=granularity, measures=measures, key_segments=key_segments
        )
        final_events = _annotate_measure_positions(mod_events, measures)
        return final_events, with_keys, mod_stats

    resolved = _attach_keys_and_resolve(pp_chords, key_segments)
    refined, pre_viterbi, ka_stats = apply_key_aware_theory_rules(
        resolved, xml_p, style="classical", viterbi_granularity=granularity
    )
    spelled = respell_chord_symbols_from_xml(refined, xml_p)
    final_events = _annotate_measure_positions(spelled, measures)
    return final_events, pre_viterbi, ka_stats


def analyze_musicxml_harmony(
    xml_path: Path,
    *,
    style: str = "classical",
    granularity: str = "standard",
    key_granularity: str = "macro",
    force_fallback: bool = False,
    source_label: str = "",
    run_id: str = "",
) -> dict[str, Any]:
    """Run full non-destructive Step 6 harmony analysis on a MusicXML file."""
    t_start = time.perf_counter()
    norm_style = normalize_harmony_style(style)
    xml_p = Path(xml_path)
    meta = extract_score_meta(xml_p)
    total_qb = float(meta["total_qb"] or 0.0)
    w_notes, barlines = extract_weighted_notes(xml_p)

    # 1. Chord backbone (BACHI concert-pitch neural OR zero-weight template fallback)
    raw_chords, engine_used = run_bachi_on_musicxml(xml_p, total_qb, force_fallback=force_fallback)

    # 2. General pre-key MusicXML cleanup (kept for instant switching to Classical mode)
    pp_chords, pp_stats = apply_theory_postprocess(raw_chords, xml_p)

    # 3. Local-key ribbon segmentation (offline Krumhansl-Schmuckler DP)
    key_segments = estimate_local_keys_offline(
        w_notes,
        meta["measures"],
        init_key_pc=int(meta["initial_key_pc"]),
        init_mode=str(meta["initial_mode"]),
        key_granularity=key_granularity,
    )

    # 4. Style-specific harmonic resolution (Classical Round 3B vs Modern Extended Harmony)
    final_events, pre_viterbi, style_stats = _run_style_pass(
        raw_chords,
        pp_chords,
        key_segments,
        xml_p,
        meta["measures"],
        style=norm_style,
        granularity=granularity,
    )

    # 5. Zero-GT suspicious-span screening for optional on-demand LLM/Agent audit
    suspicious = detect_suspicious_spans(
        final_events, xml_p, max_ratio=0.09, w_notes_and_bars=(w_notes, barlines)
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    return {
        "analysis_id": uuid.uuid4().hex[:12],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_label": source_label or meta["title"] or xml_p.name,
        "xml_path": str(xml_p),
        "run_id": run_id,
        "style": norm_style,
        "granularity": granularity,
        "key_granularity": key_granularity,
        "engine_used": engine_used,
        "elapsed_sec": elapsed,
        "score_meta": meta,
        "key_segments": key_segments,
        "events": final_events,
        "pre_viterbi_events": pre_viterbi,
        "raw_events": raw_chords,
        "pp_events": pp_chords,
        "suspicious_spans": suspicious,
        "stats": {"pp": pp_stats, "ka": style_stats},
    }


def _is_agent_audited(analysis: dict[str, Any]) -> bool:
    """Return True when the analysis originates from external Agent / Gemini review rather than raw local BACHI."""
    if bool(analysis.get("agent_audited")):
        return True
    eng = f"{analysis.get('engine_used') or ''} {analysis.get('engine') or ''}".lower()
    if "gemini" in eng or "agent" in eng:
        return True
    evs = analysis.get("events") or []
    return bool(evs) and all(bool(e.get("audited")) for e in evs)


def _condense_audited_events_compact(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Safe harmonic-rhythm condenser for Agent-audited events:
    merges consecutive same-root & same-quality chords (e.g. arpeggiated bass inversions within a bar)
    without ever fabricating new chords on rests/unisons or deleting real harmonic changes."""
    if not events:
        return []
    out: list[dict[str, Any]] = []
    for raw in events:
        ev = dict(raw)
        if out:
            prev = out[-1]
            same_key = prev.get("local_key") == ev.get("local_key")
            same_root = prev.get("root_pc") is not None and prev.get("root_pc") == ev.get("root_pc")
            same_qual = prev.get("quality") == ev.get("quality")
            same_bar = prev.get("measure_index") == ev.get("measure_index")
            if same_key and same_root and same_qual and same_bar:
                prev["offset_qb"] = max(float(prev.get("offset_qb") or 0.0), float(ev.get("offset_qb") or 0.0))
                continue
        out.append(ev)
    return out


def regranulate_analysis(
    analysis: dict[str, Any],
    xml_path: Path,
    granularity: str,
) -> dict[str, Any]:
    """Instant granularity switch (fine / standard / compact) without re-running BACHI."""
    t0 = time.perf_counter()
    style = normalize_harmony_style(analysis.get("style"))
    measures = (analysis.get("score_meta") or {}).get("measures") or []

    # Protect Agent-audited / Gemini results from being overwritten by local BACHI Viterbi heuristics
    if _is_agent_audited(analysis):
        base_evs = [dict(e) for e in (analysis.get("raw_events") or analysis.get("events") or [])]
        if granularity == "compact":
            chosen = _condense_audited_events_compact(base_evs)
        else:
            chosen = base_evs
        final_events = _annotate_measure_positions(chosen, measures)
        suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)
        out = dict(analysis)
        out["granularity"] = granularity
        out["events"] = final_events
        out["suspicious_spans"] = suspicious
        out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return out

    if style == "modern":
        raw_evs = analysis.get("raw_events") or analysis.get("pp_events") or analysis.get("events") or []
        segs = analysis.get("key_segments") or []
        final_events, pre_viterbi, mod_stats = _run_style_pass(
            raw_evs, raw_evs, segs, xml_path, measures, style="modern", granularity=granularity
        )
        suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)
        out = dict(analysis)
        out["granularity"] = granularity
        out["events"] = final_events
        out["pre_viterbi_events"] = pre_viterbi
        out["suspicious_spans"] = suspicious
        out["stats"] = {**(analysis.get("stats") or {}), "ka": mod_stats}
        out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return out

    pre = analysis.get("pre_viterbi_events") or analysis.get("events") or []
    if granularity != "none":
        smoothed = viterbi_align_and_smooth(pre, xml_path, granularity=granularity)
    else:
        smoothed = [dict(e) for e in pre]
    spelled = respell_chord_symbols_from_xml(smoothed, xml_path)
    final_events = _annotate_measure_positions(spelled, measures)
    suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)
    out = dict(analysis)
    out["granularity"] = granularity
    out["events"] = final_events
    out["suspicious_spans"] = suspicious
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return out


def restyle_analysis(
    analysis: dict[str, Any],
    xml_path: Path,
    new_style: str,
) -> dict[str, Any]:
    """Instant switch between Classical and Modern extended harmony without re-running BACHI."""
    t0 = time.perf_counter()
    norm_style = normalize_harmony_style(new_style)
    measures = (analysis.get("score_meta") or {}).get("measures") or []
    gran = str(analysis.get("granularity") or "standard")

    # Protect Agent-audited / Gemini results from local heuristic restyling corruption
    if _is_agent_audited(analysis):
        base_evs = [dict(e) for e in (analysis.get("raw_events") or analysis.get("events") or [])]
        chosen = _condense_audited_events_compact(base_evs) if gran == "compact" else base_evs
        final_events = _annotate_measure_positions(chosen, measures)
        suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)
        out = dict(analysis)
        out["style"] = norm_style
        out["events"] = final_events
        out["suspicious_spans"] = suspicious
        out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return out

    raw_evs = analysis.get("raw_events") or analysis.get("pp_events") or analysis.get("events") or []
    pp_evs = analysis.get("pp_events") or raw_evs
    segs = analysis.get("key_segments") or []

    final_events, pre_viterbi, style_stats = _run_style_pass(
        raw_evs, pp_evs, segs, xml_path, measures, style=norm_style, granularity=gran
    )
    suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)
    out = dict(analysis)
    out["style"] = norm_style
    out["events"] = final_events
    out["pre_viterbi_events"] = pre_viterbi
    out["suspicious_spans"] = suspicious
    out["stats"] = {**(analysis.get("stats") or {}), "ka": style_stats}
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return out


def apply_key_edit(
    analysis: dict[str, Any],
    xml_path: Path,
    *,
    seg_index: int,
    key_tonic: str,
    key_mode: str,
) -> dict[str, Any]:
    """Update a Key Ribbon segment and re-resolve Roman numerals cleanly."""
    k_pc = parse_note_pc(key_tonic)
    if k_pc is None:
        raise ValueError(f"无法识别调性主音: {key_tonic}")
    mode = "minor" if str(key_mode).lower().startswith("min") else "major"
    segs = [dict(s) for s in (analysis.get("key_segments") or [])]
    if not (0 <= seg_index < len(segs)):
        raise ValueError("调性段落索引越界")
    segs[seg_index]["key_pc"] = k_pc
    segs[seg_index]["key_mode"] = mode
    segs[seg_index]["local_key"] = format_key_name(k_pc, mode)

    raw_evs = analysis.get("raw_events") or analysis.get("pp_events") or analysis.get("events") or []
    pp_evs = analysis.get("pp_events") or raw_evs
    style = normalize_harmony_style(analysis.get("style"))
    gran = str(analysis.get("granularity") or "standard")
    measures = (analysis.get("score_meta") or {}).get("measures") or []
    final_events, pre_viterbi, ka_stats = _run_style_pass(
        raw_evs, pp_evs, segs, xml_path, measures, style=style, granularity=gran
    )
    suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)

    out = dict(analysis)
    out["key_segments"] = segs
    out["events"] = final_events
    out["pre_viterbi_events"] = pre_viterbi
    out["suspicious_spans"] = suspicious
    out["stats"] = {**(analysis.get("stats") or {}), "ka": ka_stats}
    return out


def replace_key_segments(
    analysis: dict[str, Any],
    xml_path: Path,
    segments_spec: list[dict[str, Any]],
) -> dict[str, Any]:
    """Replace the entire local-key ribbon (e.g. from Stage-1 external Agent modulation review)
    and re-run Round 3B key-aware theory rules + Viterbi + suspicious-span detection."""
    measures = (analysis.get("score_meta") or {}).get("measures") or []
    total_m = len(measures)
    if total_m == 0:
        raise ValueError("乐谱缺少小节元数据，无法重建调性段")
    total_qb = float((analysis.get("score_meta") or {}).get("total_qb") or (measures[-1]["onset_qb"] + measures[-1]["dur_qb"]))

    parsed_rows: list[dict[str, Any]] = []
    for raw in segments_spec:
        if not isinstance(raw, dict):
            continue
        sm = max(1, min(total_m, int(raw.get("start_measure", 1))))
        em = max(sm, min(total_m, int(raw.get("end_measure", total_m))))
        tonic_str = str(raw.get("key_tonic") or "").strip()
        mode_str = str(raw.get("key_mode") or "").strip()
        if not tonic_str and raw.get("local_key"):
            parts = str(raw["local_key"]).strip().split()
            if parts:
                tonic_str = parts[0]
                if len(parts) > 1 and not mode_str:
                    mode_str = parts[1]
        k_pc = parse_note_pc(tonic_str)
        if k_pc is None:
            raise ValueError(f"无法识别调性主音: {raw}")
        mode = "minor" if mode_str.lower().startswith("min") else "major"
        parsed_rows.append({
            "start_measure": sm,
            "end_measure": em,
            "key_pc": k_pc,
            "key_mode": mode,
            "local_key": format_key_name(k_pc, mode),
        })

    if not parsed_rows:
        raise ValueError("key_segments 不能为空")

    parsed_rows.sort(key=lambda x: (x["start_measure"], x["end_measure"]))
    # Normalize contiguous, non-overlapping coverage across [1..total_m] and merge adjacent identical keys
    norm: list[dict[str, Any]] = []
    for idx, row in enumerate(parsed_rows):
        sm = 1 if idx == 0 else max(1, row["start_measure"])
        if norm:
            if sm <= norm[-1]["end_measure"]:
                sm = norm[-1]["end_measure"] + 1
            elif sm > norm[-1]["end_measure"] + 1:
                norm[-1]["end_measure"] = sm - 1
        em = total_m if idx == len(parsed_rows) - 1 else max(sm, row["end_measure"])
        if sm > total_m:
            continue
        em = min(total_m, em)
        if norm and norm[-1]["key_pc"] == row["key_pc"] and norm[-1]["key_mode"] == row["key_mode"]:
            norm[-1]["end_measure"] = em
        else:
            norm.append({**row, "start_measure": sm, "end_measure": em})

    final_segs: list[dict[str, Any]] = []
    for seg in norm:
        m0 = measures[seg["start_measure"] - 1]
        m1 = measures[seg["end_measure"] - 1]
        s_qb = float(m0["onset_qb"])
        e_qb = total_qb if seg["end_measure"] == total_m else float(m1["onset_qb"] + m1["dur_qb"])
        final_segs.append({
            **seg,
            "start_qb": round(s_qb, 4),
            "end_qb": round(e_qb, 4),
        })

    raw_evs = analysis.get("raw_events") or analysis.get("pp_events") or analysis.get("events") or []
    pp_evs = analysis.get("pp_events") or raw_evs
    style = normalize_harmony_style(analysis.get("style"))
    gran = str(analysis.get("granularity") or "standard")
    final_events, pre_viterbi, ka_stats = _run_style_pass(
        raw_evs, pp_evs, final_segs, xml_path, measures, style=style, granularity=gran
    )
    suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)

    out = dict(analysis)
    out["key_segments"] = final_segs
    out["events"] = final_events
    out["pre_viterbi_events"] = pre_viterbi
    out["suspicious_spans"] = suspicious
    out["stats"] = {**(analysis.get("stats") or {}), "ka": ka_stats}
    return out


def apply_patches_to_analysis(
    analysis: dict[str, Any],
    xml_path: Path,
    patches: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply manual single-chord edits or selective LLM/Agent audit patches."""
    is_modern = normalize_harmony_style(analysis.get("style")) == "modern"
    updated = apply_audit_patches(
        analysis.get("events") or [],
        patches,
        xml_path,
        preserve_modern_symbols=is_modern,
    )
    measures = (analysis.get("score_meta") or {}).get("measures") or []
    final_events = _annotate_measure_positions(updated, measures)
    suspicious = detect_suspicious_spans(final_events, xml_path, max_ratio=0.09)
    out = dict(analysis)
    out["events"] = final_events
    out["suspicious_spans"] = suspicious
    return out


def normalize_commentary(raw: dict[str, Any] | None, total_measures: int = 0) -> dict[str, Any]:
    """Validate and normalize 3-layer harmonic commentary (form_sections / passages / notes)."""
    src = raw.get("commentary") if isinstance(raw, dict) and isinstance(raw.get("commentary"), dict) else (raw or {})
    if not isinstance(src, dict):
        return {"form_sections": [], "passages": [], "notes": []}

    def _clamp_m(val: Any, default: int = 1) -> int:
        try:
            m = int(val)
        except Exception:
            m = default
        m = max(1, m)
        if total_measures > 0:
            m = min(total_measures, m)
        return m

    form_sections: list[dict[str, Any]] = []
    for item in (src.get("form_sections") or []):
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label") or item.get("title") or "").strip()
        if not lbl:
            continue
        sm = _clamp_m(item.get("start_measure", 1), 1)
        em = max(sm, _clamp_m(item.get("end_measure", sm), sm))
        form_sections.append({"start_measure": sm, "end_measure": em, "label": lbl})
    form_sections.sort(key=lambda x: (x["start_measure"], x["end_measure"]))

    passages: list[dict[str, Any]] = []
    for item in (src.get("passages") or []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("label") or "").strip()
        intro = str(item.get("intro") or item.get("summary") or "").strip()
        if not title and not intro:
            continue
        sm = _clamp_m(item.get("start_measure", 1), 1)
        em = max(sm, _clamp_m(item.get("end_measure", sm), sm))
        passages.append({
            "start_measure": sm,
            "end_measure": em,
            "title": title,
            "key_summary": str(item.get("key_summary") or item.get("key") or "").strip(),
            "intro": intro,
        })
    passages.sort(key=lambda x: (x["start_measure"], x["end_measure"]))

    notes: list[dict[str, Any]] = []
    for item in (src.get("notes") or []):
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text") or item.get("note") or "").strip()
        if not txt:
            continue
        sm = _clamp_m(item.get("measure", item.get("start_measure", 1)), 1)
        em = max(sm, _clamp_m(item.get("end_measure", sm), sm))
        notes.append({
            "measure": sm,
            "end_measure": em,
            "text": txt,
        })
    notes.sort(key=lambda x: (x["measure"], x["end_measure"]))

    return {
        "form_sections": form_sections,
        "passages": passages,
        "notes": notes,
    }


def set_form_on_analysis(
    analysis: dict[str, Any],
    raw_form: dict[str, Any],
) -> dict[str, Any]:
    """Attach normalized independent musical form analysis (macro + fine) to analysis.

    Also immediately populates commentary.form_sections from macro_sections so the NoteLens UI
    renders the verified form bar in real time even before Stage 3 commentary completes.
    """
    from .form_features import normalize_form_analysis

    total_m = int((analysis.get("score_meta") or {}).get("measures_count") or 0)
    form = normalize_form_analysis(raw_form, total_measures=total_m)
    out = dict(analysis)
    out["form_analysis"] = form

    if form.get("macro_sections"):
        comm = dict(out.get("commentary") or {"form_sections": [], "passages": [], "notes": []})
        comm["form_sections"] = [
            {
                "start_measure": int(s["start_measure"]),
                "end_measure": int(s["end_measure"]),
                "label": str(s["label"]),
            }
            for s in form["macro_sections"]
        ]
        out["commentary"] = comm
    return out


def set_commentary_on_analysis(
    analysis: dict[str, Any],
    raw_commentary: dict[str, Any],
) -> dict[str, Any]:
    """Attach normalized 3-layer commentary and optional color/passing func_overrides to analysis."""
    total_m = int((analysis.get("score_meta") or {}).get("measures_count") or 0)
    comm = normalize_commentary(raw_commentary, total_measures=total_m)
    # If verified independent form_analysis already exists, preserve its locked macro form_sections
    existing_form = analysis.get("form_analysis") or {}
    if existing_form.get("macro_sections"):
        comm["form_sections"] = [
            {
                "start_measure": int(s["start_measure"]),
                "end_measure": int(s["end_measure"]),
                "label": str(s["label"]),
            }
            for s in existing_form["macro_sections"]
        ]
    out = dict(analysis)
    out["commentary"] = comm

    # Optional func_overrides list: [{"measure": 86, "end_measure": 89, "func_override": "passing"}]
    # or [{"ev_idx": 12, "func_override": "color"}]
    fo_list = raw_commentary.get("func_overrides") if isinstance(raw_commentary, dict) else None
    if isinstance(fo_list, list) and fo_list:
        evs = [dict(e) for e in (analysis.get("events") or [])]
        for fo in fo_list:
            if not isinstance(fo, dict):
                continue
            tag = str(fo.get("func_override") or fo.get("func") or "").strip().lower()
            if tag not in ("color", "passing", ""):
                continue
            if "ev_idx" in fo:
                idx = int(fo["ev_idx"])
                if 0 <= idx < len(evs):
                    evs[idx]["func_override"] = tag
            elif "measure" in fo or "start_measure" in fo:
                m0 = int(fo.get("measure", fo.get("start_measure", 0)))
                m1 = int(fo.get("end_measure", m0))
                for e in evs:
                    mi = int(e.get("measure_index") or 0)
                    if m0 <= mi <= m1:
                        e["func_override"] = tag
        out["events"] = evs
    return out


def save_analysis(analysis: dict[str, Any]) -> Path:
    import os
    aid = str(analysis["analysis_id"])
    d = get_step6_store_dir() / aid
    d.mkdir(parents=True, exist_ok=True)
    fp = d / "harmony.json"
    tmp = d / "harmony.json.tmp"
    tmp.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, fp)
    return fp


def load_analysis(analysis_id: str) -> dict[str, Any] | None:
    safe_id = Path(str(analysis_id or "")).name
    if not safe_id:
        return None
    fp = get_step6_store_dir() / safe_id / "harmony.json"
    if not fp.is_file():
        return None
    return json.loads(fp.read_text(encoding="utf-8"))
