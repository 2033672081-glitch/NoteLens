"""Universal Desktop Agent CLI for Step 4 ('high' preset) OMR + Step 5 Full-Score Synthesis.

Lets ANY local desktop Agent with file-read, image-view, and shell-exec capabilities
(Antigravity, WorkBuddy, Claude Code, Codex, Cursor, OpenClaw, Cline, Trae, etc.)
execute the exact Step 4 'high'-preset workflow without any external API key or MCP setup:

  1. prepare : Run Step 4a locally ($0), skip all-rest units, generate exact per-window
               prompts + image paths in `step4_omr/agent_tasks/manifest.json`.
  2. status  : Report completed vs pending windows by page (supports multi-session resume).
  3. save    : Validate one window's transcribed JSON (immediate beat-conservation check)
               and atomically save to `step4_omr/agent_windows/<unit>__<win>.json`.
  4. compile : Stitch all saved windows, run Step 4c verification + MusicXML compilation +
               Step 5 full-score/part synthesis + post-compile integrity audit.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_COPISTERIA_SRC = PROJECT_ROOT / "vendor" / "copisteria" / "src"
for _p in (str(PROJECT_ROOT), str(_COPISTERIA_SRC)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from app.step4_omr.copista_draft import classify_unit_density_tier, is_vocal_job, run_step4a
from app.step4_omr.ghost_reviewer import run_step4c
from app.step4_omr.loader import load_step4_jobs
from app.step4_omr.pipeline import compile_preview_musicxml
from app.step4_omr.schema import atomic_write_json, parse_tremolo
from app.step4_omr.verifier import verify_measure
from app.step4_omr.vlm_reader import (
    _build_local_copista_measures,
    _build_window_prompt,
    _initial_entry_state,
    _measure_beat_error,
    extract_json_object,
    stitch_unit_measures,
)
from app.step5_synth import run_step5_synthesis


def get_roster_out_root() -> Path:
    from app.paths import get_roster_out_root as _resolve_root

    return _resolve_root()


def resolve_run_dir(run_dir_or_id: str | None = None, *, require_step3: bool = True) -> Path:
    """Resolve an explicit run dir, a run_id / suffix, or automatically pick the latest run."""
    raw = str(run_dir_or_id or "").strip().strip('"')
    root = get_roster_out_root()
    marker = "step3_page_layout.json" if require_step3 else "step2_roster.json"
    if raw:
        p = Path(raw)
        if p.is_dir() and (p / marker).exists():
            return p
        cand = root / raw
        if cand.is_dir() and (cand / marker).exists():
            return cand
        matches = [
            d for d in root.iterdir()
            if d.is_dir() and (d / marker).exists()
            and (d.name == raw or d.name.endswith("_" + raw) or raw in d.name)
        ]
        matches.sort(key=lambda d: (d / marker).stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
        stage_lbl = "第 3 步" if require_step3 else "第 2 步"
        raise FileNotFoundError(f"找不到已完成{stage_lbl}的任务目录：{raw}")

    dirs = [d for d in root.iterdir() if d.is_dir() and (d / marker).exists()]
    if not dirs:
        stage_lbl = "第 3 步" if require_step3 else "第 2 步"
        raise FileNotFoundError(f"在 {root} 下未找到已完成{stage_lbl}的乐谱任务")
    dirs.sort(key=lambda d: (d / marker).stat().st_mtime, reverse=True)
    return dirs[0]


def _win_fname(uk: str, wf: str) -> str:
    return f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', uk)}__{re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(wf).stem)}.json"


def _tasks_dir(run_dir: Path) -> Path:
    return run_dir / "step4_omr" / "agent_tasks"


def _windows_dir(run_dir: Path) -> Path:
    return run_dir / "step4_omr" / "agent_windows"


def _load_s4a(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "step4_omr" / "step4a_copista.json").read_text(encoding="utf-8"))


def _classify_unit(job: Any, u4a: dict[str, Any]) -> tuple[str, str]:
    density_by_m = {
        int(m["global_m"]): (m.get("density") or {})
        for m in (u4a.get("measures") or [])
        if m.get("global_m") is not None
    }
    return classify_unit_density_tier(job, density_by_m)


def _build_precision_window_prompt(
    job: Any,
    wm: dict[str, Any],
    entry_state: dict[str, Any],
    m_anchors: dict[int, list[dict[str, Any]]],
    density_by_gm: dict[int, dict[str, Any]] | None = None,
) -> str:
    """Build a compact, low-noise per-window prompt tailored for weak/lightweight vision models."""
    gms = [int(mw["global_m"]) for mw in (wm.get("measures_in_window") or []) if mw.get("global_m") is not None]
    stype = str(job.staff_type or "5-line").strip().lower()
    is_tab_pair = bool(getattr(job, "is_tab_pair", False))
    is_drum = (stype == "drum-kit")
    is_vocal = bool(is_vocal_job(job))
    lines = [
        "PRECISION MODE (1-2 bar ultra-zoomed window):",
        "Image 1 (zoom_clean_path) = zoomed original engraving (PRIMARY ground truth); Image 2 (anchored_path) = 5/6-color staff-line guide.",
        f"Transcribe measures {gms} in exact order without omitting any of the 5 musical layers (8va/8vb, mid-bar clefs, naturals ♮ & accidentals, slurs/ties, dynamics/wedges, articulations, ornaments/grace notes, pedal, lyrics, harmonies). Write COMPACT SINGLE-LINE JSON, run `save`, and verify `mark_omission_alerts` + `echo_summary` against Image 1.",
    ]
    if is_tab_pair:
        tl = int(getattr(job, "tab_lines", 6) or 6)
        lines.append(
            f"Paired 5-line + TAB ({tl} strings): Staff 1 (voice 1) = written pitch; Staff 2 (voice 5) = string (1=top thinnest..{tl}=bottom thickest) + fret (int) + sounding pitch. "
            "For fretless rhythmic slash strums, set notehead='slash' and OMIT string/fret; for muted X notes, set notehead='x' + string and OMIT fret. `save` runs automatic TAB math verification."
        )
    elif is_drum:
        lines.append(
            "5-line Drum Kit (is_unpitched=true): OMIT pitch/accidental; write drum_piece + unpitched_display + notehead (cymbals='x', open hi-hat='circle-x'); voice 1 = cymbals/snare, voice 2 = kick/pedal hi-hat."
        )
    else:
        staves_st = entry_state.get("staves") or []
        max_abs_fifths = max(
            [abs(int(s.get("fifths") or 0)) for s in staves_st if isinstance(s, dict)]
            + [abs(int(getattr(st, "key_fifths", 0) or 0)) for st in (getattr(job, "staves", None) or [])],
            default=0,
        )
        high_key_tip = " [HIGH KEY-SIG ALERT] Active key has >=3 sharps/flats — inspect the left of EVERY notehead for printed natural signs (♮) instead of blindly inheriting the key signature!" if max_abs_fifths >= 3 else ""
        lines.append(
            "Standard/classical/vocal staff: written `pitch` MUST include active key-signature sharps/flats; set `accidental` ONLY when printed on the page; do not omit 8va/8vb (`8va`='down', `8vb`='up'), mid-bar clefs, slurs, dynamics, wedges, articulations, pedal, grace notes, lyrics, or harmonies." + high_key_tip
        )

    # Per-Bar Mark Radar from $0 Step 4a telemetry (filtered cleanly by track type)
    if density_by_gm:
        radar_parts: list[str] = []
        for gm in gms:
            d = density_by_gm.get(gm) or {}
            if not d:
                continue
            items: list[str] = []
            if not job.is_unpitched and not is_tab_pair and stype != "tab":
                if int(d.get("mid_bar_clef_count") or 0) >= 1:
                    items.append(f"mid_bar_clef~{int(d['mid_bar_clef_count'])}")
                if int(d.get("det_accid_count") or 0) >= 2:
                    items.append(f"accidentals~{int(d['det_accid_count'])}")
            if int(d.get("det_curve_count") or 0) >= 1:
                items.append(f"slurs_ties~{int(d['det_curve_count'])}")
            if int(d.get("det_artic_count") or 0) >= 1:
                items.append(f"articulations~{int(d['det_artic_count'])}")
            if int(d.get("det_expr_count") or 0) >= 1:
                items.append(f"dynamics_expr~{int(d['det_expr_count'])}")
            if int(d.get("det_ftrem_count") or 0) >= 1:
                items.append(f"two_note_tremolo(fTrem)~{int(d['det_ftrem_count'])}[use tremolo_type:'start'/'stop']")
            if int(d.get("det_btrem_count") or 0) >= 1:
                items.append(f"single_tremolo(bTrem)~{int(d['det_btrem_count'])}")
            if int(d.get("grace_count") or 0) >= 1:
                items.append(f"grace~{int(d['grace_count'])}")
            if int(d.get("det_tuplet_count") or 0) >= 1:
                items.append(f"tuplets~{int(d['det_tuplet_count'])}")
            if is_vocal and float(d.get("ink_ratio_corridor") or 0.0) >= 0.03:
                items.append("lyrics_ink_detected")
            if items:
                radar_parts.append(f"M{gm}(" + ", ".join(items) + ")")
        if radar_parts:
            lines.append("PER-BAR MARK RADAR (Step 4a pre-scan — verify each item on Image 1): " + "; ".join(radar_parts))

    ctx: dict[str, Any] = {
        "instrument": job.canonical_instrument or job.label_zh,
        "label_zh": job.label_zh,
        "staff_type": stype,
        "n_staves": job.n_staves,
        "is_unpitched": job.is_unpitched,
        "is_tab_pair": is_tab_pair,
        "tab_lines": int(getattr(job, "tab_lines", 0) or 0),
        "page_no": job.page_no,
        "system_idx": job.system_idx,
        "measures_expected": gms,
        "entry_state": entry_state,
        "time_sig_priors": job.time_signatures_prior,
    }
    if not is_tab_pair and not is_drum:
        ctx["anchor_hints_verify_on_image"] = [
            {
                "global_m": gm,
                "anchors": [
                    f"{a.get('pitch') or a.get('kind')}:{a.get('type')}"
                    for a in (m_anchors.get(gm) or [])[:24]
                ],
            }
            for gm in gms
        ]
    lines.append("WINDOW_CONTEXT:")
    lines.append(json.dumps(ctx, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines) + "\n"


def _format_measure_echo(m_obj: dict[str, Any]) -> str:
    """Format one saved measure into a full-element human-readable summary for 2nd-pass visual cross-check."""
    _DUR_SHORT = {
        "whole": "w", "half": "h", "quarter": "q", "eighth": "8",
        "16th": "16", "32nd": "32", "64th": "64",
    }
    gm = m_obj.get("global_m", "?")
    ts = m_obj.get("time_sig") or ""
    head = f"M{gm}" + (f"[{ts}]" if ts else "")
    bars = []
    if m_obj.get("left_barline"):
        bars.append(f"L:{m_obj['left_barline']}")
    if m_obj.get("right_barline"):
        bars.append(f"R:{m_obj['right_barline']}")
    if isinstance(m_obj.get("ending"), dict):
        ed = m_obj["ending"]
        bars.append(f"房{ed.get('number','?')}:{ed.get('type','?')}")
    if m_obj.get("measure_repeat"):
        bars.append(f"repeat%{m_obj['measure_repeat']}")
    if m_obj.get("multiple_rest"):
        bars.append(f"multiRest={m_obj['multiple_rest']}")

    parts = [head + ("(" + ",".join(bars) + ")" if bars else "")]

    # Attributes changes (mid-bar clefs / key changes)
    clefs_ch = []
    for ac in (m_obj.get("attributes_changes") or []):
        if isinstance(ac, dict) and ac.get("clef"):
            clefs_ch.append(f"s{ac.get('staff',1)}={ac['clef']}@{ac.get('at_event_idx',0)}")
    if clefs_ch:
        parts.append("换谱号[" + ",".join(clefs_ch) + "]")

    # Collect all directions (header_directions + measure directions + event directions_before/after)
    all_dirs: list[dict[str, Any]] = []
    for dk in ("header_directions", "directions"):
        for d in (m_obj.get(dk) or []):
            if isinstance(d, dict):
                all_dirs.append(d)

    harms = m_obj.get("harmonies") or []
    if harms:
        h_s = ",".join(f"{h.get('chord','?')}@{h.get('beat',1)}" for h in harms if isinstance(h, dict))
        if h_s:
            parts.append(f"和弦[{h_s}]")

    lyr_tokens: list[str] = []
    slur_starts = 0
    grace_cnt = 0
    artic_list: list[str] = []
    orn_list: list[str] = []
    for v in (m_obj.get("voices") or []):
        if not isinstance(v, dict):
            continue
        vid = v.get("voice", 1)
        st = v.get("default_staff", 1)
        evs = v.get("events") or []
        tokens: list[str] = []
        for ev in evs:
            if not isinstance(ev, dict):
                continue
            for edk in ("directions_before", "directions_after", "directions"):
                for d in (ev.get(edk) or []):
                    if isinstance(d, dict):
                        all_dirs.append(d)
            for sl in (ev.get("slurs") or []):
                if isinstance(sl, dict) and sl.get("type") == "start":
                    slur_starts += 1
            for ar in (ev.get("articulations") or []):
                if isinstance(ar, str) and ar.strip():
                    artic_list.append(ar.strip())
            for orn in (ev.get("ornaments") or []):
                if isinstance(orn, str) and orn.strip():
                    orn_list.append(orn.strip())
            if ev.get("grace"):
                grace_cnt += 1
            k = ev.get("kind") or "note"
            if k == "measure_rest":
                tokens.append("整小节休止")
                continue
            d_s = _DUR_SHORT.get(str(ev.get("type") or ""), str(ev.get("type") or "?"))
            dots = int(ev.get("dots") or 0)
            if dots:
                d_s += "." * dots
            if ev.get("tuplet"):
                tp = ev["tuplet"]
                if isinstance(tp, dict) and tp.get("actual"):
                    d_s += f"/t{tp['actual']}"
            if ev.get("grace"):
                d_s = "gr:" + d_s
            if k == "rest":
                tokens.append(f"休({d_s})")
                continue
            nh = ev.get("notehead")
            if isinstance(nh, dict):
                nh = nh.get("shape") or nh.get("value")
            nh_l = str(nh or "").strip().lower()
            s_num = ev.get("string")
            f_num = ev.get("fret")
            if s_num is not None:
                lbl = f"TAB({s_num}弦{'X' if f_num is None else str(f_num)+'品'})"
            elif ev.get("drum_piece"):
                lbl = str(ev["drum_piece"])
            elif nh_l == "slash":
                lbl = "斜线"
            else:
                lbl = str(ev.get("pitch") or ev.get("unpitched_display") or "?")
            if ev.get("accidental"):
                lbl += f"[{ev['accidental'][:3]}]"
            if ev.get("ties"):
                lbl += "~" + "/".join(str(t)[0] for t in ev["ties"])
            _tm, _tt = parse_tremolo(ev)
            if _tm is not None and not ev.get("chord"):
                lbl += f"[trem{_tm}:{_tt}]" if _tt != "single" else f"[trem{_tm}]"
            if ev.get("band_techniques"):
                lbl += "{" + ",".join(str(x) for x in ev["band_techniques"]) + "}"
            for ly in (ev.get("lyrics") or []):
                if isinstance(ly, dict) and ly.get("text"):
                    lyr_tokens.append(str(ly["text"]))
            if ev.get("chord") and tokens:
                prev = tokens[-1]
                if "(" in prev:
                    p_l, p_r = prev.rsplit("(", 1)
                    tokens[-1] = f"{p_l}+{lbl}({p_r}"
                else:
                    tokens[-1] = f"{prev}+{lbl}"
            else:
                tokens.append(f"{lbl}({d_s})")
        parts.append(f"v{vid}(s{st}): " + " ".join(tokens))

    # Summarize all non-note markings cleanly so weak model spots omissions at a glance
    mark_tags: list[str] = []
    dyns = [str(d.get("value") or d.get("text") or "") for d in all_dirs if d.get("type") == "dynamics"]
    wedges = [str(d.get("wedge_type") or d.get("value") or "") for d in all_dirs if d.get("type") == "wedge"]
    octs = [f"{d.get('shift_type','?')}{d.get('size',8)}" for d in all_dirs if d.get("type") == "octave_shift"]
    peds = [str(d.get("pedal_type") or d.get("value") or "start") for d in all_dirs if d.get("type") == "pedal"]
    words = [str(d.get("text") or "") for d in all_dirs if d.get("type") in ("words", "rehearsal") and d.get("text")]
    mets = [f"{d.get('beat_unit','q')}={d.get('per_minute','?')}" for d in all_dirs if d.get("type") == "metronome"]
    if octs:
        mark_tags.append("8va[" + ",".join(octs) + "]")
    if dyns:
        mark_tags.append("强弱[" + ",".join(dyns) + "]")
    if wedges:
        mark_tags.append("渐强弱[" + ",".join(wedges) + "]")
    if peds:
        mark_tags.append("踏板[" + ",".join(peds) + "]")
    if slur_starts:
        mark_tags.append(f"连音线×{slur_starts}")
    if artic_list:
        mark_tags.append("奏法[" + ",".join(artic_list[:6]) + "]")
    if orn_list:
        mark_tags.append("装饰[" + ",".join(orn_list[:4]) + "]")
    if grace_cnt:
        mark_tags.append(f"倚音×{grace_cnt}")
    if mets:
        mark_tags.append("速度[" + ",".join(mets) + "]")
    if words:
        mark_tags.append("文字[" + ",".join(words[:4]) + "]")
    if mark_tags:
        parts.append("记号{" + " ".join(mark_tags) + "}")
    if lyr_tokens:
        parts.append("歌词[" + " ".join(lyr_tokens[:16]) + "]")
    return " | ".join(parts)


def cmd_prepare(
    run_dir: Path,
    *,
    pages: str | None = None,
    force_4a: bool = False,
    profile: str = "standard",
) -> dict[str, Any]:
    prof = "precision" if str(profile or "").strip().lower() == "precision" else "standard"
    task_dir = _tasks_dir(run_dir)
    win_out_dir = _windows_dir(run_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    win_out_dir.mkdir(parents=True, exist_ok=True)

    _, _, jobs = load_step4_jobs(run_dir, pages=pages or None)
    if not jobs:
        raise RuntimeError(f"未在 {run_dir} 中匹配到第 4 步切片单元（pages={pages!r}）")

    max_bars = 2 if prof == "precision" else None
    s4a_doc, stats_4a = run_step4a(
        run_dir,
        jobs,
        force=force_4a,
        max_bars_per_window=max_bars,
        hide_tab_anchor_boxes=(prof == "precision"),
    )
    u_map = {u["unit_key"]: u for u in (s4a_doc.get("units") or []) if u.get("unit_key")}

    manifest: list[dict[str, Any]] = []
    skipped_units: list[str] = []
    tier_counts = {"skip": 0, "simple": 0, "dense": 0}

    for j in jobs:
        u4a = u_map.get(j.unit_key) or {}
        tier, _ = _classify_unit(j, u4a)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if tier == "skip":
            skipped_units.append(j.unit_key)
            continue

        windows = u4a.get("reading_windows") or []
        m_anchors = {
            int(m.get("global_m") or 0): list(m.get("anchors") or [])
            for m in (u4a.get("measures") or [])
            if m.get("global_m") is not None
        }
        m_density = {
            int(m.get("global_m") or 0): (m.get("density") or {})
            for m in (u4a.get("measures") or [])
            if m.get("global_m") is not None
        }
        entry_state = _initial_entry_state(
            j,
            None,
            is_new_page=True,
            staves_matched=u4a.get("staves_matched") or [],
        )
        for wm in windows:
            wf = str(wm.get("window_file") or "")
            clean_p = str(wm.get("zoom_clean_path") or "")
            anch_p = str(wm.get("anchored_path") or "")
            if prof == "precision":
                prompt_txt = _build_precision_window_prompt(j, wm, entry_state, m_anchors, m_density)
            else:
                prompt_txt = _build_window_prompt(
                    j,
                    wm,
                    m_anchors,
                    entry_state,
                    dual_image=bool(clean_p and anch_p),
                    staves_matched=u4a.get("staves_matched") or [],
                    trust_mode="vlm_first",
                    m_density=m_density,
                )
            pt_file = task_dir / (_win_fname(j.unit_key, wf).replace(".json", ".prompt.txt"))
            pt_file.write_text(prompt_txt, encoding="utf-8")
            out_p = win_out_dir / _win_fname(j.unit_key, wf)
            manifest.append({
                "page_no": j.page_no,
                "system_idx": j.system_idx,
                "unit_key": j.unit_key,
                "instrument": j.label_zh or j.canonical_instrument,
                "is_unpitched": j.is_unpitched,
                "track_ids": j.track_ids,
                "tier": tier,
                "window_file": wf,
                "measures": [int(mw["global_m"]) for mw in (wm.get("measures_in_window") or [])],
                "zoom_clean_path": clean_p,
                "anchored_path": anch_p,
                "prompt_path": str(pt_file),
                "out_path": str(out_p),
            })

    skill_prompt_file = (
        PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        if prof == "precision"
        else PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill.md"
    )
    manifest_path = task_dir / "manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "run_dir": str(run_dir),
            "run_id": run_dir.name,
            "profile": prof,
            "max_bars_per_window": max_bars,
            "pages_filter": pages or "",
            "skill_prompt_path": str(skill_prompt_file),
            "total": len(manifest),
            "tier_counts": tier_counts,
            "skipped_units": skipped_units,
            "windows": manifest,
        },
    )

    by_page: dict[int, dict[str, int]] = {}
    for w in manifest:
        b = by_page.setdefault(w["page_no"], {"total": 0, "done": 0, "pending": 0})
        b["total"] += 1
        if Path(w["out_path"]).is_file():
            b["done"] += 1
        else:
            b["pending"] += 1

    done_n = sum(v["done"] for v in by_page.values())
    return {
        "ok": True,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "profile": prof,
        "max_bars_per_window": max_bars,
        "manifest_path": str(manifest_path),
        "skill_prompt_path": str(skill_prompt_file),
        "step4a_stats": stats_4a,
        "tier_counts": tier_counts,
        "skipped_all_rest_units": len(skipped_units),
        "active_windows_total": len(manifest),
        "done_windows": done_n,
        "pending_windows": len(manifest) - done_n,
        "pages": [{"page_no": p, **by_page[p]} for p in sorted(by_page)],
    }


def cmd_status(run_dir: Path) -> dict[str, Any]:
    mp = _tasks_dir(run_dir) / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"尚未运行 prepare，找不到 {mp}")
    doc = json.loads(mp.read_text(encoding="utf-8"))
    windows = doc.get("windows") or []
    by_page: dict[int, dict[str, Any]] = {}
    done_cnt = 0
    windows_needing_fix: list[dict[str, Any]] = []
    for w in windows:
        b = by_page.setdefault(w["page_no"], {"total": 0, "done": 0, "pending": 0, "pending_windows": []})
        b["total"] += 1
        out_p = Path(w["out_path"])
        if out_p.is_file():
            b["done"] += 1
            done_cnt += 1
            try:
                saved_doc = json.loads(out_p.read_text(encoding="utf-8"))
                if saved_doc.get("save_needs_fix"):
                    windows_needing_fix.append({
                        "unit_key": w["unit_key"],
                        "window_file": w["window_file"],
                        "summary": saved_doc.get("save_issue_summary") or {},
                    })
            except Exception:
                pass
        else:
            b["pending"] += 1
            b["pending_windows"].append(f"{w['unit_key']}::{w['window_file']}")
    return {
        "ok": True,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "profile": doc.get("profile") or "standard",
        "manifest_path": str(mp),
        "total_windows": len(windows),
        "done_windows": done_cnt,
        "pending_windows": len(windows) - done_cnt,
        "windows_needing_fix_count": len(windows_needing_fix),
        "windows_needing_fix": windows_needing_fix[:15],
        "ready_to_compile": (len(windows) > 0 and done_cnt == len(windows) and len(windows_needing_fix) == 0),
        "pages": [
            {
                "page_no": p,
                "total": by_page[p]["total"],
                "done": by_page[p]["done"],
                "pending": by_page[p]["pending"],
                "pending_sample": by_page[p]["pending_windows"][:5],
            }
            for p in sorted(by_page)
        ],
    }


def _extract_octave_shift_event(d: dict[str, Any]) -> tuple[str, int, int | None] | None:
    """Parse both flat and nested octave_shift direction dicts -> (shift_type, size, explicit_staff)."""
    if not isinstance(d, dict):
        return None
    dt = str(d.get("type") or "").strip().lower()
    explicit_staff = int(d["staff"]) if d.get("staff") is not None else None
    if dt in ("octave_shift", "octave-shift"):
        st_v = str(d.get("shift_type") or d.get("val") or "").strip().lower()
        sz_v = int(d.get("size") or 8)
        if st_v in ("down", "up", "stop"):
            return (st_v, sz_v, explicit_staff)
        return None
    for nk in ("octave_shift", "octave-shift"):
        sub = d.get(nk)
        if isinstance(sub, dict):
            st_v = str(sub.get("type") or sub.get("shift_type") or sub.get("val") or "").strip().lower()
            sz_v = int(sub.get("size") or d.get("size") or 8)
            sub_st = int(sub["staff"]) if sub.get("staff") is not None else explicit_staff
            if st_v in ("down", "up", "stop"):
                return (st_v, sz_v, sub_st)
    return None


def _iter_measure_octave_shifts(mc: dict[str, Any]) -> list[tuple[int, str, int]]:
    """Return ordered list of (staff, shift_type, size) events inside one measure."""
    out: list[tuple[int, str, int]] = []
    for dk in ("header_directions", "directions"):
        for d in (mc.get(dk) or []):
            parsed = _extract_octave_shift_event(d)
            if parsed is not None:
                st_v, sz_v, exp_st = parsed
                out.append((exp_st if exp_st is not None else 1, st_v, sz_v))
    for v in (mc.get("voices") or []):
        if not isinstance(v, dict):
            continue
        d_staff = int(v.get("default_staff") or 1)
        for ev in (v.get("events") or []):
            if not isinstance(ev, dict):
                continue
            for edk in ("directions_before", "directions", "directions_after"):
                for d in (ev.get(edk) or []):
                    parsed = _extract_octave_shift_event(d)
                    if parsed is not None:
                        st_v, sz_v, exp_st = parsed
                        out.append((exp_st if exp_st is not None else d_staff, st_v, sz_v))
    return out


def _state_mentions_octave_shift(state_dict: dict[str, Any] | None, staff_num: int) -> bool:
    """Return True if an entry_state / exit_state explicitly declares an active 8va/8vb on staff_num."""
    if not isinstance(state_dict, dict) or not state_dict:
        return False
    for k in ("octave_shift", "octave_shifts", "active_octave_shift"):
        val = state_dict.get(k)
        if isinstance(val, dict):
            st_v = str(val.get("shift_type") or val.get("type") or "").strip().lower()
            st_n = val.get("staff")
            if st_v in ("down", "up", "8va", "8vb", "15ma", "15mb") and (st_n is None or int(st_n) == staff_num):
                return True
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    st_v = str(item.get("shift_type") or item.get("type") or "").strip().lower()
                    st_n = item.get("staff")
                    if st_v in ("down", "up", "8va", "8vb", "15ma", "15mb") and (st_n is None or int(st_n) == staff_num):
                        return True
        elif isinstance(val, str):
            low = val.strip().lower()
            if low in ("down", "up", "8va", "8vb", "15ma", "15mb"):
                return True
    for flag_k in ("8va", "8vb", "15ma", "15mb"):
        if state_dict.get(flag_k):
            return True
    return False


def _inject_octave_shift_stop(
    prev_m: dict[str, Any] | None,
    next_m: dict[str, Any],
    *,
    staff: int,
    size: int,
) -> None:
    """Safely close a dangling octave_shift at the end of prev_m (or start of next_m as fallback)."""
    stop_dir = {"type": "octave_shift", "shift_type": "stop", "size": int(size or 8), "staff": int(staff)}
    if isinstance(prev_m, dict):
        voices = [v for v in (prev_m.get("voices") or []) if isinstance(v, dict)]
        target_v = next((v for v in voices if int(v.get("default_staff") or 1) == staff and (v.get("events") or [])), None)
        if target_v is not None:
            evs = target_v.get("events") or []
            last_ev = evs[-1]
            if isinstance(last_ev, dict):
                last_ev.setdefault("directions_after", []).append(stop_dir)
                return
    next_m.setdefault("header_directions", []).insert(0, stop_dir)


def _guard_cross_window_octave_shifts(
    stitched_units: list[dict[str, Any]],
    win_meta_by_unit_gm: dict[tuple[str, int], tuple[str, dict[str, Any], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Auto-close unclosed 8va/8vb at window/system boundaries when the next independent window does not continue it."""
    auto_closed: list[dict[str, Any]] = []
    by_part: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for u in stitched_units:
        tids = tuple(str(t) for t in (u.get("track_ids") or [u.get("unit_key") or ""]))
        by_part.setdefault(tids, []).append(u)

    for _, part_units in by_part.items():
        active_oct: dict[int, tuple[int, str, int]] = {}
        prev_win_sig: tuple[str, str] | None = None
        prev_m: dict[str, Any] | None = None
        prev_exit_state: dict[str, Any] = {}
        for u in part_units:
            uk = str(u.get("unit_key") or "")
            for mc in (u.get("measures") or []):
                if not isinstance(mc, dict):
                    continue
                gm = int(mc.get("global_m") or 0)
                w_file, entry_st, exit_st = win_meta_by_unit_gm.get((uk, gm), ("", {}, {}))
                cur_win_sig = (uk, w_file)
                m_octs = _iter_measure_octave_shifts(mc)

                if prev_win_sig is not None and cur_win_sig != prev_win_sig and active_oct:
                    for st_num, (open_gm, stype, sz) in list(active_oct.items()):
                        next_handles = any(s == st_num and t in ("down", "up", "stop") for s, t, _ in m_octs)
                        if (
                            not next_handles
                            and not _state_mentions_octave_shift(entry_st, st_num)
                            and not _state_mentions_octave_shift(prev_exit_state, st_num)
                        ):
                            _inject_octave_shift_stop(prev_m, mc, staff=st_num, size=sz)
                            del active_oct[st_num]
                            auto_closed.append({
                                "unit_key": uk,
                                "opened_at_m": open_gm,
                                "closed_before_m": gm,
                                "staff": st_num,
                                "shift_type": stype,
                                "size": sz,
                                "reason": "unclosed_octave_shift_across_window_boundary",
                            })

                for s, t, sz in m_octs:
                    if t in ("down", "up"):
                        active_oct[s] = (gm, t, sz)
                    elif t == "stop":
                        if s in active_oct:
                            del active_oct[s]
                        else:
                            active_oct.clear()

                prev_win_sig = cur_win_sig
                prev_m = mc
                prev_exit_state = exit_st
    return auto_closed


def cmd_save(
    run_dir: Path,
    unit_key: str,
    window_file: str,
    json_file_or_str: str,
    *,
    agent_label: str = "desktop-agent-high",
) -> dict[str, Any]:
    win_out_dir = _windows_dir(run_dir)
    p = Path(json_file_or_str)
    raw_text = p.read_text(encoding="utf-8") if p.is_file() else json_file_or_str
    parsed = extract_json_object(raw_text)
    measures = parsed.get("measures")
    if not isinstance(measures, list) or not measures:
        raise ValueError("JSON 必须包含非空的 'measures' 列表")

    _, _, jobs = load_step4_jobs(run_dir, unit_keys={unit_key})
    if not jobs:
        raise FileNotFoundError(f"在 {run_dir.name} 中未找到单元 {unit_key}")
    job = jobs[0]
    s4a = _load_s4a(run_dir)
    u4a = next((u for u in s4a.get("units") or [] if u.get("unit_key") == unit_key), None)
    if not u4a:
        raise FileNotFoundError(f"step4a_copista.json 中缺少单元 {unit_key}")
    win_meta = next((w for w in (u4a.get("reading_windows") or []) if w.get("window_file") == window_file), None)
    if not win_meta:
        raise FileNotFoundError(f"单元 {unit_key} 中未找到窗口 {window_file}")

    ov_by_gm = {
        int(mw["global_m"]): bool(mw.get("is_overlap_left") or mw.get("is_overlap_right"))
        for mw in (win_meta.get("measures_in_window") or [])
    }
    fallback_ts = next((str(t["value"]) for t in job.time_signatures_prior if t.get("value")), "4/4")

    expected_gms = [
        int(mw["global_m"])
        for mw in (win_meta.get("measures_in_window") or [])
        if mw.get("global_m") is not None
    ]
    expected_gm_set = set(expected_gms)
    bar_in_sys_by_gm = {
        int(mw["global_m"]): int(mw.get("bar_in_system") or 0)
        for mw in (win_meta.get("measures_in_window") or [])
        if mw.get("global_m") is not None
    }
    prior_ts_by_bar = {
        int(t.get("bar_in_system") or 0): str(t.get("value") or "").strip()
        for t in (job.time_signatures_prior or [])
        if t.get("value")
    }
    prior_ts_values = set(prior_ts_by_bar.values())
    density_by_gm = {
        int(m.get("global_m") or 0): (m.get("density") or {})
        for m in (u4a.get("measures") or [])
        if m.get("global_m") is not None
    }
    _VALID_NOTE_TYPES = {"maxima", "long", "breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th"}
    _TYPE_TYPO_HINTS = {
        "sixteenth": "16th", "thirty-second": "32nd", "thirtysecond": "32nd",
        "sixty-fourth": "64th", "eighth_note": "eighth", "quarter_note": "quarter",
        "half_note": "half", "whole_note": "whole", "8th": "eighth", "4th": "quarter",
    }
    _PITCH_RE = re.compile(r"^[A-G](?:#|##|b|bb)?[0-8]$")

    # Detect active profile from manifest.json so strong-model ('standard') runs pay ZERO extra token/review overhead
    active_profile = "standard"
    mp_path = _tasks_dir(run_dir) / "manifest.json"
    if mp_path.is_file():
        try:
            active_profile = str(json.loads(mp_path.read_text(encoding="utf-8")).get("profile") or "standard").strip().lower()
        except Exception:
            active_profile = "standard"
    is_precision_profile = (active_profile == "precision")
    is_vocal = bool(is_vocal_job(job))
    stype_low = str(job.staff_type or "5-line").strip().lower()

    out_ms = []
    seen_gms: set[int] = set()
    issues = []
    band_issues = []
    schema_issues = []
    missing_staff_issues = []
    lazy_rest_issues = []
    meter_issues = []
    meter_change_checks = []
    mark_omission_alerts = []
    octave_shift_checks = []
    unclosed_octave_shifts: list[dict[str, Any]] = []
    win_open_oct: dict[int, tuple[int, str, int]] = {}
    tremolo_checks = []
    entry_state_dict = parsed.get("entry_state") if isinstance(parsed.get("entry_state"), dict) else {}
    exit_state_dict = parsed.get("exit_state") if isinstance(parsed.get("exit_state"), dict) else {}
    active_ts_scan = str(entry_state_dict.get("time_sig") or fallback_ts or "").strip()
    _BAND_ISSUE_CODES = {
        "invalid_tab_position",
        "tab_pitch_mismatch",
        "tab_5line_cross_mismatch",
        "invalid_drum_piece",
        "invalid_chord_symbol",
    }
    part_hint = str(job.canonical_instrument or job.label_zh or "")
    is_drum_kit = (str(job.staff_type or "").strip().lower() == "drum-kit")
    for m_obj in measures:
        if not isinstance(m_obj, dict):
            continue
        gm = int(m_obj.get("global_m") or 0)
        seen_gms.add(gm)
        mc = dict(m_obj)
        mc["_is_overlap"] = ov_by_gm.get(gm, False)
        out_ms.append(mc)
        eff_fallback_ts = active_ts_scan or fallback_ts
        err = _measure_beat_error(mc, eff_fallback_ts)
        if err > 0.05:
            issues.append({"global_m": gm, "beat_err_q": round(err, 3)})

        # Anti-hallucinated time signature guard (catches invented meters like 6/4 or 5/4 used to absorb miscounted notes)
        raw_ts = str(mc.get("time_sig") or "").strip()
        bar_in_sys = int(mc.get("bar_in_system") or bar_in_sys_by_gm.get(gm) or 0)
        if raw_ts:
            norm_raw = "4/4" if raw_ts.upper() == "C" else ("2/2" if raw_ts.upper() in ("C|", "CUT") else raw_ts)
            norm_prev = "4/4" if active_ts_scan.upper() == "C" else ("2/2" if active_ts_scan.upper() in ("C|", "CUT") else active_ts_scan)
            ts_parts = norm_raw.split("/")
            ts_valid = len(ts_parts) == 2 and ts_parts[0].isdigit() and ts_parts[1].isdigit() and int(ts_parts[0]) > 0 and int(ts_parts[1]) > 0
            if not ts_valid:
                schema_issues.append({
                    "global_m": gm,
                    "event_idx": 0,
                    "message": f"非法拍号 time_sig={raw_ts!r}，必须形如 '4/4'、'3/4'、'6/8'",
                })
            else:
                expected_prior_here = prior_ts_by_bar.get(bar_in_sys)
                if expected_prior_here and norm_raw != expected_prior_here:
                    meter_issues.append({
                        "global_m": gm,
                        "expected_ts": expected_prior_here,
                        "written_ts": raw_ts,
                        "message": (
                            f"M{gm}: time_sig={raw_ts!r} 与 Step 2/4a 先验拍号 {expected_prior_here!r} 冲突；"
                            "严禁虚构拍号（如 5/4、6/4）来凑时值，请对照原图确认真实拍号并重新数拍！"
                        ),
                    })
                elif norm_prev and norm_raw != norm_prev and norm_raw not in prior_ts_values:
                    msg_mc = (
                        f"M{gm}: time_sig changed '{norm_prev}' -> '{raw_ts}' (not in time_signatures_prior). "
                        f"Verify on zoom_clean_path that '{raw_ts}' is actually engraved at M{gm}; "
                        f"NEVER invent a fake time signature (e.g. 5/4 or 6/4) to absorb miscounted subdivisions — recount in '{norm_prev}' if unprinted!"
                    )
                    meter_change_checks.append(msg_mc)
                    if err > 0.05:
                        meter_issues.append({
                            "global_m": gm,
                            "expected_ts": norm_prev,
                            "written_ts": raw_ts,
                            "message": msg_mc,
                        })
                active_ts_scan = norm_raw

        vrep = verify_measure(
            mc,
            active_ts_str=active_ts_scan or fallback_ts,
            n_staves=job.n_staves,
            is_unpitched=job.is_unpitched,
            barline_trust="high",
            unit_trust="high",
            is_drum_kit=is_drum_kit,
            is_tab_pair=job.is_tab_pair,
            tab_lines=job.tab_lines,
            part_name=part_hint,
        )
        for bi in (vrep.get("issues") or []):
            if not isinstance(bi, dict):
                continue
            if bi.get("code") in _BAND_ISSUE_CODES:
                band_issues.append({
                    "global_m": gm,
                    "code": bi.get("code"),
                    "message": bi.get("message") or "",
                })
            elif bi.get("code") == "unpaired_tremolo":
                schema_issues.append({
                    "global_m": gm,
                    "event_idx": int(bi.get("event_idx") or 0) + 1,
                    "message": bi.get("message") or "双音震音 tremolo_type='start'/'stop' 未成对闭合",
                })

        # Safety guard 1: Schema typos (type/pitch) & dual-staff coverage & anti-lazy-rest check
        staves_covered: set[int] = set()
        staff_has_non_rest: dict[int, bool] = {}
        total_notes_in_bar = 0
        for v in (mc.get("voices") or []):
            if not isinstance(v, dict):
                continue
            def_st = int(v.get("default_staff") or 1)
            for ei, ev in enumerate(v.get("events") or []):
                if not isinstance(ev, dict):
                    continue
                ev_st = int(ev.get("staff") or def_st)
                staves_covered.add(ev_st)
                k = str(ev.get("kind") or "note").strip().lower()
                if k == "measure_rest":
                    continue
                t_raw = str(ev.get("type") or "").strip()
                t_low = t_raw.lower()
                if t_low and t_low not in _VALID_NOTE_TYPES:
                    hint = _TYPE_TYPO_HINTS.get(t_low)
                    msg = f"非法时值 type={t_raw!r}" + (f"，应改为 {hint!r}" if hint else "")
                    schema_issues.append({"global_m": gm, "event_idx": ei + 1, "message": msg})
                if k == "note":
                    total_notes_in_bar += 1
                    staff_has_non_rest[ev_st] = True
                    p_raw = ev.get("pitch")
                    if p_raw is not None and str(p_raw).strip() and not _PITCH_RE.match(str(p_raw).strip()):
                        schema_issues.append({
                            "global_m": gm,
                            "event_idx": ei + 1,
                            "message": f"非法音高格式 pitch={p_raw!r}，必须形如 'C4'/'F#5'/'Bb3'",
                        })

        # Safety guard 2: Dual-staff (e.g. 5-line+TAB or Piano) must cover both staves
        if job.n_staves >= 2 and not mc.get("measure_repeat") and not mc.get("multiple_rest"):
            missing_st = [s for s in range(1, job.n_staves + 1) if s not in staves_covered]
            if missing_st:
                missing_staff_issues.append({
                    "global_m": gm,
                    "missing_staves": missing_st,
                    "message": f"本单元为 {job.n_staves} 行谱，M{gm} 缺少 staff {missing_st}（双行谱须同时写 voice 1 与 voice 5）",
                })
            elif job.is_tab_pair and (staff_has_non_rest.get(1) != staff_has_non_rest.get(2)):
                missing_staff_issues.append({
                    "global_m": gm,
                    "missing_staves": [2 if staff_has_non_rest.get(1) else 1],
                    "message": f"五线+TAB 双行 M{gm} 只有一行有音符、另一行全空，请核对原图补齐双行",
                })

        # Safety guard 3: Anti-lazy-rest — block writing measure_rest on bars with clear engraved notes/ink
        if total_notes_in_bar == 0 and not mc.get("measure_repeat") and not mc.get("multiple_rest"):
            d4a = density_by_gm.get(gm) or {}
            if (
                d4a
                and d4a.get("is_empty_or_rest_est") is False
                and (int(d4a.get("note_count") or 0) >= 2 or float(d4a.get("ink_ratio_staff") or 0.0) >= 0.30)
            ):
                lazy_rest_issues.append({
                    "global_m": gm,
                    "note_count_4a": int(d4a.get("note_count") or 0),
                    "ink_ratio_staff": round(float(d4a.get("ink_ratio_staff") or 0.0), 3),
                    "message": f"M{gm} 原图有明显音符墨迹，疑似偷懒填了整小节休止；请重看 zoom_clean_path 确认",
                })

        # Universal lightweight octave_shift polarity & open/close tracking (fires ONLY if octave_shift is emitted)
        _bar_dirs_all: list[dict[str, Any]] = [
            d for dk in ("header_directions", "directions")
            for d in (mc.get(dk) or []) if isinstance(d, dict)
        ]
        for v in (mc.get("voices") or []):
            if not isinstance(v, dict):
                continue
            for ev in (v.get("events") or []):
                if not isinstance(ev, dict):
                    continue
                for edk in ("directions_before", "directions_after", "directions"):
                    for d in (ev.get(edk) or []):
                        if isinstance(d, dict):
                            _bar_dirs_all.append(d)
        for st_oct, st_v, sz_v in _iter_measure_octave_shifts(mc):
            if st_v == "up":
                win_open_oct[st_oct] = (gm, st_v, sz_v)
                octave_shift_checks.append(
                    f"M{gm}: octave_shift has shift_type='up' (which means 8vb / 1 octave LOWER!). If the score prints 8va (1 octave HIGHER), change it to 'down' and re-save."
                )
            elif st_v == "down":
                win_open_oct[st_oct] = (gm, st_v, sz_v)
                octave_shift_checks.append(
                    f"M{gm}: octave_shift has shift_type='down' (8va / 1 octave HIGHER — verify 8va is engraved and do not forget shift_type='stop' at the end hook)."
                )
            elif st_v == "stop":
                if st_oct in win_open_oct:
                    del win_open_oct[st_oct]
                else:
                    win_open_oct.clear()

        # Lightweight two-note alternating tremolo sanity check (fires ONLY when fTrem detected or consecutive single tremolos found)
        _has_two_note_trem = False
        for v in (mc.get("voices") or []):
            if not isinstance(v, dict):
                continue
            _prev_single_type: str | None = None
            for ev in (v.get("events") or []):
                if not isinstance(ev, dict) or ev.get("chord") or ev.get("grace"):
                    continue
                _tm, _tt = parse_tremolo(ev)
                if _tt in ("start", "stop"):
                    _has_two_note_trem = True
                    _prev_single_type = None
                elif _tm is not None and _tt == "single":
                    _nt = str(ev.get("type") or "").strip().lower()
                    if _prev_single_type is not None and _nt == _prev_single_type and _nt in ("half", "whole"):
                        tremolo_checks.append(
                            f"M{gm} voice {v.get('voice', 1)}: two consecutive {_nt} single-note tremolos written. "
                            "Verify on Image 1 whether tremolo beams actually sit BETWEEN two alternating notes/chords — "
                            "if so, use printed full-span type (e.g. 'whole') with tremolo_type:'start' and tremolo_type:'stop'!"
                        )
                    _prev_single_type = _nt
                else:
                    _prev_single_type = None
        _d4a_trem = density_by_gm.get(gm) or {}
        if int(_d4a_trem.get("det_ftrem_count") or 0) >= 1 and not _has_two_note_trem:
            tremolo_checks.append(
                f"M{gm}: Step 4a detected {int(_d4a_trem['det_ftrem_count'])} two-note tremolo mark(s) (fTrem) "
                "but JSON has no tremolo_type='start'/'stop' pair; verify on Image 1."
            )

        # Precision-only universal mark-omission & note-count-drop detector (zero latency/token cost on standard runs)
        if is_precision_profile:
            d4a = density_by_gm.get(gm) or {}
            if d4a:
                written_clefs = sum(1 for ac in (mc.get("attributes_changes") or []) if isinstance(ac, dict) and ac.get("clef"))
                written_accids = 0
                written_naturals = 0
                written_curves = 0
                written_artics = 0
                written_graces = 0
                written_lyrics = 0
                written_dirs = _bar_dirs_all
                for v in (mc.get("voices") or []):
                    if not isinstance(v, dict):
                        continue
                    for ev in (v.get("events") or []):
                        if not isinstance(ev, dict):
                            continue
                        if ev.get("accidental"):
                            written_accids += 1
                            if str(ev.get("accidental")).strip().lower() == "natural":
                                written_naturals += 1
                        if ev.get("slurs") or ev.get("ties"):
                            written_curves += len(ev.get("slurs") or []) + len(ev.get("ties") or [])
                        if ev.get("articulations") or ev.get("ornaments") or ev.get("band_techniques") or ev.get("arpeggiate") or ev.get("tremolo"):
                            written_artics += 1
                        if ev.get("grace"):
                            written_graces += 1
                        if ev.get("lyrics"):
                            written_lyrics += len(ev.get("lyrics") or [])
                written_exprs = sum(
                    1 for d in written_dirs
                    if d.get("type") in ("dynamics", "wedge", "pedal", "octave_shift", "words", "metronome")
                )
                if not job.is_unpitched and not job.is_tab_pair and stype_low != "tab":
                    det_n = int(d4a.get("note_count") or 0)
                    if det_n >= 10 and total_notes_in_bar < int(det_n * 0.75):
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "note_count_drop",
                            "message": f"M{gm}: Step 4a detected ~{det_n} notes but JSON only has {total_notes_in_bar}; check Image 1 for missing chord notes or inner voices.",
                        })
                    if int(d4a.get("mid_bar_clef_count") or 0) >= 1 and written_clefs == 0:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "mid_bar_clef",
                            "message": f"M{gm}: Step 4a detected {int(d4a['mid_bar_clef_count'])} mid-bar clef(s) but attributes_changes[].clef is empty; verify on Image 1.",
                        })
                    det_ac = int(d4a.get("det_accid_count") or 0)
                    max_abs_k = max((abs(int(getattr(st, "key_fifths", 0) or 0)) for st in (getattr(job, "staves", None) or [])), default=0)
                    if det_ac >= 4 and (written_accids < max(2, int(det_ac * 0.55)) or (max_abs_k >= 3 and det_ac >= 6 and written_naturals == 0)):
                        nat_tip = " (and 0 naturals ♮ written)" if (max_abs_k >= 3 and written_naturals == 0) else ""
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "accidentals",
                            "message": f"M{gm}: Step 4a detected ~{det_ac} accidentals but JSON only has {written_accids}{nat_tip}; inspect every notehead on Image 1 for naturals ♮ and accidentals.",
                        })
                if int(d4a.get("det_curve_count") or 0) >= 2 and written_curves == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "slurs_ties",
                        "message": f"M{gm}: Step 4a detected ~{int(d4a['det_curve_count'])} curves but slurs/ties count is 0; check Image 1 and add slurs/ties.",
                    })
                if int(d4a.get("det_expr_count") or 0) >= 1 and written_exprs == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "dynamics_wedges_expr",
                        "message": f"M{gm}: Step 4a detected {int(d4a['det_expr_count'])} expression/dynamic/wedge mark(s) but none written; verify on Image 1.",
                    })
                if int(d4a.get("det_artic_count") or 0) >= 2 and written_artics == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "articulations",
                        "message": f"M{gm}: Step 4a detected ~{int(d4a['det_artic_count'])} articulations/accents/staccatos but none written; verify on Image 1.",
                    })
                if int(d4a.get("grace_count") or 0) >= 1 and written_graces == 0 and not job.is_unpitched:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "grace_notes",
                        "message": f"M{gm}: Step 4a detected {int(d4a['grace_count'])} grace note(s) but none written; verify on Image 1.",
                    })
                if is_vocal and total_notes_in_bar >= 2 and float(d4a.get("ink_ratio_corridor") or 0.0) >= 0.03 and written_lyrics == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "lyrics",
                        "message": f"M{gm}: vocal staff has corridor ink below/above staff but lyrics count is 0; check Image 1 for sung lyrics.",
                    })

    for st_open, (open_gm, stype_open, sz_open) in sorted(win_open_oct.items()):
        if not _state_mentions_octave_shift(exit_state_dict, st_open):
            unclosed_octave_shifts.append({
                "staff": st_open,
                "opened_at_m": open_gm,
                "shift_type": stype_open,
                "size": sz_open,
            })
            octave_shift_checks.append(
                f"UNCLOSED octave_shift on staff {st_open} (opened '{stype_open}' at M{open_gm}, never closed before window end): "
                "check zoom_clean_path whether the 8va/8vb dashed hook ended inside this window and add shift_type='stop' — "
                "otherwise later bars may shift by an octave! If 8va/8vb genuinely continues into the next window, set "
                f"exit_state.octave_shift={{'staff':{st_open},'shift_type':'{stype_open}'}}."
            )

    missing_measures = [gm for gm in expected_gms if gm not in seen_gms]
    extra_measures = [gm for gm in sorted(seen_gms) if gm not in expected_gm_set]
    needs_fix_flag = bool(
        issues
        or missing_measures
        or extra_measures
        or band_issues
        or schema_issues
        or missing_staff_issues
        or lazy_rest_issues
        or meter_issues
    )
    issue_summary = {
        "beat_issues": len(issues),
        "missing_measures": len(missing_measures),
        "extra_measures": len(extra_measures),
        "band_issues": len(band_issues),
        "schema_issues": len(schema_issues),
        "missing_staff_issues": len(missing_staff_issues),
        "lazy_rest_issues": len(lazy_rest_issues),
        "meter_issues": len(meter_issues),
    }

    tier, _ = _classify_unit(job, u4a)
    win_out_dir.mkdir(parents=True, exist_ok=True)
    out_p = win_out_dir / _win_fname(unit_key, window_file)
    prev_attempt = 0
    if out_p.is_file():
        try:
            prev_doc = json.loads(out_p.read_text(encoding="utf-8"))
            prev_attempt = int(prev_doc.get("save_attempt") or 1)
        except Exception:
            prev_attempt = 1
    save_attempt = prev_attempt + 1

    wc = {
        "unit_key": unit_key,
        "window_file": window_file,
        "global_m_start": int(win_meta.get("global_m_start") or 0),
        "global_m_end": int(win_meta.get("global_m_end") or 0),
        "dual_image": True,
        "tier": tier,
        "enable_thinking": True,
        "entry_state": entry_state_dict,
        "exit_state": exit_state_dict,
        "measures": out_ms,
        "model": agent_label,
        "trust_mode": "vlm_first",
        "truncated": False,
        "reasoning": "",
        "reasoning_tokens": 0,
        "usage": {},
        "elapsed_sec": 0.0,
        "save_attempt": save_attempt,
        "save_needs_fix": needs_fix_flag,
        "save_issue_summary": issue_summary,
        "unclosed_octave_shifts": unclosed_octave_shifts,
    }
    atomic_write_json(out_p, wc)
    resp_out: dict[str, Any] = {
        "ok": True,
        "unit_key": unit_key,
        "window_file": window_file,
        "measures_saved": len(out_ms),
        "beat_exact": len(out_ms) - len(issues),
        "beat_issues": issues,
        "missing_measures": missing_measures,
        "extra_measures": extra_measures,
        "band_issues": band_issues[:12],
        "schema_issues": schema_issues[:12],
        "missing_staff_issues": missing_staff_issues[:8],
        "lazy_rest_issues": lazy_rest_issues[:8],
        "meter_issues": meter_issues[:8],
        "save_attempt": save_attempt,
        "needs_fix": needs_fix_flag,
        "saved": str(out_p),
    }
    if octave_shift_checks:
        resp_out["octave_shift_check"] = octave_shift_checks[:8]
    if unclosed_octave_shifts:
        resp_out["unclosed_octave_shifts"] = unclosed_octave_shifts
    if meter_change_checks:
        resp_out["meter_change_check"] = meter_change_checks[:8]
    if tremolo_checks:
        resp_out["tremolo_check"] = tremolo_checks[:8]
    if is_precision_profile:
        resp_out["mark_omission_alerts"] = mark_omission_alerts[:12]
        resp_out["echo_summary"] = [_format_measure_echo(mc) for mc in out_ms]
    return resp_out


def _build_all_rest_measures(job: Any) -> list[dict[str, Any]]:
    ts_by_bar = {int(t.get("bar_in_system") or 0): str(t.get("value") or "") for t in (job.time_signatures_prior or []) if t.get("value")}
    cur_ts = ts_by_bar.get(1) or next(iter(ts_by_bar.values()), None)
    out = []
    for idx, gm in enumerate(range(job.global_m_start, job.global_m_end + 1), start=1):
        if idx in ts_by_bar:
            cur_ts = ts_by_bar[idx]
        voices = [
            {
                "voice": 1 if st.staff_local_idx == 1 else (st.staff_local_idx - 1) * 4 + 1,
                "default_staff": st.staff_local_idx,
                "events": [{"kind": "measure_rest", "staff": st.staff_local_idx}],
            }
            for st in job.staves
        ]
        out.append({
            "global_m": gm,
            "bar_in_system": idx,
            "time_sig": cur_ts,
            "attributes_changes": [],
            "header_directions": [],
            "voices": voices,
            "_is_overlap": False,
        })
    return out


def audit_musicxml_integrity(xml_path: Path) -> dict[str, Any]:
    """Quick post-compile sanity check on wedges, octave-shifts, ties, metronomes, and parts."""
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    unclosed_w, extra_w = [], []
    unclosed_o, extra_o = [], []
    unclosed_t, orphan_t = [], []
    unclosed_tr, extra_tr = [], []
    unclosed_mrep = []
    metronomes = []
    for part in root.findall("part"):
        pid = part.attrib.get("id", "?")
        ow, oo, ot, otr = {}, {}, {}, {}
        in_mrep = False
        for m in part.findall("measure"):
            mno = m.attrib.get("number", "?")
            for mr in m.findall(".//measure-style/measure-repeat"):
                mrt = str(mr.attrib.get("type") or "").strip().lower()
                if mrt == "start":
                    in_mrep = True
                elif mrt == "stop":
                    in_mrep = False
            if in_mrep and any((n.find("pitch") is not None or n.find("unpitched") is not None) for n in m.findall("note")):
                unclosed_mrep.append((pid, mno))
            for mt in m.findall(".//metronome"):
                metronomes.append((pid, mno, mt.findtext("beat-unit"), mt.findtext("per-minute")))
            for w in m.findall(".//wedge"):
                wt, wn = w.attrib.get("type"), w.attrib.get("number", "1")
                if wt in ("crescendo", "diminuendo"):
                    ow[wn] = (mno, wt)
                elif wt == "stop":
                    if wn in ow:
                        del ow[wn]
                    else:
                        extra_w.append((pid, mno, wn))
            for o in m.findall(".//octave-shift"):
                ot_v, on = o.attrib.get("type"), o.attrib.get("number", "1")
                if ot_v in ("up", "down"):
                    oo[on] = (mno, ot_v)
                elif ot_v == "stop":
                    if on in oo:
                        del oo[on]
                    else:
                        extra_o.append((pid, mno, on))
            for n in m.findall("note"):
                tr_sv = (n.findtext("staff", "1"), n.findtext("voice", "1"))
                for tr_el in n.findall("./notations/ornaments/tremolo"):
                    trt = tr_el.attrib.get("type", "single")
                    if trt == "start":
                        otr[tr_sv] = mno
                    elif trt == "stop":
                        if tr_sv in otr:
                            del otr[tr_sv]
                        else:
                            extra_tr.append((pid, mno, tr_sv))
                p_el = n.find("pitch")
                u_el = n.find("unpitched")
                if p_el is not None:
                    key = (n.findtext("staff", "1"), n.findtext("voice", "1"), p_el.findtext("step"), p_el.findtext("alter", "0"), p_el.findtext("octave"))
                elif u_el is not None:
                    key = (n.findtext("staff", "1"), n.findtext("voice", "1"), u_el.findtext("display-step"), "u", u_el.findtext("display-octave"))
                else:
                    continue
                ts = [t.attrib.get("type") for t in n.findall("tie")]
                if "stop" in ts:
                    if ot.get(key):
                        ot[key].pop(0)
                    else:
                        orphan_t.append((pid, mno, key))
                if "start" in ts:
                    ot.setdefault(key, []).append(mno)
        for k, v in ow.items():
            unclosed_w.append((pid, k, v))
        for k, v in oo.items():
            unclosed_o.append((pid, k, v))
        for k, v in ot.items():
            if v:
                unclosed_t.append((pid, k, v))
        for k, v in otr.items():
            unclosed_tr.append((pid, k, v))
    return {
        "parts_count": len(root.findall("part")),
        "metronomes_count": len(metronomes),
        "sound_tempos_count": len(root.findall(".//sound[@tempo]")),
        "sound_dynamics_count": len(root.findall(".//sound[@dynamics]")),
        "sound_pizzicato_count": len(root.findall(".//sound[@pizzicato]")),
        "unclosed_wedges": len(unclosed_w),
        "extra_wedge_stops": len(extra_w),
        "unclosed_octaves": len(unclosed_o),
        "extra_octave_stops": len(extra_o),
        "unclosed_ties": len(unclosed_t),
        "orphan_tie_stops": len(orphan_t),
        "unclosed_tremolos": len(unclosed_tr),
        "extra_tremolo_stops": len(extra_tr),
        "unclosed_measure_repeats": len(unclosed_mrep),
    }


def cmd_compile(
    run_dir: Path,
    *,
    pages: str | None = None,
    agent_label: str = "desktop-agent-high",
    normalize_playback_terms: bool = True,
    allow_unfixed: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    win_out_dir = _windows_dir(run_dir)
    step2, _, jobs = load_step4_jobs(run_dir, pages=pages or None)
    if not jobs:
        raise RuntimeError(f"未在 {run_dir} 中找到第 4 步单元")
    layout_run_id = jobs[0].layout_run_id
    out_dir = run_dir / "step4_omr"
    s4a = _load_s4a(run_dir)
    u_map = {u["unit_key"]: u for u in s4a.get("units") or []}

    sub_wins: dict[str, dict[str, Any]] = {}
    if win_out_dir.is_dir():
        for fp in sorted(win_out_dir.glob("*.json")):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
                sub_wins[f"{doc['unit_key']}::{doc['window_file']}"] = doc
            except Exception:
                continue

    # Guard against skipping unresolved save_needs_fix windows without ever retrying them
    unfixed_windows: list[dict[str, Any]] = []
    never_retried_unfixed: list[dict[str, Any]] = []
    for j in jobs:
        u4a = u_map.get(j.unit_key) or {}
        for wm in (u4a.get("reading_windows") or []):
            k = f"{j.unit_key}::{wm['window_file']}"
            doc = sub_wins.get(k)
            if not doc or not doc.get("save_needs_fix"):
                continue
            att = int(doc.get("save_attempt") or 1)
            entry_info = {
                "unit_key": j.unit_key,
                "window_file": str(wm["window_file"]),
                "save_attempt": att,
                "issues": doc.get("save_issue_summary") or {},
            }
            unfixed_windows.append(entry_info)
            if att < 2:
                never_retried_unfixed.append(entry_info)

    if never_retried_unfixed and not allow_unfixed:
        return {
            "ok": False,
            "blocked_by_unfixed_windows": True,
            "run_dir": str(run_dir),
            "unfixed_windows_count": len(never_retried_unfixed),
            "unfixed_windows": never_retried_unfixed,
            "message": (
                f"Compile blocked: {len(never_retried_unfixed)} window(s) still have save_needs_fix=true and were never retried "
                "(save_attempt=1). Re-inspect zoom_clean_path, fix & re-save those windows first; if a minor residual warning remains "
                "after retrying (save_attempt>=2), compile proceeds automatically (or pass --allow-unfixed)."
            ),
        }

    stitched_units = []
    win_meta_by_unit_gm: dict[tuple[str, int], tuple[str, dict[str, Any], dict[str, Any]]] = {}
    from_agent = 0
    from_skip = 0
    from_local = 0
    for j in jobs:
        u4a = u_map.get(j.unit_key) or {}
        tier, _ = _classify_unit(j, u4a)
        u_wcs = []
        for wm in u4a.get("reading_windows") or []:
            k = f"{j.unit_key}::{wm['window_file']}"
            if k in sub_wins:
                u_wcs.append(sub_wins[k])
        if u_wcs:
            ms = stitch_unit_measures(j, u_wcs)
            for wc in u_wcs:
                wf = str(wc.get("window_file") or "")
                en_st = wc.get("entry_state") if isinstance(wc.get("entry_state"), dict) else {}
                ex_st = wc.get("exit_state") if isinstance(wc.get("exit_state"), dict) else {}
                for m_raw in (wc.get("measures") or []):
                    if not isinstance(m_raw, dict):
                        continue
                    gm_raw = int(m_raw.get("global_m") or 0)
                    if gm_raw <= 0:
                        continue
                    key_ug = (j.unit_key, gm_raw)
                    if key_ug not in win_meta_by_unit_gm or not bool(m_raw.get("_is_overlap")):
                        win_meta_by_unit_gm[key_ug] = (wf, en_st, ex_st)
            from_agent += 1
            u_model = agent_label
            u_trust = "vlm_first"
        elif tier == "skip":
            ms = _build_all_rest_measures(j)
            from_skip += 1
            u_model = "skip-all-rest"
            u_trust = "vlm_first"
        else:
            _seed_ts = next((str(t.get("value") or "") for t in (j.time_signatures_prior or []) if t.get("value")), None)
            ms = _build_local_copista_measures(j, u4a, _seed_ts)
            from_local += 1
            u_model = "local-copista-fallback"
            u_trust = "balanced"
        stitched_units.append({
            "unit_key": j.unit_key,
            "page_no": j.page_no,
            "system_idx": j.system_idx,
            "unit_idx": j.unit_idx,
            "track_ids": j.track_ids,
            "n_staves": j.n_staves,
            "is_unpitched": j.is_unpitched,
            "tier": tier,
            "trust_mode": u_trust,
            "model": u_model,
            "measures": ms,
        })

    oct_auto_closed = _guard_cross_window_octave_shifts(stitched_units, win_meta_by_unit_gm)

    step4b_doc = {
        "schema_version": "step4b_v2",
        "layout_run_id": layout_run_id,
        "model": agent_label,
        "density_routing": True,
        "dual_image": True,
        "trust_mode": "vlm_first",
        "window_calls": list(sub_wins.values()),
        "units": stitched_units,
    }
    atomic_write_json(out_dir / "step4b_vlm_raw.json", step4b_doc)

    step4c_doc, stats_4c = run_step4c(
        run_dir,
        jobs,
        s4a,
        step4b_doc,
        max_rounds=0,
        enable_ghost_lookback=False,
        force=True,
    )
    xml_outputs = compile_preview_musicxml(
        step2,
        jobs,
        step4c_doc,
        out_dir,
        step4a_doc=s4a,
        trust_mode="vlm_first",
        normalize_playback_terms=normalize_playback_terms,
    )
    step5_summary = run_step5_synthesis(
        run_dir,
        trust_mode="vlm_first",
        normalize_playback_terms=normalize_playback_terms,
    )
    fs_path = Path(step5_summary["full_score"]["path"])
    audit = audit_musicxml_integrity(fs_path) if fs_path.is_file() else {}

    elapsed = round(time.perf_counter() - t0, 2)
    metrics = {
        "schema_version": "step4_metrics_v1",
        "run_dir": str(run_dir),
        "layout_run_id": layout_run_id,
        "config": {
            "preset": "high",
            "dual_image": True,
            "density_routing": True,
            "trust_mode": "vlm_first",
            "model_4b": agent_label,
        },
        "units_selected": len(jobs),
        "units_from_agent": from_agent,
        "units_skipped_all_rest": from_skip,
        "units_local_fallback": from_local,
        "step4c": stats_4c,
        "xml_outputs": [
            {
                "track_key": xo["track_key"],
                "part_name": xo["part_name"],
                "xml_path": xo["xml_path"],
                "status": xo["report"]["status"],
                "measures_total": xo["report"]["measures_total"],
                "measures_beat_exact": xo["report"]["measures_beat_exact"],
                "notes_and_rests": xo["report"]["notes_and_rests"],
                "slurs_start_stop": xo["report"]["slurs_start_stop"],
                "wedges_start_stop": xo["report"]["wedges_start_stop"],
            }
            for xo in xml_outputs
        ],
        "step5": step5_summary,
        "integrity_audit": audit,
        "octave_shift_auto_closed": oct_auto_closed,
        "unfixed_windows_warning": unfixed_windows,
        "total_elapsed_sec": elapsed,
    }
    atomic_write_json(out_dir / "step4_metrics.json", metrics)

    # Auto-sync compiled Step 5 MusicXML into ANY running web UI / desktop .exe window (any port!)
    import uuid as _uuid

    short_rid = run_dir.name.rsplit("_", 1)[-1] if "_" in run_dir.name else run_dir.name
    fs_file = str((step5_summary.get("full_score") or {}).get("file") or "")
    sync_id = _uuid.uuid4().hex[:12]
    sync_title = run_dir.name
    try:
        rj_doc = json.loads((run_dir / "step2_roster.json").read_text(encoding="utf-8"))
        sync_title = str((rj_doc.get("metadata") or {}).get("title") or "").strip() or run_dir.name
    except Exception:
        pass

    # 1) Always write the shared disk sync signal first so desktop .exe running on ANY port (8000, 8001, ...)
    #    picks up the new score automatically within 3 seconds without depending on port 8000!
    disk_synced = False
    try:
        sync_fp = get_roster_out_root().parent / "_agent_latest_sync.json"
        prev_seq = 0
        if sync_fp.is_file():
            try:
                prev_seq = int(json.loads(sync_fp.read_text(encoding="utf-8")).get("seq") or 0)
            except Exception:
                prev_seq = 0
        atomic_write_json(sync_fp, {
            "seq": prev_seq + 1,
            "sync_id": sync_id,
            "run_id": short_rid,
            "job_id": "",
            "file": fs_file,
            "title": sync_title,
            "completed_at": time.time(),
        })
        disk_synced = True
    except Exception:
        disk_synced = False

    # 2) Also notify port 8000 directly if reachable (using the exact same sync_id so no double-reload occurs)
    web_sync: dict[str, Any] = {
        "synced": disk_synced,
        "sync_id": sync_id,
        "run_id": short_rid,
        "file": fs_file,
        "url": "http://127.0.0.1:8000",
    }
    try:
        import httpx

        resp = httpx.post(
            "http://127.0.0.1:8000/api/agent/notify-complete",
            json={"run_id": short_rid, "run_dir": str(run_dir), "step5_file": fs_file, "sync_id": sync_id},
            timeout=5.0,
            trust_env=False,
        )
        if resp.status_code == 200:
            sdata = resp.json()
            if sdata.get("ok"):
                web_sync.update({
                    "synced": True,
                    "run_id": sdata.get("run_id") or short_rid,
                    "preview_job_id": sdata.get("job_id"),
                    "preview_file": sdata.get("file"),
                })
    except Exception:
        pass
    metrics["web_ui_sync"] = web_sync
    atomic_write_json(out_dir / "step4_metrics.json", metrics)
    return metrics


def build_agent_handoff_prompt(
    run_dir: Path | None = None,
    *,
    pages: str = "",
    profile: str = "standard",
    lang: str | None = None,
) -> str:
    """Build a ready-to-paste universal English handoff prompt for desktop Agents.

    - profile='standard': Universal high-preset prompt (4-5 bar windows, suited for strong models).
    - profile='precision': Weak-Model High-Precision prompt (1-2 bar ultra-zoomed windows,
      concise cheat-sheet, mandatory echo_summary & mark_omission_alerts check, small batches).
    - lang: User's selected UI/output language; execution instructions stay in universal English,
      while the Agent is asked to write its final summary to the user in `lang`.
    """
    from app.i18n import get_lang_meta

    lmeta = get_lang_meta(lang)
    reply_lang_line = (
        f" Write your final summary report to the user in {lmeta['english_name']} ({lmeta['native_name']})."
    )
    prof = "precision" if str(profile or "").strip().lower() == "precision" else "standard"
    py_exe = PROJECT_ROOT / "runtime" / "python" / "python.exe"
    py_cmd = str(py_exe) if py_exe.is_file() else sys.executable
    rd_flag = f' --run-dir "{run_dir}"' if run_dir is not None else ""
    pg_flag = f' --pages "{pages.strip()}"' if pages.strip() else ""
    target_desc = f"run directory `{run_dir}`" if run_dir is not None else "the latest local Step 3 completed score run"

    if prof == "precision":
        skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-precision" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        return (
            f"Execute Step 4 High-Precision OMR (Weak-Model Precision Profile) and Step 5 MusicXML synthesis for {target_desc}. "
            f"**Follow ONLY the exact 4 steps below mechanically — ZERO improvisation or extra actions:**\n\n"
            f"[STRICTLY FORBIDDEN — DO NONE OF THESE]\n"
            f"- **BLIND-CLIENT / NO-VISION EARLY STOP**: On the very first image you open, check whether your image viewer tool actually exposes visual image pixels. If the tool returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image content — or your active model lacks native image vision — **STOP IMMEDIATELY**; do NOT guess notes from filenames or musical memory, and tell the user this desktop client cannot view score images.\n"
            f"- NEVER call `WebSearch`, `WebFetch`, or any browser/internet tool to search scores or titles (100% of notes must come from the local engraved images).\n"
            f"- NEVER write Python/PIL image-cropping scripts, custom validators, or benchmark scripts (this profile already slices dense bars into crisp 1-2 bar zoomed images, and `save`/`compile` run all checks).\n"
            f"- NEVER edit or read any `.py` source files under `{PROJECT_ROOT}`, and NEVER run `ls`/`grep` to explore directories (every exact file path is inside `manifest.json`; leftover files in `agent_windows/` from other profiles are ignored automatically by `compile`).\n"
            f"- Parallel subagent rule: if pending windows `<= 4`, process directly; if `5-12`, spawn **2-3 parallel subagents** (3-4 windows each) if supported (otherwise run sequentially); if `> 12`, spawn **3-5 parallel subagents** (4-6 windows each, relay batches until done). **NEVER spawn a review-only subagent.**\n\n"
            f"[ONLY ALLOWED 4 STEPS]\n"
            f"1. **Read the concise cheat-sheet ONLY**: Read `{skill_path}` and `{read_skill_path}` (includes 4 single-line JSON templates; do NOT read the long standard spec).\n"
            f"2. **Prepare zoomed window manifest**: From `{PROJECT_ROOT}`, set `PYTHONUTF8=1` and `PYTHONPATH={PROJECT_ROOT};{_COPISTERIA_SRC}`, and run:\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare --profile precision{rd_flag}{pg_flag}`\n'
            f"   Read the generated `manifest.json` directly.\n"
            f"3. **Strict 1-window-at-a-time pipeline (view 1 window -> immediately `save` it; NEVER batch-open all images upfront and NEVER abort mid-run)**:\n"
            f"   - Skip already-saved windows. For each pending window, read ONLY its `prompt_path` (check the Per-Bar Mark Radar and high key-signature alerts), `zoom_clean_path` (PRIMARY ground truth), and `anchored_path` (colored staff-line guide). Do NOT pre-open later windows.\n"
            f"   - Critical notation rules: MusicXML `8va` (1 octave higher) MUST use `\"shift_type\":\"down\"`, `8vb` (1 octave lower) uses `\"shift_type\":\"up\"`, end hook uses `\"stop\"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues); NEVER invent an unprinted time signature (e.g. `5/4`, `6/4`) to absorb miscounted subdivisions — recount in the printed meter; for guitar/bass rhythmic slash strums with no printed fret digits, set `\"notehead\":\"slash\"` and OMIT `string`/`fret`.\n"
            f"   - Write **compact single-line JSON** (no indentation/newlines) to a unique temp file and run:\n"
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save{rd_flag} <unit_key> <window_file> <tmp_json_path>`\n'
            f"   - Inspect `needs_fix`, `octave_shift_check`, `meter_change_check`, `mark_omission_alerts`, and `echo_summary`: if any error or genuine omission is flagged, re-check `zoom_clean_path` and re-save (max 2 retries per window; NEVER ignore `needs_fix: true` on try 1 or `compile` will block). If a minor beat warning remains after retrying, **NEVER stop or abort** — keep your best transcription and proceed to the next window.\n"
            f"4. **Verify completion & compile**: Run `status` to confirm `pending_windows == 0`, then immediately run (even if 1-2 windows still carry a minor residual beat warning, `compile` auto-balances beats):\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile{rd_flag}{pg_flag}`\n'
            f"   Report beat exact rate, DTD violations, `integrity_audit`, any residual bar warnings, and exported file paths (auto-synced to http://127.0.0.1:8000 Tab 5).{reply_lang_line}"
        )

    skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-high" / "SKILL.md"
    read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill.md"
    return (
        f"Execute Step 4 High-Preset 5-Layer OMR and Step 5 MusicXML synthesis for {target_desc}. "
        f"**Follow ONLY the exact 4 steps below — ZERO improvisation or extra actions:**\n\n"
        f"[STRICTLY FORBIDDEN — DO NONE OF THESE]\n"
        f"- **BLIND-CLIENT / NO-VISION EARLY STOP**: On the very first image you open, check whether your image viewer tool actually exposes visual image pixels. If the tool returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image content — or your active model lacks native image vision — **STOP IMMEDIATELY**; do NOT guess notes from filenames or musical memory, and tell the user this desktop client cannot view score images.\n"
        f"- NEVER call `WebSearch`, `WebFetch`, or any browser/internet tool to search scores or titles (100% of notes must come from the local engraved images).\n"
        f"- NEVER write Python/PIL image-cropping scripts, custom validators, or benchmark scripts (`zoom_clean_path` is already zoomed, and `save`/`compile` run complete verification).\n"
        f"- NEVER edit or read any `.py` source files under `{PROJECT_ROOT}`, and NEVER run `ls`/`grep` to explore directories (every exact file path is inside `manifest.json`).\n"
        f"- Parallel subagent rule (Strong Model): if pending windows `<= 3`, process directly; if `4-8`, spawn **2-3 parallel subagents** (disjoint units/pages) if supported (otherwise run sequentially); if `9-20`, spawn **3-5 parallel subagents**; if `> 20`, spawn **4-6 parallel subagents**. **NEVER spawn a review-only subagent.**\n\n"
        f"[ONLY ALLOWED 4 STEPS]\n"
        f"1. **Read the spec**: Read `{skill_path}` and `{read_skill_path}` in full.\n"
        f"2. **Prepare window manifest**: From `{PROJECT_ROOT}`, set `PYTHONUTF8=1` and `PYTHONPATH={PROJECT_ROOT};{_COPISTERIA_SRC}`, and run:\n"
        f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare{rd_flag}{pg_flag}`\n'
        f"   Read the generated `manifest.json` directly.\n"
        f"3. **Strict 1-window-at-a-time pipeline (view 1 window -> immediately `save` it; NEVER batch-open all images upfront and NEVER abort mid-run)**:\n"
        f"   - For each pending window, read ONLY its `prompt_path`, `zoom_clean_path` (zoomed original engraving — PRIMARY ground truth), and `anchored_path` (5-color staff-line guide + Copista anchors). Do NOT pre-open later windows, and NEVER blindly copy Copista anchors.\n"
        f"   - Critical notation rules: MusicXML `8va` (1 octave higher) MUST use `\"shift_type\":\"down\"`, `8vb` (1 octave lower) uses `\"shift_type\":\"up\"`, end hook uses `\"stop\"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues); NEVER invent an unprinted time signature (e.g. `5/4`, `6/4`) to absorb miscounted subdivisions — recount in the printed meter; for guitar/bass rhythmic slash strums with no printed fret digits, set `\"notehead\":\"slash\"` and OMIT `string`/`fret`.\n"
        f"   - Write **compact single-line JSON** (no indentation/newlines) to a unique temp file and run:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save{rd_flag} <unit_key> <window_file> <tmp_json_path>`\n'
        f"   - Inspect `needs_fix` (and `octave_shift_check` / `meter_change_check` if present): if `true`, re-check `zoom_clean_path` and re-save (max 2 retries per window; NEVER skip retrying a `needs_fix: true` window or `compile` will block). If a minor beat warning remains after retrying, **NEVER stop or abort** — keep your best transcription and proceed to the next window.\n"
        f"4. **Verify completion & compile**: Run `status` to confirm `pending_windows == 0`, then immediately run (even if 1-2 windows still carry a minor residual beat warning, `compile` auto-balances beats):\n"
        f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile{rd_flag}{pg_flag}`\n'
        f"   Report beat exact rate, DTD violations, `integrity_audit`, any residual bar warnings, and exported file paths (auto-synced to http://127.0.0.1:8000 Tab 5).{reply_lang_line}"
    )


def cmd_init(
    pdf_path: Path,
    *,
    pages: str = "",
    enable_band: bool = False,
    profile: str = "standard",
) -> dict[str, Any]:
    """Zero-API full bootstrap for desktop Agents: Step 2 local roster -> Step 3 slicing -> Step 4a prepare."""
    import datetime
    import shutil
    import uuid
    from app.score_cropper import run_step3_cropping
    from app.score_roster import run_step2_roster

    src_pdf = Path(pdf_path).expanduser().resolve()
    if not src_pdf.is_file():
        raise FileNotFoundError(f"Score file not found: {src_pdf}")

    root = get_roster_out_root()
    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", src_pdf.stem).strip("._ ") or "score"
    out_dir = root / f"{stem}_{ts}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    if src_pdf.suffix.lower() in img_exts:
        from PIL import Image
        dst_pdf = out_dir / f"{stem}.pdf"
        with Image.open(src_pdf) as im:
            im.convert("RGB").save(str(dst_pdf), "PDF", resolution=200.0)
    else:
        dst_pdf = out_dir / src_pdf.name
        shutil.copy2(src_pdf, dst_pdf)

    roster = run_step2_roster(
        dst_pdf,
        out_dir,
        pages_spec=str(pages or "").strip(),
        local_only=True,
        enable_band_extension=bool(enable_band),
        mode="sequential",
        include_left_strip=True,
        dpi=200,
    )
    step3_layout = run_step3_cropping(roster, out_dir, skip_missing_coords=True)
    prof = "precision" if str(profile or "").strip().lower() == "precision" else "standard"
    prep = cmd_prepare(out_dir, pages=(str(pages or "").strip() or None), profile=prof)

    pages_list = roster.get("pages") or []
    s2_conflicts = sum(1 for p in pages_list if p.get("needs_human_check") and not p.get("excluded"))
    numbered_pages = [
        str(out_dir / "pages_numbered" / f"page_{int(p['page_no']):03d}_numbered.jpg")
        for p in pages_list
        if not p.get("excluded") and (out_dir / "pages_numbered" / f"page_{int(p['page_no']):03d}_numbered.jpg").is_file()
    ]
    s3_pages = step3_layout.get("pages") or []
    grid_pages = [
        str(out_dir / "step3_crops" / "pages_grid" / str(p.get("grid_file") or ""))
        for p in s3_pages
        if p.get("grid_file") and (out_dir / "step3_crops" / "pages_grid" / str(p.get("grid_file") or "")).is_file()
    ]
    s3_crit_doubts = sum(
        1
        for p in s3_pages
        for u in (p.get("units") or [])
        for d in (u.get("doubts") or [])
        if d.get("severity") == "critical"
    )
    s3_barline_suspects = sum(1 for p in s3_pages if p.get("barline_suspect"))

    return {
        "ok": True,
        "run_id": run_id,
        "run_dir": str(out_dir),
        "profile": prof,
        "step2_tracks": len(roster.get("tracks") or []),
        "step2_active_pages": sum(1 for p in pages_list if not p.get("excluded")),
        "step2_conflict_pages": s2_conflicts,
        "step3_units": int(step3_layout.get("total_units") or 0),
        "step3_critical_doubts": s3_crit_doubts,
        "step3_barline_suspects": s3_barline_suspects,
        "numbered_pages": numbered_pages,
        "grid_pages": grid_pages,
        "manifest_path": prep.get("manifest_path"),
        "total_windows": prep.get("active_windows_total", 0),
        "pending_windows": prep.get("pending_windows", 0),
    }


def _load_json_arg(raw_or_path: str) -> dict[str, Any]:
    s = str(raw_or_path or "").strip()
    if not s:
        raise ValueError("Empty JSON argument")
    p = Path(s)
    if not s.startswith("{") and p.is_file():
        return json.loads(p.read_text(encoding="utf-8-sig"))
    return json.loads(s)


def _summarize_step3_triage(out_dir: Path, layout: dict[str, Any]) -> dict[str, Any]:
    pages_out: list[dict[str, Any]] = []
    crit_n = 0
    warn_n = 0
    barline_suspect_pages: list[int] = []
    for p in (layout.get("pages") or []):
        pno = int(p.get("page_no") or 0)
        gfile = str(p.get("grid_file") or "")
        gpath = out_dir / "step3_crops" / "pages_grid" / gfile if gfile else None
        bsus = bool(p.get("barline_suspect"))
        if bsus:
            barline_suspect_pages.append(pno)
        flagged_units: list[dict[str, Any]] = []
        for u in (p.get("units") or []):
            raw_doubts = [
                d for d in (u.get("doubts") or [])
                if isinstance(d, dict) and str(d.get("severity") or "") in ("critical", "warning")
            ]
            if not raw_doubts:
                continue
            doubts: list[dict[str, Any]] = []
            for d in raw_doubts:
                if d.get("severity") == "critical":
                    crit_n += 1
                else:
                    warn_n += 1
                d_copy = dict(d)
                df = str(d_copy.get("detail_file") or "").strip()
                if df:
                    resolved_dp = ""
                    for cand_dir in (
                        out_dir / "step3_crops" / "doubts",
                        out_dir / "step3_crops" / "ghost",
                        out_dir / "step3_crops" / "details",
                        out_dir / "step3_crops",
                    ):
                        cp = cand_dir / df
                        if cp.is_file():
                            resolved_dp = str(cp)
                            break
                    d_copy["detail_image"] = resolved_dp
                doubts.append(d_copy)
            ghost_f = str(u.get("ghost_file") or "")
            ghost_p = out_dir / "step3_crops" / "ghost" / ghost_f if ghost_f else None
            flagged_units.append({
                "unit_idx": int(u.get("unit_idx") or 0),
                "unit_key": str(u.get("unit_key") or ""),
                "track_names": list(u.get("track_names") or []),
                "c_top": u.get("c_top"),
                "c_bot": u.get("c_bot"),
                "ghost_image": str(ghost_p) if ghost_p and ghost_p.is_file() else "",
                "doubts": doubts,
            })
        pages_out.append({
            "page_no": pno,
            "grid_image": str(gpath) if gpath and gpath.is_file() else "",
            "barline_suspect": bsus,
            "barline_suspect_reason": str(p.get("barline_suspect_reason") or ""),
            "units_count": len(p.get("units") or []),
            "flagged_units": flagged_units,
        })
    total_units = int(layout.get("total_units") or 0)
    if total_units <= 0:
        total_units = sum(int(pg.get("units_count") or 0) for pg in pages_out)
    return {
        "ok": True,
        "run_dir": str(out_dir),
        "total_units": total_units,
        "critical_doubts": crit_n,
        "warning_doubts": warn_n,
        "barline_suspect_pages": barline_suspect_pages,
        "needs_triage": bool(crit_n > 0 or warn_n > 0 or barline_suspect_pages),
        "pages": pages_out,
    }


def cmd_step2_prepare(
    pdf_path: Path,
    *,
    pages: str = "",
    enable_band: bool = False,
) -> dict[str, Any]:
    """Step 2a ($0): Render numbered page images, left strips, and OpenCV staff anchors for Agent AI vision."""
    import datetime
    import shutil
    import uuid
    from app.score_roster import run_step2_roster

    src_pdf = Path(pdf_path).expanduser().resolve()
    if not src_pdf.is_file():
        raise FileNotFoundError(f"Score file not found: {src_pdf}")

    root = get_roster_out_root()
    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", src_pdf.stem).strip("._ ") or "score"
    out_dir = root / f"{stem}_{ts}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    if src_pdf.suffix.lower() in img_exts:
        from PIL import Image
        dst_pdf = out_dir / f"{stem}.pdf"
        with Image.open(src_pdf) as im:
            im.convert("RGB").save(str(dst_pdf), "PDF", resolution=200.0)
    else:
        dst_pdf = out_dir / src_pdf.name
        shutil.copy2(src_pdf, dst_pdf)

    roster = run_step2_roster(
        dst_pdf,
        out_dir,
        pages_spec=str(pages or "").strip(),
        local_only=True,
        enable_band_extension=bool(enable_band),
        mode="sequential",
        include_left_strip=True,
        dpi=200,
    )
    pages_brief: list[dict[str, Any]] = []
    for p in (roster.get("pages") or []):
        pno = int(p.get("page_no") or 0)
        anchors_brief = [
            {
                "staff_id": int(a.get("staff_id") or 0),
                "system_idx": int(a.get("system_idx") or 1),
                "staff_lines": int(a.get("staff_lines") or 5),
                "staff_type": str(a.get("staff_type") or "5-line"),
                "y0": round(float(a.get("y0") or 0.0), 1),
                "y1": round(float(a.get("y1") or 0.0), 1),
            }
            for a in (p.get("local_anchors") or p.get("resolved_staves") or [])
        ]
        pages_brief.append({
            "page_no": pno,
            "excluded": bool(p.get("excluded")),
            "page_category": str(p.get("page_category") or "music"),
            "raw_image": str(p.get("raw_image") or ""),
            "numbered_image": str(p.get("numbered_image") or ""),
            "left_strip_image": str(p.get("left_strip_image") or ""),
            "anchors": anchors_brief,
        })
    active_cnt = sum(1 for x in pages_brief if not x["excluded"])
    all_non_music = active_cnt == 0
    return {
        "ok": True,
        "run_id": run_id,
        "run_dir": str(out_dir),
        "pages_count": len(pages_brief),
        "active_pages": active_cnt,
        "all_non_music": all_non_music,
        "should_stop": all_non_music,
        "stop_reason": (
            "No sheet-music pages detected (all pages screened as non-music / cover / blank). "
            "Verify 1 page image if unsure; if confirmed non-sheet-music, STOP immediately and do NOT run Steps 2b-5."
            if all_non_music else ""
        ),
        "pages": pages_brief,
    }


def cmd_step2_apply(run_dir: Path, patch_input: str) -> dict[str, Any]:
    """Step 2b ($0): Apply Agent AI vision roster assignments, verify conflicts, and rebuild global tracks."""
    from app.score_roster import (
        _rebuild_page_post_verify_issues,
        _redraw_numbered_from_resolved,
        extract_conflict_summary,
        recompute_roster_global,
        rescue_missed_staff_in_band,
        skip_roster_review_issues,
        StaffAnchor,
    )

    rj_path = run_dir / "step2_roster.json"
    if not rj_path.is_file():
        raise FileNotFoundError(f"step2_roster.json not found in {run_dir}")
    roster = json.loads(rj_path.read_text(encoding="utf-8"))
    patch = _load_json_arg(patch_input)

    meta = roster.setdefault("metadata", {})
    p_meta = patch.get("metadata") or {}
    if isinstance(p_meta, dict):
        for k in ("title", "composer", "score_mode", "score_mode_evidence"):
            if p_meta.get(k) not in (None, ""):
                meta[k] = p_meta[k]
        if "uses_key_signatures" in p_meta:
            meta["uses_key_signatures"] = bool(p_meta["uses_key_signatures"])
    score_mode = str(meta.get("score_mode") or "transposing")
    uses_key_sigs = bool(meta.get("uses_key_signatures", True))

    pages_by_no = {int(p.get("page_no") or 0): p for p in (roster.get("pages") or [])}
    for pp in (patch.get("pages") or []):
        if not isinstance(pp, dict):
            continue
        pno = int(pp.get("page_no") or 0)
        p_rec = pages_by_no.get(pno)
        if not p_rec:
            continue

        if pp.get("excluded") is True:
            p_rec["excluded"] = True
            p_rec["is_music_page"] = False
            p_rec["page_category"] = str(pp.get("page_category") or "non_music")
            p_rec["exclude_reason"] = str(pp.get("exclude_reason") or "Agent 视觉复核判定为非乐谱页")
            p_rec["resolved_staves"] = []
            p_rec["needs_human_check"] = False
            p_rec["conflict_issues"] = []
            p_rec["conflict_reasons"] = []
            _redraw_numbered_from_resolved(p_rec, run_dir)
            continue

        if pp.get("excluded") is False:
            p_rec["excluded"] = False
            p_rec["is_music_page"] = True
            p_rec["page_category"] = "music"
            p_rec["exclude_reason"] = ""

        if isinstance(pp.get("staves"), list):
            anc_by_id: dict[int, dict[str, Any]] = {}
            for a in (p_rec.get("local_anchors") or []):
                if isinstance(a, dict) and a.get("staff_id") is not None:
                    anc_by_id[int(a["staff_id"])] = a
            prev_by_id: dict[int, dict[str, Any]] = {}
            for s in (p_rec.get("resolved_staves") or []):
                if isinstance(s, dict) and s.get("staff_id") is not None:
                    prev_by_id[int(s["staff_id"])] = s

            new_resolved: list[dict[str, Any]] = []
            for st in pp["staves"]:
                if not isinstance(st, dict):
                    continue
                status = str(st.get("status") or "ok").strip()
                if status == "false_positive":
                    continue
                sid = int(st.get("staff_id") or 0)
                base = dict(prev_by_id.get(sid) or anc_by_id.get(sid) or {})
                anc = anc_by_id.get(sid) or {}
                inst = str(st.get("canonical_instrument") or base.get("canonical_instrument") or "").strip()
                players = st.get("players")
                if not isinstance(players, list) or not players:
                    players = [inst] if inst else list(base.get("players") or [])
                tk = str(st.get("transposition_key") or base.get("transposition_key") or "C").strip() or "C"
                entry = {
                    **base,
                    "staff_id": sid,
                    "system_idx": int(st.get("system_idx") or base.get("system_idx") or anc.get("system_idx") or 1),
                    "y0": anc.get("y0", base.get("y0")),
                    "y1": anc.get("y1", base.get("y1")),
                    "x0": anc.get("x0", base.get("x0")),
                    "x1": anc.get("x1", base.get("x1")),
                    "sp": anc.get("sp", base.get("sp")),
                    "source": anc.get("source", base.get("source", "find_staves")),
                    "staff_lines": int(st.get("staff_lines") or anc.get("staff_lines") or base.get("staff_lines") or 5),
                    "staff_type": str(st.get("staff_type") or anc.get("staff_type") or base.get("staff_type") or "5-line"),
                    "status": status,
                    "raw_label": str(st.get("raw_label") if st.get("raw_label") is not None else base.get("raw_label", "")),
                    "label_missing_or_clipped": bool(st.get("label_missing_or_clipped", False)),
                    "canonical_instrument": inst,
                    "players": [str(x) for x in players if str(x).strip()],
                    "transposition_key": tk,
                    "ai_transposition_key": tk,
                    "user_transposition_key": tk,
                    "grand_staff_group": st.get("grand_staff_group", None),
                    "clef": str(st.get("clef") or base.get("clef") or "G2"),
                    "key_fifths": st.get("key_fifths") if "key_fifths" in st else base.get("key_fifths", 0),
                    "all_rest": bool(st.get("all_rest", False)),
                    "divisi_note": str(st.get("divisi_note") or ""),
                    "inline_changes": list(st.get("inline_changes") or []),
                }
                new_resolved.append(entry)

            # Optional missed staves rescue via local band detector
            missed_list = pp.get("missed_staves") or []
            if missed_list and p_rec.get("raw_image") and Path(p_rec["raw_image"]).is_file():
                anc_objs = [
                    StaffAnchor(
                        staff_id=int(a.get("staff_id") or i),
                        system_idx=int(a.get("system_idx") or 1),
                        y0=float(a.get("y0") or 0.0),
                        y1=float(a.get("y1") or 0.0),
                        x0=float(a.get("x0") or 0.0),
                        x1=float(a.get("x1") or 0.0),
                        sp=float(a.get("sp") or 10.0),
                        staff_type=str(a.get("staff_type") or "5-line"),
                        source=str(a.get("source") or "find_staves"),
                        staff_lines=int(a.get("staff_lines") or 5),
                    )
                    for i, a in enumerate(p_rec.get("local_anchors") or [], 1)
                ]
                for m_st in missed_list:
                    if not isinstance(m_st, dict):
                        continue
                    pos = str(m_st.get("position") or "")
                    exp_t = str(m_st.get("staff_type") or "auto")
                    resc = rescue_missed_staff_in_band(Path(p_rec["raw_image"]), anc_objs, p_rec.get("geom_meta") or {}, pos, expected_type=exp_t)
                    if resc is None and m_st.get("y0") is not None and m_st.get("y1") is not None:
                        # Explicit blind-spot coordinate fallback (e.g. tight 4-line TAB missed by OpenCV band scan)
                        gm_meta = p_rec.get("geom_meta") or {}
                        y0_f = float(m_st["y0"])
                        y1_f = float(m_st["y1"])
                        n_ln_f = int(m_st.get("staff_lines") or (4 if exp_t == "tab" else 5))
                        sp_f = (y1_f - y0_f) / max(1, n_ln_f - 1) if y1_f > y0_f else float(gm_meta.get("med_sp") or 10.0)
                        ref_x0 = float(m_st.get("x0") if m_st.get("x0") is not None else gm_meta.get("ref_x0") or 0.0)
                        ref_x1 = float(m_st.get("x1") if m_st.get("x1") is not None else gm_meta.get("ref_x1") or 0.0)
                        if ref_x1 <= ref_x0 and new_resolved:
                            ref_x0 = float(new_resolved[0].get("x0") or 0.0)
                            ref_x1 = float(new_resolved[0].get("x1") or 0.0)
                        resc = StaffAnchor(
                            staff_id=0,
                            system_idx=int(m_st.get("system_idx") or 1),
                            y0=y0_f,
                            y1=y1_f,
                            x0=ref_x0,
                            x1=ref_x1,
                            sp=sp_f,
                            staff_type=(exp_t if exp_t != "auto" else "5-line"),
                            source="ai_blind_spot_rescue",
                            staff_lines=n_ln_f,
                        )
                    if resc is not None:
                        inst = str(m_st.get("canonical_instrument") or "").strip()
                        tk = str(m_st.get("transposition_key") or "C").strip() or "C"
                        eff_st_type = str(m_st.get("staff_type") or resc.staff_type or "5-line")
                        if eff_st_type == "auto":
                            eff_st_type = str(resc.staff_type or "5-line")
                        eff_lines = int(m_st.get("staff_lines") or getattr(resc, "staff_lines", 5) or 5)
                        new_resolved.append({
                            "staff_id": len(new_resolved) + 1,
                            "system_idx": int(m_st.get("system_idx") or resc.system_idx),
                            "y0": resc.y0, "y1": resc.y1, "x0": resc.x0, "x1": resc.x1, "sp": resc.sp,
                            "source": resc.source or "ai_band_rescue",
                            "staff_lines": eff_lines,
                            "staff_type": eff_st_type,
                            "status": "rescued_missed",
                            "raw_label": str(m_st.get("raw_label") or ""),
                            "canonical_instrument": inst,
                            "players": list(m_st.get("players") or ([inst] if inst else [])),
                            "transposition_key": tk,
                            "ai_transposition_key": tk,
                            "user_transposition_key": tk,
                            "grand_staff_group": m_st.get("grand_staff_group", None),
                            "clef": str(m_st.get("clef") or ("TAB" if eff_st_type == "tab" else "G2")),
                            "key_fifths": m_st.get("key_fifths", 0),
                            "all_rest": bool(m_st.get("all_rest", False)),
                            "divisi_note": str(m_st.get("divisi_note") or ""),
                            "inline_changes": [],
                        })

            new_resolved.sort(key=lambda x: (int(x.get("system_idx", 1)), float(x.get("y0") if x.get("y0") is not None else 999999.0)))
            for idx_new, st in enumerate(new_resolved, 1):
                st["staff_id"] = idx_new
            p_rec["resolved_staves"] = new_resolved

        _redraw_numbered_from_resolved(p_rec, run_dir)
        reasons, issues = _rebuild_page_post_verify_issues(
            pno,
            p_rec,
            run_dir,
            score_mode,
            uses_key_sigs,
            mark_verified=bool(patch.get("mark_verified", False)),
        )
        p_rec["conflict_reasons"] = reasons
        p_rec["conflict_issues"] = issues
        p_rec["needs_human_check"] = bool(reasons or issues)

    metrics_obj = roster.setdefault("metrics", {})
    apply_count = int(metrics_obj.get("agent_step2_apply_count") or 0) + 1
    metrics_obj["agent_step2_apply_count"] = apply_count

    roster = recompute_roster_global(roster, run_dir)
    csum_before = extract_conflict_summary(roster)
    auto_skipped = False
    # Hard anti-stall guard: Step 2 AI conflict verification runs AT MOST 1 pass (apply_count == 2);
    # on the 2nd pass (or if skip_remaining_conflicts is requested), any remaining conflicts are auto-skipped!
    if (int(csum_before.get("conflict_count") or 0) > 0) and (
        patch.get("skip_remaining_conflicts") or apply_count >= 2
    ):
        roster = skip_roster_review_issues(roster, run_dir, skip_all=True)
        roster.setdefault("metrics", {})["agent_step2_apply_count"] = apply_count
        roster = recompute_roster_global(roster, run_dir)
        auto_skipped = True

    csum = extract_conflict_summary(roster)
    # Band-mode-only zero-false-positive hint: when an uncovered_ink_blind_spot sits directly below a
    # 5-line Guitar/Bass staff whose track already has a paired 5-line+TAB in another system, provide
    # the exact missed_staves rescue payload so the Agent rescues the missing 4/6-line TAB instead of skipping.
    band_tab_rescue_hints: list[dict[str, Any]] = []
    if bool(roster.get("band_extension")):
        tab_paired_tracks: dict[str, int] = {}
        for p_scan in (roster.get("pages") or []):
            if p_scan.get("excluded"):
                continue
            for st_scan in (p_scan.get("resolved_staves") or []):
                if str(st_scan.get("staff_type") or "").lower() == "tab" and st_scan.get("track_id"):
                    tab_paired_tracks[str(st_scan["track_id"])] = int(st_scan.get("staff_lines") or 6)
        if tab_paired_tracks:
            for p_scan in (roster.get("pages") or []):
                if p_scan.get("excluded"):
                    continue
                st_by_id = {int(s.get("staff_id") or 0): s for s in (p_scan.get("resolved_staves") or [])}
                for ci in (p_scan.get("conflict_issues") or []):
                    if not isinstance(ci, dict) or ci.get("kind") != "uncovered_ink_blind_spot":
                        continue
                    sids = ci.get("staff_ids") or []
                    if not sids:
                        continue
                    upper_st = st_by_id.get(int(sids[0]))
                    if not upper_st:
                        continue
                    tid = str(upper_st.get("track_id") or "")
                    if tid in tab_paired_tracks and str(upper_st.get("staff_type") or "").lower() != "tab" and not upper_st.get("grand_staff_group"):
                        pno_s = int(p_scan.get("page_no") or 1)
                        sys_s = int(upper_st.get("system_idx") or 1)
                        sid_u = int(upper_st.get("staff_id") or 1)
                        grp_id = f"TAB_{pno_s}_{sys_s}_{sid_u}"
                        band_tab_rescue_hints.append({
                            "page_no": pno_s,
                            "system_idx": sys_s,
                            "upper_staff_id": sid_u,
                            "position": str(ci.get("pos_label") or ""),
                            "y0": ci.get("y0"),
                            "y1": ci.get("y1"),
                            "suggested_grand_staff_group": grp_id,
                            "suggested_missed_staff": {
                                "position": str(ci.get("pos_label") or ""),
                                "system_idx": sys_s,
                                "y0": ci.get("y0"),
                                "y1": ci.get("y1"),
                                "staff_type": "tab",
                                "staff_lines": tab_paired_tracks[tid],
                                "clef": "TAB",
                                "key_fifths": 0,
                                "raw_label": str(upper_st.get("raw_label") or ""),
                                "canonical_instrument": str(upper_st.get("canonical_instrument") or ""),
                                "players": list(upper_st.get("players") or []),
                                "grand_staff_group": grp_id,
                            },
                            "message": (
                                f"P{pno_s} Sys {sys_s}: staff #{sid_u} ({upper_st.get('canonical_instrument')}) is paired with a "
                                f"{tab_paired_tracks[tid]}-line TAB on another system and has an uncovered_ink_blind_spot right below it; "
                                f"add suggested_missed_staff via missed_staves[] and set grand_staff_group='{grp_id}' on staff #{sid_u} instead of skipping."
                            ),
                        })

    tracks_brief = [
        {
            "track_id": t.get("track_id"),
            "name": t.get("name"),
            "max_staves": t.get("max_staves"),
            "family": t.get("family"),
        }
        for t in (roster.get("tracks") or [])
    ]
    rem_conflicts = int(csum.get("conflict_count") or 0)
    active_pages_after = [
        p for p in (roster.get("pages") or [])
        if not p.get("excluded") and (p.get("resolved_staves") or [])
    ]
    all_non_music = len(active_pages_after) == 0
    return {
        "ok": True,
        "run_dir": str(run_dir),
        "apply_round": apply_count,
        "active_pages": len(active_pages_after),
        "all_non_music": all_non_music,
        "should_stop": all_non_music,
        "stop_reason": (
            "All pages are non-sheet-music or contain zero valid staves. STOP immediately and do NOT run Steps 3-5."
            if all_non_music else ""
        ),
        "tracks": tracks_brief,
        "conflict_count": rem_conflicts,
        "total_issue_count": int(csum.get("total_issue_count") or 0),
        "needs_verify": bool((not all_non_music) and rem_conflicts > 0 and apply_count < 2),
        "auto_skipped_remaining": auto_skipped,
        "proceed_to_step3": bool((not all_non_music) and (rem_conflicts == 0 or apply_count >= 2)),
        "conflicts": csum.get("conflicts") or [],
        "issue_groups": csum.get("issue_groups") or [],
        "band_tab_rescue_hints": band_tab_rescue_hints,
    }


def cmd_step3_slice(run_dir: Path) -> dict[str, Any]:
    """Step 3a ($0): Run Step 3 cropping & barline detection and report all crop doubts / barline suspects."""
    from app.score_cropper import run_step3_cropping

    rj_path = run_dir / "step2_roster.json"
    if not rj_path.is_file():
        raise FileNotFoundError(f"step2_roster.json not found in {run_dir}")
    roster = json.loads(rj_path.read_text(encoding="utf-8"))
    active_pages = [
        p for p in (roster.get("pages") or [])
        if not p.get("excluded") and (p.get("resolved_staves") or [])
    ]
    if not active_pages:
        return {
            "ok": False,
            "run_dir": str(run_dir),
            "all_non_music": True,
            "should_stop": True,
            "needs_triage": False,
            "proceed_to_step4": False,
            "stop_reason": "No sheet-music pages to slice (all pages excluded or empty). STOP immediately and inform the user.",
        }
    layout = run_step3_cropping(roster, run_dir, skip_missing_coords=True)
    return _summarize_step3_triage(run_dir, layout)


def cmd_step3_fix(run_dir: Path, patch_input: str) -> dict[str, Any]:
    """Step 3b ($0): Apply Agent AI corrections for Step 3 crop doubts / barline suspects (single-pass anti-stall)."""
    from app.score_cropper import (
        apply_step3_barline_override,
        apply_step3_unit_override,
        skip_step3_review,
    )

    patch = _load_json_arg(patch_input)
    layout_path = run_dir / "step3_page_layout.json"
    if not layout_path.is_file():
        raise FileNotFoundError(f"step3_page_layout.json not found in {run_dir}; run step3-slice first")
    layout = json.loads(layout_path.read_text(encoding="utf-8"))

    applied_unit_overrides = 0
    for uo in (patch.get("unit_overrides") or []):
        if not isinstance(uo, dict):
            continue
        layout = apply_step3_unit_override(
            run_dir,
            int(uo["page_no"]),
            int(uo["unit_idx"]),
            c_top=uo.get("c_top"),
            c_bot=uo.get("c_bot"),
            ops=uo.get("ops"),
            reset=bool(uo.get("reset", False)),
        )
        applied_unit_overrides += 1
    applied_barline_overrides = 0
    for bo in (patch.get("barline_overrides") or []):
        if not isinstance(bo, dict):
            continue
        layout = apply_step3_barline_override(
            run_dir,
            int(bo["page_no"]),
            systems_xs=bo.get("systems_xs"),
            reset=bool(bo.get("reset", False)),
            source="ai",
        )
        applied_barline_overrides += 1
    applied_skip_false_positives = 0
    for sp in (patch.get("skip_false_positives") or []):
        if not isinstance(sp, dict):
            continue
        layout = skip_step3_review(
            run_dir,
            skip_all=False,
            page_no=int(sp["page_no"]) if sp.get("page_no") is not None else None,
            unit_idx=int(sp["unit_idx"]) if sp.get("unit_idx") is not None else None,
            skip_barline_suspect=bool(sp.get("skip_barline_suspect", False)),
        )
        applied_skip_false_positives += 1

    # Hard anti-stall guard: Step 3 AI error correction runs AT MOST 1 pass.
    # If any doubts/barline suspects still remain after this single pass, auto-skip them so Step 4 starts immediately.
    pre_summary = _summarize_step3_triage(run_dir, layout)
    auto_skipped = False
    if patch.get("skip_all_remaining") or (
        pre_summary.get("needs_triage") and patch.get("auto_skip_after_fix", True) is not False
    ):
        layout = skip_step3_review(run_dir, skip_all=True, skip_barline_suspect=True)
        auto_skipped = True

    out = _summarize_step3_triage(run_dir, layout)
    out["needs_triage"] = False if auto_skipped else out["needs_triage"]
    out["auto_skipped_remaining"] = auto_skipped
    out["applied_unit_overrides"] = applied_unit_overrides
    out["applied_barline_overrides"] = applied_barline_overrides
    out["applied_skip_false_positives"] = applied_skip_false_positives
    out["applied_overrides_count"] = (
        applied_unit_overrides + applied_barline_overrides + applied_skip_false_positives
    )
    out["proceed_to_step4"] = True
    return out


def build_agent_full_pipeline_prompt(
    pdf_hint: str = "",
    pages: str = "",
    enable_band: bool = False,
    profile: str = "standard",
    lang: str | None = None,
) -> str:
    """Universal English end-to-end AI-Assisted (Steps 1->5) prompt for desktop Agents with NO external API key."""
    from app.i18n import get_lang_meta

    lmeta = get_lang_meta(lang)
    reply_lang_line = (
        f" Write your final summary report to the user in {lmeta['english_name']} ({lmeta['native_name']})."
    )
    prof = "precision" if str(profile or "").strip().lower() == "precision" else "standard"
    py_exe = PROJECT_ROOT / "runtime" / "python" / "python.exe"
    py_cmd = str(py_exe) if py_exe.is_file() else sys.executable
    raw_hint = str(pdf_hint or "").strip()
    if not raw_hint:
        pdf_arg = '"<REPLACE_WITH_FULL_PATH_TO_SCORE_PDF_OR_IMAGE>"'
    elif ("\\" in raw_hint or "/" in raw_hint) or Path(raw_hint).is_file():
        pdf_arg = f'"{raw_hint}"'
    else:
        pdf_arg = f'"<REPLACE_WITH_FULL_PATH_TO: {raw_hint}>"'
    pg_flag = f' --pages "{pages.strip()}"' if str(pages or "").strip() else ""
    band_flag = " --band" if enable_band else ""

    if prof == "precision":
        skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-precision" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        profile_label = "Weak-Model High-Precision Profile (1-2 bar zoomed windows)"
        sub_rule = (
            "if pending windows `<= 4`, process directly; if `5-12`, spawn **2-3 parallel subagents** (3-4 windows each) if supported (otherwise run sequentially); "
            "if `> 12`, spawn **3-5 parallel subagents** (4-6 windows each). **NEVER spawn a review-only subagent.**"
        )
    else:
        skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-high" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill.md"
        profile_label = "Strong-Model Standard High Profile (4-5 bar windows, High Parallelism)"
        sub_rule = (
            "if pending windows `<= 3`, process directly; if `4-8`, spawn **2-3 parallel subagents** (disjoint units/pages) if supported (otherwise run sequentially); "
            "if `9-20`, spawn **3-5 parallel subagents**; if `> 20`, spawn **4-6 parallel subagents**. **NEVER spawn a review-only subagent.**"
        )

    band_rescue_note = (
        " **Band TAB Blind-Spot Rescue**: if `band_tab_rescue_hints` is non-empty (a Guitar/Bass 4-line or 6-line TAB was missed below a 5-line staff), "
        "add its `suggested_missed_staff` inside `missed_staves[]` AND set the matching `grand_staff_group` on the upper 5-line staff instead of skipping!"
        if enable_band
        else ""
    )

    return (
        f"Run the complete **NoteLens End-to-End AI-Assisted Sheet Music Transcription Pipeline (Steps 1→5, 100% Zero External API Key — Desktop Agent Vision Mode)** "
        f"using YOUR OWN built-in multimodal vision to execute every AI decision inside the local CLI ({profile_label}).\n"
        f"**Follow ONLY the exact 5 steps below mechanically — ZERO improvisation, ZERO API calls, NEVER stall in loops:**\n\n"
        f"[STRICTLY FORBIDDEN & ANTI-STALL GUARANTEES]\n"
        f"- **ZERO API KEY**: The user has NO external LLM API configured. NEVER ask for an API key or call any external LLM endpoint; all local geometry, slicing, verification, and MusicXML synthesis run via local CLI while YOU act as the vision AI.\n"
        f"- **BLIND-CLIENT / NO-VISION EARLY STOP**: Before making ANY visual judgment in Step 2b/3/4, check the very first image returned by your image viewer tool. If the tool returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image pixels — or if your active model lacks native image vision — **STOP IMMEDIATELY**. Do NOT proceed to Step 2b/3/4/5, NEVER guess instruments, corridor decisions, or notes from filenames or musical memory, and tell the user this desktop client cannot view score images (recommend switching to a multimodal vision client or using API mode in NoteLens).\n"
        f"- **NON-SHEET-MUSIC EARLY STOP**: If the user's input file is NOT sheet music (e.g., regular photo, app/game screenshot, plain text document, table, cover/preface only, blank page, or lyrics/chords without printed music staves), **STOP IMMEDIATELY** — do NOT invent instruments, do NOT run Steps 3/4/5, and briefly tell the user what the file actually is and ask for a sheet-music PDF/image.\n"
        f"- **HARD ANTI-STALL RULE**: Step 2 AI Conflict Verification runs **AT MOST 1 PASS** (the 2nd `step2-apply` automatically skips any leftover conflicts — immediately advance to Step 3). Step 3 AI Error Correction runs **AT MOST 1 PASS** (`step3-fix` automatically skips any leftover doubts/barline suspects — immediately advance to Step 4). NEVER loop on Step 2 or Step 3.\n"
        f"- NEVER call `WebSearch`, `WebFetch`, or any internet/browser tool (100% of instruments and notes must come from the local engraved images).\n"
        f"- NEVER write custom Python/PIL cropping or validation scripts, NEVER edit or inspect `.py` source files under `{PROJECT_ROOT}`, and NEVER run `ls`/`grep` to explore directories.\n"
        f"- Step 4 parallel subagent policy: {sub_rule}\n\n"
        f"[ONLY ALLOWED 5 STEPS]\n"
        f"1. **Step 2a — Render numbered pages & local staff geometry ($0)**: If `{pdf_arg}` is a placeholder, ask the user ONLY for the local PDF/image path first. Otherwise run from `{PROJECT_ROOT}` with `PYTHONUTF8=1` and `PYTHONPATH={PROJECT_ROOT};{_COPISTERIA_SRC}`:\n"
        f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli step2-prepare {pdf_arg}{pg_flag}{band_flag}`\n'
        f"   Record `run_dir` and `pages`. **Early-stop check**: if `all_non_music` / `should_stop` is `true` (`active_pages == 0`), glance at 1 rendered image (`raw_image` or `numbered_image`) to confirm — if it is indeed NOT sheet music, **STOP IMMEDIATELY** and inform the user (do NOT continue to Steps 2b–5).\n"
        f"2. **Step 2b — Desktop Agent AI Roster + Single-Pass AI Conflict Verification**:\n"
        f"   - View `numbered_image` (and `left_strip_image` when needed) of the active pages with your built-in image viewer. **Non-music visual gate**: if ALL viewed pages are NOT sheet music (even if horizontal lines fooled local detection), **STOP IMMEDIATELY** — do NOT call `step3-slice`/`prepare`/`compile`; tell the user the file is not sheet music and exit.\n"
        f"   - Otherwise identify canonical English instrument names (e.g., `Voice`, `Piano`, `Violin`, `Bb Clarinet`), exact `grand_staff_group` for 2-staff keyboard/harp parts (set BOTH RH and LH piano staves in each system to `\"grand_staff_group\":\"piano_1\"` and `\"canonical_instrument\":\"Piano\"`), `transposition_key`, `clef`, `key_fifths`, `score_mode` (`concert`/`transposing`), and mark individual non-music pages `\"excluded\":true` or false-positive lines `\"status\":\"false_positive\"`.\n"
        f"   - Write a compact JSON file (`{{\"metadata\":{{\"title\":\"...\",\"composer\":\"...\",\"score_mode\":\"concert\",\"uses_key_signatures\":true}},\"pages\":[{{\"page_no\":1,\"staves\":[{{\"staff_id\":1,\"system_idx\":1,\"canonical_instrument\":\"Voice\",\"transposition_key\":\"C\",\"clef\":\"G2\",\"key_fifths\":0,\"grand_staff_group\":null}},...]}}]}}`) and apply it:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli step2-apply --run-dir "<run_dir>" <step2_patch.json>`\n'
        f"   - If `should_stop` / `all_non_music` is `true`, **STOP IMMEDIATELY** and inform the user.\n"
        f"   - **Single-Pass AI Verification (MAX 1 PASS)**: If `needs_verify` is `true` (`conflict_count > 0`), inspect the flagged page(s) ONCE, apply any fixes via one second `step2-apply` call (which automatically skips any residual conflicts and sets `proceed_to_step3: true`), then IMMEDIATELY move to Step 3 — NEVER run a 3rd Step 2 pass.{band_rescue_note}\n"
        f"3. **Step 3 — Slice & Single-Pass AI Error Correction (MAX 1 PASS)**:\n"
        f'   Run: `"{py_cmd}" -X utf8 -m app.agent_step4_cli step3-slice --run-dir "<run_dir>"`\n'
        f"   - **Single-Pass AI Error Correction**: If `needs_triage` is `true` (`critical_doubts > 0`, `warning_doubts > 0`, or `barline_suspect_pages` non-empty), inspect the flagged `grid_image` / `ghost_image` / `detail_image` ONCE, write a compact JSON patch (`unit_overrides` / `barline_overrides` / `skip_false_positives`), and run `step3-fix` ONCE:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli step3-fix --run-dir "<run_dir>" <step3_patch.json>`\n'
        f"   - `step3-fix` automatically skips any remaining doubts after that single pass (`proceed_to_step4: true`). IMMEDIATELY move to Step 4 — NEVER run `step3-fix` a second time.\n"
        f"4. **Step 4 — Prepare & Parallel Multi-Subagent OMR**:\n"
        f"   - Read `{skill_path}` and `{read_skill_path}` in full, then run:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare --run-dir "<run_dir>" --profile {prof}{pg_flag}`\n'
        f"   - Read `manifest_path`. Follow the Step 4 parallel subagent policy above (give each parallel subagent a disjoint slice of `manifest.json` windows, the spec paths, and the exact `save` command).\n"
        f"   - Inside EVERY worker (main or subagent), process **strictly 1 window at a time** (view `prompt_path`, `zoom_clean_path`, `anchored_path` -> write compact single-line JSON -> immediately run `save`; NEVER batch-open all images upfront and NEVER abort mid-run):\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save --run-dir "<run_dir>" <unit_key> <window_file> <tmp_json_path>`\n'
        f"   - Critical notation rules: MusicXML `8va` MUST use `\"shift_type\":\"down\"`, `8vb` uses `\"shift_type\":\"up\"`, end hook uses `\"stop\"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues); NEVER invent an unprinted time signature (e.g. `5/4`, `6/4`) to absorb miscounted subdivisions — recount in the printed meter; guitar/bass rhythmic slash strums with no printed fret digits set `\"notehead\":\"slash\"` and OMIT `string`/`fret`. If `needs_fix` flags a real issue, re-check `zoom_clean_path` and re-save (max 2 retries per window; NEVER skip retrying a `needs_fix: true` window or `compile` will block; if a minor warning remains after retrying, keep best transcription and move on).\n"
        f"5. **Step 5 — Compile & Auto-Sync into Web Software (Tab 5 Preview & Playback)**:\n"
        f"   - Run `status --run-dir \"<run_dir>\"` to confirm `pending_windows == 0`, then immediately run:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile --run-dir "<run_dir>"{pg_flag}`\n'
        f"   - `compile` automatically pushes the compiled Step 5 MusicXML into the running local web app (`http://127.0.0.1:8000` Tab 5) so the user can view the engraved score and listen immediately. Check `web_ui_sync.synced` in the JSON output and report beat exact rate, DTD violations, `integrity_audit`, Step 2/3 single-pass AI notes, `web_ui_sync` status, and exported MusicXML / Parts ZIP paths.{reply_lang_line}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal Desktop Agent Step 2-5 OMR CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Legacy quick bootstrap: local Step 2 -> Step 3 -> Step 4a prepare")
    p_init.add_argument("pdf_path", help="Local path to score PDF or image (PNG/JPG)")
    p_init.add_argument("--pages", default="", help="Optional page range filter, e.g. '1-10'")
    p_init.add_argument("--band", action="store_true", help="Enable Band/TAB/Drum-Kit extension")
    p_init.add_argument("--profile", choices=["standard", "precision"], default="standard", help="Step 4 window profile")

    p_s2p = sub.add_parser("step2-prepare", help="Step 2a ($0): render numbered pages & local staff anchors for Agent AI roster")
    p_s2p.add_argument("pdf_path", help="Local path to score PDF or image (PNG/JPG)")
    p_s2p.add_argument("--pages", default="", help="Optional page range filter, e.g. '1-10'")
    p_s2p.add_argument("--band", action="store_true", help="Enable Band/TAB/Drum-Kit extension")

    p_s2a = sub.add_parser("step2-apply", help="Step 2b ($0): apply Agent AI vision roster JSON & verify conflicts")
    p_s2a.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_s2a.add_argument("json_input", help="Path to Step 2 patch JSON file (or raw JSON string)")

    p_s3s = sub.add_parser("step3-slice", help="Step 3a ($0): run Step 3 cropping and return triage doubts / barline suspects")
    p_s3s.add_argument("--run-dir", default="", help="Run directory or run_id")

    p_s3f = sub.add_parser("step3-fix", help="Step 3b ($0): apply Agent AI corrections for Step 3 doubts / barlines")
    p_s3f.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_s3f.add_argument("json_input", help="Path to Step 3 fix JSON file (or raw JSON string)")

    p_prep = sub.add_parser("prepare", help="Run Step 4a ($0) and build agent_tasks/manifest.json")
    p_prep.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")
    p_prep.add_argument("--pages", default="", help="Optional page range filter, e.g. '1-4'")
    p_prep.add_argument("--force-4a", action="store_true", help="Force recompute Step 4a")
    p_prep.add_argument("--profile", choices=["standard", "precision"], default="standard", help="Window & prompt profile: 'standard' (4-5 bars) or 'precision' (1-2 bars for weak models)")

    p_stat = sub.add_parser("status", help="Show completed vs pending windows by page")
    p_stat.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")

    p_save = sub.add_parser("save", help="Validate and atomically save one window transcription JSON")
    p_save.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")
    p_save.add_argument("--agent", default="desktop-agent-high", help="Optional agent/model label")
    p_save.add_argument("unit_key", help="Unit key, e.g. p001_s01_u01")
    p_save.add_argument("window_file", help="Window PNG filename from manifest.json")
    p_save.add_argument("json_input", help="Path to JSON file (or raw JSON string)")

    p_comp = sub.add_parser("compile", help="Merge saved windows, run Step 4c + MusicXML + Step 5 synthesis + web UI sync")
    p_comp.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")
    p_comp.add_argument("--pages", default="", help="Optional page range filter")
    p_comp.add_argument("--agent", default="desktop-agent-high", help="Optional agent/model label")
    p_comp.add_argument(
        "--no-normalize-playback-terms",
        action="store_true",
        help="Disable 5-language playback-term normalization into playable MusicXML notations",
    )
    p_comp.add_argument(
        "--allow-unfixed",
        action="store_true",
        help="Allow compile even when a window still has save_needs_fix=true on its 1st save attempt",
    )

    p_prompt = sub.add_parser("prompt", help="Print the ready-to-paste universal desktop Agent handoff prompt")
    p_prompt.add_argument("--run-dir", default="", help="Optional run directory or run_id")
    p_prompt.add_argument("--pages", default="", help="Optional page range filter")
    p_prompt.add_argument("--profile", choices=["standard", "precision"], default="standard", help="Prompt profile: 'standard' or 'precision' (weak-model high-precision)")

    args = parser.parse_args()
    if args.cmd == "init":
        res = cmd_init(
            Path(args.pdf_path),
            pages=args.pages,
            enable_band=bool(args.band),
            profile=args.profile,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "step2-prepare":
        res = cmd_step2_prepare(
            Path(args.pdf_path),
            pages=args.pages,
            enable_band=bool(args.band),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "prompt":
        rd = resolve_run_dir(args.run_dir) if args.run_dir else None
        print(build_agent_handoff_prompt(rd, pages=args.pages, profile=args.profile))
        return

    need_s3 = args.cmd not in ("step2-apply", "step3-slice")
    rd = resolve_run_dir(args.run_dir, require_step3=need_s3)
    if args.cmd == "step2-apply":
        res = cmd_step2_apply(rd, args.json_input)
    elif args.cmd == "step3-slice":
        res = cmd_step3_slice(rd)
    elif args.cmd == "step3-fix":
        res = cmd_step3_fix(rd, args.json_input)
    elif args.cmd == "prepare":
        res = cmd_prepare(rd, pages=args.pages or None, force_4a=bool(args.force_4a), profile=args.profile)
    elif args.cmd == "status":
        res = cmd_status(rd)
    elif args.cmd == "save":
        res = cmd_save(rd, args.unit_key, args.window_file, args.json_input, agent_label=args.agent)
    elif args.cmd == "compile":
        res = cmd_compile(
            rd,
            pages=args.pages or None,
            agent_label=args.agent,
            normalize_playback_terms=not bool(args.no_normalize_playback_terms),
            allow_unfixed=bool(args.allow_unfixed),
        )
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
