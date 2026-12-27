"""Step 4c deterministic music-theory, barline-physics, and span-isolation verifier (zero API cost)."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

import numpy as np
from PIL import Image

from app.step4_omr.schema import (
    GM_DRUM_KIT_MAP,
    Step4UnitJob,
    _DRUM_ALIAS_MAP,
    default_tab_tuning,
    event_quarters,
    parse_pitch,
    parse_time_sig,
    parse_tremolo,
    pitch_to_midi,
    tab_string_fret_to_midi,
)

SECTION_HEADER_RE = re.compile(
    r"\b(var\.?\s*\d+|variation|finale|coda|mov|part|no\.?\s*\d+|theme|thema|trio|scherzo|menuet|minuet|adagio|allegro|presto|andante|largo|lento)\b",
    re.IGNORECASE,
)


def _doubt_overlapping_measures(job: Step4UnitJob) -> dict[int, list[dict[str, Any]]]:
    """Map genuinely unresolved critical Step 3 corridor doubts to overlapping global_m.
    Minor or user_skipped doubts (such as left-edge orchestral system bracket lines) do not trigger standalone Ghost."""
    out: dict[int, list[dict[str, Any]]] = {}
    if not job.doubts or not job.measure_boxes:
        return out
    roi_x0 = float(job.roi_bbox_px[0]) if len(job.roi_bbox_px) >= 4 else float(job.clean_bbox_px[0])
    for d in job.doubts:
        status = str(d.get("ai_status") or "")
        sev = str(d.get("severity") or "")
        if status != "pending" or sev == "minor":
            continue
        bbox = d.get("bbox_roi")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        dx0 = roi_x0 + float(bbox[0])
        dx1 = roi_x0 + float(bbox[2])
        for mi, (mx0, mx1) in enumerate(job.measure_boxes):
            if dx1 >= mx0 - 6.0 and dx0 <= mx1 + 6.0:
                gm = job.global_m_start + mi
                out.setdefault(gm, []).append(d)
    return out


def _extract_event_string_fret(ev: dict[str, Any]) -> tuple[int | None, int | None]:
    s_val = ev.get("string")
    f_val = ev.get("fret")
    if s_val is None or f_val is None:
        for t in ev.get("technical") or []:
            if isinstance(t, dict):
                tk = str(t.get("type") or "").strip().lower()
                if tk == "string" and s_val is None and t.get("text") is not None:
                    s_val = t.get("text")
                elif tk == "fret" and f_val is None and t.get("text") is not None:
                    f_val = t.get("text")
    try:
        si = int(s_val) if s_val is not None else None
    except (TypeError, ValueError):
        si = None
    try:
        fi = int(f_val) if f_val is not None else None
    except (TypeError, ValueError):
        fi = None
    return si, fi


def _is_dead_or_ghost_notehead(ev: dict[str, Any]) -> bool:
    nh = ev.get("notehead")
    if isinstance(nh, str) and nh.strip().lower() in ("x", "cross", "slash", "none"):
        return True
    if isinstance(nh, dict) and str(nh.get("shape") or nh.get("value") or "").strip().lower() in ("x", "cross", "slash", "none"):
        return True
    for bt in ev.get("band_techniques") or []:
        if isinstance(bt, str) and bt.strip().lower() in ("dead", "dead-note", "brushing", "ghost-x", "mute-x", "ブラッシング"):
            return True
    return False


def _event_bend_semitones(ev: dict[str, Any]) -> int:
    """Return integer semitone bend offset (+1/+2) if the event has a bend technique, else 0."""
    from app.music_techniques import normalize_band_note_technique

    for t in ev.get("technical") or []:
        if isinstance(t, dict) and str(t.get("type") or "").strip().lower() == "bend":
            try:
                return int(round(float(t.get("bend_alter") if t.get("bend_alter") is not None else 2.0)))
            except (TypeError, ValueError):
                return 2
    for bt in ev.get("band_techniques") or []:
        for op in normalize_band_note_technique(bt):
            if op.get("kind") == "bend":
                try:
                    return int(round(float(op.get("bend_alter") if op.get("bend_alter") is not None else 2.0)))
                except (TypeError, ValueError):
                    return 2
    return 0


def verify_measure(
    m_obj: dict[str, Any],
    *,
    active_ts_str: str | None,
    n_staves: int,
    is_unpitched: bool,
    barline_trust: str,
    unit_trust: str,
    pending_doubts: list[dict[str, Any]] | None = None,
    is_first_measure_of_piece: bool = False,
    is_drum_kit: bool = False,
    is_tab_pair: bool = False,
    tab_lines: int = 0,
    part_name: str = "",
    strict_tab_octave: bool = False,
) -> dict[str, Any]:
    """Run deterministic arithmetic & notation checks on a single measure."""
    from app.music_techniques import parse_chord_symbol

    issues: list[dict[str, Any]] = []
    voice_beats: list[dict[str, Any]] = []

    eff_tab_lines = int(tab_lines or 0)
    if eff_tab_lines <= 0 and is_tab_pair:
        eff_tab_lines = 4 if "bass" in (part_name or "").lower() else 6
    tab_tuning = default_tab_tuning(eff_tab_lines, part_name) if eff_tab_lines > 0 else None
    _pname_low = str(part_name or "").lower()
    _is_oct_down_tab = (
        any(k in _pname_low for k in ("guitar", "bass", "吉他", "贝斯", "贝司"))
        and not any(k in _pname_low for k in ("ukulele", "banjo", "mandolin", "尤克里里", "班卓", "曼陀林"))
    )

    unmeasured = bool(m_obj.get("unmeasured"))
    ts_str = str(m_obj.get("time_sig") or active_ts_str or "").strip() or None
    ts_parsed = parse_time_sig(ts_str) if ts_str else None
    expected_q = ts_parsed[2] if ts_parsed else None

    # Validate measure-level chord symbols (<harmony>)
    for h_idx, h_item in enumerate(m_obj.get("harmonies") or []):
        raw_c = h_item if isinstance(h_item, str) else (
            str(h_item.get("chord") or h_item.get("text") or "") if isinstance(h_item, dict) and not (h_item.get("root_step") and h_item.get("kind")) else None
        )
        if raw_c is not None and raw_c.strip():
            if parse_chord_symbol(raw_c) is None:
                issues.append({
                    "code": "invalid_chord_symbol",
                    "severity": "soft",
                    "harmony_idx": h_idx,
                    "message": f"和弦标记无法解析为标准 MusicXML harmony: {raw_c!r}",
                })

    voices = m_obj.get("voices") or []
    if not voices:
        issues.append({
            "code": "empty_measure",
            "severity": "hard",
            "message": "小节内缺少任何声部事件",
        })

    # Pre-compute per-voice actual quarters so pickup_anacrusis requires ALL voices in M1 to be short
    voice_actuals: list[tuple[dict[str, Any], Fraction, bool]] = []
    for v in voices:
        evs = v.get("events") or []
        is_whole_rest = len(evs) == 1 and str(evs[0].get("kind") or "").lower() == "measure_rest"
        if is_whole_rest:
            aq = expected_q if expected_q is not None else Fraction(4, 1)
        else:
            aq = sum((event_quarters(e) for e in evs), Fraction(0, 1))
        voice_actuals.append((v, aq, is_whole_rest))

    all_voices_are_pickup = (
        is_first_measure_of_piece
        and not unmeasured
        and expected_q is not None
        and len(voice_actuals) > 0
        and all(Fraction(0, 1) < aq < expected_q for _, aq, _ in voice_actuals)
    )

    covered_staves: set[int] = set()
    # Track per-beat sounding/written MIDI on Staff 1 vs TAB Staff 2 for paired 5-line + TAB math cross-check
    staff1_midis_by_off: dict[Fraction, set[int]] = {}
    tab_entries_by_off: dict[Fraction, list[tuple[int, int, int, int, int, int]]] = {}  # off -> [(vid, ei, string, fret, tab_midi, bend_semi)]

    for v, actual_q, _ in voice_actuals:
        vid = int(v.get("voice") or 1)
        d_staff = int(v.get("default_staff") or 1)
        covered_staves.add(d_staff)
        evs = v.get("events") or []

        exact = None if unmeasured or expected_q is None else True
        if not unmeasured and expected_q is not None:
            if actual_q != expected_q:
                if all_voices_are_pickup:
                    issues.append({
                        "code": "pickup_anacrusis",
                        "severity": "info",
                        "voice": vid,
                        "message": f"第 1 小节弱起（实际 {float(actual_q):.3g} 拍 / 拍号 {ts_str}）",
                    })
                else:
                    exact = False
                    diff_q = actual_q - expected_q
                    if abs(actual_q - 2 * expected_q) <= Fraction(1, 8):
                        code = "suspected_missed_barline"
                        msg = (
                            f"声部 {vid} 时值 {float(actual_q):.3g} 拍 ≈ 2 倍拍号({ts_str}={float(expected_q):.3g} 拍)，"
                            f"疑似漏切小节线或拍号未切回 4/4（barline_trust={barline_trust}）"
                        )
                    elif diff_q > 0:
                        code = "beat_overfull"
                        msg = (
                            f"声部 {vid} 超拍：实际 {float(actual_q):.4g} 四分拍，"
                            f"拍号 {ts_str} 应为 {float(expected_q):.4g} 四分拍（多出 {float(diff_q):.4g}）"
                        )
                    else:
                        code = "beat_underfull"
                        msg = (
                            f"声部 {vid} 欠拍：实际 {float(actual_q):.4g} 四分拍，"
                            f"拍号 {ts_str} 应为 {float(expected_q):.4g} 四分拍（缺少 {float(-diff_q):.4g}）"
                        )
                    issues.append({
                        "code": code,
                        "severity": "hard",
                        "voice": vid,
                        "actual_quarters": str(actual_q),
                        "expected_quarters": str(expected_q),
                        "diff_quarters": str(diff_q),
                        "message": msg,
                    })

        voice_beats.append({
            "voice": vid,
            "default_staff": d_staff,
            "actual_quarters": str(actual_q),
            "actual_float": round(float(actual_q), 4),
            "expected_quarters": str(expected_q) if expected_q is not None else None,
            "expected_float": round(float(expected_q), 4) if expected_q is not None else None,
            "exact": exact,
        })

        open_tups: set[int] = set()
        open_trem_idx: int | None = None
        cursor_q = Fraction(0, 1)
        prev_onset_q = Fraction(0, 1)
        active_tie_bend: dict[tuple[int, int], int] = {}  # (string, fret) -> bend_semi carried across ties
        for ei, ev in enumerate(evs):
            ev_staff = int(ev.get("staff") or d_staff)
            if ev.get("staff"):
                covered_staves.add(ev_staff)
            kind = str(ev.get("kind") or "note").lower()
            is_chord_ev = bool(ev.get("chord"))
            onset_q = prev_onset_q if is_chord_ev else cursor_q

            if not is_chord_ev and not ev.get("grace"):
                _, ev_trem_type = parse_tremolo(ev)
                if ev_trem_type == "start":
                    if open_trem_idx is not None:
                        issues.append({
                            "code": "unpaired_tremolo",
                            "severity": "hard",
                            "voice": vid,
                            "event_idx": open_trem_idx,
                            "message": f"声部 {vid} 第 {open_trem_idx + 1} 音的双音震音 tremolo_type='start' 未紧接 'stop' 闭合",
                        })
                    open_trem_idx = ei
                elif ev_trem_type == "stop":
                    if open_trem_idx is None:
                        issues.append({
                            "code": "unpaired_tremolo",
                            "severity": "hard",
                            "voice": vid,
                            "event_idx": ei,
                            "message": f"声部 {vid} 第 {ei + 1} 音出现孤立的 tremolo_type='stop'（缺少前置 'start'）",
                        })
                    else:
                        open_trem_idx = None
                elif open_trem_idx is not None:
                    issues.append({
                        "code": "unpaired_tremolo",
                        "severity": "hard",
                        "voice": vid,
                        "event_idx": open_trem_idx,
                        "message": f"声部 {vid} 第 {open_trem_idx + 1} 音的双音震音 tremolo_type='start' 之后不是 'stop' 闭合音",
                    })
                    open_trem_idx = None

            # Event-level chord symbol validation
            ev_chord = ev.get("harmony") or ev.get("chord_symbol")
            if isinstance(ev_chord, str) and ev_chord.strip():
                if parse_chord_symbol(ev_chord) is None:
                    issues.append({
                        "code": "invalid_chord_symbol",
                        "severity": "soft",
                        "voice": vid,
                        "event_idx": ei,
                        "message": f"声部 {vid} 第 {ei + 1} 音和弦标记无法解析: {ev_chord!r}",
                    })

            if kind == "note":
                ev_is_drum = is_drum_kit or bool(ev.get("drum_piece"))
                if ev_is_drum:
                    dp = ev.get("drum_piece")
                    if dp is not None and str(dp).strip():
                        dk_sp = re.sub(r"[\s\-_]+", " ", str(dp).strip().lower()).strip()
                        dk_us = dk_sp.replace(" ", "_")
                        if dk_us not in GM_DRUM_KIT_MAP and dk_sp not in _DRUM_ALIAS_MAP:
                            issues.append({
                                "code": "unknown_drum_piece",
                                "severity": "soft",
                                "voice": vid,
                                "event_idx": ei,
                                "message": f"鼓声部 {vid} 第 {ei + 1} 音鼓件名称未命中标准 GM 映射: {dp!r}",
                            })
                elif not is_unpitched and not ev.get("unpitched"):
                    p_str = ev.get("pitch")
                    note_midi: int | None = None
                    try:
                        parse_pitch(str(p_str or ""))
                        note_midi = pitch_to_midi(str(p_str))
                    except ValueError:
                        issues.append({
                            "code": "invalid_pitch",
                            "severity": "hard",
                            "voice": vid,
                            "event_idx": ei,
                            "message": f"声部 {vid} 第 {ei + 1} 音音高格式非法: {p_str!r}",
                        })

                    if is_tab_pair and ev_staff == 1 and note_midi is not None and not _is_dead_or_ghost_notehead(ev):
                        staff1_midis_by_off.setdefault(onset_q, set()).add(note_midi)

                    # TAB (string, fret) validation & mathematical pitch cross-check
                    s_num, f_num = _extract_event_string_fret(ev)
                    if s_num is not None or f_num is not None:
                        chk_lines = eff_tab_lines if eff_tab_lines > 0 else (4 if "bass" in (part_name or "").lower() else 6)
                        chk_tuning = tab_tuning or default_tab_tuning(chk_lines, part_name)
                        is_dead_ev = _is_dead_or_ghost_notehead(ev)
                        if is_dead_ev and s_num is not None and (1 <= s_num <= chk_lines) and f_num is None:
                            pass  # Dead-note 'X' on a valid TAB string has no fret integer
                        elif s_num is None or f_num is None or not (1 <= s_num <= chk_lines) or not (0 <= f_num <= 24):
                            issues.append({
                                "code": "invalid_tab_position",
                                "severity": "hard",
                                "voice": vid,
                                "event_idx": ei,
                                "message": f"声部 {vid} 第 {ei + 1} 音 TAB 弦/品越界: string={s_num}, fret={f_num} (总弦数={chk_lines})",
                            })
                        elif not is_dead_ev:
                            t_midi = tab_string_fret_to_midi(s_num, f_num, chk_tuning)
                            ev_bend = _event_bend_semitones(ev)
                            ties_l = [str(x).lower() for x in (ev.get("ties") or [])]
                            if ev_bend == 0 and "stop" in ties_l:
                                ev_bend = active_tie_bend.get((s_num, f_num), 0)
                            if "start" in ties_l and ev_bend > 0:
                                active_tie_bend[(s_num, f_num)] = ev_bend
                            elif "stop" in ties_l and "start" not in ties_l:
                                active_tie_bend.pop((s_num, f_num), None)
                            if t_midi is not None:
                                if is_tab_pair and ev_staff == 2 and not ev.get("grace"):
                                    tab_entries_by_off.setdefault(onset_q, []).append((vid, ei, s_num, f_num, t_midi, ev_bend))
                                if strict_tab_octave and _is_oct_down_tab:
                                    valid_midis = {t_midi}
                                    if ev_bend > 0:
                                        valid_midis.add(t_midi + ev_bend)
                                else:
                                    valid_midis = {t_midi, t_midi + 12}
                                    if ev_bend > 0:
                                        valid_midis.update({t_midi + ev_bend, t_midi + ev_bend + 12})
                                if note_midi is not None and note_midi not in valid_midis:
                                    _oct_hint = (
                                        "（吉他/贝斯 S2 的 pitch 须填比 S1 低 1 个八度的实音，例如 S1=G4 时 S2=G3）"
                                        if (strict_tab_octave and _is_oct_down_tab and note_midi == t_midi + 12)
                                        else ""
                                    )
                                    issues.append({
                                        "code": "tab_pitch_mismatch",
                                        "severity": "hard",
                                        "voice": vid,
                                        "event_idx": ei,
                                        "string": s_num,
                                        "fret": f_num,
                                        "pitch": p_str,
                                        "expected_midi": t_midi,
                                        "actual_midi": note_midi,
                                        "message": (
                                            f"声部 {vid} 第 {ei + 1} 音 TAB({s_num}弦{f_num}品 -> 实音 MIDI {t_midi})"
                                            f" 与音高 {p_str}(MIDI {note_midi}) 数学不匹配{_oct_hint}"
                                        ),
                                    })

            if not is_chord_ev and not ev.get("grace"):
                prev_onset_q = cursor_q
                cursor_q += event_quarters(ev)

            tup = ev.get("tuplet")
            if isinstance(tup, dict):
                tnum = int(tup.get("number") or 1)
                act = tup.get("action")
                if act == "start":
                    open_tups.add(tnum)
                elif act == "stop":
                    open_tups.discard(tnum)
        if open_trem_idx is not None:
            issues.append({
                "code": "unpaired_tremolo",
                "severity": "hard",
                "voice": vid,
                "event_idx": open_trem_idx,
                "message": f"声部 {vid} 第 {open_trem_idx + 1} 音的双音震音 tremolo_type='start' 在小节结束前缺少 'stop' 闭合",
            })
        for unclosed_t in sorted(open_tups):
            issues.append({
                "code": "unclosed_tuplet",
                "severity": "soft",
                "voice": vid,
                "message": f"声部 {vid} 连音括号 #{unclosed_t} 缺少 stop 闭合",
            })

    # Cross-staff mathematical verification for paired 5-line (Staff 1) + TAB (Staff 2)
    if is_tab_pair and staff1_midis_by_off and tab_entries_by_off:
        for off_q, t_list in sorted(tab_entries_by_off.items()):
            s1_midis = staff1_midis_by_off.get(off_q)
            if not s1_midis:
                continue
            for vid, ei, s_num, f_num, t_midi, ev_bend in t_list:
                if strict_tab_octave and _is_oct_down_tab:
                    cand_midis = {t_midi + 12}
                    if ev_bend > 0:
                        cand_midis.add(t_midi + ev_bend + 12)
                else:
                    cand_midis = {t_midi, t_midi + 12}
                    if ev_bend > 0:
                        cand_midis.update({t_midi + ev_bend, t_midi + ev_bend + 12})
                if not (cand_midis & s1_midis):
                    _oct_high_tip = (
                        f"（你写的 {s_num}弦{f_num}品 偏高了 1 个八度！吉他/贝斯 S1 记谱比 S2 实音高 1 个八度，请改用低 1 个八度把位并对照图上实际印刷品格数字）"
                        if (strict_tab_octave and _is_oct_down_tab and t_midi in s1_midis)
                        else ""
                    )
                    issues.append({
                        "code": "tab_pair_pitch_mismatch",
                        "severity": "hard",
                        "voice": vid,
                        "event_idx": ei,
                        "offset_quarters": str(off_q),
                        "string": s_num,
                        "fret": f_num,
                        "expected_midi": t_midi,
                        "staff1_midis": sorted(s1_midis),
                        "message": (
                            f"第 {float(off_q) + 1.0:.3g} 拍 TAB({s_num}弦{f_num}品 -> 实音 MIDI {t_midi}) "
                            f"与五线谱(Staff 1 记谱 MIDI {sorted(s1_midis)}) 音高数学冲突{_oct_high_tip}"
                        ),
                    })

    if n_staves > 1:
        for k in range(1, n_staves + 1):
            if k not in covered_staves:
                issues.append({
                    "code": "missing_staff_voice",
                    "severity": "hard",
                    "staff": k,
                    "message": f"大谱表第 {k} 谱表在本小节缺少声部内容",
                })

    if m_obj.get("vlm_notes") == "MISSING_FROM_VLM_FALLBACK_REST":
        issues.append({
            "code": "missing_from_vlm",
            "severity": "hard",
            "message": "4b 视觉模型漏输出该小节，已临时补全休止符",
        })

    for d in pending_doubts or []:
        issues.append({
            "code": "step3_pending_doubt",
            "severity": "doubt",
            "corridor": d.get("corridor"),
            "bbox_roi": d.get("bbox_roi"),
            "message": f"第 3 步{d.get('corridor') or ''}走廊未决疑点（{d.get('ai_confidence') or d.get('ai_status')}），需回看 Ghost 图裁决",
        })

    hard_cnt = sum(1 for it in issues if it["severity"] == "hard")
    doubt_cnt = sum(1 for it in issues if it["severity"] == "doubt")
    soft_cnt = sum(1 for it in issues if it["severity"] == "soft")

    return {
        "status": "ok" if (hard_cnt == 0 and doubt_cnt == 0 and soft_cnt == 0) else ("warning" if hard_cnt > 0 or doubt_cnt > 0 else "ok"),
        "hard_errors": hard_cnt,
        "doubt_triggers": doubt_cnt,
        "soft_warnings": soft_cnt,
        "needs_ghost_review": (hard_cnt > 0 or doubt_cnt > 0),
        "beat_check": ("free" if unmeasured else "unknown" if expected_q is None else
                       "pickup" if all_voices_are_pickup else "exact" if voice_beats and all(v["exact"] for v in voice_beats) else "mismatch"),
        "time_sig_checked": ts_str,
        "voice_beats": voice_beats,
        "issues": issues,
    }


def measure_error_score(ver: dict[str, Any]) -> tuple[int, float, int]:
    """Lower is strictly better: (hard_errors, total_abs_beat_diff, soft_warnings)."""
    beat_diff = 0.0
    for vb in ver.get("voice_beats") or []:
        if not vb.get("exact") and vb.get("actual_float") is not None and vb.get("expected_float") is not None:
            beat_diff += abs(float(vb["actual_float"]) - float(vb["expected_float"]))
    return (int(ver.get("hard_errors") or 0), round(beat_diff, 4), int(ver.get("soft_warnings") or 0))


def _inspect_barline_pixels(
    gray: np.ndarray,
    x_clean: float,
    y0_clean: float,
    y1_clean: float,
    sp: float,
) -> dict[str, Any]:
    """Measure physical vertical barline strokes and repeat-dot ink on clean_path (0 API cost)."""
    h, w = gray.shape
    yi0 = max(0, int(round(y0_clean + 0.15 * sp)))
    yi1 = min(h, int(round(y1_clean - 0.15 * sp)))
    if yi1 <= yi0 + 6 or sp <= 2.0:
        return {"n_strokes": 1, "max_stroke_w": 2, "total_stroke_w": 2, "has_left_dots": True, "has_right_dots": True}

    win = max(6, int(round(1.6 * sp)))
    xi0 = max(0, int(round(x_clean)) - win)
    xi1 = min(w, int(round(x_clean)) + win + 1)
    if xi1 <= xi0 + 2:
        return {"n_strokes": 1, "max_stroke_w": 2, "total_stroke_w": 2, "has_left_dots": True, "has_right_dots": True}

    patch = gray[yi0:yi1, xi0:xi1] < 175
    col_cov = patch.mean(axis=0)
    is_bar_col = col_cov >= 0.68

    # Group contiguous vertical stroke runs
    runs: list[tuple[int, int]] = []
    in_run = False
    r0 = 0
    for idx, flag in enumerate(is_bar_col):
        if flag and not in_run:
            r0 = idx
            in_run = True
        elif not flag and in_run:
            runs.append((r0, idx - 1))
            in_run = False
    if in_run:
        runs.append((r0, len(is_bar_col) - 1))

    # Filter out tiny 1px speckles far from center if main stroke exists
    if not runs:
        return {"n_strokes": 1, "max_stroke_w": 2, "total_stroke_w": 2, "has_left_dots": False, "has_right_dots": False}

    widths = [b - a + 1 for a, b in runs]
    leftmost = xi0 + runs[0][0]
    rightmost = xi0 + runs[-1][1]

    # Check repeat dots in staff space 2 (y0 + 1.2..1.8*sp) and space 3 (y0 + 2.2..2.8*sp)
    def _has_dots_on_side(side: str) -> bool:
        if side == "left":
            dx0 = max(0, leftmost - int(round(1.35 * sp)))
            dx1 = max(dx0, leftmost - max(2, int(round(0.22 * sp))))
        else:
            dx0 = min(w, rightmost + max(2, int(round(0.22 * sp))))
            dx1 = min(w, rightmost + int(round(1.35 * sp)))
        if dx1 <= dx0 + 1:
            return False
        s2_y0 = max(0, int(round(y0_clean + 1.18 * sp)))
        s2_y1 = min(h, int(round(y0_clean + 1.82 * sp)))
        s3_y0 = max(0, int(round(y0_clean + 2.18 * sp)))
        s3_y1 = min(h, int(round(y0_clean + 2.82 * sp)))
        if s2_y1 <= s2_y0 or s3_y1 <= s3_y0:
            return False
        ink_s2 = int((gray[s2_y0:s2_y1, dx0:dx1] < 175).sum())
        ink_s3 = int((gray[s3_y0:s3_y1, dx0:dx1] < 175).sum())
        # Both middle spaces must contain compact dot ink (not pure white paper)
        return ink_s2 >= 2 and ink_s3 >= 2

    return {
        "n_strokes": len(runs),
        "max_stroke_w": max(widths),
        "total_stroke_w": sum(widths),
        "has_left_dots": _has_dots_on_side("left"),
        "has_right_dots": _has_dots_on_side("right"),
    }


def _has_section_header(m_obj: dict[str, Any] | None) -> bool:
    if not isinstance(m_obj, dict):
        return False
    for hd in m_obj.get("header_directions") or []:
        if isinstance(hd, dict):
            txt = str(hd.get("text") or "")
            if SECTION_HEADER_RE.search(txt):
                return True
    return False


def verify_and_sanitize_barlines(
    jobs: list[Step4UnitJob],
    verified_units: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Physical pixel + music-theory double guard against false final barlines, double bars, and phantom repeats."""
    job_by_key = {j.unit_key: j for j in jobs}
    adjustments: list[dict[str, Any]] = []

    # Build flat ordered measure list per track to inspect next-measure section headers
    flat_ms: list[tuple[Step4UnitJob, dict[str, Any]]] = []
    for u in verified_units:
        job = job_by_key.get(str(u.get("unit_key") or ""))
        if not job:
            continue
        for m in u.get("measures") or []:
            flat_ms.append((job, m))

    max_gm_overall = max((int(m.get("global_m") or 0) for _, m in flat_ms), default=0)
    gray_cache: dict[str, np.ndarray] = {}

    for idx, (job, m) in enumerate(flat_ms):
        if job.is_unpitched or not job.staves or not job.clean_path.exists():
            continue
        cp_str = str(job.clean_path)
        if cp_str not in gray_cache:
            gray_cache[cp_str] = np.asarray(Image.open(job.clean_path).convert("L"))
        gray = gray_cache[cp_str]

        bi = max(0, min(len(job.measure_boxes) - 1, int(m.get("bar_in_system") or 1) - 1))
        mx0_p, mx1_p = job.measure_boxes[bi]
        x_left_c = mx0_p - float(job.clean_bbox_px[0])
        x_right_c = mx1_p - float(job.clean_bbox_px[0])
        st0 = job.staves[0]
        y0_c = st0.y0 - float(job.clean_bbox_px[1])
        y1_c = st0.y1 - float(job.clean_bbox_px[1])
        sp = max(4.0, st0.sp)
        gm = int(m.get("global_m") or 0)
        is_last_overall = (idx == len(flat_ms) - 1) or (max_gm_overall > 0 and gm == max_gm_overall)
        next_m = flat_ms[idx + 1][1] if idx + 1 < len(flat_ms) else None
        next_is_new_section = _has_section_header(next_m)

        # ---- Check LEFT barline (phantom forward repeat ||:) ----
        lb = m.get("left_barline")
        if isinstance(lb, dict) and str(lb.get("repeat") or "").lower() == "forward":
            pix = _inspect_barline_pixels(gray, x_left_c, y0_c, y1_c, sp)
            if not pix["has_right_dots"]:
                adjustments.append({"global_m": gm, "side": "left", "action": "stripped_phantom_forward_repeat", "pix": pix})
                lb_new = dict(lb)
                lb_new.pop("repeat", None)
                if lb_new.get("bar_style") in ("heavy-light", "light-heavy") and not lb_new.get("ending"):
                    m["left_barline"] = None
                else:
                    m["left_barline"] = lb_new

        # ---- Check RIGHT barline (phantom light-heavy / light-light / backward repeat) ----
        rb = m.get("right_barline")
        if rb and rb != "regular":
            rb_dict = {"bar_style": rb} if isinstance(rb, str) else (dict(rb) if isinstance(rb, dict) else {})
            bs = str(rb_dict.get("bar_style") or rb_dict.get("style") or "").lower()
            rep = str(rb_dict.get("repeat") or "").lower()

            if bs in ("light-heavy", "heavy-light", "light-light") or rep == "backward":
                pix = _inspect_barline_pixels(gray, x_right_c, y0_c, y1_c, sp)
                is_single_thin_stroke = (pix["n_strokes"] <= 1 and pix["max_stroke_w"] < max(5, int(round(0.55 * sp))))

                # 1. Strip phantom backward repeat if no dots on left OR single thin line
                if rep == "backward" and (not pix["has_left_dots"] or is_single_thin_stroke):
                    adjustments.append({"global_m": gm, "side": "right", "action": "stripped_phantom_backward_repeat", "pix": pix})
                    rb_dict.pop("repeat", None)
                    rep = ""

                # 2. Strip phantom double/final barline if pixels clearly show 1 thin line
                if not rep and bs in ("light-heavy", "heavy-light", "light-light"):
                    if is_single_thin_stroke:
                        adjustments.append({"global_m": gm, "side": "right", "action": f"downgraded_single_stroke_{bs}", "pix": pix})
                        rb_dict["bar_style"] = "regular"
                    elif bs == "light-heavy" and not (is_last_overall or next_is_new_section):
                        # Pure final barline (no repeat) in middle of a continuous movement/variation is illegal!
                        adjustments.append({"global_m": gm, "side": "right", "action": "downgraded_mid_section_final_barline", "pix": pix})
                        rb_dict["bar_style"] = "regular"

                if rb_dict.get("bar_style") == "regular" and not rb_dict.get("repeat") and not rb_dict.get("ending"):
                    m["right_barline"] = "regular"
                else:
                    m["right_barline"] = rb_dict

    return adjustments


def _is_barline_phrase_barrier(m_obj: dict[str, Any]) -> bool:
    rb = m_obj.get("right_barline")
    if isinstance(rb, str):
        return rb.lower() in ("light-heavy", "light-light", "heavy-light")
    if isinstance(rb, dict):
        if str(rb.get("repeat") or "").lower() == "backward":
            return True
        if str(rb.get("bar_style") or "").lower() in ("light-heavy", "light-light", "heavy-light"):
            return True
    return False


def verify_and_balance_track_spans(
    measures: list[dict[str, Any]],
    *,
    max_slur_bars: int = 10,
) -> list[dict[str, Any]]:
    """Verify & balance slur/wedge start-stop pairing strictly PER VOICE within musical phrases on a single page.
    - Slurs pair strictly within the same voice so Voice 5 can NEVER hijack or falsely close Voice 1's slur.
    - Any slur spanning > max_slur_bars (default 10) is treated as an error and both endpoints are deleted.
    - Orphan unclosed slurs are dropped at rests, repeat/final barlines, section headers, or page end."""
    span_warnings: list[dict[str, Any]] = []
    # open_slurs[vid][num] = (start_event_dict, start_slur_dict, start_gm)
    open_slurs: dict[int, dict[int, tuple[dict[str, Any], dict[str, Any], int]]] = {}
    open_wedges: dict[int, int] = {}

    def _drop_voice_open_slurs(vid: int, reason: str, at_gm: int) -> None:
        v_open = open_slurs.get(vid)
        if not v_open:
            return
        for sn, (st_ev, st_sl, st_gm) in list(v_open.items()):
            cur_list = st_ev.get("slurs") or []
            st_ev["slurs"] = [x for x in cur_list if x is not st_sl]
            span_warnings.append({"global_m": st_gm, "barrier_m": at_gm, "voice": vid, "code": f"dropped_orphan_slur_start_{reason}", "number": sn})
        v_open.clear()

    def _drop_all_open_slurs(reason: str, at_gm: int) -> None:
        for vid in list(open_slurs.keys()):
            _drop_voice_open_slurs(vid, reason, at_gm)

    for m_idx, m in enumerate(measures):
        gm = int(m.get("global_m") or (m_idx + 1))

        # Section header (e.g. VAR 1 / VAR 2) is a hard barrier: never carry slurs from previous section
        if m_idx > 0 and _has_section_header(m):
            _drop_all_open_slurs("section_header", gm)

        # Expire any open slur that already exceeds max_slur_bars
        for vid, v_open in list(open_slurs.items()):
            for sn, (st_ev, st_sl, st_gm) in list(v_open.items()):
                if gm - st_gm >= max_slur_bars:
                    st_ev["slurs"] = [x for x in (st_ev.get("slurs") or []) if x is not st_sl]
                    v_open.pop(sn, None)
                    span_warnings.append({"global_m": st_gm, "barrier_m": gm, "voice": vid, "code": "dropped_overlong_slur", "number": sn})

        for v in m.get("voices") or []:
            vid = int(v.get("voice") or 1)
            v_open = open_slurs.setdefault(vid, {})
            evs = v.get("events") or []
            for ev in evs:
                is_rest = str(ev.get("kind") or "note").lower() in ("rest", "measure_rest")

                # Check wedges
                for d_key in ("directions_before", "directions_after"):
                    cleaned_dirs = []
                    for d in ev.get(d_key) or []:
                        if isinstance(d, dict) and str(d.get("type") or "").lower() == "wedge":
                            wt = str(d.get("wedge_type") or "").lower()
                            wn = int(d.get("number") or 1)
                            if wt in ("crescendo", "diminuendo"):
                                if wn in open_wedges:
                                    cleaned_dirs.append({"type": "wedge", "wedge_type": "stop", "number": wn, "placement": d.get("placement", "below")})
                                    span_warnings.append({"global_m": gm, "code": "auto_closed_overlapping_wedge", "number": wn})
                                open_wedges[wn] = gm
                                cleaned_dirs.append(d)
                            elif wt == "stop":
                                if wn in open_wedges:
                                    open_wedges.pop(wn, None)
                                    cleaned_dirs.append(d)
                                else:
                                    span_warnings.append({"global_m": gm, "code": "dropped_orphan_wedge_stop", "number": wn})
                            else:
                                cleaned_dirs.append(d)
                        else:
                            cleaned_dirs.append(d)
                    if d_key in ev:
                        ev[d_key] = cleaned_dirs

                if is_rest:
                    ev.pop("slurs", None)
                    if str(ev.get("kind") or "").lower() == "measure_rest" and v_open:
                        _drop_voice_open_slurs(vid, "measure_rest", gm)
                    continue

                if ev.get("slurs"):
                    cleaned_slurs = []
                    for sl in ev["slurs"]:
                        if isinstance(sl, str):
                            _st_s = sl.strip().lower()
                            if _st_s not in ("start", "stop", "continue"):
                                continue
                            sl = {"type": _st_s, "number": 1}
                        elif not isinstance(sl, dict):
                            continue
                        st = str(sl.get("type") or "").lower()
                        sn = int(sl.get("number") or 1)
                        if st == "stop":
                            matched_n = sn if sn in v_open else (next(reversed(v_open)) if v_open else None)
                            if matched_n is not None:
                                st_ev, st_sl, st_gm = v_open.pop(matched_n)
                                if (gm - st_gm + 1) > max_slur_bars:
                                    st_ev["slurs"] = [x for x in (st_ev.get("slurs") or []) if x is not st_sl]
                                    span_warnings.append({"global_m": st_gm, "end_m": gm, "voice": vid, "code": "dropped_overlong_slur", "number": matched_n})
                                else:
                                    cleaned_slurs.append(sl if matched_n == sn else dict(sl, number=matched_n))
                            else:
                                span_warnings.append({"global_m": gm, "voice": vid, "code": "dropped_orphan_slur_stop", "number": sn})
                        elif st == "start":
                            if sn in v_open:
                                prev_ev, prev_sl, prev_gm = v_open[sn]
                                if prev_gm < gm:
                                    prev_ev["slurs"] = [x for x in (prev_ev.get("slurs") or []) if x is not prev_sl]
                                    span_warnings.append({"global_m": prev_gm, "barrier_m": gm, "voice": vid, "code": "dropped_stale_slur_start", "number": sn})
                                    v_open.pop(sn, None)
                                else:
                                    free_n = 1
                                    while free_n in v_open:
                                        free_n += 1
                                    sl = dict(sl, number=free_n)
                                    sn = free_n
                            sl_ref = dict(sl)
                            v_open[sn] = (ev, sl_ref, gm)
                            cleaned_slurs.append(sl_ref)
                        else:
                            cleaned_slurs.append(sl)
                    ev["slurs"] = cleaned_slurs

            # End of measure for this voice: trailing rest breaks cross-bar unclosed slurs in THIS voice
            if evs and str(evs[-1].get("kind") or "").lower() in ("rest", "measure_rest") and v_open:
                _drop_voice_open_slurs(vid, "bar_end_barrier", gm)

        # End of measure: repeat/final barline breaks all voices' open slurs
        if _is_barline_phrase_barrier(m):
            _drop_all_open_slurs("bar_end_barrier", gm)

    # Drop any unclosed trailing slur starts at page end (don't draw giant cross-page hooks)
    _drop_all_open_slurs("page_end", int(measures[-1].get("global_m") or len(measures)) if measures else 0)

    # Close any open trailing wedges cleanly on the last note of the page
    if measures and open_wedges:
        last_m = measures[-1]
        last_ev = None
        for v in reversed(last_m.get("voices") or []):
            for ev in reversed(v.get("events") or []):
                if str(ev.get("kind") or "note").lower() == "note" and not ev.get("chord"):
                    last_ev = ev
                    break
            if last_ev is not None:
                break
        if last_ev is not None:
            for wn in sorted(open_wedges.keys()):
                last_ev.setdefault("directions_after", []).append({"type": "wedge", "wedge_type": "stop", "number": wn})
                span_warnings.append({"global_m": last_m.get("global_m"), "code": "closed_trailing_open_wedge", "number": wn})

    return span_warnings


def verify_all_units(
    jobs: list[Step4UnitJob],
    stitched_units: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic verification across all units and attach verification dicts to every measure."""
    job_by_key = {j.unit_key: j for j in jobs}
    active_ts_by_track: dict[str, str | None] = {}
    out_units: list[dict[str, Any]] = []

    total_ms = 0
    exact_ms = 0
    flagged_ms = 0

    for u in stitched_units:
        ukey = str(u["unit_key"])
        job = job_by_key[ukey]
        tkey = "|".join(job.track_ids) or ukey
        doubts_by_m = _doubt_overlapping_measures(job)
        cur_ts = active_ts_by_track.get(tkey)
        if not cur_ts and job.time_signatures_prior:
            cur_ts = next((str(t["value"]) for t in job.time_signatures_prior
                           if int(t.get("bar_in_system") or 1)==1 and t.get("value")), None)

        verified_ms: list[dict[str, Any]] = []
        for m in u.get("measures") or []:
            mc = dict(m)
            gm = int(mc.get("global_m") or 0)
            if mc.get("time_sig"):
                cur_ts = str(mc["time_sig"])
            ver = verify_measure(
                mc,
                active_ts_str=cur_ts,
                n_staves=job.n_staves,
                is_unpitched=job.is_unpitched,
                barline_trust=job.barline_trust,
                unit_trust=job.unit_trust,
                pending_doubts=doubts_by_m.get(gm),
                is_first_measure_of_piece=(gm == 1),
                is_drum_kit=(str(job.staff_type or "").strip().lower() == "drum-kit"),
                is_tab_pair=bool(getattr(job, "is_tab_pair", False)),
                tab_lines=int(getattr(job, "tab_lines", 0) or 0),
                part_name=str(job.canonical_instrument or job.label_zh or ""),
            )
            mc["verification"] = ver
            verified_ms.append(mc)
            total_ms += 1
            if ver["hard_errors"] == 0 and ver["beat_check"] == "exact":
                exact_ms += 1
            if ver["needs_ghost_review"]:
                flagged_ms += 1

        active_ts_by_track[tkey] = cur_ts
        u_out = dict(u)
        u_out["measures"] = verified_ms
        out_units.append(u_out)

    summary = {
        "measures_total": total_ms,
        "measures_beat_exact": exact_ms,
        "measures_flagged_for_ghost": flagged_ms,
        "beat_exact_rate": round(exact_ms / max(1, total_ms), 4),
    }
    return out_units, summary


def audit_repeat_and_ending_structure(measures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read-only full-piece repeat barline and volta ending timeline audit (never mutates measures).
    Flags:
    - repeat_forward_without_backward: opening ||: without a later closing :||
    - ending_not_closed: volta ending start without a matching stop/discontinue
    - first_ending_without_backward_repeat: 1st ending whose closing bar has no backward repeat :||
    - ending_numbers_incomplete: volta group with ending 1 but no adjacent ending 2."""
    warnings: list[dict[str, Any]] = []
    open_fwd_gm: int | None = None
    open_ending: tuple[str, int] | None = None  # (number, start_gm)
    closed_endings: list[tuple[str, int, int, bool]] = []  # (num, start_gm, end_gm, has_bwd)

    for m in measures:
        gm = int(m.get("global_m") or m.get("number") or 0)
        lbl = m.get("left_barline")
        rbl = m.get("right_barline")
        rep_field = str(m.get("repeat") or "").strip().lower()

        has_fwd = (
            rep_field in ("forward", "both")
            or (isinstance(lbl, dict) and str(lbl.get("repeat") or "").strip().lower() == "forward")
            or (isinstance(lbl, str) and lbl.strip().lower() in ("repeat_forward", "repeat-forward"))
        )
        has_bwd = (
            rep_field in ("backward", "both")
            or (isinstance(rbl, dict) and str(rbl.get("repeat") or "").strip().lower() == "backward")
            or (isinstance(rbl, str) and rbl.strip().lower() in ("repeat_backward", "repeat-backward"))
        )

        if has_fwd:
            if open_fwd_gm is not None:
                warnings.append({
                    "global_m": open_fwd_gm,
                    "code": "repeat_forward_without_backward",
                    "message": f"M{open_fwd_gm} 前反覆 ||: 在下一个 ||:（M{gm}）前缺少配对的后反覆 :||",
                })
            open_fwd_gm = gm

        l_end = lbl.get("ending") if isinstance(lbl, dict) and isinstance(lbl.get("ending"), dict) else None
        r_end = rbl.get("ending") if isinstance(rbl, dict) and isinstance(rbl.get("ending"), dict) else None

        if l_end and str(l_end.get("type") or "").strip().lower() == "start":
            if open_ending is not None:
                warnings.append({
                    "global_m": open_ending[1],
                    "code": "ending_not_closed",
                    "message": f"M{open_ending[1]} 的 {open_ending[0]} 房子缺少结束标记（stop/discontinue）",
                })
            open_ending = (str(l_end.get("number") or "1").strip(), gm)

        if r_end and str(r_end.get("type") or "").strip().lower() in ("stop", "discontinue"):
            e_num = str(r_end.get("number") or (open_ending[0] if open_ending else "1")).strip()
            s_gm = open_ending[1] if open_ending is not None else gm
            open_ending = None
            closed_endings.append((e_num, s_gm, gm, has_bwd))
            if e_num.startswith("1") and not has_bwd:
                warnings.append({
                    "global_m": gm,
                    "code": "first_ending_without_backward_repeat",
                    "message": f"M{gm} 为 1 房子末尾但缺少后反覆 :||（若此处为 D.S. 跳转可忽略）",
                })

        if has_bwd:
            open_fwd_gm = None

    if open_fwd_gm is not None:
        warnings.append({
            "global_m": open_fwd_gm,
            "code": "repeat_forward_without_backward",
            "message": f"M{open_fwd_gm} 前反覆 ||: 直到曲末未出现配对后反覆 :||",
        })
    if open_ending is not None:
        warnings.append({
            "global_m": open_ending[1],
            "code": "ending_not_closed",
            "message": f"M{open_ending[1]} 的 {open_ending[0]} 房子直到曲末未闭合",
        })

    # Check adjacent ending groups: 1st ending should normally be followed by a 2nd ending
    for idx, (e_num, s_gm, e_gm, _) in enumerate(closed_endings):
        if e_num == "1":
            nxt = closed_endings[idx + 1] if (idx + 1) < len(closed_endings) else None
            if nxt is None or not nxt[0].startswith("2"):
                warnings.append({
                    "global_m": s_gm,
                    "code": "ending_numbers_incomplete",
                    "message": f"M{s_gm}–M{e_gm} 存在 1 房子，但后续未配对 2 房子",
                })

    return warnings
