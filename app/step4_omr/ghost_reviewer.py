"""Step 4c targeted Ghost lookback reviewer for flagged measures (beat mismatch / unresolved Step 3 doubts)."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.step4_omr.copista_draft import (
    is_percussion_job,
    is_vocal_job,
)
from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    load_json_if_exists,
)
from app.step4_omr.verifier import (
    _doubt_overlapping_measures,
    audit_repeat_and_ending_structure,
    measure_error_score,
    verify_and_balance_track_spans,
    verify_and_sanitize_barlines,
    verify_measure,
)
from app.step4_omr.vlm_reader import (
    _compact_anchors_for_prompt,
    build_track_and_band_prompt_addenda,
    call_vision_with_override,
    extract_json_object,
    load_skill_prompt,
)


def _crop_measure_ghost_image(
    job: Step4UnitJob,
    bar_in_system: int,
    doubts: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Crop the target measure (+ small horizontal margin) from ghost_path and highlight pending doubts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(job.ghost_path).convert("RGB")
    gx0_page = float(job.ghost_bbox_px[0])
    gy0_page = float(job.ghost_bbox_px[1])
    roi_x0_page = float(job.roi_bbox_px[0]) if len(job.roi_bbox_px) >= 4 else gx0_page
    roi_y0_page = float(job.roi_bbox_px[1]) if len(job.roi_bbox_px) >= 4 else gy0_page

    bi = max(0, min(len(job.measure_boxes) - 1, bar_in_system - 1))
    mx0_p, mx1_p = job.measure_boxes[bi]
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
    pad = max(30, int(round(3.0 * avg_sp)))

    cx0 = max(0, int(round(mx0_p - gx0_page)) - pad)
    cx1 = min(im.width, int(round(mx1_p - gx0_page)) + pad)
    crop = im.crop((cx0, 0, max(cx0 + 20, cx1), im.height))
    draw = ImageDraw.Draw(crop)

    # Draw orange barline ticks ONLY at top/bottom 16px margins so repeat dots (:||) are never occluded
    lx0 = int(round(mx0_p - gx0_page)) - cx0
    lx1 = int(round(mx1_p - gx0_page)) - cx0
    tick_h = min(18, crop.height // 8)
    for lx in (lx0, lx1):
        draw.line([(lx, 0), (lx, tick_h)], fill=(234, 88, 12), width=2)
        draw.line([(lx, crop.height - tick_h), (lx, crop.height)], fill=(234, 88, 12), width=2)

    # Highlight unresolved Step 3 corridor doubts in red
    for d in doubts:
        bbox = d.get("bbox_roi")
        if isinstance(bbox, list) and len(bbox) == 4:
            bx0 = int(round((roi_x0_page + float(bbox[0])) - gx0_page)) - cx0
            by0 = int(round((roi_y0_page + float(bbox[1])) - gy0_page))
            bx1 = int(round((roi_x0_page + float(bbox[2])) - gx0_page)) - cx0
            by1 = int(round((roi_y0_page + float(bbox[3])) - gy0_page))
            draw.rectangle([(bx0 - 3, by0 - 3), (bx1 + 3, by1 + 3)], outline=(220, 38, 38), width=3)

    # Upscale narrow single-measure crops so fine 32nd beams/dots stay sharp
    if crop.width < 900:
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)

    crop.save(out_path, format="PNG", optimize=True)
    return out_path


def _crop_measure_bar_only_image(
    job: Step4UnitJob,
    bar_in_system: int,
    out_path: Path,
) -> Path:
    """Tightly crop ONLY the single target measure between its left & right barlines from clean_path (no neighboring staves)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_path = job.clean_path if job.clean_path.exists() else job.ghost_path
    im = Image.open(src_path).convert("RGB")
    base_bbox = job.clean_bbox_px if (src_path == job.clean_path and len(job.clean_bbox_px) >= 4) else job.ghost_bbox_px
    x0_page = float(base_bbox[0]) if len(base_bbox) >= 4 else 0.0

    bi = max(0, min(len(job.measure_boxes) - 1, bar_in_system - 1))
    mx0_p, mx1_p = job.measure_boxes[bi]
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
    pad = max(14, int(round(1.4 * avg_sp)))

    cx0 = max(0, int(round(mx0_p - x0_page)) - pad)
    cx1 = min(im.width, int(round(mx1_p - x0_page)) + pad)
    crop = im.crop((cx0, 0, max(cx0 + 20, cx1), im.height))
    draw = ImageDraw.Draw(crop)

    lx0 = int(round(mx0_p - x0_page)) - cx0
    lx1 = int(round(mx1_p - x0_page)) - cx0
    tick_h = min(14, max(6, crop.height // 10))
    for lx in (lx0, lx1):
        draw.line([(lx, 0), (lx, tick_h)], fill=(234, 88, 12), width=2)
        draw.line([(lx, crop.height - tick_h), (lx, crop.height)], fill=(234, 88, 12), width=2)

    if crop.width < 700:
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)

    crop.save(out_path, format="PNG", optimize=True)
    return out_path


def _build_arithmetic_hints(ver: dict[str, Any], barline_trust: str) -> list[str]:
    """Generate concise, general music-theory hints from beat-arithmetic diagnostics."""
    hints: list[str] = []
    for vb in ver.get("voice_beats") or []:
        if vb.get("exact"):
            continue
        act = vb.get("actual_float")
        exp = vb.get("expected_float")
        if act is None or exp is None or exp <= 0:
            continue
        ratio = act / exp
        if abs(ratio - 2.0) < 0.08 and abs(exp - 2.0) < 0.01:
            hints.append(
                f"Voice {vb['voice']}: actual ({act}) is ~2x the carried 2/4 meter ({exp})! "
                "CHECK IF THIS MEASURE IS ACTUALLY IN 4/4 (common time 'C')! "
                "If this bar really contains 4 quarter-note beats, update time_sig to '4/4'!"
            )
        elif abs(ratio - 1.5) < 0.02:
            hints.append(
                f"Voice {vb['voice']}: actual ({act}) is EXACTLY 3/2 of expected ({exp})! "
                "This strongly indicates TRIPLETS (tuplet: {actual: 3, normal: 2}), including simile triplets "
                "where the numeral '3' is omitted after the first measure. Mark each group of 3 beamed notes with tuplet 3:2."
            )
        elif abs(ratio - 1.25) < 0.02:
            hints.append(
                f"Voice {vb['voice']}: actual ({act}) is 5/4 of expected ({exp}) — check for a quintuplet (5:4) or an extra small grace note (grace: true) or beamed eighth mislabeled as quarter."
            )
        elif act > exp:
            diff = round(act - exp, 4)
            hints.append(
                f"Voice {vb['voice']}: overfull by {diff} quarter(s) (actual {act} vs expected {exp}). "
                "Check: (1) count beam lines carefully (1 beam=eighth 0.5, 2 beams=16th 0.25, 3 beams=32nd 0.125), "
                "(2) simultaneous chord/double-stop notes missing chord:true, "
                "(3) triplets/sextuplets missing tuplet 3:2 or 6:4, "
                "(4) small slashed grace notes missing grace:true (0 beats), "
                "or (5) two independent voices merged into one voice."
            )
        elif act < exp:
            diff = round(exp - act, 4)
            hints.append(
                f"Voice {vb['voice']}: underfull by {diff} quarter(s) (actual {act} vs expected {exp}). "
                "Check: (1) count beam lines carefully (16th=0.25 vs 32nd=0.125), "
                "(2) missed rest or dot (dots: 1), or (3) missed notehead."
            )
    hints.append(
        "Also verify whether a printed time signature (e.g., 2/4, 3/4, 4/4, C) appears at the left edge of this measure "
        "in the Ghost image; if a different meter is clearly printed, update time_sig accordingly."
    )
    if barline_trust == "weak":
        hints.append(
            "Step 3 orange guide lines have WEAK trust (estimated_fill). If a real printed black vertical barline "
            "appears inside the orange box, trust the PRINTED BLACK BARLINE to decide which notes belong to this measure."
        )
    tab_errs = [
        it for it in (ver.get("issues") or [])
        if str(it.get("code") or "") in ("tab_pitch_mismatch", "tab_pair_pitch_mismatch", "invalid_tab_position")
    ]
    if tab_errs:
        hints.append(
            "TAB MATHEMATICAL CONFLICT DETECTED: Staff 2 (string, fret) and Staff 1 written pitch disagree mathematically "
            "(see detected_issues). Inspect BOTH the 5-line notehead AND the TAB fret digit on the Ghost image! "
            "Remember MusicXML string=1 is the TOP line (highest pitch), string=N is the BOTTOM line (lowest pitch), "
            "and Guitar/Bass 5-line written pitch is 1 octave above sounding pitch."
        )
    return hints


def _build_ghost_repair_prompt(
    job: Step4UnitJob,
    m_obj: dict[str, Any],
    ver: dict[str, Any],
    m_anchors: list[dict[str, Any]],
    *,
    bar_only_crop: bool = False,
) -> str:
    gm = int(m_obj.get("global_m") or 0)
    current_clean = {k: v for k, v in m_obj.items() if k not in ("verification", "_max_pass_disagreement")}
    disagreement = m_obj.get("_max_pass_disagreement") if isinstance(m_obj.get("_max_pass_disagreement"), dict) else None
    trust_note = ""
    if job.barline_trust == "high":
        trust_note += "NOTE: Barlines were manually verified by the user (high trust); do NOT merge or split measures.\n"
    if job.unit_trust == "high":
        trust_note += "NOTE: Corridor mask was manually verified by the user (high trust); respect existing corridor boundaries unless clearly cut off.\n"

    arith_hints = _build_arithmetic_hints(ver, job.barline_trust)
    payload = {
        "instrument": job.canonical_instrument or job.label_zh,
        "n_staves": job.n_staves,
        "is_unpitched": job.is_unpitched,
        "staves": [{"staff": st.staff_local_idx, "clef": st.clef, "fifths": st.key_fifths} for st in job.staves],
        "global_m": gm,
        "bar_in_system": m_obj.get("bar_in_system"),
        "expected_time_sig": ver.get("time_sig_checked"),
        "detected_issues": ver.get("issues"),
        "voice_beats_diagnostic": ver.get("voice_beats"),
        "music_theory_hints": arith_hints,
        "copista_4a_anchors_for_this_bar": _compact_anchors_for_prompt(m_anchors),
        "current_measure_json": current_clean,
    }
    if disagreement:
        payload["max_two_pass_disagreement_arbitrate_on_image"] = disagreement
    dis_note = (
        "CROSS-PASS DISAGREEMENT ARBITRATION: Whole-strip Pass 1 and zoomed Single-Bar Pass 2 disagreed on this measure "
        "(see max_two_pass_disagreement_arbitrate_on_image). Inspect the attached Ghost image closely to decide the exact "
        "true notes, pitches/noteheads, accidentals, chords, rhythms, and aligned lyrics, while preserving cross-bar slurs and directions!\n"
        if disagreement
        else ""
    )
    vocal_keep_note = (
        "VOCAL/LYRICS CHECK: Verify every sung syllable (including multi-line/bilingual verses number=1,2,...) is aligned "
        "strictly to its exact singing note (never on rests/chords/tied continuations) with exact UTF-8 spelling, syllabic, and melisma extend.\n"
        if is_vocal_job(job)
        else ""
    )
    perc_keep_note = (
        "PERCUSSION NOTEHEAD CHECK: Verify every unpitched_display position and special notehead shape "
        "(x, circle-x, diamond, triangle, inverted triangle, slash, square, cross, notehead_filled, notehead_parentheses) directly against the Ghost image.\n"
        if is_percussion_job(job)
        else ""
    )
    track_band_note = build_track_and_band_prompt_addenda(job)
    img_desc = (
        f"Attached is a tight single-measure crop of M{gm} strictly between its left and right barlines (orange ticks mark exact barlines)."
        if bar_only_crop
        else f"Attached is the GHOST image of M{gm} (showing original un-erased upper/lower corridor context between the orange barlines; red boxes mark unresolved Step 3 corridor doubts if any)."
    )
    return (
        f"TARGETED BEAT/MEASURE REPAIR for Measure M{gm}.\n"
        f"{img_desc}\n"
        f"{trust_note}"
        f"{dis_note}"
        f"{vocal_keep_note}"
        f"{perc_keep_note}"
        f"{track_band_note}"
        f"Read the music_theory_hints carefully and fix ALL listed issues so every voice sums EXACTLY to the true printed meter "
        f"(verify your beat sum before outputting!).\n"
        f"CRITICAL FIDELITY RULE: PRESERVE all existing slurs (including grace-note slurs), lyrics (aligned to their exact singing notes), "
        f"harmonies (chord symbols), drum_piece / special notehead shapes / unpitched_display, TAB string/fret/band_techniques, "
        f"measure_repeat / slash_notation, articulations (staccato/accent), technical marks (bowings/fingerings), "
        f"dynamics, and header_directions from current_measure_json unless they are directly wrong!\n"
        f"Return strictly a single JSON object with key \"measure\" containing the repaired measure object (same schema as current_measure_json) "
        f"and \"repair_summary\" (one concise sentence explaining what changed).\n\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def run_step4c(
    run_dir: Path | str,
    jobs: list[Step4UnitJob],
    step4a_doc: dict[str, Any],
    step4b_doc: dict[str, Any],
    *,
    max_rounds: int = 2,
    model_override: str | None = None,
    enable_thinking: bool | None = None,
    thinking_effort: str | None = None,
    hard_errors_only: bool = False,
    enable_ghost_lookback: bool = True,
    bar_only_crop: bool = False,
    max_workers: int = 4,
    force: bool = False,
    progress_cb: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Step 4c deterministic verification + targeted Ghost lookback repair + span balancing."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    ghost_dir = step4_dir / "ghost_crops"
    out_path = step4_dir / "step4c_verified.json"
    layout_run_id = jobs[0].layout_run_id if jobs else ""

    job_by_key = {j.unit_key: j for j in jobs}
    s4a_anchors_by_unit_m: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for u in step4a_doc.get("units") or []:
        uk = str(u.get("unit_key") or "")
        for m in u.get("measures") or []:
            s4a_anchors_by_unit_m[(uk, int(m["global_m"]))] = list(m.get("anchors") or [])

    # Optional cache reuse for already-repaired measures
    existing = None if force else load_json_if_exists(out_path)
    cached_measures: dict[tuple[str, int], dict[str, Any]] = {}
    if (
        isinstance(existing, dict)
        and existing.get("schema_version") == "step4c_v3"
        and existing.get("layout_run_id") == layout_run_id
    ):
        for u in existing.get("units") or []:
            uk = str(u.get("unit_key") or "")
            for m in u.get("measures") or []:
                if isinstance(m.get("verification"), dict) and m["verification"].get("ghost_checked"):
                    cached_measures[(uk, int(m["global_m"]))] = m

    skill_prompt = load_skill_prompt()
    active_ts_by_track_page: dict[tuple[str, int], str | None] = {}
    seen_meters_by_track: dict[str, list[str]] = {}

    verified_units: list[dict[str, Any]] = []
    ghost_calls_log: list[dict[str, Any]] = []
    api_calls = 0
    prompt_tok = 0
    comp_tok = 0
    total_tok = 0
    reasoning_tok = 0
    ghost_triggered = 0
    ghost_repaired = 0
    model_used = model_override or ""
    before_exact = 0
    after_exact = 0
    total_ms = 0
    by_tier: dict[str, dict[str, int]] = {
        "skip": {"measures_total": 0, "before_ghost_exact": 0, "after_ghost_exact": 0, "ghost_triggered": 0, "ghost_repaired": 0, "api_calls": 0},
        "simple": {"measures_total": 0, "before_ghost_exact": 0, "after_ghost_exact": 0, "ghost_triggered": 0, "ghost_repaired": 0, "api_calls": 0},
        "dense": {"measures_total": 0, "before_ghost_exact": 0, "after_ghost_exact": 0, "ghost_triggered": 0, "ghost_repaired": 0, "api_calls": 0},
    }

    for u4b in step4b_doc.get("units") or []:
        ukey = str(u4b["unit_key"])
        if ukey not in job_by_key:
            continue
        job = job_by_key[ukey]
        u_tier = str(u4b.get("tier") or "dense").strip().lower()
        if u_tier not in by_tier:
            by_tier[u_tier] = {"measures_total": 0, "before_ghost_exact": 0, "after_ghost_exact": 0, "ghost_triggered": 0, "ghost_repaired": 0, "api_calls": 0}
        tb = by_tier[u_tier]
        tkey = "|".join(job.track_ids) or ukey
        tp_key = (tkey, job.page_no)
        doubts_by_m = _doubt_overlapping_measures(job)
        cur_ts = active_ts_by_track_page.get(tp_key)
        if not cur_ts:
            # Prefer previous page's last verified meter first (Step 2 often repeats opening meter on every page)
            cur_ts = active_ts_by_track_page.get((tkey, job.page_no - 1))
            if not cur_ts:
                for tsp in job.time_signatures_prior:
                    if int(tsp.get("bar_in_system") or 0) == 1 and tsp.get("value"):
                        cur_ts = str(tsp["value"])
                        break


        out_ms: list[dict[str, Any]] = []
        v_band_kw = {
            "is_drum_kit": str(job.staff_type or "").strip().lower() == "drum-kit",
            "is_tab_pair": bool(getattr(job, "is_tab_pair", False)),
            "tab_lines": int(getattr(job, "tab_lines", 0) or 0),
            "part_name": str(job.canonical_instrument or job.label_zh or ""),
        }
        for m_raw in u4b.get("measures") or []:
            m4b_sha1 = hashlib.sha1(json.dumps(m_raw, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
            mc = copy.deepcopy(m_raw)
            gm = int(mc.get("global_m") or 0)
            bar_in_sys = int(mc.get("bar_in_system") or 1)
            if not mc.get("time_sig") and not mc.get("unmeasured"):
                explicit = next((t.get("value") for t in job.time_signatures_prior
                                 if int(t.get("bar_in_system") or 1) == bar_in_sys), None)
                if explicit and (not cur_ts or bar_in_sys > 1):
                    cur_ts = str(explicit)
            if mc.get("time_sig"):
                # Avoid blindly letting a stale 4b concurrent entry_state meter override a verified carried meter
                # when 4b's own voices don't match 4b's ts
                ts_4b = str(mc["time_sig"])
                if cur_ts and ts_4b != cur_ts and not step4b_doc.get("agent_reviewed"):
                    v_as_4b = verify_measure(
                        dict(mc, time_sig=ts_4b), active_ts_str=ts_4b, n_staves=job.n_staves, is_unpitched=job.is_unpitched,
                        barline_trust=job.barline_trust, unit_trust=job.unit_trust, is_first_measure_of_piece=(gm == 1),
                        **v_band_kw,
                    )
                    v_as_cur = verify_measure(
                        dict(mc, time_sig=cur_ts), active_ts_str=cur_ts, n_staves=job.n_staves, is_unpitched=job.is_unpitched,
                        barline_trust=job.barline_trust, unit_trust=job.unit_trust, is_first_measure_of_piece=(gm == 1),
                        **v_band_kw,
                    )
                    if measure_error_score(v_as_cur) < measure_error_score(v_as_4b):
                        mc["time_sig"] = cur_ts
                    else:
                        cur_ts = ts_4b
                else:
                    cur_ts = ts_4b
            elif cur_ts:
                mc["time_sig"] = cur_ts

            total_ms += 1
            tb["measures_total"] += 1
            m_doubts = doubts_by_m.get(gm) or []
            ver0 = verify_measure(
                mc,
                active_ts_str=cur_ts,
                n_staves=job.n_staves,
                is_unpitched=job.is_unpitched,
                barline_trust=job.barline_trust,
                unit_trust=job.unit_trust,
                pending_doubts=m_doubts,
                is_first_measure_of_piece=(gm == 1),
                **v_band_kw,
            )
            # Zero-cost unanimous multi-voice meter reconciliation:
            # If >=2 independent voices all agree on the exact same beat duration matching a recently verified meter
            # in this piece (e.g. 2/8 or 3/8 after a stale concurrent 3/4 entry_state), adopt that meter directly.
            if not step4b_doc.get("agent_reviewed") and ver0["hard_errors"] > 0 and len(ver0.get("voice_beats") or []) >= 2:
                uniq_q = {vb["actual_quarters"] for vb in ver0["voice_beats"]}
                if len(uniq_q) == 1:
                    for cand_ts in reversed(seen_meters_by_track.get(tkey) or []):
                        if cand_ts == cur_ts:
                            continue
                        v_cand = verify_measure(
                            dict(mc, time_sig=cand_ts),
                            active_ts_str=cand_ts,
                            n_staves=job.n_staves,
                            is_unpitched=job.is_unpitched,
                            barline_trust=job.barline_trust,
                            unit_trust=job.unit_trust,
                            pending_doubts=m_doubts,
                            is_first_measure_of_piece=(gm == 1),
                            **v_band_kw,
                        )
                        if v_cand["hard_errors"] == 0:
                            mc["time_sig"] = cand_ts
                            cur_ts = cand_ts
                            ver0 = v_cand
                            break

            if ver0["hard_errors"] == 0 and cur_ts:
                sm_list = seen_meters_by_track.setdefault(tkey, [])
                if cur_ts in sm_list:
                    sm_list.remove(cur_ts)
                sm_list.append(cur_ts)

            # Protect confirmed 2x missed-barline bars (e.g. Step 3 skipped a barline so both hands hold exact 2*bar_q)
            # from destructive single-bar Ghost beat compression that could delete half the notes.
            if (
                ver0["hard_errors"] > 0
                and ver0.get("doubt_triggers", 0) == 0
                and job.barline_trust != "high"
                and any(iss.get("code") == "suspected_missed_barline" for iss in (ver0.get("issues") or []))
            ):
                vbs = ver0.get("voice_beats") or []
                if vbs:
                    exp_f = float(vbs[0].get("expected_float") or 0.0)
                    if exp_f > 0 and all(
                        abs(float(vb["actual_float"]) - 2.0 * exp_f) <= 1e-3
                        or abs(float(vb["actual_float"]) - exp_f) <= 1e-3
                        for vb in vbs
                    ) and any(abs(float(vb["actual_float"]) - 2.0 * exp_f) <= 1e-3 for vb in vbs):
                        ver0["needs_ghost_review"] = False
                        ver0["confirmed_missed_barline_2x"] = True

            if ver0["hard_errors"] == 0 and ver0["beat_check"] == "exact":
                before_exact += 1
                tb["before_ghost_exact"] += 1

            # Check cache if already Ghost-checked for this exact 4b measure content
            if (ukey, gm) in cached_measures:
                _cm_cand = cached_measures[(ukey, gm)]
                if str((_cm_cand.get("verification") or {}).get("source_4b_sha1") or "") == m4b_sha1:
                    cm = copy.deepcopy(_cm_cand)
                    if cm["verification"]["hard_errors"] == 0 and cm["verification"].get("beat_check") == "exact":
                        after_exact += 1
                        tb["after_ghost_exact"] += 1
                    out_ms.append(cm)
                    continue

            cur_m = mc
            cur_ver = ver0
            cur_ver["source_4b_sha1"] = m4b_sha1
            rounds_done = 0
            repair_notes: list[str] = []

            has_max_disagreement = isinstance(cur_m.get("_max_pass_disagreement"), dict)
            needs_ghost = (
                (cur_ver["hard_errors"] > 0)
                if hard_errors_only
                else (bool(cur_ver["needs_ghost_review"]) or has_max_disagreement)
            )
            has_img = (job.clean_path.exists() or job.ghost_path.exists()) if bar_only_crop else job.ghost_path.exists()
            if enable_ghost_lookback and needs_ghost and max_rounds > 0 and has_img:
                ghost_triggered += 1
                tb["ghost_triggered"] += 1
                cur_m["_pending_repair_task"] = {
                    "ukey": ukey,
                    "gm": gm,
                    "bar_in_sys": bar_in_sys,
                    "u_tier": u_tier,
                    "job": job,
                    "cur_ts": cur_ts,
                    "m_doubts": m_doubts,
                    "m_anchors": s4a_anchors_by_unit_m.get((ukey, gm)) or [],
                    "has_max_disagreement": has_max_disagreement,
                }
                cur_m["verification"] = cur_ver
                out_ms.append(cur_m)
                continue

            cur_ver["ghost_checked"] = True
            cur_ver["ghost_lookback_rounds"] = rounds_done
            cur_ver["repair_notes"] = repair_notes
            cur_ver["trust_guard_applied"] = bool(
                cur_ver["hard_errors"] > 0 and (job.barline_trust == "high" or job.unit_trust == "high")
            )
            if cur_ver["hard_errors"] == 0 and cur_ver["beat_check"] == "exact":
                cur_ver["status"] = "repaired" if repair_notes else "ok"
                after_exact += 1
                tb["after_ghost_exact"] += 1
            else:
                cur_ver["status"] = "warning"

            cur_m.pop("_max_pass_disagreement", None)
            cur_m["verification"] = cur_ver
            out_ms.append(cur_m)

        active_ts_by_track_page[tp_key] = cur_ts
        u_out = dict(u4b)
        u_out["measures"] = out_ms
        verified_units.append(u_out)

    # Phase 2: Run flagged measure repairs concurrently (preserving exact unit/measure order)
    pending_slots: list[tuple[int, int, dict[str, Any]]] = []
    for ui, u_out in enumerate(verified_units):
        for mi, m_item in enumerate(u_out.get("measures") or []):
            task = m_item.pop("_pending_repair_task", None)
            if task is not None:
                pending_slots.append((ui, mi, task))

    lock = threading.Lock()
    done_repairs = 0
    total_repairs = len(pending_slots)

    def _run_one_repair(slot: tuple[int, int, dict[str, Any]]) -> None:
        nonlocal api_calls, prompt_tok, comp_tok, total_tok, reasoning_tok, ghost_repaired, after_exact, model_used, done_repairs
        ui, mi, task = slot
        job: Step4UnitJob = task["job"]
        ukey = task["ukey"]
        gm = task["gm"]
        bar_in_sys = task["bar_in_sys"]
        u_tier = task["u_tier"]
        cur_ts = task["cur_ts"]
        m_doubts = task["m_doubts"]
        m_anchors = task["m_anchors"]
        has_max_disagreement = task["has_max_disagreement"]

        cur_m = verified_units[ui]["measures"][mi]
        cur_ver = cur_m["verification"]
        src_4b_sha1 = str((cur_ver or {}).get("source_4b_sha1") or "")
        rounds_done = 0
        repair_notes: list[str] = []

        if bar_only_crop:
            crop_path = _crop_measure_bar_only_image(job, bar_in_sys, ghost_dir / f"{ukey}_m{gm:03d}_bar.png")
        else:
            crop_path = _crop_measure_ghost_image(job, bar_in_sys, m_doubts, ghost_dir / f"{ukey}_m{gm:03d}_ghost.png")
        crop_bytes = crop_path.read_bytes()

        for r_idx in range(1, max_rounds + 1):
            rounds_done = r_idx
            prompt = _build_ghost_repair_prompt(job, cur_m, cur_ver, m_anchors, bar_only_crop=bar_only_crop)
            try:
                resp = call_vision_with_override(
                    [(crop_bytes, "image/png")],
                    prompt,
                    system_prompt=skill_prompt,
                    model_override=model_override,
                    enable_thinking_override=enable_thinking,
                    thinking_effort=thinking_effort,
                    max_tokens=8000,
                    temperature=0.1,
                    json_mode=True,
                )
                usage = resp.get("usage") or {}
                p_t = int(usage.get("prompt_tokens") or 0)
                c_t = int(usage.get("completion_tokens") or 0)
                tot_t = int(usage.get("total_tokens") or (p_t + c_t))
                r_t = max(0, tot_t - p_t - c_t)
                r_model = resp.get("model") or model_override or ""
                with lock:
                    api_calls += 1
                    by_tier[u_tier]["api_calls"] += 1
                    model_used = r_model or model_used
                    prompt_tok += p_t
                    comp_tok += c_t
                    total_tok += tot_t
                    reasoning_tok += r_t
                    ghost_calls_log.append({
                        "unit_key": ukey,
                        "global_m": gm,
                        "round": r_idx,
                        "model": r_model or model_used,
                        "bar_only_crop": bar_only_crop,
                        "usage": usage,
                        "reasoning_tokens": r_t,
                        "reasoning": resp.get("reasoning") or "",
                        "elapsed_sec": resp.get("elapsed_sec", 0.0),
                    })

                parsed = extract_json_object(resp["text"])
                cand_m = parsed.get("measure") if isinstance(parsed.get("measure"), dict) else None
                if cand_m is None and isinstance(parsed.get("voices"), list):
                    cand_m = parsed
                if not isinstance(cand_m, dict):
                    continue

                cand_m["global_m"] = gm
                cand_m["bar_in_system"] = bar_in_sys
                cand_ts = str(cand_m.get("time_sig") or "").strip() or cur_ts
                if cand_ts:
                    cand_m["time_sig"] = cand_ts

                cand_ver = verify_measure(
                    cand_m,
                    active_ts_str=cand_ts,
                    n_staves=job.n_staves,
                    is_unpitched=job.is_unpitched,
                    barline_trust=job.barline_trust,
                    unit_trust=job.unit_trust,
                    pending_doubts=[],
                    is_first_measure_of_piece=(gm == 1),
                    is_drum_kit=(str(job.staff_type or "").strip().lower() == "drum-kit"),
                    is_tab_pair=bool(getattr(job, "is_tab_pair", False)),
                    tab_lines=int(getattr(job, "tab_lines", 0) or 0),
                    part_name=str(job.canonical_instrument or job.label_zh or ""),
                )

                old_score = measure_error_score(cur_ver)
                new_score = measure_error_score(cand_ver)
                doubt_or_arb = (
                    cur_ver["hard_errors"] == 0
                    and (cur_ver["doubt_triggers"] > 0 or has_max_disagreement)
                    and cand_ver["hard_errors"] == 0
                )
                if new_score < old_score or doubt_or_arb:
                    old_slur_cnt = sum(len(e.get("slurs") or []) for v in (cur_m.get("voices") or []) for e in (v.get("events") or []))
                    new_slur_cnt = sum(len(e.get("slurs") or []) for v in (cand_m.get("voices") or []) for e in (v.get("events") or []))
                    if old_slur_cnt >= 2 and new_slur_cnt == 0:
                        for vo_old, vo_new in zip(cur_m.get("voices") or [], cand_m.get("voices") or []):
                            e_old = vo_old.get("events") or []
                            e_new = vo_new.get("events") or []
                            if len(e_old) == len(e_new):
                                for eo, en in zip(e_old, e_new):
                                    if eo.get("slurs") and not en.get("slurs"):
                                        en["slurs"] = eo["slurs"]
                    cur_m = cand_m
                    cur_ver = cand_ver
                    if cand_ts and cand_ver["hard_errors"] == 0:
                        cur_ts = cand_ts
                    summary_txt = str(parsed.get("repair_summary") or "Beat repair updated measure")
                    repair_notes.append(f"R{r_idx}: {summary_txt}")
                    if cur_ver["hard_errors"] == 0:
                        break
            except Exception as exc:
                repair_notes.append(f"R{r_idx} error: {str(exc)[:120]}")
                break

        cur_ver["ghost_checked"] = True
        cur_ver["source_4b_sha1"] = src_4b_sha1
        cur_ver["ghost_lookback_rounds"] = rounds_done
        cur_ver["repair_notes"] = repair_notes
        cur_ver["trust_guard_applied"] = bool(
            cur_ver["hard_errors"] > 0 and (job.barline_trust == "high" or job.unit_trust == "high")
        )
        with lock:
            if repair_notes:
                ghost_repaired += 1
                by_tier[u_tier]["ghost_repaired"] += 1
            if cur_ver["hard_errors"] == 0 and cur_ver["beat_check"] == "exact":
                cur_ver["status"] = "repaired" if repair_notes else "ok"
                after_exact += 1
                by_tier[u_tier]["after_ghost_exact"] += 1
            else:
                cur_ver["status"] = "warning"
            cur_m.pop("_max_pass_disagreement", None)
            cur_m["verification"] = cur_ver
            verified_units[ui]["measures"][mi] = cur_m
            done_repairs += 1
            cd = done_repairs
        if progress_cb is not None:
            try:
                progress_cb(cd, max(1, total_repairs), job.label_zh or job.canonical_instrument or ukey)
            except Exception:
                pass

    if pending_slots:
        c_workers = max(1, min(int(max_workers), len(pending_slots)))
        if c_workers <= 1:
            for sl in pending_slots:
                _run_one_repair(sl)
        else:
            with ThreadPoolExecutor(max_workers=c_workers) as ex:
                futs = [ex.submit(_run_one_repair, sl) for sl in pending_slots]
                for fut in as_completed(futs):
                    fut.result()
    elif progress_cb is not None:
        try:
            progress_cb(len(verified_units), max(1, len(verified_units)), "")
        except Exception:
            pass

    # Physical pixel + music-theory barline verification (0 API cost)
    barline_adjustments = verify_and_sanitize_barlines(jobs, verified_units)

    # Balance slur & wedge pairing strictly per (track, page_no) so errors never leak across pages
    all_span_warnings: list[dict[str, Any]] = []
    by_track_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for u in verified_units:
        tk = "|".join(u.get("track_ids") or []) or u["unit_key"]
        pno = int(u.get("page_no") or 0)
        by_track_page.setdefault((tk, pno), []).extend(u.get("measures") or [])
    for (tk, pno), ms in by_track_page.items():
        ws = verify_and_balance_track_spans(ms)
        if ws:
            all_span_warnings.extend([{"track": tk, "page_no": pno, **w} for w in ws])

    # Read-only full-piece repeat & volta ending audit per track (never mutates measures)
    repeat_audit_warnings: list[dict[str, Any]] = []
    by_track_full: dict[str, list[dict[str, Any]]] = {}
    for u in verified_units:
        tk = "|".join(u.get("track_ids") or []) or u["unit_key"]
        by_track_full.setdefault(tk, []).extend(u.get("measures") or [])
    for tk, ms in by_track_full.items():
        ms_sorted = sorted(ms, key=lambda m: int(m.get("global_m") or 0))
        for rw in audit_repeat_and_ending_structure(ms_sorted):
            repeat_audit_warnings.append({"track": tk, **rw})

    final_doc = {
        "schema_version": "step4c_v3",
        "layout_run_id": layout_run_id,
        "model": model_used,
        "units": verified_units,
        "ghost_calls": ghost_calls_log,
        "barline_adjustments": barline_adjustments,
        "span_warnings": all_span_warnings,
        "repeat_audit_warnings": repeat_audit_warnings,
    }
    atomic_write_json(out_path, final_doc)

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "model": model_used,
        "measures_total": total_ms,
        "beat_checks": {kind: sum(1 for u in verified_units for m in u.get("measures", [])
                                 if (m.get("verification") or {}).get("beat_check") == kind)
                        for kind in ("exact", "mismatch", "pickup", "unknown", "free")},
        "before_ghost_exact": before_exact,
        "after_ghost_exact": after_exact,
        "before_exact_rate": round(before_exact / max(1, total_ms), 4),
        "after_exact_rate": round(after_exact / max(1, total_ms), 4),
        "ghost_triggered": ghost_triggered,
        "ghost_repaired": ghost_repaired,
        "by_tier": by_tier,
        "api_calls": api_calls,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "reasoning_tokens": reasoning_tok,
        "total_tokens": total_tok,
        "barline_adjustments": len(barline_adjustments),
        "span_adjustments": len(all_span_warnings),
        "repeat_audit_warnings": len(repeat_audit_warnings),
        "elapsed_sec": elapsed,
    }
    return final_doc, stats
