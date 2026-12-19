"""CLI and orchestration entry point for Step 4 OMR (4a Copista + 4b VLM + 4c Verify/Ghost + MusicXML preview)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from app.llm_config import load_config, resolved_step4_preset, resolved_step4_slot
from app.step4_omr.copista_draft import (
    check_strict_local_fastpath,
    classify_unit_density_tier,
    plan_low_multi_strip_batches,
    run_step4a,
)
from app.step4_omr.ghost_reviewer import run_step4c
from app.step4_omr.loader import load_step4_jobs
from app.step4_omr.schema import Step4UnitJob, atomic_write_json, load_json_if_exists
from app.step4_omr.vlm_reader import run_step4b, run_step4b_max_two_pass
from app.step4_omr.xml_compiler import build_multipart_musicxml, build_musicxml

from app.music_instruments import lookup_instrument_timbre


def _guess_midi_program(
    inst_name: str,
    *,
    canonical: str = "",
    label_zh: str = "",
    family: str = "",
    is_unpitched: bool = False,
) -> int:
    prog, _ = lookup_instrument_timbre(
        inst_name,
        canonical=canonical,
        label_zh=label_zh,
        family=family,
        is_unpitched=is_unpitched,
    )
    return prog


def _guess_instrument_sound(
    inst_name: str,
    *,
    canonical: str = "",
    label_zh: str = "",
    family: str = "",
    is_unpitched: bool = False,
) -> str:
    _, snd = lookup_instrument_timbre(
        inst_name,
        canonical=canonical,
        label_zh=label_zh,
        family=family,
        is_unpitched=is_unpitched,
    )
    return snd


_VALID_CLEF_ALIASES: set[str] = {
    "treble", "g", "g2", "bass", "f", "f4", "alto", "c3", "tenor", "c4", "perc", "percussion", "tab",
}


def _is_valid_clef_code(clef_code: Any) -> bool:
    """Reject placeholder/unrecognized 4a clef strings like 'other' so they never fall back to G2."""
    from app.step4_omr.schema import CLEF_DEFAULTS

    if isinstance(clef_code, dict):
        return str(clef_code.get("sign") or "").strip().upper() in ("G", "F", "C", "PERCUSSION", "TAB")
    s = str(clef_code or "").strip()
    if not s:
        return False
    return (s in CLEF_DEFAULTS) or (s.lower() in _VALID_CLEF_ALIASES)


def _inject_detected_clefs_into_measures(
    items: list[tuple[Step4UnitJob, dict[str, Any]]],
    s4a_by_unit: dict[str, dict[str, Any]],
    *,
    trust_mode: str = "vlm_first",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconcile bar-start and mid-bar clef changes from 4a Copista detections + 4b attributes_changes + Step 2 priors.
    - trust_mode='vlm_first' (strong model tier): prioritize explicit 4b VLM bar-start and mid-bar clefs;
      4a only fills in missing system-opening or unmentioned mid-bar clefs.
    - trust_mode='balanced' (lightweight tier): keep 4a-first clef safety guard."""
    import copy

    vlm_first = str(trust_mode or "vlm_first").strip().lower() == "vlm_first"
    first_job = items[0][0]
    n_staves = max(pair[0].n_staves for pair in items)

    # Initial clefs for measure 1 (preserve per-staff staff_lines & TAB staff_type; never let 4a overwrite TAB)
    init_staves = []
    tab_staff_idxs: set[int] = set()
    for st in first_job.staves:
        is_tab_st = str(st.clef or "").strip().upper() == "TAB"
        if is_tab_st:
            tab_staff_idxs.add(st.staff_local_idx)
        st_entry: dict[str, Any] = {
            "clef": ("TAB" if is_tab_st else ("perc" if first_job.is_unpitched else st.clef)),
            "key_fifths": (0 if first_job.is_unpitched else st.key_fifths),
            "staff_lines": int(getattr(st, "staff_lines", 5) or (first_job.tab_lines if is_tab_st and first_job.tab_lines else 5)),
        }
        if is_tab_st:
            st_entry["staff_type"] = "tab"
        init_staves.append(st_entry)
    u4a_first = s4a_by_unit.get(first_job.unit_key) or {}
    if not first_job.is_unpitched:
        for sm in u4a_first.get("staves_matched") or []:
            st_idx_1 = int(sm.get("staff_local_idx") or 1)
            sk = st_idx_1 - 1
            _eff_cl = sm.get("effective_clef") or sm.get("detected_clef")
            if 0 <= sk < len(init_staves) and _is_valid_clef_code(_eff_cl) and st_idx_1 not in tab_staff_idxs:
                init_staves[sk]["clef"] = str(_eff_cl)
            _eff_kf = sm.get("effective_key_fifths")
            if 0 <= sk < len(init_staves) and _eff_kf is not None and st_idx_1 not in tab_staff_idxs:
                try:
                    init_staves[sk]["key_fifths"] = int(_eff_kf)
                except (TypeError, ValueError):
                    pass
        if vlm_first and items and items[0][1].get("measures"):
            m1_attrs = items[0][1]["measures"][0].get("attributes_changes") or []
            for a in m1_attrs:
                if isinstance(a, dict) and int(a.get("at_event_idx") or 0) <= 0:
                    st_idx_1 = int(a.get("staff") or 1)
                    sk = st_idx_1 - 1
                    if 0 <= sk < len(init_staves) and st_idx_1 not in tab_staff_idxs:
                        if _is_valid_clef_code(a.get("clef")):
                            init_staves[sk]["clef"] = str(a["clef"])
                        if a.get("fifths") is not None:
                            try:
                                init_staves[sk]["key_fifths"] = int(a["fifths"])
                            except (TypeError, ValueError):
                                pass

    all_ms: list[dict[str, Any]] = []
    cur_clef: dict[int, str] = {k + 1: init_staves[k]["clef"] for k in range(len(init_staves))}

    for job, u_doc in items:
        u_vlm_first = (
            str(u_doc.get("trust_mode")).strip().lower() == "vlm_first"
            if u_doc.get("trust_mode") in ("vlm_first", "balanced")
            else vlm_first
        )
        u4a = s4a_by_unit.get(job.unit_key) or {}
        # Collect 4a clef_events grouped by (global_m, staff)
        bar_start_4a: dict[tuple[int, int], str] = {}
        mid_bar_4a: dict[tuple[int, int], list[dict[str, Any]]] = {}
        sys_opening_4a: dict[int, str] = {}
        for sm in u4a.get("staves_matched") or []:
            st_i = int(sm.get("staff_local_idx") or 1)
            if _is_valid_clef_code(sm.get("detected_clef")):
                sys_opening_4a[st_i] = str(sm["detected_clef"])
            for ce in sm.get("clef_events") or []:
                gm_ce = int(ce.get("global_m") or 0)
                if not _is_valid_clef_code(ce.get("clef")):
                    continue
                if ce.get("is_bar_start"):
                    bar_start_4a[(gm_ce, st_i)] = str(ce["clef"])
                else:
                    mid_bar_4a.setdefault((gm_ce, st_i), []).append(ce)

        # Fallback: system bar 1 gets system opening clef from 4a (or Step 2 prior if 4a didn't see one)
        for st_p in job.staves:
            st_i = st_p.staff_local_idx
            if (job.global_m_start, st_i) not in bar_start_4a:
                if st_i in sys_opening_4a:
                    bar_start_4a[(job.global_m_start, st_i)] = sys_opening_4a[st_i]
                elif st_p.clef:
                    bar_start_4a[(job.global_m_start, st_i)] = st_p.clef

        for m_raw in u_doc.get("measures") or []:
            m = copy.deepcopy(m_raw)
            gm = int(m.get("global_m") or 0)
            attrs = [a for a in (m.get("attributes_changes") or []) if isinstance(a, dict)]

            # Check existing 4b bar-start and mid-bar clefs per staff
            vlm_bar_start: dict[int, str] = {}
            vlm_mid_bar: dict[int, list[str]] = {}
            for a in attrs:
                if a.get("clef"):
                    st_a = int(a.get("staff") or 1)
                    if int(a.get("at_event_idx") or 0) <= 0:
                        vlm_bar_start[st_a] = str(a["clef"])
                    else:
                        vlm_mid_bar.setdefault(st_a, []).append(str(a["clef"]))
            for v in m.get("voices") or []:
                d_st = int(v.get("default_staff") or 1)
                for ev in v.get("events") or []:
                    if ev.get("clef_before"):
                        st_e = int(ev.get("staff") or d_st)
                        vlm_mid_bar.setdefault(st_e, []).append(str(ev["clef_before"]))

            # Ensure bar-start clef matches prioritized source whenever it differs from running cur_clef
            for st_i in range(1, n_staves + 1):
                if st_i in tab_staff_idxs:
                    continue
                if u_vlm_first:
                    target_cl = vlm_bar_start.get(st_i) or bar_start_4a.get((gm, st_i))
                else:
                    target_cl = bar_start_4a.get((gm, st_i)) or vlm_bar_start.get(st_i)
                if target_cl and target_cl != cur_clef.get(st_i):
                    # Remove conflicting bar-start clef entries for this staff, then inject exact one
                    attrs = [a for a in attrs if not (int(a.get("at_event_idx") or 0) <= 0 and int(a.get("staff") or 1) == st_i and a.get("clef") and a.get("fifths") is None)]
                    attrs.append({"at_event_idx": 0, "staff": st_i, "clef": target_cl})
                    cur_clef[st_i] = target_cl
                elif target_cl and st_i in vlm_bar_start and vlm_bar_start[st_i] != target_cl:
                    # Target clef already matches running cur_clef; strip conflicting VLM bar-start clef
                    attrs = [a for a in attrs if not (int(a.get("at_event_idx") or 0) <= 0 and int(a.get("staff") or 1) == st_i and a.get("clef") and a.get("fifths") is None)]

            # Reconcile mid-bar clef changes
            for st_i in range(1, n_staves + 1):
                if u_vlm_first and vlm_mid_bar.get(st_i):
                    # Strong model explicitly placed mid-bar clef(s) on this staff: trust VLM & track last clef
                    cur_clef[st_i] = vlm_mid_bar[st_i][-1]
                    continue
                for ce in mid_bar_4a.get((gm, st_i)) or []:
                    cl_code = str(ce.get("clef") or "")
                    baid = ce.get("before_anchor_id")
                    if not cl_code or cl_code == cur_clef.get(st_i):
                        continue
                    placed = False
                    if baid is not None:
                        for v in m.get("voices") or []:
                            if int(v.get("default_staff") or 1) != st_i:
                                continue
                            for ev in v.get("events") or []:
                                if ev.get("anchor_ref") == baid:
                                    ev["clef_before"] = cl_code
                                    cur_clef[st_i] = cl_code
                                    placed = True
                                    break
                            if placed:
                                break
                    if not placed:
                        # If anchor_ref didn't match directly, find nearest subsequent anchor_ref >= baid
                        if baid is not None:
                            for v in m.get("voices") or []:
                                if int(v.get("default_staff") or 1) != st_i:
                                    continue
                                for ev in v.get("events") or []:
                                    aref = ev.get("anchor_ref")
                                    if isinstance(aref, int) and aref >= baid:
                                        ev["clef_before"] = cl_code
                                        cur_clef[st_i] = cl_code
                                        placed = True
                                        break
                                if placed:
                                    break

            m["attributes_changes"] = attrs
            all_ms.append(m)

    # Sync init_staves with Measure 1 resolved bar-start clefs
    if all_ms:
        for a in all_ms[0].get("attributes_changes") or []:
            if isinstance(a, dict) and int(a.get("at_event_idx") or 0) <= 0 and a.get("clef"):
                sk = int(a.get("staff") or 1) - 1
                if 0 <= sk < len(init_staves):
                    init_staves[sk]["clef"] = str(a["clef"])

    return init_staves, all_ms


def _shift_direction_staff(d: Any, staff_offset: int) -> Any:
    if not isinstance(d, dict) or staff_offset <= 0:
        return d
    out = dict(d)
    if out.get("staff") is not None:
        out["staff"] = int(out["staff"]) + staff_offset
    return out


def _merge_same_system_track_units(
    items: list[tuple[Step4UnitJob, dict[str, Any]]],
    s4a_by_unit: dict[str, dict[str, Any]],
) -> tuple[list[tuple[Step4UnitJob, dict[str, Any]]], dict[str, dict[str, Any]], int]:
    """Merge same-track units on the same (page_no, system_idx) (e.g. a 3-staff piano system split into
    grand-2 + divisi_single) into a single multi-staff unit so MusicXML never emits duplicate bar numbers."""
    import copy
    from dataclasses import replace

    by_sys: dict[tuple[int, int], list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
    order_keys: list[tuple[int, int]] = []
    for pair in items:
        sk = (pair[0].page_no, pair[0].system_idx)
        if sk not in by_sys:
            order_keys.append(sk)
            by_sys[sk] = []
        by_sys[sk].append(pair)

    merged_items: list[tuple[Step4UnitJob, dict[str, Any]]] = []
    merged_s4a = dict(s4a_by_unit)
    max_staves = 1

    for sk in order_keys:
        grp = by_sys[sk]
        if len(grp) == 1:
            merged_items.append(grp[0])
            max_staves = max(max_staves, grp[0][0].n_staves)
            continue

        # Sort top-to-bottom by physical Y coordinate
        grp.sort(key=lambda p: min((st.y0 for st in p[0].staves), default=0.0))
        base_job, base_u = grp[0]
        comb_staves = []
        comb_s4a_staves = []
        ms_by_gm: dict[int, dict[str, Any]] = {}
        gm_order: list[int] = []
        staff_offset = 0

        for j_i, u_i in grp:
            for st in j_i.staves:
                st_c = copy.deepcopy(st)
                st_c.staff_local_idx = staff_offset + st.staff_local_idx
                comb_staves.append(st_c)

            u4a_i = s4a_by_unit.get(j_i.unit_key) or {}
            for sm in u4a_i.get("staves_matched") or []:
                sm_c = copy.deepcopy(sm)
                sm_c["staff_local_idx"] = int(sm_c.get("staff_local_idx") or 1) + staff_offset
                for ce in sm_c.get("clef_events") or []:
                    ce["staff"] = int(ce.get("staff") or 1) + staff_offset
                comb_s4a_staves.append(sm_c)

            for m_raw in u_i.get("measures") or []:
                gm = int(m_raw.get("global_m") or 0)
                m_c = copy.deepcopy(m_raw)
                if staff_offset > 0:
                    for a in m_c.get("attributes_changes") or []:
                        if isinstance(a, dict):
                            a["staff"] = int(a.get("staff") or 1) + staff_offset
                    m_c["header_directions"] = [
                        _shift_direction_staff(hd, staff_offset)
                        for hd in (m_c.get("header_directions") or [])
                    ]
                    for v in m_c.get("voices") or []:
                        v["default_staff"] = int(v.get("default_staff") or 1) + staff_offset
                        v["voice"] = int(v.get("voice") or 1) + staff_offset * 4
                        for ev in v.get("events") or []:
                            ev["staff"] = int(ev.get("staff") or 1) + staff_offset
                            if ev.get("directions_before"):
                                ev["directions_before"] = [
                                    _shift_direction_staff(d, staff_offset) for d in ev["directions_before"]
                                ]
                            if ev.get("directions_after"):
                                ev["directions_after"] = [
                                    _shift_direction_staff(d, staff_offset) for d in ev["directions_after"]
                                ]

                if gm not in ms_by_gm:
                    gm_order.append(gm)
                    ms_by_gm[gm] = m_c
                else:
                    tgt = ms_by_gm[gm]
                    tgt.setdefault("voices", []).extend(m_c.get("voices") or [])
                    tgt.setdefault("attributes_changes", []).extend(m_c.get("attributes_changes") or [])
                    tgt.setdefault("header_directions", []).extend(m_c.get("header_directions") or [])
                    if m_c.get("harmonies"):
                        tgt.setdefault("harmonies", []).extend(m_c.get("harmonies") or [])

            staff_offset += j_i.n_staves

        merged_job = replace(base_job, staves=comb_staves)
        merged_u = dict(base_u)
        merged_u["n_staves"] = len(comb_staves)
        merged_u["measures"] = [ms_by_gm[gm] for gm in gm_order]
        merged_s4a[merged_job.unit_key] = {
            **(s4a_by_unit.get(base_job.unit_key) or {}),
            "staves_matched": comb_s4a_staves,
        }
        merged_items.append((merged_job, merged_u))
        max_staves = max(max_staves, len(comb_staves))

    return merged_items, merged_s4a, max_staves


def compile_preview_musicxml(
    step2: dict[str, Any],
    jobs: list[Step4UnitJob],
    step4c_doc: dict[str, Any],
    out_dir: Path,
    step4a_doc: dict[str, Any] | None = None,
    *,
    trust_mode: str = "vlm_first",
    normalize_playback_terms: bool = True,
) -> list[dict[str, Any]]:
    """Compile verified units grouped by track_id into playable MusicXML 4.0 preview file(s)."""
    meta2 = step2.get("metadata") or {}
    tracks_by_id = {str(t.get("track_id")): t for t in (step2.get("tracks") or []) if t.get("track_id")}
    job_by_key = {j.unit_key: j for j in jobs}
    if step4a_doc is None:
        step4a_doc = load_json_if_exists(out_dir / "step4a_copista.json") or {}
    s4a_by_unit = {str(u.get("unit_key")): u for u in (step4a_doc.get("units") or []) if u.get("unit_key")}

    grouped: dict[str, list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
    for u in step4c_doc.get("units") or []:
        uk = str(u.get("unit_key") or "")
        if uk not in job_by_key:
            continue
        job = job_by_key[uk]
        tk = "|".join(job.track_ids) or "P01"
        grouped.setdefault(tk, []).append((job, u))

    track_order = {str(t.get("track_id")): idx for idx, t in enumerate(step2.get("tracks") or []) if t.get("track_id")}
    sorted_tks = sorted(
        grouped.keys(),
        key=lambda tk: track_order.get(tk.split("|")[0], 9999),
    )

    # Split non-grand 1-staff divisi orchestral parts sharing a track_id (e.g. Solo Violin + Violins I)
    # into separate 1-staff parts so notation software never treats them as a 2-staff piano grand staff.
    expanded_groups: list[tuple[str, str, str, list[tuple[Step4UnitJob, dict[str, Any]]]]] = []
    for tk in sorted_tks:
        items = grouped[tk]
        items.sort(key=lambda pair: (pair[0].page_no, pair[0].system_idx, pair[0].unit_idx))
        first_job = items[0][0]
        t_info = tracks_by_id.get(first_job.track_ids[0]) if first_job.track_ids else {}
        base_name = str((t_info or {}).get("name") or first_job.canonical_instrument or first_job.label_zh or tk)
        base_pid = first_job.track_ids[0] if first_job.track_ids else "P1"

        by_sys: dict[tuple[int, int], list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
        for pair in items:
            by_sys.setdefault((pair[0].page_no, pair[0].system_idx), []).append(pair)
        max_per_sys = max((len(v) for v in by_sys.values()), default=1)
        has_grand = any(j.is_grand or j.n_staves > 1 for j, _ in items)

        if max_per_sys > 1 and not has_grand:
            slots: dict[int, list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
            for sk in sorted(by_sys.keys()):
                grp = sorted(by_sys[sk], key=lambda p: min((st.y0 for st in p[0].staves), default=0.0))
                for s_idx, pair in enumerate(grp):
                    slots.setdefault(s_idx, []).append(pair)
            for s_idx in sorted(slots.keys()):
                sub_items = slots[s_idx]
                sub_pid = f"{base_pid}_{s_idx + 1}"
                sub_tk = f"{tk}_{s_idx + 1}"
                sub_name = f"{base_name} ({s_idx + 1})"
                expanded_groups.append((sub_tk, sub_pid, sub_name, sub_items))
        else:
            expanded_groups.append((tk, base_pid, base_name, items))

    from app.i18n import export_filename_tags, sanitize_filename_part
    from app.paths import fs_path, safe_stem_cap

    raw_pdf_p = str(step2.get("pdf_path") or "").strip()
    raw_stem = Path(raw_pdf_p).stem if raw_pdf_p else re.sub(r"_\d{8}_\d{6}_[0-9a-fA-F]{6,}$", "", out_dir.parent.name)
    export_stem = safe_stem_cap(re.sub(r'[\\/:*?"<>|]+', "_", raw_stem).strip(" ._") or "score", max_len=40)
    _ftags = export_filename_tags()
    status_tag = sanitize_filename_part(
        _ftags["playback_normalized"] if normalize_playback_terms else _ftags["original_text"]
    )
    step4_draft_tag = sanitize_filename_part(_ftags["step4_draft"])
    step4_prefix_tag = sanitize_filename_part(_ftags["step4_prefix"])
    step4_full_tag = sanitize_filename_part(_ftags["step4_draft_full"])
    for old_xml in fs_path(out_dir).glob("*.musicxml"):
        fs_path(old_xml).unlink(missing_ok=True)

    outputs: list[dict[str, Any]] = []
    part_specs_all: list[dict[str, Any]] = []
    single_track = len(expanded_groups) == 1

    for tk, part_id, part_name, items in expanded_groups:
        items.sort(key=lambda pair: (pair[0].page_no, pair[0].system_idx, pair[0].unit_idx))
        items, eff_s4a, n_staves = _merge_same_system_track_units(items, s4a_by_unit)
        first_job = items[0][0]
        t_info = tracks_by_id.get(first_job.track_ids[0]) if first_job.track_ids else {}

        init_staves, all_ms = _inject_detected_clefs_into_measures(items, eff_s4a, trust_mode=trust_mode)
        # If any system expanded to extra staves (e.g. 3-staff piano), pad init_staves & add measure_rest on empty extra staves
        if n_staves > len(init_staves):
            base_fifths = init_staves[0]["key_fifths"] if init_staves else 0
            extra_clefs: dict[int, str] = {}
            for j_it, _ in items:
                for st_p in j_it.staves:
                    if st_p.staff_local_idx > len(init_staves) and st_p.staff_local_idx not in extra_clefs:
                        extra_clefs[st_p.staff_local_idx] = st_p.clef or "F4"
            for st_num in range(len(init_staves) + 1, n_staves + 1):
                init_staves.append({"clef": extra_clefs.get(st_num, "F4"), "key_fifths": base_fifths})
            for m in all_ms:
                used_staves = {int(v.get("default_staff") or 1) for v in (m.get("voices") or [])}
                for st_num in range(1, n_staves + 1):
                    if st_num not in used_staves:
                        m.setdefault("voices", []).append({
                            "voice": (st_num - 1) * 4 + 1,
                            "default_staff": st_num,
                            "events": [{"kind": "measure_rest", "staff": st_num}],
                        })
        all_ms.sort(key=lambda m: int(m.get("global_m") or 0))

        trans_segs = list((t_info or {}).get("transposition_segments") or [])
        trans_cfg = trans_segs[0] if trans_segs else None

        track_family = str((t_info or {}).get("family") or "").strip().lower()
        midi_prog, inst_sound = lookup_instrument_timbre(
            part_name,
            canonical=first_job.canonical_instrument,
            label_zh=first_job.label_zh,
            family=track_family,
            is_unpitched=first_job.is_unpitched,
        )

        st_type_low = str(first_job.staff_type or "").strip().lower()
        eff_staff_lines = (
            1 if st_type_low == "1-line"
            else (int(first_job.tab_lines) if st_type_low == "tab" and int(first_job.tab_lines or 0) > 0 else 5)
        )
        spec = {
            "part_id": part_id,
            "part_name": part_name,
            "metadata": {
                "title": str(meta2.get("title") or "").strip(),
                "composer": meta2.get("composer_visible") or "",
                "part_name": part_name,
                "midi_program": midi_prog,
                "instrument_sound": inst_sound,
            },
            "n_staves": n_staves,
            "is_unpitched": first_job.is_unpitched,
            "staff_type": first_job.staff_type,
            "is_drum_kit": st_type_low == "drum-kit",
            "tab_lines": int(first_job.tab_lines or 0),
            "staff_lines": eff_staff_lines,
            "staves": init_staves,
            "transpose": trans_cfg,
            "contemporary_extension": bool(first_job.contemporary_extension),
            "measures": all_ms,
        }
        part_specs_all.append(spec)

        from app.step4_omr.xml_compiler import build_source_layout_plan
        step3_doc_p = load_json_if_exists(out_dir.parent / "step3_page_layout.json")
        single_lp = build_source_layout_plan(step3_doc_p, [spec]) if single_track else None
        xml_str, report = build_musicxml(
            spec,
            normalize_playback_terms=normalize_playback_terms,
            layout_plan=single_lp,
        )
        fname = (
            f"{export_stem}_{step4_draft_tag}_{status_tag}.musicxml"
            if single_track
            else f"{export_stem}_{step4_prefix_tag}_{tk.replace('|', '_')}.musicxml"
        )
        xml_path = out_dir / fname
        fs_path(xml_path).write_text(xml_str, encoding="utf-8")
        outputs.append({
            "track_key": tk,
            "part_name": part_name,
            "xml_path": str(xml_path),
            "report": report,
        })

    if len(part_specs_all) > 1:
        from app.step4_omr.xml_compiler import build_source_layout_plan
        step3_doc_p = load_json_if_exists(out_dir.parent / "step3_page_layout.json")
        full_lp = build_source_layout_plan(step3_doc_p, part_specs_all)
        full_meta = {
            "title": str(meta2.get("title") or "").strip(),
            "composer": meta2.get("composer_visible") or "",
            "contemporary_extension": any(bool(s.get("contemporary_extension")) for s in part_specs_all),
        }
        full_xml, full_report = build_multipart_musicxml(
            full_meta, part_specs_all, normalize_playback_terms=normalize_playback_terms, layout_plan=full_lp
        )
        full_path = out_dir / f"{export_stem}_{step4_full_tag}_{status_tag}.musicxml"
        fs_path(full_path).write_text(full_xml, encoding="utf-8")
        outputs.append({
            "track_key": "FULL_SCORE",
            "part_name": f"Full Score ({len(part_specs_all)} parts)",
            "xml_path": str(full_path),
            "report": full_report,
        })

    return outputs


def summarize_dry_run_plan(
    jobs: list[Step4UnitJob],
    step4a_doc: dict[str, Any],
) -> dict[str, Any]:
    """Build zero-cost API call count preview across 'low', 'high', and 'max' presets from 4a telemetry."""
    s4a_by_unit = {str(u.get("unit_key")): u for u in (step4a_doc.get("units") or []) if u.get("unit_key")}
    skip_u = eco_local_u = 0
    simple_u = dense_1s_u = dense_ms_u = 0
    simple_w = dense_1s_w = dense_ms_w = total_w = 0
    low_skip_u = low_simple_single_w = low_dense_w = 0
    non_empty_bars = 0

    low_batches, low_batched_keys = plan_low_multi_strip_batches(jobs, s4a_by_unit, eco_local_fastpath=True)

    for j in jobs:
        u4a = s4a_by_unit.get(j.unit_key) or {}
        ms = list(u4a.get("measures") or [])
        rec_tier = str(u4a.get("recommended_tier") or "dense").strip().lower()
        density_by_m = {int(m.get("global_m") or idx): (m.get("density") or {}) for idx, m in enumerate(ms, start=1)}
        low_tier, _ = classify_unit_density_tier(j, density_by_m, relaxed=True)
        nw = max(1, len(u4a.get("reading_windows") or j.windows or [1]))
        total_w += nw
        for m in ms:
            if int((m.get("density") or {}).get("note_count") or 0) > 0:
                non_empty_bars += 1

        # High-tier accounting
        if rec_tier == "skip":
            skip_u += 1
        elif rec_tier == "simple":
            simple_u += 1
            simple_w += nw
        else:
            if j.n_staves == 1 and not j.is_grand:
                dense_1s_u += 1
                dense_1s_w += nw
            else:
                dense_ms_u += 1
                dense_ms_w += nw

        # Low-tier accounting (relaxed true-density + multi-strip batching + eco local fastpath)
        if low_tier == "skip":
            low_skip_u += 1
            continue
        is_eco_loc = (
            bool(u4a.get("eco_local_eligible"))
            if "eco_local_eligible" in u4a
            else check_strict_local_fastpath(j, ms)
        )
        if is_eco_loc:
            eco_local_u += 1
            continue
        if j.unit_key in low_batched_keys:
            continue
        if low_tier == "simple":
            low_simple_single_w += nw
        else:
            low_dense_w += nw

    return {
        "units_total": len(jobs),
        "windows_total": total_w,
        "presets": {
            "local": {
                "zero_api_units": len(jobs),
                "fast_model_calls": 0,
                "strong_model_calls": 0,
                "strong_thinking": "none",
            },
            "low": {
                "zero_api_units": low_skip_u + eco_local_u,
                "zero_api_skip": low_skip_u,
                "zero_api_local_copista": eco_local_u,
                "fast_model_calls": len(low_batches) + low_simple_single_w + low_dense_w,
                "fast_batch_calls": len(low_batches),
                "fast_batched_units": len(low_batched_keys),
                "strong_model_calls": 0,
                "strong_thinking": "none",
            },
            "high": {
                "zero_api_units": skip_u,
                "fast_model_calls": simple_w,
                "strong_model_calls": dense_1s_w + dense_ms_w,
                "strong_1staff_low_calls": dense_1s_w,
                "strong_multistaff_medium_calls": dense_ms_w,
            },
            "max": {
                "zero_api_units": 0,
                "strong_model_calls": total_w + non_empty_bars,
                "pass1_whole_strip_calls": total_w,
                "pass2_single_bar_calls": non_empty_bars,
                "fast_model_calls": 0,
                "thinking": "medium (2-pass + deep Ghost)",
            },
        },
    }


def run_step4_pipeline(
    run_dir: Path | str,
    *,
    pages: str | None = None,
    track_id: str | None = None,
    unit_keys: set[str] | None = None,
    stages: set[str] | None = None,
    dual_image: bool = True,
    preset: str | None = None,
    tier: str = "dense",
    density_routing: bool | None = None,
    model_4b: str | None = None,
    model_dense: str | None = None,
    model_simple: str | None = None,
    model_4c: str | None = None,
    enable_thinking: bool | None = None,
    trust_mode: str | None = None,
    max_workers: int = 4,
    max_ghost_rounds: int | None = None,
    enable_ghost_lookback: bool = True,
    skip_all_rest: bool = False,
    normalize_playback_terms: bool = True,
    dry_run: bool = False,
    force: bool = False,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Run selected Step 4 stages (4a, 4b, 4c) and emit preview MusicXML + metrics."""
    t_total = time.perf_counter()
    active_stages = {"4a"} if dry_run else (stages or {"4a", "4b", "4c"})
    rd = Path(run_dir)
    out_dir = rd / "step4_omr"
    out_dir.mkdir(parents=True, exist_ok=True)

    _last_pct = 0

    def _emit_prog(stage: str, label: str, done: int = 0, total: int = 0, pct: int = 0, detail: str = "") -> None:
        nonlocal _last_pct
        if progress_cb is None:
            return
        clamped = max(_last_pct, min(100, int(pct)))
        _last_pct = clamped
        try:
            progress_cb({
                "stage": stage,
                "label": label,
                "detail": detail,
                "done": int(done),
                "total": int(total),
                "pct": clamped,
            })
        except Exception:
            pass

    _emit_prog("init", "正在加载切片数据", 0, 0, 2)

    cfg = load_config(mask_key=False)
    p_cfg = resolved_step4_preset(cfg, preset_override=preset)
    dense_slot = dict(p_cfg["dense_slot"])
    simple_slot = dict(p_cfg["simple_slot"])

    eff_routing = p_cfg["density_routing"] if density_routing is None else bool(density_routing)
    eco_local = bool(p_cfg["eco_local_fastpath"]) if density_routing is None else False
    all_fast = bool(p_cfg.get("all_fast_model", False))
    eff_dual_image = bool(dual_image) and bool(p_cfg.get("dual_image", True))
    if model_simple and model_simple.strip():
        simple_slot["model"] = model_simple.strip()
    if all_fast:
        # Ultra-fast draft mode ('low'): all units use the fast model (no thinking, single anchored image, 0 Ghost API calls)
        fast_m_eff = simple_slot["model"] or (model_dense or "").strip() or dense_slot["model"]
        simple_slot["model"] = fast_m_eff
        dense_slot = {"tier": "simple", "model": fast_m_eff, "enable_thinking": False, "trust_mode": "balanced"}
    else:
        if model_dense and model_dense.strip():
            dense_slot["model"] = model_dense.strip()
        elif model_4b and model_4b.strip() and not eff_routing:
            dense_slot["model"] = model_4b.strip()
    if enable_thinking is not None:
        dense_slot["enable_thinking"] = bool(enable_thinking)

    slot = simple_slot if tier == "simple" else dense_slot
    eff_model_4b = (model_4b or "").strip() or (dense_slot["model"] if eff_routing else slot["model"]) or None
    eff_model_4c = (model_4c or "").strip() or dense_slot["model"] or eff_model_4b
    eff_thinking = slot["enable_thinking"] if enable_thinking is None else bool(enable_thinking)
    eff_thinking_4c = dense_slot["enable_thinking"] if eff_routing else eff_thinking
    eff_ghost_rounds = int(p_cfg["ghost_max_rounds"]) if max_ghost_rounds is None else int(max_ghost_rounds)
    eff_ghost_lookback = bool(enable_ghost_lookback) and (eff_ghost_rounds > 0)
    eff_trust = (
        str(trust_mode).strip().lower()
        if trust_mode and str(trust_mode).strip().lower() in ("vlm_first", "balanced")
        else slot["trust_mode"]
    )

    step2, step3, jobs = load_step4_jobs(rd, pages=pages, track_id=track_id, unit_keys=unit_keys)
    if not jobs:
        avail_pnos = [int(p.get("page_no") or 0) for p in (step3.get("pages") or []) if int(p.get("page_no") or 0) > 0]
        avail_str = ",".join(str(x) for x in avail_pnos) if avail_pnos else "无"
        raise RuntimeError(
            f"未匹配到可识谱单元（所填页码={pages!r}，当前任务实际包含原谱第 {avail_str} 页；页码范围留空即可识别全部切片页）"
        )

    metrics: dict[str, Any] = {
        "schema_version": "step4_metrics_v1",
        "run_dir": str(rd),
        "layout_run_id": jobs[0].layout_run_id,
        "pages_filter": pages,
        "track_filter": track_id,
        "units_selected": len(jobs),
        "stages": sorted(active_stages),
        "config": {
            "preset": p_cfg["preset"],
            "dual_image": eff_dual_image,
            "tier": slot["tier"],
            "density_routing": eff_routing,
            "eco_local_fastpath": eco_local,
            "trust_mode": eff_trust,
            "model_4b": eff_model_4b,
            "model_dense": dense_slot["model"],
            "model_simple": simple_slot["model"],
            "model_4c": eff_model_4c,
            "dense_1staff_effort": p_cfg["dense_1staff_effort"],
            "dense_multistaff_effort": p_cfg["dense_multistaff_effort"],
            "enable_thinking": eff_thinking,
            "enable_thinking_4c": eff_thinking_4c,
            "ghost_thinking_effort": p_cfg["ghost_thinking_effort"],
            "ghost_hard_errors_only": p_cfg["ghost_hard_errors_only"],
            "max_workers": max_workers,
            "max_ghost_rounds": eff_ghost_rounds,
            "enable_ghost_lookback": enable_ghost_lookback,
            "skip_all_rest": skip_all_rest,
            "dry_run": dry_run,
        },
    }

    # 4a
    if "4a" in active_stages:
        lo_4a, hi_4a = (5, 98) if dry_run else (4, 15)
        _emit_prog("prep", "正在预分析谱面", 0, len(jobs), lo_4a)

        def _cb_4a(done_n: int, tot_n: int, unit_lbl: str) -> None:
            frac = (done_n / max(1, tot_n))
            pct = lo_4a + int(round((hi_4a - lo_4a) * frac))
            _emit_prog("prep", "正在预分析谱面", done_n, tot_n, pct, unit_lbl)

        step4a_doc, stats_4a = run_step4a(rd, jobs, force=force, skip_all_rest=skip_all_rest, progress_cb=_cb_4a)
        metrics["step4a"] = stats_4a
    else:
        step4a_doc = load_json_if_exists(out_dir / "step4a_copista.json") or {"units": []}

    metrics["dry_run_plan"] = summarize_dry_run_plan(jobs, step4a_doc)
    if dry_run:
        _emit_prog("done", "调用次数预估完成", len(jobs), len(jobs), 100)
        metrics["total_elapsed_sec"] = round(time.perf_counter() - t_total, 2)
        return metrics

    # 4b
    step4b_doc: dict[str, Any] = {"units": []}
    if "4b" in active_stages:
        lo_4b, hi_4b = 15, 82
        _emit_prog("read", "正在识谱", 0, len(jobs), lo_4b)

        def _cb_4b(done_n: int, tot_n: int, unit_lbl: str) -> None:
            frac = (done_n / max(1, tot_n))
            pct = lo_4b + int(round((hi_4b - lo_4b) * frac))
            _emit_prog("read", "正在识谱", done_n, tot_n, pct, unit_lbl)

        if p_cfg.get("local_only"):
            from app.step4_omr.local_reader import run_step4b_local

            step4b_doc, stats_4b = run_step4b_local(
                rd,
                jobs,
                step4a_doc,
                progress_cb=_cb_4b,
            )
        elif p_cfg.get("max_two_pass") and density_routing is None:
            step4b_doc, stats_4b = run_step4b_max_two_pass(
                rd,
                jobs,
                step4a_doc,
                dual_image=dual_image,
                model_override=eff_model_4b,
                enable_thinking=eff_thinking,
                trust_mode=eff_trust,
                max_workers=max_workers,
                force=force,
                progress_cb=_cb_4b,
            )
        else:
            step4b_doc, stats_4b = run_step4b(
                rd,
                jobs,
                step4a_doc,
                dual_image=eff_dual_image,
                model_override=eff_model_4b,
                enable_thinking=eff_thinking,
                trust_mode=eff_trust,
                density_routing=eff_routing,
                relaxed_density_tier=bool(p_cfg.get("relaxed_density_tier", False)),
                batch_simple_strips=bool(p_cfg.get("batch_simple_strips", False)),
                eco_local_fastpath=eco_local,
                dense_slot=dense_slot,
                simple_slot=simple_slot,
                dense_1staff_effort=p_cfg["dense_1staff_effort"],
                dense_multistaff_effort=p_cfg["dense_multistaff_effort"],
                max_workers=max_workers,
                force=force,
                progress_cb=_cb_4b,
            )
        metrics["step4b"] = stats_4b
    else:
        fused_p = out_dir / "step4b_max_fused.json"
        if p_cfg.get("max_two_pass") and fused_p.exists():
            step4b_doc = load_json_if_exists(fused_p) or {"units": []}
        else:
            step4b_doc = load_json_if_exists(out_dir / "step4b_vlm_raw.json") or {"units": []}

    # 4c + preview XML
    xml_outputs: list[dict[str, Any]] = []
    if "4c" in active_stages:
        lo_4c, hi_4c = 82, 94
        _emit_prog("verify", "正在复核修正", 0, len(jobs), lo_4c)

        def _cb_4c(done_n: int, tot_n: int, unit_lbl: str) -> None:
            frac = (done_n / max(1, tot_n))
            pct = lo_4c + int(round((hi_4c - lo_4c) * frac))
            _emit_prog("verify", "正在复核修正", done_n, tot_n, pct, unit_lbl)

        step4c_doc, stats_4c = run_step4c(
            rd,
            jobs,
            step4a_doc,
            step4b_doc,
            max_rounds=eff_ghost_rounds,
            model_override=eff_model_4c,
            enable_thinking=eff_thinking_4c,
            thinking_effort=p_cfg["ghost_thinking_effort"],
            hard_errors_only=p_cfg["ghost_hard_errors_only"],
            enable_ghost_lookback=eff_ghost_lookback,
            bar_only_crop=bool(p_cfg.get("ghost_bar_only", False)),
            max_workers=max_workers,
            force=force,
            progress_cb=_cb_4c,
        )
        metrics["step4c"] = stats_4c
        _emit_prog("export", "正在生成乐谱", 0, 1, 95)
        xml_outputs = compile_preview_musicxml(
            step2,
            jobs,
            step4c_doc,
            out_dir,
            step4a_doc=step4a_doc,
            trust_mode=eff_trust,
            normalize_playback_terms=normalize_playback_terms,
        )
        metrics["xml_outputs"] = [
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
        ]
        # Auto-run Step 5 full-score alignment, de-condensing, cross-page stitching & part export ($0, <1s)
        try:
            from app.step5_synth import run_step5_synthesis

            _emit_prog("export", "正在终合整曲总谱", 1, 1, 98)
            metrics["step5"] = run_step5_synthesis(
                rd, trust_mode=eff_trust, normalize_playback_terms=normalize_playback_terms
            )
        except Exception as exc:
            metrics["step5_error"] = str(exc)
        _emit_prog("export", "正在生成乐谱", 1, 1, 99)

    metrics["total_elapsed_sec"] = round(time.perf_counter() - t_total, 2)
    atomic_write_json(out_dir / "step4_metrics.json", metrics)
    _emit_prog("done", "已完成", len(jobs), len(jobs), 100)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 4 OMR pipeline (4a Copista + 4b VLM + 4c Verify/Ghost).")
    parser.add_argument("--run-dir", required=True, help="Directory containing step2_roster.json and step3_page_layout.json")
    parser.add_argument("--pages", default=None, help="Page range filter, e.g. '1' or '1-2'")
    parser.add_argument("--track", default=None, help="Optional track_id filter, e.g. 'P01'")
    parser.add_argument("--units", default=None, help="Optional comma-separated unit_keys filter, e.g. 'p001_s01_u01,p001_s02_u02'")
    parser.add_argument("--stages", default="4a,4b,4c", help="Comma-separated stages to run: 4a,4b,4c")
    parser.add_argument("--preset", choices=["low", "high", "max"], default=None, help="Quality preset: low / high / max")
    parser.add_argument("--dry-run", action="store_true", help="Run 4a locally ($0) and print eco/high/max API call counts without calling any LLM")
    parser.add_argument("--single-image", action="store_true", help="Send only 1 anchored image per 4b window instead of 2")
    parser.add_argument("--tier", choices=["dense", "simple"], default="dense", help="Select Step 4 API slot ('dense' or 'simple')")
    parser.add_argument("--density-routing", action="store_true", help="Force-enable 3-tier strip density router")
    parser.add_argument("--trust-mode", choices=["auto", "vlm_first", "balanced"], default="auto", help="Model vs 4a trust priority")
    parser.add_argument("--model-4b", default=None, help="Override vision model for 4b (single-model mode)")
    parser.add_argument("--model-dense", default=None, help="Override strong model for 'dense' tier (and default 4c Ghost)")
    parser.add_argument("--model-simple", default=None, help="Override fast model for 'simple' tier")
    parser.add_argument("--model-4c", default=None, help="Override vision model for 4c Ghost review")
    parser.add_argument("--thinking", action="store_true", help="Force enable model thinking/reasoning mode for dense/4b & 4c")
    parser.add_argument("--no-thinking", action="store_true", help="Force disable model thinking/reasoning mode")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent units for Step 4b")
    parser.add_argument("--max-ghost-rounds", type=int, default=None, help="Override max Ghost lookback rounds per flagged measure")
    parser.add_argument("--no-ghost", action="store_true", help="Disable 4c Ghost lookback API calls (deterministic check only)")
    parser.add_argument("--skip-all-rest", action="store_true", help="Skip 4a/4b on all_rest units")
    parser.add_argument("--no-normalize-playback-terms", action="store_true", help="Keep original text terms without converting into playable MusicXML notations")
    parser.add_argument("--force", action="store_true", help="Ignore cached Step 4 JSON outputs and recompute")
    args = parser.parse_args()

    stages_set = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    unit_keys_set = {u.strip() for u in args.units.split(",") if u.strip()} if args.units else None
    thinking_ov = True if args.thinking else (False if args.no_thinking else None)
    trust_ov = None if args.trust_mode == "auto" else args.trust_mode
    routing_ov = True if args.density_routing else None
    metrics = run_step4_pipeline(
        args.run_dir,
        pages=args.pages,
        track_id=args.track,
        unit_keys=unit_keys_set,
        stages=stages_set,
        dual_image=not args.single_image,
        preset=args.preset,
        tier=args.tier,
        density_routing=routing_ov,
        model_4b=args.model_4b,
        model_dense=args.model_dense,
        model_simple=args.model_simple,
        model_4c=args.model_4c,
        enable_thinking=thinking_ov,
        trust_mode=trust_ov,
        max_workers=args.max_workers,
        max_ghost_rounds=args.max_ghost_rounds,
        enable_ghost_lookback=not args.no_ghost,
        skip_all_rest=args.skip_all_rest,
        normalize_playback_terms=not bool(args.no_normalize_playback_terms),
        dry_run=args.dry_run,
        force=args.force,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
