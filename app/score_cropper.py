"""Step 3: Exact Non-Rectangular Per-Staff Cropping & System-Wide Global Measure Grid.

Consumes a verified `step2_roster.json` and produces:
  1. `step3_page_layout.json` — authoritative crop units, global measure numbering (`M1..M_total`),
     pixel `measure_boxes`, and clean/ghost/window crop paths.
  2. Dual per-unit strip images (0 API calls, pure local OpenCV/PIL):
     - `clean` (for local Copista-28m): 100% of this unit's ink (ledger lines, stems, beams, slurs,
       dynamics) kept intact; neighbor staves' lines and notes cleanly erased to local paper color.
     - `ghost` (for Vision LLM Step 4b): owned ink 100% crisp black, neighbor ink faded to ~18%
       light grey, ambiguous corridor text preserved at ~70% dark grey, plus top global measure bar.
  3. Overlapping 2-4 measure window crops (with clef+key-sig reminder strip prepended on mid-system
     windows so VLM never forgets the active clef or key signature).
  4. Full-page visual inspection overlay (`page_XXX_grid.jpg`) showing orange global measure lines
     and crop-unit brackets (grand-staff pairs combined; split divisi staves strictly separate).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.score_roster import (
    _load_badge_font,
    _load_zh_font,
    _norm_text,
    classify_string_group,
    format_staff_zh_label,
)

# Only genuine multi-hand / keyboard / harp instruments combine into a grand-staff crop unit.
# Split divisi strings/winds/brass are NEVER combined into grand-staff crops.
_GRAND_STAFF_ELIGIBLE_FAMILIES = (
    "piano", "klavier", "harp", "harpe", "harfe", "arpa",
    "celest", "organ", "orgue", "orgel", "electone", "electronic organ", "stagea",
    "harpsichord", "clavecin", "harmonium", "accordion",
    "keyboard", "synthesizer",
    "marimba", "vibraphone", "cimbalom", "双排键", "电子管风琴", "管风琴", "エレクトーン",
)

# 3-staff and 4-staff multi-manual + pedal grouping is STRICTLY reserved for Organ & Electone!
_MULTI_GRAND_3_4_FAMILIES = (
    "organ", "orgue", "orgel", "organo", "орган", "管风琴",
    "electone", "electronic organ", "stagea", "エレクトーン",
    "双排键", "电子管风琴", "电子风琴",
)


def _is_grand_eligible_staff(st: dict[str, Any]) -> bool:
    txt = _norm_text(
        " ".join(
            [str(st.get("canonical_instrument") or ""), str(st.get("raw_label") or ""), str(st.get("grand_staff_group") or "")]
            + [str(x) for x in (st.get("players") or [])]
        )
    )
    return any(k in txt for k in _GRAND_STAFF_ELIGIBLE_FAMILIES)


def _is_organ_or_electone_staff(st: dict[str, Any]) -> bool:
    txt = (
        " ".join(
            [str(st.get("canonical_instrument") or ""), str(st.get("raw_label") or ""), str(st.get("grand_staff_group") or "")]
            + [str(x) for x in (st.get("players") or [])]
        )
    ).lower()
    return any(k in txt for k in _MULTI_GRAND_3_4_FAMILIES)


def _collect_authoritative_grand_specs(roster: dict[str, Any]) -> tuple[set[str], set[str], set[tuple[str, ...]]]:
    """Derive authoritative grand-staff instruments from global `tracks` AND Page 1 (earliest active music page),
    so continuation pages with missing `grand_staff_group` still pair Piano/Harp (2-staff) and Organ/Electone
    (2/3/4-staff) cleanly, while split divisi staves are NEVER merged."""
    grand_tids: set[str] = set()
    grand_insts: set[str] = set()
    grand_player_sigs: set[tuple[str, ...]] = set()

    for tr in (roster.get("tracks") or []):
        if not isinstance(tr, dict):
            continue
        if str(tr.get("staff_type") or "") not in ("grand-2", "grand-3", "grand-4"):
            continue
        cname = _norm_text(str(tr.get("canonical_instrument") or tr.get("name") or ""))
        if not any(k in cname for k in _GRAND_STAFF_ELIGIBLE_FAMILIES):
            continue
        if tr.get("track_id"):
            grand_tids.add(str(tr["track_id"]))
        if cname:
            grand_insts.add(cname)
        mems = tuple(_norm_text(str(m)) for m in (tr.get("members") or []) if str(m).strip())
        if mems:
            grand_player_sigs.add(mems)

    # Also inspect the earliest active music page (Page 1 of music) for explicit grand_staff_group groups
    pages = sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no", 0)))
    first_music = next((p for p in pages if not p.get("excluded") and (p.get("resolved_staves") or [])), None)
    if first_music:
        by_gsg: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for st in (first_music.get("resolved_staves") or []):
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            gsg = str(st.get("grand_staff_group") or "").strip().lower()
            if gsg and _is_grand_eligible_staff(st):
                by_gsg.setdefault((int(st.get("system_idx", 1)), gsg), []).append(st)
        for members in by_gsg.values():
            if len(members) >= 2:
                for st in members:
                    for tid in (st.get("track_ids") or []):
                        grand_tids.add(str(tid))
                    cn = _norm_text(str(st.get("canonical_instrument") or ""))
                    if cn:
                        grand_insts.add(cn)
                    psig = tuple(_norm_text(str(p)) for p in (st.get("players") or []) if str(p).strip())
                    if psig:
                        grand_player_sigs.add(psig)

    return grand_tids, grand_insts, grand_player_sigs


def _group_system_staves_into_units(
    sys_staves: list[dict[str, Any]],
    grand_tids: set[str],
    grand_insts: set[str],
    grand_player_sigs: set[tuple[str, ...]],
    *,
    score_mode: str = "transposing",
    uses_key_signatures: bool = True,
    enable_band_extension: bool = False,
) -> list[dict[str, Any]]:
    """Group staves within one system into CropUnits.
    - Genuine grand-staff instruments (Piano/Harp/Celesta...) are paired into ONE `grand-2` unit.
    - ONLY Organ (管风琴) and Electone (双排键/电子管风琴) may group into `grand-3` (Upper+Lower+Pedal)
      or `grand-4` (3 Manuals + Pedal) units so cross-manual beams and registration marks stay intact!
    - Split divisi staves (e.g. Violins I 一声部 & 二声部, Horn 1-2 & 3-4) stay strictly separate `single` units!"""
    ordered = sorted(sys_staves, key=lambda s: float(s["y0"]))
    units: list[dict[str, Any]] = []
    i = 0
    n = len(ordered)

    def _matches_grand_member(base_st: dict[str, Any], cand_st: dict[str, Any], allow_org_multi: bool) -> bool:
        if not (_is_grand_eligible_staff(base_st) and _is_grand_eligible_staff(cand_st)):
            return False
        if allow_org_multi and not (_is_organ_or_electone_staff(base_st) and _is_organ_or_electone_staff(cand_st)):
            return False
        gsg1 = str(base_st.get("grand_staff_group") or "").strip().lower()
        gsg2 = str(cand_st.get("grand_staff_group") or "").strip().lower()
        tids1 = {str(t) for t in (base_st.get("track_ids") or [])}
        tids2 = {str(t) for t in (cand_st.get("track_ids") or [])}
        psig1 = tuple(_norm_text(str(p)) for p in (base_st.get("players") or []) if str(p).strip())
        psig2 = tuple(_norm_text(str(p)) for p in (cand_st.get("players") or []) if str(p).strip())
        cn1 = _norm_text(str(base_st.get("canonical_instrument") or ""))
        cn2 = _norm_text(str(cand_st.get("canonical_instrument") or ""))

        same_explicit_gsg = bool(gsg1 and gsg1 == gsg2)
        same_grand_tid = bool((tids1 & tids2) & grand_tids)
        same_grand_players = bool(psig1 and psig1 == psig2 and (psig1 in grand_player_sigs or cn1 in grand_insts or allow_org_multi))
        same_grand_canon_unlabeled = bool(
            (not gsg1 and not gsg2)
            and cn1 and cn1 == cn2
            and (cn1 in grand_insts or allow_org_multi)
            and (not psig1 or not psig2 or psig1 == psig2)
        )
        return same_explicit_gsg or same_grand_tid or same_grand_players or same_grand_canon_unlabeled

    def _matches_tab_pair(upper_st: dict[str, Any], lower_st: dict[str, Any]) -> bool:
        if not enable_band_extension:
            return False
        ut = str(upper_st.get("staff_type") or "5-line").strip().lower()
        lt = str(lower_st.get("staff_type") or "5-line").strip().lower()
        if ut != "5-line" or lt != "tab":
            return False
        gsg1 = str(upper_st.get("grand_staff_group") or "").strip().lower()
        gsg2 = str(lower_st.get("grand_staff_group") or "").strip().lower()
        if gsg1 and gsg1 == gsg2:
            return True
        tids1 = {str(t) for t in (upper_st.get("track_ids") or []) if str(t).strip()}
        tids2 = {str(t) for t in (lower_st.get("track_ids") or []) if str(t).strip()}
        if tids1 and (tids1 & tids2):
            return True
        psig1 = tuple(_norm_text(str(p)) for p in (upper_st.get("players") or []) if str(p).strip())
        psig2 = tuple(_norm_text(str(p)) for p in (lower_st.get("players") or []) if str(p).strip())
        return bool(psig1 and psig1 == psig2)

    while i < n:
        st = ordered[i]
        paired: list[dict[str, Any]] = [st]
        is_tab_pair_unit = False

        if (i + 1) < n and _matches_tab_pair(st, ordered[i + 1]):
            paired.append(ordered[i + 1])
            is_tab_pair_unit = True
        elif _is_grand_eligible_staff(st):
            is_org_el = _is_organ_or_electone_staff(st)
            max_group_n = 4 if is_org_el else 2
            while len(paired) < max_group_n and (i + len(paired)) < n:
                nxt = ordered[i + len(paired)]
                # Only allow 3rd & 4th staves when BOTH are Organ / Electone!
                need_org_multi = (len(paired) >= 2)
                if _matches_grand_member(st, nxt, allow_org_multi=(is_org_el or need_org_multi)):
                    paired.append(nxt)
                else:
                    break

        is_grand_unit = len(paired) >= 2
        tab_lines_val: int | None = None
        if is_tab_pair_unit:
            tab_lines_val = int(paired[1].get("staff_lines") or 6)
            first_lbl = format_staff_zh_label(paired[0], ordered, score_mode=score_mode, uses_key_signatures=uses_key_signatures)
            clean_base = first_lbl.replace(" 五线", "").strip()
            unit_label = f"{clean_base}（五线+TAB·{tab_lines_val} 合切）"
        elif is_grand_unit:
            first_lbl = format_staff_zh_label(paired[0], ordered, score_mode=score_mode, uses_key_signatures=uses_key_signatures)
            clean_base = first_lbl
            for _suf in (" 右手", " 左手", " 上键盘", " 下键盘", " 脚键盘", " 手键盘1", " 手键盘2", " 手键盘3"):
                clean_base = clean_base.replace(_suf, "")
            if len(paired) == 3:
                unit_label = f"{clean_base}（三谱表合切）"
            elif len(paired) >= 4:
                unit_label = f"{clean_base}（四谱表合切）"
            else:
                unit_label = f"{clean_base}（大谱表合切）"
        else:
            if str(paired[0].get("staff_type") or "").strip().lower() == "tab":
                tab_lines_val = int(paired[0].get("staff_lines") or 6)
            unit_label = format_staff_zh_label(paired[0], ordered, score_mode=score_mode, uses_key_signatures=uses_key_signatures)

        # Detect true split-divisi staff ONLY when the EXACT SAME section/track occupies >= 2 separate staves
        # in the same system (never confuse Violins I + Violins II as split divisi, and ignore single-staff 'Div.'!).
        def _split_section_key(x: dict[str, Any]) -> tuple[str, str] | None:
            tids_x = [str(t).strip() for t in (x.get("track_ids") or []) if str(t).strip()]
            if len(tids_x) == 1:
                return ("tid", tids_x[0])
            ps_x = [str(p).strip() for p in (x.get("players") or []) if str(p).strip()]
            c_x = str(x.get("canonical_instrument") or "").strip()
            sg_x = (classify_string_group(ps_x[0]) if ps_x else None) or classify_string_group(c_x)
            return ("sg", sg_x) if sg_x else None

        is_split_divisi = False
        if not is_grand_unit:
            my_sk = _split_section_key(paired[0])
            if my_sk is not None:
                same_sec_cnt = sum(1 for x in ordered if _split_section_key(x) == my_sk)
                is_split_divisi = same_sec_cnt >= 2

        st_types_list = [str(s.get("staff_type") or "5-line") for s in paired]
        if is_tab_pair_unit:
            resolved_u_stype = "5-line+tab"
        elif all(t == "1-line" for t in st_types_list):
            resolved_u_stype = "1-line"
        elif all(t == "drum-kit" for t in st_types_list):
            resolved_u_stype = "drum-kit"
        elif all(t == "tab" for t in st_types_list):
            resolved_u_stype = "tab"
        else:
            resolved_u_stype = "5-line"

        units.append({
            "unit_kind": "tab-pair" if is_tab_pair_unit else (f"grand-{len(paired)}" if is_grand_unit else ("divisi_single" if is_split_divisi else "single")),
            "is_grand": is_grand_unit,
            "is_tab_pair": is_tab_pair_unit,
            "tab_lines": tab_lines_val,
            "is_split_divisi": is_split_divisi,
            "system_idx": int(paired[0].get("system_idx", 1)),
            "staff_ids": [int(s["staff_id"]) for s in paired],
            "staves": paired,
            "y0": min(float(s["y0"]) for s in paired),
            "y1": max(float(s["y1"]) for s in paired),
            "x0": min(float(s.get("x0") or 0.0) for s in paired),
            "x1": max(float(s.get("x1") or 0.0) for s in paired),
            "sp": float(np.median([float(s.get("sp") or 10.0) for s in paired])),
            "label_zh": unit_label,
            "canonical_instrument": str(paired[0].get("canonical_instrument") or ""),
            "players": list(dict.fromkeys(str(p) for s in paired for p in (s.get("players") or []))),
            "track_ids": list(dict.fromkeys(str(t) for s in paired for t in (s.get("track_ids") or []))),
            "all_rest": all(bool(s.get("all_rest", False)) for s in paired),
            "staff_types": st_types_list,
            "staff_type": resolved_u_stype,
            "is_unpitched": bool(
                resolved_u_stype in ("1-line", "drum-kit")
                or any(bool(s.get("is_unpitched")) for s in paired)
                or any(str(s.get("clef") or "").lower() in ("perc", "percussion", "unpitched", "none") for s in paired)
            ),
        })
        i += len(paired)

    return units


def _estimate_local_paper_bg(rgb: np.ndarray, med_sp: float) -> np.ndarray:
    """Fast local paper color estimation (works on both white PDFs and aged/yellowed scans).
    Downsamples 4x, applies morphological closing/dilation to erase dark ink, blurs smoothly, upsamples."""
    h, w = rgb.shape[:2]
    sw, sh = max(16, w // 4), max(16, h // 4)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(5, int(round(med_sp * 0.9)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(small, kernel)
    smooth = cv2.GaussianBlur(dil, (0, 0), sigmaX=max(3.0, k * 0.6))
    return cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)


def _compute_ink_mask(gray: np.ndarray, bg_gray: np.ndarray) -> np.ndarray:
    """Robust paper-invariant binary ink mask (uint8 0/1)."""
    diff = bg_gray.astype(np.int16) - gray.astype(np.int16)
    return ((diff >= 28) | (gray < 110)).astype(np.uint8)


def _detect_system_measure_grid(
    ink: np.ndarray,
    sys_staves: list[dict[str, Any]],
    ref_x0: float,
    ref_x1: float,
    med_sp: float,
    expected_measures: int | None = None,
    grand_staff_pairs: list[tuple[float, float]] | None = None,
    gray_source: np.ndarray | None = None,
) -> dict[str, Any]:
    """Detect unified barline X coordinates across ALL staves in one system via vertical voting,
    cross-checked against Step 2's `measure_count`."""
    h, w = ink.shape
    use_staves = [s for s in sys_staves if s.get("y0") is not None and s.get("y1") is not None]
    if not use_staves:
        return {
            "x_left": float(ref_x0),
            "x_right": float(ref_x1),
            "barline_xs": [float(ref_x0), float(ref_x1)],
            "measure_boxes": [[float(ref_x0), float(ref_x1)]],
            "detected_count": 1,
            "expected_count": expected_measures or 1,
            "confidence": "fallback",
            "warning": "",
        }

    # Scan generously left of ref_x0 (Step 2 staff-line x0 can start inside clefs/key-sigs on vintage scans)
    # and right up to the rightmost staff's x1 (avoids cutting short when one staff in a 2-staff system ends early).
    max_st_x1 = max((float(s.get("x1") or 0.0) for s in use_staves), default=float(ref_x1))
    eff_ref_x1 = max(float(ref_x1), min(float(w) * 0.985, max_st_x1))
    xa = max(int(round(w * 0.025)), int(round(ref_x0 - 20.0 * med_sp)))
    xb = min(w - max(1, int(round(w * 0.015))), int(round(eff_ref_x1 + 8.0 * med_sp)))
    span_w = max(1, xb - xa + 1)

    # Per-staff vertical barline voting:
    # - 5-line staves: vertical stroke spanning >= 78% of [y0, y1] (88% on solo 1-staff).
    # - 1-line percussion staves: NEVER vote on tiny [y0, y1] (note stems would trigger on every beat!).
    #   Require a SYMMETRIC cross-axis vertical stroke crossing BOTH above and below the single line
    #   (note stems only extend on one side of the notehead, never symmetrically across both sides!).
    votes = np.zeros(span_w, dtype=np.float32)
    full_span_score = np.zeros(span_w, dtype=np.float32)
    n_st = len(use_staves)
    v_k_h = max(7, int(round(med_sp * 2.0)))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k_h))
    v_k_1line = max(5, int(round(med_sp * 1.1)))
    v_kern_1line = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k_1line))

    for st in use_staves:
        st_type = str(st.get("staff_type") or "5-line")
        y0_f, y1_f = float(st["y0"]), float(st["y1"])
        if st_type == "1-line":
            yc = 0.5 * (y0_f + y1_f)
            arm = max(8.0, 1.55 * med_sp)
            gap_mid = max(2.0, 0.25 * med_sp)
            u0 = max(0, int(round(yc - arm)))
            u1 = max(u0 + 2, int(round(yc - gap_mid)))
            d0 = min(h - 3, int(round(yc + gap_mid)))
            d1 = min(h - 1, max(d0 + 2, int(round(yc + arm))))
            if u1 <= u0 + 1 or d1 <= d0 + 1:
                continue
            sub_full = cv2.dilate(ink[u0 : d1 + 1, xa : xb + 1], np.ones((1, 3), np.uint8))
            # A real 1-line barline runs continuously from u0 through yc down to d1 (height >= 2.2*sp)
            full_1l = cv2.morphologyEx(sub_full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(round(med_sp * 2.1))))))
            up_slice = full_1l[: max(1, u1 - u0), :]
            dn_slice = full_1l[max(0, d0 - u0) :, :]
            up_cov = up_slice.mean(axis=0)
            dn_cov = dn_slice.mean(axis=0)
            col_cov = np.minimum(up_cov, dn_cov)
            # Also check if a tall corridor barline touches yc from above or below (handles top/bottom of percussion bracket)
            # Note: single-sided note stems only reach ~3.5*sp, whereas a true inter-staff barline reaches >= 5.5*sp!
            tall_1l_h = max(14, int(round(med_sp * 5.0)))
            c_u0 = max(0, int(round(yc - tall_1l_h)))
            c_d1 = min(h - 1, int(round(yc + tall_1l_h)))
            cor_sub = cv2.dilate(ink[c_u0 : c_d1 + 1, xa : xb + 1], np.ones((1, 3), np.uint8))
            cor_tall = cv2.morphologyEx(cor_sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall_1l_h)))
            yc_rel = max(0, min(cor_tall.shape[0] - 1, int(round(yc)) - c_u0))
            cor_hit = cor_tall[max(0, yc_rel - 2) : min(cor_tall.shape[0], yc_rel + 3), :].max(axis=0).astype(np.float32)
            col_cov = np.maximum(col_cov, cor_hit)
            # 5px horizontal max-pool tolerates ~0.5 deg scan tilt across tall multi-staff systems
            col_cov = cv2.dilate(col_cov.reshape(1, -1), np.ones((1, 5), np.uint8)).ravel()
            thresh = 0.72
            votes += (col_cov >= thresh).astype(np.float32)
            full_span_score += col_cov
        else:
            y0 = max(0, int(round(y0_f)))
            y1 = min(h - 1, int(round(y1_f)))
            if y1 <= y0 + 2:
                continue
            # Use each staff's own spacing (critical on dual-size chamber scores where Violin/Cello sp~6.8px
            # sits above Piano sp~12.2px — a 25px global kernel would erase slightly tilted 26px small barlines!).
            st_sp_v = max(4.5, float(st.get("sp") or ((y1_f - y0_f) / 4.0) or med_sp))
            st_v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(round(st_sp_v * 2.0)))))
            sub = ink[y0 : y1 + 1, xa : xb + 1]
            # Dilate slightly horizontally (3px) BEFORE vertical opening to handle slight scan tilt/jitter
            sub_dil = cv2.dilate(sub, np.ones((1, 3), np.uint8))
            sub_vert = cv2.morphologyEx(sub_dil, cv2.MORPH_OPEN, st_v_kern)
            col_cov = sub_vert.mean(axis=0).astype(np.float32)
            if n_st >= 2:
                col_cov = cv2.dilate(col_cov.reshape(1, -1), np.ones((1, 5), np.uint8)).ravel()
            # Single-staff solo scores: suppress note stems by requiring higher coverage (>= 0.88)
            thresh = 0.88 if n_st == 1 else 0.78
            votes += (col_cov >= thresh).astype(np.float32)
            full_span_score += col_cov

    vote_ratio = votes / float(max(1, n_st))
    avg_cov = full_span_score / float(max(1, n_st))

    # Also add corridor vertical continuity bonus for multi-staff systems (true orchestral barlines often cross between staves!)
    cor_vert_cov = np.zeros(span_w, dtype=np.float32)
    if n_st >= 2:
        sys_y0 = max(0, int(round(min(float(s["y0"]) for s in use_staves))))
        sys_y1 = min(h - 1, int(round(max(float(s["y1"]) for s in use_staves))))
        tall_k = max(15, int(round(med_sp * 4.5)))
        sys_sub = cv2.dilate(ink[sys_y0 : sys_y1 + 1, xa : xb + 1], np.ones((1, 3), np.uint8))
        vert_only = cv2.morphologyEx(sys_sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall_k)))
        vert_bonus = vert_only.mean(axis=0)
        combined = 0.60 * vote_ratio + 0.22 * avg_cov + 0.18 * np.minimum(1.0, vert_bonus * 2.5)
        # Strictly inter-staff corridor vertical continuity (distinguishes real barlines from aligned note stems!)
        sorted_u = sorted(use_staves, key=lambda s: float(s["y0"]))
        cor_mask = np.zeros(sys_y1 - sys_y0 + 1, dtype=bool)
        for ci in range(len(sorted_u) - 1):
            cy0_c = int(round(float(sorted_u[ci]["y1"]) + 0.8 * med_sp)) - sys_y0
            cy1_c = int(round(float(sorted_u[ci + 1]["y0"]) - 0.8 * med_sp)) - sys_y0
            if cy1_c > cy0_c + 2:
                cor_mask[max(0, cy0_c) : min(cor_mask.shape[0], cy1_c)] = True
        if cor_mask.any():
            raw_cor = vert_only[cor_mask, :].mean(axis=0).astype(np.float32)
            # 5px horizontal max-pool tolerates slight scan skew between staff barline and corridor
            cor_vert_cov = cv2.dilate(raw_cor.reshape(1, -1), np.ones((1, 5), np.uint8)).ravel()
    else:
        combined = 0.70 * vote_ratio + 0.30 * avg_cov

    # Find exact LEFTMOST start barline & RIGHTMOST end barline (never let clefs, sharps, or 6/8 steal x_left!)
    left_lo = 0
    left_hi = min(span_w, int(round(ref_x0 + 2.5 * med_sp - xa)))
    x_left = float(ref_x0)
    if left_hi > left_lo:
        # Pick the LEFTMOST full-system vertical barline (nothing to its left spans >= 45% of staves!)
        l_slice = combined[left_lo:left_hi]
        l_max = float(l_slice.max())
        if l_max >= 0.45:
            first_hits = np.where(l_slice >= max(0.45, l_max * 0.65))[0]
            if first_hits.size:
                f0 = int(first_hits[0])
                f1 = min(len(l_slice), f0 + max(5, int(round(med_sp * 1.0))))
                best_l = f0 + int(np.argmax(l_slice[f0:f1]))
                x_left = float(xa + left_lo + best_l)

    # Pre-build corridor & notehead-fusion helpers so right-end barline, internal peaks,
    # and faint-barline fill all share identical engraving-level authenticity checks.
    g_pairs = [
        (int(round(float(a) + 0.6 * med_sp)), int(round(float(b) - 0.6 * med_sp)))
        for a, b in (grand_staff_pairs or [])
        if int(round(float(b) - 0.6 * med_sp)) > int(round(float(a) + 0.6 * med_sp)) + 2
    ]
    sorted_all_u = sorted(use_staves, key=lambda s: float(s["y0"]))
    all_cor_pairs = [
        (int(round(float(sorted_all_u[ci]["y1"]) + 0.6 * med_sp)), int(round(float(sorted_all_u[ci + 1]["y0"]) - 0.6 * med_sp)))
        for ci in range(len(sorted_all_u) - 1)
        if int(round(float(sorted_all_u[ci + 1]["y0"]) - 0.6 * med_sp)) > int(round(float(sorted_all_u[ci]["y1"]) + 0.6 * med_sp)) + max(4, int(round(med_sp * 1.2)))
    ]

    def _cor_at(px_val: float) -> float:
        idx_c = max(0, min(span_w - 1, int(round(px_val - xa))))
        return float(cor_vert_cov[idx_c])

    def _cor_stripe_cov(xi: int, ya_c: int, yb_c: int, max_shift: int = 3) -> float:
        """Best 3px-wide unbroken vertical barline coverage inside [xi-max_shift .. xi+max_shift].
        Tolerates slight scan tilt across tall multi-staff systems without blurring wider ink."""
        best_v = 0.0
        for dx in range(-max_shift, max_shift + 1):
            cx = xi + dx
            csub = ink[ya_c:yb_c, max(0, cx - 1) : min(w, cx + 2)]
            if csub.size:
                v = float(csub.max(axis=1).mean())
                if v > best_v:
                    best_v = v
                    if best_v >= 0.99:
                        break
        return best_v

    def _max_cor_in_pairs(px_val: float, pairs: list[tuple[int, int]]) -> float:
        if not pairs:
            return 0.0
        xi = int(round(px_val))
        best_c = 0.0
        for gya, gyb in pairs:
            ya_c = max(0, gya)
            yb_c = min(h, gyb)
            if yb_c <= ya_c + 2:
                continue
            best_c = max(best_c, _cor_stripe_cov(xi, ya_c, yb_c, max_shift=3))
        return best_c

    def _flanking_dirty_ratio(px_val: float) -> float:
        xi = int(round(px_val))
        rad = max(5, int(round(med_sp * 0.65)))
        win_half = rad + 6
        h_k_len = max(14, int(round(med_sp * 1.6)))
        h_kern = np.ones((1, h_k_len), dtype=np.uint8)
        dirty_thresh = max(16, int(round(med_sp * med_sp * 0.24)))
        dirty_cnt = 0
        checked_cnt = 0
        for st in use_staves:
            y0_s, y1_s = float(st["y0"]), float(st["y1"])
            ya_s = max(0, int(round(y0_s - 1.5 * med_sp)))
            yb_s = min(h - 1, int(round(y1_s + 1.5 * med_sp)))
            if yb_s <= ya_s + 4:
                continue
            checked_cnt += 1
            wx0 = max(0, xi - win_half)
            wx1 = min(w, xi + win_half + 1)
            win = ink[ya_s : yb_s + 1, wx0:wx1]
            if win.size == 0:
                continue
            h_open = cv2.morphologyEx(win, cv2.MORPH_OPEN, h_kern)
            ns = (win > 0) & (h_open == 0)
            mid_x = xi - wx0
            l0 = max(0, mid_x - 2 - rad)
            l1 = max(0, mid_x - 2)
            r0 = min(ns.shape[1], mid_x + 3)
            r1 = min(ns.shape[1], mid_x + 3 + rad)
            l_px = int(ns[:, l0:l1].sum()) if l1 > l0 else 0
            r_px = int(ns[:, r0:r1].sum()) if r1 > r0 else 0
            if max(l_px, r_px) >= dirty_thresh:
                dirty_cnt += 1
        return float(dirty_cnt) / float(max(1, checked_cnt))

    _nh_h = max(4, int(round(med_sp * 0.54)))
    _nh_w = max(5, int(round(med_sp * 0.60)))
    _nh_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_nh_w, _nh_h))
    _v_thick_kern = np.ones((max(3, int(round(med_sp * 0.30))), 1), dtype=np.uint8)
    _nh_win_r = max(14, int(round(med_sp * 2.2)))
    _nh_max_gap = max(1, int(round(med_sp * 0.12)))
    _nh_min_touch = max(4, int(round(med_sp * 0.40)))
    _nh_max_stroke_w = max(4, int(round(med_sp * 0.42)))

    def _fused_notehead_ratio(px_val: float) -> tuple[float, int, int]:
        """
        Zero-gap notehead fusion detector (engraving invariant: real barlines NEVER have
        solid noteheads fused pixel-to-pixel onto the vertical stroke, whereas chord stems —
        including full-height cross-staff piano stems — always have noteheads fused onto them).
        Returns (fused_ratio, fused_5line_count, total_5line_count).
        """
        xi = int(round(px_val))
        fused = 0
        n_5line = 0
        for st in use_staves:
            if str(st.get("staff_type") or "5-line") == "1-line":
                continue
            sy0 = max(0, int(round(float(st["y0"]))))
            sy1 = min(h - 1, int(round(float(st["y1"]))))
            if sy1 <= sy0 + 4:
                continue
            n_5line += 1
            st_sp = max(4.5, float(st.get("sp") or ((sy1 - sy0) / 4.0) or med_sp))
            nh_h_s = max(3, int(round(st_sp * 0.54)))
            nh_w_s = max(4, int(round(st_sp * 0.60)))
            nh_kern_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nh_w_s, nh_h_s))
            v_thick_s = np.ones((max(3, int(round(st_sp * 0.30))), 1), dtype=np.uint8)
            nh_win_r_s = max(12, int(round(st_sp * 2.2)))
            nh_max_gap_s = max(1, int(round(st_sp * 0.12)))
            nh_min_touch_s = max(3, int(round(st_sp * 0.40)))
            nh_max_sw_s = max(4, int(round(st_sp * 0.42)))

            ya_s = max(0, int(round(sy0 - 0.9 * st_sp)))
            yb_s = min(h, int(round(sy1 + 0.9 * st_sp)))

            s_xa = max(0, xi - 3)
            s_xb = min(w - 1, xi + 3)
            s_xc = s_xa + int(np.argmax(ink[sy0 : sy1 + 1, s_xa : s_xb + 1].sum(axis=0)))
            off0 = max(0, s_xc - 3)
            s_col_cov = ink[sy0 : sy1 + 1, off0 : min(w, s_xc + 4)].mean(axis=0)
            core_cols = [off0 + j for j, v in enumerate(s_col_cov) if v >= 0.55]
            xL = min(core_cols) if core_cols else s_xc
            xR = max(core_cols) if core_cols else s_xc
            if xR - xL > nh_max_sw_s:
                xL, xR = s_xc - 1, s_xc + 1

            wx0 = max(0, s_xc - nh_win_r_s)
            wx1 = min(w, s_xc + nh_win_r_s + 1)
            win = ink[ya_s:yb_s, wx0:wx1]
            if win.size == 0:
                continue
            rxL = xL - wx0
            rxR = xR - wx0

            # Strip 1-2px horizontal staff lines while keeping solid noteheads intact
            thick = cv2.morphologyEx(win, cv2.MORPH_OPEN, v_thick_s)
            no_stroke = thick.copy()
            no_stroke[:, max(0, rxL) : min(no_stroke.shape[1], rxR + 1)] = 0

            blobs = cv2.morphologyEx(no_stroke, cv2.MORPH_OPEN, nh_kern_s)
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)

            for cid in range(1, n_cc):
                bx = int(stats[cid, cv2.CC_STAT_LEFT])
                by = int(stats[cid, cv2.CC_STAT_TOP])
                bw = int(stats[cid, cv2.CC_STAT_WIDTH])
                bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
                bx2 = bx + bw - 1
                # Ignore flat horizontal slurs, ties, hairpins, and beams crossing the barline
                # (real noteheads have compact oval aspect ratio bw/bh ~ 1.0-1.6 and do not span to crop edges!)
                if (
                    (bw >= int(round(st_sp * 1.45)) and bh <= int(round(st_sp * 0.78)))
                    or (float(bw) / float(max(1, bh)) >= 2.0 and bh <= int(round(st_sp * 0.85)))
                    or ((bx == 0 or bx2 >= win.shape[1] - 1) and bh <= int(round(st_sp * 0.85)))
                ):
                    continue
                y_r0 = max(0, by)
                y_r1 = min(thick.shape[0], by + bh)
                # Require the vertical stroke itself to exist across these rows (excludes dynamics like 'ff' below the barline)
                stroke_rows = int((win[y_r0:y_r1, max(0, rxL) : min(win.shape[1], rxR + 1)].max(axis=1) > 0).sum())
                if stroke_rows < nh_min_touch_s:
                    continue
                if bx2 < rxL:
                    dist = rxL - 1 - bx2
                    if dist <= nh_max_gap_s:
                        slit = thick[y_r0:y_r1, bx2:rxL]
                        white_cols = int((slit.sum(axis=0) == 0).sum()) if slit.size else 0
                        touch_rows = int((thick[y_r0:y_r1, max(0, rxL - 1)] > 0).sum())
                        if white_cols == 0 and touch_rows >= nh_min_touch_s:
                            fused += 1
                            break
                elif bx > rxR:
                    dist = bx - (rxR + 1)
                    if dist <= nh_max_gap_s:
                        slit = thick[y_r0:y_r1, rxR + 1 : bx + 1]
                        white_cols = int((slit.sum(axis=0) == 0).sum()) if slit.size else 0
                        touch_rows = int((thick[y_r0:y_r1, min(thick.shape[1] - 1, rxR + 1)] > 0).sum())
                        if white_cols == 0 and touch_rows >= nh_min_touch_s:
                            fused += 1
                            break
        return (float(fused) / float(max(1, n_5line)), fused, n_5line)

    # Rightmost end barline: first search standard edge [eff_ref_x1 - 3.5*sp .. xb];
    # if no barline sits at the open-air right tip (courtesy time/key/clef change at system end),
    # widen left to [eff_ref_x1 - 7.5*sp .. eff_ref_x1 - 2.5*sp] for a genuine notehead-free end barline.
    right_lo = max(0, int(round(eff_ref_x1 - 3.5 * med_sp - xa)))
    right_hi = span_w
    x_right = float(eff_ref_x1)
    found_edge_right = False
    if right_hi > right_lo:
        r_slice = combined[right_lo:right_hi]
        r_max = float(r_slice.max())
        if r_max >= 0.45:
            last_hits = np.where(r_slice >= max(0.45, r_max * 0.65))[0]
            if last_hits.size:
                e1 = int(last_hits[-1]) + 1
                e0 = max(0, e1 - max(5, int(round(med_sp * 1.0))))
                best_r = e0 + int(np.argmax(r_slice[e0:e1]))
                cand_xr = float(xa + right_lo + best_r)
                f_rat_r, _, n5_r = _fused_notehead_ratio(cand_xr)
                if n5_r == 0 or f_rat_r < 0.45:
                    x_right = cand_xr
                    found_edge_right = True
    if not found_edge_right:
        ct_lo = max(0, int(round(eff_ref_x1 - 7.5 * med_sp - xa)))
        ct_hi = min(span_w, max(ct_lo, int(round(eff_ref_x1 - 2.2 * med_sp - xa))))
        if ct_hi > ct_lo:
            c_slice = combined[ct_lo:ct_hi]
            c_hits = np.where(c_slice >= 0.58)[0]
            if c_hits.size:
                # Scan right-to-left for the rightmost genuine (non-stem) system-end barline before courtesy signs
                ce = int(c_hits[-1])
                while ce >= 0:
                    if float(c_slice[ce]) >= 0.58:
                        c0 = max(0, ce - max(5, int(round(med_sp * 1.0))))
                        best_c = c0 + int(np.argmax(c_slice[c0 : ce + 1]))
                        cand_xr = float(xa + ct_lo + best_c)
                        f_rat_c, _, n5_c = _fused_notehead_ratio(cand_xr)
                        g_cor_c = _max_cor_in_pairs(cand_xr, g_pairs) if g_pairs else 1.0
                        if (n5_c == 0 or f_rat_c < 0.45) and g_cor_c >= 0.55:
                            x_right = cand_xr
                            break
                        ce = c0 - 1
                    else:
                        ce -= 1

    if x_right <= x_left + 80:
        x_left, x_right = float(ref_x0), float(eff_ref_x1)

    # Extract internal barline peaks (excluding clef + key sig + time sig header zone near x_left)
    min_bar_w = max(42.0, med_sp * 5.6, (x_right - x_left) * 0.045)
    # Header zone (clef ~3sp + up to 5 sharps/flats ~4.5sp + time sig ~2sp) sits right after x_left
    header_guard = max(min_bar_w, med_sp * 9.0)
    cand_start = max(0, int(round(x_left + header_guard - xa)))
    cand_end = min(span_w - 1, int(round(x_right - min_bar_w * 0.65 - xa)))

    peak_thresh = 0.56 if n_st >= 3 else (0.65 if n_st == 2 else 0.78)
    raw_peaks: list[tuple[float, float]] = []  # (x_abs, score)
    r = cand_start
    while r <= cand_end:
        if float(combined[r]) >= peak_thresh:
            run_start = r
            best_s = float(combined[r])
            while r + 1 <= cand_end and float(combined[r + 1]) >= peak_thresh * 0.78:
                r += 1
                if float(combined[r]) > best_s:
                    best_s = float(combined[r])
            # Center on the peak plateau (avoids -2px left-edge bias from 5px horizontal vote dilation)
            top_cols = [k for k in range(run_start, r + 1) if float(combined[k]) >= best_s - 0.005]
            best_i = int(round(float(np.mean(top_cols)))) if top_cols else run_start
            raw_peaks.append((float(xa + best_i), best_s))
        r += 1

    # Pre-clustering physical authenticity filter (0-cost music-engraving invariants):
    #   0) Zero-gap fused-notehead exclusion: any vertical stroke with solid noteheads physically fused
    #      onto it across >= 45% of 5-line staves is a note/chord stem (even full-height cross-staff piano stems!).
    #   1) Grand-staff corridor continuity: in systems with a piano/harp/organ grand staff, real barlines
    #      bridge continuously between hands (~1.00 vs 0.00-0.30 for stems).
    #   2) Universal tight-contact cleanliness: protects bracketed corridors (>=0.78) while filtering stem clusters.
    def _count_solid_corridors(px_val: float, pairs: list[tuple[int, int]], thr: float = 0.88) -> int:
        if not pairs:
            return 0
        xi = int(round(px_val))
        cnt = 0
        for gya, gyb in pairs:
            ya_c = max(0, gya)
            yb_c = min(h, gyb)
            if yb_c <= ya_c + 2:
                continue
            if _cor_stripe_cov(xi, ya_c, yb_c, max_shift=3) >= thr:
                cnt += 1
        return cnt

    peak_meta: dict[float, tuple[float, float, float]] = {}  # px -> (dirty_ratio, grand_cor, max_any_cor)
    clean_raw_peaks: list[tuple[float, float]] = []
    recovered, uncertain = [], []
    for px, ps in raw_peaks:
        idx_p = max(0, min(span_w - 1, int(round(px - xa))))
        v_rat_p = float(vote_ratio[idx_p])
        solid_cor_cnt = _count_solid_corridors(px, all_cor_pairs, thr=0.88) if n_st >= 4 else 0
        # An unbroken vertical barline spanning >= 2 distinct inter-staff corridors AND >= 72% of staves
        # is physically guaranteed to be a genuine barline (protects thick repeat barlines `||:` / `:||`
        # and 2-bar repeat `//` barlines from being falsely rejected by notehead/slash fusion!).
        is_multi_corridor_barline = (n_st >= 4 and solid_cor_cnt >= 2 and v_rat_p >= 0.72)

        f_ratio, f_cnt, n5_cnt = _fused_notehead_ratio(px)
        d_ratio = _flanking_dirty_ratio(px)
        g_cor = _max_cor_in_pairs(px, g_pairs)
        m_cor = _max_cor_in_pairs(px, all_cor_pairs)
        # When an unbroken vertical barline spans EVERY staff in the system AND >= 92% of the grand-staff
        # inter-hand corridor, relax notehead-fusion tolerance so tight cue/accompaniment staves (e.g. small
        # Violin/Cello above Piano) or a stray tie grazing 1 hand do not falsely kill a real barline.
        solid_grand_bar = bool(g_pairs and g_cor >= 0.92 and v_rat_p >= 0.95)
        f_limit = (0.85 if n5_cnt == 2 else 0.75) if solid_grand_bar else 0.45
        if (not is_multi_corridor_barline) and n5_cnt >= 1 and f_ratio >= f_limit:
            continue
        solo = (n_st == 1 and n5_cnt == 1 and med_sp >= 7 and gray_source is not None
                and gray_source.shape == ink.shape and str(use_staves[0].get("staff_type") or "5-line") == "5-line")
        if solo:
            top, bottom = round(use_staves[0]["y0"]), round(use_staves[0]["y1"])
            x = round(px)
            margin, outside = max(1,round(.25*med_sp)), max(4,round(.95*med_sp))
            # A stroke continuing well beyond the outer line is usually a stem.
            if (3.6 * med_sp <= bottom-top <= 4.4 * med_sp and x >= 3 and x+4 < w and
                    any(t.size and np.any(t < 140, axis=1).mean() >= .85 for t in (
                        gray_source[max(0,top-outside):max(0,top-margin),x-2:x+3],
                        gray_source[bottom+margin:bottom+outside,x-2:x+3]))):
                uncertain.append(px)
                continue
        # Rule 1: Grand-staff corridor hard verification (piano/harp/celesta/organ hands bridged by real barline!)
        if (not is_multi_corridor_barline) and g_pairs:
            if g_cor < 0.55 and d_ratio >= 0.45:
                continue
            if g_cor < 0.42 and d_ratio > 0.0:
                continue
        # Rule 2: Universal tight-contact notehead/beam exclusion (protected whenever ANY bracketed corridor has >=0.78 unbroken barline!)
        if (not is_multi_corridor_barline) and d_ratio >= 0.55 and m_cor < 0.78 and g_cor < 0.68:
            # A slur above a solo stave or a close accidental can dirty the flanks.
            # Rescue only strokes with a solid core, no fused head and no long tail.
            if not solo or ps < .98 or not 3.6 * med_sp <= bottom-top <= 4.4 * med_sp:
                continue
            strip = gray_source[max(0,top):bottom+1, x-3:x+4]
            if not strip.size:
                continue
            # Solid core or well-isolated antialiased rule on bright paper.
            avg = strip.mean(axis=0)
            isolated = min(avg[0],avg[-1]) >= 150
            if not (avg.min() < 20 or (isolated and avg.min() < 40 and (strip<110).mean(axis=0).max() >= .94)):
                uncertain.append(px)
                continue
            recovered.append(px)
        peak_meta[px] = (d_ratio, g_cor, m_cor)
        clean_raw_peaks.append((px, ps))

    # Suppress double-barlines AND adjacent downbeat chord-stem echoes within min_bar_w (real bars are always >= 5.6*sp wide)
    cluster_sep = min_bar_w
    merged_peaks: list[tuple[float, float]] = []
    for px, ps in sorted(clean_raw_peaks, key=lambda t: (t[0] in recovered, -t[1])):
        if all(abs(px - mx) >= cluster_sep for mx, _ in merged_peaks):
            merged_peaks.append((px, ps))
    merged_peaks.sort(key=lambda t: t[0])

    # Strict pickup / anacrusis first-bar probe inside [x_left + 4.5*sp .. x_left + header_guard):
    # Never lower header_guard globally (multi-sharp/flat key signatures live inside this zone!).
    # ONLY admit a narrow first barline if it proves:
    #   (1) high vertical voting score (>= max(peak_thresh, 0.78)),
    #   (2) strictly ZERO fused noteheads on all 5-line staves,
    #   (3) strong cross-corridor continuity (key signatures never bridge inter-staff corridors!),
    #   (4) clean flanking (d_ratio < 0.35; == 0.0 on 1-staff solo).
    pickup_lo = max(0, int(round(x_left + max(32.0, med_sp * 4.5) - xa)))
    pickup_hi = min(cand_start - 1, span_w - 1)
    if pickup_hi > pickup_lo:
        pickup_thresh = max(peak_thresh, 0.78)
        pickup_cands: list[tuple[float, float, float, float, float]] = []
        rp = pickup_lo
        while rp <= pickup_hi:
            if float(combined[rp]) >= pickup_thresh:
                bi_p, bs_p = rp, float(combined[rp])
                while rp + 1 <= pickup_hi and float(combined[rp + 1]) >= pickup_thresh * 0.82:
                    rp += 1
                    if float(combined[rp]) > bs_p:
                        bs_p, bi_p = float(combined[rp]), rp
                px_p = float(xa + bi_p)
                f_rat_p, f_cnt_p, n5_p = _fused_notehead_ratio(px_p)
                if n5_p == 0 or f_cnt_p == 0:
                    d_rat_p = _flanking_dirty_ratio(px_p)
                    g_cor_p = _max_cor_in_pairs(px_p, g_pairs)
                    m_cor_p = _max_cor_in_pairs(px_p, all_cor_pairs)
                    cor_ok = (
                        (g_cor_p >= 0.85)
                        if g_pairs
                        else (
                            (m_cor_p >= 0.82)
                            if (n_st >= 2 and all_cor_pairs)
                            else (d_rat_p == 0.0 and bs_p >= 0.90)
                        )
                    )
                    if cor_ok and d_rat_p < 0.35:
                        if not merged_peaks or (merged_peaks[0][0] - px_p) >= min_bar_w * 0.55:
                            pickup_cands.append((px_p, bs_p, d_rat_p, g_cor_p, m_cor_p))
            rp += 1
        if pickup_cands:
            # Prefer highest-scoring verified pickup barline (tie-break: rightmost inside pickup zone)
            best_pk = max(pickup_cands, key=lambda t: (round(t[1], 2), t[0]))
            peak_meta[best_pk[0]] = (best_pk[2], best_pk[3], best_pk[4])
            merged_peaks.insert(0, (best_pk[0], best_pk[1]))

    # Self-calibrating corridor-consistency filter:
    strong_thresh = 0.74 if n_st >= 3 else 0.80
    if n_st >= 2 and merged_peaks:
        strong_pre = [(px, ps) for px, ps in merged_peaks if ps >= strong_thresh]
        ref_pool = strong_pre if len(strong_pre) >= 2 else merged_peaks
        ref_int_cor = float(np.median([_cor_at(px) for px, _ in ref_pool]))
        if ref_int_cor >= 0.22:
            cor_floor = ref_int_cor * 0.35
            merged_peaks = [(px, ps) for px, ps in merged_peaks if _cor_at(px) >= cor_floor]

    # Reconcile with expected_measures from Step 2 — ONLY genuinely clean or corridor-proven barlines can override Step 2 count!
    exp_m = int(expected_measures) if (expected_measures and int(expected_measures) >= 1) else None
    strong_peaks = [
        (px, ps)
        for px, ps in merged_peaks
        if ps >= strong_thresh
        and (peak_meta.get(px, (0.0, 0.0, 0.0))[0] < 0.50 or peak_meta.get(px, (0.0, 0.0, 0.0))[2] >= 0.82)
        and (not g_pairs or peak_meta.get(px, (0.0, 0.0, 0.0))[1] >= 0.62)
    ]
    confidence = "exact"
    warning = ""

    chosen_internal: list[float] = [px for px, _ in merged_peaks]

    if exp_m is not None:
        exp_int = exp_m - 1
        if len(merged_peaks) == exp_int:
            chosen_internal = [px for px, _ in merged_peaks]
            confidence = "exact"
        elif len(strong_peaks) > exp_int:
            # Physical ink across almost all staves clearly proves MORE bars than Step 2 AI counted!
            chosen_internal = [px for px, _ in strong_peaks]
            confidence = "cv_override"
            warning = f"本地系统竖线投票检出 {len(strong_peaks) + 1} 小节（第 2 步报 {exp_m} 小节），已按真实小节线对齐"
        elif len(merged_peaks) > exp_int:
            # Mix of strong + weak candidates: keep all strong peaks, then fill remaining up to exp_int
            # (never pad with weak stem peaks that fall far below a rock-solid strong-peak median!)
            if exp_int == 0:
                chosen_internal = []
            else:
                step_w = (x_right - x_left) / float(exp_m)
                med_strong_s = float(np.median([ps for _, ps in strong_peaks])) if len(strong_peaks) >= 2 else 0.0
                min_pad_score = (med_strong_s - 0.20) if med_strong_s >= 0.90 else 0.0
                scored_keep: list[tuple[float, float]] = list(strong_peaks)
                for px, ps in sorted(merged_peaks, key=lambda t: -t[1]):
                    if len(scored_keep) >= exp_int:
                        break
                    if ps < min_pad_score:
                        continue
                    if any(abs(px - kx) < 1.0 for kx, _ in scored_keep):
                        continue
                    if all(abs(px - kx) >= step_w * 0.35 for kx, _ in scored_keep):
                        scored_keep.append((px, ps))
                chosen_internal = sorted(kx for kx, _ in scored_keep)
            confidence = "snapped_trim"
        elif len(merged_peaks) < exp_int:
            # Missing faint internal barlines? ONLY insert inside a gap if there is real faint vertical evidence
            # (>= 0.36) OR the gap is abnormally wide (> 1.65x median internal bar width). Never blindly bisect
            # normal evenly-spaced bars when Step 2 AI over-counted dense pages!
            cur_pts = [x_left] + [px for px, _ in merged_peaks] + [x_right]
            need = exp_int - len(merged_peaks)
            added_pts: list[float] = []
            # Compute reference bar width from internal bars (skip bar 0 which carries clef+key header)
            init_gaps = [cur_pts[i + 1] - cur_pts[i] for i in range(len(cur_pts) - 1)]
            ref_gaps = init_gaps[1:] if len(init_gaps) >= 3 else init_gaps
            med_gap = float(np.median(ref_gaps)) if ref_gaps else (x_right - x_left) / float(max(1, exp_m))

            for _ in range(need):
                all_pts = sorted(cur_pts + added_pts)
                # Score each gap: ONLY fill a genuine faint barline that passes notehead-fusion & corridor checks
                # (NEVER bisect blank space or re-insert a chord stem just because Step 2 over-counted!).
                best_cand: tuple[float, float] | None = None  # (priority, x_new)
                min_pk_sep = max(6, int(round(med_sp * 1.5)))
                for idx in range(len(all_pts) - 1):
                    ga, gb = all_pts[idx], all_pts[idx + 1]
                    gw = gb - ga
                    # Guard header zone on bar 0 so we never split clef+key off bar 1!
                    min_left = max(ga + min_bar_w, x_left + header_guard) if idx == 0 else (ga + min_bar_w)
                    max_right = gb - min_bar_w
                    if max_right <= min_left:
                        continue
                    sa = max(0, int(round(max(min_left, ga + 0.22 * gw) - xa)))
                    sb = min(span_w - 1, int(round(min(max_right, ga + 0.78 * gw) - xa)))
                    if sb <= sa:
                        continue
                    sub_s = combined[sa : sb + 1]
                    eff_gw = (gw - 7.0 * med_sp) if idx == 0 else gw
                    is_wide = eff_gw > med_gap * 1.55
                    min_fill_score = 0.36 if is_wide else 0.48
                    if float(sub_s.max()) < min_fill_score:
                        continue
                    # Extract local faint peaks above min_fill_score and test physical barline authenticity
                    cand_local: list[tuple[float, float]] = []
                    ri = 0
                    sub_len = len(sub_s)
                    while ri < sub_len:
                        if float(sub_s[ri]) >= min_fill_score:
                            bi, bs = ri, float(sub_s[ri])
                            while ri + 1 < sub_len and float(sub_s[ri + 1]) >= min_fill_score * 0.80:
                                ri += 1
                                if float(sub_s[ri]) > bs:
                                    bs, bi = float(sub_s[ri]), ri
                            cand_local.append((float(xa + sa + bi), bs))
                        ri += 1
                    for cand_x, pk_score in sorted(cand_local, key=lambda t: -t[1])[:6]:
                        if any(abs(cand_x - ox) < min_pk_sep for ox in added_pts):
                            continue
                        f_rat_f, _, n5_f = _fused_notehead_ratio(cand_x)
                        if n5_f >= 1 and f_rat_f >= 0.45:
                            continue
                        g_cor_f = _max_cor_in_pairs(cand_x, g_pairs) if g_pairs else 1.0
                        if g_pairs and g_cor_f < 0.50:
                            continue
                        d_rat_f = _flanking_dirty_ratio(cand_x)
                        if d_rat_f >= 0.55 and g_cor_f < 0.68:
                            continue
                        prio = pk_score + (0.5 if is_wide else 0.0)
                        if best_cand is None or prio > best_cand[0]:
                            best_cand = (prio, cand_x)
                        break
                if best_cand is None:
                    break
                added_pts.append(best_cand[1])

            chosen_internal = sorted([px for px, _ in merged_peaks] + added_pts)
            if len(added_pts) == need:
                confidence = "estimated_fill"
                warning = f"检测到 {len(merged_peaks) + 1} 小节，已按第 2 步小节数（{exp_m}）补齐淡印小节线，建议抽查橙线对齐"
            elif not added_pts:
                confidence = "cv_override"
                warning = f"本地系统竖线投票检出 {len(chosen_internal) + 1} 小节（第 2 步报 {exp_m} 小节），已按真实小节线对齐"
            else:
                confidence = "estimated_fill"
                warning = f"检测到 {len(merged_peaks) + 1} 小节，已补齐 {len(added_pts)} 条淡印小节线（现共 {len(chosen_internal) + 1} 小节），建议抽查橙线对齐"

    barline_xs = [round(x_left, 1)] + [round(x, 1) for x in chosen_internal] + [round(x_right, 1)]
    measure_boxes = [[barline_xs[i], barline_xs[i + 1]] for i in range(len(barline_xs) - 1)]

    return {
        "x_left": round(x_left, 1),
        "x_right": round(x_right, 1),
        "barline_xs": barline_xs,
        "measure_boxes": measure_boxes,
        "recovered_barline_xs": [x for x in recovered if x in barline_xs],
        "possible_barline_xs": [x for x in uncertain if all(abs(x-b) >= min_bar_w for b in barline_xs)],
        "detected_count": len(merged_peaks) + 1,
        "expected_count": exp_m or len(measure_boxes),
        "confidence": confidence,
        "warning": warning,
    }


def _find_min_ink_seam_y(cc_mask_roi: np.ndarray, cor_y0: int, cor_y1: int) -> int:
    """Find the horizontal row inside [cor_y0, cor_y1] with minimum ink pixels (preferring corridor center)."""
    if cor_y1 <= cor_y0:
        return cor_y0
    row_sums = cc_mask_roi[cor_y0 : cor_y1 + 1].sum(axis=1).astype(np.float32)
    mid = 0.5 * (cor_y1 - cor_y0)
    # Light center preference breaks ties cleanly away from staff lines
    penalties = np.abs(np.arange(len(row_sums), dtype=np.float32) - mid) * 0.05
    best_rel = int(np.argmin(row_sums + penalties))
    return cor_y0 + best_rel


def _classify_slur_concavity(
    lbl_img: np.ndarray,
    cid: int,
    cx0: int,
    cy0: int,
    cw: int,
    ch: int,
    area: int,
    sp: float,
    *,
    relaxed: bool = False,
) -> str:
    """Classify thin curved strokes (long & short 2-note slurs/ties, including diagonal slurs) by geometric concavity.
    Returns:
      - 'arch_up'   (⌒, center higher than endpoints -> endpoints point DOWN -> belongs to LOWER staff)
      - 'bowl_down' (◡, center lower than endpoints -> endpoints point UP   -> belongs to UPPER staff)
      - ''          (not a clear slur/arc)
    """
    min_w = max(14.0, 1.8 * sp) if relaxed else max(16.0, 2.0 * sp)
    min_h = max(3.0, 0.28 * sp)
    min_aspect = 1.65 if relaxed else 1.85
    max_fill = 0.50 if relaxed else 0.48
    if cw < min_w or ch < min_h:
        return ""
    if cw / float(max(1, ch)) < min_aspect:
        return ""
    fill_ratio = float(area) / float(max(1, cw * ch))
    if fill_ratio > max_fill:
        return ""

    sub = (lbl_img[cy0 : cy0 + ch, cx0 : cx0 + cw] == cid)
    ys, xs = np.where(sub)
    if xs.size < 12:
        return ""

    # Single-branch thinness guard: reject open hairpins `< >` (two vertical branches) and blocky glyphs
    col_has = sub.any(axis=0)
    if float(col_has.mean()) < 0.72:
        return ""
    col_spans = []
    for x in range(int(round(cw * 0.20)), max(int(round(cw * 0.20)) + 1, int(round(cw * 0.80)))):
        if col_has[x]:
            col_ys = np.flatnonzero(sub[:, x])
            col_spans.append(int(col_ys[-1] - col_ys[0] + 1))
    if not col_spans:
        return ""
    med_thick = float(np.median(col_spans))
    if med_thick > max(5.4, 0.72 * sp):
        return ""

    e_w = max(2, int(round(cw * 0.16)))
    m_a = int(round(cw * 0.36))
    m_b = int(round(cw * 0.64))
    l_mask = xs < e_w
    r_mask = xs >= (cw - e_w)
    m_mask = (xs >= m_a) & (xs <= m_b)
    if not (l_mask.any() and r_mask.any() and m_mask.any()):
        return ""

    x_l = float(xs[l_mask].mean())
    x_r = float(xs[r_mask].mean())
    y_l = float(ys[l_mask].mean())
    y_r = float(ys[r_mask].mean())
    dx_lr = max(1.0, x_r - x_l)
    # Detrend against the diagonal chord joining (x_l, y_l) -> (x_r, y_r) so steeply rising/falling
    # multi-octave slurs pass thinness & concavity checks cleanly while wedges `< >` are still rejected.
    chord_y = y_l + (y_r - y_l) * ((xs.astype(np.float32) - x_l) / dx_lr)
    res_y = ys.astype(np.float32) - chord_y

    m_res = res_y[m_mask]
    mid_spread = float(np.percentile(m_res, 90) - np.percentile(m_res, 10))
    if mid_spread > max(5.8, 1.15 * sp):
        return ""

    # Quartile smoothness check on chord-relative residuals (invariant to diagonal slurs, rejects S-shapes & letters)
    q1_mask = (xs >= int(round(cw * 0.18))) & (xs <= int(round(cw * 0.36)))
    q3_mask = (xs >= int(round(cw * 0.64))) & (xs <= int(round(cw * 0.82)))
    sag = float(m_res.mean())
    thresh = max(1.3, 0.13 * sp) if relaxed else max(1.6, 0.17 * sp)
    q_tol = max(1.5, 0.15 * sp)
    if sag <= -thresh:
        if q1_mask.any() and float(res_y[q1_mask].mean()) > q_tol:
            return ""
        if q3_mask.any() and float(res_y[q3_mask].mean()) > q_tol:
            return ""
        return "arch_up"
    if sag >= thresh:
        if q1_mask.any() and float(res_y[q1_mask].mean()) < -q_tol:
            return ""
        if q3_mask.any() and float(res_y[q3_mask].mean()) < -q_tol:
            return ""
        return "bowl_down"
    return ""


def _build_slur_curve_profile(
    lbl_img: np.ndarray,
    cid: int,
    cx0: int,
    cy0: int,
    cw: int,
    ch: int,
) -> tuple[int, int, np.ndarray]:
    """Return (cx0, cx1, per-column median Y in ROI coords) for a classified slur component."""
    sub = (lbl_img[cy0 : cy0 + ch, cx0 : cx0 + cw] == cid)
    y_prof = np.full(cw, float(cy0 + 0.5 * ch), dtype=np.float32)
    for lx in range(cw):
        col_ys = np.flatnonzero(sub[:, lx])
        if col_ys.size > 0:
            y_prof[lx] = float(cy0) + float(np.median(col_ys))
    return cx0, cx0 + cw - 1, y_prof


def _group_corridor_blobs(
    cids: list[int],
    stats: np.ndarray,
    sp: float,
) -> list[list[int]]:
    """Group horizontally adjacent text/symbol blobs sharing a baseline into indivisible phrase groups,
    so words like 'Moins lent ♩ = 50' or 'marqué et expressif' never split across tall/short letters."""
    if len(cids) <= 1:
        return [[c] for c in cids]

    n = len(cids)
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[ri] = rj

    boxes = []
    for c in cids:
        x0 = int(stats[c, cv2.CC_STAT_LEFT])
        y0 = int(stats[c, cv2.CC_STAT_TOP])
        w = int(stats[c, cv2.CC_STAT_WIDTH])
        h = int(stats[c, cv2.CC_STAT_HEIGHT])
        boxes.append((x0, y0, x0 + w - 1, y0 + h - 1, w, h))

    max_x_gap = max(14.0, 2.3 * sp)
    max_text_h = max(20.0, 4.0 * sp)
    max_text_w = max(30.0, 7.5 * sp)
    base_tol = max(6.0, 0.90 * sp)

    for i in range(n):
        x0a, y0a, x1a, y1a, wa, ha = boxes[i]
        if ha > max_text_h or wa > max_text_w:
            continue
        for j in range(i + 1, n):
            x0b, y0b, x1b, y1b, wb, hb = boxes[j]
            if hb > max_text_h or wb > max_text_w:
                continue
            x_gap = max(x0b - x1a, x0a - x1b, 0)
            if x_gap > max_x_gap:
                continue
            v_ov = min(y1a, y1b) - max(y0a, y0b) + 1
            min_h = max(1, min(ha, hb))
            same_base = abs(y1a - y1b) <= base_tol or abs((y0a + y1a) * 0.5 - (y0b + y1b) * 0.5) <= base_tol
            if v_ov >= 0.25 * min_h or same_base:
                _union(i, j)

    # Merge collinear horizontal dashed extension lines ('cresc. - - - - -', 'dim. - - - -',
    # '8va - - - -', or section divider dashes) into ONE indivisible group so they are NEVER
    # mistaken for 20+ separate tenuto articulations!
    dash_max_h = max(5.0, 0.85 * sp)
    dash_min_w = max(3.0, 0.45 * sp)
    dash_max_w = max(18.0, 2.8 * sp)
    dash_y_tol = max(3.0, 0.55 * sp)
    dash_x_gap = max(48.0, 9.0 * sp)
    dash_idxs = [
        i for i, (x0, y0, x1, y1, w, h) in enumerate(boxes)
        if h <= dash_max_h and dash_min_w <= w <= dash_max_w and w >= h * 1.35
    ]
    if len(dash_idxs) >= 4:
        # Sort dashes left-to-right and build collinear horizontal chains
        dash_idxs.sort(key=lambda idx: boxes[idx][0])
        visited_d: set[int] = set()
        for seed_pos, d_i in enumerate(dash_idxs):
            if d_i in visited_d:
                continue
            cy_ref = 0.5 * (boxes[d_i][1] + boxes[d_i][3])
            chain = [d_i]
            last_x1 = boxes[d_i][2]
            for d_j in dash_idxs[seed_pos + 1 :]:
                if d_j in visited_d:
                    continue
                cy_j = 0.5 * (boxes[d_j][1] + boxes[d_j][3])
                if abs(cy_j - cy_ref) <= dash_y_tol and (boxes[d_j][0] - last_x1) <= dash_x_gap:
                    chain.append(d_j)
                    last_x1 = max(last_x1, boxes[d_j][2])
                    # Keep running average baseline so slight scan tilt stays connected
                    cy_ref = (cy_ref * (len(chain) - 1) + cy_j) / len(chain)
            if len(chain) >= 4:
                for k_c in chain:
                    visited_d.add(k_c)
                    _union(chain[0], k_c)
                # Attach any leading keyword ('dim.', 'cresc.', 'rit.', '8va') right before the dash chain
                ch_x0 = boxes[chain[0]][0]
                for idx_w, (wx0, wy0, wx1, wy1, ww, wh) in enumerate(boxes):
                    if idx_w in visited_d or wh > max_text_h or ww > max_text_w:
                        continue
                    wcy = 0.5 * (wy0 + wy1)
                    if 0 <= (ch_x0 - wx1) <= max(36.0, 7.0 * sp) and abs(wcy - cy_ref) <= max(6.0, 1.1 * sp):
                        _union(chain[0], idx_w)

    groups: dict[int, list[int]] = {}
    for i, c in enumerate(cids):
        groups.setdefault(_find(i), []).append(c)
    return list(groups.values())


def _apply_override_ops(base_owner_map: np.ndarray, ops: list[dict[str, Any]]) -> np.ndarray:
    """Apply user manual brush & rectangle keep/erase ops onto a copy of owner_map.
    Strictly modifies real ink pixels (owner_map > 0) so paper texture and auto-trim remain spotless."""
    om = base_owner_map.copy()
    rh, rw = om.shape
    ink_valid = (om > 0)
    for op in ops or []:
        if not isinstance(op, dict):
            continue
        tool = str(op.get("tool") or "brush")
        action = str(op.get("action") or "keep")
        val = 1 if action == "keep" else 2
        paint = np.zeros((rh, rw), dtype=np.uint8)
        if tool == "rect":
            box = op.get("box") or []
            if len(box) == 4:
                x0 = max(0, min(rw - 1, int(round(min(float(box[0]), float(box[2]))))))
                y0 = max(0, min(rh - 1, int(round(min(float(box[1]), float(box[3]))))))
                x1 = max(0, min(rw - 1, int(round(max(float(box[0]), float(box[2]))))))
                y1 = max(0, min(rh - 1, int(round(max(float(box[1]), float(box[3]))))))
                cv2.rectangle(paint, (x0, y0), (x1, y1), 1, thickness=-1)
        else:
            radius = max(3, min(140, int(round(float(op.get("radius") or 18)))))
            pts = op.get("points") or []
            if len(pts) == 1:
                px, py = int(round(float(pts[0][0]))), int(round(float(pts[0][1])))
                cv2.circle(paint, (px, py), radius, 1, thickness=-1)
            elif len(pts) >= 2:
                for i in range(len(pts) - 1):
                    p1 = (int(round(float(pts[i][0]))), int(round(float(pts[i][1]))))
                    p2 = (int(round(float(pts[i + 1][0]))), int(round(float(pts[i + 1][1]))))
                    cv2.line(paint, p1, p2, 1, thickness=radius * 2)
        om[(paint > 0) & ink_valid] = val
    return om


def _compute_auto_trim_roi(
    owner_map: np.ndarray,
    own_a: int,
    own_b: int,
    up_b: int | None,
    dn_a: int | None,
    sp: float,
) -> tuple[int, int]:
    """Compute automatic tight vertical crop bounds [auto_c_top, auto_c_bot] around owned ink."""
    rh = int(owner_map.shape[0])
    own_ys = np.where(owner_map == 1)[0]
    if own_ys.size:
        auto_c_top = max(0, min(own_a - int(round(2.0 * sp)), int(own_ys.min()) - int(round(0.85 * sp))))
        auto_c_bot = min(rh, max(own_b + int(round(2.0 * sp)), int(own_ys.max()) + int(round(0.85 * sp))))
    else:
        auto_c_top = max(0, own_a - int(round(2.2 * sp)))
        auto_c_bot = min(rh, own_b + int(round(2.2 * sp)))
    if up_b is not None:
        auto_c_top = max(auto_c_top, max(0, up_b - int(round(0.4 * sp))))
    if dn_a is not None:
        auto_c_bot = min(auto_c_bot, min(rh, dn_a + int(round(0.4 * sp))))
    return int(auto_c_top), int(auto_c_bot)


def _is_corridor_margin_or_barline_box(
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    bar_xs_roi: list[int] | None,
    sp: float,
    cor_h: float | None = None,
) -> bool:
    """Return True if a corridor bbox sits in the left/right system structural margin
    (system barline, bracket, curved sub-bracket, brace tip, left-margin label stub)
    or is a tall vertical barline remnant (never drops horizontal slurs/hairpins or compact dynamics/accidentals)."""
    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1

    # 1. Pure tall narrow vertical line spanning >=50% of corridor height anywhere (only barlines/brackets do this)
    if (
        cor_h is not None
        and cor_h > 0
        and bw <= max(14, int(round(2.0 * sp)))
        and bh >= max(int(round(3.0 * sp)), int(round(0.50 * cor_h)))
        and bh >= bw * 2.0
    ):
        return True

    if not bar_xs_roi:
        return False
    x_left_roi = int(bar_xs_roi[0])
    x_right_roi = int(bar_xs_roi[-1]) if len(bar_xs_roi) >= 2 else None
    margin_pad = max(10, int(round(1.60 * sp)))
    if bx1 <= x_left_roi + margin_pad:
        return True
    # Left-edge curved bracket / clef-hook vertical stub hugging x_left_roi (before bar 1 music starts)
    if (
        bx0 <= x_left_roi + max(8, int(round(1.40 * sp)))
        and bx1 <= x_left_roi + max(18, int(round(3.0 * sp)))
        and bh >= bw * 1.25
    ):
        return True
    if x_right_roi is not None and bx0 >= x_right_roi - margin_pad:
        return True
    if bw <= max(14, int(round(1.80 * sp))) and bh >= max(int(round(1.8 * sp)), int(round(bw * 1.45))):
        xc = 0.5 * (bx0 + bx1)
        tol = max(7.0, 1.10 * sp)
        if any(abs(xc - float(bx)) <= tol for bx in bar_xs_roi):
            return True
    return False


def _detect_unit_doubts(
    roi_rgb: np.ndarray,
    owner_map: np.ndarray,
    collision_boxes: list[tuple[int, int, int, int]],
    sp: float,
    doubts_dir: Path,
    page_no: int,
    unit_idx: int,
    own_a: int = 0,
    own_b: int = 0,
    bar_xs_roi: list[int] | None = None,
    up_b: int | None = None,
    dn_a: int | None = None,
) -> list[dict[str, Any]]:
    """Detect genuinely doubtful spots (stem/slur collisions or ambiguous mid-corridor marks),
    tag severity ('critical' vs 'minor'), and export zoomed-in annotated local detail thumbnails."""
    rh, rw = owner_map.shape
    # (priority_area, kind, severity, label_zh, box)
    raw_doubts: list[tuple[int, str, str, str, tuple[int, int, int, int]]] = []

    for (x0, y0, x1, y1) in collision_boxes:
        if _is_corridor_margin_or_barline_box(x0, y0, x1, y1, bar_xs_roi, sp):
            continue
        if up_b is not None and y1 <= up_b:
            continue
        if dn_a is not None and y0 >= dn_a:
            continue
        area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
        # Already auto-split along minimum-ink seam -> minor check item (goes to details sub-tab)
        raw_doubts.append((area, "seam_collision", "minor", "上下行粘连已自动切缝", (x0, y0, x1, y1)))

    amb_u8 = (owner_map == 3).astype(np.uint8)
    if amb_u8.any():
        # Dilate horizontally so letters in an ambiguous word merge into ONE doubt detail box
        kern_w = max(9, int(round(sp * 2.4)))
        kern_h = max(5, int(round(sp * 1.2)))
        amb_grp = cv2.dilate(amb_u8, np.ones((kern_h, kern_w), np.uint8))
        n_a, l_a, st_a, _ = cv2.connectedComponentsWithStats(amb_grp, connectivity=8)
        for cid in range(1, n_a):
            ax0 = int(st_a[cid, cv2.CC_STAT_LEFT])
            ay0 = int(st_a[cid, cv2.CC_STAT_TOP])
            aw = int(st_a[cid, cv2.CC_STAT_WIDTH])
            ah = int(st_a[cid, cv2.CC_STAT_HEIGHT])
            sub_bin = amb_u8[ay0 : ay0 + ah, ax0 : ax0 + aw]
            sub_ink = int(sub_bin.sum())
            if sub_ink < max(45, int(round(sp * sp * 0.45))):
                continue
            ys_s, xs_s = np.where(sub_bin > 0)
            bx0 = ax0 + int(xs_s.min())
            by0 = ay0 + int(ys_s.min())
            bx1 = ax0 + int(xs_s.max())
            by1 = ay0 + int(ys_s.max())
            raw_w = bx1 - bx0 + 1
            raw_h = by1 - by0 + 1
            # Ignore left/right structural margins, bracket/brace tips, and tall vertical barline remnants
            cor_h_d = (
                float(own_a - up_b) if (up_b is not None and 0.5 * (by0 + by1) < 0.5 * (own_a + own_b))
                else (float(dn_a - own_b) if dn_a is not None else None)
            )
            if _is_corridor_margin_or_barline_box(bx0, by0, bx1, by1, bar_xs_roi, sp, cor_h=cor_h_d):
                continue
            if raw_w <= max(10, int(round(sp * 0.95))) and raw_h >= raw_w * 2.2:
                continue
            # Ignore markings clipped by the outer ROI border or outside adjacent staff corridors
            if (bx0 <= 1 or bx1 >= rw - 2 or by0 <= 1 or by1 >= rh - 2) and (raw_w <= 6.0 * sp or raw_h <= 3.5 * sp):
                continue
            if (up_b is not None and by1 <= up_b) or (dn_a is not None and by0 >= dn_a):
                continue
            # Unassigned corridor markings (dynamics, articulations, slurs) are currently erased in Clean -> main priority!
            raw_doubts.append((
                sub_ink + 5000,
                "ambiguous_corridor",
                "critical",
                "走廊强弱/演奏法/连线归属未决",
                (bx0, by0, bx1, by1),
            ))

    if not raw_doubts:
        return []

    # Sort by significance (critical first, then largest ink area) and keep top 2 distinct regions per unit
    raw_doubts.sort(key=lambda t: (0 if t[2] == "critical" else 1, -t[0]))
    chosen: list[tuple[int, str, str, str, tuple[int, int, int, int]]] = []
    for item in raw_doubts:
        bx0, by0, bx1, by1 = item[4]
        overlaps = False
        for prev in chosen:
            px0, py0, px1, py1 = prev[4]
            if min(bx1, px1) >= max(bx0, px0) - 20 and min(by1, py1) >= max(by0, py0) - 20:
                overlaps = True
                break
        if not overlaps:
            chosen.append(item)
        if len(chosen) >= 2:
            break

    doubts_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    pad_x = max(70, int(round(sp * 7.5)))
    pad_y = max(50, int(round(sp * 5.0)))
    own_mid = 0.5 * (own_a + own_b)

    for idx_d, (score_a, kind, sev, lbl_zh, (bx0, by0, bx1, by1)) in enumerate(chosen, start=1):
        cx0 = max(0, bx0 - pad_x)
        cy0 = max(0, by0 - pad_y)
        cx1 = min(rw, bx1 + pad_x)
        cy1 = min(rh, by1 + pad_y)
        patch = roi_rgb[cy0:cy1, cx0:cx1].astype(np.float32)
        om_sub = owner_map[cy0:cy1, cx0:cx1]
        m_own = (om_sub == 1)
        m_nb = (om_sub == 2)
        m_amb = (om_sub == 3)
        patch[m_own] = patch[m_own] * 0.65 + np.array([16, 185, 129], dtype=np.float32) * 0.35
        patch[m_nb] = patch[m_nb] * 0.65 + np.array([239, 68, 68], dtype=np.float32) * 0.35
        patch[m_amb] = patch[m_amb] * 0.45 + np.array([245, 158, 11], dtype=np.float32) * 0.55
        im_d = Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im_d)
        dr.rectangle(
            [max(1, bx0 - cx0 - 4), max(1, by0 - cy0 - 4), min(im_d.width - 2, bx1 - cx0 + 4), min(im_d.height - 2, by1 - cy0 + 4)],
            outline=(217, 119, 6),
            width=3,
        )
        d_name = f"p{page_no:03d}_u{unit_idx:02d}_d{idx_d}.png"
        d_path = doubts_dir / d_name
        im_d.save(d_path, format="PNG", optimize=True)
        corridor = "upper" if (0.5 * (by0 + by1) < own_mid) else "lower"
        out.append({
            "kind": kind,
            "severity": sev,
            "corridor": corridor,
            "label_zh": lbl_zh,
            "detail_file": d_name,
            "bbox_roi": [bx0, by0, bx1, by1],
            "area_px": int(score_a),
            "ai_status": "pending",
            "ai_confidence": "",
            "ai_symbol_zh": "",
            "ai_reason_zh": "",
        })
    return out


def _render_unit_outputs(
    roi_rgb: np.ndarray,
    roi_bg: np.ndarray,
    owner_map: np.ndarray,
    *,
    win_x0: int,
    win_y0: int,
    own_a: int,
    own_b: int,
    up_b: int | None,
    dn_a: int | None,
    sp: float,
    x_left_grid: float,
    measure_boxes: list[list[float]],
    global_m_start: int,
    page_no: int,
    unit_idx: int,
    staff_ids: list[int],
    label_zh: str,
    clean_dst: Path,
    ghost_dst: Path,
    windows_dir: Path,
    window_bars: int = 3,
    window_overlap: int = 1,
    custom_c_top: int | None = None,
    custom_c_bot: int | None = None,
    up_a: int | None = None,
    dn_b: int | None = None,
    prev_is_same_sys: bool = True,
    next_is_same_sys: bool = True,
    prev_all_rest: bool = False,
    next_all_rest: bool = False,
    inline_changes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize Clean PNG, Adaptive-Context Ghost PNG, and hardened Overlapping Measure Windows."""
    rh, rw = owner_map.shape

    # 1. Compute automatic tight vertical trim around owned ink
    auto_c_top, auto_c_bot = _compute_auto_trim_roi(owner_map, own_a, own_b, up_b, dn_a, sp)

    if custom_c_top is not None:
        c_top = max(0, min(rh - 16, int(round(custom_c_top))))
    else:
        c_top = auto_c_top
    if custom_c_bot is not None:
        c_bot = max(c_top + 16, min(rh, int(round(custom_c_bot))))
    else:
        c_bot = max(c_top + 16, auto_c_bot)

    # 2. Synthesize CLEAN image (for Copista-28m: erase neighbor & ambiguous ink to exact local paper bg)
    clean_rgb = roi_rgb.copy()
    erase_mask = (owner_map == 2) | (owner_map == 3)
    erase_dil = cv2.dilate(erase_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    erase_final = erase_dil & (owner_map != 1)
    clean_rgb[erase_final] = roi_bg[erase_final]

    clean_crop = clean_rgb[c_top:c_bot, :]
    clean_dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(clean_crop).save(clean_dst, format="PNG", optimize=True)

    # 3. Synthesize GHOST-CONTEXT image (for Vision LLM: neighbor ink faded to 20%, ambiguous at 72%!)
    ghost_rgb = roi_rgb.astype(np.float32)
    bg_f = roi_bg.astype(np.float32)
    nb_mask = (owner_map == 2)
    nb_dil = (cv2.dilate(nb_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (owner_map != 1) & (owner_map != 3)
    ghost_rgb[nb_dil] = bg_f[nb_dil] * 0.80 + ghost_rgb[nb_dil] * 0.20
    amb_mask = (owner_map == 3)
    ghost_rgb[amb_mask] = bg_f[amb_mask] * 0.28 + ghost_rgb[amb_mask] * 0.72
    ghost_u8 = np.clip(ghost_rgb, 0, 255).astype(np.uint8)

    # Adaptive content-aware Ghost peek:
    # - Expand outward into adjacent neighbor staves ONLY when they contain active musical notation
    # - Skip expanding into empty/all-rest staves, cross-system margins, or large multi-line text blocks!
    def _neighbor_has_useful_music(band_a: int | None, band_b: int | None, is_same_sys: bool, is_all_rest: bool) -> bool:
        if not is_same_sys or is_all_rest or band_b is None:
            return False
        ba = band_a if band_a is not None else max(0, int(band_b) - int(round(4.0 * sp)))
        ya = max(0, int(ba) - int(round(1.0 * sp)))
        yb = min(rh, int(band_b) + int(round(1.0 * sp)) + 1)
        if yb <= ya + 4:
            return False
        x_skip = min(rw - 1, max(0, int(round(x_left_grid - win_x0 + 8.5 * sp))))
        if rw - x_skip < max(24, int(round(sp * 4.0))):
            x_skip = 0
        nb_ink = (owner_map[ya:yb, x_skip:] > 0).astype(np.uint8)
        if int(nb_ink.sum()) < max(120, int(round(sp * sp * 1.5))):
            return False
        hk = np.ones((1, max(15, int(round(sp * 3.0)))), dtype=np.uint8)
        hl = cv2.morphologyEx(nb_ink, cv2.MORPH_OPEN, hk)
        non_staff = (nb_ink > 0) & (hl == 0)
        return int(non_staff.sum()) >= max(140, int(round(sp * sp * 1.9)))

    def _corridor_is_dense_text_block(cor_a: int, cor_b: int) -> bool:
        ya, yb = max(0, int(cor_a)), min(rh, int(cor_b))
        if yb - ya < max(30, int(round(sp * 5.0))):
            return False
        sub = (owner_map[ya:yb, :] == 2).astype(np.uint8)
        if int(sub.sum()) < max(350, int(round(sp * sp * 4.5))):
            return False
        row_has = sub.sum(axis=1) >= max(12, int(round(sp * 2.0)))
        if row_has.size < 4:
            return False
        transitions = int(np.sum((~row_has[:-1]) & row_has[1:])) + (1 if row_has[0] else 0)
        return transitions >= 3

    compact_ghost_pad = int(round(2.8 * sp))
    max_ghost_peek = int(round(16.0 * sp))

    up_peek_ok = (
        up_b is not None
        and _neighbor_has_useful_music(up_a, up_b, prev_is_same_sys, prev_all_rest)
        and not _corridor_is_dense_text_block(int(up_b) + 1, own_a)
    )
    if up_peek_ok:
        up_target_y = (int(up_a) - int(round(1.2 * sp))) if up_a is not None else (int(up_b) - int(round(4.8 * sp)))
        g_top = min(c_top, max(0, max(up_target_y, own_a - max_ghost_peek)))
    else:
        g_top = min(c_top, max(0, own_a - compact_ghost_pad))

    dn_peek_ok = (
        dn_a is not None
        and _neighbor_has_useful_music(dn_a, dn_b if dn_b is not None else min(rh - 1, int(dn_a) + int(round(4.0 * sp))), next_is_same_sys, next_all_rest)
        and not _corridor_is_dense_text_block(own_b + 1, int(dn_a))
    )
    if dn_peek_ok:
        dn_target_y = (int(dn_b) + int(round(1.2 * sp))) if dn_b is not None else (int(dn_a) + int(round(4.8 * sp)))
        g_bot = max(c_bot, min(rh, min(dn_target_y, own_b + max_ghost_peek)))
    else:
        g_bot = max(c_bot, min(rh, own_b + compact_ghost_pad))

    ghost_body = ghost_u8[g_top:g_bot, :]
    title_h = max(22, int(round(sp * 2.0)))
    pill_h = max(24, int(round(sp * 2.2)))
    hdr_h = title_h + pill_h
    ghost_canvas = Image.new("RGB", (rw, ghost_body.shape[0] + hdr_h), (248, 250, 252))
    ghost_canvas.paste(Image.fromarray(ghost_body), (0, hdr_h))
    gdraw = ImageDraw.Draw(ghost_canvas)
    gdraw.rectangle([0, 0, rw, title_h - 1], fill=(241, 245, 249))
    gdraw.line([(0, title_h - 1), (rw, title_h - 1)], fill=(226, 232, 240), width=1)
    gdraw.line([(0, hdr_h - 1), (rw, hdr_h - 1)], fill=(203, 213, 225), width=2)
    mfont = _load_badge_font(max(13, int(round(sp * 1.4))))
    zh_hdr_font = _load_zh_font(max(13, int(round(sp * 1.25))), bold=True)
    gdraw.text((8, max(2, (title_h - 16) // 2)), f"P{page_no} #{','.join(str(x) for x in staff_ids)} {label_zh}", fill=(30, 41, 59), font=zh_hdr_font)

    mboxes = measure_boxes or []
    for mi, (mx0, mx1) in enumerate(mboxes):
        lx0 = max(0, int(round(mx0 - win_x0)))
        lx1 = min(rw - 1, int(round(mx1 - win_x0)))
        gm_no = global_m_start + mi
        gdraw.line([(lx0, title_h), (lx0, hdr_h + ghost_body.shape[0])], fill=(234, 88, 12), width=2)
        if mi == len(mboxes) - 1:
            gdraw.line([(lx1, title_h), (lx1, hdr_h + ghost_body.shape[0])], fill=(234, 88, 12), width=2)
        cx_m = (lx0 + lx1) // 2
        m_lbl = f"M{gm_no}"
        tb = gdraw.textbbox((0, 0), m_lbl, font=mfont)
        tw = tb[2] - tb[0]
        pill_x0 = max(lx0 + 3, cx_m - tw // 2 - 6)
        pill_x1 = min(lx1 - 3, pill_x0 + tw + 12)
        if pill_x1 > pill_x0 + 10:
            gdraw.rounded_rectangle([pill_x0, title_h + 3, pill_x1, hdr_h - 4], radius=4, fill=(255, 237, 213), outline=(234, 88, 12), width=1)
            gdraw.text((pill_x0 + 6, title_h + max(3, (pill_h - (tb[3] - tb[1])) // 2 - tb[1])), m_lbl, fill=(154, 52, 18), font=mfont)

    ghost_dst.parent.mkdir(parents=True, exist_ok=True)
    ghost_canvas.save(ghost_dst, format="PNG", optimize=True)

    # 4. Export hardened overlapping 2-4 measure window crops:
    #    - True clef+key-sig valley cut for `hdr_strip` (never slices Bar 1 notes into reminder strip!)
    #    - Mid-system inline transposition/clef-change awareness (`clef_key_may_changed`)
    #    - Generous 1.4*sp barline margins + exact per-measure window coordinates for Step 4
    windows_out: list[dict[str, Any]] = []
    if mboxes:
        windows_dir.mkdir(parents=True, exist_ok=True)
        x_left_roi_f = x_left_grid - win_x0
        hdr_x0 = max(0, int(round(x_left_roi_f - 1.4 * sp)))
        bar1_w = max(1.0, float(mboxes[0][1] - mboxes[0][0]))
        max_hdr_x1 = min(
            rw,
            int(round(min(x_left_grid + 8.6 * sp, mboxes[0][0] + bar1_w * 0.42) - win_x0)),
        )
        # Find clean white valley immediately after clef + key signature inside Bar 1
        hdr_x1 = max_hdr_x1
        ya_h = max(0, own_a - int(round(1.0 * sp)))
        yb_h = min(rh, own_b + int(round(1.0 * sp)) + 1)
        if max_hdr_x1 > hdr_x0 + int(round(3.2 * sp)) and yb_h > ya_h + 4:
            own_sub = (owner_map[ya_h:yb_h, hdr_x0:max_hdr_x1] == 1).astype(np.uint8)
            hk_h = np.ones((1, max(12, int(round(sp * 2.5)))), dtype=np.uint8)
            hl_h = cv2.morphologyEx(own_sub, cv2.MORPH_OPEN, hk_h)
            col_ns = ((own_sub > 0) & (hl_h == 0)).sum(axis=0)
            # Scan right after clef (>= 2.6*sp past left barline) for first real gap after clef/key-sig
            clef_end_rel = max(int(round(3.2 * sp)), int(round(x_left_roi_f - hdr_x0 + 2.5 * sp)))
            min_valley_w = max(3, int(round(0.55 * sp)))
            max_ks_gap = max(6, int(round(1.35 * sp)))
            # Walk across key-sig accidental cluster; stop at the first gap wider than inter-accidental spacing
            # (or wide enough valley after at least the clef)
            x_cur = min(len(col_ns) - 1, clef_end_rel)
            while x_cur < len(col_ns):
                if col_ns[x_cur] == 0:
                    v_start = x_cur
                    while x_cur < len(col_ns) and col_ns[x_cur] == 0:
                        x_cur += 1
                    v_w = x_cur - v_start
                    if v_w >= max_ks_gap or (v_w >= min_valley_w and (hdr_x0 + v_start - x_left_roi_f) >= 4.2 * sp):
                        hdr_x1 = min(max_hdr_x1, hdr_x0 + v_start + max(2, int(round(0.25 * sp))))
                        break
                else:
                    x_cur += 1

        hdr_strip_base = ghost_canvas.crop((hdr_x0, 0, hdr_x1, ghost_canvas.height)) if hdr_x1 > hdr_x0 + 16 else None
        if hdr_strip_base is not None:
            # Subtle cool-blue tint on the music body + crisp "参考头" pill so Step 4 VLM never transcribes it as Bar 1 notes
            hs_arr = np.asarray(hdr_strip_base).astype(np.float32)
            hs_arr[hdr_h:, :, :] = hs_arr[hdr_h:, :, :] * 0.94 + np.array([219.0, 234.0, 254.0], dtype=np.float32) * 0.06
            hdr_strip = Image.fromarray(np.clip(hs_arr, 0, 255).astype(np.uint8))
            hd = ImageDraw.Draw(hdr_strip)
            hd.rectangle([0, 0, hdr_strip.width - 1, hdr_h - 1], fill=(239, 246, 255))
            hd.line([(0, hdr_h - 1), (hdr_strip.width - 1, hdr_h - 1)], fill=(147, 197, 253), width=2)
            ref_font = _load_zh_font(max(12, int(round(sp * 1.15))), bold=True)
            hd.text((6, max(4, (hdr_h - 16) // 2)), "谱头参考", fill=(30, 64, 175), font=ref_font)
        else:
            hdr_strip = None

        # Check mid-system clef/key/transposition changes recorded in Step 2
        change_bars: list[int] = []
        for ch in (inline_changes or []):
            if isinstance(ch, dict):
                ck = str(ch.get("kind") or "").lower()
                if any(k in ck for k in ("transpos", "key", "clef", "instrument")):
                    try:
                        change_bars.append(int(ch.get("bar_in_system") or 999))
                    except Exception:
                        pass

        n_m = len(mboxes)
        step = max(1, window_bars - window_overlap)
        starts = list(range(0, n_m, step))
        if not starts:
            starts = [0]
        if len(starts) >= 2 and starts[-1] + window_bars >= n_m and (n_m - starts[-1]) <= window_overlap:
            starts.pop()

        for win_seq, s_i in enumerate(starts):
            e_i = min(n_m - 1, s_i + window_bars - 1)
            wx0 = max(0, int(round(mboxes[s_i][0] - win_x0 - (1.8 * sp if s_i == 0 else 1.4 * sp))))
            wx1 = min(rw, int(round(mboxes[e_i][1] - win_x0 + 1.4 * sp)))
            if wx1 <= wx0 + 20:
                continue
            win_im = ghost_canvas.crop((wx0, 0, wx1, ghost_canvas.height))
            has_prepended_hdr = False
            header_width_px = 0
            clef_key_may_changed = bool(s_i > 0 and any(cb <= (s_i + 1) for cb in change_bars))
            if s_i > 0 and hdr_strip is not None:
                sep_w = 10
                comb = Image.new("RGB", (hdr_strip.width + sep_w + win_im.width, win_im.height), (255, 255, 255))
                comb.paste(hdr_strip, (0, 0))
                cd = ImageDraw.Draw(comb)
                sep_bg = (254, 243, 199) if clef_key_may_changed else (219, 234, 254)
                sep_fg = (217, 119, 6) if clef_key_may_changed else (37, 99, 235)
                cd.rectangle([hdr_strip.width, 0, hdr_strip.width + sep_w - 1, win_im.height], fill=sep_bg)
                cd.line([(hdr_strip.width + sep_w // 2, 0), (hdr_strip.width + sep_w // 2, win_im.height)], fill=sep_fg, width=2)
                comb.paste(win_im, (hdr_strip.width + sep_w, 0))
                win_im = comb
                has_prepended_hdr = True
                header_width_px = int(hdr_strip.width + sep_w)

            # Record exact measure coordinates inside this window PNG for Step 4 reconciliation
            prev_end = (starts[win_seq - 1] + window_bars - 1) if win_seq > 0 else -1
            next_start = starts[win_seq + 1] if (win_seq + 1) < len(starts) else 999999
            measures_in_win: list[dict[str, Any]] = []
            for mi_w in range(s_i, e_i + 1):
                mx_a = max(header_width_px, header_width_px + int(round(mboxes[mi_w][0] - win_x0 - wx0)))
                mx_b = min(win_im.width, header_width_px + int(round(mboxes[mi_w][1] - win_x0 - wx0)))
                measures_in_win.append({
                    "global_m": global_m_start + mi_w,
                    "bar_in_system": mi_w + 1,
                    "x0": int(mx_a),
                    "x1": int(mx_b),
                    "is_overlap_left": bool(mi_w <= prev_end),
                    "is_overlap_right": bool(mi_w >= next_start),
                })

            gm_a = global_m_start + s_i
            gm_b = global_m_start + e_i
            w_name = f"p{page_no:03d}_u{unit_idx:02d}_m{gm_a:03d}-{gm_b:03d}.png"
            w_path = windows_dir / w_name
            win_im.save(w_path, format="PNG", optimize=True)
            windows_out.append({
                "file": w_name,
                "path": str(w_path),
                "bar_in_system_start": s_i + 1,
                "bar_in_system_end": e_i + 1,
                "global_m_start": gm_a,
                "global_m_end": gm_b,
                "has_clef_key_reminder": has_prepended_hdr,
                "header_width_px": header_width_px,
                "clef_key_may_changed": clef_key_may_changed,
                "window_size": [int(win_im.width), int(win_im.height)],
                "measures_in_window": measures_in_win,
            })

    return {
        "clean_path": str(clean_dst),
        "clean_file": clean_dst.name,
        "ghost_path": str(ghost_dst),
        "ghost_file": ghost_dst.name,
        "clean_bbox_px": [win_x0, win_y0 + c_top, win_x0 + rw, win_y0 + c_bot],
        "ghost_bbox_px": [win_x0, win_y0 + g_top, win_x0 + rw, win_y0 + g_bot],
        "clean_trim_roi": [int(c_top), int(c_bot)],
        "auto_trim_roi": [int(auto_c_top), int(auto_c_bot)],
        "ghost_peek_up": bool(up_peek_ok),
        "ghost_peek_dn": bool(dn_peek_ok),
        "windows": windows_out,
    }


def _sever_corridors_for_cc(
    roi_ink: np.ndarray,
    *,
    own_a: int,
    own_b: int,
    up_b: int | None,
    dn_a: int | None,
    bar_xs_roi: list[int],
    sp: float,
    staff_h: float,
    prev_is_same_sys: bool = True,
    next_is_same_sys: bool = True,
    enable_band_extension: bool = False,
) -> np.ndarray:
    """Temporarily sever cross-staff barlines, thick left system barlines/brackets, and tall header time-sigs
    STRICTLY inside inter-staff corridors so adjacent staves never merge into one giant connected component."""
    rh, rw = roi_ink.shape
    cc_work = roi_ink.copy()
    cor_span = max(
        (own_a - up_b) if (up_b is not None and own_a > up_b) else 0,
        (dn_a - own_b) if (dn_a is not None and dn_a > own_b) else 0,
        int(round(sp * 3.0)),
    )
    # Require tall_h > eff_staff_h + 65% of corridor so single-staff stems (and 1-line percussion) are NEVER cut!
    eff_staff_h = max(float(staff_h), 4.0 * sp)
    tall_h = max(18, int(round(eff_staff_h * 1.25 + cor_span * 0.65)))
    # Dilate horizontally by 3px BEFORE vertical opening to handle scan slant/thick double barlines
    dil3 = cv2.dilate(roi_ink, np.ones((1, 3), np.uint8))
    tall_vert = cv2.morphologyEx(dil3, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall_h)))
    tall_vert = cv2.dilate(tall_vert, np.ones((1, 3), np.uint8))

    x_left_roi = bar_xs_roi[0] if bar_xs_roi else None
    x_right_roi = bar_xs_roi[-1] if len(bar_xs_roi) >= 2 else None

    def _sever_one(cy0: int, cy1: int, sever_barlines: bool) -> None:
        if cy1 <= cy0 + 1:
            return
        # 1. Sever all tall cross-staff vertical strokes across the corridor
        cc_work[cy0 : cy1 + 1, :][tall_vert[cy0 : cy1 + 1, :] > 0] = 0
        if not sever_barlines:
            if (cy1 - cy0) >= int(round(4.2 * sp)):
                # Universal inter-system collision guard (both classical & Band scores):
                # if a thin vertical barline tick or low stem dangling from System 1's bottom staff
                # grazes a System 2 top-of-system sign (`to ⊕ ②`, `[B]`, tempo text, chord `Em-6`),
                # sever the narrow pinch neck so System 1 never steals System 2's top marks!
                cor_sub = cc_work[cy0 : cy1 + 1, :]
                n_sub, l_sub, st_sub, _ = cv2.connectedComponentsWithStats(cor_sub, connectivity=8)
                max_neck_w = max(5, int(round(0.55 * sp)))
                min_reach_y = int(round(2.8 * sp))
                y_lo_rel = 0
                y_hi_rel = min((cy1 - cy0) - int(round(1.6 * sp)), int(round(2.35 * sp)))
                if y_hi_rel > y_lo_rel:
                    for cid_s in range(1, n_sub):
                        sy0 = int(st_sub[cid_s, cv2.CC_STAT_TOP])
                        sh = int(st_sub[cid_s, cv2.CC_STAT_HEIGHT])
                        sw = int(st_sub[cid_s, cv2.CC_STAT_WIDTH])
                        sx0 = int(st_sub[cid_s, cv2.CC_STAT_LEFT])
                        sy1 = sy0 + sh - 1
                        if sy0 > 1 or sy1 < min_reach_y or sw < max(12, int(round(1.3 * sp))):
                            continue
                        sub_m = (l_sub[0 : sy1 + 1, sx0 : sx0 + sw] == cid_s)
                        best_r = -1
                        best_w = 99999
                        for rr in range(y_lo_rel, min(y_hi_rel, sy1 - max(8, int(round(1.0 * sp)))) + 1):
                            rw_cnt = int(sub_m[rr].sum())
                            if 0 < rw_cnt <= max_neck_w and rw_cnt <= best_w:
                                best_w = rw_cnt
                                best_r = rr
                        if best_r >= 0:
                            below_cols = sub_m[best_r + 1 : sy1 + 1].any(axis=0)
                            if int(below_cols.sum()) >= max(12, int(round(1.3 * sp))):
                                neck_cols = np.where(sub_m[best_r])[0] + sx0
                                if neck_cols.size:
                                    nx0 = max(0, int(neck_cols.min()) - 1)
                                    nx1 = min(rw, int(neck_cols.max()) + 2)
                                    cut_a = max(cy0, cy0 + best_r - 1)
                                    cut_b = min(cy1, cy0 + best_r)
                                    cc_work[cut_a : cut_b + 1, nx0:nx1] = 0
            return

        # 2. Sever thick left system barline + bracket AND right end barline generously across full corridor
        if x_left_roi is not None and 0 <= x_left_roi < rw:
            lx0 = max(0, x_left_roi - max(7, int(round(sp * 1.4))))
            lx1 = min(rw, x_left_roi + max(5, int(round(sp * 0.9))) + 1)
            cc_work[cy0 : cy1 + 1, lx0:lx1] = 0
        if x_right_roi is not None and 0 <= x_right_roi < rw:
            rx0 = max(0, x_right_roi - max(5, int(round(sp * 0.9))))
            rx1 = min(rw, x_right_roi + max(6, int(round(sp * 1.1))) + 1)
            cc_work[cy0 : cy1 + 1, rx0:rx1] = 0

        # 3. Sever internal barlines using ONLY a narrow middle corridor band so arch slurs near staff edges stay intact
        for bx in bar_xs_roi[1:-1]:
            if 0 <= bx < rw:
                xa_b = max(0, bx - max(2, int(round(sp * 0.42))))
                xb_b = min(rw, bx + max(2, int(round(sp * 0.42))) + 1)
                sub_b = roi_ink[cy0 : cy1 + 1, xa_b:xb_b]
                if sub_b.size and float(sub_b.any(axis=1).mean()) >= 0.55:
                    cc_work[cy0 : cy1 + 1, xa_b:xb_b] = 0

        # 4. In the left header zone (clef + giant 2/2 time signature), if any ink spans 100% of the corridor,
        #    cut a clean 3px horizontal midline seam so giant cross-staff time-sigs never fuse staves!
        if x_left_roi is not None:
            hx0 = max(0, x_left_roi)
            hx1 = min(rw, x_left_roi + max(18, int(round(sp * 7.0))))
            if hx1 > hx0:
                hdr_sub = cc_work[cy0 : cy1 + 1, hx0:hx1]
                # Check columns with high vertical continuity inside header
                col_span = hdr_sub.mean(axis=0)
                if float(col_span.max()) >= 0.65:
                    mid_r = (cy0 + cy1) // 2
                    cc_work[max(cy0, mid_r - 1) : min(cy1, mid_r + 1) + 1, hx0:hx1] = 0

    if up_b is not None and own_a > up_b + 1:
        _sever_one(up_b + 1, own_a - 1, sever_barlines=prev_is_same_sys)
    if dn_a is not None and dn_a > own_b + 1:
        _sever_one(own_b + 1, dn_a - 1, sever_barlines=next_is_same_sys)
    return cc_work


def _split_local_collision_runs(
    cc_mask: np.ndarray,
    cor_y0: int,
    cor_y1: int,
    sp: float,
) -> list[tuple[int, int, int]]:
    """Find ONLY the local X-spans where `cc_mask` actually crosses inside [cor_y0..cor_y1],
    returning [(x0, x1, local_cut_y), ...]. Never produces a bogus full-width 800px collision box!"""
    if cor_y1 <= cor_y0:
        return []
    rw = cc_mask.shape[1]
    cor_cols = cc_mask[cor_y0 : cor_y1 + 1, :].any(axis=0).astype(np.uint8)
    if not cor_cols.any():
        return []
    # Bridge tiny horizontal gaps within one colliding chord/slur (<= 2.5*sp)
    gap_k = max(5, int(round(sp * 2.5)))
    bridged = cv2.dilate(cor_cols.reshape(1, -1), np.ones((1, gap_k), np.uint8)).ravel()
    runs: list[tuple[int, int, int]] = []
    x = 0
    while x < rw:
        if bridged[x]:
            x0 = x
            while x + 1 < rw and bridged[x + 1]:
                x += 1
            x1 = x
            sub_cc = cc_mask[:, x0 : x1 + 1]
            cut_y = _find_min_ink_seam_y(sub_cc, cor_y0, cor_y1)
            runs.append((x0, x1, cut_y))
        x += 1
    return runs


_VOCAL_UNIT_HINTS = (
    "soprano", "sopran", "soprani", "sopranos", "mezzo", "contralto", "contralti", "alto voice",
    "tenor", "tenori", "tenors", "baritone", "bariton", "bass voice",
    "choir", "chorus", "chor", "choeur", "coro", "frauen", "manner", "männer",
    "voice", "vocal", "voix", "voci", "voce", "chant", "canto", "gesang", "stimme",
    "sprecher", "erzähler", "erzahler", "narrator", "reciter", "soloist", "singer",
    "der mann", "die frau", "女高音", "女中音", "女低音", "男高音", "男中音", "男低音",
    "合唱", "独唱", "领唱", "童声", "混声", "男声", "女声", "人声", "声乐",
)

_NON_VOCAL_INST_HINTS = (
    "viola", "viol", "violin", "cello", "contrabass", "double bass", "string bass", "strings",
    "sax", "flute", "clarinet", "oboe", "bassoon", "recorder", "cornet", "trumpet",
    "horn", "trombone", "tuba", "euphonium", "drum", "guitar", "clef",
    "中提琴", "低音提琴", "大提琴", "小提琴", "弦乐", "萨克斯", "长笛", "单簧管", "双簧管",
    "巴松", "大管", "小号", "圆号", "长号", "大号", "次中音号", "上低音号", "鼓",
)


def _is_vocal_unit(u: dict[str, Any] | None) -> bool:
    if not u:
        return False
    fam_raw = str(u.get("family") or "").strip().lower()
    if fam_raw == "vocal":
        return True
    if fam_raw in ("strings", "woodwinds", "woodwind", "brass", "percussion", "keyboard", "harp", "guitar"):
        return False
    canon = str(u.get("canonical_instrument") or "").strip()
    if canon:
        try:
            from app.music_instruments import resolve_instrument
            ent = resolve_instrument(canon)
            if ent is not None:
                return ent.family == "vocal"
        except Exception:
            pass
    # Fallback text match only on canonical + label_zh (do NOT let raw French 'Altos'/'Basses' players override instruments!)
    blob = " ".join([
        str(u.get("label_zh") or ""),
        canon,
    ]).lower()
    if any(k in blob for k in _NON_VOCAL_INST_HINTS):
        return False
    if any(k in blob for k in _VOCAL_UNIT_HINTS):
        return True
    return False


def _is_slur_or_hairpin_group(
    grp: list[int],
    stats: np.ndarray,
    sp: float,
) -> bool:
    """Return True if a corridor group is a wide thin curved slur/tie or crescendo/diminuendo hairpin
    (never mistaken for a vocal lyric word)."""
    n_cc = len(grp)
    if n_cc <= 0 or n_cc > 2:
        return False
    gx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp)
    gy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp)
    gx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp)
    gy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp)
    gw = gx1 - gx0 + 1
    gh = gy1 - gy0 + 1
    area = sum(int(stats[c, cv2.CC_STAT_AREA]) for c in grp)
    fill = float(area) / max(1.0, float(gw * gh))
    if n_cc == 1 and gw >= 2.8 * sp and gh > 0.45 * sp and gw >= gh * 2.3 and fill <= 0.28:
        return True
    if n_cc == 2 and gw >= 4.8 * sp and gh > 0.55 * sp and gw >= gh * 2.8 and fill <= 0.22:
        return True
    return False


def _is_vocal_corridor_text_group(
    grp: list[int],
    stats: np.ndarray,
    sp: float,
) -> bool:
    """Return True if a corridor group has text/lyric geometry (multi-CC word, stacked multi-line
    bilingual/verse lyric block whose individual glyphs are text-sized, compact/italic touching word
    such as 'my'/'crea'/'graceful,', or hyphen/punctuation), strictly excluding wide thin slurs/hairpins
    and tall chords/barlines."""
    n_cc = len(grp)
    if n_cc <= 0 or _is_slur_or_hairpin_group(grp, stats, sp):
        return False
    gx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp)
    gy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp)
    gx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp)
    gy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp)
    gw = gx1 - gx0 + 1
    gh = gy1 - gy0 + 1
    if n_cc >= 2:
        cc_hs = sorted(int(stats[c, cv2.CC_STAT_HEIGHT]) for c in grp)
        max_cc_h = cc_hs[-1]
        med_cc_h = cc_hs[len(cc_hs) // 2]
        if max_cc_h > 3.55 * sp or med_cc_h > 2.45 * sp:
            return False
        # Single-line word (gh <= 3.55*sp) OR stacked 2-3 line vocal lyric block (n_cc >= 4, gh <= 7.8*sp)
        if gh <= 3.55 * sp:
            return True
        if n_cc >= 4 and gh <= 7.8 * sp:
            return True
        return False
    # Single-CC compact or cursive/italic touching word (e.g. 'qu'il', 'my', 'A', 'crea', 'graceful,') or hyphen/punct
    if gh > 3.55 * sp:
        return False
    area = int(stats[grp[0], cv2.CC_STAT_AREA])
    fill = float(area) / max(1.0, float(gw * gh))
    if gw <= 2.4 * sp and gh <= 2.4 * sp:
        return True
    if gw <= 12.0 * sp and gh <= 3.55 * sp and fill >= 0.22:
        return True
    return False


def _detect_corridor_lyric_group_indices(
    groups: list[list[int]],
    stats: np.ndarray,
    sp: float,
    rw: int,
    cor_top: int,
    cor_bot: int,
    *,
    upper_is_vocal: bool = False,
) -> set[int]:
    """Detect indivisible horizontal vocal lyric line(s) hanging BELOW the upper staff of a corridor
    (supports 1-line solo lyrics AND stacked 2-4 line bilingual/multi-verse choral lyrics).
    Gould engraving law: lyrics ALWAYS sit below their singing staff along horizontal baselines,
    while the lower staff's dynamics/slurs/hairpins sit right above `cor_bot`.
    Returns the set of indices in `groups` that belong to those upper-staff lyric baselines."""
    cor_h = max(1.0, float(cor_bot - cor_top))
    if not groups or cor_h < 2.2 * sp:
        return set()

    max_frac_cand = 0.85 if upper_is_vocal else 0.62
    max_frac_lock = 0.87 if upper_is_vocal else 0.66
    min_bot_clear = 1.05 * sp if upper_is_vocal else 1.40 * sp
    max_top_drop = min(cor_h - min_bot_clear, 11.5 * sp) if upper_is_vocal else 5.8 * sp

    g_info: list[tuple[int, int, int, int, int, int, float, float, bool]] = []
    word_cands: list[tuple[int, int, int, int, int, int, float, float, bool]] = []
    for idx, grp in enumerate(groups):
        gx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp)
        gy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp)
        gx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp)
        gy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp)
        gw = gx1 - gx0 + 1
        gh = gy1 - gy0 + 1
        gcy = 0.5 * (gy0 + gy1)
        frac = (gcy - float(cor_top)) / cor_h
        is_txt = _is_vocal_corridor_text_group(grp, stats, sp)
        rec = (idx, gx0, gy0, gx1, gy1, len(grp), gcy, frac, is_txt)
        g_info.append(rec)
        if not is_txt or frac > max_frac_cand or (gy0 - cor_top) > max_top_drop or (cor_bot - gy1) < min_bot_clear:
            continue
        is_word_seed = (
            (len(grp) >= 2 and gh <= 2.9 * sp and gw >= 1.15 * sp)
            or (upper_is_vocal and len(grp) == 1 and 1.15 * sp <= gw <= 12.0 * sp and 0.65 * sp <= gh <= 2.6 * sp)
        )
        if is_word_seed:
            word_cands.append(rec)

    min_words = 2 if upper_is_vocal else 3
    min_ccs = 6 if upper_is_vocal else 14
    min_span = max(7.0 * sp, 0.12 * rw) if upper_is_vocal else max(14.0 * sp, 0.24 * rw)
    if len(word_cands) < min_words:
        return set()

    max_lines = 4 if upper_is_vocal else 1
    band_half = 1.05 * sp if upper_is_vocal else 1.25 * sp
    locked_idxs: set[int] = set()
    used_cand_idxs: set[int] = set()
    prev_baseline_ys: list[float] = []

    for line_k in range(max_lines):
        rem_cands = [w for w in word_cands if w[0] not in used_cand_idxs]
        req_words = min_words if line_k == 0 else 2
        req_ccs = min_ccs if line_k == 0 else 4
        req_span = min_span if line_k == 0 else max(5.5 * sp, 0.09 * rw)
        if len(rem_cands) < req_words:
            break

        best_cluster: list[tuple[int, int, int, int, int, int, float, float, bool]] = []
        best_score = -1.0
        for seed in rem_cands:
            sy = seed[6]
            if line_k >= 1 and prev_baseline_ys:
                # Additional stacked verse/translation line must sit cleanly BELOW an existing lyric baseline
                # (1.25*sp .. 4.0*sp vertical spacing) so it never latches onto lower-staff dynamics!
                nearest_above = min((sy - py for py in prev_baseline_ys if sy > py + 1.15 * sp), default=9999.0)
                nearest_below = min((py - sy for py in prev_baseline_ys if py > sy + 1.15 * sp), default=9999.0)
                if min(nearest_above, nearest_below) > 4.2 * sp:
                    continue
            cl = [w for w in rem_cands if abs(w[6] - sy) <= band_half]
            if len(cl) < req_words:
                continue
            tot_cc = sum(max(2 if upper_is_vocal else 1, w[5]) for w in cl)
            span_x = max(w[3] for w in cl) - min(w[1] for w in cl)
            if tot_cc < req_ccs or span_x < req_span:
                continue
            avg_frac = sum(w[7] for w in cl) / len(cl)
            score = float(tot_cc) * (1.25 - 0.35 * avg_frac)
            if score > best_score:
                best_score = score
                best_cluster = cl

        if not best_cluster:
            break

        ys_w: list[float] = []
        for w in best_cluster:
            ys_w.extend([w[6]] * max(1, w[5]))
        ys_w.sort()
        y_med = float(ys_w[len(ys_w) // 2])
        prev_baseline_ys.append(y_med)
        y_lo = y_med - (1.15 * sp if upper_is_vocal else 1.35 * sp)
        y_hi = y_med + (1.25 * sp if upper_is_vocal else 1.45 * sp)

        for idx, gx0, gy0, gx1, gy1, n_cc, gcy, frac, is_txt in g_info:
            if idx in locked_idxs:
                continue
            if frac >= max_frac_lock or (cor_bot - gy1) < (0.85 * sp if upper_is_vocal else 1.20 * sp):
                continue
            gw = gx1 - gx0 + 1
            gh = gy1 - gy0 + 1
            on_band = (y_lo <= gcy <= y_hi) or (upper_is_vocal and is_txt and gh > 2.9 * sp and gy0 <= y_hi and gy1 >= y_lo)
            if not on_band:
                continue
            is_extender = (n_cc == 1 and gh <= 0.50 * sp and gw >= 1.1 * sp and gy0 >= y_med - 0.35 * sp)
            if is_txt or is_extender:
                locked_idxs.add(idx)
                used_cand_idxs.add(idx)

    return locked_idxs


def _crop_unit_dual_images(
    rgb: np.ndarray,
    gray: np.ndarray,
    bg_rgb: np.ndarray,
    ink: np.ndarray,
    unit: dict[str, Any],
    prev_unit: dict[str, Any] | None,
    next_unit: dict[str, Any] | None,
    prev_sys_y1: float | None,
    next_sys_y0: float | None,
    measure_grid: dict[str, Any],
    global_m_start: int,
    *,
    clean_dst: Path,
    ghost_dst: Path,
    windows_dir: Path,
    roi_dir: Path,
    masks_dir: Path,
    doubts_dir: Path,
    page_no: int,
    unit_idx: int,
    window_bars: int = 3,
    window_overlap: int = 1,
    prev_is_same_sys: bool = True,
    next_is_same_sys: bool = True,
    saved_override: dict[str, Any] | None = None,
    enable_band_extension: bool = False,
) -> dict[str, Any]:
    """Perform non-rectangular connected-component ownership cropping for one CropUnit.
    Uses:
      - Inter-system neighbor awareness (never slams a rigid 7.5*sp cut through long slurs or tuplets)
      - Slur concavity law (⌒ upward arch -> lower staff; ◡ downward bowl -> upper staff)
      - Horizontal text-phrase grouping (never splits 'Moins lent' into 'oins en')
      - 2-pass ink-proximity attachment (tuplet digits '5'/'3' attach to own extended beams/notes)
    Exports Clean (for 28m), Ghost (for VLM), and overlapping measure windows.
    """
    h, w = gray.shape
    sp = max(6.0, float(unit["sp"]))
    y0_u = float(unit["y0"])
    y1_u = float(unit["y1"])

    # 1. Compute safe outer window (includes inter-system neighbors while excluding distant headers/footers)
    if prev_unit is not None:
        win_y0 = max(0, int(round(float(prev_unit["y0"]) - 1.5 * sp)))
    else:
        # Generous top-of-page reach for BOTH dense orchestral scores (sp=6..7px) and Band scores
        # so rehearsal boxes [A]/[B] and tempo headers are never shaved; _is_page_margin_plate still filters page headers.
        top_reach = max(11.0 * sp, 88.0)
        win_y0 = max(0, int(round(y0_u - top_reach)))

    if next_unit is not None:
        win_y1 = min(h, int(round(float(next_unit["y1"]) + 1.5 * sp)))
    else:
        win_y1 = min(h, int(round(y1_u + 8.0 * sp)))

    if win_y1 <= win_y0 + 8:
        win_y0 = max(0, int(round(y0_u - 3.0 * sp)))
        win_y1 = min(h, int(round(y1_u + 3.0 * sp)))

    x_left_grid = float(measure_grid.get("x_left") or unit["x0"] or 0.0)
    x_right_grid = float(measure_grid.get("x_right") or unit["x1"] or float(w))
    u_x0 = float(unit.get("x0") or x_left_grid)
    u_x1 = float(unit.get("x1") or x_right_grid)
    x_left_eff = min(x_left_grid, max(x_left_grid - 2.0 * sp, u_x0))
    x_right_eff = max(x_right_grid, min(x_right_grid + 2.0 * sp, u_x1))
    # Tight musical bounds: exclude left-margin instrument labels / empty paper and right-margin marks
    is_multi_staff = len(unit.get("staff_ids") or []) >= 2
    left_pad = (3.2 if is_multi_staff else 2.2) * sp
    right_pad = 2.0 * sp
    win_x0 = max(0, int(round(x_left_eff - left_pad)))
    win_x1 = min(w, int(round(x_right_eff + right_pad)))

    roi_rgb = rgb[win_y0:win_y1, win_x0:win_x1].copy()
    roi_bg = bg_rgb[win_y0:win_y1, win_x0:win_x1].copy()
    roi_ink = ink[win_y0:win_y1, win_x0:win_x1].copy()
    rh, rw = roi_ink.shape

    # Convert reference Y bands to ROI coordinates (tight 0.22*sp band catches notes tangent to
    # outer staff lines while never slicing floating corridor words like 'spring' or grazing slurs!)
    own_a = max(0, int(round(y0_u - 0.22 * sp)) - win_y0)
    own_b = min(rh - 1, int(round(y1_u + 0.22 * sp)) - win_y0)
    raw_own_a = max(0, int(round(y0_u - 0.10 * sp)) - win_y0)
    raw_own_b = min(rh - 1, int(round(y1_u + 0.10 * sp)) - win_y0)

    up_a = up_b = raw_up_b = None
    if prev_unit is not None:
        up_a = max(0, int(round(float(prev_unit["y0"]) - 0.22 * sp)) - win_y0)
        up_b = min(rh - 1, int(round(float(prev_unit["y1"]) + 0.22 * sp)) - win_y0)
        raw_up_b = min(rh - 1, int(round(float(prev_unit["y1"]) + 0.10 * sp)) - win_y0)

    dn_a = dn_b = raw_dn_a = None
    if next_unit is not None:
        dn_a = max(0, int(round(float(next_unit["y0"]) - 0.22 * sp)) - win_y0)
        dn_b = min(rh - 1, int(round(float(next_unit["y1"]) + 0.22 * sp)) - win_y0)
        raw_dn_a = max(0, int(round(float(next_unit["y0"]) - 0.10 * sp)) - win_y0)

    # 2. Temporarily sever cross-staff barlines, thick left barline/bracket, and tall header time-sigs inside corridors
    bar_xs_roi = [int(round(bx - win_x0)) for bx in (measure_grid.get("barline_xs") or [])]
    cc_work = _sever_corridors_for_cc(
        roi_ink,
        own_a=own_a,
        own_b=own_b,
        up_b=up_b,
        dn_a=dn_a,
        bar_xs_roi=bar_xs_roi,
        sp=sp,
        staff_h=(y1_u - y0_u),
        prev_is_same_sys=prev_is_same_sys,
        next_is_same_sys=next_is_same_sys,
        enable_band_extension=enable_band_extension,
    )

    # 3. Connected-Component Ownership Classification
    # 0 = background, 1 = OWN, 2 = NEIGHBOR, 3 = AMBIGUOUS (kept in Ghost, erased in Clean)
    owner_map = np.zeros((rh, rw), dtype=np.uint8)
    num_lbl, lbl_img, stats, centroids = cv2.connectedComponentsWithStats(cc_work, connectivity=8)

    # Pass 1: classify components that directly touch staff bands (own / up / dn)
    up_floating: list[int] = []
    dn_floating: list[int] = []
    collision_boxes: list[tuple[int, int, int, int]] = []
    own_x_proj = np.zeros(rw, dtype=np.uint8)
    graze_tol = max(2, int(round(0.24 * sp)))

    for cid in range(1, num_lbl):
        cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        cy1 = cy0 + ch - 1
        cx1 = cx0 + cw - 1

        touches_own = (cy0 <= own_b and cy1 >= own_a)
        touches_up = (up_a is not None and up_b is not None and cy0 <= up_b and cy1 >= up_a)
        touches_dn = (dn_a is not None and dn_b is not None and cy0 <= dn_b and cy1 >= dn_a)

        if touches_own and not touches_up and not touches_dn:
            # Rescue corridor slurs that only graze the 0.55*sp staff padding without entering the actual staff lines!
            if up_b is not None and cy0 < raw_own_a and cy1 <= raw_own_a + graze_tol:
                if _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp) == "bowl_down":
                    up_floating.append(cid)
                    continue
            if dn_a is not None and cy1 > raw_own_b and cy0 >= raw_own_b - graze_tol:
                if _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp) == "arch_up":
                    dn_floating.append(cid)
                    continue
            owner_map[lbl_img == cid] = 1
            own_x_proj[cx0 : cx1 + 1] = 1
        elif (touches_up or touches_dn) and not touches_own:
            if touches_up and not touches_dn and raw_up_b is not None and cy1 > raw_up_b and cy0 >= raw_up_b - graze_tol:
                if _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp) == "arch_up":
                    up_floating.append(cid)
                    continue
            if touches_dn and not touches_up and raw_dn_a is not None and cy0 < raw_dn_a and cy1 <= raw_dn_a + graze_tol:
                if _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp) == "bowl_down":
                    dn_floating.append(cid)
                    continue
            owner_map[lbl_img == cid] = 2
        elif touches_own and (touches_up or touches_dn):
            # Genuine local stem/beam collision between target unit and neighbor:
            # Find ONLY the local colliding X-runs (never an 800px full-width stripe!) and cut each locally!
            cc_mask = (lbl_img == cid)
            cut_top_col = np.zeros(rw, dtype=np.int32)
            cut_bot_col = np.full(rw, rh - 1, dtype=np.int32)
            if touches_up and up_b is not None and own_a > up_b + 1:
                g_cut_top = _find_min_ink_seam_y(cc_mask, up_b + 1, own_a - 1)
                cut_top_col[:] = g_cut_top
                for rx0, rx1, l_cut in _split_local_collision_runs(cc_mask, up_b + 1, own_a - 1, sp):
                    cut_top_col[rx0 : rx1 + 1] = l_cut
                    if (rx1 - rx0) <= max(140, int(round(sp * 18))):
                        collision_boxes.append((rx0, max(0, l_cut - int(round(1.5 * sp))), rx1, min(rh - 1, l_cut + int(round(1.5 * sp)))))
            if touches_dn and dn_a is not None and dn_a > own_b + 1:
                g_cut_bot = _find_min_ink_seam_y(cc_mask, own_b + 1, dn_a - 1)
                cut_bot_col[:] = g_cut_bot
                for rx0, rx1, l_cut in _split_local_collision_runs(cc_mask, own_b + 1, dn_a - 1, sp):
                    cut_bot_col[rx0 : rx1 + 1] = l_cut
                    if (rx1 - rx0) <= max(140, int(round(sp * 18))):
                        collision_boxes.append((rx0, max(0, l_cut - int(round(1.5 * sp))), rx1, min(rh - 1, l_cut + int(round(1.5 * sp)))))
            ys_cc, xs_cc = np.where(cc_mask)
            is_own_px = (ys_cc >= cut_top_col[xs_cc]) & (ys_cc <= cut_bot_col[xs_cc])
            owner_map[ys_cc[is_own_px], xs_cc[is_own_px]] = 1
            owner_map[ys_cc[~is_own_px], xs_cc[~is_own_px]] = 2
            own_x_proj[cx0 : cx1 + 1] = 1
        else:
            if up_a is not None and cy1 < up_a:
                # Far side of upper neighbor staff (above neighbor's top line): strictly neighbor!
                owner_map[lbl_img == cid] = 2
            elif dn_b is not None and cy0 > dn_b:
                # Far side of lower neighbor staff (below neighbor's bottom line): strictly neighbor!
                owner_map[lbl_img == cid] = 2
            elif cy1 < own_a:
                up_floating.append(cid)
            elif cy0 > own_b:
                dn_floating.append(cid)
            else:
                owner_map[lbl_img == cid] = 1

    # Pass 2a: Classify clear slurs/ties by geometric concavity (⌒ -> lower staff, ◡ -> upper staff)!
    up_slurs_own: list[tuple[int, int, np.ndarray]] = []
    up_slurs_nb: list[tuple[int, int, np.ndarray]] = []
    up_rem_pre: list[int] = []
    for cid in up_floating:
        cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        arc = _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp)
        if arc == "arch_up":
            owner_map[lbl_img == cid] = 1
            up_slurs_own.append(_build_slur_curve_profile(lbl_img, cid, cx0, cy0, cw, ch))
        elif arc == "bowl_down" and up_b is not None:
            owner_map[lbl_img == cid] = 2
            up_slurs_nb.append(_build_slur_curve_profile(lbl_img, cid, cx0, cy0, cw, ch))
        else:
            up_rem_pre.append(cid)

    dn_slurs_own: list[tuple[int, int, np.ndarray]] = []
    dn_slurs_nb: list[tuple[int, int, np.ndarray]] = []
    dn_rem_pre: list[int] = []
    for cid in dn_floating:
        cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        arc = _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp)
        if arc == "bowl_down":
            owner_map[lbl_img == cid] = 1
            dn_slurs_own.append(_build_slur_curve_profile(lbl_img, cid, cx0, cy0, cw, ch))
        elif arc == "arch_up" and dn_a is not None:
            owner_map[lbl_img == cid] = 2
            dn_slurs_nb.append(_build_slur_curve_profile(lbl_img, cid, cx0, cy0, cw, ch))
        else:
            dn_rem_pre.append(cid)

    # Pass 2a-bis: Gould nesting law — small dots/articulations trapped INSIDE a locked slur's concavity
    # ALWAYS belong to the same staff as that slur (e.g., staccato dots inside ◡ bowl or under ⌒ arch)!
    def _curve_y_at(slur: tuple[int, int, np.ndarray], x: int) -> float | None:
        sx0, sx1, y_prof = slur
        pad = max(2, int(round(0.40 * sp)))
        if x < sx0 - pad or x > sx1 + pad:
            return None
        lx = max(0, min(len(y_prof) - 1, x - sx0))
        return float(y_prof[lx])

    max_dot_sz = max(20, int(round(2.4 * sp)))
    trap_tol = max(2, int(round(0.25 * sp)))

    up_rem: list[int] = []
    for cid in up_rem_pre:
        cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cy1 = cy0 + ch - 1
        cx_mid = cx0 + cw // 2
        if cw <= max_dot_sz and ch <= max_dot_sz:
            locked = 0
            for sl in up_slurs_nb:
                yc = _curve_y_at(sl, cx_mid)
                if yc is not None and cy1 <= yc + trap_tol:
                    locked = 2
                    break
            if locked == 0:
                for sl in up_slurs_own:
                    yc = _curve_y_at(sl, cx_mid)
                    if yc is not None and cy0 >= yc - trap_tol:
                        locked = 1
                        break
            if locked:
                owner_map[lbl_img == cid] = locked
                continue
        up_rem.append(cid)

    dn_rem: list[int] = []
    for cid in dn_rem_pre:
        cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cy1 = cy0 + ch - 1
        cx_mid = cx0 + cw // 2
        if cw <= max_dot_sz and ch <= max_dot_sz:
            locked = 0
            for sl in dn_slurs_nb:
                yc = _curve_y_at(sl, cx_mid)
                if yc is not None and cy0 >= yc - trap_tol:
                    locked = 2
                    break
            if locked == 0:
                for sl in dn_slurs_own:
                    yc = _curve_y_at(sl, cx_mid)
                    if yc is not None and cy1 <= yc + trap_tol:
                        locked = 1
                        break
            if locked:
                owner_map[lbl_img == cid] = locked
                continue
        dn_rem.append(cid)

    # Build per-column actual ink envelopes from Pass 1 + Pass 2a so satellites (tuplet '5'/'3', dots,
    # accents, 'marqué et expressif') measure distance to REAL OWN NOTES/BEAMS/SLURS, not bare y0..y1!
    own_mask_p1 = (owner_map == 1)
    nb_mask_p1 = (owner_map == 2)
    own_top_col = np.full(rw, float(own_a), dtype=np.float32)
    own_bot_col = np.full(rw, float(own_b), dtype=np.float32)
    cor_top_lo = (up_b + 1) if up_b is not None else 0
    cor_bot_hi = dn_a if dn_a is not None else rh
    own_upper_slice = own_mask_p1[cor_top_lo : min(rh, own_b + 1), :]
    h_own_top = own_upper_slice.any(axis=0)
    if h_own_top.any():
        own_top_col[h_own_top] = np.minimum(own_top_col[h_own_top], cor_top_lo + np.argmax(own_upper_slice[:, h_own_top], axis=0))
    own_lower_slice = own_mask_p1[max(0, own_a) : cor_bot_hi, :]
    h_own_bot = own_lower_slice.any(axis=0)
    if h_own_bot.any():
        own_bot_col[h_own_bot] = np.maximum(
            own_bot_col[h_own_bot],
            (cor_bot_hi - 1) - np.argmax(own_lower_slice[::-1, h_own_bot], axis=0),
        )

    up_bot_col = np.full(rw, float(up_b if up_b is not None else -9999), dtype=np.float32)
    dn_top_col = np.full(rw, float(dn_a if dn_a is not None else 99999), dtype=np.float32)
    if up_b is not None:
        up_nb = nb_mask_p1[max(0, up_a or 0) : max(1, own_a), :]
        h_u = up_nb.any(axis=0)
        if h_u.any():
            up_bot_col[h_u] = np.maximum(up_bot_col[h_u], (max(1, own_a) - 1) - np.argmax(up_nb[::-1, h_u], axis=0))
    if dn_a is not None:
        dn_hi = min(rh, (dn_b + 1) if dn_b is not None else rh)
        dn_nb = nb_mask_p1[min(rh - 1, own_b + 1) : dn_hi, :]
        h_d = dn_nb.any(axis=0)
        if h_d.any():
            dn_top_col[h_d] = np.minimum(dn_top_col[h_d], (own_b + 1) + np.argmax(dn_nb[:, h_d], axis=0))

    own_x_near = cv2.dilate(own_x_proj.reshape(1, -1), np.ones((1, max(7, int(round(sp * 1.4)))), np.uint8)).ravel()
    prev_all_rest = bool(prev_unit.get("all_rest")) if prev_unit is not None else False
    next_all_rest = bool(next_unit.get("all_rest")) if next_unit is not None else False
    pad_col = max(6, int(round(1.4 * sp)))

    # Local whole-measure rest detector (strips horizontal staff lines so silent bars never steal
    # dynamics / hairpins / articulations from an actively playing adjacent staff!)
    h_ker_loc = np.ones((1, max(16, int(round(sp * 3.2)))), dtype=np.uint8)
    h_lines_loc = cv2.morphologyEx(roi_ink, cv2.MORPH_OPEN, h_ker_loc)
    non_staff_ink_loc = ((roi_ink > 0) & (h_lines_loc == 0)).astype(np.uint8)
    sorted_bars_loc = sorted(set(x for x in bar_xs_roi if 0 <= x < rw))

    def _local_bar_is_whole_rest(
        band_y0: int | None,
        band_y1: int | None,
        x_mid: int,
        staff_owner_id: int,
    ) -> bool:
        if band_y0 is None or band_y1 is None or len(sorted_bars_loc) < 2:
            return False
        mx0 = mx1 = None
        bar_idx = -1
        for bi in range(len(sorted_bars_loc) - 1):
            if sorted_bars_loc[bi] <= x_mid <= sorted_bars_loc[bi + 1]:
                mx0, mx1, bar_idx = sorted_bars_loc[bi], sorted_bars_loc[bi + 1], bi
                break
        if mx0 is None or mx1 is None or (mx1 - mx0) < max(24, int(round(sp * 3.0))):
            return False
        # Trim generously inside bar borders (1.8*sp on normal-width bars) so double barlines `||`
        # or repeat barlines `||:` at bar edges are never mistaken for active notes in a whole-rest bar!
        bar_w_loc = mx1 - mx0
        m_pad = max(6, int(round((1.8 if bar_w_loc >= 6.5 * sp else 0.5) * sp)))
        if bar_idx == 0:
            # Skip Bar 1 clef/key/time-sig header zone; only classify if bar is wide enough
            if bar_w_loc < max(90, int(round(sp * 13.0))):
                return False
            xa = mx0 + max(int(round(sp * 8.5)), int(round(bar_w_loc * 0.28)))
            xb = mx1 - m_pad
        else:
            xa, xb = mx0 + m_pad, mx1 - m_pad
        ya, yb = max(0, int(band_y0)), min(rh, int(band_y1) + 1)
        if xb <= xa + 8 or yb <= ya:
            return False
        sub = non_staff_ink_loc[ya:yb, xa:xb]
        m_ink = int(sub.sum())
        if m_ink > max(135, int(round(sp * sp * 1.45))):
            return False
        col_active = int((sub.sum(axis=0) >= 2).sum())
        if col_active > max(18, int(round(sp * 2.1))):
            return False
        # Also verify no already-locked ledger-line notes belong to this staff just outside [ya, yb]
        # (use 1.2*sp above/below so chord symbols floating 2*sp above Vocal never disqualify a whole-rest bar!)
        ya_ext = max(0, int(band_y0) - int(round(1.2 * sp)))
        yb_ext = min(rh, int(band_y1) + int(round(1.2 * sp)) + 1)
        locked_sub = (owner_map[ya_ext:yb_ext, xa:xb] == staff_owner_id) & (non_staff_ink_loc[ya_ext:yb_ext, xa:xb] > 0)
        if int(locked_sub.sum()) > max(150, int(round(sp * sp * 1.65))):
            return False
        return True

    def _is_page_margin_plate(gx0: int, gy0: int, gx1: int, gy1: int, is_top: bool) -> bool:
        """Suppress isolated page headers / publisher copyright & plate numbers (e.g. 'D. & F. 6811',
        'Copyright 1924 by ...', or page numbers) at the extreme top/bottom of the page separated by a wide blank gap."""
        gh = gy1 - gy0 + 1
        gw = gx1 - gx0 + 1
        if gh > 2.6 * sp:
            return False
        abs_y0 = win_y0 + gy0
        abs_y1 = win_y0 + gy1
        if is_top:
            if abs_y1 > int(h * 0.08) or gw > 28.0 * sp:
                return False
            x_sl = slice(max(0, gx0 - pad_col), min(rw, gx1 + pad_col + 1))
            nearest_own = float(own_top_col[x_sl].min()) if own_top_col[x_sl].size else float(own_a)
            # Band mode: protect top-of-page chord symbols (e.g. 'Em', 'G6', '[B]') hovering 2-4.5*sp above top staff
            min_top_gap = max(42.0, 4.8 * sp) if enable_band_extension else max(22.0, 2.4 * sp)
            return (nearest_own - gy1) >= min_top_gap
        else:
            if abs_y0 < int(h * 0.91) or gw > int(rw * 0.72):
                return False
            x_sl = slice(max(0, gx0 - pad_col), min(rw, gx1 + pad_col + 1))
            nearest_own = float(own_bot_col[x_sl].max()) if own_bot_col[x_sl].size else float(own_b)
            return (gy0 - nearest_own) >= max(18.0, 2.2 * sp)

    # Pass 2b: Group text/symbol phrases horizontally, lock any indivisible vocal lyric baselines FIRST,
    # then classify remaining corridor groups staff-outward so detached ledger notes update envelopes!
    prev_is_vocal = _is_vocal_unit(prev_unit)
    next_is_vocal = _is_vocal_unit(next_unit)
    own_is_vocal = _is_vocal_unit(unit) or (
        (not unit.get("is_grand"))
        and prev_is_vocal
        and next_is_vocal
        and prev_is_same_sys
        and next_is_same_sys
    )

    up_groups = _group_corridor_blobs(up_rem, stats, sp)
    up_lyric_idxs: set[int] = set()
    if up_b is not None and (prev_is_same_sys or not enable_band_extension):
        up_lyric_idxs = _detect_corridor_lyric_group_indices(
            up_groups, stats, sp, rw, up_b, own_a, upper_is_vocal=prev_is_vocal
        )
        # Lock upper-staff vocal lyric line immediately as indivisible neighbor ink (never split half-black/half-grey!)
        for li in up_lyric_idxs:
            for c in up_groups[li]:
                owner_map[lbl_img == c] = 2

    up_order = [idx for idx in range(len(up_groups)) if idx not in up_lyric_idxs]
    if up_b is not None:
        up_order.sort(
            key=lambda idx: min(
                abs(min(int(stats[c, cv2.CC_STAT_TOP]) for c in up_groups[idx]) - up_b),
                abs(own_a - max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in up_groups[idx])),
            )
        )
    for g_idx in up_order:
        grp = up_groups[g_idx]
        gx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp)
        gy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp)
        gx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp)
        gy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp)
        gw = gx1 - gx0 + 1
        gh = gy1 - gy0 + 1
        gcy = 0.5 * (gy0 + gy1)
        gx_mid = (gx0 + gx1) // 2
        is_phrase = (len(grp) >= 3 and gw >= 3.5 * sp)

        if _is_corridor_margin_or_barline_box(gx0, gy0, gx1, gy1, bar_xs_roi, sp):
            owner_val = 2
        elif up_b is None:
            owner_val = 2 if _is_page_margin_plate(gx0, gy0, gx1, gy1, is_top=True) else 1
        else:
            x_sl = slice(max(0, gx0 - pad_col), min(rw, gx1 + pad_col + 1))
            if own_top_col[x_sl].size:
                local_own_top = float(np.percentile(own_top_col[x_sl], 20)) if gw > 4.0 * sp else float(own_top_col[x_sl].min())
            else:
                local_own_top = float(own_a)
            if up_bot_col[x_sl].size:
                local_up_bot = float(np.percentile(up_bot_col[x_sl], 80)) if gw > 4.0 * sp else float(up_bot_col[x_sl].max())
            else:
                local_up_bot = float(up_b)
            d_own_ink = max(0.0, local_own_top - float(gy1))
            d_up_ink = max(0.0, float(gy0) - local_up_bot)
            cor_h = max(1.0, float(own_a - up_b))
            frac = (gcy - float(up_b)) / cor_h

            own_bar_rest = _local_bar_is_whole_rest(own_a, own_b, gx_mid, 1)
            up_bar_rest = prev_all_rest or _local_bar_is_whole_rest(up_a, up_b, gx_mid, 2)
            is_ledger_or_sat = (len(grp) == 1 and gw <= 3.6 * sp and gh <= 2.6 * sp and bool(own_x_near[gx0 : gx1 + 1].any()))
            # Wide-corridor / tightly-hugging anticipatory marking guard: an upper-staff marking
            # sitting directly under `up_b` far from `own_a` must NOT be stolen even if the upper bar is a rest.
            up_hugging_anticipatory = (
                (cor_h >= 6.0 * sp and (float(gy0) - float(up_b)) <= 2.6 * sp and (float(own_a) - float(gy1)) >= 4.5 * sp)
                or ((float(gy0) - float(up_b)) <= 1.2 * sp and (float(own_a) - float(gy1)) >= 3.2 * sp)
            )

            # Vocal/choral upper-corridor text rule (strictly within [up_b..own_a] boundary):
            # When the upper staff is vocal (choral SATB or Voice above Piano), text words/syllables in the
            # upper corridor belong to the upper vocal staff (2), NEVER to this staff — while THIS staff's
            # own slurs/hairpins/dynamics/key-sig tips hugging `own_a` stay protected!
            is_upper_vocal_text = (
                prev_is_vocal
                and (not up_bar_rest)
                and _is_vocal_corridor_text_group(grp, stats, sp)
                and (float(own_a) - float(gy1)) >= 1.35 * sp
                and d_own_ink >= 1.20 * sp
                and not (d_own_ink <= 2.2 * sp and d_own_ink < d_up_ink * 0.45)
                and frac <= 0.85
                and not ((float(own_a) - float(gy1)) <= 2.1 * sp and frac >= 0.74)
                and not ((float(own_a) - float(gy1)) <= 2.3 * sp and frac >= 0.70 and len(grp) <= 2 and gw <= 2.6 * sp)
            )
            # Also, if THIS staff is vocal inside a same-system stack (choral/ensemble), text floating
            # in its upper corridor clearly above `own_a` does NOT belong to this vocal staff!
            is_own_vocal_upper_stray_text = (
                own_is_vocal
                and prev_is_same_sys
                and (not prev_is_vocal)
                and (not up_bar_rest)
                and _is_vocal_corridor_text_group(grp, stats, sp)
                and (float(own_a) - float(gy1)) >= 2.2 * sp
                and frac <= 0.72
            )

            # Band inter-system asymmetric corridor rule (ONLY when enable_band_extension=True):
            # Between System 1 bottom (typically Drums / 1-line Percussion) and System 2 top (Vocal / melody),
            # chord symbols ('F', 'Cm7', 'E7+9', 'Gaug'), rehearsal boxes ('[B]', '[C]'), and section labels
            # hover above System 2's top staff — they ALWAYS belong to THIS top staff (1), even when this bar
            # is resting while upper Drums is playing! Upper Drums only owns marks hugging within <= 2.4*sp.
            if enable_band_extension and (not prev_is_same_sys):
                hugs_upper_sys = (
                    (float(gy0) - float(up_b)) <= 2.4 * sp
                    and d_up_ink <= 2.1 * sp
                    and frac <= 0.34
                )
                owner_val = 2 if hugs_upper_sys else 1
            elif is_upper_vocal_text or is_own_vocal_upper_stray_text:
                owner_val = 2
            elif own_bar_rest and not up_bar_rest and (not is_phrase or d_up_ink <= d_own_ink * 1.35):
                owner_val = 2
            elif up_bar_rest and not own_bar_rest and (not up_hugging_anticipatory) and (not is_phrase or d_own_ink <= d_up_ink * 1.35):
                owner_val = 1
            elif up_hugging_anticipatory and up_bar_rest:
                owner_val = 2
            elif d_own_ink <= 2.2 * sp and d_own_ink < d_up_ink * 0.85:
                owner_val = 1
            elif d_up_ink <= 2.0 * sp and d_up_ink < d_own_ink * 0.75:
                owner_val = 2
            elif enable_band_extension and d_own_ink < d_up_ink * 0.85 and frac >= 0.50:
                owner_val = 1
            elif is_phrase:
                if ((not own_is_vocal) or prev_is_vocal) and prev_is_same_sys:
                    # Same-system instrumental or upper-vocal corridor: text/dynamics belong BELOW upper staff
                    if d_own_ink < d_up_ink * 0.85 or (up_bar_rest and not up_hugging_anticipatory and frac >= 0.45):
                        owner_val = 1
                    elif d_up_ink <= d_own_ink * 1.10 and frac <= 0.52:
                        owner_val = 2
                    elif frac >= 0.62:
                        owner_val = 1
                    else:
                        owner_val = 3
                else:
                    if d_own_ink <= d_up_ink * 1.15 or (up_bar_rest and frac >= 0.32) or (not prev_is_same_sys and frac >= 0.45):
                        owner_val = 1
                    elif d_up_ink < d_own_ink * 0.72:
                        owner_val = 2
                    else:
                        owner_val = 3
            elif is_ledger_or_sat and d_own_ink <= 2.6 * sp and d_own_ink < d_up_ink * 1.15:
                owner_val = 1
            elif frac >= 0.60:
                owner_val = 1
            elif frac <= 0.42:
                owner_val = 2
            else:
                owner_val = 3

        for c in grp:
            owner_map[lbl_img == c] = owner_val
        # Propagate locked detached ledger-line notes into staff envelopes so dynamics hanging right below them attach accurately!
        if up_b is not None and gw <= 5.5 * sp and gh <= 4.5 * sp:
            if owner_val == 2 and gy1 < own_a - int(round(1.5 * sp)):
                up_bot_col[gx0 : gx1 + 1] = np.maximum(up_bot_col[gx0 : gx1 + 1], float(gy1))
            elif owner_val == 1 and gy0 > up_b + int(round(1.5 * sp)):
                own_top_col[gx0 : gx1 + 1] = np.minimum(own_top_col[gx0 : gx1 + 1], float(gy0))

    dn_groups = _group_corridor_blobs(dn_rem, stats, sp)
    dn_lyric_idxs: set[int] = set()
    if dn_a is not None and (next_is_same_sys or not enable_band_extension):
        dn_lyric_idxs = _detect_corridor_lyric_group_indices(
            dn_groups, stats, sp, rw, own_b, dn_a, upper_is_vocal=own_is_vocal
        )
        # Lock own vocal lyric line immediately as indivisible OWN ink (never lose leading 'Im' or hyphens!)
        for li in dn_lyric_idxs:
            for c in dn_groups[li]:
                owner_map[lbl_img == c] = 1

    dn_order = [idx for idx in range(len(dn_groups)) if idx not in dn_lyric_idxs]
    if dn_a is not None:
        dn_order.sort(
            key=lambda idx: min(
                abs(min(int(stats[c, cv2.CC_STAT_TOP]) for c in dn_groups[idx]) - own_b),
                abs(dn_a - max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in dn_groups[idx])),
            )
        )
    for g_idx in dn_order:
        grp = dn_groups[g_idx]
        gx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp)
        gy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp)
        gx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp)
        gy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp)
        gw = gx1 - gx0 + 1
        gh = gy1 - gy0 + 1
        gcy = 0.5 * (gy0 + gy1)
        gx_mid = (gx0 + gx1) // 2
        is_phrase = (len(grp) >= 3 and gw >= 3.5 * sp)

        if _is_corridor_margin_or_barline_box(gx0, gy0, gx1, gy1, bar_xs_roi, sp):
            owner_val = 2
        elif dn_a is None:
            owner_val = 2 if _is_page_margin_plate(gx0, gy0, gx1, gy1, is_top=False) else 1
        else:
            x_sl = slice(max(0, gx0 - pad_col), min(rw, gx1 + pad_col + 1))
            if own_bot_col[x_sl].size:
                local_own_bot = float(np.percentile(own_bot_col[x_sl], 80)) if gw > 4.0 * sp else float(own_bot_col[x_sl].max())
            else:
                local_own_bot = float(own_b)
            if dn_top_col[x_sl].size:
                local_dn_top = float(np.percentile(dn_top_col[x_sl], 20)) if gw > 4.0 * sp else float(dn_top_col[x_sl].min())
            else:
                local_dn_top = float(dn_a)
            d_own_ink = max(0.0, float(gy0) - local_own_bot)
            d_dn_ink = max(0.0, local_dn_top - float(gy1))
            cor_h = max(1.0, float(dn_a - own_b))
            frac = (gcy - float(own_b)) / cor_h

            own_bar_rest = _local_bar_is_whole_rest(own_a, own_b, gx_mid, 1)
            dn_bar_rest = next_all_rest or _local_bar_is_whole_rest(dn_a, dn_b, gx_mid, 2)
            is_ledger_or_sat = (len(grp) == 1 and gw <= 3.6 * sp and gh <= 2.6 * sp and bool(own_x_near[gx0 : gx1 + 1].any()))
            dn_hugging_anticipatory = (
                (cor_h >= 6.0 * sp and (float(dn_a) - float(gy1)) <= 2.6 * sp and (float(gy0) - float(own_b)) >= 4.5 * sp)
                or ((float(dn_a) - float(gy1)) <= 1.2 * sp and (float(gy0) - float(own_b)) >= 3.2 * sp)
            )

            # Vocal/choral lower-corridor text rule (strictly within [own_b..dn_a] boundary):
            # When THIS staff is vocal/choral and singing in this bar, ALL text words/syllables sitting
            # below it (strictly above the lower staff's top margin and not a lower-staff dynamic/slur)
            # belong to THIS vocal staff (1)!
            is_own_vocal_lower_text = (
                own_is_vocal
                and (not own_bar_rest)
                and _is_vocal_corridor_text_group(grp, stats, sp)
                and (float(dn_a) - float(gy1)) >= 1.35 * sp
                and d_dn_ink >= 1.20 * sp
                and not (d_dn_ink <= 2.2 * sp and d_dn_ink < d_own_ink * 0.45)
                and frac <= 0.85
                and not ((float(dn_a) - float(gy1)) <= 2.1 * sp and frac >= 0.74)
                and not ((float(dn_a) - float(gy1)) <= 2.3 * sp and frac >= 0.70 and len(grp) <= 2 and gw <= 2.6 * sp)
            )

            # Mirror of Band inter-system asymmetric corridor rule (when THIS unit is System 1 bottom,
            # e.g. Drums / Percussion, and next_unit is System 2 top): keep ONLY marks hugging own_b
            # (<= 2.4*sp, frac <= 0.34); everything lower belongs to System 2's chord/rehearsal header (2)!
            if enable_band_extension and (not next_is_same_sys):
                hugs_own_bot = (
                    (float(gy0) - float(own_b)) <= 2.4 * sp
                    and d_own_ink <= 2.1 * sp
                    and frac <= 0.34
                )
                owner_val = 1 if hugs_own_bot else 2
            elif is_own_vocal_lower_text:
                owner_val = 1
            elif own_bar_rest and not dn_bar_rest and (not is_phrase or d_dn_ink <= d_own_ink * 1.35):
                owner_val = 2
            elif dn_bar_rest and not own_bar_rest and (not dn_hugging_anticipatory) and (not is_phrase or d_own_ink <= d_dn_ink * 1.35):
                owner_val = 1
            elif dn_hugging_anticipatory and dn_bar_rest:
                owner_val = 2
            elif d_own_ink <= 2.4 * sp and d_own_ink < d_dn_ink * 0.85:
                owner_val = 1
            elif d_dn_ink <= 2.0 * sp and d_dn_ink < d_own_ink * 0.75:
                owner_val = 2
            elif enable_band_extension and d_dn_ink < d_own_ink * 0.85 and frac >= 0.50:
                owner_val = 2
            elif is_phrase:
                if (not own_is_vocal) and next_is_same_sys:
                    # Same-system instrumental lower corridor: dynamics & italic expressions belong BELOW own staff
                    if (d_own_ink <= d_dn_ink * 1.15 and frac <= 0.56) or (dn_bar_rest and not dn_hugging_anticipatory and frac <= 0.65):
                        owner_val = 1
                    elif d_dn_ink < d_own_ink * 0.82:
                        owner_val = 2
                    else:
                        owner_val = 3
                else:
                    if d_own_ink < d_dn_ink * 0.90 or (dn_bar_rest and frac <= 0.62):
                        owner_val = 1
                    elif d_dn_ink <= d_own_ink * 0.90:
                        owner_val = 2
                    else:
                        owner_val = 3
            elif is_ledger_or_sat and d_own_ink <= 2.6 * sp and d_own_ink < d_dn_ink * 1.15:
                owner_val = 1
            elif frac <= 0.56:
                owner_val = 1
            elif frac >= 0.70:
                owner_val = 2
            else:
                owner_val = 3

        for c in grp:
            owner_map[lbl_img == c] = owner_val
        if dn_a is not None and gw <= 5.5 * sp and gh <= 4.5 * sp:
            if owner_val == 2 and gy0 > own_b + int(round(1.5 * sp)):
                dn_top_col[gx0 : gx1 + 1] = np.minimum(dn_top_col[gx0 : gx1 + 1], float(gy0))
            elif owner_val == 1 and gy1 < dn_a - int(round(1.5 * sp)):
                own_bot_col[gx0 : gx1 + 1] = np.maximum(own_bot_col[gx0 : gx1 + 1], float(gy1))

    # Same-beat duplicate-dynamic exclusion (0-cost music-engraving invariant):
    # On a non-vocal single staff, a note NEVER carries two dynamics simultaneously above AND below
    # the staff at the same beat (X column). If a detached dynamic/expression-sized mark sits in the upper
    # corridor while THIS staff already owns a dynamic-sized mark (1) directly below `own_b` in the same X
    # column (and the upper neighbor is actively playing), it belongs to `upper` (2)!
    # For `u_val == 1`, require `u_frac <= 0.46` (hugging upper staff) so own upright `div.`/`unis.` right above `own_a` stay intact!
    if (not own_is_vocal) and (not unit.get("is_grand")) and up_b is not None and dn_groups:
        dn_own_dyn_xs: list[tuple[int, int]] = []
        for grp_d in dn_groups:
            if not grp_d:
                continue
            d_val = int(owner_map[lbl_img == grp_d[0]][0]) if (lbl_img == grp_d[0]).any() else 0
            if d_val != 1:
                continue
            dx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp_d)
            dy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp_d)
            dx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp_d)
            dy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp_d)
            dw, dh = dx1 - dx0 + 1, dy1 - dy0 + 1
            if (0.70 * sp <= dh <= 3.0 * sp) and (0.9 * sp <= dw <= 8.5 * sp) and (dy0 <= own_b + 5.0 * sp):
                dn_own_dyn_xs.append((dx0, dx1))

        if dn_own_dyn_xs:
            cor_h_u = max(1.0, float(own_a - up_b))
            x_tol_d = int(round(2.6 * sp))
            for g_idx in up_order:
                grp_u = up_groups[g_idx]
                if not grp_u:
                    continue
                u_val = int(owner_map[lbl_img == grp_u[0]][0]) if (lbl_img == grp_u[0]).any() else 0
                if u_val not in (1, 3):
                    continue
                ux0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp_u)
                uy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp_u)
                ux1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp_u)
                uy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp_u)
                uw, uh = ux1 - ux0 + 1, uy1 - uy0 + 1
                u_frac = (0.5 * (uy0 + uy1) - float(up_b)) / cor_h_u
                max_f = 0.46 if u_val == 1 else 0.58
                if (0.70 * sp <= uh <= 3.0 * sp) and (0.9 * sp <= uw <= 8.5 * sp) and uy1 < own_a - int(round(0.5 * sp)) and u_frac <= max_f:
                    if any((ux0 <= dx1 + x_tol_d and ux1 >= dx0 - x_tol_d) for dx0, dx1 in dn_own_dyn_xs):
                        if not (prev_all_rest or _local_bar_is_whole_rest(up_a, up_b, (ux0 + ux1) // 2, 2)):
                            for c in grp_u:
                                owner_map[lbl_img == c] = 2

    # Horizontal accidental / grace-note binding + ledger-line bridge post-pass:
    # 1) A compact accidental (`#`/`b`/`n`) or grace-note cluster in a corridor sitting directly LEFT of a
    #    neighbor-owned ledger notehead at the exact same vertical height belongs to that neighbor (and vice versa).
    # 2) A detached ledger notehead whose horizontal ledger lines strictly bridge toward `own_a`/`own_b` (with
    #    zero ledger strokes toward the neighbor staff) belongs to `own` (1).
    def _post_refine_corridor_groups(
        groups_list: list[list[int]],
        order_list: list[int],
        cor_lo: int,
        cor_hi: int,
        is_upper: bool,
        locked_idxs: set[int] | None = None,
    ) -> None:
        if cor_hi <= cor_lo + 4:
            return
        cor_h_loc = max(1.0, float(cor_hi - cor_lo))
        look_dx = max(10, int(round(4.2 * sp)))
        v_pad = max(2, int(round(0.50 * sp)))
        led_ker = np.ones((1, max(6, int(round(1.05 * sp)))), dtype=np.uint8)
        for g_idx in order_list:
            if locked_idxs and g_idx in locked_idxs:
                continue
            grp = groups_list[g_idx]
            if not grp:
                continue
            g_val = int(owner_map[lbl_img == grp[0]][0]) if (lbl_img == grp[0]).any() else 0
            gx0 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in grp)
            gy0 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in grp)
            gx1 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) - 1 for c in grp)
            gy1 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) - 1 for c in grp)
            gw, gh = gx1 - gx0 + 1, gy1 - gy0 + 1
            if _is_corridor_margin_or_barline_box(gx0, gy0, gx1, gy1, bar_xs_roi, sp):
                continue
            g_area = sum(int(stats[c, cv2.CC_STAT_AREA]) for c in grp)
            gcy = 0.5 * (gy0 + gy1)
            frac_g = (gcy - float(cor_lo)) / cor_h_loc

            # 1) Horizontal accidental / grace-note binding to immediate right ledger notehead
            if gw <= 5.5 * sp and gh <= 3.8 * sp and gx1 + 2 < rw:
                rx0 = gx1 + 1
                rx1 = min(rw, gx1 + look_dx + 1)
                ry0 = max(cor_lo, gy0 - v_pad)
                ry1 = min(cor_hi, gy1 + v_pad + 1)
                if ry1 > ry0 and rx1 > rx0:
                    strip = owner_map[ry0:ry1, rx0:rx1]
                    nb_r = int((strip == 2).sum())
                    own_r = int((strip == 1).sum())
                    min_r = max(24, int(round(sp * sp * 0.35)), int(round(g_area * 0.55)))
                    if g_val in (1, 3) and nb_r >= min_r and own_r == 0:
                        if g_val == 3 or (is_upper and frac_g <= 0.52) or ((not is_upper) and frac_g >= 0.48):
                            for c in grp:
                                owner_map[lbl_img == c] = 2
                            g_val = 2
                    elif g_val in (2, 3) and own_r >= min_r and nb_r == 0:
                        if g_val == 3 or (is_upper and frac_g >= 0.45) or ((not is_upper) and frac_g <= 0.55):
                            for c in grp:
                                owner_map[lbl_img == c] = 1
                            g_val = 1

            # 2) Ledger-line bridge law (detached ledger notehead with horizontal ledger strokes strictly toward own staff,
            #    clearly detached from the neighbor staff so neighbor low/high ledger notes never get misclaimed!)
            if g_val in (2, 3) and (0.85 * sp <= gw <= 4.8 * sp) and (1.0 * sp <= gh <= 5.5 * sp):
                if bool(own_x_near[gx0 : gx1 + 1].any()):
                    lx0 = max(0, gx0 - int(round(0.35 * sp)))
                    lx1 = min(rw, gx1 + int(round(0.35 * sp)) + 1)
                    margin_s = max(2, int(round(0.45 * sp)))
                    nb_gap_min = max(4, int(round(1.5 * sp)))
                    if (
                        is_upper
                        and frac_g >= 0.48
                        and (gy0 - cor_lo) >= nb_gap_min
                        and (own_a - gy1) <= 2.6 * sp
                    ):
                        own_side_y0, own_side_y1 = max(gy0, gy1 - int(round(0.4 * sp))), max(gy0, own_a - margin_s)
                        nb_side_y0, nb_side_y1 = cor_lo + margin_s, gy0
                    elif (
                        (not is_upper)
                        and frac_g <= 0.52
                        and (cor_hi - gy1) >= nb_gap_min
                        and (gy0 - own_b) <= 2.6 * sp
                    ):
                        own_side_y0, own_side_y1 = own_b + margin_s, min(gy1, gy0 + int(round(0.4 * sp)))
                        nb_side_y0, nb_side_y1 = gy1 + 1, cor_hi - margin_s
                    else:
                        own_side_y0 = own_side_y1 = nb_side_y0 = nb_side_y1 = 0
                    if own_side_y1 > own_side_y0 + 1 and nb_side_y1 > nb_side_y0 + 1:
                        own_sub = roi_ink[own_side_y0:own_side_y1, lx0:lx1]
                        own_led = cv2.morphologyEx(own_sub, cv2.MORPH_OPEN, led_ker)
                        own_led_px = int(own_led.sum())
                        nb_sub = roi_ink[nb_side_y0:nb_side_y1, lx0:lx1]
                        nb_led_px = int(cv2.morphologyEx(nb_sub, cv2.MORPH_OPEN, led_ker).sum())
                        if own_led_px >= max(8, int(round(1.1 * sp))) and nb_led_px == 0:
                            for c in grp:
                                owner_map[lbl_img == c] = 1

    if up_b is not None and (prev_is_same_sys or not enable_band_extension):
        _post_refine_corridor_groups(up_groups, up_order, up_b + 1, own_a, is_upper=True, locked_idxs=up_lyric_idxs)
    if dn_a is not None and (next_is_same_sys or not enable_band_extension):
        _post_refine_corridor_groups(dn_groups, dn_order, own_b + 1, dn_a, is_upper=False, locked_idxs=dn_lyric_idxs)

    # Always restore exact own staff band ink (including barlines that were temporarily severed for CC)
    own_band_ink = (roi_ink > 0)
    owner_map[own_a : own_b + 1, :][own_band_ink[own_a : own_b + 1, :]] = 1
    # Heal any horizontal slur/tie/beam pixel that was briefly cut by barline severing:
    # if an unassigned ink pixel has OWN ink immediately to BOTH its left and right (within ~4px), it is a slur bridge, not a barline!
    unassigned_ink = (roi_ink > 0) & (owner_map == 0)
    if unassigned_ink.any():
        own_u8 = (owner_map == 1).astype(np.uint8)
        k_lr = max(4, int(round(sp * 0.75)))
        # Dilate left-only and right-only
        k_from_left = np.zeros((3, 2 * k_lr + 1), dtype=np.uint8)
        k_from_left[:, : k_lr + 1] = 1
        k_from_right = np.zeros((3, 2 * k_lr + 1), dtype=np.uint8)
        k_from_right[:, k_lr:] = 1
        has_own_left = cv2.dilate(own_u8, k_from_right) > 0
        has_own_right = cv2.dilate(own_u8, k_from_left) > 0
        slur_bridge = unassigned_ink & has_own_left & has_own_right
        owner_map[slur_bridge] = 1
        unassigned_ink = (roi_ink > 0) & (owner_map == 0)
        owner_map[unassigned_ink] = 2

    # Settle out-of-corridor, structural-margin, and ROI-border-clipped `owner_map == 3` stubs cleanly to `2`
    # BEFORE saving auto_mask & generating doubt cards (prevents left-bracket/clipped-edge spam).
    auto_c_top_pre, auto_c_bot_pre = _compute_auto_trim_roi(owner_map, own_a, own_b, up_b, dn_a, sp)
    amb_pre_u8 = (owner_map == 3).astype(np.uint8)
    if amb_pre_u8.any():
        n_ap, l_ap, st_ap, _ = cv2.connectedComponentsWithStats(amb_pre_u8, connectivity=8)
        for cid_a in range(1, n_ap):
            ax0 = int(st_ap[cid_a, cv2.CC_STAT_LEFT])
            ay0 = int(st_ap[cid_a, cv2.CC_STAT_TOP])
            aw = int(st_ap[cid_a, cv2.CC_STAT_WIDTH])
            ah = int(st_ap[cid_a, cv2.CC_STAT_HEIGHT])
            ax1, ay1 = ax0 + aw - 1, ay0 + ah - 1
            is_border_stub = (ax0 <= 1 or ax1 >= rw - 2 or ay0 <= 1 or ay1 >= rh - 2) and (aw <= 6.0 * sp or ah <= 3.5 * sp)
            is_margin_or_bar = _is_corridor_margin_or_barline_box(ax0, ay0, ax1, ay1, bar_xs_roi, sp)
            is_out_of_corridor = (
                (up_b is not None and ay1 <= up_b)
                or (dn_a is not None and ay0 >= dn_a)
                or ((not prev_is_same_sys) and ay1 <= auto_c_top_pre)
                or ((not next_is_same_sys) and ay0 >= auto_c_bot_pre)
            )
            if is_border_stub or is_margin_or_bar or is_out_of_corridor:
                owner_map[l_ap == cid_a] = 2

    # Save ROI / BG / auto-mask so interactive brush & edge-handle edits re-render in < 0.15s!
    roi_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    roi_file = f"p{page_no:03d}_u{unit_idx:02d}_roi.png"
    bg_file = f"p{page_no:03d}_u{unit_idx:02d}_bg.png"
    auto_mask_file = f"p{page_no:03d}_u{unit_idx:02d}_auto.png"
    mask_file = f"p{page_no:03d}_u{unit_idx:02d}_mask.png"
    Image.fromarray(roi_rgb).save(roi_dir / roi_file, format="PNG", optimize=True)
    Image.fromarray(roi_bg).save(roi_dir / bg_file, format="PNG", optimize=True)
    Image.fromarray(owner_map, mode="L").save(masks_dir / auto_mask_file, format="PNG", optimize=True)

    # Detect doubtful spots from the automatic owner_map
    doubts = _detect_unit_doubts(
        roi_rgb,
        owner_map,
        collision_boxes,
        sp,
        doubts_dir,
        page_no,
        unit_idx,
        own_a=own_a,
        own_b=own_b,
        bar_xs_roi=bar_xs_roi,
        up_b=up_b,
        dn_a=dn_a,
    )

    # Apply persisted HUMAN override only (never re-apply stale AI rect ops on a fresh Step 3 re-run!)
    user_edited = False
    ai_edited = False
    custom_c_top: int | None = None
    custom_c_bot: int | None = None
    override_ops_count = 0
    active_owner_map = owner_map
    ai_delta_file = f"p{page_no:03d}_u{unit_idx:02d}_ai_delta.png"
    ai_delta_p = masks_dir / ai_delta_file
    if ai_delta_p.is_file():
        try:
            ai_delta_p.unlink()
        except Exception:
            pass
    if isinstance(saved_override, dict):
        is_human_ov = bool(saved_override.get("user_touched")) or (saved_override.get("source") != "ai")
        ov_size = saved_override.get("roi_size")
        if is_human_ov and (not ov_size or (int(ov_size[0]) == rw and int(ov_size[1]) == rh)):
            ov_ops = [op for op in (saved_override.get("ops") or []) if isinstance(op, dict) and op.get("source") != "ai"]
            if ov_ops:
                active_owner_map = _apply_override_ops(owner_map, ov_ops)
                override_ops_count = len(ov_ops)
            if saved_override.get("c_top") is not None:
                custom_c_top = int(saved_override["c_top"])
            if saved_override.get("c_bot") is not None:
                custom_c_bot = int(saved_override["c_bot"])
            if ov_ops or custom_c_top is not None or custom_c_bot is not None or bool(saved_override.get("user_touched")):
                user_edited = True

    Image.fromarray(active_owner_map, mode="L").save(masks_dir / mask_file, format="PNG", optimize=True)

    unit_inline_changes: list[dict[str, Any]] = []
    for _st in (unit.get("staves") or []):
        for _ch in (_st.get("inline_changes") or []):
            if isinstance(_ch, dict):
                unit_inline_changes.append(_ch)

    rendered = _render_unit_outputs(
        roi_rgb,
        roi_bg,
        active_owner_map,
        win_x0=win_x0,
        win_y0=win_y0,
        own_a=own_a,
        own_b=own_b,
        up_b=up_b,
        dn_a=dn_a,
        sp=sp,
        x_left_grid=x_left_grid,
        measure_boxes=measure_grid.get("measure_boxes") or [],
        global_m_start=global_m_start,
        page_no=page_no,
        unit_idx=unit_idx,
        staff_ids=list(unit["staff_ids"]),
        label_zh=str(unit["label_zh"]),
        clean_dst=clean_dst,
        ghost_dst=ghost_dst,
        windows_dir=windows_dir,
        window_bars=window_bars,
        window_overlap=window_overlap,
        custom_c_top=custom_c_top,
        custom_c_bot=custom_c_bot,
        up_a=up_a,
        dn_b=dn_b,
        prev_is_same_sys=prev_is_same_sys,
        next_is_same_sys=next_is_same_sys,
        prev_all_rest=prev_all_rest,
        next_all_rest=next_all_rest,
        inline_changes=unit_inline_changes,
    )

    return {
        **rendered,
        "roi_file": roi_file,
        "bg_file": bg_file,
        "auto_mask_file": auto_mask_file,
        "mask_file": mask_file,
        "ai_delta_file": ai_delta_file,
        "roi_size": [int(rw), int(rh)],
        "roi_bbox_px": [int(win_x0), int(win_y0), int(win_x1), int(win_y1)],
        "own_band_roi": [int(own_a), int(own_b)],
        "up_a_roi": int(up_a) if up_a is not None else None,
        "up_b_roi": int(up_b) if up_b is not None else None,
        "dn_a_roi": int(dn_a) if dn_a is not None else None,
        "dn_b_roi": int(dn_b) if dn_b is not None else None,
        "prev_all_rest": bool(prev_all_rest),
        "next_all_rest": bool(next_all_rest),
        "inline_changes": unit_inline_changes,
        "prev_label_zh": str(prev_unit.get("label_zh") or prev_unit.get("canonical_instrument") or "") if prev_unit is not None else "",
        "next_label_zh": str(next_unit.get("label_zh") or next_unit.get("canonical_instrument") or "") if next_unit is not None else "",
        "prev_is_same_sys": bool(prev_is_same_sys),
        "next_is_same_sys": bool(next_is_same_sys),
        "bar_xs_roi": [int(x) for x in bar_xs_roi],
        "user_edited": user_edited,
        "ai_edited": ai_edited,
        "override_ops_count": override_ops_count,
        "doubts": doubts,
    }


def _render_page_grid_overlay(
    raw_png_path: Path,
    page_no: int,
    systems_info: list[dict[str, Any]],
    units_info: list[dict[str, Any]],
    dst_jpg: Path,
    max_side: int = 2000,
    lang: str = "zh-CN",
) -> None:
    """Render full-page Step 3 visual verification overlay:
    - Orange vertical lines + `M1 | M2 | ...` tags for unified global measure grid
    - Left-margin unit brackets clearly distinguishing grand staff (blue) vs single / divisi (emerald/purple)."""
    from app.i18n import load_pil_font, localize_staff_label, normalize_lang, shape_pil_text

    eff_lang = normalize_lang(lang, fallback_to_config=False)
    im = Image.open(raw_png_path).convert("RGB")
    w, h = im.size
    med_sp = float(np.median([float(u.get("sp") or 10.0) for u in units_info])) if units_info else 10.0
    mfont = _load_badge_font(max(16, int(round(med_sp * 1.65))))
    lbl_font_sz = max(16, min(26, int(round(med_sp * 1.85))))
    zh_font = load_pil_font(lbl_font_sz, lang=eff_lang, bold=True) if eff_lang != "zh-CN" else _load_zh_font(lbl_font_sz, bold=True)
    # Size left gutter dynamically from longest localized unit label so labels never clip!
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_lbl_w = 220
    rendered_tags: list[str] = []
    for u in units_info:
        loc_lbl = localize_staff_label(str(u.get("label_zh") or ""), eff_lang)
        tag = shape_pil_text(f"U{u['unit_idx']} {loc_lbl}", eff_lang)
        rendered_tags.append(tag)
        tb = tmp_draw.textbbox((0, 0), tag, font=zh_font)
        max_lbl_w = max(max_lbl_w, int(tb[2] - tb[0]))
    gutter = max(260, min(620, max(int(round(w * 0.19)), max_lbl_w + 56)))
    canvas = Image.new("RGB", (w + gutter, h), (252, 253, 255))
    canvas.paste(im, (gutter, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(gutter - 1, 0), (gutter - 1, h)], fill=(203, 213, 225), width=2)

    # 1. Draw global measure grid vertical lines across each system
    for sy in systems_info:
        sys_y0 = int(round(float(sy["y0"]) - 2.2 * med_sp))
        sys_y1 = int(round(float(sy["y1"]) + 1.8 * med_sp))
        gm0 = int(sy["global_m_start"])
        mboxes = sy.get("measure_boxes") or []
        for mi, (mx0, mx1) in enumerate(mboxes):
            gx0 = gutter + int(round(mx0))
            gx1 = gutter + int(round(mx1))
            draw.line([(gx0, max(0, sys_y0)), (gx0, min(h - 1, sys_y1))], fill=(234, 88, 12), width=2)
            if mi == len(mboxes) - 1:
                draw.line([(gx1, max(0, sys_y0)), (gx1, min(h - 1, sys_y1))], fill=(234, 88, 12), width=2)
            cx = (gx0 + gx1) // 2
            lbl = f"M{gm0 + mi}"
            tb = draw.textbbox((0, 0), lbl, font=mfont)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(4, sys_y0 - th - 10)
            draw.rounded_rectangle([cx - tw // 2 - 6, ty - 2, cx + tw // 2 + 6, ty + th + 4], radius=4, fill=(255, 237, 213), outline=(234, 88, 12), width=2)
            draw.text((cx - tw // 2, ty - tb[1] + 1), lbl, fill=(154, 52, 18), font=mfont)

    # 2. Draw unit brackets & labels on left margin
    for u, tag in zip(units_info, rendered_tags):
        uy0 = int(round(float(u["y0"])))
        uy1 = int(round(float(u["y1"])))
        umid = (uy0 + uy1) // 2
        is_grand = bool(u.get("is_grand"))
        is_tab_pair = bool(u.get("is_tab_pair") or u.get("unit_kind") == "tab-pair")
        is_div = bool(u.get("is_split_divisi"))
        if is_tab_pair:
            col, bg_c, fg_c = (13, 148, 136), (240, 253, 250), (15, 118, 110)
        elif is_grand:
            col, bg_c, fg_c = (37, 99, 235), (239, 246, 255), (30, 64, 175)
        elif is_div:
            col, bg_c, fg_c = (124, 58, 237), (245, 243, 255), (91, 33, 182)
        else:
            col, bg_c, fg_c = (5, 150, 105), (236, 253, 245), (6, 95, 70)

        # Bracket hugging unit y0..y1
        bx = gutter - 12
        draw.line([(bx - 6, uy0), (bx, uy0), (bx, uy1), (bx - 6, uy1)], fill=col, width=4 if is_grand else 3)
        tb = draw.textbbox((0, 0), tag, font=zh_font)
        th = max(20, tb[3] - tb[1])
        py0 = max(2, umid - th // 2 - 4)
        py1 = min(h - 2, py0 + th + 8)
        draw.rounded_rectangle([8, py0, bx - 10, py1], radius=5, fill=bg_c, outline=col, width=2)
        draw.text((14, py0 + max(1, (py1 - py0 - th) // 2 - tb[1])), tag, fill=fg_c, font=zh_font)

    longest = max(canvas.size)
    if longest > max_side:
        scale = max_side / float(longest)
        canvas = canvas.resize(
            (max(1, int(canvas.width * scale)), max(1, int(canvas.height * scale))),
            Image.Resampling.LANCZOS,
        )
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst_jpg, format="JPEG", quality=90, optimize=True)


def ensure_localized_grid_image(out_dir: Path, safe_name: str, lang: str) -> Path | None:
    """Return cached localized Step 3 full-page grid overlay JPG for `lang` (on-demand render for non-zh-CN)."""
    from app.i18n import normalize_lang

    eff = normalize_lang(lang, fallback_to_config=False)
    crops_root = out_dir / "step3_crops"
    orig_p = crops_root / "pages_grid" / safe_name
    if not orig_p.is_file():
        return None
    if eff == "zh-CN":
        return orig_p

    layout_p = out_dir / "step3_page_layout.json"
    if not layout_p.is_file():
        return orig_p
    cache_p = crops_root / "pages_grid" / eff / safe_name
    src_mtime = max(orig_p.stat().st_mtime, layout_p.stat().st_mtime)
    if cache_p.is_file() and cache_p.stat().st_mtime >= src_mtime:
        return cache_p

    try:
        layout = json.loads(layout_p.read_text(encoding="utf-8"))
        page_obj = next(
            (p for p in (layout.get("pages") or []) if str(p.get("grid_file") or "") == safe_name),
            None,
        )
        if not page_obj:
            return orig_p
        pno = int(page_obj.get("page_no") or 0)
        raw_p = _resolve_step3_page_image_path(out_dir, page_obj, pno)
        if not raw_p.is_file():
            return orig_p
        _render_page_grid_overlay(
            raw_p,
            pno,
            page_obj.get("systems") or [],
            page_obj.get("units") or [],
            cache_p,
            lang=eff,
        )
        return cache_p if cache_p.is_file() else orig_p
    except Exception:
        return orig_p


def ensure_localized_ghost_image(out_dir: Path, safe_name: str, lang: str) -> Path | None:
    """Return cached localized Step 3 Ghost slice PNG with top title bar repainted in `lang`."""
    from app.i18n import load_pil_font, localize_staff_label, normalize_lang, shape_pil_text

    eff = normalize_lang(lang, fallback_to_config=False)
    crops_root = out_dir / "step3_crops"
    orig_p = crops_root / "ghost" / safe_name
    if not orig_p.is_file():
        return None
    if eff == "zh-CN":
        return orig_p

    layout_p = out_dir / "step3_page_layout.json"
    if not layout_p.is_file():
        return orig_p
    cache_p = crops_root / "ghost" / eff / safe_name
    src_mtime = max(orig_p.stat().st_mtime, layout_p.stat().st_mtime)
    if cache_p.is_file() and cache_p.stat().st_mtime >= src_mtime:
        return cache_p

    try:
        layout = json.loads(layout_p.read_text(encoding="utf-8"))
        found_pno = 0
        found_u: dict[str, Any] | None = None
        for p in (layout.get("pages") or []):
            for u in (p.get("units") or []):
                if str(u.get("ghost_file") or "") == safe_name:
                    found_pno = int(p.get("page_no") or 0)
                    found_u = u
                    break
            if found_u is not None:
                break
        if found_u is None:
            return orig_p

        sp = float(found_u.get("sp") or 10.0)
        title_h = max(22, int(round(sp * 2.0)))
        staff_ids = found_u.get("staff_ids") or []
        loc_lbl = localize_staff_label(str(found_u.get("label_zh") or ""), eff)
        hdr_txt = shape_pil_text(
            f"P{found_pno} #{','.join(str(x) for x in staff_ids)} {loc_lbl}",
            eff,
        )
        im = Image.open(orig_p).convert("RGB")
        rw = im.size[0]
        gdraw = ImageDraw.Draw(im)
        gdraw.rectangle([0, 0, rw, title_h - 1], fill=(241, 245, 249))
        gdraw.line([(0, title_h - 1), (rw, title_h - 1)], fill=(226, 232, 240), width=1)
        hdr_font = load_pil_font(max(13, int(round(sp * 1.25))), lang=eff, bold=True)
        gdraw.text((8, max(2, (title_h - 16) // 2)), hdr_txt, fill=(30, 41, 59), font=hdr_font)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        im.save(cache_p, format="PNG", optimize=True)
        return cache_p if cache_p.is_file() else orig_p
    except Exception:
        return orig_p


def _reconcile_page_adjacent_symmetry(
    page_obj: dict[str, Any],
    crops_root: Path,
    overrides_map: dict[str, Any],
    *,
    window_bars: int = 3,
    window_overlap: int = 1,
    update_auto_mask: bool = False,
    allow_escalate_to_ambiguous: bool = True,
) -> dict[str, int]:
    """Zero-cost symmetric consistency check between every adjacent same-system unit pair (U_top, U_bot).
    Eliminates two mutual corridor errors:
      1. Duplicate ownership (both U_top and U_bot keep the exact same ink -> double markings in Step 4).
      2. Mutual drop / orphaned ink (both U_top and U_bot erase the exact same ink -> lost markings).
    Also deduplicates shared ambiguous (owner==3) marks onto U_top only so VLM never pays twice!"""
    pno = int(page_obj.get("page_no", 0))
    units = page_obj.get("units") or []
    systems_by_idx = {int(sy.get("system_idx", 0)): sy for sy in (page_obj.get("systems") or [])}
    masks_dir = crops_root / "masks"
    roi_dir = crops_root / "roi"
    doubts_dir = crops_root / "doubts"
    windows_dir = crops_root / "windows"

    by_sys: dict[int, list[dict[str, Any]]] = {}
    for u in units:
        by_sys.setdefault(int(u.get("system_idx", 1)), []).append(u)

    fixed_dups = 0
    fixed_drops = 0
    dedup_amb = 0
    dirty_units: dict[int, tuple[dict[str, Any], np.ndarray]] = {}

    def _load_om(u_obj: dict[str, Any]) -> np.ndarray | None:
        uid_k = int(u_obj.get("unit_idx", 0))
        if uid_k in dirty_units:
            return dirty_units[uid_k][1]
        mp = masks_dir / str(u_obj.get("mask_file") or "")
        if not mp.is_file():
            return None
        return np.asarray(Image.open(mp).convert("L")).copy()

    def _load_ai_delta(u_obj: dict[str, Any]) -> np.ndarray | None:
        df = str(u_obj.get("ai_delta_file") or "")
        if not df:
            return None
        dp = masks_dir / df
        if not dp.is_file():
            return None
        return np.asarray(Image.open(dp).convert("L"))

    for sidx, s_units in by_sys.items():
        s_units.sort(key=lambda x: float(x.get("y0") or 0.0))
        for i in range(len(s_units) - 1):
            u_top = s_units[i]
            u_bot = s_units[i + 1]
            tb = u_top.get("roi_bbox_px")
            bb = u_bot.get("roi_bbox_px")
            if not (isinstance(tb, list) and len(tb) == 4 and isinstance(bb, list) and len(bb) == 4):
                continue
            sp = max(5.0, 0.5 * (float(u_top.get("sp") or 10.0) + float(u_bot.get("sp") or 10.0)))
            gy0 = max(int(tb[1]), int(bb[1]), int(round(float(u_top.get("y1") or 0.0) + 0.35 * sp)))
            gy1 = min(int(tb[3]), int(bb[3]), int(round(float(u_bot.get("y0") or 0.0) - 0.35 * sp)))
            gx0 = max(int(tb[0]), int(bb[0]))
            gx1 = min(int(tb[2]), int(bb[2]))
            if gy1 <= gy0 + 4 or gx1 <= gx0 + 8:
                continue

            om_top = _load_om(u_top)
            om_bot = _load_om(u_bot)
            if om_top is None or om_bot is None:
                continue

            ty0, ty1 = gy0 - int(tb[1]), gy1 - int(tb[1])
            tx0, tx1 = gx0 - int(tb[0]), gx1 - int(tb[0])
            by0, by1 = gy0 - int(bb[1]), gy1 - int(bb[1])
            bx0, bx1 = gx0 - int(bb[0]), gx1 - int(bb[0])
            sh = min(ty1 - ty0, by1 - by0, om_top.shape[0] - ty0, om_bot.shape[0] - by0)
            sw = min(tx1 - tx0, bx1 - bx0, om_top.shape[1] - tx0, om_bot.shape[1] - bx0)
            if sh <= 4 or sw <= 8:
                continue

            s_top = om_top[ty0 : ty0 + sh, tx0 : tx0 + sw]
            s_bot = om_bot[by0 : by0 + sh, bx0 : bx0 + sw]
            ad_top = _load_ai_delta(u_top)
            ad_bot = _load_ai_delta(u_bot)
            sd_top = ad_top[ty0 : ty0 + sh, tx0 : tx0 + sw] if (ad_top is not None and ad_top.shape == om_top.shape) else None
            sd_bot = ad_bot[by0 : by0 + sh, bx0 : bx0 + sw] if (ad_bot is not None and ad_bot.shape == om_bot.shape) else None

            top_changed = False
            bot_changed = False

            # 1. Deduplicate mutually ambiguous (3 vs 3) pixels: keep 3 on u_top only, set u_bot to 2
            both_amb = (s_top == 3) & (s_bot == 3)
            if both_amb.any():
                s_bot[both_amb] = 2
                bot_changed = True
                dedup_amb += 1

            # 2. Reconcile duplicate keep (1 vs 1) and mutual drop (2 vs 2)
            conflict_mask = (((s_top == 1) & (s_bot == 1)) | ((s_top == 2) & (s_bot == 2))).astype(np.uint8)
            if not conflict_mask.any():
                if bot_changed:
                    dirty_units[int(u_bot["unit_idx"])] = (u_bot, om_bot)
                continue

            num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(conflict_mask, connectivity=8)
            min_a = max(14, int(round(sp * sp * 0.35)))
            cor_h = max(1.0, float(sh))
            bar_xs_sys = (systems_by_idx.get(sidx) or {}).get("barline_xs") or []
            bar_xs_slice = [int(round(float(bx) - gx0)) for bx in bar_xs_sys]

            for cid in range(1, num_c):
                area_c = int(st_c[cid, cv2.CC_STAT_AREA])
                if area_c < min_a:
                    continue
                cx0_c = int(st_c[cid, cv2.CC_STAT_LEFT])
                cy0_c = int(st_c[cid, cv2.CC_STAT_TOP])
                cw_c = int(st_c[cid, cv2.CC_STAT_WIDTH])
                ch_c = int(st_c[cid, cv2.CC_STAT_HEIGHT])
                cx1_c = cx0_c + cw_c - 1
                cy1_c = cy0_c + ch_c - 1
                # Skip left/right system structural margins (brackets, outer barlines) and vertical barline remnants
                if _is_corridor_margin_or_barline_box(cx0_c, cy0_c, cx1_c, cy1_c, bar_xs_slice, sp, cor_h=cor_h):
                    continue
                if cw_c <= max(6, int(round(sp * 0.75))) and ch_c >= cw_c * 2.5:
                    continue
                cm = (lbl_c == cid)
                is_dup = bool(((s_top[cm] == 1) & (s_bot[cm] == 1)).mean() >= 0.5)
                if (not is_dup) and cw_c <= max(10, int(round(sp * 1.45))) and ch_c >= max(int(round(sp * 3.0)), cw_c * 2.5):
                    continue
                cy_c = float(st_c[cid, cv2.CC_STAT_TOP]) + 0.5 * float(ch_c)
                frac = cy_c / cor_h

                top_ed = bool(u_top.get("user_edited"))
                bot_ed = bool(u_bot.get("user_edited"))
                top_pix_ai = bool(sd_top is not None and (sd_top[cm] > 0).any())
                bot_pix_ai = bool(sd_bot is not None and (sd_bot[cm] > 0).any())
                top_ai = bool(u_top.get("ai_edited"))
                bot_ai = bool(u_bot.get("ai_edited"))
                top_rest = bool(u_top.get("all_rest"))
                bot_rest = bool(u_bot.get("all_rest"))
                top_vocal = _is_vocal_unit(u_top)
                bot_gap_px = float(sh) - float(int(st_c[cid, cv2.CC_STAT_TOP]) + ch_c)
                c_fill = float(area_c) / max(1.0, float(cw_c * ch_c))
                is_slur_blob = (cw_c >= 2.8 * sp and ch_c > 0.45 * sp and cw_c >= ch_c * 2.3 and c_fill <= 0.28)
                is_top_vocal_lyric_blob = (
                    top_vocal
                    and (not top_rest)
                    and (not is_slur_blob)
                    and ch_c <= 2.9 * sp
                    and frac <= 0.84
                    and bot_gap_px >= 1.25 * sp
                    and not (bot_gap_px <= 2.1 * sp and frac >= 0.72 and cw_c <= 2.6 * sp)
                )

                # Priority: human edit > pixel-level AI delta > unit AI edit > non-rest > upper vocal lyrics > vertical proximity > deduplicated ambiguity
                if top_ed and not bot_ed:
                    winner = "top" if is_dup else "bot"
                elif bot_ed and not top_ed:
                    winner = "bot" if is_dup else "top"
                elif top_pix_ai and not bot_pix_ai:
                    winner = "top" if is_dup else "bot"
                elif bot_pix_ai and not top_pix_ai:
                    winner = "bot" if is_dup else "top"
                elif top_ai and not bot_ai:
                    winner = "top" if is_dup else "bot"
                elif bot_ai and not top_ai:
                    winner = "bot" if is_dup else "top"
                elif top_rest and not bot_rest:
                    winner = "bot"
                elif bot_rest and not top_rest:
                    winner = "top"
                elif is_top_vocal_lyric_blob:
                    winner = "top"
                elif frac <= 0.42:
                    winner = "top"
                elif frac >= 0.58:
                    winner = "bot"
                elif allow_escalate_to_ambiguous:
                    winner = "amb"
                else:
                    winner = "top" if frac < 0.50 else "bot"

                if winner == "top":
                    s_top[cm] = 1
                    s_bot[cm] = 2
                elif winner == "bot":
                    s_top[cm] = 2
                    s_bot[cm] = 1
                else:
                    s_top[cm] = 3
                    s_bot[cm] = 2

                top_changed = True
                bot_changed = True
                if is_dup:
                    fixed_dups += 1
                else:
                    fixed_drops += 1

            if top_changed:
                dirty_units[int(u_top["unit_idx"])] = (u_top, om_top)
            if bot_changed:
                dirty_units[int(u_bot["unit_idx"])] = (u_bot, om_bot)

    # Persist & re-render ONLY units touched by symmetry reconciliation
    for uid_k, (u_obj, om_new) in dirty_units.items():
        u_key = f"p{pno:03d}_u{uid_k:02d}"
        mp = masks_dir / str(u_obj.get("mask_file") or f"{u_key}_mask.png")
        Image.fromarray(om_new, mode="L").save(mp, format="PNG", optimize=True)
        if update_auto_mask:
            ap = masks_dir / str(u_obj.get("auto_mask_file") or f"{u_key}_auto.png")
            Image.fromarray(om_new, mode="L").save(ap, format="PNG", optimize=True)

        roi_p = roi_dir / str(u_obj.get("roi_file") or "")
        bg_p = roi_dir / str(u_obj.get("bg_file") or "")
        if not (roi_p.is_file() and bg_p.is_file()):
            continue
        roi_rgb = np.asarray(Image.open(roi_p).convert("RGB"))
        roi_bg = np.asarray(Image.open(bg_p).convert("RGB"))
        rh, rw = om_new.shape
        sp_u = float(u_obj.get("sp") or 10.0)
        sy_info = systems_by_idx.get(int(u_obj.get("system_idx", 1)), {})
        mboxes = sy_info.get("measure_boxes") or []
        bar_xs = sy_info.get("barline_xs") or []
        x_left_grid = float(bar_xs[0]) if bar_xs else 0.0
        roi_bbox = u_obj.get("roi_bbox_px") or [0, 0, rw, rh]
        own_band = u_obj.get("own_band_roi") or [0, rh - 1]
        saved_u_ov = overrides_map.get(u_key) or {}

        rendered = _render_unit_outputs(
            roi_rgb,
            roi_bg,
            om_new,
            win_x0=int(roi_bbox[0]),
            win_y0=int(roi_bbox[1]),
            own_a=int(own_band[0]),
            own_b=int(own_band[1]),
            up_b=u_obj.get("up_b_roi"),
            dn_a=u_obj.get("dn_a_roi"),
            sp=sp_u,
            x_left_grid=x_left_grid,
            measure_boxes=mboxes,
            global_m_start=int(u_obj.get("global_m_start", 1)),
            page_no=pno,
            unit_idx=uid_k,
            staff_ids=list(u_obj.get("staff_ids") or []),
            label_zh=str(u_obj.get("label_zh") or ""),
            clean_dst=crops_root / "clean" / str(u_obj.get("clean_file") or f"{u_key}_clean.png"),
            ghost_dst=crops_root / "ghost" / str(u_obj.get("ghost_file") or f"{u_key}_ghost.png"),
            windows_dir=windows_dir,
            window_bars=window_bars,
            window_overlap=window_overlap,
            custom_c_top=saved_u_ov.get("c_top"),
            custom_c_bot=saved_u_ov.get("c_bot"),
            up_a=u_obj.get("up_a_roi"),
            dn_b=u_obj.get("dn_b_roi"),
            prev_is_same_sys=bool(u_obj.get("prev_is_same_sys", True)),
            next_is_same_sys=bool(u_obj.get("next_is_same_sys", True)),
            prev_all_rest=bool(u_obj.get("prev_all_rest", False)),
            next_all_rest=bool(u_obj.get("next_all_rest", False)),
            inline_changes=u_obj.get("inline_changes") or [],
        )
        u_obj.update(rendered)
        # During initial Step 3 build, refresh doubts so deduplicated / escalated ambiguities match om_new
        if update_auto_mask and not u_obj.get("user_edited"):
            keep_seams = [d for d in (u_obj.get("doubts") or []) if d.get("kind") == "seam_collision"]
            bar_xs_u_roi = [int(round(float(bx) - int(roi_bbox[0]))) for bx in bar_xs]
            new_amb = _detect_unit_doubts(
                roi_rgb,
                om_new,
                [],
                sp_u,
                doubts_dir,
                pno,
                uid_k,
                own_a=int(own_band[0]),
                own_b=int(own_band[1]),
                bar_xs_roi=bar_xs_u_roi,
                up_b=u_obj.get("up_b_roi"),
                dn_a=u_obj.get("dn_a_roi"),
            )
            u_obj["doubts"] = [d for d in new_amb if d.get("kind") == "ambiguous_corridor"] + keep_seams

    return {
        "fixed_dups": fixed_dups,
        "fixed_drops": fixed_drops,
        "dedup_amb": dedup_amb,
        "touched_units": len(dirty_units),
    }


def _resolve_step3_page_image_path(out_dir: Path, page_obj: dict[str, Any] | None, pno: int) -> Path:
    """Prefer the per-system rectified page image when generated in Step 3, falling back cleanly to pages_raw."""
    if isinstance(page_obj, dict):
        rect_name = str(page_obj.get("rectified_file") or "").strip()
        if rect_name:
            rect_p = out_dir / "step3_crops" / "pages_rectified" / rect_name
            if rect_p.is_file():
                return rect_p
        raw_name = str(page_obj.get("raw_file") or "").strip()
        if raw_name:
            raw_p = out_dir / "pages_raw" / raw_name
            if raw_p.is_file():
                return raw_p
    return out_dir / "pages_raw" / f"page_{int(pno):03d}.png"


def _estimate_system_geometry_warp(
    gray: np.ndarray,
    sys_sts: list[dict[str, Any]],
    ref_x0: float,
    ref_x1: float,
    s_sp: float,
) -> dict[str, Any] | None:
    """Measure local per-system staff-line tilt (skew) and vertical paper bowing (curvature) using
    horizontal morphological opening + 7-strip sub-pixel cross-correlation + robust quadratic fit.
    Pure local OpenCV/NumPy (zero LLM calls, ~5-15ms/system)."""
    import math

    h_img, w_img = gray.shape[:2]
    use_sts = [s for s in sys_sts if s.get("y0") is not None and s.get("y1") is not None]
    if not use_sts or s_sp < 4.0:
        return None

    y0 = max(0, int(round(min(float(s["y0"]) for s in use_sts) - 1.5 * s_sp)))
    y1 = min(h_img, int(round(max(float(s["y1"]) for s in use_sts) + 1.5 * s_sp)))
    x0 = max(0, int(round(ref_x0 + 5.0 * s_sp)))
    x1 = min(w_img, int(round(ref_x1 - 1.5 * s_sp)))
    span_w = x1 - x0
    if span_w < 200 or (y1 - y0) < 28:
        return None

    roi = gray[y0:y1, x0:x1]
    inv = np.clip(255.0 - roi.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    hk = max(15, int(round(s_sp * 2.2)))
    hlines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((1, hk), np.uint8)).astype(np.float32)
    if float(hlines.max()) < 10.0:
        return None

    n_strips = 7
    sw = max(40, int(round(span_w / 4.5)))
    centers = np.linspace(sw * 0.5, span_w - sw * 0.5, n_strips)
    profs: list[np.ndarray] = []
    for cx in centers:
        xa = max(0, int(round(cx - sw * 0.5)))
        xb = min(span_w, int(round(cx + sw * 0.5)))
        profs.append(hlines[:, xa:xb].mean(axis=1))

    max_step_lag = max(4, int(round(min(10.0, 0.85 * s_sp))))

    def _xcorr_lag(a: np.ndarray, b: np.ndarray, ml: int) -> tuple[float, float]:
        a0 = a - float(a.mean())
        b0 = b - float(b.mean())
        na = float(np.linalg.norm(a0))
        nb = float(np.linalg.norm(b0))
        if na < 1e-5 or nb < 1e-5:
            return 0.0, 0.0
        n_len = len(a0)
        lags = list(range(-ml, ml + 1))
        scores: list[float] = []
        for lag in lags:
            if lag >= 0:
                c = float(np.dot(a0[: n_len - lag], b0[lag:])) / (na * nb)
            else:
                c = float(np.dot(a0[-lag:], b0[: n_len + lag])) / (na * nb)
            scores.append(c)
        bi = int(np.argmax(scores))
        best_l = float(lags[bi])
        if 0 < bi < len(scores) - 1:
            y_l, y_c, y_r = scores[bi - 1], scores[bi], scores[bi + 1]
            denom = y_l - 2.0 * y_c + y_r
            if abs(denom) > 1e-9:
                best_l += max(-0.5, min(0.5, 0.5 * (y_l - y_r) / denom))
        return best_l, float(scores[bi])

    rel_y_list = [0.0]
    confs: list[float] = []
    for k in range(n_strips - 1):
        dl, sc = _xcorr_lag(profs[k], profs[k + 1], max_step_lag)
        rel_y_list.append(rel_y_list[-1] + dl)
        confs.append(sc)

    med_conf = float(np.median(confs)) if confs else 0.0
    if med_conf < 0.35:
        return None

    rel_y = np.array(rel_y_list, dtype=np.float64)
    x_abs = x0 + centers
    x_mid = 0.5 * (ref_x0 + ref_x1)
    u = x_abs - x_mid

    # Robust IRLS quadratic fit: y(u) = a*u^2 + b*u + c
    w_pts = np.ones(n_strips, dtype=np.float64)
    coeffs = np.zeros(3, dtype=np.float64)
    A = np.vstack([u**2, u, np.ones_like(u)]).T
    for _ in range(3):
        coeffs, *_ = np.linalg.lstsq(A * w_pts[:, None], rel_y * w_pts, rcond=None)
        resid = rel_y - A @ coeffs
        mad = max(0.5, float(np.median(np.abs(resid))) * 1.4826)
        w_pts = 1.0 / (1.0 + (resid / (2.0 * mad)) ** 2)

    a, b = float(coeffs[0]), float(coeffs[1])
    full_span = max(1.0, float(ref_x1 - ref_x0))
    c0 = -a * (full_span**2) / 12.0
    deg = math.degrees(math.atan(b))
    dy_lr = b * full_span
    bow = -a * ((0.5 * full_span) ** 2)
    u_test = np.linspace(-0.5 * full_span, 0.5 * full_span, 49)
    max_disp = float(np.max(np.abs(a * (u_test**2) + b * u_test + c0)))
    sys_h = max(1.0, max(float(s["y1"]) for s in use_sts) - min(float(s["y0"]) for s in use_sts))
    shear_px = abs(b) * sys_h

    # Verify horizontal staff-line sharpness gain before approving rectification
    sharp_before = float(np.sum(hlines.mean(axis=1) ** 2))
    yy, xx = np.mgrid[0 : roi.shape[0], 0 : roi.shape[1]].astype(np.float32)
    u_roi = (np.float32(x0) + xx) - np.float32(x_mid)
    y_mid_roi = np.float32(0.5 * roi.shape[0])
    slope_roi = np.float32(2.0 * a) * u_roi + np.float32(b)
    map_x = (xx - slope_roi * (yy - y_mid_roi)).astype(np.float32)
    map_y = (yy + np.float32(a) * (u_roi**2) + np.float32(b) * u_roi + np.float32(c0)).astype(np.float32)
    hlines_rect = cv2.remap(hlines, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sharp_after = float(np.sum(hlines_rect.mean(axis=1) ** 2))
    gain = sharp_after / max(1e-6, sharp_before)

    needs_rectify = (
        (abs(deg) >= 0.35 or abs(bow) >= max(3.5, 0.30 * s_sp) or max_disp >= max(6.0, 0.50 * s_sp))
        and abs(deg) <= 4.5
        and abs(bow) <= 2.5 * s_sp
        and med_conf >= 0.45
        and gain >= 1.03
    )
    return {
        "a": a,
        "b": b,
        "c0": c0,
        "x_mid": float(x_mid),
        "y_mid": float(0.5 * (y0 + y1)),
        "applied": bool(needs_rectify),
        "skew_deg": round(deg, 2),
        "dy_lr_px": round(dy_lr, 1),
        "bow_px": round(bow, 1),
        "max_disp_px": round(max_disp, 1),
        "barline_shear_px": round(shear_px, 1),
        "sharpness_gain": round(gain, 3),
        "conf": round(med_conf, 3),
    }


def _resnap_staff_y_on_rectified(
    gray_rect: np.ndarray,
    st: dict[str, Any],
    sx0: float,
    sx1: float,
) -> dict[str, Any]:
    """Re-snap a multi-line staff's y0/y1 onto the exact 5-line horizontal peak after per-system rectification
    so narrow cue-size staves never drift vertically out of their Step 2 [y0, y1] envelope."""
    st_type = str(st.get("staff_type") or "5-line")
    if st_type == "1-line" or st.get("y0") is None or st.get("y1") is None:
        return st
    y0_o, y1_o = float(st["y0"]), float(st["y1"])
    n_lines = int(st.get("staff_lines") or 5)
    if n_lines < 4 or (y1_o - y0_o) < 12.0:
        return st
    sp = float(st.get("sp") or ((y1_o - y0_o) / float(n_lines - 1)))
    if sp < 4.0:
        return st

    h_img, w_img = gray_rect.shape[:2]
    pad = max(10, int(round(1.5 * sp)))
    ry0 = max(0, int(round(y0_o)) - pad)
    ry1 = min(h_img, int(round(y1_o)) + pad + 1)
    rx0 = max(0, int(round(sx0 + 3.0 * sp)))
    rx1 = min(w_img, int(round(sx1 - 2.0 * sp)))
    if rx1 <= rx0 + 40 or ry1 <= ry0 + 20:
        return st

    inv = np.clip(255.0 - gray_rect[ry0:ry1, rx0:rx1].astype(np.float32), 0.0, 255.0).astype(np.uint8)
    hl = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((1, max(12, int(round(sp * 2.0)))), np.uint8)).astype(np.float32)
    prof = hl.mean(axis=1)
    if float(prof.max()) < 5.0:
        return st

    best_y0 = y0_o
    best_sc = -1e9
    # Strictly bound search to < 0.45 * sp so the 5-line comb can NEVER phase-slip by +/- 1 staff-space onto a beam!
    max_dy = min(float(max(2, pad - 2)), max(2.0, 0.45 * sp))
    n_steps = max(9, int(round(max_dy * 8)) + 1)
    for dy in np.linspace(-max_dy, max_dy, n_steps):
        cand_y0 = y0_o + float(dy)
        sc = 0.0
        ok = True
        for k in range(n_lines):
            i0 = int(round(cand_y0 + k * sp - ry0))
            if i0 < 1 or i0 >= len(prof) - 1:
                ok = False
                break
            sc += float(prof[i0]) + 0.5 * float(prof[i0 - 1] + prof[i0 + 1])
        if ok and sc > best_sc:
            best_sc = sc
            best_y0 = cand_y0

    shift = best_y0 - y0_o
    if 0.25 <= abs(shift) <= max_dy + 0.1:
        st_out = dict(st)
        st_out["y0"] = round(y0_o + shift, 2)
        st_out["y1"] = round(y1_o + shift, 2)
        return st_out
    return st


def _rectify_page_systems_for_step3(
    im_rgb: np.ndarray,
    gray: np.ndarray,
    by_sys: dict[int, list[dict[str, Any]]],
    sorted_sys_ids: list[int],
    ref_x0: float,
    ref_x1: float,
    med_sp: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[int, list[dict[str, Any]]],
    dict[int, dict[str, Any]],
    bool,
]:
    """Per-system local deskew & dewarp before Step 3 barline detection and strip cropping.
    Applies a piecewise-smooth remap across systems whose skew/bowing exceeds deadband thresholds,
    then re-snaps staff y0/y1 on rectified systems. Leaves straight systems completely untouched."""
    h_img, w_img = gray.shape[:2]
    warps_raw: dict[int, dict[str, Any] | None] = {}
    warp_summary: dict[int, dict[str, Any]] = {}
    sys_bounds: dict[int, tuple[float, float]] = {}
    sys_x_spans: dict[int, tuple[float, float]] = {}

    for pos_s, sidx in enumerate(sorted_sys_ids):
        sts = sorted(by_sys[sidx], key=lambda s: float(s["y0"]))
        sys_bounds[sidx] = (
            min(float(s["y0"]) for s in sts),
            max(float(s["y1"]) for s in sts),
        )
        sx0 = min((float(s.get("x0") or ref_x0) for s in sts), default=float(ref_x0))
        sx1 = max((float(s.get("x1") or ref_x1) for s in sts), default=float(ref_x1))
        if pos_s < len(sorted_sys_ids) - 1 and sx1 < float(ref_x1) - 6.0 * med_sp:
            sx1 = float(ref_x1)
        sys_x_spans[sidx] = (sx0, sx1)
        s_sps = sorted(float(s.get("sp") or med_sp) for s in sts)
        s_sp = float(np.percentile(s_sps, 75)) if len(s_sps) >= 3 else float(np.median(s_sps))
        wi = _estimate_system_geometry_warp(gray, sts, sx0, sx1, s_sp)
        warps_raw[sidx] = wi
        if wi is not None:
            warp_summary[sidx] = {
                "applied": wi["applied"],
                "skew_deg": wi["skew_deg"],
                "dy_lr_px": wi["dy_lr_px"],
                "bow_px": wi["bow_px"],
                "max_disp_px": wi["max_disp_px"],
                "barline_shear_px": wi["barline_shear_px"],
                "sharpness_gain": wi["sharpness_gain"],
                "conf": wi["conf"],
            }
        else:
            warp_summary[sidx] = {"applied": False}

    if not any(wi and wi["applied"] for wi in warps_raw.values()):
        return im_rgb, gray, by_sys, warp_summary, False

    dx_field = np.zeros((h_img, w_img), dtype=np.float32)
    dy_field = np.zeros((h_img, w_img), dtype=np.float32)
    xs_row = np.arange(w_img, dtype=np.float32)

    bands: list[tuple[int, int, int]] = []
    for i, sidx in enumerate(sorted_sys_ids):
        b0 = 0 if i == 0 else int(round(0.5 * (sys_bounds[sorted_sys_ids[i - 1]][1] + sys_bounds[sidx][0])))
        b1 = (
            h_img
            if i == len(sorted_sys_ids) - 1
            else int(round(0.5 * (sys_bounds[sidx][1] + sys_bounds[sorted_sys_ids[i + 1]][0])))
        )
        bands.append((sidx, max(0, b0), min(h_img, b1)))

    for sidx, b0, b1 in bands:
        wi = warps_raw.get(sidx)
        if not (wi and wi["applied"]) or b1 <= b0:
            continue
        yy = np.arange(b0, b1, dtype=np.float32)[:, None]
        u = (xs_row - np.float32(wi["x_mid"]))[None, :]
        slope = np.float32(2.0 * wi["a"]) * u + np.float32(wi["b"])
        dx_field[b0:b1, :] = -slope * (yy - np.float32(wi["y_mid"]))
        dy_field[b0:b1, :] = np.float32(wi["a"]) * (u**2) + np.float32(wi["b"]) * u + np.float32(wi["c0"])

    # Smoothly blend across inter-system midpoints (16px corridor) to avoid seam artifacts
    blend_half = 8
    for i in range(len(bands) - 1):
        seam_y = bands[i][2]
        y_lo = max(0, seam_y - blend_half)
        y_hi = min(h_img, seam_y + blend_half)
        if y_hi > y_lo + 1:
            dx_top = dx_field[y_lo, :].copy()
            dx_bot = dx_field[min(h_img - 1, y_hi), :].copy()
            dy_top = dy_field[y_lo, :].copy()
            dy_bot = dy_field[min(h_img - 1, y_hi), :].copy()
            t = np.linspace(0.0, 1.0, y_hi - y_lo, dtype=np.float32)[:, None]
            dx_field[y_lo:y_hi, :] = (1.0 - t) * dx_top[None, :] + t * dx_bot[None, :]
            dy_field[y_lo:y_hi, :] = (1.0 - t) * dy_top[None, :] + t * dy_bot[None, :]

    yy_all, xx_all = np.mgrid[0:h_img, 0:w_img].astype(np.float32)
    im_rect = cv2.remap(
        im_rgb,
        xx_all + dx_field,
        yy_all + dy_field,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray_rect = cv2.cvtColor(im_rect, cv2.COLOR_RGB2GRAY)

    # Re-snap y0/y1 on rectified systems so thin cue staves stay centered inside [y0, y1]
    by_sys_out: dict[int, list[dict[str, Any]]] = {}
    for sidx in sorted_sys_ids:
        wi = warps_raw.get(sidx)
        if wi and wi["applied"]:
            sx0, sx1 = sys_x_spans[sidx]
            by_sys_out[sidx] = [_resnap_staff_y_on_rectified(gray_rect, st, sx0, sx1) for st in by_sys[sidx]]
        else:
            by_sys_out[sidx] = by_sys[sidx]

    return im_rect, gray_rect, by_sys_out, warp_summary, True


def run_step3_cropping(
    roster: dict[str, Any],
    out_dir: Path,
    *,
    window_bars: int = 3,
    window_overlap: int = 1,
    skip_missing_coords: bool = False,
    rectify_systems: bool = True,
) -> dict[str, Any]:
    """Execute Step 3 across all active music pages of a verified Step 2 roster.
    Raises ValueError if any active staff still has `coords_unknown=True` or missing `y0/y1`
    unless `skip_missing_coords=True` (in which case those unlocated staffs are skipped cleanly)."""
    t0 = time.time()
    meta = roster.get("metadata") or {}
    score_mode = str(meta.get("score_mode") or "transposing")
    uses_ks = bool(meta.get("uses_key_signatures", True))
    enable_band_extension = bool(roster.get("band_extension"))
    enable_contemporary_extension = bool(roster.get("contemporary_extension"))
    pages = sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no", 0)))

    # 1. Pre-flight check: block staffs with coords_unknown=True or missing coordinates unless user chose to skip them
    missing_coords: list[str] = []
    active_pages = [p for p in pages if not p.get("excluded")]
    if not active_pages:
        raise ValueError("当前报告中没有可裁切的有效乐谱页（所有页均已筛除）")

    for p in active_pages:
        pno = int(p.get("page_no", 0))
        for st in (p.get("resolved_staves") or []):
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            if st.get("coords_unknown") or st.get("y0") is None or st.get("y1") is None:
                missing_coords.append(f"第 {pno} 页 #{st.get('staff_id')}（{st.get('canonical_instrument') or '未命名'}）")
    if missing_coords and not skip_missing_coords:
        raise ValueError(
            "COORDS_UNKNOWN_BLOCK::以下谱行缺少精确像素坐标（coords_unknown），请先回第 2 步大图用「＋ 点图补一行」补齐坐标后再执行第 3 步（或选择忽略缺坐标谱行直接跳过）："
            + "、".join(missing_coords[:8])
        )

    # 2. Collect authoritative grand-staff definitions from global tracks & Page 1
    grand_tids, grand_insts, grand_player_sigs = _collect_authoritative_grand_specs(roster)

    crops_root = out_dir / "step3_crops"
    clean_dir = crops_root / "clean"
    ghost_dir = crops_root / "ghost"
    windows_dir = crops_root / "windows"
    grid_dir = crops_root / "pages_grid"
    rect_dir = crops_root / "pages_rectified"
    roi_dir = crops_root / "roi"
    masks_dir = crops_root / "masks"
    doubts_dir = crops_root / "doubts"
    for d in (clean_dir, ghost_dir, windows_dir, grid_dir, rect_dir, roi_dir, masks_dir, doubts_dir):
        d.mkdir(parents=True, exist_ok=True)

    overrides_map = load_step3_overrides(out_dir)
    barline_ov_map = load_step3_barline_overrides(out_dir)
    remapped_overrides_map: dict[str, Any] = {}
    used_override_keys: set[str] = set()
    overrides_remapped = False

    def _match_unit_override(page_n: int, u_idx: int, sys_idx: int, u_y0: float, u_y1: float) -> tuple[str | None, dict[str, Any] | None]:
        """Match saved brush/crop override by physical staff position (system_idx + vertical [y0, y1] overlap),
        NEVER by instrument_name (so renaming an instrument in Step 2 preserves manual edits, while adding/removing
        a staff cleanly remaps or rejects instead of mis-applying onto a different physical staff!)."""
        exact_k = f"p{page_n:03d}_u{u_idx:02d}"
        page_prefix = f"p{page_n:03d}_"
        best_k: str | None = None
        best_ov: dict[str, Any] | None = None
        best_iou = 0.0
        for ok, ov in overrides_map.items():
            if ok in used_override_keys or not isinstance(ov, dict):
                continue
            ov_pno = ov.get("page_no")
            if ov_pno is not None:
                try:
                    if int(ov_pno) != int(page_n):
                        continue
                except (TypeError, ValueError):
                    continue
            elif not str(ok).startswith(page_prefix):
                continue
            if ov.get("system_idx") is not None and ov.get("y0") is not None and ov.get("y1") is not None:
                try:
                    if int(ov["system_idx"]) != int(sys_idx):
                        continue
                    oy0, oy1 = float(ov["y0"]), float(ov["y1"])
                except (TypeError, ValueError):
                    continue
                inter = max(0.0, min(u_y1, oy1) - max(u_y0, oy0))
                union = max(1.0, max(u_y1, oy1) - min(u_y0, oy0))
                iou = inter / union
                if iou >= 0.55 and iou > best_iou:
                    best_iou = iou
                    best_k = ok
                    best_ov = ov
        if best_k is not None:
            return best_k, best_ov
        # Backward compatibility for legacy overrides saved before y0/y1 metadata existed:
        # match exact key ONLY when it has no system_idx/y0/y1 fingerprint.
        leg = overrides_map.get(exact_k)
        if (
            exact_k not in used_override_keys
            and isinstance(leg, dict)
            and (leg.get("y0") is None or leg.get("y1") is None or leg.get("system_idx") is None)
        ):
            return exact_k, leg
        return None, None

    pages_out: list[dict[str, Any]] = []
    global_m_cursor = 1
    total_units = 0
    total_grand_units = 0
    total_windows = 0
    doubt_unit_count = 0
    user_edited_count = 0
    grid_warnings: list[str] = []
    if missing_coords and skip_missing_coords:
        grid_warnings.append(
            f"已按用户要求跳过 {len(missing_coords)} 条缺少像素坐标的谱行：{'、'.join(missing_coords[:8])}"
        )

    for p in active_pages:
        pno = int(p.get("page_no", 0))
        raw_s = str(p.get("raw_image") or "").strip()
        raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
        if not raw_p.is_file():
            raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
        if not raw_p.is_file():
            raise ValueError(f"找不到第 {pno} 页原图：{raw_p}")

        im_rgb = np.asarray(Image.open(raw_p).convert("RGB"))
        gray = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        gmeta = p.get("geom_meta") or {}
        med_sp = float(gmeta.get("med_sp") or 10.0)
        ref_x0 = float(gmeta.get("ref_x0") or w * 0.14)
        ref_x1 = float(gmeta.get("ref_x1") or w * 0.92)

        bg_rgb = _estimate_local_paper_bg(im_rgb, med_sp)
        bg_gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY)
        ink = _compute_ink_mask(gray, bg_gray)

        active_staves = [
            st for st in (p.get("resolved_staves") or [])
            if isinstance(st, dict)
            and st.get("status") not in ("false_positive", "ossia_or_cue")
            and not st.get("coords_unknown")
            and st.get("y0") is not None
            and st.get("y1") is not None
        ]
        by_sys: dict[int, list[dict[str, Any]]] = {}
        for st in active_staves:
            by_sys.setdefault(int(st.get("system_idx", 1)), []).append(st)

        sys_meta_by_idx = {
            int(sy.get("system_idx", 1)): sy
            for sy in (p.get("systems") or [])
            if isinstance(sy, dict)
        }
        sorted_sys_ids = sorted(by_sys.keys())

        # Per-system local deskew & dewarp (pure OpenCV, 0 API calls) BEFORE barline voting & strip cropping
        sys_warp_meta: dict[int, dict[str, Any]] = {}
        rectified_file_name = ""
        grid_src_p = raw_p
        if rectify_systems and sorted_sys_ids:
            im_rgb, gray, by_sys, sys_warp_meta, page_rectified = _rectify_page_systems_for_step3(
                im_rgb, gray, by_sys, sorted_sys_ids, ref_x0, ref_x1, med_sp,
            )
            if page_rectified:
                bg_rgb = _estimate_local_paper_bg(im_rgb, med_sp)
                bg_gray = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY)
                ink = _compute_ink_mask(gray, bg_gray)
                rect_p = rect_dir / f"page_{pno:03d}.png"
                Image.fromarray(im_rgb).save(rect_p, format="PNG")
                rectified_file_name = rect_p.name
                grid_src_p = rect_p

        # Precompute system vertical envelopes AND pre-group units per system so inter-system neighbors
        # (e.g. bottom of System 1 vs top of System 2) are seamlessly aware of each other!
        sys_bounds: dict[int, tuple[float, float]] = {}
        sys_units_map: dict[int, list[dict[str, Any]]] = {}
        for sidx in sorted_sys_ids:
            sts = sorted(by_sys[sidx], key=lambda s: float(s["y0"]))
            sys_bounds[sidx] = (
                min(float(s["y0"]) for s in sts),
                max(float(s["y1"]) for s in sts),
            )
            sys_units_map[sidx] = _group_system_staves_into_units(
                sts, grand_tids, grand_insts, grand_player_sigs,
                score_mode=score_mode, uses_key_signatures=uses_ks,
                enable_band_extension=enable_band_extension,
            )

        page_systems_out: list[dict[str, Any]] = []
        page_units_out: list[dict[str, Any]] = []
        unit_counter = 0
        page_m_start = global_m_cursor

        for pos_s, sidx in enumerate(sorted_sys_ids):
            sys_sts = sorted(by_sys[sidx], key=lambda s: float(s["y0"]))
            sy_meta = sys_meta_by_idx.get(sidx) or {}
            exp_mc = sy_meta.get("measure_count")
            s_x0s = [float(s.get("x0") or ref_x0) for s in sys_sts]
            s_x1s = [float(s.get("x1") or ref_x1) for s in sys_sts]
            s_ref_x0 = float(min(s_x0s)) if s_x0s else float(ref_x0)
            s_ref_x1 = float(max(s_x1s)) if s_x1s else float(ref_x1)
            # Guard against a system whose staves were horizontally truncated mid-line while page ref_x1 extends further
            if pos_s < len(sorted_sys_ids) - 1 and s_ref_x1 < float(ref_x1) - 6.0 * med_sp:
                s_ref_x1 = float(ref_x1)
            # On dual-size systems (e.g. small Violin/Cello cue staves sp~6.8px + Piano sp~12.2px),
            # use the main-size staff spacing (upper cluster / p75) so header guards & min bar widths stay calibrated!
            s_sps = sorted(float(s.get("sp") or med_sp) for s in sys_sts)
            s_sp = float(np.percentile(s_sps, 75)) if len(s_sps) >= 3 else float(np.median(s_sps))

            grand_pairs: list[tuple[float, float]] = []
            for gu in (sys_units_map.get(sidx) or []):
                if gu.get("is_grand") and len(gu.get("staves") or []) >= 2:
                    g_sts = sorted(gu["staves"], key=lambda s: float(s["y0"]))
                    for gi in range(len(g_sts) - 1):
                        grand_pairs.append((float(g_sts[gi]["y1"]), float(g_sts[gi + 1]["y0"])))

            grid = _detect_system_measure_grid(
                ink, sys_sts, s_ref_x0, s_ref_x1, s_sp,
                expected_measures=exp_mc,
                grand_staff_pairs=grand_pairs, gray_source=gray,
            )
            auto_bar_xs = list(grid["barline_xs"])
            p_bov = barline_ov_map.get(f"p{pno:03d}") or {}
            s_bov_xs = (p_bov.get("systems") or {}).get(str(sidx))
            barline_user_edited = False
            if isinstance(s_bov_xs, list) and len(s_bov_xs) >= 2:
                clean_xs = _sanitize_barline_xs(s_bov_xs, w)
                if len(clean_xs) >= 2:
                    grid["barline_xs"] = clean_xs
                    grid["measure_boxes"] = [[clean_xs[i], clean_xs[i + 1]] for i in range(len(clean_xs) - 1)]
                    grid["x_left"] = clean_xs[0]
                    grid["x_right"] = clean_xs[-1]
                    grid["warning"] = ""
                    grid["confidence"] = "user_override"
                    barline_user_edited = True

            n_bars = len(grid["measure_boxes"])
            sys_gm_start = global_m_cursor
            sys_gm_end = global_m_cursor + n_bars - 1
            global_m_cursor = sys_gm_end + 1

            sys_suspect_reasons = _assess_system_barline_suspect(
                sidx, grid["measure_boxes"], s_sp, str(grid.get("warning") or ""), user_edited=barline_user_edited,
            )
            if grid.get("warning"):
                grid_warnings.append(f"P{pno} S{sidx}: {grid['warning']}")

            prev_sys_y1 = sys_bounds[sorted_sys_ids[pos_s - 1]][1] if pos_s > 0 else None
            next_sys_y0 = sys_bounds[sorted_sys_ids[pos_s + 1]][0] if pos_s + 1 < len(sorted_sys_ids) else None
            prev_sys_last_u = (sys_units_map[sorted_sys_ids[pos_s - 1]][-1] if pos_s > 0 and sys_units_map[sorted_sys_ids[pos_s - 1]] else None)
            next_sys_first_u = (sys_units_map[sorted_sys_ids[pos_s + 1]][0] if pos_s + 1 < len(sorted_sys_ids) and sys_units_map[sorted_sys_ids[pos_s + 1]] else None)

            units = sys_units_map[sidx]

            for u_pos, u in enumerate(units):
                unit_counter += 1
                u["unit_idx"] = unit_counter
                if u_pos > 0:
                    prev_u = units[u_pos - 1]
                    prev_same = True
                else:
                    prev_u = prev_sys_last_u
                    prev_same = False
                if u_pos + 1 < len(units):
                    next_u = units[u_pos + 1]
                    next_same = True
                else:
                    next_u = next_sys_first_u
                    next_same = False

                clean_p = clean_dir / f"p{pno:03d}_u{unit_counter:02d}_clean.png"
                ghost_p = ghost_dir / f"p{pno:03d}_u{unit_counter:02d}_ghost.png"
                u_key = f"p{pno:03d}_u{unit_counter:02d}"
                u_y0_f = float(u["y0"])
                u_y1_f = float(u["y1"])
                matched_ok, matched_ov = _match_unit_override(pno, unit_counter, sidx, u_y0_f, u_y1_f)
                if matched_ok is not None and isinstance(matched_ov, dict):
                    used_override_keys.add(matched_ok)
                    updated_ov = dict(matched_ov)
                    updated_ov["page_no"] = int(pno)
                    updated_ov["unit_idx"] = int(unit_counter)
                    updated_ov["system_idx"] = int(sidx)
                    updated_ov["y0"] = round(u_y0_f, 1)
                    updated_ov["y1"] = round(u_y1_f, 1)
                    updated_ov["staff_ids"] = list(u["staff_ids"])
                    remapped_overrides_map[u_key] = updated_ov
                    if matched_ok != u_key:
                        overrides_remapped = True
                else:
                    matched_ov = None

                crop_res = _crop_unit_dual_images(
                    im_rgb, gray, bg_rgb, ink, u, prev_u, next_u,
                    prev_sys_y1, next_sys_y0, grid, sys_gm_start,
                    clean_dst=clean_p, ghost_dst=ghost_p, windows_dir=windows_dir,
                    roi_dir=roi_dir, masks_dir=masks_dir, doubts_dir=doubts_dir,
                    page_no=pno, unit_idx=unit_counter,
                    window_bars=window_bars, window_overlap=window_overlap,
                    prev_is_same_sys=prev_same, next_is_same_sys=next_same,
                    saved_override=matched_ov,
                    enable_band_extension=enable_band_extension,
                )
                total_units += 1
                if u["is_grand"]:
                    total_grand_units += 1
                total_windows += len(crop_res["windows"])
                if crop_res.get("user_edited"):
                    user_edited_count += 1
                elif crop_res.get("doubts"):
                    doubt_unit_count += 1

                page_units_out.append({
                    "unit_idx": unit_counter,
                    "system_idx": sidx,
                    "unit_kind": u["unit_kind"],
                    "is_grand": u["is_grand"],
                    "is_tab_pair": bool(u.get("is_tab_pair")),
                    "tab_lines": u.get("tab_lines"),
                    "is_split_divisi": u["is_split_divisi"],
                    "staff_ids": u["staff_ids"],
                    "label_zh": u["label_zh"],
                    "canonical_instrument": u["canonical_instrument"],
                    "players": u["players"],
                    "track_ids": u["track_ids"],
                    "all_rest": u["all_rest"],
                    "staff_types": u["staff_types"],
                    "staff_type": u["staff_type"],
                    "is_unpitched": u["is_unpitched"],
                    "y0": round(float(u["y0"]), 1),
                    "y1": round(float(u["y1"]), 1),
                    "sp": round(float(u["sp"]), 2),
                    "global_m_start": sys_gm_start,
                    "global_m_end": sys_gm_end,
                    **crop_res,
                })

            page_systems_out.append({
                "system_idx": sidx,
                "y0": round(sys_bounds[sidx][0], 1),
                "y1": round(sys_bounds[sidx][1], 1),
                "sp": round(s_sp, 2),
                "global_m_start": sys_gm_start,
                "global_m_end": sys_gm_end,
                "measure_count": n_bars,
                "expected_measure_count": grid["expected_count"],
                "detected_measure_count": grid["detected_count"],
                "confidence": grid["confidence"],
                "warning": grid["warning"],
                "barline_xs": grid["barline_xs"],
                "auto_barline_xs": auto_bar_xs,
                "recovered_barline_xs": grid.get("recovered_barline_xs", []),
                "possible_barline_xs": grid.get("possible_barline_xs", []),
                "measure_boxes": grid["measure_boxes"],
                "barline_user_edited": barline_user_edited,
                "barline_suspect": bool(sys_suspect_reasons),
                "barline_suspect_reasons": sys_suspect_reasons,
                "geometry_rectification": sys_warp_meta.get(sidx) or {"applied": False},
                "time_signatures": sy_meta.get("time_signatures") or [],
                "concert_key_fifths": sy_meta.get("concert_key_fifths") or [],
            })

        # Page-level cross-system barline suspect verification: catches systems where >=50% of bars were
        # double-merged (biasing that system's own median width), 1-2 bar unsplit systems, or truncated right edges!
        page_non_hdr_ws: list[float] = []
        page_r_xs: list[float] = []
        for sy_p in page_systems_out:
            mbs_p = sy_p.get("measure_boxes") or []
            if len(mbs_p) >= 2:
                page_r_xs.append(float(mbs_p[-1][1]))
                for bi_p in range(1, len(mbs_p)):
                    page_non_hdr_ws.append(float(mbs_p[bi_p][1] - mbs_p[bi_p][0]))
            elif len(mbs_p) == 1:
                page_r_xs.append(float(mbs_p[0][1]))
        page_med_bar_w = float(np.median(page_non_hdr_ws)) if len(page_non_hdr_ws) >= 4 else None
        page_ref_x1_grid = float(np.percentile(page_r_xs, 75)) if len(page_r_xs) >= 2 else float(ref_x1)
        for sy_pos, sy_p in enumerate(page_systems_out):
            if sy_p.get("barline_user_edited"):
                continue
            rs_pg = _assess_system_barline_suspect(
                int(sy_p["system_idx"]),
                sy_p.get("measure_boxes") or [],
                float(sy_p.get("sp") or med_sp),
                str(sy_p.get("warning") or ""),
                user_edited=False,
                page_med_bar_w=page_med_bar_w,
                page_ref_x1=page_ref_x1_grid,
                is_last_system_on_page=(sy_pos == len(page_systems_out) - 1),
            )
            sy_p["barline_suspect_reasons"] = rs_pg
            sy_p["barline_suspect"] = bool(rs_pg)

        grid_jpg = grid_dir / f"page_{pno:03d}_grid.jpg"
        _render_page_grid_overlay(grid_src_p, pno, page_systems_out, page_units_out, grid_jpg)

        p_bl_reasons = [r for sy in page_systems_out for r in (sy.get("barline_suspect_reasons") or [])]
        page_rec = {
            "page_no": pno,
            "printed_page_number": p.get("printed_page_number"),
            "width": w,
            "height": h,
            "global_m_start": page_m_start,
            "global_m_end": global_m_cursor - 1,
            "raw_file": raw_p.name,
            "rectified_file": rectified_file_name,
            "grid_image": str(grid_jpg),
            "grid_file": grid_jpg.name,
            "barline_suspect": bool(p_bl_reasons),
            "barline_suspect_reasons": p_bl_reasons,
            "barline_user_edited": any(bool(sy.get("barline_user_edited")) for sy in page_systems_out),
            "systems": page_systems_out,
            "units": page_units_out,
        }
        sym_stats = _reconcile_page_adjacent_symmetry(
            page_rec,
            crops_root,
            remapped_overrides_map,
            window_bars=window_bars,
            window_overlap=window_overlap,
            update_auto_mask=True,
            allow_escalate_to_ambiguous=True,
        )
        page_rec["symmetry_stats"] = sym_stats
        pages_out.append(page_rec)

    sym_total = sum(
        int((p.get("symmetry_stats") or {}).get("fixed_dups", 0))
        + int((p.get("symmetry_stats") or {}).get("fixed_drops", 0))
        + int((p.get("symmetry_stats") or {}).get("dedup_amb", 0))
        for p in pages_out
    )

    import os as _os
    import uuid as _uuid

    # Keep overrides for untouched pages (if partial run) + physically verified/remapped overrides for active pages
    active_pno_set = {int(p.get("page_no", 0)) for p in pages_out}
    final_overrides_map: dict[str, Any] = {}
    for ok, ov in overrides_map.items():
        if not isinstance(ov, dict):
            continue
        ov_pno = ov.get("page_no")
        try:
            ov_pno_i = int(ov_pno) if ov_pno is not None else int(str(ok)[1:4])
        except Exception:
            ov_pno_i = -1
        if ov_pno_i not in active_pno_set:
            final_overrides_map[ok] = ov
    final_overrides_map.update(remapped_overrides_map)
    if overrides_remapped or len(final_overrides_map) != len(overrides_map):
        from app.step4_omr.schema import atomic_write_json as _atomic_write_json

        ov_p = out_dir / "step3_overrides.json"
        _atomic_write_json(ov_p, final_overrides_map)

    rectified_systems_total = sum(
        1
        for p_rec in pages_out
        for sy_rec in (p_rec.get("systems") or [])
        if (sy_rec.get("geometry_rectification") or {}).get("applied")
    )
    layout_doc: dict[str, Any] = {
        "schema_version": "step3_v1",
        "layout_run_id": _uuid.uuid4().hex[:16],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_roster_revision": int(roster.get("revision") or 1),
        "elapsed_sec": round(time.time() - t0, 2),
        "title": str(meta.get("title") or ""),
        "score_mode": score_mode,
        "uses_key_signatures": uses_ks,
        "band_extension": bool(enable_band_extension),
        "contemporary_extension": bool(enable_contemporary_extension),
        "window_bars": window_bars,
        "window_overlap": window_overlap,
        "total_pages": len(pages_out),
        "total_measures": global_m_cursor - 1,
        "total_units": total_units,
        "total_grand_units": total_grand_units,
        "total_windows": total_windows,
        "doubt_unit_count": doubt_unit_count,
        "critical_doubt_count": 0,
        "minor_doubt_count": 0,
        "ai_resolved_count": 0,
        "user_edited_count": user_edited_count,
        "symmetry_fixed_count": sym_total,
        "rectified_systems_count": rectified_systems_total,
        "skipped_missing_coords_warnings": [w for w in grid_warnings if "缺少像素坐标" in w],
        "grid_warnings": grid_warnings,
        "pages": pages_out,
    }
    _recompute_step3_layout_counts(layout_doc)
    from app.step4_omr.schema import atomic_write_json as _atomic_write_json

    lay_p = out_dir / "step3_page_layout.json"
    _atomic_write_json(lay_p, layout_doc)
    return layout_doc


def load_step3_overrides(out_dir: Path) -> dict[str, Any]:
    ov_path = out_dir / "step3_overrides.json"
    if not ov_path.is_file():
        return {}
    try:
        data = json.loads(ov_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_step3_barline_overrides(out_dir: Path) -> dict[str, Any]:
    ov_path = out_dir / "step3_barline_overrides.json"
    if not ov_path.is_file():
        return {}
    try:
        data = json.loads(ov_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _sanitize_barline_xs(xs_raw: list[Any], page_w: int) -> list[float]:
    """Sort, clamp to [0, page_w - 1], and deduplicate barline X positions within 8px."""
    vals: list[float] = []
    for v in xs_raw:
        try:
            fv = max(0.0, min(float(max(1, page_w - 1)), float(v)))
            vals.append(round(fv, 1))
        except (TypeError, ValueError):
            continue
    vals.sort()
    out: list[float] = []
    for x in vals:
        if not out or (x - out[-1]) >= 8.0:
            out.append(x)
    return out


def _assess_system_barline_suspect(
    sidx: int,
    measure_boxes: list[list[float]],
    sp: float,
    warning: str,
    *,
    user_edited: bool = False,
    page_med_bar_w: float | None = None,
    page_ref_x1: float | None = None,
    is_last_system_on_page: bool = False,
) -> list[str]:
    """Flag systems with likely false-positive or missed barlines for the Suspect Pages sub-view."""
    if user_edited:
        return []
    reasons: list[str] = []
    if warning:
        reasons.append(f"S{sidx}: {warning}")
    n = len(measure_boxes)
    if n >= 1:
        widths = [float(b[1] - b[0]) for b in measure_boxes]
        if n == 1:
            eff_w0 = max(0.0, widths[0] - 6.5 * sp)
            if (
                (page_med_bar_w and page_med_bar_w > 1.0 and eff_w0 > page_med_bar_w * 1.95)
                or eff_w0 > max(520.0, 52.0 * sp)
            ):
                reasons.append(f"S{sidx} 第1小节异常偏宽（疑似漏检小节线）")
        else:
            # Exclude bar 0 (which includes clef + key-sig header) when computing typical measure width
            ref_ws = widths[1:] if n >= 3 else [widths[1]]
            med_w = float(np.median(ref_ws)) if ref_ws else float(np.median(widths))
            eff_med_w = min(med_w, float(page_med_bar_w)) if (page_med_bar_w and page_med_bar_w > 1.0) else med_w
            if eff_med_w > 1.0:
                narrow_bars = [
                    i + 1 for i in range(1, n)
                    if widths[i] < eff_med_w * 0.48 and widths[i] < max(70.0, sp * 8.5)
                ]
                if narrow_bars:
                    b_str = "、".join(f"第{b}小节" for b in narrow_bars[:3])
                    reasons.append(f"S{sidx} {b_str}异常偏窄（疑似多检小节线）")
                wide_thresh = 1.85 if (page_med_bar_w and page_med_bar_w > 1.0) else 1.95
                wide_bars = []
                for i in range(n):
                    eff_w = max(0.0, widths[i] - 6.5 * sp) if i == 0 else widths[i]
                    if (
                        ((n >= 3 or (page_med_bar_w and page_med_bar_w > 1.0)) and eff_w > eff_med_w * wide_thresh)
                        or (n == 2 and eff_w > max(480.0, 46.0 * sp))
                    ):
                        wide_bars.append(i + 1)
                if wide_bars:
                    b_str = "、".join(f"第{b}小节" for b in wide_bars[:3])
                    reasons.append(f"S{sidx} {b_str}异常偏宽（疑似漏检小节线）")
        if (
            page_ref_x1 is not None
            and not is_last_system_on_page
            and float(measure_boxes[-1][1]) < float(page_ref_x1) - max(120.0, 10.0 * sp)
        ):
            reasons.append(f"S{sidx} 右边界疑似截断（未覆盖至系统末尾）")
    return reasons


def _recompute_step3_layout_counts(layout_doc: dict[str, Any]) -> None:
    doubt_units = 0
    crit_units = 0
    minor_units = 0
    ai_resolved = 0
    edited_cnt = 0
    total_wins = 0
    bl_suspect_pages = 0
    bl_edited_pages = 0
    grid_warnings: list[str] = []
    max_m = 0
    for p in (layout_doc.get("pages") or []):
        pno = int(p.get("page_no", 0))
        p_reasons: list[str] = []
        p_bl_edited = False
        for sy in (p.get("systems") or []):
            max_m = max(max_m, int(sy.get("global_m_end") or 0))
            if sy.get("barline_user_edited"):
                p_bl_edited = True
            if sy.get("warning") and not sy.get("barline_user_edited"):
                grid_warnings.append(f"P{pno} S{sy.get('system_idx')}: {sy.get('warning')}")
            sr = sy.get("barline_suspect_reasons")
            if sr is None:
                sr = _assess_system_barline_suspect(
                    int(sy.get("system_idx") or 1),
                    sy.get("measure_boxes") or [],
                    float(sy.get("sp") or 10.0),
                    str(sy.get("warning") or ""),
                    user_edited=bool(sy.get("barline_user_edited")),
                )
                sy["barline_suspect_reasons"] = sr
                sy["barline_suspect"] = bool(sr)
            if not (sy.get("barline_user_edited") or p.get("barline_skipped")):
                p_reasons.extend(sr)
        p["barline_suspect_reasons"] = [] if p.get("barline_skipped") else p_reasons
        p["barline_suspect"] = False if p.get("barline_skipped") else bool(p_reasons)
        p["barline_user_edited"] = p_bl_edited
        if p["barline_suspect"]:
            bl_suspect_pages += 1
        if p_bl_edited:
            bl_edited_pages += 1

        for u in (p.get("units") or []):
            total_wins += len(u.get("windows") or [])
            if u.get("user_edited"):
                edited_cnt += 1
                continue
            doubts = u.get("doubts") or []
            for d in doubts:
                if d.get("ai_status") in ("keep", "erase"):
                    ai_resolved += 1
            unresolved = [d for d in doubts if d.get("ai_status") not in ("keep", "erase")]
            if unresolved:
                doubt_units += 1
                if any((d.get("severity") == "critical" or d.get("ai_status") == "uncertain") for d in unresolved):
                    crit_units += 1
                else:
                    minor_units += 1
    layout_doc["doubt_unit_count"] = doubt_units
    layout_doc["critical_doubt_count"] = crit_units
    layout_doc["minor_doubt_count"] = minor_units
    layout_doc["ai_resolved_count"] = ai_resolved
    layout_doc["user_edited_count"] = edited_cnt
    layout_doc["total_windows"] = total_wins
    layout_doc["barline_suspect_page_count"] = bl_suspect_pages
    layout_doc["barline_edited_page_count"] = bl_edited_pages
    skip_cw = [str(x) for x in (layout_doc.get("skipped_missing_coords_warnings") or []) if x]
    layout_doc["grid_warnings"] = skip_cw + grid_warnings
    if max_m > 0:
        layout_doc["total_measures"] = max_m


def apply_step3_barline_override(
    out_dir: Path,
    page_no: int,
    *,
    systems_xs: dict[str, list[float]] | None = None,
    reset: bool = False,
    source: str = "user",
) -> dict[str, Any]:
    """Persist user manual barline edits (add / delete / drag) for ONE page, cascade global
    measure numbers across all subsequent pages, and fast-re-render affected grids & windows."""
    layout_path = out_dir / "step3_page_layout.json"
    if not layout_path.is_file():
        raise ValueError("尚未生成第 3 步切片数据，请先运行第 3 步")
    layout_doc = json.loads(layout_path.read_text(encoding="utf-8"))
    pages = layout_doc.get("pages") or []
    target_page = next((p for p in pages if int(p.get("page_no", 0)) == int(page_no)), None)
    if target_page is None:
        raise ValueError(f"找不到第 {page_no} 页小节网格数据")

    page_w = int(target_page.get("width") or 2000)
    barline_ov_map = load_step3_barline_overrides(out_dir)
    p_key = f"p{int(page_no):03d}"

    if reset:
        barline_ov_map.pop(p_key, None)
        for sy in (target_page.get("systems") or []):
            auto_xs = sy.get("auto_barline_xs") or sy.get("barline_xs") or []
            clean_xs = _sanitize_barline_xs(auto_xs, page_w)
            if len(clean_xs) >= 2:
                sy["barline_xs"] = clean_xs
                sy["measure_boxes"] = [[clean_xs[i], clean_xs[i + 1]] for i in range(len(clean_xs) - 1)]
                sy["measure_count"] = len(sy["measure_boxes"])
            sy["barline_user_edited"] = False
            sy["confidence"] = "high" if not sy.get("warning") else "estimated_fill"
            sr = _assess_system_barline_suspect(
                int(sy.get("system_idx") or 1),
                sy.get("measure_boxes") or [],
                float(sy.get("sp") or 10.0),
                str(sy.get("warning") or ""),
                user_edited=False,
            )
            sy["barline_suspect_reasons"] = sr
            sy["barline_suspect"] = bool(sr)
    else:
        saved_sys: dict[str, list[float]] = {}
        in_map = systems_xs if isinstance(systems_xs, dict) else {}
        page_gray_ai: np.ndarray | None = None
        if source == "ai":
            raw_p = _resolve_step3_page_image_path(out_dir, target_page, int(page_no))
            if raw_p.is_file():
                try:
                    page_gray_ai = np.asarray(Image.open(raw_p).convert("L"), dtype=np.uint8)
                except Exception:
                    page_gray_ai = None

        def _snap_ai_barline_xs(xs_in: list[float], sy_obj: dict[str, Any], snap_r: int = 45) -> list[float]:
            if page_gray_ai is None or len(xs_in) < 3:
                return xs_in
            ph_img, pw_img = page_gray_ai.shape[:2]
            sy0 = max(0, int(round(float(sy_obj.get("y0") or 0.0))))
            sy1 = min(ph_img, int(round(float(sy_obj.get("y1") or 0.0))))
            if sy1 <= sy0 + 20:
                return xs_in
            band = (page_gray_ai[sy0:sy1, :] < 185).astype(np.uint8)
            out_xs = list(xs_in)
            for idx_b in range(1, len(out_xs) - 1):
                cx0 = int(round(out_xs[idx_b]))
                lo = max(int(round(out_xs[idx_b - 1])) + 12, cx0 - snap_r, 1)
                hi = min(int(round(out_xs[idx_b + 1])) - 12, cx0 + snap_r, pw_img - 2)
                if hi <= lo:
                    continue
                # 3px horizontal max bridges 1px scan skew across tall grand-staff barlines
                win = band[:, lo - 1 : hi + 2]
                col_hit = np.maximum(np.maximum(win[:, :-2], win[:, 1:-1]), win[:, 2:])
                ratios = col_hit.mean(axis=0)
                best_off = int(np.argmax(ratios - 0.004 * np.abs(np.arange(lo, hi + 1) - cx0)))
                if float(ratios[best_off]) >= 0.55:
                    out_xs[idx_b] = float(lo + best_off)
            return out_xs

        for sy in (target_page.get("systems") or []):
            sidx_str = str(sy.get("system_idx"))
            if "auto_barline_xs" not in sy:
                sy["auto_barline_xs"] = list(sy.get("barline_xs") or [])
            if sidx_str in in_map and isinstance(in_map[sidx_str], list):
                clean_xs = _sanitize_barline_xs(in_map[sidx_str], page_w)
                if source == "ai":
                    clean_xs = _sanitize_barline_xs(_snap_ai_barline_xs(clean_xs, sy), page_w)
                if len(clean_xs) < 2:
                    raise ValueError(f"系统 S{sidx_str} 至少需要保留左右边界 2 条小节线")
                sy["barline_xs"] = clean_xs
                sy["measure_boxes"] = [[clean_xs[i], clean_xs[i + 1]] for i in range(len(clean_xs) - 1)]
                sy["measure_count"] = len(sy["measure_boxes"])
                if source == "ai":
                    sy["barline_ai_edited"] = True
                    sy["confidence"] = "ai_override"
                else:
                    sy["barline_user_edited"] = True
                    sy["confidence"] = "user_override"
                sy["barline_suspect"] = False
                sy["barline_suspect_reasons"] = []
                sy["warning"] = ""
                saved_sys[sidx_str] = clean_xs
            elif sy.get("barline_user_edited") or sy.get("barline_ai_edited"):
                saved_sys[sidx_str] = list(sy.get("barline_xs") or [])
        if saved_sys:
            barline_ov_map[p_key] = {
                "page_no": int(page_no),
                "systems": saved_sys,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

    (out_dir / "step3_barline_overrides.json").write_text(
        json.dumps(barline_ov_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Cascade global measure numbers cleanly across ALL pages and collect pages needing visual refresh
    gm_cursor = 1
    pages_to_refresh_grid: list[dict[str, Any]] = []
    pages_to_refresh_units: list[dict[str, Any]] = []
    for p in pages:
        pno_cur = int(p.get("page_no", 0))
        old_p_start = int(p.get("global_m_start") or 0)
        old_p_end = int(p.get("global_m_end") or 0)
        p_start = gm_cursor
        sys_by_idx: dict[int, dict[str, Any]] = {}
        for sy in (p.get("systems") or []):
            n_b = len(sy.get("measure_boxes") or [])
            sy["measure_count"] = n_b
            sy["global_m_start"] = gm_cursor
            sy["global_m_end"] = gm_cursor + n_b - 1
            gm_cursor += n_b
            sys_by_idx[int(sy.get("system_idx", 1))] = sy
        p["global_m_start"] = p_start
        p["global_m_end"] = gm_cursor - 1
        for u in (p.get("units") or []):
            sy_u = sys_by_idx.get(int(u.get("system_idx", 1)))
            if sy_u is not None:
                u["global_m_start"] = int(sy_u["global_m_start"])
                u["global_m_end"] = int(sy_u["global_m_end"])
                roi_bx = u.get("roi_bbox_px") or [0, 0, 0, 0]
                wx0_u = int(roi_bx[0])
                u["bar_xs_roi"] = [int(round(float(bx) - wx0_u)) for bx in (sy_u.get("barline_xs") or [])]
        shifted = (p_start != old_p_start) or ((gm_cursor - 1) != old_p_end)
        if pno_cur == int(page_no) or shifted:
            pages_to_refresh_grid.append(p)
            pages_to_refresh_units.append(p)

    crops_root = out_dir / "step3_crops"
    grid_dir = crops_root / "pages_grid"
    windows_dir = crops_root / "windows"
    overrides_map = load_step3_overrides(out_dir)

    # Re-render grid preview JPGs for target page & shifted pages
    for p in pages_to_refresh_grid:
        pno_cur = int(p.get("page_no", 0))
        raw_p = _resolve_step3_page_image_path(out_dir, p, pno_cur)
        if raw_p.is_file():
            grid_jpg = grid_dir / str(p.get("grid_file") or f"page_{pno_cur:03d}_grid.jpg")
            _render_page_grid_overlay(raw_p, pno_cur, p.get("systems") or [], p.get("units") or [], grid_jpg)

    # Fast re-render unit Ghost + Windows from cached ROI/BG/Mask (keeps all user brush & AI edits intact!)
    for p in pages_to_refresh_units:
        pno_cur = int(p.get("page_no", 0))
        sys_by_idx = {int(sy.get("system_idx", 1)): sy for sy in (p.get("systems") or [])}
        for u in (p.get("units") or []):
            uid = int(u.get("unit_idx", 0))
            u_key = f"p{pno_cur:03d}_u{uid:02d}"
            roi_p = crops_root / "roi" / str(u.get("roi_file") or "")
            bg_p = crops_root / "roi" / str(u.get("bg_file") or "")
            mask_p = crops_root / "masks" / str(u.get("mask_file") or "")
            if not (roi_p.is_file() and bg_p.is_file() and mask_p.is_file()):
                continue
            sy_u = sys_by_idx.get(int(u.get("system_idx", 1))) or {}
            mboxes = sy_u.get("measure_boxes") or []
            bar_xs = sy_u.get("barline_xs") or []
            x_left_grid = float(bar_xs[0]) if bar_xs else 0.0
            roi_rgb = np.asarray(Image.open(roi_p).convert("RGB"))
            roi_bg = np.asarray(Image.open(bg_p).convert("RGB"))
            active_om = np.asarray(Image.open(mask_p).convert("L"))
            rh, rw = active_om.shape
            roi_bbox = u.get("roi_bbox_px") or [0, 0, rw, rh]
            own_band = u.get("own_band_roi") or [0, rh - 1]
            saved_u_ov = overrides_map.get(u_key) or {}
            rendered = _render_unit_outputs(
                roi_rgb,
                roi_bg,
                active_om,
                win_x0=int(roi_bbox[0]),
                win_y0=int(roi_bbox[1]),
                own_a=int(own_band[0]),
                own_b=int(own_band[1]),
                up_b=u.get("up_b_roi"),
                dn_a=u.get("dn_a_roi"),
                sp=float(u.get("sp") or 10.0),
                x_left_grid=x_left_grid,
                measure_boxes=mboxes,
                global_m_start=int(u.get("global_m_start", 1)),
                page_no=pno_cur,
                unit_idx=uid,
                staff_ids=list(u.get("staff_ids") or []),
                label_zh=str(u.get("label_zh") or ""),
                clean_dst=crops_root / "clean" / str(u.get("clean_file") or f"{u_key}_clean.png"),
                ghost_dst=crops_root / "ghost" / str(u.get("ghost_file") or f"{u_key}_ghost.png"),
                windows_dir=windows_dir,
                window_bars=int(layout_doc.get("window_bars") or 3),
                window_overlap=int(layout_doc.get("window_overlap") if layout_doc.get("window_overlap") is not None else 1),
                custom_c_top=saved_u_ov.get("c_top"),
                custom_c_bot=saved_u_ov.get("c_bot"),
                up_a=u.get("up_a_roi"),
                dn_b=u.get("dn_b_roi"),
                prev_is_same_sys=bool(u.get("prev_is_same_sys", True)),
                next_is_same_sys=bool(u.get("next_is_same_sys", True)),
                prev_all_rest=bool(u.get("prev_all_rest", False)),
                next_all_rest=bool(u.get("next_all_rest", False)),
                inline_changes=u.get("inline_changes") or [],
            )
            u.update(rendered)

    _recompute_step3_layout_counts(layout_doc)
    layout_path.write_text(
        json.dumps(layout_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "page": target_page,
        "layout": layout_doc,
        "barline_overrides": barline_ov_map,
    }


def apply_step3_unit_override(
    out_dir: Path,
    page_no: int,
    unit_idx: int,
    *,
    c_top: int | None = None,
    c_bot: int | None = None,
    ops: list[dict[str, Any]] | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Apply (or reset) user manual brush/rect & top/bottom window-edge overrides for ONE unit,
    re-rendering Clean + Ghost + overlapping Measure Windows in < 0.15s without touching other units."""
    layout_path = out_dir / "step3_page_layout.json"
    if not layout_path.is_file():
        raise ValueError("尚未生成第 3 步切片数据，请先运行第 3 步")
    layout_doc = json.loads(layout_path.read_text(encoding="utf-8"))

    target_page = None
    target_unit = None
    for p in (layout_doc.get("pages") or []):
        if int(p.get("page_no", 0)) == int(page_no):
            target_page = p
            for u in (p.get("units") or []):
                if int(u.get("unit_idx", 0)) == int(unit_idx):
                    target_unit = u
                    break
            break
    if target_page is None or target_unit is None:
        raise ValueError(f"找不到第 {page_no} 页 U{unit_idx} 裁切单元")

    crops_root = out_dir / "step3_crops"
    roi_p = crops_root / "roi" / str(target_unit.get("roi_file") or "")
    bg_p = crops_root / "roi" / str(target_unit.get("bg_file") or "")
    auto_mask_p = crops_root / "masks" / str(target_unit.get("auto_mask_file") or "")
    mask_p = crops_root / "masks" / str(target_unit.get("mask_file") or "")
    if not (roi_p.is_file() and bg_p.is_file() and auto_mask_p.is_file()):
        raise ValueError("该切片缺少底层编辑缓存文件，请先点击「重新生成切片」后再进入人工微调")

    roi_rgb = np.asarray(Image.open(roi_p).convert("RGB"))
    roi_bg = np.asarray(Image.open(bg_p).convert("RGB"))
    auto_om = np.asarray(Image.open(auto_mask_p).convert("L"))
    rh, rw = auto_om.shape

    ai_delta_name = str(target_unit.get("ai_delta_file") or f"p{int(page_no):03d}_u{int(unit_idx):02d}_ai_delta.png")
    ai_delta_p = crops_root / "masks" / ai_delta_name

    overrides_map = load_step3_overrides(out_dir)
    u_key = f"p{int(page_no):03d}_u{int(unit_idx):02d}"

    base_om = auto_om.copy()
    ai_delta_arr: np.ndarray | None = None
    if reset:
        overrides_map.pop(u_key, None)
        if ai_delta_p.is_file():
            try:
                ai_delta_p.unlink()
            except Exception:
                pass
        active_om = auto_om.copy()
        custom_top = None
        custom_bot = None
        user_edited = False
        ops_count = 0
        saved_ov = None
    else:
        if ai_delta_p.is_file():
            try:
                ad = np.asarray(Image.open(ai_delta_p).convert("L"))
                if ad.shape == base_om.shape:
                    ai_delta_arr = ad
                    base_om[(ad == 1) & (base_om > 0)] = 1
                    base_om[(ad == 2) & (base_om > 0)] = 2
            except Exception:
                pass
        clean_ops = [op for op in (ops or []) if isinstance(op, dict)]
        active_om = _apply_override_ops(base_om, clean_ops)
        # Settle any remaining unresolved yellow pixels (`om == 3`) when the user explicitly clicks Save,
        # so 0-change confirmations also cleanly dismiss pending doubt cards instead of looping forever.
        if (active_om == 3).any():
            own_band_tmp = target_unit.get("own_band_roi") or [0, rh - 1]
            oa_s, ob_s = int(own_band_tmp[0]), int(own_band_tmp[1])
            ub_s = target_unit.get("up_b_roi")
            da_s = target_unit.get("dn_a_roi")
            ys_3, xs_3 = np.where(active_om == 3)
            for y3, x3 in zip(ys_3.tolist(), xs_3.tolist()):
                if y3 < oa_s and ub_s is not None and oa_s > int(ub_s):
                    active_om[y3, x3] = 1 if (y3 - int(ub_s)) >= 0.5 * (oa_s - int(ub_s)) else 2
                elif y3 > ob_s and da_s is not None and int(da_s) > ob_s:
                    active_om[y3, x3] = 1 if (y3 - ob_s) <= 0.5 * (int(da_s) - ob_s) else 2
                else:
                    active_om[y3, x3] = 1
        custom_top = int(round(c_top)) if c_top is not None else None
        custom_bot = int(round(c_bot)) if c_bot is not None else None
        # Explicit Save always marks the unit user-verified even if 0 brush strokes were needed.
        user_edited = True
        ops_count = len(clean_ops)
        saved_ov = {
            "page_no": int(page_no),
            "unit_idx": int(unit_idx),
            "system_idx": int(target_unit.get("system_idx", 1)),
            "y0": round(float(target_unit.get("y0") or 0.0), 1),
            "y1": round(float(target_unit.get("y1") or 0.0), 1),
            "staff_ids": list(target_unit.get("staff_ids") or []),
            "roi_size": [int(rw), int(rh)],
            "c_top": custom_top,
            "c_bot": custom_bot,
            "ops": clean_ops,
            "user_touched": True,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        overrides_map[u_key] = saved_ov

    Image.fromarray(active_om, mode="L").save(mask_p, format="PNG", optimize=True)

    # Locate parent system's measure grid
    sys_idx = int(target_unit.get("system_idx", 1))
    sys_info = next((sy for sy in (target_page.get("systems") or []) if int(sy.get("system_idx", 0)) == sys_idx), {})
    mboxes = sys_info.get("measure_boxes") or []
    bar_xs = sys_info.get("barline_xs") or []
    x_left_grid = float(bar_xs[0]) if bar_xs else 0.0

    roi_bbox = target_unit.get("roi_bbox_px") or [0, 0, rw, rh]
    own_band = target_unit.get("own_band_roi") or [0, rh - 1]
    clean_dst = crops_root / "clean" / str(target_unit.get("clean_file") or f"{u_key}_clean.png")
    ghost_dst = crops_root / "ghost" / str(target_unit.get("ghost_file") or f"{u_key}_ghost.png")
    windows_dir = crops_root / "windows"

    rendered = _render_unit_outputs(
        roi_rgb,
        roi_bg,
        active_om,
        win_x0=int(roi_bbox[0]),
        win_y0=int(roi_bbox[1]),
        own_a=int(own_band[0]),
        own_b=int(own_band[1]),
        up_b=target_unit.get("up_b_roi"),
        dn_a=target_unit.get("dn_a_roi"),
        sp=float(target_unit.get("sp") or 10.0),
        x_left_grid=x_left_grid,
        measure_boxes=mboxes,
        global_m_start=int(target_unit.get("global_m_start", 1)),
        page_no=int(page_no),
        unit_idx=int(unit_idx),
        staff_ids=list(target_unit.get("staff_ids") or []),
        label_zh=str(target_unit.get("label_zh") or ""),
        clean_dst=clean_dst,
        ghost_dst=ghost_dst,
        windows_dir=windows_dir,
        window_bars=int(layout_doc.get("window_bars") or 3),
        window_overlap=int(layout_doc.get("window_overlap") if layout_doc.get("window_overlap") is not None else 1),
        custom_c_top=custom_top,
        custom_c_bot=custom_bot,
        up_a=target_unit.get("up_a_roi"),
        dn_b=target_unit.get("dn_b_roi"),
        prev_is_same_sys=bool(target_unit.get("prev_is_same_sys", True)),
        next_is_same_sys=bool(target_unit.get("next_is_same_sys", True)),
        prev_all_rest=bool(target_unit.get("prev_all_rest", False)),
        next_all_rest=bool(target_unit.get("next_all_rest", False)),
        inline_changes=target_unit.get("inline_changes") or [],
    )

    target_unit.update(rendered)
    target_unit["user_edited"] = user_edited
    if reset:
        target_unit["ai_edited"] = False
        for d in (target_unit.get("doubts") or []):
            d["ai_status"] = "pending"
            d["ai_confidence"] = ""
            d["ai_symbol_zh"] = ""
            d["ai_reason_zh"] = ""
    elif saved_ov is not None:
        saved_ov["user_touched"] = True
        overrides_map[u_key] = saved_ov
        for d in (target_unit.get("doubts") or []):
            if d.get("ai_status") not in ("keep", "erase"):
                b = d.get("bbox_roi") or []
                settled_status = "keep"
                if len(b) == 4:
                    bx0 = max(0, min(rw - 1, int(b[0])))
                    by0 = max(0, min(rh - 1, int(b[1])))
                    bx1 = max(bx0, min(rw - 1, int(b[2])))
                    by1 = max(by0, min(rh - 1, int(b[3])))
                    sub_m = active_om[by0 : by1 + 1, bx0 : bx1 + 1]
                    if int((sub_m == 2).sum()) > int((sub_m == 1).sum()):
                        settled_status = "erase"
                d["ai_status"] = settled_status
                d["ai_confidence"] = "high"
                if not d.get("ai_reason_zh"):
                    d["ai_reason_zh"] = "人工确认保存"
    target_unit["override_ops_count"] = ops_count
    _recompute_step3_layout_counts(layout_doc)

    (out_dir / "step3_overrides.json").write_text(
        json.dumps(overrides_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    layout_path.write_text(
        json.dumps(layout_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Silently distill human corridor corrections into built-in cross-run learning memory (never shown in UI)
    try:
        _record_user_crop_feedback(
            source_key=f"{out_dir.name}:{u_key}",
            target_unit=target_unit,
            pre_human_om=base_om,
            active_om=active_om,
            ai_delta_arr=ai_delta_arr,
            reset=reset,
        )
    except Exception:
        pass

    return {
        "unit": target_unit,
        "layout": layout_doc,
        "override": saved_ov,
    }


# ========= Built-in Silent Correction Memory (Internal Only, Never Exposed in UI) =========
_STEP3_MEMORY_PATH = Path(__file__).resolve().parent.parent / "outputs" / "step3_crop_memory.json"
_MEMORY_LOCK = threading.Lock()
_MAX_MEMORY_ENTRIES = 120

_INST_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("percussion", ("bass drum", "timpani", "drum", "cymbal", "tam", "triangle", "xylophone", "marimba", "vibraphone", "perc", "定音鼓", "大鼓", "鼓", "锣", "钹", "木琴", "打击")),
    ("woodwinds", ("bass clarinet", "bassoon", "contrabassoon", "flute", "piccolo", "oboe", "english horn", "clarinet", "sax", "长笛", "双簧管", "单簧管", "巴松", "大管", "英国管")),
    ("brass", ("bass trombone", "horn", "trumpet", "cornet", "trombone", "tuba", "圆号", "小号", "长号", "大号")),
    ("keyboard", ("piano", "celesta", "organ", "electone", "harpsichord", "klavier", "钢琴", "钢片琴", "管风琴", "双排键", "电子管风琴", "羽管键琴")),
    ("plucked", ("harp", "guitar", "mandolin", "lute", "竖琴", "吉他", "曼陀林")),
    ("vocal", ("soprano", "mezzo", "alto", "tenor", "baritone", "voice", "choir", "chorus", "vocal", "女高", "女中", "女低", "男高", "男中", "男低", "声乐", "人声", "合唱", "独唱")),
    ("strings", ("violin", "viola", "cello", "violoncello", "contrabass", "double bass", "kontrabass", "string bass", "string", "提琴", "大提琴", "中提琴", "低音提琴", "geige", "bratsche")),
)

_FAMILY_ZH: dict[str, str] = {
    "strings": "弦乐",
    "woodwinds": "木管",
    "brass": "铜管",
    "keyboard": "键盘",
    "harp": "竖琴",
    "guitar": "吉他/拨弦",
    "plucked": "弹拨/竖琴",
    "percussion": "打击乐",
    "vocal": "声乐",
    "other": "器乐",
}

_SHAPE_ZH: dict[str, str] = {
    "slur_arch_up": "向上拱起连线(⌒)",
    "slur_bowl_down": "向下兜底连线(◡)",
    "phrase_or_hairpin": "演奏法文字/词组或渐强渐弱叉号",
    "small_mark": "力度记号(p/f等)、重音或小记号",
    "tall_note_or_stem": "越界高/低音加线或符干",
}


def _classify_inst_family(name: str) -> str:
    from app.music_instruments import lookup_instrument_family

    fam = lookup_instrument_family(name or "")
    if fam != "other":
        return fam
    low = _norm_text(name or "")
    for fam_k, kws in _INST_FAMILY_RULES:
        if any(k in low for k in kws):
            return fam_k
    return "other"


def _load_crop_memory(memory_path: Path | None = None) -> dict[str, Any]:
    mp = memory_path or _STEP3_MEMORY_PATH
    if not mp.is_file():
        return {"schema_version": "step3_mem_v1", "entries": {}}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except Exception:
        pass
    return {"schema_version": "step3_mem_v1", "entries": {}}


def _save_crop_memory(doc: dict[str, Any], memory_path: Path | None = None) -> None:
    from app.step4_omr.schema import atomic_write_json

    mp = memory_path or _STEP3_MEMORY_PATH
    atomic_write_json(mp, doc)


def _classify_flipped_blob_shape(
    lbl_img: np.ndarray,
    cid: int,
    cx0: int,
    cy0: int,
    cw: int,
    ch: int,
    area: int,
    sp: float,
) -> str:
    arc = _classify_slur_concavity(lbl_img, cid, cx0, cy0, cw, ch, area, sp)
    if arc == "arch_up":
        return "slur_arch_up"
    if arc == "bowl_down":
        return "slur_bowl_down"
    if cw >= max(24.0, sp * 3.8) and ch <= max(20.0, sp * 3.2):
        return "phrase_or_hairpin"
    if ch >= max(16.0, sp * 2.6):
        return "tall_note_or_stem"
    return "small_mark"


def _record_user_crop_feedback(
    *,
    source_key: str,
    target_unit: dict[str, Any],
    pre_human_om: np.ndarray,
    active_om: np.ndarray,
    ai_delta_arr: np.ndarray | None = None,
    reset: bool = False,
    memory_path: Path | None = None,
) -> None:
    """Silently record corridor ownership flips made by the user into built-in memory.
    Deduplicated by `source_key` so re-editing the same unit updates cleanly without inflating counts."""
    with _MEMORY_LOCK:
        doc = _load_crop_memory(memory_path)
        entries: dict[str, dict[str, Any]] = doc.setdefault("entries", {})

        # First remove any previous records attributed to this exact unit (handles re-edits & resets!)
        to_drop: list[str] = []
        for k, ent in entries.items():
            srcs = ent.get("sources")
            if isinstance(srcs, list) and source_key in srcs:
                srcs.remove(source_key)
                ai_srcs = ent.get("ai_sources")
                if isinstance(ai_srcs, list) and source_key in ai_srcs:
                    ai_srcs.remove(source_key)
                ent["hit_count"] = len(srcs)
                ent["ai_mistake_count"] = len(ai_srcs) if isinstance(ai_srcs, list) else 0
                if ent["hit_count"] <= 0:
                    to_drop.append(k)
        for k in to_drop:
            entries.pop(k, None)

        if reset or pre_human_om.shape != active_om.shape:
            _save_crop_memory(doc, memory_path)
            return

        rh, rw = active_om.shape
        sp = max(5.0, float(target_unit.get("sp") or 10.0))
        own_band = target_unit.get("own_band_roi") or [0, rh - 1]
        own_a, own_b = int(own_band[0]), int(own_band[1])
        up_b = target_unit.get("up_b_roi")
        dn_a = target_unit.get("dn_a_roi")

        target_inst = str(target_unit.get("canonical_instrument") or target_unit.get("label_zh") or "").strip()
        target_fam = _classify_inst_family(target_inst)
        prev_inst = str(target_unit.get("prev_label_zh") or "").strip()
        next_inst = str(target_unit.get("next_label_zh") or "").strip()
        doubts = target_unit.get("doubts") or []

        # Analyze corridor-only ink flips: (keep_flip: pre!=1 -> active==1) & (erase_flip: pre==1 -> active==2)
        min_area = max(12, int(round(sp * sp * 0.30)))
        max_swipe_w = int(rw * 0.45)

        def _extract_flips(flip_mask: np.ndarray, user_action: str) -> None:
            if not flip_mask.any():
                return
            # Restrict strictly to upper / lower corridors (never inside own staff band)
            cor_only = flip_mask.copy()
            cor_only[own_a : own_b + 1, :] = False
            if not cor_only.any():
                return
            # Bridge adjacent letters of a flipped word into one pattern
            kern = np.ones((max(3, int(round(sp * 0.8))), max(7, int(round(sp * 1.8)))), np.uint8)
            grouped = cv2.dilate(cor_only.astype(np.uint8), kern)
            n_l, l_img, st, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
            for cid in range(1, n_l):
                x0 = int(st[cid, cv2.CC_STAT_LEFT])
                y0 = int(st[cid, cv2.CC_STAT_TOP])
                cw = int(st[cid, cv2.CC_STAT_WIDTH])
                ch = int(st[cid, cv2.CC_STAT_HEIGHT])
                x1, y1 = x0 + cw - 1, y0 + ch - 1
                if cw > max_swipe_w:
                    continue
                sub_flip = cor_only[y0 : y1 + 1, x0 : x1 + 1]
                area = int(sub_flip.sum())
                if area < min_area:
                    continue
                cy_mid = 0.5 * (y0 + y1)
                if cy_mid < own_a:
                    if up_b is None:
                        continue
                    corridor = "upper"
                    nb_inst = prev_inst
                elif cy_mid > own_b:
                    if dn_a is None:
                        continue
                    corridor = "lower"
                    nb_inst = next_inst
                else:
                    continue
                nb_fam = _classify_inst_family(nb_inst)

                # Inspect exact un-dilated ink inside this box for shape classification
                ys_f, xs_f = np.where(sub_flip)
                rx0, ry0 = x0 + int(xs_f.min()), y0 + int(ys_f.min())
                rx1, ry1 = x0 + int(xs_f.max()), y0 + int(ys_f.max())
                rw_f, rh_f = rx1 - rx0 + 1, ry1 - ry0 + 1
                if rw_f <= max(8, int(round(sp * 0.9))) and rh_f >= rw_f * 2.3:
                    continue
                # Create tiny binary label for shape check
                tmp_lbl = np.zeros((rh_f, rw_f), dtype=np.int32)
                tmp_lbl[sub_flip[ry0 - y0 : ry1 - y0 + 1, rx0 - x0 : rx1 - x0 + 1]] = 1
                shape_kind = _classify_flipped_blob_shape(tmp_lbl, 1, 0, 0, rw_f, rh_f, area, sp)

                # Check if AI had explicitly decided this region (and grab AI's symbol label if present!)
                was_ai = False
                if ai_delta_arr is not None and ai_delta_arr.shape == active_om.shape:
                    ad_sub = ai_delta_arr[ry0 : ry1 + 1, rx0 : rx1 + 1][sub_flip[ry0 - y0 : ry1 - y0 + 1, rx0 - x0 : rx1 - x0 + 1]]
                    if (ad_sub > 0).any():
                        was_ai = True
                sym_hint = ""
                for d in doubts:
                    db = d.get("bbox_roi") or []
                    if len(db) == 4 and min(rx1, db[2]) >= max(rx0, db[0]) - 6 and min(ry1, db[3]) >= max(ry0, db[1]) - 6:
                        if d.get("ai_symbol_zh"):
                            sym_hint = str(d["ai_symbol_zh"]).strip()[:20]
                        if d.get("ai_status") in ("keep", "erase"):
                            was_ai = True
                        break

                sym_key = _norm_text(sym_hint)[:16] if sym_hint else ""
                key = f"{target_fam}|{nb_fam}|{corridor}|{shape_kind}|{sym_key}|{user_action}"
                ent = entries.get(key)
                if not isinstance(ent, dict):
                    ent = {
                        "target_family": target_fam,
                        "neighbor_family": nb_fam,
                        "corridor": corridor,
                        "shape_kind": shape_kind,
                        "user_action": user_action,
                        "target_examples": [],
                        "neighbor_examples": [],
                        "symbol_examples": [],
                        "sources": [],
                        "ai_sources": [],
                        "hit_count": 0,
                        "ai_mistake_count": 0,
                    }
                    entries[key] = ent

                if target_inst and target_inst not in ent["target_examples"] and len(ent["target_examples"]) < 4:
                    ent["target_examples"].append(target_inst)
                if nb_inst and nb_inst not in ent["neighbor_examples"] and len(ent["neighbor_examples"]) < 4:
                    ent["neighbor_examples"].append(nb_inst)
                if sym_hint and sym_hint not in ent["symbol_examples"] and len(ent["symbol_examples"]) < 5:
                    ent["symbol_examples"].append(sym_hint)
                if source_key not in ent["sources"]:
                    ent["sources"].append(source_key)
                if was_ai and source_key not in ent["ai_sources"]:
                    ent["ai_sources"].append(source_key)
                ent["hit_count"] = len(ent["sources"])
                ent["ai_mistake_count"] = len(ent["ai_sources"])
                ent["last_seen"] = time.strftime("%Y-%m-%d %H:%M:%S")

        _extract_flips((pre_human_om != 1) & (active_om == 1) & (pre_human_om > 0), "keep")
        _extract_flips((pre_human_om == 1) & (active_om == 2), "erase")

        # Keep memory bounded (<= _MAX_MEMORY_ENTRIES), pruning lowest-hit oldest entries first
        if len(entries) > _MAX_MEMORY_ENTRIES:
            ranked = sorted(
                entries.items(),
                key=lambda kv: (int(kv[1].get("hit_count", 0)) + int(kv[1].get("ai_mistake_count", 0)) * 2, str(kv[1].get("last_seen", ""))),
                reverse=True,
            )
            doc["entries"] = dict(ranked[:_MAX_MEMORY_ENTRIES])

        _save_crop_memory(doc, memory_path)


def _build_learned_memory_prompt_block(
    unit_obj: dict[str, Any],
    *,
    max_rules: int = 6,
    memory_path: Path | None = None,
) -> str:
    """Silently retrieve Top-K most relevant historical user corrections for this unit's 3-staff context."""
    doc = _load_crop_memory(memory_path)
    entries = doc.get("entries") or {}
    if not entries:
        return ""

    t_inst = str(unit_obj.get("canonical_instrument") or unit_obj.get("label_zh") or "").strip()
    t_fam = _classify_inst_family(t_inst)
    up_inst = str(unit_obj.get("prev_label_zh") or "").strip()
    dn_inst = str(unit_obj.get("next_label_zh") or "").strip()
    up_fam = _classify_inst_family(up_inst) if up_inst else ""
    dn_fam = _classify_inst_family(dn_inst) if dn_inst else ""

    scored: list[tuple[float, dict[str, Any]]] = []
    for ent in entries.values():
        if not isinstance(ent, dict):
            continue
        hits = int(ent.get("hit_count") or 0)
        if hits <= 0:
            continue
        cor = str(ent.get("corridor") or "")
        # Skip upper-corridor rule if unit has no upper neighbor, and vice versa
        if cor == "upper" and not up_inst:
            continue
        if cor == "lower" and not dn_inst:
            continue

        rel = 0.0
        ef_t = str(ent.get("target_family") or "")
        ef_n = str(ent.get("neighbor_family") or "")
        cur_nb_inst = up_inst if cor == "upper" else dn_inst
        cur_nb_fam = up_fam if cor == "upper" else dn_fam

        if t_inst and t_inst in (ent.get("target_examples") or []):
            rel += 3.0
        elif ef_t == t_fam and t_fam != "other":
            rel += 1.8

        if cur_nb_inst and cur_nb_inst in (ent.get("neighbor_examples") or []):
            rel += 3.0
        elif ef_n == cur_nb_fam and cur_nb_fam not in ("", "other"):
            rel += 1.6

        # Even cross-instrument repeated AI mistakes (>= 2 hits) provide strong general engraving guidance
        ai_m = int(ent.get("ai_mistake_count") or 0)
        freq_boost = min(5, hits) * 0.9 + min(4, ai_m) * 1.3
        total_score = rel + freq_boost
        if rel >= 1.6 or hits >= 2 or ai_m >= 1:
            scored.append((total_score, ent))

    if not scored:
        return ""
    scored.sort(key=lambda t: -t[0])
    lines: list[str] = ["\n【历史高优先级纠错经验（请严格避开以下同类误判）】"]
    for _, ent in scored[:max_rules]:
        cor = str(ent.get("corridor") or "lower")
        cor_zh = "上走廊" if cor == "upper" else "下走廊"
        t_lbl = (ent.get("target_examples") or [_FAMILY_ZH.get(ent.get("target_family", "other"), "本行")])[0]
        n_lbl = (ent.get("neighbor_examples") or [_FAMILY_ZH.get(ent.get("neighbor_family", "other"), "邻居行")])[0]
        shape_zh = _SHAPE_ZH.get(str(ent.get("shape_kind") or ""), "走廊记号")
        syms = ent.get("symbol_examples") or []
        sym_part = f"（常见如：{'/'.join(syms[:3])}）" if syms else ""
        if ent.get("user_action") == "keep":
            verdict = "应归本行（target），不可漏裁"
        else:
            nb_dir = "上方邻居（upper）" if cor == "upper" else "下方邻居（lower）"
            verdict = f"应归{nb_dir}，不要错留给本行"
        cnt = int(ent.get("hit_count") or 1)
        lines.append(f"- {t_lbl}{cor_zh}（相邻{n_lbl}）的{shape_zh}{sym_part}：{verdict}（已累计核实 {cnt} 次）。")

    return "\n".join(lines) + "\n"


def _parse_json_lenient(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}


def _extract_unit_som_atoms(
    auto_om: np.ndarray,
    unit_obj: dict[str, Any],
    *,
    only_ambiguous: bool = True,
) -> list[dict[str, Any]]:
    """Extract small atomic corridor objects (dynamics, articulations, slurs, hairpins, detached notes/accents)
    in the upper & lower corridors of a unit, each with its EXACT pixel mask and local geometric cues
    (X-column notehead presence on bordering staves + mild arc/shape hints) for Set-of-Marks VLM adjudication."""
    rh, rw = auto_om.shape
    sp = max(5.0, float(unit_obj.get("sp") or 10.0))
    own_band = unit_obj.get("own_band_roi") or [0, rh - 1]
    own_a, own_b = int(own_band[0]), int(own_band[1])
    up_a = unit_obj.get("up_a_roi")
    up_b = unit_obj.get("up_b_roi")
    dn_a = unit_obj.get("dn_a_roi")
    dn_b = unit_obj.get("dn_b_roi")
    bar_xs_roi = [int(x) for x in (unit_obj.get("bar_xs_roi") or [])]
    x_left_roi = bar_xs_roi[0] if bar_xs_roi else int(rw * 0.12)
    staff_h = max(12.0, float(own_b - own_a))

    roi_ink = (auto_om > 0).astype(np.uint8)
    # Subtract pure horizontal staff lines so we can measure real notehead/stem presence at any X column!
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(round(sp * 3.0))), 1))
    staff_lines_only = cv2.morphologyEx(roi_ink, cv2.MORPH_OPEN, horiz_k)
    non_staff_ink = np.clip(roi_ink.astype(np.int16) - staff_lines_only.astype(np.int16), 0, 1).astype(np.uint8)

    def _band_has_note_at_x(band_y0: int | None, band_y1: int | None, x0: int, x1: int) -> bool:
        if band_y0 is None or band_y1 is None:
            return False
        pad_x = max(4, int(round(0.55 * sp)))
        xa = max(0, x0 - pad_x)
        xb = min(rw, x1 + pad_x + 1)
        ya = max(0, int(band_y0))
        yb = min(rh, int(band_y1) + 1)
        if xb <= xa or yb <= ya:
            return False
        ink_cnt = int(non_staff_ink[ya:yb, xa:xb].sum())
        return ink_cnt >= max(10, int(round(sp * sp * 0.28)))

    sorted_bars = sorted(set(x for x in bar_xs_roi if 0 <= x < rw))

    def _measure_is_whole_rest(band_y0: int | None, band_y1: int | None, x_mid: int) -> bool:
        """Detect whether the enclosing measure of `x_mid` on this staff is an empty/whole-rest measure."""
        if band_y0 is None or band_y1 is None or len(sorted_bars) < 2:
            return False
        mx0 = mx1 = None
        for bi in range(len(sorted_bars) - 1):
            if sorted_bars[bi] <= x_mid <= sorted_bars[bi + 1]:
                mx0, mx1 = sorted_bars[bi], sorted_bars[bi + 1]
                break
        if mx0 is None or mx1 is None or (mx1 - mx0) < max(24, int(round(sp * 3.0))):
            return False
        # Exclude barline edges so barline ink never masquerades as notes
        m_pad = max(4, int(round(0.5 * sp)))
        xa, xb = mx0 + m_pad, mx1 - m_pad
        ya, yb = max(0, int(band_y0)), min(rh, int(band_y1) + 1)
        if xb <= xa or yb <= ya:
            return False
        # A single whole-rest rectangle is tiny (~0.8*sp x 0.45*sp) and compact in width; active measures have far more ink/span
        sub = non_staff_ink[ya:yb, xa:xb]
        m_ink = int(sub.sum())
        if m_ink <= max(75, int(round(sp * sp * 0.95))):
            col_active = int((sub.sum(axis=0) >= 2).sum())
            if col_active <= max(16, int(round(sp * 1.9))):
                return True
        return False

    cc_work = _sever_corridors_for_cc(
        roi_ink,
        own_a=own_a,
        own_b=own_b,
        up_b=up_b,
        dn_a=dn_a,
        bar_xs_roi=bar_xs_roi,
        sp=sp,
        staff_h=staff_h,
        prev_is_same_sys=bool(unit_obj.get("prev_is_same_sys", True)),
        next_is_same_sys=bool(unit_obj.get("next_is_same_sys", True)),
    )
    num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(cc_work, connectivity=8)

    up_cids: list[int] = []
    dn_cids: list[int] = []
    for cid in range(1, num_lbl):
        cx0 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cy1 = cy0 + ch - 1
        cx1 = cx0 + cw - 1
        # Skip left/right system structural margins (barlines, brackets, braces, instrument label stubs)
        if _is_corridor_margin_or_barline_box(cx0, cy0, cx1, cy1, bar_xs_roi, sp):
            continue
        touches_own = (cy0 <= own_b and cy1 >= own_a)
        touches_up = (up_a is not None and up_b is not None and cy0 <= up_b and cy1 >= up_a)
        touches_dn = (dn_a is not None and dn_b is not None and cy0 <= dn_b and cy1 >= dn_a)
        if touches_own or touches_up or touches_dn:
            continue
        if up_b is not None and cy1 < own_a and cy0 > up_b:
            up_cids.append(cid)
        elif dn_a is not None and cy0 > own_b and cy1 < dn_a:
            dn_cids.append(cid)

    min_atom_ink = max(14, int(round(sp * sp * 0.35)))
    atoms: list[dict[str, Any]] = []

    def _collect_from_corridor(cids: list[int], corridor: str, cor_top: int, cor_bot: int) -> None:
        if not cids:
            return
        cor_h = max(1.0, float(cor_bot - cor_top))
        for grp in _group_corridor_blobs(cids, stats, sp):
            mask = np.zeros((rh, rw), dtype=bool)
            for c in grp:
                mask |= (lbl_img == c)
            area = int(mask.sum())
            if area < min_atom_ink:
                continue
            ys, xs = np.where(mask)
            gx0, gy0, gx1, gy1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            gw, gh = gx1 - gx0 + 1, gy1 - gy0 + 1
            # Ignore thin vertical barline remnants
            if gw <= max(8, int(round(sp * 0.90))) and gh >= gw * 2.3:
                continue
            # Ignore full-width noise
            if gw > int(rw * 0.65):
                continue
            # Check dominant automatic owner on this atom
            vals = auto_om[mask]
            n1 = int((vals == 1).sum())
            n2 = int((vals == 2).sum())
            n3 = int((vals == 3).sum())
            auto_owner = 3 if n3 >= max(n1, n2) else (1 if n1 >= n2 else 2)
            # Precision doubt-driven triage: NEVER send already-confident local geometry (slurs, vocal lyrics,
            # whole-rest exclusions, clearly adjacent markings) to VLM — only adjudicate genuine ambiguities!
            if only_ambiguous and auto_owner != 3:
                continue
            # Skip geometrically unmistakable slurs/ties whose concavity already locks ownership
            # (prevents VLM from accidentally flipping clear ⌒/◡ slurs in either direction!)
            relaxed_arc = ""
            if len(grp) == 1:
                arc_g = _classify_slur_concavity(lbl_img, grp[0], gx0, gy0, gw, gh, area, sp)
                if corridor == "upper" and arc_g == "bowl_down" and auto_owner == 2:
                    continue
                if corridor == "upper" and arc_g == "arch_up" and auto_owner == 1:
                    continue
                if corridor == "lower" and arc_g == "arch_up" and auto_owner == 2:
                    continue
                if corridor == "lower" and arc_g == "bowl_down" and auto_owner == 1:
                    continue
                if not arc_g:
                    relaxed_arc = _classify_slur_concavity(lbl_img, grp[0], gx0, gy0, gw, gh, area, sp, relaxed=True)
            # Only skip tiny isolated staccato dots tightly glued to one staff edge when far from the opposite staff
            gcy = 0.5 * (gy0 + gy1)
            frac = (gcy - float(cor_top)) / cor_h
            if area < max(24, int(round(sp * sp * 0.7))) and (frac < 0.14 or frac > 0.86) and auto_owner != 3:
                continue

            # Build concise geometric evidence cue for VLM adjudication
            gx_mid = (gx0 + gx1) // 2
            own_rest = _measure_is_whole_rest(own_a, own_b, gx_mid)
            own_has = False if own_rest else _band_has_note_at_x(own_a, own_b, gx0, gx1)
            own_st = "全休止" if own_rest else ("有实音" if own_has else "空白")
            if corridor == "upper":
                nb_rest = _measure_is_whole_rest(up_a, up_b, gx_mid)
                nb_has = False if nb_rest else _band_has_note_at_x(up_a, up_b, gx0, gx1)
                nb_st = "全休止" if nb_rest else ("有实音" if nb_has else "空白")
                x_cue = f"X列实音:上行{nb_st}/本行{own_st}"
            else:
                nb_rest = _measure_is_whole_rest(dn_a, dn_b, gx_mid)
                nb_has = False if nb_rest else _band_has_note_at_x(dn_a, dn_b, gx0, gx1)
                nb_st = "全休止" if nb_rest else ("有实音" if nb_has else "空白")
                x_cue = f"X列实音:本行{own_st}/下行{nb_st}"
            if relaxed_arc == "arch_up":
                shape_cue = "略上拱⌒"
            elif relaxed_arc == "bowl_down":
                shape_cue = "略下拱◡"
            elif len(grp) >= 4 and gh <= max(10, int(round(sp * 1.4))) and gw >= max(40, int(round(sp * 8.0))):
                shape_cue = "延长虚线(- - -，非单音演奏法)"
            elif gw <= max(16, int(round(sp * 1.8))) and gh <= max(16, int(round(sp * 1.8))):
                shape_cue = "小记号(点/重音/指法)"
            elif gw >= max(24, int(round(sp * 2.6))) and gh <= max(18, int(round(sp * 1.9))):
                shape_cue = "横向长符(文字/叉号/弧线)"
            else:
                shape_cue = "中号记号(力度/词组/加线)"

            atoms.append({
                "corridor": corridor,
                "bbox": [gx0, gy0, gx1, gy1],
                "area": area,
                "auto_owner": auto_owner,
                "mask": mask,
                "cue_zh": f"{'上走廊' if corridor == 'upper' else '下走廊'} | {shape_cue} | {x_cue}",
            })

    if up_b is not None and own_a > up_b + 2:
        _collect_from_corridor(up_cids, "upper", up_b, own_a)
    if dn_a is not None and dn_a > own_b + 2:
        _collect_from_corridor(dn_cids, "lower", own_b, dn_a)

    # Sort left-to-right (upper corridor first, then lower corridor); never silently drop atoms —
    # caller automatically chunks >16 atoms into separate VLM calls!
    atoms.sort(key=lambda a: (0 if a["corridor"] == "upper" else 1, a["bbox"][0]))
    for idx, a in enumerate(atoms, start=1):
        a["id"] = idx
    return atoms


def _render_som_unit_context_image(
    roi_rgb: np.ndarray,
    unit_obj: dict[str, Any],
    atoms: list[dict[str, Any]],
    page_no: int,
) -> bytes:
    """Render a crisp high-res Set-of-Marks (SoM) 3-staff context PNG for VLM adjudication:
      - Soft staff-band tints (Red=upper neighbor, Green=★target staff, Blue=lower neighbor)
      - Numbered crisp orange boxes [1]..[N] around every atomic corridor object."""
    import io

    rh, rw = roi_rgb.shape[:2]
    scale = max(1.0, min(2.2, 1520.0 / float(max(1, rw))))
    nw, nh = int(round(rw * scale)), int(round(rh * scale))
    hdr_h = 36
    im_scaled = Image.fromarray(roi_rgb).resize((nw, nh), Image.Resampling.LANCZOS).convert("RGBA")

    # Translucent staff-band highlights (notes remain 100% crisp and readable!)
    overlay = Image.new("RGBA", (nw, nh), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    own_a, own_b = unit_obj.get("own_band_roi") or [0, rh - 1]
    up_a, up_b = unit_obj.get("up_a_roi"), unit_obj.get("up_b_roi")
    dn_a, dn_b = unit_obj.get("dn_a_roi"), unit_obj.get("dn_b_roi")

    if up_a is not None and up_b is not None:
        odraw.rectangle([0, int(round(up_a * scale)), nw, int(round(up_b * scale))], fill=(239, 68, 68, 42))
    odraw.rectangle([0, int(round(own_a * scale)), nw, int(round(own_b * scale))], fill=(16, 185, 129, 52))
    if dn_a is not None and dn_b is not None:
        odraw.rectangle([0, int(round(dn_a * scale)), nw, int(round(dn_b * scale))], fill=(59, 130, 246, 42))

    comp = Image.alpha_composite(im_scaled, overlay).convert("RGB")
    canvas = Image.new("RGB", (nw, nh + hdr_h), (255, 255, 255))
    canvas.paste(comp, (0, hdr_h))
    draw = ImageDraw.Draw(canvas)

    zh_font = _load_zh_font(15, bold=True)
    tag_font = _load_badge_font(14)
    small_zh = _load_zh_font(13, bold=True)

    # Top legend bar
    draw.rectangle([0, 0, nw, hdr_h], fill=(15, 23, 42))
    own_lbl = str(unit_obj.get("label_zh") or unit_obj.get("canonical_instrument") or "")
    up_lbl = str(unit_obj.get("prev_label_zh") or "无")
    dn_lbl = str(unit_obj.get("next_label_zh") or "无")
    legend = f"P{page_no} U{unit_obj.get('unit_idx')} ★目标绿带={own_lbl} | 上方红带={up_lbl} | 下方蓝带={dn_lbl} | 请逐一判定橙框 [1]~[{len(atoms)}]"
    draw.text((10, 8), legend, fill=(255, 255, 255), font=zh_font)

    # Left margin staff role tags
    def _draw_band_tag(y_mid_roi: float, txt: str, bg_c: tuple[int, int, int]) -> None:
        cy = hdr_h + int(round(y_mid_roi * scale))
        tb = draw.textbbox((0, 0), txt, font=small_zh)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty0 = max(hdr_h + 2, min(hdr_h + nh - th - 6, cy - th // 2 - 2))
        draw.rounded_rectangle([4, ty0, tw + 14, ty0 + th + 4], radius=4, fill=bg_c)
        draw.text((9, ty0 + 1 - tb[1]), txt, fill=(255, 255, 255), font=small_zh)

    if up_a is not None and up_b is not None:
        _draw_band_tag(0.5 * (up_a + up_b), f"上行:{up_lbl[:8]}", (220, 38, 38))
    _draw_band_tag(0.5 * (own_a + own_b), f"★本行:{own_lbl[:8]}", (5, 150, 105))
    if dn_a is not None and dn_b is not None:
        _draw_band_tag(0.5 * (dn_a + dn_b), f"下行:{dn_lbl[:8]}", (37, 99, 235))

    # Draw numbered Set-of-Marks boxes for every corridor atom
    for a in atoms:
        bx0, by0, bx1, by1 = a["bbox"]
        sx0 = max(1, int(round(bx0 * scale)) - 3)
        sy0 = hdr_h + max(1, int(round(by0 * scale)) - 3)
        sx1 = min(nw - 2, int(round(bx1 * scale)) + 3)
        sy1 = hdr_h + min(nh - 2, int(round(by1 * scale)) + 3)
        box_col = (234, 88, 12) if a["corridor"] == "upper" else (192, 38, 211)
        draw.rectangle([sx0, sy0, sx1, sy1], outline=box_col, width=2)

        lbl = str(a["id"])
        tb = draw.textbbox((0, 0), lbl, font=tag_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pw, ph = tw + 8, th + 4
        # Place numbered pill to the left (or above/below) so it NEVER covers the musical symbol inside!
        px0 = sx0 - pw - 2
        if px0 < 4:
            px0 = sx1 + 2
        if px0 + pw > nw - 2:
            px0 = max(2, sx0)
        py0 = max(hdr_h + 2, min(hdr_h + nh - ph - 2, (sy0 + sy1 - ph) // 2))
        draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=3, fill=box_col)
        draw.text((px0 + 4, py0 + 1 - tb[1]), lbl, fill=(255, 255, 255), font=tag_font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _save_atom_detail_thumb(
    roi_rgb: np.ndarray,
    owner_map: np.ndarray,
    bbox: list[int],
    sp: float,
    dst_path: Path,
) -> None:
    rh, rw = owner_map.shape
    bx0, by0, bx1, by1 = [int(v) for v in bbox]
    pad_x = max(70, int(round(sp * 7.5)))
    pad_y = max(45, int(round(sp * 5.0)))
    cx0, cy0 = max(0, bx0 - pad_x), max(0, by0 - pad_y)
    cx1, cy1 = min(rw, bx1 + pad_x), min(rh, by1 + pad_y)
    patch = roi_rgb[cy0:cy1, cx0:cx1].astype(np.float32)
    om_sub = owner_map[cy0:cy1, cx0:cx1]
    patch[om_sub == 1] = patch[om_sub == 1] * 0.65 + np.array([16, 185, 129], dtype=np.float32) * 0.35
    patch[om_sub == 2] = patch[om_sub == 2] * 0.65 + np.array([239, 68, 68], dtype=np.float32) * 0.35
    patch[om_sub == 3] = patch[om_sub == 3] * 0.45 + np.array([245, 158, 11], dtype=np.float32) * 0.55
    im_d = Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im_d)
    dr.rectangle(
        [max(1, bx0 - cx0 - 4), max(1, by0 - cy0 - 4), min(im_d.width - 2, bx1 - cx0 + 4), min(im_d.height - 2, by1 - cy0 + 4)],
        outline=(217, 119, 6),
        width=3,
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    im_d.save(dst_path, format="PNG", optimize=True)


_STEP3_BAND_CORRIDOR_ADDENDUM = (
    "\n【Band 现代乐队总谱补充准则】：\n"
    "   - 跨系统和弦记号与排练框：系统顶部人声/旋律行上方浮空的和弦名（Em7、C#m、G6、Fmaj7、D7/F# 等）、排练方框 [A]/[B]/[C] 与曲式标签（Intro / Chorus / to ⊕）一律归下方新系统的顶行（即使该行本小节全休止），绝不归上一系统底部的架子鼓或单线打击乐。\n"
    "   - 电吉他/电贝斯 5 线+TAB 合切轨：P.M.、H、P、S、B、vib.、let ring、Pick Scratch 等演奏法文字紧邻五线谱或 TAB 上方，均归该吉他/贝斯轨（target）。\n"
    "   - 架子鼓轨：脚踩底鼓/踩镲符号与 1x tacet / simile 标注仅在紧贴鼓谱下沿（<= 2.4 倍谱线距）时归鼓轨，下方的和弦名归下一系统顶轨。\n"
)


def _render_barline_triage_image(raw_p: Path, page_obj: dict[str, Any]) -> bytes:
    """Render a calibrated barline-adjudication PNG for ONE suspect page:
    draws teal L(0.00)/R(1.00) borders, numbered orange internal barlines B1..Bk,
    and a 0.1..0.9 horizontal ratio ruler above each suspect system so the VLM can
    read exact `add_x_ratios` or `remove_labels`."""
    import io

    im = Image.open(raw_p).convert("RGB")
    orig_w, orig_h = im.size
    max_w = 1560
    scale = min(1.0, float(max_w) / max(1.0, float(orig_w)))
    if scale < 0.999:
        im = im.resize((max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    f_lbl = _load_badge_font(max(13, int(round(16 * scale))))
    f_tick = _load_badge_font(max(11, int(round(12 * scale))))

    systems = page_obj.get("systems") or []
    units = page_obj.get("units") or []
    for sy in systems:
        sidx = int(sy.get("system_idx") or 1)
        bxs = [float(x) for x in (sy.get("barline_xs") or [])]
        if len(bxs) < 2:
            continue
        sys_units = [u for u in units if int(u.get("system_idx") or 0) == sidx]
        if sys_units:
            y0_s = min(float(u.get("y0") or 0.0) for u in sys_units)
            y1_s = max(float(u.get("y1") or 0.0) for u in sys_units)
        else:
            y0_s, y1_s = 0.0, float(orig_h - 1)
        ya = max(18, int(round(y0_s * scale)) - 14)
        yb = min(im.height - 2, int(round(y1_s * scale)) + 14)
        xl, xr = bxs[0], bxs[-1]
        span = max(1.0, xr - xl)
        is_susp = bool(sy.get("barline_suspect"))

        # System bounding band highlight for suspect systems
        if is_susp:
            dr.rectangle(
                [max(1, int(round(xl * scale)) - 6), ya, min(im.width - 2, int(round(xr * scale)) + 6), yb],
                outline=(220, 38, 38),
                width=2,
            )

        # Draw L(0.00) and R(1.00) boundaries
        for x_edge, tag in ((xl, f"S{sidx} L(0.00)"), (xr, "R(1.00)")):
            xe = int(round(x_edge * scale))
            dr.line([(xe, ya), (xe, yb)], fill=(13, 148, 136), width=2)
            dr.text((max(2, xe - 18), max(1, ya - 16)), tag, fill=(15, 118, 110), font=f_tick)

        # Draw calibrated 0.1..0.9 horizontal scale ticks along top of suspect system
        if is_susp:
            for k in range(1, 10):
                rk = k * 0.1
                xk = int(round((xl + rk * span) * scale))
                dr.line([(xk, ya), (xk, ya + 8)], fill=(37, 99, 235), width=1)
                dr.text((xk - 10, max(1, ya - 14)), f".{k}", fill=(37, 99, 235), font=f_tick)

        # Draw internal barlines B1..Bk in bright orange with numbered pills
        for bi, bx in enumerate(bxs[1:-1], 1):
            xb = int(round(bx * scale))
            r_val = (bx - xl) / span
            dr.line([(xb, ya), (xb, yb)], fill=(234, 88, 12), width=2)
            pill_txt = f"B{bi}({r_val:.2f})"
            tb = dr.textbbox((0, 0), pill_txt, font=f_lbl)
            pw = tb[2] - tb[0] + 6
            ph = tb[3] - tb[1] + 4
            px0 = max(2, min(im.width - pw - 2, xb - pw // 2))
            py0 = max(2, ya + 8)
            dr.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(255, 237, 213), outline=(234, 88, 12), width=1)
            dr.text((px0 + 3, py0 + 1 - tb[1]), pill_txt, fill=(154, 52, 18), font=f_lbl)

    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _snap_x_to_nearest_barline(
    gray: np.ndarray,
    x_est: float,
    y0_sys: float,
    y1_sys: float,
    sp: float,
    x_left: float,
    x_right: float,
) -> float:
    """Snap an AI-proposed barline X coordinate onto the strongest genuine vertical barline ink column
    inside a local window around `x_est`."""
    h, w = gray.shape
    span = max(1.0, float(x_right - x_left))
    radius = max(18, int(round(min(max(3.5 * sp, 24.0), span * 0.045))))
    xa = max(int(round(x_left + max(10.0, 1.5 * sp))), int(round(x_est)) - radius)
    xb = min(int(round(x_right - max(10.0, 1.5 * sp))), int(round(x_est)) + radius)
    ya = max(0, int(round(y0_sys)))
    yb = min(h - 1, int(round(y1_sys)))
    if xb <= xa + 2 or yb <= ya + 12:
        return round(float(x_est), 1)

    sub = (gray[ya : yb + 1, xa : xb + 1] < 190).astype(np.uint8)
    # Light 3px horizontal dilation catches slightly tilted or thick double/repeat barlines ||:
    sub_d = cv2.dilate(sub, np.ones((1, 3), dtype=np.uint8))
    cov = sub_d.mean(axis=0).astype(np.float32)
    # Mild proximity preference so tied columns stay near x_est
    rel_x = np.arange(len(cov), dtype=np.float32) + float(xa)
    dist_pen = np.abs(rel_x - float(x_est)) / max(1.0, float(radius)) * 0.12
    best_i = int(np.argmax(cov - dist_pen))
    if float(cov[best_i]) >= 0.42:
        return round(float(xa + best_i), 1)
    return round(float(x_est), 1)


def _adjudicate_suspect_barlines_for_page(
    raw_p: Path,
    page_obj: dict[str, Any],
    *,
    is_band_ext: bool = False,
    is_force: bool = False,
) -> tuple[dict[str, Any], int, int]:
    """Call Vision LLM once for ONE `barline_suspect` page to add missed barlines (e.g. ||: or //)
    or remove false-positive barlines, returning `(verdict_dict, api_calls, total_tokens)`."""
    from app.llm_client import vision as llm_vision

    pno = int(page_obj.get("page_no") or 0)
    systems = page_obj.get("systems") or []
    suspect_sys = [sy for sy in systems if sy.get("barline_suspect")] or list(systems)
    if not suspect_sys or not raw_p.is_file():
        return {"page_no": pno, "systems": []}, 0, 0

    img_bytes = _render_barline_triage_image(raw_p, page_obj)
    sys_lines: list[str] = []
    for sy in suspect_sys:
        sidx = int(sy.get("system_idx") or 1)
        bxs = [float(x) for x in (sy.get("barline_xs") or [])]
        if len(bxs) < 2:
            continue
        xl, xr = bxs[0], bxs[-1]
        span = max(1.0, xr - xl)
        b_desc = [f"L(0.00)"] + [f"B{i}({(bx - xl)/span:.2f})" for i, bx in enumerate(bxs[1:-1], 1)] + ["R(1.00)"]
        rsns = "；".join(str(r) for r in (sy.get("barline_suspect_reasons") or []))
        sys_lines.append(f"- 系统 S{sidx}：当前小节线 {', '.join(b_desc)}；告警原因：{rsns or '间距异常'}")

    sys_prompt = (
        "你是高水平总谱制谱校对专家，擅长核对总谱小节线网格是否漏检或误检。"
        "你只输出合法 JSON 对象，不输出额外解释文本。"
    )
    band_note = (
        "\n- Band 乐队谱特别注意：加粗反复小节线 `||:` / `:||`、双小节线 `||`、以及两小节反复斜线 `//` 贯穿处均为真实小节线，若橙线漏标必须补入！"
        if is_band_ext
        else ""
    )
    force_note = (
        "\n- 【二次拍板模式】：严禁返回 uncertain！必须明确判定每行是 fixed（增删小节线）还是 confirm_ok（现有小节线全部正确）。"
        if is_force
        else "\n- 若肉眼清楚看到漏线或假线，返回 status='fixed' 并给出精确的 remove_labels / add_x_ratios；若检查无漏线也无假线（只是原谱小节宽窄本来不同），返回 status='confirm_ok'；仅当极度模糊无法判断时才返回 'uncertain'。"
    )
    prompt_text = (
        f"这是第 {pno} 页的小节线网格审校图：\n"
        "- 红色外框标出了触发疑似告警的系统，系统顶部有蓝色 0.1~0.9 横向比例刻度（.1 表示 0.10，.5 表示 0.50）。\n"
        "- 青色竖线 L(0.00) / R(1.00) 是系统左右边界，橙色竖线 B1、B2... 是当前已检测到的内部小节线。\n\n"
        "待核对系统列表：\n" + "\n".join(sys_lines) + "\n\n"
        "请你逐行核对原谱中贯穿各声部的真实小节线（包括普通单线 `|`、双小节线 `||`、反复记号 `||:`/`:||`、终止线）：\n"
        "- 若有**假小节线**（如把高音长符干、重音或括号误画成橙色竖线 B_k），将该标签写入 `remove_labels`（如 `[\"B2\"]`）。\n"
        "- 若有**漏检小节线**（原谱有贯穿小节线但没画橙线），对照顶部蓝色刻度读出它位于 L(0.00) 到 R(1.00) 之间的横向比例（两位小数，0.03~0.97），写入 `add_x_ratios`（如 `[0.63]`）；系统会自动把该比例吸附到最近的真实像素竖线。"
        f"{band_note}{force_note}\n\n"
        "请严格返回 JSON：\n"
        "{\"systems\": [{\"system_idx\": 1, \"status\": \"fixed\"|\"confirm_ok\"|\"uncertain\", \"remove_labels\": [], \"add_x_ratios\": [], \"reason_zh\": \"不超过25字说明\"}]}"
    )

    try:
        res = llm_vision(
            None,
            prompt_text,
            images=[(img_bytes, "image/png")],
            system_prompt=sys_prompt,
            temperature=0.1,
            max_tokens=1024,
            json_mode=True,
            history=[],
            max_history_turns=0,
            require_enabled=True,
            min_timeout=90.0,
            fast_reasoning=True,
        )
        usage = res.get("usage") or {}
        tok = int(usage.get("total_tokens") or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)))
        txt = str(res.get("text") or "").strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
            txt = re.sub(r"\n?```$", "", txt).strip()
        m_j = re.search(r"\{.*\}", txt, re.S)
        obj = json.loads(m_j.group(0) if m_j else txt)
        if not isinstance(obj, dict):
            obj = {"systems": []}
        obj["page_no"] = pno
        return obj, 1, tok
    except Exception as exc:
        fb_status = "confirm_ok" if is_force else "uncertain"
        return {
            "page_no": pno,
            "systems": [
                {
                    "system_idx": int(sy.get("system_idx") or 1),
                    "status": fb_status,
                    "remove_labels": [],
                    "add_x_ratios": [],
                    "reason_zh": f"小节线复核异常（{str(exc)[:24]}）",
                }
                for sy in suspect_sys
            ],
        }, 1, 0


def triage_step3_doubts_with_llm(
    out_dir: Path,
    *,
    batch_size: int = 6,
    max_workers: int = 4,
    only_ambiguous: bool = True,
    force_resolve: bool | None = None,
    chunk_max_atoms: int = 16,
    progress_cb: Any = None,
    run_lock: Any = None,
) -> dict[str, Any]:
    """Atomic Set-of-Marks (SoM) + Full 3-Staff Context VLM Adjudication.
    For every non-user-edited unit that has corridor atoms (dynamics, articulations, slurs, hairpins,
    detached accents/notes):
      1. Extracts exact pixel-level atomic masks in upper & lower corridors (auto-chunking >16 atoms
         into multiple VLM calls so dense passages never lose an atom).
      2. Renders crisp 1500px-wide 3-staff context PNGs with Red(upper) / Green(★target) / Blue(lower)
         staff bands and numbered orange/purple boxes [1]..[N].
      3. Calls the configured Vision LLM (concurrently up to `max_workers`) WITHOUT holding `run_lock`
         during network I/O so concurrent user edits/skips never block.
      4. Before writing each unit back, re-acquires `run_lock`, reloads the latest `step3_page_layout.json`
         from disk, verifies Step 3 was NOT re-run (`layout_run_id` unchanged) and the unit has NOT been
         manually `user_edited` (else discards the stale result), checkpoints atomically, and reconciles
         adjacent-pair symmetry on touched pages."""
    import contextlib
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from app.llm_client import vision as llm_vision

    t0 = time.time()
    layout_path = out_dir / "step3_page_layout.json"
    overrides_path = out_dir / "step3_overrides.json"
    crops_root = out_dir / "step3_crops"
    doubts_dir = crops_root / "doubts"
    doubts_dir.mkdir(parents=True, exist_ok=True)
    chunk_limit = max(6, int(chunk_max_atoms or 16))

    def _locked():
        return run_lock if run_lock is not None else contextlib.nullcontext()

    def _layout_token(doc: dict[str, Any]) -> str:
        return str(doc.get("layout_run_id") or doc.get("created_at") or "")

    def _find_page_unit(doc: dict[str, Any], pno_t: int, uid_t: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        for _p in (doc.get("pages") or []):
            if int(_p.get("page_no", 0)) == int(pno_t):
                for _u in (_p.get("units") or []):
                    if int(_u.get("unit_idx", 0)) == int(uid_t):
                        return _p, _u
                return _p, None
        return None, None

    def _atomic_write_json(path: Path, payload: Any) -> None:
        from app.step4_omr.schema import atomic_write_json

        atomic_write_json(path, payload)

    with _locked():
        if not layout_path.is_file():
            raise ValueError("尚未生成第 3 步切片数据，请先运行第 3 步")
        layout_doc = json.loads(layout_path.read_text(encoding="utf-8"))
        overrides_map = load_step3_overrides(out_dir)
        expected_run_token = _layout_token(layout_doc)

    def _emit_progress(done_n: int, total_n: int, cur_lbl: str, calls_n: int, tok_n: int,
                       keep_n: int, erase_n: int, esc_n: int, phase: str = "running") -> None:
        if not callable(progress_cb):
            return
        try:
            progress_cb({
                "phase": phase,
                "done": int(done_n),
                "total": int(total_n),
                "current": str(cur_lbl or ""),
                "api_calls": int(calls_n),
                "total_tokens": int(tok_n),
                "resolved_keep": int(keep_n),
                "resolved_erase": int(erase_n),
                "escalated_critical": int(esc_n),
                "elapsed_sec": round(time.time() - t0, 2),
            })
        except Exception:
            pass

    from app.music_terminology import (
        build_dynamics_and_tempo_multilang_hint,
        build_terminology_prompt_block,
    )

    dyn_tempo_hint = build_dynamics_and_tempo_multilang_hint()

    sys_prompt = (
        "你是高水平管弦乐与室内乐总谱制谱审校专家，熟悉意/德/法/英/俄五国乐谱术语，擅长从三行相邻总谱上下文中精准判断走廊里每一个乐谱记号的归属。"
        "你只需要做严格的多选题判断，绝不输出任何额外解释文本，只返回合法 JSON 对象。"
    )
    user_prompt_tpl = (
        "这是一张包含相邻三行谱表的总谱裁切审校图（已放大至高清）：\n"
        "- 上方淡红底五线谱 = 上行邻居（{up_lbl}）\n"
        "- 中间淡绿底五线谱 = ★本行目标谱表（{own_lbl}）\n"
        "- 下方淡蓝底五线谱 = 下行邻居（{dn_lbl}）\n"
        "- 上走廊（红带与绿带之间）的橙色编号框与下走廊（绿带与蓝带之间）的紫色编号框，共 {n} 个独立墨迹对象 [1]~[{n}]。\n\n"
        "各编号的本地几何辅助线索（仅供参考，结合原图核实）：\n"
        "{atom_cues}\n\n"
        "请结合完整三行乐谱上下文，按以下优先级从高到低的制谱规则逐一判断 [1]~[{n}] 的真实音乐归属：\n"
        "1. 【几何朝向与加线指向铁律（最高优先级，无视与谱表的远近距离）】：\n"
        "   - 连音线/延音线：本行绿带上方（上走廊）只要出现下拱型弧线（◡，凹口朝上、肚子朝下），无论离绿带多近，一律归 upper（绝不归本行）；上走廊出现上拱型弧线（⌒，凹口朝下），一律归 target。本行绿带下方（下走廊）只要出现上拱型弧线（⌒），无论离绿带多近，一律归 lower（绝不归本行）；下走廊出现下拱型弧线（◡），一律归 target。\n"
        "   - 加线指向律：若悬空高/低音符只在面向某一行谱表的一侧带有横向短加线（面向另一行一侧无加线），该音符及其紧贴的临时升降号/倚音/重音一律归加线所连接的那一行。\n"
        "   - 套叠连带：被弧线凹口包在内侧的跳音点、重音等小记号，一律随该弧线归同一行。\n"
        "   - 其他有向符号：多连音括号折钩朝下（┌─3─┐）归下方行、朝上（└─3─┘）归上方行；八度线 8va/15ma（折钩朝下）归下方行、8vb/15mb（折钩朝上）归上方行；正延长号（𝄐）归下方行、倒延长号（𝄑）归上方行；尖跳音楔（▼/▲）尖端指向哪行归哪行；踏板长折线（└────∧────┘）与 Ped. 归上方键盘或竖琴行。\n"
        "2. 【休止小节排除与多语种严格乐器独占术语（高优先级）】：\n"
        "   - 全休止排除：先看该编号所在小节里，上下相邻两行谁在演奏音符、谁是全休止符（空小节）。全休止小节不拥有力度、叉号、连线、单音演奏法或乐器技法文字，该记号归正在演奏音符的那一行（系统级速度/排练号/全乐队延长号除外；但紧贴上行小节线前的预告性力度记号仍归上行）。\n"
        "{terminology_block}\n"
        "3. 【单音演奏法的垂直对位与音头侧软权重】：\n"
        "   - 跳音点（.）、单音重音（>，宽约 1~1.5 谱线间距）、强重音（^）、保持音（-）必须垂直对齐所属行音头；结合上方 X 列实音线索，若某行该 X 位置为空白/休止或明显错位（对准的是邻居行音头），排除该行。\n"
        "   - 当上下两行在该 X 位置都有音符且距离相近时，按音头侧优先（软权重）：常规写作时演奏法在音头一侧、与符杆/符尾相反（符杆朝下记号多在上，符杆朝上记号多在下），仅在版面拥挤或多声部时才写到符尾侧。\n"
        "4. 【多语种力度、声乐歌词与技法/速度文字的常规位置】：\n"
        "   - 器乐上下分位规律：单行器乐谱表的斜体力度与表情术语（pp/p/mp/mf/f/ff/fp/sfz/cresc./dim./dolce/espress.）默认写在所属谱表下方；正体演奏法与声部指令（pizz./arco/div./unis./con sord./Solo/tutti/a 2）默认写在所属谱表上方。同一走廊上方出现斜体力度、下方出现正体 div./unis. 时，前者归 upper，后者归 target。\n"
        "   - 同拍不双力度互斥铁律（绝对禁止违反）：单个单行谱表在同一拍（同一 X 位置）绝不可能在谱表上方和下方同时各写一个力度记号（如上方一个 mp、下方又一个 mp）。只要本行绿带下方同列已有力度记号（pp/p/mp/mf/f/ff/fp/sfz），上走廊同列出现的力度记号一律归 upper（上方邻居），绝不能判给 target！\n"
        "   - 声乐/合唱歌词铁律：歌词（音节、连字符 -、标点）一律挂在所属声乐谱行的下方，整条水平歌词基线不可拆散；位于上走廊靠上基线的歌词全归 upper，位于下走廊靠上基线的歌词全归 target；声乐力度（ppp/p）与唱法提示（如 (gesungen)、(geflüstert)、(gesprochen)）通常写在所属声乐行的上方。\n"
        "{dyn_tempo_hint}\n"
        + (_STEP3_BAND_CORRIDOR_ADDENDUM if bool(layout_doc.get("band_extension")) else "")
        + "5. 【交叉粘连保护】：只有当单个编号框内部同时粘连着属于两行不同乐器的音符或记号（整块保留或整块擦除都会出错），或肉眼确实无法辨认时，才返回 owner=\"split_needed\" 交人工画笔切割。\n\n"
        "请严格返回 JSON，必须覆盖 1 到 {n} 的每一个编号：\n"
        "{{\"items\": [{{\"id\": 1, \"owner\": \"target\"|\"upper\"|\"lower\"|\"split_needed\", \"confidence\": \"high\"|\"medium\"|\"low\", \"symbol_zh\": \"记号名(如力度pp/演奏法spring/重音>/连线/高音音符)\", \"reason_zh\": \"不超过16字的依据\"}}]}}"
    )

    is_band_layout = bool(layout_doc.get("band_extension"))
    has_prior_ai = int(layout_doc.get("ai_triage_pass") or 0) >= 1
    is_force = bool(force_resolve) if force_resolve is not None else has_prior_ai
    barline_suspect_pages: list[dict[str, Any]] = [
        p for p in (layout_doc.get("pages") or [])
        if (
            bool(p.get("barline_suspect"))
            or any(bool(sy.get("barline_suspect")) for sy in (p.get("systems") or []))
        )
        and not bool(p.get("barline_user_edited"))
    ]

    def _unit_has_unresolved_critical(u_obj: dict[str, Any]) -> bool:
        if u_obj.get("user_edited"):
            return False
        for d in (u_obj.get("doubts") or []):
            if d.get("ai_status") not in ("keep", "erase") and (
                d.get("severity") == "critical" or d.get("ai_status") == "uncertain"
            ):
                return True
        return False

    # Prepare work items:
    # - Pass 1 (normal, resumable): units with unresolved ambiguous atoms (auto_om == 3, or eff_om == 3 if resuming).
    # - Pass 2 (force_resolve): ONLY units that STILL have remaining critical/uncertain items in the red box!
    work_items: list[dict[str, Any]] = []
    auto_pass_only_units: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped_resumed = 0
    for p in (layout_doc.get("pages") or []):
        pno = int(p.get("page_no", 0))
        for u in (p.get("units") or []):
            if u.get("user_edited"):
                continue
            if is_force and not _unit_has_unresolved_critical(u):
                continue
            uid = int(u.get("unit_idx", 0))
            roi_p = crops_root / "roi" / str(u.get("roi_file") or "")
            bg_p = crops_root / "roi" / str(u.get("bg_file") or "")
            auto_p = crops_root / "masks" / str(u.get("auto_mask_file") or "")
            if not (roi_p.is_file() and bg_p.is_file() and auto_p.is_file()):
                if is_force:
                    auto_pass_only_units.append((p, u))
                continue
            auto_om = np.asarray(Image.open(auto_p).convert("L"))
            cur_mask_p = crops_root / "masks" / str(u.get("mask_file") or "")
            if is_force:
                # In Pass 2, inspect remaining uncertain/critical masks (prefer active mask if present)
                eff_om = np.asarray(Image.open(cur_mask_p).convert("L")) if cur_mask_p.is_file() else auto_om
                if (eff_om == 3).any():
                    atoms = _extract_unit_som_atoms(eff_om, u, only_ambiguous=True)
                elif (auto_om == 3).any():
                    atoms = _extract_unit_som_atoms(auto_om, u, only_ambiguous=True)
                else:
                    atoms = []
                if not atoms:
                    auto_pass_only_units.append((p, u))
                    continue
            else:
                # Resumable Pass 1: if this unit was already checkpointed in an interrupted Pass 1,
                # skip it unless it still has unresolved mask==3 pixels.
                if u.get("ai_edited") and cur_mask_p.is_file():
                    eff_om = np.asarray(Image.open(cur_mask_p).convert("L"))
                    if only_ambiguous and not (eff_om == 3).any():
                        skipped_resumed += 1
                        continue
                    atoms = _extract_unit_som_atoms(eff_om, u, only_ambiguous=only_ambiguous)
                    if not atoms:
                        skipped_resumed += 1
                        continue
                else:
                    if only_ambiguous and not (auto_om == 3).any():
                        continue
                    atoms = _extract_unit_som_atoms(auto_om, u, only_ambiguous=only_ambiguous)
                    if not atoms:
                        continue
            work_items.append({
                "page": p,
                "unit": dict(u),
                "page_no": pno,
                "unit_idx": uid,
                "system_idx": int(u.get("system_idx", 1)),
                "roi_p": roi_p,
                "bg_p": bg_p,
                "auto_om": auto_om,
                "atoms": atoms,
            })

    auto_pass_only_keys: list[tuple[int, int]] = [
        (int(p_ap.get("page_no", 0)), int(u_ap.get("unit_idx", 0)))
        for p_ap, u_ap in auto_pass_only_units
    ]

    if not work_items and not auto_pass_only_keys and not barline_suspect_pages:
        with _locked():
            if layout_path.is_file():
                fresh_doc = json.loads(layout_path.read_text(encoding="utf-8"))
                if _layout_token(fresh_doc) == expected_run_token:
                    fresh_doc["ai_triage_pass"] = int(fresh_doc.get("ai_triage_pass") or 0) + 1
                    _recompute_step3_layout_counts(fresh_doc)
                    _atomic_write_json(layout_path, fresh_doc)
                    layout_doc = fresh_doc
                    overrides_map = load_step3_overrides(out_dir)
        _emit_progress(0, 0, "无需精修", 0, 0, 0, 0, 0, phase="done")
        return {
            "api_calls": 0,
            "total_tokens": 0,
            "checked": 0,
            "units_checked": 0,
            "skipped_resumed": skipped_resumed,
            "discarded_stale": 0,
            "resolved_keep": 0,
            "resolved_erase": 0,
            "escalated_critical": 0,
            "auto_passed": 0,
            "symmetry_fixed_count": 0,
            "barlines_fixed_pages": [],
            "barlines_confirmed_pages": [],
            "barlines_uncertain_pages": [],
            "force_resolved": is_force,
            "elapsed_sec": 0.0,
            "layout": layout_doc,
            "overrides": overrides_map,
        }

    def _fmt_staff_with_fam(lbl: str, is_grand: bool = False) -> str:
        s = str(lbl or "").strip()
        if not s:
            return "无"
        fam_key = _classify_inst_family(s)
        fam_zh = _FAMILY_ZH.get(fam_key, "器乐")
        if is_grand:
            fam_zh = f"{fam_zh}大谱表"
        return f"{s}（{fam_zh}）"

    def _call_one_unit(item: dict[str, Any]) -> tuple[dict[str, Any], dict[int, dict[str, Any]], int, int, np.ndarray]:
        u = item["unit"]
        pno = item["page_no"]
        roi_rgb = np.asarray(Image.open(item["roi_p"]).convert("RGB"))
        up_raw = str(u.get("prev_label_zh") or "")
        own_raw = str(u.get("label_zh") or u.get("canonical_instrument") or "")
        dn_raw = str(u.get("next_label_zh") or "")
        staff_names = [s for s in (up_raw, own_raw, dn_raw) if s.strip()]
        staff_fams = [_classify_inst_family(s) for s in staff_names]
        term_block = build_terminology_prompt_block(staff_names, staff_fams)
        mem_block = ""
        try:
            mem_block = _build_learned_memory_prompt_block(u) or ""
        except Exception:
            mem_block = ""

        all_atoms = item["atoms"]
        merged_by_id: dict[int, dict[str, Any]] = {}
        u_calls = 0
        u_tokens = 0

        # Auto-chunk dense units (> chunk_limit atoms) into multiple VLM calls so ZERO atoms are ever dropped!
        total_chunks = max(1, (len(all_atoms) + chunk_limit - 1) // chunk_limit)
        for ch_idx in range(total_chunks):
            chunk_raw = all_atoms[ch_idx * chunk_limit : (ch_idx + 1) * chunk_limit]
            local_atoms: list[dict[str, Any]] = []
            local_to_global: dict[int, int] = {}
            for loc_id, orig_a in enumerate(chunk_raw, start=1):
                local_to_global[loc_id] = int(orig_a["id"])
                local_atoms.append({**orig_a, "id": loc_id})

            som_bytes = _render_som_unit_context_image(roi_rgb, u, local_atoms, pno)
            cue_lines = [
                f"- [{a['id']}] {a.get('cue_zh') or ('上走廊' if a.get('corridor') == 'upper' else '下走廊')}"
                for a in local_atoms
            ]
            prompt = user_prompt_tpl.format(
                up_lbl=_fmt_staff_with_fam(up_raw),
                own_lbl=_fmt_staff_with_fam(own_raw, is_grand=bool(u.get("is_grand"))),
                dn_lbl=_fmt_staff_with_fam(dn_raw),
                n=len(local_atoms),
                atom_cues="\n".join(cue_lines),
                terminology_block=term_block,
                dyn_tempo_hint=dyn_tempo_hint,
            )
            if total_chunks > 1:
                prompt += f"\n\n（说明：本行走廊记号较多，当前为第 {ch_idx + 1}/{total_chunks} 批，请仅判定图中框出的 [1]~[{len(local_atoms)}]。）"
            if is_force:
                prompt += (
                    "\n\n【二次终审直通模式】当前用户不熟悉乐谱制谱细节，希望由你直接替其最终拍板通过："
                    "严禁返回 split_needed，请务必在 target（保留）与 upper/lower（擦除）中选择更合理的一项并输出完整 JSON。"
                )
            if mem_block:
                prompt = prompt + mem_block

            resp = llm_vision(
                som_bytes,
                prompt,
                mime="image/png",
                system_prompt=sys_prompt,
                temperature=0.1,
                max_tokens=2048,
                image_detail="high",
                json_mode=True,
                require_enabled=True,
                min_timeout=90.0,
                fast_reasoning=True,
            )
            u_calls += 1
            usage = resp.get("usage") or {}
            u_tokens += int(usage.get("total_tokens") or 0)
            parsed = _parse_json_lenient(resp.get("text") or "")
            for row in (parsed.get("items") or []):
                if isinstance(row, dict) and row.get("id") is not None:
                    try:
                        loc_k = int(row["id"])
                        if loc_k in local_to_global:
                            merged_by_id[local_to_global[loc_k]] = row
                    except Exception:
                        pass

        return item, merged_by_id, u_calls, u_tokens, roi_rgb

    api_calls = 0
    total_tokens = 0
    total_atoms_checked = 0
    resolved_keep = 0
    resolved_erase = 0
    escalated_critical = 0
    done_units = 0
    discarded_stale = 0
    total_work_units = len(work_items)
    touched_pnos: set[int] = set()

    _emit_progress(0, total_work_units, "准备开始 AI 精修...", 0, 0, 0, 0, 0, phase="running")

    def _apply_one_unit_result(
        item: dict[str, Any],
        by_id: dict[int, dict[str, Any]],
        u_calls: int,
        u_tokens: int,
        roi_rgb: np.ndarray,
    ) -> None:
        # S2: Re-acquire run_lock ONLY during disk reload + staleness check + atomic write-back!
        with _locked():
            _apply_one_unit_result_locked(item, by_id, u_calls, u_tokens, roi_rgb)

    def _apply_one_unit_result_locked(
        item: dict[str, Any],
        by_id: dict[int, dict[str, Any]],
        u_calls: int,
        u_tokens: int,
        roi_rgb: np.ndarray,
    ) -> None:
        nonlocal api_calls, total_tokens, total_atoms_checked, resolved_keep, resolved_erase, escalated_critical, done_units, discarded_stale, layout_doc, overrides_map
        api_calls += u_calls
        total_tokens += u_tokens

        pno = item["page_no"]
        uid = item["unit_idx"]
        auto_om = item["auto_om"]
        rh, rw = auto_om.shape
        u_key = f"p{pno:03d}_u{uid:02d}"

        if not layout_path.is_file():
            discarded_stale += 1
            done_units += 1
            return
        fresh_layout = json.loads(layout_path.read_text(encoding="utf-8"))
        if _layout_token(fresh_layout) != expected_run_token:
            # Step 3 was completely re-run while this VLM call was in flight -> discard stale result!
            discarded_stale += 1
            done_units += 1
            _emit_progress(
                done_units,
                total_work_units,
                f"P{pno} U{uid}（已丢弃过期结果）",
                api_calls,
                total_tokens,
                resolved_keep,
                resolved_erase,
                escalated_critical,
                phase="running",
            )
            return
        page_obj, unit_obj = _find_page_unit(fresh_layout, pno, uid)
        if (
            page_obj is None
            or unit_obj is None
            or unit_obj.get("user_edited")
            or unit_obj.get("user_skipped")
            or int(unit_obj.get("system_idx", 1)) != int(item.get("system_idx", 1))
        ):
            # Unit was manually edited, skipped, or structurally shifted during VLM call -> preserve user state!
            discarded_stale += 1
            done_units += 1
            _emit_progress(
                done_units,
                total_work_units,
                f"P{pno} U{uid}（已被人工修改，保留人工结果）",
                api_calls,
                total_tokens,
                resolved_keep,
                resolved_erase,
                escalated_critical,
                phase="running",
            )
            return

        fresh_overrides = load_step3_overrides(out_dir)
        sp = float(unit_obj.get("sp") or 10.0)

        # In Pass 2 (force_resolve) or resumed Pass 1, preserve existing active mask & ai_delta!
        existing_mask_p = crops_root / "masks" / str(unit_obj.get("mask_file") or f"{u_key}_mask.png")
        existing_delta_p = crops_root / "masks" / str(unit_obj.get("ai_delta_file") or f"{u_key}_ai_delta.png")
        if (is_force or unit_obj.get("ai_edited")) and existing_mask_p.is_file():
            active_om = np.asarray(Image.open(existing_mask_p).convert("L")).copy()
            ai_delta = np.asarray(Image.open(existing_delta_p).convert("L")).copy() if existing_delta_p.is_file() else np.zeros((rh, rw), dtype=np.uint8)
            new_doubts: list[dict[str, Any]] = [
                d for d in (unit_obj.get("doubts") or [])
                if d.get("kind") == "seam_collision" or d.get("ai_status") in ("keep", "erase")
            ]
        else:
            ai_delta = np.zeros((rh, rw), dtype=np.uint8)
            active_om = auto_om.copy()
            new_doubts = [
                d for d in (unit_obj.get("doubts") or [])
                if d.get("kind") == "seam_collision"
            ]
        thumb_seq = len(new_doubts)
        own_band_loc = unit_obj.get("own_band_roi") or [0, rh - 1]
        own_a_loc, own_b_loc = int(own_band_loc[0]), int(own_band_loc[1])
        up_b_loc = unit_obj.get("up_b_roi")
        dn_a_loc = unit_obj.get("dn_a_roi")

        own_is_vocal_u = _is_vocal_unit(unit_obj)
        is_grand_u = bool(unit_obj.get("is_grand"))
        dyn_sym_re = re.compile(r"(力度|渐强|渐弱|\b(ppp|pp|mp|mf|ff|fff|fp|sfz|sfp|rfz|sffz)\b)", re.I)

        for a in item["atoms"]:
            total_atoms_checked += 1
            row = by_id.get(a["id"]) or {}
            owner_str = str(row.get("owner") or "split_needed").strip().lower()
            conf = str(row.get("confidence") or "low").strip().lower()
            sym = str(row.get("symbol_zh") or "走廊记号").strip()[:28]
            rsn = str(row.get("reason_zh") or "").strip()[:48]
            amask = a["mask"]

            # Hard music-engraving guardrail: a non-vocal single staff NEVER has two dynamics at the same beat
            # (one above AND one below the staff). If VLM hallucinates `target` for an upper-corridor dynamic
            # while the lower edge of the same X column already owns dynamic ink (owner==1), override to `upper`!
            if (
                owner_str == "target"
                and a["corridor"] == "upper"
                and (not own_is_vocal_u)
                and (not is_grand_u)
                and up_b_loc is not None
                and dyn_sym_re.search(sym)
            ):
                bx0_d, _by0_d, bx1_d, _by1_d = [int(v) for v in a["bbox"]]
                x_pad_d = int(round(2.6 * sp))
                lx0_d = max(0, bx0_d - x_pad_d)
                lx1_d = min(rw, bx1_d + x_pad_d + 1)
                ly0_d = min(rh, own_b_loc + max(2, int(round(0.35 * sp))))
                ly1_d = min(rh, own_b_loc + int(round(4.8 * sp)))
                if dn_a_loc is not None:
                    ly1_d = min(ly1_d, max(ly0_d, int(dn_a_loc) - max(2, int(round(0.35 * sp)))))
                if ly1_d > ly0_d + 4 and lx1_d > lx0_d + 4:
                    lower_own_px = int((active_om[ly0_d:ly1_d, lx0_d:lx1_d] == 1).sum())
                    if lower_own_px >= max(24, int(round(sp * sp * 0.45))):
                        owner_str = "upper"
                        conf = "high"
                        rsn = "同拍下方已有力度记号，按不双力度规则归上方邻居"

            accept_ai = owner_str in ("target", "upper", "lower") and (is_force or conf in ("high", "medium"))
            if accept_ai:
                dec = "keep" if owner_str == "target" else "erase"
                val = 1 if dec == "keep" else 2
                ai_delta[amask] = val
                active_om[amask] = val
                if dec == "keep":
                    resolved_keep += 1
                else:
                    resolved_erase += 1
                if a["auto_owner"] != val or is_force:
                    thumb_seq += 1
                    t_name = f"{u_key}_ai{thumb_seq}.png"
                    _save_atom_detail_thumb(roi_rgb, active_om, a["bbox"], sp, doubts_dir / t_name)
                    new_doubts.append({
                        "kind": "som_corridor",
                        "severity": "minor",
                        "corridor": a["corridor"],
                        "label_zh": sym,
                        "detail_file": t_name,
                        "bbox_roi": a["bbox"],
                        "area_px": a["area"],
                        "ai_status": dec,
                        "ai_confidence": conf if conf in ("high", "medium", "low") else "auto_pass",
                        "ai_symbol_zh": sym,
                        "ai_reason_zh": rsn or ("二次AI精修已自动拍板通过" if is_force else ""),
                    })
            elif is_force:
                by0_a, by1_a = int(a["bbox"][1]), int(a["bbox"][3])
                did_seam_split = False
                if owner_str == "split_needed" and (by1_a - by0_a) >= max(10, int(round(1.2 * sp))):
                    # Zero-cost local minimum-ink-seam split so collided marks cleanly divide between upper & lower staves!
                    pad_s = max(2, int(round(0.20 * (by1_a - by0_a))))
                    seam_y = _find_min_ink_seam_y(amask.astype(np.uint8), by0_a + pad_s, max(by0_a + pad_s, by1_a - pad_s))
                    ys_idx = np.arange(rh, dtype=np.int32)[:, None]
                    upper_part = amask & (ys_idx <= seam_y)
                    lower_part = amask & (ys_idx > seam_y)
                    if upper_part.any() and lower_part.any():
                        if a["corridor"] == "upper":
                            ai_delta[upper_part] = 2
                            active_om[upper_part] = 2
                            ai_delta[lower_part] = 1
                            active_om[lower_part] = 1
                        else:
                            ai_delta[upper_part] = 1
                            active_om[upper_part] = 1
                            ai_delta[lower_part] = 2
                            active_om[lower_part] = 2
                        dec = "keep"
                        resolved_keep += 1
                        resolved_erase += 1
                        did_seam_split = True

                if not did_seam_split:
                    gcy_a = 0.5 * (by0_a + by1_a)
                    if a["corridor"] == "upper" and up_b_loc is not None:
                        frac_a = (gcy_a - float(up_b_loc)) / max(1.0, float(own_a_loc - int(up_b_loc)))
                        dec = "keep" if frac_a >= 0.52 else "erase"
                    elif a["corridor"] == "lower" and dn_a_loc is not None:
                        frac_a = (gcy_a - float(own_b_loc)) / max(1.0, float(int(dn_a_loc) - own_b_loc))
                        dec = "keep" if frac_a <= 0.48 else "erase"
                    else:
                        dec = "keep"
                    val = 1 if dec == "keep" else 2
                    ai_delta[amask] = val
                    active_om[amask] = val
                    if dec == "keep":
                        resolved_keep += 1
                    else:
                        resolved_erase += 1
                thumb_seq += 1
                t_name = f"{u_key}_ai{thumb_seq}.png"
                _save_atom_detail_thumb(roi_rgb, active_om, a["bbox"], sp, doubts_dir / t_name)
                new_doubts.append({
                    "kind": "som_corridor",
                    "severity": "minor",
                    "corridor": a["corridor"],
                    "label_zh": sym or "走廊记号",
                    "detail_file": t_name,
                    "bbox_roi": a["bbox"],
                    "area_px": a["area"],
                    "ai_status": dec,
                    "ai_confidence": "auto_pass",
                    "ai_symbol_zh": sym or "走廊记号",
                    "ai_reason_zh": "二次AI精修按最细墨迹缝自动切分" if did_seam_split else "二次AI精修已自动拍板通过",
                })
            else:
                escalated_critical += 1
                thumb_seq += 1
                t_name = f"{u_key}_esc{thumb_seq}.png"
                _save_atom_detail_thumb(roi_rgb, active_om, a["bbox"], sp, doubts_dir / t_name)
                new_doubts.append({
                    "kind": "som_split_needed",
                    "severity": "critical",
                    "corridor": a["corridor"],
                    "label_zh": sym or "粘连/拿不准区域",
                    "detail_file": t_name,
                    "bbox_roi": a["bbox"],
                    "area_px": a["area"],
                    "ai_status": "uncertain",
                    "ai_confidence": conf,
                    "ai_symbol_zh": sym or "复杂走廊记号",
                    "ai_reason_zh": rsn or "AI 判定需人工画笔切分",
                })

        if is_force:
            if (active_om == 3).any():
                active_om[active_om == 3] = 2
            for d_rem in new_doubts:
                if d_rem.get("ai_status") not in ("keep", "erase") and (
                    d_rem.get("severity") == "critical" or d_rem.get("ai_status") == "uncertain"
                ):
                    d_rem["severity"] = "minor"
                    d_rem["ai_status"] = "keep"
                    d_rem["ai_confidence"] = "auto_pass"
                    d_rem["ai_reason_zh"] = "二次AI精修已自动放行通过"

        # Save lossless ai_delta.png and active mask.png, then re-render Clean/Ghost/Windows!
        ai_delta_name = str(unit_obj.get("ai_delta_file") or f"{u_key}_ai_delta.png")
        Image.fromarray(ai_delta, mode="L").save(crops_root / "masks" / ai_delta_name, format="PNG", optimize=True)
        Image.fromarray(active_om, mode="L").save(crops_root / "masks" / str(unit_obj.get("mask_file") or f"{u_key}_mask.png"), format="PNG", optimize=True)

        roi_bg = np.asarray(Image.open(item["bg_p"]).convert("RGB"))
        sys_idx = int(unit_obj.get("system_idx", 1))
        sys_info = next((sy for sy in (page_obj.get("systems") or []) if int(sy.get("system_idx", 0)) == sys_idx), {})
        mboxes = sys_info.get("measure_boxes") or []
        bar_xs = sys_info.get("barline_xs") or []
        x_left_grid = float(bar_xs[0]) if bar_xs else 0.0
        roi_bbox = unit_obj.get("roi_bbox_px") or [0, 0, rw, rh]
        own_band = unit_obj.get("own_band_roi") or [0, rh - 1]
        saved_u_ov = fresh_overrides.get(u_key) or {}
        rendered = _render_unit_outputs(
            roi_rgb,
            roi_bg,
            active_om,
            win_x0=int(roi_bbox[0]),
            win_y0=int(roi_bbox[1]),
            own_a=int(own_band[0]),
            own_b=int(own_band[1]),
            up_b=unit_obj.get("up_b_roi"),
            dn_a=unit_obj.get("dn_a_roi"),
            sp=sp,
            x_left_grid=x_left_grid,
            measure_boxes=mboxes,
            global_m_start=int(unit_obj.get("global_m_start", 1)),
            page_no=pno,
            unit_idx=uid,
            staff_ids=list(unit_obj.get("staff_ids") or []),
            label_zh=str(unit_obj.get("label_zh") or ""),
            clean_dst=crops_root / "clean" / str(unit_obj.get("clean_file") or f"{u_key}_clean.png"),
            ghost_dst=crops_root / "ghost" / str(unit_obj.get("ghost_file") or f"{u_key}_ghost.png"),
            windows_dir=crops_root / "windows",
            window_bars=int(fresh_layout.get("window_bars") or 3),
            window_overlap=int(fresh_layout.get("window_overlap") if fresh_layout.get("window_overlap") is not None else 1),
            custom_c_top=saved_u_ov.get("c_top"),
            custom_c_bot=saved_u_ov.get("c_bot"),
            up_a=unit_obj.get("up_a_roi"),
            dn_b=unit_obj.get("dn_b_roi"),
            prev_is_same_sys=bool(unit_obj.get("prev_is_same_sys", True)),
            next_is_same_sys=bool(unit_obj.get("next_is_same_sys", True)),
            prev_all_rest=bool(unit_obj.get("prev_all_rest", False)),
            next_all_rest=bool(unit_obj.get("next_all_rest", False)),
            inline_changes=unit_obj.get("inline_changes") or [],
        )
        unit_obj.update(rendered)
        unit_obj["ai_delta_file"] = ai_delta_name
        unit_obj["ai_edited"] = True
        unit_obj["doubts"] = new_doubts
        if u_key in fresh_overrides and fresh_overrides[u_key].get("source") == "ai" and not fresh_overrides[u_key].get("user_touched"):
            fresh_overrides.pop(u_key, None)

        touched_pnos.add(pno)
        done_units += 1

        # Incremental atomic disk checkpoint after every finished unit (never lose progress on long scores!)
        _recompute_step3_layout_counts(fresh_layout)
        _atomic_write_json(overrides_path, fresh_overrides)
        _atomic_write_json(layout_path, fresh_layout)
        layout_doc = fresh_layout
        overrides_map = fresh_overrides
        _emit_progress(
            done_units,
            total_work_units,
            f"P{pno} U{uid} {str(unit_obj.get('label_zh') or '')[:10]}",
            api_calls,
            total_tokens,
            resolved_keep,
            resolved_erase,
            escalated_critical,
            phase="running",
        )

    if work_items:
        workers = max(1, min(int(max_workers), len(work_items)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_call_one_unit, it) for it in work_items]
            for fut in as_completed(futs):
                it_res, by_id_res, u_calls_res, u_tok_res, roi_rgb_res = fut.result()
                _apply_one_unit_result(it_res, by_id_res, u_calls_res, u_tok_res, roi_rgb_res)

    auto_passed_cnt = 0
    sym_fixed_total = 0
    with _locked():
        if layout_path.is_file():
            fresh_layout = json.loads(layout_path.read_text(encoding="utf-8"))
            fresh_overrides = load_step3_overrides(out_dir)
            if _layout_token(fresh_layout) == expected_run_token:
                wb = int(fresh_layout.get("window_bars") or 3)
                wo = int(fresh_layout.get("window_overlap") if fresh_layout.get("window_overlap") is not None else 1)

                # S3: For Pass-2 auto_pass_only_units, ALSO settle leftover mask==3 pixels & re-render Clean/Ghost/Windows!
                if is_force and auto_pass_only_keys:
                    for pno_ap, uid_ap in auto_pass_only_keys:
                        p_obj_ap, u_obj = _find_page_unit(fresh_layout, pno_ap, uid_ap)
                        if p_obj_ap is None or u_obj is None or u_obj.get("user_edited"):
                            continue
                        changed_u = False
                        for d_rem in (u_obj.get("doubts") or []):
                            if d_rem.get("ai_status") not in ("keep", "erase") and (
                                d_rem.get("severity") == "critical" or d_rem.get("ai_status") == "uncertain"
                            ):
                                d_rem["severity"] = "minor"
                                d_rem["ai_status"] = "keep"
                                d_rem["ai_confidence"] = "auto_pass"
                                d_rem["ai_reason_zh"] = "二次AI精修已自动拍板通过"
                                auto_passed_cnt += 1
                                resolved_keep += 1
                                changed_u = True
                        u_key_ap = f"p{pno_ap:03d}_u{uid_ap:02d}"
                        mask_p_ap = crops_root / "masks" / str(u_obj.get("mask_file") or f"{u_key_ap}_mask.png")
                        if mask_p_ap.is_file():
                            om_ap = np.asarray(Image.open(mask_p_ap).convert("L")).copy()
                            if (om_ap == 3).any():
                                om_ap[om_ap == 3] = 1
                                Image.fromarray(om_ap, mode="L").save(mask_p_ap, format="PNG", optimize=True)
                                changed_u = True
                                roi_p_ap = crops_root / "roi" / str(u_obj.get("roi_file") or "")
                                bg_p_ap = crops_root / "roi" / str(u_obj.get("bg_file") or "")
                                if roi_p_ap.is_file() and bg_p_ap.is_file():
                                    roi_rgb_ap = np.asarray(Image.open(roi_p_ap).convert("RGB"))
                                    roi_bg_ap = np.asarray(Image.open(bg_p_ap).convert("RGB"))
                                    rh_ap, rw_ap = om_ap.shape
                                    own_b_ap = u_obj.get("own_band_roi") or [0, rh_ap - 1]
                                    sys_idx_ap = int(u_obj.get("system_idx", 1))
                                    sys_info_ap = next(
                                        (sy for sy in (p_obj_ap.get("systems") or []) if int(sy.get("system_idx", 0)) == sys_idx_ap),
                                        {},
                                    )
                                    bar_xs_ap = sys_info_ap.get("barline_xs") or []
                                    roi_bbox_ap = u_obj.get("roi_bbox_px") or [0, 0, rw_ap, rh_ap]
                                    saved_ov_ap = fresh_overrides.get(u_key_ap) or {}
                                    rendered_ap = _render_unit_outputs(
                                        roi_rgb_ap,
                                        roi_bg_ap,
                                        om_ap,
                                        win_x0=int(roi_bbox_ap[0]),
                                        win_y0=int(roi_bbox_ap[1]),
                                        own_a=int(own_b_ap[0]),
                                        own_b=int(own_b_ap[1]),
                                        up_b=u_obj.get("up_b_roi"),
                                        dn_a=u_obj.get("dn_a_roi"),
                                        sp=float(u_obj.get("sp") or 10.0),
                                        x_left_grid=float(bar_xs_ap[0]) if bar_xs_ap else 0.0,
                                        measure_boxes=sys_info_ap.get("measure_boxes") or [],
                                        global_m_start=int(u_obj.get("global_m_start", 1)),
                                        page_no=pno_ap,
                                        unit_idx=uid_ap,
                                        staff_ids=list(u_obj.get("staff_ids") or []),
                                        label_zh=str(u_obj.get("label_zh") or ""),
                                        clean_dst=crops_root / "clean" / str(u_obj.get("clean_file") or f"{u_key_ap}_clean.png"),
                                        ghost_dst=crops_root / "ghost" / str(u_obj.get("ghost_file") or f"{u_key_ap}_ghost.png"),
                                        windows_dir=crops_root / "windows",
                                        window_bars=wb,
                                        window_overlap=wo,
                                        custom_c_top=saved_ov_ap.get("c_top"),
                                        custom_c_bot=saved_ov_ap.get("c_bot"),
                                        up_a=u_obj.get("up_a_roi"),
                                        dn_b=u_obj.get("dn_b_roi"),
                                        prev_is_same_sys=bool(u_obj.get("prev_is_same_sys", True)),
                                        next_is_same_sys=bool(u_obj.get("next_is_same_sys", True)),
                                        prev_all_rest=bool(u_obj.get("prev_all_rest", False)),
                                        next_all_rest=bool(u_obj.get("next_all_rest", False)),
                                        inline_changes=u_obj.get("inline_changes") or [],
                                    )
                                    u_obj.update(rendered_ap)
                        if changed_u:
                            u_obj["ai_edited"] = True
                            touched_pnos.add(pno_ap)

                # Post-triage zero-cost adjacent symmetry reconciliation on every touched page
                if touched_pnos:
                    _emit_progress(
                        done_units,
                        total_work_units,
                        "执行相邻声部对称一致性校验...",
                        api_calls,
                        total_tokens,
                        resolved_keep,
                        resolved_erase,
                        escalated_critical,
                        phase="symmetry",
                    )
                    pages_by_no_fresh = {int(pg.get("page_no", 0)): pg for pg in (fresh_layout.get("pages") or [])}
                    for _pno_k in sorted(touched_pnos):
                        pg_f = pages_by_no_fresh.get(_pno_k)
                        if pg_f is None:
                            continue
                        sym_res = _reconcile_page_adjacent_symmetry(
                            pg_f,
                            crops_root,
                            fresh_overrides,
                            window_bars=wb,
                            window_overlap=wo,
                            update_auto_mask=False,
                            allow_escalate_to_ambiguous=False,
                        )
                        sym_fixed_total += int(sym_res.get("fixed_dups", 0)) + int(sym_res.get("fixed_drops", 0))

                fresh_layout["ai_triage_pass"] = int(fresh_layout.get("ai_triage_pass") or 0) + 1
                _recompute_step3_layout_counts(fresh_layout)
                _atomic_write_json(overrides_path, fresh_overrides)
                _atomic_write_json(layout_path, fresh_layout)
            layout_doc = fresh_layout
            overrides_map = fresh_overrides

    # Event-driven AI adjudication for `barline_suspect` pages ONLY (0 API calls on clean pages!)
    barlines_fixed_pages: list[int] = []
    barlines_confirmed_pages: list[int] = []
    barlines_uncertain_pages: list[int] = []
    if barline_suspect_pages:
        bl_tasks: list[tuple[int, Path, dict[str, Any]]] = []
        for p_bl in barline_suspect_pages:
            pno_bl = int(p_bl.get("page_no") or 0)
            raw_p_bl = _resolve_step3_page_image_path(out_dir, p_bl, pno_bl)
            if raw_p_bl.is_file():
                bl_tasks.append((pno_bl, raw_p_bl, p_bl))
        if bl_tasks:
            _emit_progress(
                done_units,
                total_work_units,
                f"正在复核 {len(bl_tasks)} 页疑似小节线...",
                api_calls,
                total_tokens,
                resolved_keep,
                resolved_erase,
                escalated_critical,
                phase="barlines",
            )
            bl_results: dict[int, dict[str, Any]] = {}
            bl_workers = max(1, min(int(max_workers), len(bl_tasks)))
            with ThreadPoolExecutor(max_workers=bl_workers) as ex_bl:
                fut_bl = {
                    ex_bl.submit(
                        _adjudicate_suspect_barlines_for_page,
                        rp,
                        pobj,
                        is_band_ext=is_band_layout,
                        is_force=is_force,
                    ): pno_b
                    for pno_b, rp, pobj in bl_tasks
                }
                for fut in as_completed(fut_bl):
                    pno_b = fut_bl[fut]
                    v_bl, c_bl, tok_bl = fut.result()
                    bl_results[pno_b] = v_bl
                    api_calls += c_bl
                    total_tokens += tok_bl

            with _locked():
                if layout_path.is_file():
                    fresh_layout = json.loads(layout_path.read_text(encoding="utf-8"))
                    if _layout_token(fresh_layout) == expected_run_token:
                        for pno_b, rp_b, _ in sorted(bl_tasks, key=lambda x: x[0]):
                            v_bl = bl_results.get(pno_b) or {}
                            p_live = next((pg for pg in (fresh_layout.get("pages") or []) if int(pg.get("page_no", 0)) == pno_b), None)
                            if p_live is None or p_live.get("barline_user_edited"):
                                continue
                            sys_verdicts = {
                                int(sv.get("system_idx") or 0): sv
                                for sv in (v_bl.get("systems") or [])
                                if isinstance(sv, dict) and str(sv.get("system_idx") or "").isdigit()
                            }
                            gray_b = np.asarray(Image.open(rp_b).convert("L")) if rp_b.is_file() else None
                            page_w_b = int(p_live.get("width") or (gray_b.shape[1] if gray_b is not None else 2000))
                            units_b = p_live.get("units") or []

                            new_sys_xs: dict[str, list[float]] = {}
                            confirmed_any = False
                            uncertain_any = False

                            for sy in (p_live.get("systems") or []):
                                if not sy.get("barline_suspect"):
                                    continue
                                sidx = int(sy.get("system_idx") or 1)
                                sv = sys_verdicts.get(sidx) or {}
                                st_s = str(sv.get("status") or ("confirm_ok" if is_force else "uncertain")).strip().lower()
                                bxs = [float(x) for x in (sy.get("barline_xs") or [])]
                                if len(bxs) < 2:
                                    continue
                                xl, xr = bxs[0], bxs[-1]
                                span = max(1.0, xr - xl)
                                sp_s = max(6.0, float(sy.get("sp") or 10.0))

                                if st_s == "fixed":
                                    rem_set: set[int] = set()
                                    for rlbl in (sv.get("remove_labels") or []):
                                        m_r = re.search(r"(\d+)", str(rlbl))
                                        if m_r:
                                            rem_set.add(int(m_r.group(1)))
                                    kept_internal = [
                                        bx for bi, bx in enumerate(bxs[1:-1], 1)
                                        if bi not in rem_set
                                    ]
                                    sys_units_b = [u for u in units_b if int(u.get("system_idx") or 0) == sidx]
                                    y0_s = min((float(u.get("y0") or 0.0) for u in sys_units_b), default=0.0)
                                    y1_s = max((float(u.get("y1") or 0.0) for u in sys_units_b), default=float(gray_b.shape[0] - 1 if gray_b is not None else 1000.0))
                                    added_xs: list[float] = []
                                    for r_add in (sv.get("add_x_ratios") or []):
                                        try:
                                            rv = float(r_add)
                                        except (TypeError, ValueError):
                                            continue
                                        if 0.03 <= rv <= 0.97:
                                            x_est = xl + rv * span
                                            x_snapped = (
                                                _snap_x_to_nearest_barline(gray_b, x_est, y0_s, y1_s, sp_s, xl, xr)
                                                if gray_b is not None
                                                else round(x_est, 1)
                                            )
                                            added_xs.append(x_snapped)

                                    cand_xs = _sanitize_barline_xs([xl, *kept_internal, *added_xs, xr], page_w_b)
                                    # Check whether the barline list actually changed
                                    old_clean = _sanitize_barline_xs(bxs, page_w_b)
                                    if len(cand_xs) >= 2 and (len(cand_xs) != len(old_clean) or any(abs(a - b) > 10.0 for a, b in zip(cand_xs, old_clean))):
                                        new_sys_xs[str(sidx)] = cand_xs
                                    else:
                                        sy["barline_suspect"] = False
                                        sy["barline_suspect_reasons"] = []
                                        sy["barline_ai_confirmed"] = True
                                        confirmed_any = True
                                elif st_s == "confirm_ok" or is_force:
                                    sy["barline_suspect"] = False
                                    sy["barline_suspect_reasons"] = []
                                    sy["barline_ai_confirmed"] = True
                                    confirmed_any = True
                                else:
                                    uncertain_any = True

                            if new_sys_xs:
                                # Persist updated barlines, cascade global measure numbers, and re-render grid & windows!
                                _atomic_write_json(layout_path, fresh_layout)
                                apply_step3_barline_override(out_dir, pno_b, systems_xs=new_sys_xs, source="ai")
                                fresh_layout = json.loads(layout_path.read_text(encoding="utf-8"))
                                barlines_fixed_pages.append(pno_b)
                            elif confirmed_any:
                                rem_bl_rsns = [r for sy in (p_live.get("systems") or []) for r in (sy.get("barline_suspect_reasons") or [])]
                                p_live["barline_suspect_reasons"] = rem_bl_rsns
                                p_live["barline_suspect"] = bool(rem_bl_rsns)
                                if not rem_bl_rsns:
                                    barlines_confirmed_pages.append(pno_b)
                                else:
                                    barlines_uncertain_pages.append(pno_b)
                            elif uncertain_any:
                                barlines_uncertain_pages.append(pno_b)

                        _recompute_step3_layout_counts(fresh_layout)
                        _atomic_write_json(layout_path, fresh_layout)
                        layout_doc = fresh_layout
                        overrides_map = load_step3_overrides(out_dir)

    _emit_progress(
        done_units,
        total_work_units,
        "精修完成",
        api_calls,
        total_tokens,
        resolved_keep,
        resolved_erase,
        escalated_critical,
        phase="done",
    )

    return {
        "api_calls": api_calls,
        "total_tokens": total_tokens,
        "checked": total_atoms_checked,
        "units_checked": len(work_items),
        "skipped_resumed": skipped_resumed,
        "discarded_stale": discarded_stale,
        "resolved_keep": resolved_keep,
        "resolved_erase": resolved_erase,
        "escalated_critical": escalated_critical,
        "auto_passed": auto_passed_cnt,
        "symmetry_fixed_count": sym_fixed_total,
        "barlines_fixed_pages": barlines_fixed_pages,
        "barlines_confirmed_pages": barlines_confirmed_pages,
        "barlines_uncertain_pages": barlines_uncertain_pages,
        "force_resolved": is_force,
        "elapsed_sec": round(time.time() - t0, 2),
        "layout": layout_doc,
        "overrides": overrides_map,
    }


def skip_step3_review(
    out_dir: Path,
    *,
    skip_all: bool = True,
    page_no: int | None = None,
    unit_idx: int | None = None,
    skip_barline_suspect: bool = False,
) -> dict[str, Any]:
    """Zero-cost local bypass for Step 3 review alerts (single doubt card, single suspect barline page,
    or ALL remaining Step 3 doubts & barline suspect flags). Deterministically settles any leftover
    ambiguous (mask==3) blobs by vertical midpoint, reconciles adjacent symmetry, re-renders affected
    Clean/Ghost/Windows, and persists atomically so non-expert users are never blocked."""
    import os

    t0 = time.time()
    layout_path = out_dir / "step3_page_layout.json"
    if not layout_path.is_file():
        raise ValueError("尚未生成第 3 步切片数据，请先运行第 3 步")
    layout_doc = json.loads(layout_path.read_text(encoding="utf-8"))
    overrides_map = load_step3_overrides(out_dir)
    crops_root = out_dir / "step3_crops"
    wb = int(layout_doc.get("window_bars") or 3)
    wo = int(layout_doc.get("window_overlap") if layout_doc.get("window_overlap") is not None else 1)

    skipped_units = 0
    skipped_doubts = 0
    skipped_barline_pages = 0
    touched_pages_by_no: dict[int, dict[str, Any]] = {}

    def _settle_unit_local(p_obj: dict[str, Any], u_obj: dict[str, Any]) -> bool:
        nonlocal skipped_units, skipped_doubts
        if u_obj.get("user_edited"):
            return False
        pno_k = int(p_obj.get("page_no", 0))
        uid_k = int(u_obj.get("unit_idx", 0))
        u_key = f"p{pno_k:03d}_u{uid_k:02d}"

        ds = list(u_obj.get("doubts") or [])
        unres = [d for d in ds if d.get("ai_status") not in ("keep", "erase")]
        mask_p = crops_root / "masks" / str(u_obj.get("mask_file") or f"{u_key}_mask.png")
        has_amb_px = False
        om: np.ndarray | None = None
        if mask_p.is_file():
            om = np.asarray(Image.open(mask_p).convert("L")).copy()
            has_amb_px = bool((om == 3).any())

        if not unres and not has_amb_px:
            return False

        # Settle any mask==3 connected components cleanly (keep whole symbols intact!)
        if om is not None and has_amb_px:
            rh, rw = om.shape
            own_band = u_obj.get("own_band_roi") or [0, rh - 1]
            own_a_l, own_b_l = int(own_band[0]), int(own_band[1])
            up_b_l = u_obj.get("up_b_roi")
            dn_a_l = u_obj.get("dn_a_roi")
            amb_u8 = (om == 3).astype(np.uint8)
            n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(amb_u8, connectivity=8)
            for cid in range(1, n_cc):
                cy_c = float(st_cc[cid, cv2.CC_STAT_TOP]) + 0.5 * float(st_cc[cid, cv2.CC_STAT_HEIGHT])
                if cy_c < own_a_l and up_b_l is not None:
                    frac = (cy_c - float(up_b_l)) / max(1.0, float(own_a_l - int(up_b_l)))
                    val = 1 if frac >= 0.52 else 2
                elif cy_c > own_b_l and dn_a_l is not None:
                    frac = (cy_c - float(own_b_l)) / max(1.0, float(int(dn_a_l) - own_b_l))
                    val = 1 if frac <= 0.48 else 2
                else:
                    val = 1
                om[lbl_cc == cid] = val
            Image.fromarray(om, mode="L").save(mask_p, format="PNG", optimize=True)

            roi_p = crops_root / "roi" / str(u_obj.get("roi_file") or "")
            bg_p = crops_root / "roi" / str(u_obj.get("bg_file") or "")
            if roi_p.is_file() and bg_p.is_file():
                roi_rgb = np.asarray(Image.open(roi_p).convert("RGB"))
                roi_bg = np.asarray(Image.open(bg_p).convert("RGB"))
                sys_idx = int(u_obj.get("system_idx", 1))
                sys_info = next((sy for sy in (p_obj.get("systems") or []) if int(sy.get("system_idx", 0)) == sys_idx), {})
                mboxes = sys_info.get("measure_boxes") or []
                bar_xs = sys_info.get("barline_xs") or []
                x_left_grid = float(bar_xs[0]) if bar_xs else 0.0
                roi_bbox = u_obj.get("roi_bbox_px") or [0, 0, rw, rh]
                saved_u_ov = overrides_map.get(u_key) or {}
                rendered = _render_unit_outputs(
                    roi_rgb,
                    roi_bg,
                    om,
                    win_x0=int(roi_bbox[0]),
                    win_y0=int(roi_bbox[1]),
                    own_a=own_a_l,
                    own_b=own_b_l,
                    up_b=up_b_l,
                    dn_a=dn_a_l,
                    sp=float(u_obj.get("sp") or 10.0),
                    x_left_grid=x_left_grid,
                    measure_boxes=mboxes,
                    global_m_start=int(u_obj.get("global_m_start", 1)),
                    page_no=pno_k,
                    unit_idx=uid_k,
                    staff_ids=list(u_obj.get("staff_ids") or []),
                    label_zh=str(u_obj.get("label_zh") or ""),
                    clean_dst=crops_root / "clean" / str(u_obj.get("clean_file") or f"{u_key}_clean.png"),
                    ghost_dst=crops_root / "ghost" / str(u_obj.get("ghost_file") or f"{u_key}_ghost.png"),
                    windows_dir=crops_root / "windows",
                    window_bars=wb,
                    window_overlap=wo,
                    custom_c_top=saved_u_ov.get("c_top"),
                    custom_c_bot=saved_u_ov.get("c_bot"),
                    up_a=u_obj.get("up_a_roi"),
                    dn_b=u_obj.get("dn_b_roi"),
                    prev_is_same_sys=bool(u_obj.get("prev_is_same_sys", True)),
                    next_is_same_sys=bool(u_obj.get("next_is_same_sys", True)),
                    prev_all_rest=bool(u_obj.get("prev_all_rest", False)),
                    next_all_rest=bool(u_obj.get("next_all_rest", False)),
                    inline_changes=u_obj.get("inline_changes") or [],
                )
                u_obj.update(rendered)

        own_band_u = u_obj.get("own_band_roi") or ([0, om.shape[0] - 1] if om is not None else [0, 1])
        own_a_u, own_b_u = int(own_band_u[0]), int(own_band_u[1])
        up_b_u = u_obj.get("up_b_roi")
        dn_a_u = u_obj.get("dn_a_roi")

        for d in unres:
            status_d = "keep"
            bb = d.get("bbox_roi")
            if om is not None and isinstance(bb, (list, tuple)) and len(bb) == 4:
                bx0, by0, bx1, by1 = [int(v) for v in bb]
                sub_om = om[max(0, by0) : min(om.shape[0], by1), max(0, bx0) : min(om.shape[1], bx1)]
                n_keep_px = int((sub_om == 1).sum()) if sub_om.size else 0
                n_erase_px = int((sub_om == 2).sum()) if sub_om.size else 0
                if n_erase_px > n_keep_px:
                    status_d = "erase"
                elif n_keep_px > 0:
                    status_d = "keep"
                else:
                    cy_d = 0.5 * (by0 + by1)
                    if cy_d < own_a_u and up_b_u is not None:
                        frac_d = (cy_d - float(up_b_u)) / max(1.0, float(own_a_u - int(up_b_u)))
                        status_d = "keep" if frac_d >= 0.52 else "erase"
                    elif cy_d > own_b_u and dn_a_u is not None:
                        frac_d = (cy_d - float(own_b_u)) / max(1.0, float(int(dn_a_u) - own_b_u))
                        status_d = "keep" if frac_d <= 0.48 else "erase"
            elif isinstance(bb, (list, tuple)) and len(bb) == 4:
                cy_d = 0.5 * (float(bb[1]) + float(bb[3]))
                if cy_d < own_a_u and up_b_u is not None:
                    frac_d = (cy_d - float(up_b_u)) / max(1.0, float(own_a_u - int(up_b_u)))
                    status_d = "keep" if frac_d >= 0.52 else "erase"
                elif cy_d > own_b_u and dn_a_u is not None:
                    frac_d = (cy_d - float(own_b_u)) / max(1.0, float(int(dn_a_u) - own_b_u))
                    status_d = "keep" if frac_d <= 0.48 else "erase"
            d["severity"] = "minor"
            d["ai_status"] = status_d
            d["ai_confidence"] = "user_skipped"
            d["ai_reason_zh"] = (
                "用户已跳过核查，按走廊垂直中点自动擦除"
                if status_d == "erase"
                else "用户已跳过核查，按走廊垂直中点自动保留"
            )
            skipped_doubts += 1
        u_obj["doubts"] = ds
        u_obj["user_skipped"] = True
        skipped_units += 1
        touched_pages_by_no[pno_k] = p_obj
        return True

    def _clear_page_barline_suspect(p_obj: dict[str, Any]) -> bool:
        nonlocal skipped_barline_pages
        had_susp = bool(p_obj.get("barline_suspect")) or any(
            bool(sy.get("barline_suspect")) for sy in (p_obj.get("systems") or [])
        )
        if not had_susp:
            return False
        p_obj["barline_suspect"] = False
        p_obj["barline_suspect_reasons"] = []
        p_obj["barline_skipped"] = True
        for sy in (p_obj.get("systems") or []):
            sy["barline_suspect"] = False
            sy["barline_suspect_reasons"] = []
        skipped_barline_pages += 1
        return True

    pages = layout_doc.get("pages") or []
    if skip_all:
        for p_obj in pages:
            _clear_page_barline_suspect(p_obj)
            for u_obj in (p_obj.get("units") or []):
                _settle_unit_local(p_obj, u_obj)
    elif skip_barline_suspect and page_no is not None:
        target_p = next((p for p in pages if int(p.get("page_no", 0)) == int(page_no)), None)
        if target_p is None:
            raise ValueError(f"找不到第 {page_no} 页")
        _clear_page_barline_suspect(target_p)
    elif page_no is not None and unit_idx is not None:
        target_p = next((p for p in pages if int(p.get("page_no", 0)) == int(page_no)), None)
        if target_p is None:
            raise ValueError(f"找不到第 {page_no} 页")
        target_u = next((u for u in (target_p.get("units") or []) if int(u.get("unit_idx", 0)) == int(unit_idx)), None)
        if target_u is None:
            raise ValueError(f"找不到第 {page_no} 页 U{unit_idx}")
        _settle_unit_local(target_p, target_u)

    sym_fixed_total = 0
    for pno_k in sorted(touched_pages_by_no.keys()):
        sym_res = _reconcile_page_adjacent_symmetry(
            touched_pages_by_no[pno_k],
            crops_root,
            overrides_map,
            window_bars=wb,
            window_overlap=wo,
            update_auto_mask=False,
            allow_escalate_to_ambiguous=False,
        )
        sym_fixed_total += int(sym_res.get("fixed_dups", 0)) + int(sym_res.get("fixed_drops", 0))

    _recompute_step3_layout_counts(layout_doc)
    from app.step4_omr.schema import atomic_write_json

    atomic_write_json(layout_path, layout_doc)

    return {
        "skipped_units": skipped_units,
        "skipped_doubts": skipped_doubts,
        "skipped_barline_pages": skipped_barline_pages,
        "symmetry_fixed_count": sym_fixed_total,
        "elapsed_sec": round(time.time() - t0, 2),
        "layout": layout_doc,
        "overrides": overrides_map,
    }
