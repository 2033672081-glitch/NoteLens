"""Step 4a: Local Copista-28m pitch/rhythm anchor extraction + Old-Skill zoomed 5-color fine-reading windows."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    event_quarters,
    key_sig_alter,
    load_json_if_exists,
    parse_time_sig,
    pitch_from_staff_pos,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
COPISTERIA_SRC = PROJECT_ROOT / "vendor" / "copisteria" / "src"
if str(COPISTERIA_SRC) not in sys.path:
    sys.path.insert(0, str(COPISTERIA_SRC))

DUR_ABBREV: dict[str, str] = {
    "breve": "br",
    "whole": "1",
    "half": "2",
    "quarter": "4",
    "eighth": "8",
    "16th": "16",
    "32nd": "32",
    "64th": "64",
    "128th": "128",
}

# Old-Skill 5-color staff-line guides (top Line 5 -> bottom Line 1)
FIVE_LINE_COLORS: list[tuple[int, int, int]] = [
    (239, 68, 68),    # Line 5 (Top): Red
    (22, 163, 74),    # Line 4: Green
    (37, 99, 235),    # Line 3 (Mid): Blue
    (234, 88, 12),    # Line 2: Orange
    (168, 85, 247),   # Line 1 (Bot): Purple
]

DENSITY_VERSION = 1
WINDOW_PLAN_VERSION = 2
DENSE_MARK_FAMILIES: set[str] = {
    "dynam",
    "hairpin",
    "trill",
    "mordent",
    "fermata",
    "octave",
    "pedal",
    "arpeg",
    "bTrem",
    "fTrem",
    "gliss",
    "breath",
    "caesura",
}
SUB16_TYPES: set[str] = {"16th", "32nd", "64th", "128th", "256", "512"}
SUB32_TYPES: set[str] = {"32nd", "64th", "128th", "256", "512"}


def _ensure_copista_env() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("COPISTERIA_DETECTOR", "28m")
    os.environ.setdefault("COPISTERIA_ONSET", "1")
    os.environ.setdefault("COPISTERIA_RHYTHM", "1")


def _load_font(size: int) -> Any:
    for fname in (
        "arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
        "consola.ttf",
    ):
        try:
            return ImageFont.truetype(fname, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _map_x_to_measure(
    x_page: float,
    measure_boxes: list[list[float]],
    global_m_start: int,
) -> tuple[int, int]:
    """Return (global_m, bar_in_system) for a page-space X coordinate."""
    if not measure_boxes:
        return global_m_start, 1
    for idx, (mx0, mx1) in enumerate(measure_boxes):
        if mx0 - 2.0 <= x_page <= mx1 + 2.0:
            return global_m_start + idx, idx + 1
    best_i = min(
        range(len(measure_boxes)),
        key=lambda i: min(abs(x_page - measure_boxes[i][0]), abs(x_page - measure_boxes[i][1])),
    )
    return global_m_start + best_i, best_i + 1


def _match_copista_staves_to_job(
    cop_staves: list[Any],
    job: Step4UnitJob,
    scale: float,
    pad_y: int,
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Match Copista staff indices (0-based) to job.staves staff_local_idx (1-based) by Y-center."""
    clean_y0_page = float(job.clean_bbox_px[1])
    priors = [
        (st.staff_local_idx, st, 0.5 * ((st.y0 - clean_y0_page) + (st.y1 - clean_y0_page)))
        for st in job.staves
    ]
    cop_info = []
    for ci, cst in enumerate(cop_staves):
        cy_clean = (0.5 * (float(cst.y0) + float(cst.y1)) - pad_y) / scale
        y0_clean = (float(cst.y0) - pad_y) / scale
        y1_clean = (float(cst.y1) - pad_y) / scale
        sp_clean = float(cst.sp) / scale
        cop_info.append((ci, cst, cy_clean, y0_clean, y1_clean, sp_clean))

    cop_to_local: dict[int, int] = {}
    matched_list: list[dict[str, Any]] = []
    used_cop: set[int] = set()

    for local_idx, st_prior, prior_cy in priors:
        best = None
        best_dist = 1e9
        for item in cop_info:
            ci, cst, cy_c, y0_c, y1_c, sp_c = item
            if ci in used_cop:
                continue
            d = abs(cy_c - prior_cy)
            if d < best_dist:
                best_dist = d
                best = item
        if best is not None and best_dist <= max(45.0, 5.0 * st_prior.sp):
            ci, cst, cy_c, y0_c, y1_c, sp_c = best
            used_cop.add(ci)
            cop_to_local[ci] = local_idx
            matched_list.append({
                "staff_local_idx": local_idx,
                "staff_id": st_prior.staff_id,
                "copista_staff_idx": ci,
                "y0_clean": round(y0_c, 2),
                "y1_clean": round(y1_c, 2),
                "sp": round(sp_c, 2),
                "prior_clef": st_prior.clef,
                "prior_fifths": st_prior.key_fifths,
                "staff_lines": int(getattr(st_prior, "staff_lines", 5) or 5),
            })
        else:
            matched_list.append({
                "staff_local_idx": local_idx,
                "staff_id": st_prior.staff_id,
                "copista_staff_idx": None,
                "y0_clean": round(st_prior.y0 - clean_y0_page, 2),
                "y1_clean": round(st_prior.y1 - clean_y0_page, 2),
                "sp": round(st_prior.sp, 2),
                "prior_clef": st_prior.clef,
                "prior_fifths": st_prior.key_fifths,
                "staff_lines": int(getattr(st_prior, "staff_lines", 5) or 5),
            })

    for ci, cst, cy_c, _, _, _ in cop_info:
        if ci not in cop_to_local and priors:
            nearest_local = min(priors, key=lambda p: abs(p[2] - cy_c))[0]
            cop_to_local[ci] = nearest_local

    return cop_to_local, matched_list


def _extract_5line_anchors(
    job: Step4UnitJob,
    rd: Any,
    scale: float,
    pad_x: int,
    pad_y: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract note/rest anchors directly from Copista Reading (rd.layout + rd.tok)."""
    from copisteria import write as cop_write

    L = rd.layout
    cop_to_local, staves_matched = _match_copista_staves_to_job(L.staves, job, scale, pad_y)
    prior_by_local = {st.staff_local_idx: st for st in job.staves}
    clean_x0_page = float(job.clean_bbox_px[0])

    clefs_by_cop_staff: dict[int, list[tuple[float, str]]] = {}
    naturals_by_staff_m: set[tuple[int, int]] = set()
    for s in L.syms:
        if not cop_write._real(rd, s.i):
            continue
        r = rd.tok.get(s.i)
        if not r:
            continue
        cls_v = r["cls"]["v"]
        if cop_write._fam(cls_v) == "clef":
            ccode = cop_write._clef_of_cls(cls_v)
            if ccode:
                clefs_by_cop_staff.setdefault(s.staff, []).append((float(s.cx), ccode))
        elif cls_v == "accid_natural":
            cx_n = (float(s.cx) - pad_x) / scale + clean_x0_page
            gm_n, _ = _map_x_to_measure(cx_n, job.measure_boxes, job.global_m_start)
            naturals_by_staff_m.add((s.staff, gm_n))
    for clist in clefs_by_cop_staff.values():
        clist.sort(key=lambda t: t[0])

    for sm in staves_matched:
        ci = sm.get("copista_staff_idx")
        clist = clefs_by_cop_staff.get(ci) if ci is not None else None
        sm["detected_clef"] = clist[0][1] if clist else None

    raw_anchors: list[dict[str, Any]] = []
    for s in L.syms:
        if not cop_write._real(rd, s.i):
            continue
        r = rd.tok.get(s.i)
        if not r:
            continue
        cls_v = r["cls"]["v"]
        fam = cop_write._fam(cls_v)
        if fam not in ("note", "rest"):
            continue

        cx_clean = (float(s.cx) - pad_x) / scale
        cy_clean = (float(s.cy) - pad_y) / scale
        x_page = cx_clean + clean_x0_page
        global_m, bar_in_sys = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)

        local_staff = cop_to_local.get(s.staff, 1)
        st_prior = prior_by_local.get(local_staff)
        prior_clef = st_prior.clef if st_prior else ("F4" if local_staff == 2 and job.is_grand else "G2")
        prior_fifths = st_prior.key_fifths if st_prior else 0

        active_clef = prior_clef
        for cl_x, cl_code in clefs_by_cop_staff.get(s.staff, []):
            if cl_x < float(s.cx):
                active_clef = cl_code

        ntype = cop_write._type_of(cls_v) or "quarter"
        dots = int(r.get("dots", {}).get("v") or 0)
        voice_raw = int(r.get("voice", {}).get("v") or 1)
        voice_banked = voice_raw if local_staff == 1 else (local_staff - 1) * 4 + voice_raw
        tup_v = r.get("tup", {}).get("v")
        tuplet_draft = None
        if isinstance(tup_v, str) and ":" in tup_v:
            try:
                a_s, b_s = tup_v.split(":", 1)
                tuplet_draft = {"actual": int(a_s), "normal": int(b_s)}
            except Exception:
                pass
        elif tup_v and str(tup_v) not in ("none", "1", "0"):
            try:
                av = int(tup_v)
                if av >= 2:
                    nv = 2 if av == 3 else (4 if av in (5, 6, 7) else 2)
                    tuplet_draft = {"actual": av, "normal": nv}
            except Exception:
                pass

        conf = round(float(getattr(s, "p", 0.0)), 3)

        if fam == "rest":
            raw_anchors.append({
                "global_m": global_m,
                "bar_in_system": bar_in_sys,
                "staff": local_staff,
                "voice": voice_banked,
                "kind": "rest",
                "cx_clean": round(cx_clean, 1),
                "cy_clean": round(cy_clean, 1),
                "staff_pos": None,
                "pitch_draft": None,
                "accidental_draft": None,
                "type_draft": ntype,
                "dots": dots,
                "tuplet_draft": tuplet_draft,
                "chord": False,
                "grace": False,
                "stem": None,
                "ties_draft": [],
                "conf": conf,
            })
        else:
            pos_v = int(r.get("pos", {}).get("v") or 0)
            alt_v = r.get("alter", {}).get("v")
            explicit_alt: float | None = None
            acc_draft: str | None = None
            if isinstance(alt_v, (int, float)):
                explicit_alt = float(alt_v)
                if explicit_alt == 1.0:
                    acc_draft = "sharp"
                elif explicit_alt == -1.0:
                    acc_draft = "flat"
                elif explicit_alt == 2.0:
                    acc_draft = "double-sharp"
                elif explicit_alt == -2.0:
                    acc_draft = "flat-flat"
                elif explicit_alt == 0.0:
                    p_tmp = pitch_from_staff_pos(active_clef, pos_v, prior_fifths, explicit_alter=0.0)
                    if key_sig_alter(p_tmp[0], prior_fifths) != 0:
                        if (s.staff, global_m) in naturals_by_staff_m:
                            acc_draft = "natural"
                        else:
                            # No printed natural sign detected in this bar: trust Step 2 key signature instead of Copista 0-default
                            explicit_alt = None

            pitch_str = pitch_from_staff_pos(active_clef, pos_v, prior_fifths, explicit_alter=explicit_alt)
            is_chord = float(r.get("chord", 0.0) or 0.0) > 0.5
            grace_v = str(r.get("grace", {}).get("v") or "none")
            is_grace = grace_v != "none"
            stem_v = s.attrs.get("stem_dir") if isinstance(s.attrs, dict) else None
            if stem_v not in ("up", "down"):
                stem_v = None
            ties_d = ["start"] if float(r.get("tie", 0.0) or 0.0) > 0.5 else []

            raw_anchors.append({
                "global_m": global_m,
                "bar_in_system": bar_in_sys,
                "staff": local_staff,
                "voice": voice_banked,
                "kind": "note",
                "cx_clean": round(cx_clean, 1),
                "cy_clean": round(cy_clean, 1),
                "staff_pos": pos_v,
                "pitch_draft": pitch_str,
                "accidental_draft": acc_draft,
                "type_draft": ntype,
                "dots": dots,
                "tuplet_draft": tuplet_draft,
                "chord": is_chord,
                "grace": is_grace,
                "stem": stem_v,
                "ties_draft": ties_d,
                "conf": conf,
            })

    raw_anchors.sort(key=lambda a: (a["global_m"], a["staff"], a["cx_clean"], a["cy_clean"]))

    # Fix chord ordering & chord flags per (global_m, staff):
    # Cluster simultaneous noteheads within <= 0.75*sp horizontally, sort bottom-to-top (-cy_clean),
    # and enforce chord=False on the first note and chord=True on subsequent simultaneous notes
    # (prevents upper notehead with slightly smaller cx from carrying chord=True onto the previous beat!).
    reordered: list[dict[str, Any]] = []
    by_ms: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for a in raw_anchors:
        by_ms.setdefault((int(a["global_m"]), int(a["staff"])), []).append(a)

    for (gm_k, st_k), items in sorted(by_ms.items()):
        st_sp = prior_by_local[st_k].sp if st_k in prior_by_local else 10.0
        chord_dx = max(4.5, 0.75 * st_sp)
        clusters: list[list[dict[str, Any]]] = []
        for a in items:
            if (
                a["kind"] == "note"
                and not a.get("grace")
                and clusters
                and clusters[-1][0]["kind"] == "note"
                and not clusters[-1][0].get("grace")
                and clusters[-1][0]["voice"] == a["voice"]
                and abs(a["cx_clean"] - clusters[-1][0]["cx_clean"]) <= chord_dx
                and abs(a["cy_clean"] - clusters[-1][0]["cy_clean"]) >= 0.35 * st_sp
            ):
                clusters[-1].append(a)
            else:
                clusters.append([a])
        for cl in clusters:
            if len(cl) >= 2:
                # Bottom-to-top (largest cy_clean first)
                cl.sort(key=lambda x: -x["cy_clean"])
                cl[0]["chord"] = False
                for extra in cl[1:]:
                    extra["chord"] = True
            else:
                cl[0]["chord"] = False
            reordered.extend(cl)

    raw_anchors = reordered

    # Filter out obviously bogus ties_draft across rests or different pitches so 4b isn't misled
    by_staff: dict[int, list[dict[str, Any]]] = {}
    for a in raw_anchors:
        by_staff.setdefault(int(a["staff"]), []).append(a)
    for st_list in by_staff.values():
        for idx, a in enumerate(st_list):
            if a.get("ties_draft"):
                nxt = st_list[idx + 1] if idx + 1 < len(st_list) else None
                if (
                    nxt is None
                    or nxt.get("kind") != "note"
                    or nxt.get("pitch_draft") != a.get("pitch_draft")
                ):
                    a["ties_draft"] = []

    for aid, a in enumerate(raw_anchors, start=1):
        a["anchor_id"] = aid

    # Export ALL Copista-detected clefs (both bar-start and mid-bar!) mapped to (global_m, staff, before_anchor_id)
    detected_clef_events: list[dict[str, Any]] = []
    for cop_st, clist in clefs_by_cop_staff.items():
        local_st = cop_to_local.get(cop_st, 1)
        st_anchors = by_staff.get(local_st) or []
        for cl_x_raw, cl_code in clist:
            cx_c = (float(cl_x_raw) - pad_x) / scale
            x_page = cx_c + clean_x0_page
            gm_c, bi_c = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)
            # Find first note anchor in this measure & staff to the right of this clef
            m_st_anchors = [a for a in st_anchors if a["global_m"] == gm_c]
            first_after = next((a for a in m_st_anchors if a["cx_clean"] >= cx_c - 2.0), None)
            first_in_bar = m_st_anchors[0] if m_st_anchors else None
            is_bar_start = (first_after is None) or (first_in_bar is not None and first_after["anchor_id"] == first_in_bar["anchor_id"])
            # Ignore courtesy cautionary clef at the very right edge of a bar (after the last note)
            if m_st_anchors and cx_c > m_st_anchors[-1]["cx_clean"] + 2.0:
                continue
            detected_clef_events.append({
                "global_m": gm_c,
                "bar_in_system": bi_c,
                "staff": local_st,
                "clef": cl_code,
                "cx_clean": round(cx_c, 1),
                "is_bar_start": is_bar_start,
                "before_anchor_id": None if is_bar_start else (first_after["anchor_id"] if first_after else None),
            })

    # Also extract Copista-detected bar-head key signatures & time signatures (valuable when Step 2 ran local_only)
    detected_key_by_local: dict[int, int] = {}
    detected_ts_by_local: dict[int, list[dict[str, Any]]] = {}
    for cop_st_idx, local_st_idx in cop_to_local.items():
        if cop_st_idx >= len(L.staves):
            continue
        st_obj = L.staves[cop_st_idx]
        for b_i, bar_si in enumerate(getattr(st_obj, "bars", []) or []):
            br = rd.tok.get(bar_si)
            if not isinstance(br, dict):
                continue
            kv = (br.get("key") or {}).get("v") if isinstance(br.get("key"), dict) else None
            if kv is not None and local_st_idx not in detected_key_by_local:
                try:
                    detected_key_by_local[local_st_idx] = int(kv)
                except (TypeError, ValueError):
                    pass
            tv = (br.get("time") or {}).get("v") if isinstance(br.get("time"), dict) else None
            if tv:
                ts_s = str(tv).strip()
                if parse_time_sig(ts_s) is not None:
                    # Map bar index to global_m approximately using measure_boxes
                    exp_mc = len(job.measure_boxes) if getattr(job, "measure_boxes", None) else max(1, int(job.global_m_end) - int(job.global_m_start) + 1)
                    gm_t = job.global_m_start + min(b_i, max(0, exp_mc - 1))
                    detected_ts_by_local.setdefault(local_st_idx, []).append({"global_m": gm_t, "value": ts_s})

    # Store per-unit detected_clef_events, key_fifths & time_sigs on staves_matched
    for sm in staves_matched:
        ls = sm["staff_local_idx"]
        sm["clef_events"] = [ce for ce in detected_clef_events if ce["staff"] == ls]
        if ls in detected_key_by_local:
            sm["detected_key_fifths"] = detected_key_by_local[ls]
        if ls in detected_ts_by_local:
            sm["detected_time_sigs"] = detected_ts_by_local[ls]

    return staves_matched, raw_anchors


def _extract_1line_percussion_anchors(
    job: Step4UnitJob,
    dets: list[dict[str, Any]],
    scale: float,
    pad_x: int,
    pad_y: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract rhythm/position anchors for 1-line unpitched percussion from raw YOLOv7 detections."""
    clean_x0_page = float(job.clean_bbox_px[0])
    clean_y0_page = float(job.clean_bbox_px[1])
    st0 = job.staves[0] if job.staves else None
    staves_matched = [
        {
            "staff_local_idx": 1,
            "staff_id": st0.staff_id if st0 else 1,
            "copista_staff_idx": None,
            "y0_clean": round((st0.y0 - clean_y0_page) if st0 else 0.0, 2),
            "y1_clean": round((st0.y1 - clean_y0_page) if st0 else 0.0, 2),
            "sp": round(st0.sp if st0 else 10.0, 2),
            "prior_clef": "perc",
            "prior_fifths": 0,
            "detected_clef": "perc",
            "clef_events": [],
        }
    ]
    raw_anchors: list[dict[str, Any]] = []
    for d in dets:
        cls_name = str(d.get("cls") or "")
        conf = float(d.get("conf") or d.get("p") or 0.0)
        if conf < 0.25:
            continue
        suffix = cls_name.split("_", 1)[1] if "_" in cls_name else ""
        if cls_name.startswith(("note_", "notehead")):
            kind = "note"
            if suffix in DUR_ABBREV:
                ntype = suffix
            else:
                ntype = "half" if "half" in cls_name else ("whole" if "whole" in cls_name else "quarter")
        elif cls_name.startswith("rest_") or cls_name in ("mRest", "mRest_measure", "multiRest"):
            kind = "rest"
            if suffix in DUR_ABBREV:
                ntype = suffix
            else:
                ntype = "whole" if ("whole" in cls_name or "measure" in cls_name or "Rest" in cls_name) else (
                    "half" if "half" in cls_name else (
                        "eighth" if "8" in cls_name or "eighth" in cls_name else (
                            "16th" if "16" in cls_name else (
                                "32nd" if "32" in cls_name else "quarter"
                            )
                        )
                    )
                )
        else:
            continue
        box = d.get("xyxy") or [0, 0, 0, 0]
        cx_clean = (0.5 * (float(box[0]) + float(box[2])) - pad_x) / scale
        cy_clean = (0.5 * (float(box[1]) + float(box[3])) - pad_y) / scale
        x_page = cx_clean + clean_x0_page
        global_m, bar_in_sys = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)

        attrs = d.get("attrs") if isinstance(d.get("attrs"), dict) else {}
        dots_raw = attrs.get("dots")
        dots = int(dots_raw) if isinstance(dots_raw, (int, float)) or (isinstance(dots_raw, str) and dots_raw.isdigit()) else 0
        stem_raw = attrs.get("stem")
        stem_v = stem_raw if stem_raw in ("up", "down") else None
        grace_raw = str(attrs.get("grace") or "")
        is_grace = grace_raw not in ("", "none", "<na>")

        raw_anchors.append({
            "global_m": global_m,
            "bar_in_system": bar_in_sys,
            "staff": 1,
            "voice": 1,
            "kind": kind,
            "cx_clean": round(cx_clean, 1),
            "cy_clean": round(cy_clean, 1),
            "staff_pos": 0,
            "pitch_draft": "B4" if kind == "note" else None,
            "accidental_draft": None,
            "type_draft": ntype,
            "dots": dots,
            "tuplet_draft": None,
            "chord": False,
            "grace": is_grace,
            "stem": stem_v,
            "ties_draft": [],
            "conf": round(conf, 3),
        })
    raw_anchors.sort(key=lambda a: (a["global_m"], a["cx_clean"], a["cy_clean"]))
    for aid, a in enumerate(raw_anchors, start=1):
        a["anchor_id"] = aid
    return staves_matched, raw_anchors


def _collect_det_symbol_counts(
    job: Step4UnitJob,
    dets: list[dict[str, Any]],
    scale: float,
    pad_x: int,
) -> dict[int, dict[str, int]]:
    """Aggregate zero-cost Copista YOLOv7 non-note symbol detections per global measure."""
    clean_x0_page = float(job.clean_bbox_px[0])
    by_m: dict[int, dict[str, int]] = {}
    for d in dets:
        conf = float(d.get("conf") or d.get("p") or 0.0)
        if conf < 0.25:
            continue
        cls_name = str(d.get("cls") or "")
        fam = cls_name.split("_", 1)[0]
        box = d.get("xyxy") or [0, 0, 0, 0]
        cx_clean = (0.5 * (float(box[0]) + float(box[2])) - pad_x) / scale
        x_page = cx_clean + clean_x0_page
        gm, _ = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)
        bucket = by_m.setdefault(
            gm,
            {
                "det_accid_count": 0,
                "det_artic_count": 0,
                "det_curve_count": 0,
                "det_expr_count": 0,
                "det_tuplet_count": 0,
                "det_mrest_count": 0,
                "det_ftrem_count": 0,
                "det_btrem_count": 0,
            },
        )
        if fam == "accid" and cls_name != "accid_ks":
            bucket["det_accid_count"] += 1
        elif fam == "artic":
            bucket["det_artic_count"] += 1
        elif fam == "curve":
            bucket["det_curve_count"] += 1
        elif fam in DENSE_MARK_FAMILIES:
            bucket["det_expr_count"] += 1
            if fam == "fTrem":
                bucket["det_ftrem_count"] += 1
            elif fam == "bTrem":
                bucket["det_btrem_count"] += 1
        elif fam in ("tuplet", "tupletBracket", "tupletNum"):
            bucket["det_tuplet_count"] += 1
        elif fam in ("mRest", "multiRest"):
            bucket["det_mrest_count"] += 1
    return by_m


def _compute_measure_density_metrics(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    det_counts_by_m: dict[int, dict[str, int]],
    raw_im: Image.Image | None,
) -> dict[int, dict[str, Any]]:
    """Compute objective per-measure information-density telemetry (zero API cost).
    Used to collect multi-genre calibration data before setting dense/simple API routing thresholds."""
    clean_x0_page = float(job.clean_bbox_px[0])
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))

    # Build staff-band vertical mask once for the unit image
    gray_arr: np.ndarray | None = None
    staff_mask: np.ndarray | None = None
    if raw_im is not None:
        gray_arr = np.asarray(raw_im, dtype=np.uint8)
        h_im = gray_arr.shape[0]
        staff_mask = np.zeros(h_im, dtype=bool)
        for sm in staves_matched:
            sp_s = float(sm.get("sp") or avg_sp or 10.0)
            y0_s = max(0, int(round(float(sm.get("y0_clean") or 0.0) - 0.5 * sp_s)))
            y1_s = min(h_im, int(round(float(sm.get("y1_clean") or 0.0) + 0.5 * sp_s)) + 1)
            if y1_s > y0_s:
                staff_mask[y0_s:y1_s] = True

    mid_clef_by_m: dict[int, int] = {}
    for sm in staves_matched:
        for ce in sm.get("clef_events") or []:
            if not ce.get("is_bar_start"):
                gm_c = int(ce.get("global_m") or 0)
                mid_clef_by_m[gm_c] = mid_clef_by_m.get(gm_c, 0) + 1

    out: dict[int, dict[str, Any]] = {}
    for mi, (mx0, mx1) in enumerate(job.measure_boxes):
        gm = job.global_m_start + mi
        ancs = anchors_by_m.get(gm) or []
        notes = [a for a in ancs if a.get("kind") == "note"]
        rests = [a for a in ancs if a.get("kind") == "rest"]
        note_count = len(notes)
        rest_count = len(rests)
        chord_note_count = sum(1 for a in notes if a.get("chord"))
        grace_count = sum(1 for a in notes if a.get("grace"))
        onset_count = sum(1 for a in notes if not a.get("chord") and not a.get("grace"))
        sub16_count = sum(1 for a in notes if str(a.get("type_draft") or "") in SUB16_TYPES)
        sub32_count = sum(1 for a in notes if str(a.get("type_draft") or "") in SUB32_TYPES)
        tuplet_note_count = sum(1 for a in notes if a.get("tuplet_draft"))
        anchor_accid_count = sum(1 for a in notes if a.get("accidental_draft"))
        low_conf_note_count = sum(1 for a in notes if float(a.get("conf") or 0.0) < 0.70)
        voice_count = len({int(a.get("voice") or 1) for a in notes})
        active_staff_count = len({int(a.get("staff") or 1) for a in notes})

        dc = det_counts_by_m.get(gm) or {}
        det_accid = int(dc.get("det_accid_count", 0))
        det_artic = int(dc.get("det_artic_count", 0))
        det_curve = int(dc.get("det_curve_count", 0))
        det_expr = int(dc.get("det_expr_count", 0))
        det_tuplet = int(dc.get("det_tuplet_count", 0))
        det_mrest = int(dc.get("det_mrest_count", 0))
        det_ftrem = int(dc.get("det_ftrem_count", 0))
        det_btrem = int(dc.get("det_btrem_count", 0))
        mid_clef = mid_clef_by_m.get(gm, 0)

        # Count Step 3 corridor doubts overlapping this measure box
        doubt_cnt = 0
        for db in job.doubts:
            bbox = db.get("bbox_px") or db.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                dx0, dx1 = float(bbox[0]), float(bbox[2])
                if dx1 >= mx0 and dx0 <= mx1:
                    doubt_cnt += 1

        width_sp = round(max(0.0, (mx1 - mx0) / max(1.0, avg_sp)), 2)
        notes_per_10sp = round(note_count / max(0.5, width_sp / 10.0), 2)

        ink_total = 0.0
        ink_staff = 0.0
        ink_corridor = 0.0
        if gray_arr is not None:
            w_im = gray_arr.shape[1]
            # Exclude 2px barline edges so bare barlines don't inflate empty measures
            x0_i = max(0, min(w_im, int(round(mx0 - clean_x0_page)) + 2))
            x1_i = max(x0_i, min(w_im, int(round(mx1 - clean_x0_page)) - 2))
            if x1_i > x0_i:
                sl = gray_arr[:, x0_i:x1_i]
                dark = sl < 180
                ink_total = round(float(dark.mean()), 4)
                if staff_mask is not None and staff_mask.any():
                    ink_staff = round(float(dark[staff_mask, :].mean()), 4)
                    corr_mask = ~staff_mask
                    if corr_mask.any():
                        ink_corridor = round(float(dark[corr_mask, :].mean()), 4)

        total_extra_marks = (
            det_artic
            + det_expr
            + det_curve
            + det_tuplet
            + max(anchor_accid_count, det_accid)
            + mid_clef
        )
        is_empty_or_rest_est = bool(
            note_count == 0
            and (det_mrest > 0 or rest_count > 0 or job.all_rest or ink_corridor < 0.015)
        )

        out[gm] = {
            "density_version": DENSITY_VERSION,
            "note_count": note_count,
            "rest_count": rest_count,
            "onset_count": onset_count,
            "chord_note_count": chord_note_count,
            "chord_ratio": round(chord_note_count / note_count, 3) if note_count else 0.0,
            "sub16_count": sub16_count,
            "sub32_count": sub32_count,
            "sub16_ratio": round(sub16_count / note_count, 3) if note_count else 0.0,
            "grace_count": grace_count,
            "tuplet_note_count": tuplet_note_count,
            "anchor_accid_count": anchor_accid_count,
            "det_accid_count": det_accid,
            "det_artic_count": det_artic,
            "det_curve_count": det_curve,
            "det_expr_count": det_expr,
            "det_tuplet_count": det_tuplet,
            "det_mrest_count": det_mrest,
            "det_ftrem_count": det_ftrem,
            "det_btrem_count": det_btrem,
            "mid_bar_clef_count": mid_clef,
            "total_extra_marks": total_extra_marks,
            "voice_count": voice_count,
            "active_staff_count": active_staff_count,
            "low_conf_note_count": low_conf_note_count,
            "step3_doubt_count": doubt_cnt,
            "width_sp": width_sp,
            "notes_per_10sp": notes_per_10sp,
            "ink_ratio_total": ink_total,
            "ink_ratio_staff": ink_staff,
            "ink_ratio_corridor": ink_corridor,
            "n_staves": job.n_staves,
            "is_grand": job.is_grand,
            "is_unpitched": job.is_unpitched,
            "step2_all_rest": job.all_rest,
            "is_empty_or_rest_est": is_empty_or_rest_est,
        }
    return out


def _aggregate_window_density(
    measures_in_win: list[dict[str, Any]],
    density_by_m: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize measure density metrics across a reading window."""
    ms = [density_by_m[int(m["global_m"])] for m in measures_in_win if int(m["global_m"]) in density_by_m]
    if not ms:
        return {
            "density_version": DENSITY_VERSION,
            "measure_count": len(measures_in_win),
            "note_count": 0,
            "chord_note_count": 0,
            "sub16_count": 0,
            "sub32_count": 0,
            "total_extra_marks": 0,
            "max_notes_per_bar": 0,
            "max_voice_count": 0,
            "max_ink_ratio_corridor": 0.0,
            "all_empty_or_rest": True,
        }
    return {
        "density_version": DENSITY_VERSION,
        "measure_count": len(ms),
        "note_count": sum(d["note_count"] for d in ms),
        "chord_note_count": sum(d["chord_note_count"] for d in ms),
        "sub16_count": sum(d["sub16_count"] for d in ms),
        "sub32_count": sum(d["sub32_count"] for d in ms),
        "total_extra_marks": sum(d["total_extra_marks"] for d in ms),
        "max_notes_per_bar": max(d["note_count"] for d in ms),
        "max_voice_count": max(d["voice_count"] for d in ms),
        "max_ink_ratio_corridor": round(max(d["ink_ratio_corridor"] for d in ms), 4),
        "all_empty_or_rest": all(d["is_empty_or_rest_est"] for d in ms),
    }


VOCAL_KEYWORDS: tuple[str, ...] = (
    "voice",
    "vocal",
    "voix",
    "voci",
    "voce",
    "soprano",
    "sopran",
    "soprani",
    "sopranos",
    "mezzo",
    "contralto",
    "contralti",
    "alto voice",
    "tenor",
    "tenori",
    "tenors",
    "baritone",
    "bariton",
    "bass voice",
    "chorus",
    "choir",
    "choeur",
    "coro",
    "chor",
    "chant",
    "canto",
    "gesang",
    "stimme",
    "singstimme",
    "sprecher",
    "narrator",
    "reciter",
    "soloist",
    "singer",
    "人声",
    "声乐",
    "女高音",
    "女中音",
    "女低音",
    "男高音",
    "男中音",
    "男低音",
    "合唱",
    "独唱",
    "领唱",
    "童声",
    "混声",
    "男声",
    "女声",
)

_NON_VOCAL_EXCLUSIONS: tuple[str, ...] = (
    "viola",
    "viol",
    "violin",
    "cello",
    "contrabass",
    "double bass",
    "string bass",
    "strings",
    "sax",
    "flute",
    "clarinet",
    "oboe",
    "bassoon",
    "recorder",
    "cornet",
    "trumpet",
    "horn",
    "trombone",
    "tuba",
    "euphonium",
    "drum",
    "guitar",
    "clef",
    "中提琴",
    "低音提琴",
    "大提琴",
    "小提琴",
    "弦乐",
    "萨克斯",
    "长笛",
    "单簧管",
    "双簧管",
    "巴松",
    "大管",
    "小号",
    "圆号",
    "长号",
    "大号",
    "次中音号",
    "上低音号",
    "鼓",
)

PERCUSSION_KEYWORDS: tuple[str, ...] = (
    "percussion",
    "drum",
    "snare",
    "cymbal",
    "hi-hat",
    "hihat",
    "triangle",
    "tam-tam",
    "tamtam",
    "gong",
    "tambourine",
    "woodblock",
    "wood block",
    "claves",
    "castanet",
    "cowbell",
    "tom-tom",
    "tomtom",
    "timbale",
    "bongo",
    "conga",
    "maraca",
    "shaker",
    "cabasa",
    "guiro",
    "whip",
    "slapstick",
    "ratchet",
    "sleigh",
    "anvil",
    "brake drum",
    "打击乐",
    "军鼓",
    "小鼓",
    "大鼓",
    "底鼓",
    "爵士鼓",
    "架子鼓",
    "镲",
    "吊镲",
    "踩镲",
    "三角铁",
    "锣",
    "木鱼",
    "响板",
    "铃鼓",
    "牛铃",
    "沙锤",
    "邦戈",
    "康加",
)


def is_vocal_job(job: Step4UnitJob) -> bool:
    """Detect vocal/choral staves that may carry multi-language lyrics below/above the staff.
    Resolves canonical_instrument via music_instruments FIRST so French 'Altos' (Viola) / 'Basses'
    (Double Bass) / 'Soprano/Alto/Tenor/Baritone Saxophone' / 'Tenor Trombone' are NEVER misclassified."""
    canon = str(job.canonical_instrument or "").strip()
    if canon:
        try:
            from app.music_instruments import resolve_instrument
            ent = resolve_instrument(canon)
            if ent is not None:
                return ent.family == "vocal"
        except Exception:
            pass
    probe = f"{canon} {job.label_zh or ''}".lower()
    if any(ex in probe for ex in _NON_VOCAL_EXCLUSIONS):
        return False
    return any(k in probe for k in VOCAL_KEYWORDS)


def is_percussion_job(job: Step4UnitJob) -> bool:
    """Detect unpitched or multi-percussion staves that may carry special notehead shapes (x, circle-x, diamond, triangle, slash)."""
    if job.is_unpitched or str(job.staff_type or "").lower() in ("1-line", "drum-kit"):
        return True
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    if any(k in probe for k in PERCUSSION_KEYWORDS):
        return True
    if any(str(st.clef or "").lower() in ("perc", "percussion") for st in (job.staves or [])):
        return True
    return False


def is_drum_kit_job(job: Step4UnitJob) -> bool:
    """Detect 5-line Drum Kit staves where Copista-28m pitch reading must be bypassed."""
    if str(job.staff_type or "").strip().lower() == "drum-kit":
        return True
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    if any(k in probe for k in ("drum kit", "drum set", "drumset", "drums", "架子鼓", "爵士鼓")):
        if any(int(getattr(st, "staff_lines", 5) or 5) >= 5 for st in (job.staves or [])):
            return True
    return False


def is_tab_only_job(job: Step4UnitJob) -> bool:
    """Detect pure TAB staves (all staves are TAB) where Copista-28m must be bypassed."""
    if str(job.staff_type or "").strip().lower() == "tab":
        return True
    if job.staves and all(str(st.clef or "").strip().upper() == "TAB" for st in job.staves):
        return True
    return False


def is_tab_pair_job(job: Step4UnitJob) -> bool:
    """Detect 5-line + TAB paired units (e.g., Guitar/Bass notation + TAB)."""
    if bool(getattr(job, "is_tab_pair", False)):
        return True
    if job.n_staves >= 2 and job.staves:
        has_tab = any(str(st.clef or "").strip().upper() == "TAB" for st in job.staves)
        has_non_tab = any(str(st.clef or "").strip().upper() != "TAB" for st in job.staves)
        return has_tab and has_non_tab
    return False


def _has_tremolo_ostinato_pattern(measures: list[dict[str, Any]]) -> bool:
    """Detect measured tremolo / alternating-pitch ostinato bars (e.g. Harp/Timpani/Strings repeating 1-2 pitches >=4x)."""
    for m in measures:
        ancs = [a for a in (m.get("anchors") or []) if a.get("kind") == "note" and a.get("pitch_draft")]
        if len(ancs) >= 4:
            uniq_p = {str(a.get("pitch_draft") or "").strip().upper() for a in ancs}
            if len(uniq_p) <= 2:
                return True
    return False


def classify_unit_density_tier(
    job: Step4UnitJob,
    density_by_m: dict[int, dict[str, Any]],
    *,
    relaxed: bool = False,
) -> tuple[str, str]:
    """Classify a system-unit strip into 3 routing tiers ('skip' / 'simple' / 'dense') using zero-cost 4a telemetry.
    - high (relaxed=False): conservative gate (0 32nd+, max_n<=12, max_s16<=4, max_acc<=3, max_mk<=10).
    - low  (relaxed=True):  calibrated true-density gate — keeps multi-staff, unpitched percussion, ANY 32nd+ note,
      ANY grace note, dense accidentals (max_acc>=4), polyphony/chords (max_v>=2 or max_ch>=4), dense runs
      (max_n>=16 or max_s16>=8), and dense mark-heavy passages (max_mk>=12 with max_n>=8) in 'dense'; only relaxes
      clean light-16th (max_s16 5..7, max_acc<=3) and sparse expressive-mark bars into 'simple'."""
    ms = list(density_by_m.values())
    if not ms:
        if job.all_rest and job.unit_trust != "weak":
            return "skip", "no_measures_all_rest"
        return "dense", "no_density_telemetry"

    tot_n = sum(int(d.get("note_count") or 0) for d in ms)
    tot_s32 = sum(int(d.get("sub32_count") or 0) for d in ms)
    tot_gr = sum(int(d.get("grace_count") or 0) for d in ms)
    max_n = max(int(d.get("note_count") or 0) for d in ms)
    max_s16 = max(int(d.get("sub16_count") or 0) for d in ms)
    max_ch = max(int(d.get("chord_note_count") or 0) for d in ms)
    max_v = max(int(d.get("voice_count") or 0) for d in ms)
    max_acc = max(max(int(d.get("anchor_accid_count") or 0), int(d.get("det_accid_count") or 0)) for d in ms)
    max_mk = max(int(d.get("total_extra_marks") or 0) for d in ms)
    max_ic = max(float(d.get("ink_ratio_corridor") or 0.0) for d in ms)

    vocal = is_vocal_job(job)
    perc = is_percussion_job(job)
    drum_kit = is_drum_kit_job(job)
    tab_only = is_tab_only_job(job)
    tab_pair = is_tab_pair_job(job)
    if drum_kit or tab_only or tab_pair:
        is_band_top_staff = bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1
        all_emp_4a = all(bool(d.get("is_empty_or_rest_est")) for d in ms)
        if tot_n == 0 and max_mk == 0 and job.unit_trust != "weak" and not is_band_top_staff:
            if (job.all_rest and max_ic < 0.015) or (all_emp_4a and max_ic < 0.045):
                return "skip", f"band_special_all_rest, all_emp={all_emp_4a}, max_ink_corridor={max_ic:.3f}"
        if drum_kit:
            return "dense", "drum_kit_vlm_direct"
        if tab_only:
            return "dense", "tab_vlm_direct"
        return "dense", "tab_pair_joint_vlm"
    if perc:
        # Copista-28m can miss unusual percussion noteheads (x/circle-x/triangle/diamond/slash),
        # so only skip a percussion strip when Step 3 ALSO confirmed all-rest AND corridor ink is near zero!
        if tot_n == 0 and max_mk == 0 and job.all_rest and max_ic < 0.015:
            return "skip", f"percussion_all_rest, max_ink_corridor={max_ic:.3f}<0.015"
    else:
        skip_ink_lim = 0.004 if (bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1) else (0.020 if vocal else 0.035)
        if tot_n == 0 and max_mk == 0 and max_ic < skip_ink_lim:
            return "skip", f"tot_n=0, max_mk=0, max_ink_corridor={max_ic:.3f}<{skip_ink_lim:.3f}"

    reasons: list[str] = []
    if job.n_staves > 1 or job.is_grand:
        reasons.append(f"n_staves={job.n_staves}")
    if job.is_unpitched or str(job.staff_type or "").lower() == "1-line":
        reasons.append("unpitched_percussion_noteheads")

    if relaxed:
        # Strictly a subset of 'high' dense: never stricter than 'high', only relaxes light-16th (5..7),
        # moderate note counts (13..15), and sparse expressive-mark bars while keeping 32nd notes & max_acc>=4 in dense.
        if tot_s32 > 0:
            reasons.append(f"sub32={tot_s32}")
        if max_n >= 16:
            reasons.append(f"max_n={max_n}>=16")
        if max_s16 >= 8:
            reasons.append(f"max_s16={max_s16}>=8")
        if max_acc >= 4:
            reasons.append(f"max_acc={max_acc}>=4")
        if max_mk >= 12 and max_n >= 8:
            reasons.append(f"max_mk={max_mk}>=12&max_n={max_n}>=8")
    else:
        if tot_s32 > 0:
            reasons.append(f"sub32={tot_s32}")
        if max_n > 12:
            reasons.append(f"max_n={max_n}>12")
        if max_s16 > 4:
            reasons.append(f"max_s16={max_s16}>4")
        if max_acc > 3:
            reasons.append(f"max_acc={max_acc}>3")
        if max_mk > 10:
            reasons.append(f"max_mk={max_mk}>10")

    if not reasons:
        return (
            "simple",
            f"1-staff, tot_n={tot_n}, max_n={max_n}, max_s16={max_s16}, max_acc={max_acc}, max_mk={max_mk}",
        )
    return "dense", ", ".join(reasons)


def plan_low_multi_strip_batches(
    jobs: list[Step4UnitJob],
    s4a_by_unit: dict[str, dict[str, Any]],
    *,
    eco_local_fastpath: bool = True,
    max_batch_units: int = 3,
    max_batch_notes: int = 45,
    max_batch_height_px: int = 1400,
) -> tuple[list[list[Step4UnitJob]], set[str]]:
    """Group eligible 'low'-tier PURE MONOPHONIC simple single-staff single-window strips on the same
    (page_no, system_idx) into vertical multi-strip batches (size 2..max_batch_units).
    Excludes chords, polyphony, grace notes, tremolos/ostinatos, heavy marks, and dense vocal lines so
    multi-strip accuracy stays near 100%."""
    eligible_by_sys: dict[tuple[int, int], list[tuple[Step4UnitJob, int, int]]] = {}

    for j in jobs:
        if (
            j.n_staves != 1
            or j.is_grand
            or j.is_unpitched
            or is_percussion_job(j)
            or is_drum_kit_job(j)
            or is_tab_only_job(j)
            or is_tab_pair_job(j)
        ):
            continue
        u4a = s4a_by_unit.get(j.unit_key) or {}
        ms = list(u4a.get("measures") or [])
        density_by_m = {int(m.get("global_m") or idx): (m.get("density") or {}) for idx, m in enumerate(ms, start=1)}
        low_tier, _ = classify_unit_density_tier(j, density_by_m, relaxed=True)
        if low_tier != "simple":
            continue
        if eco_local_fastpath:
            is_loc = bool(u4a.get("eco_local_eligible")) if "eco_local_eligible" in u4a else check_strict_local_fastpath(j, ms)
            if is_loc:
                continue
        rw_list = list(u4a.get("reading_windows") or [])
        n_wins = len(rw_list) if rw_list else max(1, len(j.windows))
        if n_wins != 1:
            continue

        # Strict monophonic + no-tremolo + no-grace + low-mark safety gates for vertical batching
        ds = [m.get("density") or {} for m in ms]
        tot_ch = sum(int(d.get("chord_note_count") or 0) for d in ds)
        max_v = max((int(d.get("voice_count") or 0) for d in ds), default=0)
        tot_gr = sum(int(d.get("grace_count") or 0) for d in ds)
        max_mk = max((int(d.get("total_extra_marks") or 0) for d in ds), default=0)
        if tot_ch > 0 or max_v > 1 or tot_gr > 0 or max_mk > 8:
            continue
        if _has_tremolo_ostinato_pattern(ms):
            continue

        # Exclude dense vocal strips from batching to keep lyric alignment clean
        if is_vocal_job(j):
            max_ic = max((float(d.get("ink_ratio_corridor") or 0.0) for d in ds), default=0.0)
            tot_nv = sum(int(d.get("note_count") or 0) for d in ds)
            if max_ic >= 0.14 or tot_nv > 24:
                continue

        tot_n = sum(int(d.get("note_count") or 0) for d in ds)
        est_h = 280
        if rw_list and rw_list[0].get("zoom_height"):
            est_h = int(rw_list[0]["zoom_height"])
        elif j.clean_bbox_px and len(j.clean_bbox_px) == 4:
            est_h = max(160, int(round((j.clean_bbox_px[3] - j.clean_bbox_px[1]) * 1.4)))

        eligible_by_sys.setdefault((j.page_no, j.system_idx), []).append((j, tot_n, est_h))

    batches: list[list[Step4UnitJob]] = []
    batched_keys: set[str] = set()
    header_px = 34

    for sys_key in sorted(eligible_by_sys.keys()):
        items = sorted(eligible_by_sys[sys_key], key=lambda x: x[0].unit_idx)
        cur_jobs: list[Step4UnitJob] = []
        cur_notes = 0
        cur_h = 0
        for j, tn, eh in items:
            if cur_jobs and (
                len(cur_jobs) >= max_batch_units
                or (cur_notes + tn > max_batch_notes)
                or (cur_h + eh + header_px > max_batch_height_px)
            ):
                if len(cur_jobs) >= 2:
                    batches.append(cur_jobs)
                    for bj in cur_jobs:
                        batched_keys.add(bj.unit_key)
                cur_jobs = []
                cur_notes = 0
                cur_h = 0
            cur_jobs.append(j)
            cur_notes += tn
            cur_h += eh + header_px
        if len(cur_jobs) >= 2:
            batches.append(cur_jobs)
            for bj in cur_jobs:
                batched_keys.add(bj.unit_key)

    return batches, batched_keys


def check_strict_local_fastpath(
    job: Step4UnitJob,
    measures_out: list[dict[str, Any]],
) -> bool:
    """Strict 6-gate check for 'eco' draft preset pure-local Copista fast-path (0 API calls).
    Requires 1-staff non-vocal pitched strip, 0 chords, single voice, 0 low-conf notes,
    no extreme ledger lines, sparse marks, and 100% local beat conservation across every bar."""
    from fractions import Fraction

    if (
        job.n_staves != 1
        or job.is_grand
        or job.is_unpitched
        or is_vocal_job(job)
        or is_percussion_job(job)
        or is_drum_kit_job(job)
        or is_tab_only_job(job)
        or is_tab_pair_job(job)
        or (bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1)
        or not measures_out
    ):
        return False

    ds = [m.get("density") or {} for m in measures_out]
    if any(not d for d in ds):
        return False

    if not all(int(d.get("chord_note_count") or 0) == 0 and int(d.get("voice_count") or 0) <= 1 for d in ds):
        return False
    if not all(
        int(d.get("sub32_count") or 0) == 0
        and int(d.get("tuplet_note_count") or 0) == 0
        and int(d.get("det_tuplet_count") or 0) == 0
        and int(d.get("sub16_count") or 0) <= 2
        and int(d.get("mid_bar_clef_count") or 0) == 0
        and int(d.get("low_conf_note_count") or 0) == 0
        and max(int(d.get("anchor_accid_count") or 0), int(d.get("det_accid_count") or 0)) <= 1
        and int(d.get("det_curve_count") or 0) <= 2
        and int(d.get("det_expr_count") or 0) <= 2
        and int(d.get("det_ftrem_count") or 0) == 0
        and int(d.get("det_btrem_count") or 0) == 0
        and int(d.get("total_extra_marks") or 0) <= 6
        for d in ds
    ):
        return False

    all_notes = [a for m in measures_out for a in (m.get("anchors") or []) if a.get("kind") == "note"]
    if not all_notes:
        return False
    if not all(-3 <= int(a.get("staff_pos") or 0) <= 11 for a in all_notes):
        return False

    ts_val = None
    for tsp in job.time_signatures_prior:
        if isinstance(tsp, dict) and int(tsp.get("bar_in_system") or 0) == 1 and tsp.get("value"):
            ts_val = str(tsp["value"])
            break
        if isinstance(tsp, str) and tsp:
            ts_val = tsp
            break
    ts_p = parse_time_sig(ts_val) if ts_val else None
    if ts_p is None:
        return False

    exp_q = ts_p[2]
    for m in measures_out:
        ancs = m.get("anchors") or []
        if not ancs:
            continue
        q_sum = Fraction(0)
        for a in ancs:
            if a.get("chord") or a.get("grace"):
                continue
            ev: dict[str, Any] = {
                "kind": a["kind"],
                "type": a.get("type_draft") or "quarter",
                "dots": int(a.get("dots") or 0),
            }
            if a.get("tuplet_draft"):
                ev["tuplet"] = a["tuplet_draft"]
            q_sum += event_quarters(ev)
        if q_sum != exp_q:
            return False
    return True


def _plan_density_windows(
    job: Step4UnitJob,
    anchors_by_m: dict[int, list[dict[str, Any]]],
    *,
    max_strip_notes: int = 65,
    min_whole_scale: float = 1.25,
    target_max_width: float = 2600.0,
) -> list[tuple[int, int]]:
    """Plan Whole-Strip-First reading windows (0-based bar indices [s_i, e_i] inclusive).
    Packs the ENTIRE strip into 1 window whenever total notes <= max_strip_notes AND whole-strip zoom
    stays >= min_whole_scale (validated by Ablation A4: -40% cost, -73% calls, avoids barline clipping).
    Only splits ultra-dense strips (e.g. Ravel 80+ notes/strip) or ultra-wide strips into balanced sub-windows."""
    n_m = len(job.measure_boxes)
    if n_m <= 0:
        return []

    note_counts = [
        sum(1 for a in (anchors_by_m.get(job.global_m_start + i) or []) if a.get("kind") == "note")
        for i in range(n_m)
    ]
    tot_notes = sum(note_counts)
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
    span_w = max(1.0, float(job.measure_boxes[-1][1] - job.measure_boxes[0][0]) + 4.6 * avg_sp)
    whole_scale = target_max_width / span_w

    if tot_notes <= max_strip_notes and whole_scale >= min_whole_scale:
        return [(0, n_m - 1)]

    # Ultra-dense or ultra-wide strip: pack contiguous bars within both note budget and min zoom scale
    wins: list[tuple[int, int]] = []
    i = 0
    while i < n_m:
        if note_counts[i] >= 28:
            wins.append((i, i))
            i += 1
            continue
        j = i
        tot = note_counts[i]
        while (j + 1) < n_m:
            if note_counts[j + 1] >= 28:
                break
            if tot + note_counts[j + 1] > max_strip_notes:
                break
            sub_w = float(job.measure_boxes[j + 1][1] - job.measure_boxes[i][0]) + 4.6 * avg_sp
            if (target_max_width / max(1.0, sub_w)) < min_whole_scale:
                break
            j += 1
            tot += note_counts[j]
        wins.append((i, j))
        i = j + 1
    return wins


def _draw_five_color_guides(
    draw: ImageDraw.ImageDraw,
    staves_matched: list[dict[str, Any]],
    x_start: int,
    x_end: int,
    y_offset: int,
    scale: float,
    is_unpitched: bool,
) -> None:
    """Overlay crisp 1px color-coded staff-line guides (5-line standard/drum-kit, 6-line/4-line TAB)."""
    ext_colors = list(FIVE_LINE_COLORS) + [(6, 182, 212)]  # 6th string cyan for 6-line TAB
    for sm in staves_matched:
        n_lines = int(sm.get("staff_lines") or (1 if is_unpitched else 5))
        if n_lines <= 1:
            continue
        y0 = float(sm.get("y0_clean") or 0.0)
        y1 = float(sm.get("y1_clean") or 0.0)
        if y1 <= y0 + 4.0:
            continue
        step = (y1 - y0) / float(max(1, n_lines - 1))
        for line_idx in range(n_lines):
            col = ext_colors[line_idx % len(ext_colors)]
            yy = int(round((y0 + line_idx * step) * scale)) + y_offset
            draw.line([(x_start, yy), (x_end, yy)], fill=col, width=1)


def _render_zoomed_reading_windows(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    zoom_clean_dir: Path,
    anchored_dir: Path,
    *,
    win_ranges_override: list[tuple[int, int]] | None = None,
    hide_anchor_boxes: bool = False,
) -> list[dict[str, Any]]:
    """Render Old-Skill high-zoom (3x-4x) Clean Window (Image 1, NO orange lines over staff!)
    + 5-color Staff-Guide & #id:pitch/dur Anchor Overlay (Image 2) for each density-adapted window."""
    zoom_clean_dir.mkdir(parents=True, exist_ok=True)
    anchored_dir.mkdir(parents=True, exist_ok=True)

    clean_im = Image.open(job.clean_path).convert("RGB")
    clean_x0_page = float(job.clean_bbox_px[0])
    cw, ch = clean_im.size
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))

    # Extract left clef+key header strip from clean_im (before first note of bar 1) for bar > 1 windows
    hdr_strip_clean: Image.Image | None = None
    if job.measure_boxes:
        m0_x0 = max(0, int(round(job.measure_boxes[0][0] - clean_x0_page)))
        m0_anchors = anchors_by_m.get(job.global_m_start) or []
        first_note_x = min((a["cx_clean"] for a in m0_anchors), default=m0_x0 + 8.5 * avg_sp)
        hdr_x0 = max(0, m0_x0 - int(round(1.6 * avg_sp)))
        hdr_x1 = min(cw, max(hdr_x0 + int(round(5.0 * avg_sp)), int(round(first_note_x - 1.0 * avg_sp))))
        if hdr_x1 > hdr_x0 + 20:
            hdr_strip_clean = clean_im.crop((hdr_x0, 0, hdr_x1, ch))

    staff_colors = {
        1: ((220, 38, 38), (254, 242, 242), (248, 113, 113)),
        2: ((29, 78, 216), (239, 246, 255), (96, 165, 250)),
        3: ((15, 118, 110), (240, 253, 250), (45, 212, 191)),
        4: ((126, 34, 206), (250, 245, 255), (192, 132, 252)),
    }

    win_ranges = (
        list(win_ranges_override)
        if win_ranges_override is not None
        else _plan_density_windows(job, anchors_by_m)
    )
    out_windows: list[dict[str, Any]] = []

    for s_i, e_i in win_ranges:
        gm_a = job.global_m_start + s_i
        gm_b = job.global_m_start + e_i

        # Generous horizontal padding around barlines so repeat dots (:|| and ||:) are NEVER clipped
        pad_l = int(round(2.4 * avg_sp)) if s_i == 0 else int(round(2.0 * avg_sp))
        pad_r = int(round(2.2 * avg_sp))
        crop_x0 = max(0, int(round(job.measure_boxes[s_i][0] - clean_x0_page)) - pad_l)
        crop_x1 = min(cw, int(round(job.measure_boxes[e_i][1] - clean_x0_page)) + pad_r)
        if crop_x1 <= crop_x0 + 16:
            continue

        body = clean_im.crop((crop_x0, 0, crop_x1, ch))

        # Prepend clean clef+key reference strip for non-initial windows
        has_hdr = False
        hdr_w_raw = 0
        sep_w_raw = 8
        if s_i > 0 and hdr_strip_clean is not None:
            comb = Image.new("RGB", (hdr_strip_clean.width + sep_w_raw + body.width, ch), (255, 255, 255))
            # Slight cool blue tint on reference header only
            comb.paste(hdr_strip_clean, (0, 0))
            cd = ImageDraw.Draw(comb)
            cd.rectangle([hdr_strip_clean.width, 0, hdr_strip_clean.width + sep_w_raw - 1, ch], fill=(219, 234, 254))
            cd.line([(hdr_strip_clean.width + sep_w_raw // 2, 0), (hdr_strip_clean.width + sep_w_raw // 2, ch)], fill=(59, 130, 246), width=2)
            comb.paste(body, (hdr_strip_clean.width + sep_w_raw, 0))
            body = comb
            has_hdr = True
            hdr_w_raw = hdr_strip_clean.width + sep_w_raw

        # High zoom while keeping width <= 2600px so LLM API doesn't shrink it
        target_scale = 4.0 if body.width <= 650 else (3.0 if body.width <= 860 else min(3.0, 2600.0 / max(1, body.width)))
        target_scale = max(1.25, target_scale)

        bw_z = int(round(body.width * target_scale))
        bh_z = int(round(body.height * target_scale))
        body_z = body.resize((bw_z, bh_z), Image.Resampling.LANCZOS)

        # ---- IMAGE 1: High-zoom CLEAN window (measure pills & ticks ONLY in top banner, NEVER crossing staff!) ----
        banner_h = 46
        im1 = Image.new("RGB", (bw_z, banner_h + bh_z), (255, 255, 255))
        im1.paste(body_z, (0, banner_h))
        d1 = ImageDraw.Draw(im1)
        d1.rectangle([0, 0, bw_z - 1, banner_h - 1], fill=(248, 250, 252))
        d1.line([(0, banner_h - 1), (bw_z - 1, banner_h - 1)], fill=(203, 213, 225), width=2)
        f_pill = _load_font(22)
        if has_hdr:
            hx_z = int(round(hdr_w_raw * target_scale))
            d1.rectangle([0, 0, hx_z - 1, banner_h - 1], fill=(239, 246, 255))
            d1.text((10, 10), "Clef/Key Ref", fill=(30, 64, 175), font=_load_font(18))

        measures_in_win: list[dict[str, Any]] = []
        for mi in range(s_i, e_i + 1):
            gm = job.global_m_start + mi
            mx0_c = job.measure_boxes[mi][0] - clean_x0_page
            mx1_c = job.measure_boxes[mi][1] - clean_x0_page
            wx0_z = int(round((hdr_w_raw + (mx0_c - crop_x0)) * target_scale))
            wx1_z = int(round((hdr_w_raw + (mx1_c - crop_x0)) * target_scale))
            wx0_z = max(0, min(bw_z - 1, wx0_z))
            wx1_z = max(wx0_z + 10, min(bw_z - 1, wx1_z))

            # Tick marks ONLY in top banner (NEVER across staff lines or repeat barlines!)
            d1.line([(wx0_z, 4), (wx0_z, banner_h - 1)], fill=(234, 88, 12), width=3)
            d1.line([(wx1_z, 4), (wx1_z, banner_h - 1)], fill=(234, 88, 12), width=3)
            lbl = f"M{gm}"
            cx_m = (wx0_z + wx1_z) // 2
            pw_lbl = len(lbl) * 14 + 18
            d1.rounded_rectangle([cx_m - pw_lbl // 2, 7, cx_m + pw_lbl // 2, banner_h - 7], radius=6, fill=(255, 247, 237), outline=(234, 88, 12), width=2)
            d1.text((cx_m - pw_lbl // 2 + 9, 10), lbl, fill=(154, 52, 18), font=f_pill)

            measures_in_win.append({
                "global_m": gm,
                "bar_in_system": mi + 1,
                "x0": wx0_z,
                "x1": wx1_z,
                "is_overlap_left": False,
                "is_overlap_right": False,
            })

        w_stem = f"{job.unit_key}_m{gm_a:03d}-{gm_b:03d}"
        zoom_clean_name = f"{w_stem}_zoom.png"
        zoom_clean_path = zoom_clean_dir / zoom_clean_name
        im1.save(zoom_clean_path, format="PNG", optimize=True)

        # ---- IMAGE 2: Zoomed 5-Color Staff-Line Guide (+ optional #id:pitch/dur Anchor Overlay) ----
        top_band = 10 if hide_anchor_boxes else 76
        bot_band = 10 if hide_anchor_boxes else 76
        im2 = Image.new("RGB", (bw_z, top_band + banner_h + bh_z + bot_band), (255, 255, 255))
        im2.paste(im1, (0, top_band))
        d2 = ImageDraw.Draw(im2)

        # Draw crisp 1px 5-color/6-color staff-line guides across body region
        x_guide_start = int(round(hdr_w_raw * target_scale)) if has_hdr else 0
        _draw_five_color_guides(d2, staves_matched, x_guide_start, bw_z - 1, top_band + banner_h, target_scale, job.is_unpitched)

        f_tag = _load_font(18)
        top_lanes_last_x = [-9999, -9999, -9999]
        bot_lanes_last_x = [-9999, -9999, -9999]
        win_anchor_ids: list[int] = []

        if not hide_anchor_boxes:
            for mi in range(s_i, e_i + 1):
                gm = job.global_m_start + mi
                for a in anchors_by_m.get(gm) or []:
                    if a["kind"] != "note":
                        continue
                    win_anchor_ids.append(a["anchor_id"])
                    ax = int(round((hdr_w_raw + (a["cx_clean"] - crop_x0)) * target_scale))
                    ay = int(round(a["cy_clean"] * target_scale)) + top_band + banner_h
                    if ax < x_guide_start or ax >= bw_z:
                        continue

                    st_i = int(a["staff"])
                    fg, bg, line_col = staff_colors.get(st_i, staff_colors[1])
                    r = 5
                    d2.ellipse([(ax - r, ay - r), (ax + r, ay + r)], fill=fg, outline=(255, 255, 255))

                    dur_code = DUR_ABBREV.get(str(a.get("type_draft") or ""), "")
                    dots_s = "." * int(a.get("dots") or 0)
                    label = f"#{a['anchor_id']}:{a.get('pitch_draft') or ''}/{dur_code}{dots_s}"
                    tw = len(label) * 10 + 10
                    th = 21

                    use_top = (st_i == 1) if job.n_staves > 1 else (a["anchor_id"] % 2 == 1)
                    if use_top:
                        lane = min(range(3), key=lambda ln: 0 if ax - top_lanes_last_x[ln] >= tw + 4 else 10000 + top_lanes_last_x[ln])
                        tag_y = 4 + lane * (th + 3)
                        top_lanes_last_x[lane] = ax + tw
                        d2.line([(ax, ay - r), (ax, tag_y + th)], fill=line_col, width=1)
                    else:
                        lane = min(range(3), key=lambda ln: 0 if ax - bot_lanes_last_x[ln] >= tw + 4 else 10000 + bot_lanes_last_x[ln])
                        tag_y = im2.height - bot_band + 4 + lane * (th + 3)
                        bot_lanes_last_x[lane] = ax + tw
                        d2.line([(ax, ay + r), (ax, tag_y)], fill=line_col, width=1)

                    tx0 = max(2, min(bw_z - tw - 2, ax - tw // 2))
                    d2.rectangle([(tx0, tag_y), (tx0 + tw, tag_y + th)], fill=bg, outline=fg, width=1)
                    d2.text((tx0 + 4, tag_y + 1), label, fill=fg, font=f_tag)

        anch_name = f"{w_stem}_anchored.png"
        anch_path = anchored_dir / anch_name
        im2.save(anch_path, format="PNG", optimize=True)

        out_windows.append({
            "window_file": zoom_clean_name,
            "zoom_clean_path": str(zoom_clean_path),
            "anchored_file": anch_name,
            "anchored_path": str(anch_path),
            "bar_in_system_start": s_i + 1,
            "bar_in_system_end": e_i + 1,
            "global_m_start": gm_a,
            "global_m_end": gm_b,
            "has_clef_key_reminder": has_hdr,
            "zoom_scale": round(target_scale, 2),
            "measures_in_window": measures_in_win,
            "anchor_ids": win_anchor_ids,
        })

    return out_windows


def render_single_bar_windows_for_unit(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    bar_indices: list[int],
    zoom_clean_dir: Path,
    anchored_dir: Path,
) -> list[dict[str, Any]]:
    """Render dedicated 3x-4x single-measure zoomed dual-image windows for verified bar indices (used by 'max' Pass 2)."""
    valid_idxs = [i for i in bar_indices if 0 <= i < len(job.measure_boxes)]
    if not valid_idxs:
        return []
    return _render_zoomed_reading_windows(
        job,
        staves_matched,
        anchors_by_m,
        zoom_clean_dir,
        anchored_dir,
        win_ranges_override=[(i, i) for i in valid_idxs],
    )


def run_step4a(
    run_dir: Path | str,
    jobs: list[Step4UnitJob],
    *,
    force: bool = False,
    skip_all_rest: bool = False,
    progress_cb: Any = None,
    max_bars_per_window: int | None = None,
    hide_tab_anchor_boxes: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Step 4a Copista-28m draft extraction and render zoomed fine-reading windows."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    step4_dir.mkdir(parents=True, exist_ok=True)
    out_path = step4_dir / "step4a_copista.json"
    zoom_clean_dir = step4_dir / "zoom_clean"
    anchored_dir = step4_dir / "anchored"
    tmp_dir = step4_dir / "_tmp_copista"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    layout_run_id = jobs[0].layout_run_id if jobs else ""
    existing = None if force else load_json_if_exists(out_path)
    cached_units: dict[str, dict[str, Any]] = {}
    if (
        isinstance(existing, dict)
        and existing.get("schema_version") == "step4a_v2"
        and existing.get("layout_run_id") == layout_run_id
    ):
        for u in existing.get("units") or []:
            if u.get("unit_key"):
                cached_units[str(u["unit_key"])] = u

    _ensure_copista_env()
    model = None
    cop_pipe = None
    read_revised = None

    units_out: list[dict[str, Any]] = []
    computed_count = 0
    reused_count = 0
    resliced_any = False
    total_jobs = len(jobs)

    def _emit_4a(done_n: int, j_obj: Step4UnitJob) -> None:
        if progress_cb is not None:
            try:
                progress_cb(done_n, total_jobs, j_obj.label_zh or j_obj.canonical_instrument or j_obj.unit_key)
            except Exception:
                pass

    def _precision_win_ranges(
        j_obj: Step4UnitJob,
        tier_val: str = "dense",
        density_map: dict[int, dict[str, Any]] | None = None,
    ) -> list[tuple[int, int]] | None:
        if max_bars_per_window is None or int(max_bars_per_window) <= 0:
            return None
        # Only micro-slice genuinely dense/note-heavy units into 1-2 bar windows;
        # simple/resting units (e.g. resting top staff carrying only chord symbols) stay 1 window.
        if tier_val != "dense":
            return None
        n_m = len(j_obj.measure_boxes)
        if n_m <= 0:
            return None
        step = max(1, int(max_bars_per_window))
        # Ultra-dense multi-staff bars (e.g. Ravel 32nd-note piano with >=22 notes or >=10 accidentals in a bar):
        # slice to 1 bar per window so desktop Agents' ViewImage never blurs wide strips and never needs PIL cropping!
        if step > 1 and density_map and j_obj.n_staves >= 2 and not j_obj.is_tab_pair:
            max_bar_n = max((int(d.get("note_count") or 0) for d in density_map.values()), default=0)
            max_bar_acc = max((int(d.get("det_accid_count") or 0) for d in density_map.values()), default=0)
            if max_bar_n >= 22 or max_bar_acc >= 10:
                step = 1
        return [(i, min(n_m - 1, i + step - 1)) for i in range(0, n_m, step)]

    def _should_hide_anchors(j_obj: Step4UnitJob) -> bool:
        if not hide_tab_anchor_boxes:
            return False
        return bool(j_obj.is_tab_pair or str(j_obj.staff_type or "").strip().lower() in ("drum-kit", "tab"))

    for job_i, job in enumerate(jobs, start=1):
        hide_anch_this = _should_hide_anchors(job)
        if job.unit_key in cached_units:
            cu = cached_units[job.unit_key]
            density_by_m_c = {
                int(m.get("global_m") or 0): dict(m.get("density") or {})
                for m in (cu.get("measures") or [])
                if m.get("global_m") is not None
            }
            live_tier, live_tier_reason = (
                classify_unit_density_tier(job, density_by_m_c)
                if density_by_m_c
                else (str(cu.get("recommended_tier") or "dense"), str(cu.get("tier_reason") or ""))
            )
            eff_ranges_c = _precision_win_ranges(job, live_tier, density_by_m_c)
            eff_cap_for_unit = (
                (eff_ranges_c[0][1] - eff_ranges_c[0][0] + 1)
                if (eff_ranges_c and live_tier == "dense")
                else (max_bars_per_window if live_tier == "dense" else None)
            )
            wins_ok = all(
                Path(rw.get("zoom_clean_path") or "").exists() and Path(rw.get("anchored_path") or "").exists()
                for rw in (cu.get("reading_windows") or [])
            )
            same_win_cap = (
                cu.get("max_bars_per_window") == eff_cap_for_unit
                and bool(cu.get("hide_anchor_boxes", False)) == hide_anch_this
                and str(cu.get("recommended_tier") or "") == live_tier
            )
            if (
                wins_ok
                and same_win_cap
                and cu.get("reading_windows") is not None
                and cu.get("density_version") == DENSITY_VERSION
                and cu.get("window_plan_version") == WINDOW_PLAN_VERSION
                and cu.get("recommended_tier")
            ):
                units_out.append(cu)
                reused_count += 1
                _emit_4a(job_i, job)
                continue
            # Fast re-slice path: Copista 4a anchors/density already exist, only tier/window-cap/overlay changed
            if (
                not same_win_cap
                and cu.get("density_version") == DENSITY_VERSION
                and cu.get("staves_matched") is not None
                and cu.get("measures") is not None
            ):
                rec_tier_c = live_tier
                if rec_tier_c == "skip":
                    cu_new = dict(cu)
                    cu_new["recommended_tier"] = "skip"
                    cu_new["tier_reason"] = live_tier_reason
                    cu_new["max_bars_per_window"] = None
                    cu_new["hide_anchor_boxes"] = hide_anch_this
                    cu_new["reading_windows"] = []
                    units_out.append(cu_new)
                    cached_units[job.unit_key] = cu_new
                    reused_count += 1
                    resliced_any = True
                    _emit_4a(job_i, job)
                    continue
                anchors_by_m_c = {
                    int(m.get("global_m") or 0): list(m.get("anchors") or [])
                    for m in (cu.get("measures") or [])
                    if m.get("global_m") is not None
                }
                rw_new = _render_zoomed_reading_windows(
                    job,
                    cu.get("staves_matched") or [],
                    anchors_by_m_c,
                    zoom_clean_dir,
                    anchored_dir,
                    win_ranges_override=eff_ranges_c,
                    hide_anchor_boxes=hide_anch_this,
                )
                for rw in rw_new:
                    rw["density_summary"] = _aggregate_window_density(
                        rw.get("measures_in_window") or [], density_by_m_c
                    )
                    rw["recommended_tier"] = rec_tier_c
                cu_new = dict(cu)
                cu_new["recommended_tier"] = rec_tier_c
                cu_new["tier_reason"] = live_tier_reason
                cu_new["window_plan_version"] = WINDOW_PLAN_VERSION
                cu_new["max_bars_per_window"] = eff_cap_for_unit
                cu_new["hide_anchor_boxes"] = hide_anch_this
                cu_new["reading_windows"] = rw_new
                units_out.append(cu_new)
                cached_units[job.unit_key] = cu_new
                reused_count += 1
                resliced_any = True
                _emit_4a(job_i, job)
                continue

        if skip_all_rest and job.all_rest and job.unit_trust != "weak" and not (bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1):
            skip_staves = [
                {
                    "staff_local_idx": st.staff_local_idx,
                    "staff_id": st.staff_id,
                    "copista_staff_idx": None,
                    "y0_clean": round(st.y0 - job.clean_bbox_px[1], 2),
                    "y1_clean": round(st.y1 - job.clean_bbox_px[1], 2),
                    "sp": round(st.sp, 2),
                    "prior_clef": st.clef,
                    "prior_fifths": st.key_fifths,
                    "detected_clef": None,
                    "clef_events": [],
                }
                for st in job.staves
            ]
            skip_im = Image.open(job.clean_path).convert("L") if job.clean_path.exists() else None
            skip_density = _compute_measure_density_metrics(job, skip_staves, {}, {}, skip_im)
            unit_rec = {
                "unit_key": job.unit_key,
                "page_no": job.page_no,
                "system_idx": job.system_idx,
                "unit_idx": job.unit_idx,
                "draft_mode": "skipped_all_rest",
                "density_version": DENSITY_VERSION,
                "window_plan_version": WINDOW_PLAN_VERSION,
                "recommended_tier": "skip",
                "tier_reason": "step2_all_rest",
                "staves_matched": skip_staves,
                "measures": [
                    {
                        "global_m": job.global_m_start + mi,
                        "bar_in_system": mi + 1,
                        "x0_clean": round(mx0 - job.clean_bbox_px[0], 1),
                        "x1_clean": round(mx1 - job.clean_bbox_px[0], 1),
                        "anchors": [],
                        "density": skip_density.get(job.global_m_start + mi) or {},
                    }
                    for mi, (mx0, mx1) in enumerate(job.measure_boxes)
                ],
                "reading_windows": [],
            }
            units_out.append(unit_rec)
            cached_units[job.unit_key] = unit_rec
            computed_count += 1
            _emit_4a(job_i, job)
            continue

        raw_im = Image.open(job.clean_path).convert("L")
        bypass_drum = is_drum_kit_job(job)
        bypass_tab = is_tab_only_job(job)

        if bypass_drum or bypass_tab:
            draft_mode = "drum_kit_vlm_direct" if bypass_drum else "tab_vlm_direct"
            staves_matched = [
                {
                    "staff_local_idx": st.staff_local_idx,
                    "staff_id": st.staff_id,
                    "copista_staff_idx": None,
                    "y0_clean": round(st.y0 - job.clean_bbox_px[1], 2),
                    "y1_clean": round(st.y1 - job.clean_bbox_px[1], 2),
                    "sp": round(st.sp, 2),
                    "prior_clef": st.clef,
                    "prior_fifths": st.key_fifths,
                    "staff_lines": int(getattr(st, "staff_lines", 5) or (job.tab_lines if bypass_tab and job.tab_lines else 5)),
                    "detected_clef": None,
                    "clef_events": [],
                }
                for st in job.staves
            ]
            anchors = []
            det_counts_by_m = {}
        else:
            if model is None:
                from app.copista_adapter import _get_evidence_model
                from copisteria import pipeline as _cop_pipe
                from copisteria.revise import read_revised as _read_revised

                model = _get_evidence_model()
                cop_pipe = _cop_pipe
                read_revised = _read_revised

            avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
            scale = 1.0
            if avg_sp > 0 and avg_sp < 13.5:
                scale = min(1.85, 15.0 / avg_sp)
            if raw_im.width * scale < 1500:
                scale = max(scale, min(2.0, 1600.0 / max(1, raw_im.width)))

            omr_w = max(1, int(round(raw_im.width * scale)))
            omr_h = max(1, int(round(raw_im.height * scale)))
            omr_im = raw_im.resize((omr_w, omr_h), Image.Resampling.LANCZOS) if abs(scale - 1.0) > 1e-3 else raw_im

            pad_x = 60
            pad_y = max(110, int(round(omr_h * 0.25)))
            canvas = Image.new("L", (omr_w + 2 * pad_x, omr_h + 2 * pad_y), 255)
            canvas.paste(omr_im, (pad_x, pad_y))
            tmp_png = tmp_dir / f"{job.unit_key}.png"
            canvas.save(tmp_png)

            try:
                dets, cands, feats = cop_pipe.inputs(tmp_png, model)
                det_counts_by_m = _collect_det_symbol_counts(job, dets, scale, pad_x)
                if str(job.staff_type or "").lower() == "1-line":
                    draft_mode = "percussion_dets"
                    staves_matched, anchors = _extract_1line_percussion_anchors(job, dets, scale, pad_x, pad_y)
                else:
                    draft_mode = "copista_5line"
                    rd_res = read_revised(
                        dets,
                        canvas.width,
                        canvas.height,
                        model,
                        device="cpu",
                        attention=False,
                        image=canvas,
                        cands=cands,
                        feats=feats,
                    )
                    staves_matched, anchors = _extract_5line_anchors(job, rd_res, scale, pad_x, pad_y)
                    if is_tab_pair_job(job):
                        draft_mode = "copista_5line_plus_tab"
                        tab_local_idxs = {
                            st.staff_local_idx
                            for st in job.staves
                            if str(st.clef or "").strip().upper() == "TAB" or int(getattr(st, "staff_lines", 5) or 5) != 5
                        }
                        if tab_local_idxs:
                            anchors = [a for a in anchors if int(a.get("staff") or 1) not in tab_local_idxs]
            finally:
                for tmp_f in tmp_dir.glob(f"{job.unit_key}.*"):
                    try:
                        tmp_f.unlink()
                    except OSError:
                        pass

        anchors_by_m: dict[int, list[dict[str, Any]]] = {}
        for a in anchors:
            anchors_by_m.setdefault(int(a["global_m"]), []).append(a)

        density_by_m = _compute_measure_density_metrics(
            job, staves_matched, anchors_by_m, det_counts_by_m, raw_im
        )
        rec_tier, tier_reason = classify_unit_density_tier(job, density_by_m)

        measures_out: list[dict[str, Any]] = []
        for mi, (mx0, mx1) in enumerate(job.measure_boxes):
            gm = job.global_m_start + mi
            measures_out.append({
                "global_m": gm,
                "bar_in_system": mi + 1,
                "x0_clean": round(mx0 - job.clean_bbox_px[0], 1),
                "x1_clean": round(mx1 - job.clean_bbox_px[0], 1),
                "anchors": anchors_by_m.get(gm) or [],
                "density": density_by_m.get(gm) or {},
            })

        eff_ranges_fresh = _precision_win_ranges(job, rec_tier, density_by_m)
        eff_cap_fresh = (
            (eff_ranges_fresh[0][1] - eff_ranges_fresh[0][0] + 1)
            if (eff_ranges_fresh and rec_tier == "dense")
            else (max_bars_per_window if rec_tier == "dense" else None)
        )
        reading_windows = (
            []
            if rec_tier == "skip"
            else _render_zoomed_reading_windows(
                job,
                staves_matched,
                anchors_by_m,
                zoom_clean_dir,
                anchored_dir,
                win_ranges_override=eff_ranges_fresh,
                hide_anchor_boxes=hide_anch_this,
            )
        )
        for rw in reading_windows:
            rw["density_summary"] = _aggregate_window_density(
                rw.get("measures_in_window") or [], density_by_m
            )
            rw["recommended_tier"] = rec_tier

        eco_local_ok = check_strict_local_fastpath(job, measures_out) if rec_tier != "skip" else False

        unit_rec = {
            "unit_key": job.unit_key,
            "page_no": job.page_no,
            "system_idx": job.system_idx,
            "unit_idx": job.unit_idx,
            "draft_mode": draft_mode,
            "density_version": DENSITY_VERSION,
            "window_plan_version": WINDOW_PLAN_VERSION,
            "max_bars_per_window": eff_cap_fresh,
            "hide_anchor_boxes": hide_anch_this,
            "recommended_tier": rec_tier,
            "tier_reason": tier_reason,
            "eco_local_eligible": eco_local_ok,
            "staves_matched": staves_matched,
            "measures": measures_out,
            "reading_windows": reading_windows,
        }
        units_out.append(unit_rec)
        cached_units[job.unit_key] = unit_rec
        computed_count += 1
        _emit_4a(job_i, job)

        atomic_write_json(
            out_path,
            {
                "schema_version": "step4a_v2",
                "layout_run_id": layout_run_id,
                "units": list(cached_units.values()),
            },
        )

    if resliced_any:
        atomic_write_json(
            out_path,
            {
                "schema_version": "step4a_v2",
                "layout_run_id": layout_run_id,
                "units": list(cached_units.values()),
            },
        )

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    elapsed = round(time.perf_counter() - t0, 2)
    final_doc = {
        "schema_version": "step4a_v2",
        "layout_run_id": layout_run_id,
        "units": units_out,
    }
    tier_counts = {"skip": 0, "simple": 0, "dense": 0}
    for u in units_out:
        t_k = str(u.get("recommended_tier") or "dense")
        tier_counts[t_k] = tier_counts.get(t_k, 0) + 1
    stats = {
        "units_total": len(units_out),
        "units_computed": computed_count,
        "units_reused": reused_count,
        "tier_counts": tier_counts,
        "reading_windows_total": sum(len(u.get("reading_windows") or []) for u in units_out),
        "anchors_total": sum(len(m.get("anchors") or []) for u in units_out for m in (u.get("measures") or [])),
        "elapsed_sec": elapsed,
    }
    return final_doc, stats
