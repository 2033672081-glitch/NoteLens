from __future__ import annotations

import math
import os
import re
import shutil
import threading
import uuid
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .copista_adapter import (
    _load_page_layout_measure_boxes,
    _scale_elem_durations,
)
from .score_analyzer import _CLEF_MID_LINE, _DIATONIC_STEPS, _key_alter_for_step

_CACHED_DETECTOR: Any = None
_CACHED_DETECTOR_LOCK = threading.Lock()


def _get_cached_detector() -> Any:
    """Return a singleton copisteria Detector instance cached in memory."""
    global _CACHED_DETECTOR
    if _CACHED_DETECTOR is not None:
        return _CACHED_DETECTOR
    with _CACHED_DETECTOR_LOCK:
        if _CACHED_DETECTOR is None:
            from copisteria.detect import Detector

            _CACHED_DETECTOR = Detector()
    return _CACHED_DETECTOR


_ACCID_CLASS_TO_ALTER: dict[str, int] = {
    "accid_sharp": 1,
    "accid_natsharp": 1,
    "accid_su": 1,
    "accid_sd": 1,
    "accid_flat": -1,
    "accid_natflat": -1,
    "accid_fu": -1,
    "accid_fd": -1,
    "accid_bf": -1,
    "accid_natural": 0,
    "accid_nu": 0,
    "accid_nd": 0,
    "accid_dsharp": 2,
    "accid_dflat": -2,
}
_ALTER_TO_ACC_TAG: dict[int, str] = {
    1: "sharp",
    -1: "flat",
    0: "natural",
    2: "double-sharp",
    -2: "flat-flat",
}


def _read_system_layout_staves(page_xml_path: Path, sys_idx: int) -> dict[int, list[tuple[float, float, float]]]:
    """Read {part_idx: [(y0, y1, sp), ...]} for sys_idx from page_XXX.layout.json."""
    import json

    lp = page_xml_path.with_suffix(".layout.json")
    if not lp.exists():
        return {}
    try:
        data = json.loads(lp.read_text(encoding="utf-8"))
        systems = data.get("systems") or []
        if not systems:
            return {}
        sy = systems[min(max(0, sys_idx), len(systems) - 1)]
        out: dict[int, list[tuple[float, float, float]]] = {}
        for p in sy.get("parts") or []:
            pidx = int(p.get("part_idx", len(out)))
            st_list = []
            for sd in p.get("staves") or []:
                st_list.append((float(sd["y0"]), float(sd["y1"]), float(sd.get("sp", 10.0))))
            if st_list:
                out[pidx] = st_list
        return out
    except Exception:
        return {}

_SHORT_TYPES = {"eighth", "16th", "32nd", "64th", "128th"}
_TYPE_TO_QUARTERS = {
    "whole": Fraction(4, 1),
    "half": Fraction(2, 1),
    "quarter": Fraction(1, 1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
}
_TYPE_TO_BEAMS = {
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
    "64th": 4,
    "128th": 5,
}


def _note_pitch_label(note_el: ET.Element) -> str:
    if note_el.find("rest") is not None:
        return "休止"
    p = note_el.find("pitch")
    if p is None:
        return "?"
    step = (p.findtext("step") or "?").strip()
    octv = (p.findtext("octave") or "").strip()
    alt_txt = (p.findtext("alter") or "").strip()
    acc = ""
    if alt_txt == "1":
        acc = "#"
    elif alt_txt == "-1":
        acc = "b"
    elif alt_txt == "2":
        acc = "##"
    elif alt_txt == "-2":
        acc = "bb"
    return f"{step}{acc}{octv}"


def _note_time_mod(note_el: ET.Element) -> tuple[int, int] | None:
    tm = note_el.find("time-modification")
    if tm is None:
        return None
    a = (tm.findtext("actual-notes") or "").strip()
    n = (tm.findtext("normal-notes") or "").strip()
    if a.isdigit() and n.isdigit() and int(a) > 0 and int(n) > 0:
        return int(a), int(n)
    return None


def _is_melodic_main_note(el: ET.Element, target_staff: int) -> bool:
    if el.tag != "note":
        return False
    if el.find("grace") is not None or el.find("chord") is not None or el.find("rest") is not None:
        return False
    st_txt = (el.findtext("staff") or "1").strip()
    st_no = int(st_txt) if st_txt.isdigit() else 1
    return st_no == target_staff


def _measure_effective_state(part_el: ET.Element, target_m_idx_0: int) -> tuple[int, int, int]:
    """Return (divisions, beats, beat_type) in effect at 0-based measure index target_m_idx_0."""
    cur_div = 1
    cur_beats = 4
    cur_bt = 4
    measures = part_el.findall("measure")
    for i, m in enumerate(measures):
        attr = m.find("attributes")
        if attr is not None:
            d_txt = (attr.findtext("divisions") or "").strip()
            if d_txt.isdigit() and int(d_txt) > 0:
                cur_div = int(d_txt)
            t_el = attr.find("time")
            if t_el is not None:
                b_txt = (t_el.findtext("beats") or "").strip()
                bt_txt = (t_el.findtext("beat-type") or "").strip()
                if b_txt.isdigit() and bt_txt.isdigit() and int(b_txt) > 0 and int(bt_txt) > 0:
                    cur_beats = int(b_txt)
                    cur_bt = int(bt_txt)
        if i >= target_m_idx_0:
            break
    return cur_div, cur_beats, cur_bt


def _measure_effective_clef_and_key(part_el: ET.Element, target_m_idx_0: int, staff_no: int) -> tuple[str, int]:
    """Return (clef_code, fifths) in effect at 0-based measure index target_m_idx_0."""
    cur_clef = "G2"
    cur_fifths = 0
    measures = part_el.findall("measure")
    for i, m in enumerate(measures):
        attr = m.find("attributes")
        if attr is not None:
            f_txt = (attr.findtext("key/fifths") or "").strip()
            if f_txt.lstrip("-").isdigit():
                cur_fifths = int(f_txt)
            for cl in attr.findall("clef"):
                c_no = int((cl.get("number") or "1").strip() or "1")
                if c_no == staff_no or len(attr.findall("clef")) == 1:
                    s = (cl.findtext("sign") or "").strip().upper()
                    ln = (cl.findtext("line") or "").strip()
                    if f"{s}{ln}" in _CLEF_MID_LINE:
                        cur_clef = f"{s}{ln}"
        if i >= target_m_idx_0:
            break
    return cur_clef, cur_fifths


def _estimate_staff_mid_y(strip_img: Image.Image, sp: float) -> float:
    """Locate the middle line (line 3 of 5) of the staff inside strip_img via horizontal dark projection."""
    gray = np.asarray(strip_img.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    row_dark = (gray < 175).mean(axis=1)
    # Find the y_top (line 1 of 5) maximizing total darkness at y, y+sp, y+2sp, y+3sp, y+4sp
    best_score = -1.0
    best_top = h * 0.5 - 2.0 * sp
    max_top = max(1, int(h - 4.0 * sp - 1))
    for y0 in range(0, max_top):
        sc = 0.0
        for k in range(5):
            yk = int(round(y0 + k * sp))
            if 0 <= yk < h:
                lo = max(0, yk - 1)
                hi = min(h, yk + 2)
                sc += float(row_dark[lo:hi].max())
        if sc > best_score:
            best_score = sc
            best_top = float(y0)
    return best_top + 2.0 * sp


def _y_to_pitch(hy: float, mid_y: float, sp: float, clef_code: str, fifths: int) -> tuple[str, int, int, str]:
    """Map a notehead y pixel to (step, octave, alter, label)."""
    mid_dia = _CLEF_MID_LINE.get(clef_code, 34)
    step_off = int(round((mid_y - hy) / max(1.0, 0.5 * sp)))
    dia = mid_dia + step_off
    octv, s_idx = divmod(dia, 7)
    step = _DIATONIC_STEPS[s_idx]
    alter = _key_alter_for_step(fifths, step)
    acc = "#" if alter == 1 else ("b" if alter == -1 else "")
    return step, octv, alter, f"{step}{acc}{octv}"


def _detect_system_measure_boxes_fallback(
    page_img: Image.Image,
    page_xml_path: Path,
    sys_idx: int,
    expected_measures: int,
) -> list[tuple[float, float]]:
    """Fallback barline detection via vertical dark-pixel projection across system staves."""
    layout_staves = _read_system_layout_staves(page_xml_path, sys_idx)
    w, h = page_img.size
    gray = np.asarray(page_img.convert("L"), dtype=np.uint8)
    dark = (gray < 175).astype(np.float32)

    staff_bands: list[tuple[int, int]] = []
    if layout_staves:
        for st_list in layout_staves.values():
            for y0, y1, _sp in st_list:
                iy0 = max(0, int(round(y0)))
                iy1 = min(h, int(round(y1)) + 1)
                if iy1 > iy0 + 4:
                    staff_bands.append((iy0, iy1))
    if not staff_bands:
        staff_bands = [(0, h)]

    # For each x, compute how many staves have a strong vertical stroke spanning [y0, y1]
    score = np.zeros(w, dtype=np.float32)
    for iy0, iy1 in staff_bands:
        band_mean = dark[iy0:iy1, :].mean(axis=0)
        score += (band_mean >= 0.72).astype(np.float32)
    score /= max(1, len(staff_bands))

    # Find barline x-clusters where a high share of staves have a vertical line
    thresh = 0.45 if len(staff_bands) >= 3 else 0.75
    cols = np.where(score >= thresh)[0]
    peaks: list[tuple[float, float]] = []
    if len(cols) > 0:
        run_s = int(cols[0])
        run_e = int(cols[0])
        for c in cols[1:]:
            ci = int(c)
            if ci <= run_e + 4:
                run_e = ci
            else:
                if run_e - run_s <= 18:
                    cx = 0.5 * (run_s + run_e)
                    pk = float(score[run_s : run_e + 1].max())
                    peaks.append((cx, pk))
                run_s = ci
                run_e = ci
        if run_e - run_s <= 18:
            cx = 0.5 * (run_s + run_e)
            pk = float(score[run_s : run_e + 1].max())
            peaks.append((cx, pk))

    # Merge double barlines (closer than 1.8% of width)
    min_gap = max(25.0, w * 0.018)
    merged_xs: list[float] = []
    for cx, _pk in peaks:
        if not merged_xs or (cx - merged_xs[-1]) >= min_gap:
            merged_xs.append(cx)
        else:
            # Keep the outer edge for rightmost barline, else average
            merged_xs[-1] = 0.5 * (merged_xs[-1] + cx)

    # Filter out margin noise
    merged_xs = [x for x in merged_xs if w * 0.02 <= x <= w * 0.99]

    n = max(1, expected_measures)
    # Drop orchestral left bracket line before the true staff start barline
    while len(merged_xs) >= n + 2 and (merged_xs[1] - merged_xs[0]) < w * 0.035:
        merged_xs.pop(0)
    if len(merged_xs) == n + 1:
        return [(merged_xs[i], merged_xs[i + 1]) for i in range(n)]

    if len(merged_xs) > n + 1:
        # Keep leftmost and rightmost, then pick n-1 internal barlines with strongest score
        left_x = merged_xs[0]
        right_x = merged_xs[-1]
        internals = merged_xs[1:-1]
        # Score each internal barline
        scored = []
        for x in internals:
            ix = min(w - 1, max(0, int(round(x))))
            s_val = float(score[max(0, ix - 2) : min(w, ix + 3)].max())
            scored.append((s_val, x))
        scored.sort(key=lambda t: t[0], reverse=True)
        chosen = sorted([x for _s, x in scored[: max(0, n - 1)]])
        xs = [left_x] + chosen + [right_x]
        if len(xs) == n + 1:
            return [(xs[i], xs[i + 1]) for i in range(n)]

    # Uniform fallback between detected left/right bounds
    left_x = merged_xs[0] if merged_xs else w * 0.06
    right_x = merged_xs[-1] if len(merged_xs) >= 2 else w * 0.96
    if right_x <= left_x + 40:
        left_x, right_x = w * 0.06, w * 0.96
    step = (right_x - left_x) / n
    return [(left_x + i * step, left_x + (i + 1) * step) for i in range(n)]


def _crop_staff_strip(
    page_img: Image.Image,
    page_xml_path: Path,
    sys_idx: int,
    page_part_idx: int,
    staff_no_in_part: int,
    out_dir: Path,
    page_no: int,
) -> tuple[Image.Image, float]:
    """Load existing lossless strip PNG if available, otherwise crop from full-res page_img."""
    layout_staves = _read_system_layout_staves(page_xml_path, sys_idx)
    sp = 10.0
    if layout_staves and page_part_idx in layout_staves and layout_staves[page_part_idx]:
        st_list = layout_staves[page_part_idx]
        idx = min(max(0, staff_no_in_part - 1), len(st_list) - 1)
        sp = float(st_list[idx][2])

    # Check if rescan strip PNG already exists
    tag = f"s{staff_no_in_part}"
    existing = out_dir / f"rescan_strip_p{page_no:03d}_sys{sys_idx + 1}_part{page_part_idx + 1}_{tag}.png"
    if existing.exists():
        try:
            st_im = Image.open(existing).convert("RGB")
            if st_im.width == page_img.width:
                return st_im, sp
        except Exception:
            pass

    # Crop from full-res page_img using layout staves
    w, h = page_img.size
    if layout_staves and page_part_idx in layout_staves and layout_staves[page_part_idx]:
        all_staves = sorted(
            [(y0, y1, s, p_i) for p_i, sl in layout_staves.items() for (y0, y1, s) in sl],
            key=lambda t: t[0],
        )
        st_list = layout_staves[page_part_idx]
        idx = min(max(0, staff_no_in_part - 1), len(st_list) - 1)
        ty0, ty1, sp = st_list[idx]
        pad_up = max(4.8 * sp, 32.0)
        pad_dn = max(4.8 * sp, 32.0)
        cy0 = max(0, int(round(ty0 - pad_up)))
        cy1 = min(h, int(round(ty1 + pad_dn)))
        for ay0, ay1, _asp, _ap in all_staves:
            if ay1 < ty0 - 2.0:
                mid = int(round((ay1 + ty0) * 0.5))
                cy0 = max(cy0, mid)
            elif ay0 > ty1 + 2.0:
                mid = int(round((ty1 + ay0) * 0.5))
                cy1 = min(cy1, mid)
        if cy1 <= cy0 + 10:
            cy0 = max(0, int(round(ty0 - 30)))
            cy1 = min(h, int(round(ty1 + 30)))
        return page_img.crop((0, cy0, w, cy1)).convert("RGB"), float(sp)

    return page_img.convert("RGB"), sp


def _pair_accidentals_to_heads(
    raw_heads: list[tuple[float, float]],
    raw_accs: list[tuple[float, float, int]],
    sp: float,
) -> list[tuple[float, float, int | None]]:
    """Collapse chord noteheads at nearly identical x, and pair detected accid_* boxes to their right-hand notehead."""
    raw_heads.sort(key=lambda p: p[0])
    merged: list[list[Any]] = []
    x_tol = max(3.5, sp * 0.55)
    for hx, hy in raw_heads:
        if not merged or (hx - merged[-1][0]) > x_tol:
            merged.append([hx, hy, None])
        else:
            merged[-1][0] = 0.5 * (merged[-1][0] + hx)
            merged[-1][1] = 0.5 * (merged[-1][1] + hy)

    max_dx = max(28.0, 3.2 * sp)
    max_dy = max(15.0, 1.65 * sp)
    for ax, ay, alt_val in raw_accs:
        best_idx = -1
        best_dist = float("inf")
        for i, (hx, hy, _cur_a) in enumerate(merged):
            dx = hx - ax
            dy = abs(hy - ay)
            if -2.0 <= dx <= max_dx and dy <= max_dy:
                dist = max(0.0, dx) + dy * 1.4
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
        if best_idx >= 0:
            merged[best_idx][2] = alt_val

    return [(float(m[0]), float(m[1]), m[2]) for m in merged]


def _heads_to_notes_data(
    heads_with_acc: list[tuple[float, float, int | None]],
    mid_y: float,
    sp: float,
    clef_code: str,
    fifths: int,
) -> list[dict[str, Any]]:
    """Convert [(hx, hy, acc_alter), ...] to pitch dicts, propagating in-measure temporary accidentals per (step, octave)."""
    active_alters: dict[tuple[str, int], int] = {}
    out: list[dict[str, Any]] = []
    for hx, hy, exp_alt in heads_with_acc:
        step, octv, def_alt, _pl = _y_to_pitch(hy, mid_y, sp, clef_code, fifths)
        acc_tag: str | None = None
        if exp_alt is not None:
            alt = int(exp_alt)
            active_alters[(step, octv)] = alt
            acc_tag = _ALTER_TO_ACC_TAG.get(alt)
        elif (step, octv) in active_alters:
            alt = active_alters[(step, octv)]
        else:
            alt = def_alt
        acc_sym = "#" if alt == 1 else ("b" if alt == -1 else ("x" if alt == 2 else ("bb" if alt == -2 else "")))
        out.append(
            {
                "x": round(hx, 1),
                "y": round(hy, 1),
                "pitch": f"{step}{acc_sym}{octv}",
                "pitch_step": step,
                "pitch_octave": octv,
                "pitch_alter": alt,
                "accidental_tag": acc_tag,
                "from_detector": True,
            }
        )
    return out


def _infer_group_normal_and_type(n: int, beats_q: Fraction, forced_note_type: str = "auto") -> tuple[int, str, bool]:
    """Infer (normal_notes, note_type, is_plain_non_tuplet) for a group of n notes occupying beats_q quarter notes."""
    if forced_note_type in _TYPE_TO_QUARTERS:
        base_q = _TYPE_TO_QUARTERS[forced_note_type]
        norm = max(1, int(round(float(beats_q / base_q))))
        is_plain = (n == norm) and (beats_q == base_q * norm)
        return norm, forced_note_type, is_plain

    # 1. Check if n notes dividing beats_q is already an exact standard binary note value (1, 2, 4, 8, 16...)
    single_q = beats_q / max(1, n)
    for typ in ("quarter", "eighth", "16th", "32nd", "64th", "128th"):
        if _TYPE_TO_QUARTERS[typ] == single_q:
            return n, typ, True

    # 2. Compound beats (e.g. 1.5 beats = 3 eighth notes, 3.0 beats = 3 quarter notes)
    if beats_q in (Fraction(3, 2), Fraction(3, 1), Fraction(3, 4)):
        base_three_q = beats_q / 3
        # e.g. n=2 or n=4 in 1.5 beats -> 2:3 or 4:3 of eighth notes
        if n in (2, 4):
            for typ, tq in _TYPE_TO_QUARTERS.items():
                if tq == base_three_q:
                    return 3, typ, False
        elif 5 <= n <= 7:
            for typ, tq in _TYPE_TO_QUARTERS.items():
                if tq == base_three_q / 2:
                    return 6, typ, False
        elif n >= 8:
            for typ, tq in _TYPE_TO_QUARTERS.items():
                if tq == base_three_q / 4:
                    return 12, typ, False

    # 3. Standard simple beats: pick the largest standard note type whose normal count norm < n
    candidates: list[tuple[int, str]] = []
    for typ in ("quarter", "eighth", "16th", "32nd", "64th", "128th"):
        tq = _TYPE_TO_QUARTERS[typ]
        ratio = beats_q / tq
        if ratio.denominator == 1 and ratio.numerator >= 1:
            candidates.append((int(ratio.numerator), typ))
    candidates.sort(key=lambda t: t[0])

    chosen_norm, chosen_typ = (4, "16th")
    for norm, typ in candidates:
        if norm < n:
            chosen_norm, chosen_typ = norm, typ
    if n == 2 and chosen_norm == 1:
        # e.g. user asked for 2 notes in a non-eighth beat -> 2:3
        for norm, typ in candidates:
            if norm >= 2:
                chosen_norm, chosen_typ = 3, typ
                break
    return chosen_norm, chosen_typ, (n == chosen_norm)


def parse_tuplet_spec_expr(
    expr_str: str,
    default_beats: float = 1.0,
    forced_note_type: str = "auto",
) -> list[dict[str, Any]]:
    """Parse expressions like '7', '7+9', '3+7+5', '4+7', '7(2)+9(1)' into a list of group specifications."""
    s = (expr_str or "").strip()
    for fw, hw in (("＋", "+"), ("（", "("), ("）", ")"), ("：", ":"), ("，", "+"), (",", "+")):
        s = s.replace(fw, hw)
    if not s:
        s = "7"
    default_b = float(default_beats) if default_beats and float(default_beats) > 0 else 1.0
    tokens = [tok.strip() for tok in s.split("+") if tok.strip()]
    if not tokens:
        tokens = ["7"]

    groups: list[dict[str, Any]] = []
    for tok in tokens:
        # Match '7', '7(2)', '7*1.5', '7:1'
        m = re.match(r"^(\d+)\s*(?:[\(\*\:]\s*([0-9]+(?:\.[0-9]+)?)\s*\)?)?$", tok)
        if not m:
            nums = re.findall(r"\d+", tok)
            if not nums:
                continue
            n_val = int(nums[0])
            b_val = default_b
        else:
            n_val = int(m.group(1))
            b_val = float(m.group(2)) if m.group(2) else default_b
        if n_val < 1 or n_val > 64:
            raise ValueError(f"连音数量 {n_val} 超出合理范围（支持 1～64）")
        if b_val <= 0:
            b_val = default_b
        beats_q = Fraction(b_val).limit_denominator(16)
        norm_n, n_type, is_plain = _infer_group_normal_and_type(n_val, beats_q, forced_note_type)
        groups.append(
            {
                "actual_notes": n_val,
                "normal_notes": norm_n,
                "target_beats": float(beats_q),
                "target_beats_frac": beats_q,
                "note_type": n_type,
                "is_plain": is_plain,
                "per_note_q": beats_q / n_val,
            }
        )
    if not groups:
        raise ValueError("请输入有效的连音表达式，例如 7、7+9、3+7+5")
    return groups


def _detect_noteheads_with_acc_in_crop(
    crop_img: Image.Image,
    sp: float,
) -> list[tuple[float, float, int | None]]:
    """Run cached 1:1 copisteria Detector on the 1.6x upscaled measure crop to get [(x, y, acc_alter), ...]."""
    try:
        det = _get_cached_detector()
        cw, ch = crop_img.size
        det_scale = 1.6 if sp < 11.5 else 1.0
        det_img = (
            crop_img.resize((int(round(cw * det_scale)), int(round(ch * det_scale))), Image.Resampling.LANCZOS)
            if det_scale > 1.0
            else crop_img
        )
        dw, dh = det_img.size
        canvas_w = max(480, dw + 120)
        canvas_h = max(320, dh + 160)
        px = (canvas_w - dw) // 2
        py = (canvas_h - dh) // 2
        canvas = Image.new("L", (canvas_w, canvas_h), 255)
        canvas.paste(det_img.convert("L"), (px, py))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        s_dets = det.run_array(arr, 1.0, conf=0.03)

        heads: list[tuple[float, float]] = []
        accs: list[tuple[float, float, int]] = []
        for rec in s_dets:
            if not isinstance(rec, dict):
                continue
            cls_name = str(rec.get("cls") or "").lower()
            xyxy = rec.get("xyxy")
            if not xyxy or len(xyxy) < 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
            cx = (0.5 * (x1 + x2) - px) / det_scale
            cy = (0.5 * (y1 + y2) - py) / det_scale
            if not (0 <= cx <= cw and 0 <= cy <= ch):
                continue
            if cls_name.startswith("note_") or "notehead" in cls_name:
                heads.append((cx, cy))
            elif cls_name in _ACCID_CLASS_TO_ALTER:
                accs.append((cx, cy, _ACCID_CLASS_TO_ALTER[cls_name]))

        return _pair_accidentals_to_heads(heads, accs, sp)
    except Exception:
        return []


def _detect_noteheads_in_measure_crop(crop_img: Image.Image, sp: float) -> list[tuple[float, float]]:
    """Backward-compatible helper returning [(x, y), ...]."""
    return [(hx, hy) for hx, hy, _a in _detect_noteheads_with_acc_in_crop(crop_img, sp)]


def inspect_measure_for_tuplet(
    merged_xml_path: Path,
    page_xml_path: Path,
    page_png_path: Path,
    out_dir: Path,
    page_no: int,
    sys_idx: int,
    page_part_idx: int,
    staff_no_in_part: int,
    m_in_sys: int,
    expected_sys_measures: int,
    part_id: str,
    staff_no: int,
    global_measure_no: int,
    label: str,
) -> dict[str, Any]:
    """Crop full-res measure image, detect noteheads, and align with XML notes for UI calibration."""
    page_img = Image.open(page_png_path)
    strip_img, sp = _crop_staff_strip(
        page_img, page_xml_path, sys_idx, page_part_idx, staff_no_in_part, out_dir, page_no
    )

    mboxes = _load_page_layout_measure_boxes(page_xml_path, sys_idx)
    if not mboxes or len(mboxes) < m_in_sys:
        mboxes = _detect_system_measure_boxes_fallback(page_img, page_xml_path, sys_idx, expected_sys_measures)

    m_idx_0 = max(0, min(m_in_sys - 1, len(mboxes) - 1))
    bx0, bx1 = mboxes[m_idx_0]
    pad_x = max(14.0, sp * 1.8)
    cx0 = max(0, int(round(bx0 - pad_x)))
    cx1 = min(strip_img.width, int(round(bx1 + pad_x)))
    if cx1 <= cx0 + 20:
        cx0, cx1 = 0, strip_img.width

    crop_img = strip_img.crop((cx0, 0, cx1, strip_img.height))
    crop_file = f"tuplet_crop_p{page_no:03d}_m{global_measure_no}_{part_id}_s{staff_no}.png"
    crop_img.save(out_dir / crop_file, format="PNG")

    # Parse XML notes for this (part_id, staff_no, global_measure_no)
    root = ET.parse(merged_xml_path).getroot()
    part_el = next((p for p in root.findall("part") if (p.get("id") or "") == part_id), None)
    if part_el is None:
        raise ValueError(f"未找到声部 {part_id}")
    measures = part_el.findall("measure")
    if not (1 <= global_measure_no <= len(measures)):
        raise ValueError(f"小节号 {global_measure_no} 超出范围")
    m_el = measures[global_measure_no - 1]
    cur_div, cur_beats, cur_bt = _measure_effective_state(part_el, global_measure_no - 1)
    bar_beats = float(Fraction(cur_beats * 4, cur_bt))

    xml_notes: list[dict[str, Any]] = []
    for n_idx, ch in enumerate(list(m_el)):
        if not _is_melodic_main_note(ch, staff_no):
            continue
        typ = (ch.findtext("type") or "").strip()
        d_txt = (ch.findtext("duration") or "0").strip()
        dur = int(d_txt) if d_txt.isdigit() else 0
        tm = _note_time_mod(ch)
        beams = len(ch.findall("beam"))
        voice = (ch.findtext("voice") or "1").strip()
        xml_notes.append(
            {
                "child_idx": n_idx,
                "note_idx": len(xml_notes),
                "pitch": _note_pitch_label(ch),
                "type": typ,
                "duration": dur,
                "beats": round(dur / max(1, cur_div), 4),
                "time_mod": f"{tm[0]}/{tm[1]}" if tm else "",
                "beams": beams,
                "voice": voice,
            }
        )

    # Detect notehead positions (with temporary accidentals) on the original measure crop
    raw_heads_acc = _detect_noteheads_with_acc_in_crop(crop_img, sp)
    left_bar_x = bx0 - cx0
    right_bar_x = bx1 - cx0
    det_heads_acc = [h for h in raw_heads_acc if (left_bar_x - 3.0) <= h[0] <= (right_bar_x + 3.0)]
    if not det_heads_acc:
        det_heads_acc = raw_heads_acc
    det_heads = [(hx, hy) for hx, hy, _a in det_heads_acc]
    cw, ch_px = crop_img.size
    cur_clef, cur_fifths = _measure_effective_clef_and_key(part_el, global_measure_no - 1, staff_no)
    mid_y_staff = _estimate_staff_mid_y(strip_img, sp)

    # Identify the existing beamed/tuplet XML note run (never merge an unbeamed eighth before a rest!)
    m_children = list(m_el)
    best_xml_run: list[int] = []
    cur_xml_run: list[int] = []
    prev_child_idx: int | None = None
    for item in xml_notes:
        in_group = (item["beams"] >= 1 and item["type"] in _SHORT_TYPES) or bool(item["time_mod"])
        has_rest_between = False
        if prev_child_idx is not None and in_group and cur_xml_run:
            has_rest_between = any(
                c.tag == "note" and c.find("rest") is not None
                for c in m_children[prev_child_idx + 1 : item["child_idx"]]
            )
        if in_group and not has_rest_between:
            cur_xml_run.append(item["note_idx"])
            prev_child_idx = item["child_idx"]
        elif in_group and has_rest_between:
            if len(cur_xml_run) > len(best_xml_run):
                best_xml_run = list(cur_xml_run)
            cur_xml_run = [item["note_idx"]]
            prev_child_idx = item["child_idx"]
        else:
            if len(cur_xml_run) > len(best_xml_run):
                best_xml_run = list(cur_xml_run)
            cur_xml_run = []
            prev_child_idx = None
    if len(cur_xml_run) > len(best_xml_run):
        best_xml_run = list(cur_xml_run)

    # If detector found noteheads and the count differs from XML (e.g. XML missed 1 notehead of a 7-tuplet),
    # render red buttons directly on ALL detected noteheads so every button lands dead-center on a real notehead!
    n_xml = len(xml_notes)
    ui_notes: list[dict[str, Any]] = []
    xml_replace_indices: list[int] = []

    if len(det_heads_acc) > 0 and len(det_heads_acc) != n_xml:
        det_pitches = _heads_to_notes_data(det_heads_acc, mid_y_staff, sp, cur_clef, cur_fifths)
        for di, dp in enumerate(det_pitches):
            ui_notes.append(
                {
                    "note_idx": di,
                    "pitch": dp["pitch"],
                    "pitch_step": dp["pitch_step"],
                    "pitch_octave": dp["pitch_octave"],
                    "pitch_alter": dp["pitch_alter"],
                    "accidental_tag": dp.get("accidental_tag"),
                    "type": "16th",
                    "duration": 0,
                    "beats": 0.0,
                    "time_mod": "",
                    "beams": 2,
                    "voice": "1",
                    "x": dp["x"],
                    "y": dp["y"],
                    "from_detector": True,
                }
            )
        # Trim non-tuplet notes before/after best_xml_run when auto-selecting the tuplet cluster
        k_before = best_xml_run[0] if best_xml_run else 0
        k_after = max(0, n_xml - 1 - best_xml_run[-1]) if best_xml_run else 0
        cand_indices = list(range(len(ui_notes)))
        if (k_before > 0 or k_after > 0) and len(ui_notes) >= (k_before + k_after + 3):
            end_sl = len(ui_notes) - k_after if k_after > 0 else len(ui_notes)
            cand_indices = cand_indices[k_before:end_sl]

        dx_thresh = max(24.0, sp * 3.6)
        best_cluster: list[int] = []
        cur_cluster: list[int] = [cand_indices[0]] if cand_indices else []
        for idx_pos in range(1, len(cand_indices)):
            i = cand_indices[idx_pos]
            prev_i = cand_indices[idx_pos - 1]
            if (ui_notes[i]["x"] - ui_notes[prev_i]["x"]) <= dx_thresh:
                cur_cluster.append(i)
            else:
                if len(cur_cluster) > len(best_cluster):
                    best_cluster = list(cur_cluster)
                cur_cluster = [i]
        if len(cur_cluster) > len(best_cluster):
            best_cluster = list(cur_cluster)

        suggested_set = set(best_cluster) if len(best_cluster) >= 3 else set()
        for item in ui_notes:
            item["suggested_selected"] = item["note_idx"] in suggested_set

        # Map the replaced XML run: prefer the longest short/tuplet run in XML that is near the cluster
        if best_xml_run:
            xml_replace_indices = list(best_xml_run)
        else:
            xml_replace_indices = [it["note_idx"] for it in xml_notes]

        # Estimate target beats from remaining XML notes/rests outside xml_replace_indices
        rep_set = set(xml_replace_indices)
        other_beats = sum(item["beats"] for item in xml_notes if item["note_idx"] not in rep_set)
    else:
        ui_notes = xml_notes
        if n_xml > 0:
            if len(det_heads) == n_xml:
                for item, (hx, hy) in zip(ui_notes, det_heads):
                    item["x"] = round(hx, 1)
                    item["y"] = round(hy, 1)
            else:
                left_in = max(12.0, bx0 - cx0 + sp * 1.2)
                right_in = min(cw - 12.0, bx1 - cx0 - sp * 1.2)
                if right_in <= left_in + 10:
                    left_in, right_in = cw * 0.15, cw * 0.85
                for i, item in enumerate(ui_notes):
                    frac = (i + 0.5) / max(1, n_xml)
                    item["x"] = round(left_in + frac * (right_in - left_in), 1)
                    item["y"] = round(mid_y_staff, 1)

        suggested_set = set(best_xml_run) if len(best_xml_run) >= 5 else set()
        for item in ui_notes:
            item["suggested_selected"] = item["note_idx"] in suggested_set
        other_beats = sum(item["beats"] for item in ui_notes if item["note_idx"] not in suggested_set)

    # Include rests on this staff
    for ch in list(m_el):
        if ch.tag == "note" and ch.find("rest") is not None and ch.find("grace") is None:
            st_txt = (ch.findtext("staff") or "1").strip()
            if (int(st_txt) if st_txt.isdigit() else 1) == staff_no:
                d_txt = (ch.findtext("duration") or "0").strip()
                if d_txt.isdigit():
                    other_beats += int(d_txt) / max(1, cur_div)

    rem_beats = bar_beats - other_beats
    suggested_beats = 1.0
    for cand in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        if abs(rem_beats - cand) <= 0.30:
            suggested_beats = cand
            break

    max_beams = max((item["beams"] for item in ui_notes if item["note_idx"] in suggested_set), default=2)
    if max_beams >= 3:
        suggested_note_type = "32nd"
    elif max_beams == 1:
        suggested_note_type = "eighth"
    else:
        suggested_note_type = "16th"

    return {
        "crop_file": crop_file,
        "crop_width": cw,
        "crop_height": ch_px,
        "part_id": part_id,
        "staff_no": staff_no,
        "label": label,
        "page_no": page_no,
        "measure_no": global_measure_no,
        "time_sig": f"{cur_beats}/{cur_bt}",
        "bar_beats": bar_beats,
        "divisions": cur_div,
        "detected_head_count": len(det_heads),
        "xml_note_count": n_xml,
        "xml_replace_indices": xml_replace_indices,
        "notes": ui_notes,
        "suggested_beats": suggested_beats,
        "suggested_note_type": suggested_note_type,
    }


def _set_measure_divisions(measure_el: ET.Element, new_div: int) -> None:
    attr = measure_el.find("attributes")
    if attr is None:
        attr = ET.Element("attributes")
        measure_el.insert(0, attr)
    div_el = attr.find("divisions")
    if div_el is None:
        div_el = ET.Element("divisions")
        attr.insert(0, div_el)
    div_el.text = str(new_div)


def _rewrite_note_as_tuplet_member(
    note_el: ET.Element,
    pos: int,
    actual_notes: int,
    normal_notes: int,
    note_type: str,
    member_dur: int,
) -> None:
    is_plain = (actual_notes == normal_notes) or (actual_notes <= 1)

    # 1. Update duration
    dur_el = note_el.find("duration")
    if dur_el is None:
        dur_el = ET.SubElement(note_el, "duration")
    dur_el.text = str(member_dur)

    # 2. Update type & remove dots
    type_el = note_el.find("type")
    if type_el is None:
        type_el = ET.SubElement(note_el, "type")
    type_el.text = note_type
    for dot in list(note_el.findall("dot")):
        note_el.remove(dot)

    # 3. Update time-modification (skip when actual_notes == normal_notes so 4->16th or 2->8th restores plain notes)
    for tm in list(note_el.findall("time-modification")):
        note_el.remove(tm)
    if not is_plain:
        tm_el = ET.Element("time-modification")
        an = ET.SubElement(tm_el, "actual-notes")
        an.text = str(actual_notes)
        nn = ET.SubElement(tm_el, "normal-notes")
        nn.text = str(normal_notes)
        children = list(note_el)
        ins_at = children.index(type_el) + 1 if type_el in children else len(children)
        note_el.insert(ins_at, tm_el)

    # 4. Rebuild beams cleanly (inserted BEFORE <notations> per MusicXML schema order)
    for b in list(note_el.findall("beam")):
        note_el.remove(b)
    n_beams = _TYPE_TO_BEAMS.get(note_type, 0)
    if actual_notes >= 2 and n_beams >= 1:
        b_val = "begin" if pos == 0 else ("end" if pos == actual_notes - 1 else "continue")
        nots_existing = note_el.find("notations")
        for b_no in range(1, n_beams + 1):
            b_el = ET.Element("beam", {"number": str(b_no)})
            b_el.text = b_val
            if nots_existing is not None:
                idx_n = list(note_el).index(nots_existing)
                note_el.insert(idx_n, b_el)
            else:
                note_el.append(b_el)

    # 5. Update notations/tuplet (preserving existing slurs/ornaments/articulations)
    nots = note_el.find("notations")
    if nots is not None:
        for tup in list(nots.findall("tuplet")):
            nots.remove(tup)
    if not is_plain and (pos == 0 or pos == actual_notes - 1):
        if nots is None:
            nots = ET.SubElement(note_el, "notations")
        attrs = {"type": "start" if pos == 0 else "stop", "number": "1"}
        if pos == 0:
            attrs["bracket"] = "no"
        ET.SubElement(nots, "tuplet", attrs)
    elif nots is not None and len(list(nots)) == 0:
        note_el.remove(nots)


def _fit_standard_note_value(q: Fraction) -> tuple[str, int] | None:
    for typ, base_q in _TYPE_TO_QUARTERS.items():
        if base_q == q:
            return typ, 0
        if base_q * Fraction(3, 2) == q:
            return typ, 1
    return None


def _is_squished_note(note_el: ET.Element, cur_div: int) -> bool:
    """Return True if a non-tuplet note's duration disagrees with its written <type> (e.g. eighth with d=18 at div=24)."""
    if _note_time_mod(note_el) is not None:
        return False
    typ = (note_el.findtext("type") or "").strip()
    base_q = _TYPE_TO_QUARTERS.get(typ)
    if base_q is None:
        return False
    dots = len(note_el.findall("dot"))
    expected_q = base_q * (2 - Fraction(1, 2**dots))
    d_txt = (note_el.findtext("duration") or "0").strip()
    if not d_txt.isdigit():
        return False
    actual_q = Fraction(int(d_txt), max(1, cur_div))
    return actual_q != expected_q


def _cleanup_remaining_voice_events(
    part_el: ET.Element,
    m_idx_0: int,
    m_el: ET.Element,
    staff_no: int,
    target_voice: str,
    new_div: int,
    tuplet_el_ids: set[int],
) -> None:
    """Clean up orphaned 3:2 triplet tags, stray short rest fragments, and squished remaining notes outside the new tuplet."""
    _d, cur_beats, cur_bt = _measure_effective_state(part_el, m_idx_0)
    bar_q = Fraction(cur_beats * 4, cur_bt)
    expected_total = int(bar_q * new_div)

    def _is_other_in_voice(ch: ET.Element) -> bool:
        if ch.tag != "note" or ch.find("grace") is not None or ch.find("chord") is not None:
            return False
        if id(ch) in tuplet_el_ids:
            return False
        st_t = (ch.findtext("staff") or "1").strip()
        v_t = (ch.findtext("voice") or "1").strip()
        return (int(st_t) if st_t.isdigit() else 1) == staff_no and v_t == target_voice

    # 1. Strip orphaned <time-modification> & <tuplet> tags when < 3 remaining events carry them
    other_with_tm = [ch for ch in list(m_el) if _is_other_in_voice(ch) and _note_time_mod(ch) is not None]
    if 0 < len(other_with_tm) < 3:
        for ch in other_with_tm:
            for tm in list(ch.findall("time-modification")):
                ch.remove(tm)
            nots = ch.find("notations")
            if nots is not None:
                for tup in list(nots.findall("tuplet")):
                    nots.remove(tup)
                if len(list(nots)) == 0:
                    ch.remove(nots)
            # Restore clean duration from its written <type> + <dot>
            typ = (ch.findtext("type") or "").strip()
            base_q = _TYPE_TO_QUARTERS.get(typ)
            if base_q is not None:
                dots = len(ch.findall("dot"))
                clean_q = base_q * (2 - Fraction(1, 2**dots))
                d_el = ch.find("duration")
                if d_el is not None:
                    d_el.text = str(max(1, int(round(clean_q * new_div))))

    def _voice_total_dur() -> int:
        tot = 0
        for ch in list(m_el):
            if ch.tag == "note" and ch.find("grace") is None and ch.find("chord") is None:
                st_t = (ch.findtext("staff") or "1").strip()
                v_t = (ch.findtext("voice") or "1").strip()
                if (int(st_t) if st_t.isdigit() else 1) == staff_no and v_t == target_voice:
                    dt = (ch.findtext("duration") or "0").strip()
                    if dt.isdigit():
                        tot += int(dt)
        return tot

    # 2. If overfull, drop stray 16th/32nd/64th rest fragments in this voice
    if _voice_total_dur() > expected_total:
        for ch in list(m_el):
            if _voice_total_dur() <= expected_total:
                break
            if _is_other_in_voice(ch) and ch.find("rest") is not None:
                typ = (ch.findtext("type") or "").strip()
                if typ in ("16th", "32nd", "64th"):
                    m_el.remove(ch)

    # 3. If still mismatched and there is 1 remaining melodic note in this voice, fit it to the exact remaining value
    diff = expected_total - _voice_total_dur()
    if diff != 0:
        rem_mel = [ch for ch in list(m_el) if _is_other_in_voice(ch) and ch.find("rest") is None]
        if len(rem_mel) == 1:
            rn = rem_mel[0]
            rn_dur_txt = (rn.findtext("duration") or "0").strip()
            rn_dur = int(rn_dur_txt) if rn_dur_txt.isdigit() else 0
            new_rn_dur = rn_dur + diff
            if new_rn_dur > 0:
                fitted = _fit_standard_note_value(Fraction(new_rn_dur, new_div))
                if fitted is not None:
                    fit_type, fit_dots = fitted
                    d_el = rn.find("duration")
                    if d_el is not None:
                        d_el.text = str(new_rn_dur)
                    t_el = rn.find("type")
                    if t_el is not None:
                        t_el.text = fit_type
                    for dot in list(rn.findall("dot")):
                        rn.remove(dot)
                    for _ in range(fit_dots):
                        ET.SubElement(rn, "dot")


def _apply_to_single_measure(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    selected_note_indices: list[int],
    target_beats_frac: Fraction,
    actual_notes: int,
    normal_notes: int,
    note_type: str,
    orig_div_by_measure: list[int],
    updated_measure_divs: dict[int, int],
) -> bool:
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    orig_div = orig_div_by_measure[m_idx_0]
    _d, cur_beats, cur_bt = _measure_effective_state(part_el, m_idx_0)
    bar_q = Fraction(cur_beats * 4, cur_bt)

    melodic_notes = [ch for ch in list(m_el) if _is_melodic_main_note(ch, staff_no)]
    if any(i < 0 or i >= len(melodic_notes) for i in selected_note_indices):
        return False
    if len(selected_note_indices) != actual_notes:
        return False

    # Compute exact new_div so (target_beats_frac * new_div) / actual_notes is an exact integer
    per_note_q = target_beats_frac / actual_notes
    new_div = math.lcm(orig_div, per_note_q.denominator)
    member_dur = int(per_note_q * new_div)

    # Scale existing durations in this measure to new_div
    if new_div != orig_div:
        _scale_elem_durations(m_el, orig_div, new_div)
        _set_measure_divisions(m_el, new_div)
    updated_measure_divs[m_idx_0] = new_div

    sel_set = set(selected_note_indices)
    target_voice = (melodic_notes[selected_note_indices[0]].findtext("voice") or "1").strip()

    # Remove any bogus <forward> gap elements sitting between the first and last note of this tuplet group
    all_children = list(m_el)
    first_el = melodic_notes[min(selected_note_indices)]
    last_el = melodic_notes[max(selected_note_indices)]
    if first_el in all_children and last_el in all_children:
        c_start = all_children.index(first_el)
        c_end = all_children.index(last_el)
        for mid_el in all_children[c_start + 1 : c_end]:
            if mid_el.tag == "forward":
                fv = (mid_el.findtext("voice") or target_voice).strip()
                fs_txt = (mid_el.findtext("staff") or str(staff_no)).strip()
                fs = int(fs_txt) if fs_txt.isdigit() else staff_no
                if fv == target_voice and fs == staff_no:
                    m_el.remove(mid_el)

    for pos, idx in enumerate(selected_note_indices):
        _rewrite_note_as_tuplet_member(
            melodic_notes[idx],
            pos=pos,
            actual_notes=actual_notes,
            normal_notes=normal_notes,
            note_type=note_type,
            member_dur=member_dur,
        )

    tuplet_ids = {id(melodic_notes[idx]) for idx in selected_note_indices}
    _cleanup_remaining_voice_events(part_el, m_idx_0, m_el, staff_no, target_voice, new_div, tuplet_ids)
    return True


def _find_propagatable_run(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    actual_notes: int,
    target_beats_frac: Fraction,
    orig_div: int,
) -> list[int] | None:
    """Apply the 3 hard gates + 1 anomaly clue to decide whether a measure matches the tuplet template."""
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    _d, cur_beats, cur_bt = _measure_effective_state(part_el, m_idx_0)
    bar_q = Fraction(cur_beats * 4, cur_bt)

    melodic_notes = [ch for ch in list(m_el) if _is_melodic_main_note(ch, staff_no)]
    if len(melodic_notes) < actual_notes:
        return None

    # Find contiguous runs of beamed/tuplet short notes in the same voice (never merge unbeamed single notes like squished eighths)
    runs: list[list[int]] = []
    cur_run: list[int] = []
    cur_voice: str | None = None
    for i, n_el in enumerate(melodic_notes):
        typ = (n_el.findtext("type") or "").strip()
        v = (n_el.findtext("voice") or "1").strip()
        tm = _note_time_mod(n_el)
        n_beams = len(n_el.findall("beam"))
        in_group = (n_beams >= 1 and typ in _SHORT_TYPES) or (tm is not None)
        if in_group:
            if cur_voice is None or v == cur_voice:
                cur_run.append(i)
                cur_voice = v
            else:
                if cur_run:
                    runs.append(cur_run)
                cur_run = [i]
                cur_voice = v
        else:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
                cur_voice = None
    if cur_run:
        runs.append(cur_run)

    for run in runs:
        # Hard Gate 1: exact note count match
        if len(run) != actual_notes:
            continue

        run_els = [melodic_notes[i] for i in run]
        v = (run_els[0].findtext("voice") or "1").strip()

        # Check anomaly clues
        tms = [_note_time_mod(el) for el in run_els]
        distinct_tms = {tm for tm in tms if tm is not None}
        has_mixed_tm = len(distinct_tms) >= 2
        has_partial_tm = (len(distinct_tms) >= 1) and any(tm is None for tm in tms)
        has_weird_tm = any(tm is not None and tm[0] in (5, 7, 9) for tm in tms)

        # Check if measure total overflows/underflows OR another note in this voice was squished
        other_voice_q = Fraction(0)
        has_squished_other = False
        other_non_rest_count = 0
        run_set = set(run)
        melodic_set = {id(melodic_notes[i]): i for i in range(len(melodic_notes))}
        for ch in list(m_el):
            if ch.tag != "note" or ch.find("grace") is not None or ch.find("chord") is not None:
                continue
            st_txt = (ch.findtext("staff") or "1").strip()
            v_txt = (ch.findtext("voice") or "1").strip()
            if (int(st_txt) if st_txt.isdigit() else 1) != staff_no or v_txt != v:
                continue
            m_pos = melodic_set.get(id(ch))
            if m_pos is not None and m_pos in run_set:
                continue
            dt = (ch.findtext("duration") or "0").strip()
            if dt.isdigit():
                other_voice_q += Fraction(int(dt), max(1, orig_div))
            if ch.find("rest") is None:
                other_non_rest_count += 1
                if _is_squished_note(ch, orig_div):
                    has_squished_other = True

        run_orig_q = sum(
            Fraction(int((el.findtext("duration") or "0").strip() or "0"), max(1, orig_div))
            for el in run_els
        )
        orig_bar_mismatch = (run_orig_q + other_voice_q) != bar_q

        # Check if there is a bogus <forward> stuck inside this run
        all_m_ch = list(m_el)
        has_internal_forward = False
        if run_els[0] in all_m_ch and run_els[-1] in all_m_ch:
            cs = all_m_ch.index(run_els[0])
            ce = all_m_ch.index(run_els[-1])
            has_internal_forward = any(ch.tag == "forward" for ch in all_m_ch[cs + 1 : ce])

        # Anomaly gate: must have at least one anomaly clue
        if not (has_mixed_tm or has_partial_tm or has_weird_tm or has_squished_other or orig_bar_mismatch or has_internal_forward):
            continue

        # Hard Gate 2: exact bar-length fit (either directly or by restoring 1 squished note)
        rem_needed_q = bar_q - target_beats_frac
        if other_voice_q == rem_needed_q:
            return run
        if has_squished_other and other_non_rest_count == 1 and rem_needed_q > 0:
            if _fit_standard_note_value(rem_needed_q) is not None:
                return run

    return None


def _detect_missed_one_hints(
    root: ET.Element,
    page_measure_range: tuple[int, int],
    actual_notes: int,
    updated_keys: set[tuple[str, int, int]],
    part_names: dict[str, str],
) -> list[dict[str, Any]]:
    """Find measures in the same page that have (actual_notes - 1) notes of 3/2 triplets as gentle hints."""
    if actual_notes < 5:
        return []
    m_start, m_end = page_measure_range
    target_missed_len = actual_notes - 1
    hints: list[dict[str, Any]] = []
    for part_el in root.findall("part"):
        pid = part_el.get("id") or ""
        measures = part_el.findall("measure")
        for m_no in range(max(1, m_start), min(len(measures), m_end) + 1):
            if (pid, 1, m_no) in updated_keys:
                continue
            m_el = measures[m_no - 1]
            melodic = [ch for ch in list(m_el) if _is_melodic_main_note(ch, 1)]
            # Count contiguous 3/2 triplet notes
            tm_run = 0
            best_tm_run = 0
            for el in melodic:
                tm = _note_time_mod(el)
                if tm == (3, 2) or (tm is not None and (el.findtext("type") or "") in _SHORT_TYPES):
                    tm_run += 1
                    best_tm_run = max(best_tm_run, tm_run)
                else:
                    tm_run = 0
            if best_tm_run == target_missed_len:
                hints.append(
                    {
                        "part_id": pid,
                        "label": part_names.get(pid, pid),
                        "measure_no": m_no,
                        "found_notes": target_missed_len,
                    }
                )
    return hints[:12]


def _replace_run_with_detected_tuplet(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    selected_notes_data: list[dict[str, Any]],
    xml_replace_indices: list[int],
    target_beats_frac: Fraction,
    actual_notes: int,
    normal_notes: int,
    note_type: str,
    orig_div_by_measure: list[int],
    updated_measure_divs: dict[int, int],
) -> bool:
    """Replace an existing XML note run (which missed 1+ noteheads) with the exact user-selected detected notes."""
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    orig_div = orig_div_by_measure[m_idx_0]
    melodic_notes = [ch for ch in list(m_el) if _is_melodic_main_note(ch, staff_no)]

    rep_indices = [i for i in sorted(xml_replace_indices) if 0 <= i < len(melodic_notes)]
    if not rep_indices:
        # Fallback: replace longest short/tuplet run, or append at end of measure
        rep_indices = [i for i, ch in enumerate(melodic_notes) if (ch.findtext("type") or "") in _SHORT_TYPES or _note_time_mod(ch)]

    per_note_q = target_beats_frac / actual_notes
    new_div = math.lcm(orig_div, per_note_q.denominator)
    member_dur = int(per_note_q * new_div)

    if new_div != orig_div:
        _scale_elem_durations(m_el, orig_div, new_div)
        _set_measure_divisions(m_el, new_div)
    updated_measure_divs[m_idx_0] = new_div

    target_voice = "1"
    stem_dir = "down"
    insert_pos = len(list(m_el))

    if rep_indices:
        first_el = melodic_notes[rep_indices[0]]
        last_el = melodic_notes[rep_indices[-1]]
        target_voice = (first_el.findtext("voice") or "1").strip()
        stem_dir = (first_el.findtext("stem") or "down").strip()
        all_ch = list(m_el)
        c_start = all_ch.index(first_el)
        c_end = all_ch.index(last_el)
        insert_pos = c_start
        to_remove = [melodic_notes[i] for i in rep_indices]
        for mid_el in all_ch[c_start + 1 : c_end]:
            if mid_el.tag == "forward":
                fv = (mid_el.findtext("voice") or target_voice).strip()
                fs_txt = (mid_el.findtext("staff") or str(staff_no)).strip()
                fs = int(fs_txt) if fs_txt.isdigit() else staff_no
                if fv == target_voice and fs == staff_no:
                    to_remove.append(mid_el)
        for el in to_remove:
            if el in list(m_el):
                m_el.remove(el)

    new_els: list[ET.Element] = []
    for pos, nd in enumerate(selected_notes_data):
        step = str(nd.get("pitch_step") or "C").strip().upper()
        octv = int(nd.get("pitch_octave") if nd.get("pitch_octave") is not None else 5)
        alt = int(nd.get("pitch_alter") or 0)
        n_el = ET.Element("note")
        p_el = ET.SubElement(n_el, "pitch")
        ET.SubElement(p_el, "step").text = step
        if alt != 0:
            ET.SubElement(p_el, "alter").text = str(alt)
        ET.SubElement(p_el, "octave").text = str(octv)
        ET.SubElement(n_el, "duration").text = str(member_dur)
        ET.SubElement(n_el, "voice").text = target_voice
        ET.SubElement(n_el, "type").text = note_type
        ET.SubElement(n_el, "stem").text = stem_dir
        if staff_no > 1:
            ET.SubElement(n_el, "staff").text = str(staff_no)
        _rewrite_note_as_tuplet_member(
            n_el,
            pos=pos % actual_notes,
            actual_notes=actual_notes,
            normal_notes=normal_notes,
            note_type=note_type,
            member_dur=member_dur,
        )
        new_els.append(n_el)

    for offset, n_el in enumerate(new_els):
        m_el.insert(insert_pos + offset, n_el)

    _cleanup_remaining_voice_events(part_el, m_idx_0, m_el, staff_no, target_voice, new_div, {id(el) for el in new_els})
    return True


def apply_tuplet_template(
    merged_xml_path: Path,
    prev_xml_path: Path,
    part_id: str,
    staff_no: int,
    measure_no: int,
    note_indices: list[int],
    target_beats: float,
    note_type: str,
    scope: str,
    page_measure_range: tuple[int, int],
    selected_notes_data: list[dict[str, Any]] | None = None,
    xml_replace_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Apply user-calibrated tuplet to the anchor measure and propagate across row or page."""
    if len(note_indices) < 2:
        raise ValueError("请至少选择 2 个音符组成连音")
    if note_type not in _TYPE_TO_QUARTERS:
        note_type = "32nd"

    actual_notes = len(note_indices)
    target_beats_frac = Fraction(target_beats).limit_denominator(16)
    if target_beats_frac <= 0:
        raise ValueError("合占拍数必须大于 0")

    base_q = _TYPE_TO_QUARTERS[note_type]
    normal_frac = target_beats_frac / base_q
    normal_notes = max(1, int(round(float(normal_frac))))

    # Backup for undo
    shutil.copy2(merged_xml_path, prev_xml_path)

    tree = ET.parse(merged_xml_path)
    root = tree.getroot()
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.get("id") or ""
        part_names[pid] = (sp.findtext("part-name") or "").strip() or pid

    parts = root.findall("part")
    anchor_part = next((p for p in parts if (p.get("id") or "") == part_id), None)
    if anchor_part is None:
        raise ValueError(f"未找到声部 {part_id}")

    m_start, m_end = page_measure_range
    updated: list[dict[str, Any]] = []
    updated_keys: set[tuple[str, int, int]] = set()

    # Determine which parts to process
    if scope == "page":
        target_parts = parts
    else:
        target_parts = [anchor_part]

    for p_el in target_parts:
        pid = p_el.get("id") or ""
        measures = p_el.findall("measure")
        if not measures:
            continue

        # Snapshot original effective divisions for every measure in this part BEFORE mutating
        orig_divs: list[int] = []
        cur_d = 1
        for m in measures:
            attr = m.find("attributes")
            if attr is not None:
                dt = (attr.findtext("divisions") or "").strip()
                if dt.isdigit() and int(dt) > 0:
                    cur_d = int(dt)
            orig_divs.append(cur_d)

        updated_divs: dict[int, int] = {}

        # Determine staves in this part
        n_staves = 1
        for m in measures[:3]:
            st_el = m.find("attributes/staves")
            if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                n_staves = max(n_staves, int(st_el.text.strip()))

        staves_to_check = [staff_no] if pid == part_id else list(range(1, n_staves + 1))

        # 1. Anchor measure (exact user selection; reconstruct missing noteheads if from_detector)
        if pid == part_id and 1 <= measure_no <= len(measures):
            use_detected_replace = (
                bool(selected_notes_data)
                and len(selected_notes_data) == actual_notes
                and any(nd.get("from_detector") for nd in selected_notes_data)
            )
            if use_detected_replace:
                ok = _replace_run_with_detected_tuplet(
                    p_el,
                    measure_no - 1,
                    staff_no,
                    selected_notes_data or [],
                    xml_replace_indices or [],
                    target_beats_frac,
                    actual_notes,
                    normal_notes,
                    note_type,
                    orig_divs,
                    updated_divs,
                )
            else:
                ok = _apply_to_single_measure(
                    p_el,
                    measure_no - 1,
                    staff_no,
                    sorted(note_indices),
                    target_beats_frac,
                    actual_notes,
                    normal_notes,
                    note_type,
                    orig_divs,
                    updated_divs,
                )
            if ok:
                updated.append({"part_id": pid, "label": part_names.get(pid, pid), "measure_no": measure_no, "anchor": True})
                updated_keys.add((pid, staff_no, measure_no))

        # 2. Propagation within row or page
        if scope in ("row", "page"):
            for s_no in staves_to_check:
                for m_no in range(max(1, m_start), min(len(measures), m_end) + 1):
                    if (pid, s_no, m_no) in updated_keys:
                        continue
                    run = _find_propagatable_run(
                        p_el,
                        m_no - 1,
                        s_no,
                        actual_notes,
                        target_beats_frac,
                        orig_divs[m_no - 1],
                    )
                    if run is not None:
                        ok = _apply_to_single_measure(
                            p_el,
                            m_no - 1,
                            s_no,
                            run,
                            target_beats_frac,
                            actual_notes,
                            normal_notes,
                            note_type,
                            orig_divs,
                            updated_divs,
                        )
                        if ok:
                            updated.append({"part_id": pid, "label": part_names.get(pid, pid), "measure_no": m_no, "anchor": False})
                            updated_keys.add((pid, s_no, m_no))

        # 3. Restore original divisions on any immediately following untouched measure
        if updated_divs:
            for m_idx_0, new_d in sorted(updated_divs.items()):
                nxt = m_idx_0 + 1
                if nxt < len(measures) and nxt not in updated_divs:
                    nxt_el = measures[nxt]
                    nxt_attr = nxt_el.find("attributes")
                    has_div = nxt_attr is not None and nxt_attr.find("divisions") is not None
                    if not has_div and orig_divs[nxt] != new_d:
                        _set_measure_divisions(nxt_el, orig_divs[nxt])

    missed_hints = _detect_missed_one_hints(root, page_measure_range, actual_notes, updated_keys, part_names)

    # Atomic write
    from app.step4_omr.schema import safe_replace, unique_tmp_path

    tmp_xml = unique_tmp_path(merged_xml_path)
    tree.write(tmp_xml, encoding="utf-8", xml_declaration=True)
    safe_replace(tmp_xml, merged_xml_path)

    return {
        "updated": updated,
        "updated_count": len(updated),
        "actual_notes": actual_notes,
        "normal_notes": normal_notes,
        "note_type": note_type,
        "target_beats": float(target_beats_frac),
        "scope": scope,
        "missed_hints": missed_hints,
    }


def _find_missed_one_run(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    actual_notes: int,
    target_beats_frac: Fraction,
    orig_div: int,
) -> list[int] | None:
    """Find a beamed/tuplet run of length (actual_notes - 1) that fits the bar if replaced by target_beats_frac."""
    if actual_notes < 4:
        return None
    target_len = actual_notes - 1
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    _d, cur_beats, cur_bt = _measure_effective_state(part_el, m_idx_0)
    bar_q = Fraction(cur_beats * 4, cur_bt)

    m_children = list(m_el)
    melodic_notes = [ch for ch in m_children if _is_melodic_main_note(ch, staff_no)]
    if len(melodic_notes) < target_len:
        return None

    # Build beamed/tuplet runs broken by rests or voice changes
    runs: list[list[int]] = []
    cur_run: list[int] = []
    cur_voice: str | None = None
    prev_cidx: int | None = None
    for i, n_el in enumerate(melodic_notes):
        typ = (n_el.findtext("type") or "").strip()
        v = (n_el.findtext("voice") or "1").strip()
        tm = _note_time_mod(n_el)
        n_beams = len(n_el.findall("beam"))
        in_group = (n_beams >= 1 and typ in _SHORT_TYPES) or (tm is not None)
        cidx = m_children.index(n_el)
        has_rest = False
        if prev_cidx is not None and in_group and cur_run:
            has_rest = any(c.tag == "note" and c.find("rest") is not None for c in m_children[prev_cidx + 1 : cidx])
        if in_group and not has_rest and (cur_voice is None or v == cur_voice):
            cur_run.append(i)
            cur_voice = v
            prev_cidx = cidx
        elif in_group:
            if cur_run:
                runs.append(cur_run)
            cur_run = [i]
            cur_voice = v
            prev_cidx = cidx
        else:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
                cur_voice = None
                prev_cidx = None
    if cur_run:
        runs.append(cur_run)

    for run in runs:
        if len(run) != target_len:
            continue
        run_els = [melodic_notes[i] for i in run]
        # Must carry tuplet time-modification (e.g. 6 notes of 3/2 triplets)
        if not any(_note_time_mod(el) is not None for el in run_els):
            continue
        v = (run_els[0].findtext("voice") or "1").strip()
        run_set = set(run)
        melodic_set = {id(melodic_notes[i]): i for i in range(len(melodic_notes))}
        other_voice_q = Fraction(0)
        for ch in m_children:
            if ch.tag != "note" or ch.find("grace") is not None or ch.find("chord") is not None:
                continue
            st_txt = (ch.findtext("staff") or "1").strip()
            v_txt = (ch.findtext("voice") or "1").strip()
            if (int(st_txt) if st_txt.isdigit() else 1) != staff_no or v_txt != v:
                continue
            m_pos = melodic_set.get(id(ch))
            if m_pos is not None and m_pos in run_set:
                continue
            dt = (ch.findtext("duration") or "0").strip()
            if dt.isdigit():
                other_voice_q += Fraction(int(dt), max(1, orig_div))
        if other_voice_q + target_beats_frac == bar_q:
            return run
    return None


def _find_relaxed_tuplet_run(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    actual_notes: int,
) -> list[int] | None:
    """Page-level relaxed matcher: finds >= max(4, actual_notes-2) short/tuplet notes (plus any immediately adjacent stray 16th/32nd fragment)."""
    if actual_notes < 4:
        return None
    min_len = max(4, actual_notes - 2)
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    m_children = list(m_el)
    melodic_notes = [ch for ch in m_children if _is_melodic_main_note(ch, staff_no)]
    if len(melodic_notes) < min_len:
        return None

    # Build runs of short/tuplet notes (allowing stray 16th/32nd notes attached right next to the tuplet)
    runs: list[list[int]] = []
    cur_run: list[int] = []
    cur_voice: str | None = None
    prev_cidx: int | None = None
    for i, n_el in enumerate(melodic_notes):
        typ = (n_el.findtext("type") or "").strip()
        v = (n_el.findtext("voice") or "1").strip()
        tm = _note_time_mod(n_el)
        n_beams = len(n_el.findall("beam"))
        in_group = (typ in ("16th", "32nd", "64th")) or (n_beams >= 1 and typ in _SHORT_TYPES) or (tm is not None)
        cidx = m_children.index(n_el)
        has_big_rest = False
        if prev_cidx is not None and in_group and cur_run:
            # Break on eighth/quarter rests, ignore tiny 16th/32nd rest fragments
            has_big_rest = any(
                c.tag == "note" and c.find("rest") is not None and (c.findtext("type") or "") not in ("16th", "32nd", "64th")
                for c in m_children[prev_cidx + 1 : cidx]
            )
        if in_group and not has_big_rest and (cur_voice is None or v == cur_voice):
            cur_run.append(i)
            cur_voice = v
            prev_cidx = cidx
        elif in_group:
            if cur_run:
                runs.append(cur_run)
            cur_run = [i]
            cur_voice = v
            prev_cidx = cidx
        else:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
                cur_voice = None
                prev_cidx = None
    if cur_run:
        runs.append(cur_run)

    for run in runs:
        if len(run) < min_len:
            continue
        run_els = [melodic_notes[i] for i in run]
        # Skip runs that are already cleanly formatted with exact actual_notes (no need to re-flag)
        tms = [_note_time_mod(el) for el in run_els]
        if len(run) == actual_notes and all(tm is not None and tm[0] == actual_notes for tm in tms):
            continue
        # Must contain at least one tuplet mark (e.g. 3:2) or >= actual_notes-1 short beamed notes
        if any(tm is not None for tm in tms) or len(run) >= actual_notes - 1:
            return run
    return None


def _batch_detect_noteheads_on_crops(
    crop_items: list[tuple[Image.Image, float]],
) -> list[list[tuple[float, float, int | None]]]:
    """Run cached 1:1 Detector at full 1.6x resolution in 2x2 mini-batches (no downscaling, preserves accid_*)."""
    if not crop_items:
        return []
    if len(crop_items) == 1:
        return [_detect_noteheads_with_acc_in_crop(crop_items[0][0], crop_items[0][1])]

    det = _get_cached_detector()
    all_out: list[list[tuple[float, float, int | None]]] = []
    chunk_size = 4  # 2x2 mini-batch keeps canvas ~960x540 at s=1.0 without any downscaling
    for start_i in range(0, len(crop_items), chunk_size):
        chunk = crop_items[start_i : start_i + chunk_size]
        if len(chunk) == 1:
            all_out.append(_detect_noteheads_with_acc_in_crop(chunk[0][0], chunk[0][1]))
            continue
        try:
            cols = 2
            pad_x = 90
            pad_y = 120
            scaled: list[tuple[Image.Image, float, int, int, float]] = []
            for crop_img, sp in chunk:
                cw, ch = crop_img.size
                det_scale = 1.6 if sp < 11.5 else 1.0
                det_img = (
                    crop_img.resize((int(round(cw * det_scale)), int(round(ch * det_scale))), Image.Resampling.LANCZOS)
                    if det_scale > 1.0
                    else crop_img
                )
                scaled.append((det_img, det_scale, cw, ch, sp))

            rows = (len(scaled) + cols - 1) // cols
            col_widths = [0] * cols
            row_heights = [0] * rows
            for idx, (d_img, _sc, _cw, _ch, _sp) in enumerate(scaled):
                r, c = divmod(idx, cols)
                col_widths[c] = max(col_widths[c], d_img.width)
                row_heights[r] = max(row_heights[r], d_img.height)

            total_w = max(480, pad_x + sum(w + pad_x for w in col_widths))
            total_h = max(320, pad_y + sum(h + pad_y for h in row_heights))
            canvas = Image.new("L", (total_w, total_h), 255)

            placements: list[tuple[int, int, int, int, float, int, int, float]] = []
            y_cur = pad_y
            for r in range(rows):
                x_cur = pad_x
                for c in range(cols):
                    idx = r * cols + c
                    if idx >= len(scaled):
                        break
                    d_img, det_scale, cw, ch, sp = scaled[idx]
                    canvas.paste(d_img.convert("L"), (x_cur, y_cur))
                    placements.append((x_cur, y_cur, x_cur + d_img.width, y_cur + d_img.height, det_scale, cw, ch, sp))
                    x_cur += col_widths[c] + pad_x
                y_cur += row_heights[r] + pad_y

            arr = np.asarray(canvas, dtype=np.float32) / 255.0
            s_dets = det.run_array(arr, 1.0, conf=0.03)

            per_crop_heads: list[list[tuple[float, float]]] = [[] for _ in chunk]
            per_crop_accs: list[list[tuple[float, float, int]]] = [[] for _ in chunk]
            for rec in s_dets:
                if not isinstance(rec, dict):
                    continue
                cls_name = str(rec.get("cls") or "").lower()
                is_note = cls_name.startswith("note_") or "notehead" in cls_name
                is_acc = cls_name in _ACCID_CLASS_TO_ALTER
                if not (is_note or is_acc):
                    continue
                xyxy = rec.get("xyxy")
                if not xyxy or len(xyxy) < 4:
                    continue
                mx = 0.5 * (float(xyxy[0]) + float(xyxy[2]))
                my = 0.5 * (float(xyxy[1]) + float(xyxy[3]))
                for idx, (px0, py0, px1, py1, det_scale, cw, ch, _sp) in enumerate(placements):
                    if px0 <= mx <= px1 and py0 <= my <= py1:
                        lx = (mx - px0) / det_scale
                        ly = (my - py0) / det_scale
                        if 0 <= lx <= cw and 0 <= ly <= ch:
                            if is_note:
                                per_crop_heads[idx].append((lx, ly))
                            elif is_acc:
                                per_crop_accs[idx].append((lx, ly, _ACCID_CLASS_TO_ALTER[cls_name]))
                        break

            for idx in range(len(chunk)):
                sp = placements[idx][7]
                all_out.append(_pair_accidentals_to_heads(per_crop_heads[idx], per_crop_accs[idx], sp))
        except Exception:
            for im, sp in chunk:
                all_out.append(_detect_noteheads_with_acc_in_crop(im, sp))
    return all_out


def _find_universal_suspicious_tuplet_run(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    orig_div: int,
    allow_relaxed: bool = True,
) -> tuple[list[int], str, str] | None:
    """Universal suspicious tuplet finder (independent of target N): returns (run_indices, kind, tm_desc) or None."""
    measures = part_el.findall("measure")
    if not (0 <= m_idx_0 < len(measures)):
        return None
    m_el = measures[m_idx_0]
    _d, cur_beats, cur_bt = _measure_effective_state(part_el, m_idx_0)
    bar_q = Fraction(cur_beats * 4, cur_bt)

    m_children = list(m_el)
    melodic_notes = [ch for ch in m_children if _is_melodic_main_note(ch, staff_no)]
    if len(melodic_notes) < 2:
        return None

    # Group contiguous short/tuplet notes (ignoring tiny 16th/32nd/64th rest fragments inside a cluster)
    runs: list[list[int]] = []
    cur_run: list[int] = []
    cur_voice: str | None = None
    prev_cidx: int | None = None
    for i, n_el in enumerate(melodic_notes):
        typ = (n_el.findtext("type") or "").strip()
        v = (n_el.findtext("voice") or "1").strip()
        tm = _note_time_mod(n_el)
        n_beams = len(n_el.findall("beam"))
        in_group = (typ in ("16th", "32nd", "64th", "128th")) or (n_beams >= 1 and typ in _SHORT_TYPES) or (tm is not None)
        cidx = m_children.index(n_el)
        has_big_rest = False
        if prev_cidx is not None and in_group and cur_run:
            has_big_rest = any(
                c.tag == "note"
                and c.find("rest") is not None
                and (c.findtext("type") or "") not in ("16th", "32nd", "64th", "128th")
                for c in m_children[prev_cidx + 1 : cidx]
            )
        if in_group and not has_big_rest and (cur_voice is None or v == cur_voice):
            cur_run.append(i)
            cur_voice = v
            prev_cidx = cidx
        elif in_group:
            if cur_run:
                runs.append(cur_run)
            cur_run = [i]
            cur_voice = v
            prev_cidx = cidx
        else:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
                cur_voice = None
                prev_cidx = None
    if cur_run:
        runs.append(cur_run)

    melodic_set = {id(melodic_notes[i]): i for i in range(len(melodic_notes))}
    best_match: tuple[list[int], str, str] | None = None

    for run in runs:
        if len(run) < 2:
            continue
        run_els = [melodic_notes[i] for i in run]
        v = (run_els[0].findtext("voice") or "1").strip()
        tms = [_note_time_mod(el) for el in run_els]
        distinct_tms = sorted({tm for tm in tms if tm is not None})
        has_any_tm = len(distinct_tms) >= 1
        has_mixed_tm = len(distinct_tms) >= 2
        has_partial_tm = has_any_tm and any(tm is None for tm in tms)
        has_weird_tm = any(tm is not None and tm[0] not in (2, 3, 4, 8) for tm in tms)
        has_tiny_note = any((el.findtext("type") or "") in ("32nd", "64th", "128th") for el in run_els)

        run_set = set(run)
        other_voice_q = Fraction(0)
        has_squished_other = False
        has_tiny_rest = False
        for ch in m_children:
            if ch.tag != "note" or ch.find("grace") is not None or ch.find("chord") is not None:
                continue
            st_txt = (ch.findtext("staff") or "1").strip()
            v_txt = (ch.findtext("voice") or "1").strip()
            if (int(st_txt) if st_txt.isdigit() else 1) != staff_no or v_txt != v:
                continue
            m_pos = melodic_set.get(id(ch))
            if m_pos is not None and m_pos in run_set:
                continue
            dt = (ch.findtext("duration") or "0").strip()
            if dt.isdigit():
                other_voice_q += Fraction(int(dt), max(1, orig_div))
            if ch.find("rest") is not None:
                if (ch.findtext("type") or "") in ("16th", "32nd", "64th", "128th"):
                    has_tiny_rest = True
            else:
                if _is_squished_note(ch, orig_div):
                    has_squished_other = True

        run_orig_q = sum(
            Fraction(int((el.findtext("duration") or "0").strip() or "0"), max(1, orig_div))
            for el in run_els
        )
        orig_bar_mismatch = (run_orig_q + other_voice_q) != bar_q
        cs = m_children.index(run_els[0])
        ce = m_children.index(run_els[-1])
        has_internal_forward = any(ch.tag == "forward" for ch in m_children[cs + 1 : ce])

        tm_str = "+".join(f"{a}:{b}" for a, b in distinct_tms) if distinct_tms else "无连音标"
        desc = f"初扫 {len(run)} 音 ({tm_str})"

        # Check if this is already a clean higher-order tuplet (e.g. 7 notes of 7:4 with exact bar duration)
        if (
            len(distinct_tms) == 1
            and not has_partial_tm
            and distinct_tms[0][0] >= 5
            and len(run) % distinct_tms[0][0] == 0
            and not (has_squished_other or has_tiny_rest or orig_bar_mismatch or has_internal_forward)
        ):
            continue

        # 1. Strict irregular/crammed tuplet clue
        is_strict = (
            has_mixed_tm
            or has_partial_tm
            or has_internal_forward
            or (has_any_tm and (has_squished_other or orig_bar_mismatch or has_tiny_rest))
            or (has_weird_tm and len(run) % distinct_tms[0][0] != 0)
        )
        if is_strict:
            return (run, "strict", desc)

        # 2. Relaxed false-triplet or 32nd/64th cluster clue (on pages with tuplet activity)
        if allow_relaxed:
            is_relaxed = (
                (has_any_tm and (len(run) >= 5 or has_tiny_note))
                or (len(run) >= 5 and (has_tiny_note or has_tiny_rest or has_squished_other))
            )
            if is_relaxed and best_match is None:
                best_match = (run, "relaxed", desc)

    return best_match


def _page_has_strict_tuplet_clue(root: ET.Element, m_start: int, m_end: int) -> bool:
    """Return True if any measure in [m_start, m_end] across all parts has a strict tuplet anomaly or >=5-tuplet."""
    for p_el in root.findall("part"):
        measures = p_el.findall("measure")
        cur_d = 1
        for m_no in range(1, min(len(measures), m_end) + 1):
            m = measures[m_no - 1]
            dt = (m.findtext("attributes/divisions") or "").strip()
            if dt.isdigit() and int(dt) > 0:
                cur_d = int(dt)
            if m_no < m_start:
                continue
            for ch in m.findall("note"):
                tm = _note_time_mod(ch)
                if tm is not None and tm[0] >= 5:
                    return True
            n_staves = 1
            st_el = m.find("attributes/staves")
            if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                n_staves = max(1, int(st_el.text.strip()))
            for s_no in range(1, n_staves + 1):
                res = _find_universal_suspicious_tuplet_run(p_el, m_no - 1, s_no, cur_d, allow_relaxed=False)
                if res is not None:
                    return True
    return False


def _find_any_replaceable_run(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    want_n: int,
) -> list[int] | None:
    """Find the best short/tuplet note run in measure m_idx_0 to replace with want_n tuplet notes."""
    measures = part_el.findall("measure")
    if not (0 <= m_idx_0 < len(measures)):
        return None
    m_el = measures[m_idx_0]
    m_children = list(m_el)
    melodic_notes = [ch for ch in m_children if _is_melodic_main_note(ch, staff_no)]
    if not melodic_notes:
        return None

    runs: list[list[int]] = []
    cur_run: list[int] = []
    cur_voice: str | None = None
    prev_cidx: int | None = None
    for i, n_el in enumerate(melodic_notes):
        typ = (n_el.findtext("type") or "").strip()
        v = (n_el.findtext("voice") or "1").strip()
        tm = _note_time_mod(n_el)
        n_beams = len(n_el.findall("beam"))
        in_group = (typ in ("16th", "32nd", "64th", "128th")) or (n_beams >= 1 and typ in _SHORT_TYPES) or (tm is not None)
        cidx = m_children.index(n_el)
        has_big_rest = False
        if prev_cidx is not None and in_group and cur_run:
            has_big_rest = any(
                c.tag == "note"
                and c.find("rest") is not None
                and (c.findtext("type") or "") not in ("16th", "32nd", "64th", "128th")
                for c in m_children[prev_cidx + 1 : cidx]
            )
        if in_group and not has_big_rest and (cur_voice is None or v == cur_voice):
            cur_run.append(i)
            cur_voice = v
            prev_cidx = cidx
        elif in_group:
            if cur_run:
                runs.append(cur_run)
            cur_run = [i]
            cur_voice = v
            prev_cidx = cidx
        else:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
                cur_voice = None
                prev_cidx = None
    if cur_run:
        runs.append(cur_run)

    if not runs:
        return None
    # Prefer a run that carries <time-modification> or is closest in length to want_n
    def _score_run(r: list[int]) -> tuple[int, int, int]:
        has_tm = 1 if any(_note_time_mod(melodic_notes[i]) is not None for i in r) else 0
        exact = 1 if (len(r) == want_n or len(r) == 2 * want_n) else 0
        return (exact, has_tm, len(r))

    runs.sort(key=_score_run, reverse=True)
    return runs[0]


def _rewrite_xml_run_with_groups(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    rep_run: list[int],
    groups_spec: list[dict[str, Any]],
    orig_div_by_measure: list[int],
    updated_measure_divs: dict[int, int],
) -> bool:
    """In-place rewrite of an existing XML note run of length sum(g['actual_notes']) into 1 or more tuplet/plain groups."""
    want_n = sum(int(g["actual_notes"]) for g in groups_spec)
    if len(rep_run) != want_n:
        return False
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    orig_div = orig_div_by_measure[m_idx_0]
    melodic_notes = [ch for ch in list(m_el) if _is_melodic_main_note(ch, staff_no)]
    if any(i < 0 or i >= len(melodic_notes) for i in rep_run):
        return False

    new_div = orig_div
    for g in groups_spec:
        new_div = math.lcm(new_div, g["per_note_q"].denominator)
    if new_div != orig_div:
        _scale_elem_durations(m_el, orig_div, new_div)
        _set_measure_divisions(m_el, new_div)
    updated_measure_divs[m_idx_0] = new_div

    target_voice = (melodic_notes[rep_run[0]].findtext("voice") or "1").strip()
    all_children = list(m_el)
    first_el = melodic_notes[min(rep_run)]
    last_el = melodic_notes[max(rep_run)]
    if first_el in all_children and last_el in all_children:
        c_start = all_children.index(first_el)
        c_end = all_children.index(last_el)
        for mid_el in all_children[c_start + 1 : c_end]:
            if mid_el.tag == "forward":
                fv = (mid_el.findtext("voice") or target_voice).strip()
                fs_txt = (mid_el.findtext("staff") or str(staff_no)).strip()
                fs = int(fs_txt) if fs_txt.isdigit() else staff_no
                if fv == target_voice and fs == staff_no:
                    m_el.remove(mid_el)

    cursor = 0
    tuplet_ids: set[int] = set()
    for g in groups_spec:
        an = int(g["actual_notes"])
        nn = int(g["normal_notes"])
        nt = str(g["note_type"])
        member_dur = int(g["per_note_q"] * new_div)
        sub_idxs = rep_run[cursor : cursor + an]
        cursor += an
        for pos, idx in enumerate(sub_idxs):
            _rewrite_note_as_tuplet_member(
                melodic_notes[idx],
                pos=pos,
                actual_notes=an,
                normal_notes=nn,
                note_type=nt,
                member_dur=member_dur,
            )
            tuplet_ids.add(id(melodic_notes[idx]))

    _cleanup_remaining_voice_events(part_el, m_idx_0, m_el, staff_no, target_voice, new_div, tuplet_ids)
    return True


def _replace_run_with_detected_groups(
    part_el: ET.Element,
    m_idx_0: int,
    staff_no: int,
    det_notes_data: list[dict[str, Any]],
    xml_replace_indices: list[int],
    groups_spec: list[dict[str, Any]],
    orig_div_by_measure: list[int],
    updated_measure_divs: dict[int, int],
) -> bool:
    """Replace xml_replace_indices with newly constructed notes split across groups_spec (e.g. 7, 7+9, 3+7+5)."""
    want_n = sum(int(g["actual_notes"]) for g in groups_spec)
    if len(det_notes_data) != want_n:
        return False
    measures = part_el.findall("measure")
    m_el = measures[m_idx_0]
    orig_div = orig_div_by_measure[m_idx_0]
    melodic_notes = [ch for ch in list(m_el) if _is_melodic_main_note(ch, staff_no)]

    rep_indices = [i for i in sorted(xml_replace_indices) if 0 <= i < len(melodic_notes)]
    if not rep_indices:
        rep_indices = [i for i, ch in enumerate(melodic_notes) if (ch.findtext("type") or "") in _SHORT_TYPES or _note_time_mod(ch)]

    new_div = orig_div
    for g in groups_spec:
        new_div = math.lcm(new_div, g["per_note_q"].denominator)
    if new_div != orig_div:
        _scale_elem_durations(m_el, orig_div, new_div)
        _set_measure_divisions(m_el, new_div)
    updated_measure_divs[m_idx_0] = new_div

    target_voice = "1"
    stem_dir = "down"
    insert_pos = len(list(m_el))

    if rep_indices:
        first_el = melodic_notes[rep_indices[0]]
        last_el = melodic_notes[rep_indices[-1]]
        target_voice = (first_el.findtext("voice") or "1").strip()
        stem_dir = (first_el.findtext("stem") or "down").strip()
        all_ch = list(m_el)
        c_start = all_ch.index(first_el)
        c_end = all_ch.index(last_el)
        insert_pos = c_start
        to_remove = [melodic_notes[i] for i in rep_indices]
        for mid_el in all_ch[c_start + 1 : c_end]:
            if mid_el.tag == "forward":
                fv = (mid_el.findtext("voice") or target_voice).strip()
                fs_txt = (mid_el.findtext("staff") or str(staff_no)).strip()
                fs = int(fs_txt) if fs_txt.isdigit() else staff_no
                if fv == target_voice and fs == staff_no:
                    to_remove.append(mid_el)
        for el in to_remove:
            if el in list(m_el):
                m_el.remove(el)

    new_els: list[ET.Element] = []
    cursor = 0
    for g in groups_spec:
        an = int(g["actual_notes"])
        nn = int(g["normal_notes"])
        nt = str(g["note_type"])
        member_dur = int(g["per_note_q"] * new_div)
        sub_notes = det_notes_data[cursor : cursor + an]
        cursor += an
        for pos, nd in enumerate(sub_notes):
            step = str(nd.get("pitch_step") or "C").strip().upper()
            octv = int(nd.get("pitch_octave") if nd.get("pitch_octave") is not None else 5)
            alt = int(nd.get("pitch_alter") or 0)
            acc_tag = nd.get("accidental_tag")
            n_el = ET.Element("note")
            p_el = ET.SubElement(n_el, "pitch")
            ET.SubElement(p_el, "step").text = step
            if alt != 0:
                ET.SubElement(p_el, "alter").text = str(alt)
            ET.SubElement(p_el, "octave").text = str(octv)
            ET.SubElement(n_el, "duration").text = str(member_dur)
            ET.SubElement(n_el, "voice").text = target_voice
            ET.SubElement(n_el, "type").text = nt
            if acc_tag:
                ET.SubElement(n_el, "accidental").text = str(acc_tag)
            ET.SubElement(n_el, "stem").text = stem_dir
            if staff_no > 1:
                ET.SubElement(n_el, "staff").text = str(staff_no)
            _rewrite_note_as_tuplet_member(
                n_el,
                pos=pos,
                actual_notes=an,
                normal_notes=nn,
                note_type=nt,
                member_dur=member_dur,
            )
            new_els.append(n_el)

    for offset, n_el in enumerate(new_els):
        m_el.insert(insert_pos + offset, n_el)

    _cleanup_remaining_voice_events(part_el, m_idx_0, m_el, staff_no, target_voice, new_div, {id(el) for el in new_els})
    return True


def find_tuplet_candidates_in_scope(
    merged_xml_path: Path,
    page_xml_path: Path,
    page_png_path: Path,
    out_dir: Path,
    page_no: int,
    sys_counts: list[int],
    page_measure_range: tuple[int, int],
    anchor_part_id: str,
    anchor_staff_no: int,
    anchor_measure_no: int,
    actual_notes: int,
    target_beats: float,
    scope: str,
    resolve_part_fn: Any,
    merged_root: ET.Element | None = None,
) -> list[dict[str, Any]]:
    """Universal scan of row/page for all suspicious tuplet measures (independent of N), cropping & caching thumbnails."""
    root = merged_root if merged_root is not None else ET.parse(merged_xml_path).getroot()
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.get("id") or ""
        part_names[pid] = (sp.findtext("part-name") or "").strip() or pid

    parts = root.findall("part")
    if scope == "row" and anchor_part_id:
        target_parts = [(idx, p) for idx, p in enumerate(parts) if (p.get("id") or "") == anchor_part_id]
    else:
        target_parts = list(enumerate(parts))

    m_start, m_end = page_measure_range
    page_has_strict = _page_has_strict_tuplet_clue(root, m_start, m_end)
    page_img: Image.Image | None = None
    mboxes_cache: dict[int, list[tuple[float, float]]] = {}
    strip_cache: dict[tuple[int, int, int], tuple[Image.Image, float]] = {}

    def get_sys_and_local(g_m: int) -> tuple[int, int, int]:
        local_m = max(1, g_m - m_start + 1)
        if not sys_counts:
            return 0, local_m, max(1, m_end - m_start + 1)
        rem = local_m - 1
        for s_i, cnt in enumerate(sys_counts):
            if rem < cnt or s_i == len(sys_counts) - 1:
                return s_i, min(rem, max(0, cnt - 1)) + 1, max(1, cnt)
            rem -= cnt
        return 0, local_m, max(1, m_end - m_start + 1)

    def crop_thumb(pid: str, s_no: int, p_idx_0: int, g_m: int) -> str:
        nonlocal page_img
        page_part_idx, raw_staff_no = resolve_part_fn(pid, s_no, p_idx_0 + 1)
        fname = f"tuplet_cand_p{page_no:03d}_m{g_m}_pp{page_part_idx}_s{raw_staff_no}.png"
        dst = out_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            return fname
        if page_img is None:
            page_img = Image.open(page_png_path)
        s_i, m_in_sys, exp_cnt = get_sys_and_local(g_m)
        if s_i not in mboxes_cache:
            mb = _load_page_layout_measure_boxes(page_xml_path, s_i)
            if not mb or len(mb) < exp_cnt:
                mb = _detect_system_measure_boxes_fallback(page_img, page_xml_path, s_i, exp_cnt)
            mboxes_cache[s_i] = mb
        mboxes = mboxes_cache[s_i]
        sk = (s_i, page_part_idx, raw_staff_no)
        if sk not in strip_cache:
            strip_cache[sk] = _crop_staff_strip(page_img, page_xml_path, s_i, page_part_idx, raw_staff_no, out_dir, page_no)
        strip_img, sp = strip_cache[sk]
        mi0 = max(0, min(m_in_sys - 1, len(mboxes) - 1))
        bx0, bx1 = mboxes[mi0]
        pad_x = max(12.0, sp * 1.5)
        cx0 = max(0, int(round(bx0 - pad_x)))
        cx1 = min(strip_img.width, int(round(bx1 + pad_x)))
        if cx1 <= cx0 + 20:
            cx0, cx1 = 0, strip_img.width
        crop = strip_img.crop((cx0, 0, cx1, strip_img.height))
        crop.save(dst, format="PNG")
        return fname

    candidates: list[dict[str, Any]] = []
    for p_idx_0, p_el in target_parts:
        pid = p_el.get("id") or ""
        measures = p_el.findall("measure")
        if not measures:
            continue
        orig_divs: list[int] = []
        cur_d = 1
        for m in measures:
            attr = m.find("attributes")
            if attr is not None:
                dt = (attr.findtext("divisions") or "").strip()
                if dt.isdigit() and int(dt) > 0:
                    cur_d = int(dt)
            orig_divs.append(cur_d)

        n_staves = 1
        for m in measures[:3]:
            st_el = m.find("attributes/staves")
            if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                n_staves = max(n_staves, int(st_el.text.strip()))
        staves_to_check = [anchor_staff_no] if (scope == "row" and pid == anchor_part_id and anchor_staff_no) else list(range(1, n_staves + 1))

        for s_no in staves_to_check:
            for m_no in range(max(1, m_start), min(len(measures), m_end) + 1):
                is_anchor = bool(anchor_part_id and pid == anchor_part_id and s_no == anchor_staff_no and m_no == anchor_measure_no)
                u_res = _find_universal_suspicious_tuplet_run(
                    p_el, m_no - 1, s_no, orig_divs[m_no - 1], allow_relaxed=page_has_strict
                )
                if not is_anchor and u_res is None:
                    continue
                if u_res is not None:
                    run_idxs, u_kind, tm_desc = u_res
                    found_notes = len(run_idxs)
                else:
                    u_kind = "strict"
                    found_notes = actual_notes or 7
                    tm_desc = "当前选中"
                kind = "anchor" if is_anchor else ("exact" if u_kind == "strict" else "relaxed")
                crop_file = crop_thumb(pid, s_no, p_idx_0, m_no)
                candidates.append(
                    {
                        "page_no": page_no,
                        "part_id": pid,
                        "staff_no": s_no,
                        "label": part_names.get(pid, pid),
                        "measure_no": m_no,
                        "kind": kind,
                        "found_notes": found_notes,
                        "tm_desc": tm_desc,
                        "crop_file": crop_file,
                        "default_checked": is_anchor,
                    }
                )
    return candidates


def batch_apply_tuplet_candidates(
    merged_xml_path: Path,
    prev_xml_path: Path,
    page_xml_path: Path,
    page_png_path: Path,
    out_dir: Path,
    page_no: int,
    sys_counts: list[int],
    page_measure_range: tuple[int, int],
    anchor_part_id: str,
    anchor_staff_no: int,
    anchor_measure_no: int,
    anchor_note_indices: list[int],
    anchor_selected_notes_data: list[dict[str, Any]] | None,
    anchor_xml_replace_indices: list[int] | None,
    checked_targets: list[dict[str, Any]],
    target_beats: float,
    note_type: str,
    resolve_part_fn: Any,
    tuplet_expr: str | None = None,
    page_context_fn: Any = None,
) -> dict[str, Any]:
    """Apply tuplet expression (e.g. '7', '7+9', '3+7+5', '4', '2') to all user-checked candidates across 1 or more pages."""
    expr_str = (tuplet_expr or "").strip()
    if not expr_str:
        if len(anchor_note_indices) >= 1:
            expr_str = str(len(anchor_note_indices))
        else:
            expr_str = "7"

    groups_spec = parse_tuplet_spec_expr(expr_str, default_beats=target_beats, forced_note_type=note_type)
    want_n = sum(int(g["actual_notes"]) for g in groups_spec)

    shutil.copy2(merged_xml_path, prev_xml_path)
    tree = ET.parse(merged_xml_path)
    root = tree.getroot()
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.get("id") or ""
        part_names[pid] = (sp.findtext("part-name") or "").strip() or pid

    parts_by_id = {(p.get("id") or ""): (idx, p) for idx, p in enumerate(root.findall("part"))}

    # Per-page image & layout caches so cross-page batch apply works seamlessly
    page_imgs: dict[int, Image.Image] = {}
    mboxes_cache: dict[tuple[int, int], list[tuple[float, float]]] = {}
    strip_cache: dict[tuple[int, int, int, int], tuple[Image.Image, float]] = {}

    def get_page_ctx(g_m: int) -> tuple[int, Path, Path, list[int], tuple[int, int], Any]:
        if page_context_fn is not None:
            return page_context_fn(g_m)
        return (page_no, page_xml_path, page_png_path, sys_counts, page_measure_range, resolve_part_fn)

    def get_sys_and_local(g_m: int, p_sys_counts: list[int], p_range: tuple[int, int]) -> tuple[int, int, int]:
        ms, me = p_range
        local_m = max(1, g_m - ms + 1)
        if not p_sys_counts:
            return 0, local_m, max(1, me - ms + 1)
        rem = local_m - 1
        for s_i, cnt in enumerate(p_sys_counts):
            if rem < cnt or s_i == len(p_sys_counts) - 1:
                return s_i, min(rem, max(0, cnt - 1)) + 1, max(1, cnt)
            rem -= cnt
        return 0, local_m, max(1, me - ms + 1)

    by_part: dict[str, list[dict[str, Any]]] = {}
    for t in checked_targets:
        pid = str(t.get("part_id") or "")
        if pid in parts_by_id:
            by_part.setdefault(pid, []).append(t)

    updated: list[dict[str, Any]] = []
    skipped: list[str] = []

    # Queue measures that need 1.6x full-res notehead detection
    detect_queue: list[tuple[str, int, int, Image.Image, Image.Image, float, float, float]] = []
    detect_keys: dict[tuple[str, int, int], int] = {}
    for pid, targets in by_part.items():
        p_idx_0, p_el = parts_by_id[pid]
        measures = p_el.findall("measure")
        for t in targets:
            m_no = int(t.get("measure_no", 1))
            s_no = int(t.get("staff_no", 1))
            if not (1 <= m_no <= len(measures)) or (pid, s_no, m_no) in detect_keys:
                continue
            # Check if anchor already has explicit user-selected notes matching want_n
            is_anc = (pid == anchor_part_id and m_no == anchor_measure_no and s_no == anchor_staff_no)
            if is_anc and len(anchor_note_indices) == want_n and len(groups_spec) == 1:
                continue
            p_no_i, p_xml_i, p_png_i, p_sys_i, p_rng_i, p_res_fn = get_page_ctx(m_no)
            if p_no_i not in page_imgs:
                page_imgs[p_no_i] = Image.open(p_png_i)
            p_img_i = page_imgs[p_no_i]
            s_i, m_in_sys, exp_cnt = get_sys_and_local(m_no, p_sys_i, p_rng_i)
            mb_key = (p_no_i, s_i)
            if mb_key not in mboxes_cache:
                mb = _load_page_layout_measure_boxes(p_xml_i, s_i)
                if not mb or len(mb) < exp_cnt:
                    mb = _detect_system_measure_boxes_fallback(p_img_i, p_xml_i, s_i, exp_cnt)
                mboxes_cache[mb_key] = mb
            mboxes = mboxes_cache[mb_key]
            page_part_idx, raw_staff_no = p_res_fn(pid, s_no, p_idx_0 + 1)
            sk = (p_no_i, s_i, page_part_idx, raw_staff_no)
            if sk not in strip_cache:
                strip_cache[sk] = _crop_staff_strip(p_img_i, p_xml_i, s_i, page_part_idx, raw_staff_no, out_dir, p_no_i)
            strip_img, sp = strip_cache[sk]
            mi0 = max(0, min(m_in_sys - 1, len(mboxes) - 1))
            bx0, bx1 = mboxes[mi0]
            pad_x = max(14.0, sp * 1.8)
            cx0 = max(0, int(round(bx0 - pad_x)))
            cx1 = min(strip_img.width, int(round(bx1 + pad_x)))
            crop_img = strip_img.crop((cx0, 0, cx1, strip_img.height))
            detect_keys[(pid, s_no, m_no)] = len(detect_queue)
            detect_queue.append((pid, s_no, m_no, crop_img, strip_img, sp, bx0 - cx0, bx1 - cx0))

    batched_heads = _batch_detect_noteheads_on_crops([(item[3], item[5]) for item in detect_queue]) if detect_queue else []

    for pid, targets in by_part.items():
        p_idx_0, p_el = parts_by_id[pid]
        measures = p_el.findall("measure")
        if not measures:
            continue
        orig_divs: list[int] = []
        cur_d = 1
        for m in measures:
            attr = m.find("attributes")
            if attr is not None:
                dt = (attr.findtext("divisions") or "").strip()
                if dt.isdigit() and int(dt) > 0:
                    cur_d = int(dt)
            orig_divs.append(cur_d)

        updated_divs: dict[int, int] = {}
        seen_m: set[tuple[int, int]] = set()

        for t in sorted(targets, key=lambda x: int(x.get("measure_no", 1))):
            m_no = int(t.get("measure_no", 1))
            s_no = int(t.get("staff_no", 1))
            if (s_no, m_no) in seen_m or not (1 <= m_no <= len(measures)):
                continue
            seen_m.add((s_no, m_no))
            lbl = part_names.get(pid, pid)

            is_anc = (pid == anchor_part_id and m_no == anchor_measure_no and s_no == anchor_staff_no)
            if is_anc and len(anchor_note_indices) == want_n and len(groups_spec) == 1:
                use_det = (
                    bool(anchor_selected_notes_data)
                    and len(anchor_selected_notes_data) == want_n
                    and any(nd.get("from_detector") for nd in anchor_selected_notes_data)
                )
                if use_det:
                    ok = _replace_run_with_detected_groups(
                        p_el, m_no - 1, s_no,
                        anchor_selected_notes_data or [],
                        anchor_xml_replace_indices or [],
                        groups_spec,
                        orig_divs, updated_divs,
                    )
                else:
                    ok = _rewrite_xml_run_with_groups(
                        p_el, m_no - 1, s_no,
                        sorted(anchor_note_indices),
                        groups_spec,
                        orig_divs, updated_divs,
                    )
                if ok:
                    updated.append({"part_id": pid, "label": lbl, "measure_no": m_no, "kind": "anchor"})
                    continue

            rep_run = _find_any_replaceable_run(p_el, m_no - 1, s_no, want_n)
            if rep_run is None:
                skipped.append(f"{lbl} 第{m_no}小节（未找到可替换的短音符组）")
                continue

            # Priority 1: XML already has exact want_n notes (or 2*want_n for single-group double tuplet)
            if len(rep_run) == want_n:
                ok = _rewrite_xml_run_with_groups(
                    p_el, m_no - 1, s_no, rep_run, groups_spec, orig_divs, updated_divs
                )
                if ok:
                    updated.append({"part_id": pid, "label": lbl, "measure_no": m_no, "kind": "direct"})
                    continue
            elif len(groups_spec) == 1 and want_n >= 3 and len(rep_run) == 2 * want_n:
                ok = _rewrite_xml_run_with_groups(
                    p_el, m_no - 1, s_no, rep_run, [groups_spec[0], groups_spec[0]], orig_divs, updated_divs
                )
                if ok:
                    updated.append({"part_id": pid, "label": lbl, "measure_no": m_no, "kind": "direct_double"})
                    continue

            # Priority 2–4: 1.6x full-resolution detector noteheads (with accid_*)
            q_idx = detect_keys.get((pid, s_no, m_no))
            if q_idx is None:
                skipped.append(f"{lbl} 第{m_no}小节（切图索引缺失）")
                continue
            _p, _s, _m, _crop, strip_img, sp, left_bar_x, right_bar_x = detect_queue[q_idx]
            raw_det_heads = batched_heads[q_idx]
            # Filter out neighbor-measure noteheads across the left/right barlines
            det_heads = [h for h in raw_det_heads if (left_bar_x - 3.0) <= h[0] <= (right_bar_x + 3.0)]
            if not det_heads:
                det_heads = raw_det_heads

            # Exclude non-tuplet notes sitting before/after rep_run in this measure
            mel_in_m = [ch for ch in list(measures[m_no - 1]) if _is_melodic_main_note(ch, s_no)]
            k_before = rep_run[0]
            k_after = max(0, len(mel_in_m) - 1 - rep_run[-1])
            trimmed_heads = det_heads
            if (k_before > 0 or k_after > 0) and len(det_heads) >= (k_before + k_after + max(2, want_n - 1)):
                end_slice = len(det_heads) - k_after if k_after > 0 else len(det_heads)
                trimmed_heads = det_heads[k_before:end_slice]

            dx_thresh = max(24.0, sp * 3.6)
            best_cluster: list[tuple[float, float, int | None]] = []
            cur_cluster: list[tuple[float, float, int | None]] = [trimmed_heads[0]] if trimmed_heads else []
            for i in range(1, len(trimmed_heads)):
                if (trimmed_heads[i][0] - trimmed_heads[i - 1][0]) <= dx_thresh:
                    cur_cluster.append(trimmed_heads[i])
                else:
                    if len(cur_cluster) > len(best_cluster):
                        best_cluster = list(cur_cluster)
                    cur_cluster = [trimmed_heads[i]]
            if len(cur_cluster) > len(best_cluster):
                best_cluster = list(cur_cluster)

            pool_heads = best_cluster if len(best_cluster) >= want_n - 1 else (trimmed_heads if len(trimmed_heads) >= want_n - 1 else best_cluster)

            if len(groups_spec) == 1 and want_n >= 3 and len(rep_run) >= 2 * want_n - 2 and len(pool_heads) >= 2 * want_n - 1:
                eff_groups = [groups_spec[0], groups_spec[0]]
                eff_want_n = 2 * want_n
            else:
                eff_groups = groups_spec
                eff_want_n = want_n

            chosen_heads: list[tuple[float, float, int | None]] | None = None
            if len(pool_heads) == eff_want_n:
                chosen_heads = pool_heads
            elif len(pool_heads) > eff_want_n:
                best_span = float("inf")
                best_sub = pool_heads[:eff_want_n]
                for start_i in range(0, len(pool_heads) - eff_want_n + 1):
                    sub = pool_heads[start_i : start_i + eff_want_n]
                    span = sub[-1][0] - sub[0][0]
                    if span < best_span:
                        best_span = span
                        best_sub = sub
                chosen_heads = best_sub
            elif len(pool_heads) == eff_want_n - 1 and len(pool_heads) >= 2:
                gaps = [(pool_heads[i + 1][0] - pool_heads[i][0], i) for i in range(len(pool_heads) - 1)]
                _, gi = max(gaps, key=lambda t: t[0])
                mx = 0.5 * (pool_heads[gi][0] + pool_heads[gi + 1][0])
                my = 0.5 * (pool_heads[gi][1] + pool_heads[gi + 1][1])
                chosen_heads = pool_heads[: gi + 1] + [(mx, my, None)] + pool_heads[gi + 1 :]

            if chosen_heads is not None and len(chosen_heads) == eff_want_n:
                cur_clef, cur_fifths = _measure_effective_clef_and_key(p_el, m_no - 1, s_no)
                mid_y = _estimate_staff_mid_y(strip_img, sp)
                det_notes_data = _heads_to_notes_data(chosen_heads, mid_y, sp, cur_clef, cur_fifths)
                ok = _replace_run_with_detected_groups(
                    p_el, m_no - 1, s_no,
                    det_notes_data, rep_run,
                    eff_groups,
                    orig_divs, updated_divs,
                )
                if ok:
                    updated.append({"part_id": pid, "label": lbl, "measure_no": m_no, "kind": "recovered"})
            else:
                skipped.append(f"{lbl} 第{m_no}小节（重检检出 {len(pool_heads)} 个音头，目标 {eff_want_n} 个，未自动改写）")

        if updated_divs:
            for m_idx_0, new_d in sorted(updated_divs.items()):
                nxt = m_idx_0 + 1
                if nxt < len(measures) and nxt not in updated_divs:
                    nxt_el = measures[nxt]
                    nxt_attr = nxt_el.find("attributes")
                    has_div = nxt_attr is not None and nxt_attr.find("divisions") is not None
                    if not has_div and orig_divs[nxt] != new_d:
                        _set_measure_divisions(nxt_el, orig_divs[nxt])

    from app.step4_omr.schema import safe_replace, unique_tmp_path

    tmp_xml = unique_tmp_path(merged_xml_path)
    tree.write(tmp_xml, encoding="utf-8", xml_declaration=True)
    safe_replace(tmp_xml, merged_xml_path)

    ratios_summary = " + ".join(
        f"{g['actual_notes']}(普通{g['note_type']})" if g["is_plain"] else f"{g['actual_notes']}:{g['normal_notes']}"
        for g in groups_spec
    )
    return {
        "updated": updated,
        "updated_count": len(updated),
        "skipped": skipped,
        "actual_notes": want_n,
        "normal_notes": sum(int(g["normal_notes"]) for g in groups_spec),
        "note_type": groups_spec[0]["note_type"],
        "target_beats": sum(float(g["target_beats"]) for g in groups_spec),
        "ratios_summary": ratios_summary,
        "tuplet_expr": expr_str,
    }


def apply_multi_tuplet_groups(
    merged_xml_path: Path,
    prev_xml_path: Path,
    part_id: str,
    staff_no: int,
    measure_no: int,
    groups: list[dict[str, Any]],
    xml_replace_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Apply multiple independent tuplet groups (e.g. 7+7 or 7+9) inside a single measure with exact LCM divisions."""
    if not groups:
        raise ValueError("没有需要应用的连音分组")

    # Sort groups left-to-right by their earliest note_idx
    norm_groups: list[dict[str, Any]] = []
    for g in groups:
        idxs = sorted(int(i) for i in (g.get("note_indices") or []))
        if len(idxs) < 2:
            raise ValueError("每组连音至少需要 2 个音符")
        tb = Fraction(float(g.get("target_beats") or 1.0)).limit_denominator(16)
        if tb <= 0:
            raise ValueError("每组合占拍数必须大于 0")
        nt = str(g.get("note_type") or "16th")
        if nt not in _TYPE_TO_QUARTERS:
            nt = "16th"
        actual_n = len(idxs)
        normal_n = max(1, int(round(float(tb / _TYPE_TO_QUARTERS[nt]))))
        norm_groups.append(
            {
                "note_indices": idxs,
                "notes_data": list(g.get("notes_data") or []),
                "target_beats_frac": tb,
                "note_type": nt,
                "actual_notes": actual_n,
                "normal_notes": normal_n,
                "per_note_q": tb / actual_n,
            }
        )
    norm_groups.sort(key=lambda g: g["note_indices"][0])

    shutil.copy2(merged_xml_path, prev_xml_path)
    tree = ET.parse(merged_xml_path)
    root = tree.getroot()
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.get("id") or ""
        part_names[pid] = (sp.findtext("part-name") or "").strip() or pid

    p_el = next((p for p in root.findall("part") if (p.get("id") or "") == part_id), None)
    if p_el is None:
        raise ValueError(f"未找到声部 {part_id}")
    measures = p_el.findall("measure")
    if not (1 <= measure_no <= len(measures)):
        raise ValueError(f"小节号 {measure_no} 超出范围")

    orig_divs: list[int] = []
    cur_d = 1
    for m in measures:
        attr = m.find("attributes")
        if attr is not None:
            dt = (attr.findtext("divisions") or "").strip()
            if dt.isdigit() and int(dt) > 0:
                cur_d = int(dt)
        orig_divs.append(cur_d)

    m_idx_0 = measure_no - 1
    m_el = measures[m_idx_0]
    orig_div = orig_divs[m_idx_0]

    # Exact LCM divisions across ALL groups in this measure (e.g. lcm(24, 7, 9) = 504)
    new_div = orig_div
    for g in norm_groups:
        new_div = math.lcm(new_div, g["per_note_q"].denominator)

    if new_div != orig_div:
        _scale_elem_durations(m_el, orig_div, new_div)
        _set_measure_divisions(m_el, new_div)

    melodic_notes = [ch for ch in list(m_el) if _is_melodic_main_note(ch, staff_no)]
    use_det = any(
        any(nd.get("from_detector") for nd in g["notes_data"])
        for g in norm_groups
    )

    target_voice = "1"
    tuplet_el_ids: set[int] = set()

    if use_det:
        rep_indices = [i for i in sorted(xml_replace_indices or []) if 0 <= i < len(melodic_notes)]
        if not rep_indices:
            rep_indices = [i for i, ch in enumerate(melodic_notes) if (ch.findtext("type") or "") in _SHORT_TYPES or _note_time_mod(ch)]
        stem_dir = "down"
        insert_pos = len(list(m_el))
        if rep_indices:
            first_el = melodic_notes[rep_indices[0]]
            last_el = melodic_notes[rep_indices[-1]]
            target_voice = (first_el.findtext("voice") or "1").strip()
            stem_dir = (first_el.findtext("stem") or "down").strip()
            all_ch = list(m_el)
            c_start = all_ch.index(first_el)
            c_end = all_ch.index(last_el)
            insert_pos = c_start
            to_remove = [melodic_notes[i] for i in rep_indices]
            for mid_el in all_ch[c_start + 1 : c_end]:
                if mid_el.tag == "forward":
                    fv = (mid_el.findtext("voice") or target_voice).strip()
                    fs_txt = (mid_el.findtext("staff") or str(staff_no)).strip()
                    fs = int(fs_txt) if fs_txt.isdigit() else staff_no
                    if fv == target_voice and fs == staff_no:
                        to_remove.append(mid_el)
            for el in to_remove:
                if el in list(m_el):
                    m_el.remove(el)

        new_els: list[ET.Element] = []
        for g in norm_groups:
            member_dur = int(g["per_note_q"] * new_div)
            for pos, nd in enumerate(g["notes_data"]):
                step = str(nd.get("pitch_step") or "C").strip().upper()
                octv = int(nd.get("pitch_octave") if nd.get("pitch_octave") is not None else 5)
                alt = int(nd.get("pitch_alter") or 0)
                n_el = ET.Element("note")
                p_node = ET.SubElement(n_el, "pitch")
                ET.SubElement(p_node, "step").text = step
                if alt != 0:
                    ET.SubElement(p_node, "alter").text = str(alt)
                ET.SubElement(p_node, "octave").text = str(octv)
                ET.SubElement(n_el, "duration").text = str(member_dur)
                ET.SubElement(n_el, "voice").text = target_voice
                ET.SubElement(n_el, "type").text = g["note_type"]
                ET.SubElement(n_el, "stem").text = stem_dir
                if staff_no > 1:
                    ET.SubElement(n_el, "staff").text = str(staff_no)
                _rewrite_note_as_tuplet_member(
                    n_el,
                    pos=pos,
                    actual_notes=g["actual_notes"],
                    normal_notes=g["normal_notes"],
                    note_type=g["note_type"],
                    member_dur=member_dur,
                )
                new_els.append(n_el)
                tuplet_el_ids.add(id(n_el))
        for offset, n_el in enumerate(new_els):
            m_el.insert(insert_pos + offset, n_el)
    else:
        for g in norm_groups:
            idxs = g["note_indices"]
            if any(i < 0 or i >= len(melodic_notes) for i in idxs):
                continue
            target_voice = (melodic_notes[idxs[0]].findtext("voice") or "1").strip()
            all_ch = list(m_el)
            first_el = melodic_notes[min(idxs)]
            last_el = melodic_notes[max(idxs)]
            if first_el in all_ch and last_el in all_ch:
                cs, ce = all_ch.index(first_el), all_ch.index(last_el)
                for mid_el in all_ch[cs + 1 : ce]:
                    if mid_el.tag == "forward":
                        m_el.remove(mid_el)
            member_dur = int(g["per_note_q"] * new_div)
            for pos, idx in enumerate(idxs):
                _rewrite_note_as_tuplet_member(
                    melodic_notes[idx],
                    pos=pos,
                    actual_notes=g["actual_notes"],
                    normal_notes=g["normal_notes"],
                    note_type=g["note_type"],
                    member_dur=member_dur,
                )
                tuplet_el_ids.add(id(melodic_notes[idx]))

    _cleanup_remaining_voice_events(p_el, m_idx_0, m_el, staff_no, target_voice, new_div, tuplet_el_ids)

    # Restore original divisions on the immediately following untouched measure
    nxt = m_idx_0 + 1
    if nxt < len(measures):
        nxt_el = measures[nxt]
        nxt_attr = nxt_el.find("attributes")
        has_div = nxt_attr is not None and nxt_attr.find("divisions") is not None
        if not has_div and orig_divs[nxt] != new_div:
            _set_measure_divisions(nxt_el, orig_divs[nxt])

    from app.step4_omr.schema import safe_replace, unique_tmp_path

    tmp_xml = unique_tmp_path(merged_xml_path)
    tree.write(tmp_xml, encoding="utf-8", xml_declaration=True)
    safe_replace(tmp_xml, merged_xml_path)

    ratios_str = " + ".join(f"{g['actual_notes']}:{g['normal_notes']}" for g in norm_groups)
    return {
        "updated": [{"part_id": part_id, "label": part_names.get(part_id, part_id), "measure_no": measure_no}],
        "updated_count": 1,
        "group_count": len(norm_groups),
        "ratios_summary": ratios_str,
    }
