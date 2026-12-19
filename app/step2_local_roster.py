"""Pure-local Step 2 Roster Builder (OpenCV staves + RapidOCR left-margin matching, 0 API calls)."""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_LOCAL_ROSTER_OCR_ENGINE: Any = None


def _get_local_roster_ocr() -> Any:
    global _LOCAL_ROSTER_OCR_ENGINE
    if _LOCAL_ROSTER_OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _LOCAL_ROSTER_OCR_ENGINE = RapidOCR()
    return _LOCAL_ROSTER_OCR_ENGINE


def _ocr_left_margin_boxes(
    png_path: Path,
    x_limit: int,
    *,
    include_vertical_90: bool = False,
) -> list[tuple[str, float, float, float]]:
    """Run RapidOCR on overlapping vertical bands of the left margin; returns [(text, cx, cy, conf)].
    When include_vertical_90=True (Band extension), also scans the immediate label strip rotated 90° clockwise
    to capture vertical bottom-to-top labels (e.g. Japanese band scores: Vocal/Other/Guitar/Bass/Drums)."""
    if x_limit < 24:
        return []
    try:
        buf = np.fromfile(str(png_path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:
        img = None
    if img is None:
        return []
    h, w = img.shape[:2]
    crop_w = max(24, min(w, int(x_limit)))
    try:
        ocr = _get_local_roster_ocr()
    except Exception:
        return []

    band_h = 720
    overlap = 140
    boxes: list[tuple[str, float, float, float]] = []
    y0 = 0
    while y0 < h:
        y1 = min(h, y0 + band_h)
        band = img[y0:y1, 0:crop_w]
        try:
            res, _ = ocr(band)
        except Exception:
            res = None
        if res:
            for item in res:
                if not item or len(item) < 3:
                    continue
                pts, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
                # Strip leading bracket/barline OCR artifacts (e.g. '中 Mrcs.', '7 [ Gro.') before Latin labels
                txt = re.sub(r"^(?:[\u4e00-\u9fff]|[\d\[\](){}|/\\]+)\s+(?=[A-Za-z]{2,})", "", txt).strip()
                txt = re.sub(r"^(?:[\d\[\](){}|/\\]+\s+)+(?=[A-Za-z]{2,})", "", txt).strip()
                if not txt or conf < 0.35:
                    continue
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) + y0 for p in pts]
                cx = sum(xs) / max(1, len(xs))
                cy = sum(ys) / max(1, len(ys))
                # Deduplicate overlap hits
                if any(abs(cy - by) < 14 and abs(cx - bx) < 30 and txt.lower() == bt.lower() for bt, bx, by, _ in boxes):
                    continue
                boxes.append((txt, cx, cy, conf))
        if y1 >= h:
            break
        y0 = max(y0 + 1, y1 - overlap)

    if include_vertical_90:
        # Focus on the immediate label band left of staff x0 so dark scanner page borders don't distract OCR
        vx_start = max(0, crop_w - 135)
        if crop_w - vx_start >= 24:
            v_boxes: list[tuple[str, float, float, float]] = []
            vy0 = 0
            while vy0 < h:
                vy1 = min(h, vy0 + band_h)
                vband = img[vy0:vy1, vx_start:crop_w]
                bh = vband.shape[0]
                rot = cv2.rotate(vband, cv2.ROTATE_90_CLOCKWISE)
                try:
                    vres, _ = ocr(rot)
                except Exception:
                    vres = None
                if vres:
                    for item in vres:
                        if not item or len(item) < 3:
                            continue
                        pts, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
                        txt = re.sub(r"^(?:[\d\[\](){}|/\\]+\s+)+(?=[A-Za-z]{2,})", "", txt).strip()
                        # Ignore tiny 1-char / pure-digit page-number hits in rotated pass
                        if not txt or conf < 0.45 or len(txt) < 2 or re.fullmatch(r"[\d\W]+", txt):
                            continue
                        xs_r = [float(p[0]) for p in pts]
                        ys_r = [float(p[1]) for p in pts]
                        cx = vx_start + (sum(ys_r) / max(1, len(ys_r)))
                        cy = vy0 + (bh - 1) - (sum(xs_r) / max(1, len(xs_r)))
                        # Keep highest-confidence hit across vertical band overlaps
                        dup_i = next((k for k, vb in enumerate(v_boxes) if abs(cy - vb[2]) < 22), None)
                        if dup_i is not None:
                            if conf > v_boxes[dup_i][3]:
                                v_boxes[dup_i] = (txt, cx, cy, conf)
                        else:
                            v_boxes.append((txt, cx, cy, conf))
                if vy1 >= h:
                    break
                vy0 = max(vy0 + 1, vy1 - overlap)

            # Drop sideways-garbled horizontal fragments overlapping clean rotated vertical labels
            for vtxt, vcx, vcy, vconf in v_boxes:
                boxes = [
                    hb for hb in boxes
                    if not (abs(hb[2] - vcy) < 28 and hb[1] >= vx_start - 12 and hb[3] <= vconf + 0.05)
                ]
                boxes.append((vtxt, vcx, vcy, vconf))

    boxes.sort(key=lambda t: (t[2], t[1]))
    return boxes


def _match_band_instrument_label(
    raw: str,
    *,
    is_tab_pair: bool = False,
    is_top_staff: bool = False,
    is_bottom_staff: bool = False,
) -> dict[str, Any] | None:
    """Deterministic Band & Big-Band instrument label matcher (used ONLY when enable_band_extension=True).
    Preserves orchestral terms ('Double Bass', 'Bassoon', 'Bass Clarinet', 'Bass Drum') untouched."""
    txt = str(raw or "").strip()
    if not txt:
        return None
    # Normalize Unicode Roman numerals & collapse duplicated overlap tokens (e.g. 'Guitar II GuitarII')
    txt = (
        txt.replace("Ⅰ", " I")
        .replace("Ⅱ", " II")
        .replace("Ⅲ", " III")
        .replace("Ⅳ", " IV")
    )
    low = re.sub(r"\s+", " ", txt.lower()).strip()
    # Keep orchestral compound instruments out of Band bare-name rules
    if any(
        ex in low
        for ex in (
            "double bass", "contrabass", "contrebasse", "bassoon", "bass clarinet",
            "bass trombone", "bass drum", "bass flute", "bass voice",
        )
    ):
        return None

    # Extract optional trailing seat number (handles 'GuitarI', 'Guitar II', 'Gt.-l', 'Gt.-ll', 'T.Sx.1', '8bTPT. 4', 'TSN.3')
    seat_num: int | None = None
    # Check Roman numerals (and serif OCR 'l'/'ll'/'l1' for I/II after Gt.-) first
    m_rom = re.search(r"(?:guitar|gultar|guiter|cuitar|gt\.?-?|gtr\.?|bass|ba\.?)\s*(iv|iii|ii|i|ll|l1|1l|l)\b", low)
    if m_rom:
        rm = {"i": 1, "l": 1, "ii": 2, "ll": 2, "l1": 2, "1l": 2, "iii": 3, "iv": 4}
        seat_num = rm.get(m_rom.group(1))
    else:
        m_num = re.search(r"(?:[\s.\-]|(?<=[a-z]))([1-4])\b", low)
        if m_num:
            seat_num = int(m_num.group(1))

    def _mk(
        canon: str,
        clef: str,
        tk: str = "C",
        stype: str = "5-line",
        is_grand_cap: bool = False,
    ) -> dict[str, Any]:
        pls = [f"{canon} {seat_num}"] if seat_num else [canon]
        return {
            "canonical": canon,
            "players": pls,
            "tk": tk,
            "clef": clef,
            "staff_type": stype,
            "is_grand_cap": is_grand_cap,
            "has_explicit_num": seat_num is not None,
        }

    # --- Big Band Jazz wind & brass abbreviations ---
    if re.search(r"\b(?:s\.?\s*sx\.?|s\.?\s*sax\.?|sop\.?\s*sax|soprano\s+sax)", low):
        return _mk("Soprano Sax", "G2", tk="Bb")
    if re.search(r"\b(?:a\.?\s*sx\.?|a\.?\s*sax\.?|alto\s+sax)", low):
        return _mk("Alto Sax", "G2", tk="Eb")
    if re.search(r"\b(?:t\.?\s*sx\.?|t\.?\s*sax\.?|tenor\s+sax)", low):
        return _mk("Tenor Sax", "G2", tk="Bb")
    if re.search(r"(?:(?<![a-z])(?:b|8)\.?\s*sx\.?|bari\.?\s*sax|baritone\s+sax)", low):
        return _mk("Baritone Sax", "G2", tk="Eb")
    if re.search(r"(?:(?:bb|8b|8h|8|b)?\s*tpt\.?|trp\.?|trumpet)", low):
        return _mk("Trumpet", "G2", tk="Bb")
    if re.search(r"\b(?:tbn\.?|tsn\.?|trb\.?|trombone)", low):
        return _mk("Trombone", "F4", tk="C")

    # --- Rhythm section & Rock/Pop Band instruments ---
    if re.search(r"\b(?:drums?|drum\s*set|drum\s*kit|drumset|dr\.?|drs\.?)\b|(?<![a-z0-9])[d0o]\.?\s*s\.?(?![a-z0-9])|架子鼓|爵士鼓", low):
        return _mk("Drum Set", "perc", tk="unpitched", stype="drum-kit")
    if is_bottom_staff and re.fullmatch(r"d\.?", low):
        return _mk("Drum Set", "perc", tk="unpitched", stype="drum-kit")
    if re.search(r"\b(?:acoustic\s+guitar|a\.?\s*gt\.?|a\.?\s*gtr\.?|a\.?\s*guitar)\b|木吉他", low):
        return _mk("Acoustic Guitar", "G2")
    if re.search(r"\b(?:electric\s+guitar|e\.?\s*gt\.?|e\.?\s*gtr\.?|e\.?\s*guitar|lead\s+guitar|rhythm\s+guitar|(?:guitars?|gultar|guiter|cuitar)(?:i{1,3}|iv)?|gt\.?-?|gtr\.?|gte\.?|gre\.?)\b|电吉他|吉他", low):
        return _mk("Electric Guitar", "G2")
    if re.search(r"\b(?:electric\s+bass|e\.?\s*ba\.?|e\.?\s*bass|bass\s+guitar|synth\s+bass|ba\.?|bass|rass|sass)\b|电贝斯|贝斯", low):
        return _mk("Electric Bass", "F4")
    if is_tab_pair and re.fullmatch(r"(?:r\s+)?b\.?", low):
        return _mk("Electric Bass", "F4")
    if re.search(r"\b(?:vocals?|vncal|voca|vo\.?|voc\.?|lead\s+vocal|backing\s+vocal|voice)\b|人声|主唱", low):
        return _mk("Vocal", "G2")
    if is_top_staff and re.fullmatch(r"v\.?", low):
        return _mk("Vocal", "G2")
    if re.search(r"\b(?:electric\s+piano|e\.?\s*piano|e\.?\s*p\.?|rhodes|wurlitzer)\b|电钢琴", low):
        return _mk("Electric Piano", "G2", is_grand_cap=True)
    if re.search(r"\b(?:pno\.?|piano)\b|钢琴", low):
        return _mk("Piano", "G2", is_grand_cap=True)
    if re.search(r"\b(?:synthesizer|synth|syn\.?|keyboards?|keyb\.?|keys?|key\.?)\b|合成器|键盘", low):
        return _mk("Synthesizer", "G2", is_grand_cap=True)
    if re.search(r"\b(?:others?|othor|olhor|oller|nther|misc\.?|s\.e\.)\b|其他", low):
        return _mk("Other", "G2")
    return None


def _reconcile_band_page_systems(
    anchors: list[Any],
    ocr_boxes: list[tuple[str, float, float, float]],
) -> None:
    """Post-OCR Band system reconciliation (mutates anchor.system_idx in place):
    1) Re-attaches detached 1-staff top Vocal lines (e.g. Japanese Band scores like Ash) to the system below.
    2) Merges adjacent unlinked sections with ZERO instrument overlap (e.g. Big Band Sax / Brass / Rhythm)
       into one unified system."""
    if not anchors:
        return
    by_sys: dict[int, list[Any]] = {}
    for a in anchors:
        by_sys.setdefault(int(a.system_idx), []).append(a)
    sys_keys = sorted(by_sys.keys())
    if not sys_keys:
        return

    groups: list[list[Any]] = [sorted(by_sys[k], key=lambda x: float(x.y0)) for k in sys_keys]
    med_sp = sorted(float(getattr(a, "sp", 10.0) or 10.0) for a in anchors)[len(anchors) // 2]
    all_intra_gaps = [
        float(g[i + 1].y0) - float(g[i].y1)
        for g in groups
        for i in range(len(g) - 1)
        if float(g[i + 1].y0) > float(g[i].y1)
    ]
    med_intra = sorted(all_intra_gaps)[len(all_intra_gaps) // 2] if all_intra_gaps else 6.0 * med_sp

    def _group_canons(grp: list[Any]) -> set[str]:
        out_c: set[str] = set()
        for idx_a, a in enumerate(grp):
            ay0 = float(a.y0) - 2.2 * med_sp
            ay1 = float(a.y1) + 2.2 * med_sp
            raw = " ".join(t for t, _cx, cy, _cf in ocr_boxes if ay0 <= cy <= ay1).strip()
            if not raw:
                continue
            bm = _match_band_instrument_label(
                raw,
                is_tab_pair=(str(getattr(a, "staff_type", "")) == "tab"),
                is_top_staff=(idx_a == 0),
                is_bottom_staff=(idx_a == len(grp) - 1),
            )
            if bm:
                out_c.add(bm["canonical"])
        return out_c

    # Pass 0: Split any accidentally merged multi-system Band block where Drum Set / 1-line Percussion
    # is immediately followed by a fresh Vocal (or exact repeat of the system's opening instrument)
    split_groups: list[list[Any]] = []
    for grp in groups:
        if len(grp) < 6:
            split_groups.append(grp)
            continue
        per_staff_canon: list[str] = []
        for idx_a, a in enumerate(grp):
            if str(getattr(a, "staff_type", "")) == "1-line":
                per_staff_canon.append("Percussion")
                continue
            ay0 = float(a.y0) - 2.2 * med_sp
            ay1 = float(a.y1) + 2.2 * med_sp
            raw = " ".join(t for t, _cx, cy, _cf in ocr_boxes if ay0 <= cy <= ay1).strip()
            bm = _match_band_instrument_label(
                raw,
                is_tab_pair=(str(getattr(a, "staff_type", "")) == "tab"),
                is_top_staff=(idx_a == 0),
                is_bottom_staff=(idx_a == len(grp) - 1),
            ) if raw else None
            per_staff_canon.append(bm["canonical"] if bm else "")

        start = 0
        for k in range(4, len(grp) - 3):
            prev_c = per_staff_canon[k - 1]
            cur_c = per_staff_canon[k]
            open_c = per_staff_canon[start]
            if prev_c in ("Drum Set", "Percussion") and cur_c and (cur_c == "Vocal" or (open_c and cur_c == open_c)):
                split_groups.append(grp[start:k])
                start = k
        split_groups.append(grp[start:])
    groups = split_groups

    if len(groups) < 2:
        for new_sidx, grp in enumerate(groups, 1):
            for a in grp:
                a.system_idx = new_sidx
        return

    merged: list[list[Any]] = []
    i = 0
    while i < len(groups):
        cur = list(groups[i])
        while i + 1 < len(groups):
            nxt = groups[i + 1]
            gap = float(nxt[0].y0) - float(cur[-1].y1)
            c_cur = _group_canons(cur)
            c_nxt = _group_canons(nxt)
            # Rule A: Detached single top Vocal (or unlabeled single top staff) above a >=4-staff system lacking Vocal
            merge_detached_top = (
                len(cur) == 1
                and len(nxt) >= 4
                and ("Vocal" not in c_nxt)
                and (not c_cur or c_cur == {"Vocal"})
                and gap <= max(18.0 * med_sp, 2.8 * med_intra)
            )
            # Rule B: Adjacent Big Band / orchestral sections with >=2 matched instruments and ZERO canonical overlap
            merge_disjoint_sections = (
                len(c_cur) >= 2
                and len(c_nxt) >= 2
                and c_cur.isdisjoint(c_nxt)
                and (len(cur) + len(nxt)) <= 24
                and gap <= max(18.0 * med_sp, 2.3 * med_intra)
            )
            if merge_detached_top or merge_disjoint_sections:
                cur.extend(nxt)
                i += 1
            else:
                break
        merged.append(cur)
        i += 1

    for new_sidx, grp in enumerate(merged, 1):
        for a in grp:
            a.system_idx = new_sidx


def _parse_local_transposition_from_label(raw_label: str, preset_obj: dict[str, Any] | None) -> str:
    low = f" {raw_label.lower()} "
    key_patterns = [
        (r"\bin\s+(?:bb|b\s*flat|sib|si\s*b|b\b)", "Bb"),
        (r"\bin\s+(?:eb|e\s*flat|mib|es\b)", "Eb"),
        (r"\bin\s+(?:db|des\b)", "Db"),
        (r"\bin\s+(?:ab|as\b)", "Ab"),
        (r"\bin\s+(?:f\b|fa\b)", "F"),
        (r"\bin\s+(?:a\b|la\b)", "A"),
        (r"\bin\s+(?:g\b|sol\b)", "G"),
        (r"\bin\s+(?:d\b|re\b)", "D"),
        (r"\bin\s+(?:e\b|mi\b)", "E"),
        (r"\bin\s+(?:c\b|do\b)", "C"),
    ]
    for pat, tk in key_patterns:
        if re.search(pat, low):
            return tk
    if preset_obj:
        ch = int(preset_obj.get("transpose_chromatic") or 0)
        ch_map = {0: "C", -2: "Bb", -3: "A", -7: "F", 3: "Eb", 2: "D", -5: "G", -4: "Ab", 1: "Db"}
        if ch in ch_map:
            return ch_map[ch]
    return "C"


def _parse_local_players_from_label(canonical: str, raw_label: str) -> list[str]:
    low = raw_label.lower()
    is_violin = canonical.lower() == "violin"
    nums: list[int] = []
    # Match Roman or Arabic seat indices like "I. II.", "1.2", "3,4", "III."
    for tok in re.findall(r"\b(iv|iii|ii|i|[1-6])\b", low):
        rm = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
        n = rm.get(tok) if tok in rm else int(tok)
        if n and n not in nums:
            nums.append(n)
    if not nums:
        for pair in re.findall(r"\b([1-4])\s*[.&,/+-]\s*([1-4])\b", low):
            for s in pair:
                n = int(s)
                if n not in nums:
                    nums.append(n)
    if nums and canonical.lower() not in ("piano", "harp", "celesta", "organ", "timpani", "viola", "cello", "contrabass", "double bass"):
        if is_violin:
            roman = {1: "I", 2: "II", 3: "III", 4: "IV"}
            return [f"Violin {roman.get(n, str(n))}" for n in nums[:4]]
        return [f"{canonical} {n}" for n in nums[:4]]
    return [canonical]


def _canonical_from_preset(preset_obj: dict[str, Any] | None) -> tuple[str, str, bool]:
    """Return (canonical_instrument, default_clef, is_grand_capable) from gm_instruments preset."""
    if not preset_obj:
        return "Staff", "G2", False
    pname = str(preset_obj.get("part_name") or preset_obj.get("label") or "Staff").strip()
    # Strip trailing key/number like "Clarinet in Bb" -> "Clarinet", "Horn in F" -> "Horn"
    base = re.sub(r"\s+in\s+[A-G][b#]?\b.*$", "", pname, flags=re.I).strip()
    base = re.sub(r"\s+[1-4]\b$", "", base).strip() or pname
    low = base.lower()
    if "piano" in low or "klavier" in low:
        return "Piano", "G2", True
    if "harp" in low and "harpsichord" not in low:
        return "Harp", "G2", True
    if "celesta" in low:
        return "Celesta", "G2", True
    if "organ" in low:
        return "Organ", "G2", True
    if "harpsichord" in low:
        return "Harpsichord", "G2", True
    if "contrabass" in low or "double bass" in low:
        return "Double Bass", "F4", False
    if "cello" in low or "violoncello" in low:
        return "Cello", "F4", False
    if "viola" in low:
        return "Viola", "C3", False
    if "violin" in low:
        return "Violin", "G2", False
    if "bassoon" in low and "contra" not in low:
        return "Bassoon", "F4", False
    if "contrabassoon" in low:
        return "Contrabassoon", "F4", False
    if "trombone" in low:
        return "Trombone", "F4", False
    if "tuba" in low:
        return "Tuba", "F4", False
    if "timpani" in low:
        return "Timpani", "F4", False
    clefs = preset_obj.get("clefs") or []
    d_clef = str(clefs[0]) if clefs else "G2"
    return base, d_clef, int(preset_obj.get("staves") or 1) >= 2


def _resplit_keyboard_page_anchors(anchors: list[Any]) -> tuple[list[Any], int, int, list[int]]:
    """For solo keyboard scores:
    1) Drop ONLY false-positive 1-line staves that hug an adjacent 5-line staff (min gap < 5.0*sp,
       typical of long horizontal beams, ottava, or pedal lines).
    2) If a 1-line detection sits at full inter-staff distance (>= 5.0*sp from both neighbors),
       it is almost certainly a REAL 5-line piano staff whose lines were obscured by dense notes:
       PROMOTE it to 5-line (height = 4*sp) instead of deleting it, and record its staff_id so the
       page surfaces ONE clear human-check reminder!
    3) Re-segment staves into clean 2- or 3-staff grand-staff systems by vertical Y-gap.

    Returns (cleaned_anchors, dropped_1line_count, resplit_system_count, promoted_sids).
    """
    from dataclasses import replace

    all_sorted = sorted(anchors, key=lambda a: float(a.y0))
    five_only = [a for a in all_sorted if str(getattr(a, "staff_type", "5-line") or "5-line") != "1-line"]
    if not all_sorted:
        return [], 0, 0, []

    kept_raw: list[tuple[Any, bool]] = []  # (anchor, was_promoted_from_1line)
    dropped_1line = 0
    for a in all_sorted:
        if str(getattr(a, "staff_type", "5-line") or "5-line") != "1-line":
            kept_raw.append((a, False))
            continue
        sp = float(getattr(a, "sp", 10.5) or 10.5)
        # Measure closest vertical gap to any 5-line staff above or below
        gaps_to_5 = []
        for f5 in five_only:
            if float(f5.y1) <= float(a.y0):
                gaps_to_5.append(float(a.y0) - float(f5.y1))
            elif float(f5.y0) >= float(a.y1):
                gaps_to_5.append(float(f5.y0) - float(a.y1))
            else:
                gaps_to_5.append(0.0)
        min_gap = min(gaps_to_5) if gaps_to_5 else 999.0
        if min_gap < max(52.0, 5.2 * sp):
            # Hugging an existing 5-line staff -> beam / ottava / pedal false positive
            dropped_1line += 1
        else:
            # Isolated at full staff spacing -> real piano staff degraded to 1-line; promote to 5-line
            new_y1 = float(a.y0) + 4.0 * sp
            kept_raw.append((replace(a, staff_type="5-line", y1=new_y1), True))

    if len(kept_raw) <= 1:
        cleaned = [replace(a, staff_id=i + 1, system_idx=1) for i, (a, _) in enumerate(kept_raw)]
        prom = [i + 1 for i, (_, pr) in enumerate(kept_raw) if pr]
        return cleaned, dropped_1line, 0, prom

    # Compute inter-staff vertical gaps
    gaps = [float(kept_raw[i + 1][0].y0) - float(kept_raw[i][0].y1) for i in range(len(kept_raw) - 1)]
    sorted_gaps = sorted(g for g in gaps if g > 0)
    if len(sorted_gaps) >= 3:
        best_thr = None
        best_jump = 0.0
        for j in range(len(sorted_gaps) - 1):
            jump = sorted_gaps[j + 1] - sorted_gaps[j]
            if jump > best_jump and sorted_gaps[j + 1] >= sorted_gaps[0] * 1.25:
                best_jump = jump
                best_thr = 0.5 * (sorted_gaps[j] + sorted_gaps[j + 1])
        if best_thr is None or best_jump < 12.0:
            med_sp = sorted(float(getattr(a, "sp", 10.0) or 10.0) for a, _ in kept_raw)[len(kept_raw) // 2]
            best_thr = sorted_gaps[0] + max(25.0, 2.5 * med_sp)
    else:
        med_sp = sorted(float(getattr(a, "sp", 10.0) or 10.0) for a, _ in kept_raw)[len(kept_raw) // 2]
        best_thr = max(140.0, 14.0 * med_sp)

    groups: list[list[tuple[Any, bool]]] = [[kept_raw[0]]]
    for i in range(len(kept_raw) - 1):
        if gaps[i] > best_thr:
            groups.append([kept_raw[i + 1]])
        else:
            groups[-1].append(kept_raw[i + 1])

    # Safety pass: split any oversized cluster (>= 4 staves) at its largest internal gap
    resplit_cnt = 0
    final_groups: list[list[tuple[Any, bool]]] = []
    queue = list(groups)
    while queue:
        grp = queue.pop(0)
        if len(grp) >= 4:
            cand_splits = []
            for k in range(1, len(grp)):
                g_val = float(grp[k][0].y0) - float(grp[k - 1][0].y1)
                orphan_pen = 1 if (k == 1 or len(grp) - k == 1) else 0
                cand_splits.append((orphan_pen, -g_val, k))
            cand_splits.sort()
            split_k = cand_splits[0][2]
            queue.insert(0, grp[split_k:])
            queue.insert(0, grp[:split_k])
            resplit_cnt += 1
        else:
            final_groups.append(grp)

    cleaned: list[Any] = []
    promoted_sids: list[int] = []
    sid = 1
    for s_idx, grp in enumerate(final_groups, start=1):
        for a, was_prom in grp:
            cleaned.append(replace(a, staff_id=sid, system_idx=s_idx))
            if was_prom:
                promoted_sids.append(sid)
            sid += 1
    return cleaned, dropped_1line, resplit_cnt, promoted_sids


def populate_local_only_roster(
    pdf_path: Path,
    out_dir: Path,
    pages_spec: str,
    page_nos: list[int],
    page_geom: dict[int, dict[str, Any]],
    t_start: float,
    local_geom_sec: float,
    usage_acc: dict[str, int],
    emit_cb: Any = None,
    enable_band_extension: bool = False,
    enable_contemporary_extension: bool = False,
) -> dict[str, Any]:
    """Build a complete Step-3/Step-4-ready step2_roster.json using pure-local OpenCV + RapidOCR (0 API calls)."""
    from app.gm_instruments import INSTRUMENT_PRESETS
    from app.instrument_detector import match_instrument_text

    preset_by_key = {p["key"]: p for p in INSTRUMENT_PRESETS}
    music_pnos = [pno for pno in page_nos if not page_geom[pno]["excluded"]]

    # 1. Per-page left-margin OCR & per-system staff matching
    page_ocr_hits: dict[int, dict[int, dict[str, Any]]] = {}  # pno -> staff_id -> parsed info
    all_systems_info: list[tuple[int, int, list[StaffAnchor], int]] = []  # (pno, sys_idx, anchors, ocr_matched_count)

    for idx_m, pno in enumerate(music_pnos, 1):
        g = page_geom[pno]
        anchors: list[StaffAnchor] = list(g["anchors"] or [])
        if not anchors:
            continue
        if callable(emit_cb):
            emit_cb(f"纯本地 OCR 识别左边距乐器名：{idx_m}/{len(music_pnos)} 页（第 {pno} 页）...", idx_m, len(music_pnos))
        ref_x0_val = float((g.get("meta") or {}).get("ref_x0") or 0.0)
        min_x0 = int(round(ref_x0_val)) if ref_x0_val >= 40.0 else int(min(float(a.x0) for a in anchors))
        ocr_boxes = _ocr_left_margin_boxes(
            Path(g["png_path"]),
            max(80, min_x0 + 22),
            include_vertical_90=enable_band_extension,
        )
        if enable_band_extension:
            _reconcile_band_page_systems(anchors, ocr_boxes)

        # Group anchors by system_idx
        by_sys: dict[int, list[StaffAnchor]] = {}
        for a in anchors:
            by_sys.setdefault(int(a.system_idx), []).append(a)
        for s_idx in sorted(by_sys):
            sys_ancs = sorted(by_sys[s_idx], key=lambda x: float(x.y0))
            sys_y0 = float(sys_ancs[0].y0) - 3.5 * float(sys_ancs[0].sp or 10.0)
            sys_y1 = float(sys_ancs[-1].y1) + 3.5 * float(sys_ancs[-1].sp or 10.0)
            sys_boxes = [b for b in ocr_boxes if sys_y0 <= b[2] <= sys_y1]

            hits_for_page = page_ocr_hits.setdefault(pno, {})
            matched_cnt = 0
            grand_claimed: set[int] = set()
            tab_pair_by_s1: dict[int, int] = {}
            tab_pair_claimed: set[int] = set()

            # Band extension: identify natural (5-line + TAB) pairs first so vertical midpoint labels
            # like 'Guitar' / 'Bass' bind cleanly to BOTH staves of the pair!
            if enable_band_extension:
                k_i = 0
                while k_i < len(sys_ancs) - 1:
                    a1, a2 = sys_ancs[k_i], sys_ancs[k_i + 1]
                    if str(a1.staff_type or "5-line") == "5-line" and str(a2.staff_type or "5-line") == "tab":
                        s1, s2 = int(a1.staff_id), int(a2.staff_id)
                        tab_pair_by_s1[s1] = s2
                        tab_pair_claimed.update((s1, s2))
                        k_i += 2
                    else:
                        k_i += 1

                # Collect OCR boxes for each (5-line + TAB) pair
                pair_texts: dict[tuple[int, int], list[str]] = {}
                remaining_sys_boxes: list[tuple[str, float, float, float]] = []
                for box in sys_boxes:
                    txt, _cx, cy, _conf = box
                    best_tp: tuple[int, int] | None = None
                    best_tp_d = 1e9
                    for s1, s2 in tab_pair_by_s1.items():
                        a1 = next(x for x in sys_ancs if int(x.staff_id) == s1)
                        a2 = next(x for x in sys_ancs if int(x.staff_id) == s2)
                        pad_p = max(14.0, float(a1.sp or 10.0) * 1.6)
                        if (float(a1.y0) - pad_p) <= cy <= (float(a2.y1) + pad_p):
                            d_p = abs(cy - 0.5 * (float(a1.y0) + float(a2.y1)))
                            if d_p < best_tp_d:
                                best_tp_d = d_p
                                best_tp = (s1, s2)
                    if best_tp is not None:
                        pair_texts.setdefault(best_tp, []).append(txt)
                    else:
                        remaining_sys_boxes.append(box)

                for s1, s2 in tab_pair_by_s1.items():
                    a2 = next(x for x in sys_ancs if int(x.staff_id) == s2)
                    raw = " ".join(pair_texts.get((s1, s2)) or []).strip()
                    bm = _match_band_instrument_label(raw, is_tab_pair=True) if raw else None
                    if bm is not None:
                        can = bm["canonical"]
                        pls = list(bm["players"])
                        tk = bm["tk"]
                        upper_clef = bm["clef"]
                        conf_v = 0.92
                    else:
                        n_ln = int(getattr(a2, "staff_lines", 6) or 6)
                        if n_ln in (4, 5):
                            can, pls, tk, upper_clef = "Electric Bass", ["Electric Bass"], "C", "F4"
                        else:
                            can, pls, tk, upper_clef = "Electric Guitar", ["Electric Guitar"], "C", "G2"
                        conf_v = 0.72
                    grp = f"TAB_{pno}_{s_idx}_{s1}"
                    hits_for_page[s1] = {
                        "raw_label": raw,
                        "canonical": can,
                        "players": list(pls),
                        "tk": tk,
                        "clef": upper_clef,
                        "grand_group": grp,
                        "staff_type_override": "5-line",
                        "conf": conf_v,
                    }
                    hits_for_page[s2] = {
                        "raw_label": raw,
                        "canonical": can,
                        "players": list(pls),
                        "tk": tk,
                        "clef": "TAB",
                        "grand_group": grp,
                        "staff_type_override": "tab",
                        "conf": conf_v,
                    }
                    grand_claimed.update((s1, s2))
                    matched_cnt += 2
                sys_boxes = remaining_sys_boxes

            # Assign each remaining OCR box to nearest staff (or midpoint between adjacent staves for grand staff)
            unpaired_ancs = [a for a in sys_ancs if int(a.staff_id) not in tab_pair_claimed]
            texts_by_sid: dict[int, list[str]] = {int(a.staff_id): [] for a in sys_ancs}
            grand_mid_hits: dict[tuple[int, int], list[str]] = {}
            for txt, _cx, cy, _conf in sys_boxes:
                # Check midpoint between adjacent non-TAB-paired staves first for 2-staff keyboard/harp labels
                best_pair: tuple[int, int] | None = None
                best_pair_dist = 1e9
                for k in range(len(unpaired_ancs) - 1):
                    a1, a2 = unpaired_ancs[k], unpaired_ancs[k + 1]
                    mid_y = 0.5 * (float(a1.y1) + float(a2.y0))
                    gap = float(a2.y0) - float(a1.y1)
                    d_mid = abs(cy - mid_y)
                    if gap > 0 and d_mid < min(gap * 0.45, max(26.0, float(a1.sp or 10.0) * 2.4)):
                        if d_mid < best_pair_dist:
                            best_pair_dist = d_mid
                            best_pair = (int(a1.staff_id), int(a2.staff_id))

                best_sid: int | None = None
                best_d = 1e9
                for a in unpaired_ancs:
                    acy = 0.5 * (float(a.y0) + float(a.y1))
                    d = abs(cy - acy)
                    if d < best_d:
                        best_d = d
                        best_sid = int(a.staff_id)

                if best_pair is not None and best_pair_dist < best_d * 0.75:
                    grand_mid_hits.setdefault(best_pair, []).append(txt)
                elif best_sid is not None and best_d <= max(42.0, float(sys_ancs[0].sp or 10.0) * 4.5):
                    texts_by_sid[best_sid].append(txt)

            # First process grand-staff midpoint hits (e.g. Piano / Harp / Keyboard centered between 2 staves)
            for (s1, s2), tlist in grand_mid_hits.items():
                raw = " ".join(tlist).strip()
                if enable_band_extension:
                    bm_g = _match_band_instrument_label(raw, is_tab_pair=False)
                    if bm_g is not None and bm_g.get("is_grand_cap"):
                        grp = f"G{pno}_{s_idx}_{s1}"
                        can_g = bm_g["canonical"]
                        pls_g = list(bm_g["players"])
                        hits_for_page[s1] = {
                            "raw_label": raw,
                            "canonical": can_g,
                            "players": list(pls_g),
                            "tk": "C",
                            "clef": "G2",
                            "grand_group": grp,
                            "conf": 0.92,
                        }
                        hits_for_page[s2] = {
                            "raw_label": raw,
                            "canonical": can_g,
                            "players": list(pls_g),
                            "tk": "C",
                            "clef": "F4",
                            "grand_group": grp,
                            "conf": 0.92,
                        }
                        grand_claimed.update((s1, s2))
                        matched_cnt += 2
                        continue
                pkey, conf, _ = match_instrument_text(raw, staves=2, clefs=["G2", "F4"])
                if not pkey:
                    pkey, conf, _ = match_instrument_text(raw, staves=1, clefs=["G2"])
                if pkey and conf >= 0.68:
                    p_obj = preset_by_key.get(pkey)
                    can, d_clef, is_grand_cap = _canonical_from_preset(p_obj)
                    if is_grand_cap or int((p_obj or {}).get("staves") or 1) >= 2:
                        grp = f"G{pno}_{s_idx}_{s1}"
                        hits_for_page[s1] = {
                            "raw_label": raw,
                            "canonical": can,
                            "players": [can],
                            "tk": "C",
                            "clef": "G2",
                            "grand_group": grp,
                            "conf": conf,
                        }
                        hits_for_page[s2] = {
                            "raw_label": raw,
                            "canonical": can,
                            "players": [can],
                            "tk": "C",
                            "clef": "F4",
                            "grand_group": grp,
                            "conf": conf,
                        }
                        grand_claimed.update((s1, s2))
                        matched_cnt += 2

            for idx_in_sys, a in enumerate(sys_ancs):
                sid = int(a.staff_id)
                if sid in grand_claimed:
                    continue
                raw = " ".join(texts_by_sid.get(sid) or []).strip()
                if enable_band_extension and str(a.staff_type or "5-line") == "tab":
                    bm_t = _match_band_instrument_label(raw, is_tab_pair=True) if raw else None
                    n_ln = int(getattr(a, "staff_lines", 6) or 6)
                    can = bm_t["canonical"] if bm_t else ("Electric Bass" if n_ln in (4, 5) else "Electric Guitar")
                    pls = list(bm_t["players"]) if bm_t else [can]
                    hits_for_page[sid] = {
                        "raw_label": raw,
                        "canonical": can,
                        "players": pls,
                        "tk": "C",
                        "clef": "TAB",
                        "grand_group": None,
                        "staff_type_override": "tab",
                        "conf": 0.85 if bm_t else 0.70,
                    }
                    matched_cnt += 1
                    continue
                if str(a.staff_type or "5-line") == "1-line":
                    clean_raw = "" if (not raw or re.fullmatch(r"[\d\W]+", raw)) else raw
                    hits_for_page[sid] = {
                        "raw_label": clean_raw,
                        "canonical": "Percussion",
                        "players": [clean_raw[:32] or "Percussion"],
                        "tk": "C",
                        "clef": "perc",
                        "grand_group": None,
                        "conf": 0.85,
                    }
                    matched_cnt += 1
                    continue
                if not raw:
                    continue
                if enable_band_extension:
                    bm = _match_band_instrument_label(
                        raw,
                        is_tab_pair=False,
                        is_top_staff=(idx_in_sys == 0),
                        is_bottom_staff=(idx_in_sys == len(sys_ancs) - 1),
                    )
                    if bm is not None:
                        hits_for_page[sid] = {
                            "raw_label": raw,
                            "canonical": bm["canonical"],
                            "players": list(bm["players"]),
                            "tk": bm["tk"],
                            "clef": bm["clef"],
                            "grand_group": None,
                            "staff_type_override": bm.get("staff_type"),
                            "conf": 0.92,
                        }
                        matched_cnt += 1
                        continue
                pkey, conf, _ = match_instrument_text(raw, staves=1, clefs=["G2", "F4", "C3", "C4"])
                if pkey and conf >= 0.65:
                    p_obj = preset_by_key.get(pkey)
                    can, d_clef, _ = _canonical_from_preset(p_obj)
                    tk = _parse_local_transposition_from_label(raw, p_obj)
                    pls = _parse_local_players_from_label(can, raw)
                    hits_for_page[sid] = {
                        "raw_label": raw,
                        "canonical": can,
                        "players": pls,
                        "tk": tk,
                        "clef": d_clef,
                        "grand_group": None,
                        "conf": conf,
                    }
                    matched_cnt += 1
                else:
                    hits_for_page[sid] = {
                        "raw_label": raw,
                        "canonical": "",
                        "players": [],
                        "tk": "C",
                        "clef": "G2",
                        "grand_group": None,
                        "conf": 0.0,
                    }

            # Band extension: disambiguate repeated unnumbered Band instruments inside the same system
            # (e.g., two separate Bass 5-line+TAB pairs -> Electric Bass 1, Electric Bass 2)
            if enable_band_extension:
                units: list[list[int]] = []
                seen_u: set[int] = set()
                for a in sys_ancs:
                    sid = int(a.staff_id)
                    if sid in seen_u:
                        continue
                    if sid in tab_pair_by_s1:
                        s2 = tab_pair_by_s1[sid]
                        units.append([sid, s2])
                        seen_u.update((sid, s2))
                    else:
                        h_u = hits_for_page.get(sid) or {}
                        grp_u = h_u.get("grand_group")
                        if grp_u:
                            members_u = [
                                int(x.staff_id) for x in sys_ancs
                                if (hits_for_page.get(int(x.staff_id)) or {}).get("grand_group") == grp_u
                            ]
                            units.append(members_u)
                            seen_u.update(members_u)
                        else:
                            units.append([sid])
                            seen_u.add(sid)

                canon_units: dict[str, list[list[int]]] = {}
                for u_sids in units:
                    h0 = hits_for_page.get(u_sids[0]) or {}
                    c0 = str(h0.get("canonical") or "")
                    if c0:
                        canon_units.setdefault(c0, []).append(u_sids)

                for c0, u_list in canon_units.items():
                    if len(u_list) < 2:
                        continue
                    # Normalize repeated same-instrument units inside a single system to clean 1..N sequentially
                    # whenever any unit is unnumbered, duplicated, or has an OCR gap (e.g. Guitar 1 + Guitar 3 -> 1, 2)
                    expected_sigs = [(f"{c0} {i}",) for i in range(1, len(u_list) + 1)]
                    seat_sigs = [tuple(hits_for_page.get(u[0], {}).get("players") or []) for u in u_list]
                    if seat_sigs != expected_sigs:
                        for idx_u, u_sids in enumerate(u_list, 1):
                            numbered = f"{c0} {idx_u}"
                            for usid in u_sids:
                                if usid in hits_for_page:
                                    hits_for_page[usid]["players"] = [numbered]

            all_systems_info.append((pno, s_idx, sys_ancs, matched_cnt))

    # 2. Detect solo grand-staff piano / keyboard pattern conservatively & safely:
    #    - Never trigger if ANY non-keyboard instrument (including percussion!) was matched by OCR.
    #    - Require >= 60% of systems to be 2-staff (so 3-staff Violin+Piano / Voice+Piano sonatas are NOT
    #      mis-classified as solo piano!) OR explicit keyboard OCR match ('Piano'/'Harp'/'Organ'/'Celesta').
    five_line_sys_counts = [
        sum(1 for a in x[2] if str(a.staff_type or "5-line") != "1-line")
        for x in all_systems_info
        if x[2]
    ]
    recognized_canonicals = {
        h["canonical"]
        for p_hits in page_ocr_hits.values()
        for h in p_hits.values()
        if h.get("canonical")
    }
    kb_set = {"piano", "harp", "celesta", "organ", "harpsichord"}
    non_kb_canonicals = {c for c in recognized_canonicals if c.lower() not in kb_set}
    has_explicit_kb_ocr = any(c.lower() in kb_set for c in recognized_canonicals)
    solo_23_cnt = sum(1 for c in five_line_sys_counts if c in (2, 3))
    solo_2_cnt = sum(1 for c in five_line_sys_counts if c == 2)
    solo_23_ratio = solo_23_cnt / max(1, len(five_line_sys_counts))
    solo_2_ratio = solo_2_cnt / max(1, len(five_line_sys_counts))
    is_solo_keyboard = (
        bool(five_line_sys_counts)
        and not non_kb_canonicals
        and solo_23_ratio >= 0.70
        and (solo_2_ratio >= 0.60 or has_explicit_kb_ocr)
    )

    # For solo keyboard scores, drop ONLY close-hugging 1-line noise and promote isolated 1-line staves back to 5-line!
    dropped_fp_by_page: dict[int, int] = {}
    promoted_by_page: dict[int, list[int]] = {}
    if is_solo_keyboard:
        from app.score_roster import render_numbered_page_and_strip

        prep_dir = out_dir / "pages_numbered"
        for pno in music_pnos:
            g = page_geom[pno]
            old_ancs = list(g["anchors"] or [])
            if not old_ancs:
                continue
            new_ancs, dropped_1l, resplit_n, prom_sids = _resplit_keyboard_page_anchors(old_ancs)
            dropped_fp_by_page[pno] = dropped_1l
            if prom_sids:
                promoted_by_page[pno] = prom_sids
            changed = (dropped_1l > 0) or (resplit_n > 0) or bool(prom_sids) or (
                [(a.staff_id, a.system_idx) for a in old_ancs] != [(a.staff_id, a.system_idx) for a in new_ancs]
            )
            if changed:
                g["anchors"] = new_ancs
                try:
                    full_img, strip_img = render_numbered_page_and_strip(
                        Path(g["png_path"]), new_ancs, g["meta"], prep_dir, pno
                    )
                    g["full_img"] = full_img
                    g["strip_img"] = strip_img
                except Exception:
                    pass

    # Recompute clean system counts after keyboard cleanup
    clean_sys_counts: list[int] = []
    for pno in music_pnos:
        by_s: dict[int, list[Any]] = {}
        for a in (page_geom[pno]["anchors"] or []):
            by_s.setdefault(int(a.system_idx), []).append(a)
        for s_ancs in by_s.values():
            clean_sys_counts.append(len(s_ancs))
    max_staves_per_sys = max(clean_sys_counts) if clean_sys_counts else 0
    median_staves_per_sys = sorted(clean_sys_counts)[len(clean_sys_counts) // 2] if clean_sys_counts else 0

    # 3. Pick master template system (prefer fullest system with most OCR hits)
    master_slots: list[dict[str, Any]] = []
    if is_solo_keyboard:
        kb_name = next((c for c in recognized_canonicals if c.lower() != "percussion"), "Piano")
        for idx_k in range(max(2, min(3, max_staves_per_sys))):
            master_slots.append({
                "canonical": kb_name,
                "players": [kb_name],
                "tk": "C",
                "clef": "G2" if idx_k == 0 else "F4",
                "grand_slot": True,
                "staff_type": "5-line",
            })
    elif all_systems_info:
        best_sys = max(all_systems_info, key=lambda t: (len(t[2]), t[3], -t[0], -t[1]))
        b_pno, _b_sidx, b_ancs, _ = best_sys
        b_hits = page_ocr_hits.get(b_pno) or {}
        used_player_counts: Counter[str] = Counter()
        for idx_s, a in enumerate(b_ancs):
            sid = int(a.staff_id)
            h = b_hits.get(sid) or {}
            if h.get("canonical"):
                can = h["canonical"]
                pls = list(h["players"])
                tk = h["tk"]
                clef = h["clef"]
                grand_slot = bool(h.get("grand_group"))
            elif str(a.staff_type or "5-line") == "1-line":
                can = "Percussion"
                used_player_counts[can] += 1
                pls = [f"Percussion {used_player_counts[can]}" if used_player_counts[can] > 1 else "Percussion"]
                tk = "C"
                clef = "perc"
                grand_slot = False
            else:
                can = f"Instrument {idx_s + 1}"
                pls = [can]
                tk = "C"
                clef = "F4" if (len(b_ancs) >= 4 and idx_s >= len(b_ancs) - 2) else "G2"
                grand_slot = False
            master_slots.append({
                "canonical": can,
                "players": pls,
                "tk": tk,
                "clef": clef,
                "grand_slot": grand_slot,
                "staff_type": str(h.get("staff_type_override") or a.staff_type or "5-line"),
                "staff_lines": int(getattr(a, "staff_lines", 5) or 5),
            })

    # 4. Build resolved_staves & systems[] for every page
    pages_out: list[dict[str, Any]] = []
    for pno in page_nos:
        g = page_geom[pno]
        if g["excluded"]:
            pages_out.append({
                "page_no": pno,
                "excluded": True,
                "is_music_page": False,
                "page_category": str(g["page_category"]),
                "exclude_reason": str(g["exclude_reason"]),
                "printed_page_number": None,
                "systems": [],
                "needs_human_check": False,
                "user_verified": False,
                "conflict_issues": [],
                "conflict_reasons": [],
                "warnings": [],
                "arbitration": {
                    "local_initial_count": 0,
                    "ai_actual_staff_count": 0,
                    "rescued_missed": 0,
                    "dropped_false_positive": 0,
                },
                "raw_image": str(g["png_path"]),
                "numbered_image": str(g["full_img"]),
                "left_strip_image": str(g["strip_img"]),
                "geom_meta": dict(g["meta"]),
                "local_anchors": [],
                "resolved_staves": [],
            })
            continue

        anchors = list(g["anchors"] or [])
        by_sys: dict[int, list[StaffAnchor]] = {}
        for a in anchors:
            by_sys.setdefault(int(a.system_idx), []).append(a)

        p_hits = page_ocr_hits.get(pno) or {}
        resolved_staves: list[dict[str, Any]] = []
        systems_out: list[dict[str, Any]] = []
        page_warnings: list[str] = []
        needs_check = False

        for s_idx in sorted(by_sys):
            sys_ancs = sorted(by_sys[s_idx], key=lambda x: float(x.y0))
            systems_out.append({
                "system_idx": s_idx,
                "measure_count": None,
                "time_signatures": [],
                "concert_key_fifths": [],
                "tempos": [],
                "rehearsal_marks": [],
                "special_barlines": [],
            })

            # Align sys_ancs to master_slots (high-signal warnings only: at most 1 concise warning per anomalous page!)
            n_cur = len(sys_ancs)
            n_mst = len(master_slots)
            slot_assign: list[int | None] = [None] * n_cur
            if is_solo_keyboard:
                for i in range(n_cur):
                    slot_assign[i] = min(i, max(0, n_mst - 1))
                # Only flag truly anomalous keyboard systems (lone 1-staff or still >=4 staves after split)
                if n_cur not in (2, 3):
                    needs_check = True
                    if not page_warnings:
                        page_warnings.append(
                            f"第 {s_idx} 谱组检出 {n_cur} 行（常规大谱表为 2～3 行），建议点「查看整页」核对是否漏行或误并"
                        )
            elif n_cur == n_mst and n_mst > 0:
                slot_assign = list(range(n_cur))
            elif n_mst > 0:
                # First match staves with OCR canonical hits monotonically
                last_slot = -1
                ocr_matched_in_sys = 0
                for i, a in enumerate(sys_ancs):
                    h = p_hits.get(int(a.staff_id)) or {}
                    can = str(h.get("canonical") or "").lower()
                    if not can:
                        continue
                    for ms_i in range(last_slot + 1, n_mst):
                        if str(master_slots[ms_i]["canonical"]).lower() == can:
                            slot_assign[i] = ms_i
                            last_slot = ms_i
                            ocr_matched_in_sys += 1
                            break
                # Fill unassigned slots proportionally between matched anchors
                for i in range(n_cur):
                    if slot_assign[i] is not None:
                        continue
                    prev_s = max([slot_assign[j] for j in range(i) if slot_assign[j] is not None], default=-1)
                    next_s = min([slot_assign[j] for j in range(i + 1, n_cur) if slot_assign[j] is not None], default=n_mst)
                    cand = min(next_s - 1, max(prev_s + 1, int(round(i * (n_mst - 1) / max(1, n_cur - 1)))))
                    if 0 <= cand < n_mst:
                        slot_assign[i] = cand

                # High-signal only: flag outlier merged systems OR dynamically shrunk orchestral pages with low OCR coverage
                is_merged_outlier = (median_staves_per_sys >= 2 and n_cur > int(round(median_staves_per_sys * 1.5)) and n_cur >= median_staves_per_sys + 2)
                is_low_ocr_dynamic = (n_mst >= 6 and n_cur < n_mst and ocr_matched_in_sys < max(1, int(n_cur * 0.4)))
                if (is_merged_outlier or is_low_ocr_dynamic) and not page_warnings:
                    needs_check = True
                    if is_merged_outlier:
                        page_warnings.append(
                            f"第 {s_idx} 谱组检出 {n_cur} 行（高于常规 {median_staves_per_sys} 行），建议核对是否存在相邻谱组误并"
                        )
                    else:
                        page_warnings.append(
                            f"本页存在动态省略谱行（第 {s_idx} 谱组 {n_cur}/{n_mst} 行且左缘无完整乐器名），如需精确归属可点「查看整页」核对"
                        )

            grand_counter = 0
            active_grand_group: str | None = None
            for i, a in enumerate(sys_ancs):
                sid = int(a.staff_id)
                h = p_hits.get(sid) or {}
                ms_i = slot_assign[i]
                ms = master_slots[ms_i] if (ms_i is not None and 0 <= ms_i < len(master_slots)) else None

                if is_solo_keyboard:
                    can = ms["canonical"] if ms else "Piano"
                    pls = [can]
                    tk = "C"
                    clef = "G2" if i == 0 else "F4"
                    grp = f"G{pno}_{s_idx}_1"
                    raw_lbl = str(h.get("raw_label") or (can if i == 0 else ""))
                elif h.get("canonical"):
                    can = h["canonical"]
                    pls = list(h["players"])
                    tk = h["tk"]
                    clef = h["clef"]
                    grp = h.get("grand_group")
                    raw_lbl = str(h.get("raw_label") or "")
                elif ms is not None:
                    can = ms["canonical"]
                    pls = list(ms["players"])
                    tk = ms["tk"]
                    clef = ms["clef"]
                    if ms.get("grand_slot"):
                        if active_grand_group is None:
                            grand_counter += 1
                            active_grand_group = f"G{pno}_{s_idx}_{grand_counter}"
                        grp = active_grand_group
                    else:
                        active_grand_group = None
                        grp = None
                    raw_lbl = str(h.get("raw_label") or "")
                else:
                    can = f"Instrument {i + 1}"
                    pls = [can]
                    tk = "C"
                    clef = "perc" if str(a.staff_type or "5-line") == "1-line" else "G2"
                    grp = None
                    raw_lbl = str(h.get("raw_label") or "")

                resolved_st_type = str(
                    h.get("staff_type_override")
                    or (ms.get("staff_type") if (ms is not None and not h.get("canonical")) else None)
                    or a.staff_type
                    or "5-line"
                )
                resolved_staves.append({
                    **asdict(a),
                    "staff_type": resolved_st_type,
                    "status": "ok",
                    "raw_label": raw_lbl,
                    "label_missing_or_clipped": not bool(raw_lbl),
                    "canonical_instrument": can,
                    "transposition_key": tk,
                    "ai_transposition_key": tk,
                    "players": pls,
                    "grand_staff_group": grp,
                    "clef": clef,
                    "key_fifths": 0,
                    "all_rest": False,
                    "divisi_note": "",
                    "inline_changes": [],
                    "key_fifths_prior_weight": "low",
                    "transposition_prior_weight": "low",
                    "track_ids": [],
                })

        if promoted_by_page.get(pno) and not page_warnings:
            needs_check = True
            sids_str = "、".join(f"#{s}" for s in promoted_by_page[pno])
            page_warnings.append(
                f"本页 {sids_str} 行原始仅检出单线，已按大谱表间距自动补回为五线谱，建议点「查看整页」确认行位是否准确"
            )

        pages_out.append({
            "page_no": pno,
            "excluded": False,
            "is_music_page": True,
            "page_category": str(g["page_category"]),
            "exclude_reason": "",
            "printed_page_number": None,
            "footer_or_header_text": "",
            "systems": systems_out,
            "needs_human_check": needs_check,
            "user_verified": False,
            "waived_warning_kinds": [],
            "conflict_issues": [],
            "conflict_reasons": list(page_warnings),
            "warnings": page_warnings,
            "unverified_missed_staves": [],
            "arbitration": {
                "local_initial_count": len(anchors) + int(dropped_fp_by_page.get(pno, 0)),
                "ai_actual_staff_count": len(anchors),
                "rescued_missed": 0,
                "dropped_false_positive": int(dropped_fp_by_page.get(pno, 0)),
            },
            "raw_image": str(g["png_path"]),
            "numbered_image": str(g["full_img"]),
            "left_strip_image": str(g["strip_img"]),
            "geom_meta": dict(g["meta"]),
            "local_anchors": [asdict(a) for a in anchors],
            "resolved_staves": resolved_staves,
        })

    roster: dict[str, Any] = {
        "revision": 1,
        "pdf_path": str(pdf_path),
        "pages_spec": pages_spec,
        "run_mode": "local_only",
        "band_extension": bool(enable_band_extension),
        "contemporary_extension": bool(enable_contemporary_extension),
        "active_music_pages": [p["page_no"] for p in pages_out if not p.get("excluded")],
        "excluded_pages": [],
        "metadata": {
            "title": pdf_path.stem,
            "movement": None,
            "subtitle": None,
            "composer_visible": None,
            "copyright_visible": None,
            "score_mode": "transposing",
            "uses_key_signatures": True,
            "score_mode_evidence": (
                "纯本地模式 + Band 乐谱扩展（OpenCV 多线 TAB/五线谱定行 + 90° 竖排/横排 RapidOCR 识别，0 API 调用）"
                if enable_band_extension
                else "纯本地模式（OpenCV 谱表定行 + RapidOCR 左边距识别，0 API 调用）"
            ),
        },
        "tracks": [],
        "pages": pages_out,
        "metrics": {
            "vision_model": "local-only",
            "elapsed_sec": round(time.time() - t_start, 2),
            "local_geom_sec": local_geom_sec,
            "api_calls": 0,
            "usage": usage_acc,
        },
        "correction_history": [],
    }
    from app.score_roster import _redraw_numbered_from_resolved, recompute_roster_global
    roster = recompute_roster_global(roster, out_dir=out_dir)
    for p_rec in roster.get("pages") or []:
        if not p_rec.get("excluded"):
            try:
                _redraw_numbered_from_resolved(
                    p_rec, out_dir, score_mode="transposing", uses_key_signatures=True, include_labels=True
                )
            except Exception:
                pass
    return roster


def rescan_single_page_local(
    roster: dict[str, Any],
    out_dir: Path,
    page_no: int,
) -> dict[str, Any]:
    """Pure-local offline rescan/realignment for ONE page using its current exact #1..#M resolved_staves (0 API calls).
    Runs automatically when external API is disabled so offline users can add/delete staves and re-align cleanly!"""
    from app.gm_instruments import INSTRUMENT_PRESETS
    from app.instrument_detector import match_instrument_text
    from app.score_roster import (
        StaffAnchor,
        _redraw_numbered_from_resolved,
        extract_conflict_summary,
        recompute_roster_global,
    )

    pages = sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no", 0)))
    by_pno = {int(p["page_no"]): p for p in pages}
    p_rec = by_pno.get(int(page_no))
    if not p_rec:
        raise ValueError(f"找不到第 {page_no} 页数据")

    cur_staves = [s for s in (p_rec.get("resolved_staves") or []) if s.get("status") not in ("false_positive",)]
    if not cur_staves:
        raise ValueError(f"第 {page_no} 页当前有 0 行谱表，请先用「＋ 点图补一行」标出谱行再重排")

    meta = roster.get("metadata") or {}
    score_mode = str(meta.get("score_mode") or "transposing")
    uses_ks = bool(meta.get("uses_key_signatures", True))
    gmeta = p_rec.get("geom_meta") or {}

    # Preserve exact user-calibrated anchors (sorted top-to-bottom)
    cur_staves.sort(key=lambda s: float(s.get("y0") if s.get("y0") is not None else (s.get("approx_y") or 0.0)))
    anchors: list[StaffAnchor] = [
        StaffAnchor(
            staff_id=idx + 1,
            system_idx=int(s.get("system_idx", 1)),
            y0=float(s["y0"]) if s.get("y0") is not None else float(s.get("approx_y") or 0.0),
            y1=float(s["y1"]) if s.get("y1") is not None else float(s.get("approx_y") or 0.0) + 40.0,
            x0=float(s.get("x0") or gmeta.get("ref_x0") or 100.0),
            x1=float(s.get("x1") or gmeta.get("ref_x1") or 1200.0),
            sp=float(s.get("sp") or gmeta.get("med_sp") or 10.5),
            staff_type=str(s.get("staff_type") or "5-line"),
            source=str(s.get("source") or "user"),
            staff_lines=int(s.get("staff_lines") or (1 if str(s.get("staff_type") or "") == "1-line" else 5)),
        )
        for idx, s in enumerate(cur_staves)
    ]

    # Detect whether this score is solo keyboard from existing tracks
    existing_tracks = roster.get("tracks") or []
    kb_set = {"piano", "harp", "celesta", "organ", "harpsichord"}
    is_solo_kb = (
        len(existing_tracks) == 1
        and str(existing_tracks[0].get("name") or "").strip().lower() in kb_set
    )

    if is_solo_kb:
        # Re-segment user's exact anchors cleanly by Y-gap WITHOUT deleting any user-added staff!
        kb_name = str(existing_tracks[0].get("name") or "Piano")
        gaps = [float(anchors[i + 1].y0) - float(anchors[i].y1) for i in range(len(anchors) - 1)]
        sorted_g = sorted(g for g in gaps if g > 0)
        if len(sorted_g) >= 3:
            best_thr, best_jump = None, 0.0
            for j in range(len(sorted_g) - 1):
                jmp = sorted_g[j + 1] - sorted_g[j]
                if jmp > best_jump and sorted_g[j + 1] >= sorted_g[0] * 1.25:
                    best_jump = jmp
                    best_thr = 0.5 * (sorted_g[j] + sorted_g[j + 1])
            thr = best_thr if (best_thr is not None and best_jump >= 12.0) else (sorted_g[0] + 30.0)
        else:
            thr = 150.0
        sys_groups: list[list[int]] = [[0]]
        for i in range(len(anchors) - 1):
            if gaps[i] > thr:
                sys_groups.append([i + 1])
            else:
                sys_groups[-1].append(i + 1)
        # Split any >=4 cluster at largest internal gap
        final_groups: list[list[int]] = []
        q = list(sys_groups)
        while q:
            grp = q.pop(0)
            if len(grp) >= 4:
                cands = []
                for k in range(1, len(grp)):
                    gv = float(anchors[grp[k]].y0) - float(anchors[grp[k - 1]].y1)
                    pen = 1 if (k == 1 or len(grp) - k == 1) else 0
                    cands.append((pen, -gv, k))
                cands.sort()
                sk = cands[0][2]
                q.insert(0, grp[sk:])
                q.insert(0, grp[:sk])
            else:
                final_groups.append(grp)

        new_staves: list[dict[str, Any]] = []
        systems_out: list[dict[str, Any]] = []
        for s_idx, grp in enumerate(final_groups, start=1):
            systems_out.append({
                "system_idx": s_idx,
                "measure_count": None,
                "time_signatures": [],
                "concert_key_fifths": [],
                "tempos": [],
                "rehearsal_marks": [],
                "special_barlines": [],
            })
            grp_tag = f"G{page_no}_{s_idx}_1"
            for local_i, a_idx in enumerate(grp):
                a = anchors[a_idx]
                old_s = cur_staves[a_idx]
                new_staves.append({
                    **asdict(a),
                    "system_idx": s_idx,
                    "staff_type": "5-line",
                    "status": "ok",
                    "raw_label": str(old_s.get("raw_label") or (kb_name if local_i == 0 else "")),
                    "label_missing_or_clipped": False,
                    "canonical_instrument": kb_name,
                    "transposition_key": "C",
                    "ai_transposition_key": "C",
                    "players": [kb_name],
                    "grand_staff_group": grp_tag,
                    "clef": "G2" if local_i == 0 else "F4",
                    "key_fifths": int(old_s.get("key_fifths") or 0) if str(old_s.get("key_fifths") or "").lstrip("-").isdigit() else 0,
                    "all_rest": False,
                    "divisi_note": "",
                    "inline_changes": list(old_s.get("inline_changes") or []),
                    "key_fifths_prior_weight": "low",
                    "transposition_prior_weight": "low",
                    "track_ids": [],
                })
    else:
        # Multi-instrument score: run left-margin RapidOCR on current anchors + inherit from reference page/tracks
        preset_by_key = {p["key"]: p for p in INSTRUMENT_PRESETS}
        raw_s = str(p_rec.get("raw_image") or "").strip()
        raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{int(page_no):03d}.png")
        min_x0 = int(min(float(a.x0) for a in anchors))
        is_band_ext = bool(roster.get("band_extension"))
        ocr_boxes = _ocr_left_margin_boxes(raw_p, min_x0 + 22, include_vertical_90=is_band_ext) if raw_p.is_file() else []

        # Build template from nearest other active page (preferring same staff count)
        tmpl_staves: list[dict[str, Any]] = []
        for op in pages:
            if int(op["page_no"]) == int(page_no) or op.get("excluded"):
                continue
            ost = op.get("resolved_staves") or []
            if len(ost) == len(anchors):
                tmpl_staves = ost
                break
            if len(ost) > len(tmpl_staves):
                tmpl_staves = ost

        new_staves = []
        by_sys_ids: set[int] = set()
        for idx, a in enumerate(anchors):
            by_sys_ids.add(a.system_idx)
            old_s = cur_staves[idx]
            acy = 0.5 * (a.y0 + a.y1)
            near_txt = " ".join(
                t for t, _cx, cy, _cf in ocr_boxes if abs(cy - acy) <= max(36.0, a.sp * 3.8)
            ).strip()
            can = str(old_s.get("canonical_instrument") or "").strip()
            pls = list(old_s.get("players") or [])
            tk = str(old_s.get("transposition_key") or "C")
            clef = str(old_s.get("clef") or ("perc" if a.staff_type == "1-line" else "G2"))
            grp = old_s.get("grand_staff_group")
            raw_lbl = near_txt or str(old_s.get("raw_label") or "")

            if near_txt and a.staff_type != "1-line":
                pkey, conf, _ = match_instrument_text(near_txt, staves=1, clefs=["G2", "F4", "C3", "C4"])
                if pkey and conf >= 0.65:
                    p_obj = preset_by_key.get(pkey)
                    can, clef, _ = _canonical_from_preset(p_obj)
                    tk = _parse_local_transposition_from_label(near_txt, p_obj)
                    pls = _parse_local_players_from_label(can, near_txt)
            elif (not can or can.startswith("Instrument ")) and idx < len(tmpl_staves):
                ts_ref = tmpl_staves[idx]
                can = str(ts_ref.get("canonical_instrument") or can or f"Instrument {idx + 1}")
                pls = list(ts_ref.get("players") or [can])
                tk = str(ts_ref.get("transposition_key") or tk)
                clef = str(ts_ref.get("clef") or clef)
                grp = ts_ref.get("grand_staff_group")

            if not can:
                can = f"Instrument {idx + 1}"
            if not pls:
                pls = [can]

            new_staves.append({
                **asdict(a),
                "status": "ok",
                "raw_label": raw_lbl,
                "label_missing_or_clipped": not bool(raw_lbl),
                "canonical_instrument": can,
                "transposition_key": tk,
                "ai_transposition_key": tk,
                "players": pls,
                "grand_staff_group": grp,
                "clef": clef,
                "key_fifths": int(old_s.get("key_fifths") or 0) if str(old_s.get("key_fifths") or "").lstrip("-").isdigit() else 0,
                "all_rest": False,
                "divisi_note": str(old_s.get("divisi_note") or ""),
                "inline_changes": list(old_s.get("inline_changes") or []),
                "key_fifths_prior_weight": "low",
                "transposition_prior_weight": "low",
                "track_ids": [],
            })
        systems_out = [
            {
                "system_idx": s_i,
                "measure_count": None,
                "time_signatures": [],
                "concert_key_fifths": [],
                "tempos": [],
                "rehearsal_marks": [],
                "special_barlines": [],
            }
            for s_i in sorted(by_sys_ids)
        ]

    p_rec["excluded"] = False
    p_rec["is_music_page"] = True
    p_rec["page_category"] = "music"
    p_rec["exclude_reason"] = ""
    p_rec["resolved_staves"] = new_staves
    p_rec["local_anchors"] = [asdict(a) for a in anchors]
    p_rec["systems"] = systems_out
    p_rec["unverified_missed_staves"] = []
    p_rec["conflict_issues"] = []
    p_rec["conflict_reasons"] = []
    p_rec["warnings"] = []
    p_rec["needs_human_check"] = False
    p_rec["user_verified"] = True
    arb = p_rec.setdefault("arbitration", {})
    arb["local_initial_count"] = len(new_staves)
    arb["ai_actual_staff_count"] = len(new_staves)
    arb["dropped_false_positive"] = 0

    recompute_roster_global(roster, out_dir=None)
    _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)

    roster["revision"] = int(roster.get("revision") or 1) + 1
    reply_text = f"⚡ 本地重排完成（0 API 费用）：已按当前 {len(new_staves)} 个编号重新对齐第 {page_no} 页声部 ✓"
    roster.setdefault("correction_history", []).append({
        "timestamp": time.strftime("%H:%M:%S"),
        "user_message": f"按当前编号本地重排第 {page_no} 页（共 {len(new_staves)} 行）",
        "reply": reply_text,
        "target_pages": [int(page_no)],
        "patched_pages": [int(page_no)],
        "rescanned_pages": [int(page_no)],
        "usage": {},
    })

    recompute_roster_global(roster, out_dir=out_dir)
    md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")
    summary = extract_conflict_summary(roster)
    return {
        "revision": int(roster["revision"]),
        "reply": reply_text,
        "patched_pages": [int(page_no)],
        "rescanned_pages": [int(page_no)],
        "local_only_action": True,
        "markdown": md_text,
        "metrics": roster.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": roster.get("correction_history") or [],
    }



