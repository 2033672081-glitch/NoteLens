"""Unpitched percussion band decoder using Copista YOLOv7 detections + pitched system measure alignment."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


_DUR_MAP: dict[str, tuple[str, int]] = {
    "whole": ("whole", 4),      # multiplier of quarter-note (divisions)
    "half": ("half", 2),
    "quarter": ("quarter", 1),
    "eighth": ("eighth", 0.5),  # handled in 8ths/divisions
}

_TYPE_BEATS: dict[str, tuple[str, float]] = {
    "whole": ("whole", 4.0),
    "half": ("half", 2.0),
    "quarter": ("quarter", 1.0),
    "eighth": ("eighth", 0.5),
    "16th": ("16th", 0.25),
    "32nd": ("32nd", 0.125),
    "64th": ("64th", 0.0625),
}


def _det_cx(d: dict[str, Any]) -> float:
    b = d["xyxy"]
    return 0.5 * (b[0] + b[2])


def _det_cy(d: dict[str, Any]) -> float:
    b = d["xyxy"]
    return 0.5 * (b[1] + b[3])


def _cluster_y_centers(ys: list[float], min_gap: float) -> list[float]:
    """Group sorted Y values into distinct horizontal staff/lane centers."""
    if not ys:
        return []
    ys_s = sorted(ys)
    groups: list[list[float]] = [[ys_s[0]]]
    for y in ys_s[1:]:
        if y - groups[-1][-1] <= min_gap:
            groups[-1].append(y)
        else:
            groups.append([y])
    return [sum(g) / len(g) for g in groups]


def detect_percussion_bands(
    dets: list[dict[str, Any]],
    staves: list[Any],
    img_h: int,
    manual_bands: list[tuple[float, float] | tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Find percussion instrument bands from clef_perc detections or manual boxes (auto-splitting big boxes)."""
    sps = sorted(st.sp for st in staves) if staves else [12.0]
    med_sp = sps[len(sps) // 2]
    bands: list[dict[str, Any]] = []

    if manual_bands:
        clefs = sorted([d for d in dets if d["cls"] == "clef_perc"], key=_det_cy)
        ev_dets = [d for d in dets if d["cls"].startswith(("note_", "rest_")) or d["cls"] == "mRest_measure"]
        idx_cnt = 0
        for b in manual_bands:
            if len(b) == 4:
                x0, y0, x1, y1 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
            else:
                x0, x1 = 0.0, 1e9
                y0, y1 = min(b[0], b[1]), max(b[0], b[1])

            # Check if a big box contains multiple clef_perc signs or multiple distinct note/rest rows
            in_clefs = [_det_cy(c) for c in clefs if y0 <= _det_cy(c) <= y1 and x0 <= _det_cx(c) <= x1]
            row_centers = _cluster_y_centers(in_clefs, 1.5 * med_sp)
            if len(row_centers) <= 1 and (y1 - y0) > 4.0 * med_sp:
                in_evs = [_det_cy(d) for d in ev_dets if y0 <= _det_cy(d) <= y1 and x0 <= _det_cx(d) <= x1]
                ev_rows = _cluster_y_centers(in_evs, 2.0 * med_sp)
                if len(ev_rows) >= 2:
                    row_centers = ev_rows

            if len(row_centers) >= 2:
                for i, yc in enumerate(row_centers):
                    sub_y0 = y0 if i == 0 else 0.5 * (row_centers[i - 1] + yc)
                    sub_y1 = y1 if i == len(row_centers) - 1 else 0.5 * (yc + row_centers[i + 1])
                    idx_cnt += 1
                    bands.append({
                        "name": f"Percussion {idx_cnt}",
                        "y_center": yc,
                        "x0": x0,
                        "x1": x1,
                        "y0": sub_y0,
                        "y1": sub_y1,
                        "sp": med_sp,
                    })
            else:
                idx_cnt += 1
                bands.append({
                    "name": f"Percussion {idx_cnt}",
                    "y_center": row_centers[0] if row_centers else 0.5 * (y0 + y1),
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                    "sp": med_sp,
                })
        return bands

    clefs = sorted([d for d in dets if d["cls"] == "clef_perc"], key=_det_cy)
    if not clefs:
        return []

    # Cluster clef_perc rows that belong to distinct vertical lanes
    for idx, cl in enumerate(clefs):
        yc = _det_cy(cl)
        # Bound each percussion lane halfway to neighboring staves/clefs, max +/- 3.5*sp
        above_limits = [st.y1 for st in staves if st.y1 < yc] + [_det_cy(c) for c in clefs if _det_cy(c) < yc - med_sp]
        below_limits = [st.y0 for st in staves if st.y0 > yc] + [_det_cy(c) for c in clefs if _det_cy(c) > yc + med_sp]
        top_lim = max(above_limits) if above_limits else max(0.0, yc - 3.5 * med_sp)
        bot_lim = min(below_limits) if below_limits else min(float(img_h), yc + 3.5 * med_sp)
        y0 = max(yc - 3.5 * med_sp, 0.5 * (top_lim + yc) if above_limits else yc - 3.5 * med_sp)
        y1 = min(yc + 3.5 * med_sp, 0.5 * (bot_lim + yc) if below_limits else yc + 3.5 * med_sp)
        bands.append({
            "name": f"Percussion {idx + 1}",
            "y_center": yc,
            "y0": y0,
            "y1": y1,
            "sp": med_sp,
        })
    return bands


def _duration_from_cls(cls_name: str, divisions: int) -> tuple[str, int] | None:
    if "_" not in cls_name:
        return None
    suffix = cls_name.split("_", 1)[1]
    if suffix not in _TYPE_BEATS:
        return None
    mtype, q_mult = _TYPE_BEATS[suffix]
    dur = max(1, int(round(q_mult * divisions)))
    return mtype, dur


def _decompose_rest_durations(rem: int, divisions: int) -> list[tuple[str, int]]:
    """Split remaining divisions into standard MusicXML rest types."""
    if rem <= 0:
        return []
    candidates = [
        ("whole", int(round(4.0 * divisions))),
        ("half", int(round(2.0 * divisions))),
        ("quarter", divisions),
        ("eighth", max(1, divisions // 2)),
        ("16th", max(1, divisions // 4)),
        ("32nd", max(1, divisions // 8)),
    ]
    out: list[tuple[str, int]] = []
    left = rem
    for mtype, d in candidates:
        if d <= 0:
            continue
        while left >= d:
            out.append((mtype, d))
            left -= d
    return out


def _unpitched_display(cy: float, y_center: float, sp: float) -> tuple[str, str]:
    """Map vertical offset around the percussion line to standard display-step/octave."""
    diff = y_center - cy  # positive = above line
    if diff > 0.65 * sp:
        return ("E", "5")
    if diff < -0.65 * sp:
        return ("F", "4")
    return ("B", "4")


def append_percussion_parts_to_xml(
    xml_str: str,
    dets: list[dict[str, Any]],
    rd: Any,
    img_h: int,
    manual_bands: list[tuple[float, float] | tuple[float, float, float, float]] | None = None,
    pitched_part_ys: list[float] | None = None,
) -> tuple[str, int]:
    """Decode unpitched percussion bands from YOLOv7 dets and append as <part>s aligned to page measures."""
    layout = rd.layout
    if not layout.systems or not layout.staves:
        return xml_str, 0

    bands = detect_percussion_bands(dets, layout.staves, img_h, manual_bands=manual_bands)
    if not bands:
        return xml_str, 0

    root = ET.fromstring(xml_str)
    existing_parts = root.findall("part")
    if not existing_parts:
        return xml_str, 0

    # Extract measure metadata (divisions, key/time, bar duration) from P1
    ref_measures = existing_parts[0].findall("measure")
    divisions = int(ref_measures[0].findtext("attributes/divisions") or 8)
    beats = int(ref_measures[0].findtext("attributes/time/beats") or 4)
    beat_type = int(ref_measures[0].findtext("attributes/time/beat-type") or 4)
    bar_dur = max(1, int(round(divisions * beats * (4.0 / beat_type))))

    # Collect ordered measure X-spans across all systems on this page
    sys_measures: list[tuple[int, float, float, float, float]] = []
    for sy_idx, sy in enumerate(layout.systems):
        st_top = layout.staves[sy.staves[0]]
        st_bot = layout.staves[sy.staves[-1]]
        for b_idx in st_top.bars:
            b_sym = layout.syms[b_idx]
            sys_measures.append((sy_idx, float(b_sym.box[0]), float(b_sym.box[2]), float(st_top.y0), float(st_bot.y1)))

    if len(sys_measures) != len(ref_measures):
        # Fallback: align by available bar count up to min
        pass

    pl = root.find("part-list")
    if pl is None:
        return xml_str, 0

    next_p_num = len(existing_parts) + 1
    added = 0
    new_perc_entries: list[tuple[float, ET.Element, ET.Element]] = []

    dots_dets = [d for d in dets if d["cls"] in ("dots_1", "dots_2")]
    note_rest_dets = [
        d for d in dets
        if d["cls"].startswith(("note_", "rest_")) or d["cls"] == "mRest_measure"
    ]

    for band in bands:
        yc = band["y_center"]
        y0, y1 = band["y0"], band["y1"]
        sp = band.get("sp", layout.sp or 12.0)

        pid = f"P{next_p_num}"
        next_p_num += 1
        added += 1

        sp_el = ET.Element("score-part", id=pid)
        ET.SubElement(sp_el, "part-name").text = band["name"]
        ET.SubElement(sp_el, "part-abbreviation").text = f"Perc.{added}"
        si = ET.SubElement(sp_el, "score-instrument", id=f"{pid}-I1")
        ET.SubElement(si, "instrument-name").text = "Percussion"
        ET.SubElement(si, "instrument-sound").text = "drum.snare-drum"
        mi = ET.SubElement(sp_el, "midi-instrument", id=f"{pid}-I1")
        ET.SubElement(mi, "midi-channel").text = "10"
        ET.SubElement(mi, "midi-program").text = "1"

        part_el = ET.Element("part", id=pid)
        band_events = [d for d in note_rest_dets if y0 <= _det_cy(d) <= y1]
        band_dots = [d for d in dots_dets if y0 <= _det_cy(d) <= y1]

        for m_idx, ref_m in enumerate(ref_measures):
            mno = ref_m.attrib.get("number", str(m_idx + 1))
            nm = ET.SubElement(part_el, "measure", number=mno)
            if m_idx == 0:
                attrs = ET.SubElement(nm, "attributes")
                ET.SubElement(attrs, "divisions").text = str(divisions)
                time_el = ET.SubElement(attrs, "time")
                ET.SubElement(time_el, "beats").text = str(beats)
                ET.SubElement(time_el, "beat-type").text = str(beat_type)
                cl = ET.SubElement(attrs, "clef")
                ET.SubElement(cl, "sign").text = "percussion"
                ET.SubElement(cl, "line").text = "2"
                sd = ET.SubElement(attrs, "staff-details")
                ET.SubElement(sd, "staff-lines").text = "1"

            if m_idx >= len(sys_measures):
                rn = ET.SubElement(nm, "note")
                ET.SubElement(rn, "rest", measure="yes")
                ET.SubElement(rn, "duration").text = str(bar_dur)
                ET.SubElement(rn, "voice").text = "1"
                continue

            _, mx0, mx1, _, _ = sys_measures[m_idx]
            tol = 0.4 * sp
            evs = sorted(
                [d for d in band_events if mx0 - tol <= _det_cx(d) <= mx1 + tol],
                key=_det_cx,
            )

            if not evs or any(d["cls"] == "mRest_measure" for d in evs):
                rn = ET.SubElement(nm, "note")
                ET.SubElement(rn, "rest", measure="yes")
                ET.SubElement(rn, "duration").text = str(bar_dur)
                ET.SubElement(rn, "voice").text = "1"
                continue

            # Group simultaneous hits (chords) and write notes/rests within bar_dur
            used_dur = 0
            last_note_cx: float | None = None
            last_note_dur = 0
            for d in evs:
                cls_name = d["cls"]
                parsed = _duration_from_cls(cls_name, divisions)
                if not parsed:
                    continue
                mtype, dur = parsed
                cx, cy = _det_cx(d), _det_cy(d)

                # Check nearby augmentation dot
                has_dot = any(
                    0 < (_det_cx(dt) - cx) < 2.2 * sp and abs(_det_cy(dt) - cy) < 0.9 * sp
                    for dt in band_dots
                )
                if has_dot:
                    dur = int(round(dur * 1.5))

                is_chord = (
                    cls_name.startswith("note_")
                    and last_note_cx is not None
                    and abs(cx - last_note_cx) <= 0.45 * sp
                )
                if is_chord:
                    dur = last_note_dur
                else:
                    if used_dur >= bar_dur:
                        continue
                    if used_dur + dur > bar_dur:
                        dur = bar_dur - used_dur
                    used_dur += dur

                n_el = ET.SubElement(nm, "note")
                if is_chord:
                    ET.SubElement(n_el, "chord")
                if cls_name.startswith("rest_"):
                    ET.SubElement(n_el, "rest")
                    last_note_cx = None
                else:
                    step, octv = _unpitched_display(cy, yc, sp)
                    up = ET.SubElement(n_el, "unpitched")
                    ET.SubElement(up, "display-step").text = step
                    ET.SubElement(up, "display-octave").text = octv
                    last_note_cx = cx
                    last_note_dur = dur

                ET.SubElement(n_el, "duration").text = str(dur)
                ET.SubElement(n_el, "voice").text = "1"
                ET.SubElement(n_el, "type").text = mtype
                if has_dot:
                    ET.SubElement(n_el, "dot")

            if used_dur < bar_dur:
                for r_type, r_dur in _decompose_rest_durations(bar_dur - used_dur, divisions):
                    rn = ET.SubElement(nm, "note")
                    ET.SubElement(rn, "rest")
                    ET.SubElement(rn, "duration").text = str(r_dur)
                    ET.SubElement(rn, "voice").text = "1"
                    ET.SubElement(rn, "type").text = r_type

        new_perc_entries.append((yc, sp_el, part_el))

    # Merge-sort existing pitched parts + percussion parts by vertical Y position if provided
    if pitched_part_ys and len(pitched_part_ys) == len(existing_parts):
        sp_map = {sp.attrib["id"]: sp for sp in pl.findall("score-part")}
        combined: list[tuple[float, ET.Element, ET.Element]] = []
        for y_val, p_el in zip(pitched_part_ys, existing_parts):
            pid = p_el.attrib["id"]
            if pid in sp_map:
                combined.append((y_val, sp_map[pid], p_el))
        combined.extend(new_perc_entries)
        combined.sort(key=lambda item: item[0])

        for ch in list(pl):
            if ch.tag == "score-part":
                pl.remove(ch)
        for p_old in list(existing_parts):
            root.remove(p_old)

        for new_i, (_, sp_el, p_el) in enumerate(combined, start=1):
            new_id = f"P{new_i}"
            sp_el.attrib["id"] = new_id
            p_el.attrib["id"] = new_id
            for si_el in sp_el.findall("score-instrument"):
                si_el.attrib["id"] = f"{new_id}-I1"
            for mi_el in sp_el.findall("midi-instrument"):
                mi_el.attrib["id"] = f"{new_id}-I1"
            pl.append(sp_el)
            root.append(p_el)
    else:
        for _, sp_el, p_el in new_perc_entries:
            pl.append(sp_el)
            root.append(p_el)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True), added


def suggest_percussion_boxes_for_page(png_path: Path) -> list[dict[str, float]]:
    """Fast pure-geometric detector for 1-line percussion staves (no YOLOv7 inference)."""
    import cv2
    import numpy as np
    from PIL import Image

    im = Image.open(png_path).convert("L")
    gray = np.array(im)
    h, w = gray.shape
    if h < 40 or w < 80:
        return []

    dark = (gray < 175).astype(np.uint8)
    k_w = max(30, int(w * 0.08))
    horiz = cv2.morphologyEx(
        dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)),
    )
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)

    raw_segs: list[tuple[float, float, float]] = []
    min_seg_w = max(40.0, 0.22 * w)
    for idx in range(1, num_lbl):
        x, y, bw, bh, _area = stats[idx]
        if bw >= min_seg_w and bh <= max(8, int(0.01 * h)):
            raw_segs.append((y + 0.5 * bh, float(x), float(x + bw)))

    if not raw_segs:
        return []

    # Merge horizontal segments on the same staff line (small gaps or slight skew)
    raw_segs.sort(key=lambda s: s[0])
    lines: list[dict[str, float]] = []
    for yc, x0, x1 in raw_segs:
        if lines and abs(yc - lines[-1]["y"]) <= 3.0:
            prev = lines[-1]
            prev["x0"] = min(prev["x0"], x0)
            prev["x1"] = max(prev["x1"], x1)
            prev["y"] = 0.5 * (prev["y"] + yc)
        else:
            lines.append({"y": yc, "x0": x0, "x1": x1})

    # Keep only wide horizontal lines
    lines = [ln for ln in lines if (ln["x1"] - ln["x0"]) >= 0.30 * w]
    if not lines:
        return []

    # Estimate standard staff line spacing sp from parallel line gaps
    dys = [
        lines[i + 1]["y"] - lines[i]["y"]
        for i in range(len(lines) - 1)
        if 4.0 <= (lines[i + 1]["y"] - lines[i]["y"]) <= 45.0
    ]
    sp = float(np.median(dys)) if dys else max(8.0, 0.004 * h)

    # Group 5-line (or 4+ line) standard staves
    used_in_multi: set[int] = set()
    multi_ranges: list[tuple[float, float]] = []
    multi_x0s: list[float] = []
    multi_x1s: list[float] = []

    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines):
            dy = lines[j + 1]["y"] - lines[j]["y"]
            if 0.65 * sp <= dy <= 1.35 * sp:
                j += 1
            else:
                break
        if (j - i + 1) >= 4:
            for k in range(i, j + 1):
                used_in_multi.add(k)
            multi_ranges.append((lines[i]["y"] - 1.2 * sp, lines[j]["y"] + 1.2 * sp))
            multi_x0s.append(min(lines[k]["x0"] for k in range(i, j + 1)))
            multi_x1s.append(max(lines[k]["x1"] for k in range(i, j + 1)))
            i = j + 1
        else:
            i += 1

    ref_x0 = float(np.median(multi_x0s)) if multi_x0s else min(ln["x0"] for ln in lines)
    ref_x1 = float(np.median(multi_x1s)) if multi_x1s else max(ln["x1"] for ln in lines)
    ref_span = max(1.0, ref_x1 - ref_x0)
    sys_y_min = 0.03 * h
    sys_y_max = 0.97 * h

    non_line_ink = (dark > 0) & (horiz == 0)
    out: list[dict[str, float]] = []

    for idx, ln in enumerate(lines):
        if idx in used_in_multi:
            continue
        yc, lx0, lx1 = ln["y"], ln["x0"], ln["x1"]
        span = lx1 - lx0
        if span < 0.50 * ref_span:
            continue
        if any(y0 <= yc <= y1 for y0, y1 in multi_ranges):
            continue
        if multi_ranges and (yc < sys_y_min or yc > sys_y_max):
            continue

        # Verify notes / barlines / rests cross this line (skip blank decorative dividers)
        sy0 = max(0, int(yc - 1.5 * sp))
        sy1 = min(h, int(yc + 1.5 * sp))
        sx0 = max(0, int(lx0))
        sx1 = min(w, int(lx1))
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        ink_cols = int(np.count_nonzero(np.any(non_line_ink[sy0:sy1, sx0:sx1], axis=0)))
        if ink_cols < max(12, int(0.015 * span)):
            continue

        out.append({
            "x0": round(float(max(0.0, lx0)) / w, 4),
            "y0": round(float(max(0.0, yc - 2.2 * sp)) / h, 4),
            "x1": round(float(min(float(w), lx1)) / w, 4),
            "y1": round(float(min(float(h), yc + 2.2 * sp)) / h, 4),
        })

    return out
