"""Merge per-page MusicXML 4.0 files from Copista-28m into a single full-score MusicXML."""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable


MUSICXML_HEADER = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
    '"http://www.musicxml.org/dtds/partwise.dtd">\n'
)


_DIATONIC_STEPS = ("C", "D", "E", "F", "G", "A", "B")
_CLEF_BASE = {"G": 32, "F": 24, "C": 28}
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")


def _key_alter_map(fifths: int) -> dict[str, int]:
    alters = {s: 0 for s in _DIATONIC_STEPS}
    if fifths > 0:
        for s in _SHARP_ORDER[: min(7, fifths)]:
            alters[s] = 1
    elif fifths < 0:
        for s in _FLAT_ORDER[: min(7, -fifths)]:
            alters[s] = -1
    return alters


def _clef_mid_diatonic(sign: str, line: str) -> int | None:
    base = _CLEF_BASE.get(sign.strip())
    if base is None:
        return None
    ln = int(line) if line and line.strip().isdigit() else (2 if sign == "G" else (4 if sign == "F" else 3))
    return base + (3 - ln) * 2


def _convert_unpitched_to_pitched(part_copy: ET.Element, staff_num: str) -> bool:
    """Convert <unpitched> notes (written when a pitched staff's clef was misread as percussion) to <pitch> in G2 display space."""
    multi_staff = any((m.findtext("attributes/staves") or "").strip() == "2" for m in part_copy.findall("measure"))
    converted = False
    for m in part_copy.findall("measure"):
        for note in m.findall("note"):
            if multi_staff:
                nst = (note.findtext("staff") or "1").strip()
                if nst != staff_num:
                    continue
            unp = note.find("unpitched")
            if unp is None:
                continue
            dstep = (unp.findtext("display-step") or "").strip().upper()
            doct = (unp.findtext("display-octave") or "").strip()
            if dstep not in _DIATONIC_STEPS or not doct.lstrip("+-").isdigit():
                continue
            idx = list(note).index(unp)
            note.remove(unp)
            pitch = ET.Element("pitch")
            ET.SubElement(pitch, "step").text = dstep
            ET.SubElement(pitch, "octave").text = doct
            note.insert(idx, pitch)
            converted = True
    return converted


def _shift_page_part_pitches_by_clef(
    part_copy: ET.Element,
    staff_num: str,
    old_sign: str,
    old_line: str,
    new_sign: str,
    new_line: str,
) -> None:
    """Shift diatonic note pitches on a page when overriding a misdetected page-start clef."""
    if old_sign.strip().lower() == "percussion" and new_sign.strip() in _CLEF_BASE:
        _convert_unpitched_to_pitched(part_copy, staff_num)
        old_sign, old_line = "G", "2"
    old_mid = _clef_mid_diatonic(old_sign, old_line)
    new_mid = _clef_mid_diatonic(new_sign, new_line)
    if old_mid is None or new_mid is None or old_mid == new_mid:
        return
    shift = new_mid - old_mid
    multi_staff = any((m.findtext("attributes/staves") or "").strip() == "2" for m in part_copy.findall("measure"))

    # Collect target notes and active key signature per measure first to guard against shifting already-correct pitches
    cur_fifths = 0
    targets: list[tuple[ET.Element, ET.Element, int, int]] = []
    for m_idx, m in enumerate(part_copy.findall("measure")):
        f_txt = m.findtext("attributes/key/fifths")
        if f_txt is not None and f_txt.strip().lstrip("+-").isdigit():
            cur_fifths = int(f_txt.strip())
        if m_idx > 0:
            # Stop shifting this staff if a mid-page clef change occurs on it
            stop = False
            for c in m.findall("attributes/clef"):
                cnum = c.attrib.get("number", "1")
                if cnum == staff_num:
                    stop = True
                    break
            if stop:
                break
        for note in m.findall("note"):
            if multi_staff:
                nst = (note.findtext("staff") or "1").strip()
                if nst != staff_num:
                    continue
            pitch = note.find("pitch")
            if pitch is None:
                continue
            step_el = pitch.find("step")
            oct_el = pitch.find("octave")
            if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                continue
            s_txt = step_el.text.strip().upper()
            if s_txt not in _DIATONIC_STEPS:
                continue
            d_old = int(oct_el.text.strip()) * 7 + _DIATONIC_STEPS.index(s_txt)
            targets.append((note, pitch, d_old, cur_fifths))

    if not targets:
        return

    # Guard: if notes are already in the target clef's register, only the <clef> tag was wrong
    d_before = sorted(d for _, _, d, _ in targets)
    d_after = sorted(d + shift for _, _, d, _ in targets)
    med_before = d_before[len(d_before) // 2]
    med_after = d_after[len(d_after) // 2]

    already_in_target_reg = abs(med_before - new_mid) <= 6 and abs(med_after - new_mid) > abs(med_before - new_mid) + 4
    if already_in_target_reg:
        return

    # Apply shift and recompute key-signature alter for notes without an explicit accidental
    for note, pitch, d_old, f_val in targets:
        d_new = d_old + shift
        new_step = _DIATONIC_STEPS[d_new % 7]
        pitch.find("step").text = new_step
        pitch.find("octave").text = str(d_new // 7)
        if note.find("accidental") is None:
            new_alt = _key_alter_map(f_val).get(new_step, 0)
            alt_el = pitch.find("alter")
            if new_alt == 0:
                if alt_el is not None:
                    pitch.remove(alt_el)
            else:
                if alt_el is None:
                    alt_el = ET.SubElement(pitch, "alter")
                alt_el.text = str(new_alt)


def pick_template_page_entry(pages_summary: list[dict[str, object]]) -> dict[str, object]:
    """Pick the fullest normal page, excluding outlier pages whose part_count >= 1.7 * mode (merged double systems)."""
    from collections import Counter

    valid = [p for p in pages_summary if int(p.get("part_count", 0) or 0) > 0]
    if not valid:
        return pages_summary[0]
    if len(valid) >= 3:
        counts = Counter(int(p.get("part_count", 0) or 0) for p in valid)
        if counts:
            mode_cnt = counts.most_common(1)[0][0]
            normal = [p for p in valid if int(p.get("part_count", 0) or 0) < 1.7 * mode_cnt]
            if normal:
                return max(normal, key=lambda p: int(p.get("part_count", 0) or 0))
    return max(valid, key=lambda p: int(p.get("part_count", 0) or 0))


def _accidental_to_alter(acc_txt: str) -> int | None:
    m = {
        "natural": 0,
        "sharp": 1,
        "flat": -1,
        "double-sharp": 2,
        "sharp-sharp": 2,
        "flat-flat": -2,
    }
    return m.get((acc_txt or "").strip().lower())


def _heal_missed_page_start_key_sig(
    part_copy: ET.Element,
    prev_fifths: int,
    next_page_fifths: int | None,
) -> None:
    """Fix missed key signature (fifths=0) at page start when sandwiched by the same non-zero key signature."""
    if prev_fifths == 0:
        return
    p_meas = part_copy.findall("measure")
    if not p_meas:
        return
    m0 = p_meas[0]
    f_el = m0.find("attributes/key/fifths")
    if f_el is None or (f_el.text or "").strip() != "0":
        return

    # Require no bulk natural-accidental cancellation on m0
    nat_cnt = sum(1 for a in m0.findall(".//note/accidental") if (a.text or "").strip().lower() == "natural")
    if nat_cnt >= abs(prev_fifths):
        return

    # Sandwich check: either a later system on this page or the next page returns to prev_fifths
    later_on_page = next(
        (
            int(m.findtext("attributes/key/fifths"))
            for m in p_meas[1:]
            if m.findtext("attributes/key/fifths") is not None
            and m.findtext("attributes/key/fifths").strip().lstrip("+-").isdigit()
        ),
        None,
    )
    if later_on_page is not None:
        if later_on_page != prev_fifths:
            return
    elif next_page_fifths != prev_fifths:
        return

    f_el.text = str(prev_fifths)
    kmap = _key_alter_map(prev_fifths)
    for m_idx, m in enumerate(p_meas):
        if m_idx > 0 and m.find("attributes/key/fifths") is not None:
            break
        in_bar_acc: dict[tuple[str, str], int] = {}
        for note in m.findall("note"):
            pitch = note.find("pitch")
            if pitch is None:
                continue
            step = (pitch.findtext("step") or "").strip().upper()
            octv = (pitch.findtext("octave") or "").strip()
            if step not in _DIATONIC_STEPS:
                continue
            acc_txt = note.findtext("accidental")
            if acc_txt is not None:
                parsed_alt = _accidental_to_alter(acc_txt)
                if parsed_alt is not None:
                    in_bar_acc[(step, octv)] = parsed_alt
                continue
            target_alt = in_bar_acc.get((step, octv), kmap.get(step, 0))
            alt_el = pitch.find("alter")
            if target_alt == 0:
                if alt_el is not None:
                    pitch.remove(alt_el)
            else:
                if alt_el is None:
                    alt_el = ET.SubElement(pitch, "alter")
                alt_el.text = str(target_alt)


def _elem_signature(elem: ET.Element | None, ignore_print_obj: bool = False) -> str:
    """Canonical XML string signature for comparing <attributes> children."""
    if elem is None:
        return ""
    clone = copy.deepcopy(elem)
    if ignore_print_obj:
        clone.attrib.pop("print-object", None)
    for node in clone.iter():
        if node.text:
            node.text = node.text.strip()
        if node.tail:
            node.tail = node.tail.strip()
    return ET.tostring(clone, encoding="unicode")


def _rescale_part_measures(part: ET.Element, target_div: int) -> None:
    """Rescale all durations inside a <part> element to match target_div."""
    current_div = 1
    for measure in part.findall("measure"):
        attrs = measure.find("attributes")
        if attrs is not None:
            div_el = attrs.find("divisions")
            if div_el is not None and div_el.text:
                current_div = int(div_el.text.strip())
        scale = target_div // current_div
        if scale != 1:
            for tag in ("note", "backup", "forward"):
                for item in measure.findall(tag):
                    dur_el = item.find("duration")
                    if dur_el is not None and dur_el.text:
                        dur_el.text = str(int(dur_el.text.strip()) * scale)
        if attrs is not None:
            div_el = attrs.find("divisions")
            if div_el is not None:
                div_el.text = str(target_div)


def _collect_all_divisions(roots: Iterable[ET.Element]) -> int:
    """Compute the least common multiple of all <divisions> across all pages."""
    divs: list[int] = []
    for root in roots:
        for div_el in root.findall(".//divisions"):
            if div_el.text and div_el.text.strip().isdigit():
                val = int(div_el.text.strip())
                if val > 0:
                    divs.append(val)
    return math.lcm(*divs) if divs else 1


def _update_attr_state(
    attrs: ET.Element,
    state: dict,
    is_first_page: bool,
    keep_time_here: bool = False,
) -> None:
    """Deduplicate unchanged <attributes> children on subsequent pages and update state."""
    to_remove: list[ET.Element] = []

    for child in list(attrs):
        tag = child.tag
        if tag == "divisions":
            if not is_first_page and state.get("divisions") == child.text:
                to_remove.append(child)
            else:
                state["divisions"] = child.text
        elif tag == "time":
            sig = _elem_signature(child, ignore_print_obj=True)
            if keep_time_here and not is_first_page:
                child.attrib.pop("print-object", None)
                state[tag] = sig
            elif not is_first_page and state.get(tag) == sig:
                to_remove.append(child)
            else:
                state[tag] = sig
        elif tag in ("key", "staves", "part-symbol"):
            sig = _elem_signature(child)
            if not is_first_page and state.get(tag) == sig:
                to_remove.append(child)
            else:
                state[tag] = sig
        elif tag == "clef":
            num = child.attrib.get("number", "1")
            sig = _elem_signature(child)
            clefs = state.setdefault("clefs", {})
            state.setdefault("clef_tuples", {})[num] = (
                (child.findtext("sign") or "").strip(),
                (child.findtext("line") or "").strip(),
            )
            if not is_first_page and clefs.get(num) == sig:
                to_remove.append(child)
            else:
                clefs[num] = sig

    for child in to_remove:
        attrs.remove(child)


def _strip_slurs(root: ET.Element) -> int:
    """Remove all <slur> elements from <notations> (and empty <notations> containers)."""
    removed = 0
    for note in root.findall(".//note"):
        for notations in list(note.findall("notations")):
            slurs = notations.findall("slur")
            if not slurs:
                continue
            for slur in slurs:
                notations.remove(slur)
                removed += 1
            if len(notations) == 0:
                note.remove(notations)
    return removed


def _apply_direction_styles(root: ET.Element) -> dict[str, int]:
    """Classify <direction><direction-type><words> strictly by dictionary into Tempo/Technique/Expression."""
    from app.score_text_ocr import classify_direction_style

    counts = {"tempo": 0, "technique": 0, "expression": 0}
    for direction in root.findall(".//direction"):
        words_el = direction.find("./direction-type/words")
        if words_el is None or not words_el.text:
            continue
        kind, sound_attrs = classify_direction_style(words_el.text)
        if kind == "plain":
            continue

        counts[kind] += 1
        if kind == "tempo":
            direction.attrib["directive"] = "yes"
            words_el.attrib["font-weight"] = "bold"
        elif kind == "technique":
            words_el.attrib["font-style"] = "normal"
        elif kind == "expression":
            words_el.attrib["font-style"] = "italic"

        if sound_attrs and direction.find("sound") is None:
            ET.SubElement(direction, "sound", sound_attrs)

    return counts


def _extract_root_parts_meta(root: ET.Element, xml_path: Path | None = None) -> list[dict]:
    """Extract part summary (id, name, staves, clefs, fifths, measure_count, y_norm) from one page root."""
    import json

    y_norms: dict[int, float] = {}
    if xml_path is not None:
        lp = xml_path.with_suffix(".layout.json")
        if lp.exists():
            try:
                ldata = json.loads(lp.read_text(encoding="utf-8"))
                sys0 = (ldata.get("systems") or [{}])[0]
                raw_ymids: dict[int, float] = {}
                for p in sys0.get("parts") or []:
                    pidx = int(p.get("part_idx", len(raw_ymids)))
                    sts = p.get("staves") or []
                    if sts:
                        raw_ymids[pidx] = 0.5 * (float(sts[0]["y0"]) + float(sts[-1]["y1"]))
                if raw_ymids:
                    y_min = min(raw_ymids.values())
                    y_span = max(1.0, max(raw_ymids.values()) - y_min)
                    for pidx, ym in raw_ymids.items():
                        y_norms[pidx] = (ym - y_min) / y_span
            except Exception:
                pass

    names: dict[str, str] = {}
    pl = root.find("part-list")
    if pl is not None:
        for sp in pl.findall("score-part"):
            pid = sp.attrib.get("id", "")
            names[pid] = (sp.findtext("part-name") or pid).strip()

    out: list[dict] = []
    for p_idx, p in enumerate(root.findall("part")):
        pid = p.attrib.get("id", "")
        measures = p.findall("measure")
        staves = 1
        clefs: list[str] = []
        fifths = "0"
        if measures:
            attrs = measures[0].find("attributes")
            if attrs is not None:
                st_txt = attrs.findtext("staves")
                if st_txt:
                    staves = max(1, int(st_txt))
                f_txt = attrs.findtext("key/fifths")
                if f_txt is not None:
                    fifths = f_txt.strip()
                for cl in attrs.findall("clef"):
                    clefs.append(f"{cl.findtext('sign') or 'G'}{cl.findtext('line') or '2'}")
        out.append({
            "id": pid,
            "part_name": names.get(pid, pid),
            "staves": staves,
            "clefs": clefs or ["G2"],
            "fifths": fifths,
            "measure_count": len(measures),
            "y_norm": y_norms.get(p_idx),
        })
    return out


def inspect_page_parts_summary(page_paths: list[Path]) -> list[dict]:
    """Inspect parts summary for every single-page MusicXML file."""
    import re

    pages: list[dict] = []
    for idx, p in enumerate(page_paths, start=1):
        m = re.search(r"page_(\d+)$", p.stem)
        pno = int(m.group(1)) if m else idx
        root = ET.parse(p).getroot()
        parts = _extract_root_parts_meta(root, xml_path=p)
        if not parts or not any(pt["measure_count"] > 0 for pt in parts):
            continue
        pages.append({"page_no": pno, "part_count": len(parts), "parts": parts})
    return pages


def auto_align_page_to_template(template_parts: list[dict], page_parts: list[dict]) -> list[int]:
    """Order-preserving DP alignment from page_parts (len M) onto template_parts (len N >= M),
    anchored by initial-scan physical y_norm coordinates from page_XXX.layout.json."""
    m, n = len(page_parts), len(template_parts)
    if m == 0:
        return []
    if m >= n:
        return list(range(n))[:m]

    def _pair_score(pp: dict, tp: dict) -> float:
        s = 0.0
        py = pp.get("y_norm")
        ty = tp.get("y_norm")
        if py is not None and ty is not None:
            dy = abs(float(py) - float(ty))
            if dy <= 0.010:
                s += 22.0 * (1.0 - dy / 0.010)
            else:
                s -= min(35.0, (dy - 0.010) * 900.0)
        if pp["staves"] == tp["staves"]:
            s += 3.0
        else:
            s -= 5.0
        if pp["clefs"] == tp["clefs"]:
            s += 4.0
        elif pp["clefs"][0] == tp["clefs"][0]:
            s += 2.0
        else:
            s -= 2.5
        if pp["fifths"] == tp["fifths"]:
            s += 0.8
        pn, tn = pp["part_name"].lower(), tp["part_name"].lower()
        if pn == tn and not pn.startswith("part "):
            s += 5.0
        elif not pn.startswith("part ") and not tn.startswith("part ") and (pn in tn or tn in pn):
            s += 3.0
        return s

    neg_inf = -1e9
    dp = [[neg_inf] * n for _ in range(m)]
    parent = [[-1] * n for _ in range(m)]
    for j in range(n):
        dp[0][j] = _pair_score(page_parts[0], template_parts[j])
    for i in range(1, m):
        best_prev = neg_inf
        best_k = -1
        for j in range(i, n):
            if dp[i - 1][j - 1] > best_prev:
                best_prev = dp[i - 1][j - 1]
                best_k = j - 1
            if best_k >= 0:
                dp[i][j] = best_prev + _pair_score(page_parts[i], template_parts[j])
                parent[i][j] = best_k

    end_j = max(range(m - 1, n), key=lambda j: dp[m - 1][j])
    slots = [0] * m
    cur = end_j
    for i in range(m - 1, -1, -1):
        slots[i] = cur
        cur = parent[i][cur]
    return slots


def _make_whole_rest_measure(mno: str, dur: int, staves: int = 1, attrs_template: ET.Element | None = None) -> ET.Element:
    """Create a whole-measure rest <measure> (supporting 1 or 2 staves)."""
    rm = ET.Element("measure", number=mno)
    if attrs_template is not None:
        rm.append(copy.deepcopy(attrs_template))
    for st_no in range(1, staves + 1):
        if st_no > 1:
            bk = ET.SubElement(rm, "backup")
            ET.SubElement(bk, "duration").text = str(dur)
        rn = ET.SubElement(rm, "note")
        ET.SubElement(rn, "rest", measure="yes")
        ET.SubElement(rn, "duration").text = str(dur)
        ET.SubElement(rn, "voice").text = "1" if st_no == 1 else "5"
        if staves > 1:
            ET.SubElement(rn, "staff").text = str(st_no)
    return rm


def merge_musicxml_pages(
    page_paths: list[Path],
    output_path: Path,
    keep_page_breaks: bool = False,
    remove_slurs: bool = False,
    classify_text_styles: bool = False,
    page_alignments: dict[int, list[int]] | None = None,
    template_page_no: int | None = None,
    slot_clefs: list[list[tuple[str, str]]] | None = None,
    keep_page_time_markers: bool = False,
) -> dict:
    """Merge ordered single-page MusicXML files into one multi-page MusicXML file."""
    if not page_paths:
        raise ValueError("page_paths must not be empty")

    indexed_roots = [(idx, ET.parse(p).getroot(), p) for idx, p in enumerate(page_paths, start=1)]
    non_empty = [
        (idx, r, p) for idx, r, p in indexed_roots
        if r.findall("part") and any(pt.findall("measure") for pt in r.findall("part"))
    ]
    if non_empty:
        indexed_roots = non_empty
    roots = [r for _, r, _ in indexed_roots]
    global_div = _collect_all_divisions(roots)
    part_counts = {len(r.findall("part")) for r in roots}
    if page_alignments is None and len(part_counts) > 1:
        page_alignments = {}

    if page_alignments is not None:
        tpl_pair = next(((r, p) for idx, r, p in indexed_roots if idx == template_page_no), None)
        if tpl_pair is None:
            _, tpl_root, tpl_path = max(indexed_roots, key=lambda t: len(t[1].findall("part")))
        else:
            tpl_root, tpl_path = tpl_pair
        base_root = copy.deepcopy(tpl_root)
        tpl_part_els = base_root.findall("part")
        tpl_ids = [p.attrib["id"] for p in tpl_part_els]
        tpl_meta = _extract_root_parts_meta(base_root, xml_path=tpl_path)
        tpl_first_attrs: dict[str, ET.Element | None] = {}
        for p in tpl_part_els:
            m0 = p.find("measure")
            at = copy.deepcopy(m0.find("attributes")) if m0 is not None and m0.find("attributes") is not None else None
            if at is not None:
                div_el = at.find("divisions")
                if div_el is not None:
                    div_el.text = str(global_div)
            tpl_first_attrs[p.attrib["id"]] = at
            for old_m in list(p.findall("measure")):
                p.remove(old_m)

        base_parts = {p.attrib["id"]: p for p in tpl_part_els}
        part_states: dict[str, dict] = {pid: {} for pid in tpl_ids}
        measure_offsets: dict[str, int] = {pid: 0 for pid in tpl_ids}

        for p_ord, (page_no, page_root, page_path) in enumerate(indexed_roots):
            page_parts = page_root.findall("part")
            slots = page_alignments.get(page_no) or page_alignments.get(str(page_no))
            if slots is None:
                if len(page_parts) == len(tpl_ids):
                    slots = list(range(len(tpl_ids)))
                else:
                    slots = auto_align_page_to_template(tpl_meta, _extract_root_parts_meta(page_root, xml_path=page_path))

            ref_measures = page_parts[0].findall("measure") if page_parts else []
            n_meas = len(ref_measures)
            # Determine page bar duration from first measure
            beats = int(ref_measures[0].findtext("attributes/time/beats") or 4) if ref_measures else 4
            btype = int(ref_measures[0].findtext("attributes/time/beat-type") or 4) if ref_measures else 4
            bar_dur = max(1, int(round(global_div * beats * (4.0 / btype))))

            slot_to_part = {slot: page_parts[j] for j, slot in enumerate(slots) if j < len(page_parts) and 0 <= slot < len(tpl_ids)}
            # Peek next page's slots/parts for sandwich key-signature healing
            next_slot_to_part: dict[int, ET.Element] = {}
            if p_ord + 1 < len(indexed_roots):
                n_pno, n_root, n_path = indexed_roots[p_ord + 1]
                n_parts = n_root.findall("part")
                n_slots = page_alignments.get(n_pno) or page_alignments.get(str(n_pno))
                if n_slots is None:
                    if len(n_parts) == len(tpl_ids):
                        n_slots = list(range(len(tpl_ids)))
                    else:
                        n_slots = auto_align_page_to_template(tpl_meta, _extract_root_parts_meta(n_root, xml_path=n_path))
                next_slot_to_part = {sl: n_parts[j] for j, sl in enumerate(n_slots) if j < len(n_parts) and 0 <= sl < len(tpl_ids)}

            for t_idx, pid in enumerate(tpl_ids):
                target_part = base_parts[pid]
                state = part_states[pid]
                offset = measure_offsets[pid]
                if t_idx in slot_to_part:
                    part_copy = copy.deepcopy(slot_to_part[t_idx])
                    _rescale_part_measures(part_copy, global_div)
                    if p_ord > 0 and state.get("fifths") is not None:
                        n_fifths = None
                        if t_idx in next_slot_to_part:
                            nf_txt = next_slot_to_part[t_idx].findtext("measure/attributes/key/fifths")
                            if nf_txt is not None and nf_txt.strip().lstrip("+-").isdigit():
                                n_fifths = int(nf_txt.strip())
                        _heal_missed_page_start_key_sig(part_copy, int(state["fifths"]), n_fifths)
                    p_meas = part_copy.findall("measure")
                    for m_idx, m in enumerate(p_meas):
                        m.attrib["number"] = str(offset + m_idx + 1)
                        if keep_page_breaks and p_ord > 0 and m_idx == 0:
                            ep = m.find("print")
                            if ep is not None:
                                ep.attrib["new-page"] = "yes"
                            else:
                                m.insert(0, ET.Element("print", {"new-page": "yes"}))
                        elif not keep_page_breaks:
                            for pr in m.findall("print"):
                                m.remove(pr)
                        attrs = m.find("attributes")
                        if m_idx == 0 and slot_clefs and t_idx < len(slot_clefs) and slot_clefs[t_idx]:
                            desired = slot_clefs[t_idx]
                            if attrs is None:
                                attrs = ET.Element("attributes")
                                m.insert(0, attrs)
                            old_clefs_by_num = {
                                c.attrib.get("number", "1"): (
                                    (c.findtext("sign") or "").strip(),
                                    (c.findtext("line") or "").strip(),
                                )
                                for c in attrs.findall("clef")
                            }
                            prev_tuples = state.get("clef_tuples", {})
                            resolved_desired: list[tuple[str, str]] = []
                            for c_idx, (csign, cline) in enumerate(desired, start=1):
                                cnum = str(c_idx)
                                old_c = old_clefs_by_num.get(cnum)
                                prev_c = prev_tuples.get(cnum)
                                if p_ord > 0 and prev_c and prev_c != (csign, cline) and old_c == prev_c:
                                    target_c = prev_c
                                else:
                                    target_c = (csign, cline)
                                if old_c and old_c != target_c:
                                    _shift_page_part_pitches_by_clef(
                                        part_copy, cnum, old_c[0], old_c[1], target_c[0], target_c[1]
                                    )
                                resolved_desired.append(target_c)
                            for old_c in list(attrs.findall("clef")):
                                attrs.remove(old_c)
                            for c_idx, (csign, cline) in enumerate(resolved_desired, start=1):
                                cel = ET.SubElement(attrs, "clef", number=str(c_idx)) if len(resolved_desired) > 1 else ET.SubElement(attrs, "clef")
                                ET.SubElement(cel, "sign").text = csign
                                if cline:
                                    ET.SubElement(cel, "line").text = cline
                        if attrs is not None:
                            f_now = attrs.findtext("key/fifths")
                            if f_now is not None and f_now.strip().lstrip("+-").isdigit():
                                state["fifths"] = int(f_now.strip())
                            _update_attr_state(
                                attrs,
                                state,
                                is_first_page=(p_ord == 0 and m_idx == 0),
                                keep_time_here=(keep_page_time_markers and p_ord > 0 and m_idx == 0),
                            )
                            if len(attrs) == 0:
                                m.remove(attrs)
                        target_part.append(m)
                    measure_offsets[pid] = offset + len(p_meas)
                else:
                    for m_idx in range(n_meas):
                        at_init = tpl_first_attrs[pid] if (p_ord == 0 and m_idx == 0) else None
                        rm = _make_whole_rest_measure(str(offset + m_idx + 1), bar_dur, staves=tpl_meta[t_idx]["staves"], attrs_template=at_init)
                        attrs = rm.find("attributes")
                        if attrs is not None:
                            f_now = attrs.findtext("key/fifths")
                            if f_now is not None and f_now.strip().lstrip("+-").isdigit():
                                state["fifths"] = int(f_now.strip())
                            _update_attr_state(attrs, state, is_first_page=(p_ord == 0 and m_idx == 0))
                        target_part.append(rm)
                    measure_offsets[pid] = offset + n_meas

        slurs_removed = _strip_slurs(base_root) if remove_slurs else 0
        style_counts = _apply_direction_styles(base_root) if classify_text_styles else {"tempo": 0, "technique": 0, "expression": 0}
        ET.indent(base_root, space="  ")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(base_root).write(output_path, encoding="utf-8", xml_declaration=True)
        return {
            "pages": len(page_paths),
            "global_divisions": global_div,
            "parts": len(base_parts),
            "measures_per_part": measure_offsets,
            "keep_page_breaks": keep_page_breaks,
            "slurs_removed": slurs_removed,
            "text_style_counts": style_counts,
            "output_path": str(output_path),
        }

    base_root = copy.deepcopy(roots[0])
    base_parts = {p.attrib["id"]: p for p in base_root.findall("part")}
    part_states: dict[str, dict] = {}
    measure_offsets: dict[str, int] = {}

    for part_id, part_el in base_parts.items():
        _rescale_part_measures(part_el, global_div)
        state: dict = {}
        measures = part_el.findall("measure")
        for idx, m in enumerate(measures):
            m.attrib["number"] = str(idx + 1)
            if not keep_page_breaks:
                for pr in m.findall("print"):
                    m.remove(pr)
            attrs = m.find("attributes")
            if attrs is not None:
                _update_attr_state(attrs, state, is_first_page=(idx == 0))
                if len(attrs) == 0:
                    m.remove(attrs)
        part_states[part_id] = state
        measure_offsets[part_id] = len(measures)

    for page_idx, page_root in enumerate(roots[1:], start=1):
        for page_part in page_root.findall("part"):
            part_id = page_part.attrib["id"]
            if part_id not in base_parts:
                # Backfill new part (e.g. percussion appearing on a later page) with whole-measure rests
                pl_src = page_root.find("part-list")
                pl_dst = base_root.find("part-list")
                if pl_src is not None and pl_dst is not None:
                    sp_match = pl_src.find(f"score-part[@id='{part_id}']")
                    if sp_match is not None:
                        pl_dst.append(copy.deepcopy(sp_match))
                new_p = ET.Element("part", id=part_id)
                ref_p1 = next(iter(base_parts.values()), None)
                prev_cnt = measure_offsets.get(ref_p1.attrib["id"], 0) if ref_p1 is not None else 0
                for mi in range(prev_cnt):
                    rm = ET.SubElement(new_p, "measure", number=str(mi + 1))
                    rn = ET.SubElement(rm, "note")
                    ET.SubElement(rn, "rest", measure="yes")
                    ET.SubElement(rn, "duration").text = str(global_div * 4)
                    ET.SubElement(rn, "voice").text = "1"
                base_root.append(new_p)
                base_parts[part_id] = new_p
                part_states[part_id] = {}
                measure_offsets[part_id] = prev_cnt
            target_part = base_parts[part_id]
            part_copy = copy.deepcopy(page_part)
            _rescale_part_measures(part_copy, global_div)

            state = part_states[part_id]
            offset = measure_offsets[part_id]
            page_measures = part_copy.findall("measure")

            for m_idx, m in enumerate(page_measures):
                m.attrib["number"] = str(offset + m_idx + 1)
                if keep_page_breaks and m_idx == 0:
                    existing_print = m.find("print")
                    if existing_print is not None:
                        existing_print.attrib["new-page"] = "yes"
                    else:
                        print_el = ET.Element("print", {"new-page": "yes"})
                        m.insert(0, print_el)
                elif not keep_page_breaks:
                    for pr in m.findall("print"):
                        m.remove(pr)

                attrs = m.find("attributes")
                if attrs is not None:
                    _update_attr_state(
                        attrs,
                        state,
                        is_first_page=False,
                        keep_time_here=(keep_page_time_markers and m_idx == 0),
                    )
                    if len(attrs) == 0:
                        m.remove(attrs)

                target_part.append(m)

            measure_offsets[part_id] = offset + len(page_measures)

    slurs_removed = _strip_slurs(base_root) if remove_slurs else 0
    text_style_counts = _apply_direction_styles(base_root) if classify_text_styles else {"tempo": 0, "technique": 0, "expression": 0}

    ET.indent(base_root, space="  ")
    xml_body = ET.tostring(base_root, encoding="unicode")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(MUSICXML_HEADER + xml_body + "\n", encoding="utf-8")

    return {
        "pages": len(page_paths),
        "global_divisions": global_div,
        "parts": len(base_parts),
        "measures_per_part": measure_offsets,
        "keep_page_breaks": keep_page_breaks,
        "slurs_removed": slurs_removed,
        "text_style_counts": text_style_counts,
        "output_path": str(output_path),
    }
