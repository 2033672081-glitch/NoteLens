"""Preset instrument mapping, transposition tags, and two-staff grand-staff merging for MusicXML."""

from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from app.gm_instruments import INSTRUMENT_CATEGORIES, INSTRUMENT_GROUPS, INSTRUMENT_PRESETS

_PRESET_MAP: dict[str, dict[str, Any]] = {p["key"]: p for p in INSTRUMENT_PRESETS}

_NOTE_STAFF_AFTER = {
    "grace", "cue", "chord", "pitch", "unpitched", "rest", "duration",
    "tie", "instrument", "footnote", "level", "voice", "type", "dot",
    "accidental", "time-modification", "stem", "notehead", "notehead-text",
}


def inspect_musicxml_parts(xml_path: Path) -> list[dict[str, Any]]:
    """Return metadata for each <part> in a MusicXML file."""
    root = ET.parse(xml_path).getroot()
    names: dict[str, str] = {}
    part_list = root.find("part-list")
    if part_list is not None:
        for sp in part_list.findall("score-part"):
            pid = sp.attrib.get("id", "")
            pn = sp.find("part-name")
            names[pid] = (pn.text or "").strip() if pn is not None and pn.text else pid

    result: list[dict[str, Any]] = []
    for part in root.findall("part"):
        pid = part.attrib.get("id", "")
        measures = part.findall("measure")
        staves = 1
        clefs: list[str] = []
        if measures:
            attrs = measures[0].find("attributes")
            if attrs is not None:
                st_el = attrs.find("staves")
                if st_el is not None and st_el.text:
                    staves = max(1, int(st_el.text))
                for cl in attrs.findall("clef"):
                    sign = cl.findtext("sign") or "G"
                    line = cl.findtext("line") or "2"
                    clefs.append(f"{sign}{line}")
        result.append({
            "id": pid,
            "part_name": names.get(pid, pid),
            "staves": staves,
            "clefs": clefs or ["G2"],
            "measure_count": len(measures),
        })
    return result


def _measure_duration(measure: ET.Element) -> int:
    """Compute cursor offset at the end of a measure so <backup> returns to beat 0."""
    pos = 0
    for child in measure:
        tag = child.tag
        if tag == "note":
            if child.find("chord") is not None:
                continue
            dur = int(child.findtext("duration") or 0)
            pos += dur
        elif tag == "forward":
            dur = int(child.findtext("duration") or 0)
            pos += dur
        elif tag == "backup":
            dur = int(child.findtext("duration") or 0)
            pos = max(0, pos - dur)
    return pos


def _shift_voice(elem: ET.Element, offset: int) -> None:
    """Shift <voice> (e.g. +4 for staff 2) so left and right hands never share voice 1."""
    v_el = elem.find("voice")
    if v_el is not None and v_el.text and v_el.text.strip().isdigit():
        v = int(v_el.text.strip())
        if v <= 4:
            v_el.text = str(v + offset)
    elif elem.tag == "note":
        v_el = ET.Element("voice")
        v_el.text = str(1 + offset)
        elem.append(v_el)


def _set_elem_staff(elem: ET.Element, staff_no: int) -> None:
    """Insert or update <staff> on a <note>, <direction>, or <forward> in XSD-valid order."""
    old = elem.find("staff")
    if old is not None:
        old.text = str(staff_no)
        return
    st = ET.Element("staff")
    st.text = str(staff_no)
    if elem.tag == "note":
        idx = 0
        for i, ch in enumerate(elem):
            if ch.tag in _NOTE_STAFF_AFTER:
                idx = i + 1
            elif ch.tag in ("beam", "notations", "lyric", "play"):
                break
        elem.insert(idx, st)
    else:
        elem.append(st)


def _apply_transpose_to_attrs(attrs: ET.Element, preset: dict[str, Any] | None = None) -> None:
    """Replace any <transpose> inside <attributes> with the preset's MusicXML transposition."""
    for old in attrs.findall("transpose"):
        attrs.remove(old)
    tr = preset.get("transpose") if preset else None
    if not tr:
        return
    tr_el = ET.SubElement(attrs, "transpose")
    ET.SubElement(tr_el, "diatonic").text = str(tr["diatonic"])
    ET.SubElement(tr_el, "chromatic").text = str(tr["chromatic"])
    if tr.get("octave_change"):
        ET.SubElement(tr_el, "octave-change").text = str(tr["octave_change"])


def _build_score_part(new_pid: str, preset: dict[str, Any]) -> ET.Element:
    """Create a standard <score-part> element from a validated preset."""
    sp = ET.Element("score-part", id=new_pid)
    pn = ET.SubElement(sp, "part-name")
    pn.text = preset["part_name"]
    pa = ET.SubElement(sp, "part-abbreviation")
    pa.text = preset["abbr"]

    inst_id = f"{new_pid}-I1"
    si = ET.SubElement(sp, "score-instrument", id=inst_id)
    iname = ET.SubElement(si, "instrument-name")
    iname.text = preset["part_name"]
    isound = ET.SubElement(si, "instrument-sound")
    isound.text = preset["sound"]

    mi = ET.SubElement(sp, "midi-instrument", id=inst_id)
    mch = ET.SubElement(mi, "midi-channel")
    mch.text = "1"
    mprog = ET.SubElement(mi, "midi-program")
    mprog.text = str(preset["midi_program"])
    return sp


def _clone_single_part(src_part: ET.Element, new_pid: str, preset: dict[str, Any]) -> ET.Element:
    """Clone a part and write the preset's <transpose> on measure 1."""
    part = copy.deepcopy(src_part)
    part.attrib["id"] = new_pid
    measures = part.findall("measure")
    if measures:
        attrs = measures[0].find("attributes")
        if attrs is not None:
            _apply_transpose_to_attrs(attrs, preset)
    return part


def _collapse_two_staff_to_single(src_part: ET.Element, new_pid: str, preset: dict[str, Any]) -> ET.Element:
    """Collapse a mistakenly 2-staff <part> into 1 staff (deduping identical measures or merging scattered notes)."""
    out_part = ET.Element("part", id=new_pid)

    def _note_sigs(elems: list[ET.Element]) -> list[tuple]:
        sigs = []
        for el in elems:
            if el.tag != "note":
                continue
            if el.find("rest") is not None:
                continue
            p = el.find("pitch")
            key = (p.findtext("step"), p.findtext("alter") or "", p.findtext("octave")) if p is not None else ("R", "", "")
            sigs.append((key, el.findtext("duration") or "0"))
        return sigs

    for m_idx, ma in enumerate(src_part.findall("measure")):
        nm = ET.Element("measure", ma.attrib)
        s1_elems: list[ET.Element] = []
        s2_elems: list[ET.Element] = []
        barlines: list[ET.Element] = []
        seen_backup = False

        for ch in ma:
            tag = ch.tag
            if tag == "backup":
                seen_backup = True
                continue
            if tag == "barline":
                barlines.append(copy.deepcopy(ch))
                continue
            if tag == "attributes":
                el = copy.deepcopy(ch)
                for st_el in el.findall("staves"):
                    el.remove(st_el)
                for cl in list(el.findall("clef")):
                    cno = int(cl.attrib.get("number", "1"))
                    if cno != 1:
                        el.remove(cl)
                    elif "number" in cl.attrib:
                        del cl.attrib["number"]
                _apply_transpose_to_attrs(el, preset if m_idx == 0 else None)
                if len(el) > 0:
                    nm.append(el)
                continue
            if tag in ("note", "direction", "forward"):
                st_txt = ch.findtext("staff")
                st_no = int(st_txt) if st_txt and st_txt.strip().isdigit() else (2 if seen_backup else 1)
                el = copy.deepcopy(ch)
                old_st = el.find("staff")
                if old_st is not None:
                    el.remove(old_st)
                if st_no == 2:
                    if tag in ("note", "forward"):
                        v_el = el.find("voice")
                        if v_el is not None and v_el.text and v_el.text.strip().isdigit():
                            v = int(v_el.text.strip())
                            if v >= 5:
                                v_el.text = str(v - 4)
                    s2_elems.append(el)
                else:
                    s1_elems.append(el)
                continue
            nm.append(copy.deepcopy(ch))

        sigs1 = _note_sigs(s1_elems)
        sigs2 = _note_sigs(s2_elems)
        if not sigs1 and sigs2:
            chosen = s2_elems
            for el in chosen:
                nm.append(el)
        elif not sigs2 or sigs1 == sigs2:
            for el in s1_elems:
                nm.append(el)
        else:
            # Notes scattered across both staves: merge onto 1 staff using voice 1 & voice 2
            dur1 = sum(int(el.findtext("duration") or 0) for el in s1_elems if (el.tag == "note" and el.find("chord") is None) or el.tag == "forward")
            for el in s1_elems:
                nm.append(el)
            if dur1 > 0:
                bk = ET.SubElement(nm, "backup")
                ET.SubElement(bk, "duration").text = str(dur1)
            for el in s2_elems:
                if el.tag in ("note", "forward"):
                    v_el = el.find("voice")
                    if v_el is not None:
                        v_el.text = "2"
                nm.append(el)

        for bl in barlines:
            nm.append(bl)
        out_part.append(nm)

    return out_part


def _merge_two_parts(
    part_a: ET.Element,
    part_b: ET.Element,
    new_pid: str,
    preset: dict[str, Any],
) -> ET.Element:
    """Merge two 1-staff <part> elements into one braced 2-staff <part> (part_a=staff 1, part_b=staff 2)."""
    meas_a = part_a.findall("measure")
    meas_b = part_b.findall("measure")
    if len(meas_a) != len(meas_b):
        raise ValueError(f"两个声部小节数不一致 ({len(meas_a)} vs {len(meas_b)})，无法合并为双行大谱表")

    out_part = ET.Element("part", id=new_pid)
    for m_idx, (ma, mb) in enumerate(zip(meas_a, meas_b)):
        nm = ET.Element("measure", ma.attrib)
        dur_a = _measure_duration(ma)
        right_barlines: list[ET.Element] = []

        # 1. Copy staff 1 (right hand / upper staff)
        for ch in ma:
            el = copy.deepcopy(ch)
            if el.tag == "barline":
                right_barlines.append(el)
                continue
            if el.tag == "attributes":
                if m_idx == 0:
                    st_el = el.find("staves")
                    if st_el is None:
                        st_el = ET.Element("staves")
                        # Insert <staves> right before <clef> if present
                        clef_idx = next((i for i, c in enumerate(el) if c.tag == "clef"), len(el))
                        el.insert(clef_idx, st_el)
                    st_el.text = "2"
                    _apply_transpose_to_attrs(el, preset if m_idx == 0 else None)
                for cl in el.findall("clef"):
                    cl.attrib["number"] = "1"
                if m_idx == 0:
                    attrs_b = mb.find("attributes")
                    if attrs_b is not None:
                        for cl_b in attrs_b.findall("clef"):
                            cl2 = copy.deepcopy(cl_b)
                            cl2.attrib["number"] = "2"
                            el.append(cl2)
            elif el.tag in ("note", "direction", "forward"):
                _set_elem_staff(el, 1)
            nm.append(el)

        # 2. Backup by staff 1 duration before writing staff 2
        if dur_a > 0:
            bk = ET.SubElement(nm, "backup")
            bk_dur = ET.SubElement(bk, "duration")
            bk_dur.text = str(dur_a)

        # 3. Copy staff 2 (left hand / lower staff)
        for ch in mb:
            el = copy.deepcopy(ch)
            if el.tag in ("barline", "print"):
                continue
            if el.tag == "attributes":
                if m_idx == 0:
                    continue
                clefs_b = el.findall("clef")
                if not clefs_b:
                    continue
                sub_attrs = ET.Element("attributes")
                for cl in clefs_b:
                    cl2 = copy.deepcopy(cl)
                    cl2.attrib["number"] = "2"
                    sub_attrs.append(cl2)
                nm.append(sub_attrs)
                continue
            if el.tag in ("note", "direction", "forward"):
                if el.tag in ("note", "forward"):
                    _shift_voice(el, 4)
                _set_elem_staff(el, 2)
            nm.append(el)

        for bl in right_barlines:
            nm.append(bl)
        out_part.append(nm)

    return out_part


def _extract_staff_from_two_staff_part(src_part: ET.Element, staff_no: int) -> ET.Element:
    """Split staff 1 or staff 2 out of a 2-staff <part> into a standalone 1-staff <part>."""
    out_part = ET.Element("part", id=src_part.attrib.get("id", "P1"))
    for ma in src_part.findall("measure"):
        nm = ET.Element("measure", ma.attrib)
        seen_backup = False
        for ch in ma:
            tag = ch.tag
            if tag == "backup":
                seen_backup = True
                continue
            if tag == "attributes":
                el = copy.deepcopy(ch)
                for st_el in el.findall("staves"):
                    el.remove(st_el)
                for cl in list(el.findall("clef")):
                    cno = int(cl.attrib.get("number", "1"))
                    if cno != staff_no:
                        el.remove(cl)
                    elif "number" in cl.attrib:
                        del cl.attrib["number"]
                if len(el) > 0:
                    nm.append(el)
                continue
            if tag in ("note", "direction", "forward"):
                st_txt = ch.findtext("staff")
                elem_staff = int(st_txt) if st_txt and st_txt.strip().isdigit() else (2 if seen_backup else 1)
                if elem_staff != staff_no:
                    continue
                el = copy.deepcopy(ch)
                old_st = el.find("staff")
                if old_st is not None:
                    el.remove(old_st)
                if staff_no == 2 and tag in ("note", "forward"):
                    v_el = el.find("voice")
                    if v_el is not None and v_el.text and v_el.text.strip().isdigit():
                        v = int(v_el.text.strip())
                        if v >= 5:
                            v_el.text = str(v - 4)
                nm.append(el)
                continue
            nm.append(copy.deepcopy(ch))
        out_part.append(nm)
    return out_part


def _resolve_source_part(ref: str, src_parts: dict[str, ET.Element]) -> ET.Element:
    """Resolve 'P1' or split reference 'P1:1' / 'P1:2' into an <part> element."""
    if ":" in ref:
        pid, st_s = ref.split(":", 1)
        if pid not in src_parts or st_s not in ("1", "2"):
            raise ValueError(f"无效的拆分声部引用: {ref}")
        return _extract_staff_from_two_staff_part(src_parts[pid], int(st_s))
    if ref not in src_parts:
        raise ValueError(f"未找到源声部: {ref}")
    return src_parts[ref]


def split_all_grand_staves_in_xml(xml_str: str) -> str:
    """Force-split every 2-staff <part> in a MusicXML string into two 1-staff <part>s."""
    root = ET.fromstring(xml_str)
    old_pl = root.find("part-list")
    sp_by_id: dict[str, ET.Element] = {}
    if old_pl is not None:
        for sp in old_pl.findall("score-part"):
            sp_by_id[sp.attrib.get("id", "")] = sp

    parts = list(root.findall("part"))
    has_multi = any(
        any((m.findtext("attributes/staves") or "").strip() == "2" for m in p.findall("measure"))
        for p in parts
    )
    if not has_multi:
        return xml_str

    new_pl = ET.Element("part-list")
    new_parts: list[ET.Element] = []
    idx = 1

    for p in parts:
        old_id = p.attrib.get("id", "")
        is_two = any((m.findtext("attributes/staves") or "").strip() == "2" for m in p.findall("measure"))
        src_sp = sp_by_id.get(old_id)
        if is_two:
            for st_no in (1, 2):
                new_id = f"P{idx}"
                idx += 1
                sp_el = copy.deepcopy(src_sp) if src_sp is not None else ET.Element("score-part")
                sp_el.attrib["id"] = new_id
                if sp_el.find("part-name") is None:
                    pn = ET.SubElement(sp_el, "part-name")
                    pn.text = f"Part {idx - 1}"
                new_pl.append(sp_el)

                split_p = _extract_staff_from_two_staff_part(p, st_no)
                split_p.attrib["id"] = new_id
                new_parts.append(split_p)
        else:
            new_id = f"P{idx}"
            idx += 1
            sp_el = copy.deepcopy(src_sp) if src_sp is not None else ET.Element("score-part")
            sp_el.attrib["id"] = new_id
            if sp_el.find("part-name") is None:
                pn = ET.SubElement(sp_el, "part-name")
                pn.text = f"Part {idx - 1}"
            new_pl.append(sp_el)

            kept_p = copy.deepcopy(p)
            kept_p.attrib["id"] = new_id
            new_parts.append(kept_p)

    pl_pos = list(root).index(old_pl) if old_pl is not None else 0
    if old_pl is not None:
        root.remove(old_pl)
    for p in parts:
        root.remove(p)
    root.insert(pl_pos, new_pl)
    for np in new_parts:
        root.append(np)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


_ALTO_PRESET_KEYS = {
    "gm_042_viola", "mx_viola_solo", "mx_viola_damore", "mx_viola_da_gamba",
    "mx_viola_pomposa", "mx_alto_trombone",
}
_BASS_PRESET_KEYS = {
    "gm_033_acoustic_bass", "gm_034_finger_bass", "gm_035_pick_bass",
    "gm_036_fretless_bass", "gm_037_slap_bass1", "gm_038_slap_bass2",
    "gm_039_synth_bass1", "gm_040_synth_bass2", "gm_043_cello",
    "gm_044_contrabass", "gm_048_timpani", "gm_058_trombone",
    "gm_059_tuba", "gm_071_bassoon",
    "mx_bassoon_1", "mx_bassoon_2", "mx_contrabassoon", "mx_sarrusophone",
    "mx_tenor_trombone", "mx_trombone_1", "mx_trombone_2", "mx_trombone_3",
    "mx_bass_trombone", "mx_contrabass_trombone", "mx_euphonium",
    "mx_baritone_horn", "mx_tuba_f", "mx_tuba_eb", "mx_contrabass_tuba",
    "mx_sousaphone", "mx_cimbasso", "mx_ophicleide", "mx_serpent", "mx_helicon",
    "mx_cello_solo", "mx_contrabass_5str", "mx_bass_viol", "mx_violone",
    "mx_octobass", "mx_5str_ebass", "mx_timpani_set", "mx_timpani_solo",
    "mx_bass_voice", "mx_bass_1", "mx_bass_2", "mx_baritone",
}
_PERC_PRESET_KEYS = {"gm_117_taiko_drum", "gm_119_synth_drum", "gm_120_reverse_cymbal"}


def get_preset_clefs(preset_key: str) -> list[tuple[str, str]]:
    """Return standard (sign, line) clef list for a preset key."""
    preset = _PRESET_MAP.get(preset_key)
    if not preset:
        return []
    return _preset_clefs(preset)


def _preset_clefs(preset: dict[str, Any]) -> list[tuple[str, str]]:
    if preset.get("staves") == 2 and preset.get("clefs"):
        return [(str(s), str(ln)) for _, s, ln in preset["clefs"]]
    key = str(preset.get("key", ""))
    if key in _ALTO_PRESET_KEYS:
        return [("C", "3")]
    if key in _BASS_PRESET_KEYS:
        return [("F", "4")]
    if key in _PERC_PRESET_KEYS or preset.get("category") in {"pc_symphonic", "pc_kit"}:
        return [("percussion", "2")]
    return [("G", "2")]


def _build_percussion_score_part(new_pid: str, preset: dict[str, Any]) -> ET.Element:
    """Build <score-part> with MIDI channel 10 for single-line unpitched percussion."""
    sp = ET.Element("score-part", id=new_pid)
    pn = ET.SubElement(sp, "part-name")
    pn.text = preset["part_name"]
    pa = ET.SubElement(sp, "part-abbreviation")
    pa.text = preset["abbr"]
    si = ET.SubElement(sp, "score-instrument", id=f"{new_pid}-I1")
    ET.SubElement(si, "instrument-name").text = preset["part_name"]
    ET.SubElement(si, "instrument-sound").text = "drum.snare-drum"
    mi = ET.SubElement(sp, "midi-instrument", id=f"{new_pid}-I1")
    ET.SubElement(mi, "midi-channel").text = "10"
    ET.SubElement(mi, "midi-unpitched").text = "39"
    return sp


def _convert_part_to_unpitched_percussion(src_part: ET.Element, new_pid: str) -> ET.Element:
    """Convert a single-staff pitched <part> into a 1-line rhythm-only unpitched percussion part."""
    part = copy.deepcopy(src_part)
    part.attrib["id"] = new_pid

    for m_idx, m in enumerate(part.findall("measure")):
        if m_idx == 0:
            attrs = m.find("attributes")
            if attrs is None:
                attrs = ET.Element("attributes")
                m.insert(0, attrs)
            _apply_transpose_to_attrs(attrs, None)
            for tag in ("key", "clef", "staff-details", "staves"):
                for old_el in list(attrs.findall(tag)):
                    attrs.remove(old_el)
            key_el = ET.SubElement(attrs, "key")
            ET.SubElement(key_el, "fifths").text = "0"
            clef_el = ET.SubElement(attrs, "clef")
            ET.SubElement(clef_el, "sign").text = "percussion"
            ET.SubElement(clef_el, "line").text = "2"
            sd_el = ET.SubElement(attrs, "staff-details")
            ET.SubElement(sd_el, "staff-lines").text = "1"
        else:
            for attrs in list(m.findall("attributes")):
                for tag in ("key", "clef", "staff-details", "staves"):
                    for old_el in list(attrs.findall(tag)):
                        attrs.remove(old_el)
                if len(attrs) == 0:
                    m.remove(attrs)

        for note in list(m.findall("note")):
            if note.find("chord") is not None:
                m.remove(note)
                continue
            for acc in list(note.findall("accidental")):
                note.remove(acc)
            for st_el in list(note.findall("staff")):
                note.remove(st_el)
            if note.find("rest") is not None:
                rest_el = note.find("rest")
                if rest_el is not None:
                    for ch in list(rest_el):
                        rest_el.remove(ch)
                continue
            pitch_el = note.find("pitch")
            if pitch_el is not None:
                idx = list(note).index(pitch_el)
                note.remove(pitch_el)
                up = ET.Element("unpitched")
                ET.SubElement(up, "display-step").text = "E"
                ET.SubElement(up, "display-octave").text = "4"
                note.insert(idx, up)
    return part


def apply_part_mapping(
    raw_xml: Path,
    out_xml: Path,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply preset instrument mapping, 2-staff merges, and 2-staff splits cleanly."""
    if not items:
        shutil.copy2(raw_xml, out_xml)
        parts_info = inspect_musicxml_parts(out_xml)
        return {
            "parts": len(parts_info),
            "measures_per_part": {p["id"]: p["measure_count"] for p in parts_info},
            "part_details": parts_info,
        }

    tree = ET.parse(raw_xml)
    root = tree.getroot()
    src_parts: dict[str, ET.Element] = {p.attrib["id"]: p for p in root.findall("part")}

    used_refs: list[str] = []
    for item in items:
        key = item.get("preset", "")
        if key not in _PRESET_MAP:
            raise ValueError(f"不支持的预设乐器: {key}")
        preset = _PRESET_MAP[key]
        srcs = list(item.get("source_parts") or [])
        if not srcs:
            raise ValueError("缺少源声部编号")
        for sid in srcs:
            _resolve_source_part(sid, src_parts)
            if sid in used_refs:
                raise ValueError(f"源声部 {sid} 被重复映射")
            used_refs.append(sid)
        if len(srcs) == 2 and preset["staves"] != 2:
            raise ValueError(f"合并两个声部时必须选择双行大谱表乐器，当前为: {preset['label']}")
        if len(srcs) > 2:
            raise ValueError("每次最多合并 2 个声部为双行大谱表")

    old_pl = root.find("part-list")
    pl_idx = list(root).index(old_pl) if old_pl is not None else 0
    if old_pl is not None:
        root.remove(old_pl)
    for old_p in root.findall("part"):
        root.remove(old_p)

    new_pl = ET.Element("part-list")
    root.insert(pl_idx, new_pl)

    new_parts: list[ET.Element] = []
    for idx, item in enumerate(items, start=1):
        new_pid = f"P{idx}"
        preset = _PRESET_MAP[item["preset"]]
        srcs = item["source_parts"]
        is_perc = bool(item.get("percussion"))
        if is_perc and len(srcs) == 1:
            new_pl.append(_build_percussion_score_part(new_pid, preset))
        else:
            new_pl.append(_build_score_part(new_pid, preset))
        if len(srcs) == 2:
            pa = _resolve_source_part(srcs[0], src_parts)
            pb = _resolve_source_part(srcs[1], src_parts)
            new_parts.append(_merge_two_parts(pa, pb, new_pid, preset))
        else:
            src_el = _resolve_source_part(srcs[0], src_parts)
            src_staves = 1
            m0 = src_el.find("measure")
            if m0 is not None:
                st_txt = m0.findtext("attributes/staves")
                if st_txt:
                    src_staves = max(1, int(st_txt))
            if preset["staves"] == 2 and src_staves != 2:
                raise ValueError(f"单行声部 {srcs[0]} 不能直接设为双行乐器 {preset['label']}，请配对另一个单行声部合并")
            if bool(item.get("collapse")) and src_staves == 2 and preset["staves"] == 1:
                built = _collapse_two_staff_to_single(src_el, new_pid, preset)
            else:
                built = _clone_single_part(src_el, new_pid, preset)
            if is_perc:
                built = _convert_part_to_unpitched_percussion(built, new_pid)
            new_parts.append(built)

    for np in new_parts:
        root.append(np)

    ET.indent(tree, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    parts_info = inspect_musicxml_parts(out_xml)
    return {
        "parts": len(parts_info),
        "measures_per_part": {p["id"]: p["measure_count"] for p in parts_info},
        "part_details": parts_info,
    }
