"""Offline MusicXML score analyzer for detecting likely OMR errors."""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_STEP_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Written (notated) MIDI pitch ranges (min_midi, max_midi, expected_clefs)
_INSTRUMENT_RULES: dict[str, tuple[int, int, tuple[str, ...]]] = {
    "piccolo": (62, 108, ("G2", "G2_8a")),       # D4 - C8
    "flute": (59, 98, ("G2",)),                  # B3 - D7
    "oboe": (58, 93, ("G2",)),                   # Bb3 - A6
    "clarinet": (52, 96, ("G2",)),               # E3 - C7
    "bassoon": (34, 79, ("F4", "C4")),           # Bb1 - G5
    "contrabassoon": (22, 62, ("F4", "F4_8b")),
    "horn": (41, 84, ("G2", "F4")),              # F2 - C6
    "trumpet": (54, 86, ("G2",)),                # F#3 - D6
    "trombone": (40, 79, ("F4", "C4", "C3")),
    "tuba": (26, 65, ("F4",)),                   # D1 - F4
    "timpani": (36, 65, ("F4",)),                # C2 - F4
    "xylophone": (53, 108, ("G2", "G2_8a")),     # F3 - C8
    "glockenspiel": (67, 108, ("G2", "G2_8a", "G2_15a")),
    "harp": (24, 103, ("G2", "F4")),
    "piano": (21, 108, ("G2", "F4")),
    "organ": (24, 103, ("G2", "F4")),
    "guitar": (40, 88, ("G2", "G2_8b")),
    "violin": (55, 100, ("G2",)),                # G3 - E7
    "viola": (48, 88, ("C3", "G2")),             # C3 - E6
    "cello": (36, 81, ("F4", "C4", "G2")),
    "contrabass": (28, 72, ("F4", "F4_8b", "C4", "G2")),  # E1 - C5
}


def _clef_code_from_el(cl: ET.Element) -> tuple[str, str, str, int]:
    """Return (clef_code, sign, line, octave_change) including _8a/_8b/_15a/_15b suffix."""
    sign = (cl.findtext("sign") or "").strip()
    line = (cl.findtext("line") or "").strip()
    oc_txt = (cl.findtext("clef-octave-change") or "").strip()
    oc = int(oc_txt) if oc_txt.lstrip("-").isdigit() else 0
    base = f"{sign}{line}"
    if oc == 1:
        code = f"{base}_8a"
    elif oc == -1:
        code = f"{base}_8b"
    elif oc == 2:
        code = f"{base}_15a"
    elif oc == -2:
        code = f"{base}_15b"
    elif oc != 0:
        code = f"{base}_{oc:+d}oct"
    else:
        code = base
    return code, sign, line, oc


def _clef_effective_mid_line(clef_code: str) -> int | None:
    base = clef_code.split("_", 1)[0]
    if base not in _CLEF_MID_LINE:
        return None
    mid = _CLEF_MID_LINE[base]
    if "_" in clef_code:
        suf = clef_code.split("_", 1)[1]
        if suf == "8a":
            mid += 7
        elif suf == "8b":
            mid -= 7
        elif suf == "15a":
            mid += 14
        elif suf == "15b":
            mid -= 14
        elif suf.endswith("oct"):
            try:
                mid += int(suf[:-3]) * 7
            except ValueError:
                pass
    return mid


def midi_to_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES[midi % 12]}{octave}"


def _match_rule(preset_key: str, part_name: str) -> tuple[int, int, tuple[str, ...]] | None:
    text = f"{preset_key} {part_name}".lower()
    if "contrabassoon" in text:
        return _INSTRUMENT_RULES["contrabassoon"]
    if "contrabass" in text or "double bass" in text:
        return _INSTRUMENT_RULES["contrabass"]
    if "piccolo" in text:
        return _INSTRUMENT_RULES["piccolo"]
    if "flute" in text:
        return _INSTRUMENT_RULES["flute"]
    if "oboe" in text or "cor anglais" in text or "english horn" in text:
        return _INSTRUMENT_RULES["oboe"]
    if "clarinet" in text:
        return _INSTRUMENT_RULES["clarinet"]
    if "bassoon" in text:
        return _INSTRUMENT_RULES["bassoon"]
    if "horn" in text:
        return _INSTRUMENT_RULES["horn"]
    if "trumpet" in text or "cornet" in text:
        return _INSTRUMENT_RULES["trumpet"]
    if "trombone" in text:
        return _INSTRUMENT_RULES["trombone"]
    if "tuba" in text:
        return _INSTRUMENT_RULES["tuba"]
    if "timpani" in text:
        return _INSTRUMENT_RULES["timpani"]
    if "xylophone" in text:
        return _INSTRUMENT_RULES["xylophone"]
    if "glockenspiel" in text:
        return _INSTRUMENT_RULES["glockenspiel"]
    if "harp" in text or "arpa" in text:
        return _INSTRUMENT_RULES["harp"]
    if "piano" in text:
        return _INSTRUMENT_RULES["piano"]
    if "organ" in text:
        return _INSTRUMENT_RULES["organ"]
    if "guitar" in text:
        return _INSTRUMENT_RULES["guitar"]
    if "violin" in text or "vln" in text:
        return _INSTRUMENT_RULES["violin"]
    if "viola" in text or "vla" in text:
        return _INSTRUMENT_RULES["viola"]
    if "cello" in text or "violoncello" in text or "vc." in text:
        return _INSTRUMENT_RULES["cello"]
    return None


def _note_midi(note_el: ET.Element) -> int | None:
    pitch = note_el.find("pitch")
    if pitch is None:
        return None
    step = (pitch.findtext("step") or "").strip().upper()
    oct_txt = (pitch.findtext("octave") or "").strip()
    if step not in _STEP_SEMITONE or not oct_txt.lstrip("-").isdigit():
        return None
    alt_txt = (pitch.findtext("alter") or "0").strip()
    try:
        alter = int(round(float(alt_txt)))
    except ValueError:
        alter = 0
    return (int(oct_txt) + 1) * 12 + _STEP_SEMITONE[step] + alter


def analyze_musicxml_errors(
    merged_xml_path: Path,
    part_mapping: list[dict[str, Any]] | None = None,
    page_ranges: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Scan merged.musicxml and return per-(measure, staff) suspected OMR errors."""
    if not merged_xml_path.exists():
        return {"issues": [], "total": 0}

    root = ET.parse(merged_xml_path).getroot()
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.get("id") or ""
        name = "".join(sp.findtext("part-name") or "").strip() or pid
        part_names[pid] = name

    issues_map: dict[tuple[int, int], dict[str, Any]] = {}
    strict_tuplet_measures: set[int] = set()
    relaxed_tuplet_candidates: list[tuple[int, int, str, int, str, str]] = []  # (m_num, s_idx, pid, s_no, lbl, reason)

    def add_issue(
        m_idx: int,
        s_idx: int,
        part_id: str,
        staff_no: int,
        label: str,
        reason: str,
        severity: str = "warn",
    ) -> None:
        key = (m_idx, s_idx)
        rec = issues_map.get(key)
        if rec is None:
            rec = {
                "measure_index": m_idx,
                "staff_index": s_idx,
                "part_id": part_id,
                "staff_no": staff_no,
                "label": label,
                "reasons": [],
                "severity": severity,
            }
            issues_map[key] = rec
        if reason not in rec["reasons"]:
            if "连音" in reason:
                rec["reasons"].insert(0, reason)
            else:
                rec["reasons"].append(reason)
        if severity == "error":
            rec["severity"] = "error"

    global_staff_cursor = 0
    parts = root.findall("part")
    for p_idx, part_el in enumerate(parts):
        part_id = part_el.get("id") or f"P{p_idx + 1}"
        base_name = part_names.get(part_id, part_id)
        preset_key = ""
        if part_mapping and p_idx < len(part_mapping):
            preset_key = str(part_mapping[p_idx].get("preset") or "")
        rule = _match_rule(preset_key, base_name)

        measures = part_el.findall("measure")
        n_staves = 1
        for m in measures[:3]:
            st_el = m.find("attributes/staves")
            if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                n_staves = max(n_staves, int(st_el.text.strip()))

        staff_base = global_staff_cursor + 1
        global_staff_cursor += n_staves

        cur_div = 1
        cur_beats = 4
        cur_beat_type = 4
        cur_clefs: dict[int, str] = {}
        is_perc_part = ("percussion" in preset_key.lower()) or ("drum" in base_name.lower()) or ("cymbal" in base_name.lower()) or ("tambourine" in base_name.lower())

        # Per-(staff_no, voice) tracking for leap & tie checks
        last_melodic: dict[tuple[int, str], list[tuple[int, int]]] = {}  # (staff, voice) -> [(measure_idx, midi)]
        open_ties: dict[tuple[int, str], set[int]] = {}  # (staff, voice) -> set of midi pitches waiting for tie stop

        for m_i, m_el in enumerate(measures):
            m_num = m_i + 1
            attr = m_el.find("attributes")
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
                        cur_beat_type = int(bt_txt)
                for cl in attr.findall("clef"):
                    s_no = int((cl.get("number") or "1").strip() or "1")
                    clef_code, sign, line, _oc = _clef_code_from_el(cl)
                    cur_clefs[s_no] = clef_code
                    if sign.lower() == "percussion":
                        is_perc_part = True

                    # Rule 1: unexpected clef for fixed-clef instruments (including measure 1)
                    if not is_perc_part and rule is not None:
                        expected_clefs = rule[2]
                        if expected_clefs and clef_code not in expected_clefs and sign.lower() != "percussion":
                            s_idx = staff_base + min(s_no - 1, n_staves - 1)
                            lbl = f"{base_name} ({'上/右手' if s_no == 1 else '下/左手'})" if n_staves == 2 else base_name
                            add_issue(
                                m_num,
                                s_idx,
                                part_id,
                                s_no,
                                lbl,
                                f"疑似谱号误判（出现 {clef_code}，常见为 {'/'.join(expected_clefs)}）",
                                severity="error",
                            )

            expected_dur = cur_div * cur_beats * (4.0 / cur_beat_type)
            voice_durs: dict[tuple[int, str], int] = {}
            voice_measure_rest: dict[tuple[int, str], bool] = {}
            first_notes_in_measure: dict[tuple[int, str], set[int]] = {}
            first_tie_stops_in_measure: dict[tuple[int, str], set[int]] = {}
            end_tie_starts: dict[tuple[int, str], set[int]] = {}

            for ch in list(m_el):
                if ch.tag != "note":
                    continue
                if ch.find("grace") is not None:
                    continue
                st_txt = (ch.findtext("staff") or "1").strip()
                s_no = int(st_txt) if st_txt.isdigit() else 1
                s_no = max(1, min(s_no, n_staves))
                s_idx = staff_base + (s_no - 1)
                lbl = f"{base_name} ({'上/右手' if s_no == 1 else '下/左手'})" if n_staves == 2 else base_name
                voice = (ch.findtext("voice") or "1").strip() or "1"
                sv_key = (s_no, voice)

                rest_el = ch.find("rest")
                if rest_el is not None and rest_el.get("measure") == "yes":
                    voice_measure_rest[sv_key] = True

                is_chord = ch.find("chord") is not None
                if not is_chord:
                    d_txt = (ch.findtext("duration") or "0").strip()
                    if d_txt.isdigit():
                        voice_durs[sv_key] = voice_durs.get(sv_key, 0) + int(d_txt)

                if ch.find("unpitched") is not None:
                    is_perc_part = True
                    continue

                midi = _note_midi(ch)
                if midi is None:
                    continue

                # Track tie start/stop across barline
                ties = {t.get("type") for t in ch.findall("tie")}
                if sv_key not in first_notes_in_measure:
                    first_notes_in_measure[sv_key] = set()
                    first_tie_stops_in_measure[sv_key] = set()
                if not is_chord or len(first_notes_in_measure[sv_key]) < 8:
                    first_notes_in_measure[sv_key].add(midi)
                    if "stop" in ties:
                        first_tie_stops_in_measure[sv_key].add(midi)

                if "start" in ties:
                    end_tie_starts.setdefault(sv_key, set()).add(midi)
                elif "stop" in ties:
                    end_tie_starts.get(sv_key, set()).discard(midi)

                # Rule 2: instrument pitch range check
                if not is_perc_part and rule is not None:
                    min_m, max_m, _ = rule
                    if midi < min_m or midi > max_m:
                        add_issue(
                            m_num,
                            s_idx,
                            part_id,
                            s_no,
                            lbl,
                            f"音域越界（{midi_to_name(midi)} 超出 {midi_to_name(min_m)}–{midi_to_name(max_m)}）",
                            severity="error",
                        )

                # Rule 3: isolated extreme melodic leap (>= 22 semitones and immediately jumps back)
                if not is_perc_part and not is_chord:
                    hist = last_melodic.setdefault(sv_key, [])
                    hist.append((m_num, midi))
                    if len(hist) >= 3:
                        m0, p0 = hist[-3]
                        m1, p1 = hist[-2]
                        m2, p2 = hist[-1]
                        jump1 = p1 - p0
                        jump2 = p2 - p1
                        if abs(jump1) >= 22 and (jump1 * jump2 < 0) and abs(jump2) >= 14:
                            target_s_idx = staff_base + (s_no - 1)
                            add_issue(
                                m1,
                                target_s_idx,
                                part_id,
                                s_no,
                                lbl,
                                f"孤立极端大跳（{midi_to_name(p0)} → {midi_to_name(p1)} → {midi_to_name(p2)}）",
                                severity="warn",
                            )
                    if len(hist) > 6:
                        del hist[:-4]

            # Rule 4: check open ties from previous measure
            for sv_key, prev_ties in list(open_ties.items()):
                if not prev_ties:
                    continue
                s_no, _ = sv_key
                s_idx = staff_base + (s_no - 1)
                lbl = f"{base_name} ({'上/右手' if s_no == 1 else '下/左手'})" if n_staves == 2 else base_name
                got_stops = first_tie_stops_in_measure.get(sv_key, set())
                got_notes = first_notes_in_measure.get(sv_key, set())
                missing = [p for p in prev_ties if p not in got_stops and p not in got_notes]
                if missing:
                    names = "、".join(midi_to_name(x) for x in sorted(missing))
                    add_issue(
                        m_num,
                        s_idx,
                        part_id,
                        s_no,
                        lbl,
                        f"跨小节延音线未接上（前一小节延音 {names}）",
                        severity="warn",
                    )
            open_ties = end_tie_starts

            # Rule 5: measure duration conservation (skip measure 1 and last measure to allow anacrusis)
            if 0 < m_i < len(measures) - 1:
                for sv_key, actual_dur in voice_durs.items():
                    if voice_measure_rest.get(sv_key):
                        continue
                    if actual_dur <= 0:
                        continue
                    if abs(actual_dur - expected_dur) > 0.5:
                        s_no, voice = sv_key
                        s_idx = staff_base + (s_no - 1)
                        lbl = f"{base_name} ({'上/右手' if s_no == 1 else '下/左手'})" if n_staves == 2 else base_name
                        actual_beats = actual_dur / max(1, cur_div) * (cur_beat_type / 4.0)
                        add_issue(
                            m_num,
                            s_idx,
                            part_id,
                            s_no,
                            lbl,
                            f"拍数不符（第 {voice} 声部实测 {actual_beats:g} 拍，拍号 {cur_beats}/{cur_beat_type}）",
                            severity="error",
                        )

            # Rule 6: suspected irregular tuplet cramming (e.g. 3/2 mixed with 6/4 or 5/4, or squished note)
            by_sv_tms: dict[tuple[int, str], list[tuple[int, int] | None]] = {}
            by_sv_squished: dict[tuple[int, str], bool] = {}
            _type_q = {"whole": 4.0, "half": 2.0, "quarter": 1.0, "eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625}
            for ch in list(m_el):
                if ch.tag != "note" or ch.find("grace") is not None or ch.find("chord") is not None or ch.find("rest") is not None:
                    continue
                st_txt = (ch.findtext("staff") or "1").strip()
                s_no = max(1, min(int(st_txt) if st_txt.isdigit() else 1, n_staves))
                voice = (ch.findtext("voice") or "1").strip()
                sv_key = (s_no, voice)
                tm_el = ch.find("time-modification")
                tm_val: tuple[int, int] | None = None
                if tm_el is not None:
                    a_t = (tm_el.findtext("actual-notes") or "").strip()
                    n_t = (tm_el.findtext("normal-notes") or "").strip()
                    if a_t.isdigit() and n_t.isdigit():
                        tm_val = (int(a_t), int(n_t))
                by_sv_tms.setdefault(sv_key, []).append(tm_val)
                if tm_val is None:
                    typ = (ch.findtext("type") or "").strip()
                    d_t = (ch.findtext("duration") or "0").strip()
                    if typ in _type_q and d_t.isdigit():
                        dots = len(ch.findall("dot"))
                        exp_q = _type_q[typ] * (2.0 - 1.0 / (2**dots))
                        act_q = int(d_t) / max(1, cur_div)
                        if abs(act_q - exp_q) > 0.05:
                            by_sv_squished[sv_key] = True

            for sv_key, tm_list in by_sv_tms.items():
                non_none = [t for t in tm_list if t is not None]
                distinct = set(non_none)
                s_no, _voice = sv_key
                s_idx = staff_base + (s_no - 1)
                lbl = f"{base_name} ({'上/右手' if s_no == 1 else '下/左手'})" if n_staves == 2 else base_name
                if len(distinct) >= 2 or (len(non_none) >= 5 and by_sv_squished.get(sv_key)):
                    strict_tuplet_measures.add(m_num)
                    ratios = "、".join(f"{a}:{n}" for a, n in sorted(distinct))
                    add_issue(
                        m_num,
                        s_idx,
                        part_id,
                        s_no,
                        lbl,
                        f"疑似非常规连音凑数（混用 {ratios}，可用「连音标定」修复）",
                        severity="warn",
                    )
                else:
                    # Also record pages that already contain >=5-note irregular tuplets (e.g. already calibrated 7-tuplets)
                    if any(a >= 5 for a, _n in distinct):
                        strict_tuplet_measures.add(m_num)
                    # Collect relaxed candidates (e.g. 6-note 3:2 triplet runs like 3+3) — only emitted if this page has strict tuplet errors!
                    if len(non_none) >= 5 and all(a == 3 and n == 2 for a, n in distinct):
                        relaxed_tuplet_candidates.append(
                            (
                                m_num,
                                s_idx,
                                part_id,
                                s_no,
                                lbl,
                                f"同页检出非常规连音，疑似漏音假三连音（{len(non_none)} 音 3:2，可用「连音标定」核对）",
                            )
                        )

    # Rule 6b: Page-level adaptive relaxed tuplet detection — ONLY emit on pages that had >= 1 strict tuplet hit!
    if relaxed_tuplet_candidates and strict_tuplet_measures:
        active_pages: list[tuple[int, int]] = []
        if page_ranges:
            for p_start, p_end in page_ranges:
                if any(p_start <= m <= p_end for m in strict_tuplet_measures):
                    active_pages.append((p_start, p_end))
        else:
            # Fallback if page_ranges not supplied: only within ±10 measures of a strict tuplet hit
            for m in strict_tuplet_measures:
                active_pages.append((max(1, m - 10), m + 10))
        for m_num, s_idx, pid, s_no, lbl, reason in relaxed_tuplet_candidates:
            if any(ps <= m_num <= pe for ps, pe in active_pages):
                add_issue(m_num, s_idx, pid, s_no, lbl, reason, severity="warn")

    issues = sorted(issues_map.values(), key=lambda x: (x["measure_index"], x["staff_index"]))
    return {"issues": issues, "total": len(issues)}


_DIATONIC_STEPS = ["C", "D", "E", "F", "G", "A", "B"]
_CLEF_MID_LINE = {
    "G2": 34, "G1": 36,
    "F4": 22, "F3": 24, "F5": 20,
    "C1": 32, "C2": 30, "C3": 28, "C4": 26, "C5": 24,
}
_SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
_FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]
_ACCID_TEXT_TO_ALTER = {
    "sharp": 1,
    "flat": -1,
    "natural": 0,
    "double-sharp": 2,
    "flat-flat": -2,
    "natural-sharp": 1,
    "natural-flat": -1,
}


def _key_alter_for_step(fifths: int, step: str) -> int:
    if fifths > 0:
        return 1 if step in _SHARP_ORDER[: min(7, fifths)] else 0
    if fifths < 0:
        return -1 if step in _FLAT_ORDER[: min(7, -fifths)] else 0
    return 0


def fix_unexpected_clefs(
    merged_xml_path: Path,
    prev_xml_path: Path | None = None,
    part_mapping: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Safely fix clearly impossible clefs (e.g. F4 on Violin/Viola) until the next valid clef,
    preserving staff line/space positions and recalculating key-signature accidentals."""
    if not merged_xml_path.exists():
        raise FileNotFoundError("找不到 merged.musicxml")

    tree = ET.parse(merged_xml_path)
    root = tree.getroot()
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.get("id") or ""
        part_names[pid] = "".join(sp.findtext("part-name") or "").strip() or pid

    fixed_spans: list[dict[str, Any]] = []
    total_notes_shifted = 0

    parts = root.findall("part")
    for p_idx, part_el in enumerate(parts):
        part_id = part_el.get("id") or f"P{p_idx + 1}"
        base_name = part_names.get(part_id, part_id)
        preset_key = ""
        if part_mapping and p_idx < len(part_mapping):
            preset_key = str(part_mapping[p_idx].get("preset") or "")
        rule = _match_rule(preset_key, base_name)
        is_perc_part = (
            ("percussion" in preset_key.lower())
            or ("drum" in base_name.lower())
            or ("cymbal" in base_name.lower())
            or ("tambourine" in base_name.lower())
        )
        if is_perc_part or rule is None or not rule[2]:
            continue

        expected_clefs = rule[2]
        target_clef = expected_clefs[0]
        if target_clef not in _CLEF_MID_LINE:
            continue
        target_sign, target_line = target_clef[0], target_clef[1:]

        measures = part_el.findall("measure")
        n_staves = 1
        for m in measures[:3]:
            st_el = m.find("attributes/staves")
            if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                n_staves = max(n_staves, int(st_el.text.strip()))
        # Skip 2-staff grand staves (piano/harp) where both G2 and F4 are valid
        if n_staves >= 2:
            continue

        cur_fifths = 0
        active_shift: tuple[str, str, int] | None = None  # (bad_clef, target_clef, diatonic_delta)
        cur_span_rec: dict[str, Any] | None = None

        for m_i, m_el in enumerate(measures):
            m_num = m_i + 1
            attr = m_el.find("attributes")
            if attr is not None:
                f_txt = (attr.findtext("key/fifths") or "").strip()
                if f_txt.lstrip("-").isdigit():
                    cur_fifths = int(f_txt)

                for cl in attr.findall("clef"):
                    clef_code, sign, line, _oc = _clef_code_from_el(cl)
                    if sign.lower() == "percussion":
                        active_shift = None
                        cur_span_rec = None
                        continue
                    if clef_code in expected_clefs:
                        # Reached a valid clef (e.g. next page restored G2) -> stop shifting!
                        active_shift = None
                        cur_span_rec = None
                    elif _clef_effective_mid_line(clef_code) is not None:
                        # Prefer keeping the same base clef (e.g. G2_15a -> G2) if valid for this instrument
                        base_c = f"{sign}{line}"
                        chosen_target = base_c if base_c in expected_clefs else target_clef
                        t_base = chosen_target.split("_", 1)[0]
                        t_sign, t_line = t_base[0], t_base[1:]
                        s_el = cl.find("sign")
                        l_el = cl.find("line")
                        if s_el is not None:
                            s_el.text = t_sign
                        if l_el is not None:
                            l_el.text = t_line
                        for oc_el in list(cl.findall("clef-octave-change")):
                            cl.remove(oc_el)
                        old_mid = _clef_effective_mid_line(clef_code)
                        new_mid = _clef_effective_mid_line(chosen_target)
                        if old_mid is None or new_mid is None:
                            continue
                        delta = new_mid - old_mid
                        active_shift = (clef_code, chosen_target, delta)
                        cur_span_rec = {
                            "part_id": part_id,
                            "label": base_name,
                            "from_clef": clef_code,
                            "to_clef": chosen_target,
                            "start_measure": m_num,
                            "end_measure": m_num,
                            "notes_shifted": 0,
                        }
                        fixed_spans.append(cur_span_rec)

            if active_shift is None:
                continue

            _bad_c, _tgt_c, delta = active_shift
            if cur_span_rec is not None:
                cur_span_rec["end_measure"] = m_num

            bar_accid: dict[tuple[str, int], int] = {}
            for ch in list(m_el):
                if ch.tag != "note" or ch.find("rest") is not None:
                    continue
                pitch = ch.find("pitch")
                if pitch is None:
                    continue
                step = (pitch.findtext("step") or "").strip().upper()
                oct_txt = (pitch.findtext("octave") or "").strip()
                if step not in _DIATONIC_STEPS or not oct_txt.lstrip("-").isdigit():
                    continue
                old_dia = int(oct_txt) * 7 + _DIATONIC_STEPS.index(step)
                new_dia = old_dia + delta
                new_oct, new_s_idx = divmod(new_dia, 7)
                new_step = _DIATONIC_STEPS[new_s_idx]

                s_el = pitch.find("step")
                o_el = pitch.find("octave")
                if s_el is not None:
                    s_el.text = new_step
                if o_el is not None:
                    o_el.text = str(new_oct)

                # Recompute <alter> from explicit <accidental> or current key signature
                acc_txt = (ch.findtext("accidental") or "").strip().lower()
                if acc_txt in _ACCID_TEXT_TO_ALTER:
                    new_alter = _ACCID_TEXT_TO_ALTER[acc_txt]
                    bar_accid[(new_step, new_oct)] = new_alter
                elif (new_step, new_oct) in bar_accid:
                    new_alter = bar_accid[(new_step, new_oct)]
                else:
                    new_alter = _key_alter_for_step(cur_fifths, new_step)

                alt_el = pitch.find("alter")
                if new_alter == 0:
                    if alt_el is not None:
                        pitch.remove(alt_el)
                else:
                    if alt_el is None:
                        alt_el = ET.Element("alter")
                        # Insert right after <step>
                        p_children = list(pitch)
                        ins = p_children.index(s_el) + 1 if s_el in p_children else 1
                        pitch.insert(ins, alt_el)
                    alt_el.text = str(new_alter)

                total_notes_shifted += 1
                if cur_span_rec is not None:
                    cur_span_rec["notes_shifted"] += 1

    if fixed_spans:
        if prev_xml_path is not None:
            shutil.copy2(merged_xml_path, prev_xml_path)
        from app.step4_omr.schema import safe_replace, unique_tmp_path

        tmp_xml = unique_tmp_path(merged_xml_path)
        tree.write(tmp_xml, encoding="utf-8", xml_declaration=True)
        safe_replace(tmp_xml, merged_xml_path)

    return {
        "fixed_spans": fixed_spans,
        "fixed_count": len(fixed_spans),
        "notes_shifted": total_notes_shifted,
    }
