"""MusicXML concert-pitch note geometry, soft Non-Chord-Tone (NCT) weighting,
cross-bar pedal detection, and direct 88-key piano-roll extraction.

Pure lxml + numpy (zero music21 / miditoolkit dependency). Supports .musicxml, .xml, and .mxl.
"""
from __future__ import annotations

import bisect
import math
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lxml import etree

STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FIFTHS_MAJOR_PC = {
    -7: 11, -6: 6, -5: 1, -4: 8, -3: 3, -2: 10, -1: 5,
    0: 0, 1: 7, 2: 2, 3: 9, 4: 4, 5: 11, 6: 6, 7: 1,
}


@dataclass
class WeightedNote:
    part_id: str
    voice: str
    onset_qb: float
    offset_qb: float
    dur_qb: float
    midi: int
    pc: int
    tie_stop: bool
    nct_tag: str = "core"  # 'core' | 'PT' | 'NT' | 'SUS' | 'APP'
    weight: float = 1.0


def parse_musicxml_root(xml_path: Path) -> etree._Element:
    """Parse .musicxml, .xml, or compressed .mxl cleanly into an lxml root element."""
    p = Path(xml_path)
    if p.suffix.lower() == ".mxl":
        with zipfile.ZipFile(p, "r") as zf:
            xml_name = None
            if "META-INF/container.xml" in zf.namelist():
                c_root = etree.fromstring(zf.read("META-INF/container.xml"))
                rf = c_root.find(".//{*}rootfile")
                if rf is not None and rf.get("full-path"):
                    xml_name = rf.get("full-path")
            if not xml_name:
                cands = [n for n in zf.namelist() if n.lower().endswith((".musicxml", ".xml")) and not n.startswith("META-INF/")]
                if not cands:
                    raise ValueError(f"MXL 压缩包中未找到 MusicXML 正文: {p.name}")
                xml_name = cands[0]
            return etree.fromstring(zf.read(xml_name))
    parser = etree.XMLParser(recover=True, remove_comments=True)
    return etree.parse(str(p), parser).getroot()


def extract_score_meta(xml_path: Path) -> dict[str, Any]:
    """Extract lightweight score metadata: part count, measure map (onset/offset/length), initial key/time."""
    root = parse_musicxml_root(xml_path)
    parts = root.findall(".//part")
    measures: list[dict[str, Any]] = []
    init_fifths = 0
    init_mode = "major"
    init_time = "4/4"
    total_qb = 0.0

    if parts:
        p0 = parts[0]
        divs = 1
        m_start = 0.0
        cur_beats, cur_btype = 4, 4
        got_key = False
        got_time = False
        for m_idx, m in enumerate(p0.findall("measure"), 1):
            cur = 0.0
            max_cur = 0.0
            for el in m:
                tag = el.tag.rsplit("}", 1)[-1]
                if tag == "attributes":
                    d = el.find("divisions")
                    if d is not None and d.text:
                        try:
                            divs = max(1, int(float(d.text)))
                        except ValueError:
                            pass
                    if not got_key:
                        k_el = el.find("key")
                        if k_el is not None:
                            ft = k_el.findtext("fifths")
                            if ft is not None:
                                try:
                                    init_fifths = int(float(ft))
                                    got_key = True
                                except ValueError:
                                    pass
                            mt = (k_el.findtext("mode") or "").strip().lower()
                            if mt in ("major", "minor"):
                                init_mode = mt
                    ts = el.find("time")
                    if ts is not None:
                        b, bt = ts.findtext("beats"), ts.findtext("beat-type")
                        if b and bt and b.isdigit() and bt.isdigit():
                            cur_beats, cur_btype = int(b), int(bt)
                            if not got_time:
                                init_time = f"{cur_beats}/{cur_btype}"
                                got_time = True
                elif tag == "backup":
                    cur = max(0.0, cur - float(el.findtext("duration", "0")) / divs)
                elif tag == "forward":
                    cur += float(el.findtext("duration", "0")) / divs
                    max_cur = max(max_cur, cur)
                elif tag == "note":
                    if el.find("grace") is not None:
                        continue
                    dur = float(el.findtext("duration", "0")) / divs
                    if el.find("chord") is None:
                        cur += dur
                        max_cur = max(max_cur, cur)
            nom_len = cur_beats * (4.0 / cur_btype)
            m_len = max_cur if max_cur > 0 else nom_len
            measures.append({
                "index": m_idx,
                "number": str(m.get("number") or m_idx),
                "onset_qb": round(m_start, 4),
                "offset_qb": round(m_start + m_len, 4),
                "dur_qb": round(m_len, 4),
                "beats": cur_beats,
                "beat_type": cur_btype,
            })
            m_start += m_len
        total_qb = round(m_start, 4)

    title = (
        (root.findtext(".//work/work-title") or "").strip()
        or (root.findtext(".//movement-title") or "").strip()
        or xml_path.stem
    )
    return {
        "title": title,
        "parts_count": len(parts),
        "measures_count": len(measures),
        "total_qb": total_qb,
        "initial_fifths": init_fifths,
        "initial_key_pc": FIFTHS_MAJOR_PC.get(init_fifths, 0),
        "initial_mode": init_mode,
        "initial_time": init_time,
        "measures": measures,
    }


def extract_xml_note_geometry(xml_path: Path) -> tuple[list[tuple[float, float, int, int, bool]], set[float]]:
    """Extract concert-pitch sounding notes (onset, offset, midi, pc, is_tie_stop) and barlines."""
    root = parse_musicxml_root(xml_path)
    notes: list[tuple[float, float, int, int, bool]] = []
    barlines: set[float] = set()
    for p_idx, part in enumerate(root.findall(".//part")):
        divs = 1
        transpose_semi = 0
        m_start = 0.0
        cur_beats, cur_btype = 4, 4
        for m in part.findall("measure"):
            if p_idx == 0:
                barlines.add(round(m_start, 4))
            cur = 0.0
            last_on = 0.0
            max_cur = 0.0
            for el in m:
                tag = el.tag.rsplit("}", 1)[-1]
                if tag == "attributes":
                    d = el.find("divisions")
                    if d is not None and d.text:
                        divs = max(1, int(float(d.text)))
                    t_el = el.find("transpose")
                    if t_el is not None:
                        chrom = int(float(t_el.findtext("chromatic", "0")))
                        oct_ch = int(float(t_el.findtext("octave-change", "0")))
                        transpose_semi = chrom + 12 * oct_ch
                    ts = el.find("time")
                    if ts is not None:
                        b, bt = ts.findtext("beats"), ts.findtext("beat-type")
                        if b and bt and b.isdigit() and bt.isdigit():
                            cur_beats, cur_btype = int(b), int(bt)
                elif tag == "backup":
                    cur = max(0.0, cur - float(el.findtext("duration", "0")) / divs)
                elif tag == "forward":
                    cur += float(el.findtext("duration", "0")) / divs
                    max_cur = max(max_cur, cur)
                elif tag == "note":
                    if el.find("grace") is not None:
                        continue
                    dur = float(el.findtext("duration", "0")) / divs
                    is_ch = el.find("chord") is not None
                    on = last_on if is_ch else cur
                    p = el.find("pitch")
                    if p is not None and dur > 0:
                        step = p.findtext("step", "C")
                        alt = int(float(p.findtext("alter", "0")))
                        octv = int(float(p.findtext("octave", "4")))
                        midi = (octv + 1) * 12 + STEP_PC.get(step, 0) + alt + transpose_semi
                        tie_stop = any(t.get("type") == "stop" for t in el.findall("tie"))
                        notes.append((round(m_start + on, 4), round(m_start + on + dur, 4), midi, midi % 12, tie_stop))
                    if not is_ch:
                        last_on = cur
                        cur += dur
                        max_cur = max(max_cur, cur)
            nom_len = cur_beats * (4.0 / cur_btype)
            m_start += max_cur if max_cur > 0 else nom_len
    return notes, barlines


def build_concert_pianoroll(xml_path: Path, resolution: int = 12) -> tuple[np.ndarray | None, float]:
    """Build binary 88-key (A0=21..C8=108) concert-pitch piano roll directly from MusicXML."""
    notes, _ = extract_xml_note_geometry(xml_path)
    if not notes:
        return None, 0.0
    last_end = max(n[1] for n in notes)
    total_frames = max(1, math.ceil(last_end * resolution))
    pr = np.zeros((88, total_frames), dtype=np.int8)
    for on_qb, off_qb, midi, _pc, _ts in notes:
        row = midi - 21
        if 0 <= row < 88:
            s_f = max(0, math.floor(on_qb * resolution))
            e_f = min(total_frames, math.ceil(off_qb * resolution))
            if e_f > s_f:
                pr[row, s_f:e_f] = 1
    return pr, last_end


def extract_weighted_notes(xml_path: Path) -> tuple[list[WeightedNote], set[float]]:
    """Extract concert-pitch notes grouped by (part, voice) and compute soft NCT weights.

    Collapses consecutive same-pitch runs before NT/PT detection so re-articulated neighbor
    and passing figures (e.g. dotted-16th + 32nd B -> A# -> A# -> B) are classified cleanly.
    """
    root = parse_musicxml_root(xml_path)
    by_voice: dict[tuple[str, str], list[WeightedNote]] = defaultdict(list)
    barlines: set[float] = set()

    for p_idx, part in enumerate(root.findall(".//part")):
        pid = part.get("id", f"P{p_idx + 1}")
        divs = 1
        transpose_semi = 0
        m_start = 0.0
        cur_beats, cur_btype = 4, 4
        for m in part.findall("measure"):
            if p_idx == 0:
                barlines.add(round(m_start, 4))
            cur = 0.0
            last_on = 0.0
            max_cur = 0.0
            for el in m:
                tag = el.tag.rsplit("}", 1)[-1]
                if tag == "attributes":
                    d = el.find("divisions")
                    if d is not None and d.text:
                        divs = max(1, int(float(d.text)))
                    t_el = el.find("transpose")
                    if t_el is not None:
                        chrom = int(float(t_el.findtext("chromatic", "0")))
                        oct_ch = int(float(t_el.findtext("octave-change", "0")))
                        transpose_semi = chrom + 12 * oct_ch
                    ts = el.find("time")
                    if ts is not None:
                        b, bt = ts.findtext("beats"), ts.findtext("beat-type")
                        if b and bt and b.isdigit() and bt.isdigit():
                            cur_beats, cur_btype = int(b), int(bt)
                elif tag == "backup":
                    cur = max(0.0, cur - float(el.findtext("duration", "0")) / divs)
                elif tag == "forward":
                    cur += float(el.findtext("duration", "0")) / divs
                    max_cur = max(max_cur, cur)
                elif tag == "note":
                    if el.find("grace") is not None:
                        continue
                    dur = float(el.findtext("duration", "0")) / divs
                    is_ch = el.find("chord") is not None
                    on = last_on if is_ch else cur
                    voice = el.findtext("voice", "1")
                    p = el.find("pitch")
                    if p is not None and dur > 0:
                        step = p.findtext("step", "C")
                        alt = int(float(p.findtext("alter", "0")))
                        octv = int(float(p.findtext("octave", "4")))
                        midi = (octv + 1) * 12 + STEP_PC.get(step, 0) + alt + transpose_semi
                        tie_stop = any(t.get("type") == "stop" for t in el.findall("tie"))
                        wn = WeightedNote(
                            part_id=pid,
                            voice=voice,
                            onset_qb=round(m_start + on, 4),
                            offset_qb=round(m_start + on + dur, 4),
                            dur_qb=round(dur, 4),
                            midi=midi,
                            pc=midi % 12,
                            tie_stop=tie_stop,
                        )
                        by_voice[(pid, voice)].append(wn)
                    if not is_ch:
                        last_on = cur
                        cur += dur
                        max_cur = max(max_cur, cur)
            nom_len = cur_beats * (4.0 / cur_btype)
            m_start += max_cur if max_cur > 0 else nom_len

    all_notes: list[WeightedNote] = []
    for _key, seq in by_voice.items():
        seq.sort(key=lambda x: (x.onset_qb, x.midi))
        runs: list[list[WeightedNote]] = []
        for n in seq:
            if (
                runs
                and runs[-1][-1].midi == n.midi
                and abs(n.onset_qb - runs[-1][-1].offset_qb) <= 0.12
            ):
                runs[-1].append(n)
            else:
                runs.append([n])

        for ri, run in enumerate(runs):
            r_on = run[0].onset_qb
            r_off = run[-1].offset_qb
            r_dur = round(r_off - r_on, 4)
            r_midi = run[0].midi
            r_onbeat = abs(r_on - round(r_on)) < 1e-3

            prev_run = runs[ri - 1] if ri > 0 and abs(runs[ri - 1][-1].offset_qb - r_on) <= 0.12 else None
            next_run = runs[ri + 1] if ri + 1 < len(runs) and abs(r_off - runs[ri + 1][0].onset_qb) <= 0.12 else None

            run_tag = "core"
            if (
                not r_onbeat
                and r_dur <= 0.75
                and prev_run is not None
                and next_run is not None
                and prev_run[0].midi == next_run[0].midi
                and abs(r_midi - prev_run[0].midi) in (1, 2)
            ):
                run_tag = "NT"
            elif (
                not r_onbeat
                and r_dur <= 0.65
                and prev_run is not None
                and next_run is not None
            ):
                d1 = r_midi - prev_run[0].midi
                d2 = next_run[0].midi - r_midi
                if d1 in (-2, -1, 1, 2) and d2 in (-2, -1, 1, 2) and (d1 * d2 > 0):
                    run_tag = "PT"

            for idx_in_run, n in enumerate(run):
                is_downbeat = round(n.onset_qb, 4) in barlines
                is_onbeat = abs(n.onset_qb - round(n.onset_qb)) < 1e-3
                if is_downbeat or n.dur_qb >= 1.0:
                    w = 1.0
                elif is_onbeat:
                    w = 0.85
                else:
                    w = 0.55

                tag = run_tag
                if tag == "NT":
                    w *= 0.25
                elif tag == "PT":
                    w *= 0.30
                else:
                    is_last = idx_in_run == len(run) - 1
                    if (
                        (n.tie_stop or idx_in_run > 0)
                        and is_last
                        and next_run is not None
                        and (n.midi - next_run[0].midi) in (1, 2)
                    ):
                        tag = "SUS"
                        w *= 0.45
                    elif (
                        idx_in_run == 0
                        and is_onbeat
                        and r_dur <= 1.0
                        and prev_run is not None
                        and next_run is not None
                        and abs(r_midi - prev_run[0].midi) >= 3
                        and abs(next_run[0].midi - r_midi) in (1, 2)
                    ):
                        tag = "APP"
                        w *= 0.65

                n.nct_tag = tag
                n.weight = round(max(0.15, w), 3)
                all_notes.append(n)

    return all_notes, barlines


def detect_pedal_bars(notes: list[WeightedNote], barlines: set[float]) -> dict[float, int]:
    """Detect cross-bar bass pedal points (bar_onset_qb -> pedal_pc) in O(N + B) time."""
    bars = sorted(barlines)
    if len(bars) < 2:
        return {}
    n_bars = len(bars)
    low_at_bar: list[WeightedNote | None] = [None] * n_bars
    nt_pcs_at_bar: list[set[int]] = [set() for _ in range(n_bars)]

    for n in notes:
        if n.midi <= 60:
            i0 = bisect.bisect_left(bars, n.onset_qb - 0.12)
            while i0 < n_bars and bars[i0] < n.offset_qb - 0.05:
                b0 = bars[i0]
                if n.onset_qb <= b0 + 0.12 and n.offset_qb > b0 + 0.05:
                    cur = low_at_bar[i0]
                    if cur is None or n.midi < cur.midi:
                        low_at_bar[i0] = n
                i0 += 1
        if n.midi <= 64 and n.nct_tag == "NT":
            bi = bisect.bisect_right(bars, n.onset_qb + 1e-4) - 1
            if 0 <= bi < n_bars:
                nt_pcs_at_bar[bi].add(n.pc)

    bar_bass: list[tuple[float, int | None, bool]] = []
    for i, b0 in enumerate(bars):
        ln = low_at_bar[i]
        if ln is None:
            bar_bass.append((b0, None, False))
            continue
        b_pc = ln.pc
        has_nt = any(min((p - b_pc) % 12, (b_pc - p) % 12) in (1, 2) for p in nt_pcs_at_bar[i])
        bar_bass.append((b0, b_pc, has_nt))

    pedal_map: dict[float, int] = {}
    i = 0
    while i < len(bar_bass):
        b0, pc, _ = bar_bass[i]
        if pc is None:
            i += 1
            continue
        j = i + 1
        while j < len(bar_bass) and bar_bass[j][1] == pc:
            j += 1
        span_len = j - i
        any_nt = any(bar_bass[k][2] for k in range(i, j))
        if span_len >= 3 or (span_len >= 2 and any_nt):
            for k in range(i, j):
                pedal_map[bar_bass[k][0]] = pc
        i = j
    return pedal_map


_NOTE_INDEX_CACHE: dict[int, tuple[list[WeightedNote], list[float]]] = {}


def weighted_pc_profile(
    notes: list[WeightedNote],
    t0: float,
    t1: float,
    step: float = 0.25,
) -> dict[int, float]:
    """Compute time-integrated soft-weighted pitch-class mass over [t0, t1)."""
    key = id(notes)
    cached = _NOTE_INDEX_CACHE.get(key)
    if cached is None or len(cached[0]) != len(notes):
        s_notes = sorted(notes, key=lambda x: x.onset_qb)
        s_on = [x.onset_qb for x in s_notes]
        if len(_NOTE_INDEX_CACHE) > 8:
            _NOTE_INDEX_CACHE.clear()
        _NOTE_INDEX_CACHE[key] = (s_notes, s_on)
    else:
        s_notes, s_on = cached

    hi = bisect.bisect_right(s_on, t1 + 1e-4)
    lo = bisect.bisect_left(s_on, t0 - 32.0)
    cand = [n for n in s_notes[lo:hi] if n.offset_qb > t0 + 1e-4 and n.onset_qb < t1 - 1e-4]

    prof: dict[int, float] = defaultdict(float)
    if not cand:
        return {}
    t = t0 + 0.05
    while t < t1 - 1e-4:
        act = [n for n in cand if n.onset_qb <= t + 1e-4 and n.offset_qb > t + 1e-4]
        if act:
            low_midi = min(n.midi for n in act)
            for n in act:
                w = n.weight
                if n.onset_qb < t - 0.5 and n.nct_tag == "SUS":
                    w *= 0.55
                if n.midi == low_midi:
                    w = min(1.25, w + 0.25)
                prof[n.pc] += w
        t += step
    return dict(prof)
