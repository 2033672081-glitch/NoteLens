"""Modern & General Extended Harmony Engine (Impressionist / Pop / Jazz / Contemporary).

Uses a self-contained Modern Harmonic-Rhythm Viterbi Segmenter over half-beat concert-pitch
attack slots with:
  - Pure-pentatonic & layered-scale color-field detection (avoids hallucinating triads on pure scale cascades)
  - Smooth arpeggio / upper-triad continuation protection (suppresses fake splits on ascending arpeggios)
  - Pedal-point separation & downbeat bass-anticipation merge
  - Strong low-register bass-root prior + guide-tone & extension chord scoring
  - Span-normalized explicit chord symbols (Emaj9, D9(#11), C#m11, F#9sus4, F#m7(b5), Amaj7/G#)
"""
from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any

from app.step6_harmony import nct_weighter as nw
from app.step6_harmony.theory_postprocess import _extract_xml_spellings

PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

_DEG_MAJ = {
    0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV",
    6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII",
}
_DEG_MIN = {
    0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV",
    6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII",
}

_WT_EVEN = {0, 2, 4, 6, 8, 10}
_WT_ODD = {1, 3, 5, 7, 9, 11}
_PENT_MAJ = {0, 2, 4, 7, 9}
_ENHARMONIC_CLEAN = {"E#": "F", "B#": "C", "Fb": "E", "Cb": "B"}

# Modern chord family templates: (family_name, core_weights, ext_weights, clash_intervals)
_MODERN_TEMPLATES: list[tuple[str, dict[int, float], dict[int, float], tuple[int, ...]]] = [
    ("maj7", {0: 1.35, 4: 1.15, 7: 0.65, 11: 1.15}, {2: 0.44, 6: 0.42, 9: 0.40}, (1, 3, 10)),
    ("M",    {0: 1.30, 4: 1.15, 7: 0.85},           {2: 0.28, 9: 0.28},          (1, 3, 10, 11)),
    ("7",    {0: 1.35, 4: 1.18, 7: 0.55, 10: 1.18}, {2: 0.46, 6: 0.44, 9: 0.44, 1: 0.34, 3: 0.32, 8: 0.26}, (11,)),
    ("m7",   {0: 1.35, 3: 1.15, 7: 0.65, 10: 1.12}, {2: 0.40, 5: 0.36, 9: 0.30}, (1, 4, 11)),
    ("m",    {0: 1.30, 3: 1.15, 7: 0.85},           {2: 0.28, 9: 0.26},          (1, 4, 10, 11)),
    ("hdim7",{0: 1.28, 3: 1.05, 6: 1.20, 10: 1.15}, {2: 0.38, 5: 0.42, 8: 0.24}, (4, 7, 11)),
    ("dim7", {0: 1.22, 3: 1.10, 6: 1.10, 9: 1.10},  {2: 0.20, 5: 0.20},          (4, 7, 10)),
    ("sus4", {0: 1.25, 5: 1.10, 7: 0.80, 10: 0.80}, {2: 0.34, 1: 0.28, 9: 0.24}, (3, 4)),
    ("5",    {0: 1.40, 7: 1.15},                    {},                          (3, 4, 6, 10, 11)),
]

_STATES: list[tuple[int, str]] = [
    (r, fam) for r in range(12) for (fam, _, _, _) in _MODERN_TEMPLATES
]
_TPL_BY_FAM = {fam: (core, ext, clash) for (fam, core, ext, clash) in _MODERN_TEMPLATES}
_ALLOWED_BY_FAM = {fam: (set(core.keys()) | set(ext.keys())) for (fam, core, ext, _) in _MODERN_TEMPLATES}


def _spell_pc(pc: int, local_map: dict[int, str], key_pc: int, key_mode: str) -> str:
    p = pc % 12
    if p in local_map:
        cand = local_map[p]
        if cand in _ENHARMONIC_CLEAN and not (
            (key_mode == "major" and key_pc in (6, 1, 11))
            or (key_mode == "minor" and key_pc in (3, 8, 1))
        ):
            return _ENHARMONIC_CLEAN[cand]
        return cand
    use_sharp = (
        (key_mode == "major" and key_pc in (7, 2, 9, 4, 11, 6))
        or (key_mode == "minor" and key_pc in (4, 11, 6, 1, 8))
    )
    return PC_SHARP[p] if use_sharp else PC_FLAT[p]


def _local_spelling_map(
    xml_spell_notes: list[tuple[float, float, int, str]],
    t0: float,
    t1: float,
    window_pad: float = 4.0,
) -> dict[int, str]:
    counts: dict[int, dict[str, float]] = {}
    lo_t = t0 - window_pad
    hi_t = t1 + window_pad
    for ns, ne, pc, sp in xml_spell_notes:
        if ne <= lo_t or ns >= hi_t:
            continue
        in_span = min(t1, ne) - max(t0, ns)
        w = (in_span * 4.0) if in_span > 0 else (min(hi_t, ne) - max(lo_t, ns)) * 0.5
        if w <= 0:
            continue
        d = counts.setdefault(pc, {})
        d[sp] = d.get(sp, 0.0) + w
    return {pc: max(d.items(), key=lambda x: x[1])[0] for pc, d in counts.items() if d}


def _cosine_sim(p1: dict[int, float], p2: dict[int, float]) -> float:
    if not p1 or not p2:
        return 0.0
    n1 = math.sqrt(sum(v * v for v in p1.values()))
    n2 = math.sqrt(sum(v * v for v in p2.values()))
    if n1 <= 1e-6 or n2 <= 1e-6:
        return 0.0
    dot = sum(v * p2.get(k, 0.0) for k, v in p1.items())
    return dot / (n1 * n2)


def _detect_scale_only_measures(
    w_notes: list[nw.WeightedNote],
    onsets: list[float],
    measures: list[dict[str, Any]],
    xml_spell_notes: list[tuple[float, float, int, str]],
    key_segments: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Detect measures governed purely by a pentatonic cascade or stationary upper-register scale ostinato
    (no vertical triad/7th progression), preventing hallucinated chord chatter on Impressionist scale fields."""
    def _lookup_key(t: float) -> tuple[str, int, str]:
        for seg in key_segments:
            if seg["start_qb"] - 1e-4 <= t < seg["end_qb"] + 1e-4:
                return seg["local_key"], int(seg["key_pc"]), str(seg["key_mode"])
        if key_segments:
            s0 = key_segments[-1]
            return s0["local_key"], int(s0["key_pc"]), str(s0["key_mode"])
        return "C major", 0, "major"

    out: dict[int, dict[str, Any]] = {}
    for m in measures:
        m_idx = int(m["index"])
        b0 = float(m["onset_qb"])
        b1 = b0 + float(m["dur_qb"])
        if m["dur_qb"] < 1.5 or m["dur_qb"] > 5.0:
            continue
        hi = bisect.bisect_right(onsets, b1 + 1e-4)
        lo = bisect.bisect_left(onsets, b0 - 8.0)
        ms = [n for n in w_notes[lo:hi] if n.offset_qb > b0 + 1e-4 and n.onset_qb < b1 - 1e-4]
        att = [n for n in ms if n.onset_qb >= b0 - 1e-4]
        if len(att) < 12:
            continue

        # Measure overall PC set (ignoring a single very long held pedal note in low register)
        low_all = min(ms, key=lambda x: x.midi)
        # Guard against sustained low-register open-fifth / chordal bass drones (e.g. E2-B2 held >= 1.5 qb):
        # a sustained bass dyad/chord anchors a true harmonic chord (e.g. E5), NOT a chordless scale cascade.
        low_sustained_pcs = {n.pc for n in ms if n.midi <= 52 and n.dur_qb >= 1.5}
        if len(low_sustained_pcs) >= 2:
            continue

        non_pedal = [n for n in att if not (n.midi <= max(36, low_all.midi + 2) and (n.dur_qb >= 1.0 or n.midi <= 32) and low_all.midi <= 48)]
        if not non_pedal:
            non_pedal = att
        pcs = {n.pc for n in non_pedal}
        avg_dur = sum(n.dur_qb for n in non_pedal) / max(1, len(non_pedal))

        # Check 1: Pure Major Pentatonic cascade (4-5 PCs strictly within 1 major pentatonic scale, rapid flow)
        if 4 <= len(pcs) <= 5 and avg_dur <= 0.30 and len(non_pedal) >= 14:
            matched_tonic = None
            best_overlap = 0
            for tonic in range(12):
                rel_pcs = {(p - tonic) % 12 for p in pcs}
                if rel_pcs.issubset(_PENT_MAJ):
                    score = 10 if len(rel_pcs) == 5 else (3 if tonic == low_all.pc else 1)
                    if score > best_overlap:
                        best_overlap = score
                        matched_tonic = tonic
            if matched_tonic is not None:
                beat_pcs = []
                for bo in range(int(m["dur_qb"])):
                    bp = {n.pc for n in non_pedal if b0 + bo - 1e-4 <= n.onset_qb < b0 + bo + 1.0 - 1e-4}
                    if bp:
                        beat_pcs.append(bp)
                if beat_pcs and sum(len(bp) >= 4 for bp in beat_pcs) >= max(1, len(beat_pcs) - 1):
                    lk, kpc, km = _lookup_key(0.5 * (b0 + b1))
                    lmap = _local_spelling_map(xml_spell_notes, b0, b1)
                    t_name = _spell_pc(matched_tonic, lmap, kpc, km)
                    pedal_tail = ""
                    eff_bass = matched_tonic
                    if low_all.dur_qb >= 1.5 and low_all.midi <= 48 and low_all.pc != matched_tonic:
                        b_name = _spell_pc(low_all.pc, lmap, kpc, km)
                        pedal_tail = f"/{b_name}"
                        eff_bass = low_all.pc
                    out[m_idx] = {
                        "onset_qb": b0, "offset_qb": b1,
                        "root_pc": matched_tonic, "bass_pc": eff_bass,
                        "quality": "scale", "local_key": lk, "key_pc": kpc, "key_mode": km,
                        "chord_symbol": f"[{t_name}大调五声音阶]{pedal_tail}",
                        "roman": f"[{t_name}五声]{pedal_tail}",
                        "degree": "五声",
                        "tsd": {"group": "color", "label": "音阶"},
                        "func_override": "color",
                    }
                    continue

        # Check 2: Layered RH ostinato tetratone + LH stepwise diatonic melody (6-7 PCs strictly within 1 diatonic major scale,
        # rapid repeating 3-4 PC high-register ostinato across EVERY beat of the bar, with NO anchored deep bass chord!)
        if 6 <= len(pcs) <= 7 and avg_dur <= 0.38:
            # Exclude bars anchored by a deep stationary bass pedal/chord (e.g. A2 repeated on b1 & b3 with >=3 low notes)
            low_b1 = [n for n in att if n.midi <= 54 and b0 - 1e-4 <= n.onset_qb < b0 + 0.5]
            low_b3 = [n for n in att if n.midi <= 54 and b0 + 2.0 - 1e-4 <= n.onset_qb < b0 + 2.5]
            same_deep_bass = bool(
                low_b1 and low_b3
                and min(low_b1, key=lambda x: x.midi).midi <= 48
                and min(low_b1, key=lambda x: x.midi).pc == min(low_b3, key=lambda x: x.midi).pc
            )
            if not same_deep_bass:
                high_notes = [n for n in att if n.midi >= 68 and n.dur_qb <= 0.22]
                high_pcs = {n.pc for n in high_notes}
                if len(high_notes) >= 16 and 3 <= len(high_pcs) <= 4:
                    lk, kpc, km = _lookup_key(0.5 * (b0 + b1))
                    matched_kpc = None
                    for cand_k in [kpc] + [k for k in range(12) if k != kpc]:
                        diat = {(cand_k + iv) % 12 for iv in (0, 2, 4, 5, 7, 9, 11)}
                        if pcs.issubset(diat):
                            matched_kpc = cand_k
                            break
                    if matched_kpc is not None:
                        n_beats = max(1, int(m["dur_qb"]))
                        beat_hits = 0
                        for bo in range(n_beats):
                            bp = {n.pc for n in high_notes if b0 + bo - 1e-4 <= n.onset_qb < b0 + bo + 1.0 - 1e-4}
                            if bp == high_pcs:
                                beat_hits += 1
                        if beat_hits >= max(3, n_beats):
                            lmap = _local_spelling_map(xml_spell_notes, b0, b1)
                            k_name = _spell_pc(matched_kpc, lmap, kpc, km)
                            low_h = min(high_notes, key=lambda x: x.midi).pc
                            o_name = _spell_pc(low_h, lmap, kpc, km)
                            out[m_idx] = {
                                "onset_qb": b0, "offset_qb": b1,
                                "root_pc": low_h, "bass_pc": matched_kpc,
                                "quality": "scale", "local_key": lk, "key_pc": kpc, "key_mode": km,
                                "chord_symbol": f"[{o_name}四音阶 / {k_name}大调]",
                                "roman": f"[{o_name}四音 / {k_name}大]",
                                "degree": "音阶",
                                "tsd": {"group": "color", "label": "音阶"},
                                "func_override": "color",
                            }
    return out


def _extract_slot_features(
    w_notes: list[nw.WeightedNote],
    onsets: list[float],
    t0: float,
    t1: float,
    measure_onset: float,
    measure_idx: int,
) -> dict[str, Any]:
    hi = bisect.bisect_right(onsets, t1 + 1e-4)
    lo = bisect.bisect_left(onsets, t0 - 24.0)

    att_notes: list[nw.WeightedNote] = []
    held_notes: list[nw.WeightedNote] = []
    for n in w_notes[lo:hi]:
        if n.offset_qb <= t0 + 1e-4 or n.onset_qb >= t1 - 1e-4:
            continue
        if n.onset_qb >= t0 - 1e-4:
            att_notes.append(n)
        else:
            held_notes.append(n)

    all_notes = att_notes + held_notes
    if not all_notes:
        return {
            "t0": t0, "t1": t1, "measure_idx": measure_idx,
            "beat_in_meas": round(1.0 + (t0 - measure_onset), 3),
            "has_attack": False, "prof": {}, "upper_prof": {},
            "bass_pc": None, "upper_bass_pc": None, "is_pedal": False,
            "low_midi": 999, "low_att_midi": 999, "bass_gap": 0,
            "distinct_pcs": 0, "att_distinct_pcs": 0, "total_w": 0.0,
        }

    low_all = min(all_notes, key=lambda x: x.midi)
    low_att = min(att_notes, key=lambda x: x.midi) if att_notes else None
    is_pedal = False
    if held_notes and att_notes:
        low_held = min(held_notes, key=lambda x: x.midi)
        if low_held.midi <= low_att.midi - 10 and low_held.dur_qb >= 1.5:
            is_pedal = True

    ref_notes = att_notes if (is_pedal and att_notes) else all_notes
    ref_low = min(ref_notes, key=lambda x: x.midi)
    other_midis = [n.midi for n in ref_notes if n.pc != ref_low.pc]
    bass_gap = (min(other_midis) - ref_low.midi) if other_midis else 0

    prof: dict[int, float] = {}
    upper_prof: dict[int, float] = {}
    highest_midi = max(n.midi for n in all_notes)
    slot_len = max(0.125, t1 - t0)

    for n in att_notes:
        ov = min(t1, n.offset_qb) - max(t0, n.onset_qb)
        w = max(ov, slot_len * 0.25)
        if n.nct_tag in ("PT", "NT") and n.dur_qb <= 0.25 and n.midi >= highest_midi - 2:
            w *= 0.45
        prof[n.pc] = prof.get(n.pc, 0.0) + w
        upper_prof[n.pc] = upper_prof.get(n.pc, 0.0) + w

    for n in held_notes:
        ov = min(t1, n.offset_qb) - max(t0, n.onset_qb)
        w = ov * (0.45 if att_notes else 0.90)
        prof[n.pc] = prof.get(n.pc, 0.0) + w
        if not (is_pedal and n.midi <= low_all.midi + 12):
            upper_prof[n.pc] = upper_prof.get(n.pc, 0.0) + w * 0.65

    if not upper_prof:
        upper_prof = dict(prof)

    bass_pc = low_all.pc
    upper_bass_pc = low_att.pc if (is_pedal and low_att is not None) else low_all.pc
    return {
        "t0": t0,
        "t1": t1,
        "measure_idx": measure_idx,
        "beat_in_meas": round(1.0 + (t0 - measure_onset), 3),
        "has_attack": bool(att_notes),
        "prof": prof,
        "upper_prof": upper_prof,
        "bass_pc": bass_pc,
        "upper_bass_pc": upper_bass_pc,
        "is_pedal": is_pedal,
        "low_midi": low_all.midi,
        "low_att_midi": low_att.midi if low_att is not None else low_all.midi,
        "bass_gap": bass_gap,
        "distinct_pcs": len({n.pc for n in all_notes}),
        "att_distinct_pcs": len({n.pc for n in att_notes}),
        "total_w": sum(prof.values()),
    }


def _score_modern_state(
    root_pc: int,
    fam: str,
    s: dict[str, Any],
) -> float:
    """Score one (root_pc, fam) chord candidate against a slot's normalized pitch-class profile."""
    # When a deep sustained pedal is held (e.g. G#1 under Amaj7/G#), score upper harmony ONLY if upper has >= 3 PCs!
    # If upper only has 1-2 sparse arpeggio notes (e.g. m.5 b2.0 {C, G#} over held Bb2), keep full prof so Bb9(#11) stays intact!
    use_upper = s["is_pedal"] and s["att_distinct_pcs"] >= 3
    prof = s["upper_prof"] if use_upper else s["prof"]
    if not prof:
        return -5.0
    total_w = sum(prof.values())
    if total_w <= 1e-6:
        return -5.0

    norm = {pc: w / total_w for pc, w in prof.items()}
    core, ext, clash = _TPL_BY_FAM[fam]

    root_v = norm.get(root_pc, 0.0)
    # Soft penalty (not -3.2 cliff!) on sparse 1-2 PC or upper-arpeggio continuation slots so active chord
    # isn't killed when an ascending arpeggio voices only the upper structure {3, 5, b7, 9} above a bass anchor.
    sparse_slot = len(norm) <= 2
    is_upper_cont = bool(s.get("is_upper_cont"))
    if root_v < 0.035 and not sparse_slot and not is_upper_cont:
        return -3.2

    core_energy = 0.0
    core_present = 0.0
    core_max = sum(core.values())
    for iv, wt in core.items():
        v = norm.get((root_pc + iv) % 12, 0.0)
        core_energy += v * wt
        if v >= 0.045:
            core_present += wt

    ext_energy = 0.0
    for iv, wt in ext.items():
        v = norm.get((root_pc + iv) % 12, 0.0)
        if v >= 0.04:
            ext_energy += v * wt

    allowed_set = _ALLOWED_BY_FAM[fam]
    clash_energy = 0.0
    unexplained_energy = 0.0
    for pc, v in norm.items():
        iv = (pc - root_pc) % 12
        if iv in clash:
            clash_energy += v
        elif iv not in allowed_set:
            unexplained_energy += v

    eff_bass = s["upper_bass_pc"] if use_upper else s["bass_pc"]
    low_ref_midi = s["low_att_midi"] if use_upper else s["low_midi"]
    is_deep_bass = (low_ref_midi <= 56) or (s["bass_gap"] >= 5)
    bass_bonus = 0.0
    if eff_bass == root_pc:
        bass_bonus = 0.90 if is_deep_bass else 0.56
    elif eff_bass is not None and ((eff_bass - root_pc) % 12) in (3, 4, 7):
        bass_bonus = 0.04 if not is_deep_bass else -0.10
    else:
        bass_bonus = -0.34 if is_deep_bass else -0.20

    spec_adj = 0.0
    if root_v < 0.035 and (sparse_slot or is_upper_cont):
        spec_adj -= 0.48 if is_upper_cont else 0.70

    v_b3 = norm.get((root_pc + 3) % 12, 0.0)
    v_M3 = norm.get((root_pc + 4) % 12, 0.0)
    v_p4 = norm.get((root_pc + 5) % 12, 0.0)
    v_b5 = norm.get((root_pc + 6) % 12, 0.0)
    v_p5 = norm.get((root_pc + 7) % 12, 0.0)
    v_6 = norm.get((root_pc + 9) % 12, 0.0)
    v_b7 = norm.get((root_pc + 10) % 12, 0.0)
    v_M7 = norm.get((root_pc + 11) % 12, 0.0)

    if fam == "5":
        distinct_pcs = sum(1 for v in norm.values() if v >= 0.045)
        if distinct_pcs <= 2 and v_p5 >= 0.15 and low_ref_midi <= 64:
            spec_adj += 0.22
        else:
            spec_adj -= 1.30
    elif fam == "maj7":
        if not sparse_slot:
            if v_M7 < 0.045:
                spec_adj -= 0.80
            elif v_M3 < 0.035:
                spec_adj -= 0.50
            else:
                spec_adj += 0.16
    elif fam == "7":
        if not sparse_slot:
            if v_b7 < 0.045:
                spec_adj -= 0.80
            elif v_M3 < 0.035:
                spec_adj -= 0.95 if v_b3 >= 0.05 else 0.50
            else:
                spec_adj += 0.18
    elif fam == "m7":
        if not sparse_slot:
            if v_b7 < 0.045:
                spec_adj -= 0.80
            elif v_b3 < 0.035:
                spec_adj -= 0.50
            else:
                spec_adj += 0.14
            if v_M3 >= 0.07:
                spec_adj -= 0.65
    elif fam == "hdim7":
        if v_b5 < 0.045 or v_b7 < 0.045:
            spec_adj -= 0.85 if not sparse_slot else 0.95
        elif v_b3 >= 0.04:
            spec_adj += 0.16
        elif root_pc == eff_bass and v_p4 >= 0.14 and v_M3 < 0.03 and v_p5 < 0.03 and len(norm) <= 4:
            # Allow root-position quartal-voiced m11(b5) ({0, 5, 6, 10}) ONLY when root is the actual bass
            # and there is no M3/P5 (prevents Bm11(b5) from stealing root-position G13!)
            spec_adj += 0.16
        else:
            spec_adj -= 0.55
    elif fam == "dim7":
        if v_b5 < 0.045 or v_6 < 0.045:
            spec_adj -= 0.85 if not sparse_slot else 0.95
    elif fam == "sus4":
        if v_p4 < 0.05 or v_M3 >= 0.08 or v_b3 >= 0.08 or (v_b5 >= 0.08 and v_p5 < 0.04):
            # If b5 is present and P5 is absent ({0, 5, 6, 10}), that's m11(b5), NOT sus4!
            spec_adj -= 0.85
    elif fam in ("M", "m"):
        if (fam == "M" and (v_M7 >= 0.06 or v_b7 >= 0.06)) or (fam == "m" and v_b7 >= 0.06):
            spec_adj -= 0.35

    score = (
        1.60 * core_energy
        + 0.72 * (core_present / max(1e-6, core_max))
        + 0.95 * ext_energy
        - 1.80 * clash_energy
        - 0.85 * unexplained_energy
        + bass_bonus
        + spec_adj
    )
    return score


def _explained_ratio(root_pc: int, fam: str, prof: dict[int, float]) -> float:
    tot = sum(prof.values())
    if tot <= 1e-6:
        return 1.0
    allowed = _ALLOWED_BY_FAM[fam]
    has_M3_in_prof = (prof.get((root_pc + 4) % 12, 0.0) / tot) >= 0.04
    exp = 0.0
    for pc, w in prof.items():
        iv = (pc - root_pc) % 12
        if iv in allowed:
            if fam == "7" and iv == 3 and not has_M3_in_prof:
                continue
            exp += w
    return exp / tot


def _segment_modern_viterbi(
    w_notes: list[nw.WeightedNote],
    onsets: list[float],
    measures: list[dict[str, Any]],
    key_segments: list[dict[str, Any]],
    granularity: str = "standard",
    skip_measures: set[int] | None = None,
) -> list[dict[str, Any]]:
    skip_set = skip_measures or set()
    slots: list[dict[str, Any]] = []
    for m in measures:
        m_idx = int(m["index"])
        if m_idx in skip_set:
            continue
        m_on = float(m["onset_qb"])
        m_dur = float(m["dur_qb"])
        step = 1.0 if m_dur > 6.0 else 0.5
        t = m_on
        while t < m_on + m_dur - 1e-4:
            t2 = min(m_on + m_dur, t + step)
            if t2 - t < 0.12:
                break
            slots.append(_extract_slot_features(w_notes, onsets, t, t2, m_on, m_idx))
            t = t2

    active_slots = [s for s in slots if s["total_w"] > 1e-4]
    if not active_slots:
        return []

    # Acoustic bass-resonance & upper-register arpeggio continuation tagging:
    # When a strong-beat bass anchor (b1 or b3) is followed immediately by upper-register-only arpeggio slots
    # (>= +10 semitones above the anchor bass), the bass resonates under piano damper pedal and the upper
    # slots represent chord-tone extensions of the active harmony rather than new chord changes.
    anchor_midi = 999
    anchor_bass_pc: int | None = None
    anchor_t0 = -99.0
    anchor_meas = -1
    for s in active_slots:
        b = s["beat_in_meas"]
        is_strong_b = abs(b - 1.0) < 0.05 or abs(b - 3.0) < 0.05
        if s["measure_idx"] != anchor_meas or (is_strong_b and s["has_attack"] and s["low_att_midi"] <= anchor_midi + 12):
            anchor_midi = s["low_midi"]
            anchor_bass_pc = s["bass_pc"]
            anchor_t0 = s["t0"]
            anchor_meas = s["measure_idx"]
            s["is_upper_cont"] = False
        elif s["has_attack"] and s["low_att_midi"] <= anchor_midi + 5:
            anchor_midi = s["low_att_midi"]
            anchor_bass_pc = s["bass_pc"]
            anchor_t0 = s["t0"]
            s["is_upper_cont"] = False
        elif (
            s["has_attack"]
            and (s["t0"] - anchor_t0) <= 1.55
            and s["low_att_midi"] >= anchor_midi + 9
            and anchor_bass_pc is not None
        ):
            s["is_upper_cont"] = True
            # Gentle acoustic damper-pedal bass resonance on upper-arpeggio slots above a bass anchor
            # (keeps rootless upper-structure voicings like {3, 5, b7, 9} bound to their bass root!)
            if anchor_bass_pc not in s["prof"]:
                res_factor = 0.25 if s["att_distinct_pcs"] <= 2 else 0.18
                res_w = s["total_w"] * res_factor
                s["prof"][anchor_bass_pc] = s["prof"].get(anchor_bass_pc, 0.0) + res_w
                s["bass_pc"] = anchor_bass_pc
                s["low_midi"] = anchor_midi
                s["total_w"] += res_w
        else:
            s["is_upper_cont"] = False

    n_slots = len(active_slots)
    n_states = len(_STATES)

    emit: list[list[float]] = []
    for s in active_slots:
        row = [_score_modern_state(r, fam, s) for (r, fam) in _STATES]
        emit.append(row)

    g_scale = {"fine": 0.72, "standard": 0.88, "compact": 1.65}.get(granularity, 0.88)

    dp = [emit[0][:]]
    back: list[list[int]] = [[-1] * n_states]

    for i in range(1, n_slots):
        s_prev = active_slots[i - 1]
        s_cur = active_slots[i]
        b = s_cur["beat_in_meas"]
        is_gap = (s_cur["t0"] - s_prev["t1"]) > 0.25  # separated by a skipped scale-only bar
        is_upper_cont = bool(s_cur.get("is_upper_cont"))

        if is_gap:
            base_pen = 0.05
        elif not s_cur["has_attack"]:
            base_pen = 8.0
        elif abs(b - 1.0) < 0.05:
            base_pen = 0.34
        elif abs(b - 3.0) < 0.05:
            base_pen = 0.42
        elif abs(b - round(b)) < 0.05:
            if is_upper_cont and not s_cur["is_pedal"]:
                base_pen = 1.15
            elif s_cur["low_att_midi"] >= s_prev["low_att_midi"] + 4 and not s_cur["is_pedal"]:
                base_pen = 1.05
            elif s_cur["att_distinct_pcs"] <= 2 and s_cur["low_att_midi"] >= s_prev["low_att_midi"]:
                base_pen = 1.15
            else:
                base_pen = 0.54
        else:
            sim = _cosine_sim(s_prev["upper_prof"], s_cur["upper_prof"])
            bass_changed = s_cur["upper_bass_pc"] != s_prev["upper_bass_pc"]
            is_arpeggio_rise = (s_cur["low_att_midi"] >= s_prev["low_att_midi"] + 4) and (sim >= 0.40)
            if is_arpeggio_rise or (is_upper_cont and sim >= 0.35):
                base_pen = 1.50
            elif sim < 0.52 and bass_changed:
                base_pen = 0.44
            elif sim < 0.40:
                base_pen = 0.52
            else:
                base_pen = 1.15

        pen = base_pen * g_scale
        prev_dp = dp[i - 1]
        best_prev_idx = max(range(n_states), key=lambda k: prev_dp[k])
        best_prev_val = prev_dp[best_prev_idx]

        use_upper = s_cur["is_pedal"] and s_cur["att_distinct_pcs"] >= 3
        cur_prof = s_cur["upper_prof"] if use_upper else s_cur["prof"]
        same_bass = (s_cur["bass_pc"] == s_prev["bass_pc"])
        ascending_arp = (s_cur["low_att_midi"] >= s_prev["low_att_midi"] + 4) or is_upper_cont
        sparse_cont = (s_cur["att_distinct_pcs"] <= 2 and not (abs(b - 1.0) < 0.05 or abs(b - 3.0) < 0.05))

        cur_dp = [0.0] * n_states
        cur_bk = [0] * n_states
        em_i = emit[i]
        for k in range(n_states):
            r_k, fam_k = _STATES[k]
            stay_bonus = 0.0
            if not is_gap and s_cur["has_attack"] and (same_bass or ascending_arp or sparse_cont or abs(b - round(b)) > 0.05):
                exp_r = _explained_ratio(r_k, fam_k, cur_prof)
                if exp_r >= 0.88 and (ascending_arp or sparse_cont or same_bass):
                    stay_bonus = 1.35 * exp_r * g_scale
                elif exp_r >= 0.78:
                    stay_bonus = (0.82 if (ascending_arp or same_bass) else 0.45) * exp_r * g_scale

            stay_val = prev_dp[k] + stay_bonus
            switch_val = best_prev_val - pen
            if stay_val >= switch_val:
                cur_dp[k] = stay_val + em_i[k]
                cur_bk[k] = k
            else:
                cur_dp[k] = switch_val + em_i[k]
                cur_bk[k] = best_prev_idx
        dp.append(cur_dp)
        back.append(cur_bk)

    path = [0] * n_slots
    path[-1] = max(range(n_states), key=lambda k: dp[-1][k])
    for i in range(n_slots - 2, -1, -1):
        path[i] = back[i + 1][path[i + 1]]

    def _lookup_key(t: float) -> tuple[str, int, str]:
        for seg in key_segments:
            if seg["start_qb"] - 1e-4 <= t < seg["end_qb"] + 1e-4:
                return seg["local_key"], int(seg["key_pc"]), str(seg["key_mode"])
        if key_segments:
            s0 = key_segments[-1]
            return s0["local_key"], int(s0["key_pc"]), str(s0["key_mode"])
        return "C major", 0, "major"

    spans: list[dict[str, Any]] = []
    for i, st_idx in enumerate(path):
        s = active_slots[i]
        r_pc, fam = _STATES[st_idx]
        if (
            spans
            and spans[-1]["root_pc"] == r_pc
            and spans[-1]["quality"] == fam
            and abs(s["t0"] - spans[-1]["offset_qb"]) < 0.05
        ):
            spans[-1]["offset_qb"] = s["t1"]
            continue
        kn, kpc, km = _lookup_key(0.5 * (s["t0"] + s["t1"]))
        spans.append({
            "onset_qb": s["t0"],
            "offset_qb": s["t1"],
            "root_pc": r_pc,
            "bass_pc": s["bass_pc"] if s["bass_pc"] is not None else r_pc,
            "quality": fam,
            "local_key": kn,
            "key_pc": kpc,
            "key_mode": km,
            "_beat": s["beat_in_meas"],
            "_distinct_pcs": s["distinct_pcs"],
            "_is_pedal": s["is_pedal"],
        })

    # Post-pass: Merge downbeat bass-pedal anticipations (e.g. b1.0 bare G#1 pedal/5th -> b1.5 Emaj9/G# => Emaj9/G# from b1.0!)
    cleaned: list[dict[str, Any]] = []
    idx = 0
    while idx < len(spans):
        cur = spans[idx]
        cur_dur = cur["offset_qb"] - cur["onset_qb"]
        if (
            idx + 1 < len(spans)
            and cur_dur <= 0.55
            and (cur["quality"] == "5" or cur.get("_distinct_pcs", 3) <= 2)
            and abs(cur.get("_beat", 0.0) - round(cur.get("_beat", 0.0))) < 0.05
        ):
            nxt = spans[idx + 1]
            if abs(nxt["onset_qb"] - cur["offset_qb"]) < 0.05 and (
                nxt.get("_is_pedal") or cur["bass_pc"] == nxt["bass_pc"] or cur["bass_pc"] == nxt["root_pc"]
            ):
                merged = dict(nxt)
                merged["onset_qb"] = cur["onset_qb"]
                merged["bass_pc"] = cur["bass_pc"]
                cleaned.append(merged)
                idx += 2
                continue
        cleaned.append(cur)
        idx += 1

    return cleaned


def _raw_span_profile(
    w_notes: list[nw.WeightedNote],
    onsets: list[float],
    t0: float,
    t1: float,
) -> tuple[dict[int, float], int | None, float, set[int]]:
    hi = bisect.bisect_right(onsets, t1 + 1e-4)
    lo = bisect.bisect_left(onsets, t0 - 24.0)
    span_notes: list[nw.WeightedNote] = []
    lowest_midi = 999
    highest_midi = -1

    for n in w_notes[lo:hi]:
        if n.offset_qb <= t0 + 1e-4 or n.onset_qb >= t1 - 1e-4:
            continue
        ov = min(t1, n.offset_qb) - max(t0, n.onset_qb)
        if ov <= 1e-4:
            continue
        span_notes.append(n)
        if n.midi < lowest_midi:
            lowest_midi = n.midi
        if n.midi > highest_midi:
            highest_midi = n.midi

    if not span_notes:
        return {}, None, 0.0, set()

    lower_pcs: set[int] = set()
    for n in span_notes:
        if n.midi <= highest_midi - 5 or n.dur_qb >= 1.0:
            lower_pcs.add(n.pc)

    span_len = max(0.25, t1 - t0)
    prof: dict[int, float] = {}
    bass_weights: dict[int, float] = {}
    for n in span_notes:
        ov = min(t1, n.offset_qb) - max(t0, n.onset_qb)
        is_fresh = n.onset_qb >= t0 - 1e-4
        w = max(ov, span_len * 0.14) if is_fresh else ov * 0.45
        if (
            n.nct_tag in ("PT", "NT")
            and n.dur_qb <= 0.25
            and n.midi >= highest_midi - 3
            and n.pc not in lower_pcs
        ):
            w *= 0.30
        prof[n.pc] = prof.get(n.pc, 0.0) + w
        if n.midi <= lowest_midi + 3:
            mult = 1.65 if n.midi == lowest_midi else 1.0
            bass_weights[n.pc] = bass_weights.get(n.pc, 0.0) + ov * mult

    bass_pc = max(bass_weights.items(), key=lambda x: x[1])[0] if bass_weights else None
    total_w = sum(prof.values())
    return prof, bass_pc, total_w, lower_pcs


def _build_modern_symbol_and_degree(
    root_pc: int,
    base_q: str,
    prof: dict[int, float],
    bass_pc: int | None,
    local_map: dict[int, str],
    key_pc: int,
    key_mode: str,
    lower_pcs: set[int] | None = None,
    span_dur: float = 1.0,
) -> tuple[str, str, str]:
    if not prof:
        r_name = _spell_pc(root_pc, local_map, key_pc, key_mode)
        return r_name, base_q, _DEG_MAJ.get((root_pc - key_pc) % 12, "I")

    max_w = max(prof.values())
    total_w = sum(prof.values())
    if max_w <= 1e-4 or total_w <= 1e-4:
        r_name = _spell_pc(root_pc, local_map, key_pc, key_mode)
        return r_name, base_q, _DEG_MAJ.get((root_pc - key_pc) % 12, "I")

    iv = {i: prof.get((root_pc + i) % 12, 0.0) for i in range(12)}
    rel = {i: iv[i] / max_w for i in range(12)}

    dur_scale = max(0.22, min(1.0, span_dur / 1.5))

    def has_tone(interval: int, min_rel: float = 0.18, min_abs: float = 0.20) -> bool:
        return rel[interval] >= min_rel and iv[interval] >= (min_abs * dur_scale)

    # Pure Whole-Tone detector (require span >= 1.0 beat AND >= 6 WT PCs or >= 5 with #5=8 present and no P5=7)
    strong_pcs = {pc for pc, w in prof.items() if w >= max(0.08 * dur_scale, max_w * 0.16)}
    if span_dur >= 0.95 and len(strong_pcs) >= 5 and not has_tone(7, 0.18, 0.18):
        wt_even_w = sum(w for pc, w in prof.items() if pc in _WT_EVEN) / total_w
        wt_odd_w = sum(w for pc, w in prof.items() if pc in _WT_ODD) / total_w
        has_aug5_wt = has_tone(8, 0.20, 0.20)
        if (wt_even_w >= 0.94 or wt_odd_w >= 0.94) and (len(strong_pcs) >= 6 or has_aug5_wt):
            anchor_pc = bass_pc if bass_pc is not None else root_pc
            a_name = _spell_pc(anchor_pc, local_map, key_pc, key_mode)
            return f"{a_name}全音阶", "whole_tone", "全音阶"

    has_b3 = has_tone(3, 0.16, 0.18)
    has_M3 = has_tone(4, 0.16, 0.18)
    has_p4 = has_tone(5, 0.20, 0.22)
    has_b5 = has_tone(6, 0.14, 0.16)
    has_p5 = has_tone(7, 0.15, 0.16)
    has_a5 = has_tone(8, 0.22, 0.22)
    has_6 = has_tone(9, 0.16, 0.18)
    has_m7 = has_tone(10, 0.15, 0.16)
    has_M7 = has_tone(11, 0.15, 0.16)
    has_9 = has_tone(2, 0.10 if (has_M7 or has_m7) else 0.18, 0.11 if (has_M7 or has_m7) else 0.18)
    has_b9 = has_tone(1, 0.18, 0.18)

    fam = base_q
    if fam == "5":
        r_name = _spell_pc(root_pc, local_map, key_pc, key_mode)
        deg_map = _DEG_MIN if key_mode == "minor" else _DEG_MAJ
        return f"{r_name}5", "5", f"{deg_map.get((root_pc - key_pc) % 12, 'I')}5"

    if fam in ("o", "dim"):
        fam = "hdim7" if (has_m7 and not has_6) else ("dim7" if has_6 else "dim")
    elif fam == "D7":
        fam = "7"
    elif fam == "M7":
        fam = "maj7"
    elif fam == "M" and has_M7 and rel[11] >= 0.35:
        fam = "maj7"
    elif fam == "m" and has_m7 and rel[10] >= 0.35:
        fam = "m7"

    suffix = ""
    mods: list[str] = []

    if fam == "sus4":
        if has_m7:
            suffix = "13sus4" if (has_6 and has_9) else ("9sus4" if has_9 else "7sus4")
            if has_b9:
                mods.append("b9")
        elif has_M7:
            suffix = "maj7sus4"
        else:
            suffix = "sus4"
    elif fam == "maj7":
        if has_6 and has_9:
            suffix = "maj13"
        elif has_9:
            suffix = "maj9"
        else:
            suffix = "maj7"
        if has_b5:
            mods.append("#11")
        if has_6 and suffix == "maj7":
            mods.append("13")
    elif fam == "M":
        if has_6 and has_9:
            suffix = "6/9"
        elif has_6:
            suffix = "6"
        elif has_9:
            suffix = "add9"
        else:
            suffix = ""
        if has_b5 and has_p5:
            mods.append("#11")
    elif fam == "7":
        has_sharp9 = has_b3 and has_M3 and rel[3] >= 0.18
        has_b13 = has_a5 and has_p5 and rel[8] >= 0.24
        has_sharp11 = has_b5 and rel[6] >= 0.14
        if has_6 and has_9 and not has_b9:
            suffix = "13"
        elif has_p4 and not has_M3:
            suffix = "9sus4" if has_9 else "7sus4"
        elif has_9 and not has_b9:
            suffix = "9"
        else:
            suffix = "7"
        if has_b9:
            mods.append("b9")
        if has_sharp9:
            mods.append("#9")
        if has_sharp11:
            mods.append("#11")
        if has_b13:
            mods.append("b13")
        if has_6 and suffix == "7":
            mods.append("13")
    elif fam == "m7":
        if has_6 and has_9:
            suffix = "m13"
        elif has_p4 and (has_9 or rel[5] >= 0.30):
            suffix = "m11"
        elif has_9:
            suffix = "m9"
        else:
            suffix = "m7"
    elif fam == "m(maj7)":
        suffix = "m(maj9)" if has_9 else "m(maj7)"
    elif fam == "m":
        if has_6 and has_9:
            suffix = "m6/9"
        elif has_6:
            suffix = "m6"
        elif has_9:
            suffix = "m(add9)"
        else:
            suffix = "m"
    elif fam == "hdim7":
        if has_p4 and rel[5] >= 0.22:
            suffix = "m11(b5)"
        elif has_9 and rel[2] >= 0.18:
            suffix = "m9(b5)"
        else:
            suffix = "m7(b5)"
    elif fam == "dim7":
        suffix = "dim7"
    elif fam == "dim":
        suffix = "dim"
    elif fam in ("aug", "aug7", "aug(maj7)"):
        suffix = fam

    mod_str = f"({','.join(mods)})" if mods else ""
    r_name = _spell_pc(root_pc, local_map, key_pc, key_mode)
    full_sym = f"{r_name}{suffix}{mod_str}"

    slash_tail = ""
    if bass_pc is not None and bass_pc != root_pc and prof.get(bass_pc, 0.0) >= max(0.10 * dur_scale, max_w * 0.16):
        b_name = _spell_pc(bass_pc, local_map, key_pc, key_mode)
        if b_name != r_name:
            slash_tail = f"/{b_name}"
    full_sym = f"{full_sym}{slash_tail}"

    deg_map = _DEG_MIN if key_mode == "minor" else _DEG_MAJ
    base_deg = deg_map.get((root_pc - key_pc) % 12, "I")
    if fam in ("m", "m7", "m(maj7)", "hdim7", "dim", "dim7"):
        deg_head = base_deg.lower()
        deg_suf = suffix[1:] if suffix.startswith("m") else suffix
    else:
        deg_head = base_deg
        deg_suf = suffix
    roman_modern = f"{deg_head}{deg_suf}{mod_str}"
    if slash_tail and bass_pc is not None:
        b_deg = deg_map.get((bass_pc - key_pc) % 12, "")
        if b_deg:
            roman_modern = f"{roman_modern}/{b_deg}"

    return full_sym, fam, roman_modern


def apply_modern_harmony_analysis(
    raw_events: list[dict[str, Any]],
    xml_path: Path,
    *,
    granularity: str = "standard",
    measures: list[dict[str, Any]] | None = None,
    key_segments: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run the Modern & General Extended Harmony pipeline (Impressionist / Pop / Jazz / Contemporary)."""
    w_notes, _ = nw.extract_weighted_notes(xml_path)
    w_notes.sort(key=lambda x: x.onset_qb)
    onsets = [n.onset_qb for n in w_notes]
    xml_spell_notes = _extract_xml_spellings(xml_path)

    if measures is None:
        meta = nw.extract_score_meta(xml_path)
        measures = meta.get("measures") or []
    if key_segments is None:
        key_segments = []
        for e in raw_events:
            lk = e.get("local_key") or "C major"
            kpc = int(e.get("key_pc", 0))
            km = str(e.get("key_mode", "major"))
            if key_segments and key_segments[-1]["local_key"] == lk:
                key_segments[-1]["end_qb"] = max(key_segments[-1]["end_qb"], float(e["offset_qb"]))
            else:
                key_segments.append({
                    "local_key": lk, "key_pc": kpc, "key_mode": km,
                    "start_qb": float(e["onset_qb"]), "end_qb": float(e["offset_qb"]),
                })

    scale_bar_map = _detect_scale_only_measures(w_notes, onsets, measures, xml_spell_notes, key_segments)
    spans = _segment_modern_viterbi(
        w_notes, onsets, measures, key_segments,
        granularity=granularity,
        skip_measures=set(scale_bar_map.keys()),
    )

    out: list[dict[str, Any]] = []
    ext_upgraded = 0
    sus_detected = 0
    wt_detected = 0
    scale_detected = len(scale_bar_map)

    for e in spans:
        t0, t1 = float(e["onset_qb"]), float(e["offset_qb"])
        prof, bass_pc, total_w, lower_pcs = _raw_span_profile(w_notes, onsets, t0, t1)
        if total_w <= 1e-4:
            continue

        key_pc = int(e.get("key_pc", 0))
        key_mode = str(e.get("key_mode", "major"))
        root_pc = int(e["root_pc"])
        base_q = str(e.get("quality") or "M")
        eff_bass = bass_pc if bass_pc is not None else e.get("bass_pc", root_pc)
        local_map = _local_spelling_map(xml_spell_notes, t0, t1)

        sym, norm_q, rn_mod = _build_modern_symbol_and_degree(
            root_pc, base_q, prof, eff_bass, local_map, key_pc, key_mode,
            lower_pcs=lower_pcs, span_dur=t1 - t0,
        )
        if any(tok in sym for tok in ("maj7", "maj9", "maj13", "m9", "m11", "m13", "9", "11", "13", "add", "6/9")):
            ext_upgraded += 1
        if "sus" in sym:
            sus_detected += 1
        if "全音阶" in sym:
            wt_detected += 1

        if out and out[-1]["chord_symbol"] == sym and out[-1].get("local_key") == e.get("local_key") and abs(t0 - out[-1]["offset_qb"]) < 0.05:
            out[-1]["offset_qb"] = max(out[-1]["offset_qb"], t1)
            continue

        out.append({
            **{k: v for k, v in e.items() if not k.startswith("_")},
            "onset_qb": t0,
            "offset_qb": t1,
            "root_pc": root_pc,
            "bass_pc": eff_bass,
            "quality": norm_q,
            "chord_symbol": sym,
            "roman": rn_mod,
            "degree": rn_mod.split("/")[0],
            "tsd": {"group": "T", "label": ""},
        })

    # Merge detected scale-field bars in chronological order
    if scale_bar_map:
        out.extend(scale_bar_map.values())
        out.sort(key=lambda x: (float(x["onset_qb"]), float(x["offset_qb"])))

    stats = {
        "input_spans": len(spans),
        "output_events": len(out),
        "extended_chords": ext_upgraded,
        "sus_chords": sus_detected,
        "whole_tone_spans": wt_detected,
        "scale_color_bars": scale_detected,
    }
    return out, stats
