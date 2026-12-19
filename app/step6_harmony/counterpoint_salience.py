"""General-purpose Counterpoint, Acoustic Audio-Chroma Salience, OMR Self-Healing, and Multi-View Consensus Engine.

100% piece-agnostic and controllable — works identically on orchestral multi-part scores (classical/romantic)
and solo keyboard/piano scores (impressionist/modern/jazz):
1. Broken-chord / dur=0.0 duration inheritance with chromatic-resolution capping.
2. Pure-numpy multi-timbre audio synthesis -> real acoustic chroma & beat-to-beat harmonic novelty curve.
3. Acoustic+symbolic salience & deterministic Top-3 chord template ranking (supports classical & extended modern chords).
4. Universal counterpoint, pedal-point & OMR-sanity pre-taggers:
   - <APP_RESOLVED_CHORD>, <PEDAL_SUS_ADD2> (sustained-5th guarded), <PEDAL_CT_DIM>,
     <UPPER_TRIAD_OVER_CHROM_BASS>, <CROSS_BAR_ACC_DROP> + <OMR_REPAIRED_B1>, <BAR_ACC_CONFLICT>,
     <MEL_ARPEG>, <PC_VANISHED_AT_B1>, [NO_3RD], [UNISON_ONLY].
5. Pure-score self-similarity parallel-passage & transposed-sequence detector.
6. Deterministic multi-view consensus merger with missing-tone-aware acoustic fit & counterpoint tag tie-breaking.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from app.step6_harmony.schema import PC_MAP, infer_quality_from_symbol, normalize_chord_symbol

PC_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_NAMES_FLAT  = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

CLASSICAL_TEMPLATES = [
    ("",       (0, 4, 7),         0.00),
    ("m",      (0, 3, 7),         0.00),
    ("dim",    (0, 3, 6),         0.04),
    ("aug",    (0, 4, 8),         0.06),
    ("sus4",   (0, 5, 7),         0.05),
    ("7",      (0, 4, 7, 10),     0.02),
    ("maj7",   (0, 4, 7, 11),     0.03),
    ("m7",     (0, 3, 7, 10),     0.02),
    ("m7b5",   (0, 3, 6, 10),     0.04),
    ("dim7",   (0, 3, 6, 9),      0.04),
    ("mMaj7",  (0, 3, 7, 11),     0.06),
    ("6",      (0, 4, 7, 9),      0.05),
    ("m6",     (0, 3, 7, 9),      0.05),
    ("7sus4",  (0, 5, 7, 10),     0.06),
    ("7(no3)", (0, 7, 10),        0.09),
    ("5",      (0, 7),            0.14),
    ("aug7",   (0, 4, 8, 10),     0.08),
]

MODERN_TEMPLATES = CLASSICAL_TEMPLATES + [
    ("maj9",      (0, 4, 7, 11, 2),      0.03),
    ("m9",        (0, 3, 7, 10, 2),      0.03),
    ("9",         (0, 4, 7, 10, 2),      0.03),
    ("13",        (0, 4, 7, 10, 2, 9),   0.04),
    ("maj13(#11)",(0, 4, 7, 11, 2, 6, 9),0.05),
    ("9(#11)",    (0, 4, 7, 10, 2, 6),   0.04),
    ("7(b9,#11)", (0, 4, 7, 10, 1, 6),   0.04),
    ("7(#9)",     (0, 4, 7, 10, 3),      0.04),
    ("m11",       (0, 3, 7, 10, 2, 5),   0.04),
    ("m9(b5)",    (0, 3, 6, 10, 2),      0.04),
    ("m11(b5)",   (0, 3, 6, 10, 5),      0.05),
    ("9sus4",     (0, 5, 7, 10, 2),      0.04),
    ("7sus4(b9)", (0, 5, 7, 10, 1),      0.05),
]

PLUCKED_KEYWORDS = ("harp", "harfe", "arpa", "guitar", "lute", "pizz", "celesta", "marimba")

QUAL_IVS_CORE = {
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7), "5": (0, 7),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "mMaj7": (0, 3, 7, 11),
}


def _is_plucked(part_name: str) -> bool:
    low = (part_name or "").lower()
    return any(re.search(rf"\b{re.escape(k)}", low) for k in PLUCKED_KEYWORDS)


def _part_role(part_name: str, avg_midi: float, is_single_part: bool = False) -> str:
    if is_single_part:
        return "Piano"
    low = (part_name or "").lower()
    if _is_plucked(part_name):
        return "Harp"
    if any(k in low for k in ("timp", "pauk")):
        return "Timp"
    if any(k in low for k in ("picc",)):
        return "Picc"
    if any(k in low for k in ("flute", "flöte", "flauto")):
        return "Fl"
    if any(k in low for k in ("english horn", "cor anglais", "englisch")):
        return "EH"
    if any(k in low for k in ("oboe",)):
        return "Ob"
    if any(k in low for k in ("bass clarinet",)):
        return "BCl"
    if any(k in low for k in ("clarinet", "klarinette")):
        return "Cl"
    if any(k in low for k in ("contrabassoon", "kontrafagott")):
        return "CBsn"
    if any(k in low for k in ("bassoon", "fagott")):
        return "Bsn"
    if any(k in low for k in ("horn", "corno", "hörner")):
        return "Hn"
    if any(k in low for k in ("trumpet", "trompete", "tromba")):
        return "Trp"
    if any(k in low for k in ("trombone", "posaune")):
        return "Tbn"
    if any(k in low for k in ("tuba",)):
        return "Tuba"
    if any(k in low for k in ("contrabass", "double bass", "kontrabass", "bässe", "bass")):
        return "CB"
    if any(k in low for k in ("cello", "vcelle", "violoncello")):
        return "Vc"
    if any(k in low for k in ("viola", "violen", "bratsche")):
        return "Vla"
    if any(k in low for k in ("viol",)):
        if "ii" in low or "2" in low or "zweite" in low:
            return "Vln2"
        return "Vln1"
    if avg_midi < 48:
        return "Bass"
    if avg_midi < 62:
        return "Inner"
    return "Upper"


def _key_sig_alter_map(fifths: int) -> dict[str, int]:
    alters = {s: 0 for s in "ABCDEFG"}
    sharps = ["F", "C", "G", "D", "A", "E", "B"]
    flats  = ["B", "E", "A", "D", "G", "C", "F"]
    if fifths > 0:
        for s in sharps[:fifths]:
            alters[s] = 1
    elif fifths < 0:
        for s in flats[:-fifths]:
            alters[s] = -1
    return alters


def extract_score_notes_with_inheritance(xml_path: str | Path) -> tuple[list[dict[str, Any]], int, dict[int, int], dict[int, float], int]:
    """Parse MusicXML via music21 at concert pitch with broken-chord dur=0.0 inheritance and majority-voted key signatures."""
    import music21

    score = music21.converter.parse(str(xml_path))
    try:
        score = score.toSoundingPitch()
    except Exception:
        pass
    parts = list(score.parts)
    parts_count = len(parts)
    is_single = parts_count <= 1
    total_measures = 0
    fifths_votes: dict[int, Counter] = defaultdict(Counter)
    measure_len: dict[int, float] = {}
    raw_notes: list[dict[str, Any]] = []

    for pidx, part in enumerate(parts):
        pname = part.partName or f"Part{pidx+1}"
        plucked = _is_plucked(pname) and not is_single
        cur_fifths = 0
        part_midis: list[int] = []
        part_events: list[dict[str, Any]] = []

        for m in part.getElementsByClass(music21.stream.Measure):
            mnum = int(m.number)
            if mnum <= 0:
                continue
            total_measures = max(total_measures, mnum)
            ks = m.keySignature
            if ks is not None:
                cur_fifths = int(ks.sharps)
            fifths_votes[mnum][cur_fifths] += 1
            mlen = float(m.barDuration.quarterLength) if m.barDuration else 4.0
            measure_len[mnum] = max(measure_len.get(mnum, 0.0), mlen)

            flat_notes = list(m.flatten().notes)
            onset_max_dur: dict[float, float] = {}
            for el in flat_notes:
                off = round(float(el.offset), 4)
                dur = float(el.quarterLength)
                if dur > 0.01:
                    onset_max_dur[off] = max(onset_max_dur.get(off, 0.0), dur)

            for el in flat_notes:
                off = round(float(el.offset), 4)
                dur = float(el.quarterLength)
                inherited = False
                if dur <= 0.01:
                    dur = onset_max_dur.get(off, 0.5)
                    inherited = True
                tie_type = el.tie.type if el.tie else ""
                pitches = list(el.pitches) if el.isChord else [el.pitch]
                for p in pitches:
                    part_midis.append(int(p.midi))
                    part_events.append({
                        "part_idx": pidx,
                        "part_name": pname,
                        "plucked": plucked,
                        "measure": mnum,
                        "offset": off,
                        "beat": round(off + 1.0, 3),
                        "dur": round(dur, 4),
                        "end": round(min(mlen, off + dur), 4),
                        "midi": int(p.midi),
                        "pc": int(p.pitchClass),
                        "name": p.nameWithOctave.replace("-", "b"),
                        "pc_name": p.name.replace("-", "b"),
                        "step": p.step,
                        "octave": int(p.octave),
                        "alter": int(round(p.alter)) if p.alter is not None else 0,
                        "tie": tie_type,
                        "inherited_dur": inherited,
                    })

        avg_m = sum(part_midis) / len(part_midis) if part_midis else 60.0
        role = _part_role(pname, avg_m, is_single_part=is_single)
        for ev in part_events:
            ev["role"] = role
        raw_notes.extend(part_events)

    # Smart broken-chord cap on multi-part scores when another voice resolves that PC chromatically on beat 1->2
    if parts_count > 1:
        by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in raw_notes:
            by_m[e["measure"]].append(e)
        for evs in by_m.values():
            by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for e in evs:
                by_p[e["part_idx"]].append(e)
            chrom_res_time: dict[int, float] = {}
            for pevs in by_p.values():
                if pevs and pevs[0]["plucked"]:
                    continue
                ps = sorted(pevs, key=lambda x: (x["offset"], x["midi"]))
                for i in range(len(ps) - 1):
                    a, b = ps[i], ps[i + 1]
                    if a["offset"] == 0.0 and abs(b["offset"] - a["end"]) <= 0.05 and abs(b["midi"] - a["midi"]) == 1 and b["offset"] <= 1.05:
                        chrom_res_time[a["pc"]] = min(chrom_res_time.get(a["pc"], 99.0), b["offset"])
            for e in evs:
                if e["inherited_dur"] and e["offset"] == 0.0 and e["pc"] in chrom_res_time:
                    t_res = chrom_res_time[e["pc"]]
                    if e["end"] > t_res:
                        e["dur"] = round(t_res, 4)
                        e["end"] = round(t_res, 4)

    measure_fifths: dict[int, int] = {}
    last_f = 0
    for m in range(1, total_measures + 1):
        if fifths_votes[m]:
            last_f = fifths_votes[m].most_common(1)[0][0]
        measure_fifths[m] = last_f
        measure_len.setdefault(m, 4.0)

    return raw_notes, total_measures, measure_fifths, measure_len, parts_count


def synthesize_acoustic_chroma(
    raw_notes: list[dict[str, Any]],
    total_measures: int,
    measure_len: dict[int, float],
    is_piano: bool = False,
) -> dict[tuple[int, float], np.ndarray]:
    """Deterministic multi-timbre audio synthesis -> real FFT acoustic chroma per half-beat (no external deps)."""
    sr = 11025
    sec_per_qb = 0.25
    m_start_qb: dict[int, float] = {}
    cur = 0.0
    for m in range(1, total_measures + 1):
        m_start_qb[m] = cur
        cur += measure_len.get(m, 4.0)
    total_samples = int(math.ceil((cur + 1.0) * sec_per_qb * sr))
    audio = np.zeros(total_samples, dtype=np.float32)

    str_harms = [(1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10)]
    pluck_harms = [(1, 1.0), (2, 0.35), (3, 0.12)]

    for ev in raw_notes:
        t0 = (m_start_qb[ev["measure"]] + ev["offset"]) * sec_per_qb
        dur_s = max(0.06, ev["dur"] * sec_per_qb)
        use_decay = ev["plucked"] or is_piano
        if use_decay:
            dur_s = max(dur_s, 0.35 if not is_piano else min(1.2, dur_s + 0.25))
        s0 = int(t0 * sr)
        n = min(int(dur_s * sr), total_samples - s0)
        if n <= 16:
            continue
        freq = 440.0 * (2.0 ** ((ev["midi"] - 69) / 12.0))
        t = np.arange(n, dtype=np.float32) / sr
        sig = np.zeros(n, dtype=np.float32)
        for k, amp in (pluck_harms if use_decay else str_harms):
            if freq * k < sr * 0.45:
                sig += amp * np.sin(2.0 * math.pi * freq * k * t)
        if use_decay:
            decay_rate = 2.8 if is_piano else 4.5
            gain = 0.8 if is_piano else 0.45
            env = np.minimum(1.0, t / 0.008) * np.exp(-t * decay_rate) * gain
        else:
            att = np.minimum(1.0, t / 0.03)
            rel = np.minimum(1.0, (dur_s - t) / 0.03)
            env = np.clip(np.minimum(att, rel), 0.0, 1.0)
        reg_w = 1.2 if ev["midi"] < 52 else 1.0
        audio[s0:s0 + n] += (sig * env * reg_w).astype(np.float32)

    peak = float(np.max(np.abs(audio))) or 1.0
    audio_norm = audio / peak

    audio_chroma: dict[tuple[int, float], np.ndarray] = {}
    win_samples = int(0.5 * sec_per_qb * sr)
    freqs_rfft = np.fft.rfftfreq(win_samples, 1.0 / sr)
    pc_masks = []
    for pc in range(12):
        mask = np.zeros_like(freqs_rfft)
        for midi in range(28, 97):
            if midi % 12 == pc:
                f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
                bw = f0 * 0.025
                mask += np.exp(-0.5 * ((freqs_rfft - f0) / max(bw, 3.0)) ** 2)
        pc_masks.append(mask)
    pc_mat = np.stack(pc_masks, axis=0)
    hann = np.hanning(win_samples).astype(np.float32)

    for m in range(1, total_measures + 1):
        hb = 0.0
        mlen = measure_len.get(m, 4.0)
        while hb < mlen - 1e-6:
            s0 = int((m_start_qb[m] + hb) * sec_per_qb * sr)
            seg = audio_norm[s0:s0 + win_samples]
            if len(seg) < win_samples:
                seg = np.pad(seg, (0, win_samples - len(seg)))
            vec = pc_mat @ np.abs(np.fft.rfft(seg * hann))
            norm = float(np.linalg.norm(vec))
            audio_chroma[(m, round(hb + 1.0, 1))] = (vec / norm) if norm > 1e-6 else np.zeros(12)
            hb += 0.5
    return audio_chroma


def compute_symbolic_salience(notes_in_bar: list[dict[str, Any]], beat_start: float, beat_end: float):
    pc_energy = np.zeros(12, dtype=np.float64)
    pc_spell_votes: dict[int, Counter] = defaultdict(Counter)
    active_notes = []
    for ev in notes_in_bar:
        ov = min(ev["end"], beat_end) - max(ev["offset"], beat_start)
        if ov <= 1e-4:
            continue
        active_notes.append(ev)
        inst_w = 0.55 if ev["plucked"] else 1.5
        dur_bonus = 1.0 + 0.35 * min(ev["dur"], 3.0)
        w = ov * inst_w * dur_bonus
        pc_energy[ev["pc"]] += w
        pc_spell_votes[ev["pc"]][ev["pc_name"]] += w

    bass_ev = None
    if active_notes:
        non_pluck = [e for e in active_notes if not e["plucked"]]
        lowest_all = min(active_notes, key=lambda e: e["midi"])
        if non_pluck:
            lowest_ens = min(non_pluck, key=lambda e: e["midi"])
            bass_ev = lowest_ens if lowest_ens["midi"] <= lowest_all["midi"] + 12 else lowest_all
        else:
            bass_ev = lowest_all
    return pc_energy, pc_spell_votes, bass_ev, active_notes


def rank_chord_candidates(
    sym_vec: np.ndarray,
    aud_vec: np.ndarray,
    bass_pc: int | None,
    pc_spell: dict[int, Counter],
    fifths: int,
    modern_mode: bool = False,
    top_k: int = 3,
) -> list[str]:
    s_sum = float(np.sum(sym_vec))
    if s_sum < 1e-6:
        return []
    s_norm = sym_vec / s_sum
    a_sum = float(np.sum(aud_vec))
    a_norm = (aud_vec / a_sum) if a_sum > 1e-6 else s_norm
    fused = 0.78 * s_norm + 0.22 * a_norm
    default_names = PC_NAMES_FLAT if fifths < 0 else PC_NAMES_SHARP

    def name_of(pc: int) -> str:
        if pc in pc_spell and pc_spell[pc]:
            return pc_spell[pc].most_common(1)[0][0]
        return default_names[pc]

    templates = MODERN_TEMPLATES if modern_mode else CLASSICAL_TEMPLATES
    scored = []
    present_pcs = {pc for pc in range(12) if s_norm[pc] >= 0.04}
    for root in range(12):
        for q, ivs, pen in templates:
            tpl = {(root + iv) % 12 for iv in ivs}
            covered = sum(fused[pc] for pc in tpl)
            missing = tpl - present_pcs
            miss_pen = 0.0
            for mpc in missing:
                iv = (mpc - root) % 12
                if iv == 0:
                    miss_pen += 0.28
                elif iv in (3, 4):
                    miss_pen += 0.25
                elif iv in (10, 11):
                    miss_pen += 0.22
                elif iv == 7:
                    miss_pen += 0.07
                else:
                    miss_pen += 0.14
            extra_energy = sum(fused[pc] for pc in range(12) if pc not in tpl)
            bass_bonus = 0.0
            if bass_pc is not None:
                if bass_pc == root:
                    bass_bonus = 0.07
                elif bass_pc in tpl:
                    bass_bonus = 0.03
                else:
                    bass_bonus = -0.05
            score = covered - 0.55 * extra_energy - miss_pen - pen + bass_bonus
            rname = name_of(root)
            sym = f"{rname}{q}"
            if bass_pc is not None and bass_pc != root:
                sym += f"/{name_of(bass_pc)}"
            ncts = [name_of(pc) for pc in sorted(present_pcs - tpl, key=lambda c: -s_norm[c])]
            scored.append((score, covered, sym, ncts))

    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for sc, cov, sym, ncts in scored:
        key = sym.split("/")[0]
        if key in seen:
            continue
        seen.add(key)
        nct_s = f",nct={'+'.join(ncts[:2])}" if ncts else ""
        out.append(f"{sym}({int(round(cov*100))}%{nct_s})")
        if len(out) >= top_k:
            break
    return out


def _match_triad_or_seventh_name(pcs: set[int], pc_names: dict[int, str], bass_pc: int | None) -> str | None:
    if len(pcs) < 3:
        return None
    best = None
    for r in pcs:
        ivs = frozenset((p - r) % 12 for p in pcs)
        for q, tivs, pen in CLASSICAL_TEMPLATES[:13]:
            if frozenset(tivs) == ivs:
                score = 1.0 - pen + (0.08 if r == bass_pc else 0.0)
                rname = pc_names.get(r, PC_NAMES_SHARP[r])
                sym = f"{rname}{q}"
                if bass_pc is not None and bass_pc != r:
                    sym += f"/{pc_names.get(bass_pc, PC_NAMES_SHARP[bass_pc])}"
                if best is None or score > best[0]:
                    best = (score, sym)
    return best[1] if best else None


def detect_counterpoint_and_omr_tags(
    notes_bar: list[dict[str, Any]],
    prev_bar_notes: list[dict[str, Any]],
    fifths: int,
    prev_fifths: int,
    long_pedal_pc: int | None,
    long_pedal_name: str | None,
    prev_b4_vec: np.ndarray | None,
    cur_b1_vec: np.ndarray,
    cur_b1_bass_ev: dict[str, Any] | None,
    parts_count: int,
) -> list[str]:
    """Compute universal counterpoint, pedal-law, and OMR-sanity tags for one measure."""
    tags: list[str] = []
    alters_ks = _key_sig_alter_map(fifths)
    by_part: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in notes_bar:
        by_part[e["part_idx"]].append(e)
    prev_by_part: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in prev_bar_notes:
        prev_by_part[e["part_idx"]].append(e)

    # 1. Cross-bar accidental drop & suspensions (multi-part or sustained voices)
    cross_drops, sus_list, dropped_repl = [], [], []
    if parts_count > 1:
        for pidx, evs in by_part.items():
            evs_s = sorted(evs, key=lambda x: (x["offset"], x["midi"]))
            pevs = sorted(prev_by_part.get(pidx, []), key=lambda x: (x["offset"], x["midi"]))
            if not evs_s or not pevs:
                continue
            max_end = max(e["end"] for e in pevs)
            last_prev = [e for e in pevs if e["end"] >= max_end - 0.1]
            first_cur = [e for e in evs_s if e["offset"] <= 0.05]
            for lp in last_prev:
                for fc in first_cur:
                    if (
                        fifths == prev_fifths
                        and lp["step"] == fc["step"]
                        and lp["octave"] == fc["octave"]
                        and lp["alter"] != alters_ks[lp["step"]]
                        and fc["alter"] == alters_ks[fc["step"]]
                        and lp["midi"] != fc["midi"]
                    ):
                        cross_drops.append(f"{fc['role']}:{lp['name']}->{fc['name']}")
                        dropped_repl.append((fc["pc"], lp["pc"], lp["pc_name"]))
                    if lp["midi"] == fc["midi"] and not fc["plucked"]:
                        for lt in [e for e in evs_s if abs(e["offset"] - fc["end"]) <= 0.1]:
                            if lt["midi"] - fc["midi"] in (-1, -2):
                                sus_list.append(f"{fc['role']}:{fc['name']}->{lt['name']}@b{lt['beat']:.1f}")

    if cross_drops:
        tags.append(f"<CROSS_BAR_ACC_DROP({', '.join(sorted(set(cross_drops))[:3])})>")
        rep_vec = cur_b1_vec.copy()
        pc_nm = {e["pc"]: e["pc_name"] for e in notes_bar if e["offset"] <= 0.05}
        for fpc, tpc, tnm in dropped_repl:
            if rep_vec[fpc] > 0:
                rep_vec[tpc] += rep_vec[fpc]
                rep_vec[fpc] = 0.0
                pc_nm[tpc] = tnm
        spell_c = {pc: Counter({nm: 1.0}) for pc, nm in pc_nm.items()}
        rcands = rank_chord_candidates(rep_vec, rep_vec, cur_b1_bass_ev["pc"] if cur_b1_bass_ev else None, spell_c, fifths, top_k=1)
        if rcands:
            tags.append(f"<OMR_REPAIRED_B1({rcands[0]})>")
    if sus_list:
        tags.append(f"<SUS_RESOLVE({', '.join(sorted(set(sus_list))[:3])})>")

    # 2. Same-bar accidental conflict across parts (multi-part)
    if parts_count > 1:
        step_names: dict[str, set[str]] = defaultdict(set)
        for e in notes_bar:
            if not e["plucked"] or e["dur"] >= 0.5:
                step_names[e["step"]].add(e["pc_name"])
        conflicts = []
        for step, names in step_names.items():
            if len(names) >= 2:
                part_sets: dict[str, set[int]] = defaultdict(set)
                for e in notes_bar:
                    if e["step"] == step:
                        part_sets[e["pc_name"]].add(e["part_idx"])
                if len(part_sets) >= 2 and len(set().union(*part_sets.values())) >= 2:
                    conflicts.append("/".join(sorted(names)))
        if conflicts:
            tags.append(f"<BAR_ACC_CONFLICT({', '.join(sorted(set(conflicts))[:3])})>")

    # 3. Chromatic appoggiaturas & deterministic <APP_RESOLVED_CHORD> (multi-part)
    app_subs: dict[int, tuple[int, int, str]] = {}
    if parts_count > 1:
        chrom_apps = []
        for pidx, evs in by_part.items():
            if evs and evs[0]["plucked"]:
                continue
            evs_s = sorted(evs, key=lambda x: (x["offset"], x["midi"]))
            for i in range(len(evs_s) - 1):
                a, b = evs_s[i], evs_s[i + 1]
                if abs(b["offset"] - a["end"]) <= 0.05 and a["offset"] in (0.0, 2.0) and a["dur"] <= 1.0 and b["dur"] >= a["dur"]:
                    diff = b["midi"] - a["midi"]
                    if abs(diff) == 1:
                        chrom_apps.append(f"{a['role']}:{a['name']}->{b['name']}@b{b['beat']:.1f}")
                        if a["offset"] == 0.0:
                            app_subs[pidx] = (a["pc"], b["pc"], b["pc_name"])
                    elif diff == -2 and a["offset"] == 0.0 and b["dur"] > a["dur"]:
                        app_subs[pidx] = (a["pc"], b["pc"], b["pc_name"])
        if chrom_apps:
            tags.append(f"<CHROM_APP({', '.join(sorted(set(chrom_apps))[:4])})>")
        if app_subs:
            resolved_away_pcs = {from_pc for from_pc, _, _ in app_subs.values()}
            res_pcs, pc_nm = set(), {}
            for e in notes_bar:
                if e["offset"] <= 0.05 and not e["plucked"]:
                    if e["part_idx"] in app_subs and e["pc"] == app_subs[e["part_idx"]][0]:
                        _, tpc, tnm = app_subs[e["part_idx"]]
                        res_pcs.add(tpc)
                        pc_nm[tpc] = tnm
                    elif e["inherited_dur"] and e["pc"] in resolved_away_pcs:
                        continue
                    else:
                        res_pcs.add(e["pc"])
                        pc_nm[e["pc"]] = e["pc_name"]
            rname = _match_triad_or_seventh_name(res_pcs, pc_nm, cur_b1_bass_ev["pc"] if cur_b1_bass_ev else None)
            if rname:
                tags.append(f"<APP_RESOLVED_CHORD(b1->{rname})>")

        # 4. Melodic triad arpeggio outline
        mel_arpegs = []
        for evs in by_part.values():
            if evs and evs[0]["plucked"]:
                continue
            evs_s = sorted(evs, key=lambda x: x["offset"])
            for i in range(len(evs_s) - 2):
                w = evs_s[i:i + 3]
                pcs = {x["pc"] for x in w}
                if len(pcs) == 3 and (w[-1]["end"] - w[0]["offset"]) <= 2.05:
                    for r in pcs:
                        ivs = frozenset((p - r) % 12 for p in pcs)
                        if ivs in (frozenset({0, 4, 7}), frozenset({0, 3, 7})):
                            q = "" if 4 in ivs else "m"
                            rname = next(x["pc_name"] for x in w if x["pc"] == r)
                            mel_arpegs.append(f"{w[0]['role']}@b{w[0]['beat']:.1f}:{'-'.join(x['name'] for x in w)}={rname}{q}")
                            break
        if mel_arpegs:
            tags.append(f"<MEL_ARPEG({', '.join(sorted(set(mel_arpegs))[:2])})>")

        # 5. Upper triad over #-spelled chromatic bass
        for beat_off in (0.0, 2.0, 3.0):
            b_notes = [e for e in notes_bar if e["offset"] < beat_off + 1.0 and e["end"] > beat_off]
            if len(b_notes) < 3:
                continue
            low_ev = min(b_notes, key=lambda x: x["midi"])
            if low_ev["alter"] > 0:
                upper_pcs = {e["pc"] for e in b_notes if e["part_idx"] != low_ev["part_idx"] or e["midi"] != low_ev["midi"]}
                if len(upper_pcs) == 3 and low_ev["pc"] not in upper_pcs:
                    pc_nm = {e["pc"]: e["pc_name"] for e in b_notes}
                    for r in upper_pcs:
                        if frozenset((p - r) % 12 for p in upper_pcs) == frozenset({0, 4, 7}):
                            tags.append(f"<UPPER_TRIAD_OVER_CHROM_BASS(b{beat_off+1:g}:{pc_nm[r]}/{low_ev['pc_name']})>")
                            break

        # 6. Barline vanished PC alert
        if prev_b4_vec is not None and float(np.sum(prev_b4_vec)) > 1e-6 and float(np.sum(cur_b1_vec)) > 1e-6:
            pnorm = prev_b4_vec / float(np.sum(prev_b4_vec))
            cnorm = cur_b1_vec / float(np.sum(cur_b1_vec))
            dropped = [PC_NAMES_FLAT[pc] if fifths < 0 else PC_NAMES_SHARP[pc] for pc in range(12) if pnorm[pc] >= 0.22 and cnorm[pc] < 0.02]
            if dropped:
                tags.append(f"<PC_VANISHED_AT_B1({'+'.join(dropped)})>")

        # 7. [UNISON_ONLY], [NO_3RD], sustained-5th <PEDAL_SUS_ADD2>, <PEDAL_CT_DIM>
        ens_pcs = {e["pc"] for e in notes_bar if not e["plucked"]}
        all_pcs = {e["pc"] for e in notes_bar}
        if len(all_pcs) == 1 and all_pcs:
            tags.append(f"[UNISON_ONLY({notes_bar[0]['pc_name']})]")
        elif 2 <= len(ens_pcs) <= 3:
            for r in ens_pcs:
                ivs = {(p - r) % 12 for p in all_pcs}
                if 7 in ivs and 3 not in ivs and 4 not in ivs and 10 in ivs and len(ivs) <= 4:
                    rname = next(e["pc_name"] for e in notes_bar if e["pc"] == r)
                    tags.append(f"[NO_3RD({rname}7no3)]")
                    break

        if long_pedal_pc is not None and long_pedal_name:
            fifth_pc = (long_pedal_pc + 7) % 12
            has_sust_5th = any(
                e["pc"] == fifth_pc and e["offset"] <= 0.05 and e["dur"] >= 2.0 and not e["plucked"]
                for e in notes_bar
            )
            b1_pcs = {e["pc"] for e in notes_bar if e["offset"] <= 0.05 and e["end"] > 0.0}
            b12_sust = {e["pc"] for e in notes_bar if e["offset"] < 2.0 and e["end"] > 0.0 and e["dur"] >= 1.0}
            b12_post_app = set(b12_sust)
            for _, (_, tpc, _) in app_subs.items():
                b12_post_app.add(tpc)
            for e in notes_bar:
                if e["offset"] <= 1.5 and e["end"] > 0.5 and e["dur"] >= 0.5:
                    if (e["pc"] - long_pedal_pc) % 12 in (0, 2, 5, 7):
                        b12_post_app.add(e["pc"])
            rel1 = {(p - long_pedal_pc) % 12 for p in b1_pcs}
            rel_s = {(p - long_pedal_pc) % 12 for p in b12_sust}
            rel_a = {(p - long_pedal_pc) % 12 for p in b12_post_app}
            if has_sust_5th and (
                ({0, 5, 7}.issubset(rel1) and 2 in rel1 and 3 not in rel1 and 4 not in rel1)
                or ({0, 5, 7}.issubset(rel_s) and 2 in rel_s and 3 not in rel_s and 4 not in rel_s)
                or ({0, 2, 5, 7}.issubset(rel_a) and 3 not in rel_a and 4 not in rel_a)
            ):
                tags.append(f"<PEDAL_SUS_ADD2({long_pedal_name}sus4(add2))>")
            ens_long = {e["pc"] for e in notes_bar if not e["plucked"] and e["dur"] >= 2.0}
            rel_long = {(p - long_pedal_pc) % 12 for p in ens_long}
            if {0, 3, 9}.issubset(rel_long) or {0, 3, 6, 9}.issubset(rel_long):
                tags.append(f"<PEDAL_CT_DIM({long_pedal_name}dim7)>")

    return tags


def detect_parallel_and_sequence_spans(bar_chroma: dict[int, np.ndarray], total_measures: int):
    """Pure-score self-similarity parallel-passage (shift=0, len>=4) & transposed-sequence (shift!=0, len>=2) detector."""
    parallel_ref: dict[int, list[str]] = defaultdict(list)
    norms = {
        m: (v / float(np.linalg.norm(v)) if float(np.linalg.norm(v)) > 1e-6 else np.zeros(12))
        for m, v in bar_chroma.items()
    }
    spans, seq_spans = [], []
    for a in range(1, total_measures - 3):
        for b in range(a + 4, total_measures - 3):
            L, sim_sum = 0, 0.0
            while a + L <= total_measures and b + L <= total_measures:
                s = float(np.dot(norms.get(a + L, np.zeros(12)), norms.get(b + L, np.zeros(12))))
                if s >= 0.80:
                    sim_sum += s
                    L += 1
                else:
                    break
            if L >= 4 and (sim_sum / L) >= 0.88:
                spans.append((L, sim_sum / L, a, b, 0))
    for a in range(1, total_measures - 2):
        for b in range(a + 2, min(total_measures - 1, a + 10)):
            for shift in range(1, 12):
                L, sim_sum = 0, 0.0
                while a + L <= total_measures and b + L <= total_measures:
                    s = float(np.dot(np.roll(norms.get(a + L, np.zeros(12)), shift), norms.get(b + L, np.zeros(12))))
                    if s >= 0.85:
                        sim_sum += s
                        L += 1
                    else:
                        break
                if L >= 2 and (sim_sum / L) >= 0.89:
                    sh_signed = shift if shift <= 6 else shift - 12
                    seq_spans.append((L, sim_sum / L, a, b, sh_signed))

    spans.sort(key=lambda x: (-x[0], -x[1]))
    kept = []
    for sp in spans:
        L, sim, a, b, sh = sp
        if any(a >= ka and a + L <= ka + kL and b >= kb and b + L <= kb + kL and (b - a) == (kb - ka) for kL, _, ka, kb, _ in kept):
            continue
        kept.append(sp)
        for k in range(L):
            parallel_ref[b + k].append(f"m.{a + k}")
            parallel_ref[a + k].append(f"m.{b + k}")

    seq_spans.sort(key=lambda x: (-x[0], -x[1]))
    kept_seq = []
    for sp in seq_spans:
        L, sim, a, b, sh = sp
        if any(a == ka and b == kb for _, _, ka, kb, _ in kept_seq):
            continue
        kept_seq.append(sp)
        for k in range(L):
            parallel_ref[b + k].append(f"SEQ:m.{a + k}({sh:+d}st)")
    return kept[:15], kept_seq[:12], parallel_ref


def format_voice_leading_lines(notes_bar: list[dict[str, Any]]) -> list[str]:
    by_part: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in notes_bar:
        by_part[(e["part_idx"], e["role"], e["part_name"])].append(e)
    lines = []
    for (pidx, role, _), evs in sorted(by_part.items()):
        evs_s = sorted(evs, key=lambda x: (x["offset"], x["midi"]))
        grouped = []
        for e in evs_s:
            if grouped and abs(grouped[-1]["offset"] - e["offset"]) < 0.02 and abs(grouped[-1]["dur"] - e["dur"]) < 0.05:
                grouped[-1]["names"].append(e["name"])
            else:
                grouped.append({
                    "beat": e["beat"], "offset": e["offset"], "dur": e["dur"],
                    "names": [e["name"]], "tie": e["tie"], "inh": e["inherited_dur"],
                })
        toks = []
        for g in grouped:
            ns = "+".join(dict.fromkeys(g["names"]))
            tmark = "~" if g["tie"] in ("continue", "stop") else ""
            imark = "*" if g["inh"] else ""
            toks.append(f"b{g['beat']:g}:{tmark}{ns}({g['dur']:g}){imark}")
        label = f"{role}{pidx}" if role in ("Vla", "Vc", "CB", "Harp") else role
        lines.append(f"    {label:6s}: " + " -> ".join(toks))
    return lines


def analyze_score_salience_bundle(xml_path: str | Path, modern_mode: bool = False) -> dict[str, Any]:
    """End-to-end pure-score feature bundle: acoustic chroma, salience Top-3, counterpoint/OMR tags, and parallel map."""
    raw_notes, total_measures, measure_fifths, measure_len, parts_count = extract_score_notes_with_inheritance(xml_path)
    audio_chroma = synthesize_acoustic_chroma(raw_notes, total_measures, measure_len, is_piano=(parts_count <= 1))

    notes_by_bar: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in raw_notes:
        notes_by_bar[e["measure"]].append(e)

    bar_chroma: dict[int, np.ndarray] = {}
    beat_data: dict[int, list[dict[str, Any]]] = {}
    prev_hb_vec = None

    for m in range(1, total_measures + 1):
        bvec = np.zeros(12)
        beats_info = []
        hb = 0.0
        mlen = measure_len.get(m, 4.0)
        while hb < mlen - 1e-6:
            bnum = round(hb + 1.0, 1)
            sym_v, spell_v, bass_ev, _ = compute_symbolic_salience(notes_by_bar[m], hb, hb + 0.5)
            aud_v = audio_chroma.get((m, bnum), np.zeros(12))
            bvec += sym_v
            cur_comb = 0.75 * (sym_v / (np.linalg.norm(sym_v) or 1.0)) + 0.25 * aud_v
            cur_comb = cur_comb / (np.linalg.norm(cur_comb) or 1.0)
            nov = float(1.0 - np.dot(prev_hb_vec, cur_comb)) if prev_hb_vec is not None else 1.0
            prev_hb_vec = cur_comb
            cands = rank_chord_candidates(
                sym_v, aud_v, bass_ev["pc"] if bass_ev else None,
                spell_v, measure_fifths[m], modern_mode=modern_mode, top_k=3,
            )
            s_tot = float(np.sum(sym_v)) or 1.0
            top_pcs = []
            for pc in np.argsort(-sym_v):
                if sym_v[pc] / s_tot >= 0.07:
                    nm = spell_v[pc].most_common(1)[0][0] if spell_v[pc] else PC_NAMES_SHARP[pc]
                    top_pcs.append(f"{nm}:{int(round(sym_v[pc]/s_tot*100))}")
            beats_info.append({
                "beat": bnum,
                "bass": bass_ev["name"] if bass_ev else "-",
                "bass_ev": bass_ev,
                "top_pcs": top_pcs,
                "nov": round(nov, 2),
                "cands": cands,
                "sym_v": sym_v,
            })
            hb += 0.5
        bar_chroma[m] = bvec
        beat_data[m] = beats_info

    # Long pedal detection
    bar_bass_info = {}
    for m in range(1, total_measures + 1):
        bev = beat_data[m][0]["bass_ev"] if beat_data[m] else None
        bar_bass_info[m] = (bev["pc"], bev["pc_name"]) if bev else (None, "")
    long_pedal: dict[int, tuple[int, str, str]] = {}
    m = 1
    while m <= total_measures:
        bpc, bnm = bar_bass_info[m]
        if bpc is None:
            m += 1
            continue
        k = m
        while k <= total_measures and bar_bass_info[k][0] == bpc:
            k += 1
        if k - m >= 2:
            for j in range(m, k):
                long_pedal[j] = (bpc, bnm, f"LONG_PEDAL({bnm},{k-m}bars)")
        m = k

    kept_par, kept_seq, parallel_ref = detect_parallel_and_sequence_spans(bar_chroma, total_measures)

    bar_tags: dict[int, list[str]] = {}
    bar_vl: dict[int, list[str]] = {}
    for m in range(1, total_measures + 1):
        lp = long_pedal.get(m)
        prev_b4 = beat_data[m - 1][-2]["sym_v"] if m > 1 and len(beat_data[m - 1]) >= 2 else None
        cur_b1 = beat_data[m][0]["sym_v"] if beat_data[m] else np.zeros(12)
        cur_b1_bev = beat_data[m][0]["bass_ev"] if beat_data[m] else None
        tags = detect_counterpoint_and_omr_tags(
            notes_by_bar[m], notes_by_bar.get(m - 1, []),
            measure_fifths[m], measure_fifths.get(m - 1, measure_fifths[m]),
            lp[0] if lp else None, lp[1] if lp else None,
            prev_b4, cur_b1, cur_b1_bev, parts_count,
        )
        if lp:
            tags.insert(0, f"[{lp[2]}]")
        if m in parallel_ref:
            refs = list(dict.fromkeys(parallel_ref[m]))[:2]
            ref_strs = []
            for r in refs:
                if r.startswith("m."):
                    rm = int(r[2:])
                    rc = beat_data[rm][0]["cands"][0] if beat_data.get(rm) and beat_data[rm][0]["cands"] else "?"
                    ref_strs.append(f"{r}({rc})")
                else:
                    ref_strs.append(r)
            tags.append(f"<PARALLEL_REF({'; '.join(ref_strs)})>")
        bar_tags[m] = tags
        if parts_count > 1:
            bar_vl[m] = format_voice_leading_lines(notes_by_bar[m])

    return {
        "total_measures": total_measures,
        "parts_count": parts_count,
        "measure_fifths": measure_fifths,
        "measure_len": measure_len,
        "bar_tags": bar_tags,
        "bar_vl": bar_vl,
        "parallel_spans": [{"src": [a, a + L - 1], "dst": [b, b + L - 1], "len": L, "sim": round(sim, 3)} for L, sim, a, b, _ in kept_par],
        "sequence_spans": [{"src": [a, a + L - 1], "dst": [b, b + L - 1], "len": L, "shift": sh, "sim": round(sim, 3)} for L, sim, a, b, sh in kept_seq],
        "beats": {
            m: [
                {"beat": b["beat"], "bass": b["bass"], "nov": b["nov"], "top_pcs": b["top_pcs"], "cands": b["cands"]}
                for b in beat_data[m]
            ]
            for m in range(1, total_measures + 1)
        },
    }


def _chord_pcs_for_fit(sym: str) -> set[int]:
    s = normalize_chord_symbol(sym)
    parts = s.split("/", 1)
    m = re.match(r"^([A-G][#b]{0,2})(.*)$", parts[0])
    if not m or m.group(1) not in PC_MAP:
        return set()
    r = PC_MAP[m.group(1)]
    q = infer_quality_from_symbol(s)
    pcs = {(r + iv) % 12 for iv in QUAL_IVS_CORE.get(q, (0, 4, 7))}
    rest = m.group(2)
    if q == "aug" and "7" in rest and "maj7" not in rest.lower():
        pcs.add((r + 10) % 12)
    if "6" in rest and "b6" not in rest:
        pcs.add((r + 9) % 12)
    if "9" in rest and "b9" not in rest and "#9" not in rest:
        pcs.add((r + 2) % 12)
    if "b9" in rest or "b2" in rest:
        pcs.add((r + 1) % 12)
    if "#11" in rest:
        pcs.add((r + 6) % 12)
    if "13" in rest and "b13" not in rest:
        pcs.add((r + 9) % 12)
    if "b5" in rest:
        pcs.discard((r + 7) % 12)
        pcs.add((r + 6) % 12)
    if len(parts) == 2 and parts[1] in PC_MAP:
        pcs.add(PC_MAP[parts[1]])
    return pcs


def acoustic_fit_score(sym: str, beat_entry: dict[str, Any]) -> float:
    """Missing-tone-aware acoustic fit % (penalizes chords claiming absent sounding notes)."""
    pcs = _chord_pcs_for_fit(sym)
    if not pcs or not beat_entry:
        return 0.0
    tot = hit = 0
    present = set()
    for tok in beat_entry.get("top_pcs", []):
        nm, ps = tok.split(":")
        p = int(ps)
        tot += p
        pc = PC_MAP.get(nm)
        if pc is not None:
            present.add(pc)
            if pc in pcs:
                hit += p
    if not tot:
        return 0.0
    return 100.0 * hit / tot - 14.0 * len(pcs - present)


def _rq_key(sym: str) -> tuple[int | None, str]:
    s = normalize_chord_symbol(sym)
    base = s.split("/", 1)[0]
    m = re.match(r"^([A-G][#b]{0,2})(.*)$", base)
    if not m or m.group(1) not in PC_MAP:
        return None, "other"
    return PC_MAP[m.group(1)], infer_quality_from_symbol(s)


def merge_multiview_consensus(
    runs: dict[str, list[dict[str, Any]]],
    salience_bundle: dict[str, Any],
    run_weights: dict[str, float] | None = None,
    beat_tol: float = 0.55,
) -> list[dict[str, Any]]:
    """Deterministic multi-view consensus merger with missing-tone-aware acoustic fit & counterpoint tag bonuses."""
    names = list(runs.keys())
    weights = run_weights or {k: 1.0 for k in names}
    by_m = {k: defaultdict(list) for k in names}
    for k, evs in runs.items():
        for e in evs:
            by_m[k][int(e.get("measure", e.get("measure_index", 1)))].append(e)

    total_m = int(salience_bundle.get("total_measures", 0))
    bar_tags = salience_bundle.get("bar_tags", {})
    beats_map = salience_bundle.get("beats", {})

    def _tag_bonus(sym: str, hdr: str, beat: float, sal_m: list[dict[str, Any]]) -> float:
        bonus = 0.0
        s_norm = normalize_chord_symbol(sym)
        m_sus = re.search(r"<PEDAL_SUS_ADD2\((.+?)\)>", hdr)
        if m_sus and beat <= 1.5 and _rq_key(s_norm) == _rq_key(m_sus.group(1)):
            bonus += 50.0
        m_dim = re.search(r"<PEDAL_CT_DIM\((.+?)\)>", hdr)
        if m_dim and beat <= 1.5 and _rq_key(s_norm) == _rq_key(m_dim.group(1)):
            bonus += 50.0
        m_app = re.search(r"<APP_RESOLVED_CHORD\(b1->(.+?)\)>", hdr)
        if m_app and beat <= 2.1 and _rq_key(s_norm) == _rq_key(m_app.group(1)):
            bonus += 45.0
        m_ut = re.search(r"<UPPER_TRIAD_OVER_CHROM_BASS\(b([0-9.]+):(.+?)\)>", hdr)
        if m_ut and abs(float(m_ut.group(1)) - beat) <= 0.5 and _rq_key(s_norm) == _rq_key(m_ut.group(2)):
            bonus += 50.0
        m_n3 = re.search(r"\[NO_3RD\(([A-G][#b]?)7no3\)\]", hdr)
        if m_n3 and "no3" in s_norm.lower():
            bonus += 40.0
        nb_half = [x for x in sal_m if abs(float(x["beat"]) - (beat + 0.5)) < 0.05 and x.get("nov", 0) >= 0.25]
        if nb_half and "dim7" in s_norm.lower():
            if any("dim7" in c.lower() for c in nb_half[0].get("cands", [])):
                bonus += 65.0
        return bonus

    merged: list[dict[str, Any]] = []
    for m in range(1, total_m + 1):
        tags_m = bar_tags.get(m) or bar_tags.get(str(m)) or []
        hdr = " ".join(tags_m)
        sal_m = beats_map.get(m) or beats_map.get(str(m)) or []

        pts = []
        for k in names:
            for e in by_m[k][m]:
                pts.append((float(e.get("beat", e.get("beat_in_measure", 1.0))), k, e))
        pts.sort(key=lambda x: (x[0], x[1]))

        clusters = []
        for b, k, e in pts:
            placed = False
            for cl in clusters:
                if k not in cl["by_run"] and abs(cl["beat"] - b) <= beat_tol:
                    cl["by_run"][k] = e
                    cl["beats"].append(b)
                    placed = True
                    break
            if not placed:
                clusters.append({"beat": b, "beats": [b], "by_run": {k: e}})

        for cl in clusters:
            n_v = len(cl["by_run"])
            b_rep = round(sorted(cl["beats"])[len(cl["beats"]) // 2], 2)
            be = min(sal_m, key=lambda x: abs(float(x["beat"]) - b_rep)) if sal_m else {}

            if len(names) >= 3 and n_v == 1:
                ev0 = next(iter(cl["by_run"].values()))
                sym0 = ev0.get("symbol") or ev0.get("chord_symbol") or ""
                if _tag_bonus(sym0, hdr, b_rep, sal_m) < 40.0:
                    continue

            votes: Counter = Counter()
            ev_by_rq: dict[tuple[int | None, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
            for k, ev in cl["by_run"].items():
                sym = ev.get("symbol") or ev.get("chord_symbol") or ""
                key = _rq_key(sym)
                votes[key] += weights.get(k, 1.0)
                ev_by_rq[key].append((k, ev))

            best_ev = None
            best_sc = -1e9
            for key, items in ev_by_rq.items():
                rep = sorted(items, key=lambda x: -weights.get(x[0], 1.0))[0][1]
                sym = rep.get("symbol") or rep.get("chord_symbol") or ""
                tb = _tag_bonus(sym, hdr, b_rep, sal_m)
                fs = acoustic_fit_score(sym, be)
                nb_half = [x for x in sal_m if abs(float(x["beat"]) - (b_rep + 0.5)) < 0.05 and x.get("nov", 0) >= 0.25]
                if nb_half:
                    fs = max(fs, acoustic_fit_score(sym, nb_half[0]))
                sc = votes[key] * 65.0 + fs + tb
                if sc > best_sc:
                    best_sc = sc
                    best_ev = dict(rep)

            if best_ev is not None:
                m_sus = re.search(r"<PEDAL_SUS_ADD2\((.+?)\)>", hdr)
                sym_cur = best_ev.get("symbol") or best_ev.get("chord_symbol") or ""
                if m_sus and b_rep <= 1.5 and "sus" not in sym_cur.lower():
                    psym = m_sus.group(1)
                    if be.get("bass", "").startswith(psym[0]) and acoustic_fit_score(sym_cur, be) < 90.0:
                        if "symbol" in best_ev:
                            best_ev["symbol"] = psym
                        if "chord_symbol" in best_ev:
                            best_ev["chord_symbol"] = psym
                merged.append(best_ev)

    return merged


def _extract_target_bar_blocks_from_slices(slices_dir: Path) -> dict[int, str]:
    """Parse [TARGET] m.XX blocks from exported slice_*.txt files."""
    bars: dict[int, str] = {}
    for p in sorted(slices_dir.glob("slice_*.txt")):
        cur_m: int | None = None
        buf: list[str] = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m_tgt = re.match(r"^\[TARGET\]\s+m\.(\d+)\b", line)
            if m_tgt:
                if cur_m is not None:
                    bars[cur_m] = "\n".join(buf)
                cur_m = int(m_tgt.group(1))
                buf = [line]
            elif line.startswith("[CONTEXT]") or line.startswith("[CTX]") or line.startswith("=== "):
                if cur_m is not None:
                    bars[cur_m] = "\n".join(buf)
                    cur_m = None
                    buf = []
            elif cur_m is not None:
                buf.append(line)
        if cur_m is not None:
            bars[cur_m] = "\n".join(buf)
    return bars


def _load_events_from_json_file(p: Path) -> list[dict[str, Any]]:
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        evs = raw.get("events") or []
    elif isinstance(raw, list):
        evs = raw
    else:
        evs = []
    return [e for e in evs if isinstance(e, dict)]


def build_sequential_critic_packet(
    slices_dir: str | Path,
    *,
    half: int = 1,
    style: str = "classical",
    bachi_events: list[dict[str, Any]] | None = None,
    h1_out_file: str | Path | None = None,
) -> dict[str, Any]:
    """Build Stage-2 Sequential Two-Half Global Self-Consistency Critic packet (critic_h1.txt / critic_h2.txt).

    Works identically for multi-part orchestral (classical/romantic) and single-part piano (modern/impressionist):
    - Half 1 (m.1..mid): gathers Stage-1 slice outputs (`slice_*_out.json`), acoustic salience fit%, BACHI prior,
      counterpoint/pedal/OMR tags, high-novelty unvoted shifts, and voice-leading / piano LH-RH blocks.
    - Half 2 (mid+1..N): reads finalized `critic_h1_out.json` and injects `[HALF1_PARALLEL_FINAL]` alignment
      for every bar mapped from Half-1 via `parallel_map.json`.
    """
    sdir = Path(slices_dir)
    sal_p = sdir / "acoustic_salience.json"
    par_p = sdir / "parallel_map.json"
    sal_data = json.loads(sal_p.read_text(encoding="utf-8")) if sal_p.is_file() else {}
    par_data = json.loads(par_p.read_text(encoding="utf-8")) if par_p.is_file() else {}

    bar_blocks = _extract_target_bar_blocks_from_slices(sdir)
    total_m = int(sal_data.get("total_measures") or (max(bar_blocks.keys()) if bar_blocks else 0))
    if total_m <= 0:
        raise ValueError(f"无法从 {sdir} 确定总小节数")

    mid = (total_m + 1) // 2
    m_start, m_end = (1, mid) if half == 1 else (mid + 1, total_m)
    is_classical = str(style or "classical").strip().lower() in ("classical", "romantic")
    parts_count = int(sal_data.get("parts_count") or 1)
    beats_map = sal_data.get("beats") or {}
    par_spans = par_data.get("parallel_spans") or sal_data.get("parallel_spans") or []
    seq_spans = par_data.get("sequence_spans") or sal_data.get("sequence_spans") or []

    # Load Stage-1 slice outputs (`slice_*_out.json`)
    stage1_by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
    s1_files = sorted(sdir.glob("slice_*_out.json"))
    for fp in s1_files:
        try:
            for e in _load_events_from_json_file(fp):
                mi = int(e.get("measure", e.get("measure_index", 0)))
                if mi > 0:
                    stage1_by_m[mi].append(e)
        except Exception:
            continue

    # Optional BACHI neural prior grouped by measure
    bachi_by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in (bachi_events or []):
        mi = int(e.get("measure_index", e.get("measure", 0)) or 0)
        if mi > 0:
            bachi_by_m[mi].append(e)

    # Load Half-1 finalized critic events when building Half-2
    h1_by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
    h1_loaded = 0
    if half == 2:
        h1_p = Path(h1_out_file) if h1_out_file else (sdir / "critic_h1_out.json")
        if h1_p.is_file():
            for e in _load_events_from_json_file(h1_p):
                mi = int(e.get("measure", e.get("measure_index", 0)) or 0)
                if mi > 0:
                    h1_by_m[mi].append(e)
                    h1_loaded += 1

    # Map Half-2 measures -> parallel Half-1 measures
    par_to_h1: dict[int, list[int]] = defaultdict(list)
    for sp in par_spans:
        src_r = sp.get("src") or []
        dst_r = sp.get("dst") or []
        length = int(sp.get("len") or 0)
        if len(src_r) == 2 and len(dst_r) == 2 and length > 0:
            a0, b0 = int(src_r[0]), int(dst_r[0])
            for k in range(length):
                if a0 + k <= mid and b0 + k > mid:
                    par_to_h1[b0 + k].append(a0 + k)

    mode_lbl = "古典/浪漫功能和声" if is_classical else "现代/印象派和声"
    tonicity_rule = (
        "【调性终审硬标准】1–2 小节副属/副导（或 3 小节内无新调终止的模进）一律归为离调，回并入当前 local_key 并改写为 V7/x、vii°7/x；"
        "仅持续 ≥ 4 小节或有明确新调终止/属持续音建立新段落时才切换 local_key 记为转调。"
        if is_classical
        else "【调性中心硬标准】勿因 1–2 小节色彩离调或平行和弦切碎 local_key，按稳定调性中心段落合并。"
    )
    lines: list[str] = [
        f"=== NoteLens Stage-2 序列两段式全局自洽终审包 Half-{half}/2（{mode_lbl} · 目标区间 m.{m_start}–m.{m_end} / 共 {total_m} 小节） ===",
        f"已加载阶段一初稿文件 {len(s1_files)} 份" + (f"，Half-1 平行终审事件 {h1_loaded} 条。" if half == 2 else "。"),
        tonicity_rule,
        "",
        "--- 纯谱面自动探测平行乐句与移调模进 ---",
    ]
    for sp in par_spans[:12]:
        lines.append(f"  [平行乐句] m.{sp['src'][0]}–m.{sp['src'][1]} <==> m.{sp['dst'][0]}–m.{sp['dst'][1]} (sim={sp.get('sim', '')})")
    for sq in seq_spans[:10]:
        lines.append(f"  [移调模进] m.{sq['src'][0]}–m.{sq['src'][1]} --({int(sq.get('shift', 0)):+d}st)--> m.{sq['dst'][0]}–m.{sq['dst'][1]} (sim={sq.get('sim', '')})")
    lines.append("")

    for m in range(m_start, m_end + 1):
        sal_m = beats_map.get(str(m)) or beats_map.get(m) or []
        blk = bar_blocks.get(m) or f"[TARGET] m.{m:02d}"
        lines.append(blk)

        if half == 2 and m in par_to_h1:
            refs = []
            for sm in list(dict.fromkeys(par_to_h1[m]))[:2]:
                hs = ", ".join(
                    f"b{float(e.get('beat', e.get('beat_in_measure', 1.0))):g}:{e.get('symbol') or e.get('chord_symbol') or ''}"
                    + (f"({e.get('roman')})" if e.get("roman") else "")
                    for e in sorted(h1_by_m[sm], key=lambda x: float(x.get("beat", x.get("beat_in_measure", 1.0))))
                ) or "(held)"
                refs.append(f"m.{sm}=>[{hs}]")
            lines.append("  [HALF1_PARALLEL_FINAL] " + " | ".join(refs))

        s1_evs = sorted(stage1_by_m[m], key=lambda x: float(x.get("beat", x.get("beat_in_measure", 1.0))))
        voted_beats: list[float] = []
        draft_toks: list[str] = []
        extra_half_lines: list[str] = []
        for e in s1_evs:
            bval = float(e.get("beat", e.get("beat_in_measure", 1.0)))
            voted_beats.append(bval)
            sym = str(e.get("symbol") or e.get("chord_symbol") or "")
            is_sc = bool(e.get("is_scale")) or sym.startswith("[")
            be = min(sal_m, key=lambda x: abs(float(x["beat"]) - bval)) if sal_m else {}
            fit_s = "" if is_sc else f",fit={int(round(acoustic_fit_score(sym, be)))}%"
            rom_s = f",{e.get('roman')}" if e.get("roman") else ""
            key_s = f",{e.get('local_key')}" if e.get("local_key") else ""
            draft_toks.append(f"b{bval:g}:{sym}({'SCALE' if is_sc else 'CHORD'}{rom_s}{key_s}{fit_s})")
            # Show resolved +0.5 beat TOP3 when high-novelty resolution follows (e.g., b4 -> b4.5 dim7)
            nb_half = [x for x in sal_m if abs(float(x["beat"]) - (bval + 0.5)) < 0.05 and float(x.get("nov", 0.0)) >= 0.25]
            if nb_half and nb_half[0].get("cands"):
                extra_half_lines.append(f"  [RES_TOP3@b{nb_half[0]['beat']:g}] " + " | ".join(nb_half[0]["cands"]))

        lines.append("  [STAGE1_DRAFT] " + (" | ".join(draft_toks) if draft_toks else "(held/none)"))
        for hl in extra_half_lines[:2]:
            lines.append(hl)

        if is_classical and bachi_by_m[m]:
            b_toks = [
                f"b{float(x.get('beat_in_measure', x.get('beat', 1.0))):g}:{x.get('chord_symbol') or x.get('symbol') or ''}"
                for x in sorted(bachi_by_m[m], key=lambda z: float(z.get("beat_in_measure", z.get("beat", 1.0))))
            ]
            lines.append("  [BACHI_PRIOR] " + " | ".join(b_toks))

        # Flag high-novelty unvoted main beats on multi-part scores
        if parts_count > 1:
            for bi in sal_m:
                bv = float(bi["beat"])
                if abs(bv - round(bv)) > 0.05:
                    continue
                if any(abs(vb - bv) <= 0.55 for vb in voted_beats):
                    continue
                if float(bi.get("nov", 0.0)) >= 0.30 and bi.get("cands"):
                    lines.append(f"  [UNVOTED_SHIFT b{bv:g} nov={bi['nov']:.2f}] TOP3: {' | '.join(bi['cands'])}")
        lines.append("")

    out_path = sdir / f"critic_h{half}.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "packet_path": str(out_path),
        "half": half,
        "start_measure": m_start,
        "end_measure": m_end,
        "total_measures": total_m,
        "stage1_files": len(s1_files),
        "half1_loaded": h1_loaded,
    }
