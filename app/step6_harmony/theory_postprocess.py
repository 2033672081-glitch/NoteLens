"""Production Round 3B MusicXML-driven music-theory post-processor, functional Roman resolver,
T/S/D classifier, Metric-Aware Viterbi alignment, and XML enharmonic chord-symbol respeller.

Strictly gates Classical/Romantic rules behind `style in ('classical', 'romantic')`.
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.step6_harmony import nct_weighter as nw
from app.step6_harmony.nct_weighter import extract_xml_note_geometry, parse_musicxml_root

PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

QUAL_INTS = {
    "M": {0, 4, 7}, "m": {0, 3, 7}, "o": {0, 3, 6}, "+": {0, 4, 8},
    "D7": {0, 4, 7, 10}, "m7": {0, 3, 7, 10}, "M7": {0, 4, 7, 11},
    "hdim7": {0, 3, 6, 10}, "dim7": {0, 3, 6, 9},
}
QUAL_IV_LIST = {
    "M": (0, 4, 7), "m": (0, 3, 7), "o": (0, 3, 6), "+": (0, 4, 8),
    "D7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "M7": (0, 4, 7, 11),
    "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
}

MAJ_DIATONIC = {0: "I", 2: "ii", 4: "iii", 5: "IV", 7: "V", 9: "vi"}
MIN_DIATONIC = {0: "i", 3: "III", 5: "iv", 7: "V", 8: "VI", 10: "VII"}

VITERBI_PRESETS: dict[str, tuple[float, float, float]] = {
    "fine":     (0.4, 1.0, 2.2),
    "standard": (0.9, 1.8, 3.6),
    "compact":  (1.6, 3.0, 5.2),
}


def _chord_pcs(ev: dict[str, Any]) -> set[int]:
    r = ev.get("root_pc")
    if r is None:
        return set()
    return {(r + i) % 12 for i in QUAL_INTS.get(ev.get("quality", "M"), {0, 4, 7})}


def _same_harm(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        a.get("root_pc") == b.get("root_pc")
        and a.get("quality") == b.get("quality")
        and a.get("key_pc") == b.get("key_pc")
        and a.get("key_mode") == b.get("key_mode")
    )


def _merge_adjacent(evs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for e in evs:
        if out and out[-1]["onset_qb"] >= e["onset_qb"] - 1e-4:
            out[-1] = dict(e)
            continue
        if out:
            out[-1]["offset_qb"] = e["onset_qb"]
        if out and _same_harm(out[-1], e) and out[-1].get("bass_pc") == e.get("bass_pc"):
            out[-1]["offset_qb"] = e["offset_qb"]
        else:
            out.append(dict(e))
    return out


def _fig_for_inv(qual: str, inv: int | None) -> str:
    if inv is None or inv == 0:
        return "7" if qual in ("D7", "m7", "M7", "hdim7", "dim7") else ""
    if qual in ("D7", "m7", "M7", "hdim7", "dim7"):
        return {1: "65", 2: "43", 3: "42"}.get(inv, "7")
    return {1: "6", 2: "64"}.get(inv, "")


def normalize_degree_key(deg: str | None) -> str:
    if not deg:
        return ""
    s = str(deg).strip().replace("♭", "b").replace("♯", "#").replace("°", "o").replace("ø", "%")
    if "/" in s:
        a, b = s.split("/", 1)
        return f"{normalize_degree_key(a)}/{normalize_degree_key(b)}"
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"(65|43|42|64|6|7|2)$", "", s)
    return s


def resolve_functional_roman(
    event: dict[str, Any],
    next_event: dict[str, Any] | None,
) -> tuple[str, str, int | None]:
    """Derive (roman_display, degree_key, refined_root_pc) from chord + local key (Round 3B)."""
    k_pc = event.get("key_pc")
    k_mode = event.get("key_mode") or "major"
    r_pc = event.get("root_pc")
    b_pc = event.get("bass_pc")
    q = str(event.get("quality") or "M")
    inv = event.get("inversion")
    if k_pc is None or r_pc is None:
        return "", "", r_pc

    semi = (r_pc - k_pc) % 12
    diat = MIN_DIATONIC if k_mode == "minor" else MAJ_DIATONIC
    next_semi = (
        ((next_event["root_pc"] - k_pc) % 12)
        if (next_event and next_event.get("root_pc") is not None)
        else None
    )

    # 1. Cadential 6/4 detection
    if semi == 0 and inv == 2 and q in ("M", "m") and next_semi == 7:
        return ("V(b64)" if q == "m" else "Cad64"), "V", k_pc

    # 2. Secondary Dominant -> V/X (with Round 3B minor-key I / IV resolution guard)
    if q in ("D7", "M") and semi != 7:
        target_semi = (semi - 7) % 12
        if target_semi in diat and target_semi != 0:
            is_non_diat_maj = (
                q == "M"
                and (
                    (k_mode == "major" and semi not in (0, 5, 7))
                    or (k_mode == "minor" and semi not in (3, 7, 8, 10))
                )
            )
            if q == "D7" or is_non_diat_maj:
                if k_mode == "major" and semi == 0 and q == "M":
                    pass
                elif k_mode == "minor" and q == "M" and semi in (0, 5) and next_semi != target_semi:
                    pass
                else:
                    tgt = diat[target_semi]
                    fig = _fig_for_inv(q, inv)
                    rn = f"V{fig}/{tgt}"
                    return rn, normalize_degree_key(f"V/{tgt}"), r_pc

    # 3. Diminished 7th enharmonic root resolution
    if q == "dim7":
        cand_roots = [(r_pc + 3 * k) % 12 for k in range(4)]
        lt_abs = (k_pc + 11) % 12
        chosen_root = None
        target_lbl = None
        if next_semi is not None and next_semi in diat:
            needed_lt = (k_pc + (next_semi - 1) % 12) % 12
            if needed_lt in cand_roots:
                chosen_root = needed_lt
                target_lbl = None if next_semi == 0 else diat[next_semi]
        if chosen_root is None and lt_abs in cand_roots:
            chosen_root = lt_abs
            target_lbl = None
        if chosen_root is None:
            for t_s in (7, 2, 9, 5):
                if t_s in diat:
                    lt_c = (k_pc + (t_s - 1) % 12) % 12
                    if lt_c in cand_roots:
                        chosen_root = lt_c
                        target_lbl = diat[t_s]
                        break
        if chosen_root is not None:
            new_inv = inv
            if b_pc is not None:
                diff = (b_pc - chosen_root) % 12
                new_inv = {0: 0, 3: 1, 6: 2, 9: 3}.get(diff, inv)
            fig = _fig_for_inv("dim7", new_inv)
            if target_lbl:
                rn = f"viio{fig}/{target_lbl}"
                return rn, normalize_degree_key(f"viio/{target_lbl}"), chosen_root
            rn = f"viio{fig}"
            return rn, "viio", chosen_root

    # 4. Secondary diminished triad / half-diminished 7th
    if q in ("o", "hdim7"):
        target_semi = (semi + 1) % 12
        if semi != 11 and not (k_mode == "minor" and semi == 2):
            if target_semi in diat and target_semi != 0:
                tgt = diat[target_semi]
                fig = _fig_for_inv(q, inv)
                sym = "viiø" if q == "hdim7" else "viio"
                rn = f"{sym}{fig}/{tgt}"
                return rn, normalize_degree_key(f"viio/{tgt}"), r_pc

    # 5. Primary diatonic & modal-mixture chords
    maj_map = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}
    min_map = {0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV", 6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII"}
    base = (min_map if k_mode == "minor" else maj_map)[semi]
    if q in ("m", "m7"):
        base = base.lower()
    elif q == "o":
        base = base.lower() + "o"
    elif q == "hdim7":
        base = base.lower() + "ø"
    elif q == "+":
        base = base + "+"
    fig = _fig_for_inv(q, inv)
    rn = f"{base}{fig}"
    return rn, normalize_degree_key(base), r_pc


def classify_tsd_function(roman: str, key_mode: str = "major") -> dict[str, str]:
    """Classify a Roman numeral into T / S / D / K64 / DD functional badge metadata."""
    rn = str(roman or "").strip()
    if not rn:
        return {"group": "N", "label": ""}
    if rn in ("Cad64", "V(64)", "K64"):
        return {"group": "K", "label": "K64"}
    if rn in ("V(b64)", "Kb64"):
        return {"group": "K", "label": "Kb64"}
    if "/" in rn:
        head, tail = rn.split("/", 1)
        if tail.upper() == "V":
            return {"group": "DD", "label": "DD"}
        return {"group": "DD", "label": f"D/{tail}"}
    low = re.sub(r"(65|43|42|64|6|7|2)$", "", rn).rstrip("oø+").lstrip("b#")
    up = low.upper()
    if up == "I":
        return {"group": "T", "label": "t" if rn[0].islower() else "T"}
    if up == "VI":
        return {"group": "T", "label": "TSVI"}
    if up == "III":
        return {"group": "T", "label": "DTIII"}
    if up == "IV":
        return {"group": "S", "label": "s" if rn[0].islower() else "S"}
    if up == "II":
        return {"group": "S", "label": "sII" if key_mode == "minor" else "SII"}
    if up == "V":
        return {"group": "D", "label": "d" if rn[0].islower() else "D"}
    if up == "VII":
        return {"group": "D", "label": "DVII"}
    return {"group": "S", "label": up}


def apply_theory_postprocess(
    events: list[dict[str, Any]],
    xml_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply the 6 general pre-key MusicXML-grounded harmony cleanup rules."""
    notes, barlines = extract_xml_note_geometry(xml_path)
    notes.sort(key=lambda x: x[0])
    note_onsets = [n[0] for n in notes]
    all_onsets = sorted(set(note_onsets))
    stats = {"rest_snapped": 0, "unison_smoothed": 0, "passing_smoothed": 0, "zero_support": 0, "downbeat_aligned": 0}

    def slice_notes(t0: float, t1: float) -> list[tuple[float, float, int, int, bool]]:
        hi = bisect.bisect_right(note_onsets, t1 + 1e-4)
        lo = bisect.bisect_left(note_onsets, t0 - 32.0)
        return [n for n in notes[lo:hi] if n[1] > t0 + 1e-4 and n[0] < t1 + 1e-4]

    def is_full_rest(t: float) -> bool:
        return not any(n[0] <= t + 1e-4 and n[1] > t + 1e-4 for n in slice_notes(t, t + 0.05))

    def span_stats(t0: float, t1: float) -> tuple[int, set[int], set[int], bool]:
        max_sim_pcs = 0
        all_pcs: set[int] = set()
        basses: set[int] = set()
        bass_fresh_attack = False
        cand = slice_notes(t0, t1)
        if not cand:
            return 0, all_pcs, basses, False
        t = t0 + 0.05
        while t < t1 - 1e-4:
            act = [n for n in cand if n[0] <= t + 1e-4 and n[1] > t + 1e-4]
            if act:
                pcs = {n[3] for n in act}
                max_sim_pcs = max(max_sim_pcs, len(pcs))
                all_pcs |= pcs
                low = min(act, key=lambda x: x[2])
                basses.add(low[3])
                if not low[4] and low[0] >= t0 - 1e-3 and low[0] < t1 - 1e-4:
                    bass_fresh_attack = True
            t += 0.25
        return max_sim_pcs, all_pcs, basses, bass_fresh_attack

    r1_evs: list[dict[str, Any]] = []
    for e in events:
        e2 = dict(e)
        t = e2["onset_qb"]
        if is_full_rest(t):
            idx = bisect.bisect_right(all_onsets, t + 1e-4)
            if idx < len(all_onsets):
                next_t = all_onsets[idx]
                if next_t < e2["offset_qb"] - 1e-4:
                    e2["onset_qb"] = next_t
                    stats["rest_snapped"] += 1
                else:
                    stats["rest_snapped"] += 1
                    continue
        r1_evs.append(e2)
    evs = _merge_adjacent(r1_evs)

    for _ in range(2):
        new_evs: list[dict[str, Any]] = []
        for i, e in enumerate(evs):
            dur = e["offset_qb"] - e["onset_qb"]
            max_sim, pcs, _basses, bass_fresh = span_stats(e["onset_qb"], e["offset_qb"])
            prev_e = new_evs[-1] if new_evs else None
            next_e = evs[i + 1] if i + 1 < len(evs) else None
            is_db = round(e["onset_qb"], 4) in barlines

            if max_sim <= 1 and prev_e is not None and not is_db:
                if dur <= 0.51 or (dur <= 1.51 and next_e is not None and _same_harm(prev_e, next_e)):
                    prev_e["offset_qb"] = e["offset_qb"]
                    stats["unison_smoothed"] += 1
                    continue

            if prev_e is not None and next_e is not None and dur <= 0.51 and _same_harm(prev_e, next_e):
                if max_sim <= 2 or not bass_fresh:
                    prev_e["offset_qb"] = e["offset_qb"]
                    stats["passing_smoothed"] += 1
                    continue

            is_offbeat = abs((e["onset_qb"] % 1.0) - 0.5) < 1e-3
            if (
                prev_e is not None
                and is_offbeat
                and dur <= 0.51
                and e.get("root_pc") is not None
                and e.get("root_pc") == prev_e.get("root_pc")
                and e.get("bass_pc") == prev_e.get("bass_pc")
            ):
                prev_e["offset_qb"] = e["offset_qb"]
                stats["passing_smoothed"] += 1
                continue

            if prev_e is not None and dur <= 1.01 and not is_db and pcs:
                if len(pcs & _chord_pcs(e)) == 0 and len(pcs & _chord_pcs(prev_e)) > 0:
                    prev_e["offset_qb"] = e["offset_qb"]
                    stats["zero_support"] += 1
                    continue

            new_evs.append(e)
        evs = _merge_adjacent(new_evs)

    for i in range(1, len(evs)):
        e = evs[i]
        prev_e = evs[i - 1]
        t = round(e["onset_qb"], 4)
        cand_db = round(t + 0.5, 4)
        if cand_db in barlines and e["offset_qb"] > cand_db + 1e-4:
            _, pre_pcs, _, _ = span_stats(t, cand_db)
            _, post_pcs, _, _ = span_stats(cand_db, min(e["offset_qb"], cand_db + 0.5))
            b_bass = e.get("bass_pc")
            if b_bass is not None and (b_bass not in pre_pcs) and (b_bass in post_pcs):
                e["onset_qb"] = cand_db
                prev_e["offset_qb"] = cand_db
                stats["downbeat_aligned"] += 1

    return _merge_adjacent(evs), stats


def apply_key_aware_theory_rules(
    events: list[dict[str, Any]],
    xml_path: Path,
    style: str = "classical",
    viterbi_granularity: str = "standard",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Apply Round 3B key-aware rules + optional Metric-Aware Viterbi alignment.

    Returns (final_events, pre_viterbi_events, stats) so UI granularity switches can re-run
    only the fast Viterbi stage without re-running BACHI or rules 7A–7K.
    """
    notes, barlines = extract_xml_note_geometry(xml_path)
    notes.sort(key=lambda x: x[0])
    note_onsets = [n[0] for n in notes]
    stats = {
        "v7_aligned": 0, "cad64_recovered": 0, "resolution_recovered": 0,
        "v7_viio_disambig": 0, "inv_wobble": 0, "nct_osc_damped": 0,
        "minor_viio42": 0, "viio_to_iio": 0, "tertian7_recovered": 0,
        "unison_skeleton_fixed": 0, "other_rescued": 0, "open5_diatonic": 0,
        "pedal_fixed": 0, "oversplit_merged": 0, "viterbi_merged": 0,
    }
    if style not in ("classical", "romantic"):
        clean = [dict(e) for e in events]
        return clean, clean, stats

    def _slice_n(t0: float, t1: float) -> list[tuple[float, float, int, int, bool]]:
        hi = bisect.bisect_right(note_onsets, t1 + 1e-4)
        lo = bisect.bisect_left(note_onsets, t0 - 32.0)
        return [n for n in notes[lo:hi] if n[1] > t0 + 1e-4 and n[0] < t1 + 1e-4]

    def span_pcs_and_bass(t0: float, t1: float) -> tuple[set[int], set[int]]:
        pcs: set[int] = set()
        basses: set[int] = set()
        cand = _slice_n(t0, t1)
        if not cand:
            return pcs, basses
        t = t0 + 0.05
        while t < t1 - 1e-4:
            act = [n for n in cand if n[0] <= t + 1e-4 and n[1] > t + 1e-4]
            if act:
                pcs |= {n[3] for n in act}
                basses.add(min(act, key=lambda x: x[2])[3])
            t += 0.25
        return pcs, basses

    def beat_attack_info(b0: float) -> tuple[set[int], int | None, bool]:
        act = [n for n in _slice_n(b0, b0 + 0.08) if n[0] <= b0 + 0.05 and n[1] > b0 + 0.05]
        if not act:
            return set(), None, False
        pcs = {n[3] for n in act}
        low = min(act, key=lambda x: x[2])
        bass_fresh = (not low[4]) and abs(low[0] - b0) < 0.05
        return pcs, low[3], bass_fresh

    evs = [dict(e) for e in events]

    # Rule 7A: V7 characteristic-tone entrance alignment
    for i in range(1, len(evs)):
        prev_e, cur_e = evs[i - 1], evs[i]
        if (
            cur_e.get("quality") == "D7"
            and cur_e.get("root_pc") is not None
            and cur_e.get("root_pc") == prev_e.get("root_pc")
            and cur_e.get("key_pc") == prev_e.get("key_pc")
        ):
            r = cur_e["root_pc"]
            sev_pc, lt_pc = (r + 10) % 12, (r + 4) % 12
            t = cur_e["onset_qb"]
            for step in (1.0, 0.5):
                if cur_e["offset_qb"] > t + step + 1e-4:
                    pre_pcs, _ = span_pcs_and_bass(t, t + step)
                    post_pcs, _ = span_pcs_and_bass(t + step, min(cur_e["offset_qb"], t + step + 1.0))
                    if (sev_pc not in pre_pcs) and (lt_pc not in pre_pcs) and ((sev_pc in post_pcs) or (lt_pc in post_pcs)):
                        cur_e["onset_qb"] = round(t + step, 4)
                        prev_e["offset_qb"] = cur_e["onset_qb"]
                        stats["v7_aligned"] += 1
                        break

    # Rule 7B: True Cadential 6/4 verification
    for i in range(len(evs) - 1):
        cur_e, nxt_e = evs[i], evs[i + 1]
        k_pc = cur_e.get("key_pc")
        if k_pc is None or nxt_e.get("key_pc") != k_pc:
            continue
        dom_pc = (k_pc + 7) % 12
        nxt_rn = str(nxt_e.get("roman", ""))
        if not (nxt_rn.startswith("V") and "/" not in nxt_rn):
            continue
        cur_rn = str(cur_e.get("roman", ""))
        if cur_rn not in ("V", "V7", "I64", "i64", "Cad64", "V(64)", "V(b64)"):
            continue
        pcs, basses = span_pcs_and_bass(cur_e["onset_qb"], cur_e["offset_qb"])
        maj3, min3, lt = (k_pc + 4) % 12, (k_pc + 3) % 12, (k_pc + 11) % 12
        if basses and (dom_pc in basses) and (k_pc in pcs) and (lt not in pcs):
            if (min3 in pcs) and (maj3 not in pcs) and cur_rn != "V(b64)":
                cur_e.update({
                    "roman": "V(b64)", "degree": "V", "quality": "m",
                    "root_pc": k_pc, "bass_pc": dom_pc, "inversion": 2,
                })
                stats["cad64_recovered"] += 1
            elif maj3 in pcs and cur_rn != "Cad64":
                cur_e.update({
                    "roman": "Cad64", "degree": "V", "quality": "M",
                    "root_pc": k_pc, "bass_pc": dom_pc, "inversion": 2,
                })
                stats["cad64_recovered"] += 1

    # Rule 7C: Primary-Triad Resolution Recovery
    out_evs: list[dict[str, Any]] = []
    for e in evs:
        if e["offset_qb"] - e["onset_qb"] < 1.99 or e.get("key_pc") is None:
            out_evs.append(e)
            continue
        k_pc, k_mode = e["key_pc"], e.get("key_mode", "major")
        cands = [
            ("i" if k_mode == "minor" else "I", k_pc, "m" if k_mode == "minor" else "M"),
            ("V", (k_pc + 7) % 12, "M"),
            ("iv" if k_mode == "minor" else "IV", (k_pc + 5) % 12, "m" if k_mode == "minor" else "M"),
        ]
        held_pcs = _chord_pcs(e)
        splits: list[tuple[float, dict[str, Any]]] = []
        b = int(e["onset_qb"]) + 1
        while b < e["offset_qb"] - 0.5:
            pcs, bass, bass_fresh = beat_attack_info(float(b))
            if bass is not None and bass_fresh and len(pcs) >= 3:
                if (bass not in held_pcs) and len(pcs & held_pcs) <= 1:
                    for rn_base, r_pc, q in cands:
                        t3 = (r_pc + (3 if q == "m" else 4)) % 12
                        t5 = (r_pc + 7) % 12
                        if {r_pc, t3, t5} <= pcs and bass in (r_pc, t3):
                            inv = 0 if bass == r_pc else 1
                            rn = rn_base + ("6" if inv == 1 else "")
                            splits.append((float(b), {
                                **e,
                                "onset_qb": float(b),
                                "offset_qb": min(e["offset_qb"], float(b + 1)),
                                "root_pc": r_pc, "bass_pc": bass, "inversion": inv,
                                "quality": q, "roman": rn, "degree": rn_base.upper(),
                            }))
                            stats["resolution_recovered"] += 1
                            break
            b += 1
        if not splits:
            out_evs.append(e)
        else:
            cur_start = e["onset_qb"]
            for sp_t, sp_ev in splits:
                if sp_t > cur_start + 1e-4:
                    out_evs.append({**e, "onset_qb": cur_start, "offset_qb": sp_t})
                out_evs.append(sp_ev)
                cur_start = sp_ev["offset_qb"]
            if cur_start < e["offset_qb"] - 1e-4:
                out_evs.append({**e, "onset_qb": cur_start, "offset_qb": e["offset_qb"]})

    # Rule 7D: Soft-Weighted V7 <-> viio7 Pitch Verification
    w_notes, _ = nw.extract_weighted_notes(xml_path)
    fig7 = {0: "7", 1: "65", 2: "43", 3: "42"}
    fig_tri = {0: "", 1: "6", 2: "64"}
    for e in out_evs:
        k_pc = e.get("key_pc")
        if k_pc is None:
            continue
        dom, f6, lt = (k_pc + 7) % 12, (k_pc + 8) % 12, (k_pc + 11) % 12
        rn = str(e.get("roman", ""))
        pcs, bass, _ = beat_attack_info(e["onset_qb"])
        prof = nw.weighted_pc_profile(w_notes, e["onset_qb"], e["offset_qb"])
        w_dom, w_f6 = prof.get(dom, 0.0), prof.get(f6, 0.0)
        if rn.startswith("viio") and "/" not in rn and (dom in pcs) and (lt in pcs) and (w_dom > w_f6 * 1.15):
            b_pc = bass if bass is not None else e.get("bass_pc")
            inv = {0: 0, 4: 1, 7: 2, 10: 3}.get((b_pc - dom) % 12, 0) if b_pc is not None else 0
            e.update({"root_pc": dom, "bass_pc": b_pc, "quality": "D7", "inversion": inv, "roman": f"V{fig7[inv]}", "degree": "V"})
            stats["v7_viio_disambig"] += 1
        elif rn.startswith("V") and "/" not in rn and e.get("quality") == "D7" and (f6 in pcs) and (lt in pcs) and (w_f6 > w_dom * 1.15):
            b_pc = bass if bass is not None else e.get("bass_pc")
            inv = {0: 0, 3: 1, 6: 2, 9: 3}.get((b_pc - lt) % 12, 0) if b_pc is not None else 0
            e.update({"root_pc": lt, "bass_pc": b_pc, "quality": "dim7", "inversion": inv, "roman": f"viio{fig7[inv]}", "degree": "viio"})
            stats["v7_viio_disambig"] += 1

    # Rule 7H: Missing-Leading-Tone Guard (viio7 without #7 -> ii° / iiø7)
    for e in out_evs:
        k_pc = e.get("key_pc")
        rn = str(e.get("roman", ""))
        if k_pc is None or not (rn.startswith("viio") and "/" not in rn):
            continue
        sup, sub, f6, lt = (k_pc + 2) % 12, (k_pc + 5) % 12, (k_pc + 8) % 12, (k_pc + 11) % 12
        span_p, span_b = span_pcs_and_bass(e["onset_qb"], e["offset_qb"])
        if (lt not in span_p) and ({sup, sub, f6} <= span_p):
            b_pc = e.get("bass_pc")
            if b_pc not in (sup, sub, f6, k_pc) and span_b:
                b_pc = next(iter(span_b))
            if k_pc in span_p:
                inv = {0: 0, 3: 1, 6: 2, 10: 3}.get((b_pc - sup) % 12, 0) if b_pc is not None else 0
                e.update({"root_pc": sup, "bass_pc": b_pc, "quality": "hdim7", "inversion": inv, "roman": f"iiø{fig7[inv]}", "degree": "iio"})
            else:
                inv = {0: 0, 3: 1, 6: 2}.get((b_pc - sup) % 12, 0) if b_pc is not None else 0
                e.update({"root_pc": sup, "bass_pc": b_pc, "quality": "o", "inversion": inv, "roman": f"iio{fig_tri[inv]}", "degree": "iio"})
            stats["viio_to_iio"] += 1

    # Rule 7G: Minor Leading-Tone Dim42 Guard
    expanded_7g: list[dict[str, Any]] = []
    for e in out_evs:
        k_pc, k_mode = e.get("key_pc"), e.get("key_mode")
        rn = str(e.get("roman", ""))
        if k_pc is not None and k_mode == "minor" and rn.startswith("VI") and "/" not in rn:
            f6, lt, vi_5th = (k_pc + 8) % 12, (k_pc + 11) % 12, (k_pc + 3) % 12
            b = int(e["onset_qb"])
            matched_b = None
            while b < e["offset_qb"] - 0.5:
                if b >= e["onset_qb"] - 1e-4:
                    bpcs, bbass, _ = beat_attack_info(float(b))
                    if bbass == f6 and (lt in bpcs) and (vi_5th not in bpcs):
                        matched_b = float(b)
                        break
                b += 1
            if matched_b is not None:
                if matched_b > e["onset_qb"] + 1e-4:
                    expanded_7g.append({**e, "offset_qb": matched_b})
                expanded_7g.append({
                    **e, "onset_qb": matched_b, "root_pc": lt, "bass_pc": f6,
                    "quality": "dim7", "inversion": 3, "roman": "viio42", "degree": "viio",
                })
                stats["minor_viio42"] += 1
                continue
        expanded_7g.append(e)
    out_evs = expanded_7g

    # Rule 7E: Broken-Bass / Arpeggio Inversion Stabilization
    stab: list[dict[str, Any]] = []
    for i, e in enumerate(out_evs):
        prev_e = stab[-1] if stab else None
        next_e = out_evs[i + 1] if i + 1 < len(out_evs) else None
        dur = e["offset_qb"] - e["onset_qb"]
        if (
            prev_e is not None and next_e is not None and dur <= 1.05
            and _same_harm(prev_e, e) and _same_harm(prev_e, next_e)
            and prev_e.get("bass_pc") == next_e.get("bass_pc")
            and prev_e.get("bass_pc") != e.get("bass_pc")
        ):
            prev_e["offset_qb"] = e["offset_qb"]
            stats["inv_wobble"] += 1
            continue
        if (
            prev_e is not None and dur <= 0.55
            and (prev_e["offset_qb"] - prev_e["onset_qb"]) <= 0.55
            and _same_harm(prev_e, e) and prev_e.get("bass_pc") != e.get("bass_pc")
        ):
            prev_e["offset_qb"] = e["offset_qb"]
            stats["inv_wobble"] += 1
            continue
        stab.append(e)
    out_evs = _merge_adjacent(stab)

    # Rule 7F: Soft-NCT Weighted Rapid-Alternation Oscillation Damping
    damped: list[dict[str, Any]] = []
    i = 0
    while i < len(out_evs):
        j = i
        while j < len(out_evs) and (out_evs[j]["offset_qb"] - out_evs[j]["onset_qb"]) <= 0.55:
            j += 1
        run_len = j - i
        if run_len >= 4:
            r_start, r_end = out_evs[i]["onset_qb"], out_evs[j - 1]["offset_qb"]
            prof = nw.weighted_pc_profile(w_notes, r_start, r_end)
            unique_cands: list[dict[str, Any]] = []
            seen_h: set[tuple[Any, Any]] = set()
            for k in range(i, j):
                hk = (out_evs[k].get("root_pc"), out_evs[k].get("quality"))
                if hk not in seen_h:
                    seen_h.add(hk)
                    unique_cands.append(out_evs[k])
            if len(unique_cands) <= 2 and prof:
                def cand_score(c: dict[str, Any]) -> float:
                    cpcs = _chord_pcs(c)
                    return sum(v for p, v in prof.items() if p in cpcs) - 0.5 * sum(v for p, v in prof.items() if p not in cpcs)
                winner = max(unique_cands, key=cand_score)
                damped.append({**winner, "onset_qb": r_start, "offset_qb": r_end})
                stats["nct_osc_damped"] += run_len - 1
                i = j
                continue
        damped.append(out_evs[i])
        i += 1
    merged_final = _merge_adjacent(damped)

    # Rule 7I: 4-Core-Note Exact Tertian 7th-Chord Stacking Verification
    maj_deg_map = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}
    min_deg_map = {0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV", 6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII"}
    TERTIAN_7THS = [("M7", (0, 4, 7, 11)), ("m7", (0, 3, 7, 10)), ("D7", (0, 4, 7, 10)), ("hdim7", (0, 3, 6, 10))]
    for e in merged_final:
        k_pc = e.get("key_pc")
        if k_pc is None or (e["offset_qb"] - e["onset_qb"]) > 1.55:
            continue
        t0, t1 = e["onset_qb"], e["offset_qb"]
        bpcs, bbass, _ = beat_attack_info(t0)
        if len(bpcs) != 4:
            continue
        cur_pcs = _chord_pcs(e)
        if len(bpcs & cur_pcs) == 4:
            continue
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        if not all(prof.get(p, 0.0) >= 0.75 for p in bpcs):
            continue
        for q, ivs in TERTIAN_7THS:
            matched_r = None
            for r in bpcs:
                if {(r + iv) % 12 for iv in ivs} == bpcs:
                    matched_r = r
                    break
            if matched_r is not None:
                b_pc = bbass if bbass in bpcs else e.get("bass_pc", matched_r)
                inv = ivs.index((b_pc - matched_r) % 12) if (b_pc - matched_r) % 12 in ivs else 0
                k_mode = e.get("key_mode", "major")
                semi = (matched_r - k_pc) % 12
                base = (min_deg_map if k_mode == "minor" else maj_deg_map)[semi]
                if q == "m7":
                    base = base.lower()
                elif q == "hdim7":
                    base = base.lower() + "ø"
                e.update({
                    "root_pc": matched_r, "bass_pc": b_pc, "quality": q,
                    "inversion": inv, "roman": f"{base}{fig7[inv]}", "degree": base.replace("ø", "o"),
                })
                stats["tertian7_recovered"] += 1
                break

    # Rule 7J: Unison / Monophonic Scale-Run Soft-Weight Skeleton Guard
    DIAT_MAJ = [(0, "M", "I"), (2, "m", "ii"), (4, "m", "iii"), (5, "M", "IV"), (7, "M", "V"), (9, "m", "vi")]
    DIAT_MIN = [(0, "m", "i"), (2, "o", "iio"), (3, "M", "III"), (5, "m", "iv"), (7, "M", "V"), (8, "M", "VI")]
    DIAT_MIN_NAT = [(0, "m", "i"), (2, "o", "iio"), (3, "M", "III"), (5, "m", "iv"), (7, "m", "v"), (8, "M", "VI"), (10, "M", "VII")]
    for e in merged_final:
        k_pc = e.get("key_pc")
        t0, t1 = e["onset_qb"], e["offset_qb"]
        if k_pc is None or (t1 - t0) < 1.99 or e.get("quality") not in ("M", "m"):
            continue
        t_cur = t0 + 0.05
        max_sim = 0
        cand_n = _slice_n(t0, t1)
        while t_cur < t1 - 1e-4:
            sim = len({n[3] for n in cand_n if n[0] <= t_cur + 1e-4 and n[1] > t_cur + 1e-4})
            if sim > max_sim:
                max_sim = sim
            t_cur += 0.25
        if max_sim > 1:
            continue
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        if not prof:
            continue
        diat = DIAT_MIN if e.get("key_mode") == "minor" else DIAT_MAJ
        db_pcs, _, _ = beat_attack_info(t0)
        cur_score = sum(prof.get(p, 0.0) for p in _chord_pcs(e))
        best = None
        for semi, q, rn in diat:
            r = (k_pc + semi) % 12
            tpcs = {(r + iv) % 12 for iv in QUAL_INTS[q]}
            sc = sum(prof.get(p, 0.0) for p in tpcs)
            db_hit = 1 if (db_pcs and (db_pcs & tpcs)) else 0
            if best is None or (sc + 0.35 * db_hit) > best[0]:
                best = (sc + 0.35 * db_hit, sc, r, q, rn)
        if best is not None and best[2] != e.get("root_pc") and best[1] > cur_score * 1.15:
            _, _, r, q, rn = best
            e.update({"root_pc": r, "bass_pc": r, "quality": q, "inversion": 0, "roman": rn, "degree": rn})
            stats["unison_skeleton_fixed"] += 1

    # Rule C1: Rescue BACHI "other" refusals via soft-weighted template matching
    TMPL_SHAPES = [
        ("D7", (0, 4, 7, 10)), ("dim7", (0, 3, 6, 9)), ("hdim7", (0, 3, 6, 10)),
        ("m7", (0, 3, 7, 10)), ("M7", (0, 4, 7, 11)), ("M", (0, 4, 7)),
        ("m", (0, 3, 7)), ("o", (0, 3, 6)),
    ]
    for e in merged_final:
        if e.get("quality") != "other" or e.get("key_pc") is None:
            continue
        t0, t1 = e["onset_qb"], e["offset_qb"]
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        if not prof:
            continue
        tot_mass = sum(prof.values())
        best = None
        for q, ivs in TMPL_SHAPES:
            for r in range(12):
                tpcs = {(r + iv) % 12 for iv in ivs}
                in_m = sum(prof.get(p, 0.0) for p in tpcs)
                out_m = tot_mass - in_m
                cov = sum(1 for p in tpcs if prof.get(p, 0.0) > 0.25) / len(tpcs)
                sc = in_m - 0.65 * out_m + 1.5 * cov
                if best is None or sc > best[0]:
                    best = (sc, r, q, ivs)
        if best is not None:
            _, r, q, ivs = best
            _, span_b = span_pcs_and_bass(t0, t1)
            b_pc = e.get("bass_pc")
            if b_pc is None or (b_pc - r) % 12 not in ivs:
                b_pc = next((b for b in span_b if (b - r) % 12 in ivs), r)
            inv = ivs.index((b_pc - r) % 12) if (b_pc - r) % 12 in ivs else 0
            k_pc, k_mode = e["key_pc"], e.get("key_mode", "major")
            semi = (r - k_pc) % 12
            base = (min_deg_map if k_mode == "minor" else maj_deg_map)[semi]
            if q in ("m", "m7"):
                base = base.lower()
            elif q in ("o", "dim7"):
                base = base.lower() + "o"
            elif q == "hdim7":
                base = base.lower() + "ø"
            fig = fig7[inv] if len(ivs) == 4 else fig_tri[inv]
            e.update({
                "root_pc": r, "bass_pc": b_pc, "quality": q,
                "inversion": inv, "roman": f"{base}{fig}", "degree": base.replace("ø", "o"),
            })
            stats["other_rescued"] += 1

    # Rule C2 (Strict): Soft Unison & Open-Fifth Diatonic Mode Alignment
    for e in merged_final:
        t0, t1 = e["onset_qb"], e["offset_qb"]
        k_pc, k_mode = e.get("key_pc"), e.get("key_mode", "major")
        r_cur = e.get("root_pc")
        if k_pc is None or r_cur is None or (t1 - t0) < 0.95 or e.get("quality") not in ("M", "m", "o"):
            continue
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        tot_m = sum(prof.values())
        if tot_m < 1.0:
            continue
        r_cand = None
        top_pc, top_w = max(prof.items(), key=lambda x: x[1])
        if top_w >= 0.85 * tot_m:
            if r_cur == top_pc:
                r_cand = top_pc
        else:
            best_5 = None
            for p in prof:
                p5 = (p + 7) % 12
                if prof.get(p, 0.0) > 0.10 * tot_m and prof.get(p5, 0.0) > 0.10 * tot_m:
                    pair_m = prof[p] + prof[p5]
                    third_m = prof.get((p + 3) % 12, 0.0) + prof.get((p + 4) % 12, 0.0)
                    if pair_m >= 0.85 * tot_m and third_m < 0.05 * tot_m:
                        if best_5 is None or pair_m > best_5[0]:
                            best_5 = (pair_m, p)
            if best_5 is not None:
                r_cand = best_5[1]
        if r_cand is None:
            continue
        diat = DIAT_MIN_NAT if k_mode == "minor" else DIAT_MAJ
        semi = (r_cand - k_pc) % 12
        match = next((x for x in diat if x[0] == semi), None)
        if match is not None and match[1] in ("M", "m") and (e.get("root_pc") != r_cand or e.get("quality") != match[1]):
            _, q, rn = match
            _, basses = span_pcs_and_bass(t0, t1)
            b_pc = r_cand if r_cand in basses else (next(iter(basses)) if basses else r_cand)
            inv = 0 if b_pc == r_cand else (2 if (b_pc - r_cand) % 12 == 7 else 0)
            e.update({
                "root_pc": r_cand, "bass_pc": b_pc, "quality": q,
                "inversion": inv, "roman": rn + ("64" if inv == 2 else ""), "degree": rn,
            })
            stats["open5_diatonic"] += 1

    # Rule C4 (Strict): Phantom Missing-Root Triad Guard
    for e in merged_final:
        k_pc, r_cur, q_cur = e.get("key_pc"), e.get("root_pc"), e.get("quality")
        rn_cur = str(e.get("roman", ""))
        if k_pc is None or r_cur is None or q_cur not in ("M", "m", "o") or rn_cur.startswith(("Cad64", "V(")):
            continue
        t0, t1 = e["onset_qb"], e["offset_qb"]
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        tot_m = sum(prof.values())
        if tot_m < 1.0 or prof.get(r_cur, 0.0) >= 0.02 * tot_m:
            continue
        k_mode = e.get("key_mode", "major")
        if q_cur == "o":
            r_up = (r_cur + 3) % 12
            up_pcs = {r_up, (r_up + 3) % 12, (r_up + 6) % 12}
            if sum(prof.get(p, 0.0) for p in up_pcs) >= 0.85 * tot_m and all(prof.get(p, 0.0) >= 0.15 * tot_m for p in up_pcs):
                _, basses = span_pcs_and_bass(t0, t1)
                b_new = next((b for b in basses if b in up_pcs), r_up)
                inv = {0: 0, 3: 1, 6: 2}.get((b_new - r_up) % 12, 0)
                semi = (r_up - k_pc) % 12
                base = (min_deg_map if k_mode == "minor" else maj_deg_map)[semi].lower() + "o"
                e.update({"root_pc": r_up, "bass_pc": b_new, "quality": "o", "inversion": inv, "roman": base + fig_tri[inv], "degree": base})
                stats["unison_skeleton_fixed"] += 1
        elif q_cur in ("M", "m"):
            r3 = (r_cur + (4 if q_cur == "M" else 3)) % 12
            r5 = (r_cur + 7) % 12
            _, basses = span_pcs_and_bass(t0, t1)
            if (prof.get(r3, 0.0) + prof.get(r5, 0.0)) >= 0.85 * tot_m and prof.get(r3, 0.0) >= 0.25 * tot_m and r3 in basses:
                q_new = "m" if q_cur == "M" else "M"
                semi = (r3 - k_pc) % 12
                base = (min_deg_map if k_mode == "minor" else maj_deg_map)[semi]
                base = base.lower() if q_new == "m" else base.upper()
                e.update({"root_pc": r3, "bass_pc": r3, "quality": q_new, "inversion": 0, "roman": base, "degree": base})
                stats["unison_skeleton_fixed"] += 1

    # Rule 7K: Cross-Bar Pedal-Point & Repeated-Neighbor Guard
    pedal_bars = nw.detect_pedal_bars(w_notes, barlines)
    sorted_bars = sorted(barlines)
    DIAT_PEDAL_MAJ = [
        (0, "M"), (0, "M7"), (2, "m"), (2, "m7"), (4, "m"), (4, "m7"),
        (5, "M"), (5, "M7"), (7, "M"), (7, "D7"), (9, "m"), (9, "m7"), (11, "o"), (11, "hdim7"),
    ]
    DIAT_PEDAL_MIN = [
        (0, "m"), (0, "m7"), (2, "o"), (2, "hdim7"), (3, "M"), (5, "m"), (5, "m7"),
        (7, "M"), (7, "m"), (7, "D7"), (8, "M"), (8, "M7"), (10, "M"), (11, "o"), (11, "dim7"),
    ]

    def _set_chord_from_diat(ev: dict[str, Any], r: int, q: str, b_pc: int) -> None:
        k_pc, k_mode = ev["key_pc"], ev.get("key_mode", "major")
        ivs = QUAL_IV_LIST[q]
        inv = ivs.index((b_pc - r) % 12) if (b_pc - r) % 12 in ivs else 0
        semi = (r - k_pc) % 12
        base = (min_deg_map if k_mode == "minor" else maj_deg_map)[semi]
        if q in ("m", "m7"):
            base = base.lower()
        elif q in ("o", "dim7"):
            base = base.lower() + "o"
        elif q == "hdim7":
            base = base.lower() + "ø"
        fig = fig7[inv] if len(ivs) == 4 else fig_tri[inv]
        ev.update({
            "root_pc": r, "bass_pc": b_pc, "quality": q,
            "inversion": inv, "roman": f"{base}{fig}", "degree": base.replace("ø", "o"),
        })

    def _bar_of(t: float) -> float | None:
        idx = bisect.bisect_right(sorted_bars, t + 1e-4) - 1
        return sorted_bars[idx] if idx >= 0 else None

    for e in merged_final:
        k_pc = e.get("key_pc")
        if k_pc is None or e.get("root_pc") is None:
            continue
        t0, t1 = e["onset_qb"], e["offset_qb"]
        b0 = _bar_of(t0)
        if b0 is None or b0 not in pedal_bars:
            continue
        ped_pc = pedal_bars[b0]
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        tot_m = sum(prof.values())
        if tot_m < 1.0:
            continue
        k_mode = e.get("key_mode", "major")
        diat_pool = DIAT_PEDAL_MIN if k_mode == "minor" else DIAT_PEDAL_MAJ
        r_cur = e["root_pc"]
        dist_r = min((r_cur - ped_pc) % 12, (ped_pc - r_cur) % 12)

        if dist_r in (1, 2) and ped_pc not in _chord_pcs(e) and prof.get(ped_pc, 0.0) >= 2.0 * prof.get(r_cur, 0.0):
            best = None
            for semi, q in diat_pool:
                r = (k_pc + semi) % 12
                tpcs = {(r + iv) % 12 for iv in QUAL_IV_LIST[q]}
                if ped_pc not in tpcs:
                    continue
                in_m = sum(prof.get(p, 0.0) for p in tpcs)
                out_m = tot_m - in_m
                sc = in_m - 0.85 * out_m - 0.5 * len(tpcs)
                if best is None or sc > best[0]:
                    best = (sc, r, q)
            if best is not None and best[0] > 0:
                _set_chord_from_diat(e, best[1], best[2], ped_pc)
                stats["pedal_fixed"] += 1
                continue

        if r_cur == k_pc and e.get("quality") in ("M", "m"):
            third = (k_pc + (4 if e["quality"] == "M" else 3)) % 12
            out_ton = sum(v for p, v in prof.items() if p not in _chord_pcs(e))
            if prof.get(third, 0.0) < 0.05 * tot_m and out_ton >= 0.35 * tot_m:
                best = None
                for semi, q in diat_pool:
                    r = (k_pc + semi) % 12
                    if r == k_pc:
                        continue
                    tpcs = {(r + iv) % 12 for iv in QUAL_IV_LIST[q]}
                    in_m = sum(prof.get(p, 0.0) for p in tpcs)
                    out_m = sum(v for p, v in prof.items() if p not in tpcs and p != ped_pc)
                    sc = in_m - 0.90 * out_m - 0.5 * len(tpcs)
                    if best is None or sc > best[0]:
                        best = (sc, r, q, tpcs)
                if best is not None and best[0] > 0:
                    b_new = ped_pc if ped_pc in best[3] else best[1]
                    _set_chord_from_diat(e, best[1], best[2], b_new)
                    stats["pedal_fixed"] += 1
                    continue

        b_cur = e.get("bass_pc")
        if b_cur is not None and b_cur != r_cur:
            dist_b = min((b_cur - ped_pc) % 12, (ped_pc - b_cur) % 12)
            if dist_b in (1, 2) and prof.get(ped_pc, 0.0) >= 1.5 * prof.get(b_cur, 0.0):
                onset_act = [n for n in _slice_n(t0, t0 + 0.1) if n[0] <= t0 + 0.08 and n[1] > t0 + 0.05]
                if onset_act and min(onset_act, key=lambda x: x[2])[3] == ped_pc:
                    cpcs = _chord_pcs(e)
                    b_new = ped_pc if ped_pc in cpcs else r_cur
                    if b_new != b_cur and e.get("quality") in QUAL_IV_LIST:
                        _set_chord_from_diat(e, r_cur, e["quality"], b_new)
                        stats["pedal_fixed"] += 1

    # Rule C3: Oversplit Debouncing
    debounced: list[dict[str, Any]] = []
    for i, e in enumerate(merged_final):
        prev_e = debounced[-1] if debounced else None
        next_e = merged_final[i + 1] if i + 1 < len(merged_final) else None
        dur = e["offset_qb"] - e["onset_qb"]
        is_db = round(e["onset_qb"], 4) in barlines
        if (
            prev_e is not None and next_e is not None and dur <= 1.05
            and (dur <= 0.55 or not is_db)
            and (prev_e["offset_qb"] - prev_e["onset_qb"]) >= 1.5
            and (next_e["offset_qb"] - next_e["onset_qb"]) >= 1.5
            and _same_harm(prev_e, next_e) and not _same_harm(prev_e, e)
        ):
            prof = nw.weighted_pc_profile(w_notes, e["onset_qb"], e["offset_qb"])
            m_cur = sum(prof.get(p, 0.0) for p in _chord_pcs(e))
            m_sur = sum(prof.get(p, 0.0) for p in _chord_pcs(prev_e))
            if m_cur <= m_sur * 1.25:
                prev_e["offset_qb"] = e["offset_qb"]
                stats["oversplit_merged"] += 1
                continue
        debounced.append(e)

    pre_viterbi = _merge_adjacent(debounced)
    out_merged = pre_viterbi
    if viterbi_granularity and viterbi_granularity != "none" and len(pre_viterbi) >= 2:
        out_merged = viterbi_align_and_smooth(
            pre_viterbi, xml_path, granularity=viterbi_granularity, w_notes_and_bars=(w_notes, barlines)
        )
        stats["viterbi_merged"] = max(0, len(pre_viterbi) - len(out_merged))
    return out_merged, pre_viterbi, stats


def viterbi_align_and_smooth(
    events: list[dict[str, Any]],
    xml_path: Path,
    granularity: str = "standard",
    w_notes_and_bars: tuple[list[Any], set[float]] | None = None,
) -> list[dict[str, Any]]:
    """Metric-Aware Viterbi DP boundary alignment & harmonic-rhythm smoothing."""
    if not events or granularity == "none":
        return [dict(e) for e in events]
    lam_bar, lam_beat, lam_off = VITERBI_PRESETS.get(granularity, VITERBI_PRESETS["standard"])
    w_notes, barlines = (
        w_notes_and_bars if w_notes_and_bars is not None else nw.extract_weighted_notes(xml_path)
    )
    total_qb = max(e["offset_qb"] for e in events)
    T = int(round(total_qb * 2))
    if T <= 1:
        return [dict(e) for e in events]

    ev_at_frame: list[dict[str, Any]] = []
    ev_idx_at_frame: list[int] = []
    idx = 0
    for f in range(T):
        t = f * 0.5 + 0.05
        while idx + 1 < len(events) and events[idx]["offset_qb"] <= t:
            idx += 1
        ev_at_frame.append(events[idx])
        ev_idx_at_frame.append(idx)

    frame_prof: list[dict[int, float]] = [{} for _ in range(T)]
    frame_low: list[tuple[int, int] | None] = [None] * T
    frame_new_voices: list[int] = [0] * T
    for n in w_notes:
        f0 = max(0, int(math.floor(n.onset_qb * 2 + 1e-4)))
        f1 = min(T, int(math.ceil(n.offset_qb * 2 - 1e-4)))
        if 0 <= f0 < T and n.weight >= 0.45:
            frame_new_voices[f0] += 1
        for f in range(f0, f1):
            frame_prof[f][n.pc] = frame_prof[f].get(n.pc, 0.0) + n.weight
            if frame_low[f] is None or n.midi < frame_low[f][0]:
                frame_low[f] = (n.midi, n.pc)
    for f in range(T):
        if frame_low[f] is not None:
            pc = frame_low[f][1]
            frame_prof[f][pc] = frame_prof[f].get(pc, 0.0) + 0.35

    def chord_key(e: dict[str, Any]) -> tuple[Any, ...]:
        return (
            e.get("key_pc"), e.get("key_mode"), e.get("root_pc"),
            e.get("quality"), e.get("bass_pc"), e.get("roman"),
        )

    cands_per_f: list[list[dict[str, Any]]] = []
    for f in range(T):
        ci = ev_idx_at_frame[f]
        seen: dict[tuple[Any, ...], dict[str, Any]] = {}
        for j in range(max(0, ci - 2), min(len(events), ci + 3)):
            ek = chord_key(events[j])
            if ek not in seen:
                seen[ek] = events[j]
        cands_per_f.append(list(seen.values()))

    def frame_emission(f: int, cand: dict[str, Any]) -> float:
        prof = frame_prof[f]
        tot = sum(prof.values())
        if tot < 1e-4:
            return 0.0
        cpcs = _chord_pcs(cand)
        in_m = sum(prof.get(p, 0.0) for p in cpcs)
        out_m = tot - in_m
        fit = (in_m - 0.55 * out_m) / tot
        bass_bonus = 0.0
        if frame_low[f] is not None and cand.get("bass_pc") is not None:
            bass_bonus = 0.35 if frame_low[f][1] == cand["bass_pc"] else -0.15
        prior = 0.60 if chord_key(cand) == chord_key(ev_at_frame[f]) else 0.0
        return 2.0 * fit + bass_bonus + prior

    dp: list[list[float]] = [[frame_emission(0, c) for c in cands_per_f[0]]]
    back: list[list[int]] = [[-1] * len(cands_per_f[0])]

    for f in range(1, T):
        t = round(f * 0.5, 4)
        is_bar = t in barlines
        is_beat = abs(t - round(t)) < 1e-3
        base_cost = lam_bar if is_bar else (lam_beat if is_beat else lam_off)
        if not is_bar and frame_new_voices[f] >= 3 and frame_low[f] != frame_low[f - 1]:
            base_cost *= 0.65

        prev_c, cur_c = cands_per_f[f - 1], cands_per_f[f]
        prev_dp = dp[f - 1]
        cur_dp: list[float] = []
        cur_bk: list[int] = []
        for c in cur_c:
            ck = chord_key(c)
            em = frame_emission(f, c)
            best_s = -1e18
            best_p = 0
            for pi, pc in enumerate(prev_c):
                pck = chord_key(pc)
                if pck == ck:
                    cost = 0.0
                elif pc.get("root_pc") == c.get("root_pc") and pc.get("quality") == c.get("quality"):
                    cost = base_cost * 0.55
                else:
                    cost = base_cost
                sc = prev_dp[pi] + em - cost
                if sc > best_s:
                    best_s = sc
                    best_p = pi
            cur_dp.append(best_s)
            cur_bk.append(best_p)
        dp.append(cur_dp)
        back.append(cur_bk)

    path = [0] * T
    path[T - 1] = max(range(len(dp[T - 1])), key=lambda i: dp[T - 1][i])
    for f in range(T - 2, -1, -1):
        path[f] = back[f + 1][path[f + 1]]

    out: list[dict[str, Any]] = []
    for f in range(T):
        c = cands_per_f[f][path[f]]
        t0, t1 = f * 0.5, (f + 1) * 0.5
        if out and chord_key(out[-1]) == chord_key(c):
            out[-1]["offset_qb"] = t1
        else:
            out.append({**c, "onset_qb": t0, "offset_qb": t1})
    return out


_LETTERS = ["C", "D", "E", "F", "G", "A", "B"]
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_KEYS = {7, 2, 9, 4, 11, 6, 1}
_KEY_LEADING_SHARP = {
    (0, "major"): {6: "F#", 1: "C#", 8: "G#"},
    (5, "major"): {1: "C#", 6: "F#", 4: "E"},
    (7, "minor"): {6: "F#", 1: "C#", 8: "G#"},
    (2, "minor"): {1: "C#", 8: "G#", 6: "F#"},
    (0, "minor"): {6: "F#"},
    (5, "minor"): {4: "E"},
    (10, "minor"): {9: "A"},
    (9, "major"): {1: "C#", 6: "F#", 8: "G#", 3: "D#"},
    (9, "minor"): {8: "G#", 6: "F#", 1: "C#"},
    (6, "minor"): {5: "E#", 8: "G#", 1: "C#", 6: "F#"},
}


def _spell_step_alter(step: str, alter: int) -> str:
    return step + ({1: "#", -1: "b", 2: "##", -2: "bb"}.get(alter, ""))


def _transpose_spelling(step: str, alter: int, diat: int, chrom: int) -> str:
    if diat == 0 and chrom == 0:
        return _spell_step_alter(step, alter)
    idx = _LETTERS.index(step)
    new_letter = _LETTERS[(idx + diat) % 7]
    concert_pc = (_LETTER_PC[step] + alter + chrom) % 12
    diff = (concert_pc - _LETTER_PC[new_letter]) % 12
    if diff > 6:
        diff -= 12
    return _spell_step_alter(new_letter, diff)


def _extract_xml_spellings(xml_path: Path) -> list[tuple[float, float, int, str]]:
    root = parse_musicxml_root(xml_path)
    out: list[tuple[float, float, int, str]] = []
    for part in root.findall(".//part"):
        divs = 1
        diat_tr, chrom_tr = 0, 0
        m_start = 0.0
        cur_beats, cur_btype = 4, 4
        for m in part.findall("measure"):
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
                        diat_tr = int(float(t_el.findtext("diatonic", "0")))
                        chrom_tr = int(float(t_el.findtext("chromatic", "0")))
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
                        sp = _transpose_spelling(step, alt, diat_tr, chrom_tr)
                        pc = (_LETTER_PC[step] + alt + chrom_tr) % 12
                        out.append((round(m_start + on, 4), round(m_start + on + dur, 4), pc, sp))
                    if not is_ch:
                        last_on = cur
                        cur += dur
                        max_cur = max(max_cur, cur)
            nom_len = cur_beats * (4.0 / cur_btype)
            m_start += max_cur if max_cur > 0 else nom_len
    return out


def respell_chord_symbols_from_xml(events: list[dict[str, Any]], xml_path: Path) -> list[dict[str, Any]]:
    """Rebuild chord_symbol using exact concert-pitch <step>/<alter> spellings from MusicXML."""
    spellings = _extract_xml_spellings(xml_path)
    spellings.sort(key=lambda x: x[0])
    s_on = [x[0] for x in spellings]
    q_fmt = {
        "M": "", "m": "m", "o": "dim", "+": "aug",
        "D7": "7", "m7": "m7", "M7": "maj7", "hdim7": "m7b5", "dim7": "dim7",
    }

    def pick_spelling(pc: int, t0: float, t1: float, k_pc: int | None, k_mode: str | None) -> str:
        pc %= 12
        hi = bisect.bisect_right(s_on, t1 + 1.5)
        lo = bisect.bisect_left(s_on, t0 - 32.0)
        window = spellings[lo:hi]
        counts = Counter(sp for on, off, p, sp in window if p == pc and on < t1 - 1e-4 and off > t0 + 1e-4)
        if counts:
            return counts.most_common(1)[0][0]
        counts_near = Counter(sp for on, off, p, sp in window if p == pc and on < t1 + 1.5 and off > t0 - 1.5)
        if counts_near:
            return counts_near.most_common(1)[0][0]
        if k_pc is not None and k_mode is not None:
            ov = _KEY_LEADING_SHARP.get((k_pc % 12, k_mode), {})
            if pc in ov:
                return ov[pc]
            if k_mode == "major" and (k_pc % 12) in _SHARP_KEYS:
                return PC_SHARP[pc]
        return PC_FLAT[pc]

    out: list[dict[str, Any]] = []
    for e in events:
        e2 = dict(e)
        r_pc, b_pc = e2.get("root_pc"), e2.get("bass_pc")
        q = str(e2.get("quality") or "M")
        t0, t1 = e2["onset_qb"], e2["offset_qb"]
        k_pc, k_mode = e2.get("key_pc"), e2.get("key_mode")
        if r_pc is not None:
            r_name = pick_spelling(r_pc, t0, t1, k_pc, k_mode)
            sym = f"{r_name}{q_fmt.get(q, q)}"
            if b_pc is not None and (b_pc % 12) != (r_pc % 12):
                b_name = pick_spelling(b_pc, t0, t1, k_pc, k_mode)
                sym += f"/{b_name}"
            e2["chord_symbol"] = sym
        e2["tsd"] = classify_tsd_function(str(e2.get("roman") or ""), str(k_mode or "major"))
        out.append(e2)
    return out
