"""Step 5 Full-Score Synthesizer (0 API cost, deterministic).

Solves the multi-page orchestral/choral/chamber synthesis problems that Step 4 preview cannot handle:
  1. Global Measure Alignment (`global_m` 1..M_total): exact measure-rest padding for dynamically dropped
     staves at start, middle, or end of any system/page — zero shifted entrances or duplicate part IDs.
  2. Cross-Track Skeleton Arbitration: majority-vote time signature consensus (protecting legitimate
     polymeter when voice beats prove otherwise), structural barline/repeat broadcast, and tempo/rehearsal
     mark deduplication attached cleanly to top orchestral/string parts.
  3. Dynamic Multi-Track De-condensing (`track_ids` length >= 2): distributes condensed staves (e.g.
     Oboe 1-2-3 -> Oboe 1-2 -> Oboe 1, Trombone 3 + Bass Tuba) cleanly into atomic roster tracks using
     explicit `owner` tags, `header_directions` seat cues (`1.`/`2.`/`III.`/`a 2`), multi-voice pitch
     ordering, and descending chord-pitch splitting.
  4. Cross-Page / Cross-System Continuous State Machine: stitches boundary ties, page-break slurs,
     wedges, 8va/8vb, pedal lines, and vocal lyric hyphens across page boundaries without creating
     runaway phantom spans; applies multi-segment mid-piece `<transpose>` changes.
  5. Multi-Format Export: transposing full score (`step5_full_score.musicxml`), concert-pitch C-score
     (`step5_concert_score.musicxml`), individual instrument parts + `step5_parts.zip`, and `step5_report.json`.
"""

from __future__ import annotations

from collections import Counter
import copy
from fractions import Fraction
import re
import time
import zipfile
from pathlib import Path
from typing import Any

from app.music_instruments import lookup_instrument_timbre
from app.step4_omr.loader import load_step4_jobs
from app.step4_omr.pipeline import (
    _inject_detected_clefs_into_measures,
    _merge_same_system_track_units,
)
from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    event_quarters,
    load_json_if_exists,
    parse_pitch,
    parse_time_sig,
)
from app.step4_omr.verifier import verify_and_balance_track_spans
from app.step4_omr.xml_compiler import (
    _instrument_family,
    build_multipart_musicxml,
    build_musicxml,
    build_source_layout_plan,
)

# ---------------------------------------------------------------------------
# Pitch helpers for chord splitting & concert-pitch transposition
# ---------------------------------------------------------------------------
_STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_STEP_ORDER = ["C", "D", "E", "F", "G", "A", "B"]
_ALTER_TO_STR = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}


def _pitch_to_midi(pitch_str: str | None) -> float | None:
    p = parse_pitch(pitch_str)
    if p is None:
        return None
    step, alt, octv = p
    return float((octv + 1) * 12 + _STEP_TO_SEMITONE[step] + alt)


def _transpose_pitch_str(pitch_str: str | None, diatonic: int, chromatic: int, octave_change: int = 0) -> str | None:
    """Transpose written pitch to concert pitch using MusicXML <transpose> (diatonic, chromatic, octave_change)."""
    if not pitch_str:
        return pitch_str
    p = parse_pitch(pitch_str)
    if p is None:
        return pitch_str
    step, alt, octv = p
    total_chrom = chromatic + 12 * octave_change
    total_diat = diatonic + 7 * octave_change
    if total_chrom == 0 and total_diat == 0:
        return pitch_str

    src_midi = (octv + 1) * 12 + _STEP_TO_SEMITONE[step] + alt
    dst_midi = src_midi + total_chrom

    src_idx = _STEP_ORDER.index(step)
    dst_diat_abs = octv * 7 + src_idx + total_diat
    dst_oct = dst_diat_abs // 7
    dst_step = _STEP_ORDER[dst_diat_abs % 7]
    natural_midi = (dst_oct + 1) * 12 + _STEP_TO_SEMITONE[dst_step]
    dst_alt = dst_midi - natural_midi

    # Normalize extreme triple accidentals (>2 or <-2) to enharmonic spelling
    if dst_alt > 2 or dst_alt < -2:
        pc = dst_midi % 12
        enh = [
            ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
            ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
        ][pc]
        dst_step, dst_alt = enh
        dst_oct = (dst_midi - _STEP_TO_SEMITONE[dst_step] - dst_alt) // 12 - 1

    alt_s = _ALTER_TO_STR.get(dst_alt, "")
    return f"{dst_step}{alt_s}{dst_oct}"


def _transpose_key_fifths(written_fifths: int, chromatic: int) -> int:
    """Convert written key signature fifths to concert-pitch fifths using chromatic shift."""
    # Each +1 semitone = +7 fifths mod 12 (wrapped to [-6, +6] or [-7, +7])
    delta_f = (chromatic * 7) % 12
    if delta_f > 6:
        delta_f -= 12
    raw = written_fifths + delta_f
    while raw > 7:
        raw -= 12
    while raw < -7:
        raw += 12
    return raw


def _safe_filename(s: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(s or "part")).strip("_")
    return cleaned[:64] or "part"


def _resolve_export_stem(step2: dict[str, Any], rd: Path) -> str:
    """Resolve a clean filesystem-safe base filename from the original uploaded PDF/file name."""
    raw = ""
    pdf_p = str(step2.get("pdf_path") or "").strip()
    if pdf_p:
        raw = Path(pdf_p).stem
    if not raw:
        pdfs = sorted(rd.glob("*.pdf"))
        if pdfs:
            raw = pdfs[0].stem
    if not raw:
        raw = re.sub(r"_\d{8}_\d{6}_[0-9a-fA-F]{6,}$", "", rd.name)
    from app.paths import safe_stem_cap

    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", raw).strip(" ._")
    return safe_stem_cap(cleaned or "score", max_len=40)


# ---------------------------------------------------------------------------
# Phase 5.1: Global Measure Grid & Cross-Track Skeleton Arbitration
# ---------------------------------------------------------------------------
def _build_global_measure_grid(
    step3: dict[str, Any],
    step4c_doc: dict[str, Any],
) -> tuple[list[int], dict[int, tuple[int, int]], set[int], set[int]]:
    """Return:
      - global_ms: sorted unique [1..M_total]
      - gm_to_page_sys: global_m -> (page_no, system_idx)
      - page_end_gms: set of global_m that end a page (followed by next page's first bar)
      - sys_end_gms: set of global_m that end a system
    """
    gm_to_page_sys: dict[int, tuple[int, int]] = {}
    sys_ranges: list[tuple[int, int, int, int]] = []
    for pg in step3.get("pages") or []:
        pno = int(pg.get("page_no") or 0)
        for sy in pg.get("systems") or []:
            sidx = int(sy.get("system_idx") or 0)
            gs = int(sy.get("global_m_start") or 0)
            ge = int(sy.get("global_m_end") or 0)
            if gs > 0 and ge >= gs:
                sys_ranges.append((pno, sidx, gs, ge))
                for gm in range(gs, ge + 1):
                    gm_to_page_sys[gm] = (pno, sidx)

    # Also include any global_m present in step4c units
    for u in step4c_doc.get("units") or []:
        pno = int(u.get("page_no") or 0)
        sidx = int(u.get("system_idx") or 0)
        for m in u.get("measures") or []:
            gm = int(m.get("global_m") or 0)
            if gm > 0 and gm not in gm_to_page_sys:
                gm_to_page_sys[gm] = (pno, sidx)

    if not gm_to_page_sys:
        return [], {}, set(), set()

    min_gm = min(gm_to_page_sys.keys())
    max_gm = max(gm_to_page_sys.keys())
    global_ms = list(range(min_gm, max_gm + 1))

    sys_end_gms: set[int] = set()
    page_end_gms: set[int] = set()
    sys_ranges.sort(key=lambda x: (x[2], x[3]))
    for i, (pno, _sidx, _gs, ge) in enumerate(sys_ranges):
        if i + 1 < len(sys_ranges):
            sys_end_gms.add(ge)
            next_pno = sys_ranges[i + 1][0]
            if next_pno != pno:
                page_end_gms.add(ge)

    return global_ms, gm_to_page_sys, page_end_gms, sys_end_gms


def _is_global_header_dir(hd: dict[str, Any]) -> bool:
    """True if a header_direction is a score-wide tempo or rehearsal mark (should be deduplicated across parts)."""
    if not isinstance(hd, dict):
        return False
    dtype = str(hd.get("type") or "").strip().lower()
    if dtype in ("tempo", "rehearsal", "metronome"):
        return True
    if hd.get("rehearsal") or hd.get("metronome"):
        return True
    txt = str(hd.get("text") or hd.get("words") or "").strip()
    if not txt:
        return False
    # Common tempo/character headings (EN/IT/DE/FR) or metronome marks
    if re.search(r"(♩|♪|𝅗𝅥|𝅘𝅥|𝅘𝅥𝅮|=)\s*\d{2,3}", txt):
        return True
    low = txt.lower()
    if low.strip(" .") == "poco a poco meno":
        return True
    if any(
        kw in low
        for kw in (
            "allegro", "andante", "adagio", "largo", "lento", "presto", "vivace", "moderato",
            "largamente", "allargando", "stringendo", "più mosso", "piu mosso", "meno mosso",
            "sehr rasch", "rasch", "langsam", "mäßig", "massig", "bewegt", "ruhig", "lebhaft",
            "très", "vif", "lent", "animé", "rit.", "ritard", "rall.", "accel.", "a tempo", "tempo i",
        )
    ):
        return True
    return False


def _arbitrate_global_skeleton(
    global_ms: list[int],
    step4c_doc: dict[str, Any],
    step2: dict[str, Any],
) -> dict[str, Any]:
    """Arbitrate score-wide time signatures, structural barlines, and deduplicated tempos/rehearsals per global_m."""
    ts_votes: dict[int, Counter[str]] = {}
    unmeasured_q_votes: dict[int, Counter[Fraction]] = {}
    left_bl_votes: dict[int, Counter[str]] = {}
    right_bl_votes: dict[int, Counter[str]] = {}
    bl_payload_lookup: dict[str, Any] = {}
    global_dirs_by_gm: dict[int, list[dict[str, Any]]] = {}

    for u in step4c_doc.get("units") or []:
        for m in u.get("measures") or []:
            gm = int(m.get("global_m") or 0)
            if gm <= 0:
                continue
            raw_ts = str(m.get("time_sig") or "").strip()
            p_ts = parse_time_sig(raw_ts) if raw_ts else None
            if p_ts is not None:
                norm_ts = f"{p_ts[0]}/{p_ts[1]}"
                ts_votes.setdefault(gm, Counter())[norm_ts] += 1

            if m.get("unmeasured"):
                v_qs = [
                    sum((event_quarters(e) for e in (v.get("events") or [])), Fraction(0, 1))
                    for v in (m.get("voices") or [])
                ]
                mvq = max(v_qs) if v_qs else Fraction(0, 1)
                if mvq > 0:
                    unmeasured_q_votes.setdefault(gm, Counter())[mvq] += 1

            for side, bucket in (("left_barline", left_bl_votes), ("right_barline", right_bl_votes)):
                bl = m.get(side)
                if bl and bl != "regular":
                    key = str(bl) if isinstance(bl, str) else repr(sorted(bl.items()))
                    bucket.setdefault(gm, Counter())[key] += 1
                    bl_payload_lookup[key] = copy.deepcopy(bl)

            for hd in m.get("header_directions") or []:
                if _is_global_header_dir(hd):
                    global_dirs_by_gm.setdefault(gm, []).append(copy.deepcopy(hd))

    # Consensus time signature per global_m (carry forward when absent)
    consensus_ts: dict[int, str] = {}
    ts_arbitrated_count = 0
    cur_ts = "4/4"
    # Seed from Step 2 first system time_signature if available
    for pg in step2.get("pages") or []:
        for sy in pg.get("systems") or []:
            for tsp in sy.get("time_signatures") or []:
                val = tsp.get("value") if isinstance(tsp, dict) else tsp
                p_ts = parse_time_sig(val) if val else None
                if p_ts is not None:
                    cur_ts = f"{p_ts[0]}/{p_ts[1]}"
                    break
            break
        break

    for gm in global_ms:
        cnt = ts_votes.get(gm)
        if cnt:
            winner, w_cnt = cnt.most_common(1)[0]
            if len(cnt) > 1:
                ts_arbitrated_count += 1
            cur_ts = winner
        consensus_ts[gm] = cur_ts

    # Structural barlines broadcast (require >= 2 votes or >= 50% of active voices if small ensemble)
    consensus_left_bl: dict[int, Any] = {}
    consensus_right_bl: dict[int, Any] = {}
    for gm in global_ms:
        total_active = sum((ts_votes.get(gm) or Counter()).values()) or 1
        thresh = 1 if total_active <= 2 else max(2, int(round(total_active * 0.35)))
        if gm in left_bl_votes:
            k, c = left_bl_votes[gm].most_common(1)[0]
            if c >= thresh:
                consensus_left_bl[gm] = bl_payload_lookup[k]
        if gm in right_bl_votes:
            k, c = right_bl_votes[gm].most_common(1)[0]
            if c >= thresh:
                consensus_right_bl[gm] = bl_payload_lookup[k]

    # Deduplicate global tempos & rehearsal marks per global_m
    dedup_global_dirs: dict[int, list[dict[str, Any]]] = {}
    dedup_removed = 0
    for gm, hds in global_dirs_by_gm.items():
        seen_keys: set[str] = set()
        kept: list[dict[str, Any]] = []
        for hd in hds:
            if str(hd.get("type") or "").strip().lower() == "metronome" or hd.get("per_minute") is not None:
                bu = str(hd.get("beat_unit") or "quarter").strip().lower()
                dot = ".dot" if hd.get("beat_unit_dot") else ""
                pm = str(hd.get("per_minute") or "").strip()
                sig = f"metronome:{bu}{dot}={pm}" if pm else ""
            else:
                sig = re.sub(r"\s+", " ", str(hd.get("text") or hd.get("words") or hd.get("rehearsal") or hd.get("metronome") or "")).strip().lower()
            if not sig:
                continue
            if sig in seen_keys:
                dedup_removed += 1
                continue
            seen_keys.add(sig)
            kept.append(hd)
        if kept:
            dedup_global_dirs[gm] = kept

    unmeasured_q_by_gm: dict[int, Fraction] = {
        gm: cnt.most_common(1)[0][0]
        for gm, cnt in unmeasured_q_votes.items()
        if cnt
    }

    return {
        "time_sig_by_gm": consensus_ts,
        "unmeasured_q_by_gm": unmeasured_q_by_gm,
        "left_barline_by_gm": consensus_left_bl,
        "right_barline_by_gm": consensus_right_bl,
        "global_dirs_by_gm": dedup_global_dirs,
        "ts_disagreement_bars": ts_arbitrated_count,
        "global_dirs_dedup_removed": dedup_removed,
    }


# ---------------------------------------------------------------------------
# Phase 5.2: Dynamic Multi-Track De-condensing (Owner + Voice + Chord Pitch)
# ---------------------------------------------------------------------------
def _make_rest_measure(gm: int, n_staves: int, time_sig: str | None) -> dict[str, Any]:
    return {
        "global_m": gm,
        "unmeasured": False,
        "time_sig": time_sig,
        "right_barline": "regular",
        "attributes_changes": [],
        "header_directions": [],
        "voices": [
            {
                "voice": (st_i - 1) * 4 + 1,
                "default_staff": st_i,
                "events": [{"kind": "measure_rest", "staff": st_i}],
            }
            for st_i in range(1, max(1, n_staves) + 1)
        ],
        "_step5_padded_rest": True,
    }


def _match_owner_to_track_indices(owner_raw: Any, track_ids: list[str], track_names: list[str]) -> list[int] | None:
    """Resolve a voice's `owner` string (e.g. 'P04', 'all', 'a2', '1', 'I.', 'III.') into 0-based indices in track_ids."""
    if owner_raw is None:
        return None
    s = str(owner_raw).strip()
    if not s:
        return None
    low = s.lower()
    if low in ("all", "a2", "a 2", "a3", "a 3", "zu 2", "zu 3", "tutti", "both", "unison", "unis", "unis."):
        return list(range(len(track_ids)))

    # Direct track_id match (e.g. 'P04' or 'P04+P05' or 'P04, P05')
    direct: list[int] = []
    for idx, tid in enumerate(track_ids):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(tid)}(?![A-Za-z0-9])", s, flags=re.I):
            direct.append(idx)
    if direct:
        return direct

    # Numeric or Roman seat number matching against track names (e.g. 'III.' -> 'Bass Trombone 3', '1.' -> 'Oboe 1')
    roman_map = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
    nums_found: list[int] = []
    for tok in re.findall(r"[A-Za-z0-9]+", low):
        if tok.isdigit():
            nums_found.append(int(tok))
        elif tok in roman_map:
            nums_found.append(roman_map[tok])
    if nums_found:
        matched: list[int] = []
        for num in nums_found:
            # First try matching track name containing that seat number (e.g. 'Trombone 3' for 3)
            hit = [
                i for i, tn in enumerate(track_names)
                if re.search(rf"(?<![0-9]){num}(?![0-9])", tn)
            ]
            if hit:
                matched.extend(hit)
            elif 1 <= num <= len(track_ids):
                matched.append(num - 1)
        if matched:
            return sorted(set(matched))
    return None


def _detect_header_seat_cue(m_obj: dict[str, Any], track_ids: list[str], track_names: list[str]) -> list[int] | None:
    """Detect orchestral seat cues in header_directions (e.g. '1.', '2.', 'III.', 'Solo', 'a 2', 'zu 2')."""
    for hd in m_obj.get("header_directions") or []:
        if not isinstance(hd, dict):
            continue
        txt = str(hd.get("text") or hd.get("words") or "").strip()
        if not txt:
            continue
        low = txt.lower()
        if re.match(r"^(?:a\s*[234]|zu\s*[234]|tutti|unis\.?)$", low):
            return list(range(len(track_ids)))
        if re.match(r"^(?:solo|1\.|i\.)$", low):
            return _match_owner_to_track_indices("1", track_ids, track_names) or [0]
        if re.match(r"^(?:2\.|ii\.|3\.|iii\.|4\.|iv\.)$", low):
            res = _match_owner_to_track_indices(low.rstrip("."), track_ids, track_names)
            if res:
                return res
    return None


def _is_measure_all_rest(m_obj: dict[str, Any]) -> bool:
    for v in m_obj.get("voices") or []:
        for e in v.get("events") or []:
            if str(e.get("kind") or "note").lower() == "note":
                return False
    return True


def _split_chord_voice_events(events: list[dict[str, Any]], k: int) -> list[list[dict[str, Any]]]:
    """Split a single-voice chord stream across `k` tracks by descending pitch at each onset.
    Non-chord single notes (unison) and rests are copied to all `k` tracks."""
    # Group events into onset clusters: [primary_event, chord_ev_1, chord_ev_2, ...]
    clusters: list[list[dict[str, Any]]] = []
    for ev in events:
        if ev.get("chord") and clusters:
            clusters[-1].append(ev)
        else:
            clusters.append([ev])

    out_lists: list[list[dict[str, Any]]] = [[] for _ in range(k)]
    for cl in clusters:
        if len(cl) == 1 or str(cl[0].get("kind") or "note").lower() != "note":
            for i in range(k):
                e_copy = copy.deepcopy(cl[0])
                e_copy.pop("chord", None)
                out_lists[i].append(e_copy)
        else:
            # Sort chord notes by pitch descending (highest -> track 0, lowest -> track k-1)
            cl_sorted = sorted(
                cl,
                key=lambda e: (_pitch_to_midi(e.get("pitch")) if _pitch_to_midi(e.get("pitch")) is not None else -999.0),
                reverse=True,
            )
            for i in range(k):
                pick = cl_sorted[min(i, len(cl_sorted) - 1)]
                e_copy = copy.deepcopy(pick)
                e_copy.pop("chord", None)
                out_lists[i].append(e_copy)
    return out_lists


def decondense_measure_to_tracks(
    m_obj: dict[str, Any],
    track_ids: list[str],
    track_names: list[str],
    n_staves: int = 1,
) -> dict[str, dict[str, Any]]:
    """Split one condensed multi-track measure across `track_ids` (length >= 2) into per-track measure dicts."""
    k = len(track_ids)
    gm = int(m_obj.get("global_m") or 0)
    ts_val = m_obj.get("time_sig")

    if _is_measure_all_rest(m_obj):
        out: dict[str, dict[str, Any]] = {}
        for tid in track_ids:
            mc = copy.deepcopy(m_obj)
            mc.pop("verification", None)
            out[tid] = mc
        return out

    voices = list(m_obj.get("voices") or [])
    per_tid_voices: dict[str, list[dict[str, Any]]] = {tid: [] for tid in track_ids}

    # 1. Check if voices carry explicit `owner` tags
    any_explicit_owner = any(v.get("owner") is not None and str(v.get("owner")).strip() != "" for v in voices)
    if any_explicit_owner:
        for v in voices:
            idxs = _match_owner_to_track_indices(v.get("owner"), track_ids, track_names)
            if idxs is None:
                idxs = list(range(k))
            if len(idxs) == 1:
                vc = copy.deepcopy(v)
                vc["voice"] = 1
                vc["owner"] = track_ids[idxs[0]]
                per_tid_voices[track_ids[idxs[0]]].append(vc)
            else:
                evs = list(v.get("events") or [])
                has_chords = any(e.get("chord") for e in evs)
                if has_chords:
                    split_evs = _split_chord_voice_events(evs, len(idxs))
                    for pos, ti in enumerate(idxs):
                        vc = copy.deepcopy(v)
                        vc["voice"] = 1
                        vc["owner"] = track_ids[ti]
                        vc["events"] = split_evs[pos]
                        per_tid_voices[track_ids[ti]].append(vc)
                else:
                    for ti in idxs:
                        vc = copy.deepcopy(v)
                        vc["voice"] = 1
                        vc["owner"] = track_ids[ti]
                        per_tid_voices[track_ids[ti]].append(vc)
    elif len(voices) >= 2:
        # 2. Multi-voice condensed staff without owner: sort voices by average MIDI pitch descending
        def _avg_midi(v: dict[str, Any]) -> float:
            ms_p = [_pitch_to_midi(e.get("pitch")) for e in (v.get("events") or []) if str(e.get("kind") or "note").lower() == "note"]
            ms_p = [x for x in ms_p if x is not None]
            return sum(ms_p) / len(ms_p) if ms_p else -999.0

        v_sorted = sorted(voices, key=_avg_midi, reverse=True)
        for vi, v in enumerate(v_sorted):
            ti = min(vi, k - 1)
            vc = copy.deepcopy(v)
            vc["voice"] = 1 if len(per_tid_voices[track_ids[ti]]) == 0 else len(per_tid_voices[track_ids[ti]]) + 1
            vc["owner"] = track_ids[ti]
            per_tid_voices[track_ids[ti]].append(vc)
    elif len(voices) == 1:
        # 3. Single voice without owner: check header_directions seat cue first, else split chords or unison
        v0 = voices[0]
        evs = list(v0.get("events") or [])
        cue_idxs = _detect_header_seat_cue(m_obj, track_ids, track_names)
        if cue_idxs is not None:
            if len(cue_idxs) == 1:
                vc = copy.deepcopy(v0)
                vc["voice"] = 1
                vc["owner"] = track_ids[cue_idxs[0]]
                per_tid_voices[track_ids[cue_idxs[0]]].append(vc)
            else:
                split_evs = _split_chord_voice_events(evs, len(cue_idxs)) if any(e.get("chord") for e in evs) else [evs] * len(cue_idxs)
                for pos, ti in enumerate(cue_idxs):
                    vc = copy.deepcopy(v0)
                    vc["voice"] = 1
                    vc["owner"] = track_ids[ti]
                    vc["events"] = copy.deepcopy(split_evs[pos])
                    per_tid_voices[track_ids[ti]].append(vc)
        elif any(e.get("chord") for e in evs):
            split_evs = _split_chord_voice_events(evs, k)
            for ti in range(k):
                vc = copy.deepcopy(v0)
                vc["voice"] = 1
                vc["owner"] = track_ids[ti]
                vc["events"] = split_evs[ti]
                per_tid_voices[track_ids[ti]].append(vc)
        else:
            # Unmarked monophonic line on condensed staff -> assign to all tracks (unison)
            for ti in range(k):
                vc = copy.deepcopy(v0)
                vc["voice"] = 1
                vc["owner"] = track_ids[ti]
                per_tid_voices[track_ids[ti]].append(vc)

    out_by_tid: dict[str, dict[str, Any]] = {}
    for tid in track_ids:
        v_list = per_tid_voices[tid]
        if not v_list:
            out_by_tid[tid] = _make_rest_measure(gm, n_staves, ts_val)
            out_by_tid[tid]["left_barline"] = copy.deepcopy(m_obj.get("left_barline"))
            out_by_tid[tid]["right_barline"] = copy.deepcopy(m_obj.get("right_barline") or "regular")
        else:
            mc = copy.deepcopy(m_obj)
            mc.pop("verification", None)
            mc["voices"] = v_list
            out_by_tid[tid] = mc
    return out_by_tid


# ---------------------------------------------------------------------------
# Phase 5.3: Cross-Page / Cross-System Continuous State Machine & Transposition
# ---------------------------------------------------------------------------
def _first_and_last_pitched_notes(m_obj: dict[str, Any], voice_id: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    for v in m_obj.get("voices") or []:
        if int(v.get("voice") or 1) != voice_id:
            continue
        notes = [e for e in (v.get("events") or []) if str(e.get("kind") or "note").lower() == "note" and not e.get("grace")]
        if notes:
            return notes[0], notes[-1]
    return None, None


def _balance_track_wedges_exact(measures: list[dict[str, Any]]) -> int:
    """Guarantee strict per-voice wedge start/stop pairing across a track (handling multi-voice simultaneous
    hairpins, <> hairpin switches, and orphan stops)."""
    fixed = 0
    open_by_voice: dict[int, int | None] = {}  # voice_id -> active wedge number (None if closed)
    used_nums: set[int] = set()
    used_in_bar: set[int] = set()

    def _alloc_num(pref: int) -> int:
        blocked = used_nums | used_in_bar
        if pref not in blocked and 1 <= pref <= 6:
            used_nums.add(pref)
            used_in_bar.add(pref)
            return pref
        for cand in range(1, 7):
            if cand not in blocked:
                used_nums.add(cand)
                used_in_bar.add(cand)
                return cand
        for cand in range(1, 7):
            if cand not in used_nums:
                used_nums.add(cand)
                used_in_bar.add(cand)
                return cand
        return 1

    def _set_wedge_num(d: dict[str, Any], num: int) -> dict[str, Any]:
        dc = copy.deepcopy(d)
        if isinstance(dc.get("wedge"), dict):
            dc["wedge"]["number"] = num
        elif isinstance(dc.get("wedge"), str):
            dc = {"type": "wedge", "wedge_type": dc["wedge"], "number": num}
        else:
            dc["number"] = num
        return dc

    def _process_dir_list(dlist: list[dict[str, Any]], vid: int) -> list[dict[str, Any]]:
        nonlocal fixed
        out: list[dict[str, Any]] = []
        for d in dlist:
            if not isinstance(d, dict):
                continue
            wt = None
            pref_n = 1
            if str(d.get("type") or "").lower() == "wedge":
                wt = str(d.get("wedge_type") or d.get("value") or "").strip().lower()
                pref_n = int(d.get("number") or 1)
            elif isinstance(d.get("wedge"), dict):
                wt = str(d["wedge"].get("type") or "").strip().lower()
                pref_n = int(d["wedge"].get("number") or 1)
            elif isinstance(d.get("wedge"), str):
                wt = d["wedge"].strip().lower()
            if wt not in ("crescendo", "diminuendo", "stop"):
                out.append(d)
                continue

            cur_open = open_by_voice.get(vid)
            if wt in ("crescendo", "diminuendo"):
                if cur_open is not None:
                    # Classic <> hairpin in the same voice: close previous wedge right before starting the new one
                    out.append({"type": "wedge", "wedge_type": "stop", "number": cur_open})
                    used_nums.discard(cur_open)
                    fixed += 1
                num = _alloc_num(pref_n)
                open_by_voice[vid] = num
                out.append(_set_wedge_num(d, num))
            else:  # stop
                if cur_open is None:
                    fixed += 1
                    continue
                out.append(_set_wedge_num(d, cur_open))
                used_in_bar.add(cur_open)
                used_nums.discard(cur_open)
                open_by_voice[vid] = None
        return out

    last_ev_by_voice: dict[int, dict[str, Any]] = {}
    for m in measures:
        used_in_bar.clear()
        if isinstance(m.get("header_directions"), list):
            m["header_directions"] = _process_dir_list(m["header_directions"], 0)
        for v in m.get("voices") or []:
            vid = int(v.get("voice") or 1)
            for ev in v.get("events") or []:
                if not isinstance(ev, dict):
                    continue
                if isinstance(ev.get("directions_before"), list):
                    ev["directions_before"] = _process_dir_list(ev["directions_before"], vid)
                if isinstance(ev.get("directions_after"), list):
                    ev["directions_after"] = _process_dir_list(ev["directions_after"], vid)
                last_ev_by_voice[vid] = ev

    for vid, active_num in list(open_by_voice.items()):
        if active_num is not None:
            target_ev = last_ev_by_voice.get(vid) or (next(iter(last_ev_by_voice.values()), None))
            if target_ev is not None:
                target_ev.setdefault("directions_after", []).append({"type": "wedge", "wedge_type": "stop", "number": active_num})
                used_nums.discard(active_num)
                open_by_voice[vid] = None
                fixed += 1
    return fixed


def _stitch_cross_boundary_continuity(
    measures: list[dict[str, Any]],
    boundary_gms: set[int],
) -> dict[str, int]:
    """Stitch ties, lyric hyphens, and continuous spans across system/page boundaries on one aligned track."""
    stats = {"ties_stitched": 0, "lyric_hyphens_stitched": 0}
    by_gm = {int(m.get("global_m") or 0): m for m in measures}

    for gm in sorted(boundary_gms):
        m_prev = by_gm.get(gm)
        m_next = by_gm.get(gm + 1)
        if not m_prev or not m_next:
            continue
        if m_prev.get("_step5_padded_rest") or m_next.get("_step5_padded_rest"):
            continue

        prev_vids = {int(v.get("voice") or 1) for v in (m_prev.get("voices") or [])}
        for vid in sorted(prev_vids):
            _, last_n = _first_and_last_pitched_notes(m_prev, vid)
            first_n, _ = _first_and_last_pitched_notes(m_next, vid)
            if not last_n or not first_n:
                continue

            # 1. Cross-boundary tie completion: if last note starts a tie and next note has identical pitch without stop (or vice-versa)
            p1 = str(last_n.get("pitch") or "").strip().upper()
            p2 = str(first_n.get("pitch") or "").strip().upper()
            if p1 and p1 == p2:
                t1 = str(last_n.get("tie") or "").strip().lower()
                t2 = str(first_n.get("tie") or "").strip().lower()
                if t1 in ("start", "continue") and t2 not in ("stop", "continue"):
                    first_n["tie"] = "continue" if t2 == "start" else "stop"
                    stats["ties_stitched"] += 1
                elif t2 in ("stop", "continue") and t1 not in ("start", "continue"):
                    last_n["tie"] = "continue" if t1 == "stop" else "start"
                    stats["ties_stitched"] += 1

            # 2. Cross-boundary vocal lyric hyphen continuity: if last lyric is 'begin'/'middle' and next starts 'single'/'begin'
            l1 = last_n.get("lyrics") or []
            l2 = first_n.get("lyrics") or []
            if l1 and l2:
                l2_by_num = {int(x.get("number") or 1): x for x in l2 if isinstance(x, dict)}
                for item1 in l1:
                    if not isinstance(item1, dict):
                        continue
                    num = int(item1.get("number") or 1)
                    syl1 = str(item1.get("syllabic") or "").lower()
                    item2 = l2_by_num.get(num)
                    if item2 and syl1 in ("begin", "middle"):
                        syl2 = str(item2.get("syllabic") or "").lower()
                        if syl2 == "single":
                            item2["syllabic"] = "end"
                            stats["lyric_hyphens_stitched"] += 1
                        elif syl2 == "begin":
                            item2["syllabic"] = "middle"
                            stats["lyric_hyphens_stitched"] += 1

    return stats


def _apply_midpiece_transpositions(
    measures: list[dict[str, Any]],
    trans_segs: list[dict[str, Any]],
    gm_to_page_sys: dict[int, tuple[int, int]],
) -> tuple[dict[str, Any] | None, int]:
    """Attach initial transpose (segment 0) and inject mid-piece `<transpose>` attribute changes for segments >= 1."""
    if not trans_segs:
        return None, 0
    init_tr = dict(trans_segs[0])
    if len(trans_segs) <= 1:
        return init_tr, 0

    by_gm = {int(m.get("global_m") or 0): m for m in measures}
    injected = 0
    for seg in trans_segs[1:]:
        if not isinstance(seg, dict):
            continue
        target_gm = int(seg.get("start_global_m") or seg.get("global_m") or 0)
        if target_gm <= 0 and seg.get("start_page"):
            sp = int(seg["start_page"])
            cand_gms = [gm for gm, (pno, _) in gm_to_page_sys.items() if pno == sp]
            if cand_gms:
                target_gm = min(cand_gms)
        if target_gm > 1 and target_gm in by_gm:
            m_t = by_gm[target_gm]
            attrs = list(m_t.get("attributes_changes") or [])
            attrs.append({
                "at_event_idx": 0,
                "staff": 1,
                "transpose": {
                    "diatonic": int(seg.get("diatonic") or 0),
                    "chromatic": int(seg.get("chromatic") or 0),
                    "octave_change": int(seg.get("octave_change") or 0),
                },
            })
            m_t["attributes_changes"] = attrs
            injected += 1
    return init_tr, injected


def _convert_part_spec_to_concert_pitch(spec: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `spec` transposed from written pitch to concert pitch (C-score), removing <transpose>."""
    c_spec = copy.deepcopy(spec)
    if c_spec.get("is_unpitched"):
        return c_spec

    init_tr = c_spec.get("transpose") if isinstance(c_spec.get("transpose"), dict) else None
    cur_diat = int(init_tr.get("diatonic") or 0) if init_tr else 0
    cur_chrom = int(init_tr.get("chromatic") or 0) if init_tr else 0
    cur_oct = int(init_tr.get("octave_change") or 0) if init_tr else 0
    c_spec["transpose"] = None

    # Update initial key_fifths for each staff
    if cur_chrom != 0:
        for st in c_spec.get("staves") or []:
            st["key_fifths"] = _transpose_key_fifths(int(st.get("key_fifths") or 0), cur_chrom)

    for m in c_spec.get("measures") or []:
        new_attrs = []
        for ac in m.get("attributes_changes") or []:
            if not isinstance(ac, dict):
                continue
            if isinstance(ac.get("transpose"), dict):
                tr = ac["transpose"]
                cur_diat = int(tr.get("diatonic") or 0)
                cur_chrom = int(tr.get("chromatic") or 0)
                cur_oct = int(tr.get("octave_change") or 0)
                continue
            ac_c = copy.deepcopy(ac)
            if ac_c.get("fifths") is not None and cur_chrom != 0:
                ac_c["fifths"] = _transpose_key_fifths(int(ac_c["fifths"]), cur_chrom)
            new_attrs.append(ac_c)
        m["attributes_changes"] = new_attrs

        if cur_chrom != 0 or cur_diat != 0 or cur_oct != 0:
            for v in m.get("voices") or []:
                for ev in v.get("events") or []:
                    if str(ev.get("kind") or "note").lower() == "note" and ev.get("pitch"):
                        ev["pitch"] = _transpose_pitch_str(ev["pitch"], cur_diat, cur_chrom, cur_oct)
                        # Drop stale written accidental marker so compiler recalculates sounding accidental cleanly
                        ev.pop("accidental", None)
    return c_spec


# ---------------------------------------------------------------------------
# Phase 5.3b: Score-Wide Deterministic Bar Split (k*bar_q) & Underfull Merge
# ---------------------------------------------------------------------------
_PRINTABLE_Q_SPECS: tuple[tuple[Fraction, str, int], ...] = (
    (Fraction(8, 1), "breve", 0),
    (Fraction(6, 1), "whole", 1),
    (Fraction(4, 1), "whole", 0),
    (Fraction(3, 1), "half", 1),
    (Fraction(2, 1), "half", 0),
    (Fraction(7, 4), "quarter", 2),
    (Fraction(3, 2), "quarter", 1),
    (Fraction(1, 1), "quarter", 0),
    (Fraction(7, 8), "eighth", 2),
    (Fraction(3, 4), "eighth", 1),
    (Fraction(1, 2), "eighth", 0),
    (Fraction(3, 8), "16th", 1),
    (Fraction(1, 4), "16th", 0),
    (Fraction(3, 16), "32nd", 1),
    (Fraction(1, 8), "32nd", 0),
    (Fraction(1, 16), "64th", 0),
)


def _decompose_quarters_to_printable(q: Fraction, *, max_pieces: int = 3) -> list[tuple[str, int]] | None:
    """Decompose an exact positive quarter duration into 1..max_pieces standard printable (type, dots) pairs."""
    if q <= 0:
        return None
    rem = q
    out: list[tuple[str, int]] = []
    for unit_q, ntype, dots in _PRINTABLE_Q_SPECS:
        while rem >= unit_q and len(out) < max_pieces:
            out.append((ntype, dots))
            rem -= unit_q
        if rem == 0:
            break
    return out if rem == 0 and out else None


def _is_structural_barline(bl: Any) -> bool:
    if not bl:
        return False
    if isinstance(bl, str):
        return bl.strip().lower() not in ("", "regular")
    if isinstance(bl, dict):
        if bl.get("repeat"):
            return True
        bs = str(bl.get("bar_style") or bl.get("style") or "regular").strip().lower()
        return bs not in ("", "regular")
    return True


def _is_pure_mrest_voice(v: dict[str, Any]) -> bool:
    evs = v.get("events") or []
    return len(evs) == 1 and str(evs[0].get("kind") or "").lower() == "measure_rest"


def _voice_total_quarters(v: dict[str, Any]) -> Fraction:
    t = Fraction(0)
    for ev in v.get("events") or []:
        if ev.get("chord") or ev.get("grace"):
            continue
        t += event_quarters(ev)
    return t


def _clear_stale_beat_issues(m: dict[str, Any], codes: set[str]) -> None:
    ver = m.get("verification")
    if not isinstance(ver, dict):
        return
    issues = ver.get("issues")
    if isinstance(issues, list):
        kept = [it for it in issues if not (isinstance(it, dict) and str(it.get("code") or "") in codes)]
        ver["issues"] = kept
        ver["hard_errors"] = sum(1 for it in kept if isinstance(it, dict) and it.get("severity") == "hard")


def _make_split_event_piece(
    ev: dict[str, Any],
    ntype: str,
    dots: int,
    *,
    is_first: bool,
    is_last: bool,
    is_chord_sibling: bool = False,
) -> dict[str, Any]:
    piece = copy.deepcopy(ev)
    piece["type"] = ntype
    piece["dur"] = ntype
    piece["dots"] = dots
    piece.pop("beams", None)
    kind = str(piece.get("kind") or "note").lower()
    if kind == "note":
        orig_ties = [str(t).strip().lower() for t in (ev.get("ties") or []) if str(t).strip()]
        new_ties: list[str] = []
        if is_first:
            if "stop" in orig_ties:
                new_ties.append("stop")
            if not is_last:
                new_ties.append("start")
            elif "start" in orig_ties:
                new_ties.append("start")
        elif is_last:
            new_ties.append("stop")
            if "start" in orig_ties:
                new_ties.append("start")
        else:
            new_ties = ["stop", "start"]
        piece["ties"] = new_ties
    if not is_first:
        piece.pop("directions_before", None)
        piece.pop("articulations", None)
        piece.pop("lyric", None)
        piece.pop("lyrics", None)
        if piece.get("slurs"):
            piece["slurs"] = [
                sl for sl in piece["slurs"]
                if (isinstance(sl, dict) and str(sl.get("type") or "").lower() == "stop")
                or (isinstance(sl, str) and sl.strip().lower() == "stop")
            ]
    if not is_last:
        piece.pop("directions_after", None)
        if piece.get("slurs"):
            piece["slurs"] = [
                sl for sl in piece["slurs"]
                if (isinstance(sl, dict) and str(sl.get("type") or "").lower() == "start")
                or (isinstance(sl, str) and sl.strip().lower() == "start")
            ]
    if is_chord_sibling:
        piece["chord"] = True
    return piece


def _split_voice_into_k_bars(
    v: dict[str, Any],
    bar_q: Fraction,
    k: int,
) -> list[list[dict[str, Any]]] | None:
    """Split a voice whose events sum to exact k * bar_q into k exact bar_q event lists.
    Cleanly splits any non-tuplet note/rest/chord straddling a barline with ties."""
    evs = v.get("events") or []
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(k)]
    t_cur = Fraction(0)
    idx = 0
    n_evs = len(evs)
    pending_graces: list[dict[str, Any]] = []

    while idx < n_evs:
        ev = evs[idx]
        if ev.get("grace"):
            pending_graces.append(copy.deepcopy(ev))
            idx += 1
            continue
        # Group head event + any immediately trailing chord siblings
        chords: list[dict[str, Any]] = []
        j = idx + 1
        while j < n_evs and evs[j].get("chord"):
            chords.append(evs[j])
            j += 1
        q = event_quarters(ev)
        t_next = t_cur + q
        if q <= 0:
            b_idx = min(k - 1, max(0, int(t_cur // bar_q)))
            buckets[b_idx].extend(pending_graces)
            pending_graces = []
            buckets[b_idx].append(copy.deepcopy(ev))
            for ch in chords:
                buckets[b_idx].append(copy.deepcopy(ch))
            idx = j
            continue

        b_start = int(t_cur // bar_q)
        # Largest bar index strictly overlapped by [t_cur, t_next)
        b_end = int((t_next - Fraction(1, 1000000)) // bar_q)
        if b_start < 0 or b_end >= k:
            return None

        if b_start == b_end:
            buckets[b_start].extend(pending_graces)
            pending_graces = []
            buckets[b_start].append(copy.deepcopy(ev))
            for ch in chords:
                buckets[b_start].append(copy.deepcopy(ch))
        else:
            # Event crosses one or more barlines: refuse to split tuplets; tie-split normal notes/rests
            if ev.get("tuplet") or ev.get("time_modification"):
                return None
            seg_slices: list[tuple[int, list[tuple[str, int]]]] = []
            pos = t_cur
            for b_i in range(b_start, b_end + 1):
                seg_end = min(t_next, (b_i + 1) * bar_q)
                seg_q = seg_end - pos
                decomposed = _decompose_quarters_to_printable(seg_q)
                if decomposed is None:
                    return None
                seg_slices.append((b_i, decomposed))
                pos = seg_end
            flat_pieces: list[tuple[int, str, int]] = [
                (b_i, ntype, dots)
                for b_i, parts in seg_slices
                for ntype, dots in parts
            ]
            total_p = len(flat_pieces)
            for p_i, (b_i, ntype, dots) in enumerate(flat_pieces):
                is_first = (p_i == 0)
                is_last = (p_i == total_p - 1)
                if is_first and pending_graces:
                    buckets[b_i].extend(pending_graces)
                    pending_graces = []
                buckets[b_i].append(
                    _make_split_event_piece(ev, ntype, dots, is_first=is_first, is_last=is_last, is_chord_sibling=False)
                )
                for ch in chords:
                    buckets[b_i].append(
                        _make_split_event_piece(ch, ntype, dots, is_first=is_first, is_last=is_last, is_chord_sibling=True)
                    )

        t_cur = t_next
        idx = j

    if pending_graces:
        buckets[k - 1].extend(pending_graces)

    # Verify every bucket sums cleanly to exact bar_q
    for b_evs in buckets:
        bt = Fraction(0)
        for e in b_evs:
            if e.get("chord") or e.get("grace"):
                continue
            bt += event_quarters(e)
        if bt != bar_q:
            return None
    return buckets


def _remap_step3_layout_for_bar_ops(
    step3_doc: dict[str, Any] | None,
    bar_ops: list[tuple[str, list[int], list[int]]],
) -> dict[str, Any] | None:
    """Update a copy of Step 3 layout pages/systems/measure_boxes to stay aligned with split/merged global_ms."""
    if not isinstance(step3_doc, dict) or not bar_ops:
        return step3_doc
    op_by_first_gm: dict[int, tuple[str, list[int], list[int]]] = {
        orig_gms[0]: (op_kind, orig_gms, new_gms)
        for op_kind, orig_gms, new_gms in bar_ops
        if orig_gms
    }
    out_doc = copy.deepcopy(step3_doc)
    for pg in out_doc.get("pages") or []:
        for sy in pg.get("systems") or []:
            s_gm0 = int(sy.get("global_m_start") or 0)
            s_gm1 = int(sy.get("global_m_end") or 0)
            if s_gm0 <= 0 or s_gm1 < s_gm0:
                continue
            old_boxes = list(sy.get("measure_boxes") or [])
            new_boxes: list[list[float]] = []
            new_gms_sys: list[int] = []
            cur_gm = s_gm0
            while cur_gm <= s_gm1:
                rel = cur_gm - s_gm0
                box = old_boxes[rel] if rel < len(old_boxes) else None
                op = op_by_first_gm.get(cur_gm)
                if op is None:
                    new_gms_sys.append(cur_gm)
                    if box is not None:
                        new_boxes.append(list(box))
                    cur_gm += 1
                    continue
                op_kind, orig_gms, new_gms = op
                if op_kind == "split":
                    k = len(new_gms)
                    new_gms_sys.extend(new_gms)
                    if box is not None and len(box) >= 2 and k >= 1:
                        x0, x1 = float(box[0]), float(box[1])
                        w_step = (x1 - x0) / float(k)
                        for ki in range(k):
                            new_boxes.append([round(x0 + ki * w_step, 2), round(x0 + (ki + 1) * w_step, 2)])
                    cur_gm += 1
                elif op_kind == "merge" and len(orig_gms) == 2 and (cur_gm + 1) <= s_gm1:
                    rel2 = rel + 1
                    box2 = old_boxes[rel2] if rel2 < len(old_boxes) else None
                    new_gms_sys.extend(new_gms)
                    if box is not None and box2 is not None and len(box) >= 2 and len(box2) >= 2:
                        new_boxes.append([float(box[0]), float(box2[1])])
                    elif box is not None:
                        new_boxes.append(list(box))
                    cur_gm += 2
                else:
                    new_gms_sys.extend(new_gms)
                    if box is not None:
                        new_boxes.append(list(box))
                    cur_gm += len(orig_gms)
            if new_gms_sys:
                sy["global_m_start"] = new_gms_sys[0]
                sy["global_m_end"] = new_gms_sys[-1]
                sy["measure_count"] = len(new_gms_sys)
                if new_boxes:
                    sy["measure_boxes"] = new_boxes
    return out_doc


def _normalize_global_measure_structure(
    part_specs_all: list[dict[str, Any]],
    step3_layout_doc: dict[str, Any] | None,
    sys_end_gms: set[int],
    skeleton: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any], list[int]]:
    """Score-wide deterministic bar-structure normalizer run in lockstep across ALL parts before compilation:
      1) Split k*expected_q overfull measures (k=2,3,4) where EVERY active part unanimously sums to exact k*bar_q
         and splits cleanly at bar boundaries (tie-splitting any non-tuplet notes straddling a barline).
      2) Merge adjacent underfull pairs (m, m+1) inside the same system with no structural barline/meter/key
         change between them when EVERY active part/voice unanimously satisfies dur(m) + dur(m+1) == bar_q.
      3) Renumber all parts sequentially and remap step3_layout_doc & skeleton global_dirs_by_gm in lockstep.
    """
    n_parts = len(part_specs_all)
    if n_parts == 0:
        return step3_layout_doc, {"split_count": 0, "merged_count": 0, "splits": [], "merges": []}, []

    n_bars = len(part_specs_all[0].get("measures") or [])
    if n_bars == 0 or any(len(sp.get("measures") or []) != n_bars for sp in part_specs_all):
        gms_cur = [int(m.get("global_m") or (i + 1)) for i, m in enumerate(part_specs_all[0].get("measures") or [])]
        return step3_layout_doc, {"split_count": 0, "merged_count": 0, "splits": [], "merges": []}, gms_cur

    orig_gms = [int(m.get("global_m") or (i + 1)) for i, m in enumerate(part_specs_all[0]["measures"])]
    start_gm = orig_gms[0]

    # Precompute active consensus (ts_str, bar_q) per index across all parts
    active_ts_by_idx: list[tuple[str | None, Fraction | None]] = []
    cur_ts_str: str | None = None
    cur_bar_q: Fraction | None = None
    for idx in range(n_bars):
        for sp in part_specs_all:
            raw_ts = str(sp["measures"][idx].get("time_sig") or "").strip()
            if raw_ts:
                pts = parse_time_sig(raw_ts)
                if pts is not None:
                    cur_ts_str = f"{pts[0]}/{pts[1]}"
                    cur_bar_q = pts[2]
                    break
        active_ts_by_idx.append((cur_ts_str, cur_bar_q))

    new_measures_per_part: list[list[dict[str, Any]]] = [[] for _ in range(n_parts)]
    bar_ops: list[tuple[str, list[int], list[int]]] = []
    splits_log: list[dict[str, Any]] = []
    merges_log: list[dict[str, Any]] = []
    next_gm = start_gm

    def _try_split_at(idx: int) -> tuple[int, list[list[dict[str, Any]]]] | None:
        ts_str, bar_q = active_ts_by_idx[idx]
        if bar_q is None or bar_q <= 0:
            return None
        for sp in part_specs_all:
            m = sp["measures"][idx]
            ver = m.get("verification") if isinstance(m.get("verification"), dict) else {}
            if m.get("unmeasured") or ver.get("trust_guard_applied"):
                return None

        # Detect unanimous integer factor k in {2, 3, 4} across all active (non-rest) parts
        active_ks: set[int] = set()
        for sp in part_specs_all:
            m = sp["measures"][idx]
            if m.get("_step5_padded_rest") or _is_measure_all_rest(m):
                continue
            voices = [v for v in (m.get("voices") or []) if isinstance(v, dict)]
            non_mrest_qs = [_voice_total_quarters(v) for v in voices if not _is_pure_mrest_voice(v)]
            if not non_mrest_qs:
                continue
            part_max_q = max(non_mrest_qs)
            matched_k = None
            for cand_k in (2, 3, 4):
                if part_max_q == cand_k * bar_q:
                    matched_k = cand_k
                    break
            if matched_k is None:
                return None
            active_ks.add(matched_k)

        if len(active_ks) != 1:
            return None
        k = next(iter(active_ks))

        # Build exact split measures for every part (abort cleanly if ANY voice cannot split accurately)
        per_part_split: list[list[dict[str, Any]]] = []
        for sp in part_specs_all:
            m = sp["measures"][idx]
            n_st = int(sp.get("n_staves") or 1)
            if m.get("_step5_padded_rest") or _is_measure_all_rest(m):
                pieces_p: list[dict[str, Any]] = []
                for ki in range(k):
                    mc = copy.deepcopy(m)
                    mc["voices"] = [
                        {
                            "voice": (st_i - 1) * 4 + 1,
                            "default_staff": st_i,
                            "events": [{"kind": "measure_rest", "staff": st_i}],
                        }
                        for st_i in range(1, n_st + 1)
                    ]
                    if ki > 0:
                        mc["left_barline"] = None
                        mc["header_directions"] = []
                        mc["attributes_changes"] = []
                        if ts_str and not mc.get("time_sig"):
                            mc["time_sig"] = ts_str
                    if ki < k - 1:
                        mc["right_barline"] = "regular"
                    _clear_stale_beat_issues(mc, {"suspected_missed_barline", "beat_overfull"})
                    pieces_p.append(mc)
                per_part_split.append(pieces_p)
                continue

            voices = [v for v in (m.get("voices") or []) if isinstance(v, dict)]
            if not voices:
                return None
            voice_buckets_by_bar: list[list[dict[str, Any]]] = [[] for _ in range(k)]
            for v in voices:
                if _is_pure_mrest_voice(v):
                    for ki in range(k):
                        voice_buckets_by_bar[ki].append(copy.deepcopy(v))
                    continue
                vq = _voice_total_quarters(v)
                if vq == k * bar_q:
                    sp_evs = _split_voice_into_k_bars(v, bar_q, k)
                    if sp_evs is None:
                        return None
                    for ki in range(k):
                        vc = copy.deepcopy(v)
                        vc["events"] = sp_evs[ki]
                        voice_buckets_by_bar[ki].append(vc)
                elif vq == bar_q:
                    # Secondary voice active only on bar 0 (or single-bar rest inside a k*bar_q measure)
                    st_v = int(v.get("default_staff") or 1)
                    is_rest_only_v = all(
                        str(e.get("kind") or "note").lower() in ("rest", "measure_rest")
                        for e in (v.get("events") or [])
                    )
                    if is_rest_only_v:
                        for ki in range(k):
                            voice_buckets_by_bar[ki].append({
                                "voice": int(v.get("voice") or ((st_v - 1) * 4 + 1)),
                                "default_staff": st_v,
                                "events": [{"kind": "measure_rest", "staff": st_v}],
                            })
                    else:
                        voice_buckets_by_bar[0].append(copy.deepcopy(v))
                else:
                    return None

            pieces_p = []
            for ki in range(k):
                mc = copy.deepcopy(m)
                if ki > 0:
                    mc["left_barline"] = None
                    mc["header_directions"] = []
                    mc["attributes_changes"] = []
                    if ts_str and not mc.get("time_sig"):
                        mc["time_sig"] = ts_str
                else:
                    mc["attributes_changes"] = [
                        a for a in (mc.get("attributes_changes") or [])
                        if isinstance(a, dict) and int(a.get("at_event_idx") or 0) == 0
                    ]
                if ki < k - 1:
                    mc["right_barline"] = "regular"
                mc["voices"] = voice_buckets_by_bar[ki]
                # Ensure every staff has at least 1 voice on every split bar
                if n_st > 1:
                    used_st = {int(v.get("default_staff") or 1) for v in mc["voices"]}
                    for st_i in range(1, n_st + 1):
                        if st_i not in used_st:
                            mc["voices"].append({
                                "voice": (st_i - 1) * 4 + 1,
                                "default_staff": st_i,
                                "events": [{"kind": "measure_rest", "staff": st_i}],
                            })
                _clear_stale_beat_issues(mc, {"suspected_missed_barline", "beat_overfull"})
                pieces_p.append(mc)
            per_part_split.append(pieces_p)

        return k, per_part_split

    def _try_merge_pair(idx: int) -> list[dict[str, Any]] | None:
        if idx + 1 >= n_bars:
            return None
        gm_a = orig_gms[idx]
        # Never merge across a system or page break
        if gm_a in sys_end_gms:
            return None
        ts_a, bar_q_a = active_ts_by_idx[idx]
        ts_b, bar_q_b = active_ts_by_idx[idx + 1]
        if bar_q_a is None or bar_q_a <= 0 or bar_q_b != bar_q_a:
            return None

        any_active_merge = False
        merged_per_part: list[dict[str, Any]] = []

        for sp in part_specs_all:
            m_a = sp["measures"][idx]
            m_b = sp["measures"][idx + 1]
            ver_a = m_a.get("verification") if isinstance(m_a.get("verification"), dict) else {}
            ver_b = m_b.get("verification") if isinstance(m_b.get("verification"), dict) else {}
            if m_a.get("unmeasured") or m_b.get("unmeasured") or ver_a.get("trust_guard_applied") or ver_b.get("trust_guard_applied"):
                return None
            # Reject if a structural barline or bar-start key/time change sits between m_a and m_b
            if _is_structural_barline(m_a.get("right_barline")) or _is_structural_barline(m_b.get("left_barline")):
                return None
            if m_b.get("time_sig") and ts_a:
                pts_b = parse_time_sig(m_b.get("time_sig"))
                if pts_b is not None and f"{pts_b[0]}/{pts_b[1]}" != ts_a:
                    return None
            for ac in m_b.get("attributes_changes") or []:
                if isinstance(ac, dict) and int(ac.get("at_event_idx") or 0) == 0:
                    if ac.get("fifths") is not None or ac.get("key_fifths") is not None or ac.get("custom_key"):
                        return None

            rest_a = bool(m_a.get("_step5_padded_rest") or _is_measure_all_rest(m_a))
            rest_b = bool(m_b.get("_step5_padded_rest") or _is_measure_all_rest(m_b))
            if rest_a and rest_b:
                # Both bars are pure rest/mrest — wait: if both are explicit underfull rests summing to bar_q,
                # still allow merge; if both are measure_rest, merge into 1 measure_rest!
                m_c = copy.deepcopy(m_a)
                m_c["right_barline"] = copy.deepcopy(m_b.get("right_barline"))
                n_st = int(sp.get("n_staves") or 1)
                m_c["voices"] = [
                    {
                        "voice": (st_i - 1) * 4 + 1,
                        "default_staff": st_i,
                        "events": [{"kind": "measure_rest", "staff": st_i}],
                    }
                    for st_i in range(1, n_st + 1)
                ]
                _clear_stale_beat_issues(m_c, {"beat_underfull"})
                merged_per_part.append(m_c)
                continue

            vs_a = {(int(v.get("voice") or 1), int(v.get("default_staff") or 1)): v for v in (m_a.get("voices") or []) if isinstance(v, dict)}
            vs_b = {(int(v.get("voice") or 1), int(v.get("default_staff") or 1)): v for v in (m_b.get("voices") or []) if isinstance(v, dict)}
            if not vs_a or not vs_b:
                return None

            # Every voice in m_b must match a voice in m_a (no orphan secondary-only voices shifted out of sync)
            for vk in vs_b:
                if vk not in vs_a:
                    return None

            merged_voices: list[dict[str, Any]] = []
            first_v_ev_offset = 0
            for vk, va in vs_a.items():
                vb = vs_b.get(vk)
                if vb is None:
                    # Secondary voice appearing only in first fragment
                    da = _voice_total_quarters(va)
                    if _is_pure_mrest_voice(va) or da <= 0 or da >= bar_q_a:
                        return None
                    merged_voices.append(copy.deepcopy(va))
                    continue
                if _is_pure_mrest_voice(va) or _is_pure_mrest_voice(vb):
                    return None
                da = _voice_total_quarters(va)
                db = _voice_total_quarters(vb)
                if not (da > 0 and db > 0 and da < bar_q_a and db < bar_q_a and (da + db) == bar_q_a):
                    return None
                any_active_merge = True
                vc = copy.deepcopy(va)
                evs_a = list(vc.get("events") or [])
                evs_b = copy.deepcopy(vb.get("events") or [])
                if first_v_ev_offset == 0:
                    first_v_ev_offset = len(evs_a)
                vc["events"] = evs_a + evs_b
                merged_voices.append(vc)

            m_c = copy.deepcopy(m_a)
            m_c["right_barline"] = copy.deepcopy(m_b.get("right_barline"))
            m_c["voices"] = merged_voices
            # Preserve any non-duplicate header_directions and offset mid-bar attributes_changes from m_b
            hds_a = list(m_c.get("header_directions") or [])
            seen_hd = {repr(h) for h in hds_a}
            for hb in m_b.get("header_directions") or []:
                if repr(hb) not in seen_hd:
                    hds_a.append(copy.deepcopy(hb))
                    seen_hd.add(repr(hb))
            m_c["header_directions"] = hds_a
            acs = list(m_c.get("attributes_changes") or [])
            for ac_b in m_b.get("attributes_changes") or []:
                if isinstance(ac_b, dict):
                    ac_copy = copy.deepcopy(ac_b)
                    ac_copy["at_event_idx"] = int(ac_copy.get("at_event_idx") or 0) + first_v_ev_offset
                    acs.append(ac_copy)
            m_c["attributes_changes"] = acs
            _clear_stale_beat_issues(m_c, {"beat_underfull"})
            merged_per_part.append(m_c)

        return merged_per_part if any_active_merge else None

    idx = 0
    while idx < n_bars:
        split_res = _try_split_at(idx)
        if split_res is not None:
            k, per_part_split = split_res
            new_gms_k = list(range(next_gm, next_gm + k))
            for p_i in range(n_parts):
                for ki, mc in enumerate(per_part_split[p_i]):
                    mc["global_m"] = new_gms_k[ki]
                    mc["number"] = new_gms_k[ki]
                    new_measures_per_part[p_i].append(mc)
            bar_ops.append(("split", [orig_gms[idx]], new_gms_k))
            splits_log.append({
                "orig_gm": orig_gms[idx],
                "new_gms": new_gms_k,
                "factor": k,
                "time_sig": active_ts_by_idx[idx][0],
            })
            next_gm += k
            idx += 1
            continue

        merge_res = _try_merge_pair(idx)
        if merge_res is not None:
            new_gm_m = next_gm
            for p_i in range(n_parts):
                mc = merge_res[p_i]
                mc["global_m"] = new_gm_m
                mc["number"] = new_gm_m
                new_measures_per_part[p_i].append(mc)
            bar_ops.append(("merge", [orig_gms[idx], orig_gms[idx + 1]], [new_gm_m]))
            merges_log.append({
                "orig_gms": [orig_gms[idx], orig_gms[idx + 1]],
                "new_gm": new_gm_m,
                "time_sig": active_ts_by_idx[idx][0],
            })
            next_gm += 1
            idx += 2
            continue

        # Keep measure unchanged (renumbered cleanly if earlier ops shifted numbering)
        for p_i in range(n_parts):
            mc = part_specs_all[p_i]["measures"][idx]
            mc["global_m"] = next_gm
            mc["number"] = next_gm
            new_measures_per_part[p_i].append(mc)
        bar_ops.append(("keep", [orig_gms[idx]], [next_gm]))
        next_gm += 1
        idx += 1

    did_change = bool(splits_log or merges_log)
    final_gms = list(range(start_gm, next_gm))
    if did_change:
        for p_i, sp in enumerate(part_specs_all):
            sp["measures"] = new_measures_per_part[p_i]
            sp["disable_2x_bar_split"] = True

        # Remap skeleton["global_dirs_by_gm"] to new measure numbers
        old_gdirs = skeleton.get("global_dirs_by_gm") or {}
        if old_gdirs:
            new_gdirs: dict[int, list[dict[str, Any]]] = {}
            for _opk, orig_list, new_list in bar_ops:
                target_gm = new_list[0]
                seen_k: set[str] = set()
                bucket: list[dict[str, Any]] = []
                for ogm in orig_list:
                    for hd in old_gdirs.get(ogm) or []:
                        rk = repr(hd)
                        if rk not in seen_k:
                            seen_k.add(rk)
                            bucket.append(copy.deepcopy(hd))
                if bucket:
                    new_gdirs[target_gm] = bucket
            skeleton["global_dirs_by_gm"] = new_gdirs

        step3_layout_doc = _remap_step3_layout_for_bar_ops(step3_layout_doc, bar_ops)

    norm_summary = {
        "split_count": len(splits_log),
        "merged_count": len(merges_log),
        "original_measures_total": n_bars,
        "final_measures_total": len(final_gms),
        "splits": splits_log,
        "merges": merges_log,
    }
    return step3_layout_doc, norm_summary, final_gms


# ---------------------------------------------------------------------------
# Main Step 5 Entry Point
# ---------------------------------------------------------------------------
def run_step5_synthesis(
    run_dir: Path | str,
    *,
    include_silent_tracks: bool = False,
    emit_concert_score: bool = True,
    emit_parts_zip: bool = True,
    trust_mode: str = "vlm_first",
    normalize_playback_terms: bool = True,
) -> dict[str, Any]:
    """Synthesize aligned full score, concert C-score, individual parts ZIP, and diagnostic report from Step 2-4 outputs."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    step5_dir = rd / "step5_omr"
    parts_dir = step5_dir / "parts"
    step5_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    step4c_doc = load_json_if_exists(step4_dir / "step4c_verified.json")
    if not step4c_doc or not (step4c_doc.get("units") or []):
        raise FileNotFoundError(f"Step 4c verified output not found in {step4_dir}")
    step4a_doc = load_json_if_exists(step4_dir / "step4a_copista.json") or {"units": []}

    step2, step3, jobs = load_step4_jobs(rd)
    meta2 = step2.get("metadata") or {}
    enable_contemporary_extension = bool(
        step3.get("contemporary_extension", step2.get("contemporary_extension", False))
        or any(bool(getattr(j, "contemporary_extension", False)) for j in jobs)
    )
    tracks_list = list(step2.get("tracks") or [])
    tracks_by_id = {str(t["track_id"]): t for t in tracks_list if t.get("track_id")}
    job_by_key = {j.unit_key: j for j in jobs}
    s4a_by_unit = {str(u.get("unit_key")): u for u in (step4a_doc.get("units") or []) if u.get("unit_key")}

    # Phase 5.1: Global measure grid + cross-track skeleton arbitration
    global_ms, gm_to_page_sys, page_end_gms, sys_end_gms = _build_global_measure_grid(step3, step4c_doc)
    if not global_ms:
        raise RuntimeError("No valid measures found for Step 5 synthesis")
    skeleton = _arbitrate_global_skeleton(global_ms, step4c_doc, step2)
    consensus_ts = skeleton["time_sig_by_gm"]
    unmeasured_q_by_gm = skeleton.get("unmeasured_q_by_gm") or {}

    # Phase 5.2: Collect per-atomic-track measures via direct assignment + multi-track de-condensing
    # Also preserve multi-staff grand/divisi structure per atomic track
    track_items_raw: dict[str, list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
    decondensed_units_count = 0
    decondensed_measures_count = 0

    for u in step4c_doc.get("units") or []:
        uk = str(u.get("unit_key") or "")
        if uk not in job_by_key:
            continue
        job = job_by_key[uk]
        tids = [str(t) for t in (job.track_ids or []) if str(t)]
        if not tids:
            tids = ["P01"]

        if len(tids) == 1:
            track_items_raw.setdefault(tids[0], []).append((job, u))
        else:
            decondensed_units_count += 1
            t_names = [str((tracks_by_id.get(tid) or {}).get("name") or tid) for tid in tids]
            per_tid_ms: dict[str, list[dict[str, Any]]] = {tid: [] for tid in tids}
            for m in u.get("measures") or []:
                split_map = decondense_measure_to_tracks(m, tids, t_names, n_staves=job.n_staves)
                decondensed_measures_count += 1
                for tid, m_part in split_map.items():
                    per_tid_ms[tid].append(m_part)
            for tid in tids:
                u_sub = dict(u)
                u_sub["track_ids"] = [tid]
                u_sub["measures"] = per_tid_ms[tid]
                u_sub["_decondensed_from"] = uk
                track_items_raw.setdefault(tid, []).append((job, u_sub))

    # Build ordered atomic track list
    ordered_tids = [str(t["track_id"]) for t in tracks_list if t.get("track_id")]
    for tid in sorted(track_items_raw.keys()):
        if tid not in ordered_tids:
            ordered_tids.append(tid)

    part_specs_all: list[dict[str, Any]] = []
    padded_rest_bars_total = 0
    duplicate_bars_resolved = 0
    ts_outliers_aligned = 0
    barlines_synced = 0
    ties_stitched_total = 0
    lyric_hyphens_stitched_total = 0
    midpiece_transposes_total = 0
    total_span_warnings = 0

    # Determine which tracks to include (skip completely absent tracks unless include_silent_tracks=True)
    active_tids = [tid for tid in ordered_tids if include_silent_tracks or tid in track_items_raw]

    # Expand non-grand 1-staff orchestral multi-staff tracks sharing the same track_id on the same system
    # (e.g. Horn 1&2 + Horn 3&4, Violins I divisi a2/a3, or single-page paired staves) into separate 1-staff
    # parts (P05_1, P05_2, ...) matching Step 4 pipeline.py so Step 5 NEVER overwrites or drops staves!
    expanded_tracks: list[tuple[str, str, dict[str, Any], list[tuple[Step4UnitJob, dict[str, Any]]]]] = []
    for tid in active_tids:
        t_info = tracks_by_id.get(tid) or {}
        base_name = str(t_info.get("name") or tid)
        raw_items = list(track_items_raw.get(tid) or [])
        if not raw_items:
            expanded_tracks.append((tid, base_name, t_info, []))
            continue
        raw_items.sort(key=lambda pair: (pair[0].page_no, pair[0].system_idx, pair[0].unit_idx))
        has_grand_t = any(j.is_grand or j.n_staves > 1 for j, _ in raw_items)
        by_sys_t: dict[tuple[int, int], list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
        for pair in raw_items:
            by_sys_t.setdefault((pair[0].page_no, pair[0].system_idx), []).append(pair)
        max_per_sys_t = max((len(v) for v in by_sys_t.values()), default=1)
        if max_per_sys_t > 1 and not has_grand_t:
            slots_t: dict[int, list[tuple[Step4UnitJob, dict[str, Any]]]] = {}
            for sk in sorted(by_sys_t.keys()):
                grp = sorted(by_sys_t[sk], key=lambda p: min((st.y0 for st in p[0].staves), default=0.0))
                for s_idx, pair in enumerate(grp):
                    slots_t.setdefault(s_idx, []).append(pair)
            for s_idx in sorted(slots_t.keys()):
                expanded_tracks.append((f"{tid}_{s_idx + 1}", f"{base_name} ({s_idx + 1})", t_info, slots_t[s_idx]))
        else:
            expanded_tracks.append((tid, base_name, t_info, raw_items))

    # Identify top part & first string part for score-wide tempo/rehearsal placement
    top_part_tid = expanded_tracks[0][0] if expanded_tracks else None
    top_string_tid = None
    for eff_tid, eff_name, eff_info, _ in expanded_tracks:
        if str(eff_info.get("family") or "").lower() == "strings" or _instrument_family(eff_name) == "strings":
            top_string_tid = eff_tid
            break

    for tid, part_name, t_info, items in expanded_tracks:

        if not items:
            # Entirely silent track (only when include_silent_tracks=True)
            is_unp = str(t_info.get("family") or "").lower() == "percussion" and "timpani" not in part_name.lower()
            n_staves = 1
            staff_lines = 1 if str(t_info.get("staff_type") or "").lower() == "1-line" else 5
            init_staves = [{"clef": "perc" if is_unp else "G2", "key_fifths": 0}]
            aligned_ms = []
            for gm in global_ms:
                rm = _make_rest_measure(gm, 1, consensus_ts.get(gm))
                if gm in unmeasured_q_by_gm:
                    rm["unmeasured"] = True
                    rm["unmeasured_quarters"] = str(unmeasured_q_by_gm[gm])
                aligned_ms.append(rm)
            padded_rest_bars_total += len(aligned_ms)
            canonical_inst = str(t_info.get("canonical_instrument") or "")
            label_zh = str(t_info.get("label_zh") or "")
        else:
            items.sort(key=lambda pair: (pair[0].page_no, pair[0].system_idx, pair[0].unit_idx))
            # Merge same-system multi-unit staves (e.g. 2-staff + 1-staff grand piano -> 3-staff)
            # For non-grand 1-staff orchestral divisi on the SAME atomic track_id, handle cleanly
            has_grand = any(j.is_grand or j.n_staves > 1 for j, _ in items)
            if has_grand:
                items, eff_s4a, n_staves = _merge_same_system_track_units(items, s4a_by_unit)
            else:
                eff_s4a = s4a_by_unit
                n_staves = max(pair[0].n_staves for pair in items)

            first_job = items[0][0]
            is_unp = first_job.is_unpitched
            staff_lines = 1 if str(first_job.staff_type or "").lower() == "1-line" else 5
            canonical_inst = first_job.canonical_instrument
            label_zh = first_job.label_zh

            init_staves, raw_ms = _inject_detected_clefs_into_measures(items, eff_s4a, trust_mode=trust_mode)
            if n_staves > len(init_staves):
                base_fifths = init_staves[0]["key_fifths"] if init_staves else 0
                for _ in range(len(init_staves) + 1, n_staves + 1):
                    init_staves.append({"clef": "F4", "key_fifths": base_fifths})

            # Deduplicate by global_m (if two units produced the same gm on one atomic track, keep the richer/exact one)
            ms_by_gm: dict[int, dict[str, Any]] = {}
            for m in raw_ms:
                gm = int(m.get("global_m") or 0)
                if gm <= 0:
                    continue
                if gm in ms_by_gm:
                    duplicate_bars_resolved += 1
                    old_m = ms_by_gm[gm]
                    old_n = sum(1 for v in (old_m.get("voices") or []) for e in (v.get("events") or []) if str(e.get("kind") or "note").lower() == "note")
                    new_n = sum(1 for v in (m.get("voices") or []) for e in (v.get("events") or []) if str(e.get("kind") or "note").lower() == "note")
                    old_err = int((old_m.get("verification") or {}).get("hard_errors") or 0)
                    new_err = int((m.get("verification") or {}).get("hard_errors") or 0)
                    if (new_err < old_err) or (new_err == old_err and new_n > old_n):
                        ms_by_gm[gm] = m
                else:
                    ms_by_gm[gm] = m

            # Align strictly to global_ms [1..M_total], padding EVERY missing gm in place!
            aligned_ms: list[dict[str, Any]] = []
            for gm in global_ms:
                c_ts = consensus_ts.get(gm)
                if gm in ms_by_gm:
                    m_cur = copy.deepcopy(ms_by_gm[gm])
                    # Pad any missing extra staves on multi-staff tracks
                    if n_staves > 1:
                        used_st = {int(v.get("default_staff") or 1) for v in (m_cur.get("voices") or [])}
                        for st_num in range(1, n_staves + 1):
                            if st_num not in used_st:
                                m_cur.setdefault("voices", []).append({
                                    "voice": (st_num - 1) * 4 + 1,
                                    "default_staff": st_num,
                                    "events": [{"kind": "measure_rest", "staff": st_num}],
                                })
                    # Reconcile time_sig with global consensus if blank or if voice beats match consensus!
                    m_ts = str(m_cur.get("time_sig") or "").strip()
                    p_m_ts = parse_time_sig(m_ts) if m_ts else None
                    norm_m_ts = f"{p_m_ts[0]}/{p_m_ts[1]}" if p_m_ts else ""
                    if c_ts and norm_m_ts != c_ts:
                        p_c = parse_time_sig(c_ts)
                        if not norm_m_ts or _is_measure_all_rest(m_cur):
                            m_cur["time_sig"] = c_ts
                            ts_outliers_aligned += 1
                        elif p_c is not None:
                            # Only override an explicit disagreeing meter if voice beats match consensus better
                            v_qs = [
                                sum((event_quarters(e) for e in (v.get("events") or [])), Fraction(0, 1))
                                for v in (m_cur.get("voices") or [])
                                if not (len(v.get("events") or []) == 1 and str(v["events"][0].get("kind") or "").lower() == "measure_rest")
                            ]
                            if v_qs and all(abs(float(vq - p_c[2])) <= 1e-3 for vq in v_qs):
                                m_cur["time_sig"] = c_ts
                                ts_outliers_aligned += 1
                else:
                    m_cur = _make_rest_measure(gm, n_staves, c_ts)
                    padded_rest_bars_total += 1

                # Keep tacet / all-rest / padded-rest bars vertically synchronized on unmeasured merged bars
                if gm in unmeasured_q_by_gm:
                    uq = unmeasured_q_by_gm[gm]
                    if m_cur.get("_step5_padded_rest") or _is_measure_all_rest(m_cur):
                        m_cur["unmeasured"] = True
                        m_cur["unmeasured_quarters"] = str(uq)
                        for v in m_cur.get("voices") or []:
                            evs = v.get("events") or []
                            vq = sum((event_quarters(e) for e in evs), Fraction(0, 1))
                            if vq != uq:
                                st_num = int(v.get("default_staff") or 1)
                                v["events"] = [{"kind": "measure_rest", "staff": st_num}]
                    elif m_cur.get("unmeasured"):
                        m_cur["unmeasured_quarters"] = str(uq)

                # Broadcast structural barlines
                if gm in skeleton["left_barline_by_gm"] and not m_cur.get("left_barline"):
                    m_cur["left_barline"] = copy.deepcopy(skeleton["left_barline_by_gm"][gm])
                    barlines_synced += 1
                if gm in skeleton["right_barline_by_gm"] and (not m_cur.get("right_barline") or m_cur.get("right_barline") == "regular"):
                    m_cur["right_barline"] = copy.deepcopy(skeleton["right_barline_by_gm"][gm])
                    barlines_synced += 1

                # Strip duplicated global tempos/rehearsals from non-anchor parts; place cleanly on top & top-string parts
                non_global_hds = [hd for hd in (m_cur.get("header_directions") or []) if not _is_global_header_dir(hd)]
                if tid in (top_part_tid, top_string_tid) and gm in skeleton["global_dirs_by_gm"]:
                    m_cur["header_directions"] = copy.deepcopy(skeleton["global_dirs_by_gm"][gm]) + non_global_hds
                else:
                    m_cur["header_directions"] = non_global_hds

                aligned_ms.append(m_cur)

        # Phase 5.3: Cross-page & cross-system continuity stitching + full-track span balancing + mid-piece transpose
        stitch_st = _stitch_cross_boundary_continuity(aligned_ms, sys_end_gms | page_end_gms)
        ties_stitched_total += stitch_st["ties_stitched"]
        lyric_hyphens_stitched_total += stitch_st["lyric_hyphens_stitched"]

        span_ws = verify_and_balance_track_spans(aligned_ms)
        w_fixed = _balance_track_wedges_exact(aligned_ms)
        total_span_warnings += len(span_ws) + w_fixed

        trans_segs = list(t_info.get("transposition_segments") or [])
        init_tr, mid_tr_cnt = _apply_midpiece_transpositions(aligned_ms, trans_segs, gm_to_page_sys)
        midpiece_transposes_total += mid_tr_cnt

        track_family = str(t_info.get("family") or "").strip().lower()
        midi_prog, inst_sound = lookup_instrument_timbre(
            part_name,
            canonical=canonical_inst,
            label_zh=label_zh,
            family=track_family,
            is_unpitched=is_unp,
        )

        spec = {
            "part_id": tid,
            "part_name": part_name,
            "metadata": {
                "title": str(meta2.get("title") or "").strip(),
                "composer": meta2.get("composer_visible") or "",
                "part_name": part_name,
                "midi_program": midi_prog,
                "instrument_sound": inst_sound,
            },
            "n_staves": n_staves,
            "is_unpitched": is_unp,
            "staff_lines": staff_lines,
            "staves": init_staves,
            "transpose": init_tr,
            "disable_2x_bar_split": True,
            "contemporary_extension": enable_contemporary_extension,
            "measures": aligned_ms,
        }
        part_specs_all.append(spec)

    # Phase 5.3b: Score-wide deterministic k*bar_q split & adjacent underfull bar merge (synchronized across all parts)
    step3_layout_doc = load_json_if_exists(rd / "step3_page_layout.json")
    step3_layout_doc, bar_norm_summary, global_ms = _normalize_global_measure_structure(
        part_specs_all,
        step3_layout_doc,
        sys_end_gms,
        skeleton,
    )

    # Phase 5.4: Compile Full Score, Concert C-Score, Individual Parts + ZIP
    from app.i18n import export_filename_tags, sanitize_filename_part

    export_stem = _resolve_export_stem(step2, rd)
    _ftags = export_filename_tags()
    status_tag = sanitize_filename_part(
        _ftags["playback_normalized"] if normalize_playback_terms else _ftags["original_text"]
    )

    # Clean stale top-level exports in step5_dir so switching status tags never leaves conflicting old files
    for old_top in list(step5_dir.glob("*.musicxml")) + list(step5_dir.glob("*.zip")):
        old_top.unlink(missing_ok=True)

    full_meta = {
        "title": str(meta2.get("title") or "").strip(),
        "composer": meta2.get("composer_visible") or "",
        "contemporary_extension": enable_contemporary_extension,
    }
    has_any_transposing = any(
        isinstance(sp.get("transpose"), dict)
        and (
            int(sp["transpose"].get("chromatic") or 0) != 0
            or int(sp["transpose"].get("octave_change") or 0) != 0
        )
        for sp in part_specs_all
    )
    score_kind_tag = sanitize_filename_part(
        _ftags["transposing_score"] if has_any_transposing else _ftags["full_score"]
    )
    # Build zero-token source-faithful MusicXML 4.0 layout plan from Step 3 local geometry (Full Scores only)
    full_layout_plan = build_source_layout_plan(step3_layout_doc, part_specs_all)

    from app.paths import fs_path

    full_xml_path = step5_dir / f"{export_stem}_{score_kind_tag}_{status_tag}.musicxml"
    if len(part_specs_all) == 1:
        full_xml, full_report = build_musicxml(
            part_specs_all[0],
            normalize_playback_terms=normalize_playback_terms,
            layout_plan=full_layout_plan,
        )
    else:
        full_xml, full_report = build_multipart_musicxml(
            full_meta,
            part_specs_all,
            normalize_playback_terms=normalize_playback_terms,
            layout_plan=full_layout_plan,
        )
    fs_path(full_xml_path).write_text(full_xml, encoding="utf-8")

    concert_xml_path: Path | None = None
    concert_report: dict[str, Any] | None = None
    if emit_concert_score and has_any_transposing:
        concert_specs = [_convert_part_spec_to_concert_pitch(sp) for sp in part_specs_all]
        c_title = f"{full_meta['title']} (Concert Pitch)" if full_meta["title"] else ""
        c_meta = {**full_meta, "title": c_title}
        if len(concert_specs) == 1:
            c_xml, concert_report = build_musicxml(
                concert_specs[0],
                normalize_playback_terms=normalize_playback_terms,
                layout_plan=full_layout_plan,
            )
        else:
            c_xml, concert_report = build_multipart_musicxml(
                c_meta,
                concert_specs,
                normalize_playback_terms=normalize_playback_terms,
                layout_plan=full_layout_plan,
            )
        concert_tag = sanitize_filename_part(_ftags["concert_score"])
        concert_xml_path = step5_dir / f"{export_stem}_{concert_tag}_{status_tag}.musicxml"
        fs_path(concert_xml_path).write_text(c_xml, encoding="utf-8")

    # Individual parts + ZIP bundle
    part_files: list[dict[str, Any]] = []
    parts_zip_path: Path | None = None
    # Clear old parts dir
    for old_f in fs_path(parts_dir).glob("*.musicxml"):
        fs_path(old_f).unlink(missing_ok=True)
    for sp in part_specs_all:
        sp_part = sp
        if sp["part_id"] not in (top_part_tid, top_string_tid) and skeleton["global_dirs_by_gm"]:
            sp_part = dict(sp)
            part_ms = []
            for m in sp.get("measures") or []:
                gm = int(m.get("global_m") or 0)
                if gm in skeleton["global_dirs_by_gm"]:
                    mc = dict(m)
                    mc["header_directions"] = copy.deepcopy(skeleton["global_dirs_by_gm"][gm]) + list(m.get("header_directions") or [])
                    part_ms.append(mc)
                else:
                    part_ms.append(m)
            sp_part["measures"] = part_ms
        p_xml, p_rep = build_musicxml(sp_part, normalize_playback_terms=normalize_playback_terms)
        fname = f"{export_stem}_{sp['part_id']}_{_safe_filename(sp['part_name'])}.musicxml"
        fp = parts_dir / fname
        fs_path(fp).write_text(p_xml, encoding="utf-8")
        part_files.append({
            "part_id": sp["part_id"],
            "part_name": sp["part_name"],
            "file": fname,
            "size_kb": round(fs_path(fp).stat().st_size / 1024.0, 1),
            "measures_total": p_rep["measures_total"],
            "measures_beat_exact": p_rep["measures_beat_exact"],
            "dtd_order_violations": p_rep["dtd_order_violations"],
        })

    if emit_parts_zip and len(part_files) > 1:
        parts_tag = sanitize_filename_part(_ftags["all_parts"])
        parts_zip_path = step5_dir / f"{export_stem}_{parts_tag}_{status_tag}.zip"
        with zipfile.ZipFile(fs_path(parts_zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for pf in part_files:
                zf.write(fs_path(parts_dir / pf["file"]), arcname=pf["file"])

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "schema_version": "step5_report_v1",
        "export_stem": export_stem,
        "elapsed_sec": elapsed,
        "global_measures_span": [global_ms[0], global_ms[-1]],
        "global_measures_total": len(global_ms),
        "parts_total": len(part_specs_all),
        "decondensed_units": decondensed_units_count,
        "decondensed_measures": decondensed_measures_count,
        "padded_rest_bars": padded_rest_bars_total,
        "duplicate_bars_resolved": duplicate_bars_resolved,
        "ts_disagreement_bars": skeleton["ts_disagreement_bars"],
        "ts_outliers_aligned": ts_outliers_aligned,
        "barlines_synced": barlines_synced,
        "global_dirs_dedup_removed": skeleton["global_dirs_dedup_removed"],
        "ties_stitched": ties_stitched_total,
        "lyric_hyphens_stitched": lyric_hyphens_stitched_total,
        "midpiece_transposes_injected": midpiece_transposes_total,
        "span_adjustments": total_span_warnings,
        "bar_structure_normalized": bar_norm_summary,
        "normalize_playback_terms": bool(normalize_playback_terms),
        "playback_terms_normalized": int(full_report.get("playback_terms_normalized") or 0),
        "playback_term_log": list(full_report.get("playback_term_log") or []),
        "full_score": {
            "file": full_xml_path.name,
            "path": str(full_xml_path),
            "size_kb": round(full_xml_path.stat().st_size / 1024.0, 1),
            "status": full_report["status"],
            "measures_total": full_report["measures_total"],
            "measures_beat_exact": full_report["measures_beat_exact"],
            "residual_beat_error_measures": int(full_report.get("residual_beat_error_measures") or 0),
            "residual_beat_errors": list(full_report.get("residual_beat_errors") or []),
            "notes_and_rests": full_report["notes_and_rests"],
            "slurs_start_stop": full_report["slurs_start_stop"],
            "wedges_start_stop": full_report["wedges_start_stop"],
            "dtd_order_violations": full_report["dtd_order_violations"],
        },
        "concert_score": (
            {
                "file": concert_xml_path.name,
                "path": str(concert_xml_path),
                "size_kb": round(concert_xml_path.stat().st_size / 1024.0, 1),
                "status": concert_report["status"],
                "dtd_order_violations": concert_report["dtd_order_violations"],
            }
            if concert_xml_path and concert_report
            else None
        ),
        "parts_zip": (
            {
                "file": parts_zip_path.name,
                "path": str(parts_zip_path),
                "size_kb": round(parts_zip_path.stat().st_size / 1024.0, 1),
                "count": len(part_files),
            }
            if parts_zip_path
            else None
        ),
        "parts": part_files,
    }
    atomic_write_json(step5_dir / "step5_report.json", report)
    return report
