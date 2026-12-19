"""MusicXML 4.0 compiler for Step 4 OMR structured measure specs.

Supports:
- Multi-measure single-part scores (and multi-part future expansion)
- 1 to 4 staves per part (<staves>, per-staff <clef number="k">, cross-staff <staff>)
- Chords (<chord/>), multi-voice with exact automatic <backup/> / <forward/>
- Dynamic bar-start & mid-measure clef/key/time changes
- Unpitched 1-line percussion (<unpitched>, <staff-lines>1</staff-lines>, percussion clef)
- Grace notes, tuplets (<time-modification> + <tuplet>), beams, ties, numbered slurs
- Articulations, technical marks (bowings/fingering/harmonic), ornaments, fermatas, tremolo, glissando, arpeggiate
- Dynamics (DTD-whitelisted), wedges, words, metronome, pedal, octave-shift (8va/8vb), rehearsal marks, lyrics
- Unmeasured / cadenza measures via hidden time signature
- Built-in deterministic MusicXML self-validation report
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from fractions import Fraction
from typing import Any
from xml.dom import minidom

from app.step4_omr.schema import (
    CLEF_DEFAULTS,
    GM_DRUM_KIT_MAP,
    GM_DRUM_SOUND_MAP,
    TYPE_TO_QUARTERS,
    default_tab_tuning,
    event_quarters,
    parse_clef_code,
    parse_pitch,
    parse_time_sig,
    parse_time_sig_spec,
    parse_tremolo,
    pitch_to_midi,
    resolve_drum_piece,
    tab_string_fret_to_midi,
)

VALID_DYNAMICS = {
    "p", "pp", "ppp", "pppp", "ppppp", "pppppp",
    "f", "ff", "fff", "ffff", "fffff", "ffffff",
    "mp", "mf", "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz", "n", "pf", "sfzp",
}

VALID_ARTICULATIONS = {
    "accent", "strong-accent", "staccato", "tenuto", "detached-legato",
    "staccatissimo", "spiccato", "scoop", "plop", "doit", "falloff",
    "breath-mark", "caesura", "stress", "unstress", "soft-accent",
}

VALID_TECHNICAL = {
    "up-bow", "down-bow", "harmonic", "open-string", "thumb-position",
    "stopped", "snap-pizzicato", "double-tongue", "triple-tongue",
    "heel", "toe", "fingering", "string", "fret", "pluck",
    "hammer-on", "pull-off", "tap", "open", "bend",
}

CONTEMPORARY_EXTRA_TECHNICAL = {
    "fingernails", "golpe", "barre", "brass-bend", "flip", "smear",
    "half-muted", "harmon-mute", "hole", "arrow", "handbell", "other-technical",
}

VALID_ORNAMENTS = {
    "trill-mark", "turn", "delayed-turn", "inverted-turn",
    "mordent", "inverted-mordent", "schleifer",
}

CONTEMPORARY_EXTRA_ORNAMENTS = {
    "delayed-inverted-turn", "vertical-turn", "inverted-vertical-turn",
    "shake", "haydn", "other-ornament",
}

VALID_PLAY_MUTES = {
    "on", "off", "straight", "cup", "harmon-no-stem", "harmon-stem",
    "bucket", "plunger", "hat", "solotone", "practice", "stop-mute",
    "stop-hand", "echo", "palm",
}

VALID_ACCIDENTALS = {
    "sharp", "natural", "flat", "double-sharp", "sharp-sharp", "flat-flat",
    "natural-sharp", "natural-flat", "quarter-flat", "quarter-sharp",
    "three-quarters-flat", "three-quarters-sharp",
}

# Full W3C MusicXML 4.0 41-value accidental-value enum (12 common + 29 contemporary microtone/extended values)
CONTEMPORARY_EXTRA_ACCIDENTALS = {
    "sharp-down", "sharp-up", "natural-down", "natural-up",
    "flat-down", "flat-up", "double-sharp-down", "double-sharp-up",
    "flat-flat-down", "flat-flat-up", "arrow-down", "arrow-up",
    "triple-sharp", "triple-flat",
    "slash-quarter-sharp", "slash-sharp", "slash-flat", "double-slash-flat",
    "sharp-1", "sharp-2", "sharp-3", "sharp-5",
    "flat-1", "flat-2", "flat-3", "flat-4",
    "sori", "koron", "other",
}

ALL_MUSICXML4_ACCIDENTALS = VALID_ACCIDENTALS | CONTEMPORARY_EXTRA_ACCIDENTALS

ACCIDENTAL_ALIASES = {
    "#": "sharp",
    "b": "flat",
    "n": "natural",
    "nat": "natural",
    "##": "double-sharp",
    "x": "double-sharp",
    "bb": "flat-flat",
    "double-flat": "flat-flat",
    "###": "triple-sharp",
    "bbb": "triple-flat",
}

VALID_BAR_STYLES = {
    "regular", "dotted", "dashed", "heavy", "light-light",
    "light-heavy", "heavy-light", "heavy-heavy", "tick", "short", "none",
}

BEAM_LEVEL_BY_TYPE: dict[str, int] = {
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
    "64th": 4,
    "128th": 5,
    "256th": 6,
    "512th": 7,
    "1024th": 8,
}

VALID_ENCLOSURES = {
    "rectangle", "square", "oval", "circle", "bracket", "inverted-bracket",
    "triangle", "diamond", "pentagon", "hexagon", "heptagon", "octagon",
    "nonagon", "decagon", "none",
}

VALID_LINE_TYPES = {"solid", "dashed", "dotted", "wavy"}
VALID_STAFF_TYPES = {"ossia", "editorial", "cue", "alternate", "regular"}
VALID_SEMI_PITCHED = {"high", "medium-high", "medium", "medium-low", "low", "very-low"}


def _append_barline_el(measure_el: ET.Element, location: str, bl_cfg: Any) -> None:
    """Emit DTD-compliant <barline location='left|right'> with optional bar-style, ending, repeat."""
    if not bl_cfg:
        return
    if isinstance(bl_cfg, str):
        bs = bl_cfg.strip().lower()
        if not bs or bs == "regular":
            return
        if bs in ("repeat_backward", "repeat-backward"):
            bl_cfg = {"bar_style": "light-heavy", "repeat": "backward"}
        elif bs in ("repeat_forward", "repeat-forward"):
            bl_cfg = {"bar_style": "heavy-light", "repeat": "forward"}
        elif bs in VALID_BAR_STYLES:
            bl_cfg = {"bar_style": bs}
        else:
            return
    if not isinstance(bl_cfg, dict):
        return

    bs = str(bl_cfg.get("bar_style") or bl_cfg.get("style") or "").strip().lower()
    rep = str(bl_cfg.get("repeat") or "").strip().lower()
    ending = bl_cfg.get("ending")

    if rep == "backward" and (not bs or bs == "regular"):
        bs = "light-heavy"
    elif rep == "forward" and (not bs or bs == "regular"):
        bs = "heavy-light"

    has_bs = bs in VALID_BAR_STYLES and bs != "regular"
    has_rep = rep in ("forward", "backward")
    has_end = isinstance(ending, dict) and str(ending.get("type") or "").lower() in ("start", "stop", "discontinue")
    wavy = bl_cfg.get("wavy_line") or bl_cfg.get("wavy-line")
    has_wavy = (isinstance(wavy, dict) and str(wavy.get("type") or "").lower() in ("start", "stop", "continue")) or (
        isinstance(wavy, str) and wavy.strip().lower() in ("start", "stop", "continue")
    )
    has_segno = bool(bl_cfg.get("segno"))
    has_coda = bool(bl_cfg.get("coda"))
    ferm = bl_cfg.get("fermata")
    has_ferm = bool(ferm)
    if not (has_bs or has_rep or has_end or has_wavy or has_segno or has_coda or has_ferm):
        return

    # Strict MusicXML 4.0 <barline> DTD order: bar-style, footnote, level, wavy-line, segno, coda, fermata, ending, repeat
    bl_el = ET.SubElement(measure_el, "barline", {"location": location})
    if has_bs:
        ET.SubElement(bl_el, "bar-style").text = bs
    if has_wavy:
        if isinstance(wavy, dict):
            w_attrs = {"type": str(wavy["type"]).strip().lower(), "number": str(wavy.get("number", 1))}
        else:
            w_attrs = {"type": str(wavy).strip().lower(), "number": "1"}
        ET.SubElement(bl_el, "wavy-line", w_attrs)
    if has_segno:
        ET.SubElement(bl_el, "segno")
    if has_coda:
        ET.SubElement(bl_el, "coda")
    if has_ferm:
        f_type = "upright"
        f_shape = ""
        if isinstance(ferm, dict):
            ft = str(ferm.get("type") or "upright").strip().lower()
            if ft in ("upright", "inverted"):
                f_type = ft
            f_shape = str(ferm.get("shape") or ferm.get("value") or "").strip().lower()
        elif isinstance(ferm, str):
            f_shape = ferm.strip().lower()
        f_el = ET.SubElement(bl_el, "fermata", {"type": f_type})
        if f_shape in VALID_FERMATA_SHAPES:
            f_el.text = f_shape
    if has_end:
        e_attrs = {
            "number": str(ending.get("number") or "1"),
            "type": str(ending["type"]).lower(),
        }
        e_el = ET.SubElement(bl_el, "ending", e_attrs)
        if ending.get("text"):
            e_el.text = str(ending["text"])
    if has_rep:
        r_attrs = {"direction": rep}
        if bl_cfg.get("times"):
            r_attrs["times"] = str(bl_cfg["times"])
        ET.SubElement(bl_el, "repeat", r_attrs)


def _beat_group_unit_for_meter(ts_parsed: tuple[int, int, Fraction] | None, has_sub_eighth: bool) -> Fraction:
    """Return standard metric beat-grouping unit in quarter notes (音值组合法)."""
    if ts_parsed is None:
        return Fraction(1, 1)
    beats, bt, bar_q = ts_parsed
    # Compound meters: 6/8, 9/8, 12/8 -> dotted quarter (3 eighths = 3/2 quarters)
    if bt == 8 and beats in (6, 9, 12):
        return Fraction(3, 2)
    if bt == 8 and beats == 3:
        return Fraction(3, 2)
    # Cut time (2/2): half-note groups for pure eighths, quarter-note groups for 16th+
    if bt == 2 and beats == 2:
        return Fraction(1, 1) if has_sub_eighth else Fraction(2, 1)
    # Simple meters (2/4, 3/4, 4/4, 5/4, etc.): every quarter-note beat
    if bt == 4:
        return Fraction(1, 1)
    # Fallback: single beat = 4/bt quarters
    return Fraction(4, bt)


def _diatonic_dist_from_midline(pitch_str: str, clef_code: str = "G2") -> int:
    """Signed diatonic steps above middle line (positive = above midline -> stem down)."""
    from app.step4_omr.schema import CLEF_MIDLINE_DIATONIC, DIATONIC_STEPS
    try:
        step, _, octv = parse_pitch(pitch_str)
    except ValueError:
        return 0
    d = octv * 7 + DIATONIC_STEPS.index(step)
    mid = CLEF_MIDLINE_DIATONIC.get(clef_code, CLEF_MIDLINE_DIATONIC["G2"])
    return d - mid


def _apply_beam_levels_to_group(evs: list[dict[str, Any]], grp: list[int], *, unify_stems: bool, clef_code: str) -> None:
    """Assign exact MusicXML beam levels 1..L to a single beam group and optionally unify stem direction."""
    if len(grp) < 2:
        for idx in grp:
            evs[idx].pop("beams", None)
        return

    lvls = [BEAM_LEVEL_BY_TYPE.get(str(evs[idx].get("type") or "eighth").lower(), 1) for idx in grp]
    max_g_lvl = max(lvls)
    n = len(grp)
    new_bmaps: list[dict[str, str]] = [{} for _ in range(n)]
    for lvl in range(1, max_g_lvl + 1):
        for k in range(n):
            if lvls[k] < lvl:
                continue
            has_prev = k > 0 and lvls[k - 1] >= lvl
            has_next = k < n - 1 and lvls[k + 1] >= lvl
            if has_prev and has_next:
                new_bmaps[k][str(lvl)] = "continue"
            elif has_next:
                new_bmaps[k][str(lvl)] = "begin"
            elif has_prev:
                new_bmaps[k][str(lvl)] = "end"
            else:
                new_bmaps[k][str(lvl)] = "forward hook" if k == 0 else "backward hook"
    for k, idx in enumerate(grp):
        evs[idx]["beams"] = new_bmaps[k]

    if unify_stems:
        stems_present = [str(evs[idx].get("stem") or "").lower() for idx in grp if evs[idx].get("stem") in ("up", "down")]
        if len(set(stems_present)) > 1:
            # Resolve mixed stems inside one beam group by furthest note from staff midline
            dists = [
                _diatonic_dist_from_midline(str(evs[idx].get("pitch") or "B4"), clef_code)
                for idx in grp
                if evs[idx].get("pitch")
            ]
            if dists:
                furthest = max(dists, key=lambda d: abs(d))
                chosen_stem = "down" if furthest >= 0 else "up"
            else:
                chosen_stem = "up" if stems_present.count("up") >= stems_present.count("down") else "down"
            for idx in grp:
                evs[idx]["stem"] = chosen_stem


def _beam_grace_runs_and_mark_after_grace(evs: list[dict[str, Any]], clef_code: str = "G2") -> None:
    """Beam contiguous multi-note grace runs (>=2 beamable grace notes) and tag measure-end
    trailing grace runs (no following real note in this voice) as after-grace (steal-time-previous)."""
    last_real_idx = -1
    for i, ev in enumerate(evs):
        if not ev.get("grace"):
            last_real_idx = i

    grace_run: list[int] = []

    def _flush_grace() -> None:
        nonlocal grace_run
        if len(grace_run) >= 2:
            staves_g = {int(evs[idx].get("staff") or 1) for idx in grace_run}
            _apply_beam_levels_to_group(
                evs,
                grace_run,
                unify_stems=(len(staves_g) <= 1),
                clef_code=clef_code,
            )
        else:
            for idx in grace_run:
                evs[idx].pop("beams", None)
        grace_run = []

    for i, ev in enumerate(evs):
        if ev.get("grace"):
            if i > last_real_idx and last_real_idx >= 0:
                ev["after_grace"] = True
            if ev.get("chord"):
                ev.pop("beams", None)
                continue
            ntype = str(ev.get("type") or "eighth").lower()
            if BEAM_LEVEL_BY_TYPE.get(ntype, 0) > 0:
                grace_run.append(i)
            else:
                _flush_grace()
        else:
            _flush_grace()
    _flush_grace()


def _additive_group_index(onset_q: Fraction, groups_q: list[Fraction]) -> int:
    """Return 0-based additive/compound meter beat-group index for `onset_q` (e.g. 4+4+3/16)."""
    acc = Fraction(0, 1)
    for idx, gq in enumerate(groups_q):
        acc += gq
        if onset_q < acc - Fraction(1, 1024):
            return idx
    return max(0, len(groups_q) - 1)


def _sanitize_voice_beams_inplace(
    evs: list[dict[str, Any]],
    *,
    ts_parsed: tuple[int, int, Fraction] | None = None,
    ts_groups_q: list[Fraction] | None = None,
    unmeasured: bool = False,
    unify_stems: bool = True,
    clef_code: str = "G2",
) -> None:
    """Enforce textbook metric beat beaming (音值组合法) & legal MusicXML beam levels.
    - Vocal tracks (with lyrics), unmeasured bars, or cross-staff beamed voices keep VLM grouping (sanitized).
    - Standard measured instrumental voices are deterministically beamed by time-signature beat groups,
      breaking cleanly at rests, >=quarter notes, tuplet boundaries, and beat boundaries."""
    _beam_grace_runs_and_mark_after_grace(evs, clef_code=clef_code)
    has_lyrics = any(bool(ev.get("lyrics")) for ev in evs)
    # Detect cross-staff consecutive beamable notes inside this voice
    beamable_staves = {
        int(ev.get("staff") or 1)
        for ev in evs
        if not ev.get("grace") and not ev.get("chord")
        and str(ev.get("kind") or "note").lower() == "note"
        and BEAM_LEVEL_BY_TYPE.get(str(ev.get("type") or "quarter").lower(), 0) > 0
    }
    is_cross_staff_voice = len(beamable_staves) > 1

    has_explicit_beams = any(
        isinstance(ev.get("beams"), (dict, list)) and bool(ev.get("beams"))
        for ev in evs
        if not ev.get("grace") and not ev.get("chord")
    )

    locked_by_vlm: set[int] = set()
    if has_lyrics or ((unmeasured or is_cross_staff_voice) and has_explicit_beams):
        # Preserve VLM explicit beam groups while enforcing strict legality (no cross-rest beams, valid levels 1..L).
        # For vocal tracks (has_lyrics), standalone flags are syllabic and stay un-beamed; for instrumental
        # cross-staff/unmeasured voices where the VLM only beamed a cross-staff passage (e.g. Ravel m.35/m.37),
        # lock the explicit VLM groups and fall through to auto-beam any remaining un-beamed metric/tuplet runs!
        groups: list[list[int]] = []
        cur_group: list[int] = []

        def _flush() -> None:
            nonlocal cur_group
            if len(cur_group) >= 2:
                groups.append(cur_group)
            else:
                for idx in cur_group:
                    evs[idx].pop("beams", None)
            cur_group = []

        for i, ev in enumerate(evs):
            if ev.get("chord"):
                ev.pop("beams", None)
                continue
            if ev.get("grace"):
                continue
            kind = str(ev.get("kind") or "note").lower()
            ntype = str(ev.get("type") or "quarter").lower()
            max_lvl = BEAM_LEVEL_BY_TYPE.get(ntype, 0)
            if kind != "note" or max_lvl == 0:
                ev.pop("beams", None)
                _flush()
                continue

            braw = ev.get("beams")
            if isinstance(braw, dict):
                b1 = str(braw.get("1") or braw.get(1) or "").strip().lower()
                if b1 == "begin":
                    _flush()
                    cur_group = [i]
                elif b1 in ("continue", "end"):
                    if cur_group:
                        cur_group.append(i)
                        if b1 == "end":
                            _flush()
                    else:
                        ev.pop("beams", None)
                else:
                    _flush()
                    ev.pop("beams", None)
            elif isinstance(braw, list) and len(braw) > 0:
                cur_group.append(i)
            else:
                _flush()
                ev.pop("beams", None)
        _flush()
        for grp in groups:
            st_in_g = {int(evs[idx].get("staff") or 1) for idx in grp}
            _apply_beam_levels_to_group(evs, grp, unify_stems=(unify_stems and len(st_in_g) <= 1), clef_code=clef_code)
            locked_by_vlm.update(grp)
        if has_lyrics:
            return

    # Cross-staff alternating voice without explicit VLM beams (e.g. Ravel cadenza waterfalls):
    # Automatically group each alternating staff cycle (e.g. S2 chord -> S1 4 notes) under one clean cross-staff beam
    # and orient upper-staff stems down / lower-staff stems up so the beam sits cleanly in the middle corridor!
    if is_cross_staff_voice and not has_explicit_beams:
        groups = []
        cur_group = []
        grp_start_st: int | None = None
        grp_crossed = False

        def _flush_cs() -> None:
            nonlocal cur_group, grp_start_st, grp_crossed
            if len(cur_group) >= 2:
                groups.append(cur_group)
            else:
                for idx in cur_group:
                    evs[idx].pop("beams", None)
            cur_group = []
            grp_start_st = None
            grp_crossed = False

        for i, ev in enumerate(evs):
            if ev.get("chord"):
                ev.pop("beams", None)
                continue
            if ev.get("grace"):
                continue
            kind = str(ev.get("kind") or "note").lower()
            ntype = str(ev.get("type") or "quarter").lower()
            max_lvl = BEAM_LEVEL_BY_TYPE.get(ntype, 0)
            _, ev_trem_type = parse_tremolo(ev)
            if kind != "note" or max_lvl == 0 or ev_trem_type in ("start", "stop"):
                ev.pop("beams", None)
                _flush_cs()
                continue
            ev_st = int(ev.get("staff") or 1)
            if cur_group:
                if (grp_crossed and ev_st == grp_start_st) or (not grp_crossed and len(cur_group) >= 8):
                    _flush_cs()
            if not cur_group:
                grp_start_st = ev_st
                grp_crossed = False
            elif ev_st != grp_start_st:
                grp_crossed = True
            cur_group.append(i)
        _flush_cs()
        for grp in groups:
            st_in_grp = {int(evs[idx].get("staff") or 1) for idx in grp}
            is_cs_grp = len(st_in_grp) >= 2
            _apply_beam_levels_to_group(evs, grp, unify_stems=(unify_stems and not is_cs_grp), clef_code=clef_code)
            if is_cs_grp:
                top_st, bot_st = min(st_in_grp), max(st_in_grp)
                for idx in grp:
                    ev_s = int(evs[idx].get("staff") or 1)
                    if not evs[idx].get("stem"):
                        evs[idx]["stem"] = "down" if ev_s == top_st else ("up" if ev_s == bot_st else "down")
                    # Also propagate stem direction onto chord tones immediately following idx
                    ch_j = idx + 1
                    while ch_j < len(evs) and evs[ch_j].get("chord"):
                        if not evs[ch_j].get("stem"):
                            evs[ch_j]["stem"] = evs[idx]["stem"]
                        ch_j += 1
        return

    # Standard Metric Beat Beaming (音值组合法)
    has_sub_eighth = any(
        BEAM_LEVEL_BY_TYPE.get(str(ev.get("type") or "").lower(), 0) >= 2
        for ev in evs
        if not ev.get("grace") and not ev.get("chord") and str(ev.get("kind") or "note").lower() == "note"
    )
    beat_unit = (Fraction(1, 2) if has_sub_eighth else Fraction(1, 1)) if unmeasured else _beat_group_unit_for_meter(ts_parsed, has_sub_eighth)

    groups = []
    cur_group = []
    cur_beat_idx: int | None = None
    in_tuplet_id: int | None = None
    onset_q = Fraction(0, 1)

    def _flush_metric() -> None:
        nonlocal cur_group, cur_beat_idx
        if len(cur_group) >= 2:
            groups.append(cur_group)
        else:
            for idx in cur_group:
                evs[idx].pop("beams", None)
        cur_group = []
        cur_beat_idx = None

    for i, ev in enumerate(evs):
        if ev.get("chord"):
            ev.pop("beams", None)
            continue
        if ev.get("grace"):
            # Grace notes are beamed separately by _beam_grace_runs_and_mark_after_grace
            continue

        kind = str(ev.get("kind") or "note").lower()
        ntype = str(ev.get("type") or "quarter").lower()
        max_lvl = BEAM_LEVEL_BY_TYPE.get(ntype, 0)
        dur_q = event_quarters(ev)
        if ts_groups_q and not unmeasured:
            ev_beat_idx = _additive_group_index(onset_q, ts_groups_q)
        else:
            ev_beat_idx = int(onset_q // beat_unit) if beat_unit > 0 else 0

        tup = ev.get("tuplet") if isinstance(ev.get("tuplet"), dict) else None
        tups_list = ev.get("tuplets") if isinstance(ev.get("tuplets"), list) else None
        if tups_list:
            outer_tup = next((t for t in tups_list if isinstance(t, dict)), None)
            tup = outer_tup or tup
        tup_act = str(tup.get("action") or "").lower() if tup else ""
        _, ev_trem_type = parse_tremolo(ev)

        if i in locked_by_vlm:
            _flush_metric()
            if tup_act == "stop":
                in_tuplet_id = None
            elif tup_act == "start":
                in_tuplet_id = int(tup.get("number") or 1)
            onset_q += dur_q
            continue

        if kind != "note" or max_lvl == 0 or ev_trem_type in ("start", "stop"):
            ev.pop("beams", None)
            _flush_metric()
            in_tuplet_id = None
            onset_q += dur_q
            continue

        # Break cleanly before a new tuplet starts
        if tup_act == "start":
            _flush_metric()
            in_tuplet_id = int(tup.get("number") or 1)

        # Break cleanly at beat boundary (unless inside an active tuplet that spans cleanly)
        if cur_group and cur_beat_idx is not None and ev_beat_idx != cur_beat_idx and in_tuplet_id is None:
            _flush_metric()

        if not cur_group:
            cur_beat_idx = ev_beat_idx
        cur_group.append(i)

        # Break cleanly after a tuplet stops
        if tup_act == "stop":
            _flush_metric()
            in_tuplet_id = None

        onset_q += dur_q

    _flush_metric()

    for grp in groups:
        st_in_g = {int(evs[idx].get("staff") or 1) for idx in grp}
        _apply_beam_levels_to_group(evs, grp, unify_stems=(unify_stems and len(st_in_g) <= 1), clef_code=clef_code)


def _auto_infer_tuplet_actions_inplace(evs: list[dict[str, Any]]) -> None:
    """When a contiguous run of notes/rests carries `tuplet: {"actual": A, "normal": N}` without
    explicit `action: "start"/"stop"`, partition the run into standard tuplet groups (each summing
    to `actual * base_unit` written duration) and stamp `action="start"` / `action="stop"`.
    Prevents metric beat beaming from slicing 6:4 sextuplets or 3:2 triplets across beat lines
    and ensures `<tuplet type="start/stop"/>` numerals/brackets always emit cleanly."""
    prim_idxs = [
        i for i, ev in enumerate(evs)
        if isinstance(ev, dict) and not ev.get("chord") and not ev.get("grace")
    ]
    if not prim_idxs:
        return

    def _written_q(ev: dict[str, Any]) -> Fraction:
        t_s = str(ev.get("type") or "quarter").strip().lower()
        base = TYPE_TO_QUARTERS.get(t_s, Fraction(1, 1))
        d_n = int(ev.get("dots") or 0)
        if d_n == 1:
            base *= Fraction(3, 2)
        elif d_n == 2:
            base *= Fraction(7, 4)
        return base

    def _tup_key(ev: dict[str, Any]) -> tuple[int, int] | None:
        tp = ev.get("tuplet")
        if not isinstance(tp, dict):
            return None
        try:
            a = int(tp.get("actual") or 0)
            n = int(tp.get("normal") or 0)
        except (TypeError, ValueError):
            return None
        return (a, n) if (a >= 2 and n >= 1 and a != n) else None

    pos = 0
    while pos < len(prim_idxs):
        k0 = _tup_key(evs[prim_idxs[pos]])
        if k0 is None:
            pos += 1
            continue
        end = pos + 1
        while end < len(prim_idxs) and _tup_key(evs[prim_idxs[end]]) == k0:
            end += 1
        run = prim_idxs[pos:end]
        pos = end

        # Respect explicit author/VLM start/stop boundaries if already present
        if any(
            str((evs[idx].get("tuplet") or {}).get("action") or "").strip().lower() in ("start", "stop")
            for idx in run
        ):
            continue

        actual_n, _normal_n = k0
        nt_raw = str((evs[run[0]].get("tuplet") or {}).get("normal_type") or "").strip().lower()
        if nt_raw and nt_raw in TYPE_TO_QUARTERS:
            base_unit = TYPE_TO_QUARTERS[nt_raw]
        else:
            base_unit = min(_written_q(evs[idx]) for idx in run)
        target_written = base_unit * actual_n
        if target_written <= 0:
            continue

        grp_start = 0
        acc_w = Fraction(0, 1)
        for r_i, ev_idx in enumerate(run):
            acc_w += _written_q(evs[ev_idx])
            if acc_w >= target_written - Fraction(1, 1024) or r_i == len(run) - 1:
                if r_i > grp_start:
                    s_ev = evs[run[grp_start]]
                    e_ev = evs[run[r_i]]
                    s_ev["tuplet"] = dict(s_ev["tuplet"])
                    e_ev["tuplet"] = dict(e_ev["tuplet"])
                    s_ev["tuplet"]["action"] = "start"
                    s_ev["tuplet"].setdefault("number", 1)
                    e_ev["tuplet"]["action"] = "stop"
                    e_ev["tuplet"].setdefault("number", 1)
                grp_start = r_i + 1
                acc_w = Fraction(0, 1)


def sanitize_measures_ties_and_beams(
    measures: list[dict[str, Any]],
    *,
    init_clefs: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Strip physically impossible ties (across rests or different pitches) and normalize all beams by meter."""
    active_ts_parsed: tuple[int, int, Fraction] | None = None
    active_ts_groups_q: list[Fraction] | None = None
    cur_clefs = dict(init_clefs or {1: "G2"})

    for m in measures:
        ts_s = m.get("time_sig") or m.get("time_signature")
        if ts_s:
            ts_sp = parse_time_sig_spec(ts_s)
            if ts_sp is not None and not ts_sp.get("senza_misura"):
                active_ts_parsed = (int(ts_sp["total_beats"]), int(ts_sp["beat_type"]), ts_sp["quarters_per_bar"])
                active_ts_groups_q = ts_sp.get("groups_q")
            elif ts_sp is not None and ts_sp.get("senza_misura"):
                active_ts_parsed = None
                active_ts_groups_q = None
        for ac in m.get("attributes_changes") or []:
            if isinstance(ac, dict) and ac.get("clef"):
                cur_clefs[int(ac.get("staff") or 1)] = str(ac["clef"])

        unmeasured = bool(m.get("unmeasured"))
        voices_m = _iter_measure_voices(m)
        # Count voices per staff in this measure to know whether stem unification is safe
        voices_by_staff_m: dict[int, list[dict[str, Any]]] = {}
        for v in voices_m:
            st_k = int(v.get("default_staff") or 1)
            voices_by_staff_m.setdefault(st_k, []).append(v)
        voices_per_staff: dict[int, int] = {st_k: len(vlist) for st_k, vlist in voices_by_staff_m.items()}

        # On multi-voice single staves (e.g. piano RH v1 melody + v2 32nds, or LH v5 chords + v6 bass),
        # assign default explicit stem direction ("up" for upper voice, "down" for lower voice) whenever
        # omitted so engraving engines never collide or flip stems awkwardly.
        for st_k, vlist in voices_by_staff_m.items():
            if len(vlist) >= 2:
                vlist_sorted = sorted(vlist, key=lambda vv: int(vv.get("voice") or 1))
                for v_pos, v_obj in enumerate(vlist_sorted):
                    def_stem = "up" if v_pos == 0 else "down"
                    for ev_s in (v_obj.get("events") or []):
                        if isinstance(ev_s, dict) and str(ev_s.get("kind") or "note").lower() == "note" and not ev_s.get("grace"):
                            if str(ev_s.get("type") or "").lower() != "whole" and not ev_s.get("stem"):
                                ev_s["stem"] = def_stem

        for v in voices_m:
            evs = v.get("events")
            st_k = int(v.get("default_staff") or 1)
            if isinstance(evs, list) and evs:
                _auto_infer_tuplet_actions_inplace(evs)
                _sanitize_voice_beams_inplace(
                    evs,
                    ts_parsed=active_ts_parsed,
                    ts_groups_q=active_ts_groups_q,
                    unmeasured=unmeasured,
                    unify_stems=(voices_per_staff.get(st_k, 1) == 1),
                    clef_code=cur_clefs.get(st_k, "G2"),
                )

    # Next validate ties across consecutive non-grace events per voice across the measure sequence
    # Build per-voice flat sequence of (event_list_at_onset) where onset groups chord notes together
    voice_onsets: dict[int, list[list[dict[str, Any]]]] = {}
    for m in measures:
        for v in _iter_measure_voices(m):
            vid = int(v.get("voice") or 1)
            seq = voice_onsets.setdefault(vid, [])
            for ev in v.get("events") or []:
                if ev.get("grace"):
                    ev["ties"] = []
                    continue
                if ev.get("chord") and seq:
                    seq[-1].append(ev)
                else:
                    seq.append([ev])

    for vid, onsets in voice_onsets.items():
        def _ev_tie_types(e: dict[str, Any]) -> list[str]:
            out_t: list[str] = []
            for t_it in (e.get("ties") or []):
                tk = str(t_it.get("type") if isinstance(t_it, dict) else t_it or "").strip().lower()
                if tk in ("let-ring", "let_ring", "lv", "l.v."):
                    tk = "let-ring"
                if tk:
                    out_t.append(tk)
            return out_t

        # Pass 1: validate every 'start' matches either:
        #   (a) the same pitch in the immediately next onset (oi + 1), OR
        #   (b) an arpeggiated/broken-chord tie to the same pitch at oi + 2..oi + 6 that explicitly carries 'stop'/'continue'
        #       with no intervening rest or same-pitch onset (e.g. piano F#4 -> G#4 -> [F#4, G#4] chord).
        valid_next_pitches: list[set[str]] = [set() for _ in range(len(onsets))]
        for oi, grp in enumerate(onsets):
            next_grp = onsets[oi + 1] if oi + 1 < len(onsets) else None
            next_is_rest = bool(next_grp and any(str(e.get("kind") or "note").lower() != "note" for e in next_grp))
            next_pitches = (
                {
                    str(e.get("pitch") or "").strip().upper()
                    for e in next_grp
                    if str(e.get("kind") or "note").lower() == "note" and e.get("pitch")
                }
                if next_grp
                else set()
            )
            for ev in grp:
                ties_raw_items = list(ev.get("ties") or [])
                ties_line_types: dict[str, str] = {}
                ties: list[str] = []
                for t_it in ties_raw_items:
                    if isinstance(t_it, dict):
                        tk = str(t_it.get("type") or "").strip().lower()
                        lt = str(t_it.get("line_type") or t_it.get("line-type") or "").strip().lower()
                    else:
                        tk = str(t_it).strip().lower()
                        lt = ""
                    if tk in ("let-ring", "let_ring", "lv", "l.v."):
                        tk = "let-ring"
                    if tk:
                        ties.append(tk)
                        if lt in VALID_LINE_TYPES:
                            ties_line_types[tk] = lt
                is_note = str(ev.get("kind") or "note").lower() == "note"
                p = str(ev.get("pitch") or "").strip().upper()
                has_incoming = bool(is_note and p and p in valid_next_pitches[oi])
                if not ties and not has_incoming:
                    continue
                new_ties: list[Any] = []
                def _pack_tie(tk_val: str) -> Any:
                    lt_v = ties_line_types.get(tk_val)
                    return {"type": tk_val, "line_type": lt_v} if lt_v else tk_val
                # Auto-close any valid incoming tie on matching pitch so a valid 'start' never becomes dangling!
                if has_incoming:
                    new_ties.append(_pack_tie("stop"))
                if "start" in ties and is_note and p:
                    if p in next_pitches:
                        new_ties.append(_pack_tie("start"))
                        valid_next_pitches[oi + 1].add(p)
                    elif not next_is_rest:
                        max_look = min(len(onsets), oi + 7)
                        for oj in range(oi + 2, max_look):
                            cand_grp = onsets[oj]
                            if any(str(e.get("kind") or "note").lower() != "note" for e in cand_grp):
                                break
                            matched_ev = None
                            for ce in cand_grp:
                                if str(ce.get("pitch") or "").strip().upper() == p:
                                    matched_ev = ce
                                    break
                            if matched_ev is not None:
                                ct_types = _ev_tie_types(matched_ev)
                                if "stop" in ct_types or "continue" in ct_types:
                                    new_ties.append(_pack_tie("start"))
                                    valid_next_pitches[oj].add(p)
                                break
                if "continue" in ties and is_note and not any((x["type"] if isinstance(x, dict) else x) == "continue" for x in new_ties):
                    new_ties.append(_pack_tie("continue"))
                if "let-ring" in ties and is_note and not any((x["type"] if isinstance(x, dict) else x) == "let-ring" for x in new_ties):
                    new_ties.append(_pack_tie("let-ring"))
                ev["ties"] = new_ties

    # If a measure has an orphaned all-grace voice (no preceding real note) or >=2 voices ending with
    # trailing after-grace runs, at most ONE voice can sit last before </measure> without a following <backup>.
    # Migrate any orphaned / secondary trailing-grace runs to the start of the matching voice in the next measure.
    for m_idx, m in enumerate(measures):
        voices_m = _iter_measure_voices(m)
        trailing_vs: list[tuple[dict[str, Any], int, bool]] = []
        for v in voices_m:
            evs = v.get("events") or []
            if not evs or not isinstance(evs[-1], dict) or not evs[-1].get("grace"):
                continue
            first_gr = len(evs) - 1
            while first_gr > 0 and isinstance(evs[first_gr - 1], dict) and evs[first_gr - 1].get("grace"):
                first_gr -= 1
            has_real_before = any(
                isinstance(e, dict) and not e.get("grace") and str(e.get("kind") or "note").lower() == "note"
                for e in evs[:first_gr]
            )
            trailing_vs.append((v, first_gr, has_real_before))
        if not trailing_vs:
            continue
        # Keep the last voice that has a real note before its trailing grace run in this measure;
        # migrate any orphaned (no real note before) or secondary trailing-grace runs to next measure if possible.
        keep_v = next((v for v, _, has_real in reversed(trailing_vs) if has_real), None)
        next_m = measures[m_idx + 1] if m_idx + 1 < len(measures) else None
        next_voices = _iter_measure_voices(next_m) if next_m is not None else []
        for v, first_gr, has_real in trailing_vs:
            if v is keep_v:
                continue
            if not next_voices:
                continue
            vid = int(v.get("voice") or 1)
            d_st = int(v.get("default_staff") or 1)
            target_v = next((nv for nv in next_voices if int(nv.get("voice") or 1) == vid), None)
            if target_v is None:
                target_v = next((nv for nv in next_voices if int(nv.get("default_staff") or 1) == d_st), None)
            if target_v is None:
                continue
            t_evs = target_v.get("events")
            if not isinstance(t_evs, list) or not t_evs:
                continue
            # Only migrate onto a real note (not a rest)
            first_non_gr = next((e for e in t_evs if isinstance(e, dict) and not e.get("grace")), None)
            if not first_non_gr or str(first_non_gr.get("kind") or "note").lower() != "note":
                continue
            evs = v.get("events") or []
            migrated = evs[first_gr:]
            v["events"] = evs[:first_gr]
            for ge in migrated:
                if isinstance(ge, dict):
                    ge.pop("after_grace", None)
            target_v["events"] = migrated + t_evs

    return measures

VALID_NOTEHEADS = {
    "slash", "triangle", "diamond", "square", "cross", "x", "circle-x",
    "inverted triangle", "arrow down", "arrow up", "circled", "slashed",
    "back slashed", "normal", "cluster", "circle dot", "left triangle",
    "rectangle", "none", "do", "re", "mi", "fa", "fa up", "so", "la", "ti",
}

NOTEHEAD_ALIASES: dict[str, tuple[str, bool | None, bool | None]] = {
    "x-notehead": ("x", None, None),
    "x-head": ("x", None, None),
    "cross-x": ("x", None, None),
    "crosshead": ("x", None, None),
    "muted": ("x", None, None),
    "dead": ("x", None, None),
    "spoken": ("x", None, None),
    "sprechstimme": ("x", None, None),
    "ghost-x": ("x", None, True),
    "ghost": ("normal", None, True),
    "circled-x": ("circle-x", None, None),
    "circle_x": ("circle-x", None, None),
    "circled x": ("circle-x", None, None),
    "open-hihat": ("circle-x", None, None),
    "open-diamond": ("diamond", False, None),
    "hollow-diamond": ("diamond", False, None),
    "white-diamond": ("diamond", False, None),
    "filled-diamond": ("diamond", True, None),
    "solid-diamond": ("diamond", True, None),
    "harmonic": ("diamond", False, None),
    "open-triangle": ("triangle", False, None),
    "hollow-triangle": ("triangle", False, None),
    "filled-triangle": ("triangle", True, None),
    "solid-triangle": ("triangle", True, None),
    "triangle-up": ("triangle", None, None),
    "inverted-triangle": ("inverted triangle", None, None),
    "inverted_triangle": ("inverted triangle", None, None),
    "triangle-down": ("inverted triangle", None, None),
    "left-triangle": ("left triangle", None, None),
    "left_triangle": ("left triangle", None, None),
    "arrow-up": ("arrow up", None, None),
    "arrow_up": ("arrow up", None, None),
    "arrow-down": ("arrow down", None, None),
    "arrow_down": ("arrow down", None, None),
    "back-slashed": ("back slashed", None, None),
    "back_slashed": ("back slashed", None, None),
    "circle-dot": ("circle dot", None, None),
    "circle_dot": ("circle dot", None, None),
    "plus": ("cross", None, None),
    "box": ("square", None, None),
    "open-square": ("square", False, None),
    "filled-square": ("square", True, None),
}


def _normalize_notehead(ev: dict[str, Any]) -> tuple[str | None, bool | None, bool | None]:
    """Normalize event notehead (string or dict) + filled/parentheses flags into MusicXML 4.0 <notehead>."""
    raw = ev.get("notehead")
    filled = ev.get("notehead_filled")
    parens = ev.get("notehead_parentheses")
    if isinstance(raw, dict):
        if filled is None and "filled" in raw:
            filled = raw.get("filled")
        if parens is None and "parentheses" in raw:
            parens = raw.get("parentheses")
        raw = raw.get("value") or raw.get("shape") or raw.get("type")
    s = str(raw or "").strip().lower()
    if not s:
        if parens is True:
            return ("normal", bool(filled) if isinstance(filled, bool) else None, True)
        return (None, None, None)
    if s in NOTEHEAD_ALIASES:
        shape, def_f, def_p = NOTEHEAD_ALIASES[s]
        eff_f = bool(filled) if isinstance(filled, bool) else def_f
        eff_p = bool(parens) if isinstance(parens, bool) else def_p
        return (shape, eff_f, eff_p)
    s_sp = s.replace("_", " ").replace("-", " ")
    if s in VALID_NOTEHEADS:
        shape = s
    elif s_sp in VALID_NOTEHEADS:
        shape = s_sp
    else:
        return (None, None, None)
    eff_f = bool(filled) if isinstance(filled, bool) else None
    eff_p = bool(parens) if isinstance(parens, bool) else None
    return (shape, eff_f, eff_p)

VALID_FERMATA_SHAPES = {
    "normal", "angled", "square", "double-angled", "double-square",
    "double-dot", "half-curve", "curlew",
}


def _normalize_accidental(acc: Any, *, contemporary: bool = False) -> str | None:
    if not acc:
        return None
    if isinstance(acc, dict):
        acc = acc.get("value") or acc.get("type") or acc.get("accidental")
    if not acc:
        return None
    s = str(acc).strip().lower()
    s = ACCIDENTAL_ALIASES.get(s, s)
    allowed = ALL_MUSICXML4_ACCIDENTALS if contemporary else VALID_ACCIDENTALS
    return s if s in allowed else None


def _compute_divisions(measures: list[dict[str, Any]]) -> int:
    div = 1
    for m in measures:
        for v in _iter_measure_voices(m):
            for ev in v.get("events") or []:
                if ev.get("grace") or ev.get("chord"):
                    continue
                q = event_quarters(ev)
                if q > 0:
                    div = math.lcm(div, q.denominator)
        ts = parse_time_sig(m.get("time_sig") or m.get("time_signature"))
        if ts is not None:
            div = math.lcm(div, ts[2].denominator)
    # Keep divisions reasonable (cap rare corrupt denominators, min 1)
    if div > 10080:
        # Quantize extreme pathological tuplets gently if needed
        div = 840
    return max(1, div)


def _iter_measure_voices(m: dict[str, Any]) -> list[dict[str, Any]]:
    voices = m.get("voices")
    if isinstance(voices, list) and voices:
        return voices
    evs = m.get("events")
    if isinstance(evs, list):
        return [{"voice": 1, "default_staff": 1, "events": evs}]
    return []


def _dedupe_voice_ids(voices: list[dict[str, Any]], n_staves: int) -> list[tuple[int, int, dict[str, Any]]]:
    """Ensure every voice block in a measure has a unique positive MusicXML voice integer.
    Returns list of (assigned_voice_id, default_staff, voice_dict)."""
    used: set[int] = set()
    out: list[tuple[int, int, dict[str, Any]]] = []
    for v in voices:
        d_staff = int(v.get("default_staff") or 1)
        d_staff = max(1, min(n_staves, d_staff))
        raw_v = int(v.get("voice") or (1 if d_staff == 1 else (d_staff - 1) * 4 + 1))
        vid = raw_v
        if vid in used:
            # Prefer standard staff-banked voice numbers (staff 2 -> 5..8, staff 3 -> 9..12)
            base = (d_staff - 1) * 4 + 1
            cand = base
            while cand in used:
                cand += 1
            vid = cand
        used.add(vid)
        out.append((vid, d_staff, v))
    return out


def _normalize_direction_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Accept both flat {'type':'dynamics','val':'pp'} and nested {'dynamics':['pp']} / {'words':'Très doux'} / {'octave_shift':{...}}."""
    if d.get("type"):
        if "value" in d and ("val" not in d or ("text" not in d and str(d.get("type") or "").lower() in ("words", "rehearsal"))):
            out = dict(d)
            if "val" not in out:
                out["val"] = out["value"]
            if str(out.get("type") or "").lower() in ("words", "rehearsal") and "text" not in out:
                out["text"] = out["value"]
            return out
        return d
    out = dict(d)
    if "words" in d:
        w = d["words"]
        out["type"] = "words"
        if isinstance(w, dict):
            out.update(w)
        else:
            out["text"] = str(w)
        return out
    if "dynamics" in d:
        dyn = d["dynamics"]
        out["type"] = "dynamics"
        if isinstance(dyn, list) and dyn:
            out["val"] = str(dyn[0])
        elif isinstance(dyn, dict):
            out.update(dyn)
        else:
            out["val"] = str(dyn)
        return out
    if "metronome" in d:
        met = d["metronome"]
        out["type"] = "metronome"
        if isinstance(met, dict):
            out.update(met)
        return out
    if "octave_shift" in d or "octave-shift" in d:
        os_v = d.get("octave_shift") or d.get("octave-shift")
        out["type"] = "octave_shift"
        if isinstance(os_v, dict):
            out["shift_type"] = os_v.get("shift_type") or os_v.get("type") or "down"
            out["size"] = os_v.get("size", 8)
            if os_v.get("number") is not None:
                out["number"] = os_v["number"]
        else:
            out["shift_type"] = str(os_v)
        return out
    if "wedge" in d:
        wg = d["wedge"]
        out["type"] = "wedge"
        if isinstance(wg, dict):
            out["wedge_type"] = wg.get("wedge_type") or wg.get("type") or ""
            if wg.get("number") is not None:
                out["number"] = wg["number"]
            if wg.get("niente"):
                out["niente"] = True
        else:
            out["wedge_type"] = str(wg)
        return out
    if "pedal" in d:
        pd = d["pedal"]
        out["type"] = "pedal"
        if isinstance(pd, dict):
            out["pedal_type"] = pd.get("pedal_type") or pd.get("type") or "start"
            if "line" in pd:
                out["line"] = pd["line"]
        else:
            out["pedal_type"] = str(pd)
        return out
    if "rehearsal" in d:
        rh = d["rehearsal"]
        out["type"] = "rehearsal"
        out["text"] = str(rh.get("text") if isinstance(rh, dict) else rh)
        return out
    if "dashes" in d:
        ds = d["dashes"]
        out["type"] = "dashes"
        if isinstance(ds, dict):
            out["dash_type"] = ds.get("dash_type") or ds.get("type") or "start"
            if ds.get("text") is not None:
                out["text"] = str(ds["text"])
            if ds.get("number") is not None:
                out["number"] = ds["number"]
        else:
            out["dash_type"] = str(ds)
        return out
    if "bracket" in d:
        bk = d["bracket"]
        out["type"] = "bracket"
        if isinstance(bk, dict):
            out["bracket_type"] = bk.get("bracket_type") or bk.get("type") or "start"
            for _k in ("line_end", "line-end", "line_type", "line-type", "number", "text"):
                if bk.get(_k) is not None:
                    out[_k.replace("-", "_")] = bk[_k]
        else:
            out["bracket_type"] = str(bk)
        return out
    if "harp_pedals" in d or "harp-pedals" in d:
        hp = d.get("harp_pedals") if "harp_pedals" in d else d.get("harp-pedals")
        out["type"] = "harp_pedals"
        out["pedals"] = hp
        return out
    if "damp_all" in d or "damp-all" in d:
        out["type"] = "damp_all"
        return out
    if "damp" in d:
        out["type"] = "damp"
        return out
    if "eyeglasses" in d:
        out["type"] = "eyeglasses"
        return out
    if "staff_divide" in d or "staff-divide" in d:
        sd_v = d.get("staff_divide") if "staff_divide" in d else d.get("staff-divide")
        out["type"] = "staff_divide"
        out["divide_type"] = sd_v.get("type") if isinstance(sd_v, dict) else str(sd_v)
        return out
    if "principal_voice" in d or "principal-voice" in d:
        pv = d.get("principal_voice") if "principal_voice" in d else d.get("principal-voice")
        out["type"] = "principal_voice"
        if isinstance(pv, dict):
            out["voice_type"] = pv.get("voice_type") or pv.get("type") or "start"
            if pv.get("symbol") is not None:
                out["symbol"] = pv["symbol"]
            if pv.get("number") is not None:
                out["number"] = pv["number"]
        else:
            out["voice_type"] = str(pv)
        return out
    if "string_mute" in d or "string-mute" in d:
        sm = d.get("string_mute") if "string_mute" in d else d.get("string-mute")
        out["type"] = "string_mute"
        if isinstance(sm, dict):
            out["mute_type"] = sm.get("mute_type") or sm.get("type") or "on"
        else:
            out["mute_type"] = str(sm)
        return out
    if "percussion" in d:
        pc = d["percussion"]
        out["type"] = "percussion"
        if isinstance(pc, dict):
            out.update({k: v for k, v in pc.items() if k != "type"})
            if pc.get("kind") or pc.get("category") or pc.get("type"):
                out["perc_kind"] = pc.get("kind") or pc.get("category") or pc.get("type")
        else:
            out["perc_kind"] = "other-percussion"
            out["value"] = str(pc)
        return out
    if "scordatura" in d:
        out["type"] = "scordatura"
        out["accords"] = d["scordatura"]
        return out
    if "accordion_registration" in d or "accordion-registration" in d:
        ar = d.get("accordion_registration") if "accordion_registration" in d else d.get("accordion-registration")
        out["type"] = "accordion_registration"
        if isinstance(ar, dict):
            out.update(ar)
        return out
    if "symbol" in d:
        sy = d["symbol"]
        out["type"] = "symbol"
        if isinstance(sy, dict):
            out.update(sy)
        else:
            out["smufl"] = str(sy)
        return out
    if "other_direction" in d or "other-direction" in d:
        od = d.get("other_direction") if "other_direction" in d else d.get("other-direction")
        out["type"] = "other_direction"
        if isinstance(od, dict):
            out.update(od)
        else:
            out["text"] = str(od)
        return out
    return out


def _infer_tempo_from_words(txt: str, active_ts: str | None = None) -> tuple[int | None, bool]:
    """Infer (quarter_note_bpm, is_primary_tempo_heading) from standard musical tempo text.
    Returns (None, False) for ordinary expression / dynamic words."""
    raw = (txt or "").strip()
    if not raw:
        return None, False
    low = re.sub(r"\s+", " ", raw).strip().lower()
    # Strip surrounding parentheses / trailing punctuation for matching
    clean = low.strip("()[] .,:;—-")
    if not clean:
        return None, False

    # Never confuse dynamic qualifiers like 'poco a poco meno piano', 'meno f', 'poco forte' with tempo headings
    if re.search(r"\b(?:piano|pianissimo|forte|fortissimo|pp|ppp|mp|mf|ff|fff|f|p)\b", clean) and not re.search(
        r"\b(?:tempo|allegro|allegretto|andante|andantino|adagio|largo|lento|grave|presto|prestissimo|vivace|moderato|largamente|allargando|stringendo|accelerando|accel|ritardando|rallentando|mosso)\b",
        clean,
    ):
        return None, False

    is_triple_fast = str(active_ts or "").strip() in ("3/4", "3/8")

    # 1. Explicit primary tempo headings (most specific first)
    primary_rules: list[tuple[str, int]] = [
        (r"\b(?:più|piu)\s+presto\b|\bprestissimo\b", 264 if is_triple_fast else 208),
        (r"\bpresto\b", 232 if is_triple_fast else 184),
        (r"\b(?:vivace\s+molto|molto\s+vivace|vivacissimo)\b", 204 if is_triple_fast else 168),
        (r"\bvivace\b", 168 if is_triple_fast else 152),
        (r"\ballegro\s+moderato\b", 156 if ("stretto" in clean or is_triple_fast) else 116),
        (r"\b(?:allegro\s+(?:molto|assai|vivace|con\s+fuoco|con\s+brio)|sehr\s+rasch)\b", 152),
        (r"\b(?:allegro|rasch|lebhaft|vif|animé|anime)\b", 132),
        (r"\ballegretto\b", 108),
        (r"\b(?:tempo\s+)?molto\s+moderato\b", 78 if str(active_ts or "").strip() == "12/8" else 84),
        (r"\b(?:moderato|mäßig|massig)\b(?!\s+al\b)", 96),
        (r"\bandantino\b", 84),
        (r"\b(?:andante|bewegt)\b", 76),
        (r"\blargamente\b", 60),
        (r"\b(?:adagio|langsam|ruhig|lent)\b", 58),
        (r"\blento\b", 54),
        (r"\b(?:largo|grave)\b", 48),
    ]
    for pat, bpm in primary_rules:
        if re.search(pat, clean):
            return bpm, True

    # 2. Transitional tempo modifiers (keep italic/non-bold style, still emit tempo & directive='yes')
    trans_rules: list[tuple[str, int]] = [
        (r"\ballargando\b", 68),
        (r"\bmoderato\s+al\b", 88),
        (r"^poco\s+a\s+poco\s+meno$", 72),
        (r"\b(?:più|piu)\s+mosso\b|\bstringendo\b|\baccelerando\b|\baccel\.?\b", 124),
        (r"\bmeno\s+mosso\b|\britardando\b|\brallentando\b", 76),
    ]
    for pat, bpm in trans_rules:
        if re.search(pat, clean):
            return bpm, False

    return None, False


def _emit_single_direction(
    measure_el: ET.Element,
    d: dict[str, Any],
    n_staves: int,
    default_staff: int = 1,
    *,
    contemporary_extension: bool = False,
) -> None:
    dtype = str(d.get("type") or "").strip().lower()
    if not dtype:
        return

    if dtype in ("octave_shift", "octave-shift"):
        _ot_pl = str(d.get("shift_type") or d.get("val") or "").strip().lower()
        _def_pl = "below" if _ot_pl == "up" else "above"
    elif dtype in ("metronome", "rehearsal", "bracket", "principal_voice", "principal-voice", "string_mute", "string-mute", "percussion", "scordatura", "accordion_registration", "accordion-registration", "symbol"):
        _def_pl = "above"
    else:
        _def_pl = "below"
    placement = str(d.get("placement") or _def_pl).strip().lower()
    if placement not in ("above", "below"):
        placement = _def_pl

    dir_attrs: dict[str, str] = {"placement": placement}
    if d.get("directive") or dtype == "metronome":
        dir_attrs["directive"] = "yes"
    dir_el = ET.SubElement(measure_el, "direction", dir_attrs)
    staff_num = int(d.get("staff") or default_staff)
    staff_num = max(1, min(n_staves, staff_num))

    sound_attrs: dict[str, str] = {}
    if d.get("tempo_bpm") is not None:
        sound_attrs["tempo"] = str(d["tempo_bpm"])
    if d.get("sound_dynamics") is not None:
        sound_attrs["dynamics"] = str(d["sound_dynamics"])
    if d.get("sound_pizzicato") in ("yes", "no"):
        sound_attrs["pizzicato"] = str(d["sound_pizzicato"])

    if dtype == "words":
        txt = str(d.get("text") or "").strip()
        if not txt:
            measure_el.remove(dir_el)
            return
        # Convert pedal text ('Ped.', '2 Ped.', '*') into genuine MusicXML <pedal sign='yes' line='no'/>
        low_t = txt.lower().replace(" ", "")
        if low_t in ("ped.", "ped", "2ped.", "2ped", "les2ped.", "deuxped."):
            if low_t.startswith(("2", "les2", "deux")):
                dt_pre = ET.SubElement(dir_el, "direction-type")
                ET.SubElement(dt_pre, "words", {"font-style": "italic"}).text = "2 "
            dt_p = ET.SubElement(dir_el, "direction-type")
            ET.SubElement(dt_p, "pedal", {"type": "start", "line": "no", "sign": "yes"})
        elif txt in ("*", "✳", "✽", "✱"):
            dt_p = ET.SubElement(dir_el, "direction-type")
            ET.SubElement(dt_p, "pedal", {"type": "stop", "line": "no", "sign": "yes"})
        else:
            dt = ET.SubElement(dir_el, "direction-type")
            attrs: dict[str, str] = {}
            if d.get("italic"):
                attrs["font-style"] = "italic"
            if d.get("bold"):
                attrs["font-weight"] = "bold"
            if d.get("font_size"):
                attrs["font-size"] = str(d["font_size"])
            enc = str(d.get("enclosure") or "").strip().lower()
            if enc in VALID_ENCLOSURES:
                attrs["enclosure"] = enc
            ET.SubElement(dt, "words", attrs).text = txt
    elif dtype == "dynamics":
        val = str(d.get("val") or d.get("text") or "").strip().lower()
        prefix = str(d.get("prefix") or "").strip()
        if not val:
            measure_el.remove(dir_el)
            return
        if prefix:
            dt_w = ET.SubElement(dir_el, "direction-type")
            ET.SubElement(dt_w, "words", {"font-style": "italic"}).text = prefix + " "
        dt_d = ET.SubElement(dir_el, "direction-type")
        dyn_el = ET.SubElement(dt_d, "dynamics")
        if val in VALID_DYNAMICS:
            ET.SubElement(dyn_el, val)
        else:
            ET.SubElement(dyn_el, "other-dynamics").text = val
    elif dtype == "wedge":
        wt = str(d.get("wedge_type") or d.get("val") or "").strip().lower()
        if wt not in ("crescendo", "diminuendo", "stop", "continue"):
            measure_el.remove(dir_el)
            return
        dt = ET.SubElement(dir_el, "direction-type")
        w_attrs = {"type": wt, "number": str(d.get("number", 1))}
        if d.get("niente"):
            w_attrs["niente"] = "yes"
        ET.SubElement(dt, "wedge", w_attrs)
    elif dtype == "metronome":
        dt = ET.SubElement(dir_el, "direction-type")
        met = ET.SubElement(dt, "metronome", {"parentheses": "yes" if d.get("parentheses") else "no"})
        mn_left = d.get("metronome_notes_left")
        mn_right = d.get("metronome_notes_right")
        if contemporary_extension and isinstance(mn_left, list) and mn_left:
            def _emit_met_notes(notes_list: list[Any]) -> None:
                for mn in notes_list:
                    if not isinstance(mn, dict):
                        continue
                    mn_el = ET.SubElement(met, "metronome-note")
                    ET.SubElement(mn_el, "metronome-type").text = str(mn.get("type") or "eighth").strip().lower()
                    for _ in range(max(0, min(3, int(mn.get("dots") or 0)))):
                        ET.SubElement(mn_el, "metronome-dot")
                    for b_num, b_val in sorted((mn.get("beams") or {}).items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 99):
                        bv = str(b_val).strip().lower()
                        if bv in ("begin", "continue", "end", "forward hook", "backward hook"):
                            ET.SubElement(mn_el, "metronome-beam", {"number": str(b_num)}).text = bv
                    if str(mn.get("tied") or "").strip().lower() in ("start", "stop"):
                        ET.SubElement(mn_el, "metronome-tied", {"type": str(mn["tied"]).strip().lower()})
                    mtup = mn.get("tuplet")
                    if isinstance(mtup, dict) and str(mtup.get("type") or "").strip().lower() in ("start", "stop"):
                        mt_attrs = {"type": str(mtup["type"]).strip().lower()}
                        if mtup.get("bracket") is not None:
                            mt_attrs["bracket"] = "yes" if mtup["bracket"] else "no"
                        mt_el = ET.SubElement(mn_el, "metronome-tuplet", mt_attrs)
                        if mtup.get("actual") is not None and mtup.get("normal") is not None:
                            ET.SubElement(mt_el, "actual-notes").text = str(int(mtup["actual"]))
                            ET.SubElement(mt_el, "normal-notes").text = str(int(mtup["normal"]))
            _emit_met_notes(mn_left)
            if isinstance(mn_right, list) and mn_right:
                ET.SubElement(met, "metronome-relation").text = str(d.get("metronome_relation") or "equals").strip()
                _emit_met_notes(mn_right)
        else:
            bu = str(d.get("beat_unit") or "quarter").strip().lower()
            has_dot = bool(d.get("beat_unit_dot"))
            ET.SubElement(met, "beat-unit").text = bu
            if has_dot:
                ET.SubElement(met, "beat-unit-dot")
            if d.get("beat_unit_2"):
                ET.SubElement(met, "beat-unit").text = str(d["beat_unit_2"]).strip().lower()
                if d.get("beat_unit_dot_2"):
                    ET.SubElement(met, "beat-unit-dot")
            else:
                pm_raw = str(d.get("per_minute") or "100").strip()
                ET.SubElement(met, "per-minute").text = pm_raw
                if "tempo" not in sound_attrs:
                    m_pm = re.search(r"\d+(?:\.\d+)?", pm_raw)
                    if m_pm:
                        q_mult = float(TYPE_TO_QUARTERS.get(bu, Fraction(1, 1))) * (1.5 if has_dot else 1.0)
                        q_bpm = round(float(m_pm.group(0)) * q_mult, 2)
                        if q_bpm > 0:
                            sound_attrs["tempo"] = str(int(q_bpm) if abs(q_bpm - round(q_bpm)) < 1e-6 else q_bpm)
        if d.get("extra_text"):
            dt2 = ET.SubElement(dir_el, "direction-type")
            ET.SubElement(dt2, "words", {"font-weight": "bold"}).text = " " + str(d["extra_text"]).lstrip()
    elif dtype == "rehearsal":
        txt = str(d.get("text") or "").strip()
        if not txt:
            measure_el.remove(dir_el)
            return
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "rehearsal", {"enclosure": str(d.get("enclosure") or "square")}).text = txt
    elif dtype == "pedal":
        pt = str(d.get("pedal_type") or d.get("val") or "start").strip().lower()
        if pt not in ("start", "stop", "sostenuto", "change", "continue", "discontinue", "resume"):
            pt = "start"
        dt = ET.SubElement(dir_el, "direction-type")
        use_line = bool(d.get("line", False))
        ET.SubElement(
            dt,
            "pedal",
            {"type": pt, "line": "yes" if use_line else "no", "sign": "no" if use_line else "yes"},
        )
    elif dtype in ("octave_shift", "octave-shift"):
        ot = str(d.get("shift_type") or d.get("val") or "down").strip().lower()
        if ot not in ("up", "down", "stop", "continue"):
            ot = "stop"
        dt = ET.SubElement(dir_el, "direction-type")
        _oct_num = int(d["number"]) if d.get("number") is not None else max(1, min(6, staff_num))
        ET.SubElement(
            dt,
            "octave-shift",
            {"type": ot, "number": str(_oct_num), "size": str(d.get("size", 8))},
        )
    elif dtype == "dashes":
        dt_val = str(d.get("dash_type") or d.get("val") or "start").strip().lower()
        if dt_val not in ("start", "stop", "continue"):
            dt_val = "start"
        txt = str(d.get("text") or "").strip()
        if dt_val == "start" and txt:
            dt_w = ET.SubElement(dir_el, "direction-type")
            ET.SubElement(dt_w, "words", {"font-style": "italic"}).text = txt
        dt_d = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt_d, "dashes", {"type": dt_val, "number": str(d.get("number", 1))})
    elif dtype == "segno":
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "segno")
        sound_attrs.setdefault("segno", str(d.get("id") or "segno1"))
    elif dtype == "coda":
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "coda")
        sound_attrs.setdefault("coda", str(d.get("id") or "coda1"))
    elif dtype == "bracket":
        bt = str(d.get("bracket_type") or d.get("val") or "start").strip().lower()
        if bt not in ("start", "stop", "continue"):
            bt = "start"
        txt = str(d.get("text") or "").strip()
        if bt == "start" and txt:
            dt_w = ET.SubElement(dir_el, "direction-type")
            ET.SubElement(dt_w, "words", {"font-style": "italic"}).text = txt
        dt_b = ET.SubElement(dir_el, "direction-type")
        le = str(d.get("line_end") or d.get("line-end") or ("down" if bt == "stop" else "none")).strip().lower()
        if le not in ("up", "down", "both", "arrow", "none"):
            le = "none"
        bk_attrs: dict[str, str] = {
            "type": bt,
            "number": str(d.get("number", 1)),
            "line-end": le,
        }
        lt = str(d.get("line_type") or d.get("line-type") or "").strip().lower()
        if lt in ("solid", "dashed", "dotted", "wavy"):
            bk_attrs["line-type"] = lt
        ET.SubElement(dt_b, "bracket", bk_attrs)
    elif dtype in ("harp_pedals", "harp-pedals"):
        pedals_raw = d.get("pedals") or d.get("tuning") or d.get("val")
        if not isinstance(pedals_raw, list) or not pedals_raw:
            measure_el.remove(dir_el)
            return
        dt = ET.SubElement(dir_el, "direction-type")
        hp_el = ET.SubElement(dt, "harp-pedals")
        emitted_pt = 0
        for p_item in pedals_raw:
            p_step = ""
            p_alt = 0
            if isinstance(p_item, dict):
                p_step = str(p_item.get("step") or p_item.get("pedal_step") or "").strip().upper()
                try:
                    p_alt = int(p_item.get("alter") if p_item.get("alter") is not None else p_item.get("pedal_alter", 0))
                except (TypeError, ValueError):
                    p_alt = 0
            elif isinstance(p_item, str):
                ps = p_item.strip()
                if ps:
                    p_step = ps[0].upper()
                    rest_s = ps[1:].strip().lower()
                    if rest_s in ("#", "sharp", "+1", "1"):
                        p_alt = 1
                    elif rest_s in ("b", "flat", "-1"):
                        p_alt = -1
                    else:
                        p_alt = 0
            if p_step in ("A", "B", "C", "D", "E", "F", "G"):
                pt_el = ET.SubElement(hp_el, "pedal-tuning")
                ET.SubElement(pt_el, "pedal-step").text = p_step
                ET.SubElement(pt_el, "pedal-alter").text = str(max(-1, min(1, p_alt)))
                emitted_pt += 1
        if emitted_pt == 0:
            measure_el.remove(dir_el)
            return
    elif dtype == "damp":
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "damp")
    elif dtype in ("damp_all", "damp-all"):
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "damp-all")
    elif dtype == "eyeglasses":
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "eyeglasses")
    elif dtype in ("staff_divide", "staff-divide"):
        sdt = str(d.get("divide_type") or d.get("val") or "down").strip().lower()
        if sdt not in ("down", "up", "up-down"):
            sdt = "down"
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "staff-divide", {"type": sdt})
    elif dtype in ("principal_voice", "principal-voice"):
        pvt = str(d.get("voice_type") or d.get("val") or "start").strip().lower()
        if pvt not in ("start", "stop"):
            pvt = "start"
        sym_raw = str(d.get("symbol") or ("Hauptstimme" if pvt == "start" else "none")).strip()
        sym_map = {
            "h": "Hauptstimme", "hauptstimme": "Hauptstimme",
            "n": "Nebenstimme", "nebenstimme": "Nebenstimme",
            "plain": "plain", "none": "none",
        }
        sym = sym_map.get(sym_raw.lower(), "Hauptstimme" if pvt == "start" else "none")
        dt = ET.SubElement(dir_el, "direction-type")
        pv_el = ET.SubElement(dt, "principal-voice", {
            "type": pvt,
            "symbol": sym,
            "number": str(d.get("number", 1)),
        })
        if d.get("text"):
            pv_el.text = str(d["text"])
    elif dtype in ("string_mute", "string-mute"):
        smt = str(d.get("mute_type") or d.get("val") or "on").strip().lower()
        if smt not in ("on", "off"):
            smt = "on"
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "string-mute", {"type": smt})
    elif contemporary_extension and dtype == "percussion":
        p_kind = str(d.get("perc_kind") or d.get("category") or d.get("kind") or "").strip().lower()
        p_val = str(d.get("value") or d.get("val") or d.get("text") or "").strip()
        _PERC_SIMPLE = {"glass", "metal", "wood", "pitched", "membrane", "effect", "stick-location"}
        dt = ET.SubElement(dir_el, "direction-type")
        perc_el = ET.SubElement(dt, "percussion")
        if p_kind == "timpani":
            ET.SubElement(perc_el, "timpani")
        elif p_kind == "beater":
            b_attrs: dict[str, str] = {}
            if str(d.get("tip") or "").strip().lower() in ("up", "down", "left", "right", "northwest", "northeast", "southeast", "southwest"):
                b_attrs["tip"] = str(d["tip"]).strip().lower()
            ET.SubElement(perc_el, "beater", b_attrs).text = p_val or "yarn"
        elif p_kind == "stick":
            st_attrs: dict[str, str] = {}
            if str(d.get("tip") or "").strip().lower() in ("up", "down", "left", "right", "northwest", "northeast", "southeast", "southwest"):
                st_attrs["tip"] = str(d["tip"]).strip().lower()
            st_el = ET.SubElement(perc_el, "stick", st_attrs)
            ET.SubElement(st_el, "stick-type").text = str(d.get("stick_type") or p_val or "bass drum").strip()
            ET.SubElement(st_el, "stick-material").text = str(d.get("stick_material") or "medium").strip()
        elif p_kind in _PERC_SIMPLE:
            ET.SubElement(perc_el, p_kind).text = p_val or p_kind
        else:
            op_attrs: dict[str, str] = {}
            if d.get("smufl"):
                op_attrs["smufl"] = str(d["smufl"]).strip()
            ET.SubElement(perc_el, "other-percussion", op_attrs).text = p_val or p_kind or "percussion"
    elif contemporary_extension and dtype == "scordatura":
        accords_raw = d.get("accords") or d.get("tuning") or d.get("val")
        if not isinstance(accords_raw, list) or not accords_raw:
            measure_el.remove(dir_el)
            return
        dt = ET.SubElement(dir_el, "direction-type")
        sc_el = ET.SubElement(dt, "scordatura")
        emitted_ac = 0
        for idx_a, ac_item in enumerate(accords_raw, start=1):
            if not isinstance(ac_item, dict):
                continue
            s_num = int(ac_item.get("string") or idx_a)
            t_step = str(ac_item.get("step") or ac_item.get("tuning_step") or "").strip().upper()
            t_oct = ac_item.get("octave") if ac_item.get("octave") is not None else ac_item.get("tuning_octave")
            t_alt = ac_item.get("alter") if ac_item.get("alter") is not None else ac_item.get("tuning_alter", 0)
            if t_step in ("A", "B", "C", "D", "E", "F", "G") and t_oct is not None:
                ac_el = ET.SubElement(sc_el, "accord", {"string": str(max(1, s_num))})
                ET.SubElement(ac_el, "tuning-step").text = t_step
                try:
                    af = float(t_alt)
                    if abs(af) > 1e-6:
                        ET.SubElement(ac_el, "tuning-alter").text = str(int(af)) if af.is_integer() else str(af)
                except (TypeError, ValueError):
                    pass
                ET.SubElement(ac_el, "tuning-octave").text = str(int(t_oct))
                emitted_ac += 1
        if emitted_ac == 0:
            measure_el.remove(dir_el)
            return
    elif contemporary_extension and dtype in ("accordion_registration", "accordion-registration"):
        dt = ET.SubElement(dir_el, "direction-type")
        ar_el = ET.SubElement(dt, "accordion-registration")
        if d.get("high") or d.get("accordion_high"):
            ET.SubElement(ar_el, "accordion-high")
        mid_v = d.get("middle") if d.get("middle") is not None else d.get("accordion_middle")
        if mid_v is not None:
            try:
                mi = int(mid_v)
                if 1 <= mi <= 3:
                    ET.SubElement(ar_el, "accordion-middle").text = str(mi)
            except (TypeError, ValueError):
                pass
        if d.get("low") or d.get("accordion_low"):
            ET.SubElement(ar_el, "accordion-low")
    elif contemporary_extension and dtype == "symbol":
        smufl_val = str(d.get("smufl") or d.get("val") or "").strip()
        if not smufl_val:
            measure_el.remove(dir_el)
            return
        dt = ET.SubElement(dir_el, "direction-type")
        ET.SubElement(dt, "symbol").text = smufl_val
    elif contemporary_extension and dtype in ("other_direction", "other-direction"):
        txt = str(d.get("text") or d.get("val") or "").strip()
        smufl_val = str(d.get("smufl") or "").strip()
        if not txt and not smufl_val:
            measure_el.remove(dir_el)
            return
        dt = ET.SubElement(dir_el, "direction-type")
        od_attrs: dict[str, str] = {}
        if smufl_val:
            od_attrs["smufl"] = smufl_val
        od_el = ET.SubElement(dt, "other-direction", od_attrs)
        if txt:
            od_el.text = txt
    else:
        measure_el.remove(dir_el)
        return

    if d.get("nav_kind"):
        nk = str(d["nav_kind"]).strip().lower()
        if nk == "dalsegno":
            sound_attrs.setdefault("dalsegno", str(d.get("nav_target") or "segno1"))
        elif nk == "dacapo":
            sound_attrs.setdefault("dacapo", "yes")
        elif nk == "tocoda":
            sound_attrs.setdefault("tocoda", str(d.get("nav_target") or "coda1"))
        elif nk == "coda":
            sound_attrs.setdefault("coda", str(d.get("nav_target") or "coda1"))
        elif nk == "fine":
            sound_attrs.setdefault("fine", "yes")

    if d.get("time_only"):
        sound_attrs.setdefault("time-only", str(d["time_only"]))

    if n_staves > 1:
        ET.SubElement(dir_el, "staff").text = str(staff_num)

    swing_cfg = d.get("sound_swing") if isinstance(d.get("sound_swing"), dict) else None
    if sound_attrs or swing_cfg:
        snd_el = ET.SubElement(dir_el, "sound", sound_attrs)
        if swing_cfg:
            sw_el = ET.SubElement(snd_el, "swing")
            if swing_cfg.get("straight"):
                ET.SubElement(sw_el, "straight")
            else:
                ET.SubElement(sw_el, "first").text = str(int(swing_cfg.get("first") or 2))
                ET.SubElement(sw_el, "second").text = str(int(swing_cfg.get("second") or 1))
                ET.SubElement(sw_el, "swing-type").text = str(swing_cfg.get("swing_type") or "eighth")


def _append_harmony_el(
    measure_el: ET.Element,
    chord_spec: Any,
    *,
    n_staves: int = 1,
    staff_num: int = 1,
    offset_div: int | None = None,
) -> None:
    """Emit a DTD-compliant MusicXML 4.0 <harmony> element from a raw chord string or parsed dict."""
    if not chord_spec:
        return
    if isinstance(chord_spec, str):
        from app.music_techniques import parse_chord_symbol
        parsed = parse_chord_symbol(chord_spec)
    elif isinstance(chord_spec, dict):
        if chord_spec.get("root_step") and chord_spec.get("kind"):
            parsed = chord_spec
        elif chord_spec.get("chord") or chord_spec.get("text"):
            from app.music_techniques import parse_chord_symbol
            parsed = parse_chord_symbol(str(chord_spec.get("chord") or chord_spec.get("text")))
        else:
            parsed = None
    else:
        parsed = None
    if not parsed:
        return

    h_el = ET.SubElement(measure_el, "harmony", {"placement": "above"})
    r_el = ET.SubElement(h_el, "root")
    ET.SubElement(r_el, "root-step").text = str(parsed["root_step"])
    if int(parsed.get("root_alter") or 0) != 0:
        ET.SubElement(r_el, "root-alter").text = str(int(parsed["root_alter"]))

    k_attrs: dict[str, str] = {}
    if parsed.get("kind_text"):
        k_attrs["text"] = str(parsed["kind_text"])
    ET.SubElement(h_el, "kind", k_attrs).text = str(parsed["kind"])

    if parsed.get("bass_step"):
        b_el = ET.SubElement(h_el, "bass")
        ET.SubElement(b_el, "bass-step").text = str(parsed["bass_step"])
        if int(parsed.get("bass_alter") or 0) != 0:
            ET.SubElement(b_el, "bass-alter").text = str(int(parsed["bass_alter"]))

    for dg in (parsed.get("degrees") or []):
        if not isinstance(dg, dict):
            continue
        dg_el = ET.SubElement(h_el, "degree")
        ET.SubElement(dg_el, "degree-value").text = str(int(dg.get("value") or 9))
        ET.SubElement(dg_el, "degree-alter").text = str(int(dg.get("alter") or 0))
        ET.SubElement(dg_el, "degree-type").text = str(dg.get("type") or "add")

    # MusicXML 4.0 <frame> guitar/ukulele chord fret diagram (Band mode / chord charts)
    frame_cfg = chord_spec.get("frame") if isinstance(chord_spec, dict) else parsed.get("frame")
    if isinstance(frame_cfg, dict):
        f_strings = int(frame_cfg.get("frame_strings") or frame_cfg.get("strings") or 6)
        f_frets = int(frame_cfg.get("frame_frets") or frame_cfg.get("frets") or 4)
        f_notes = frame_cfg.get("frame_notes") or frame_cfg.get("notes") or []
        if f_strings >= 1 and f_frets >= 1 and isinstance(f_notes, list) and f_notes:
            fr_el = ET.SubElement(h_el, "frame")
            ET.SubElement(fr_el, "frame-strings").text = str(f_strings)
            ET.SubElement(fr_el, "frame-frets").text = str(f_frets)
            ff_val = frame_cfg.get("first_fret")
            if ff_val is not None and int(ff_val) >= 1:
                ff_attrs: dict[str, str] = {}
                if frame_cfg.get("first_fret_text"):
                    ff_attrs["text"] = str(frame_cfg["first_fret_text"])
                if str(frame_cfg.get("first_fret_location") or "").strip().lower() in ("left", "right"):
                    ff_attrs["location"] = str(frame_cfg["first_fret_location"]).strip().lower()
                ET.SubElement(fr_el, "first-fret", ff_attrs).text = str(int(ff_val))
            for fn in f_notes:
                if not isinstance(fn, dict):
                    continue
                if fn.get("string") is None or fn.get("fret") is None:
                    continue
                fn_el = ET.SubElement(fr_el, "frame-note")
                ET.SubElement(fn_el, "string").text = str(int(fn["string"]))
                ET.SubElement(fn_el, "fret").text = str(int(fn["fret"]))
                if fn.get("fingering") is not None:
                    ET.SubElement(fn_el, "fingering").text = str(fn["fingering"])
                br = str(fn.get("barre") or "").strip().lower()
                if br in ("start", "stop"):
                    ET.SubElement(fn_el, "barre", {"type": br})

    if offset_div is not None and int(offset_div) > 0:
        ET.SubElement(h_el, "offset").text = str(int(offset_div))

    if n_staves > 1:
        ET.SubElement(h_el, "staff").text = str(max(1, min(n_staves, int(staff_num))))


def _append_figured_bass_el(measure_el: ET.Element, fb_cfg: Any, *, divisions: int = 1) -> None:
    """Emit DTD-compliant MusicXML 4.0 <figured-bass> element."""
    if not fb_cfg:
        return
    if isinstance(fb_cfg, (str, int)):
        fb_cfg = {"figures": [{"figure_number": str(fb_cfg)}]}
    if not isinstance(fb_cfg, dict):
        return
    figs = fb_cfg.get("figures")
    if not isinstance(figs, list) or not figs:
        return
    fb_attrs: dict[str, str] = {}
    if fb_cfg.get("parentheses"):
        fb_attrs["parentheses"] = "yes"
    fb_el = ET.SubElement(measure_el, "figured-bass", fb_attrs)
    emitted = 0
    for fg in figs:
        if isinstance(fg, (str, int)):
            fg = {"figure_number": str(fg)}
        if not isinstance(fg, dict):
            continue
        fg_el = ET.SubElement(fb_el, "figure")
        pref = _normalize_accidental(fg.get("prefix"), contemporary=True)
        if pref:
            ET.SubElement(fg_el, "prefix").text = pref
        if fg.get("figure_number") is not None and str(fg["figure_number"]).strip():
            ET.SubElement(fg_el, "figure-number").text = str(fg["figure_number"]).strip()
        suf = str(fg.get("suffix") or "").strip().lower()
        if suf in ("slash", "back-slash", "vertical", "sharp", "flat", "natural", "double-sharp", "flat-flat"):
            ET.SubElement(fg_el, "suffix").text = suf
        ext = fg.get("extend")
        if ext is True:
            ET.SubElement(fg_el, "extend")
        elif isinstance(ext, str) and ext.strip().lower() in ("start", "stop", "continue"):
            ET.SubElement(fg_el, "extend", {"type": ext.strip().lower()})
        emitted += 1
    if emitted == 0:
        measure_el.remove(fb_el)
        return
    if fb_cfg.get("duration_quarters") is not None:
        dq = Fraction(str(fb_cfg["duration_quarters"])).limit_denominator(64)
        ET.SubElement(fb_el, "duration").text = str(max(1, int(round(float(dq * divisions)))))


def _append_direction(
    measure_el: ET.Element,
    d: dict[str, Any],
    n_staves: int,
    default_staff: int = 1,
    active_ts: str | None = None,
    *,
    normalize_playback_terms: bool = True,
    tempo_state: Any = None,
    measure_num: int = 0,
    part_id: str = "",
    term_log: list[dict[str, Any]] | None = None,
    contemporary_extension: bool = False,
) -> None:
    if not isinstance(d, dict):
        return
    d_norm = _normalize_direction_dict(d)
    if normalize_playback_terms and not d.get("skip_normalize"):
        from app.music_techniques import normalize_band_direction, normalize_direction_for_playback

        dirs_out, logs = normalize_direction_for_playback(
            d_norm,
            active_ts=active_ts,
            tempo_state=tempo_state,
            measure_num=measure_num,
            part_id=part_id,
        )
        if term_log is not None and logs:
            term_log.extend(logs)
        for item in dirs_out:
            item_b = normalize_band_direction(item)
            _emit_single_direction(
                measure_el,
                item_b,
                n_staves,
                default_staff=default_staff,
                contemporary_extension=contemporary_extension,
            )
    else:
        _emit_single_direction(
            measure_el,
            d_norm,
            n_staves,
            default_staff=default_staff,
            contemporary_extension=contemporary_extension,
        )


def _append_clef_el(attr_el: ET.Element, clef_code: str | dict[str, Any], staff_num: int | None) -> None:
    sign, line, oct_chg = parse_clef_code(clef_code)
    c_attrs: dict[str, str] = {"number": str(staff_num)} if staff_num is not None else {}
    if isinstance(clef_code, dict):
        sz = str(clef_code.get("size") or "").strip().lower()
        if sz in ("full", "cue", "grace-cue", "large"):
            c_attrs["size"] = sz
        if clef_code.get("after_barline") or clef_code.get("after-barline"):
            c_attrs["after-barline"] = "yes"
        if clef_code.get("additional"):
            c_attrs["additional"] = "yes"
    cl_el = ET.SubElement(attr_el, "clef", c_attrs)
    ET.SubElement(cl_el, "sign").text = sign
    if sign in ("none", "jianpu"):
        pass
    elif sign != "percussion":
        ET.SubElement(cl_el, "line").text = str(line)
    else:
        ET.SubElement(cl_el, "line").text = "2"
    if oct_chg:
        ET.SubElement(cl_el, "clef-octave-change").text = str(oct_chg)


def _spanner_descriptor(raw_d: Any, fallback_staff: int) -> tuple[str, str, int, str] | None:
    """Return (kind, action, staff, subtype_key) for stitchable direction spanners, or None.
    Covers: octave_shift (8va/8vb/15ma), wedge (cresc/dim hairpin), dashes (dim---/accel---/rit---), pedal (line)."""
    if not isinstance(raw_d, dict):
        return None
    nd = _normalize_direction_dict(raw_d)
    dtype = str(nd.get("type") or "").strip().lower()
    st_num = int(nd.get("staff") or fallback_staff)
    if dtype in ("octave_shift", "octave-shift"):
        ot = str(nd.get("shift_type") or nd.get("val") or "").strip().lower()
        sz = str(int(nd.get("size") or 8))
        if ot in ("down", "up"):
            return ("octave_shift", "start", st_num, f"{ot}:{sz}")
        if ot == "stop":
            return ("octave_shift", "stop", st_num, f"*:{sz}")
    elif dtype == "wedge":
        wt = str(nd.get("wedge_type") or nd.get("val") or "").strip().lower()
        w_num = int(nd.get("number") or 1)
        w_kind = "wedge" if w_num == 1 else f"wedge#{w_num}"
        if wt in ("crescendo", "diminuendo"):
            return (w_kind, "start", st_num, wt)
        if wt == "stop":
            return (w_kind, "stop", st_num, "*")
    elif dtype == "dashes":
        dt = str(nd.get("dash_type") or nd.get("val") or "").strip().lower()
        txt = str(nd.get("text") or "").strip().lower().rstrip(".")
        if dt in ("start", "continue"):
            return ("dashes", "start", st_num, txt or "*")
        if dt == "stop":
            return ("dashes", "stop", st_num, "*")
    elif dtype == "bracket":
        bt = str(nd.get("bracket_type") or nd.get("val") or "").strip().lower()
        b_num = int(nd.get("number") or 1)
        b_kind = "bracket" if b_num == 1 else f"bracket#{b_num}"
        txt = str(nd.get("text") or "").strip().lower()
        if bt in ("start", "continue"):
            return (b_kind, "start", st_num, txt or "*")
        if bt == "stop":
            return (b_kind, "stop", st_num, "*")
    elif dtype == "pedal":
        pt = str(nd.get("pedal_type") or nd.get("val") or "").strip().lower()
        if bool(nd.get("line", False)):
            if pt in ("start", "continue", "resume"):
                return ("pedal", "start", st_num, "line")
            if pt in ("stop", "discontinue"):
                return ("pedal", "stop", st_num, "line")
    return None


def _spanner_keys_compatible(stop_sub: str, start_sub: str) -> bool:
    if stop_sub == start_sub or stop_sub == "*" or start_sub == "*":
        return True
    if stop_sub.startswith("*:") and start_sub.endswith(stop_sub[1:]):
        return True
    return False


def _pop_active_spanner(active_sub: dict[tuple[str, int], str], kind: str, st_num: int) -> None:
    if (kind, st_num) in active_sub:
        active_sub.pop((kind, st_num), None)
        return
    # Cross-staff piano voices often start a wedge / octave_shift on staff 2 and stop it on staff 1
    if kind == "octave_shift" or kind == "wedge" or kind.startswith("wedge#"):
        for k_pair in [k for k in active_sub if k[0] == kind]:
            active_sub.pop(k_pair, None)


def _stitch_continuous_spanners(measures: list[dict[str, Any]]) -> None:
    """Merge adjacent bar-end spanner stop + next-bar-start identical spanner into ONE continuous spanner.
    Handles octave_shift (8va/8vb), wedge (cresc/dim), dashes (dim---/accel---/rit---/cresc---), and pedal lines."""
    # Track last opened subtype per (kind, staff) so wedge stop knows whether it was closing cresc vs dim
    active_sub: dict[tuple[str, int], str] = {}

    for i in range(len(measures)):
        m_cur = measures[i]
        m_nxt = measures[i + 1] if (i + 1) < len(measures) else None

        # Scan m_cur to track active spanner subtypes and deduplicate redundant starts when already active
        cleaned_hdrs = []
        for hd in m_cur.get("header_directions") or []:
            desc = _spanner_descriptor(hd, 1)
            if desc and desc[1] == "start":
                key = (desc[0], desc[2])
                if key in active_sub and _spanner_keys_compatible(active_sub[key], desc[3]):
                    continue
                active_sub[key] = desc[3]
            elif desc and desc[1] == "stop":
                _pop_active_spanner(active_sub, desc[0], desc[2])
            cleaned_hdrs.append(hd)
        if m_cur.get("header_directions") is not None:
            m_cur["header_directions"] = cleaned_hdrs

        for v in _iter_measure_voices(m_cur):
            d_st = int(v.get("default_staff") or 1)
            evs = v.get("events") or []
            for e_idx, ev in enumerate(evs):
                es = int(ev.get("staff") or d_st)
                if ev.get("directions_before"):
                    nb = []
                    for d in ev["directions_before"]:
                        desc = _spanner_descriptor(d, es)
                        if desc and desc[1] == "start":
                            key = (desc[0], desc[2])
                            if key in active_sub and _spanner_keys_compatible(active_sub[key], desc[3]):
                                continue
                            active_sub[key] = desc[3]
                        elif desc and desc[1] == "stop":
                            _pop_active_spanner(active_sub, desc[0], desc[2])
                        nb.append(d)
                    ev["directions_before"] = nb
                # Track mid-bar stops on non-last events (or on last event of final measure)
                if (e_idx < len(evs) - 1 or m_nxt is None) and ev.get("directions_after"):
                    for d in ev["directions_after"]:
                        desc = _spanner_descriptor(d, es)
                        if desc and desc[1] == "stop":
                            _pop_active_spanner(active_sub, desc[0], desc[2])

        if m_nxt is None:
            continue

        # Inspect directions_after on the last event of each voice in m_cur
        for v in _iter_measure_voices(m_cur):
            evs = v.get("events") or []
            if not evs:
                continue
            d_staff = int(v.get("default_staff") or 1)
            last_ev = evs[-1]
            es = int(last_ev.get("staff") or d_staff)
            after = list(last_ev.get("directions_after") or [])
            if not after:
                continue

            for ai, raw_d in enumerate(after):
                desc = _spanner_descriptor(raw_d, es)
                if not desc or desc[1] != "stop":
                    continue
                kind, _, st_num, stop_sub = desc
                prev_open_sub = active_sub.get((kind, st_num), stop_sub)

                matched = False
                # 1. Check m_nxt.header_directions
                hdrs = list(m_nxt.get("header_directions") or [])
                for hi, h_raw in enumerate(hdrs):
                    h_desc = _spanner_descriptor(h_raw, 1)
                    if (
                        h_desc
                        and h_desc[0] == kind
                        and h_desc[1] == "start"
                        and h_desc[2] == st_num
                        and _spanner_keys_compatible(prev_open_sub, h_desc[3])
                    ):
                        hdrs.pop(hi)
                        m_nxt["header_directions"] = hdrs
                        matched = True
                        break

                # 2. Check first event's directions_before on matching staff in m_nxt
                if not matched:
                    for vn in _iter_measure_voices(m_nxt):
                        nevs = vn.get("events") or []
                        if not nevs:
                            continue
                        nd_st = int(vn.get("default_staff") or 1)
                        nes = int(nevs[0].get("staff") or nd_st)
                        if nd_st != st_num and nes != st_num:
                            continue
                        bef = list(nevs[0].get("directions_before") or [])
                        for bi, b_raw in enumerate(bef):
                            b_desc = _spanner_descriptor(b_raw, nes)
                            if (
                                b_desc
                                and b_desc[0] == kind
                                and b_desc[1] == "start"
                                and b_desc[2] == st_num
                                and _spanner_keys_compatible(prev_open_sub, b_desc[3])
                            ):
                                bef.pop(bi)
                                nevs[0]["directions_before"] = bef
                                matched = True
                                break
                        if matched:
                            break

                if matched:
                    after[ai] = None
                else:
                    _pop_active_spanner(active_sub, kind, st_num)

            if any(x is None for x in after):
                last_ev["directions_after"] = [x for x in after if x is not None]


def _split_confirmed_2x_measures(measures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically split confirmed 2x missed-barline measures (where Step 3 missed a barline
    so primary voices sum to exact 2*bar_q AND every voice > bar_q has a clean event boundary at bar_q)
    into two exact bar_q measures, preserving cross-bar slurs/ties/wedges and all notes."""
    import copy

    out: list[dict[str, Any]] = []
    active_bar_q: Fraction | None = None
    active_ts_str: str | None = None
    did_split = False

    for m in measures:
        if m.get("time_sig"):
            ts_p = parse_time_sig(m.get("time_sig"))
            if ts_p is not None:
                active_ts_str = str(m["time_sig"])
                active_bar_q = ts_p[2]

        ver = m.get("verification") if isinstance(m.get("verification"), dict) else {}
        if m.get("unmeasured") or active_bar_q is None or active_bar_q <= 0 or ver.get("trust_guard_applied"):
            out.append(m)
            continue

        bar_q = active_bar_q
        voices = [v for v in (m.get("voices") or []) if isinstance(v, dict)]
        if not voices:
            out.append(m)
            continue

        # Check whether this measure is an exact, cleanly splittable 2*bar_q bar
        has_2x_voice = False
        can_split = True
        split_plans: list[tuple[dict[str, Any], str, int]] = []  # (voice, mode, split_idx)

        for v in voices:
            evs = v.get("events") or []
            if len(evs) == 1 and str(evs[0].get("kind") or "").lower() == "measure_rest":
                split_plans.append((v, "dup_mrest", 0))
                continue
            t = Fraction(0)
            split_idx = -1
            for idx, ev in enumerate(evs):
                if ev.get("chord") or ev.get("grace"):
                    continue
                t += event_quarters(ev)
                if t == bar_q and split_idx < 0:
                    # Advance split_idx past any trailing chord notes attached to ev
                    s_i = idx + 1
                    while s_i < len(evs) and evs[s_i].get("chord"):
                        s_i += 1
                    split_idx = s_i
            if t == 2 * bar_q:
                if split_idx < 0:
                    can_split = False
                    break
                has_2x_voice = True
                split_plans.append((v, "split", split_idx))
            elif t == bar_q:
                split_plans.append((v, "first_only", len(evs)))
            else:
                can_split = False
                break

        if not (has_2x_voice and can_split):
            out.append(m)
            continue

        did_split = True
        m_a = copy.deepcopy(m)
        m_b = copy.deepcopy(m)
        m_a["right_barline"] = "regular"
        m_b["left_barline"] = None
        m_b["header_directions"] = []
        # Keep bar-start attributes on bar_A only; keep mid-bar attributes only if needed
        m_b["attributes_changes"] = [
            a for a in (m_b.get("attributes_changes") or [])
            if isinstance(a, dict) and int(a.get("at_event_idx") or 0) > 0
        ]
        if active_ts_str and not m_b.get("time_sig"):
            m_b["time_sig"] = active_ts_str

        voices_a: list[dict[str, Any]] = []
        voices_b: list[dict[str, Any]] = []
        for v_orig, mode, s_idx in split_plans:
            v_a = copy.deepcopy(v_orig)
            if mode == "dup_mrest":
                voices_a.append(v_a)
                voices_b.append(copy.deepcopy(v_orig))
            elif mode == "first_only":
                voices_a.append(v_a)
            elif mode == "split":
                evs_full = v_a.get("events") or []
                v_a["events"] = evs_full[:s_idx]
                v_b = copy.deepcopy(v_orig)
                v_b["events"] = (v_b.get("events") or [])[s_idx:]
                voices_a.append(v_a)
                if v_b["events"]:
                    voices_b.append(v_b)

        m_a["voices"] = voices_a
        m_b["voices"] = voices_b
        out.append(m_a)
        out.append(m_b)

    if did_split and out and int(out[0].get("global_m") or out[0].get("number") or 1) == 1:
        for idx, mm in enumerate(out, start=1):
            mm["global_m"] = idx
            mm["number"] = idx
    return out


def _sanitize_and_renumber_slurs(measures: list[dict[str, Any]], *, max_slur_bars: int = 10) -> None:
    """Guarantee every slur in the compiled MusicXML is:
    1) strictly paired within the SAME voice (no cross-voice hijacking in Sibelius/MuseScore),
    2) at most `max_slur_bars` measures long (any single slur spanning >10 bars is treated as an error and deleted),
    3) assigned a globally collision-free MusicXML number (1..6) across simultaneous voices."""
    open_by_v: dict[int, dict[int, tuple[dict[str, Any], dict[str, Any], int, int]]] = {}
    valid_pairs: list[tuple[int, int, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    all_note_evs: list[dict[str, Any]] = []
    seq = 0

    for m_idx, m in enumerate(measures):
        for v in _iter_measure_voices(m):
            vid = int(v.get("voice") or 1)
            v_open = open_by_v.setdefault(vid, {})
            for ev in v.get("events") or []:
                seq += 1
                is_rest = str(ev.get("kind") or "note").lower() in ("rest", "measure_rest")
                if is_rest:
                    ev.pop("slurs", None)
                    continue
                if ev.get("slurs"):
                    all_note_evs.append(ev)
                    for sl in ev.get("slurs") or []:
                        if isinstance(sl, str):
                            st = sl.strip().lower()
                            if st not in ("start", "stop", "continue"):
                                continue
                            sl = {"type": st, "number": 1}
                        elif not isinstance(sl, dict):
                            continue
                        st = str(sl.get("type") or "").strip().lower()
                        sn = int(sl.get("number") or 1)
                        if st == "stop":
                            matched_n = sn if sn in v_open else (next(reversed(v_open)) if v_open else None)
                            if matched_n is not None:
                                st_ev, st_sl, st_m_idx, st_seq = v_open.pop(matched_n)
                                if (m_idx - st_m_idx + 1) <= max_slur_bars:
                                    valid_pairs.append((st_seq, seq, st_ev, st_sl, ev, dict(sl)))
                        elif st == "start":
                            if sn in v_open:
                                _, _, prev_m_idx, _ = v_open[sn]
                                if prev_m_idx < m_idx:
                                    v_open.pop(sn, None)
                                else:
                                    free_n = 1
                                    while free_n in v_open:
                                        free_n += 1
                                    sn = free_n
                            v_open[sn] = (ev, dict(sl), m_idx, seq)

    # Clear all raw slur lists and re-emit only validated, collision-free pairs
    for ev in all_note_evs:
        ev["slurs"] = []

    valid_pairs.sort(key=lambda t: (t[0], t[1]))
    # Interval coloring over MusicXML slur numbers 1..6 (track end_seq of each number)
    slot_end: dict[int, int] = {n: -1 for n in range(1, 7)}
    for st_seq, end_seq, st_ev, st_sl, end_ev, end_sl in valid_pairs:
        chosen = None
        for n in range(1, 7):
            if slot_end[n] < st_seq:
                chosen = n
                break
        if chosen is None:
            chosen = min(range(1, 7), key=lambda n: slot_end[n])
        slot_end[chosen] = end_seq
        st_sl["type"] = "start"
        st_sl["number"] = chosen
        end_sl["type"] = "stop"
        end_sl["number"] = chosen
        st_ev.setdefault("slurs", []).append(st_sl)
        end_ev.setdefault("slurs", []).append(end_sl)


def _clean_lyric_text(txt: str, syllabic: str) -> str:
    """Strip redundant leading/trailing hyphens when MusicXML syllabic already encodes hyphenation."""
    s = str(txt or "").strip()
    if not s or s in ("-", "–", "—", "_"):
        return ""
    if syllabic in ("begin", "middle") and s.endswith("-") and len(s) > 1:
        s = s[:-1].rstrip()
    if syllabic in ("middle", "end") and s.startswith("-") and len(s) > 1:
        s = s[1:].lstrip()
    return s


def _sanitize_lyrics(measures: list[dict[str, Any]]) -> None:
    """Ensure lyrics appear only on primary note events, strip stray hyphens, close dangling melisma extends,
    and close any unclosed trailing 'begin'/'middle' syllabic hyphen so MuseScore/Sibelius never draws endless dashes."""
    open_ext: dict[tuple[int, str], dict[str, Any]] = {}
    open_hyph: dict[tuple[int, str], dict[str, Any]] = {}

    def _close_dangling_hyph(k: tuple[int, str]) -> None:
        prev = open_hyph.pop(k, None)
        if prev is not None:
            prev["syllabic"] = "single" if prev.get("syllabic") == "begin" else "end"

    for m in measures:
        for v in _iter_measure_voices(m):
            vid = int(v.get("voice") or 1)
            for ev in v.get("events") or []:
                is_rest = str(ev.get("kind") or "note").lower() in ("rest", "measure_rest")
                if is_rest or ev.get("chord"):
                    ev.pop("lyrics", None)
                    continue
                raw_lyrs = ev.get("lyrics")
                if not isinstance(raw_lyrs, list) or not raw_lyrs:
                    continue
                cleaned_lyrs: list[Any] = []
                for l_idx, lyr in enumerate(raw_lyrs, start=1):
                    if isinstance(lyr, str):
                        t = lyr.strip()
                        if t and t not in ("-", "_"):
                            _close_dangling_hyph((vid, str(l_idx)))
                            cleaned_lyrs.append(t)
                        continue
                    if not isinstance(lyr, dict):
                        continue
                    lc = dict(lyr)
                    lnum = str(lc.get("number") or l_idx)
                    lc["number"] = lnum
                    syl = str(lc.get("syllabic") or "single").strip().lower()
                    if syl not in ("single", "begin", "middle", "end"):
                        syl = "single"
                    lc["syllabic"] = syl
                    if lc.get("text") is not None:
                        lc["text"] = _clean_lyric_text(str(lc["text"]), syl)

                    ext = lc.get("extend")
                    ext_t = str(ext).strip().lower() if isinstance(ext, str) else ("start" if ext is True else "")
                    key = (vid, lnum)
                    if ext_t == "start":
                        if key in open_ext:
                            open_ext[key]["extend"] = True
                        open_ext[key] = lc
                        lc["extend"] = "start"
                    elif ext_t == "continue":
                        if key in open_ext:
                            lc["extend"] = "continue"
                        else:
                            lc.pop("extend", None)
                    elif ext_t == "stop":
                        if key in open_ext:
                            open_ext.pop(key, None)
                            lc["extend"] = "stop"
                        else:
                            lc.pop("extend", None)
                    elif ext is True:
                        lc["extend"] = True
                    else:
                        lc.pop("extend", None)

                    has_parts = isinstance(lc.get("parts"), list) and any(
                        isinstance(pt, dict) and str(pt.get("text") or "").strip() for pt in lc["parts"]
                    )
                    if lc.get("text") or has_parts or lc.get("extend") or lc.get("laughing") or lc.get("humming"):
                        # Track open hyphenation strictly on text-bearing lyrics (melisma-only continuation keeps it open)
                        if lc.get("text") and not has_parts:
                            if syl == "begin":
                                _close_dangling_hyph(key)
                                open_hyph[key] = lc
                            elif syl == "middle":
                                if key in open_hyph:
                                    open_hyph[key] = lc
                                else:
                                    lc["syllabic"] = "begin"
                                    open_hyph[key] = lc
                            elif syl == "end":
                                if key in open_hyph:
                                    open_hyph.pop(key, None)
                                else:
                                    lc["syllabic"] = "single"
                            else:
                                _close_dangling_hyph(key)
                        cleaned_lyrs.append(lc)
                ev["lyrics"] = cleaned_lyrs

    for dangling in open_ext.values():
        dangling["extend"] = True
    for k in list(open_hyph.keys()):
        _close_dangling_hyph(k)


def _append_lyric_el(
    note_el: ET.Element,
    lyr: Any,
    default_idx: int,
    *,
    contemporary_extension: bool = False,
) -> None:
    """Emit a DTD-compliant MusicXML 4.0 <lyric> element supporting multi-language UTF-8, elision, melisma <extend/>,
    and contemporary <laughing/> / <humming/> / <end-line/> / <end-paragraph/>."""
    if isinstance(lyr, str):
        t = lyr.strip()
        if not t:
            return
        l_el = ET.SubElement(note_el, "lyric", {"number": str(default_idx)})
        ET.SubElement(l_el, "syllabic").text = "single"
        ET.SubElement(l_el, "text").text = t
        return

    if not isinstance(lyr, dict):
        return

    lnum = str(lyr.get("number") or default_idx)
    parts = lyr.get("parts") if isinstance(lyr.get("parts"), list) else None
    text_s = str(lyr.get("text") or "").strip()
    ext = lyr.get("extend")
    ext_t = str(ext).strip().lower() if isinstance(ext, str) else ("bare" if ext is True else "")
    is_laughing = contemporary_extension and bool(lyr.get("laughing"))
    is_humming = contemporary_extension and bool(lyr.get("humming")) and not is_laughing

    valid_parts = [pt for pt in (parts or []) if isinstance(pt, dict) and str(pt.get("text") or "").strip()]
    if not text_s and not valid_parts and not ext_t and not is_laughing and not is_humming:
        return

    l_attrs = {"number": lnum}
    if lyr.get("name"):
        l_attrs["name"] = str(lyr["name"])
    l_pl = str(lyr.get("placement") or "").strip().lower()
    if l_pl in ("above", "below"):
        l_attrs["placement"] = l_pl
    l_el = ET.SubElement(note_el, "lyric", l_attrs)

    if is_laughing:
        ET.SubElement(l_el, "laughing")
    elif is_humming:
        ET.SubElement(l_el, "humming")
    else:
        if valid_parts:
            for pi, pt in enumerate(valid_parts):
                if pi > 0:
                    el_el = ET.SubElement(l_el, "elision")
                    el_el.text = str(pt.get("elision_char") or lyr.get("elision_char") or "‿")
                psyl = str(pt.get("syllabic") or "single").strip().lower()
                if psyl not in ("single", "begin", "middle", "end"):
                    psyl = "single"
                ptxt = _clean_lyric_text(str(pt.get("text") or ""), psyl)
                if ptxt:
                    ET.SubElement(l_el, "syllabic").text = psyl
                    ET.SubElement(l_el, "text").text = ptxt
        elif text_s:
            syl = str(lyr.get("syllabic") or "single").strip().lower()
            if syl not in ("single", "begin", "middle", "end"):
                syl = "single"
            cleaned = _clean_lyric_text(text_s, syl)
            if cleaned:
                ET.SubElement(l_el, "syllabic").text = syl
                ET.SubElement(l_el, "text").text = cleaned

        if ext_t in ("start", "continue", "stop"):
            ET.SubElement(l_el, "extend", {"type": ext_t})
        elif ext_t == "bare":
            ET.SubElement(l_el, "extend")

    if contemporary_extension and lyr.get("end_line"):
        ET.SubElement(l_el, "end-line")
    if contemporary_extension and lyr.get("end_paragraph"):
        ET.SubElement(l_el, "end-paragraph")


def _is_octave_shift_dir(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    nd = _normalize_direction_dict(d)
    return str(nd.get("type") or "").lower() in ("octave_shift", "octave-shift")


def _update_octave_shift_state(d: dict[str, Any], active_oct_shift: dict[int, int], default_staff: int) -> None:
    """Track active sounding-octave offset per staff: 8va (type='down', size=8) -> +1 octave sounding."""
    if not isinstance(d, dict):
        return
    nd = _normalize_direction_dict(d)
    if str(nd.get("type") or "").lower() not in ("octave_shift", "octave-shift"):
        return
    st_num = int(nd.get("staff") or default_staff)
    ot = str(nd.get("shift_type") or nd.get("val") or "").strip().lower()
    sz = int(nd.get("size") or 8)
    oct_delta = 2 if sz >= 15 else 1
    if ot == "down":
        # MusicXML 'down' = 8va (written down 1 octave, sounds UP 1 octave)
        active_oct_shift[st_num] = oct_delta
    elif ot == "up":
        # MusicXML 'up' = 8vb (written up 1 octave, sounds DOWN 1 octave)
        active_oct_shift[st_num] = -oct_delta
    elif ot == "stop":
        if active_oct_shift.get(st_num, 0) != 0:
            active_oct_shift[st_num] = 0
        else:
            # Cross-staff safety: if stop arrived on another staff, clear any lingering shift on matching sign
            for k in list(active_oct_shift.keys()):
                if active_oct_shift[k] != 0:
                    active_oct_shift[k] = 0


def _append_note_el(
    measure_el: ET.Element,
    ev: dict[str, Any],
    divisions: int,
    voice_id: int,
    default_staff: int,
    n_staves: int,
    is_unpitched_part: bool,
    bar_expected_q: Fraction | None,
    *,
    single_voice_on_staff: bool = True,
    octave_shift_offset: int = 0,
    part_id: str = "P1",
    is_drum_kit: bool = False,
    active_play_mute: str | None = None,
    active_inst_id: str | None = None,
    inherited_tremolo_type: str | None = None,
    contemporary_extension: bool = False,
) -> int:
    """Emit a single <note> element and return how many divisions the time cursor advances."""
    from app.music_techniques import normalize_band_note_technique

    note_attrs: dict[str, str] = {}
    if ev.get("time_only"):
        note_attrs["time-only"] = str(ev["time_only"])
    note_el = ET.SubElement(measure_el, "note", note_attrs)
    is_grace = bool(ev.get("grace"))
    is_cue = bool(ev.get("cue"))
    is_chord = bool(ev.get("chord"))
    kind = str(ev.get("kind") or "note").strip().lower()
    staff_num = max(1, min(n_staves, int(ev.get("staff") or default_staff)))

    # Expand Band note-level shorthand techniques (e.g. 'C'->bend, 'H'->hammer-on, 'ブラッシング'->notehead x)
    extra_band_ops: list[dict[str, Any]] = []
    for bt in (ev.get("band_techniques") or []):
        extra_band_ops.extend(normalize_band_note_technique(bt))

    if is_grace:
        g_attrs: dict[str, str] = {}
        if ev.get("grace_slash"):
            g_attrs["slash"] = "yes"
        if ev.get("after_grace"):
            g_attrs["steal-time-previous"] = "25"
        ET.SubElement(note_el, "grace", g_attrs)

    if is_cue:
        ET.SubElement(note_el, "cue")

    if is_chord and kind != "rest":
        ET.SubElement(note_el, "chord")

    if kind == "measure_rest":
        ET.SubElement(note_el, "rest", {"measure": "yes"})
        q = Fraction(str(ev["measure_quarters"])) if ev.get("measure_quarters") is not None else (bar_expected_q or Fraction(4, 1))
        dur_int = max(1, int(round(float(q * divisions))))
        ET.SubElement(note_el, "duration").text = str(dur_int)
        ET.SubElement(note_el, "voice").text = str(voice_id)
        if n_staves > 1:
            ET.SubElement(note_el, "staff").text = str(staff_num)
        mr_ferm = ev.get("fermata")
        if not mr_ferm:
            for _src_k in ("articulations", "ornaments"):
                if any(str(x).strip().lower() == "fermata" for x in (ev.get(_src_k) or [])):
                    mr_ferm = True
                    break
        if mr_ferm:
            not_el = ET.SubElement(note_el, "notations")
            f_shape = str(mr_ferm).strip().lower()
            f_el = ET.SubElement(not_el, "fermata", {"type": "upright"})
            if f_shape in VALID_FERMATA_SHAPES:
                f_el.text = f_shape
        return dur_int

    drum_inst_id: str | None = None
    drum_default_nh: str | None = None
    if kind == "rest":
        r_el = ET.SubElement(note_el, "rest")
        if ev.get("display_step") and ev.get("display_octave") is not None:
            ET.SubElement(r_el, "display-step").text = str(ev["display_step"]).upper()
            ET.SubElement(r_el, "display-octave").text = str(int(ev["display_octave"]))
    elif is_drum_kit or ev.get("drum_piece"):
        _dk, d_midi, d_step, d_oct, d_nh, _d_nm, _d_vc = resolve_drum_piece(
            ev.get("drum_piece"),
            display_pitch=str(ev.get("unpitched_display") or ev.get("pitch") or ""),
            notehead=str(ev.get("notehead") or "") if isinstance(ev.get("notehead"), str) else None,
        )
        up_el = ET.SubElement(note_el, "unpitched")
        ET.SubElement(up_el, "display-step").text = d_step
        ET.SubElement(up_el, "display-octave").text = str(d_oct)
        drum_inst_id = f"{part_id}-D{d_midi}"
        drum_default_nh = d_nh
    elif is_unpitched_part or ev.get("unpitched") or ev.get("unpitched_display"):
        up_el = ET.SubElement(note_el, "unpitched")
        disp = str(ev.get("unpitched_display") or "B4")
        try:
            d_step, _, d_oct = parse_pitch(disp)
        except ValueError:
            d_step, d_oct = "B", 4
        ET.SubElement(up_el, "display-step").text = d_step
        ET.SubElement(up_el, "display-octave").text = str(d_oct)
    else:
        p_str = str(ev.get("pitch") or "C4")
        try:
            step, alter, octave = parse_pitch(p_str)
        except ValueError:
            step, alter, octave = "C", 0.0, 4
        # Guard: if an agent wrote pitch="E5" + accidental="flat-flat" (omitting bb/# from pitch string),
        # reconcile <alter> from the explicit printed accidental so playback & notation stay consistent.
        _acc_rec = _normalize_accidental(ev.get("accidental"), contemporary=contemporary_extension)
        if contemporary_extension and ev.get("alter") is not None:
            try:
                alter = float(ev["alter"])
            except (TypeError, ValueError):
                pass
        elif abs(alter) < 1e-6 and _acc_rec in (
            "sharp", "flat", "flat-flat", "double-sharp",
            "triple-sharp", "triple-flat",
            "quarter-sharp", "quarter-flat", "three-quarters-sharp", "three-quarters-flat",
        ):
            _rec_map = {
                "sharp": 1.0, "flat": -1.0, "flat-flat": -2.0, "double-sharp": 2.0,
                "triple-sharp": 3.0, "triple-flat": -3.0,
                "quarter-sharp": 0.5, "quarter-flat": -0.5,
                "three-quarters-sharp": 1.5, "three-quarters-flat": -1.5,
            }
            if contemporary_extension or _acc_rec in ("sharp", "flat", "flat-flat", "double-sharp"):
                alter = _rec_map[_acc_rec]
        if octave_shift_offset:
            octave = max(0, min(9, octave + int(octave_shift_offset)))
        p_el = ET.SubElement(note_el, "pitch")
        ET.SubElement(p_el, "step").text = step
        if abs(alter) > 1e-6:
            ET.SubElement(p_el, "alter").text = str(int(alter)) if float(alter).is_integer() else str(alter)
        ET.SubElement(p_el, "octave").text = str(octave)

    trem_marks, trem_type = parse_tremolo(ev)
    if is_chord and inherited_tremolo_type in ("start", "stop") and trem_type not in ("start", "stop"):
        trem_type = inherited_tremolo_type

    # Duration (omitted for grace notes)
    dur_advance = 0
    if not is_grace:
        ev_for_dur = dict(ev)
        ev_for_dur["chord"] = False
        if trem_type in ("start", "stop"):
            ev_for_dur["tremolo_type"] = trem_type
        q_self = event_quarters(ev_for_dur)
        dur_int = max(1, int(round(float(q_self * divisions))))
        ET.SubElement(note_el, "duration").text = str(dur_int)
        if not is_chord:
            dur_advance = dur_int

    raw_ties_objs: list[tuple[str, str | None]] = []
    ev_tie_lt = str(ev.get("tie_line_type") or "").strip().lower()
    if ev_tie_lt not in VALID_LINE_TYPES:
        ev_tie_lt = ""
    for t_raw in (ev.get("ties") or []):
        if isinstance(t_raw, dict):
            tt = str(t_raw.get("type") or "").strip().lower()
            tlt = str(t_raw.get("line_type") or t_raw.get("line-type") or ev_tie_lt).strip().lower()
        else:
            tt = str(t_raw).strip().lower()
            tlt = ev_tie_lt
        if tt in ("let-ring", "let_ring", "lv", "l.v."):
            tt = "let-ring"
        if tt:
            raw_ties_objs.append((tt, tlt if tlt in VALID_LINE_TYPES else None))
    ties = [tt for tt, _ in raw_ties_objs if tt in ("start", "stop")]
    visual_ties: list[tuple[str, str | None]] = [
        (tt, tlt) for tt, tlt in raw_ties_objs if tt in ("start", "stop", "continue", "let-ring")
    ]
    if ev.get("let_ring") and not any(tt == "let-ring" for tt, _ in visual_ties) and kind != "rest":
        visual_ties.append(("let-ring", ev_tie_lt or None))
    for t_type in ties:
        ET.SubElement(note_el, "tie", {"type": t_type})

    # <instrument id="..."> MUST follow <tie> and precede <voice> per MusicXML 4.0 DTD!
    eff_inst_id = drum_inst_id or (active_inst_id if (kind != "rest" and active_inst_id) else None)
    if eff_inst_id and kind != "rest":
        ET.SubElement(note_el, "instrument", {"id": eff_inst_id})

    ET.SubElement(note_el, "voice").text = str(voice_id)

    ntype = str(ev.get("type") or "quarter").strip().lower()
    _valid_ntypes = (
        ("maxima", "long", "breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th", "256th", "512th", "1024th")
        if contemporary_extension
        else ("breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th", "256th")
    )
    if ntype not in _valid_ntypes:
        ntype = "quarter"
    ET.SubElement(note_el, "type").text = ntype

    for _ in range(max(0, min(3, int(ev.get("dots") or 0)))):
        ET.SubElement(note_el, "dot")

    raw_acc = ev.get("accidental")
    acc = _normalize_accidental(raw_acc, contemporary=contemporary_extension)
    if acc and kind != "rest" and not is_unpitched_part and not is_drum_kit:
        acc_attrs: dict[str, str] = {}
        acc_d = raw_acc if isinstance(raw_acc, dict) else {}
        if ev.get("accidental_cautionary") or acc_d.get("cautionary"):
            acc_attrs["cautionary"] = "yes"
        if ev.get("accidental_parentheses") or acc_d.get("parentheses"):
            acc_attrs["parentheses"] = "yes"
        if ev.get("accidental_bracket") or acc_d.get("bracket"):
            acc_attrs["bracket"] = "yes"
        if contemporary_extension:
            acc_smufl = str(ev.get("accidental_smufl") or acc_d.get("smufl") or "").strip()
            if acc_smufl:
                acc_attrs["smufl"] = acc_smufl
        ET.SubElement(note_el, "accidental", acc_attrs).text = acc

    tups_raw = ev.get("tuplets")
    tup = ev.get("tuplet")
    active_tups: list[dict[str, Any]] = []
    if isinstance(tups_raw, list) and tups_raw:
        active_tups = [t for t in tups_raw if isinstance(t, dict)]
    elif isinstance(tup, dict):
        active_tups = [tup]
    valid_ratio_tups = [
        t for t in active_tups
        if int(t.get("actual") or 0) > 0 and int(t.get("normal") or 0) > 0
    ]
    if valid_ratio_tups:
        comb_ratio = Fraction(1, 1)
        for td in valid_ratio_tups:
            comb_ratio *= Fraction(int(td["actual"]), int(td["normal"]))
        tm = ET.SubElement(note_el, "time-modification")
        ET.SubElement(tm, "actual-notes").text = str(comb_ratio.numerator)
        ET.SubElement(tm, "normal-notes").text = str(comb_ratio.denominator)
        nt_emit = ev.get("tuplet_normal_type") or (valid_ratio_tups[0].get("normal_type") if len(valid_ratio_tups) == 1 else None)
        if nt_emit:
            ET.SubElement(tm, "normal-type").text = str(nt_emit)
        nd_emit = ev.get("tuplet_normal_dots")
        if nd_emit is None and len(valid_ratio_tups) == 1:
            nd_emit = valid_ratio_tups[0].get("normal_dots")
        for _ in range(max(0, min(3, int(nd_emit or 0)))):
            ET.SubElement(tm, "normal-dot")
    elif trem_type in ("start", "stop") and not is_grace and kind != "rest":
        tm = ET.SubElement(note_el, "time-modification")
        ET.SubElement(tm, "actual-notes").text = "2"
        ET.SubElement(tm, "normal-notes").text = "1"

    stem = str(ev.get("stem") or "").strip().lower()
    if stem in ("up", "down", "none", "double") and kind != "rest":
        ET.SubElement(note_el, "stem").text = stem

    nh_shape, nh_filled, nh_parens = _normalize_notehead(ev)
    if not nh_shape and drum_default_nh and drum_default_nh != "normal":
        nh_shape = drum_default_nh
    for op in extra_band_ops:
        if op.get("kind") == "notehead" and op.get("value"):
            nh_shape = str(op["value"])
        elif op.get("kind") == "harmonic" and op.get("notehead") and not nh_shape:
            nh_shape = str(op["notehead"])
    nh_smufl = ""
    if contemporary_extension:
        raw_nh = ev.get("notehead")
        nh_smufl = str(ev.get("notehead_smufl") or (raw_nh.get("smufl") if isinstance(raw_nh, dict) else "") or "").strip()
        if nh_smufl and not nh_shape:
            nh_shape = "other"
    if nh_shape and kind != "rest":
        nh_attrs: dict[str, str] = {}
        if nh_filled is not None:
            nh_attrs["filled"] = "yes" if nh_filled else "no"
        if nh_parens is not None:
            nh_attrs["parentheses"] = "yes" if nh_parens else "no"
        if nh_smufl:
            nh_attrs["smufl"] = nh_smufl
        if nh_shape != "normal" or nh_attrs:
            ET.SubElement(note_el, "notehead", nh_attrs).text = nh_shape

    if contemporary_extension and kind != "rest" and ev.get("notehead_text"):
        nht_raw = ev["notehead_text"]
        nht_el = ET.SubElement(note_el, "notehead-text")
        if isinstance(nht_raw, dict):
            if nht_raw.get("display_text"):
                ET.SubElement(nht_el, "display-text").text = str(nht_raw["display_text"])
            if nht_raw.get("accidental_text"):
                ET.SubElement(nht_el, "accidental-text").text = str(nht_raw["accidental_text"])
        else:
            ET.SubElement(nht_el, "display-text").text = str(nht_raw)

    if n_staves > 1:
        ET.SubElement(note_el, "staff").text = str(staff_num)

    beams = ev.get("beams")
    raw_beam_fan = ev.get("beam_fan") if contemporary_extension else None
    _FAN_MAP = {"accel": "accel", "accelerate": "accel", "rit": "rit", "ritardando": "rit", "decel": "rit", "none": "none"}
    if isinstance(beams, dict) and not is_chord and kind != "rest":
        for b_num, b_val in sorted(beams.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 99):
            b_fan: str | None = None
            if isinstance(b_val, dict):
                bv = str(b_val.get("value") or b_val.get("type") or "").strip().lower()
                if contemporary_extension and b_val.get("fan"):
                    b_fan = _FAN_MAP.get(str(b_val["fan"]).strip().lower())
            else:
                bv = str(b_val).strip().lower()
            if contemporary_extension and b_fan is None and raw_beam_fan is not None and bv in ("begin", "continue"):
                if isinstance(raw_beam_fan, dict):
                    fv = raw_beam_fan.get(str(b_num)) or raw_beam_fan.get(int(b_num) if str(b_num).isdigit() else b_num)
                    if fv:
                        b_fan = _FAN_MAP.get(str(fv).strip().lower())
                elif bv == "begin":
                    b_fan = _FAN_MAP.get(str(raw_beam_fan).strip().lower())
            if bv in ("begin", "continue", "end", "forward hook", "backward hook"):
                b_attrs: dict[str, str] = {"number": str(b_num)}
                if b_fan:
                    b_attrs["fan"] = b_fan
                ET.SubElement(note_el, "beam", b_attrs).text = bv

    # Notations block
    slurs: list[dict[str, Any]] = []
    for _sl in (ev.get("slurs") or []):
        if isinstance(_sl, dict) and _sl.get("type") in ("start", "stop", "continue"):
            slurs.append(_sl)
        elif isinstance(_sl, str) and _sl.strip().lower() in ("start", "stop", "continue"):
            slurs.append({"type": _sl.strip().lower(), "number": 1})

    arts: list[Any] = []
    for a_raw in (ev.get("articulations") or []):
        if isinstance(a_raw, dict):
            at = str(a_raw.get("type") or "").strip().lower()
            if at in VALID_ARTICULATIONS or (contemporary_extension and at == "other-articulation"):
                arts.append(a_raw)
        else:
            al = str(a_raw).strip().lower()
            if al in VALID_ARTICULATIONS:
                arts.append(al)

    allowed_techs = (VALID_TECHNICAL | CONTEMPORARY_EXTRA_TECHNICAL) if contemporary_extension else VALID_TECHNICAL
    techs: list[Any] = [t for t in (ev.get("technical") or [])]
    # Direct TAB string & fret fields on event
    if ev.get("string") is not None and not any(isinstance(t, dict) and t.get("type") == "string" for t in techs):
        techs.append({"type": "string", "text": str(int(ev["string"]))})
    if ev.get("fret") is not None and not any(isinstance(t, dict) and t.get("type") == "fret" for t in techs):
        techs.append({"type": "fret", "text": str(int(ev["fret"]))})
    # Also accept technical items accidentally put into articulations by VLM
    for a in (ev.get("articulations") or []):
        if isinstance(a, str):
            al = a.strip().lower()
            if al in allowed_techs and al not in techs:
                techs.append(al)

    allowed_orns = (VALID_ORNAMENTS | CONTEMPORARY_EXTRA_ORNAMENTS) if contemporary_extension else VALID_ORNAMENTS
    orns: list[Any] = []
    for _o_raw in list(ev.get("ornaments") or []) + list(ev.get("articulations") or []):
        if isinstance(_o_raw, dict):
            _ot = str(_o_raw.get("type") or "").strip().lower()
            if _ot == "trill":
                _ot = "trill-mark"
            if _ot in allowed_orns:
                orns.append(dict(_o_raw, type=_ot))
        else:
            _ol = str(_o_raw).strip().lower()
            if _ol == "trill":
                _ol = "trill-mark"
            if _ol in allowed_orns and _ol not in orns:
                orns.append(_ol)
    orn_acc = _normalize_accidental(ev.get("ornament_accidental"), contemporary=contemporary_extension)
    trill = ev.get("trill")
    if trill is True:
        trill = "single"
    emit_tremolo = (trem_marks is not None) and (not is_chord) and (kind != "rest")
    gliss = ev.get("glissando")
    slide_val = ev.get("slide")
    wavy_val = ev.get("wavy_line")
    fermata = ev.get("fermata")
    if not fermata:
        for _src_k in ("articulations", "ornaments"):
            if any(isinstance(x, str) and x.strip().lower() == "fermata" for x in (ev.get(_src_k) or [])):
                fermata = True
                break
    arpeggiate = ev.get("arpeggiate")
    non_arpeggiate = ev.get("non_arpeggiate")
    raw_acc_marks = ev.get("accidental_mark")
    acc_marks: list[Any] = []
    if raw_acc_marks:
        acc_marks = raw_acc_marks if isinstance(raw_acc_marks, list) else [raw_acc_marks]
    other_notations: list[Any] = []
    if contemporary_extension and ev.get("other_notation"):
        raw_on = ev["other_notation"]
        other_notations = raw_on if isinstance(raw_on, list) else [raw_on]
    ev_play_mute = str(ev.get("play_mute") or active_play_mute or "").strip().lower()

    for op in extra_band_ops:
        ok = op.get("kind")
        if ok == "bend":
            techs.append({
                "type": "bend",
                "bend_alter": op.get("bend_alter", 2.0),
                "pre_bend": bool(op.get("pre_bend")),
                "release": bool(op.get("release")),
            })
        elif ok in ("hammer-on", "pull-off"):
            techs.append({"type": ok, "action": op.get("action", "start"), "text": op.get("text") or ("H" if ok == "hammer-on" else "P")})
        elif ok == "tap":
            techs.append({"type": "tap", "text": op.get("text") or "T"})
        elif ok == "harmonic":
            techs.append({"type": "harmonic", "harmonic_type": op.get("harmonic_type", "natural")})
        elif ok == "slide" and not slide_val:
            slide_val = op.get("action", "start")
        elif ok == "wavy-line" and not wavy_val:
            wavy_val = op.get("action", "start")
        elif ok == "play_mute" and op.get("value"):
            ev_play_mute = str(op["value"])

    tup_notations = [
        (t_idx, td)
        for t_idx, td in enumerate(active_tups, start=1)
        if str(td.get("action") or "").strip().lower() in ("start", "stop")
    ]
    has_tup_not = bool(tup_notations)
    is_nested_tup = len(active_tups) > 1

    note_dyns: list[str] = []
    if contemporary_extension and ev.get("dynamics"):
        raw_nd = ev["dynamics"]
        for d_it in (raw_nd if isinstance(raw_nd, list) else [raw_nd]):
            ds = str(d_it).strip().lower()
            if ds:
                note_dyns.append(ds)

    if any((
        visual_ties, slurs, has_tup_not, gliss, slide_val, trill, emit_tremolo,
        wavy_val, orns, orn_acc, techs, arts, note_dyns, fermata, arpeggiate,
        non_arpeggiate, acc_marks, other_notations,
    )):
        not_el = ET.SubElement(note_el, "notations")
        for t_type, t_lt in visual_ties:
            t_attrs = {"type": t_type}
            if t_lt in VALID_LINE_TYPES:
                t_attrs["line-type"] = t_lt
            ET.SubElement(not_el, "tied", t_attrs)
        for sl in slurs:
            sl_attrs = {"type": str(sl["type"]), "number": str(sl.get("number", 1))}
            if not single_voice_on_staff and sl["type"] == "start" and sl.get("placement") in ("above", "below"):
                sl_attrs["placement"] = str(sl["placement"])
            sl_lt = str(sl.get("line_type") or sl.get("line-type") or "").strip().lower()
            if sl_lt in VALID_LINE_TYPES:
                sl_attrs["line-type"] = sl_lt
            ET.SubElement(not_el, "slur", sl_attrs)
        for t_idx, td in tup_notations:
            t_act = str(td["action"]).strip().lower()
            ta: dict[str, str] = {"type": t_act, "number": str(td.get("number", t_idx))}
            if t_act == "start":
                ta["bracket"] = "yes" if td.get("bracket", True) else "no"
                if td.get("placement") in ("above", "below"):
                    ta["placement"] = str(td["placement"])
                if td.get("show_number") in ("actual", "both", "none"):
                    ta["show-number"] = str(td["show_number"])
            t_el = ET.SubElement(not_el, "tuplet", ta)
            if t_act == "start" and (is_nested_tup or td.get("show_actual")) and int(td.get("actual") or 0) > 0 and int(td.get("normal") or 0) > 0:
                ta_el = ET.SubElement(t_el, "tuplet-actual")
                ET.SubElement(ta_el, "tuplet-number").text = str(int(td["actual"]))
                if td.get("actual_type") or td.get("normal_type"):
                    ET.SubElement(ta_el, "tuplet-type").text = str(td.get("actual_type") or td["normal_type"])
                tn_el = ET.SubElement(t_el, "tuplet-normal")
                ET.SubElement(tn_el, "tuplet-number").text = str(int(td["normal"]))
                if td.get("normal_type"):
                    ET.SubElement(tn_el, "tuplet-type").text = str(td["normal_type"])
        if isinstance(gliss, dict) and contemporary_extension:
            gt = str(gliss.get("type") or "").strip().lower()
            if gt in ("start", "stop"):
                gl_lt = str(gliss.get("line_type") or gliss.get("line-type") or "wavy").strip().lower()
                if gl_lt not in ("solid", "dashed", "dotted", "wavy"):
                    gl_lt = "wavy"
                gl_attrs = {"type": gt, "line-type": gl_lt, "number": str(gliss.get("number", 1))}
                gl_el = ET.SubElement(not_el, "glissando", gl_attrs)
                if gliss.get("text"):
                    gl_el.text = str(gliss["text"])
        elif gliss in ("start", "stop"):
            ET.SubElement(not_el, "glissando", {"type": str(gliss), "line-type": "wavy"})
        if isinstance(slide_val, dict) and contemporary_extension:
            st_s = str(slide_val.get("type") or "").strip().lower()
            if st_s in ("start", "stop"):
                sl_lt = str(slide_val.get("line_type") or slide_val.get("line-type") or "solid").strip().lower()
                if sl_lt not in ("solid", "dashed", "dotted", "wavy"):
                    sl_lt = "solid"
                sl_attrs_s = {"type": st_s, "line-type": sl_lt, "number": str(slide_val.get("number", 1))}
                sl_el_s = ET.SubElement(not_el, "slide", sl_attrs_s)
                if slide_val.get("text"):
                    sl_el_s.text = str(slide_val["text"])
        elif slide_val in ("start", "stop"):
            ET.SubElement(not_el, "slide", {"type": str(slide_val), "line-type": "solid"})
        if trill or emit_tremolo or wavy_val or orns or orn_acc:
            orn_el = ET.SubElement(not_el, "ornaments")
            if trill == "start":
                ET.SubElement(orn_el, "trill-mark")
                ET.SubElement(orn_el, "wavy-line", {"type": "start", "number": str(ev.get("trill_number", 1))})
            elif trill == "stop":
                ET.SubElement(orn_el, "wavy-line", {"type": "stop", "number": str(ev.get("trill_number", 1))})
            elif trill == "single":
                ET.SubElement(orn_el, "trill-mark")
            if wavy_val in ("start", "stop", "continue"):
                ET.SubElement(orn_el, "wavy-line", {"type": str(wavy_val), "number": str(ev.get("wavy_number", 2))})
            if emit_tremolo:
                tr_attrs: dict[str, str] = {"type": trem_type}
                if contemporary_extension:
                    raw_trem = ev.get("tremolo")
                    tr_smufl = str(
                        ev.get("tremolo_smufl")
                        or (raw_trem.get("smufl") if isinstance(raw_trem, dict) else "")
                        or ""
                    ).strip()
                    if tr_smufl:
                        tr_attrs["smufl"] = tr_smufl
                tr_el = ET.SubElement(orn_el, "tremolo", tr_attrs)
                if trem_marks is not None and (trem_marks > 0 or trem_type != "unmeasured"):
                    tr_el.text = str(trem_marks)
            for o in orns:
                if isinstance(o, dict):
                    on = str(o.get("type") or "").strip().lower()
                    if on == "other-ornament" and contemporary_extension:
                        oo_attrs: dict[str, str] = {}
                        if o.get("smufl"):
                            oo_attrs["smufl"] = str(o["smufl"]).strip()
                        oo_el = ET.SubElement(orn_el, "other-ornament", oo_attrs)
                        if o.get("text"):
                            oo_el.text = str(o["text"])
                    elif on in allowed_orns:
                        if on == "trill-mark" and trill in ("start", "single"):
                            continue
                        ET.SubElement(orn_el, on)
                else:
                    on = str(o).strip().lower()
                    if on == "trill-mark" and trill in ("start", "single"):
                        continue
                    if on in allowed_orns and on != "other-ornament":
                        ET.SubElement(orn_el, on)
            if orn_acc:
                ET.SubElement(orn_el, "accidental-mark").text = orn_acc
        if techs:
            tech_el = ET.SubElement(not_el, "technical")
            for t in techs:
                if isinstance(t, dict):
                    tk = str(t.get("type") or "").strip().lower()
                    if tk == "bend":
                        b_el = ET.SubElement(tech_el, "bend")
                        ba = float(t.get("bend_alter") if t.get("bend_alter") is not None else 2.0)
                        ET.SubElement(b_el, "bend-alter").text = str(int(ba)) if ba.is_integer() else str(ba)
                        if t.get("pre_bend"):
                            ET.SubElement(b_el, "pre-bend")
                        elif t.get("release"):
                            ET.SubElement(b_el, "release")
                    elif tk in ("hammer-on", "pull-off"):
                        ho_attrs = {
                            "type": str(t.get("action") or "start"),
                            "number": str(t.get("number") or 1),
                        }
                        el = ET.SubElement(tech_el, tk, ho_attrs)
                        if t.get("text"):
                            el.text = str(t["text"])
                    elif tk == "harmonic":
                        h_el = ET.SubElement(tech_el, "harmonic")
                        ht = str(t.get("harmonic_type") or "").strip().lower()
                        if ht in ("natural", "artificial"):
                            ET.SubElement(h_el, ht)
                        hp_raw = str(t.get("harmonic_pitch") or t.get("pitch_type") or "").strip().lower()
                        hp_map = {
                            "base": "base-pitch", "base-pitch": "base-pitch",
                            "touching": "touching-pitch", "touching-pitch": "touching-pitch",
                            "sounding": "sounding-pitch", "sounding-pitch": "sounding-pitch",
                        }
                        if hp_raw in hp_map:
                            ET.SubElement(h_el, hp_map[hp_raw])
                    elif contemporary_extension and tk == "barre":
                        br_t = str(t.get("action") or t.get("barre_type") or "start").strip().lower()
                        if br_t in ("start", "stop"):
                            ET.SubElement(tech_el, "barre", {"type": br_t})
                    elif contemporary_extension and tk == "harmon-mute":
                        hm_el = ET.SubElement(tech_el, "harmon-mute")
                        hc_v = str(t.get("harmon_closed") or t.get("closed") or "yes").strip().lower()
                        if hc_v not in ("yes", "no", "half"):
                            hc_v = "yes"
                        hc_attrs: dict[str, str] = {}
                        if str(t.get("location") or "").strip().lower() in ("right", "bottom", "left", "top"):
                            hc_attrs["location"] = str(t["location"]).strip().lower()
                        ET.SubElement(hm_el, "harmon-closed", hc_attrs).text = hc_v
                    elif contemporary_extension and tk == "hole":
                        ho_el = ET.SubElement(tech_el, "hole")
                        if t.get("hole_type"):
                            ET.SubElement(ho_el, "hole-type").text = str(t["hole_type"])
                        hc_v = str(t.get("hole_closed") or t.get("closed") or "yes").strip().lower()
                        if hc_v not in ("yes", "no", "half"):
                            hc_v = "yes"
                        hc_attrs = {}
                        if str(t.get("location") or "").strip().lower() in ("right", "bottom", "left", "top"):
                            hc_attrs["location"] = str(t["location"]).strip().lower()
                        ET.SubElement(ho_el, "hole-closed", hc_attrs).text = hc_v
                        if t.get("hole_shape"):
                            ET.SubElement(ho_el, "hole-shape").text = str(t["hole_shape"])
                    elif contemporary_extension and tk == "arrow":
                        ar_el = ET.SubElement(tech_el, "arrow")
                        if t.get("circular_arrow"):
                            ca = str(t["circular_arrow"]).strip().lower()
                            if ca in ("clockwise", "anticlockwise"):
                                ET.SubElement(ar_el, "circular-arrow").text = ca
                        else:
                            ad = str(t.get("arrow_direction") or t.get("direction") or "up").strip().lower()
                            ET.SubElement(ar_el, "arrow-direction").text = ad
                            if t.get("arrow_style") or t.get("style"):
                                ET.SubElement(ar_el, "arrow-style").text = str(t.get("arrow_style") or t.get("style")).strip().lower()
                            if t.get("arrowhead"):
                                ET.SubElement(ar_el, "arrowhead")
                    elif contemporary_extension and tk == "other-technical":
                        ot_attrs: dict[str, str] = {}
                        if t.get("smufl"):
                            ot_attrs["smufl"] = str(t["smufl"]).strip()
                        ot_el = ET.SubElement(tech_el, "other-technical", ot_attrs)
                        if t.get("text") is not None:
                            ot_el.text = str(t["text"])
                    elif tk in allowed_techs and tk != "other-technical":
                        el = ET.SubElement(tech_el, tk)
                        if t.get("text") is not None:
                            el.text = str(t["text"])
                else:
                    tk = str(t).strip().lower()
                    if tk in allowed_techs and tk not in ("other-technical", "harmon-mute", "hole", "arrow", "barre"):
                        ET.SubElement(tech_el, tk)
        if arts:
            art_el = ET.SubElement(not_el, "articulations")
            for a_item in arts:
                if isinstance(a_item, dict):
                    at = str(a_item.get("type") or "").strip().lower()
                    if at == "other-articulation" and contemporary_extension:
                        oa_attrs: dict[str, str] = {}
                        if a_item.get("smufl"):
                            oa_attrs["smufl"] = str(a_item["smufl"]).strip()
                        oa_el = ET.SubElement(art_el, "other-articulation", oa_attrs)
                        if a_item.get("text"):
                            oa_el.text = str(a_item["text"])
                    elif at in ("breath-mark", "caesura") and contemporary_extension:
                        el = ET.SubElement(art_el, at)
                        if a_item.get("value") or a_item.get("text"):
                            el.text = str(a_item.get("value") or a_item.get("text")).strip().lower()
                    elif at in VALID_ARTICULATIONS:
                        ET.SubElement(art_el, at)
                else:
                    ET.SubElement(art_el, str(a_item))
        if note_dyns:
            nd_el = ET.SubElement(not_el, "dynamics")
            for dv in note_dyns:
                if dv in VALID_DYNAMICS:
                    ET.SubElement(nd_el, dv)
                else:
                    ET.SubElement(nd_el, "other-dynamics").text = dv
        if fermata:
            f_type = "upright"
            f_shape = ""
            if isinstance(fermata, dict):
                ft = str(fermata.get("type") or "upright").strip().lower()
                if ft in ("upright", "inverted"):
                    f_type = ft
                f_shape = str(fermata.get("shape") or fermata.get("value") or "").strip().lower()
            elif isinstance(fermata, str):
                fs_low = fermata.strip().lower()
                if fs_low == "inverted":
                    f_type = "inverted"
                elif fs_low.startswith("inverted-"):
                    f_type = "inverted"
                    f_shape = fs_low[len("inverted-"):]
                else:
                    f_shape = fs_low
            f_el = ET.SubElement(not_el, "fermata", {"type": f_type})
            if f_shape in VALID_FERMATA_SHAPES:
                f_el.text = f_shape
        if arpeggiate:
            arp_attrs: dict[str, str] = {}
            if isinstance(arpeggiate, str) and arpeggiate.strip().lower() in ("up", "down"):
                arp_attrs["direction"] = arpeggiate.strip().lower()
            ET.SubElement(not_el, "arpeggiate", arp_attrs)
        if non_arpeggiate:
            na_type = ""
            na_attrs: dict[str, str] = {}
            if isinstance(non_arpeggiate, dict):
                na_type = str(non_arpeggiate.get("type") or "top").strip().lower()
                if non_arpeggiate.get("number") is not None:
                    na_attrs["number"] = str(non_arpeggiate["number"])
                if non_arpeggiate.get("placement") in ("above", "below"):
                    na_attrs["placement"] = str(non_arpeggiate["placement"])
            else:
                na_type = str(non_arpeggiate).strip().lower()
            if na_type in ("top", "bottom"):
                na_attrs["type"] = na_type
                ET.SubElement(not_el, "non-arpeggiate", na_attrs)
        for am_raw in acc_marks:
            am_val = _normalize_accidental(am_raw, contemporary=contemporary_extension)
            if not am_val:
                continue
            am_attrs: dict[str, str] = {}
            if isinstance(am_raw, dict):
                if am_raw.get("placement") in ("above", "below"):
                    am_attrs["placement"] = str(am_raw["placement"])
                if am_raw.get("parentheses"):
                    am_attrs["parentheses"] = "yes"
                if am_raw.get("bracket"):
                    am_attrs["bracket"] = "yes"
                if contemporary_extension and am_raw.get("smufl"):
                    am_attrs["smufl"] = str(am_raw["smufl"]).strip()
            ET.SubElement(not_el, "accidental-mark", am_attrs).text = am_val
        if contemporary_extension and other_notations:
            for on_raw in other_notations:
                on_attrs: dict[str, str] = {"type": "single"}
                on_txt = ""
                if isinstance(on_raw, dict):
                    ot_t = str(on_raw.get("type") or "single").strip().lower()
                    if ot_t in ("start", "stop", "single"):
                        on_attrs["type"] = ot_t
                    if on_raw.get("number") is not None:
                        on_attrs["number"] = str(on_raw["number"])
                    if on_raw.get("smufl"):
                        on_attrs["smufl"] = str(on_raw["smufl"]).strip()
                    if on_raw.get("placement") in ("above", "below"):
                        on_attrs["placement"] = str(on_raw["placement"])
                    on_txt = str(on_raw.get("text") or "").strip()
                else:
                    on_txt = str(on_raw).strip()
                if on_txt or on_attrs.get("smufl"):
                    on_el = ET.SubElement(not_el, "other-notation", on_attrs)
                    if on_txt:
                        on_el.text = on_txt

    # Lyrics (multi-language UTF-8, syllabic, elision, melisma extend, contemporary laughing/humming)
    for l_idx, lyr in enumerate(ev.get("lyrics") or [], start=1):
        _append_lyric_el(note_el, lyr, l_idx, contemporary_extension=contemporary_extension)

    # MusicXML 4.0 <play> (strict DTD order: ipa, mute, semi-pitched, other-play)
    play_ipa = str(ev.get("play_ipa") or ev.get("ipa") or "").strip() if contemporary_extension else ""
    play_sp = str(ev.get("semi_pitched") or "").strip().lower() if contemporary_extension else ""
    if play_sp not in VALID_SEMI_PITCHED:
        play_sp = ""
    play_other = ev.get("other_play") if contemporary_extension else None
    has_play_mute = (kind != "rest" and ev_play_mute in VALID_PLAY_MUTES)
    if kind != "rest" and any((play_ipa, has_play_mute, play_sp, play_other)):
        pl_el = ET.SubElement(note_el, "play")
        if play_ipa:
            ET.SubElement(pl_el, "ipa").text = play_ipa
        if has_play_mute:
            ET.SubElement(pl_el, "mute").text = ev_play_mute
        if play_sp:
            ET.SubElement(pl_el, "semi-pitched").text = play_sp
        if play_other:
            if isinstance(play_other, dict):
                op_t = str(play_other.get("type") or "other").strip()
                op_v = str(play_other.get("value") or play_other.get("text") or "").strip()
            else:
                op_t, op_v = "other", str(play_other).strip()
            if op_v:
                ET.SubElement(pl_el, "other-play", {"type": op_t}).text = op_v

    return dur_advance


def _instrument_family(part_name: str) -> str | None:
    name = (part_name or "").strip()
    if name:
        try:
            from app.music_instruments import resolve_instrument
            ent = resolve_instrument(name)
            if ent is not None:
                if ent.family == "woodwinds":
                    return "woodwind"
                if ent.family in ("brass", "strings", "vocal"):
                    return ent.family
                return None
        except Exception:
            pass
    low = name.lower()
    if any(k in low for k in (
        "flute", "piccolo", "oboe", "english horn", "cor anglais", "clarinet", "bassoon", "contrabassoon", "sax", "recorder",
    )):
        return "woodwind"
    if any(k in low for k in ("horn", "trumpet", "cornet", "trombone", "tuba", "euphonium")):
        return "brass"
    if any(k in low for k in ("violin", "viola", "cello", "violoncello", "double bass", "contrabass", "altos", "basses")):
        return "strings"
    if any(k in low for k in (
        "soprano", "sopran", "mezzo", "contralto", "alto voice", "tenor", "baritone",
        "bass voice", "choir", "chorus", "voice", "vocal",
        "女高音", "女中音", "女低音", "男高音", "男中音", "男低音", "合唱", "独唱", "人声",
    )):
        return "vocal"
    if "bass" in low and not any(ex in low for ex in ("bassoon", "bass clarinet", "bass drum", "bass trombone", "bass voice")):
        return "strings"
    return None


def _is_drum_kit_part(spec: dict[str, Any], measures: list[dict[str, Any]]) -> bool:
    if bool(spec.get("is_drum_kit")):
        return True
    if str(spec.get("staff_type") or "").strip().lower() == "drum-kit":
        return True
    for st in spec.get("staves") or []:
        if isinstance(st, dict) and str(st.get("staff_type") or "").strip().lower() == "drum-kit":
            return True
    for m in measures:
        for v in _iter_measure_voices(m):
            for ev in v.get("events") or []:
                if isinstance(ev, dict) and ev.get("drum_piece"):
                    return True
    return False


def _collect_part_drum_instruments(part_id: str, measures: list[dict[str, Any]]) -> list[tuple[str, int, str]]:
    """Return sorted unique (inst_id, gm_midi, gm_name) entries used across a Drum Kit part."""
    by_midi: dict[int, tuple[str, int, str]] = {}
    for m in measures:
        for v in _iter_measure_voices(m):
            for ev in v.get("events") or []:
                if not isinstance(ev, dict):
                    continue
                if str(ev.get("kind") or "note").strip().lower() in ("rest", "measure_rest", "forward"):
                    continue
                _dk, d_midi, _st, _oc, _nh, d_name, _vc = resolve_drum_piece(
                    ev.get("drum_piece"),
                    display_pitch=str(ev.get("unpitched_display") or ev.get("pitch") or ""),
                    notehead=str(ev.get("notehead") or "") if isinstance(ev.get("notehead"), str) else None,
                )
                if d_midi not in by_midi:
                    by_midi[d_midi] = (f"{part_id}-D{d_midi}", d_midi, d_name)
    if not by_midi:
        by_midi[38] = (f"{part_id}-D38", 38, "Acoustic Snare")
    return [by_midi[k] for k in sorted(by_midi.keys())]


def _collect_part_timbre_instruments(part_id: str, measures: list[dict[str, Any]]) -> list[tuple[str, str, int]]:
    """Scan directions for timbre switches (Dist./Clean/Slap/Strings...) -> unique (inst_id, label, gm_program)."""
    from app.music_techniques import normalize_band_direction

    seen: dict[str, tuple[str, str, int]] = {}
    for m in measures:
        dirs_to_check: list[Any] = list(m.get("header_directions") or [])
        for v in _iter_measure_voices(m):
            for ev in v.get("events") or []:
                if isinstance(ev, dict):
                    dirs_to_check.extend(ev.get("directions_before") or [])
                    dirs_to_check.extend(ev.get("directions_after") or [])
        for raw_d in dirs_to_check:
            if not isinstance(raw_d, dict):
                continue
            nb = normalize_band_direction(_normalize_direction_dict(raw_d))
            tkey = nb.get("timbre_key")
            prog = nb.get("gm_program")
            if tkey and prog:
                tid = f"{part_id}-T_{tkey}"
                if tid not in seen:
                    seen[tid] = (tid, str(nb.get("timbre_label") or tkey), int(prog))
    return list(seen.values())


def _update_band_playback_state(
    d: Any,
    active_play_mute: dict[int, str | None],
    pending_open_mute: dict[int, bool],
    active_inst_ref: list[str | None],
    default_staff: int,
    part_id: str,
    is_drum_kit: bool,
) -> None:
    if not isinstance(d, dict):
        return
    from app.music_techniques import normalize_band_direction

    nb = normalize_band_direction(_normalize_direction_dict(d))
    st = int(nb.get("staff") or default_staff)
    pm = str(nb.get("play_mute") or "").strip().lower()
    if pm:
        if pm in ("off", "open"):
            active_play_mute[st] = None
            pending_open_mute[st] = True
        elif pm in VALID_PLAY_MUTES:
            active_play_mute[st] = pm
            pending_open_mute[st] = False
    elif str(nb.get("type") or "").strip().lower() == "dashes":
        dt_val = str(nb.get("dash_type") or nb.get("val") or "").strip().lower()
        if dt_val == "stop" and active_play_mute.get(st) == "palm":
            active_play_mute[st] = None

    if not is_drum_kit and nb.get("timbre_key") and nb.get("gm_program"):
        active_inst_ref[0] = f"{part_id}-T_{nb['timbre_key']}"


def _parse_measure_repeat_action(mr_val: Any) -> tuple[str | None, int]:
    """Return `(action, slashes)` where action is `'start'`, `'stop'`, or `None`."""
    if not mr_val:
        return None, 0
    if isinstance(mr_val, dict):
        mrt = str(mr_val.get("type") or "start").strip().lower()
        if mrt == "stop":
            return "stop", 0
        try:
            sl_n = max(1, int(mr_val.get("slashes") or mr_val.get("value") or 1))
        except (TypeError, ValueError):
            sl_n = 1
        return "start", sl_n
    if str(mr_val).strip().lower() == "stop":
        return "stop", 0
    try:
        sl_n = max(1, int(mr_val))
    except (TypeError, ValueError):
        sl_n = 1
    return "start", sl_n


def _parse_slash_style_action(sl_val: Any) -> tuple[str | None, str]:
    """Return `(action, use_stems)` where action is `'start'`, `'stop'`, or `None`."""
    if not sl_val:
        return None, "no"
    if isinstance(sl_val, dict):
        slt = str(sl_val.get("type") or "start").strip().lower()
        if slt == "stop":
            return "stop", "no"
        return "start", ("yes" if sl_val.get("use_stems") else "no")
    s_low = str(sl_val).strip().lower()
    if s_low == "stop":
        return "stop", "no"
    if s_low == "start_stems":
        return "start", "yes"
    return "start", "no"


def _parse_beat_repeat_action(raw: Any) -> tuple[str | None, int, bool]:
    """Parse measure-level beat_repeat -> (action 'start'|'stop'|None, slashes 1..2, use_dots)."""
    if not raw:
        return None, 1, False
    if isinstance(raw, bool):
        return ("start", 1, False) if raw else (None, 1, False)
    if isinstance(raw, int):
        return ("start", max(1, min(2, raw)), False) if raw >= 1 else (None, 1, False)
    if isinstance(raw, dict):
        act = str(raw.get("type") or raw.get("action") or "start").strip().lower()
        if act not in ("start", "stop"):
            return None, 1, False
        sl = max(1, min(2, int(raw.get("slashes") or 1)))
        return act, sl, bool(raw.get("use_dots"))
    s_low = str(raw).strip().lower()
    if s_low in ("stop", "end", "off", "none"):
        return "stop", 1, False
    if s_low in ("2", "double"):
        return "start", 2, False
    return "start", 1, False


def _append_measure_style_el(
    attr_el: ET.Element,
    m_cfg: dict[str, Any],
    *,
    mr_emit: tuple[str | None, int] | None = None,
    sl_emit: tuple[str | None, str] | None = None,
    br_emit: tuple[str | None, int, bool] | None = None,
) -> None:
    """Emit DTD-compliant <measure-style> for % / // measure repeats, beat repeats, slash notation, and multi-bar rests."""
    mr_act, mr_slashes = mr_emit if mr_emit is not None else _parse_measure_repeat_action(m_cfg.get("measure_repeat"))
    sl_act, sl_stems = sl_emit if sl_emit is not None else _parse_slash_style_action(m_cfg.get("slash_notation"))
    br_act, br_slashes, br_dots = br_emit if br_emit is not None else _parse_beat_repeat_action(m_cfg.get("beat_repeat"))
    mrest_val = m_cfg.get("multiple_rest")
    has_mrest = isinstance(mrest_val, int) and mrest_val >= 2
    if not (mr_act or sl_act or br_act or has_mrest):
        return

    ms_el = ET.SubElement(attr_el, "measure-style")
    if has_mrest:
        ET.SubElement(ms_el, "multiple-rest").text = str(int(mrest_val))

    if mr_act == "stop":
        ET.SubElement(ms_el, "measure-repeat", {"type": "stop"})
    elif mr_act == "start":
        ET.SubElement(ms_el, "measure-repeat", {"type": "start", "slashes": str(mr_slashes)}).text = str(mr_slashes)

    if br_act == "stop":
        ET.SubElement(ms_el, "beat-repeat", {"type": "stop"})
    elif br_act == "start":
        br_attrs: dict[str, str] = {"type": "start", "slashes": str(br_slashes)}
        if br_dots:
            br_attrs["use-dots"] = "yes"
        ET.SubElement(ms_el, "beat-repeat", br_attrs)

    if sl_act == "stop":
        ET.SubElement(ms_el, "slash", {"type": "stop"})
    elif sl_act == "start":
        ET.SubElement(ms_el, "slash", {"type": "start", "use-stems": sl_stems})


_DIATONIC_STEPS = ("C", "D", "E", "F", "G", "A", "B")


def _event_visual_step_oct(ev: dict[str, Any], is_drum_kit: bool) -> tuple[str, int] | None:
    """Return visual (display_step, display_octave) for a note event (for rest alignment inside tuplets)."""
    if is_drum_kit or ev.get("drum_piece"):
        _dk, _m, ds, do, _nh, _nm, _vc = resolve_drum_piece(
            ev.get("drum_piece"),
            display_pitch=str(ev.get("unpitched_display") or ev.get("pitch") or ""),
            notehead=str(ev.get("notehead") or "") if isinstance(ev.get("notehead"), str) else None,
        )
        return ds, int(do)
    p_raw = str(ev.get("unpitched_display") or ev.get("pitch") or "").strip()
    if p_raw:
        try:
            st, _alt, oc = parse_pitch(p_raw)
            return st, int(oc)
        except ValueError:
            return None
    return None


def _sanitize_tuplet_brackets_and_rest_positions(
    measures: list[dict[str, Any]],
    *,
    is_drum_kit: bool = False,
) -> None:
    """Apply two universal engraving refinements to tuplet groups after beaming:
    1) Exact 1-to-1 beamed all-note tuplets (0 rests, beam begin..end matches tuplet start..stop)
       get `bracket=False` (clean numeral only, Elaine Gould standard).
    2) Tuplets containing rests (`bracket=True`) align internal rests' `<display-step>/<display-octave>`
       to the noteheads' visual staff height (highest note for stem-up, lowest for stem-down, median otherwise)
       and set matching tuplet `placement` so Sibelius/MuseScore draw clean near-horizontal brackets."""
    for m in measures:
        for v in _iter_measure_voices(m):
            evs = v.get("events") or []
            open_starts: dict[int, int] = {}
            spans: list[tuple[int, int, int]] = []  # (start_idx, stop_idx, tnum)
            for idx, ev in enumerate(evs):
                if ev.get("chord") or ev.get("grace"):
                    continue
                tup = ev.get("tuplet")
                if not isinstance(tup, dict):
                    continue
                tnum = int(tup.get("number") or 1)
                act = str(tup.get("action") or "").strip().lower()
                if act == "start":
                    open_starts[tnum] = idx
                elif act == "stop" and tnum in open_starts:
                    spans.append((open_starts.pop(tnum), idx, tnum))

            for s_i, e_i, _tnum in spans:
                prim_evs = [
                    evs[k] for k in range(s_i, e_i + 1)
                    if not evs[k].get("chord") and not evs[k].get("grace")
                ]
                if not prim_evs:
                    continue
                start_tup = evs[s_i].get("tuplet")
                if not isinstance(start_tup, dict):
                    continue

                note_evs = [e for e in prim_evs if str(e.get("kind") or "note").strip().lower() == "note"]
                rest_evs = [e for e in prim_evs if str(e.get("kind") or "note").strip().lower() == "rest"]
                stems = {str(e.get("stem") or "").strip().lower() for e in note_evs if e.get("stem") in ("up", "down")}

                if stems == {"up"} and "placement" not in start_tup:
                    start_tup["placement"] = "above"
                elif stems == {"down"} and "placement" not in start_tup:
                    start_tup["placement"] = "below"

                if not rest_evs and len(prim_evs) >= 2:
                    # Check exact 1-to-1 contiguous beam span on beam level 1
                    b_first = (prim_evs[0].get("beams") or {}).get("1") if isinstance(prim_evs[0].get("beams"), dict) else None
                    b_last = (prim_evs[-1].get("beams") or {}).get("1") if isinstance(prim_evs[-1].get("beams"), dict) else None
                    b_mids_ok = all(
                        isinstance(e.get("beams"), dict) and e["beams"].get("1") == "continue"
                        for e in prim_evs[1:-1]
                    )
                    if b_first == "begin" and b_last == "end" and b_mids_ok:
                        if "bracket" not in start_tup:
                            start_tup["bracket"] = False
                elif rest_evs and note_evs:
                    # Collect visual staff-step indices for notes in this tuplet span (including chord heads)
                    pos_list: list[tuple[int, str, int]] = []
                    for k in range(s_i, e_i + 1):
                        ek = evs[k]
                        if str(ek.get("kind") or "note").strip().lower() != "note" or ek.get("grace"):
                            continue
                        so = _event_visual_step_oct(ek, is_drum_kit)
                        if so is not None:
                            diat_i = so[1] * 7 + _DIATONIC_STEPS.index(so[0])
                            pos_list.append((diat_i, so[0], so[1]))
                    if pos_list:
                        pos_list.sort(key=lambda x: x[0])
                        if stems == {"up"}:
                            _, target_step, target_oct = pos_list[-1]
                        elif stems == {"down"}:
                            _, target_step, target_oct = pos_list[0]
                        else:
                            _, target_step, target_oct = pos_list[len(pos_list) // 2]
                        for re_ev in rest_evs:
                            if not re_ev.get("display_step"):
                                re_ev["display_step"] = target_step
                                re_ev["display_octave"] = target_oct


def _prepare_part_spec(
    spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], int, bool, int, list[dict[str, Any]]]:
    """Normalize, split 2x missed-barline bars, stitch spanners, sanitize slurs/ties/beams for one part."""
    import copy

    measures = copy.deepcopy(list(spec.get("measures") or []))
    if not measures and spec.get("events"):
        measures = [
            {
                "global_m": 1,
                "unmeasured": spec.get("unmeasured", True),
                "time_sig": spec.get("time_signature") or spec.get("time_sig"),
                "right_barline": spec.get("right_barline", "none"),
                "header_directions": spec.get("header_directions") or [],
                "voices": [{"voice": 1, "default_staff": 1, "events": copy.deepcopy(spec.get("events") or [])}],
            }
        ]

    n_staves = max(1, min(4, int(spec.get("n_staves") or len(spec.get("staves") or []) or 1)))
    is_drum_kit = _is_drum_kit_part(spec, measures)
    is_unpitched_part = bool(spec.get("is_unpitched", False)) or is_drum_kit
    staff_lines = int(spec.get("staff_lines") or (5 if is_drum_kit else (1 if is_unpitched_part else 5)))
    init_staves = list(spec.get("staves") or [])
    init_clefs: dict[int, str] = {}
    for k in range(1, n_staves + 1):
        st_info = init_staves[k - 1] if k - 1 < len(init_staves) else {}
        default_cl = "perc" if is_unpitched_part else ("F4" if k == 2 and n_staves >= 2 else "G2")
        init_clefs[k] = str(st_info.get("clef") or spec.get("clef") or default_cl)

    if not spec.get("disable_2x_bar_split"):
        measures = _split_confirmed_2x_measures(measures)
    _stitch_continuous_spanners(measures)
    _sanitize_and_renumber_slurs(measures, max_slur_bars=10)
    _sanitize_lyrics(measures)
    sanitize_measures_ties_and_beams(measures, init_clefs=init_clefs)
    _sanitize_tuplet_brackets_and_rest_positions(measures, is_drum_kit=is_drum_kit)
    return measures, n_staves, is_unpitched_part, staff_lines, init_staves


def _append_key_el(
    attr_el: ET.Element,
    *,
    fifths: int = 0,
    cancel: int | None = None,
    mode: str | None = None,
    custom_key: list[dict[str, Any]] | None = None,
    staff_num: int | None = None,
    contemporary_extension: bool = False,
) -> None:
    """Emit DTD-compliant <key>: standard fifths (+ optional <cancel>/<mode>) or contemporary non-traditional key."""
    k_attrs: dict[str, str] = {"number": str(staff_num)} if staff_num is not None else {}
    k_el = ET.SubElement(attr_el, "key", k_attrs)
    if contemporary_extension and isinstance(custom_key, list) and custom_key:
        emitted = 0
        for item in custom_key:
            if not isinstance(item, dict):
                continue
            step = str(item.get("step") or item.get("key_step") or "").strip().upper()
            if step not in ("A", "B", "C", "D", "E", "F", "G"):
                continue
            alt_raw = item.get("alter") if item.get("alter") is not None else item.get("key_alter", 0.0)
            try:
                alt_f = float(alt_raw)
            except (TypeError, ValueError):
                alt_f = 0.0
            ET.SubElement(k_el, "key-step").text = step
            ET.SubElement(k_el, "key-alter").text = str(int(alt_f)) if alt_f.is_integer() else str(alt_f)
            acc_v = _normalize_accidental(item.get("accidental") or item.get("key_accidental"), contemporary=True)
            if acc_v:
                ET.SubElement(k_el, "key-accidental").text = acc_v
            emitted += 1
        if emitted > 0:
            return
    if cancel is not None:
        ET.SubElement(k_el, "cancel").text = str(int(cancel))
    ET.SubElement(k_el, "fifths").text = str(int(fifths))
    if mode and str(mode).strip():
        ET.SubElement(k_el, "mode").text = str(mode).strip().lower()


def _append_time_el(
    attr_el: ET.Element,
    ts_spec: dict[str, Any],
    *,
    print_object: str | None = None,
    staff_num: int | None = None,
    contemporary_extension: bool = False,
) -> None:
    """Emit DTD-compliant MusicXML 4.0 <time>: standard, additive ('4+4+3/16'), compound ('2/4+3/8'),
    <senza-misura/>, plus contemporary <interchangeable> and special symbol attributes."""
    t_attrs: dict[str, str] = {}
    if staff_num is not None:
        t_attrs["number"] = str(staff_num)
    if print_object in ("yes", "no"):
        t_attrs["print-object"] = print_object
    sym = ts_spec.get("symbol")
    if sym in ("common", "cut"):
        t_attrs["symbol"] = sym
    elif contemporary_extension and sym in ("single-number", "note", "dotted-note", "normal"):
        t_attrs["symbol"] = sym
    t_el = ET.SubElement(attr_el, "time", t_attrs)
    if ts_spec.get("senza_misura"):
        sm_el = ET.SubElement(t_el, "senza-misura")
        sm_txt = str(ts_spec.get("senza_misura_text") or "").strip()
        if sm_txt:
            sm_el.text = sm_txt
        return
    for b_str, bt in ts_spec.get("pairs") or [("4", 4)]:
        ET.SubElement(t_el, "beats").text = str(b_str)
        ET.SubElement(t_el, "beat-type").text = str(int(bt))
    inter = ts_spec.get("interchangeable")
    if contemporary_extension and isinstance(inter, dict) and inter.get("pairs"):
        ic_el = ET.SubElement(t_el, "interchangeable")
        rel = str(inter.get("relation") or "").strip().lower()
        if rel in ("parentheses", "bracket", "equals", "slash", "space", "hyphen"):
            ET.SubElement(ic_el, "time-relation").text = rel
        for ib_str, ibt in inter["pairs"]:
            ET.SubElement(ic_el, "beats").text = str(ib_str)
            ET.SubElement(ic_el, "beat-type").text = str(int(ibt))


def _emit_part_measures(
    part_el: ET.Element,
    spec: dict[str, Any],
    measures: list[dict[str, Any]],
    divisions: int,
    n_staves: int,
    is_unpitched_part: bool,
    staff_lines: int,
    init_staves: list[dict[str, Any]],
    *,
    normalize_playback_terms: bool = True,
    part_id: str = "",
    term_log: list[dict[str, Any]] | None = None,
    layout_plan: dict[str, Any] | None = None,
    is_first_part: bool = True,
    contemporary_extension: bool | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Emit all <measure> elements into `part_el` and return (total_notes, measure_reports)."""
    from app.music_techniques import TempoState

    tempo_state = TempoState()
    is_drum_kit = _is_drum_kit_part(spec, measures)
    eff_contemp = (
        bool(contemporary_extension)
        if contemporary_extension is not None
        else bool(spec.get("contemporary_extension", False) or (spec.get("metadata") or {}).get("contemporary_extension", False))
    )
    active_clef: dict[int, str | dict[str, Any]] = {}
    active_fifths: dict[int, int] = {}
    for k in range(1, n_staves + 1):
        st_info = init_staves[k - 1] if k - 1 < len(init_staves) else {}
        default_cl = "perc" if is_unpitched_part else ("F4" if k == 2 and n_staves >= 2 else "G2")
        _raw_cl = st_info.get("clef") or spec.get("clef") or default_cl
        active_clef[k] = _raw_cl if isinstance(_raw_cl, dict) else str(_raw_cl)
        active_fifths[k] = int(st_info.get("key_fifths") if st_info.get("key_fifths") is not None else spec.get("fifths", 0))

    active_ts_str: str | None = None
    active_ts_spec: dict[str, Any] | None = None
    active_bar_q: Fraction = Fraction(4, 1)
    active_beat_type: int = 4
    prev_was_unmeasured: bool = False
    active_mrep_slashes: int = 0
    active_brep_slashes: int = 0
    active_slash_style: bool = False
    active_oct_shift: dict[int, int] = {k: 0 for k in range(1, n_staves + 1)}

    # Compiler-level safety net (protects ALL modes including direct VLM API):
    # Auto-close any dangling octave_shift at the end of prev_m whenever the next bar on that staff
    # is a whole-measure rest (0 pitched notes) OR opens a brand-new mid-bar octave_shift after non-8va notes.
    _san_open_oct: dict[int, tuple[str, int, int]] = {}  # staff -> (shift_type, size, last_note_m_idx)
    _san_prev_m: dict[int, dict[str, Any]] = {}
    for _mi_o, _mc_o in enumerate(measures):
        if not isinstance(_mc_o, dict):
            continue
        _has_notes_st: set[int] = set()
        _first_act_st: dict[int, str] = {}
        _notes_bef_st: dict[int, int] = {}
        _m_oct_evs: list[tuple[int, str, int]] = []
        for _dk_o in ("header_directions", "directions"):
            for _d_o in (_mc_o.get(_dk_o) or []):
                if isinstance(_d_o, dict) and str(_d_o.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                    _tp_o = str(_d_o.get("shift_type") or "").strip().lower()
                    if _tp_o in ("down", "up", "stop"):
                        _st_d = int(_d_o.get("staff") or 1)
                        _m_oct_evs.append((_st_d, _tp_o, int(_d_o.get("size") or 8)))
                        _first_act_st.setdefault(_st_d, _tp_o)
        for _v_o in (_mc_o.get("voices") or []):
            if not isinstance(_v_o, dict):
                continue
            _def_st_o = int(_v_o.get("default_staff") or (2 if int(_v_o.get("voice") or 1) >= 5 else 1))
            for _e_o in (_v_o.get("events") or []):
                if not isinstance(_e_o, dict):
                    continue
                _ev_st_o = int(_e_o.get("staff") or _def_st_o)
                for _dk_o in ("directions_before", "directions"):
                    for _d_o in (_e_o.get(_dk_o) or []):
                        if isinstance(_d_o, dict) and str(_d_o.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                            _tp_o = str(_d_o.get("shift_type") or "").strip().lower()
                            if _tp_o in ("down", "up", "stop"):
                                _st_d = int(_d_o.get("staff") or _ev_st_o)
                                _m_oct_evs.append((_st_d, _tp_o, int(_d_o.get("size") or 8)))
                                _first_act_st.setdefault(_st_d, _tp_o)
                if str(_e_o.get("kind") or "note").lower() == "note":
                    _has_notes_st.add(_ev_st_o)
                    if _ev_st_o not in _first_act_st:
                        _notes_bef_st[_ev_st_o] = _notes_bef_st.get(_ev_st_o, 0) + 1
                for _d_o in (_e_o.get("directions_after") or []):
                    if isinstance(_d_o, dict) and str(_d_o.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                        _tp_o = str(_d_o.get("shift_type") or "").strip().lower()
                        if _tp_o in ("down", "up", "stop"):
                            _st_d = int(_d_o.get("staff") or _ev_st_o)
                            _m_oct_evs.append((_st_d, _tp_o, int(_d_o.get("size") or 8)))
                            _first_act_st.setdefault(_st_d, _tp_o)
        for _st_o, (_open_tp_o, _sz_o, _) in list(_san_open_oct.items()):
            _first_o = _first_act_st.get(_st_o)
            _nb_o = _notes_bef_st.get(_st_o, 0)
            if (_st_o not in _has_notes_st and _first_o != "stop") or (
                _first_o in ("down", "up") and (_nb_o >= 1 or _first_o != _open_tp_o)
            ):
                _pm_o = _san_prev_m.get(_st_o)
                _stop_d = {"type": "octave_shift", "shift_type": "stop", "size": _sz_o, "staff": _st_o}
                _injected = False
                if isinstance(_pm_o, dict):
                    for _vp_o in (_pm_o.get("voices") or []):
                        if isinstance(_vp_o, dict) and int(_vp_o.get("default_staff") or (2 if int(_vp_o.get("voice") or 1) >= 5 else 1)) == _st_o and (_vp_o.get("events") or []):
                            _le_o = _vp_o["events"][-1]
                            if isinstance(_le_o, dict):
                                _le_o.setdefault("directions_after", []).append(_stop_d)
                                _injected = True
                                break
                if not _injected:
                    _mc_o.setdefault("header_directions", []).insert(0, _stop_d)
                del _san_open_oct[_st_o]
        for _s_o, _t_o, _sz_o in _m_oct_evs:
            if _t_o in ("down", "up"):
                _san_open_oct[_s_o] = (_t_o, _sz_o, _mi_o)
            elif _t_o == "stop":
                _san_open_oct.pop(_s_o, None)
        for _st_h in _has_notes_st:
            _san_prev_m[_st_h] = _mc_o
    active_play_mute: dict[int, str | None] = {k: None for k in range(1, n_staves + 1)}
    pending_open_mute: dict[int, bool] = {k: False for k in range(1, n_staves + 1)}
    active_inst_ref: list[str | None] = [None]
    transpose_cfg = spec.get("transpose")
    tab_staff_tunings: dict[int, list[tuple[str, int, int]]] = {}
    part_name_low = str(spec.get("part_name") or (spec.get("metadata") or {}).get("part_name") or "").lower()
    part_sound_low = str(spec.get("instrument_sound") or (spec.get("metadata") or {}).get("instrument_sound") or "").lower()
    for k in range(1, n_staves + 1):
        st_info_k = init_staves[k - 1] if k - 1 < len(init_staves) else {}
        is_tab_k = (parse_clef_code(active_clef[k])[0] == "TAB") or (str(st_info_k.get("staff_type") or "").strip().lower() == "tab")
        if is_tab_k:
            sl_k = int(st_info_k.get("staff_lines") or spec.get("tab_lines") or (4 if "bass" in part_name_low else 6))
            tab_staff_tunings[k] = default_tab_tuning(sl_k, part_name_low)
    # Electric/Acoustic Bass sounds 1 octave below written Bass clef: emit explicit -1 octave transpose
    # so MuseScore/WebMscore aligns written Staff-1/Staff-2 pitches against sounding E1-A1-D2-G2 staff-tuning.
    is_bass_tab_part = bool(tab_staff_tunings) and ("bass" in part_name_low or "pluck.bass" in part_sound_low)
    if is_bass_tab_part and not isinstance(transpose_cfg, dict):
        transpose_cfg = {"diatonic": 0, "chromatic": 0, "octave_change": -1}

    total_notes = 0
    measure_reports: list[dict[str, Any]] = []

    lp_widths = (layout_plan.get("measure_widths") or {}) if isinstance(layout_plan, dict) else {}
    lp_prints = (layout_plan.get("prints") or {}) if isinstance(layout_plan, dict) else {}
    lp_staff_dists = (layout_plan.get("staff_dists") or {}) if isinstance(layout_plan, dict) else {}

    for m_idx, m_cfg in enumerate(measures):
        m_num = m_cfg.get("global_m") or m_cfg.get("number") or (m_idx + 1)
        gm_int = int(m_num) if str(m_num).isdigit() else (m_idx + 1)
        m_attrs = {"number": str(m_num)}
        if m_cfg.get("unmeasured"):
            m_attrs["implicit"] = "yes"
        if gm_int in lp_widths:
            m_attrs["width"] = f"{float(lp_widths[gm_int]):.2f}"
        m_el = ET.SubElement(part_el, "measure", m_attrs)

        # Emit source-faithful <print> BEFORE <attributes> (strict MusicXML 4.0 DTD order)
        pr_info = lp_prints.get(gm_int)
        st_dists = lp_staff_dists.get((part_id, gm_int)) or []
        if pr_info or st_dists:
            pr_attrs: dict[str, str] = {}
            if pr_info:
                if pr_info.get("new_page"):
                    pr_attrs["new-page"] = "yes"
                elif pr_info.get("new_system"):
                    pr_attrs["new-system"] = "yes"
            need_page_el = bool(is_first_part and pr_info and pr_info.get("page_layout"))
            need_sys_el = bool(is_first_part and pr_info and pr_info.get("system_layout"))
            if pr_attrs or need_page_el or need_sys_el or st_dists:
                pr_el = ET.SubElement(m_el, "print", pr_attrs)
                if need_page_el:
                    pl = pr_info["page_layout"]
                    pl_el = ET.SubElement(pr_el, "page-layout")
                    ET.SubElement(pl_el, "page-height").text = f"{pl['height']:.2f}"
                    ET.SubElement(pl_el, "page-width").text = f"{pl['width']:.2f}"
                    pm_el = ET.SubElement(pl_el, "page-margins", {"type": "both"})
                    ET.SubElement(pm_el, "left-margin").text = f"{pl['margin_left']:.2f}"
                    ET.SubElement(pm_el, "right-margin").text = f"{pl['margin_right']:.2f}"
                    ET.SubElement(pm_el, "top-margin").text = f"{pl['margin_top']:.2f}"
                    ET.SubElement(pm_el, "bottom-margin").text = f"{pl['margin_bottom']:.2f}"
                if need_sys_el:
                    sl = pr_info["system_layout"]
                    sl_el = ET.SubElement(pr_el, "system-layout")
                    sm_el = ET.SubElement(sl_el, "system-margins")
                    ET.SubElement(sm_el, "left-margin").text = f"{sl['left_margin']:.2f}"
                    ET.SubElement(sm_el, "right-margin").text = f"{sl['right_margin']:.2f}"
                    if sl.get("system_distance") is not None:
                        ET.SubElement(sl_el, "system-distance").text = f"{sl['system_distance']:.2f}"
                    if sl.get("top_system_distance") is not None:
                        ET.SubElement(sl_el, "top-system-distance").text = f"{sl['top_system_distance']:.2f}"
                for st_num, dist_val in st_dists:
                    stl_attrs = {"number": str(st_num)} if (n_staves > 1 or st_num > 1) else {}
                    stl_el = ET.SubElement(pr_el, "staff-layout", stl_attrs)
                    ET.SubElement(stl_el, "staff-distance").text = f"{float(dist_val):.2f}"

        voices_raw = _iter_measure_voices(m_cfg)
        voices_norm = _dedupe_voice_ids(voices_raw, n_staves)

        # Bar-start attribute changes
        attr_changes = [ac for ac in (m_cfg.get("attributes_changes") or []) if isinstance(ac, dict)]
        bar_start_changes = [ac for ac in attr_changes if int(ac.get("at_event_idx") or 0) <= 0]
        mid_bar_changes = [ac for ac in attr_changes if int(ac.get("at_event_idx") or 0) > 0]

        new_ts_raw = m_cfg.get("time_sig") or m_cfg.get("time_signature")
        if not new_ts_raw and m_cfg.get("senza_misura"):
            new_ts_raw = {"senza_misura": m_cfg["senza_misura"]}
        ts_spec = parse_time_sig_spec(new_ts_raw) if new_ts_raw else None
        norm_ts_str = ts_spec["canonical_key"] if ts_spec is not None else None
        is_senza_misura = bool(ts_spec and ts_spec.get("senza_misura"))
        ts_changed = ts_spec is not None and (m_idx == 0 or norm_ts_str != active_ts_str)
        if ts_spec is not None:
            active_ts_str = norm_ts_str
            active_ts_spec = ts_spec
            if not is_senza_misura:
                active_bar_q = ts_spec["quarters_per_bar"]
                active_beat_type = int(ts_spec["beat_type"] or 4)

        key_changed = False
        new_fifths_val: int | None = None
        new_key_cancel: int | None = m_cfg.get("key_cancel")
        new_key_mode: str | None = m_cfg.get("key_mode")
        new_custom_key: list[dict[str, Any]] | None = (
            m_cfg.get("custom_key")
            if isinstance(m_cfg.get("custom_key"), list)
            else (spec.get("custom_key") if m_idx == 0 and isinstance(spec.get("custom_key"), list) else None)
        )
        if eff_contemp and isinstance(m_cfg.get("custom_key"), list) and m_cfg["custom_key"]:
            key_changed = True
        clef_changes_start: dict[int, str | dict[str, Any]] = {}
        mid_transpose_cfg: dict[str, Any] | None = None
        for ac in bar_start_changes:
            st_k = max(1, min(n_staves, int(ac.get("staff") or 1)))
            if ac.get("clef") and ac["clef"] != active_clef.get(st_k):
                _ac_cl = ac["clef"] if isinstance(ac["clef"], dict) else str(ac["clef"])
                clef_changes_start[st_k] = _ac_cl
                active_clef[st_k] = _ac_cl
            if ac.get("fifths") is not None and int(ac["fifths"]) != active_fifths.get(st_k):
                key_changed = True
                new_fifths_val = int(ac["fifths"])
                active_fifths[st_k] = int(ac["fifths"])
            if ac.get("cancel") is not None:
                key_changed = True
                new_key_cancel = int(ac["cancel"])
            if ac.get("mode"):
                new_key_mode = str(ac["mode"])
            if eff_contemp and isinstance(ac.get("custom_key"), list) and ac["custom_key"]:
                key_changed = True
                new_custom_key = ac["custom_key"]
            if isinstance(ac.get("transpose"), dict):
                mid_transpose_cfg = ac["transpose"]

        # Timed free bars (Contemporary opt-in: e.g. duration_seconds=8 -> "ca. 8\"" + exact playback tempo)
        dur_sec_val: float | None = None
        if eff_contemp and m_cfg.get("duration_seconds") is not None:
            try:
                _ds = float(m_cfg["duration_seconds"])
                if _ds > 0:
                    dur_sec_val = _ds
            except (TypeError, ValueError):
                pass

        # Compute unmeasured bar length from longest voice (or explicit unmeasured_quarters for all-rest synced bars)
        unmeasured = bool(m_cfg.get("unmeasured")) or (dur_sec_val is not None and not (ts_spec and not is_senza_misura))
        voice_q_totals: list[Fraction] = []
        for _, _, v in voices_norm:
            vq = sum((event_quarters(e) for e in (v.get("events") or [])), Fraction(0, 1))
            voice_q_totals.append(vq)
        max_vq = max(voice_q_totals) if voice_q_totals else Fraction(0, 1)
        if unmeasured or is_senza_misura or (active_ts_spec and active_ts_spec.get("senza_misura")):
            uq_raw = m_cfg.get("unmeasured_quarters")
            if uq_raw is not None:
                try:
                    uq_frac = Fraction(str(uq_raw)).limit_denominator(64)
                    if uq_frac > max_vq:
                        max_vq = uq_frac
                except Exception:
                    pass
            if max_vq <= 0:
                max_vq = active_bar_q

        restore_ts_after_unmeasured = (
            (not unmeasured)
            and (not is_senza_misura)
            and prev_was_unmeasured
            and (not ts_changed)
            and not (active_ts_spec and active_ts_spec.get("senza_misura"))
        )
        mr_act_raw, mr_sl_raw = _parse_measure_repeat_action(m_cfg.get("measure_repeat"))
        if mr_act_raw == "start":
            if active_mrep_slashes == mr_sl_raw:
                mr_emit: tuple[str | None, int] = (None, 0)
            else:
                mr_emit = ("start", mr_sl_raw)
                active_mrep_slashes = mr_sl_raw
        elif mr_act_raw == "stop" or active_mrep_slashes > 0:
            mr_emit = ("stop", 0)
            active_mrep_slashes = 0
        else:
            mr_emit = (None, 0)

        br_act_raw, br_sl_raw, br_dots_raw = _parse_beat_repeat_action(m_cfg.get("beat_repeat"))
        if br_act_raw == "start":
            if active_brep_slashes == br_sl_raw:
                br_emit: tuple[str | None, int, bool] = (None, 1, False)
            else:
                br_emit = ("start", br_sl_raw, br_dots_raw)
                active_brep_slashes = br_sl_raw
        elif br_act_raw == "stop" or active_brep_slashes > 0:
            br_emit = ("stop", 1, False)
            active_brep_slashes = 0
        else:
            br_emit = (None, 1, False)

        sl_act_raw, sl_stems_raw = _parse_slash_style_action(m_cfg.get("slash_notation"))
        if sl_act_raw == "start":
            if active_slash_style:
                sl_emit: tuple[str | None, str] = (None, "no")
            else:
                sl_emit = ("start", sl_stems_raw)
                active_slash_style = True
        elif sl_act_raw == "stop" or active_slash_style:
            sl_emit = ("stop", "no")
            active_slash_style = False
        else:
            sl_emit = (None, "no")

        has_measure_style = bool(
            mr_emit[0]
            or br_emit[0]
            or sl_emit[0]
            or (isinstance(m_cfg.get("multiple_rest"), int) and m_cfg["multiple_rest"] >= 2)
        )
        need_attrs = (
            (m_idx == 0)
            or ts_changed
            or unmeasured
            or restore_ts_after_unmeasured
            or key_changed
            or bool(clef_changes_start)
            or (mid_transpose_cfg is not None)
            or has_measure_style
        )
        bar_start_clef_els: dict[int, ET.Element] = {}
        if need_attrs:
            attr_el = ET.SubElement(m_el, "attributes")
            if m_idx == 0:
                ET.SubElement(attr_el, "divisions").text = str(divisions)
                if not is_unpitched_part:
                    raw_sk = (m_cfg.get("staff_keys") or spec.get("staff_keys")) if eff_contemp else None
                    if isinstance(raw_sk, dict) and raw_sk and n_staves > 1:
                        for sk_k, sk_v in sorted(raw_sk.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 99):
                            st_num_k = int(sk_k)
                            if isinstance(sk_v, dict):
                                _append_key_el(
                                    attr_el,
                                    fifths=int(sk_v.get("fifths", active_fifths.get(st_num_k, 0))),
                                    cancel=sk_v.get("cancel"),
                                    mode=sk_v.get("mode"),
                                    custom_key=sk_v.get("custom_key"),
                                    staff_num=st_num_k,
                                    contemporary_extension=eff_contemp,
                                )
                            elif isinstance(sk_v, list):
                                _append_key_el(
                                    attr_el,
                                    custom_key=sk_v,
                                    staff_num=st_num_k,
                                    contemporary_extension=eff_contemp,
                                )
                            else:
                                _append_key_el(
                                    attr_el,
                                    fifths=int(sk_v),
                                    staff_num=st_num_k,
                                    contemporary_extension=eff_contemp,
                                )
                    else:
                        _append_key_el(
                            attr_el,
                            fifths=active_fifths.get(1, 0),
                            cancel=new_key_cancel,
                            mode=new_key_mode,
                            custom_key=new_custom_key,
                            contemporary_extension=eff_contemp,
                        )
            elif key_changed and not is_unpitched_part:
                _append_key_el(
                    attr_el,
                    fifths=(new_fifths_val if new_fifths_val is not None else active_fifths.get(1, 0)),
                    cancel=new_key_cancel,
                    mode=new_key_mode,
                    custom_key=new_custom_key,
                    contemporary_extension=eff_contemp,
                )

            raw_st = m_cfg.get("staff_times") if eff_contemp else None
            if isinstance(raw_st, dict) and raw_st and n_staves > 1:
                first_st_q = None
                for st_k, st_v in sorted(raw_st.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 99):
                    st_sp = parse_time_sig_spec(st_v)
                    if st_sp is not None:
                        _append_time_el(attr_el, st_sp, staff_num=int(st_k), contemporary_extension=eff_contemp)
                        if first_st_q is None and not st_sp.get("senza_misura"):
                            first_st_q = st_sp["quarters_per_bar"]
                bar_expected_q = first_st_q if first_st_q is not None else active_bar_q
            elif is_senza_misura and ts_spec is not None:
                if ts_changed or m_idx == 0:
                    _append_time_el(attr_el, ts_spec, contemporary_extension=eff_contemp)
                bar_expected_q = max_vq
            elif unmeasured:
                bt = 4
                while (max_vq * bt / 4).denominator != 1 and bt < 256:
                    bt *= 2
                beats_val = max(1, int(round(float(max_vq * bt / 4))))
                t_el = ET.SubElement(attr_el, "time", {"print-object": "no"})
                ET.SubElement(t_el, "beats").text = str(beats_val)
                ET.SubElement(t_el, "beat-type").text = str(bt)
                bar_expected_q = Fraction(beats_val * 4, bt)
            elif ts_changed and ts_spec is not None:
                _append_time_el(attr_el, ts_spec, contemporary_extension=eff_contemp)
                bar_expected_q = ts_spec["quarters_per_bar"]
            elif restore_ts_after_unmeasured:
                act_spec = active_ts_spec or parse_time_sig_spec("4/4")
                assert act_spec is not None
                _append_time_el(attr_el, act_spec, print_object="no", contemporary_extension=eff_contemp)
                bar_expected_q = act_spec["quarters_per_bar"]
            else:
                bar_expected_q = max_vq if (active_ts_spec and active_ts_spec.get("senza_misura")) else active_bar_q

            if m_idx == 0 and n_staves > 1:
                ET.SubElement(attr_el, "staves").text = str(n_staves)

            if m_idx == 0:
                for k in range(1, n_staves + 1):
                    _append_clef_el(attr_el, active_clef[k], k if n_staves > 1 else None)
            else:
                for k, cl_code in sorted(clef_changes_start.items()):
                    _append_clef_el(attr_el, cl_code, k if n_staves > 1 else None)
                    for child in reversed(list(attr_el)):
                        if child.tag == "clef":
                            bar_start_clef_els[k] = child
                            break

            if m_idx == 0:
                for k in range(1, n_staves + 1):
                    st_info = init_staves[k - 1] if k - 1 < len(init_staves) else {}
                    cl_sign = parse_clef_code(active_clef[k])[0]
                    is_tab_st = (cl_sign == "TAB") or (str(st_info.get("staff_type") or "").strip().lower() == "tab")
                    st_lines_k = int(
                        st_info.get("staff_lines")
                        or (spec.get("tab_lines") if is_tab_st and spec.get("tab_lines") else (6 if is_tab_st else (staff_lines if n_staves == 1 else 5)))
                    )
                    sd_attrs = {"number": str(k)} if n_staves > 1 else {}
                    sd_staff_type = str(st_info.get("musicxml_staff_type") or "").strip().lower()
                    if sd_staff_type not in VALID_STAFF_TYPES:
                        _raw_st_t = str(st_info.get("staff_type") or "").strip().lower()
                        sd_staff_type = _raw_st_t if _raw_st_t in VALID_STAFF_TYPES else ""
                    sd_staff_size = st_info.get("staff_size")
                    sd_line_details = st_info.get("line_details") if (eff_contemp and isinstance(st_info.get("line_details"), list)) else None
                    need_sd = is_tab_st or (st_lines_k != 5) or bool(sd_staff_type) or (sd_staff_size is not None) or bool(sd_line_details)
                    if need_sd:
                        sd_el = ET.SubElement(attr_el, "staff-details", sd_attrs)
                        if sd_staff_type:
                            ET.SubElement(sd_el, "staff-type").text = sd_staff_type
                        if is_tab_st or st_lines_k != 5 or sd_line_details:
                            ET.SubElement(sd_el, "staff-lines").text = str(st_lines_k)
                        if sd_line_details:
                            for ld in sd_line_details:
                                if not isinstance(ld, dict) or ld.get("line") is None:
                                    continue
                                ld_attrs: dict[str, str] = {"line": str(int(ld["line"]))}
                                ld_lt = str(ld.get("line_type") or ld.get("line-type") or "").strip().lower()
                                if ld_lt in VALID_LINE_TYPES:
                                    ld_attrs["line-type"] = ld_lt
                                if ld.get("print_object") in ("yes", "no"):
                                    ld_attrs["print-object"] = str(ld["print_object"])
                                ET.SubElement(sd_el, "line-detail", ld_attrs)
                        if is_tab_st:
                            tuning_raw = st_info.get("tuning") or spec.get("tab_tuning")
                            if not tuning_raw:
                                tuning_raw = default_tab_tuning(st_lines_k, str(spec.get("part_name") or ""))
                            for line_i, t_item in enumerate(tuning_raw, start=1):
                                if isinstance(t_item, dict):
                                    t_step = str(t_item.get("step") or "E")
                                    t_alt = int(t_item.get("alter") or 0)
                                    t_oct = int(t_item.get("octave") or 2)
                                else:
                                    t_step, t_alt, t_oct = str(t_item[0]), int(t_item[1]), int(t_item[2])
                                st_tun = ET.SubElement(sd_el, "staff-tuning", {"line": str(line_i)})
                                ET.SubElement(st_tun, "tuning-step").text = t_step
                                if t_alt != 0:
                                    ET.SubElement(st_tun, "tuning-alter").text = str(t_alt)
                                ET.SubElement(st_tun, "tuning-octave").text = str(t_oct)
                            capo_v = st_info.get("capo") if st_info.get("capo") is not None else spec.get("capo")
                            if capo_v and int(capo_v) > 0:
                                ET.SubElement(sd_el, "capo").text = str(int(capo_v))
                        if sd_staff_size is not None:
                            try:
                                ET.SubElement(sd_el, "staff-size").text = str(float(sd_staff_size))
                            except (TypeError, ValueError):
                                pass

            eff_tr = mid_transpose_cfg if mid_transpose_cfg is not None else (transpose_cfg if m_idx == 0 else None)
            if isinstance(eff_tr, dict):
                chrom = int(eff_tr.get("chromatic") or 0)
                diat = int(eff_tr.get("diatonic") or 0)
                oct_c = int(eff_tr.get("octave_change") or 0)
                if chrom != 0 or diat != 0 or oct_c != 0 or mid_transpose_cfg is not None:
                    tr_el = ET.SubElement(attr_el, "transpose")
                    ET.SubElement(tr_el, "diatonic").text = str(diat)
                    ET.SubElement(tr_el, "chromatic").text = str(chrom)
                    if oct_c != 0:
                        ET.SubElement(tr_el, "octave-change").text = str(oct_c)

            if has_measure_style:
                _append_measure_style_el(attr_el, m_cfg, mr_emit=mr_emit, sl_emit=sl_emit, br_emit=br_emit)
        else:
            bar_expected_q = max_vq if (active_ts_spec and active_ts_spec.get("senza_misura")) else active_bar_q
        prev_was_unmeasured = unmeasured

        # Left barline (forward repeat / opening volta bracket) MUST precede notes
        left_bl = m_cfg.get("left_barline")
        if not left_bl and str(m_cfg.get("repeat") or "").lower() in ("forward", "both"):
            left_bl = {"bar_style": "heavy-light", "repeat": "forward"}
        _append_barline_el(m_el, "left", left_bl)

        # Contemporary timed-seconds free bar (e.g. duration_seconds=8 -> printed "ca. 8\"" + exact playback tempo)
        if dur_sec_val is not None and max_vq > 0:
            sec_str = str(int(dur_sec_val)) if float(dur_sec_val).is_integer() else str(dur_sec_val)
            sec_lbl = str(m_cfg.get("duration_seconds_text") or f'ca. {sec_str}"').strip()
            calc_bpm = round(max(1.0, float(max_vq) * 60.0 / float(dur_sec_val)), 2)
            _emit_single_direction(
                m_el,
                {
                    "type": "words",
                    "text": sec_lbl,
                    "placement": "above",
                    "italic": True,
                    "tempo_bpm": int(calc_bpm) if abs(calc_bpm - round(calc_bpm)) < 1e-6 else calc_bpm,
                },
                n_staves,
                default_staff=1,
                contemporary_extension=eff_contemp,
            )

        # Header directions (tempo, variation/section title, rehearsal mark) ALWAYS sit above the staff
        for hd in m_cfg.get("header_directions") or []:
            if isinstance(hd, dict):
                hd_norm = _normalize_direction_dict(hd)
                if str(hd_norm.get("type") or "").lower() in ("words", "metronome", "rehearsal"):
                    hd_norm["placement"] = "above"
                hd_st = int(hd_norm.get("staff") or 1)
                _update_octave_shift_state(hd_norm, active_oct_shift, default_staff=hd_st)
                _update_band_playback_state(
                    hd_norm, active_play_mute, pending_open_mute, active_inst_ref, hd_st, part_id, is_drum_kit
                )
                _append_direction(
                    m_el, hd_norm, n_staves, default_staff=1, active_ts=active_ts_str,
                    normalize_playback_terms=normalize_playback_terms, tempo_state=tempo_state,
                    measure_num=int(m_num), part_id=part_id, term_log=term_log,
                    contemporary_extension=eff_contemp,
                )

        # Measure-level chord symbols (<harmony>) emitted right before notes (with <offset> for mid-bar beats)
        for h_item in m_cfg.get("harmonies") or []:
            h_offset_div: int | None = None
            h_staff = 1
            if isinstance(h_item, dict):
                h_staff = int(h_item.get("staff") or 1)
                beat_v = h_item.get("beat")
                if beat_v is not None:
                    try:
                        bf = float(beat_v)
                        if bf > 1.0:
                            beat_q = Fraction(4, max(1, active_beat_type))
                            off_q = Fraction(bf - 1.0).limit_denominator(64) * beat_q
                            h_offset_div = max(1, int(round(float(off_q * divisions))))
                    except (TypeError, ValueError):
                        pass
            _append_harmony_el(m_el, h_item, n_staves=n_staves, staff_num=h_staff, offset_div=h_offset_div)

        voices_per_staff_m: dict[int, int] = {}
        for _, d_st_tmp, _ in voices_norm:
            voices_per_staff_m[d_st_tmp] = voices_per_staff_m.get(d_st_tmp, 0) + 1

        # Pre-populate missing staves as empty measure-rest voices BEFORE emission so we never append a
        # <backup> after a trailing-grace voice (MuseScore/WebMscore attaches grace notes followed by <backup>
        # to the start of the next voice instead of emitting <grace...after/> before the barline!).
        if n_staves > 1:
            covered_init = {d_st_tmp for _, d_st_tmp, _ in voices_norm}
            for missing_s in range(1, n_staves + 1):
                if missing_s not in covered_init:
                    miss_vid = (missing_s - 1) * 4 + 1
                    voices_norm.append((miss_vid, missing_s, {"voice": miss_vid, "default_staff": missing_s, "events": []}))

        # Emit voices sequentially, rewinding cursor via <backup> between voices
        expected_bar_div = int(round(float(bar_expected_q * divisions)))
        cursor = 0
        voice_reports: list[dict[str, Any]] = []

        mid_by_staff_idx: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for mc in mid_bar_changes:
            st_k = max(1, min(n_staves, int(mc.get("staff") or 1)))
            mid_by_staff_idx.setdefault((st_k, int(mc.get("at_event_idx") or 0)), []).append(mc)

        bar_entry_clef = dict(active_clef)
        # Pre-scan all voices' chronological clef_before positions so interleaved multi-voice clefs
        # on the same staff (e.g. v5 G2@1.5, v6 F4@2.0, v5 G2@3.5) never falsely dedup the second G2!
        clef_timeline_pre: dict[int, list[tuple[int, str]]] = {
            st_k: [(0, bar_entry_clef.get(st_k, "G2"))]
            for st_k in range(1, n_staves + 1)
        }
        for _, d_st_cl, v_cfg_cl in voices_norm:
            t_scan = 0
            for ev_cl in (v_cfg_cl.get("events") or []):
                if not isinstance(ev_cl, dict):
                    continue
                if ev_cl.get("clef_before"):
                    st_cl = max(1, min(n_staves, int(ev_cl.get("staff") or d_st_cl)))
                    clef_timeline_pre.setdefault(st_cl, []).append((t_scan, str(ev_cl["clef_before"])))
                if not ev_cl.get("chord") and not ev_cl.get("grace"):
                    _dq_cl = event_quarters(ev_cl)
                    t_scan += max(0, int(round(float(_dq_cl * divisions))))
        for st_cl in clef_timeline_pre:
            clef_timeline_pre[st_cl].sort(key=lambda x: x[0])

        def _prev_clef_before(st_num: int, t_div: int) -> str:
            prev_c = bar_entry_clef.get(st_num, "G2")
            for t_ev, cl_ev in (clef_timeline_pre.get(st_num) or []):
                if t_ev < t_div:
                    prev_c = cl_ev
            return prev_c

        emitted_clef_at: set[tuple[int, int, str]] = set()

        bar_entry_oct_shift = dict(active_oct_shift)
        oct_timeline: dict[int, list[tuple[int, int, int]]] = {
            st_k: [(0, 0, bar_entry_oct_shift.get(st_k, 0))]
            for st_k in range(1, n_staves + 1)
        }
        oct_seq = 1

        # Stable-reorder voices so any voice ending with trailing measure-end grace notes is emitted LAST
        # (immediately before <barline> / </measure>, with NO following <backup>). Pre-scan octave shifts in
        # original order first if reordering occurs so secondary voices on the same staff still inherit 8va/8vb.
        def _has_trailing_grace(v_item: tuple[int, int, dict[str, Any]]) -> bool:
            v_evs = v_item[2].get("events") or []
            return bool(v_evs and isinstance(v_evs[-1], dict) and v_evs[-1].get("grace"))

        if any(_has_trailing_grace(v_it) for v_it in voices_norm[:-1]):
            for _, d_st_o, v_cfg_o in voices_norm:
                v_oct_scan = dict(bar_entry_oct_shift)
                t_o = 0
                for ev_o in (v_cfg_o.get("events") or []):
                    if not isinstance(ev_o, dict):
                        continue
                    for d_o in (ev_o.get("directions_before") or []):
                        if _is_octave_shift_dir(d_o):
                            _prev_o = dict(v_oct_scan)
                            _update_octave_shift_state(d_o, v_oct_scan, default_staff=d_st_o)
                            _st_o = int(_normalize_direction_dict(d_o).get("staff") or d_st_o)
                            for _u_o in set(list(v_oct_scan.keys()) + [_st_o]):
                                if _u_o == _st_o or v_oct_scan.get(_u_o) != _prev_o.get(_u_o):
                                    oct_timeline.setdefault(_u_o, []).append((t_o, oct_seq, v_oct_scan.get(_u_o, 0)))
                                    oct_seq += 1
                    if not ev_o.get("chord") and not ev_o.get("grace"):
                        t_o += max(0, int(round(float(event_quarters(ev_o) * divisions))))
                    for d_o in (ev_o.get("directions_after") or []):
                        if _is_octave_shift_dir(d_o):
                            _prev_o = dict(v_oct_scan)
                            _update_octave_shift_state(d_o, v_oct_scan, default_staff=d_st_o)
                            _st_o = int(_normalize_direction_dict(d_o).get("staff") or d_st_o)
                            for _u_o in set(list(v_oct_scan.keys()) + [_st_o]):
                                if _u_o == _st_o or v_oct_scan.get(_u_o) != _prev_o.get(_u_o):
                                    oct_timeline.setdefault(_u_o, []).append((t_o, oct_seq, v_oct_scan.get(_u_o, 0)))
                                    oct_seq += 1
            voices_norm = [v_it for v_it in voices_norm if not _has_trailing_grace(v_it)] + [
                v_it for v_it in voices_norm if _has_trailing_grace(v_it)
            ]

        def _oct_shift_at(st_num: int, t_div: int) -> int:
            tl = oct_timeline.get(st_num) or []
            best_val = bar_entry_oct_shift.get(st_num, 0)
            best_key = (-1, -1)
            for t_ev, seq_ev, val_ev in tl:
                if t_ev <= t_div and (t_ev, seq_ev) >= best_key:
                    best_key = (t_ev, seq_ev)
                    best_val = val_ev
            return best_val

        for v_pos, (vid, d_staff, v_cfg) in enumerate(voices_norm):
            if v_pos > 0 and cursor > 0:
                bk_el = ET.SubElement(m_el, "backup")
                ET.SubElement(bk_el, "duration").text = str(cursor)
                cursor = 0
            voice_oct_shift = dict(bar_entry_oct_shift)
            voice_emitted_oct_staves: set[int] = set()

            evs = list(v_cfg.get("events") or [])
            if not evs:
                adv = _append_note_el(
                    m_el,
                    {"kind": "measure_rest", "staff": d_staff},
                    divisions,
                    vid,
                    d_staff,
                    n_staves,
                    is_unpitched_part,
                    bar_expected_q,
                    part_id=part_id or "P1",
                    is_drum_kit=is_drum_kit,
                )
                cursor += adv
                total_notes += 1
            else:
                # Propagate `arpeggiate` across all simultaneous notes in a chord cluster
                # (standard MusicXML requires `<arpeggiate/>` on every chord tone, even when an
                # agent only tags the bottom/first note of the rolled chord).
                _arp_i = 0
                while _arp_i < len(evs):
                    if isinstance(evs[_arp_i], dict) and str(evs[_arp_i].get("kind") or "note").lower() == "note" and not evs[_arp_i].get("grace"):
                        _arp_j = _arp_i + 1
                        while (
                            _arp_j < len(evs)
                            and isinstance(evs[_arp_j], dict)
                            and str(evs[_arp_j].get("kind") or "note").lower() == "note"
                            and bool(evs[_arp_j].get("chord"))
                        ):
                            _arp_j += 1
                        if _arp_j - _arp_i >= 2:
                            _arp_val = next((evs[_k].get("arpeggiate") for _k in range(_arp_i, _arp_j) if evs[_k].get("arpeggiate")), None)
                            if _arp_val:
                                for _k in range(_arp_i, _arp_j):
                                    if not evs[_k].get("arpeggiate"):
                                        evs[_k] = dict(evs[_k], arpeggiate=_arp_val)
                        _arp_i = _arp_j
                    else:
                        _arp_i += 1
                pending_after: list[tuple[dict[str, Any], int]] = []
                active_chord_trem_type: str | None = None
                for ev_i, ev in enumerate(evs):
                    if not ev.get("chord"):
                        _, _tt = parse_tremolo(ev)
                        active_chord_trem_type = _tt if _tt in ("start", "stop") else None
                    if ev.get("clef_before"):
                        st_k = max(1, min(n_staves, int(ev.get("staff") or d_staff)))
                        new_cl = str(ev["clef_before"])
                        prev_cl_chrono = _prev_clef_before(st_k, cursor)
                        if new_cl != prev_cl_chrono and (st_k, cursor, new_cl) not in emitted_clef_at:
                            emitted_clef_at.add((st_k, cursor, new_cl))
                            active_clef[st_k] = new_cl
                            if cursor == 0 and st_k in bar_start_clef_els:
                                # Never emit two conflicting clefs at tick 0 on the same staff; update bar-start clef in place
                                sign, line, oct_ch = parse_clef_code(new_cl)
                                cl_el = bar_start_clef_els[st_k]
                                cl_el.clear()
                                if n_staves > 1:
                                    cl_el.set("number", str(st_k))
                                ET.SubElement(cl_el, "sign").text = sign
                                ET.SubElement(cl_el, "line").text = str(line)
                                if oct_ch:
                                    ET.SubElement(cl_el, "clef-octave-change").text = str(oct_ch)
                            else:
                                a_mid = ET.SubElement(m_el, "attributes")
                                _append_clef_el(a_mid, new_cl, st_k if n_staves > 1 else None)
                    for mc in mid_by_staff_idx.pop((d_staff, ev_i), []):
                        st_k = max(1, min(n_staves, int(mc.get("staff") or d_staff)))
                        if mc.get("clef") and mc["clef"] != active_clef.get(st_k):
                            active_clef[st_k] = mc["clef"] if isinstance(mc["clef"], dict) else str(mc["clef"])
                            a_mid = ET.SubElement(m_el, "attributes")
                            _append_clef_el(a_mid, active_clef[st_k], st_k if n_staves > 1 else None)

                    ev_staff = int(ev.get("staff") or d_staff)
                    if not ev.get("chord") and (ev.get("harmony") or ev.get("chord_symbol")):
                        _append_harmony_el(
                            m_el,
                            ev.get("harmony") or ev.get("chord_symbol"),
                            n_staves=n_staves,
                            staff_num=ev_staff,
                        )

                    bef_dirs = list(ev.get("directions_before") or [])
                    has_explicit_ped_bef = any(
                        isinstance(x, dict) and str(_normalize_direction_dict(x).get("type") or "").lower() == "pedal"
                        for x in bef_dirs
                    )
                    for d in bef_dirs:
                        # Avoid double <pedal/> when VLM emits both words='2 Ped.' and an explicit pedal event
                        if has_explicit_ped_bef and isinstance(d, dict):
                            dn = _normalize_direction_dict(d)
                            if str(dn.get("type") or "").lower() == "words":
                                low_w = str(dn.get("text") or "").strip().lower().replace(" ", "")
                                if low_w in ("ped.", "ped", "*"):
                                    continue
                                if low_w in ("2ped.", "2ped", "les2ped.", "deuxped."):
                                    d = dict(dn, text="2 ", italic=True)
                        # Keep octave_shift anchored to the voice's home staff (d_staff) unless explicitly set
                        # so a cross-staff dip note inside RH voice 1 never leaks 8va onto LH staff 2.
                        d_st_eff = d_staff if _is_octave_shift_dir(d) else ev_staff
                        if _is_octave_shift_dir(d):
                            _prev_oct_snap = dict(voice_oct_shift)
                            _update_octave_shift_state(d, voice_oct_shift, default_staff=d_st_eff)
                            _st_target = int(_normalize_direction_dict(d).get("staff") or d_st_eff)
                            for _st_u in set(list(voice_oct_shift.keys()) + [_st_target]):
                                if _st_u == _st_target or voice_oct_shift.get(_st_u) != _prev_oct_snap.get(_st_u):
                                    oct_timeline.setdefault(_st_u, []).append((cursor, oct_seq, voice_oct_shift.get(_st_u, 0)))
                                    oct_seq += 1
                                    voice_emitted_oct_staves.add(_st_u)
                        _update_band_playback_state(
                            d, active_play_mute, pending_open_mute, active_inst_ref, d_st_eff, part_id, is_drum_kit
                        )
                        _append_direction(
                            m_el, d, n_staves, default_staff=d_st_eff, active_ts=active_ts_str,
                            normalize_playback_terms=normalize_playback_terms, tempo_state=tempo_state,
                            measure_num=int(m_num), part_id=part_id, term_log=term_log,
                            contemporary_extension=eff_contemp,
                        )

                    if eff_contemp and not ev.get("chord") and ev.get("barline_before"):
                        _append_barline_el(m_el, "middle", ev["barline_before"])
                    if not ev.get("chord") and ev.get("figured_bass"):
                        _append_figured_bass_el(m_el, ev["figured_bass"], divisions=divisions)

                    if str(ev.get("kind") or "").lower() == "forward":
                        fq = Fraction(str(ev.get("quarters") or "0"))
                        fdiv = max(1, int(round(float(fq * divisions))))
                        fw_el = ET.SubElement(m_el, "forward")
                        ET.SubElement(fw_el, "duration").text = str(fdiv)
                        ET.SubElement(fw_el, "voice").text = str(vid)
                        if n_staves > 1:
                            ET.SubElement(fw_el, "staff").text = str(ev_staff)
                        cursor += fdiv
                    else:
                        eff_mute = "off" if pending_open_mute.get(ev_staff) else active_play_mute.get(ev_staff)
                        eff_oct_shift = (
                            voice_oct_shift.get(ev_staff, 0)
                            if ev_staff in voice_emitted_oct_staves
                            else _oct_shift_at(ev_staff, cursor)
                        )
                        if is_bass_tab_part and ev_staff in tab_staff_tunings and ev.get("pitch") and ev.get("string") is not None and ev.get("fret") is not None:
                            try:
                                _tm = tab_string_fret_to_midi(int(ev["string"]), int(ev["fret"]), tab_staff_tunings[ev_staff])
                                _pm = pitch_to_midi(str(ev["pitch"]))
                                if _tm is not None and _pm == _tm:
                                    eff_oct_shift += 1
                            except Exception:
                                pass
                        adv = _append_note_el(
                            m_el,
                            ev,
                            divisions,
                            vid,
                            d_staff,
                            n_staves,
                            is_unpitched_part,
                            bar_expected_q,
                            single_voice_on_staff=(voices_per_staff_m.get(d_staff, 1) == 1),
                            octave_shift_offset=eff_oct_shift,
                            part_id=part_id or "P1",
                            is_drum_kit=is_drum_kit,
                            active_play_mute=eff_mute,
                            active_inst_id=active_inst_ref[0],
                            inherited_tremolo_type=(active_chord_trem_type if ev.get("chord") else None),
                            contemporary_extension=eff_contemp,
                        )
                        if pending_open_mute.get(ev_staff) and str(ev.get("kind") or "note").lower() == "note":
                            pending_open_mute[ev_staff] = False
                        cursor += adv
                        total_notes += 1
                        if eff_contemp and not ev.get("chord") and ev.get("barline_after"):
                            _append_barline_el(m_el, "middle", ev["barline_after"])

                    for d in ev.get("directions_after") or []:
                        d_st_eff = d_staff if _is_octave_shift_dir(d) else ev_staff
                        pending_after.append((d, d_st_eff))

                    # Defer directions_after until AFTER all <chord/> notes sharing this stem so an
                    # octave-shift stop on a chord head never cuts off remaining chord tones mid-chord!
                    next_is_chord = (ev_i + 1 < len(evs)) and bool(evs[ev_i + 1].get("chord"))
                    if not next_is_chord and pending_after:
                        for d, d_st_eff in pending_after:
                            if _is_octave_shift_dir(d):
                                _prev_oct_snap = dict(voice_oct_shift)
                                _update_octave_shift_state(d, voice_oct_shift, default_staff=d_st_eff)
                                _st_target = int(_normalize_direction_dict(d).get("staff") or d_st_eff)
                                for _st_u in set(list(voice_oct_shift.keys()) + [_st_target]):
                                    if _st_u == _st_target or voice_oct_shift.get(_st_u) != _prev_oct_snap.get(_st_u):
                                        oct_timeline.setdefault(_st_u, []).append((cursor, oct_seq, voice_oct_shift.get(_st_u, 0)))
                                        oct_seq += 1
                                        voice_emitted_oct_staves.add(_st_u)
                            _update_band_playback_state(
                                d, active_play_mute, pending_open_mute, active_inst_ref, d_st_eff, part_id, is_drum_kit
                            )
                            _append_direction(
                                m_el, d, n_staves, default_staff=d_st_eff, active_ts=active_ts_str,
                                normalize_playback_terms=normalize_playback_terms, tempo_state=tempo_state,
                                measure_num=int(m_num), part_id=part_id, term_log=term_log,
                                contemporary_extension=eff_contemp,
                            )
                        pending_after.clear()

            voice_reports.append({
                "voice": vid,
                "default_staff": d_staff,
                "actual_div": cursor,
                "expected_div": expected_bar_div,
                "exact": cursor == expected_bar_div,
            })

        # Carry each staff's end-of-measure clef & octave-shift state chronologically into the next measure
        for st_k in range(1, n_staves + 1):
            cl_end = clef_timeline_pre.get(st_k) or []
            if cl_end:
                active_clef[st_k] = cl_end[-1][1]
            tl_end = oct_timeline.get(st_k) or []
            if tl_end:
                tl_end_sorted = sorted(tl_end, key=lambda x: (x[0], x[1]))
                active_oct_shift[st_k] = tl_end_sorted[-1][2]

        # Ensure every staff in a multi-staff measure has at least one note/rest
        if n_staves > 1:
            covered_staves = {vr["default_staff"] for vr in voice_reports}
            for missing_s in range(1, n_staves + 1):
                if missing_s not in covered_staves:
                    if cursor > 0:
                        bk_el = ET.SubElement(m_el, "backup")
                        ET.SubElement(bk_el, "duration").text = str(cursor)
                        cursor = 0
                    miss_vid = (missing_s - 1) * 4 + 1
                    adv = _append_note_el(
                        m_el,
                        {"kind": "measure_rest", "staff": missing_s},
                        divisions,
                        miss_vid,
                        missing_s,
                        n_staves,
                        is_unpitched_part,
                        bar_expected_q,
                        part_id=part_id or "P1",
                        is_drum_kit=is_drum_kit,
                    )
                    cursor += adv
                    total_notes += 1

        right_bl = m_cfg.get("right_barline")
        if str(m_cfg.get("repeat") or "").lower() in ("backward", "both"):
            if isinstance(right_bl, dict):
                right_bl = dict(right_bl, repeat="backward")
            else:
                right_bl = {"bar_style": "light-heavy", "repeat": "backward"}
        _append_barline_el(m_el, "right", right_bl)

        measure_reports.append({
            "global_m": m_num,
            "voices": voice_reports,
            "all_exact": all(vr["exact"] for vr in voice_reports),
        })

    return total_notes, measure_reports


MUSICXML_DTD_CHILD_ORDER: dict[str, list[str]] = {
    "score-part": [
        "identification", "part-link", "part-name", "part-name-display",
        "part-abbreviation", "part-abbreviation-display", "group",
        "score-instrument", "player", "midi-device", "midi-instrument",
    ],
    "score-instrument": [
        "instrument-name", "instrument-abbreviation", "instrument-sound",
        "solo", "ensemble", "virtual-instrument",
    ],
    "midi-instrument": [
        "midi-channel", "midi-name", "midi-bank", "midi-program",
        "midi-unpitched", "volume", "pan", "elevation",
    ],
    "attributes": [
        "footnote", "level", "divisions", "key", "time", "staves", "part-symbol",
        "instruments", "clef", "staff-details", "transpose", "directive", "measure-style",
    ],
    "staff-details": [
        "staff-type", "staff-lines", "line-detail", "staff-tuning", "capo", "staff-size",
    ],
    "staff-tuning": ["tuning-step", "tuning-alter", "tuning-octave"],
    "measure-style": ["multiple-rest", "measure-repeat", "beat-repeat", "slash"],
    "harmony": [
        "root", "function", "kind", "inversion", "bass", "degree", "frame",
        "offset", "footnote", "level", "staff",
    ],
    "frame": ["frame-strings", "frame-frets", "first-fret", "frame-note"],
    "frame-note": ["string", "fret", "fingering", "barre"],
    "figured-bass": ["figure", "duration", "footnote", "level"],
    "figure": ["prefix", "figure-number", "suffix", "extend"],
    "play": ["ipa", "mute", "semi-pitched", "other-play"],
    "note": [
        "grace", "cue", "chord", "pitch", "unpitched", "rest", "duration", "tie", "instrument",
        "footnote", "level", "voice", "type", "dot", "accidental", "time-modification", "stem",
        "notehead", "notehead-text", "staff", "beam", "notations", "lyric", "play", "listen",
    ],
    "notations": [
        "tied", "slur", "tuplet", "glissando", "slide", "ornaments", "technical",
        "articulations", "dynamics", "fermata", "arpeggiate", "non-arpeggiate",
        "accidental-mark", "other-notation",
    ],
    "bend": ["bend-alter", "pre-bend", "release", "with-bar"],
    "harmonic": ["natural", "artificial", "base-pitch", "touching-pitch", "sounding-pitch"],
    "hole": ["hole-type", "hole-closed", "hole-shape"],
    "harmon-mute": ["harmon-closed"],
    "arrow": ["arrow-direction", "arrow-style", "arrowhead", "circular-arrow"],
    "pedal-tuning": ["pedal-step", "pedal-alter"],
    "accord": ["tuning-step", "tuning-alter", "tuning-octave"],
    "accordion-registration": ["accordion-high", "accordion-middle", "accordion-low"],
    "stick": ["stick-type", "stick-material"],
    "tuplet": ["tuplet-actual", "tuplet-normal"],
    "tuplet-actual": ["tuplet-number", "tuplet-type", "tuplet-dot"],
    "tuplet-normal": ["tuplet-number", "tuplet-type", "tuplet-dot"],
    "direction": ["direction-type", "offset", "footnote", "level", "voice", "staff", "sound", "listening"],
    "sound": ["instrument-change", "midi-device", "midi-instrument", "play", "swing", "offset"],
    "clef": ["sign", "line", "clef-octave-change"],
    "key": ["cancel", "fifths", "mode", "key-step", "key-alter", "key-accidental", "key-octave"],
    "pitch": ["step", "alter", "octave"],
    "rest": ["display-step", "display-octave"],
    "barline": ["bar-style", "footnote", "level", "wavy-line", "segno", "coda", "fermata", "ending", "repeat"],
    "time": ["beats", "beat-type", "interchangeable", "senza-misura"],
    "interchangeable": ["time-relation", "beats", "beat-type"],
    "time-modification": ["actual-notes", "normal-notes", "normal-type", "normal-dot"],
    "metronome": ["beat-unit", "beat-unit-dot", "beat-unit-tied", "per-minute", "metronome-arrows", "metronome-note", "metronome-relation"],
    "metronome-note": ["metronome-type", "metronome-dot", "metronome-beam", "metronome-tied", "metronome-tuplet"],
}


def _check_musicxml_dtd_order(root: ET.Element) -> list[str]:
    """Read-only MusicXML 4.0 DTD child-element order check (never mutates XML)."""
    violations: list[str] = []
    for el in root.iter():
        tag = el.tag
        if tag in ("time", "interchangeable"):
            # MusicXML 4.0 DTD: ((beats, beat-type)+, interchangeable?) | senza-misura
            # (interchangeable starts with optional time-relation, then (beats, beat-type)+)
            tags = [c.tag for c in el]
            if tag == "time" and tags == ["senza-misura"]:
                continue
            rem = list(tags)
            if tag == "interchangeable" and rem and rem[0] == "time-relation":
                rem.pop(0)
            if tag == "time" and rem and rem[-1] == "interchangeable":
                rem.pop()
            if not rem or len(rem) % 2 != 0 or any(rem[i] != "beats" or rem[i + 1] != "beat-type" for i in range(0, len(rem), 2)):
                violations.append(f"<{tag}>: {tags}")
                if len(violations) >= 10:
                    break
            continue
        if tag == "key" and any(c.tag == "key-step" for c in el):
            # Non-traditional key: ((key-step, key-alter, key-accidental?)*, key-octave*)
            tags = [c.tag for c in el]
            i = 0
            ok = True
            while i < len(tags) and tags[i] == "key-step":
                if i + 1 >= len(tags) or tags[i + 1] != "key-alter":
                    ok = False
                    break
                i += 2
                if i < len(tags) and tags[i] == "key-accidental":
                    i += 1
            while i < len(tags) and tags[i] == "key-octave":
                i += 1
            if not ok or i != len(tags):
                violations.append(f"<key>: {tags}")
                if len(violations) >= 10:
                    break
            continue
        if tag == "metronome" and any(c.tag == "metronome-note" for c in el):
            # MusicXML 4.0 DTD: (metronome-arrows?, metronome-note+, (metronome-relation, metronome-note+)?)
            tags = [c.tag for c in el]
            rem = list(tags)
            if rem and rem[0] == "metronome-arrows":
                rem.pop(0)
            rel_idxs = [idx for idx, t in enumerate(rem) if t == "metronome-relation"]
            ok = (
                len(rel_idxs) <= 1
                and all(t in ("metronome-note", "metronome-relation") for t in rem)
                and bool(rem)
                and rem[0] == "metronome-note"
                and (not rel_idxs or (rel_idxs[0] > 0 and rel_idxs[0] < len(rem) - 1))
            )
            if not ok:
                violations.append(f"<metronome>: {tags}")
                if len(violations) >= 10:
                    break
            continue
        if tag == "lyric":
            # MusicXML 4.0 DTD: (((syllabic?, text, (elision, syllabic?, text)*, extend?) | extend | laughing | humming), end-line?, end-paragraph?)
            tags = [c.tag for c in el]
            rem = list(tags)
            if rem and rem[-1] == "end-paragraph":
                rem.pop()
            if rem and rem[-1] == "end-line":
                rem.pop()
            if rem in (["laughing"], ["humming"], ["extend"]):
                continue
            if rem and rem[-1] == "extend":
                rem.pop()
            # Remaining must be alternating (syllabic?, text) separated by elision
            ok_lyr = bool(rem) and all(t in ("syllabic", "text", "elision") for t in rem) and ("text" in rem)
            if not ok_lyr:
                violations.append(f"<lyric>: {tags}")
                if len(violations) >= 10:
                    break
            continue
        seq = MUSICXML_DTD_CHILD_ORDER.get(tag)
        if not seq:
            continue
        tags = [c.tag for c in el if c.tag in seq]
        idxs = [seq.index(t) for t in tags]
        if idxs != sorted(idxs):
            violations.append(f"<{tag}>: {tags}")
            if len(violations) >= 10:
                break
    return violations


def _serialize_musicxml(root: ET.Element) -> str:
    rough = ET.tostring(root, encoding="unicode")
    parsed = minidom.parseString(rough)
    pretty_body = "\n".join(line for line in parsed.toprettyxml(indent="  ").splitlines()[1:] if line.strip())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        + pretty_body
        + "\n"
    )


_PLACEHOLDER_TITLES = frozenset({
    "untitled", "full score", "score", "concert pitch", "null", "none",
})
_FILENAME_NOISE_TITLE_RE = re.compile(
    r"(?:\.(?:pdf|png|jpe?g|musicxml|mxl|xml)$"
    r"|_20\d{6}_\d{6}\b"
    r"|_(?:智能高清|高清|HD)(?:_|$)"
    r"|_p\d+(?:-\d+)?(?:_|$)"
    r"|^\d+_[^_]+_[^_]+)",
    re.IGNORECASE,
)


def _sanitize_printed_score_title(raw: Any) -> str:
    """Return a clean printed score title, or '' when the value is empty, generic, or a raw filename/timestamp."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if s.lower() in _PLACEHOLDER_TITLES:
        return ""
    if _FILENAME_NOISE_TITLE_RE.search(s):
        return ""
    # Reject raw underscore-delimited filenames (e.g. '06_foo_bar_baz')
    if s.count("_") >= 2 and " " not in s:
        return ""
    return s


def build_source_layout_plan(
    step3_doc: dict[str, Any] | None,
    part_specs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Convert Step 3 local page/system/staff/barline pixel coordinates into a zero-token
    MusicXML 4.0 layout plan (page-layout, system-layout, staff-layout, measure widths, breaks)."""
    if not isinstance(step3_doc, dict) or not part_specs:
        return None
    raw_pages = step3_doc.get("pages") or []
    if not raw_pages:
        return None

    present_gms: set[int] = set()
    for sp in part_specs:
        for m in sp.get("measures") or []:
            gm = m.get("global_m") or m.get("number")
            if gm is not None and str(gm).isdigit():
                present_gms.add(int(gm))
    if not present_gms:
        return None

    # Filter pages & systems that intersect the exported measures
    active_pages: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    sp_samples: list[float] = []
    for pg in raw_pages:
        pw = float(pg.get("width") or 0)
        ph = float(pg.get("height") or 0)
        if pw < 100 or ph < 100:
            continue
        sys_hits: list[dict[str, Any]] = []
        for sy in pg.get("systems") or []:
            s_gm0 = int(sy.get("global_m_start") or 0)
            s_gm1 = int(sy.get("global_m_end") or 0)
            if s_gm0 <= 0 or s_gm1 < s_gm0:
                continue
            if any(gm in present_gms for gm in range(s_gm0, s_gm1 + 1)):
                sys_hits.append(sy)
                sy_sp = float(sy.get("sp") or 0)
                if 4.0 <= sy_sp <= 40.0:
                    sp_samples.append(sy_sp)
        if sys_hits:
            sys_hits.sort(key=lambda s: float(s.get("y0") or 0))
            active_pages.append((pg, sys_hits))

    if not active_pages:
        return None

    sp_samples.sort()
    raw_sp = sp_samples[len(sp_samples) // 2] if sp_samples else 9.5
    # Engraved publisher scores pack notes ~20-28% tighter horizontally than MuseScore's default spacing.
    # Scaling the virtual tenths grid uniformly by `density_headroom` preserves 100% exact page aspect ratio,
    # vertical staff proportions, and barline proportions while preventing MuseScore from spilling dense systems!
    density_headroom = 1.28 if len(part_specs) >= 4 else 1.18
    base_sp = raw_sp / density_headroom
    px_to_t = lambda px: round(float(px) * 10.0 / base_sp, 2)

    # Collect margin bounds across active pages/systems
    left_t_list: list[float] = []
    right_t_list: list[float] = []
    top_t_list: list[float] = []
    bottom_t_list: list[float] = []
    for pg, sys_hits in active_pages:
        pw = float(pg["width"])
        ph = float(pg["height"])
        for sy in sys_hits:
            bxs = [float(x) for x in (sy.get("barline_xs") or []) if x is not None]
            lx = bxs[0] if len(bxs) >= 2 else pw * 0.08
            rx = (pw - bxs[-1]) if len(bxs) >= 2 else pw * 0.06
            left_t_list.append(max(20.0, px_to_t(lx)))
            right_t_list.append(max(20.0, px_to_t(rx)))
        top_t_list.append(max(20.0, px_to_t(float(sys_hits[0].get("y0") or ph * 0.08))))
        bottom_t_list.append(max(20.0, px_to_t(max(20.0, ph - float(sys_hits[-1].get("y1") or ph * 0.9)))))

    pg0_w_t = px_to_t(float(active_pages[0][0]["width"]))
    pg0_h_t = px_to_t(float(active_pages[0][0]["height"]))

    # Reserve horizontal room for MuseScore's printed left instrument names INSIDE the scanned left margin
    # (in MusicXML, <page-margins><left-margin> sits left of instrument names, NOT at the first barline).
    max_pname_len = max((len(str(sp.get("part_name") or "")) for sp in part_specs), default=0)
    est_label_w_t = min(240.0, max(50.0, max_pname_len * 8.2 + 24.0)) if len(part_specs) > 1 else 0.0
    raw_min_left_t = max(20.0, min(left_t_list))
    margin_left_t = round(max(30.0, min(pg0_w_t * 0.16, raw_min_left_t - est_label_w_t)), 2)
    margin_right_t = round(min(pg0_w_t * 0.16, max(24.0, min(right_t_list) * 0.72)), 2)
    margin_top_t = round(min(pg0_h_t * 0.14, max(24.0, min(top_t_list) * 0.42)), 2)
    margin_bottom_t = round(min(pg0_h_t * 0.14, max(24.0, min(bottom_t_list) * 0.42)), 2)

    mm_per_staff = round(max(3.1, min(8.2, 40.0 * 210.0 / max(400.0, pg0_w_t))), 4)

    measure_widths: dict[int, float] = {}
    prints: dict[int, dict[str, Any]] = {}
    staff_dists: dict[tuple[str, int], list[tuple[int, float]]] = {}
    all_staff_dist_vals: list[float] = []
    all_sys_dist_vals: list[float] = []

    for p_idx, (pg, sys_hits) in enumerate(active_pages):
        pw = float(pg["width"])
        ph = float(pg["height"])
        pw_t = px_to_t(pw)
        ph_t = px_to_t(ph)
        pg_units = pg.get("units") or []

        for s_idx, sy in enumerate(sys_hits):
            s_gm0 = int(sy["global_m_start"])
            s_gm1 = int(sy["global_m_end"])
            sys_gms = [gm for gm in range(s_gm0, s_gm1 + 1) if gm in present_gms]
            if not sys_gms:
                continue
            first_gm = sys_gms[0]
            bxs = [float(x) for x in (sy.get("barline_xs") or []) if x is not None]
            lx = bxs[0] if len(bxs) >= 2 else pw * 0.08
            rx = (pw - bxs[-1]) if len(bxs) >= 2 else pw * 0.06
            # On system 0 of the score, MuseScore draws full part names; on later systems it draws short/no names
            sys_label_w_t = est_label_w_t if (p_idx == 0 and s_idx == 0) else (est_label_w_t * 0.35)
            sys_left_t = max(0.0, round(px_to_t(lx) - margin_left_t - sys_label_w_t, 2))
            sys_right_t = max(0.0, round(px_to_t(rx) - margin_right_t, 2))

            # Exact proportional measure widths from barline_xs, capped to fit cleanly inside available system width
            avail_sys_w_t = max(240.0, pw_t - margin_left_t - margin_right_t - sys_left_t - sys_right_t - sys_label_w_t - 18.0)
            n_expected = s_gm1 - s_gm0 + 1
            raw_sys_widths: list[tuple[int, float]] = []
            if len(bxs) >= n_expected + 1:
                for k in range(n_expected):
                    gm_k = s_gm0 + k
                    if gm_k in present_gms:
                        w_px = max(20.0, bxs[k + 1] - bxs[k])
                        raw_sys_widths.append((gm_k, max(45.0, px_to_t(w_px))))
            else:
                usable_px = max(120.0, (bxs[-1] - bxs[0]) if len(bxs) >= 2 else pw * 0.84)
                per_w_t = max(45.0, px_to_t(usable_px / max(1, len(sys_gms))))
                for gm_k in sys_gms:
                    raw_sys_widths.append((gm_k, per_w_t))

            sum_w_t = sum(w for _, w in raw_sys_widths)
            fit_scale = (avail_sys_w_t / sum_w_t) if (sum_w_t > avail_sys_w_t and sum_w_t > 1.0) else 1.0
            for gm_k, w_t in raw_sys_widths:
                measure_widths[gm_k] = max(40.0, round(w_t * fit_scale, 2))

            sys_layout: dict[str, Any] = {
                "left_margin": sys_left_t,
                "right_margin": sys_right_t,
            }
            if s_idx == 0:
                top_dist_t = max(10.0, round(px_to_t(float(sy.get("y0") or 0)) - margin_top_t, 2))
                sys_layout["top_system_distance"] = top_dist_t
            else:
                prev_y1 = float(sys_hits[s_idx - 1].get("y1") or 0)
                cur_y0 = float(sy.get("y0") or prev_y1)
                sd_t = max(40.0, min(420.0, round(px_to_t(cur_y0 - prev_y1), 2)))
                sys_layout["system_distance"] = sd_t
                all_sys_dist_vals.append(sd_t)

            pr_entry: dict[str, Any] = {
                "new_page": bool(p_idx > 0 and s_idx == 0),
                "new_system": bool(s_idx > 0),
                "system_layout": sys_layout,
            }
            if p_idx > 0 and s_idx == 0 and (abs(pw_t - pg0_w_t) > 15.0 or abs(ph_t - pg0_h_t) > 15.0):
                pr_entry["page_layout"] = {
                    "width": pw_t,
                    "height": ph_t,
                    "margin_left": margin_left_t,
                    "margin_right": margin_right_t,
                    "margin_top": margin_top_t,
                    "margin_bottom": margin_bottom_t,
                }
            prints[first_gm] = pr_entry

            # Per-part & per-staff vertical distances in this system
            sy_idx_num = sy.get("system_idx")
            sys_units = [u for u in pg_units if u.get("system_idx") == sy_idx_num]
            unit_by_tid: dict[str, dict[str, Any]] = {}
            for u in sys_units:
                for tid in (u.get("track_ids") or []):
                    tid_s = str(tid)
                    if tid_s not in unit_by_tid:
                        unit_by_tid[tid_s] = u

            prev_y1_px: float | None = None
            for part_idx, sp_item in enumerate(part_specs):
                pid = str(sp_item.get("part_id") or f"P{part_idx + 1}")
                n_st = int(sp_item.get("n_staves") or 1)
                u = unit_by_tid.get(pid)
                if not u:
                    continue
                u_y0 = float(u.get("y0") or 0)
                u_y1 = float(u.get("y1") or u_y0)
                u_sp = float(u.get("sp") or base_sp)
                dists_for_part: list[tuple[int, float]] = []
                if part_idx > 0 and prev_y1_px is not None:
                    gap_t = max(35.0, min(320.0, round(px_to_t(u_y0 - prev_y1_px), 2)))
                    dists_for_part.append((1, gap_t))
                    all_staff_dist_vals.append(gap_t)
                if n_st >= 2:
                    staves_ink_px = 4.0 * u_sp * n_st
                    inner_px = (u_y1 - u_y0 - staves_ink_px) / max(1, n_st - 1)
                    inner_t = max(45.0, min(220.0, round(px_to_t(inner_px), 2)))
                    for st_k in range(2, n_st + 1):
                        dists_for_part.append((st_k, inner_t))
                        all_staff_dist_vals.append(inner_t)
                if dists_for_part:
                    staff_dists[(pid, first_gm)] = dists_for_part
                prev_y1_px = u_y1

    all_staff_dist_vals.sort()
    all_sys_dist_vals.sort()
    default_staff_dist_t = all_staff_dist_vals[len(all_staff_dist_vals) // 2] if all_staff_dist_vals else 75.0
    default_sys_dist_t = all_sys_dist_vals[len(all_sys_dist_vals) // 2] if all_sys_dist_vals else 110.0

    return {
        "base_sp": round(base_sp, 3),
        "scaling_mm": mm_per_staff,
        "scaling_tenths": 40,
        "page_width": pg0_w_t,
        "page_height": pg0_h_t,
        "margin_left": margin_left_t,
        "margin_right": margin_right_t,
        "margin_top": margin_top_t,
        "margin_bottom": margin_bottom_t,
        "default_staff_distance": default_staff_dist_t,
        "default_system_distance": default_sys_dist_t,
        "measure_widths": measure_widths,
        "prints": prints,
        "staff_dists": staff_dists,
    }


def _append_score_header(
    root: ET.Element,
    meta: dict[str, Any],
    layout_plan: dict[str, Any] | None = None,
) -> None:
    clean_title = _sanitize_printed_score_title(meta.get("title"))
    if clean_title:
        work = ET.SubElement(root, "work")
        ET.SubElement(work, "work-title").text = clean_title

    ident = ET.SubElement(root, "identification")
    if meta.get("composer"):
        ET.SubElement(ident, "creator", {"type": "composer"}).text = str(meta["composer"])
    if meta.get("rights"):
        ET.SubElement(ident, "rights").text = str(meta["rights"])
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "NoteLens OMR Compiler v1.0"

    # Strict MusicXML 4.0 DTD order: <defaults> MUST follow <identification> and precede <credit>
    if isinstance(layout_plan, dict) and layout_plan.get("page_width"):
        defs = ET.SubElement(root, "defaults")
        sc = ET.SubElement(defs, "scaling")
        ET.SubElement(sc, "millimeters").text = f"{float(layout_plan['scaling_mm']):.4f}"
        ET.SubElement(sc, "tenths").text = str(int(layout_plan.get("scaling_tenths") or 40))

        pl = ET.SubElement(defs, "page-layout")
        ET.SubElement(pl, "page-height").text = f"{float(layout_plan['page_height']):.2f}"
        ET.SubElement(pl, "page-width").text = f"{float(layout_plan['page_width']):.2f}"
        pm = ET.SubElement(pl, "page-margins", {"type": "both"})
        ET.SubElement(pm, "left-margin").text = f"{float(layout_plan['margin_left']):.2f}"
        ET.SubElement(pm, "right-margin").text = f"{float(layout_plan['margin_right']):.2f}"
        ET.SubElement(pm, "top-margin").text = f"{float(layout_plan['margin_top']):.2f}"
        ET.SubElement(pm, "bottom-margin").text = f"{float(layout_plan['margin_bottom']):.2f}"

        sl = ET.SubElement(defs, "system-layout")
        sm = ET.SubElement(sl, "system-margins")
        ET.SubElement(sm, "left-margin").text = "0.00"
        ET.SubElement(sm, "right-margin").text = "0.00"
        ET.SubElement(sl, "system-distance").text = f"{float(layout_plan['default_system_distance']):.2f}"

        stl = ET.SubElement(defs, "staff-layout")
        ET.SubElement(stl, "staff-distance").text = f"{float(layout_plan['default_staff_distance']):.2f}"

    if clean_title:
        c1 = ET.SubElement(root, "credit", {"page": "1"})
        ET.SubElement(c1, "credit-type").text = "title"
        ET.SubElement(c1, "credit-words", {"justify": "center", "valign": "top", "font-size": "18"}).text = clean_title
    if meta.get("composer"):
        c3 = ET.SubElement(root, "credit", {"page": "1"})
        ET.SubElement(c3, "credit-type").text = "composer"
        ET.SubElement(c3, "credit-words", {"justify": "right", "valign": "top", "font-size": "11"}).text = str(meta["composer"])


def _resolve_score_instrument_tags(
    part_name: str,
    inst_sound: str,
    midi_program: int,
    transpose_cfg: dict[str, Any] | None = None,
    is_orchestral_multi: bool = False,
) -> tuple[str, str, bool, int]:
    """Return (canonical_instrument_name, refined_instrument_sound, is_ensemble, effective_midi_program)
    so Sibelius / Dorico / MuseScore map playback sounds cleanly while <part-name> preserves the score label."""
    pname = (part_name or "").strip()
    low = pname.lower()
    snd = (inst_sound or "").strip()
    prog = int(midi_program or 1)
    chrom = int(transpose_cfg.get("chromatic") or 0) if isinstance(transpose_cfg, dict) else 0
    is_solo_explicit = "solo" in low

    # Refine transposition-specific MusicXML sound IDs
    if snd == "wind.reed.clarinet":
        if chrom == -2:
            snd = "wind.reed.clarinet.bflat"
        elif chrom == -3:
            snd = "wind.reed.clarinet.a"
    elif snd == "brass.trumpet":
        if chrom == -2:
            snd = "brass.trumpet.bflat"
        elif chrom == 0 and "in c" in low:
            snd = "brass.trumpet.c"

    # Canonical SoundWorld / Sibelius instrument names
    canon_map = {
        "wind.flutes.flute": "Flute",
        "wind.flutes.flute.piccolo": "Piccolo",
        "wind.reed.oboe": "Oboe",
        "wind.reed.english-horn": "English Horn",
        "wind.reed.clarinet": "Clarinet",
        "wind.reed.clarinet.bflat": "Clarinet in Bb",
        "wind.reed.clarinet.a": "Clarinet in A",
        "wind.reed.clarinet.bass": "Bass Clarinet",
        "wind.reed.bassoon": "Bassoon",
        "wind.reed.contrabassoon": "Contrabassoon",
        "brass.french-horn": "Horn in F" if chrom == -7 else "French Horn",
        "brass.trumpet": "Trumpet",
        "brass.trumpet.bflat": "Trumpet in Bb",
        "brass.trumpet.c": "Trumpet in C",
        "brass.trombone": "Trombone",
        "brass.trombone.bass": "Bass Trombone",
        "brass.tuba": "Tuba",
        "drum.timpani": "Timpani",
        "strings.violin": "Violin",
        "strings.viola": "Viola",
        "strings.cello": "Violoncello",
        "strings.contrabass": "Contrabass",
        "strings.group": "Strings",
        "pluck.harp": "Harp",
        "keyboard.piano": "Piano",
        "keyboard.piano.electric": "Electric Piano",
        "keyboard.organ": "Organ",
        "keyboard.synthesizer": "Synthesizer",
        "wind.reed.saxophone": "Alto Saxophone",
        "wind.reed.saxophone.soprano": "Soprano Saxophone",
        "wind.reed.saxophone.alto": "Alto Saxophone",
        "wind.reed.saxophone.tenor": "Tenor Saxophone",
        "wind.reed.saxophone.baritone": "Baritone Saxophone",
        "pluck.guitar": "Guitar",
        "pluck.guitar.electric": "Electric Guitar",
        "pluck.guitar.acoustic": "Acoustic Guitar",
        "pluck.guitar.nylon-string": "Classical Guitar",
        "pluck.bass": "Electric Bass",
        "pluck.bass.electric": "Electric Bass",
        "pluck.bass.acoustic": "Acoustic Bass",
        "voice.vocals": "Voice",
        "voice.soprano": "Soprano",
        "voice.alto": "Alto",
        "voice.tenor": "Tenor",
        "voice.baritone": "Baritone",
        "voice.bass": "Bass",
        "drum.group.set": "Drum Set",
    }
    canon_name = canon_map.get(snd, pname)

    # Sibelius / Dorico / MuseScore string compatibility:
    # Individual string sections must keep singular canonical names (Violin I/II, Viola, Violoncello, Contrabass),
    # their own GM program (41/42/43/44), and omit <ensemble/>; emitting plural names + <ensemble/> + GM 49
    # causes Sibelius's MusicXML importer to miss its SoundWorld/instrument lookup and fall back to Piano.
    if snd == "strings.violin":
        if re.search(r"\b(?:violins?|violini)\s*(?:i|1)\b", low):
            canon_name = "Violin I"
        elif re.search(r"\b(?:violins?|violini)\s*(?:ii|2)\b", low):
            canon_name = "Violin II"
        else:
            canon_name = "Violin"
        if prog in (1, 49):
            prog = 41
    elif snd == "strings.viola":
        canon_name = "Viola"
        if prog in (1, 49):
            prog = 42
    elif snd == "strings.cello":
        canon_name = "Violoncello"
        if prog in (1, 49):
            prog = 43
    elif snd == "strings.contrabass":
        canon_name = "Contrabass"
        if prog in (1, 49):
            prog = 44

    is_ensemble = (snd == "strings.group") and (not is_solo_explicit)
    return canon_name, snd, is_ensemble, prog


def _populate_score_part_instruments(
    sp: ET.Element,
    *,
    part_id: str,
    part_name: str,
    raw_sound: str,
    raw_prog: int,
    transpose_cfg: dict[str, Any] | None,
    is_orchestral_multi: bool,
    is_unpitched: bool,
    is_drum_kit: bool,
    measures: list[dict[str, Any]],
    port_num: int,
    channel: int,
) -> None:
    """Populate <score-instrument>, <midi-device>, and <midi-instrument> in strict MusicXML 4.0 DTD order."""
    if is_drum_kit:
        drum_insts = _collect_part_drum_instruments(part_id, measures)
        for iid, d_midi, dname in drum_insts:
            si = ET.SubElement(sp, "score-instrument", {"id": iid})
            ET.SubElement(si, "instrument-name").text = dname
            dsnd = GM_DRUM_SOUND_MAP.get(d_midi)
            if dsnd:
                ET.SubElement(si, "instrument-sound").text = dsnd
        ET.SubElement(sp, "midi-device", {"port": "1"})
        for iid, d_midi, _dname in drum_insts:
            mi = ET.SubElement(sp, "midi-instrument", {"id": iid})
            ET.SubElement(mi, "midi-channel").text = "10"
            ET.SubElement(mi, "midi-program").text = "1"
            # MusicXML 4.0 <midi-unpitched> is strictly 1-based (1..128 = GM MIDI 0..127 + 1)
            ET.SubElement(mi, "midi-unpitched").text = str(int(d_midi) + 1)
            ET.SubElement(mi, "volume").text = "78.7402"
            ET.SubElement(mi, "pan").text = "0"
        return

    si = ET.SubElement(sp, "score-instrument", {"id": f"{part_id}-I1"})
    canon_name, inst_sound, is_ens, eff_prog = _resolve_score_instrument_tags(
        part_name,
        raw_sound,
        raw_prog,
        transpose_cfg=transpose_cfg,
        is_orchestral_multi=is_orchestral_multi,
    )
    ET.SubElement(si, "instrument-name").text = canon_name
    if inst_sound:
        ET.SubElement(si, "instrument-sound").text = inst_sound
    if is_ens:
        ET.SubElement(si, "ensemble")

    if not is_unpitched:
        timbres = _collect_part_timbre_instruments(part_id, measures)
        for tid, tname, _tprog in timbres:
            tsi = ET.SubElement(sp, "score-instrument", {"id": tid})
            ET.SubElement(tsi, "instrument-name").text = f"{canon_name} ({tname})"
        if timbres:
            ET.SubElement(sp, "midi-device", {"port": str(port_num)})
        else:
            ET.SubElement(sp, "midi-device", {"id": f"{part_id}-I1", "port": str(port_num)})
        mi = ET.SubElement(sp, "midi-instrument", {"id": f"{part_id}-I1"})
        ET.SubElement(mi, "midi-channel").text = str(channel)
        ET.SubElement(mi, "midi-program").text = str(eff_prog)
        ET.SubElement(mi, "volume").text = "78.7402"
        ET.SubElement(mi, "pan").text = "0"
        for tid, _tname, tprog in timbres:
            tmi = ET.SubElement(sp, "midi-instrument", {"id": tid})
            ET.SubElement(tmi, "midi-channel").text = str(channel)
            ET.SubElement(tmi, "midi-program").text = str(tprog)
            ET.SubElement(tmi, "volume").text = "78.7402"
            ET.SubElement(tmi, "pan").text = "0"
    else:
        ET.SubElement(sp, "midi-device", {"id": f"{part_id}-I1", "port": "1"})
        mi = ET.SubElement(sp, "midi-instrument", {"id": f"{part_id}-I1"})
        ET.SubElement(mi, "midi-channel").text = "10"
        ET.SubElement(mi, "midi-program").text = "1"
        ET.SubElement(mi, "volume").text = "78.7402"
        ET.SubElement(mi, "pan").text = "0"


def _barline_is_structural(bl: Any) -> bool:
    if not bl:
        return False
    if isinstance(bl, str):
        return bl.strip().lower() not in ("", "regular", "none")
    if isinstance(bl, dict):
        bs = str(bl.get("bar_style") or bl.get("style") or "").strip().lower()
        return bool(bl.get("repeat") or bl.get("ending") or (bs and bs not in ("regular", "none")))
    return False


def _sync_multipart_barlines(prepared: list[dict[str, Any]], max_bars: int) -> None:
    """Propagate structural repeat/ending/double-barlines from the top staff onto lower parts missing them."""
    import copy

    if len(prepared) < 2 or max_bars <= 0:
        return
    for mi in range(max_bars):
        ref_left = None
        ref_right = None
        ref_rep = None
        for item in prepared:
            m = item["measures"][mi]
            if ref_left is None and _barline_is_structural(m.get("left_barline")):
                ref_left = m.get("left_barline")
            if ref_right is None and _barline_is_structural(m.get("right_barline")):
                ref_right = m.get("right_barline")
            if ref_rep is None and str(m.get("repeat") or "").strip().lower() in ("forward", "backward", "both"):
                ref_rep = m.get("repeat")
            if ref_left is not None and ref_right is not None:
                break
        if ref_left is None and ref_right is None and ref_rep is None:
            continue
        for item in prepared:
            m = item["measures"][mi]
            if ref_left is not None and not _barline_is_structural(m.get("left_barline")):
                m["left_barline"] = copy.deepcopy(ref_left)
            if ref_right is not None and not _barline_is_structural(m.get("right_barline")):
                m["right_barline"] = copy.deepcopy(ref_right)
            if ref_rep is not None and not m.get("repeat"):
                m["repeat"] = ref_rep


def _collect_residual_beat_errors(
    part_m_reps: list[tuple[str, str, list[dict[str, Any]]]],
    divisions: int,
    *,
    max_entries: int = 200,
) -> list[dict[str, Any]]:
    """Collect explicit per-measure beat mismatches (and cross-part duration spread) for reporting."""
    div_f = float(max(1, int(divisions)))
    by_gm: dict[int, dict[str, Any]] = {}
    for pid, pname, m_reps in part_m_reps:
        for mr in m_reps:
            if mr.get("all_exact", True):
                continue
            gm = int(mr.get("global_m") or 0)
            bad_vs = []
            for vr in mr.get("voices") or []:
                if vr.get("exact", True):
                    continue
                act_q = round(float(vr.get("actual_div") or 0) / div_f, 4)
                exp_q = round(float(vr.get("expected_div") or 0) / div_f, 4)
                bad_vs.append({
                    "voice": int(vr.get("voice") or 1),
                    "staff": int(vr.get("default_staff") or 1),
                    "actual_q": act_q,
                    "expected_q": exp_q,
                    "delta_q": round(act_q - exp_q, 4),
                })
            if not bad_vs:
                continue
            rec = by_gm.setdefault(
                gm,
                {
                    "global_m": gm,
                    "expected_q": bad_vs[0]["expected_q"],
                    "parts": [],
                },
            )
            rec["parts"].append({
                "part_id": pid,
                "part_name": pname,
                "voices": bad_vs,
            })

    out: list[dict[str, Any]] = []
    for gm in sorted(by_gm):
        rec = by_gm[gm]
        part_max_qs = [
            max(v["actual_q"] for v in p["voices"])
            for p in rec["parts"]
            if p.get("voices")
        ]
        spread_q = round(max(part_max_qs) - min(part_max_qs), 4) if len(part_max_qs) >= 2 else 0.0
        rec["cross_part_spread_q"] = spread_q
        out.append(rec)
        if len(out) >= max_entries:
            break
    return out


def build_musicxml(
    spec: dict[str, Any],
    *,
    normalize_playback_terms: bool | None = None,
    layout_plan: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compile a Step 4 single-part score spec into strict MusicXML 4.0 and return (xml_str, report)."""
    meta = spec.get("metadata") or {}
    eff_norm = bool(spec.get("normalize_playback_terms", True)) if normalize_playback_terms is None else bool(normalize_playback_terms)
    measures, n_staves, is_unpitched_part, staff_lines, init_staves = _prepare_part_spec(spec)
    is_drum_kit = _is_drum_kit_part(spec, measures)
    divisions = _compute_divisions(measures)

    root = ET.Element("score-partwise", {"version": "4.0"})
    _append_score_header(root, meta, layout_plan=layout_plan)

    part_id = str(spec.get("part_id") or "P1")
    part_name = str(meta.get("part_name") or spec.get("part_name") or "Part 1")
    part_list = ET.SubElement(root, "part-list")
    sp = ET.SubElement(part_list, "score-part", {"id": part_id})
    ET.SubElement(sp, "part-name").text = part_name
    raw_sound = str(meta.get("instrument_sound") or spec.get("instrument_sound") or "").strip()
    raw_prog = int(meta.get("midi_program", 1) or 1)
    _populate_score_part_instruments(
        sp,
        part_id=part_id,
        part_name=part_name,
        raw_sound=raw_sound,
        raw_prog=raw_prog,
        transpose_cfg=spec.get("transpose"),
        is_orchestral_multi=False,
        is_unpitched=is_unpitched_part,
        is_drum_kit=is_drum_kit,
        measures=measures,
        port_num=1,
        channel=1,
    )

    part_el = ET.SubElement(root, "part", {"id": part_id})
    term_log: list[dict[str, Any]] = []
    total_notes, measure_reports = _emit_part_measures(
        part_el,
        spec,
        measures,
        divisions,
        n_staves,
        is_unpitched_part,
        staff_lines,
        init_staves,
        normalize_playback_terms=eff_norm,
        part_id=part_id,
        term_log=term_log,
        layout_plan=layout_plan,
        is_first_part=True,
    )

    xml_out = _serialize_musicxml(root)

    v_root = ET.fromstring(xml_out)
    dtd_violations = _check_musicxml_dtd_order(v_root)
    slurs_s = len(v_root.findall(".//slur[@type='start']"))
    slurs_e = len(v_root.findall(".//slur[@type='stop']"))
    wedges_s = len(v_root.findall(".//wedge[@type='crescendo']")) + len(v_root.findall(".//wedge[@type='diminuendo']"))
    wedges_e = len(v_root.findall(".//wedge[@type='stop']"))
    trem_s = len(v_root.findall(".//tremolo[@type='start']"))
    trem_e = len(v_root.findall(".//tremolo[@type='stop']"))
    exact_bars = sum(1 for mr in measure_reports if mr["all_exact"])
    p_name_single = str(spec.get("part_name") or (spec.get("metadata") or {}).get("part_name") or "Part 1")
    p_id_single = str(spec.get("part_id") or "P1")
    residual_beat_errors = _collect_residual_beat_errors([(p_id_single, p_name_single, measure_reports)], divisions)
    report = {
        "status": "OK" if (exact_bars == len(measure_reports) and slurs_s == slurs_e and wedges_s == wedges_e and trem_s == trem_e and not dtd_violations) else "WARN",
        "divisions": divisions,
        "n_staves": n_staves,
        "measures_total": len(measure_reports),
        "measures_beat_exact": exact_bars,
        "residual_beat_error_measures": len(residual_beat_errors),
        "residual_beat_errors": residual_beat_errors,
        "notes_and_rests": total_notes,
        "slurs_start_stop": [slurs_s, slurs_e],
        "wedges_start_stop": [wedges_s, wedges_e],
        "tremolos_start_stop": [trem_s, trem_e],
        "dtd_order_violations": len(dtd_violations),
        "normalize_playback_terms": eff_norm,
        "playback_terms_normalized": len(term_log),
        "playback_term_log": term_log[:200],
        "measure_reports": measure_reports,
    }
    return xml_out, report


def build_multipart_musicxml(
    score_meta: dict[str, Any],
    part_specs: list[dict[str, Any]],
    *,
    normalize_playback_terms: bool | None = None,
    layout_plan: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compile multiple Step 4 part specs into one unified orchestral/ensemble MusicXML 4.0 full score."""
    if not part_specs:
        raise ValueError("build_multipart_musicxml requires at least one part spec")
    eff_norm = bool(score_meta.get("normalize_playback_terms", True)) if normalize_playback_terms is None else bool(normalize_playback_terms)

    prepared: list[dict[str, Any]] = []
    all_measures_flat: list[dict[str, Any]] = []
    max_bars = 0

    for idx, spec in enumerate(part_specs, start=1):
        measures, n_staves, is_unpitched_part, staff_lines, init_staves = _prepare_part_spec(spec)
        part_id = str(spec.get("part_id") or f"P{idx}")
        p_meta = spec.get("metadata") or {}
        part_name = str(spec.get("part_name") or p_meta.get("part_name") or f"Part {idx}")
        prepared.append({
            "spec": spec,
            "part_id": part_id,
            "part_name": part_name,
            "midi_program": int(p_meta.get("midi_program") or spec.get("midi_program") or 1),
            "instrument_sound": str(p_meta.get("instrument_sound") or spec.get("instrument_sound") or "").strip(),
            "family": _instrument_family(part_name),
            "measures": measures,
            "n_staves": n_staves,
            "is_unpitched": is_unpitched_part,
            "is_drum_kit": _is_drum_kit_part(spec, measures),
            "staff_lines": staff_lines,
            "init_staves": init_staves,
        })
        max_bars = max(max_bars, len(measures))
        all_measures_flat.extend(measures)

    # Align measure counts across all parts (pad any short part with measure_rest so full score stays synchronized)
    for item in prepared:
        ms = item["measures"]
        n_st = item["n_staves"]
        last_gm = int(ms[-1].get("global_m") or len(ms)) if ms else 0
        while len(ms) < max_bars:
            last_gm += 1
            ms.append({
                "global_m": last_gm,
                "unmeasured": False,
                "right_barline": "regular",
                "attributes_changes": [],
                "header_directions": [],
                "voices": [
                    {
                        "voice": (st_i - 1) * 4 + 1,
                        "default_staff": st_i,
                        "events": [{"kind": "measure_rest", "staff": st_i}],
                    }
                    for st_i in range(1, n_st + 1)
                ],
            })

    _sync_multipart_barlines(prepared, max_bars)
    divisions = _compute_divisions(all_measures_flat)

    root = ET.Element("score-partwise", {"version": "4.0"})
    _append_score_header(root, score_meta, layout_plan=layout_plan)

    # Emit <part-list> with orchestral <part-group> brackets for contiguous woodwind/brass/strings runs (>=2 parts)
    part_list = ET.SubElement(root, "part-list")
    n_parts = len(prepared)
    group_spans: dict[int, tuple[int, int]] = {}  # start_idx -> (end_idx, group_num)
    g_num = 1
    i = 0
    while i < n_parts:
        fam = prepared[i]["family"]
        if fam is not None:
            j = i
            while (j + 1) < n_parts and prepared[j + 1]["family"] == fam:
                j += 1
            if j > i:
                group_spans[i] = (j, g_num)
                g_num += 1
            i = j + 1
        else:
            i += 1
    group_stops: dict[int, int] = {end_i: gn for (_, (end_i, gn)) in group_spans.items()}

    # Multi-port MIDI channel assignment (1..9, 11..16 per port) so >15-part orchestral scores never
    # collide on channels AND never lose explicit <midi-channel> / <midi-device port="..."/> in Sibelius/DAWs.
    pitched_channels = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16]
    is_orchestral_multi = len(prepared) >= 6
    p_ch_idx = 0
    for idx, item in enumerate(prepared):
        if idx in group_spans:
            _, gn = group_spans[idx]
            pg = ET.SubElement(part_list, "part-group", {"type": "start", "number": str(gn)})
            ET.SubElement(pg, "group-symbol").text = "bracket"
            ET.SubElement(pg, "group-barline").text = "yes"

        pid = item["part_id"]
        pname = item["part_name"]
        sp = ET.SubElement(part_list, "score-part", {"id": pid})
        ET.SubElement(sp, "part-name").text = pname
        if not item["is_unpitched"]:
            port_num = 1 + (p_ch_idx // len(pitched_channels))
            ch = pitched_channels[p_ch_idx % len(pitched_channels)]
            p_ch_idx += 1
        else:
            port_num = 1
            ch = 10
        _populate_score_part_instruments(
            sp,
            part_id=pid,
            part_name=pname,
            raw_sound=str(item.get("instrument_sound") or ""),
            raw_prog=int(item.get("midi_program") or 1),
            transpose_cfg=item["spec"].get("transpose"),
            is_orchestral_multi=is_orchestral_multi,
            is_unpitched=item["is_unpitched"],
            is_drum_kit=item["is_drum_kit"],
            measures=item["measures"],
            port_num=port_num,
            channel=ch,
        )

        if idx in group_stops:
            ET.SubElement(part_list, "part-group", {"type": "stop", "number": str(group_stops[idx])})

    total_notes = 0
    total_bars_slots = 0
    total_exact_slots = 0
    part_reports: list[dict[str, Any]] = []
    part_m_reps_all: list[tuple[str, str, list[dict[str, Any]]]] = []
    term_log: list[dict[str, Any]] = []

    for p_ord, item in enumerate(prepared):
        part_el = ET.SubElement(root, "part", {"id": item["part_id"]})
        p_notes, m_reps = _emit_part_measures(
            part_el,
            item["spec"],
            item["measures"],
            divisions,
            item["n_staves"],
            item["is_unpitched"],
            item["staff_lines"],
            item["init_staves"],
            normalize_playback_terms=eff_norm,
            part_id=item["part_id"],
            term_log=term_log,
            layout_plan=layout_plan,
            is_first_part=(p_ord == 0),
            contemporary_extension=(
                bool(score_meta.get("contemporary_extension", False))
                or bool(item["spec"].get("contemporary_extension", False))
            ),
        )
        p_exact = sum(1 for mr in m_reps if mr["all_exact"])
        part_m_reps_all.append((item["part_id"], item["part_name"], m_reps))
        total_notes += p_notes
        total_bars_slots += len(m_reps)
        total_exact_slots += p_exact
        part_reports.append({
            "part_id": item["part_id"],
            "part_name": item["part_name"],
            "n_staves": item["n_staves"],
            "measures_total": len(m_reps),
            "measures_beat_exact": p_exact,
            "notes_and_rests": p_notes,
        })

    xml_out = _serialize_musicxml(root)

    v_root = ET.fromstring(xml_out)
    dtd_violations = _check_musicxml_dtd_order(v_root)
    slurs_s = len(v_root.findall(".//slur[@type='start']"))
    slurs_e = len(v_root.findall(".//slur[@type='stop']"))
    wedges_s = len(v_root.findall(".//wedge[@type='crescendo']")) + len(v_root.findall(".//wedge[@type='diminuendo']"))
    wedges_e = len(v_root.findall(".//wedge[@type='stop']"))
    trem_s = len(v_root.findall(".//tremolo[@type='start']"))
    trem_e = len(v_root.findall(".//tremolo[@type='stop']"))
    residual_beat_errors = _collect_residual_beat_errors(part_m_reps_all, divisions)
    report = {
        "status": "OK" if (total_exact_slots == total_bars_slots and slurs_s == slurs_e and wedges_s == wedges_e and trem_s == trem_e and not dtd_violations) else "WARN",
        "divisions": divisions,
        "parts_total": len(prepared),
        "measures_per_part": max_bars,
        "measures_total": total_bars_slots,
        "measures_beat_exact": total_exact_slots,
        "residual_beat_error_measures": len(residual_beat_errors),
        "residual_beat_errors": residual_beat_errors,
        "notes_and_rests": total_notes,
        "slurs_start_stop": [slurs_s, slurs_e],
        "wedges_start_stop": [wedges_s, wedges_e],
        "tremolos_start_stop": [trem_s, trem_e],
        "dtd_order_violations": len(dtd_violations),
        "normalize_playback_terms": eff_norm,
        "playback_terms_normalized": len(term_log),
        "playback_term_log": term_log[:200],
        "parts": part_reports,
    }
    return xml_out, report
