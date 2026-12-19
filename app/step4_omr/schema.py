"""Shared data models, trust-weight helpers, pitch/duration utilities, and atomic JSON I/O for Step 4."""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

TYPE_TO_QUARTERS: dict[str, Fraction] = {
    "maxima": Fraction(32, 1),
    "long": Fraction(16, 1),
    "breve": Fraction(8, 1),
    "whole": Fraction(4, 1),
    "half": Fraction(2, 1),
    "quarter": Fraction(1, 1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
    "256th": Fraction(1, 64),
    "512th": Fraction(1, 128),
    "1024th": Fraction(1, 256),
}

PITCH_RE = re.compile(r"^([A-Ga-g])(###|bbb|##|bb|x|#\+|b-|#|-|\+|b)?(-?\d)$")

ALTER_MAP: dict[str, float] = {
    "": 0.0,
    "#": 1.0,
    "b": -1.0,
    "##": 2.0,
    "x": 2.0,
    "bb": -2.0,
    "###": 3.0,
    "bbb": -3.0,
    "+": 0.5,
    "-": -0.5,
    "#+": 1.5,
    "b-": -1.5,
}

CLEF_DEFAULTS: dict[str, tuple[str, int, int]] = {
    # clef_code -> (sign, line, clef_octave_change)
    "G2": ("G", 2, 0),
    "G2_8a": ("G", 2, 1),
    "G2_8b": ("G", 2, -1),
    "G2_15a": ("G", 2, 2),
    "G2_15b": ("G", 2, -2),
    "F4": ("F", 4, 0),
    "F4_8a": ("F", 4, 1),
    "F4_8b": ("F", 4, -1),
    "C1": ("C", 1, 0),
    "C2": ("C", 2, 0),
    "C3": ("C", 3, 0),
    "C4": ("C", 4, 0),
    "C5": ("C", 5, 0),
    "perc": ("percussion", 2, 0),
    "percussion": ("percussion", 2, 0),
    "TAB": ("TAB", 5, 0),
    "tab": ("TAB", 5, 0),
    "none": ("none", 0, 0),
    "jianpu": ("jianpu", 0, 0),
}

# Diatonic step (C=0..B=6) and octave of the middle line (staff_pos == 0)
CLEF_MIDLINE_DIATONIC: dict[str, int] = {
    "G2": 4 * 7 + 6,      # B4
    "G2_8a": 5 * 7 + 6,   # B5
    "G2_8b": 3 * 7 + 6,   # B3
    "F4": 3 * 7 + 1,      # D3
    "F4_8a": 4 * 7 + 1,   # D4
    "F4_8b": 2 * 7 + 1,   # D2
    "C1": 4 * 7 + 4,      # G4 (C4 on line 1 -> line 3 is G4)
    "C2": 4 * 7 + 2,      # E4
    "C3": 4 * 7 + 0,      # C4
    "C4": 3 * 7 + 5,      # A3
    "C5": 3 * 7 + 3,      # F3
}

DIATONIC_STEPS = ["C", "D", "E", "F", "G", "A", "B"]

# Key signature sharps/flats order
SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]


def key_sig_alter(step: str, fifths: int) -> int:
    s = step.upper()
    if fifths > 0:
        return 1 if s in SHARP_ORDER[: min(7, fifths)] else 0
    if fifths < 0:
        return -1 if s in FLAT_ORDER[: min(7, -fifths)] else 0
    return 0


def pitch_from_staff_pos(clef_code: str, staff_pos: int, fifths: int = 0, explicit_alter: float | None = None) -> str:
    """Compute canonical pitch string (e.g. 'G#4') from clef + half-space offset from middle line (up is positive)."""
    mid = CLEF_MIDLINE_DIATONIC.get(clef_code, CLEF_MIDLINE_DIATONIC["G2"])
    d = mid + int(staff_pos)
    octave, step_idx = divmod(d, 7)
    step = DIATONIC_STEPS[step_idx]
    alter = float(key_sig_alter(step, fifths)) if explicit_alter is None else float(explicit_alter)
    return format_pitch(step, alter, octave)


def format_pitch(step: str, alter: float | int | None, octave: int) -> str:
    acc = ""
    if alter is not None:
        val = float(alter)
        if abs(val - 1.0) < 1e-6:
            acc = "#"
        elif abs(val + 1.0) < 1e-6:
            acc = "b"
        elif abs(val - 2.0) < 1e-6:
            acc = "##"
        elif abs(val + 2.0) < 1e-6:
            acc = "bb"
        elif abs(val - 3.0) < 1e-6:
            acc = "###"
        elif abs(val + 3.0) < 1e-6:
            acc = "bbb"
        elif abs(val - 0.5) < 1e-6:
            acc = "+"
        elif abs(val + 0.5) < 1e-6:
            acc = "-"
        elif abs(val - 1.5) < 1e-6:
            acc = "#+"
        elif abs(val + 1.5) < 1e-6:
            acc = "b-"
    return f"{step.upper()}{acc}{int(octave)}"


def parse_pitch(p_str: str) -> tuple[str, float, int]:
    m = PITCH_RE.match(str(p_str or "").strip())
    if not m:
        raise ValueError(f"Invalid pitch string: {p_str!r}")
    step = m.group(1).upper()
    acc = m.group(2) or ""
    octave = int(m.group(3))
    return step, ALTER_MAP[acc], octave


def parse_clef_code(clef_code: str | dict[str, Any] | None) -> tuple[str, int, int]:
    """Return (sign, line, clef_octave_change)."""
    if isinstance(clef_code, dict):
        sign = str(clef_code.get("sign") or "G")
        line = int(clef_code.get("line") or (4 if sign == "F" else 2))
        oct_chg = int(clef_code.get("octave_change") or clef_code.get("clef_octave_change") or 0)
        return sign, line, oct_chg
    code = str(clef_code or "G2").strip()
    if code in CLEF_DEFAULTS:
        return CLEF_DEFAULTS[code]
    low = code.lower()
    if low in ("treble", "g", "g2"):
        return ("G", 2, 0)
    if low in ("bass", "f", "f4"):
        return ("F", 4, 0)
    if low in ("alto", "c3"):
        return ("C", 3, 0)
    if low in ("tenor", "c4"):
        return ("C", 4, 0)
    if "perc" in low:
        return ("percussion", 2, 0)
    if low == "tab":
        return ("TAB", 5, 0)
    if low == "none":
        return ("none", 0, 0)
    if low == "jianpu":
        return ("jianpu", 0, 0)
    return ("G", 2, 0)


_STEP_SEMITONES: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Standard tunings ordered from LOWEST string (MusicXML <staff-tuning line="1">)
# to HIGHEST string (MusicXML <staff-tuning line="N"> / <technical><string>1</string>).
STANDARD_TAB_TUNINGS: dict[str, list[tuple[str, int, int]]] = {
    "guitar_6": [("E", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("E", 0, 4)],
    "guitar_6_drop_d": [("D", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("E", 0, 4)],
    "guitar_6_eb": [("E", -1, 2), ("A", -1, 2), ("D", -1, 3), ("G", -1, 3), ("B", -1, 3), ("E", -1, 4)],
    "guitar_7": [("B", 0, 1), ("E", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("E", 0, 4)],
    "bass_4": [("E", 0, 1), ("A", 0, 1), ("D", 0, 2), ("G", 0, 2)],
    "bass_4_drop_d": [("D", 0, 1), ("A", 0, 1), ("D", 0, 2), ("G", 0, 2)],
    "bass_4_eb": [("E", -1, 1), ("A", -1, 1), ("D", -1, 2), ("G", -1, 2)],
    "bass_5": [("B", 0, 0), ("E", 0, 1), ("A", 0, 1), ("D", 0, 2), ("G", 0, 2)],
}


def default_tab_tuning(tab_lines: int, canonical_instrument: str = "") -> list[tuple[str, int, int]]:
    """Return MusicXML <staff-tuning> tuples (step, alter, octave) from lowest line=1 to highest line=N."""
    low = str(canonical_instrument or "").lower()
    if tab_lines == 4 or ("bass" in low and tab_lines <= 4):
        return list(STANDARD_TAB_TUNINGS["bass_4"])
    if tab_lines == 5 and "bass" in low:
        return list(STANDARD_TAB_TUNINGS["bass_5"])
    if tab_lines == 7:
        return list(STANDARD_TAB_TUNINGS["guitar_7"])
    return list(STANDARD_TAB_TUNINGS["guitar_6"])


def pitch_to_midi(p_str: str) -> int:
    """Convert canonical pitch string (e.g. 'C4', 'F#3', 'Bb2') to exact MIDI note number (C4=60)."""
    step, alter, octave = parse_pitch(p_str)
    return int(round((octave + 1) * 12 + _STEP_SEMITONES[step] + alter))


def tab_string_fret_to_midi(
    string_num: int,
    fret: int,
    tuning: list[tuple[str, int, int]],
    *,
    capo: int = 0,
) -> int | None:
    """Compute sounding MIDI pitch from MusicXML 1-based <string> (1 = highest string) and <fret>.
    `tuning` is ordered from lowest string (index 0, line=1) to highest string (index N-1, line=N)."""
    n_str = len(tuning)
    if n_str <= 0 or string_num < 1 or string_num > n_str or fret < 0:
        return None
    # MusicXML <string> 1 is highest string -> index n_str - 1
    idx = n_str - int(string_num)
    step, alter, octave = tuning[idx]
    open_midi = (octave + 1) * 12 + _STEP_SEMITONES[step] + alter
    return int(open_midi + int(fret) + max(0, int(capo)))


# GM Channel-10 Drum Kit standard mapping:
# key -> (gm_midi_unpitched, display_step, display_octave, default_notehead, instrument_name, default_voice)
GM_DRUM_KIT_MAP: dict[str, tuple[int, str, int, str, str, int]] = {
    "kick": (36, "F", 4, "normal", "Bass Drum", 2),
    "bass_drum": (36, "F", 4, "normal", "Bass Drum", 2),
    "snare": (38, "C", 5, "normal", "Acoustic Snare", 1),
    "sidestick": (37, "C", 5, "x", "Side Stick", 1),
    "rimshot": (37, "C", 5, "x", "Side Stick", 1),
    "hihat_closed": (42, "G", 5, "x", "Closed Hi-Hat", 1),
    "hihat_open": (46, "G", 5, "circle-x", "Open Hi-Hat", 1),
    "hihat_pedal": (44, "D", 4, "x", "Pedal Hi-Hat", 2),
    "crash": (49, "A", 5, "x", "Crash Cymbal 1", 1),
    "crash2": (57, "B", 5, "x", "Crash Cymbal 2", 1),
    "ride": (51, "F", 5, "x", "Ride Cymbal 1", 1),
    "ride_bell": (53, "F", 5, "diamond", "Ride Bell", 1),
    "tom_high": (48, "E", 5, "normal", "Hi-Mid Tom", 1),
    "tom_mid": (45, "D", 5, "normal", "Low Tom", 1),
    "tom_floor": (41, "A", 4, "normal", "Low Floor Tom", 1),
    "tom_low": (43, "A", 4, "normal", "High Floor Tom", 1),
    "splash": (55, "A", 5, "x", "Splash Cymbal", 1),
    "china": (52, "B", 5, "x", "Chinese Cymbal", 1),
    "cowbell": (56, "G", 5, "triangle", "Cowbell", 1),
    "tambourine": (54, "F", 5, "diamond", "Tambourine", 1),
    "clap": (39, "C", 5, "x", "Hand Clap", 1),
}

# Standard MusicXML 4.0 <instrument-sound> per GM Channel-10 0-based drum MIDI note
GM_DRUM_SOUND_MAP: dict[int, str] = {
    36: "drum.bass-drum",
    37: "drum.snare-drum",
    38: "drum.snare-drum",
    39: "effect.hand-clap",
    41: "drum.tom-tom",
    42: "metal.hi-hat",
    43: "drum.tom-tom",
    44: "metal.hi-hat",
    45: "drum.tom-tom",
    46: "metal.hi-hat",
    48: "drum.tom-tom",
    49: "metal.cymbal.crash",
    51: "metal.cymbal.ride",
    52: "metal.cymbal.chinese",
    53: "metal.cymbal.ride",
    54: "drum.tambourine",
    55: "metal.cymbal.splash",
    56: "metal.bells.cowbell",
    57: "metal.cymbal.crash",
}

_DRUM_ALIAS_MAP: dict[str, str] = {
    "bd": "kick",
    "bass drum": "kick",
    "kick drum": "kick",
    "sd": "snare",
    "snare drum": "snare",
    "acoustic snare": "snare",
    "hh": "hihat_closed",
    "hi hat": "hihat_closed",
    "closed hi hat": "hihat_closed",
    "closed hihat": "hihat_closed",
    "hihat": "hihat_closed",
    "ohh": "hihat_open",
    "open hi hat": "hihat_open",
    "open hihat": "hihat_open",
    "phh": "hihat_pedal",
    "pedal hi hat": "hihat_pedal",
    "pedal hihat": "hihat_pedal",
    "hi hat foot": "hihat_pedal",
    "hihat foot": "hihat_pedal",
    "cc": "crash",
    "crash cymbal": "crash",
    "crash cymbal 1": "crash",
    "crash 1": "crash",
    "crash cymbal 2": "crash2",
    "crash 2": "crash2",
    "rc": "ride",
    "ride cymbal": "ride",
    "ride cymbal 1": "ride",
    "bell": "ride_bell",
    "ht": "tom_high",
    "high tom": "tom_high",
    "hi mid tom": "tom_high",
    "mt": "tom_mid",
    "mid tom": "tom_mid",
    "ft": "tom_floor",
    "floor tom": "tom_floor",
    "low floor tom": "tom_floor",
    "lt": "tom_low",
    "low tom": "tom_low",
    "high floor tom": "tom_low",
    "side stick": "sidestick",
    "cross stick": "sidestick",
    "x stick": "sidestick",
    "hand clap": "clap",
}


def resolve_drum_piece(
    drum_piece: str | None = None,
    *,
    display_pitch: str | None = None,
    notehead: str | None = None,
) -> tuple[str, int, str, int, str, str, int]:
    """Resolve a drum event to `(canon_key, midi_unpitched, display_step, display_octave, notehead, inst_name, voice)`."""
    if drum_piece:
        k = str(drum_piece).strip().lower().replace("-", " ").replace("_", " ")
        k_us = k.replace(" ", "_")
        if k_us in GM_DRUM_KIT_MAP:
            m, ds, do, nh, nm, vc = GM_DRUM_KIT_MAP[k_us]
            return k_us, m, ds, do, (notehead or nh), nm, vc
        if k in _DRUM_ALIAS_MAP:
            ck = _DRUM_ALIAS_MAP[k]
            m, ds, do, nh, nm, vc = GM_DRUM_KIT_MAP[ck]
            return ck, m, ds, do, (notehead or nh), nm, vc

    # Fallback inference from display_pitch + notehead (standard percussion clef layout)
    dp = str(display_pitch or "").strip().upper()
    nh_l = str(notehead or "normal").strip().lower()
    is_x = nh_l in ("x", "cross", "circle-x", "diamond")
    if dp in ("F4", "E4", "G4") and not is_x:
        ck = "kick"
    elif dp in ("D4", "C4") and is_x:
        ck = "hihat_pedal"
    elif dp in ("C5",) and is_x:
        ck = "sidestick"
    elif dp in ("C5",):
        ck = "snare"
    elif dp in ("G5",) and nh_l == "circle-x":
        ck = "hihat_open"
    elif dp in ("G5",) and is_x:
        ck = "hihat_closed"
    elif dp in ("A5", "B5", "C6") and is_x:
        ck = "crash"
    elif dp in ("F5",) and nh_l == "diamond":
        ck = "ride_bell"
    elif dp in ("F5",) and is_x:
        ck = "ride"
    elif dp in ("E5", "F5"):
        ck = "tom_high"
    elif dp in ("D5",):
        ck = "tom_mid"
    elif dp in ("A4", "B4"):
        ck = "tom_floor"
    else:
        ck = "snare"
    m, ds, do, nh, nm, vc = GM_DRUM_KIT_MAP[ck]
    return ck, m, ds, do, (notehead or nh), nm, vc


_VALID_TIME_SYMBOLS = {"common", "cut", "single-number", "note", "dotted-note", "normal"}
_VALID_TIME_RELATIONS = {"parentheses", "bracket", "equals", "slash", "space", "hyphen"}


def parse_time_sig_spec(ts: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """Parse standard, additive ('4+4+3/16'), compound ('2/4+3/8'), irrational ('5/12'),
    senza-misura ('senza-misura'), or dict time signature specs into a structured MusicXML 4.0 dict.

    Returns None when empty or unparseable.
    """
    if not ts:
        return None
    symbol: str | None = None
    inter_raw: Any = None
    inter_rel: str = "parentheses"
    senza_text: str = ""
    if isinstance(ts, dict):
        if ts.get("senza_misura") or ts.get("senza-misura"):
            sv = ts.get("senza_misura") if "senza_misura" in ts else ts.get("senza-misura")
            senza_text = "" if isinstance(sv, bool) else str(sv or "").strip()
            return {
                "senza_misura": True,
                "senza_misura_text": senza_text,
                "pairs": [],
                "groups_q": None,
                "total_beats": 0,
                "beat_type": 4,
                "quarters_per_bar": Fraction(0, 1),
                "symbol": None,
                "interchangeable": None,
                "canonical_key": f"senza-misura:{senza_text}",
            }
        raw_sym = str(ts.get("symbol") or "").strip().lower()
        if raw_sym in _VALID_TIME_SYMBOLS:
            symbol = raw_sym
        inter_raw = ts.get("interchangeable")
        if isinstance(inter_raw, dict):
            rel_s = str(inter_raw.get("relation") or "parentheses").strip().lower()
            if rel_s in _VALID_TIME_RELATIONS:
                inter_rel = rel_s
            inter_raw = inter_raw.get("time_sig") or inter_raw.get("value")
        s = str(ts.get("time_sig") or ts.get("value") or "").strip()
        if not s and ts.get("beats") is not None and ts.get("beat_type") is not None:
            s = f"{ts['beats']}/{ts['beat_type']}"
    else:
        s = str(ts).strip()

    if not s:
        return None
    low = s.lower()
    if low in ("senza-misura", "senza_misura", "senza misura", "unmetered", "free", "none"):
        return {
            "senza_misura": True,
            "senza_misura_text": "",
            "pairs": [],
            "groups_q": None,
            "total_beats": 0,
            "beat_type": 4,
            "quarters_per_bar": Fraction(0, 1),
            "symbol": None,
            "interchangeable": None,
            "canonical_key": "senza-misura:",
        }
    if s.upper() == "C":
        return {
            "senza_misura": False,
            "senza_misura_text": "",
            "pairs": [("4", 4)],
            "groups_q": None,
            "total_beats": 4,
            "beat_type": 4,
            "quarters_per_bar": Fraction(4, 1),
            "symbol": symbol or "common",
            "interchangeable": None,
            "canonical_key": f"4/4|sym={symbol or 'common'}",
        }
    if s.upper() in ("C|", "CUT"):
        return {
            "senza_misura": False,
            "senza_misura_text": "",
            "pairs": [("2", 2)],
            "groups_q": None,
            "total_beats": 2,
            "beat_type": 2,
            "quarters_per_bar": Fraction(4, 1),
            "symbol": symbol or "cut",
            "interchangeable": None,
            "canonical_key": f"2/2|sym={symbol or 'cut'}",
        }

    # Optional inline interchangeable form e.g. "3/4 (6/8)"
    if inter_raw is None:
        m_inter = re.match(r"^(.+?)\s*\(\s*([^()]+)\s*\)\s*$", s)
        if m_inter and "/" in m_inter.group(1) and "/" in m_inter.group(2):
            s = m_inter.group(1).strip()
            inter_raw = m_inter.group(2).strip()
            inter_rel = "parentheses"

    # Parse one or more fraction parts:
    # - Simple: "4/4", "5/12"
    # - Additive numerator: "4+4+3/16", "(4+4+3)/16", "3+2+2/8"
    # - Compound multi-fraction: "2/4+3/8", "3/4 + 2/8 + 1/16"
    s_clean = s.replace(" ", "")
    frac_chunks = re.findall(r"\(?(\d+(?:\+\d+)*)\)?/(\d+)", s_clean)
    # Ensure entire string consists solely of valid fraction chunks joined by '+'
    reconstructed = "+".join(f"{num}/{den}" for num, den in frac_chunks)
    if not frac_chunks or reconstructed != s_clean.replace("(", "").replace(")", ""):
        return None

    pairs: list[tuple[str, int]] = []
    groups_q: list[Fraction] = []
    total_q = Fraction(0, 1)
    lcm_den = 1
    is_additive_or_compound = len(frac_chunks) > 1
    for num_str, den_str in frac_chunks:
        bt = int(den_str)
        if bt <= 0:
            return None
        parts_n = [int(x) for x in num_str.split("+") if x]
        if not parts_n or any(n <= 0 for n in parts_n):
            return None
        if len(parts_n) > 1:
            is_additive_or_compound = True
        pairs.append((num_str, bt))
        if len(parts_n) > 1:
            for pn in parts_n:
                groups_q.append(Fraction(pn * 4, bt))
        else:
            groups_q.append(Fraction(parts_n[0] * 4, bt))
        total_q += Fraction(sum(parts_n) * 4, bt)
        from math import lcm as _math_lcm
        lcm_den = _math_lcm(lcm_den, bt)

    if total_q <= 0:
        return None
    total_beats = int(total_q * lcm_den / 4)

    inter_spec = None
    if inter_raw:
        inter_parsed = parse_time_sig_spec(inter_raw)
        if inter_parsed and inter_parsed.get("pairs"):
            inter_spec = {
                "pairs": inter_parsed["pairs"],
                "relation": inter_rel,
            }

    canon_pairs = "+".join(f"{b}/{d}" for b, d in pairs)
    canon_key = canon_pairs
    if symbol:
        canon_key += f"|sym={symbol}"
    if inter_spec:
        canon_key += "|int=" + "+".join(f"{b}/{d}" for b, d in inter_spec["pairs"])

    return {
        "senza_misura": False,
        "senza_misura_text": "",
        "pairs": pairs,
        "groups_q": groups_q if is_additive_or_compound else None,
        "total_beats": total_beats,
        "beat_type": lcm_den,
        "quarters_per_bar": total_q,
        "symbol": symbol,
        "interchangeable": inter_spec,
        "canonical_key": canon_key,
    }


def parse_time_sig(ts: str | dict[str, Any] | None) -> tuple[int, int, Fraction] | None:
    """Parse '4/4', '3/8', 'C', 'C|', '4+4+3/16', '2/4+3/8' -> (beats, beat_type, quarters_per_bar)."""
    spec = parse_time_sig_spec(ts)
    if spec is None or spec.get("senza_misura"):
        return None
    return int(spec["total_beats"]), int(spec["beat_type"]), spec["quarters_per_bar"]


_TREMOLO_TYPE_ALIASES: dict[str, str] = {
    "single": "single",
    "start": "start",
    "begin": "start",
    "open": "start",
    "stop": "stop",
    "end": "stop",
    "close": "stop",
    "unmeasured": "unmeasured",
}


def parse_tremolo(ev: dict[str, Any]) -> tuple[int | None, str]:
    """Parse event tremolo fields into `(marks, tremolo_type)`.

    Accepts both flat fields (`"tremolo": 3, "tremolo_type": "start"|"stop"|"single"|"unmeasured"`)
    and dict format (`"tremolo": {"marks": 3, "type": "start"}`).
    Returns `(None, "single")` when the event has no tremolo.
    """
    raw = ev.get("tremolo")
    raw_type = ev.get("tremolo_type")
    marks: int | None = None
    ttype = "single"

    if isinstance(raw, dict):
        m_val = raw.get("marks")
        if m_val is None:
            m_val = raw.get("strokes")
        if m_val is None:
            m_val = raw.get("beams")
        if m_val is None:
            m_val = raw.get("value")
        if m_val is not None:
            try:
                mi = int(m_val)
                if 1 <= mi <= 8:
                    marks = mi
            except (TypeError, ValueError):
                pass
        if raw.get("type") is not None:
            raw_type = raw.get("type")
    elif raw is not None and not isinstance(raw, bool):
        if isinstance(raw, str) and raw.strip().lower() in _TREMOLO_TYPE_ALIASES:
            raw_type = raw
        else:
            try:
                mi = int(raw)
                if 1 <= mi <= 8:
                    marks = mi
            except (TypeError, ValueError):
                pass

    if raw_type is not None:
        tl = str(raw_type).strip().lower()
        if tl in _TREMOLO_TYPE_ALIASES:
            ttype = _TREMOLO_TYPE_ALIASES[tl]

    if ttype in ("start", "stop"):
        if marks is None:
            marks = 3
        return marks, ttype
    if ttype == "unmeasured":
        return (marks if marks is not None else 0), "unmeasured"
    if marks is None:
        return None, "single"
    return marks, "single"


def event_quarters(ev: dict[str, Any]) -> Fraction:
    """Exact quarter-note duration of a note/rest event (0 for grace or chord continuation)."""
    if ev.get("grace") or ev.get("chord"):
        return Fraction(0, 1)
    if ev.get("kind") == "measure_rest" and ev.get("measure_quarters") is not None:
        return Fraction(str(ev["measure_quarters"]))
    ntype = str(ev.get("type") or "quarter").strip().lower()
    base = TYPE_TO_QUARTERS.get(ntype, Fraction(1, 1))
    dots = int(ev.get("dots") or 0)
    if dots == 1:
        base = base * Fraction(3, 2)
    elif dots == 2:
        base = base * Fraction(7, 4)
    elif dots == 3:
        base = base * Fraction(15, 8)
    tups_list = ev.get("tuplets")
    tup = ev.get("tuplet")
    active_tups: list[dict[str, Any]] = []
    if isinstance(tups_list, list) and tups_list:
        active_tups = [t for t in tups_list if isinstance(t, dict)]
    elif isinstance(tup, dict):
        active_tups = [tup]
    for td in active_tups:
        act = int(td.get("actual") or 0)
        norm = int(td.get("normal") or 0)
        if act > 0 and norm > 0:
            base = base * Fraction(norm, act)
    _, trem_type = parse_tremolo(ev)
    if trem_type in ("start", "stop"):
        # Two-note alternating tremolo: printed notehead shows total span,
        # while each member sounds for 1/2 its written duration (2:1 time-modification).
        already_2_1 = any(
            int(td.get("actual") or 0) == 2 and int(td.get("normal") or 0) == 1
            for td in active_tups
        )
        if not already_2_1:
            base = base * Fraction(1, 2)
    return base


def classify_barline_trust(sys_obj: dict[str, Any]) -> str:
    if sys_obj.get("barline_user_edited") or sys_obj.get("confidence") == "user_override":
        return "high"
    if sys_obj.get("barline_skipped") or sys_obj.get("confidence") == "estimated_fill":
        return "weak"
    return "normal"


def classify_unit_trust(unit_obj: dict[str, Any]) -> str:
    if unit_obj.get("user_edited"):
        return "high"
    if unit_obj.get("user_skipped"):
        return "weak"
    for d in unit_obj.get("doubts") or []:
        if d.get("ai_status") == "pending" or d.get("ai_confidence") == "user_skipped":
            return "weak"
    return "normal"


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}
_TMP_SEQ = itertools.count(1)


def _get_path_lock(path: Path) -> threading.RLock:
    """Process-wide per-path reentrant lock so same-process readers (e.g. status poller)
    and background writers never collide on Windows during os.replace."""
    try:
        key = os.path.normcase(os.path.abspath(str(path)))
    except Exception:
        key = str(path)
    with _PATH_LOCKS_GUARD:
        lk = _PATH_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _PATH_LOCKS[key] = lk
        return lk


def unique_tmp_path(path: Path) -> Path:
    """Return a thread/process-unique sibling .tmp path so concurrent writers never stomp each other."""
    seq = next(_TMP_SEQ)
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{seq}.tmp")


def safe_replace(
    src: Path,
    dst: Path,
    *,
    max_attempts: int = 16,
    base_delay: float = 0.04,
) -> None:
    """Windows-safe atomic os.replace with per-path lock, WinError 5/32/33 backoff retry,
    and clean fallback + temp cleanup if an external handle briefly locks dst."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    lk = _get_path_lock(dst_p)
    last_err: OSError | None = None
    with lk:
        for attempt in range(max(1, int(max_attempts))):
            try:
                os.replace(src_p, dst_p)
                return
            except PermissionError as exc:
                last_err = exc
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if winerr in (5, 32, 33):
                    last_err = exc
                else:
                    raise
            delay = min(0.35, base_delay * (1.35 ** attempt))
            time.sleep(delay)

        # Last-resort Windows fallback: if an external reader holds FILE_SHARE_READ|WRITE without
        # FILE_SHARE_DELETE, os.replace fails with WinError 5/32 even though overwriting bytes succeeds.
        try:
            raw_bytes = src_p.read_bytes()
            with open(dst_p, "wb") as f_dst:
                f_dst.write(raw_bytes)
                f_dst.flush()
            try:
                src_p.unlink(missing_ok=True)
            except OSError:
                pass
            return
        except OSError:
            try:
                src_p.unlink(missing_ok=True)
            except OSError:
                pass
            if last_err is not None:
                raise last_err
            raise


def atomic_write_json(path: Path, data: Any, *, compact: bool = False) -> None:
    path_p = Path(path)
    path_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path_p)
    try:
        if compact:
            payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        else:
            payload = json.dumps(data, ensure_ascii=False, indent=2)
        tmp.write_text(payload, encoding="utf-8")
        safe_replace(tmp, path_p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_json_if_exists(path: Path) -> Any | None:
    path_p = Path(path)
    if not path_p.exists():
        return None
    lk = _get_path_lock(path_p)
    for attempt in range(4):
        try:
            with lk:
                return json.loads(path_p.read_text(encoding="utf-8"))
        except (PermissionError, OSError) as exc:
            if getattr(exc, "winerror", None) in (5, 32, 33) and attempt < 3:
                time.sleep(0.03 * (attempt + 1))
                continue
            return None
        except Exception:
            return None
    return None


@dataclass
class StaffPrior:
    staff_local_idx: int
    staff_id: int
    y0: float
    y1: float
    x0: float
    x1: float
    sp: float
    staff_type: str = "5-line"
    staff_lines: int = 5
    clef: str = "G2"
    key_fifths: int = 0
    transposition_key: str = "C"
    divisi_note: str = ""
    all_rest: bool = False


@dataclass
class Step4UnitJob:
    unit_key: str
    layout_run_id: str
    source_roster_revision: int
    page_no: int
    system_idx: int
    unit_idx: int
    unit_kind: str
    staff_type: str
    is_grand: bool
    is_unpitched: bool
    all_rest: bool
    label_zh: str
    canonical_instrument: str
    players: list[str]
    track_ids: list[str]
    transposition_segments: list[dict[str, Any]]
    staves: list[StaffPrior]
    clean_path: Path
    ghost_path: Path
    clean_bbox_px: list[int]
    ghost_bbox_px: list[int]
    roi_bbox_px: list[int]
    barline_xs: list[float]
    measure_boxes: list[list[float]]
    global_m_start: int
    global_m_end: int
    windows: list[dict[str, Any]]
    time_signatures_prior: list[dict[str, Any]]
    concert_key_fifths_prior: list[dict[str, Any]]
    tempos_prior: list[dict[str, Any]]
    rehearsal_marks_prior: list[dict[str, Any]]
    inline_changes: list[dict[str, Any]]
    doubts: list[dict[str, Any]]
    barline_trust: str
    unit_trust: str
    system_confidence: str = ""
    is_tab_pair: bool = False
    tab_lines: int = 0
    band_extension: bool = False
    contemporary_extension: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_staves(self) -> int:
        return max(1, len(self.staves))
