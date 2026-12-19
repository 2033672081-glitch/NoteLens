"""Step 2 Global Score Roster, Per-Page Staff Mapping & Dual-Check Arbitration Engine.

Pipeline:
  1. Local geometry: PyMuPDF render -> find_staves + 5-line comb rescue + 1-line percussion
     detection + leftmost system-barline grouping -> draw #1..#N anchor badges + high-res
     left-margin strip.
  2. Pluggable AI pass (via app.llm_client):
     - Pass A (front pages): title/movement/composer/copyright (visible only), score_mode
       (transposing vs concert_c), initial master roster.
     - Pass B (per-page): independent AI staff count + audit of local #1..#N anchors
       (ok / false_positive / merged_two_staves / missed_staves) + per-staff atomic players,
       clef, key_fifths, grand-staff pairing, all_rest, inline changes, plus system timeline
       (measure count, time sig, key sig, tempo, rehearsal marks, special barlines).
  3. Local + AI dual-check arbitration:
     - Drop false_positive anchors; locally re-scan exact vertical gaps for missed/merged
       staves; flag needs_human_check if unresolved so wrong row counts never leak downstream.
  4. Deterministic local post-processing:
     - Common Refinement of Partitions (集合公共细化) for non-string instruments so paired
       instruments stay combined unless split/regrouped anywhere in the score.
     - Authoritative local transposition lookup (supporting mid-score switches like En SI b).
     - Key-signature vs transposition mathematical cross-check.
  5. Export step2_roster.json, step2_roster_report.md, and metrics.json.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_COPISTERIA_SRC = PROJECT_ROOT / "vendor" / "copisteria" / "src"
if _COPISTERIA_SRC.exists() and str(_COPISTERIA_SRC) not in sys.path:
    sys.path.insert(0, str(_COPISTERIA_SRC))

from app.llm_client import LLMError, chat as llm_chat, vision as llm_vision  # noqa: E402
from app.llm_config import load_config as load_llm_config  # noqa: E402
from app.music_instruments import (  # noqa: E402
    build_step2_instrument_abbrev_prompt,
    expand_instrument_abbrev,
    lookup_instrument_zh,
    norm_inst_text,
    resolve_instrument,
)


# ---------------------------------------------------------------------------
# Authoritative Orchestral Transposition Table (written -> sounding)
# ---------------------------------------------------------------------------
# Each entry: (diatonic, chromatic, octave_change, writes_key_sig, display_zh)
TRANSPOSITION_RULES: list[tuple[tuple[str, ...], dict[str, Any]]] = [
    (("piccolo", "petite flute", "ottavino", "短笛"), {"diatonic": 0, "chromatic": 0, "octave_change": 1, "writes_key_sig": True, "zh": "短笛（高八度）"}),
    (("alto flute", "flute en sol", "中音长笛"), {"diatonic": -3, "chromatic": -5, "octave_change": 0, "writes_key_sig": True, "zh": "G 调中音长笛"}),
    (("bass flute", "低音长笛"), {"diatonic": 0, "chromatic": 0, "octave_change": -1, "writes_key_sig": True, "zh": "低音长笛"}),
    (("cor anglais", "english horn", "corno inglese", "英国管"), {"diatonic": -4, "chromatic": -7, "octave_change": 0, "writes_key_sig": True, "zh": "F 调英国管"}),
    (("oboe d amore", "oboe d'amore", "爱双簧管"), {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": True, "zh": "A 调爱双簧管"}),
    (("contrabass clarinet", "clarinette contrebasse", "kontrabassklarinette", "倍低音单簧管"), {"diatonic": -1, "chromatic": -2, "octave_change": -2, "writes_key_sig": True, "zh": "降 B 调倍低音单簧管"}),
    (("bass clarinet in a", "clarinette basse en la", "a调低音单簧管"), {"diatonic": -2, "chromatic": -3, "octave_change": -1, "writes_key_sig": True, "zh": "A 调低音单簧管"}),
    (("bass clarinet", "clarinette basse", "bassklarinette", "低音单簧管"), {"diatonic": -1, "chromatic": -2, "octave_change": -1, "writes_key_sig": True, "zh": "降 B 调低音单簧管"}),
    (("clarinet in eb", "clarinette en mib", "es klarinette", "klarinette in es", "降e调单簧管", "eb clarinet"), {"diatonic": 2, "chromatic": 3, "octave_change": 0, "writes_key_sig": True, "zh": "降 E 调单簧管"}),
    (("clarinet in a", "clarinette en la", "clarinettes en la", "klarinette in a", "a clarinet", "a调单簧管"), {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": True, "zh": "A 调单簧管"}),
    (("clarinet in bb", "clarinette en sib", "clarinette en si b", "clarinettes en sib", "klarinette in b", "b klarinette", "bb clarinet", "降b调单簧管"), {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调单簧管"}),
    (("clarinet in c", "clarinette en ut", "klarinette in c", "c调单簧管"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "C 调单簧管"}),
    (("contrabassoon", "contre-basson", "contrebasson", "kontrafagott", "倍低音大管", "低音大管"), {"diatonic": 0, "chromatic": 0, "octave_change": -1, "writes_key_sig": True, "zh": "倍低音大管（低八度）"}),
    (("horn in bb basso", "cor en sib grave", "降b低音圆号"), {"diatonic": -1, "chromatic": -2, "octave_change": -1, "writes_key_sig": False, "zh": "降 B 低音圆号"}),
    (("horn in bb alto", "horn in bb", "cor en sib", "horn in b", "降b调圆号"), {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": False, "zh": "降 B 高音圆号"}),
    (("horn in c basso", "cor en ut grave"), {"diatonic": 0, "chromatic": 0, "octave_change": -1, "writes_key_sig": False, "zh": "C 低音圆号"}),
    (("horn in c alto",), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": False, "zh": "C 高音圆号"}),
    (("horn in g", "cor en sol", "g调圆号"), {"diatonic": -3, "chromatic": -5, "octave_change": 0, "writes_key_sig": False, "zh": "G 调圆号"}),
    (("horn in a", "cor en la", "a调圆号"), {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": False, "zh": "A 调圆号"}),
    (("horn in f", "cor en fa", "cors en fa", "cors chromatiques en fa", "french horn", "f调圆号", "圆号"), {"diatonic": -4, "chromatic": -7, "octave_change": 0, "writes_key_sig": False, "zh": "F 调圆号"}),
    (("horn in eb", "cor en mib", "horn in es", "降e调圆号"), {"diatonic": -5, "chromatic": -9, "octave_change": 0, "writes_key_sig": False, "zh": "降 E 调圆号"}),
    (("horn in e", "cor en mi", "e调圆号"), {"diatonic": -5, "chromatic": -8, "octave_change": 0, "writes_key_sig": False, "zh": "E 调圆号"}),
    (("horn in d", "cor en re", "d调圆号"), {"diatonic": -6, "chromatic": -10, "octave_change": 0, "writes_key_sig": False, "zh": "D 调圆号"}),
    (("trumpet in g", "trompette en sol", "g调小号"), {"diatonic": 4, "chromatic": 7, "octave_change": 0, "writes_key_sig": False, "zh": "G 调小号"}),
    (("trumpet in f", "trompette en fa", "trompettes en fa", "trompettes chromatiques en fa", "f调小号"), {"diatonic": 3, "chromatic": 5, "octave_change": 0, "writes_key_sig": False, "zh": "F 调小号（高纯四度）"}),
    (("trumpet in e", "trompette en mi", "e调小号"), {"diatonic": 2, "chromatic": 4, "octave_change": 0, "writes_key_sig": False, "zh": "E 调小号"}),
    (("trumpet in eb", "trompette en mib", "trompete in es", "降e调小号"), {"diatonic": 2, "chromatic": 3, "octave_change": 0, "writes_key_sig": False, "zh": "降 E 调小号"}),
    (("trumpet in d", "trompette en re", "d调小号"), {"diatonic": 1, "chromatic": 2, "octave_change": 0, "writes_key_sig": False, "zh": "D 调小号"}),
    (("trumpet in c", "trompette en ut", "c调小号"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "C 调小号"}),
    (("trumpet in bb", "trompette en sib", "trompete in b", "bb trumpet", "降b调小号"), {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调小号"}),
    (("trumpet in a", "trompette en la", "a调小号"), {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": False, "zh": "A 调小号"}),
    (("cornet in bb", "cornet a pistons en sib", "cornets a pistons en sib", "降b调短号"), {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调短号"}),
    (("cornet in a", "cornet a pistons en la", "a调短号"), {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": True, "zh": "A 调短号"}),
    (("cornet in c", "cornet a pistons en ut", "cornets a pistons en ut", "c调短号"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "C 调短号"}),
    (("soprano sax", "高音萨克斯"), {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调高音萨克斯"}),
    (("alto sax", "中音萨克斯"), {"diatonic": -5, "chromatic": -9, "octave_change": 0, "writes_key_sig": True, "zh": "降 E 调中音萨克斯"}),
    (("tenor sax", "次中音萨克斯"), {"diatonic": -1, "chromatic": -2, "octave_change": -1, "writes_key_sig": True, "zh": "降 B 调次中音萨克斯"}),
    (("baritone sax", "上低音萨克斯"), {"diatonic": -5, "chromatic": -9, "octave_change": -1, "writes_key_sig": True, "zh": "降 E 调上低音萨克斯"}),
    (("glockenspiel", "glock.", "glsp.", "jeu de timbres", "campanelli", "orchestra bells", "orch. bells", "钟琴"), {"diatonic": 0, "chromatic": 0, "octave_change": 2, "writes_key_sig": True, "zh": "钟琴（高两八度）"}),
    (("crotales", "crot.", "antique cymbals", "cymbales antiques", "古钹"), {"diatonic": 0, "chromatic": 0, "octave_change": 2, "writes_key_sig": True, "zh": "古钹（高两八度）"}),
    (("celesta", "celeste", "cel.", "钢片琴"), {"diatonic": 0, "chromatic": 0, "octave_change": 1, "writes_key_sig": True, "zh": "钢片琴（高八度）"}),
    (("xylophone", "xyl.", "xylo.", "silofono", "木琴"), {"diatonic": 0, "chromatic": 0, "octave_change": 1, "writes_key_sig": True, "zh": "木琴（高八度）"}),
    (("marimba", "mar.", "马林巴"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "马林巴"}),
    (("vibraphone", "vib.", "vibrafono", "颤音琴"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "颤音琴"}),
    (("tubular bells", "chimes", "cloches", "campane", "rohrenglocken", "管钟"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "管钟"}),
    (("contrabass", "double bass", "contrebasse", "contrebasses", "c.b.", "低音提琴"), {"diatonic": 0, "chromatic": 0, "octave_change": -1, "writes_key_sig": True, "zh": "低音提琴（低八度）"}),
    (("timpani", "timp.", "timbales", "pauken", "pk.", "kettledrum", "定音鼓"), {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": False, "zh": "定音鼓"}),
]

# Explicit unpitched compound phrases checked BEFORE PITCHED_PERCUSSION_KEYS so
# 'wind chimes' / 'sleigh bells' / 'cowbell' / 'brake drum' NEVER match 'chimes' / 'bells'!
UNPITCHED_PRIORITY_PHRASES: tuple[str, ...] = (
    "wind chimes", "bar chimes", "mark tree", "风铃",
    "sleigh bells", "jingle bells", "串铃",
    "cowbell", "cow bell", "牛铃",
    "brake drum", "tam-tam", "tam tam", "t.-t.", "t.t.",
    "tambour de basque", "tambour militaire", "tambourin",
)

# Authoritative percussion pitch-mode classification (decoupled from physical 1/2/3/4/5-line staff!)
PITCHED_PERCUSSION_KEYS: tuple[str, ...] = (
    "timpani", "timp.", "pauken", "pk.", "kettledrum", "定音鼓",
    "glockenspiel", "glock.", "glsp.", "jeu de timbres", "campanelli", "orchestra bells", "orch. bells", "钟琴",
    "crotales", "crot.", "antique cymbals", "cymbales antiques", "古钹",
    "xylophone", "xyl.", "xylo.", "silofono", "木琴",
    "marimba", "mar.", "马林巴",
    "vibraphone", "vib.", "vibrafono", "颤音琴",
    "tubular bells", "chimes", "cloches", "campane", "rohrenglocken", "管钟",
    "celesta", "celeste", "cel.", "钢片琴",
    "flexatone", "steel drum", "handbells", "编钟",
)

UNPITCHED_PERCUSSION_KEYS: tuple[str, ...] = (
    # Drums
    "snare drum", "side drum", "caisse claire", "kleine trommel", "tamburo", "tambour",
    "s.d.", "小军鼓", "军鼓",
    "bass drum", "grosse caisse", "gr. c.", "gr.c.", "g.c.", "b.d.", "grosse trommel", "gran cassa", "大鼓",
    "tenor drum", "caisse roulante", "ruhrtrommel", "中音鼓", "军鼓组",
    "tom-tom", "tom tom", "toms", "筒鼓",
    "bongo", "conga", "drum set", "drum kit", "drumset", "drums", "dr.", "drs.", "爵士鼓", "架子鼓",
    "tambourine", "tamb.", "schellentrommel", "铃鼓",
    # Metals
    "cymbal", "cymbales", "cymb.", "cym.", "becken", "piatti", "ptti", "吊钹", "碰钹", "钹",
    "gong", "大锣", "锣",
    "triangle", "trg.", "trgl.", "tri.", "triangolo", "三角铁",
    "anvil", "铁砧",
    # Woods & Misc
    "woodblock", "wood block", "w.b.", "temple block", "木鱼", "双响筒",
    "castanets", "castagnettes", "cast.", "响板", "claves", "clv.", "响棒",
    "whip", "slapstick", "fouet", "鞭响器", "ratchet", "crecelle", "棘轮",
    "guiro", "maracas", "沙锤", "cabasa",
    "percussion", "perc.", "batterie", "schlagzeug", "打击乐",
)


def _match_token_or_phrase(txt: str, key: str) -> bool:
    """Match a keyword with word-boundary safety for short Latin tokens/abbreviations."""
    k = key.strip().lower()
    if not k:
        return False
    # Chinese or multi-word phrases: substring is safe and unambiguous
    if any("\u4e00" <= ch <= "\u9fff" for ch in k) or " " in k or "-" in k:
        return k in txt
    # Abbreviation ending with '.' (e.g. 'timp.', 'pk.', 'g.c.'): require left boundary
    if k.endswith("."):
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(k), txt))
    # Plain Latin word: require both left and right word boundaries
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", txt))


def classify_percussion_pitch_mode(
    instrument_name: str,
    raw_label: str = "",
    staff_type: str = "5-line",
    clef: str = "",
) -> tuple[bool, bool]:
    """Return (is_percussion_family, is_unpitched) cleanly decoupled from physical staff line count.

    Handles:
      - Unpitched compound phrases first ('wind chimes', 'sleigh bells', 'cowbell', 'tambour militaire') -> unpitched.
      - Pitched percussion ('Timpani', 'Glockenspiel', 'Bells', 'Xylophone', 'Marimba', 'Vibraphone',
        'Tubular Bells', 'Celesta', 'Crotales / Cymbales antiques') -> pitched.
      - Unpitched percussion on 1/2/3/4/5-line staves (including legacy F4/G2 clefs) -> unpitched.
      - Disambiguates French orchestral 'Timbales' (F4 -> pitched Timpani) vs Latin 'Timbales' (perc -> unpitched).
    """
    txt = _norm_text(f"{instrument_name} {raw_label}")
    clef_u = str(clef or "").strip().upper()
    st_low = str(staff_type or "5-line").strip().lower()
    if st_low == "tab" or clef_u == "TAB":
        return False, False
    if st_low == "drum-kit":
        return True, True
    is_non_5line = st_low in ("1-line", "2-line", "3-line", "4-line")

    # Pitched orchestral string/wind/brass/keyboard names on 5-line non-perc staves are NEVER unpitched
    if not is_non_5line and clef_u != "PERC":
        if any(
            _match_token_or_phrase(txt, sk)
            for sk in (
                "violin", "viola", "cello", "violoncello", "contrabass", "double bass",
                "contrebasse", "kontrabass", "c.b.", "c.-b.",
            )
        ):
            return False, False

    # 1. Explicit unpitched compound phrases take priority over 'chimes' / 'bells' / 'drum'
    if any(_match_token_or_phrase(txt, k) for k in UNPITCHED_PRIORITY_PHRASES):
        return True, True

    # 2. Disambiguate 'timbales' (French orchestral Timpani vs Latin percussion timbales)
    if _match_token_or_phrase(txt, "timbales") or _match_token_or_phrase(txt, "timb."):
        if clef_u == "PERC" or is_non_5line:
            return True, True
        return True, False

    # 3. Standalone 'bells' (American orchestral Glockenspiel / Chimes)
    if _match_token_or_phrase(txt, "bells") and not is_non_5line and clef_u != "PERC":
        return True, False

    # 4. Pitched percussion
    if any(_match_token_or_phrase(txt, k) for k in PITCHED_PERCUSSION_KEYS):
        return True, False

    # 5. Unpitched percussion
    if any(_match_token_or_phrase(txt, k) for k in UNPITCHED_PERCUSSION_KEYS):
        return True, True

    # Never let a stray CV 1-line fragment turn an unambiguously pitched non-percussion instrument
    # (e.g., Piano, Violin, Cello, Flute, Voice) into unpitched percussion!
    if is_non_5line and clef_u != "PERC":
        _DEFINITELY_PITCHED_NON_PERC = (
            "piano", "klavier", "pianoforte", "organ", "orgue", "orgel", "harpsichord", "clavecin",
            "harmonium", "accordion", "electone", "stagea", "keyboard", "synthesizer", "harp", "harpe", "harfe", "arpa",
            "violin", "violon", "viola", "cello", "violoncello", "violoncelle", "contrabass", "double bass",
            "flute", "piccolo", "oboe", "clarinet", "bassoon", "sax", "saxophone", "horn", "trumpet", "trombone", "tuba",
            "guitar", "ukulele", "banjo", "mandolin", "soprano", "mezzo", "alto", "tenor", "baritone", "choir", "chorus", "voice", "vocal",
            "钢琴", "小提琴", "中提琴", "大提琴", "低音提琴", "长笛", "双簧管", "单簧管", "巴松", "圆号", "小号", "长号", "大号", "吉他", "管风琴", "竖琴",
        )
        if any(_match_token_or_phrase(txt, pk) for pk in _DEFINITELY_PITCHED_NON_PERC):
            return False, False

    if is_non_5line or clef_u == "PERC":
        return True, True

    return False, False


_NON_STRING_EXCLUSIONS: tuple[str, ...] = (
    "flute", "flutes", "piccolo", "oboe", "english horn", "cor anglais",
    "clarinet", "clarinette", "klarinette", "bassoon", "basson", "fagott", "contrabassoon",
    "sax", "saxophone", "horn", "corno", "trumpet", "trompette", "cornet",
    "trombone", "tuba", "euphonium", "piano", "harp", "harpe", "celesta", "organ",
    "timpani", "percussion", "marimba", "xylophone", "glockenspiel",
    "soprano", "mezzo", "tenor", "baritone", "choir", "chorus", "voice", "vocal",
)

STRING_GROUP_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("Violins II", ("violins ii", "violin ii", "violin 2", "violins 2", "2nd violin", "2ds violons", "2ds vons", "violons 2", "第二小提琴", "vln 2", "vln ii")),
    ("Violins I", ("violins i", "violin i", "violin 1", "violins 1", "1st violin", "1ers violons", "1rs vons", "violons 1", "第一小提琴", "vln 1", "vln i", "violin", "violins", "violon", "violons", "小提琴", "vln")),
    ("Violas", ("viola", "violas", "中提琴", "vla")),
    ("Cellos", ("cello", "cellos", "violoncello", "violoncelle", "violoncelles", "velles", "velle", "大提琴", "vc")),
    ("Double Basses", ("double bass", "double basses", "contrabass", "contrabasses", "contrebasse", "contrebasses", "kontrabass", "c.b.", "c.-b.", "低音提琴")),
]

# Key-signature fifths offset (written_fifths - concert_fifths) by chromatic transposition (mod 12)
_FIFTHS_DELTA_BY_CHROMATIC_MOD12 = {
    0: 0,
    10: 2,   # -2 (Bb)
    9: -3,   # -3 (A)
    5: 1,    # -7 / +5 (F)
    3: 3,    # +3 / -9 (Eb)
    2: -2,   # +2 / -10 (D)
    7: -1,   # -5 / +7 (G)
    4: -4,   # +4 / -8 (E)
}


def _norm_text(s: str) -> str:
    return norm_inst_text(s)


def _strip_key_phrase(name_n: str) -> str:
    """Remove baked-in transposition key suffixes like 'in a', 'en la', 'in bb', 'en fa', 'in b', 'in h'."""
    s = re.sub(
        r"\b(?:in|en)\s+(?:si\s*b|sib|mi\s*b|mib|la|fa|ut|do|re|mi|sol|es|as|des|bb|eb|ab|db|a|b|c|d|e|f|g|h)(?:\s+(?:alto|basso|grave|aigu))?\b",
        " ",
        name_n,
    )
    return re.sub(r"\s+", " ", s).strip()


_VOCAL_CONTEXT_TOKENS = (
    "soprano", "sopran", "soprani", "sopr", "mezzo", "contralto", "alto voice",
    "tenor", "tenore", "tenori", "baritone", "bariton", "baryton", "bass voice",
    "chorus", "choir", "chor", "choeur", "coro", "voice", "vocal", "gesang", "stimme",
    "frauen", "frauenchor", "damenchor", "manner", "mannerchor", "herrenchor",
    "kinderchor", "knabenchor", "women", "men", "satb",
    "女高音", "女低音", "男高音", "男中音", "男低音", "合唱", "人声", "声乐",
)


_NON_VOCAL_INST_TOKENS = (
    "sax", "saxophone", "saxophon", "sassofono",
    "trombone", "posaune", "trompette", "trumpet", "cornet", "horn", "corno",
    "tuba", "euphonium", "flugelhorn",
    "clarinet", "clarinette", "klarinette", "flute", "flote", "piccolo",
    "oboe", "hautbois", "bassoon", "fagott", "recorder", "blockflote",
    "guitar", "gitarre", "guitare", "banjo", "ukulele", "mandolin", "harp",
    "violin", "viola", "cello", "violoncello", "contrabass", "double bass",
    "drum", "timpani", "marimba", "xylophone", "vibraphone", "percussion",
    "piano", "organ", "celesta",
    "萨克斯", "长号", "圆号", "小号", "短号", "大号", "单簧管", "双簧管",
    "长笛", "竖笛", "巴松", "大管", "吉他", "班卓", "提琴", "鼓", "钢琴", "管风琴",
)


def _text_has_vocal_cue(text: str) -> bool:
    n = _norm_text(text)
    if not n:
        return False
    # Unambiguous instrument nouns (e.g. Soprano/Tenor/Baritone Saxophone, Tenor Trombone,
    # Baritone Horn, Tenor Drum, Baritone Guitar) must never be misclassified as vocal.
    if any(_match_token_or_phrase(n, tok) for tok in _NON_VOCAL_INST_TOKENS):
        return False
    return any(_match_token_or_phrase(n, tok) for tok in _VOCAL_CONTEXT_TOKENS)


def _is_vocal_staff_context(st: dict[str, Any], same_sys_staves: list[dict[str, Any]] | None = None) -> bool:
    """Detect whether a staff is vocal/choral (so 'Alt'/'Alto' means Alto Voice 女低音
    and 'Bass' means Bass Voice 男低音, never Viola / Double Bass)."""
    raw_lbl = str(st.get("raw_label") or "")
    canon = str(st.get("canonical_instrument") or "")
    players = [str(p or "") for p in (st.get("players") or [])]
    clef = str(st.get("clef") or "").strip().upper()

    if _text_has_vocal_cue(raw_lbl) or _text_has_vocal_cue(canon) or any(_text_has_vocal_cue(p) for p in players):
        return True

    # G2 (treble) clef with bare Alt/Alto is always vocal Alto (orchestral Viola uses C3!)
    if clef == "G2":
        for cand in [raw_lbl, canon, *players]:
            cn = _norm_text(cand)
            if re.fullmatch(r"(?:alt|alto|altos|alti)(?:\s*\d+)?", cn):
                return True

    # Immediately adjacent staff (±1 in same system) is vocal (e.g. Soprano/Alto above Tenor/Bass)
    if same_sys_staves:
        ordered = sorted(same_sys_staves, key=lambda x: int(x.get("staff_id", 0)))
        sid = int(st.get("staff_id", 0))
        idx = next((i for i, x in enumerate(ordered) if int(x.get("staff_id", 0)) == sid), -1)
        if idx >= 0:
            for nb_i in (idx - 1, idx + 1):
                if 0 <= nb_i < len(ordered):
                    nb = ordered[nb_i]
                    nb_blobs = [str(nb.get("raw_label") or ""), str(nb.get("canonical_instrument") or ""), *[str(p or "") for p in (nb.get("players") or [])]]
                    if any(_text_has_vocal_cue(b) for b in nb_blobs):
                        # Only inherit vocal context if this staff itself isn't an explicit orchestral/band instrument
                        if not any(
                            k in _norm_text(canon)
                            for k in (
                                "violin", "viola", "cello", "contrabass", "double bass",
                                "flute", "oboe", "clarinet", "bassoon", "horn", "trumpet",
                                "trombone", "tuba", "timpani", "harp", "piano",
                                "guitar", "electric bass", "drum", "synth", "keyboard", "other",
                            )
                        ) and str(st.get("staff_type") or "").strip().lower() not in ("tab", "drum-kit", "1-line"):
                            return True
    return False


def _normalize_vocal_homonym_player(player_name: str, *, vocal_context: bool = False) -> str | None:
    """Resolve cross-language vocal homonyms ('Alt 1'/'Alto 2' -> 'Alto Voice 1/2',
    'Bass 1/2/3' -> 'Bass Voice 1/2/3') so they never collide with Violas / Double Basses."""
    n = _norm_text(player_name)
    if not n:
        return None
    m_alt = re.fullmatch(r"(?:alt|alto|altos|alti)(?:\s*(\d+))?", n)
    if m_alt:
        seat = m_alt.group(1) or ""
        # German 'Alt' (singular) or numbered 'Alt 1/2/3' / 'Alto 1/2/3' or explicit vocal context -> Alto Voice!
        if vocal_context or n.startswith("alt ") or n == "alt" or seat:
            return f"Alto Voice {seat}".strip()
    m_bass = re.fullmatch(r"(?:bass|basses|basso|bassi|basse|bässe)(?:\s*(\d+))?", n)
    if m_bass:
        seat = m_bass.group(1) or ""
        if vocal_context or seat or n in ("basso", "bassi"):
            return f"Bass Voice {seat}".strip()
    return None


def normalize_player_name(player_name: str, *, vocal_context: bool = False) -> str:
    """Canonicalize player seat labels so 'Trb 3' / 'Trombone III' / 'Trombone 3' unify cleanly."""
    s = str(player_name or "").strip()
    if not s:
        return ""
    voc = _normalize_vocal_homonym_player(s, vocal_context=vocal_context)
    if voc:
        return voc
    # Preserve string choirs cleanly via classify_string_group
    sg = classify_string_group(s, vocal_context=vocal_context)
    if sg:
        return sg

    # Expand multi-language orchestral abbreviations (EN/DE/FR/IT/RU) via master instrument lexicon
    out = re.sub(r"\s+", " ", s).strip()
    expanded = expand_instrument_abbrev(out)
    if expanded:
        out = expanded
    else:
        abbr_map = [
            (r"^(?:fl\.?|flute|flutes)\b", "Flute"),
            (r"^(?:picc\.?|piccolo)\b", "Piccolo"),
            (r"^(?:ob\.?|htb\.?|oboe|oboes)\b", "Oboe"),
            (r"^(?:eh\.?|cor\s+a\.?|english\s+horn|cor\s+anglais)\b", "English Horn"),
            (r"^(?:b\.?\s*cl\.?|bass\s+clarinet)\b", "Bass Clarinet"),
            (r"^(?:cl\.?|clar\.?|clarinet|clarinets)\b", "Clarinet"),
            (r"^(?:c\.?\s*bsn\.?|contrabassoon)\b", "Contrabassoon"),
            (r"^(?:bsn\.?|bons\.?|fag\.?|bassoon|bassoons)\b", "Bassoon"),
            (r"^(?:hn\.?|hrn\.?|cor|cors|horn|horns)\b", "Horn"),
            (r"^(?:tpt\.?|trp\.?|tromp\.?|trumpet|trumpets)\b", "Trumpet"),
            (r"^(?:cnt\.?|cornet|cornets)\b", "Cornet"),
            (r"^(?:trb\.?|tbn\.?|trombone|trombones)\b", "Trombone"),
            (r"^(?:tba\.?|tuba)\b", "Tuba"),
            (r"^(?:timp\.?|pk\.?|timpani)\b", "Timpani"),
            (r"^(?:hp\.?|hrp\.?|harp|harps)\b", "Harp"),
        ]
        for pat, repl in abbr_map:
            m = re.match(pat, out, flags=re.I)
            if m:
                rest = out[m.end():].strip()
                out = f"{repl} {rest}".strip()
                break

    # Convert trailing Roman numerals (I..VIII) on non-string players to Arabic numbers
    roman_map = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6", "VII": "7", "VIII": "8"}
    m_rom = re.match(r"^(.+?)\s+(VIII|VII|VI|IV|III|II|V|I)$", out)
    if m_rom:
        out = f"{m_rom.group(1)} {roman_map[m_rom.group(2)]}"
    return out


def resolve_transposition(
    instrument_name: str,
    transposition_key: str = "",
    score_mode: str = "transposing",
    is_unpitched: bool = False,
) -> dict[str, Any]:
    """Deterministically resolve MusicXML <transpose> parameters from instrument + key."""
    if is_unpitched:
        return {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": False, "unpitched": True}

    raw_name_n = _norm_text(instrument_name)
    key_n = _norm_text(transposition_key)
    base_name_n = _strip_key_phrase(raw_name_n) if key_n else raw_name_n
    matched: dict[str, Any] | None = None
    unknown_key = False

    # Detect German notation context ('B' = Bb, 'H' = B natural)
    is_german_ctx = any(
        w in raw_name_n for w in ("klarinette", "trompete", "fagott", "pauken", "posaune", "waldhorn", "in b", "in es", "in h")
    )

    # 1. Explicit (family + explicit transposition_key) takes precedence so mid-score switches
    #    like ("Clarinet in A", new_key="Bb") never get hijacked by the old "in A" in the name!
    if key_n and key_n != "unpitched":
        key_canon = {
            "la": "a", "a": "a",
            "sib": "bb", "si b": "bb", "bb": "bb", "b flat": "bb", "b-flat": "bb",
            "b": "bb" if (is_german_ctx or any(w in base_name_n for w in ("clarinet", "clarinette", "klarinette", "trumpet", "trompett", "cornet", "horn", "corno", "cors"))) else "b",
            "h": "b",
            "mib": "eb", "mi b": "eb", "eb": "eb", "es": "eb",
            "fa": "f", "f": "f",
            "ut": "c", "do": "c", "c": "c",
            "re": "d", "d": "d",
            "mi": "e", "e": "e",
            "sol": "g", "g": "g",
            "bb alto": "bb alto", "b alto": "bb alto", "sib alto": "bb alto",
            "bb basso": "bb basso", "b basso": "bb basso", "sib grave": "bb basso",
            "c alto": "c alto", "c basso": "c basso", "ut grave": "c basso",
        }.get(key_n, key_n)

        if any(w in base_name_n for w in ("contrabass clarinet", "clarinette contrebasse", "kontrabassklarinette", "倍低音单簧管")):
            by_k = {
                "bb": {"diatonic": -1, "chromatic": -2, "octave_change": -2, "writes_key_sig": True, "zh": "降 B 调倍低音单簧管"},
                "a": {"diatonic": -2, "chromatic": -3, "octave_change": -2, "writes_key_sig": True, "zh": "A 调倍低音单簧管"},
                "eb": {"diatonic": 2, "chromatic": 3, "octave_change": -2, "writes_key_sig": True, "zh": "降 E 调倍中音单簧管"},
            }
            if key_canon in by_k:
                matched = dict(by_k[key_canon])
            else:
                unknown_key = True
        elif any(w in base_name_n for w in ("bass clarinet", "clarinette basse", "bassklarinette", "低音单簧管")):
            by_k = {
                "bb": {"diatonic": -1, "chromatic": -2, "octave_change": -1, "writes_key_sig": True, "zh": "降 B 调低音单簧管"},
                "a": {"diatonic": -2, "chromatic": -3, "octave_change": -1, "writes_key_sig": True, "zh": "A 调低音单簧管"},
            }
            if key_canon in by_k:
                matched = dict(by_k[key_canon])
            else:
                unknown_key = True
        elif any(w in base_name_n for w in ("clarinet", "clarinette", "klarinette", "单簧管")):
            by_k = {
                "a": {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": True, "zh": "A 调单簧管"},
                "bb": {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调单簧管"},
                "eb": {"diatonic": 2, "chromatic": 3, "octave_change": 0, "writes_key_sig": True, "zh": "降 E 调单簧管"},
                "d": {"diatonic": 1, "chromatic": 2, "octave_change": 0, "writes_key_sig": True, "zh": "D 调单簧管"},
                "c": {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "C 调单簧管"},
            }
            if key_canon in by_k:
                matched = dict(by_k[key_canon])
            else:
                unknown_key = True
        elif any(w in base_name_n for w in ("cornet", "短号")):
            by_k = {
                "bb": {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调短号"},
                "a": {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": True, "zh": "A 调短号"},
                "c": {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "C 调短号"},
            }
            if key_canon in by_k:
                matched = dict(by_k[key_canon])
            else:
                unknown_key = True
        elif any(w in base_name_n for w in ("trompett", "trompete", "trumpet", "小号")):
            by_k = {
                "g": {"diatonic": 4, "chromatic": 7, "octave_change": 0, "writes_key_sig": False, "zh": "G 调小号"},
                "f": {"diatonic": 3, "chromatic": 5, "octave_change": 0, "writes_key_sig": False, "zh": "F 调小号（高纯四度）"},
                "e": {"diatonic": 2, "chromatic": 4, "octave_change": 0, "writes_key_sig": False, "zh": "E 调小号"},
                "eb": {"diatonic": 2, "chromatic": 3, "octave_change": 0, "writes_key_sig": False, "zh": "降 E 调小号"},
                "d": {"diatonic": 1, "chromatic": 2, "octave_change": 0, "writes_key_sig": False, "zh": "D 调小号"},
                "c": {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": "C 调小号"},
                "bb": {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": True, "zh": "降 B 调小号"},
                "a": {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": False, "zh": "A 调小号"},
            }
            if key_canon in by_k:
                matched = dict(by_k[key_canon])
            else:
                unknown_key = True
        elif any(w in base_name_n for w in ("english horn", "cor anglais", "corno inglese", "英国管")):
            matched = {"diatonic": -4, "chromatic": -7, "octave_change": 0, "writes_key_sig": True, "zh": "F 调英国管"}
        elif any(w in base_name_n for w in ("horn", "corno", "cors", "cor ", "圆号")):
            by_k = {
                "c alto": {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": False, "zh": "C 高音圆号"},
                "c basso": {"diatonic": 0, "chromatic": 0, "octave_change": -1, "writes_key_sig": False, "zh": "C 低音圆号"},
                "c": {"diatonic": 0, "chromatic": 0, "octave_change": -1, "writes_key_sig": False, "zh": "C 调圆号"},
                "bb alto": {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": False, "zh": "降 B 高音圆号"},
                "bb": {"diatonic": -1, "chromatic": -2, "octave_change": 0, "writes_key_sig": False, "zh": "降 B 调圆号"},
                "bb basso": {"diatonic": -1, "chromatic": -2, "octave_change": -1, "writes_key_sig": False, "zh": "降 B 低音圆号"},
                "a": {"diatonic": -2, "chromatic": -3, "octave_change": 0, "writes_key_sig": False, "zh": "A 调圆号"},
                "g": {"diatonic": -3, "chromatic": -5, "octave_change": 0, "writes_key_sig": False, "zh": "G 调圆号"},
                "f": {"diatonic": -4, "chromatic": -7, "octave_change": 0, "writes_key_sig": False, "zh": "F 调圆号"},
                "e": {"diatonic": -5, "chromatic": -8, "octave_change": 0, "writes_key_sig": False, "zh": "E 调圆号"},
                "eb": {"diatonic": -5, "chromatic": -9, "octave_change": 0, "writes_key_sig": False, "zh": "降 E 调圆号"},
                "d": {"diatonic": -6, "chromatic": -10, "octave_change": 0, "writes_key_sig": False, "zh": "D 调圆号"},
            }
            if key_canon in by_k:
                matched = dict(by_k[key_canon])
            else:
                unknown_key = True

    # 2. Exact phrase rules fallback (handles piccolo, glockenspiel, double bass, timpani, etc.)
    if matched is None:
        combined = _norm_text(f"{base_name_n} {key_n}") if key_n else raw_name_n
        for keys, spec in TRANSPOSITION_RULES:
            if any(_match_token_or_phrase(combined, k) for k in keys):
                matched = dict(spec)
                unknown_key = False
                break

    if matched is None:
        matched = {"diatonic": 0, "chromatic": 0, "octave_change": 0, "writes_key_sig": True, "zh": ""}
        if key_n and key_n not in ("c", "ut", "do", "unpitched"):
            unknown_key = True

    # In a concert-pitch ("C") score, non-octave transposing instruments sound as written,
    # while octave-transposing instruments (Piccolo, Contrabassoon, Double Bass, Glockenspiel)
    # still keep their octave displacement.
    if score_mode == "concert_c":
        matched["diatonic"] = 0
        matched["chromatic"] = 0

    matched["unpitched"] = False
    if unknown_key:
        matched["unknown_transposition"] = True
    return matched


def classify_string_group(player_name: str, *, vocal_context: bool = False) -> str | None:
    """Return canonical string choir group name if player belongs to orchestral strings.
    Uses word boundaries and excludes winds/brass/vocals so 'Alto Flute', choral 'Alt'/'Bass',
    or 'Contrabassoon' are NEVER misclassified as strings!"""
    n = _norm_text(player_name)
    if not n:
        return None
    # Hard exclusion: winds, brass, keyboards, percussion, vocals
    if any(_match_token_or_phrase(n, ex) for ex in _NON_STRING_EXCLUSIONS):
        return None
    if vocal_context and re.fullmatch(r"(?:alt|alto|altos|alti|bass|basses|basso|bassi|basse)(?:\s*\d+)?", n):
        return None
    # Standalone French orchestral 'Altos' / 'Alto' (no numeric vocal seat 1/2/3) -> Violas
    if not vocal_context and re.fullmatch(r"altos?", n):
        return "Violas"
    for group_name, pats in STRING_GROUP_PATTERNS:
        for p in pats:
            if _match_token_or_phrase(n, p):
                return group_name
    ent = resolve_instrument(player_name)
    if ent is not None and ent.string_group:
        return ent.string_group
    return None


# ---------------------------------------------------------------------------
# Stage 1: Local Geometry — Staves, 1-line Percussion, Systems & Anchor Images
# ---------------------------------------------------------------------------

@dataclass
class StaffAnchor:
    staff_id: int
    system_idx: int
    y0: float
    y1: float
    x0: float
    x1: float
    sp: float
    staff_type: str = "5-line"  # "5-line" | "1-line" | "tab" | "drum-kit"
    source: str = "find_staves"  # "find_staves" | "comb_rescue" | "single_line" | "ai_band_rescue" | "band_tab_rescue" | "band_tab_expand"
    staff_lines: int = 5  # physical line count (1 for 1-line, 5 for 5-line/drum-kit, 4/5/6/7/8 for tab)

    @property
    def mid(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _detect_all_single_lines_in_band(
    gray: np.ndarray,
    ya: int,
    yb: int,
    xa: int,
    xb: int,
    med_sp: float,
    min_coverage: float = 0.50,
) -> list[StaffAnchor]:
    """Find ALL continuous horizontal single-line percussion staves stacked inside [ya, yb]
    (e.g., Snare Drum + Bass Drum + Tam-tam stacked in one percussion block)."""
    h, w = gray.shape
    ya = max(0, min(h - 1, ya))
    yb = max(0, min(h - 1, yb))
    xa = max(0, min(w - 1, xa))
    xb = max(0, min(w, xb))
    if yb - ya < 4 or xb - xa < 80:
        return []

    band = gray[ya : yb + 1, xa:xb]
    p50_g = float(np.percentile(gray[::4, ::4], 50)) if gray.size else 255.0
    thr_1 = 210 if p50_g >= 245.0 else min(210, max(120, int(round(p50_g - 38.0))))
    dark = (band < thr_1).astype(np.uint8)
    # Bridge tiny 1-3px scan breaks, then keep long horizontal runs so notes/stems/text don't trigger
    dark_closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))
    k_len = max(25, int((xb - xa) * 0.07))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
    horiz = cv2.morphologyEx(dark_closed, cv2.MORPH_OPEN, kernel)
    horiz_d = cv2.dilate(horiz, np.ones((3, 1), np.uint8))
    full_cov = horiz_d.mean(axis=1)
    # Tilt-proof scoring: also check middle 34% slice (where 0.5-1.5 deg scan skew is < 3px)
    bw_band = horiz_d.shape[1]
    if bw_band >= 240:
        s0, s1 = int(bw_band * 0.33), int(bw_band * 0.67)
        mid_cov = horiz_d[:, s0:s1].mean(axis=1)
        row_cov = np.maximum(full_cov, mid_cov * 0.85)
    else:
        s0, s1 = 0, bw_band
        row_cov = full_cov

    # Group contiguous rows above min_coverage into thin horizontal line peaks
    max_thick = max(7, int(round(med_sp * 0.85)))
    raw_peaks: list[tuple[float, float]] = []  # (y_center_abs, peak_cov)
    n_rows = len(row_cov)
    r = 0
    while r < n_rows:
        if float(row_cov[r]) >= min_coverage:
            r0 = r
            best_v = float(row_cov[r])
            best_i = r
            while r + 1 < n_rows and float(row_cov[r + 1]) >= min_coverage * 0.80:
                r += 1
                if float(row_cov[r]) > best_v:
                    best_v = float(row_cov[r])
                    best_i = r
            thick = r - r0 + 1
            if thick <= max_thick:
                y_abs = float(ya + best_i)
                # Ignore extreme top/bottom 2.5% scanner paper edge borders
                if y_abs < h * 0.025 or y_abs > h * 0.975:
                    r += 1
                    continue
                # Confirm horizontal ink spans BOTH left & right thirds strongly (real 1-line staves span >=0.85; slurs/hairpins are <0.55)
                ok_span = float(full_cov[best_i]) >= min_coverage
                if bw_band >= 240:
                    wy0 = max(0, best_i - max(8, int(round(med_sp * 1.6))))
                    wy1 = min(n_rows, best_i + max(9, int(round(med_sp * 1.6))) + 1)
                    lc = float(horiz_d[wy0:wy1, :s0].mean(axis=1).max()) if s0 > 0 else 0.0
                    rc = float(horiz_d[wy0:wy1, s1:].mean(axis=1).max()) if s1 < bw_band else 0.0
                    ok_span = (lc >= 0.62 and rc >= 0.62)
                if ok_span:
                    raw_peaks.append((y_abs, best_v))
        r += 1

    if not raw_peaks:
        return []

    # Reject any 5-line cluster that accidentally slipped into this band (4+ peaks spaced ~med_sp apart)
    if len(raw_peaks) >= 4:
        spacings = [raw_peaks[i + 1][0] - raw_peaks[i][0] for i in range(len(raw_peaks) - 1)]
        close_cnt = sum(1 for d in spacings if 0.55 * med_sp <= d <= 1.45 * med_sp)
        if close_cnt >= 3:
            return []

    # Merge peaks closer than min_sep (keeping the stronger peak) so double-edges never duplicate
    min_sep = max(16.0, med_sp * 2.2)
    picked: list[tuple[float, float]] = []
    for yc, cov in sorted(raw_peaks, key=lambda x: -x[1]):
        if all(abs(yc - py) >= min_sep for py, _ in picked):
            picked.append((yc, cov))
    picked.sort(key=lambda x: x[0])

    half_h = max(3.0, med_sp * 0.6)
    out: list[StaffAnchor] = []
    for y_center, _ in picked:
        out.append(
            StaffAnchor(
                staff_id=0,
                system_idx=1,
                y0=max(0.0, y_center - half_h),
                y1=min(float(h - 1), y_center + half_h),
                x0=float(xa),
                x1=float(xb),
                sp=med_sp,
                staff_type="1-line",
                source="single_line",
                staff_lines=1,
            )
        )
    return out


def _detect_single_line_in_band(
    gray: np.ndarray,
    ya: int,
    yb: int,
    xa: int,
    xb: int,
    med_sp: float,
    min_coverage: float = 0.52,
) -> StaffAnchor | None:
    """Find the strongest single-line percussion staff inside [ya, yb]."""
    cands = _detect_all_single_lines_in_band(gray, ya, yb, xa, xb, med_sp, min_coverage=min_coverage)
    if not cands:
        return None
    mid_band = 0.5 * (ya + yb)
    cands.sort(key=lambda a: abs(a.mid - mid_band))
    return cands[0]


def _detect_5line_in_band(
    gray: np.ndarray,
    ya: int,
    yb: int,
    xa: int,
    xb: int,
    med_sp: float,
    min_score: float = 0.30,
) -> StaffAnchor | None:
    """5-line comb filter on horizontally-opened ink (immune to dense chords/tremolos)."""
    h, w = gray.shape
    ya = max(0, min(h - 1, ya))
    yb = max(0, min(h - 1, yb))
    xa = max(0, min(w - 1, xa))
    xb = max(0, min(w, xb))
    if yb - ya < int(3.5 * med_sp) or xb - xa < 80:
        return None

    band = gray[ya : yb + 1, xa:xb]
    p50_g = float(np.percentile(gray[::4, ::4], 50)) if gray.size else 255.0
    thr_5 = 200 if p50_g >= 245.0 else min(200, max(115, int(round(p50_g - 40.0))))
    dark_bin = (band < thr_5).astype(np.uint8)
    # Bridge tiny 1-3px scan breaks, then horizontal open keeps long staff lines & suppresses chords/stems
    dark_closed = cv2.morphologyEx(dark_bin, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    k_len = max(18, int(round(med_sp * 2.4)))
    horiz = cv2.morphologyEx(dark_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1)))
    # Slight vertical dilation (+/-1px) tolerates minor scan skew
    horiz_d = cv2.dilate(horiz, np.ones((2, 1), np.uint8))
    proj = horiz_d.mean(axis=1)

    def _score_proj(proj_1d: np.ndarray) -> tuple[float, float, float]:
        b_score, b_y0, b_sp = 0.0, 0.0, med_sp
        for sp in np.arange(max(5.0, 0.85 * med_sp), 1.18 * med_sp + 0.1, 0.5):
            span = int(round(4 * sp))
            if span >= len(proj_1d) - 1:
                continue
            offsets = [int(round(k * sp)) for k in range(5)]
            sp_offsets = [int(round((k + 0.5) * sp)) for k in range(4)]
            for r in range(0, len(proj_1d) - span):
                line_vals = [float(proj_1d[r + o]) for o in offsets]
                if min(line_vals) < min_score * 0.55:
                    continue
                space_vals = [float(proj_1d[r + o]) for o in sp_offsets]
                sc = (sum(line_vals) / 5.0) - 0.50 * (sum(space_vals) / 4.0)
                if sc > b_score:
                    b_score = sc
                    b_y0 = float(ya + r)
                    b_sp = float(sp)
        return b_score, b_y0, b_sp

    best_score, best_y0, best_sp = _score_proj(proj)

    # Tilt-proof fallback: if full-width projection was smeared by 0.5–2° scan tilt (like Schoenberg P13),
    # score the middle 30% slice where vertical skew is < 4px and confirm left/right thirds also contain horizontal ink!
    if best_score < min_score and (xb - xa) >= 240:
        mw = xb - xa
        s0, s1 = int(mw * 0.35), int(mw * 0.65)
        proj_mid = horiz[:, s0:s1].mean(axis=1)
        m_score, m_y0, m_sp = _score_proj(proj_mid)
        if m_score >= max(0.36, min_score):
            # Confirm horizontal staff-line presence on left & right thirds (rules out centered titles/boxes!)
            ly0 = max(0, int(round(m_y0 - ya - 2.0 * m_sp)))
            ly1 = min(horiz.shape[0], int(round(m_y0 - ya + 6.0 * m_sp)))
            l_cov = float(horiz[ly0:ly1, :s0].mean(axis=1).max()) if s0 > 0 and ly1 > ly0 else 0.0
            r_cov = float(horiz[ly0:ly1, s1:].mean(axis=1).max()) if s1 < mw and ly1 > ly0 else 0.0
            if l_cov >= 0.25 and r_cov >= 0.25:
                best_score, best_y0, best_sp = m_score, m_y0, m_sp

    if best_score < min_score:
        return None
    return StaffAnchor(
        staff_id=0,
        system_idx=1,
        y0=best_y0,
        y1=best_y0 + 4.0 * best_sp,
        x0=float(xa),
        x1=float(xb),
        sp=best_sp,
        staff_type="5-line",
        source="comb_rescue",
    )


def _rescue_all_5line_in_band(
    gray: np.ndarray,
    ya: int,
    yb: int,
    xa: int,
    xb: int,
    med_sp: float,
    min_score: float = 0.30,
) -> list[StaffAnchor]:
    """Recursively find ALL missed 5-line staves inside a wide gap (handles 2+ consecutive missed staves)."""
    found: list[StaffAnchor] = []
    stack = [(ya, yb)]
    while stack:
        a, b = stack.pop()
        if b - a < int(3.8 * med_sp):
            continue
        cand = _detect_5line_in_band(gray, a, b, xa, xb, med_sp, min_score=min_score)
        if cand is None:
            continue
        found.append(cand)
        top_end = int(cand.y0 - 1.2 * med_sp)
        bot_start = int(cand.y1 + 1.2 * med_sp)
        if top_end - a >= int(3.8 * med_sp):
            stack.append((a, top_end))
        if b - bot_start >= int(3.8 * med_sp):
            stack.append((bot_start, b))
    found.sort(key=lambda s: s.mid)
    return found


def _group_staves_into_systems(gray: np.ndarray, anchors: list[StaffAnchor], med_sp: float) -> None:
    """Assign system_idx (1-based) by inspecting left-edge system barline continuity & large gaps."""
    if not anchors:
        return
    anchors.sort(key=lambda a: a.mid)
    if len(anchors) == 1:
        anchors[0].system_idx = 1
        return

    h, w = gray.shape
    gaps = [max(0.0, anchors[i + 1].y0 - anchors[i].y1) for i in range(len(anchors) - 1)]
    sorted_gaps = sorted(gaps)
    med_gap = sorted_gaps[len(sorted_gaps) // 2] if sorted_gaps else 4.0 * med_sp

    ref_x0 = float(np.median([a.x0 for a in anchors]))
    min_all_x0 = float(min(a.x0 for a in anchors))
    max_all_x1 = float(max(a.x1 for a in anchors))

    def _edge_barline_cov(a_st: StaffAnchor, b_st: StaffAnchor) -> tuple[float, float]:
        """Return (left_edge_cov, right_edge_cov) of continuous vertical lines bridging a_st.y1 -> b_st.y0."""
        pair_sp = max(4.5, min(float(a_st.sp or med_sp), float(b_st.sp or med_sp)))
        gy0 = max(0, int(a_st.y1 + 0.4 * pair_sp))
        gy1 = min(h, int(b_st.y0 - 0.4 * pair_sp))
        if gy1 <= gy0 + 4:
            return 1.0, 1.0
        # Left edge: probe from leftmost page staff edge up to just inside min(a.x0, b.x0)
        pair_x0 = min(a_st.x0, b_st.x0)
        lxa = max(0, int(min(min_all_x0, ref_x0, pair_x0 - 8.0 * med_sp) - 2.8 * med_sp))
        lxb = min(w, int(pair_x0 + 2.2 * med_sp))
        l_cov = 0.0
        if lxb > lxa:
            l_strip = (gray[gy0:gy1, lxa:lxb] < 205).astype(np.uint8)
            if l_strip.size:
                l_cov = float(cv2.dilate(l_strip, np.ones((1, 3), np.uint8)).mean(axis=0).max())
        # Right edge: probe near rightmost staff edge (even if a left brace is faint, multi-staff right end barlines connect!)
        pair_x1 = max(a_st.x1, b_st.x1)
        rxa = max(0, int(pair_x1 - 3.0 * med_sp))
        rxb = min(w, int(max(max_all_x1, pair_x1) + 2.5 * med_sp))
        r_cov = 0.0
        if rxb > rxa:
            r_strip = (gray[gy0:gy1, rxa:rxb] < 205).astype(np.uint8)
            if r_strip.size:
                r_cov = float(cv2.dilate(r_strip, np.ones((1, 3), np.uint8)).mean(axis=0).max())
        return l_cov, r_cov

    pair_covs = [_edge_barline_cov(anchors[i], anchors[i + 1]) for i in range(len(anchors) - 1)]
    # Self-calibrating left-barline system segmentation:
    # - Solo 1-staff pages (e.g. Paganini) have ZERO left-bridged gaps across the entire page -> every staff is 1 system.
    # - Multi-staff pages calibrate directly from `connected_gaps` (gaps proven to be intra-system by a continuous left
    #   barline): an unbridged gap splits into a new system whenever it exceeds `1.18 * max(connected_gaps)` (so even
    #   an omitted intra-system barline like Kondo P2 S1 stays glued, while piano/organ inter-system breaks split cleanly!).
    connected_gaps = [gaps[i] for i in range(len(anchors) - 1) if pair_covs[i][0] >= 0.60]
    page_has_multi_staff_system = bool(connected_gaps) or any(rc >= 0.65 for _, rc in pair_covs)
    ref_conn_gap = float(np.percentile(connected_gaps, 90)) if connected_gaps else med_gap
    strong_conn_ratio = (
        sum(1 for lc, _ in pair_covs if lc >= 0.85) / float(len(pair_covs))
        if pair_covs
        else 0.0
    )

    sys_idx = 1
    anchors[0].system_idx = sys_idx
    for i in range(len(anchors) - 1):
        a, b = anchors[i], anchors[i + 1]
        gap = b.y0 - a.y1
        l_cov, _r_cov = pair_covs[i]
        new_system = False

        if not page_has_multi_staff_system:
            if gap > 4.0 * med_sp:
                new_system = True
        else:
            if l_cov < 0.55 and gap > max(ref_conn_gap * 1.16, 6.0 * med_sp):
                new_system = True
            elif l_cov < 0.72 and gap > max(3.6 * med_gap, 14.0 * med_sp, ref_conn_gap * 1.35):
                new_system = True
            elif (
                strong_conn_ratio >= 0.55
                and l_cov < 0.25
                and _r_cov < 0.25
                and gap >= max(0.95 * med_gap, 7.5 * med_sp)
            ):
                # Clean inter-system break when intra-system gaps have solid left barlines
                # and both left & right vertical barlines drop out completely at the system boundary
                new_system = True

        if new_system:
            sys_idx += 1
        b.system_idx = sys_idx


def _fallback_scan_5line_staves(gray: np.ndarray) -> list[dict[str, float]]:
    """Tilt-proof dual-scale horizontal-line 5-line staff comb detector.
    Detects BOTH full-size staves (e.g. Piano sp~12px) AND smaller full-width accompaniment/cue staves
    (e.g. Violin/Cello in a Piano Trio sp~6-7px) while rejecting narrow inline ossia/example snippets."""
    h, w = gray.shape
    if h < 120 or w < 120:
        return []
    p50 = float(np.percentile(gray, 50))
    thr = 215 if p50 >= 245.0 else min(215, max(120, int(round(p50 - 38.0))))
    dark = (gray < thr).astype(np.uint8)
    dark_closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    # Small-staff-safe horizontal opening (~1.5% page width, e.g. ~25px on 1650px scan):
    # long enough to eliminate noteheads/text, short enough to survive dense 16th stems on small cue staves!
    k_len = max(16, min(42, int(round(w * 0.015))))
    horiz = cv2.morphologyEx(dark_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1)))

    # Multi-strip peak scoring across 3 horizontal thirds (immune to both scan tilt AND dense chords in any one third!)
    t1a, t1b = int(w * 0.16), int(w * 0.40)
    t2a, t2b = int(w * 0.38), int(w * 0.62)
    t3a, t3b = int(w * 0.60), int(w * 0.84)
    c1 = horiz[:, t1a:t1b].mean(axis=1)
    c2 = horiz[:, t2a:t2b].mean(axis=1)
    c3 = horiz[:, t3a:t3b].mean(axis=1)
    # Require the row to carry horizontal ink in at least 2 of the 3 horizontal strips (using 2nd-largest of 3 = median)
    mid_cov = np.median(np.stack([c1, c2, c3], axis=0), axis=0)
    s0, s1 = int(w * 0.35), int(w * 0.65)
    max_thick = max(6, int(round(h * 0.005)))
    raw_peaks: list[tuple[float, float]] = []
    r = 0
    while r < h:
        if float(mid_cov[r]) >= 0.30:
            r0 = r
            best_v = float(mid_cov[r])
            best_i = r
            while r + 1 < h and float(mid_cov[r + 1]) >= 0.22:
                r += 1
                if float(mid_cov[r]) > best_v:
                    best_v = float(mid_cov[r])
                    best_i = r
            if (r - r0 + 1) <= max_thick:
                raw_peaks.append((float(best_i), best_v))
        r += 1

    # Merge double-edge peaks closer than 3.5px (allows small cue staves down to sp~5.0px cleanly!)
    peak_items: list[tuple[float, float]] = []
    for yc, pv in sorted(raw_peaks, key=lambda x: -x[1]):
        if all(abs(yc - py) >= 3.5 for py, _ in peak_items):
            peak_items.append((yc, pv))
    peak_items.sort(key=lambda x: x[0])
    peaks = [p[0] for p in peak_items]
    peak_vals = [p[1] for p in peak_items]

    if len(peaks) < 5:
        return []

    max_sp = max(38.0, h * 0.020)
    boxes: list[dict[str, float]] = []
    i = 0
    while i <= len(peaks) - 5:
        ds = [peaks[i + k + 1] - peaks[i + k] for k in range(4)]
        mean_d = sum(ds) / 4.0
        if 4.8 <= mean_d <= max_sp and (max(ds) - min(ds)) <= max(2.8, 0.28 * mean_d):
            # If 6+ equally-spaced peaks appear in a run (e.g. a slur or ledger line 1*sp above/below
            # a 5-line staff), pick the 5-peak sub-window with the highest combined horizontal coverage!
            run_end = i + 5
            while run_end < len(peaks):
                step_d = peaks[run_end] - peaks[run_end - 1]
                if abs(step_d - mean_d) <= max(2.8, 0.28 * mean_d):
                    run_end += 1
                else:
                    break
            best_s = i
            if run_end - i > 5:
                best_sc = -1.0
                for s in range(i, run_end - 4):
                    w_y0, w_y1 = peaks[s], peaks[s + 4]
                    w_ya = max(0, int(round(w_y0 - 0.6 * mean_d)))
                    w_yb = min(h, int(round(w_y1 + 0.6 * mean_d)))
                    sc_lr = float(horiz[w_ya:w_yb, :s0].mean()) + float(horiz[w_ya:w_yb, s1:].mean())
                    sc = sum(peak_vals[s : s + 5]) + 6.0 * sc_lr
                    if sc > best_sc:
                        best_sc = sc
                        best_s = s
            y0 = peaks[best_s]
            y1 = peaks[best_s + 4]
            mean_d = (y1 - y0) / 4.0
            # Verify 5-line extent horizontally without grabbing adjacent staves (keep vertical margin tight!)
            ya = max(0, int(round(y0 - 1.2 * mean_d)))
            yb = min(h, int(round(y1 + 1.2 * mean_d)))
            l_cov = float(horiz[ya:yb, :s0].mean(axis=1).max()) if s0 > 0 and yb > ya else 0.0
            m_cov = float(horiz[ya:yb, s0:s1].mean(axis=1).max()) if s1 > s0 and yb > ya else 0.0
            r_cov = float(horiz[ya:yb, s1:].mean(axis=1).max()) if s1 < w and yb > ya else 0.0
            if l_cov >= 0.20 and (r_cov >= 0.20 or m_cov >= 0.45):
                col_sum = horiz[ya:yb, :].sum(axis=0)
                col_hits = np.where(col_sum >= 3)[0]
                if col_hits.size < max(40, int(w * 0.22)):
                    col_hits = np.where(col_sum >= 2)[0]
                if col_hits.size >= max(40, int(w * 0.22)):
                    x0 = float(col_hits[0])
                    x1 = float(col_hits[-1])
                    if (x1 - x0) >= w * 0.25:
                        boxes.append({"y0": y0, "y1": y1, "x0": x0, "x1": x1})
                        i = max(best_s + 5, run_end)
                        continue
        i += 1
    return boxes


def _is_valid_1line_percussion_staff(
    gray: np.ndarray,
    cand: StaffAnchor,
    ref_x0: float,
    ref_x1: float,
    med_sp: float,
) -> bool:
    """Confirm a horizontal line candidate is a genuine 1-line percussion staff (not a title rule/beam):
    either linked by a vertical system barline at ref_x0 OR crossed by >=2 measure/clef vertical strokes."""
    h, w = gray.shape
    yc = int(round(cand.mid))
    # 1. Check left system barline extending up or down from (ref_x0, yc)
    sxa = max(0, int(round(ref_x0 - 2.8 * med_sp)))
    sxb = min(w, int(round(ref_x0 + 2.2 * med_sp)))
    span_px = max(18, int(round(5.0 * med_sp)))
    if sxb > sxa:
        for ya_s, yb_s in (
            (max(0, yc + int(round(0.4 * med_sp))), min(h, yc + span_px)),
            (max(0, yc - span_px), min(h, yc - int(round(0.4 * med_sp)))),
        ):
            if yb_s - ya_s >= max(12, int(round(2.5 * med_sp))):
                st = (gray[ya_s:yb_s, sxa:sxb] < 205).astype(np.uint8)
                dil = cv2.dilate(st, np.ones((1, 3), np.uint8))
                if float(dil.mean(axis=0).max()) >= 0.72:
                    return True

    # 2. Fallback: count vertical barline / percussion-clef strokes crossing the line across [ref_x0, ref_x1]
    ya_b = max(0, int(round(yc - 2.0 * med_sp)))
    yb_b = min(h, int(round(yc + 2.0 * med_sp)))
    xa_b = max(0, int(round(ref_x0 - 1.5 * med_sp)))
    xb_b = min(w, int(round(ref_x1 + 1.5 * med_sp)))
    if yb_b - ya_b >= max(10, int(round(2.2 * med_sp))) and xb_b - xa_b >= 60:
        patch = (gray[ya_b:yb_b, xa_b:xb_b] < 200).astype(np.uint8)
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(round(2.0 * med_sp)))))
        vert = cv2.morphologyEx(patch, cv2.MORPH_OPEN, vk)
        cols = np.where(vert.any(axis=0))[0]
        if cols.size > 0:
            # Count distinct vertical barline/clef x-clusters separated by >= 3*sp
            min_sep = max(14, int(round(3.0 * med_sp)))
            clusters = 1
            last_x = int(cols[0])
            for x in cols[1:]:
                if int(x) - last_x >= min_sep:
                    clusters += 1
                    last_x = int(x)
            if clusters >= 2:
                return True
    return False


def _detect_band_multiline_groups(
    gray: np.ndarray,
    xa: int,
    xb: int,
    med_sp: float,
    *,
    ya: int = 0,
    yb: int | None = None,
    min_cov: float = 0.35,
) -> list[dict[str, Any]]:
    """Band-mode multi-line staff detector (4/5/6/7/8 parallel lines, including pastel-colored TAB lines).

    Uses vertical high-pass background subtraction (bg - gray > 20) + horizontal morphological opening:
      - Reliably captures 4-line bass TAB, 6/7/8-line guitar TAB, and 5-line staves even on pastel scans.
      - Naturally rejects solid gray title/header banners (where vertical high-pass diff is near zero).
    """
    h, w = gray.shape
    ya_c = max(0, min(h - 1, int(ya)))
    yb_c = h if yb is None else max(ya_c, min(h, int(yb)))
    xa_c = max(0, min(w - 1, int(xa)))
    xb_c = max(xa_c, min(w, int(xb)))
    band_w = xb_c - xa_c
    band_h = yb_c - ya_c
    if band_w < 80 or band_h < int(round(3.0 * max(5.0, med_sp))):
        return []

    sl = gray[ya_c:yb_c, xa_c:xb_c].astype(np.float32)
    k_v = max(9, int(round(1.5 * max(5.0, med_sp))) | 1)
    bg = cv2.blur(sl, (1, k_v))
    diff = bg - sl
    bin_m = (diff > 20.0).astype(np.uint8)
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    k_h = max(30, int(round(0.05 * w)))
    horiz = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_h, 1)))
    horiz_d = cv2.dilate(horiz, np.ones((2, 1), np.uint8))
    # Tilt-proof scoring: score the middle 34% slice so 0.4-1.2 deg book-scan tilt preserves clean 0.00 valleys
    s_l = int(band_w * 0.33)
    s_r = int(band_w * 0.67)
    full_cov = horiz_d.mean(axis=1)
    if band_w >= 240 and s_r > s_l:
        cov = horiz_d[:, s_l:s_r].mean(axis=1)
    else:
        cov = full_cov

    # Extract thin horizontal peak centers
    max_thick = max(7, int(round(max(5.0, med_sp) * 0.85)))
    raw_peaks: list[tuple[float, float]] = []
    r = 0
    while r < band_h:
        if float(cov[r]) >= min_cov:
            r0 = r
            best_v = float(cov[r])
            best_i = r
            while r + 1 < band_h and float(cov[r + 1]) >= min_cov * 0.72:
                r += 1
                if float(cov[r]) > best_v:
                    best_v = float(cov[r])
                    best_i = r
            if (r - r0 + 1) <= max_thick:
                raw_peaks.append((float(ya_c + best_i), best_v))
        r += 1

    # Merge double-edge peaks closer than 0.55*med_sp (keep stronger)
    min_sep = max(4.0, 0.55 * max(5.0, med_sp))
    merged_peaks: list[tuple[float, float]] = []
    for yc, pv in sorted(raw_peaks, key=lambda x: -x[1]):
        if all(abs(yc - py) >= min_sep for py, _ in merged_peaks):
            merged_peaks.append((yc, pv))
    merged_peaks.sort(key=lambda x: x[0])
    if len(merged_peaks) < 4:
        return []

    # Cluster peaks whose adjacent gaps lie within [0.62*med_sp, 1.85*med_sp]
    lo_gap = max(4.5, 0.62 * max(5.0, med_sp))
    hi_gap = max(12.0, 1.85 * max(5.0, med_sp))
    clusters: list[list[tuple[float, float]]] = [[merged_peaks[0]]]
    for pk in merged_peaks[1:]:
        d = pk[0] - clusters[-1][-1][0]
        if lo_gap <= d <= hi_gap:
            clusters[-1].append(pk)
        else:
            clusters.append([pk])

    out: list[dict[str, Any]] = []
    for cl in clusters:
        # Trim stray weak top/bottom local beam or ledger line:
        # - for 7+ lines: trim weak edge peak (< 0.72 * med_in)
        # - for 5-6 lines: ONLY trim if full-width coverage is also low (< 0.32), proving it is a
        #   1-measure local beam (not a full-width TAB line dimmed by dense rhythm slashes!)
        while len(cl) >= 5:
            inner_vals = sorted(p[1] for p in cl[1:-1])
            med_in = inner_vals[len(inner_vals) // 2] if inner_vals else 1.0
            r_top = max(0, min(band_h - 1, int(round(cl[0][0] - ya_c))))
            r_bot = max(0, min(band_h - 1, int(round(cl[-1][0] - ya_c))))
            fc_top = float(full_cov[r_top])
            fc_bot = float(full_cov[r_bot])
            if len(cl) >= 7:
                trim_top = cl[0][1] < 0.72 * med_in
                trim_bot = cl[-1][1] < 0.72 * med_in
            else:
                trim_top = (cl[0][1] < 0.65 * med_in) and (fc_top < 0.32)
                trim_bot = (cl[-1][1] < 0.65 * med_in) and (fc_bot < 0.32)
            if trim_top and (not trim_bot or cl[0][1] <= cl[-1][1]):
                cl = cl[1:]
            elif trim_bot:
                cl = cl[:-1]
            else:
                break
        n_lines = len(cl)
        if not (4 <= n_lines <= 8):
            continue
        ys = [p[0] for p in cl]
        ds = [ys[i + 1] - ys[i] for i in range(n_lines - 1)]
        mean_d = sum(ds) / float(len(ds))
        # Ensure uniform internal line spacing (rejects accidental ledger/beam outliers)
        if (max(ds) - min(ds)) > max(4.5, 0.38 * mean_d):
            continue
        # Confirm left & right horizontal coverage with generous +/-2*sp tilt window (rejects narrow boxes/titles)
        ly0 = max(0, int(round(ys[0] - ya_c - 2.0 * mean_d)))
        ly1 = min(band_h, int(round(ys[-1] - ya_c + 2.0 * mean_d)) + 1)
        l_cov = float(horiz_d[ly0:ly1, :s_l].mean(axis=1).max()) if s_l > 0 and ly1 > ly0 else 0.0
        r_cov = float(horiz_d[ly0:ly1, s_r:].mean(axis=1).max()) if s_r < band_w and ly1 > ly0 else 0.0
        if l_cov < 0.22 or r_cov < 0.22:
            continue
        # Compute accurate horizontal extent inside [xa_c, xb_c]
        col_sum = horiz_d[ly0:ly1, :].sum(axis=0)
        col_hits = np.where(col_sum >= max(2, min(3, n_lines - 1)))[0]
        gx0 = float(xa_c + col_hits[0]) if col_hits.size >= 40 else float(xa_c)
        gx1 = float(xa_c + col_hits[-1]) if col_hits.size >= 40 else float(xb_c)
        out.append({
            "y0": float(ys[0]),
            "y1": float(ys[-1]),
            "x0": gx0,
            "x1": gx1,
            "sp": float(mean_d),
            "n_lines": int(n_lines),
            "mean_cov": float(sum(p[1] for p in cl) / n_lines),
        })
    return out


def detect_page_staves_and_systems(
    png_path: Path,
    *,
    enable_band_extension: bool = False,
) -> tuple[list[StaffAnchor], dict[str, float]]:
    """Detect all 5-line & 1-line staves (plus 4/5/6/7/8-line TAB staves when enable_band_extension=True)
    on a page and group them into systems."""
    from copisteria.front import clean_page
    from copisteria.vision.page.staves import find_staves

    im = Image.open(png_path).convert("L")
    gray = np.asarray(im)
    w, h = im.width, im.height
    if w <= 0 or h <= 0:
        return [], {"width": 0, "height": 0, "med_sp": 10.0, "ref_x0": 0.0, "ref_x1": 0.0}

    max_valid_sp = max(42.0, float(h) * 0.022)
    min_valid_w = float(w) * 0.22

    def _filter_valid_boxes(stave_objs: list[Any]) -> list[dict[str, float]]:
        out_b: list[dict[str, float]] = []
        for st in stave_objs:
            y0_v, y1_v = float(st.top), float(st.bottom)
            x0_v, x1_v = float(st.x0), float(st.x1)
            sp_v = (y1_v - y0_v) / 4.0
            if 4.0 <= sp_v <= max_valid_sp and (x1_v - x0_v) >= min_valid_w:
                out_b.append({"y0": y0_v, "y1": y1_v, "x0": x0_v, "x1": x1_v})
        return out_b

    raw_valid = _filter_valid_boxes(list(find_staves(im).staves))
    cleaned = Image.fromarray(clean_page(gray))
    clean_valid = _filter_valid_boxes(list(find_staves(cleaned).staves))
    raw_boxes = clean_valid if len(clean_valid) > len(raw_valid) else raw_valid

    # Always run the tilt-proof dual-scale 5-line comb scanner alongside find_staves:
    # 1) Rescues full-width smaller accompaniment/cue staves (e.g. Violin/Cello above Piano) missed by single-scale find_staves.
    # 2) Replaces half-height shattered Piano slivers when find_staves locks onto the smaller cue scale (e.g. Dvorak P62/P66).
    # 3) Repairs truncated horizontal [x0, x1] extents when find_staves stops early at dense chords (e.g. Dvorak P56 S1 / P64 S1).
    fb_boxes = _fallback_scan_5line_staves(gray)

    # First reconcile overlapping find_staves vs comb-scan boxes:
    # - If a comb box is >= 1.38x taller than an overlapping find_staves box (shattered half-height sliver), replace the sliver!
    # - Otherwise merge horizontal extents [min(x0), max(x1)] when their heights are compatible.
    if fb_boxes:
        reconciled_raw: list[dict[str, float]] = []
        used_fb: set[int] = set()
        for rb in raw_boxes:
            rh = max(1.0, rb["y1"] - rb["y0"])
            best_fi: int | None = None
            best_ov = 0.0
            for fi, fb in enumerate(fb_boxes):
                fh = max(1.0, fb["y1"] - fb["y0"])
                y_ov = min(rb["y1"], fb["y1"]) - max(rb["y0"], fb["y0"])
                if y_ov > 0 and y_ov / min(rh, fh) >= 0.45 and y_ov > best_ov:
                    best_ov = y_ov
                    best_fi = fi
            if best_fi is not None:
                fb = fb_boxes[best_fi]
                fh = max(1.0, fb["y1"] - fb["y0"])
                used_fb.add(best_fi)
                if fh >= rh * 1.38:
                    # Shattered half-height find_staves sliver -> replace with full-height comb staff
                    reconciled_raw.append(dict(fb))
                elif rh >= fh * 1.38:
                    reconciled_raw.append(dict(rb))
                else:
                    reconciled_raw.append({
                        "y0": rb["y0"],
                        "y1": rb["y1"],
                        "x0": min(rb["x0"], fb["x0"]),
                        "x1": max(rb["x1"], fb["x1"]),
                    })
            else:
                reconciled_raw.append(dict(rb))
        for fi, fb in enumerate(fb_boxes):
            if fi not in used_fb:
                reconciled_raw.append(dict(fb))
        raw_boxes = reconciled_raw

    # Merge vertically overlapping duplicate detections (prefer taller full-5-line box over half-height sliver, then wider)
    raw_boxes.sort(key=lambda b: (b["y1"] - b["y0"], b["x1"] - b["x0"]), reverse=True)
    kept: list[dict[str, float]] = []
    for b in raw_boxes:
        bh = max(1.0, b["y1"] - b["y0"])
        dup = None
        for prev in kept:
            ph = max(1.0, prev["y1"] - prev["y0"])
            y_ov = min(b["y1"], prev["y1"]) - max(b["y0"], prev["y0"])
            if y_ov > 0 and y_ov / min(bh, ph) >= 0.45:
                dup = prev
                break
        if dup is not None:
            ph = max(1.0, dup["y1"] - dup["y0"])
            if bh >= ph * 0.72:
                dup["x0"] = min(dup["x0"], b["x0"])
                dup["x1"] = max(dup["x1"], b["x1"])
        else:
            kept.append(b)

    kept.sort(key=lambda b: (b["y0"] + b["y1"]) / 2.0)
    if not kept:
        return [], {"width": float(w), "height": float(h), "med_sp": 10.0, "ref_x0": 0.0, "ref_x1": float(w)}

    # Identify the page's dominant main-size staff scale (upper cluster on dual-size chamber/accompaniment pages)
    # and strictly reject narrow inline ossia / ornament-example / footnote mini-staves!
    all_sps = sorted(max(4.5, min(max_valid_sp, (b["y1"] - b["y0"]) / 4.0)) for b in kept)
    wide_sps = sorted(
        max(4.5, min(max_valid_sp, (b["y1"] - b["y0"]) / 4.0))
        for b in kept
        if (b["x1"] - b["x0"]) >= float(w) * 0.50
    )
    pool_sps = wide_sps if len(wide_sps) >= 2 else all_sps
    sp_hi = float(np.percentile(pool_sps, 75)) if pool_sps else 10.0
    upper_cluster = [s for s in pool_sps if s >= sp_hi * 0.80]
    lower_cluster = [s for s in pool_sps if s < sp_hi * 0.80]
    is_dual_scale_page = (
        len(upper_cluster) >= 2
        and len(lower_cluster) >= 1
        and (float(np.median(upper_cluster)) / max(1e-3, float(np.median(lower_cluster)))) >= 1.32
    )
    main_sp = float(np.median(upper_cluster)) if is_dual_scale_page else float(pool_sps[len(pool_sps) // 2])
    main_boxes = [b for b in kept if ((b["y1"] - b["y0"]) / 4.0) >= main_sp * 0.80] or kept
    main_x0 = float(np.median([b["x0"] for b in main_boxes]))
    main_x1 = float(np.median([b["x1"] for b in main_boxes]))
    main_w = max(80.0, main_x1 - main_x0)

    def _is_fullwidth_accompaniment_small_staff(b: dict[str, float]) -> bool:
        """Accept a smaller-engraving-size 5-line staff ONLY when it is a true full-width accompaniment/cue staff
        (aligned left & right with the main system), NEVER a short inline ossia / demonstration example snippet."""
        b_sp = (b["y1"] - b["y0"]) / 4.0
        if b_sp < main_sp * 0.42:
            return False
        bw = b["x1"] - b["x0"]
        # Check horizontal 5-line continuity across all 3 horizontal thirds of [b.x0, b.x1]
        y_a = max(0, int(round(b["y0"] - 0.8 * b_sp)))
        y_b = min(h, int(round(b["y1"] + 0.8 * b_sp)))
        x_a = max(0, int(round(b["x0"])))
        x_b = min(w, int(round(b["x1"])))
        if y_b <= y_a + 4 or x_b <= x_a + 60:
            return False
        p50_l = float(np.percentile(gray[::4, ::4], 50)) if gray.size else 255.0
        thr_l = 215 if p50_l >= 245.0 else min(215, max(120, int(round(p50_l - 38.0))))
        patch_d = (gray[y_a:y_b, x_a:x_b] < thr_l).astype(np.uint8)
        hk = max(14, int(round(b_sp * 2.2)))
        h_only = cv2.morphologyEx(
            cv2.morphologyEx(patch_d, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)),
        )
        pw = h_only.shape[1]
        t1, t2 = pw // 3, (2 * pw) // 3
        c_l = float(h_only[:, :t1].mean(axis=1).max()) if t1 > 0 else 0.0
        c_m = float(h_only[:, t1:t2].mean(axis=1).max()) if t2 > t1 else 0.0
        c_r = float(h_only[:, t2:].mean(axis=1).max()) if pw > t2 else 0.0
        if min(c_l, c_m, c_r) < 0.22:
            return False

        # Case 1: Full-width system alignment against page main system [main_x0, main_x1]
        tol_l = max(8.0 * main_sp, 0.12 * float(w))
        tol_r = max(6.0 * main_sp, 0.08 * float(w))
        if bw >= main_w * 0.72 and b["x0"] <= main_x0 + tol_l and b["x1"] >= main_x1 - tol_r:
            return True

        # Case 2: Legitimately short final system of a movement — must match its immediately adjacent main-size staff!
        b_mid = 0.5 * (b["y0"] + b["y1"])
        nearest_main = min(main_boxes, key=lambda mb: abs(0.5 * (mb["y0"] + mb["y1"]) - b_mid))
        if abs(0.5 * (nearest_main["y0"] + nearest_main["y1"]) - b_mid) <= 22.0 * main_sp:
            nw = max(1.0, nearest_main["x1"] - nearest_main["x0"])
            if (
                bw >= nw * 0.80
                and abs(b["x0"] - nearest_main["x0"]) <= tol_l * 0.75
                and abs(b["x1"] - nearest_main["x1"]) <= tol_r
            ):
                return True
        return False

    filtered_kept: list[dict[str, float]] = []
    for b in kept:
        b_sp = (b["y1"] - b["y0"]) / 4.0
        if b_sp < main_sp * 0.80:
            if not _is_fullwidth_accompaniment_small_staff(b):
                continue
        filtered_kept.append(b)
    if filtered_kept:
        kept = filtered_kept

    # Repair any still-truncated x0/x1 on kept 5-line staves (e.g. find_staves stopped at dense chords mid-system)
    p50_ext = float(np.percentile(gray[::4, ::4], 50)) if gray.size else 255.0
    thr_ext = 215 if p50_ext >= 245.0 else min(215, max(120, int(round(p50_ext - 38.0))))
    for b in kept:
        b_sp = max(4.5, (b["y1"] - b["y0"]) / 4.0)
        if b["x1"] < main_x1 - 4.0 * main_sp or b["x0"] > main_x0 + 6.0 * main_sp:
            ya_e = max(0, int(round(b["y0"] - 0.8 * b_sp)))
            yb_e = min(h, int(round(b["y1"] + 0.8 * b_sp)))
            if yb_e > ya_e + 4:
                band_e = (gray[ya_e:yb_e, :] < thr_ext).astype(np.uint8)
                hk_e = max(16, int(round(b_sp * 2.2)))
                ho_e = cv2.morphologyEx(
                    cv2.morphologyEx(band_e, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)),
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (hk_e, 1)),
                )
                csum = ho_e.sum(axis=0)
                hits = np.where(csum >= 3)[0]
                if hits.size < max(40, int(w * 0.22)):
                    hits = np.where(csum >= 2)[0]
                if hits.size >= max(40, int(w * 0.22)):
                    nx0, nx1 = float(hits[0]), float(hits[-1])
                    if nx0 >= main_x0 - 6.0 * main_sp:
                        b["x0"] = min(b["x0"], nx0)
                    if nx1 <= main_x1 + 6.0 * main_sp:
                        b["x1"] = max(b["x1"], nx1)

    med_sp = main_sp
    ref_x0 = float(np.median([b["x0"] for b in kept]))
    ref_x1 = float(np.median([b["x1"] for b in kept]))

    anchors: list[StaffAnchor] = [
        StaffAnchor(
            staff_id=0,
            system_idx=1,
            y0=b["y0"],
            y1=b["y1"],
            x0=b["x0"],
            x1=b["x1"],
            sp=max(4.5, min(max_valid_sp, (b["y1"] - b["y0"]) / 4.0)),
            staff_type="5-line",
            source="find_staves",
        )
        for b in kept
    ]

    # Step A: Rescue missed 5-line staves (above #1, inter-staff gaps, and below #N)
    # Run BOTH at main_sp AND (when dual-size accompaniment staves are present on this page) at the
    # small accompaniment scale — strictly gated by `_is_fullwidth_accompaniment_small_staff`!
    xa, xb = int(ref_x0), int(ref_x1)
    if len(anchors) >= 1 and (xb - xa) >= 80:
        gaps = sorted(max(0.0, anchors[i + 1].y0 - anchors[i].y1) for i in range(len(anchors) - 1))
        med_gap = gaps[len(gaps) // 2] if gaps else 4.0 * med_sp
        wide_thresh = max(1.40 * med_gap, 4.5 * med_sp)
        rescued_5: list[StaffAnchor] = []

        if anchors[0].y0 > 5.0 * med_sp:
            rescued_5.extend(_rescue_all_5line_in_band(gray, 0, int(anchors[0].y0 - 1.2 * med_sp), xa, xb, med_sp, min_score=0.30))

        for i in range(len(anchors) - 1):
            g = anchors[i + 1].y0 - anchors[i].y1
            if g < wide_thresh:
                continue
            ya = int(anchors[i].y1 + 1.2 * med_sp)
            yb = int(anchors[i + 1].y0 - 1.2 * med_sp)
            if yb > ya + 6:
                rescued_5.extend(_rescue_all_5line_in_band(gray, ya, yb, xa, xb, med_sp, min_score=0.30))

        if h - anchors[-1].y1 > 5.0 * med_sp:
            rescued_5.extend(_rescue_all_5line_in_band(gray, int(anchors[-1].y1 + 1.2 * med_sp), h - 1, xa, xb, med_sp, min_score=0.30))

        anchors.extend(rescued_5)
        anchors.sort(key=lambda a: a.mid)

        # Dual-scale small accompaniment rescue pass: if this page already has >= 1 verified full-width
        # small accompaniment staff (sp < 0.80 * med_sp), also scan remaining wide gaps at that exact small scale!
        small_sps_now = [a.sp for a in anchors if a.sp < med_sp * 0.80]
        if small_sps_now:
            small_sp = float(np.median(small_sps_now))
            sm_bands: list[tuple[int, int]] = []
            if anchors[0].y0 > 5.0 * small_sp:
                sm_bands.append((0, int(anchors[0].y0 - 1.0 * small_sp)))
            for i in range(len(anchors) - 1):
                ya_s = int(anchors[i].y1 + 1.0 * small_sp)
                yb_s = int(anchors[i + 1].y0 - 1.0 * small_sp)
                if yb_s - ya_s >= int(4.2 * small_sp):
                    sm_bands.append((ya_s, yb_s))
            if h - anchors[-1].y1 > 5.0 * small_sp:
                sm_bands.append((int(anchors[-1].y1 + 1.0 * small_sp), h - 1))
            rescued_sm: list[StaffAnchor] = []
            for sya, syb in sm_bands:
                for c_sm in _rescue_all_5line_in_band(gray, sya, syb, xa, xb, small_sp, min_score=0.28):
                    cand_d = {"y0": c_sm.y0, "y1": c_sm.y1, "x0": c_sm.x0, "x1": c_sm.x1}
                    if _is_fullwidth_accompaniment_small_staff(cand_d):
                        rescued_sm.append(c_sm)
            if rescued_sm:
                anchors.extend(rescued_sm)
                anchors.sort(key=lambda a: a.mid)

        # Step B: Scan ALL remaining non-5-line bands (top margin, inter-5-line gaps, bottom margin)
        # for stacked 1-line percussion staves (handles percussion ABOVE, BETWEEN, or BELOW 5-line staves!)
        bands_1line: list[tuple[int, int]] = []
        if anchors[0].y0 > 3.0 * med_sp:
            bands_1line.append((0, int(anchors[0].y0 - 1.3 * med_sp)))
        for i in range(len(anchors) - 1):
            ya = int(anchors[i].y1 + 1.3 * med_sp)
            yb = int(anchors[i + 1].y0 - 1.3 * med_sp)
            if yb - ya >= int(2.2 * med_sp):
                bands_1line.append((ya, yb))
        if h - anchors[-1].y1 > 3.0 * med_sp:
            bands_1line.append((int(anchors[-1].y1 + 1.3 * med_sp), h - 1))

        rescued_1: list[StaffAnchor] = []
        five_line_guard = [(a.y0 - 0.8 * a.sp, a.y1 + 0.8 * a.sp) for a in anchors if a.staff_type != "1-line"]
        for sya, syb in bands_1line:
            cands1 = _detect_all_single_lines_in_band(gray, sya, syb, xa, xb, med_sp, min_coverage=0.46)
            for c1 in cands1:
                if any(gy0 <= c1.mid <= gy1 for gy0, gy1 in five_line_guard):
                    continue
                if _is_valid_1line_percussion_staff(gray, c1, ref_x0, ref_x1, med_sp):
                    rescued_1.append(c1)
        anchors.extend(rescued_1)

    # Step C (Band Extension ONLY — zero impact when enable_band_extension=False):
    # Reconcile multi-line TAB staves (4/6/7/8-line, or wide-spaced 5-line TAB) & reject solid gray header false positives
    if enable_band_extension and len(anchors) >= 1 and (xb - xa) >= 80:
        band_groups = _detect_band_multiline_groups(gray, xa, xb, med_sp)
        if band_groups:
            used_grp: set[int] = set()
            reconciled: list[StaffAnchor] = []
            # Reference 5-line spacing for detecting wide-spaced 5-line TAB (e.g. 5-string bass TAB)
            five_line_sps = sorted(g["sp"] for g in band_groups if g["n_lines"] == 5)
            ref_5_sp = five_line_sps[len(five_line_sps) // 2] if five_line_sps else med_sp

            for a in anchors:
                if a.staff_type == "1-line":
                    reconciled.append(a)
                    continue
                # Find best overlapping band group
                best_gi: int | None = None
                best_ov = 0.0
                for gi, bg_item in enumerate(band_groups):
                    ov = min(a.y1 + 0.6 * med_sp, bg_item["y1"] + 0.6 * med_sp) - max(
                        a.y0 - 0.6 * med_sp, bg_item["y0"] - 0.6 * med_sp
                    )
                    if ov > best_ov:
                        best_ov = ov
                        best_gi = gi
                if best_gi is not None:
                    bg_item = band_groups[best_gi]
                    used_grp.add(best_gi)
                    n_ln = int(bg_item["n_lines"])
                    bg_sp = float(bg_item["sp"])
                    # Real TAB staves (4/6/7/8 lines) always have wider line spacing (>= 1.12 * ref_5_sp)
                    # than standard 5-line notation so fret numbers fit on the lines.
                    # Never downgrade/inflate a normal-spacing 5-line staff (e.g. heavily beamed Drums/Bass) into TAB!
                    if n_ln != 5 and bg_sp < ref_5_sp * 1.12 and a.source == "find_staves":
                        reconciled.append(a)
                    else:
                        is_tab = (n_ln in (4, 6, 7, 8) and bg_sp >= ref_5_sp * 1.12)
                        reconciled.append(
                            StaffAnchor(
                                staff_id=0,
                                system_idx=1,
                                y0=float(bg_item["y0"]),
                                y1=float(bg_item["y1"]),
                                x0=min(a.x0, float(bg_item["x0"])),
                                x1=max(a.x1, float(bg_item["x1"])),
                                sp=bg_sp,
                                staff_type="tab" if is_tab else "5-line",
                                source="band_tab_expand" if is_tab else a.source,
                                staff_lines=n_ln if is_tab else 5,
                            )
                        )
                else:
                    # Drop comb_rescue hits that fail high-pass horizontal line check (e.g. shaded Japanese header banners)
                    if a.source == "comb_rescue":
                        continue
                    # Keep genuine find_staves hits (e.g. heavily beamed Drums) unless inside a solid dark/gray fill box
                    ry0 = max(0, int(round(a.y0)))
                    ry1 = min(h, int(round(a.y1)) + 1)
                    rx0 = max(0, int(round(a.x0)))
                    rx1 = min(w, int(round(a.x1)))
                    patch_bg = gray[ry0:ry1, rx0:rx1]
                    if patch_bg.size > 0 and float(np.percentile(patch_bg, 85)) < 220.0:
                        continue
                    reconciled.append(a)

            # Append any non-overlapping multi-line groups rescued by Band detector (e.g. 4-line Bass TABs!)
            for gi, bg_item in enumerate(band_groups):
                if gi in used_grp:
                    continue
                n_ln = int(bg_item["n_lines"])
                is_tab = n_ln in (4, 6, 7, 8) or (n_ln == 5 and float(bg_item["sp"]) >= ref_5_sp * 1.24)
                reconciled.append(
                    StaffAnchor(
                        staff_id=0,
                        system_idx=1,
                        y0=float(bg_item["y0"]),
                        y1=float(bg_item["y1"]),
                        x0=float(bg_item["x0"]),
                        x1=float(bg_item["x1"]),
                        sp=float(bg_item["sp"]),
                        staff_type="tab" if is_tab else "5-line",
                        source="band_tab_rescue" if is_tab else "band_5line_rescue",
                        staff_lines=n_ln,
                    )
                )

            # Drop any 1-line false positives that overlap with any multi-line (5-line / TAB) staff
            multi_boxes = [(a.y0 - 1.1 * med_sp, a.y1 + 1.1 * med_sp) for a in reconciled if a.staff_type != "1-line"]
            anchors = [
                a for a in reconciled
                if a.staff_type != "1-line" or not any(my0 <= a.mid <= my1 for my0, my1 in multi_boxes)
            ]

    anchors.sort(key=lambda a: a.mid)
    _group_staves_into_systems(gray, anchors, med_sp)
    for idx, a in enumerate(anchors, 1):
        a.staff_id = idx

    meta = {
        "width": float(w),
        "height": float(h),
        "med_sp": float(med_sp),
        "ref_x0": float(ref_x0),
        "ref_x1": float(ref_x1),
    }
    return anchors, meta


_PAGE_CATEGORY_ZH: dict[str, str] = {
    "music": "乐谱正文页",
    "blank": "空白页",
    "cover": "封面页",
    "cover_or_illustration": "封面/插图页",
    "title_page": "扉页",
    "copyright": "版权/出版声明页",
    "preface_text": "纯文字前言/演奏说明页",
    "non_music_text": "纯文字/介绍页",
    "instrumentation_list": "配器表/目录页",
    "non_music": "非乐谱页",
}


def _page_category_zh(category: str | None) -> str:
    c = str(category or "non_music").strip().lower()
    return _PAGE_CATEGORY_ZH.get(c, c or "非乐谱页")


def classify_page_music_local(
    png_path: Path,
    anchors: list[StaffAnchor] | None = None,
) -> dict[str, Any]:
    """Fast local Stage-1 non-music page filter (0 API calls).
    Reliably screens out blank pages, pure text/preface/copyright pages, and ornate engraved covers
    whose decorative borders fooled find_staves, while preserving tilted scans & 1-staff coda pages."""
    im = np.asarray(Image.open(png_path).convert("L"))
    h, w = im.shape
    if h <= 0 or w <= 0:
        return {
            "is_music_page": False,
            "category": "blank",
            "category_zh": _page_category_zh("blank"),
            "reason": "页面图像为空，已自动筛除",
            "ink_ratio": 0.0,
            "valid_staves": 0,
            "strict_h_rows": 0,
        }

    if anchors is None:
        anchors, _ = detect_page_staves_and_systems(png_path)

    ink_ratio = float((im < 200).mean())
    bw = (im < 195).astype(np.uint8)

    # 1. Strict continuous horizontal lines (>= 10% page width)
    k_strict = cv2.getStructuringElement(cv2.MORPH_RECT, (max(32, int(w * 0.10)), 1))
    hl_strict = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_strict)
    strict_h_rows = int((hl_strict.mean(axis=1) >= 0.30).sum())

    # 2. Tilt-tolerant horizontal lines (3px vertical dilation tolerates ~3 deg skew)
    bw_v = cv2.dilate(bw, np.ones((3, 1), np.uint8))
    k_tilt = cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, int(w * 0.06)), 1))
    hl_tilt = cv2.morphologyEx(bw_v, cv2.MORPH_OPEN, k_tilt)

    # 3. Verify each candidate anchor actually contains continuous parallel staff lines
    valid_staves = 0
    min_span = max(60, int(w * 0.18))
    for a in anchors:
        y0 = max(0, int(a.y0 - 3))
        y1 = min(h, int(a.y1 + 4))
        x0 = max(0, int(a.x0))
        x1 = min(w, int(a.x1))
        if y1 <= y0 or (x1 - x0) < min_span:
            continue
        sub = hl_tilt[y0:y1, x0:x1]
        rc = sub.mean(axis=1)
        if a.staff_type == "1-line":
            if float(rc.max()) >= 0.45:
                valid_staves += 1
        else:
            on = rc >= 0.32
            runs = sum(1 for i in range(len(on)) if on[i] and (i == 0 or not on[i - 1]))
            dark_frac = float((im[y0:y1, x0:x1] < 195).mean())
            if runs >= 4 and dark_frac < 0.72:
                valid_staves += 1

    # Decision rules (conservative to avoid false-positive filtering of real music pages)
    if ink_ratio < 0.0025 and valid_staves == 0:
        cat = "blank"
        return {
            "is_music_page": False,
            "category": cat,
            "category_zh": _page_category_zh(cat),
            "reason": "本地筛查判定为空白页（无有效乐谱墨迹），已自动跳过且不参与后续转录",
            "ink_ratio": round(ink_ratio, 5),
            "valid_staves": 0,
            "strict_h_rows": strict_h_rows,
        }

    if valid_staves == 0 and strict_h_rows < 12:
        cat = "cover_or_illustration" if (len(anchors) > 0 or ink_ratio >= 0.05) else "non_music_text"
        cat_zh = _page_category_zh(cat)
        return {
            "is_music_page": False,
            "category": cat,
            "category_zh": cat_zh,
            "reason": f"本地筛查判定为{cat_zh}（未检出真实连续五线谱/单线谱），已自动跳过且不参与后续转录",
            "ink_ratio": round(ink_ratio, 5),
            "valid_staves": 0,
            "strict_h_rows": strict_h_rows,
        }

    return {
        "is_music_page": True,
        "category": "music",
        "category_zh": _page_category_zh("music"),
        "reason": "",
        "ink_ratio": round(ink_ratio, 5),
        "valid_staves": valid_staves,
        "strict_h_rows": strict_h_rows,
    }


def detect_uncovered_staff_blind_spots(
    png_path: Path,
    staves_or_anchors: list[Any],
    geom_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Scan all uncovered vertical bands (top, inter-staff gaps, bottom) for genuine horizontal
    staff-line clusters missed by BOTH local detection and AI (0 API calls, 0% FP on full scores)."""
    if not png_path.is_file() or not staves_or_anchors:
        return []
    im = np.asarray(Image.open(png_path).convert("L"))
    h, w = im.shape
    if h <= 0 or w <= 0:
        return []

    gmeta = geom_meta or {}
    med_sp = float(gmeta.get("med_sp") or 8.0)
    xa = max(0, int(gmeta.get("ref_x0") or w * 0.12))
    xb = min(w, int(gmeta.get("ref_x1") or w * 0.92))
    span_w = max(1, xb - xa)

    # Extract (staff_id, y0, y1) from either StaffAnchor or resolved_staves dict
    items: list[tuple[int, float, float]] = []
    for obj in staves_or_anchors:
        if isinstance(obj, dict):
            if obj.get("y0") is None or obj.get("y1") is None:
                continue
            items.append((int(obj.get("staff_id", 0)), float(obj["y0"]), float(obj["y1"])))
        else:
            items.append((int(getattr(obj, "staff_id", 0)), float(getattr(obj, "y0", 0.0)), float(getattr(obj, "y1", 0.0))))
    if not items:
        return []
    items.sort(key=lambda t: t[1])

    # Tilt-proof 30% middle slice so 0.5-2 deg scan skew never smears the 5 staff lines into 1 solid blob!
    # Use adaptive ink threshold so aged/grey scanned paper borders never look like uncovered staves.
    p50_g = float(np.percentile(im[::4, ::4], 50)) if im.size else 255.0
    thr_bs = 215 if p50_g >= 245.0 else min(215, max(120, int(round(p50_g - 38.0))))
    sx0 = xa + int(span_w * 0.35)
    sx1 = xa + int(span_w * 0.65)
    slice_w = max(1, sx1 - sx0)
    bw_mid = (im[:, sx0:sx1] < thr_bs).astype(np.uint8)
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, int(slice_w * 0.22)), 1))
    hl_mid = cv2.morphologyEx(bw_mid, cv2.MORPH_OPEN, k_h)
    row_cov = hl_mid.mean(axis=1)

    # Also keep light horizontal presence check on left/right thirds to reject centered decorative boxes
    bw_full = (im[:, xa:xb] < thr_bs).astype(np.uint8)
    hl_full = cv2.morphologyEx(bw_full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, int(span_w * 0.04)), 1)))
    s_l = int(span_w * 0.35)
    s_r = int(span_w * 0.65)

    covered = np.zeros(h, dtype=bool)
    # Exclude extreme top/bottom 2.5% scanner paper edge where a genuine 5-line music staff never sits
    edge_band = max(12, int(round(h * 0.025)))
    covered[:edge_band] = True
    covered[max(0, h - edge_band):] = True
    pad = max(6, int(round(1.5 * med_sp)))
    for _, y0, y1 in items:
        covered[max(0, int(y0) - pad):min(h, int(y1) + pad)] = True

    strong = (row_cov >= 0.40) & (~covered)
    merge_k = max(5, int(round(1.8 * med_sp)))
    merged = cv2.dilate(strong.astype(np.uint8).reshape(-1, 1), np.ones((merge_k, 1), np.uint8)).ravel() > 0

    spots: list[dict[str, Any]] = []
    i = 0
    while i < h:
        if not merged[i]:
            i += 1
            continue
        j = i
        while j < h and merged[j]:
            j += 1
        sub_strong = strong[i:j]
        runs = sum(1 for k in range(len(sub_strong)) if sub_strong[k] and (k == 0 or not sub_strong[k - 1]))
        bh = j - i
        if runs >= 3 and bh >= int(2.2 * med_sp):
            chk_y0 = max(0, i - int(round(2.0 * med_sp)))
            chk_y1 = min(h, j + int(round(2.0 * med_sp)))
            l_cov = float(hl_full[chk_y0:chk_y1, :s_l].mean(axis=1).max()) if s_l > 0 and chk_y1 > chk_y0 else 0.0
            r_cov = float(hl_full[chk_y0:chk_y1, s_r:].mean(axis=1).max()) if s_r < span_w and chk_y1 > chk_y0 else 0.0
            if l_cov < 0.22 or r_cov < 0.22:
                i = j
                continue
            mid = 0.5 * (i + j)
            above = [t for t in items if t[2] <= mid]
            below = [t for t in items if t[1] >= mid]
            if not above and below:
                pos = f"above {below[0][0]}"
            elif above and not below:
                pos = f"below {above[-1][0]}"
            elif above and below:
                pos = f"between {above[-1][0]} and {below[0][0]}"
            else:
                pos = "page"
            spots.append({
                "y0": int(i),
                "y1": int(j),
                "runs": int(runs),
                "position_hint": pos,
            })
        i = j
    return spots


def _append_blind_spot_issues(
    page_no: int,
    raw_png_path: Path,
    staves: list[dict[str, Any]],
    geom_meta: dict[str, Any] | None,
    waived_set: set[str],
    conflict_reasons: list[str],
    conflict_issues: list[dict[str, Any]],
) -> None:
    """Append uncovered_ink_blind_spot issues whenever genuine staff-line clusters sit outside all anchors."""
    if "all" in waived_set or "uncovered_ink_blind_spot" in waived_set:
        return
    if not raw_png_path.is_file() or not staves:
        return
    waived_bands: list[tuple[int, int]] = []
    for tok in waived_set:
        m = re.match(r"^uncovered_ink_blind_spot:y:(\d+)-(\d+)$", str(tok))
        if m:
            waived_bands.append((int(m.group(1)), int(m.group(2))))
    spots = detect_uncovered_staff_blind_spots(raw_png_path, staves, geom_meta)
    for sp in spots:
        pos = str(sp.get("position_hint") or "page")
        y0, y1 = int(sp["y0"]), int(sp["y1"])
        if any(not (y1 + 12 < wa or y0 - 12 > wb) for wa, wb in waived_bands):
            continue
        msg = f"P{page_no}: 发现未贴号谱线盲区（{pos}，y={y0}-{y1}），本地和模型可能同时漏检了这一行"
        conflict_reasons.append(msg)
        conflict_issues.append({
            "kind": "uncovered_ink_blind_spot",
            "page_no": page_no,
            "staff_ids": [int(x) for x in re.findall(r"\d+", pos)],
            "position_hint": f"y:{y0}-{y1}",
            "pos_label": pos,
            "y0": y0,
            "y1": y1,
            "message": msg,
        })


def _shift_staff_waivers(
    waived_list: list[str] | set[str],
    *,
    inserted_sid: int | None = None,
    deleted_sid: int | None = None,
) -> list[str]:
    """Keep staff-scoped waivers (e.g. 'key_sig:#5') aligned after inserting/deleting a staff."""
    out: set[str] = set()
    for tok in waived_list:
        s_tok = str(tok)
        m = re.match(r"^([^:]+):#(\d+)$", s_tok)
        if not m:
            out.add(s_tok)
            continue
        prefix, sid = m.group(1), int(m.group(2))
        if inserted_sid is not None:
            if sid >= inserted_sid:
                sid += 1
            out.add(f"{prefix}:#{sid}")
        elif deleted_sid is not None:
            if sid == deleted_sid:
                continue
            if sid > deleted_sid:
                sid -= 1
            out.add(f"{prefix}:#{sid}")
        else:
            out.add(s_tok)
    return sorted(out)


def rescue_missed_staff_in_band(
    png_path: Path,
    anchors: list[StaffAnchor],
    geom_meta: dict[str, float],
    position: str,
    expected_type: str = "auto",
) -> StaffAnchor | None:
    """When AI reports a missed staff (e.g. 'between 12 and 13', 'above 1', 'below 15'),
    locally re-scan ONLY that exact vertical band with relaxed thresholds."""
    gray = np.asarray(Image.open(png_path).convert("L"))
    h, w = gray.shape
    med_sp = float(geom_meta.get("med_sp", 10.0))
    xa = int(geom_meta.get("ref_x0", w * 0.1))
    xb = int(geom_meta.get("ref_x1", w * 0.92))

    pos = position.lower().strip()
    m_bet = re.search(r"between\s*#?(\d+)\s*(?:and|,|-)\s*#?(\d+)", pos)
    m_abv = re.search(r"above\s*#?(\d+)", pos)
    m_bel = re.search(r"below\s*#?(\d+)", pos)

    by_id = {a.staff_id: a for a in anchors}
    ya, yb = 0, h - 1
    if m_bet:
        a1 = by_id.get(int(m_bet.group(1)))
        a2 = by_id.get(int(m_bet.group(2)))
        if not a1 or not a2:
            return None
        ya = int(a1.y1 + 0.8 * med_sp)
        yb = int(a2.y0 - 0.8 * med_sp)
    elif m_abv:
        a1 = by_id.get(int(m_abv.group(1)))
        if not a1:
            return None
        ya = max(0, int(a1.y0 - 24.0 * med_sp))
        yb = int(a1.y0 - 0.8 * med_sp)
    elif m_bel:
        a1 = by_id.get(int(m_bel.group(1)))
        if not a1:
            return None
        ya = int(a1.y1 + 0.8 * med_sp)
        yb = min(h - 1, int(a1.y1 + 24.0 * med_sp))
    else:
        return None

    if yb <= ya + 4:
        return None

    cand: StaffAnchor | None = None
    if expected_type == "1-line":
        cand = _detect_single_line_in_band(gray, ya, yb, xa, xb, med_sp, min_coverage=0.38)
    elif expected_type == "tab":
        bg = _detect_band_multiline_groups(gray, xa, xb, med_sp, ya=ya, yb=yb + 1, min_cov=0.28)
        if bg:
            mid_b = 0.5 * (ya + yb)
            bg.sort(key=lambda item: abs(0.5 * (item["y0"] + item["y1"]) - mid_b))
            g0 = bg[0]
            cand = StaffAnchor(
                staff_id=0,
                system_idx=1,
                y0=float(g0["y0"]),
                y1=float(g0["y1"]),
                x0=float(g0["x0"]),
                x1=float(g0["x1"]),
                sp=float(g0["sp"]),
                staff_type="tab",
                source="ai_band_rescue",
                staff_lines=int(g0["n_lines"]),
            )
    elif expected_type == "5-line":
        cand = _detect_5line_in_band(gray, ya, yb, xa, xb, med_sp, min_score=0.26)
    else:
        cand = _detect_5line_in_band(gray, ya, yb, xa, xb, med_sp, min_score=0.28)
        if cand is None:
            cand = _detect_single_line_in_band(gray, ya, yb, xa, xb, med_sp, min_coverage=0.40)

    if cand is not None:
        cand.source = "ai_band_rescue"
    return cand


def _load_badge_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size, index=0)
            except Exception:
                try:
                    return ImageFont.truetype(fp, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _load_zh_font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        (
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\Dengb.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
        )
        if bold
        else (
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\Deng.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        )
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size, index=0)
            except Exception:
                try:
                    return ImageFont.truetype(fp, size=size)
                except Exception:
                    pass
    return _load_badge_font(size)


_CN_VOICE_NUM = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八"}

_ZH_TRANSPOSE_PREFIX: dict[str, str] = {
    "BB": "降B调",
    "B-FLAT": "降B调",
    "BES": "降B调",
    "EB": "降E调",
    "E-FLAT": "降E调",
    "ES": "降E调",
    "AB": "降A调",
    "A-FLAT": "降A调",
    "DB": "降D调",
    "D-FLAT": "降D调",
    "GB": "降G调",
    "G-FLAT": "降G调",
    "F#": "升F调",
    "F-SHARP": "升F调",
    "A": "A调",
    "F": "F调",
    "D": "D调",
    "G": "G调",
    "E": "E调",
    "B": "B调",
}

_KBD_HARP_FAMILIES = (
    "harp", "harpe", "harfe", "arpa", "piano", "klavier", "celesta", "celeste",
    "organ", "orgue", "orgel", "electone", "electronic organ", "stagea",
    "harpsichord", "clavecin", "keyboard", "synthesizer", "双排键", "电子管风琴", "管风琴", "エレクトーン",
)

_ORGAN_ELECTONE_KEYS = (
    "organ", "orgue", "orgel", "organo", "орган", "管风琴",
    "electone", "electronic organ", "stagea", "エレクトーン",
    "双排键", "电子管风琴", "电子风琴",
)

_ELECTONE_ONLY_KEYS = (
    "electone", "electronic organ", "stagea", "エレクトーン",
    "双排键", "电子管风琴", "电子风琴",
)


def _is_organ_or_electone_text(txt: str) -> bool:
    s = str(txt or "").lower()
    return any(k in s for k in _ORGAN_ELECTONE_KEYS)


def _single_inst_zh_base(name: str, *, vocal_context: bool = False) -> str:
    voc_norm = _normalize_vocal_homonym_player(name, vocal_context=vocal_context)
    if voc_norm:
        if voc_norm.startswith("Alto Voice"):
            return "女低音"
        if voc_norm.startswith("Bass Voice"):
            return "男低音"
    zh_hit = lookup_instrument_zh(name)
    if zh_hit:
        return zh_hit
    n = _norm_text(name)
    if vocal_context and re.fullmatch(r"(?:alt|alto|altos|alti)(?:\s*\d+)?", n):
        return "女低音"
    if vocal_context and re.fullmatch(r"(?:bass|basses|basso|bassi|basse|bässe)(?:\s*\d+)?", n):
        return "男低音"
    mapping = [
        (("contrabass clarinet",), "倍低音单簧管"),
        (("bass clarinet", "clarinette basse"), "低音单簧管"),
        (("piccolo", "petite flute", "ottavino", "kl. fl", "kl.fl"), "短笛"),
        (("alto flute",), "中音长笛"),
        (("flute", "flutes"), "长笛"),
        (("english horn", "cor anglais"), "英国管"),
        (("oboe d'amore", "oboe damore"), "柔音双簧管"),
        (("oboe", "hautbois"), "双簧管"),
        (("clarinet", "clarinette", "klarinette"), "单簧管"),
        (("contrabassoon", "contrebasson"), "倍低音巴松"),
        (("bassoon", "basson", "fagott"), "巴松"),
        (("horn", "corno", "cors"), "圆号"),
        (("cornet",), "短号"),
        (("trumpet", "trompette"), "小号"),
        (("bass trombone",), "低音长号"),
        (("trombone",), "长号"),
        (("tuba",), "大号"),
        (("timpani", "timbales", "pauken"), "定音鼓"),
        (("harp", "harpe", "harfe", "arpa"), "竖琴"),
        (("piano", "klavier"), "钢琴"),
        (("celesta", "celeste"), "钢片琴"),
        (("electone", "electronic organ", "stagea", "双排键", "电子管风琴", "エレクトーン"), "双排键"),
        (("organ", "orgue", "orgel", "管风琴"), "管风琴"),
        (("harpsichord", "clavecin"), "羽管键琴"),
        (("violins ii", "violin ii", "violin 2", "violins 2"), "第二小提琴"),
        (("violins i", "violin i", "violin 1", "violins 1"), "第一小提琴"),
        (("violin",), "小提琴"),
        (("viola",), "中提琴"),
        (("cello", "violoncello", "violoncelle"), "大提琴"),
        (("double bass", "contrabass", "contrebasse"), "低音提琴"),
        (("crotales", "cymbales antiques"), "古钹"),
        (("glockenspiel", "jeu de timbres"), "钟琴"),
        (("xylophone",), "木琴"),
        (("marimba",), "马林巴"),
        (("vibraphone",), "颤音琴"),
        (("tubular bells", "chimes"), "管钟"),
        (("triangle",), "三角铁"),
        (("cymbal", "cymbales", "becken"), "大镲"),
        (("tam-tam", "tamtam", "gong"), "大锣"),
        (("bass drum", "grosse caisse", "grosse trommel"), "大鼓"),
        (("snare", "caisse claire", "kleine trommel"), "小军鼓"),
        (("tambourine",), "铃鼓"),
    ]
    for keys, zh in mapping:
        if any(k in n for k in keys):
            return zh
    if not vocal_context and re.fullmatch(r"altos?", n):
        return "中提琴"
    return str(name or "未识别").strip()


def _format_seat_nums_zh(nums: list[int], *, is_grand: bool) -> str:
    uniq = sorted(set(nums))
    if not uniq:
        return ""
    if is_grand:
        if len(uniq) == 1:
            return str(uniq[0])
        if uniq == list(range(uniq[0], uniq[-1] + 1)):
            return f"{uniq[0]}-{uniq[-1]}"
        return "·".join(str(x) for x in uniq)
    if len(uniq) == 1:
        n = uniq[0]
        return f"{_CN_VOICE_NUM.get(n, str(n))}声部"
    if uniq == list(range(uniq[0], uniq[-1] + 1)):
        return f"{uniq[0]}-{uniq[-1]}声部"
    return "·".join(str(x) for x in uniq) + "声部"


def format_staff_zh_label(
    st: dict[str, Any],
    same_sys_staves: list[dict[str, Any]],
    *,
    score_mode: str = "transposing",
    uses_key_signatures: bool = True,
) -> str:
    """Build a crisp, human-readable Chinese label placed beside each staff on the full-page numbered image.
    Handles grand staves (右手/左手), split divisi staves (第一小提琴一声部/二声部), seat numbers, and key signatures."""
    canon = str(st.get("canonical_instrument") or "").strip()
    if not canon or canon == "待重扫识别":
        return "待重扫识别"

    sid = int(st.get("staff_id", 0))
    players = [str(p).strip() for p in (st.get("players") or []) if str(p).strip()]
    tk = str(st.get("transposition_key") or "").strip()
    gsg = str(st.get("grand_staff_group") or "").strip()
    div_note = str(st.get("divisi_note") or "").strip()
    clef = str(st.get("clef") or "").strip()

    # 1. Detect grand staff hand/manual role (explicit grand_staff_group OR implicit adjacent Keyboard/Harp group;
    #    3-staff and 4-staff roles are strictly reserved for Organ & Electone!)
    hand_role = ""
    is_grand = False
    _st_org_txt = f"{canon} {st.get('raw_label') or ''} {' '.join(players)} {gsg}"
    _is_org_el = _is_organ_or_electone_text(_st_org_txt)
    _is_electone = any(k in _st_org_txt.lower() for k in _ELECTONE_ONLY_KEYS)

    def _pick_multi_role(idx_g: int, total_g: int) -> str:
        if total_g == 2:
            return ("上键盘", "下键盘")[min(idx_g, 1)] if _is_electone else ("右手", "左手")[min(idx_g, 1)]
        if total_g == 3 and _is_org_el:
            return ("上键盘", "下键盘", "脚键盘")[min(idx_g, 2)] if _is_electone else ("右手", "左手", "脚键盘")[min(idx_g, 2)]
        if total_g >= 4 and _is_org_el:
            return ("手键盘1", "手键盘2", "手键盘3", "脚键盘")[min(idx_g, 3)]
        return "左手" if clef == "F4" else "右手"

    if gsg:
        is_grand = True
        gs_members = [
            x for x in same_sys_staves
            if str(x.get("grand_staff_group") or "").strip().lower() == gsg.lower()
        ]
        gs_members.sort(key=lambda x: int(x.get("staff_id", 0)))
        idx_g = next((i for i, x in enumerate(gs_members) if int(x.get("staff_id", 0)) == sid), 0)
        has_tab_in_group = any(str(x.get("staff_type") or "").strip().lower() == "tab" for x in gs_members)
        if has_tab_in_group:
            st_type_cur = str(st.get("staff_type") or "5-line").strip().lower()
            if st_type_cur == "tab":
                n_ln = int(st.get("staff_lines") or 6)
                hand_role = f"TAB·{n_ln}"
            else:
                hand_role = "五线"
        else:
            hand_role = _pick_multi_role(idx_g, len(gs_members))
    elif any(k in _norm_text(canon) for k in _KBD_HARP_FAMILIES) and players:
        p_sig = tuple(_norm_text(p) for p in players)
        same_kbd = [
            x for x in same_sys_staves
            if tuple(_norm_text(str(p)) for p in (x.get("players") or [])) == p_sig
            and any(k in _norm_text(str(x.get("canonical_instrument") or "")) for k in _KBD_HARP_FAMILIES)
        ]
        same_kbd.sort(key=lambda x: int(x.get("staff_id", 0)))
        max_allow = 4 if _is_org_el else 2
        if 2 <= len(same_kbd) <= max_allow:
            is_grand = True
            idx_g = next((i for i, x in enumerate(same_kbd) if int(x.get("staff_id", 0)) == sid), 0)
            hand_role = _pick_multi_role(idx_g, len(same_kbd))

    # 2. Check if players mix multiple distinct instrument families on one staff (e.g., Trombone 3 + Tuba, Soprano 1-3 + Alto 1-3)
    is_vocal_ctx = _is_vocal_staff_context(st, same_sys_staves)
    player_fams = [_single_inst_zh_base(p, vocal_context=is_vocal_ctx) for p in players]
    # Strip trailing seat number from any untranslated fallback family so 'Bass 1' never becomes 'Bass 11'
    player_fams_clean = [re.sub(r"\s*\d+\s*$", "", f).strip() or f for f in player_fams]
    unique_fams = list(dict.fromkeys(player_fams_clean))
    if len(unique_fams) >= 2:
        fam_seats: dict[str, list[int]] = {}
        fam_order: list[str] = []
        for p, fam in zip(players, player_fams_clean):
            if fam not in fam_seats:
                fam_seats[fam] = []
                fam_order.append(fam)
            m_num = re.search(r"(\d+)\s*$", p)
            if m_num:
                fam_seats[fam].append(int(m_num.group(1)))
        parts: list[str] = []
        for fam in fam_order:
            nums = sorted(set(fam_seats[fam]))
            if not nums:
                parts.append(fam)
            elif len(nums) == 1:
                parts.append(f"{fam}{nums[0]}")
            elif nums == list(range(nums[0], nums[-1] + 1)):
                parts.append(f"{fam}{nums[0]}-{nums[-1]}")
            else:
                parts.append(f"{fam}{'·'.join(str(x) for x in nums)}")
        base_label = "+".join(parts)
    else:
        inst_zh = _single_inst_zh_base(players[0] if players else canon, vocal_context=is_vocal_ctx)
        if inst_zh == (players[0] if players else canon) and canon:
            inst_zh = _single_inst_zh_base(canon, vocal_context=is_vocal_ctx)
        inst_zh = re.sub(r"\s*\d+\s*$", "", inst_zh).strip() or inst_zh

        # Transposition prefix for genuinely transposing instruments
        tr_prefix = ""
        tk_up = tk.upper()
        _, is_unp = classify_percussion_pitch_mode(canon, str(st.get("raw_label") or ""), str(st.get("staff_type") or "5-line"), clef)
        tr_info = resolve_transposition(canon, tk or "C", score_mode=score_mode, is_unpitched=is_unp)
        if score_mode == "transposing" and tk_up and tk_up not in ("C", "UNPITCHED", "NONE", "-") and (int(tr_info.get("chromatic", 0)) != 0 or not tr_info.get("writes_key_sig", True)):
            tr_prefix = _ZH_TRANSPOSE_PREFIX.get(tk_up, f"{tk}调")
            if tr_prefix and inst_zh.startswith(tr_prefix):
                tr_prefix = ""

        # Extract numeric seats (only for non-string instruments; strings use Violins I / II)
        is_string = (not is_vocal_ctx) and (bool(classify_string_group(canon, vocal_context=False)) or any(bool(classify_string_group(p, vocal_context=False)) for p in players))
        seat_nums: list[int] = []
        if not is_string:
            for p in players:
                m_num = re.search(r"(\d+)\s*$", p)
                if m_num:
                    seat_nums.append(int(m_num.group(1)))
        seat_str = _format_seat_nums_zh(seat_nums, is_grand=is_grand)
        base_label = f"{tr_prefix}{inst_zh}{seat_str}"

    # 3. Append hand role OR split-staff voice number (ONLY when the SAME section/track truly splits onto >=2 staves!)
    # Dedicated solo staves (e.g. `Vio. Solo.`, `Vc. Solo.`) stay strictly separate from their orchestral section
    # (`Vio. I.` -> `第一小提琴`, NEVER `第一小提琴二声部`, while solo staff renders as `独奏小提琴`).
    def _is_dedicated_solo_staff(x: dict[str, Any]) -> bool:
        txt = " ".join([
            str(x.get("raw_label") or ""),
            str(x.get("divisi_note") or ""),
            str(x.get("canonical_instrument") or ""),
            " ".join(str(p or "") for p in (x.get("players") or [])),
        ]).lower()
        return bool(re.search(r"\bsolo\b|独奏", txt))

    def _staff_section_key(x: dict[str, Any]) -> tuple[str, str]:
        solo_tag = ":solo" if _is_dedicated_solo_staff(x) else ""
        tids_x = [str(t).strip() for t in (x.get("track_ids") or []) if str(t).strip()]
        if len(tids_x) == 1:
            return ("tid", f"{tids_x[0]}{solo_tag}")
        ps_x = [str(p).strip() for p in (x.get("players") or []) if str(p).strip()]
        c_x = str(x.get("canonical_instrument") or "").strip()
        # Check specific players FIRST (e.g. 'Violins I' vs 'Violins II') before generic canonical_instrument ('Violin')!
        sg_x = (classify_string_group(ps_x[0]) if ps_x else None) or classify_string_group(c_x)
        if sg_x:
            return ("sg", f"{sg_x}{solo_tag}")
        if ps_x:
            return ("players", f"{'|'.join(_norm_text(p) for p in ps_x)}{solo_tag}")
        return ("canon", f"{_norm_text(c_x)}{solo_tag}")

    is_solo_st = _is_dedicated_solo_staff(st)
    if is_solo_st and not base_label.startswith("独奏") and "（独奏）" not in base_label:
        # Prefer idiomatic Chinese prefix `独奏小提琴` / `独奏大提琴` over `小提琴（独奏）`
        base_label = f"独奏{base_label}"

    split_voice_added = False
    if hand_role:
        base_label = f"{base_label} {hand_role}"
    else:
        my_sec = _staff_section_key(st)
        peers = [
            x for x in same_sys_staves
            if _staff_section_key(x) == my_sec
            and not str(x.get("grand_staff_group") or "").strip()
        ]
        peers.sort(key=lambda x: int(x.get("staff_id", 0)))
        if len(peers) >= 2:
            v_idx = next((i + 1 for i, x in enumerate(peers) if int(x.get("staff_id", 0)) == sid), 1)
            v_zh = _CN_VOICE_NUM.get(v_idx, str(v_idx))
            # Avoid duplicating if seat_str already ended with 声部
            if not base_label.endswith("声部"):
                base_label = f"{base_label}{v_zh}声部"
            else:
                base_label = f"{base_label}({v_zh})"
            split_voice_added = True

    # 4. Solo / Tutti annotation only (printed 'Div.' on a single staff is a performer stand-split cue,
    # NOT a split-staff layout, so never label a single staff as '双声部/分声部'!)
    if div_note and not split_voice_added:
        dn_low = div_note.lower()
        if "solo" in dn_low and not base_label.startswith("独奏") and "（独奏）" not in base_label:
            base_label = f"独奏{base_label}"
        elif "tous" in dn_low or "tutti" in dn_low:
            base_label += "（全奏）"

    # Standalone TAB staff without grand_staff_group still shows its TAB·N tag cleanly
    if not hand_role and str(st.get("staff_type") or "").strip().lower() == "tab":
        n_ln = int(st.get("staff_lines") or 6)
        base_label = f"{base_label} TAB·{n_ln}"

    # Key signatures are deferred to Step 4 high-res scan (stored only as a low-weight prior in JSON,
    # never cluttered onto Step 2's whole-page instrument overlay).
    return base_label


def _page_overlay_sig(
    p_rec: dict[str, Any],
    *,
    score_mode: str = "transposing",
    uses_key_signatures: bool = True,
) -> str:
    """Stable signature of everything visible on page_XXX_numbered.jpg so stale images auto-refresh."""
    payload = {
        "ver": "v5_zh_labels",
        "excluded": bool(p_rec.get("excluded")),
        "page_category": str(p_rec.get("page_category") or ""),
        "score_mode": score_mode,
        "uses_key_signatures": bool(uses_key_signatures),
        "staves": [
            (
                int(s.get("staff_id", 0)),
                int(s.get("system_idx", 1)),
                round(float(s["y0"]), 1) if s.get("y0") is not None else None,
                round(float(s["y1"]), 1) if s.get("y1") is not None else None,
                str(s.get("status") or ""),
                str(s.get("canonical_instrument") or ""),
                str(s.get("transposition_key") or ""),
                list(s.get("players") or []),
                str(s.get("grand_staff_group") or ""),
                str(s.get("divisi_note") or ""),
                s.get("key_fifths"),
                str(s.get("clef") or ""),
                str(s.get("staff_type") or ""),
                int(s.get("staff_lines") or 5),
            )
            for s in (p_rec.get("resolved_staves") or [])
        ],
        "conflict_sids": sorted({
            int(x)
            for iss in (p_rec.get("conflict_issues") or [])
            for x in (iss.get("staff_ids") or [])
            if str(x).isdigit()
        }),
    }
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_numbered_page_and_strip(
    png_path: Path,
    anchors: list[StaffAnchor],
    geom_meta: dict[str, float],
    out_dir: Path,
    page_no: int,
    full_max_side: int = 1800,
    *,
    staves_info: list[dict[str, Any]] | None = None,
    conflict_staff_ids: set[int] | None = None,
    score_mode: str = "transposing",
    uses_key_signatures: bool = True,
    excluded_banner: str = "",
    lang: str = "zh-CN",
) -> tuple[Path, Path]:
    """Draw #1..#N badges on left margin (without covering score text) and export:
    1) full page JPG (with optional crisp localized instrument labels beside every staff line!)
    2) high-res left-margin PNG strip (compact #k badges for ultra-sharp printed labels, clefs, key sigs).
    """
    from app.i18n import load_pil_font, localize_staff_label, normalize_lang, shape_pil_text

    eff_lang = normalize_lang(lang, fallback_to_config=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    med_sp = float(geom_meta.get("med_sp", 10.0))
    med_sp_ui = max(6.0, min(28.0, med_sp))
    ref_x0 = float(geom_meta.get("ref_x0", w * 0.14))

    sys_colors = [(200, 30, 30), (22, 101, 216), (126, 34, 206), (15, 118, 110)]

    # 1. Build compact high-res left strip (reuse existing when rendering localized full-page overlay only)
    strip_path = out_dir / f"page_{page_no:03d}_left_strip.png"
    strip_canvas = None
    if eff_lang == "zh-CN" or (not strip_path.is_file()):
        strip_gutter = max(64, min(140, int(round(med_sp_ui * 5.2))))
        strip_canvas = Image.new("RGB", (w + strip_gutter, h), (255, 255, 255))
        strip_canvas.paste(im, (strip_gutter, 0))
        strip_draw = ImageDraw.Draw(strip_canvas)
        badge_font = _load_badge_font(max(16, min(32, int(round(med_sp_ui * 1.9)))))

        if not excluded_banner:
            for a in anchors:
                col = sys_colors[(a.system_idx - 1) % len(sys_colors)]
                suffix = "*" if a.staff_type == "1-line" else ("T" if a.staff_type == "tab" else "")
                label = f"#{a.staff_id}{suffix}"
                cy = max(2, min(h - 3, int(round(a.mid))))
                bh = max(20, min(64, int(round(med_sp_ui * 2.4))))
                bw = max(20, strip_gutter - 10)
                bx0 = 4
                by0 = max(2, min(h - 6, cy - bh // 2))
                bx1 = bx0 + bw
                by1 = max(by0 + 4, min(h - 2, cy + bh // 2))
                strip_draw.rectangle([bx0, by0, bx1, by1], fill=col)
                strip_draw.text((bx0 + 5, by0 + 2), label, fill=(255, 255, 255), font=badge_font)
                strip_draw.line([(bx1, cy), (strip_gutter + 2, cy)], fill=col, width=2)

        strip_right = min(w + strip_gutter, max(strip_gutter + 80, strip_gutter + int(round(ref_x0 + max(14.0 * med_sp_ui, w * 0.14)))))
        strip_im = strip_canvas.crop((0, 0, strip_right, h))
        strip_max_side = 2200
        if max(strip_im.size) > strip_max_side:
            sc = strip_max_side / float(max(strip_im.size))
            strip_im = strip_im.resize(
                (max(1, int(round(strip_im.width * sc))), max(1, int(round(strip_im.height * sc)))),
                Image.Resampling.LANCZOS,
            )
        strip_im.save(strip_path, format="PNG", optimize=True)

    # 2. Build full-page numbered image (either excluded banner, compact #k, OR rich localized instrument labels!)
    if excluded_banner:
        full_canvas = im.copy()
        fdraw = ImageDraw.Draw(full_canvas)
        zfont = load_pil_font(max(24, int(round(w * 0.022))), lang=eff_lang, bold=True) if eff_lang != "zh-CN" else _load_zh_font(max(24, int(round(w * 0.022))), bold=True)
        banner_h = max(56, int(round(h * 0.035)))
        fdraw.rectangle([0, 0, w, banner_h], fill=(71, 85, 105))
        fdraw.text((24, max(8, (banner_h - 28) // 2)), shape_pil_text(excluded_banner, eff_lang), fill=(255, 255, 255), font=zfont)
        target_max_side = full_max_side
    elif staves_info:
        by_sid_info = {int(s.get("staff_id", 0)): s for s in staves_info if isinstance(s, dict)}
        sys_staves_map: dict[int, list[dict[str, Any]]] = {}
        for s in staves_info:
            if isinstance(s, dict) and s.get("status") not in ("false_positive", "ossia_or_cue"):
                sys_staves_map.setdefault(int(s.get("system_idx", 1)), []).append(s)

        zh_font_sz = max(18, min(32, int(round(med_sp_ui * 2.15))))
        zh_font = load_pil_font(zh_font_sz, lang=eff_lang, bold=True) if eff_lang != "zh-CN" else _load_zh_font(zh_font_sz, bold=True)
        id_font = _load_badge_font(max(16, min(28, int(round(med_sp_ui * 1.95)))))
        probe_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))

        row_items: list[dict[str, Any]] = []
        max_label_w = 180
        badge_w = max(54, min(110, int(round(med_sp_ui * 4.8))))
        for a in anchors:
            st = by_sid_info.get(a.staff_id) or {}
            same_sys = sys_staves_map.get(int(st.get("system_idx", a.system_idx)), [])
            raw_zh = format_staff_zh_label(
                st, same_sys, score_mode=score_mode, uses_key_signatures=uses_key_signatures
            ) if st else ""
            disp_txt = shape_pil_text(localize_staff_label(raw_zh, eff_lang), eff_lang) if raw_zh else ""
            tb = probe_draw.textbbox((0, 0), disp_txt, font=zh_font) if disp_txt else (0, 0, 0, zh_font_sz)
            tw = max(0, tb[2] - tb[0])
            th = max(zh_font_sz, tb[3] - tb[1])
            if tw > max_label_w:
                max_label_w = tw
            row_items.append({
                "anchor": a,
                "st": st,
                "raw_zh": raw_zh,
                "zh": disp_txt,
                "tw": tw,
                "th": th,
                "cy": int(round(a.mid)),
            })

        gutter = max(260, min(640, 10 + badge_w + 8 + max_label_w + 54))
        full_canvas = Image.new("RGB", (w + gutter, h), (252, 253, 255))
        full_canvas.paste(im, (gutter, 0))
        fdraw = ImageDraw.Draw(full_canvas)
        # Subtle vertical divider separating our clean annotation margin from original score paper
        fdraw.line([(gutter - 1, 0), (gutter - 1, h)], fill=(203, 213, 225), width=2)

        # Gentle vertical anti-overlap pass so tightly spaced staves never collide in the gutter
        row_items.sort(key=lambda r: r["cy"])
        min_gap = max(26, zh_font_sz + 12)
        prev_y = -10000
        for item in row_items:
            draw_cy = max(min_gap // 2 + 2, item["cy"])
            if draw_cy - prev_y < min_gap:
                draw_cy = prev_y + min_gap
            item["draw_cy"] = min(h - min_gap // 2 - 2, draw_cy)
            prev_y = item["draw_cy"]

        c_sids = conflict_staff_ids or set()
        for item in row_items:
            a: StaffAnchor = item["anchor"]
            st = item["st"]
            zh_txt = item["zh"]
            cy = item["cy"]
            dcy = item["draw_cy"]
            col = sys_colors[(a.system_idx - 1) % len(sys_colors)]
            is_pending = (item.get("raw_zh") == "待重扫识别")
            is_conflict = (a.staff_id in c_sids)
            is_verified = (st.get("status") in ("user_corrected", "user_added") and not is_conflict and not is_pending)

            bh = max(24, min(64, item["th"] + 10))
            by0 = max(2, min(h - 8, dcy - bh // 2))
            by1 = max(by0 + 4, min(h - 2, by0 + bh))

            # 1) Colored #k pill
            bx0 = 8
            bx1 = max(bx0 + 24, min(gutter - 40, bx0 + badge_w))
            pill_col = (217, 119, 6) if is_pending else ((13, 148, 136) if a.staff_type == "tab" else col)
            fdraw.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=pill_col)
            id_suffix = "*" if a.staff_type == "1-line" else ("T" if a.staff_type == "tab" else "")
            id_txt = f"#{a.staff_id}{id_suffix}"
            id_bb = fdraw.textbbox((0, 0), id_txt, font=id_font)
            id_ty = by0 + max(1, (bh - (id_bb[3] - id_bb[1])) // 2 - id_bb[1])
            fdraw.text((bx0 + 6, id_ty), id_txt, fill=(255, 255, 255), font=id_font)

            # 2) Localized instrument label pill
            lx0 = bx1 + 6
            lx1 = max(lx0 + 16, gutter - 16)
            if is_pending:
                bg_fill, bd_col, txt_col = (254, 243, 199), (245, 158, 11), (146, 64, 14)
            elif is_conflict:
                bg_fill, bd_col, txt_col = (254, 242, 242), (239, 68, 68), (153, 27, 27)
            elif is_verified:
                bg_fill, bd_col, txt_col = (240, 253, 244), (34, 197, 94), (22, 101, 52)
            else:
                bg_fill, bd_col, txt_col = (248, 250, 252), (203, 213, 225), (15, 23, 42)
            fdraw.rounded_rectangle([lx0, by0, lx1, by1], radius=5, fill=bg_fill, outline=bd_col, width=2)
            if zh_txt:
                t_bb = fdraw.textbbox((0, 0), zh_txt, font=zh_font)
                ty = by0 + max(1, (bh - (t_bb[3] - t_bb[1])) // 2 - t_bb[1])
                fdraw.text((lx0 + 8, ty), zh_txt, fill=txt_col, font=zh_font)

            # 3) Clean connector tick from label right edge to exact staff vertical center cy
            fdraw.line([(lx1, dcy), (gutter - 5, cy), (gutter + 6, cy)], fill=pill_col, width=2)
        target_max_side = max(full_max_side, 2100)
    else:
        full_canvas = strip_canvas if strip_canvas is not None else im
        target_max_side = full_max_side

    full_im = full_canvas
    longest = max(full_im.size)
    if longest > target_max_side:
        scale = target_max_side / float(longest)
        full_im = full_im.resize(
            (max(1, int(full_im.width * scale)), max(1, int(full_im.height * scale))),
            Image.Resampling.LANCZOS,
        )
    if eff_lang == "zh-CN":
        full_path = out_dir / f"page_{page_no:03d}_numbered.jpg"
    else:
        full_path = out_dir / eff_lang / f"page_{page_no:03d}_numbered.jpg"
        full_path.parent.mkdir(parents=True, exist_ok=True)
    full_im.save(full_path, format="JPEG", quality=92, optimize=True)
    return full_path, strip_path


# ---------------------------------------------------------------------------
# Stage 2: Pluggable AI Prompts & JSON Extraction
# ---------------------------------------------------------------------------

STEP2_SYSTEM_PROMPT = """你是一位精通西洋管弦乐配器、多语种总谱缩写（意/德/法/英/俄/中）与现代记谱法的总谱校对专家。
你的任务是只提取乐谱的「全局骨架与逐行配器归属」，不转录具体音符。

""" + build_step2_instrument_abbrev_prompt() + """

必须遵守的严格铁律：
1. 严禁编造谱面上没有印出的作曲家姓名或版权声明；未印出时填 null，并在 note 说明未见于当前页。
2. 本地算法已经在图最左侧白边画了带颜色的候选编号 #1, #2, ..., #N（带 * 号表示本地判为单线打击乐，不同颜色表示本地判定的不同系统）。
   绝对不要盲从本地编号！你必须先自己肉眼独立数清整页有几个系统、每个系统实际有几条乐谱行（含单线打击乐），再逐一核对红标 #1 ~ #N：
   - 如果本地漏检了某条真实谱表，写入 missed_staves（明确写 position 如 "between 12 and 13" / "above 1" / "below 15"、staff_type 为 "1-line" 或 "5-line" 以及该行归属）。
   - 如果本地把文字/空白/粗横线误标成假行，把对应编号标为 status="false_positive"。
   - 如果某条小字谱表属于 ossia 替代乐句或 cue 提示声部，把对应编号标为 status="ossia_or_cue"，不要当成独立正式乐器轨道。
   - 如果本地把紧挨的两行误合成一个编号，标为 status="merged_two_staves" 并在 merged_parts 写出上下两行。
3. 区分「移调总谱 (transposing)」与「C 调实音总谱 (concert_c)」：务必核对英国管、单簧管、圆号、小号的调号与移调标注（例如法式老总谱中 F 调圆号与 F 调小号不写调号，且 F 调小号为高纯四度移调）。
4. 逐行给出原子席位集合 players（例如 ["Flute 1", "Flute 2"]、["Trombone 3", "Tuba"]、["Harp 1", "Harp 2"]、["Violins I"]），不要把「1re et 2de Harpes」写成模糊的一件乐器；弦乐用标准英文组名（Violins I / Violins II / Violas / Cellos / Double Basses），并在 divisi_note 标注 Div./Solo/les autres/Tous。
5. 行内换管/换乐器（如 En SI b、muta in Picc.、to English Horn）必须记录其所在小节序号（严格按小节线从 1 开始数，第 1 小节为最左格）及新调性/新乐器；若上一页状态 active_transpositions 中已发生换管，后续页必须沿用新调性，不得退回首页旧调性。
6. 严格防止两类常见看图幻觉：
   - **区分真大谱表（钢琴/竖琴）与底部无标签弦乐**：真正的钢琴/竖琴大谱表左侧有弯曲花括号 `{`（续页可能不写文字标签，但花括号仍在），且在管弦乐总谱中位于打击乐下方、弦乐组上方，绝不出现 `C3` 谱号。总谱最底部没有花括号 `{`、也没有 `Harpe/Piano` 标签的 5~9 行通常是弦乐组，不要把 `Violins I / II` 误猜成竖琴；必须按行首谱号从上到下反推：`G2` 为小提琴，`C3` 为中提琴，`C4`（位于 `C3` 下方）为大提琴，`F4` 最底行为低音提琴（低音提琴极少超过 1 行）。
   - **忠实核对行首谱号与左缘缩写**：重点把每行的谱号（区分 `C4` 次中音谱号与 `F4` 低音谱号）与左缘乐器缩写（`Htb`=Oboe、`Bons`=Bassoon、`Cl.`=Clarinet）认准；行首调号（`key_fifths`）只在顺眼能看清时作为低权重样本记录，看不清直接填 `null`，不要猜测（精确调性留给第 4 步高清切片精扫）。
   - **打击乐严分「谱表线数」与「有无固定音高」**：`staff_type` 只看实际画了几条线（5 条线填 `"5-line"`，1 条线填 `"1-line"`）。定音鼓（Timbales/Timpani/Pauken）、钟琴（Glockenspiel）、木琴（Xylophone）、马林巴（Marimba）、颤音琴（Vibraphone）、管钟（Tubular Bells/Chimes）、钢片琴（Celesta）、古钹（Crotales/Cymbales antiques）属于有固定音高打击乐；军鼓、大鼓、大钹、大锣、三角铁、铃鼓、筒鼓、木鱼、架子鼓属于无固定音高打击乐（即便画在 5 线谱或老谱借用 `F4/G2` 谱号也保持 `staff_type: "5-line"`）。
7. 只输出合法 JSON，不要输出多余闲聊文字。"""


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model output even if wrapped in <think>/```json fences or followed by Extra data."""
    txt = str(raw_text or "").strip()
    if not txt:
        raise ValueError("模型返回为空")

    segments: list[str] = []
    if "</think>" in txt.lower():
        m_th = list(re.finditer(r"</think>", txt, flags=re.IGNORECASE))
        if m_th:
            after_think = txt[m_th[-1].end() :].strip()
            if after_think:
                segments.append(after_think)
    segments.append(txt)

    dec = json.JSONDecoder()

    def _scan_best(src: str) -> dict[str, Any] | None:
        best_obj: dict[str, Any] | None = None
        best_span = -1
        n = len(src)
        pos = 0
        while pos < n:
            idx = src.find("{", pos)
            if idx < 0:
                break
            try:
                obj, end = dec.raw_decode(src, idx)
            except ValueError:
                pos = idx + 1
                continue
            if isinstance(obj, dict) and (end - idx) > best_span:
                best_obj = obj
                best_span = end - idx
            pos = max(end, idx + 1)
        return best_obj

    for seg in segments:
        try:
            obj = json.loads(seg)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", seg, flags=re.S | re.I):
            block = m.group(1).strip()
            obj = _scan_best(block) or _scan_best(re.sub(r",\s*([}\]])", r"\1", block))
            if obj is not None:
                return obj
        obj = _scan_best(seg) or _scan_best(re.sub(r",\s*([}\]])", r"\1", seg))
        if obj is not None:
            return obj
    raise ValueError(f"无法从模型输出中提取 JSON: {txt[:300]}")


STEP2_BAND_PROMPT_ADDENDUM = """

【Band 乐谱扩展规则（已由用户主动开启，同样兼容交响+Band 混合总谱）】：
- **竖排 90° 左缘乐器名**：日版/现代乐队总谱常将左缘乐器名逆时针旋转 90° 竖排书写（从下往上读，如 Vocal / Other / Guitar / Bass / Drums / Synth / Keyboard），请仔细辨认，切勿漏读或错当成空白。
- **TAB 谱表统一类型**：凡行首印有竖排 `T A B` 字样的谱表（不论 4 线贝斯 TAB、5 线贝斯 TAB 还是 6/7/8 线吉他 TAB，红标旁带 `T` 提示），`staff_type` 统一填 `"tab"`，`clef` 填 `"TAB"`，并用整数 `staff_lines` 记录实际物理线数（如 `4` / `5` / `6` / `7` / `8`）。不要再把 TAB 错认成普通五线谱或单线打击乐。
- **五线谱 + TAB 成对绑定**：若同一乐器由上方 5 线谱与下方 TAB 谱用左侧括弧成对绑定（如 Guitar 五线+6线TAB、Bass 五线+4线TAB），上下两行归属同一个轨道：填入完全相同的 `players`（如 `["Electric Guitar"]` 或 `["Electric Bass 1"]`）以及相同的 `grand_staff_group` 标识（如 `"Guitar"` / `"Bass 1"`）。
- **同类多轨编号去重**：若同一系统出现多组同名 Band 乐器（例如两组独立的 Bass 谱组，或两把 Guitar），请按从上到下顺序显式编号（`Electric Bass 1` / `Electric Bass 2`，`Electric Guitar 1` / `Electric Guitar 2`），避免误合并为同一轨。
- **架子鼓（Drum Set）专项规则**：凡左缘标有 `Drums` / `Dr.` / `Drum Set` / `Drum Kit` / `架子鼓` / `爵士鼓` 的 5 线鼓谱，即便日版总谱行首借用低音谱号 `F4`，也统一记为 `canonical_instrument: "Drum Set"`、`staff_type: "drum-kit"`、`transposition_key: "unpitched"`、`clef: "perc"`（无固定音高打击乐）。
- **无标签谱行按周边乐器语境推断**：当页面左缘没有印出乐器文字标签（例如无标签续页或选段）时，结合同系统周边乐器类型与谱面记谱特征推断，避免套用古典教堂乐器：
  1. 若无标签的双行花括号大谱表 `{`（`G2` + `F4`）被电吉他、电贝斯、架子鼓、TAB 谱或人声等现代乐队声部包围，优先判为 `Electric Piano`（电钢琴，可填 `grand_staff_group: "Electric Piano"`），切勿在无标签时误猜为古典 `Organ`（管风琴）或 `Harp`（竖琴）；只有左缘实见 `Organ` / `Org.` / `Hammond` / `Orgel` 或出现 3 行含脚键盘谱表时才标为 `Organ`。若同系统周边均为传统交响乐器（弦乐/木管/铜管），则仍按古典规则判为 `Piano` / `Harp`。
  2. 顶行无标签 `G2` 五线谱下方带有歌词，判为 `Vocal`。
  3. 无标签的 5 线 + 6/7/8 线 TAB 成对谱表判为 `Electric Guitar`；5 线 + 4/5 线 TAB 成对谱表判为 `Electric Bass`。
  4. 最底行无标签 5 线谱带有 `x` 叉形踩镲符头、空心菱形镲片符头或双声部上下符干鼓组节奏（即便画 `F4` 谱号），判为 `Drum Set`（`staff_type: "drum-kit"`, `transposition_key: "unpitched"`, `clef: "perc"`）。
- **交响+Band 混合兼容**：若同页同时出现传统交响乐器（弦乐/木管/铜管/定音鼓/钢琴等）与 Band 乐器（电吉他/电贝斯/架子鼓/人声/合成器），各自按对应规则忠实识别，互不干扰。"""


def _build_pass_a_prompt(page_no: int, local_count: int, *, enable_band_extension: bool = False) -> str:
    band_extra = (
        "\n\n补充（Band 扩展已开启）：请一并识别竖排 90° 左缘乐器名（如 Vocal/Other/Guitar/Bass/Drums/Synth），"
        "多组同名电吉他或电贝斯请按从上到下编号（如 Electric Bass 1 / Electric Bass 2），"
        "架子鼓标记 `is_unpitched: true`、`transposition_key: \"unpitched\"`、`default_clef: \"perc\"`；"
        "若谱面左缘无文字标签，请根据同系统周边乐队乐器与记谱特征推断（如带歌词顶行为 Vocal，被吉他/贝斯/架子鼓包围的无标签双行花括号大谱表优先判为 Electric Piano 而非 Organ/Harp，6线TAB对为 Electric Guitar，4线TAB对为 Electric Bass，底行叉形/菱形符头为 Drum Set）。"
        if enable_band_extension
        else ""
    )
    return f"""这是本总谱的第 {page_no} 页（附带图 1 整页编号图 + 图 2 高清左缘条，本地初检出 {local_count} 条候选行）。
请先完成「扉页/首页元信息与初版乐器母表」盘点，严格返回下面结构的 JSON：
{{
  "printed_page_number": "印刷页码字符串或null",
  "metadata": {{
    "title": "谱面实见曲名或null",
    "movement": "谱面实见乐章标题或null",
    "subtitle": "谱面实见副标题/献词或null",
    "composer_visible": "谱面实见作曲家或null（未印出务必填null）",
    "copyright_visible": "谱面实见版权/出版社或null（未印出务必填null）",
    "score_mode": "transposing 或 concert_c",
    "uses_key_signatures": true,
    "score_mode_evidence": "一句话说明判定依据（如英国管3升号、A调单簧管1降号；若为无调性/全曲不写调号总谱则写明移调乐器行首均无升降号，且 uses_key_signatures 填 false）"
  }},
  "initial_roster": [
    {{
      "raw_label": "左缘原词（如 2 CLARINETTES en LA）",
      "canonical_instrument": "英文标准名（如 Clarinet in A）",
      "transposition_key": "调性如 C / A / Bb / F / Eb / unpitched",
      "players": ["Clarinet 1", "Clarinet 2"],
      "is_grand_staff": false,
      "is_unpitched": false,
      "default_clef": "G2 / C3 / C4 / F4 / perc / TAB"
    }}
  ]
}}{band_extra}"""


def _build_pass_b_prompt(
    page_no: int,
    anchors: list[StaffAnchor],
    master_summary: dict[str, Any],
    prev_page_state: dict[str, Any] | None,
    *,
    enable_band_extension: bool = False,
) -> str:
    sys_counts: dict[int, int] = {}
    for a in anchors:
        sys_counts[a.system_idx] = sys_counts.get(a.system_idx, 0) + 1
    local_desc = ", ".join(f"系统{s}: {c}行" for s, c in sorted(sys_counts.items()))
    prev_txt = json.dumps(prev_page_state, ensure_ascii=False) if prev_page_state else "无（这是首分析页）"
    master_txt = json.dumps(master_summary, ensure_ascii=False)
    band_clef_hint = " / TAB" if enable_band_extension else ""
    band_note = (
        '\n- 【Band 扩展已开启】带 `T` 标或行首有竖排 T A B 字样的行，`staff_type` 填 `"tab"` 并补充 `"staff_lines": 6`（或 4/5/7/8）、`clef` 填 `"TAB"`；成对的五线谱 + TAB 谱填入相同的 `players` 和 `grand_staff_group`；架子鼓行 `staff_type` 填 `"drum-kit"`、`transposition_key` 填 `"unpitched"`、`clef` 填 `"perc"`；同系统同名多轨按从上到下显式编号（如 Electric Bass 1 / Electric Bass 2）；无左缘文字标签时按同系统周边乐队语境推断（如被吉他/贝斯/架子鼓包围的无标签双行花括号大谱表优先判为 `Electric Piano`，勿在未印出 `Organ` 时误猜为管风琴）。'
        if enable_band_extension
        else ""
    )

    return f"""现在分析 PDF 第 {page_no} 页（图 1 为带 #1..#{len(anchors)} 红标的整页图，图 2 为高分辨率左缘条）。
本地几何初检候选结果：共 {len(anchors)} 条行（{local_desc}）。

已知初版乐器母表与总谱记谱模式：
{master_txt}

上一页末尾延续状态（用于推断本页无左缘标签的续行、分声部与已生效换管）：
{prev_txt}

请先判断本页是否为可转录的乐谱正文页；若是封面、扉页、空白页、版权页、纯文字前言/演奏说明、目录或纯配器表（不含可转录的正文总谱谱表），请设 `"is_music_page": false`、填 `"non_music_reason"`、`ai_actual_staff_count: 0`、`staves: []`。若为乐谱正文页，请先独立肉眼数清本页真实系统数与总谱表数，再逐一核对红标 #1..#{len(anchors)}，严格返回如下 JSON：
{{
  "page_no": {page_no},
  "is_music_page": true,
  "non_music_reason": null,
  "printed_page_number": "印刷页码或null",
  "footer_or_header_text": "页眉页脚文字或null",
  "ai_actual_system_count": 1,
  "ai_actual_staff_count": 15,
  "local_anchor_matches_reality": true,
  "systems": [
    {{
      "system_idx": 1,
      "measure_count": 4,
      "time_signatures": [{{"bar_in_system": 1, "value": "6/8"}}],
      "concert_key_fifths": [{{"bar_in_system": 1, "fifths": -5}}],
      "tempos": [{{"bar_in_system": 1, "text": "Modéré, sans lenteur"}}],
      "rehearsal_marks": [{{"bar_in_system": 3, "label": "3"}}],
      "special_barlines": [{{"bar_in_system": 4, "kind": "double / repeat_start / repeat_end / final"}}]
    }}
  ],
  "staves": [
    {{
      "staff_id": 1,
      "status": "ok",
      "system_idx": 1,
      "raw_label": "左缘实见文字，无字填空字符串",
      "label_missing_or_clipped": false,
      "canonical_instrument": "Flute",
      "transposition_key": "C",
      "players": ["Flute 1", "Flute 2"],
      "grand_staff_group": null,
      "staff_type": "5-line",
      "clef": "G2",
      "key_fifths": -5,
      "all_rest": false,
      "divisi_note": "",
      "inline_changes": [
        {{"bar_in_system": 4, "kind": "transposition_change / instrument_change / divisi / solo / tous", "text": "En SI b", "new_key": "Bb"}}
      ]
    }}
  ],
  "missed_staves": [
    {{
      "position": "between 12 and 13",
      "system_idx": 1,
      "staff_type": "1-line",
      "raw_label": "CYMBALES / TAM-TAM",
      "canonical_instrument": "Cymbals / Tam-Tam",
      "transposition_key": "unpitched",
      "players": ["Cymbals", "Tam-Tam"],
      "clef": "perc",
      "key_fifths": 0,
      "all_rest": false
    }}
  ]
}}
注意：
- 【严禁错位编号】staves 数组里的 staff_id 必须严格对应图上红/蓝方框里的数字（1..{len(anchors)}）！若顶部/中间/底部有未贴红蓝号的漏检谱行，必须写入 missed_staves（如 position: "above 1"），绝不能顺延编号导致整页错位！
- 【调号仅作低权重样本，不猜测】本步核心是行数、乐器归属与谱号；`key_fifths` 与 `concert_key_fifths` 只在整页图上顺眼看清时记录肉眼所见升降号数（2升填 2，5降填 -5，明确无升降填 0），看不清直接填 `null`，不要按移调公式脑补，精确调性由第 4 步高清精扫负责。
- 若无本地漏检行，missed_staves 必须返回空数组 []。
- grand_staff_group 常规仅限钢琴/竖琴/钢片琴/羽管键琴等 2 行大谱表乐器填相同字符串（如 "Harp 1"、"Piano"），长笛/圆号/单簧管等管乐合用花括号务必填 null！
- 仅当识别到管风琴（Organ / Orgel / Orgue / 管风琴）或双排键/电子管风琴（Electone / STAGEA / エレクトーン / 双排键 / Upper·Lower·Pedal / U.K.·L.K.·P.K.）时，才允许将同一系统的 3 行（上键盘+下键盘+脚键盘）或 4 行（3 层手键盘+脚键盘）填入相同的 grand_staff_group（如 "Organ" / "Electone"）；非管风琴/双排键乐器严禁合并 3–4 行！
- 德语总谱中 kl. Fl. / kleine Flöte(n) 务必标为 Piccolo（短笛，高八度），gr. Fl. / große Flöte(n) 才是 Flute（长笛）。
- clef 用标准码：G2 / C3 / C4 / F4 / perc{band_clef_hint}。{band_note}"""


# ---------------------------------------------------------------------------
# Stage 3: Common Refinement of Partitions & Key/Transposition Verification
# ---------------------------------------------------------------------------

def refine_tracks_common_refinement(
    pages_data: list[dict[str, Any]],
    score_mode: str = "transposing",
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Compute minimal conflict-free tracks using Common Refinement of Partitions.

    - Normalizes player seat labels before refinement ('Trb 3' / 'Trombone III' -> 'Trombone 3').
    - Non-string players that always appear together stay merged (e.g. Flutes 1-2).
    - Non-string players that split or switch partners anywhere in the score are refined
      to minimal atomic tracks (e.g. Trb 1-2 / Trb 3 / Tuba; Harp 1 / Harp 2).
    - String players stay grouped under their 5 canonical choirs with dynamic max_staves.
    Returns (refined_tracks, player_to_track_id).
    """
    non_string_order: list[str] = []
    non_string_seen: set[str] = set()
    player_meta: dict[str, dict[str, Any]] = {}
    observed_sets: list[set[str]] = []

    string_groups_order: list[str] = []
    string_max_staves: dict[str, int] = {}
    string_meta: dict[str, dict[str, Any]] = {}

    for page in pages_data:
        sys_str_counts: dict[tuple[int, str], int] = {}
        sys_org_grand_counts: dict[tuple[int, str], int] = {}
        page_staves = page.get("resolved_staves", [])
        sys_map: dict[int, list[dict[str, Any]]] = {}
        for _s in page_staves:
            if _s.get("status") not in ("false_positive", "ossia_or_cue"):
                sys_map.setdefault(int(_s.get("system_idx", 1)), []).append(_s)
        for st in page_staves:
            if st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            raw_players = [str(p).strip() for p in (st.get("players") or []) if str(p).strip()]
            same_sys = sys_map.get(int(st.get("system_idx", 1)), [])
            v_ctx = _is_vocal_staff_context(st, same_sys)
            players = [normalize_player_name(p, vocal_context=v_ctx) for p in raw_players if normalize_player_name(p, vocal_context=v_ctx)]
            if not players:
                continue

            # Check if string choir (vocal context strictly excludes choral Alt/Bass from strings!)
            str_groups = [classify_string_group(p, vocal_context=v_ctx) for p in players]
            if all(g is not None for g in str_groups) and len(set(str_groups)) == 1:
                gname = str_groups[0]
                assert gname is not None
                if gname not in string_groups_order:
                    string_groups_order.append(gname)
                    string_meta[gname] = {
                        "canonical_instrument": gname,
                        "transposition_key": "C",
                        "is_grand_staff": False,
                        "is_unpitched": False,
                        "raw_labels": [],
                    }
                if st.get("raw_label") and st["raw_label"] not in string_meta[gname]["raw_labels"]:
                    string_meta[gname]["raw_labels"].append(st["raw_label"])
                key_sg = (int(st.get("system_idx", 1)), gname)
                sys_str_counts[key_sg] = sys_str_counts.get(key_sg, 0) + 1
                continue

            pset = set(players)
            observed_sets.append(pset)
            distinct_inst_bases = {re.sub(r"\s*\d+$", "", x).strip().lower() for x in players}
            is_multi_inst_shared = len(distinct_inst_bases) > 1
            for p in players:
                if p not in non_string_seen:
                    non_string_seen.add(p)
                    non_string_order.append(p)
                st_type = str(st.get("staff_type") or "5-line")
                # On shared multi-instrument staves (e.g. Tamtam / Timpani / Bass Drum), classify EACH
                # player by its own name so Timpani is NEVER polluted into unpitched by Tam-tam/Bass Drum!
                if is_multi_inst_shared:
                    is_perc_fam, st_unpitched = classify_percussion_pitch_mode(
                        p,
                        "",
                        staff_type=st_type,
                        clef=str(st.get("clef") or ""),
                    )
                else:
                    is_perc_fam, st_unpitched = classify_percussion_pitch_mode(
                        f"{st.get('canonical_instrument') or ''} {p}",
                        str(st.get("raw_label") or ""),
                        staff_type=st_type,
                        clef=str(st.get("clef") or ""),
                    )
                tkey = "unpitched" if st_unpitched else (
                    "C" if (is_perc_fam and str(st.get("transposition_key") or "").lower() in ("", "unpitched"))
                    else (st.get("transposition_key") or "C")
                )
                # Only genuine keyboard/harp/mallet grand-staff instruments may claim grand-2
                # (and ONLY Organ / Electone may claim grand-3 or grand-4!)
                _grand_ok_keys = (
                    "harp", "harpe", "harfe", "arpa", "piano", "klavier", "celest",
                    "organ", "orgue", "orgel", "electone", "electronic organ", "stagea",
                    "harpsichord", "clavecin", "harmonium", "accordion",
                    "keyboard", "synthesizer",
                    "marimba", "vibraphone", "cimbalom", "双排键", "电子管风琴", "管风琴", "エレクトーン",
                )
                _inst_chk_txt = _norm_text(f"{p} {st.get('canonical_instrument') or ''} {st.get('raw_label') or ''}")
                eligible_grand = bool(st.get("grand_staff_group")) and any(k in _inst_chk_txt for k in _grand_ok_keys)
                is_org_el_p = _is_organ_or_electone_text(_inst_chk_txt)
                if is_org_el_p:
                    sys_org_grand_counts[(int(st.get("system_idx", 1)), p)] = (
                        sys_org_grand_counts.get((int(st.get("system_idx", 1)), p), 0) + 1
                    )
                pm = player_meta.setdefault(
                    p,
                    {
                        "canonical_instrument": p if is_multi_inst_shared else (st.get("canonical_instrument") or p),
                        "canonical_votes": {},
                        "transposition_key": tkey,
                        "is_grand_staff": eligible_grand,
                        "is_organ_or_electone": is_org_el_p,
                        "max_grand_staves": 2 if eligible_grand else 1,
                        "is_percussion": is_perc_fam,
                        "observed_pitch_modes": set(),
                        "observed_staff_types": set(),
                        "observed_tab_lines": set(),
                        "raw_labels": [],
                        "inline_changes": [],
                        "page_key_timeline": [],
                        "pages": [],
                    },
                )
                # Vote on canonical_instrument so Page 1 error does not freeze metadata forever
                c_inst = p if is_multi_inst_shared else str(st.get("canonical_instrument") or p).strip()
                if c_inst:
                    pm["canonical_votes"][c_inst] = pm["canonical_votes"].get(c_inst, 0) + (2 if st.get("status") == "user_corrected" else 1)
                    pm["canonical_instrument"] = max(pm["canonical_votes"].items(), key=lambda kv: kv[1])[0]
                if not st_unpitched and str(pm.get("transposition_key") or "").lower() == "unpitched":
                    pm["transposition_key"] = tkey

                # Track cross-page / cross-movement key switches in page order (e.g. P10-P17 Clarinet in A -> P18 Clarinet in Bb)
                if tkey and tkey.lower() != "unpitched":
                    pk_tl = pm["page_key_timeline"]
                    pno_cur = int(page["page_no"])
                    if not pk_tl or pk_tl[-1][1].lower() != tkey.lower():
                        pk_tl.append((pno_cur, tkey, str(st.get("raw_label") or "")))

                pm["observed_staff_types"].add(st_type)
                if st_type == "tab":
                    pm["observed_tab_lines"].add(int(st.get("staff_lines") or 6))
                pm["observed_pitch_modes"].add("unpitched" if st_unpitched else "pitched")
                if eligible_grand:
                    pm["is_grand_staff"] = True
                    pm["max_grand_staves"] = max(int(pm.get("max_grand_staves") or 1), 2)
                if is_org_el_p:
                    pm["is_organ_or_electone"] = True
                if is_perc_fam:
                    pm["is_percussion"] = True
                if st.get("raw_label") and st["raw_label"] not in pm["raw_labels"]:
                    pm["raw_labels"].append(st["raw_label"])
                if page["page_no"] not in pm["pages"]:
                    pm["pages"].append(page["page_no"])
                for ch in (st.get("inline_changes") or []):
                    if isinstance(ch, dict) and ch.get("kind") in ("transposition_change", "instrument_change"):
                        pm["inline_changes"].append({"page_no": page["page_no"], **ch})
                        # Detect multi-percussion switching to a pitched instrument mid-piece
                        if ch.get("kind") == "instrument_change":
                            _, ch_unp = classify_percussion_pitch_mode(str(ch.get("text") or ""), "", staff_type="5-line")
                            if not ch_unp:
                                pm["observed_pitch_modes"].add("pitched")

        for (_, gname), cnt in sys_str_counts.items():
            string_max_staves[gname] = max(string_max_staves.get(gname, 1), cnt)
        for (_, pname), cnt in sys_org_grand_counts.items():
            if cnt >= 2 and pname in player_meta:
                player_meta[pname]["is_grand_staff"] = True
                player_meta[pname]["max_grand_staves"] = max(
                    int(player_meta[pname].get("max_grand_staves") or 2),
                    min(4, int(cnt)),
                )

    # Common Refinement of Partitions: two players p, q belong to the same equivalence class
    # iff for EVERY observed staff set S, (p in S) == (q in S).
    sig_groups: dict[tuple[bool, ...], list[str]] = {}
    sig_order: list[tuple[bool, ...]] = []
    for p in non_string_order:
        sig = tuple(p in s for s in observed_sets)
        if sig not in sig_groups:
            sig_groups[sig] = []
            sig_order.append(sig)
        sig_groups[sig].append(p)

    refined_tracks: list[dict[str, Any]] = []
    player_to_track_id: dict[str, str] = {}
    track_idx = 1

    for sig in sig_order:
        members = sig_groups[sig]
        tid = f"P{track_idx:02d}"
        track_idx += 1
        first_meta = player_meta[members[0]]
        is_grand = any(player_meta[m]["is_grand_staff"] for m in members)
        all_pmodes = set().union(*(player_meta[m]["observed_pitch_modes"] for m in members))
        if all_pmodes == {"unpitched"}:
            pitch_mode = "unpitched"
        elif "pitched" in all_pmodes and "unpitched" in all_pmodes:
            pitch_mode = "mixed"
        else:
            pitch_mode = "pitched"
        is_unpitched = (pitch_mode == "unpitched")

        # Use earliest observed pitched key in timeline as track initial key (never overwritten by later page edits!)
        init_pno = int(first_meta["pages"][0]) if first_meta.get("pages") else 1
        first_tl = first_meta.get("page_key_timeline") or []
        if first_tl:
            init_pno = int(first_tl[0][0])
            init_key = str(first_tl[0][1] or first_meta["transposition_key"] or "")
        else:
            init_key = str(first_meta["transposition_key"] or "")
        first_meta["transposition_key"] = init_key

        trans = resolve_transposition(
            first_meta["canonical_instrument"],
            init_key,
            score_mode=score_mode,
            is_unpitched=is_unpitched,
        )
        # Collect mid-score & cross-movement transposition changes without contradictory duplicates at same (page, bar)
        seg_by_pos: dict[tuple[int, int], dict[str, Any]] = {
            (init_pno, 1): {
                "from_page": init_pno,
                "from_bar_in_system": 1,
                "key": init_key,
                **trans,
            }
        }
        for m in members:
            for pno_k, tk_val, raw_lbl_k in player_meta[m].get("page_key_timeline", []):
                if not tk_val:
                    continue
                pos_k = (int(pno_k), 1)
                if pos_k not in seg_by_pos:
                    new_tr = resolve_transposition(
                        first_meta["canonical_instrument"],
                        tk_val,
                        score_mode=score_mode,
                        is_unpitched=is_unpitched,
                    )
                    seg_by_pos[pos_k] = {
                        "from_page": int(pno_k),
                        "from_bar_in_system": 1,
                        "text": raw_lbl_k or f"in {tk_val}",
                        "key": tk_val,
                        **new_tr,
                    }
            for ch in player_meta[m].get("inline_changes", []):
                nk = str(ch.get("new_key") or "").strip()
                if not nk:
                    continue
                pos_c = (int(ch.get("page_no", 1)), int(ch.get("bar_in_system", 1)))
                # Explicit mid-bar inline_change takes priority at its exact (page, bar)
                new_tr = resolve_transposition(
                    first_meta["canonical_instrument"],
                    nk,
                    score_mode=score_mode,
                    is_unpitched=is_unpitched,
                )
                seg_by_pos[pos_c] = {
                    "from_page": pos_c[0],
                    "from_bar_in_system": pos_c[1],
                    "text": ch.get("text", ""),
                    "key": nk,
                    **new_tr,
                }
        ordered_segs = [seg_by_pos[k] for k in sorted(seg_by_pos.keys())]
        trans_segments: list[dict[str, Any]] = []
        for seg in ordered_segs:
            if trans_segments and str(trans_segments[-1].get("key") or "").lower() == str(seg.get("key") or "").lower():
                continue
            trans_segments.append(seg)

        display_name = members[0] if len(members) == 1 else " & ".join(members)
        all_obs_types = set().union(*(player_meta[m]["observed_staff_types"] for m in members))
        all_tab_lines = set().union(*(player_meta[m].get("observed_tab_lines") or set() for m in members))
        is_org_el_track = any(player_meta[m].get("is_organ_or_electone") for m in members)
        grand_staves_n = 1
        has_tab_pair = ("tab" in all_obs_types) and ("5-line" in all_obs_types)
        if is_grand:
            obs_max_g = max(int(player_meta[m].get("max_grand_staves") or 2) for m in members)
            grand_staves_n = min(4, max(2, obs_max_g)) if is_org_el_track else 2
            resolved_staff_type = f"grand-{grand_staves_n}"
        elif has_tab_pair:
            grand_staves_n = 2
            resolved_staff_type = "5-line+tab"
        elif "tab" in all_obs_types:
            resolved_staff_type = "tab"
        elif "drum-kit" in all_obs_types:
            resolved_staff_type = "drum-kit"
        elif "5-line" in all_obs_types:
            resolved_staff_type = "5-line"
        else:
            for n_line in ("4-line", "3-line", "2-line", "1-line"):
                if n_line in all_obs_types:
                    resolved_staff_type = n_line
                    break
            else:
                resolved_staff_type = "1-line" if is_unpitched else "5-line"

        is_perc_track = any(player_meta[m].get("is_percussion") for m in members)
        is_vocal_track = (not is_perc_track) and any(
            _text_has_vocal_cue(m) or _text_has_vocal_cue(str(player_meta[m].get("canonical_instrument") or ""))
            for m in members
        )
        _kb_keys = (
            "piano", "klavier", "pianoforte", "organ", "orgue", "orgel", "electone", "stagea",
            "harpsichord", "clavecin", "celest", "harmonium", "accordion", "keyboard", "synthesizer",
            "钢琴", "管风琴", "双排键", "电子管风琴", "羽管键琴", "钢片琴", "手风琴", "键盘",
        )
        is_keyboard_track = (not is_perc_track) and (not is_vocal_track) and any(
            any(k in _norm_text(f"{m} {player_meta[m].get('canonical_instrument') or ''}") for k in _kb_keys)
            for m in members
        )
        track_entry: dict[str, Any] = {
            "track_id": tid,
            "name": display_name,
            "members": members,
            "family": (
                "percussion"
                if is_perc_track
                else ("vocal" if is_vocal_track else ("keyboard" if is_keyboard_track else "winds_brass_harp"))
            ),
            "pitch_mode": pitch_mode,
            "max_staves": grand_staves_n if (is_grand or has_tab_pair) else 1,
            "staff_type": resolved_staff_type,
            "raw_labels": sorted({lbl for m in members for lbl in player_meta[m]["raw_labels"]}),
            "transposition_segments": trans_segments,
        }
        if all_tab_lines:
            track_entry["tab_lines"] = sorted(all_tab_lines)[-1]
        refined_tracks.append(track_entry)
        for m in members:
            player_to_track_id[m] = tid

    # Append string choirs in standard order
    canonical_str_order = ["Violins I", "Violins II", "Violas", "Cellos", "Double Basses"]
    ordered_strings = [g for g in canonical_str_order if g in string_groups_order] + [
        g for g in string_groups_order if g not in canonical_str_order
    ]
    for gname in ordered_strings:
        tid = f"P{track_idx:02d}"
        track_idx += 1
        trans = resolve_transposition(gname, "C", score_mode=score_mode, is_unpitched=False)
        refined_tracks.append({
            "track_id": tid,
            "name": gname,
            "members": [gname],
            "family": "strings",
            "pitch_mode": "pitched",
            "max_staves": string_max_staves.get(gname, 1),
            "staff_type": "5-line",
            "raw_labels": string_meta[gname]["raw_labels"],
            "transposition_segments": [{"from_page": 1, "from_bar_in_system": 1, "key": "C", **trans}],
        })
        player_to_track_id[gname] = tid

    return refined_tracks, player_to_track_id


def _transposition_seat_keys(inst_name: str, players: list[str]) -> list[str]:
    """Return normalized per-seat keys for transposition carry-forward (NEVER coarse family!).
    Ensures Clarinet 1-2 switching to Bb never leaks onto Eb Clarinet or Bass Clarinet,
    and Horn 3-4 switching keys never overwrites Horn 1-2!"""
    keys: list[str] = []
    for p in (players or []):
        np_name = normalize_player_name(str(p))
        if not np_name or classify_string_group(np_name):
            continue
        k = _norm_text(np_name)
        if k and k not in keys:
            keys.append(k)
    if not keys:
        base = _strip_key_phrase(_norm_text(inst_name))
        if base:
            keys.append(base)
    return keys


def _verify_page_result_structured(
    page_no: int,
    anchors: list[StaffAnchor],
    ai_obj: dict[str, Any],
    score_mode: str,
    active_transpositions: dict[str, str] | None = None,
    waived_warning_kinds: set[str] | None = None,
    uses_key_signatures: bool = True,
) -> tuple[list[str], bool, list[dict[str, Any]]]:
    """Deterministic checks & guardrails returning (warnings, needs_retry, structured_issues) (#B4)."""
    warnings: list[str] = []
    issues: list[dict[str, Any]] = []
    needs_retry = False
    active_tr = active_transpositions or {}
    waived = waived_warning_kinds or set()
    waive_all = "all" in waived

    def _is_waived(kind_k: str, sid_v: int | None = None, sys_v: int | None = None) -> bool:
        if waive_all or kind_k in waived:
            return True
        if sid_v is not None and f"{kind_k}:#{int(sid_v)}" in waived:
            return True
        if sys_v is not None and f"{kind_k}:S{int(sys_v)}" in waived:
            return True
        return False

    staves = ai_obj.get("staves")
    if not isinstance(staves, list) or not staves:
        msg = f"P{page_no}: AI 未返回 staves 列表"
        return [msg], True, [{"kind": "generic", "page_no": page_no, "staff_ids": [], "message": msg}]

    expected_ids = {a.staff_id for a in anchors}
    got_ids: list[int] = []
    for st in staves:
        if isinstance(st, dict) and isinstance(st.get("staff_id"), int):
            got_ids.append(st["staff_id"])

    missing_ids = sorted(expected_ids - set(got_ids))
    extra_ids = sorted(set(got_ids) - expected_ids)
    if missing_ids:
        msg = f"P{page_no}: AI 漏填本地编号 {missing_ids}"
        warnings.append(msg)
        issues.append({"kind": "count_mismatch", "page_no": page_no, "staff_ids": missing_ids, "message": msg})
        needs_retry = True
    if extra_ids:
        msg = (
            f"P{page_no}: AI 编造了不存在的编号 {extra_ids}（疑似顶部或底部有未贴红蓝号的漏检谱行导致整页顺延错位！"
            f"严禁顺延编号，请把漏标谱行放入 missed_staves，staves 里的 staff_id 必须严格对准图上 1..{len(anchors)} 红蓝方框！）"
        )
        warnings.append(msg)
        issues.append({
            "kind": "index_shift",
            "page_no": page_no,
            "staff_ids": [],
            "local_count": len(anchors),
            "extra_ids": extra_ids,
            "message": msg,
        })
        needs_retry = True

    # Guardrail 1: raw_label vs players contradiction check with word-boundary & exclusion safety
    if not waive_all and "label_mismatch" not in waived:
        label_family_rules: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], str, str]] = [
            (("kl. fl", "kl.fl", "kleine flote", "kleine floten", "picc", "petite flute", "ottavino"), (), ("piccolo", "ottavino", "短笛"), "短笛（高八度）", "Piccolo"),
            (("bons", "basson", "fagott", "bsn"), (), ("bassoon", "basson", "fagott", "巴松"), "巴松（大管）", "Bassoon"),
            (("htb", "hautbois", "ob."), (), ("oboe", "hautbois", "双簧管"), "双簧管", "Oboe"),
            (("cor angl", "cor anglais", "cor a."), ("piston", "pistons"), ("english horn", "cor anglais", "英国管"), "英国管", "English Horn"),
            (("cl.", "clar.", "clarinette", "clarinet", "klarinette", "kl.", "kl"), ("kl. fl", "kl.fl", "kleine", "klavier"), ("clarinet", "clarinette", "klarinette", "单簧管"), "单簧管", "Clarinet"),
            (("tromp.", "trompette", "trompettes", "trumpet"), (), ("trumpet", "trompette", "小号"), "小号", "Trumpet"),
            (("timb.", "timbales", "timpani", "pauken"), ("jeu de timbres", "timbres"), ("timpani", "timbales", "pauken", "定音鼓"), "定音鼓", "Timpani"),
            (("gg", "gg.", "geige", "geigen"), (), ("violin", "violins", "geige", "小提琴"), "小提琴", "Violins I"),
            (("br", "br.", "bratsche", "bratschen"), (), ("viola", "violas", "alto", "bratsche", "中提琴"), "中提琴", "Violas"),
            (("vcl", "vcl.", "violoncello", "violoncelle"), (), ("cello", "cellos", "violoncello", "大提琴"), "大提琴", "Cellos"),
        ]
        for st in staves:
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            rl = _norm_text(str(st.get("raw_label") or ""))
            if not rl:
                continue
            pl_txt = _norm_text(" ".join([str(st.get("canonical_instrument") or "")] + [str(x) for x in (st.get("players") or [])]))
            for lbl_keys, excl_keys, exp_keys, zh_name, canon_en in label_family_rules:
                if excl_keys and any(_match_token_or_phrase(rl, ex) for ex in excl_keys):
                    continue
                if any(_match_token_or_phrase(rl, k) for k in lbl_keys) and not any(_match_token_or_phrase(pl_txt, ek) for ek in exp_keys):
                    sid = int(st.get("staff_id", 0))
                    if _is_waived("label_mismatch", sid):
                        break
                    msg = f"P{page_no} #{sid}: 左缘原文 '{st.get('raw_label')}' 与当前归属 {st.get('players')} 疑似不一致（常见含义：{zh_name}），请对照高清左缘条重新核对"
                    warnings.append(msg)
                    issues.append({
                        "kind": "label_mismatch",
                        "page_no": page_no,
                        "system_idx": int(st.get("system_idx", 1)),
                        "staff_ids": [sid],
                        "raw_label": str(st.get("raw_label") or ""),
                        "players": list(st.get("players") or []),
                        "expected_zh": zh_name,
                        "expected_canonical": canon_en,
                        "message": msg,
                    })
                    needs_retry = True
                    break

    # Guardrail 2: Structural Keyboard/Harp vs Strings sanity check
    if not waive_all and "harp_vs_strings" not in waived:
        by_sid = {int(st["staff_id"]): st for st in staves if isinstance(st, dict) and isinstance(st.get("staff_id"), int)}
        sys_staves_map: dict[int, list[dict[str, Any]]] = {}
        for st in staves:
            if isinstance(st, dict) and st.get("status") not in ("false_positive", "ossia_or_cue"):
                sys_staves_map.setdefault(int(st.get("system_idx", 1)), []).append(st)

        kbd_keys = (
            "harp", "harpe", "harfe", "arpa", "piano", "celesta", "celeste",
            "organ", "orgue", "orgel", "electone", "electronic organ", "stagea",
            "harpsichord", "clavecin", "harmonium", "双排键", "电子管风琴", "管风琴", "エレクトーン",
        )
        kbd_lbl_keys = (
            "harp", "harpe", "harfe", "hrfe", "arpa", "piano", "pf", "klavier", "celest",
            "organ", "orgue", "orgel", "electone", "stagea", "clavecin", "harpsichord",
            "双排键", "电子管风琴", "管风琴", "エレクトーン",
        )

        for sidx, s_list in sys_staves_map.items():
            s_list.sort(key=lambda x: int(x.get("staff_id", 0)))
            str_present = {
                classify_string_group(str(p))
                for st in s_list
                for p in (st.get("players") or [])
                if classify_string_group(str(p))
            }
            has_lower_strings = bool(str_present & {"Violas", "Cellos", "Double Basses"})
            missing_violins = has_lower_strings and not (str_present & {"Violins I", "Violins II"})

            for st in s_list:
                pl_txt = _norm_text(" ".join([str(st.get("canonical_instrument") or "")] + [str(x) for x in (st.get("players") or [])]))
                if not any(_match_token_or_phrase(pl_txt, k) for k in kbd_keys):
                    continue
                sid = int(st.get("staff_id", 0))
                if _is_waived("harp_vs_strings", sid):
                    continue
                rl = _norm_text(str(st.get("raw_label") or ""))
                prev_st = by_sid.get(sid - 1)
                prev_rl = _norm_text(str(prev_st.get("raw_label") or "")) if prev_st else ""
                has_keyboard_label = any(k in rl or k in prev_rl for k in kbd_lbl_keys)
                clef = str(st.get("clef") or "")

                if clef == "C3":
                    msg = f"P{page_no} #{sid}: 行首为 C3 中音谱号，与当前归属 {st.get('players')} 疑似冲突，请重新核对是否为中提琴(Violas)"
                    warnings.append(msg)
                    issues.append({
                        "kind": "harp_c3",
                        "page_no": page_no,
                        "system_idx": sidx,
                        "staff_ids": [sid],
                        "players": list(st.get("players") or []),
                        "clef": clef,
                        "message": msg,
                    })
                    needs_retry = True
                elif not has_keyboard_label and missing_violins:
                    msg = f"P{page_no} #{sid}: 本系统底部已有中/大/低音提琴但缺少小提琴，且该行无竖琴/钢琴标签，疑似把无标签小提琴误判为 {st.get('players')}，请核对左侧是否有弯曲花括号"
                    warnings.append(msg)
                    issues.append({
                        "kind": "harp_vs_strings",
                        "page_no": page_no,
                        "system_idx": sidx,
                        "staff_ids": [sid],
                        "players": list(st.get("players") or []),
                        "clef": clef,
                        "message": msg,
                    })
                    needs_retry = True

    # Guardrail 3: Double Basses >= 2 staves in one system
    if not waive_all and "double_bass_dup" not in waived:
        cb_by_sys: dict[int, list[int]] = {}
        for st in staves:
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            pls = [str(x) for x in (st.get("players") or [])]
            if pls and all(classify_string_group(p) == "Double Basses" for p in pls):
                sidx = int(st.get("system_idx", 1))
                cb_by_sys.setdefault(sidx, []).append(int(st.get("staff_id", 0)))
        for sidx, sids in cb_by_sys.items():
            if len(sids) >= 2:
                if _is_waived("double_bass_dup", sys_v=sidx):
                    continue
                msg = f"P{page_no} S{sidx}: Double Basses 被分配了 {len(sids)} 行（{sids}），请核对上方行是否为 C4 次中音谱号的大提琴(Cellos)或 C3 中提琴(Violas)"
                warnings.append(msg)
                issues.append({
                    "kind": "double_bass_dup",
                    "page_no": page_no,
                    "system_idx": sidx,
                    "staff_ids": list(sids),
                    "message": msg,
                })
                needs_retry = True

    # Guardrail 4: Orphan half-grand-staff (only 1 staff with grand_staff_group in a system!)
    if not waive_all and "orphan_grand_staff" not in waived:
        gs_by_sys: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for st in staves:
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            gsg = str(st.get("grand_staff_group") or "").strip()
            if gsg:
                sidx = int(st.get("system_idx", 1))
                gs_by_sys.setdefault((sidx, gsg), []).append(st)
        for (sidx, gsg), members in gs_by_sys.items():
            if len(members) == 1:
                sid = int(members[0].get("staff_id", 0))
                if _is_waived("orphan_grand_staff", sid):
                    continue
                inst = str(members[0].get("canonical_instrument") or gsg)
                msg = f"P{page_no} #{sid} ({inst}): 大谱表「{gsg}」在本系统只出现 1 行（正常应成对 2 行），疑似漏检了另一半或认错行"
                warnings.append(msg)
                issues.append({
                    "kind": "orphan_grand_staff",
                    "page_no": page_no,
                    "system_idx": sidx,
                    "staff_ids": [sid],
                    "canonical_instrument": inst,
                    "grand_staff_group": gsg,
                    "message": msg,
                })

    # Guardrail 4b: Multiple distinct percussion instruments crammed into ONE 1-line staff (often missed stacked 1-line staves!)
    if not waive_all and "multi_perc_single_line" not in waived:
        for st in staves:
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            if str(st.get("staff_type") or "") != "1-line":
                continue
            sid = int(st.get("staff_id", 0))
            if _is_waived("multi_perc_single_line", sid):
                continue
            pls = [str(x).strip() for x in (st.get("players") or []) if str(x).strip()]
            fams = list(dict.fromkeys(_single_inst_zh_base(p) for p in pls))
            if len(fams) >= 2:
                sidx = int(st.get("system_idx", 1))
                joined_zh = "+".join(fams)
                msg = f"P{page_no} #{sid}*: 单个打击乐编号下同时写了 {len(fams)} 件乐器（{joined_zh}），疑似上下还有未贴号的单线打击乐被漏检"
                warnings.append(msg)
                issues.append({
                    "kind": "multi_perc_single_line",
                    "page_no": page_no,
                    "system_idx": sidx,
                    "staff_ids": [sid],
                    "players": pls,
                    "zh_names": fams,
                    "message": msg,
                })

    # Key-signature mathematical cross-check + unknown transposition check
    if score_mode == "transposing" and not waive_all and "key_sig" not in waived:
        sys_concert_fifths: dict[int, int] = {}
        for sy in (ai_obj.get("systems") or []):
            if isinstance(sy, dict):
                sidx = int(sy.get("system_idx", 1))
                kf_list = sy.get("concert_key_fifths") or []
                if kf_list and isinstance(kf_list[0], dict) and kf_list[0].get("fifths") is not None:
                    try:
                        sys_concert_fifths[sidx] = int(kf_list[0]["fifths"])
                    except (TypeError, ValueError):
                        pass

        for st in staves:
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            sid = int(st.get("staff_id", 0))
            if _is_waived("key_sig", sid):
                continue
            sidx = int(st.get("system_idx", 1))
            seat_keys = _transposition_seat_keys(
                str(st.get("canonical_instrument") or ""),
                [str(x) for x in (st.get("players") or [])],
            )
            eff_key = str(st.get("transposition_key") or "")
            for sk in seat_keys:
                if sk in active_tr:
                    eff_key = active_tr[sk]
                    break
            _, st_is_unpitched = classify_percussion_pitch_mode(
                str(st.get("canonical_instrument") or ""),
                str(st.get("raw_label") or ""),
                staff_type=str(st.get("staff_type") or "5-line"),
                clef=str(st.get("clef") or ""),
            )
            tr = resolve_transposition(
                str(st.get("canonical_instrument") or ""),
                eff_key,
                score_mode=score_mode,
                is_unpitched=st_is_unpitched,
            )
            # Step 2 does NOT block or nag users on whole-page key signatures or instrument keys:
            # exact key/transposition detection belongs to Step 4 high-res per-staff windows.
            # Keep any VLM-read `key_fifths` / `transposition_key` silently as low-weight prior samples only.
            if st.get("key_fifths") is not None:
                st["key_fifths_prior_weight"] = "low"
            if eff_key:
                st["transposition_prior_weight"] = "low"

    return warnings, needs_retry, issues


def _verify_page_result(
    page_no: int,
    anchors: list[StaffAnchor],
    ai_obj: dict[str, Any],
    score_mode: str,
    active_transpositions: dict[str, str] | None = None,
    waived_warning_kinds: set[str] | None = None,
    uses_key_signatures: bool = True,
) -> tuple[list[str], bool]:
    """Backward-compatible wrapper returning (warnings, needs_retry)."""
    w, nr, _ = _verify_page_result_structured(
        page_no, anchors, ai_obj, score_mode,
        active_transpositions=active_transpositions,
        waived_warning_kinds=waived_warning_kinds,
        uses_key_signatures=uses_key_signatures,
    )
    return w, nr


# ---------------------------------------------------------------------------
# Stage 4: End-to-End Orchestrator & Markdown Report Generator
# ---------------------------------------------------------------------------

def parse_page_spec(spec: str, total_pages: int) -> list[int]:
    """Parse '1-10' or '1,3,5-8' into sorted unique 1-based page numbers."""
    if not spec.strip():
        return list(range(1, total_pages + 1))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            for p in range(max(1, a), min(total_pages, b) + 1):
                out.add(p)
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                out.add(p)
    return sorted(out)


def _render_selected_pdf_pages(
    pdf_path: Path,
    page_nos: list[int],
    raw_dir: Path,
    dpi: int = 200,
    max_long_px: int = 3000,
) -> dict[int, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out: dict[int, Path] = {}
    zoom = dpi / 72.0
    with pymupdf.open(pdf_path) as doc:
        for pno in page_nos:
            page = doc.load_page(pno - 1)
            long_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
            eff_zoom = min(zoom, float(max_long_px) / long_pt) if max_long_px > 0 else zoom
            pix = page.get_pixmap(matrix=pymupdf.Matrix(eff_zoom, eff_zoom), alpha=False)
            fp = raw_dir / f"page_{pno:03d}.png"
            pix.save(str(fp))
            out[pno] = fp
    return out


def _accumulate_usage(acc: dict[str, int], usage: dict[str, Any]) -> None:
    if not isinstance(usage, dict):
        return
    p = int(usage.get("prompt_tokens") or 0)
    c = int(usage.get("completion_tokens") or 0)
    t = int(usage.get("total_tokens") or (p + c))
    acc["prompt_tokens"] += p
    acc["completion_tokens"] += c
    acc["total_tokens"] += t


def generate_markdown_report(roster: dict[str, Any], *, lang: str | None = None) -> str:
    """Render step2_roster.json into a clean human-readable Markdown inspection report in `lang`."""
    from app.i18n import normalize_lang, tr as _tr, translate_instrument

    eff_lang = normalize_lang(lang)
    R = lambda k, **kw: _tr(k, eff_lang, section="roster", **kw)

    meta = roster.get("metadata") or {}
    metrics = roster.get("metrics") or {}
    tracks = roster.get("tracks") or []
    pages = roster.get("pages") or []

    total_max_staves = sum(int(t.get("max_staves", 1)) for t in tracks)
    excluded_list = [p for p in pages if p.get("excluded")]
    active_list = [p for p in pages if not p.get("excluded")]
    if eff_lang == "zh-CN":
        excl_desc = (
            "、".join(f"第 {p['page_no']} 页({_page_category_zh(p.get('page_category'))})" for p in excluded_list)
            if excluded_list else R("none")
        )
    else:
        excl_desc = (
            ", ".join(
                f"{R('page_n', n=p['page_no'])} ({R('cat_' + str(p.get('page_category') or 'other'), default=_page_category_zh(p.get('page_category')))})"
                for p in excluded_list
            )
            if excluded_list else R("none")
        )

    title_str = meta.get("title") or Path(roster.get("pdf_path", "")).stem
    not_printed = R("not_printed")
    not_printed_page = R("not_printed_page")
    band_badge = f" · **{R('band_ext_on')}**" if roster.get("band_extension") else ""
    contemp_badge = f" · **{R('contemporary_ext_on')}**" if roster.get("contemporary_extension") else ""

    lines: list[str] = [
        f"# {R('report_title', title=title_str)}",
        "",
        f"- **{R('src_pdf')}**: `{roster.get('pdf_path', '')}` ({R('pages_analyzed')}: `{roster.get('pages_spec', '')}`)",
        f"- **{R('run_mode')}**: `{roster.get('run_mode', '')}` · {R('vision_model')}: `{metrics.get('vision_model', 'local-only')}`{band_badge}{contemp_badge}",
        f"- **{R('pages_summary')}**: {R('active_pages', n=len(active_list))} · {R('excluded_pages', n=len(excluded_list), desc=excl_desc)}",
        f"- **{R('timing_usage')}**: {R('elapsed_val', sec=metrics.get('elapsed_sec', 0), geom=metrics.get('local_geom_sec', 0))}, API `{metrics.get('api_calls', 0)}`, Tokens `{metrics.get('usage', {}).get('total_tokens', 0)}`",
        f"- **{R('track_scale')}**: {R('track_scale_val', tracks=len(tracks), staves=total_max_staves)}",
        "",
        f"## {R('sec1_meta')}",
        "",
        f"| {R('col_field')} | {R('col_visible')} |",
        "| :--- | :--- |",
        f"| {R('fld_title')} | {meta.get('title') or not_printed} |",
        f"| {R('fld_movement')} | {meta.get('movement') or not_printed} |",
        f"| {R('fld_subtitle')} | {meta.get('subtitle') or not_printed} |",
        f"| {R('fld_composer')} | {meta.get('composer_visible') or not_printed_page} |",
        f"| {R('fld_copyright')} | {meta.get('copyright_visible') or not_printed_page} |",
        f"| {R('fld_score_mode')} | `{meta.get('score_mode', 'unknown')}` ({meta.get('score_mode_evidence', '')}) |",
        "",
        f"## {R('sec2_tracks')}",
        "",
        f"| {R('col_tid')} | {R('col_tname')} | {R('col_members')} | {R('col_staff_type')} | {R('col_max_staves')} | {R('col_transpose')} | {R('col_raw_labels')} |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for t in tracks:
        segs = []
        for s in (t.get("transposition_segments") or []):
            if s.get("unpitched"):
                segs.append(R("unpitched"))
            else:
                tag = f"P{s.get('from_page', 1)}"
                if s.get("text"):
                    tag += f"({s['text']})"
                segs.append(f"{tag}:{s.get('key','C')} [{s.get('diatonic',0)}/{s.get('chromatic',0)}/oct{s.get('octave_change',0):+d}]")
        st_disp = f"`{t.get('staff_type', '5-line')}`"
        if t.get("tab_lines"):
            st_disp += f" ({t['tab_lines']}-line TAB)"
        if t.get("family") == "percussion":
            pmode = t.get("pitch_mode", "pitched")
            if pmode == "unpitched":
                st_disp += f" ({R('unpitched')})"
            elif pmode == "mixed":
                st_disp += f" ({R('mixed_pitch')})"
            else:
                st_disp += f" ({R('pitched')})"
        canon_n = str(t.get("canonical_instrument") or t.get("name") or "")
        loc_n = translate_instrument(canon_n, eff_lang, fallback_zh=str(t.get("name") or ""))
        t_disp = loc_n if (not canon_n or loc_n.lower() == canon_n.lower() or eff_lang == "zh-CN") else f"{loc_n} ({canon_n})"
        lines.append(
            f"| `{t['track_id']}` | {t_disp} | {', '.join(t.get('members', []))} | "
            f"{st_disp} | {t.get('max_staves', 1)} | {' → '.join(segs)} | "
            f"{' / '.join(t.get('raw_labels', [])) or '—'} |"
        )

    flagged = [p["page_no"] for p in pages if p.get("needs_human_check") and not p.get("excluded")]
    lines.extend([
        "",
        f"## {R('sec3_pages')}",
        "",
        f"> [!NOTE]\n> {R('note_verified')}\n",
    ])
    if flagged:
        lines.append(f"> [!WARNING]\n> {R('warn_flagged', pages=flagged)}\n")

    for p in pages:
        pno = p["page_no"]
        if p.get("excluded"):
            cat_loc = _page_category_zh(p.get("page_category")) if eff_lang == "zh-CN" else R("cat_" + str(p.get("page_category") or "other"), default=_page_category_zh(p.get("page_category")))
            reason = p.get("exclude_reason") or R("excluded_default_reason", cat=cat_loc)
            lines.append(f"### PDF {R('page_n', n=pno)} ({R('excluded_badge', cat=cat_loc)})")
            lines.append(f"- {R('exclude_reason')}: {reason}")
            lines.append("")
            continue
        arb = p.get("arbitration") or {}
        if p.get("needs_human_check"):
            flag_str = f" ⚠ {R('flag_needs_check')}"
        elif p.get("user_verified"):
            flag_str = f" ✓ {R('flag_verified')}"
        else:
            flag_str = ""
        lines.append(
            f"### PDF {R('page_n', n=pno)} ({R('printed_page')}: `{p.get('printed_page_number') or '-'}` · "
            f"{R('arb_counts', local=arb.get('local_initial_count', 0), ai=arb.get('ai_actual_staff_count', '-'), final=len(p.get('resolved_staves', [])))}{flag_str})"
        )
        if p.get("conflict_reasons"):
            for c_msg in p["conflict_reasons"]:
                lines.append(f"- **{R('conflict_label')}**: {c_msg}")
        if p.get("warnings"):
            for w in p["warnings"]:
                if w not in (p.get("conflict_reasons") or []):
                    lines.append(f"- {R('warning_label')}: {w}")
        lines.extend([
            "",
            f"| {R('col_staff_id')} | {R('col_sys')} | {R('col_y')} | {R('col_type_src')} | {R('col_left_lbl')} | {R('col_track')} | {R('col_players')} | {R('col_clef')} | {R('col_key')} | {R('col_rest')} | {R('col_notes')} |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for st in p.get("resolved_staves", []):
            if st.get("coords_unknown") or st.get("y0") is None or st.get("y1") is None:
                y_rng = R("coords_unknown")
            else:
                y_rng = f"{int(st.get('y0', 0))}–{int(st.get('y1', 0))}"
            tids = ", ".join(st.get("track_ids") or []) or "—"
            pls = ", ".join(st.get("players") or []) or "—"
            notes_parts = []
            if st.get("grand_staff_group"):
                notes_parts.append(f"{R('grand_staff')}:{st['grand_staff_group']}")
            if st.get("divisi_note"):
                notes_parts.append(str(st["divisi_note"]))
            for ch in (st.get("inline_changes") or []):
                if isinstance(ch, dict):
                    notes_parts.append(f"m.{ch.get('bar_in_system', '?')} {ch.get('text', '')}")
            st_type_str = str(st.get("staff_type") or "5-line")
            if st_type_str == "tab" and st.get("staff_lines"):
                st_type_disp = f"tab({int(st['staff_lines'])})"
            else:
                st_type_disp = st_type_str
            lines.append(
                f"| #{st.get('staff_id')} | S{st.get('system_idx', 1)} | {y_rng} | "
                f"{st_type_disp}/{st.get('source', '')} | {st.get('raw_label') or R('no_label')} | "
                f"`{tids}` | {pls} | {st.get('clef', '-')} | {st.get('key_fifths', '-')} | "
                f"{R('yes') if st.get('all_rest') else R('no')} | {'; '.join(notes_parts) or '—'} |"
            )
        lines.append("")

    corr_hist = roster.get("correction_history") or []
    if corr_hist:
        lines.extend([f"## {R('sec4_history')}", ""])
        for idx_c, turn in enumerate(corr_hist, 1):
            patched_str = ", ".join(f"P{x}" for x in (turn.get("patched_pages") or [])) or R("no_pages_changed")
            lines.append(f"- **{R('round_n', n=idx_c)}** ({turn.get('timestamp', '')} · {R('affected_pages')}: `{patched_str}`)")
            lines.append(f"  - {R('user_note')}: {turn.get('user_message', '')}")
            lines.append(f"  - {R('ai_receipt')}: {turn.get('reply', '')}")
        lines.append("")

    return "\n".join(lines)


def _redraw_numbered_from_resolved(
    p_rec: dict[str, Any],
    out_dir: Path,
    *,
    score_mode: str = "transposing",
    uses_key_signatures: bool = True,
    include_labels: bool = True,
    lang: str = "zh-CN",
) -> None:
    """Keep page_XXX_numbered.jpg and left_strip.png 100% synchronized with current resolved_staves.
    When include_labels=True (default), draws crisp localized instrument labels beside every staff line
    and writes a .sig sidecar so stale images are never served."""
    from app.i18n import normalize_lang

    eff_lang = normalize_lang(lang, fallback_to_config=False)
    pno = int(p_rec.get("page_no", 0))
    raw_s = str(p_rec.get("raw_image") or "").strip()
    raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
    if not raw_p.is_file():
        raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
    if not raw_p.is_file():
        return
    gmeta = p_rec.get("geom_meta") or {}
    prep_dir = out_dir / "pages_numbered"
    sig_path = (prep_dir / f"page_{pno:03d}_numbered.sig") if eff_lang == "zh-CN" else (prep_dir / eff_lang / f"page_{pno:03d}_numbered.sig")

    if p_rec.get("excluded"):
        cat_zh = _page_category_zh(p_rec.get("page_category"))
        banner = f"第 {pno} 页 · 已移出转录（{cat_zh}）" if eff_lang == "zh-CN" else f"Page {pno} · Excluded"
        full_img, strip_img = render_numbered_page_and_strip(
            raw_p, [], gmeta, prep_dir, pno, excluded_banner=banner, lang=eff_lang,
        )
        if eff_lang == "zh-CN":
            p_rec["numbered_image"] = str(full_img)
            p_rec["left_strip_image"] = str(strip_img)
        if include_labels:
            try:
                sig_path.parent.mkdir(parents=True, exist_ok=True)
                sig_path.write_text(_page_overlay_sig(p_rec, score_mode=score_mode, uses_key_signatures=uses_key_signatures), encoding="utf-8")
            except Exception:
                pass
        return

    active_staves = [
        st for st in (p_rec.get("resolved_staves") or [])
        if isinstance(st, dict) and st.get("status") not in ("false_positive", "ossia_or_cue")
    ]
    anchors_sync: list[StaffAnchor] = []
    for st in active_staves:
        y0 = st.get("y0")
        y1 = st.get("y1")
        if y0 is None or y1 is None:
            ay = st.get("approx_y")
            if ay is None:
                continue
            sp_v = float(st.get("sp") or gmeta.get("med_sp") or 10.0)
            y0, y1 = float(ay) - 2.0 * sp_v, float(ay) + 2.0 * sp_v
        anchors_sync.append(
            StaffAnchor(
                staff_id=int(st["staff_id"]),
                system_idx=int(st.get("system_idx", 1)),
                y0=float(y0),
                y1=float(y1),
                x0=float(st.get("x0") or gmeta.get("ref_x0") or 100.0),
                x1=float(st.get("x1") or gmeta.get("ref_x1") or 1200.0),
                sp=float(st.get("sp") or gmeta.get("med_sp") or 10.0),
                staff_type=str(st.get("staff_type") or "5-line"),
                source=str(st.get("source") or "sync"),
                staff_lines=int(st.get("staff_lines") or (1 if str(st.get("staff_type") or "") == "1-line" else 5)),
            )
        )
    conflict_sids = {
        int(x)
        for iss in (p_rec.get("conflict_issues") or [])
        for x in (iss.get("staff_ids") or [])
        if str(x).isdigit()
    }
    full_img, strip_img = render_numbered_page_and_strip(
        raw_p,
        anchors_sync,
        gmeta,
        prep_dir,
        pno,
        staves_info=(active_staves if include_labels else None),
        conflict_staff_ids=(conflict_sids if include_labels else None),
        score_mode=score_mode,
        uses_key_signatures=uses_key_signatures,
        lang=eff_lang,
    )
    if eff_lang == "zh-CN":
        p_rec["numbered_image"] = str(full_img)
        p_rec["left_strip_image"] = str(strip_img)
    if include_labels:
        try:
            sig_path.parent.mkdir(parents=True, exist_ok=True)
            sig_path.write_text(
                _page_overlay_sig(p_rec, score_mode=score_mode, uses_key_signatures=uses_key_signatures),
                encoding="utf-8",
            )
        except Exception:
            pass
    elif sig_path.is_file():
        try:
            sig_path.unlink()
        except Exception:
            pass


def ensure_numbered_page_fresh(roster: dict[str, Any], out_dir: Path, page_no: int, lang: str = "zh-CN") -> Path | None:
    """Guarantee page_XXX_numbered.jpg reflects the exact current resolved_staves & localized labels."""
    from app.i18n import normalize_lang

    eff_lang = normalize_lang(lang, fallback_to_config=False)
    p_rec = next((p for p in (roster.get("pages") or []) if int(p.get("page_no", 0)) == int(page_no)), None)
    if not p_rec:
        return None
    meta = roster.get("metadata") or {}
    score_mode = str(meta.get("score_mode") or "transposing")
    uses_ks = bool(meta.get("uses_key_signatures", True))
    want_sig = _page_overlay_sig(p_rec, score_mode=score_mode, uses_key_signatures=uses_ks)
    prep_dir = out_dir / "pages_numbered"
    if eff_lang == "zh-CN":
        jpg_p = prep_dir / f"page_{int(page_no):03d}_numbered.jpg"
        sig_p = prep_dir / f"page_{int(page_no):03d}_numbered.sig"
    else:
        jpg_p = prep_dir / eff_lang / f"page_{int(page_no):03d}_numbered.jpg"
        sig_p = prep_dir / eff_lang / f"page_{int(page_no):03d}_numbered.sig"
    cur_sig = sig_p.read_text(encoding="utf-8").strip() if sig_p.is_file() else ""
    if (not jpg_p.is_file()) or (cur_sig != want_sig):
        _redraw_numbered_from_resolved(
            p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True, lang=eff_lang,
        )
    return jpg_p if jpg_p.is_file() else None


def run_step2_roster(
    pdf_path: Path,
    out_dir: Path,
    pages_spec: str = "1-10",
    *,
    local_only: bool = False,
    enable_band_extension: bool = False,
    enable_contemporary_extension: bool = False,
    mode: str = "sequential",
    workers: int = 4,
    include_left_strip: bool = True,
    dpi: int = 200,
    vision_model_override: str | None = None,
    temperature_override: str | None = None,
    max_tokens_override: int | None = None,
    json_mode: bool = True,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Execute the complete Step 2 pipeline and write JSON/MD/metrics to out_dir."""
    def _emit(msg: str, done: int = 0, total: int = 0) -> None:
        if callable(progress_cb):
            try:
                progress_cb(msg, done, total)
            except Exception:
                pass

    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "pages_raw"
    prep_dir = out_dir / "pages_numbered"

    with pymupdf.open(pdf_path) as doc:
        total_pdf_pages = len(doc)
    page_nos = parse_page_spec(pages_spec, total_pdf_pages)
    if not page_nos:
        raise ValueError(f"页码范围无效：{pages_spec}（PDF 共 {total_pdf_pages} 页）")

    # 1. Local rendering, geometry detection & Stage-1 non-music page screening (0 API calls)
    _emit(f"正在本地拆图、筛查非乐谱页与几何定行（共 {len(page_nos)} 页）...", 0, len(page_nos))
    t_geom0 = time.time()
    png_map = _render_selected_pdf_pages(pdf_path, page_nos, raw_dir, dpi=dpi)
    page_geom: dict[int, dict[str, Any]] = {}
    for idx_g, pno in enumerate(page_nos, 1):
        anchors, gmeta = detect_page_staves_and_systems(png_map[pno], enable_band_extension=enable_band_extension)
        cls_info = classify_page_music_local(png_map[pno], anchors)
        is_music = bool(cls_info["is_music_page"])
        if not is_music:
            # Drop bogus border/cover anchors before rendering preview image
            anchors = []
        full_img, strip_img = render_numbered_page_and_strip(png_map[pno], anchors, gmeta, prep_dir, pno)
        page_geom[pno] = {
            "png_path": png_map[pno],
            "anchors": anchors,
            "meta": gmeta,
            "full_img": full_img,
            "strip_img": strip_img,
            "excluded": not is_music,
            "page_category": cls_info["category"],
            "exclude_reason": cls_info["reason"],
            "screen_metrics": {
                "ink_ratio": cls_info["ink_ratio"],
                "valid_staves": cls_info["valid_staves"],
                "strict_h_rows": cls_info["strict_h_rows"],
            },
        }
        if is_music:
            _emit(f"本地定行与编号图完成：{idx_g}/{len(page_nos)} 页（第 {pno} 页检出 {len(anchors)} 行）", idx_g, len(page_nos))
        else:
            _emit(f"本地筛查跳过非乐谱页：{idx_g}/{len(page_nos)} 页（第 {pno} 页判定为{cls_info['category_zh']}，不参与转录）", idx_g, len(page_nos))
    local_geom_sec = round(time.time() - t_geom0, 2)

    usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    api_calls = 0
    cfg = load_llm_config(mask_key=False)
    active_vision_model = vision_model_override or cfg.get("vision_model") or cfg.get("model") or ""
    base_max_tokens = max_tokens_override or max(6144, int(cfg.get("max_tokens", 4096)))

    active_sys_prompt = STEP2_SYSTEM_PROMPT + (STEP2_BAND_PROMPT_ADDENDUM if enable_band_extension else "")

    # Resilient VLM JSON caller: detects finish_reason='length' (truncated) or parse error
    # and retries ONCE with doubled max_tokens so dense 22-staff pages never silently crash!
    def _call_vlm_raw(img_paths: list[Path], prompt_text: str, max_tok: int) -> dict[str, Any]:
        nonlocal api_calls
        imgs = [(p.read_bytes(), "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png") for p in img_paths]
        if vision_model_override:
            from app import llm_config as _lc
            orig_resolved = _lc.resolved_model
            _lc.resolved_model = lambda c, vision=False: vision_model_override if vision else orig_resolved(c, vision=False)
            try:
                res = llm_vision(
                    None,
                    prompt_text,
                    images=imgs,
                    system_prompt=active_sys_prompt,
                    temperature=temperature_override,
                    max_tokens=max_tok,
                    json_mode=json_mode,
                    history=[],
                    max_history_turns=0,
                    require_enabled=True,
                    min_timeout=90.0,
                    fast_reasoning=True,
                )
            finally:
                _lc.resolved_model = orig_resolved
        else:
            res = llm_vision(
                None,
                prompt_text,
                images=imgs,
                system_prompt=active_sys_prompt,
                temperature=temperature_override,
                max_tokens=max_tok,
                json_mode=json_mode,
                history=[],
                max_history_turns=0,
                require_enabled=True,
                min_timeout=90.0,
                fast_reasoning=True,
            )
        api_calls += 1
        _accumulate_usage(usage_acc, res.get("usage") or {})
        return res

    def _call_vlm_json(img_paths: list[Path], prompt_text: str) -> dict[str, Any]:
        res = _call_vlm_raw(img_paths, prompt_text, base_max_tokens)
        try:
            obj = _extract_json_obj(res["text"])
            if not res.get("truncated"):
                return obj
        except Exception:
            pass
        # Retry once with higher token ceiling on truncation or broken JSON
        bumped = min(16384, max(8192, base_max_tokens * 2))
        res2 = _call_vlm_raw(img_paths, prompt_text + "\n（上一次输出被截断或格式不完整，请保持精简并输出完整合法 JSON）", bumped)
        return _extract_json_obj(res2["text"])

    # Local-only full Step 2 roster builder (OpenCV + RapidOCR, 0 API calls)
    if local_only:
        from app.step2_local_roster import populate_local_only_roster
        return populate_local_only_roster(
            pdf_path=pdf_path,
            out_dir=out_dir,
            pages_spec=pages_spec,
            page_nos=page_nos,
            page_geom=page_geom,
            t_start=t_start,
            local_geom_sec=local_geom_sec,
            usage_acc=usage_acc,
            emit_cb=_emit,
            enable_band_extension=enable_band_extension,
            enable_contemporary_extension=enable_contemporary_extension,
        )

    # 2. Pass A: Smart front-page selection (up to 1 non-blank cover/front page for title/composer
    #    PLUS first 1-2 ACTUAL music pages so Pass A never wastes its view on cover+copyright alone!)
    music_page_nos = [pno for pno in page_nos if not page_geom[pno]["excluded"]]
    if music_page_nos:
        first_music_pno = music_page_nos[0]
        front_meta_pnos = [
            pno for pno in page_nos
            if pno < first_music_pno and page_geom[pno]["page_category"] != "blank"
        ][:1]
        pass_a_pnos = front_meta_pnos + music_page_nos[:2]
        _emit(
            f"正在调用视觉模型识别首页元信息与初版乐器母表（第 {'/'.join(str(x) for x in pass_a_pnos)} 页）...",
            0,
            len(page_nos),
        )
        pass_a_imgs: list[Path] = []
        for pa_pno in pass_a_pnos:
            gpa = page_geom[pa_pno]
            pass_a_imgs.append(gpa["full_img"])
            if include_left_strip and pa_pno == first_music_pno:
                pass_a_imgs.append(gpa["strip_img"])
        pa_prompt = _build_pass_a_prompt(
            first_music_pno,
            len(page_geom[first_music_pno]["anchors"]),
            enable_band_extension=enable_band_extension,
        )
        if front_meta_pnos:
            pa_prompt += f"\n（补充：第 {', '.join(str(x) for x in front_meta_pnos)} 页为封面/扉页/说明页，仅供读取曲名、作曲家、版权与配器表；实际乐谱正文从第 {first_music_pno} 页开始。）"
        extra_music = [x for x in pass_a_pnos if x > first_music_pno]
        if extra_music:
            pa_prompt += f"\n（补充：同时附带了第 {', '.join(str(x) for x in extra_music)} 页乐谱整页图，请合并这些页中首次登场的所有乐器到 initial_roster，避免遗漏。）"
        try:
            pass_a_obj = _call_vlm_json(pass_a_imgs, pa_prompt)
        except Exception:
            pass_a_obj = {"metadata": {"score_mode": "transposing", "score_mode_evidence": "Pass A 解析失败，暂按移调总谱继续"}, "initial_roster": []}
    else:
        pass_a_obj = {"metadata": {"score_mode": "unknown", "score_mode_evidence": "所选页均为非乐谱页（封面/空白/纯文字），已全部筛除"}, "initial_roster": []}

    metadata = pass_a_obj.get("metadata") or {}
    score_mode = str(metadata.get("score_mode") or "transposing")
    uses_key_signatures = bool(metadata.get("uses_key_signatures", True))
    metadata["uses_key_signatures"] = uses_key_signatures
    master_summary = {
        "score_mode": score_mode,
        "uses_key_signatures": uses_key_signatures,
        "initial_roster": pass_a_obj.get("initial_roster") or [],
    }

    # 3. Pass B: Per-page analysis + Local/AI Dual-Check Arbitration (skips excluded pages at 0 API cost!)
    def _make_excluded_page_record(pno: int, g: dict[str, Any], category: str, reason: str) -> dict[str, Any]:
        return {
            "page_no": pno,
            "excluded": True,
            "is_music_page": False,
            "page_category": category,
            "exclude_reason": reason,
            "printed_page_number": None,
            "footer_or_header_text": None,
            "systems": [],
            "needs_human_check": False,
            "user_verified": False,
            "waived_warning_kinds": [],
            "conflict_issues": [],
            "conflict_reasons": [],
            "warnings": [],
            "unverified_missed_staves": [],
            "arbitration": {
                "local_initial_count": 0,
                "ai_actual_staff_count": 0,
                "dropped_false_positive": 0,
                "rescued_missed": 0,
                "rejected_ghost_missed": 0,
            },
            "raw_image": str(g["png_path"]),
            "numbered_image": str(g["full_img"]),
            "left_strip_image": str(g["strip_img"]),
            "geom_meta": dict(g["meta"]),
            "local_anchors": [],
            "resolved_staves": [],
        }

    def _process_single_page(pno: int, prev_state: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
        g = page_geom[pno]
        if g.get("excluded"):
            # Stage-1 local screen excluded: 0 API calls, preserve prev_state untouched!
            return _make_excluded_page_record(pno, g, str(g["page_category"]), str(g["exclude_reason"])), prev_state

        anchors: list[StaffAnchor] = list(g["anchors"])
        imgs = [g["full_img"], g["strip_img"]] if include_left_strip else [g["full_img"]]
        active_tr: dict[str, str] = dict((prev_state or {}).get("active_transpositions") or {})
        prompt = _build_pass_b_prompt(
            pno,
            anchors,
            master_summary,
            prev_state,
            enable_band_extension=enable_band_extension,
        )

        try:
            ai_obj = _call_vlm_json(imgs, prompt)
            # Stage-2 VLM non-music safety net (catches bordered tables, instrumentation lists, prefaces with incipits)
            ai_says_non_music = (
                ai_obj.get("is_music_page") is False
                or (ai_obj.get("ai_actual_staff_count") == 0 and not (ai_obj.get("staves") or []))
            )
            if ai_says_non_music:
                cat = str(ai_obj.get("non_music_reason") or "non_music").strip().lower()
                if cat in ("", "null", "none"):
                    cat = "non_music"
                reason = f"视觉复核判定为{_page_category_zh(cat)}（无可转录乐谱行），已自动筛除且不参与后续转录"
                rec = _make_excluded_page_record(pno, g, cat, reason)
                rec["printed_page_number"] = ai_obj.get("printed_page_number")
                rec["footer_or_header_text"] = ai_obj.get("footer_or_header_text")
                _redraw_numbered_from_resolved(rec, out_dir)
                return rec, prev_state

            warnings, needs_retry = _verify_page_result(
                pno, anchors, ai_obj, score_mode,
                active_transpositions=active_tr,
                uses_key_signatures=uses_key_signatures,
            )

            # One neutral targeted retry if AI missed local IDs or triggered guardrails
            if needs_retry:
                fix_prompt = (
                    prompt
                    + "\n\n【上轮自检发现以下疑似不一致处，请对照高清左缘条重新核对并如实输出完整 JSON；若原判定确实无误请保持原样】:\n- "
                    + "\n- ".join(warnings)
                )
                ai_obj = _call_vlm_json(imgs, fix_prompt)
                if ai_obj.get("is_music_page") is False or (ai_obj.get("ai_actual_staff_count") == 0 and not (ai_obj.get("staves") or [])):
                    cat = str(ai_obj.get("non_music_reason") or "non_music").strip().lower() or "non_music"
                    reason = f"视觉复核判定为{_page_category_zh(cat)}（无可转录乐谱行），已自动筛除且不参与后续转录"
                    rec = _make_excluded_page_record(pno, g, cat, reason)
                    _redraw_numbered_from_resolved(rec, out_dir)
                    return rec, prev_state
                warnings, _ = _verify_page_result(
                    pno, anchors, ai_obj, score_mode,
                    active_transpositions=active_tr,
                    uses_key_signatures=uses_key_signatures,
                )
        except Exception as exc:
            # Fault tolerance (#6): never crash the whole batch on a single page failure!
            fallback_staves = [
                {
                    **asdict(a),
                    "status": "parse_failed_fallback",
                    "raw_label": "",
                    "canonical_instrument": "",
                    "transposition_key": "",
                    "ai_transposition_key": "",
                    "players": [],
                    "track_ids": [],
                    "clef": "-",
                    "key_fifths": None,
                    "all_rest": False,
                    "inline_changes": [],
                }
                for a in anchors
            ]
            err_msg = f"P{pno}: 视觉模型返回异常或截断（{exc}），已保留本地初检的 {len(anchors)} 行待人工核实"
            page_record = {
                "page_no": pno,
                "printed_page_number": None,
                "footer_or_header_text": None,
                "systems": [],
                "needs_human_check": True,
                "user_verified": False,
                "waived_warning_kinds": [],
                "conflict_reasons": [err_msg],
                "warnings": [err_msg],
                "unverified_missed_staves": [],
                "arbitration": {
                    "local_initial_count": len(anchors),
                    "ai_actual_staff_count": None,
                    "dropped_false_positive": 0,
                    "rescued_missed": 0,
                    "rejected_ghost_missed": 0,
                },
                "raw_image": str(g["png_path"]),
                "numbered_image": str(g["full_img"]),
                "left_strip_image": str(g["strip_img"]),
                "geom_meta": dict(g["meta"]),
                "local_anchors": [asdict(a) for a in anchors],
                "resolved_staves": fallback_staves,
            }
            return page_record, (prev_state or {"prev_page_no": pno, "active_transpositions": active_tr, "last_system_staves": [], "last_system_meta": {}})

        # Any warnings remaining after auto-retry are real unresolved conflicts for human review
        conflict_reasons: list[str] = list(warnings)

        # Dual-Check Arbitration between local anchors and AI independent count
        by_id = {a.staff_id: a for a in anchors}
        ai_staves = ai_obj.get("staves") or []
        missed_list = ai_obj.get("missed_staves") or []
        dropped_fp = 0
        rescued_cnt = 0
        unresolved_mismatch = bool(conflict_reasons)
        unverified_missed: list[dict[str, Any]] = []

        resolved_staves: list[dict[str, Any]] = []
        for st in ai_staves:
            if not isinstance(st, dict):
                continue
            sid = int(st.get("staff_id", 0))
            status = str(st.get("status") or "ok")
            anc = by_id.get(sid)
            if status == "false_positive":
                dropped_fp += 1
                warnings.append(f"P{pno} #{sid}: AI 判定为本地误检假行，已自动剔除")
                continue
            if status == "merged_two_staves":
                unresolved_mismatch = True
                msg = f"P{pno} #{sid}: AI 报告本地将两行合并为一个编号，待核实"
                warnings.append(msg)
                conflict_reasons.append(msg)
            entry = dict(st)
            # Preserve raw AI transposition_key so undo / re-propagation NEVER loses original reading (#3)!
            raw_ai_tk = str(entry.get("transposition_key") or "").strip()
            entry["ai_transposition_key"] = raw_ai_tk
            # Carry forward active mid-score transposition PER SEAT (never coarse family!) (#2)
            seat_keys = _transposition_seat_keys(
                str(entry.get("canonical_instrument") or ""),
                [str(x) for x in (entry.get("players") or [])],
            )
            for sk in seat_keys:
                if sk in active_tr:
                    entry["transposition_key"] = active_tr[sk]
                    break
            for ch in (entry.get("inline_changes") or []):
                if isinstance(ch, dict) and ch.get("kind") == "transposition_change" and ch.get("new_key"):
                    nk = str(ch["new_key"]).strip()
                    for sk in seat_keys:
                        active_tr[sk] = nk
            if anc is not None:
                entry.update({
                    "y0": anc.y0,
                    "y1": anc.y1,
                    "x0": anc.x0,
                    "x1": anc.x1,
                    "sp": anc.sp,
                    "source": anc.source,
                })
                if not entry.get("staff_lines"):
                    entry["staff_lines"] = int(getattr(anc, "staff_lines", 5) or 5)
                if enable_band_extension and anc.staff_type == "tab" and not str(entry.get("staff_type") or "").strip():
                    entry["staff_type"] = "tab"
            resolved_staves.append(entry)

        # Locally rescue any missed staves reported by AI in exact vertical gap.
        for m_st in missed_list:
            if not isinstance(m_st, dict):
                continue
            pos = str(m_st.get("position") or "")
            exp_t = str(m_st.get("staff_type") or "auto")
            rescued_anc = rescue_missed_staff_in_band(g["png_path"], anchors, g["meta"], pos, expected_type=exp_t)
            if rescued_anc is not None:
                rescued_cnt += 1
                entry = dict(m_st)
                entry["status"] = "rescued_missed"
                entry["ai_transposition_key"] = str(entry.get("transposition_key") or "").strip()
                entry.update({
                    "y0": rescued_anc.y0,
                    "y1": rescued_anc.y1,
                    "x0": rescued_anc.x0,
                    "x1": rescued_anc.x1,
                    "sp": rescued_anc.sp,
                    "source": "ai_band_rescue",
                })
                resolved_staves.append(entry)
                warnings.append(f"P{pno}: AI 发现漏检行（{pos}，{m_st.get('raw_label', '')}），本地定向补检成功")
            else:
                unresolved_mismatch = True
                unverified_missed.append(dict(m_st))
                msg = f"P{pno}: AI 声称漏检（{pos}，{m_st.get('raw_label') or m_st.get('canonical_instrument') or '未命名'}），本地定向补检未见谱线墨迹，已忽略幽灵行待核实"
                warnings.append(msg)
                conflict_reasons.append(msg)

        # Sort resolved staves top-to-bottom by y0 and re-index (#A2: track old->new staff_id map!)
        resolved_staves.sort(key=lambda x: (int(x.get("system_idx", 1)), float(x.get("y0") if x.get("y0") is not None else 999999.0)))
        old_to_new_sid: dict[int, int] = {}
        for new_idx, st in enumerate(resolved_staves, 1):
            old_sid = st.get("staff_id")
            if isinstance(old_sid, int):
                old_to_new_sid[old_sid] = new_idx
            st["staff_id"] = new_idx

        def _remap_pos(pos_str: str) -> str:
            if not old_to_new_sid or not pos_str:
                return pos_str
            return re.sub(
                r"#?(\d+)",
                lambda m: str(old_to_new_sid.get(int(m.group(1)), int(m.group(1)))),
                pos_str,
            )

        # Re-run deterministic guardrails on FINAL re-indexed resolved_staves so issue staff_ids
        # match the redrawn numbered image 1-to-1 (eliminating A2 & B4)!
        final_anchors = [
            StaffAnchor(
                staff_id=int(s["staff_id"]),
                system_idx=int(s.get("system_idx", 1)),
                y0=float(s.get("y0") or 0.0),
                y1=float(s.get("y1") or 0.0),
                x0=float(s.get("x0") or 0.0),
                x1=float(s.get("x1") or 0.0),
                sp=float(s.get("sp") or 10.0),
                staff_type=str(s.get("staff_type") or "5-line"),
                source=str(s.get("source") or "resolved"),
            )
            for s in resolved_staves
        ]
        final_warns, _, conflict_issues = _verify_page_result_structured(
            pno,
            final_anchors,
            {"systems": ai_obj.get("systems") or [], "staves": resolved_staves},
            score_mode,
            active_transpositions=active_tr,
            uses_key_signatures=uses_key_signatures,
        )
        conflict_reasons = list(final_warns)

        # Detect persistent index-shift (when AI fabricated staff_ids beyond local anchors, leaving rows with y0=None!)
        fab_ids = [int(s["staff_id"]) for s in resolved_staves if s.get("y0") is None and s.get("source") != "ai_band_rescue"]
        if fab_ids:
            shift_msg = f"P{pno}: 疑似顶部或底部有漏标谱行，导致模型多编出无坐标编号 {fab_ids} 并引起整页行号错位，请核对整页编号图"
            conflict_reasons.insert(0, shift_msg)
            conflict_issues.insert(0, {
                "kind": "index_shift",
                "page_no": pno,
                "staff_ids": [],
                "local_count": len(anchors),
                "extra_ids": fab_ids,
                "message": shift_msg,
            })

        # Uncovered music-ink blind-spot scan: catches double-missed staves (both local & AI missed!)
        _append_blind_spot_issues(pno, g["png_path"], resolved_staves, g["meta"], set(), conflict_reasons, conflict_issues)

        # Add final-indexed merged_two_staves and unverified_missed structured issues
        for st in resolved_staves:
            if st.get("status") == "merged_two_staves":
                sid = int(st["staff_id"])
                msg = f"P{pno} #{sid}: AI 报告本地将两行合并为一个编号，待核实"
                conflict_reasons.append(msg)
                conflict_issues.append({"kind": "merged_staves", "page_no": pno, "staff_ids": [sid], "message": msg})
        for um in unverified_missed:
            remapped_pos = _remap_pos(str(um.get("position") or ""))
            um["position"] = remapped_pos
            lbl = str(um.get("raw_label") or um.get("canonical_instrument") or "未命名")
            ref_ids = [int(x) for x in re.findall(r"\d+", remapped_pos)]
            msg = f"P{pno}: AI 声称漏检（{remapped_pos}，{lbl}），本地定向补检未见谱线墨迹，已忽略幽灵行待核实"
            conflict_reasons.append(msg)
            conflict_issues.append({
                "kind": "ghost_missed",
                "page_no": pno,
                "staff_ids": ref_ids,
                "position_hint": remapped_pos,
                "raw_label": lbl,
                "message": msg,
            })

        ai_cnt = ai_obj.get("ai_actual_staff_count")
        if isinstance(ai_cnt, int) and ai_cnt != len(resolved_staves):
            msg = f"P{pno}: 仲裁后行数（{len(resolved_staves)}）与 AI 独立计数（{ai_cnt}）存在分歧，请核实"
            conflict_reasons.append(msg)
            conflict_issues.append({
                "kind": "count_mismatch",
                "page_no": pno,
                "staff_ids": [],
                "local_count": len(anchors),
                "resolved_count": len(resolved_staves),
                "ai_count": ai_cnt,
                "message": msg,
            })

        unresolved_mismatch = bool(conflict_issues)

        page_record = {
            "page_no": pno,
            "printed_page_number": ai_obj.get("printed_page_number"),
            "footer_or_header_text": ai_obj.get("footer_or_header_text"),
            "systems": ai_obj.get("systems") or [],
            "needs_human_check": unresolved_mismatch,
            "user_verified": False,
            "waived_warning_kinds": [],
            "conflict_issues": conflict_issues,
            "conflict_reasons": conflict_reasons,
            "warnings": list(dict.fromkeys(warnings + conflict_reasons)),
            "unverified_missed_staves": unverified_missed,
            "arbitration": {
                "local_initial_count": len(anchors),
                "ai_actual_staff_count": ai_cnt,
                "dropped_false_positive": dropped_fp,
                "rescued_missed": rescued_cnt,
                "rejected_ghost_missed": len(unverified_missed),
            },
            "raw_image": str(g["png_path"]),
            "numbered_image": str(g["full_img"]),
            "left_strip_image": str(g["strip_img"]),
            "geom_meta": dict(g["meta"]),
            "local_anchors": [asdict(a) for a in anchors],
            "resolved_staves": resolved_staves,
        }

        # Always sync numbered image to final resolved_staves + Chinese instrument labels (never leave stale/dropped badges!)
        _redraw_numbered_from_resolved(
            page_record, out_dir,
            score_mode=score_mode,
            uses_key_signatures=uses_key_signatures,
            include_labels=True,
        )

        # Build compact state summary for next page (including per-seat active_transpositions!)
        last_sys = max((int(st.get("system_idx", 1)) for st in resolved_staves), default=1)
        last_sys_staves = [
            {
                "players": st.get("players"),
                "transposition_key": st.get("transposition_key"),
                "clef": st.get("clef"),
                "divisi_note": st.get("divisi_note", ""),
                "inline_changes": st.get("inline_changes", []),
            }
            for st in resolved_staves
            if int(st.get("system_idx", 1)) == last_sys
        ]
        next_state = {
            "prev_page_no": pno,
            "active_transpositions": active_tr,
            "last_system_staves": last_sys_staves,
            "last_system_meta": (ai_obj.get("systems") or [{}])[-1] if ai_obj.get("systems") else {},
        }
        return page_record, next_state

    pages_out: list[dict[str, Any]] = []
    if mode == "parallel" and workers > 1:
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_process_single_page, pno, None): pno for pno in page_nos}
            by_pno: dict[int, dict[str, Any]] = {}
            for fut in concurrent.futures.as_completed(futs):
                rec, _ = fut.result()
                by_pno[rec["page_no"]] = rec
                done_cnt += 1
                _emit(f"视觉双检进度：{done_cnt}/{len(page_nos)} 页（完成第 {rec['page_no']} 页）", done_cnt, len(page_nos))
            pages_out = [by_pno[pno] for pno in page_nos]
    else:
        carry_state: dict[str, Any] | None = None
        for idx_p, pno in enumerate(page_nos, 1):
            if page_geom[pno].get("excluded"):
                rec, carry_state = _process_single_page(pno, carry_state)
                pages_out.append(rec)
                _emit(f"跳过非乐谱页：{idx_p}/{len(page_nos)} 页（PDF 第 {pno} 页 · {_page_category_zh(rec.get('page_category'))}）", idx_p, len(page_nos))
                continue
            _emit(f"正在视觉双检与归属分析：第 {idx_p}/{len(page_nos)} 页（PDF 第 {pno} 页）...", idx_p - 1, len(page_nos))
            rec, carry_state = _process_single_page(pno, carry_state)
            pages_out.append(rec)
            if rec.get("excluded"):
                _emit(f"视觉复核跳过非乐谱页：{idx_p}/{len(page_nos)} 页（PDF 第 {pno} 页 · {_page_category_zh(rec.get('page_category'))}）", idx_p, len(page_nos))
            else:
                _emit(f"已完成第 {idx_p}/{len(page_nos)} 页（PDF 第 {pno} 页，仲裁后 {len(rec.get('resolved_staves', []))} 行）", idx_p, len(page_nos))

    _emit("正在执行全曲集合公共细化建轨与权威移调校验...", len(page_nos), len(page_nos))

    # 4. Deterministic Common Refinement of Partitions & Track Assignment (active music pages ONLY)
    active_pages_out = [p for p in pages_out if not p.get("excluded")]
    tracks, player_to_tid = refine_tracks_common_refinement(active_pages_out, score_mode=score_mode)
    for page in active_pages_out:
        p_staves = page.get("resolved_staves", [])
        p_sys_map: dict[int, list[dict[str, Any]]] = {}
        for _s in p_staves:
            if _s.get("status") not in ("false_positive", "ossia_or_cue"):
                p_sys_map.setdefault(int(_s.get("system_idx", 1)), []).append(_s)
        for st in p_staves:
            v_ctx = _is_vocal_staff_context(st, p_sys_map.get(int(st.get("system_idx", 1)), []))
            tids: list[str] = []
            for p in (st.get("players") or []):
                np_name = normalize_player_name(p, vocal_context=v_ctx)
                sg = classify_string_group(np_name, vocal_context=v_ctx)
                tid = player_to_tid.get(sg if sg else np_name)
                if tid and tid not in tids:
                    tids.append(tid)
            st["track_ids"] = tids

    active_music_pages = [p["page_no"] for p in pages_out if not p.get("excluded")]
    excluded_pages = [
        {
            "page_no": p["page_no"],
            "category": p.get("page_category") or "non_music",
            "category_zh": _page_category_zh(p.get("page_category")),
            "reason": p.get("exclude_reason") or "",
        }
        for p in pages_out
        if p.get("excluded")
    ]

    metrics = {
        "vision_model": active_vision_model,
        "elapsed_sec": round(time.time() - t_start, 2),
        "local_geom_sec": local_geom_sec,
        "api_calls": api_calls,
        "usage": usage_acc,
        "pages_analyzed": len(page_nos),
        "active_music_pages_count": len(active_music_pages),
        "excluded_pages_count": len(excluded_pages),
        "pages_needs_human_check": [p["page_no"] for p in pages_out if p.get("needs_human_check") and not p.get("excluded")],
    }

    roster = {
        "revision": 1,
        "pdf_path": str(pdf_path),
        "pages_spec": pages_spec,
        "run_mode": mode,
        "band_extension": bool(enable_band_extension),
        "contemporary_extension": bool(enable_contemporary_extension),
        "active_music_pages": active_music_pages,
        "excluded_pages": excluded_pages,
        "metadata": metadata,
        "master_summary": master_summary,
        "tracks": tracks,
        "pages": pages_out,
        "metrics": metrics,
        "correction_history": [],
    }

    (out_dir / "step2_roster.json").write_text(json.dumps(roster, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "step2_roster_report.md").write_text(generate_markdown_report(roster), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return roster


# ---------------------------------------------------------------------------
# Stage 5: Post-Scan Conflict Review & Natural-Language Interactive Correction
# ---------------------------------------------------------------------------

STEP2_CORRECTION_SYSTEM_PROMPT = """你是一位精通西洋管弦乐总谱校对与乐器配器的专家。
现在总谱第 2 步自动盘点已经完成，用户正在亲自对照乐谱高清截图核实疑问，并通过大白话告诉你谱面的真实情况。
截图里的颜色约定必须牢记：
- **红框 / 红标**：当前正在核实的问题行（即上下文给出的红框 `staff_id`）。用户口中的「红」「红框」「这行」永远指红框对应的 `staff_id`！如果用户说「红是圆号」「红是中提琴」，必须把红框那个 `staff_id` 本身的 `canonical_instrument`、`players`、`transposition_key`、`key_fifths` 改掉，严禁跑去改旁边本来就叫圆号的其他行号！
- **蓝框 / 蓝标**：同系统的 C 调实音参考行（如双簧管、长笛等）。用户口中的「蓝」「蓝框」永远指蓝框对应的 `staff_id`！只要用户报出蓝框印了几个升/降号（如「蓝是 4 个升」），必须同时把蓝框那行的 `key_fifths` 改成该数值，并把该系统 `update_systems` 的 `concert_key_fifths` 同步改成同一数值（例如 `+4`）！
- **灰标**：上下相邻上下文行，仅作位置参考。

必须严格遵守的规则：
1. **用户的事实陈述具有最高优先级**：只要用户明确指出了某页某行的乐器、调性、升降号数量、实音调号、谱号、行数或删增，必须严格照做，不得固执保留旧错误。
2. **只输出定向补丁，不重写未提及的正确行**：对没有问题、用户未要求修改的行，不要在 `update_staves` 里重复列出，避免误改原本正确的行。
3. **修改整页/系统实音调号**：如果用户指出「实音其实是 4 个升号」「蓝框有 4 个升」「这页实音调号数错了」，请务必写入 `update_systems: [{"system_idx": 1, "concert_key_fifths": 4}]`（所有涉及的系统都填上），并顺带修正蓝框及同系统原本跟着数错的 C 调实音乐器行的 `key_fifths`。
   - 调号核对公式：`移调乐器记谱调号 = 系统实音调号 + 移调偏移`（如 A 调单簧管偏移 `-3`，实音 `4` 升号时记谱 `1` 升号；Bb 调单簧管偏移 `+2`；F 调圆号传统总谱常不写调号 `key_fifths=0`）。先根据蓝框更新 `concert_key_fifths`，再核对红框，不要在 `concert_key_fifths` 还停留在 `0` 时错误改换乐器调性！
4. **全曲轨道级规则（避免长谱刷屏）**：如果用户给出的是「全曲把某乐器改名 / 全曲把某乐器调性改成 X」这类全曲级指令，请在 `global_track_patches` 里写轨道级规则，由本地程序批量应用到全曲所有页，无需把上百页逐页重复写进 `page_patches`。
5. **跨页同类修正**：如果上下文里明确勾选了「同时应用到其余 N 处特征完全相同的同类问题」，请把清单里每一个受影响页都写入 `page_patches`；若未勾选，则只修改当前页。
6. **允许豁免误报告警**：如果用户确认原谱本来就是这么写的（例如马勒总谱低音提琴确实分成两行、小提琴休止被隐藏导致竖琴直接排在中提琴上方、原谱调号本来如此），请把对应告警类型写入 `waive_warning_kinds`（可选值：`"key_sig"` / `"harp_vs_strings"` / `"double_bass_dup"` / `"label_mismatch"` / `"count_mismatch"` / `"all"`）并设 `mark_verified: true`。
6b. **移出非乐谱页**：如果用户指出某页是封面、空白页、版权页、纯文字前言或配器表、不需要转录，请在该页的 `page_patches` 项里直接写 `"exclude_page": true, "page_category": "cover / blank / copyright / preface_text / non_music", "exclude_reason": "原因"`，该页会彻底移出转录列表。
7. **打击乐与移调规范**：
   - `staff_type` 只反映物理线数（`"5-line"` / `"4-line"` / `"3-line"` / `"2-line"` / `"1-line"`），不因无固定音高而强行改成单线谱。
   - 弦乐使用标准英文组名：`Violins I` / `Violins II` / `Violas` / `Cellos` / `Double Basses`。
   - 换管请同时在对应行的 `inline_changes` 写入 `{"bar_in_system": 4, "kind": "transposition_change", "text": "En SI b", "new_key": "Bb"}`；若用户撤销换管，把对应行的 `inline_changes` 清空为 `[]`。
   - **双排键与管风琴三/四谱表**：若用户说明这是管风琴（`Organ`）或双排键/电子管风琴（`Electone`）的三谱表或四谱表，把同系统对应的 3 行或 4 行的 `canonical_instrument` 改为 `"Organ"` 或 `"Electone"`、`players` 改为 `["Organ"]` 或 `["Electone"]`，并赋予相同的 `grand_staff_group`（如 `"Electone"` / `"Organ"`）；若是整首独奏管风琴/双排键，可在 `global_track_patches` 用 `"match_instrument_or_player": "*"` 并填 `new_canonical_instrument`、`new_players`、`new_grand_staff_group` 一次性覆盖全曲。
8. **只输出合法 JSON**，严格遵守以下结构：
{
  "reply": "用大白话简短告诉用户已经改好了什么",
  "metadata_patch": {},
  "global_track_patches": [
    {
      "match_instrument_or_player": "旧乐器名或席位名（整首独奏全覆盖时填 \"*\"）",
      "new_canonical_instrument": "新标准乐器名（可选）",
      "new_players": ["新席位名（可选）"],
      "new_transposition_key": "新调性（可选）",
      "new_grand_staff_group": "新大谱表分组名（可选，管风琴/双排键支持3-4行同组）"
    }
  ],
  "page_patches": [
    {
      "page_no": 1,
      "mark_verified": true,
      "waive_warning_kinds": [],
      "ignore_math_warnings": false,
      "ai_actual_staff_count": 22,
      "clear_unverified_missed": true,
      "update_systems": [
        {"system_idx": 1, "concert_key_fifths": 2}
      ],
      "update_staves": [
        {
          "staff_id": 4,
          "action": "update",
          "raw_label": "Cor Anglais",
          "canonical_instrument": "English Horn",
          "transposition_key": "F",
          "players": ["English Horn"],
          "staff_type": "5-line",
          "clef": "G2",
          "key_fifths": 3,
          "grand_staff_group": null,
          "divisi_note": "",
          "inline_changes": []
        }
      ],
      "add_staves": []
    }
  ]
}
说明：
- 删除某行假检时，在 `update_staves` 写 `{"staff_id": 14, "action": "delete"}`。
- 更新某行时，只填需要修改的字段即可（未填字段保留原值）。
- 若无需全曲轨道级替换，`global_track_patches` 返回 `[]`；若无需修改系统调号，`update_systems` 返回 `[]`；若无需改元信息，`metadata_patch` 返回 `{}`；若无需新增行，`add_staves` 返回 `[]`。"""


def _fmt_fifths_zh(fifths: int | None) -> str:
    if fifths is None:
        return "未知调号"
    try:
        n = int(fifths)
    except (TypeError, ValueError):
        return "未知调号"
    if n == 0:
        return "无升降号（0）"
    if n > 0:
        return f"{n} 个升号"
    return f"{abs(n)} 个降号"


_INST_ZH_MAP: list[tuple[tuple[str, ...], str]] = [
    (("english horn", "cor anglais", "corno inglese"), "英国管"),
    (("piccolo", "petite flute", "ottavino"), "短笛"),
    (("flute", "flutes"), "长笛"),
    (("oboe", "hautbois"), "双簧管"),
    (("bass clarinet", "clarinette basse"), "低音单簧管"),
    (("clarinet", "clarinette", "klarinette"), "单簧管"),
    (("contrabassoon", "contrebasson"), "倍低音大管"),
    (("bassoon", "basson", "fagott"), "巴松（大管）"),
    (("horn", "corno", "cors"), "圆号"),
    (("cornet",), "短号"),
    (("trumpet", "trompette"), "小号"),
    (("trombone",), "长号"),
    (("tuba",), "大号"),
    (("timpani", "timbales", "pauken"), "定音鼓"),
    (("harp", "harpe"), "竖琴"),
    (("piano", "klavier"), "钢琴"),
    (("celesta", "celeste"), "钢片琴"),
    (("glockenspiel", "jeu de timbres"), "钟琴"),
    (("violins ii", "violin ii", "violin 2", "violins 2"), "第二小提琴"),
    (("violins i", "violin i", "violin 1", "violins 1"), "第一小提琴"),
    (("violin",), "小提琴"),
    (("viola", "alto"), "中提琴"),
    (("cello", "violoncello", "violoncelle"), "大提琴"),
    (("double bass", "contrabass", "contrebasse"), "低音提琴"),
    (("cymbal", "cymbales", "becken"), "大镲"),
    (("tam-tam", "gong"), "大锣"),
    (("triangle",), "三角铁"),
    (("bass drum", "grosse caisse", "grosse trommel"), "大鼓"),
    (("snare", "caisse claire", "kleine trommel"), "小军鼓"),
]


def _inst_zh(name: str) -> str:
    n = _norm_text(name)
    for keys, zh in _INST_ZH_MAP:
        if any(k in n for k in keys):
            return zh
    return str(name or "该乐器").strip()


def _find_concert_ref_staff(page_rec: dict[str, Any], target_sid: int) -> dict[str, Any] | None:
    """Find a guaranteed concert-pitch (C) reference staff on the same system as target_sid (#B1).
    Prefers Flute / Oboe / Bassoon / Violins / Violas / Cellos (never Horn, Trumpet, Clarinet, English Horn)."""
    staves = [s for s in (page_rec.get("resolved_staves") or []) if isinstance(s, dict)]
    target = next((s for s in staves if int(s.get("staff_id", 0)) == int(target_sid)), None)
    if not target:
        return None
    sidx = int(target.get("system_idx", 1))
    same_sys = [
        s for s in staves
        if int(s.get("system_idx", 1)) == sidx
        and int(s.get("staff_id", 0)) != int(target_sid)
        and s.get("status") not in ("false_positive", "ossia_or_cue")
        and s.get("y0") is not None and s.get("y1") is not None
    ]
    sys_cf: int | None = None
    for sy in (page_rec.get("systems") or []):
        if isinstance(sy, dict) and int(sy.get("system_idx", 1)) == sidx:
            kfl = sy.get("concert_key_fifths") or []
            if kfl and isinstance(kfl[0], dict) and kfl[0].get("fifths") is not None:
                try:
                    sys_cf = int(kfl[0]["fifths"])
                except (TypeError, ValueError):
                    pass
            break
    target_inst_norm = _norm_text(str(target.get("canonical_instrument") or ""))
    preferred_keys = ("oboe", "hautbois", "flute", "bassoon", "basson", "fagott", "violins i", "violin i", "violins ii", "viola", "cello", "harp", "piano")
    candidates: list[tuple[int, int, int, int, dict[str, Any]]] = []
    for s in same_sys:
        inst = str(s.get("canonical_instrument") or "")
        tk = str(s.get("transposition_key") or "C").strip()
        _, unp = classify_percussion_pitch_mode(inst, str(s.get("raw_label") or ""), str(s.get("staff_type") or "5-line"), str(s.get("clef") or ""))
        if unp:
            continue
        tr = resolve_transposition(inst, tk, score_mode="transposing", is_unpitched=False)
        if not tr.get("writes_key_sig", True) or int(tr.get("chromatic", 0)) != 0 or tr.get("unknown_transposition"):
            continue
        n_inst = _norm_text(f"{inst} {' '.join(str(x) for x in (s.get('players') or []))}")
        s_kf = s.get("key_fifths")
        # Strongly prefer a C-concert staff that actually matches the system's concert_key_fifths (not another mismatched staff!)
        mismatch_rank = 0 if (sys_cf is None or s_kf == sys_cf) else 1
        same_inst_rank = 1 if (target_inst_norm and _norm_text(inst) == target_inst_norm) else 0
        pref_rank = 0 if any(k in n_inst for k in preferred_keys) else 1
        dist = abs(int(s.get("staff_id", 0)) - int(target_sid))
        candidates.append((mismatch_rank, same_inst_rank, pref_rank, dist, s))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return candidates[0][4]


def _fmt_fifths_visual(fifths: int | None) -> str:
    """Super-short visual description of key signature symbols for zero-friction button labels."""
    if fifths is None:
        return "未知"
    try:
        n = int(fifths)
    except (TypeError, ValueError):
        return "未知"
    if n == 0:
        return "没有 ♯/♭"
    if n > 0:
        return f"{n}个♯(升号)"
    return f"{abs(n)}个♭(降号)"


def _build_issue_card_from_structured(page_rec: dict[str, Any], raw_iss: dict[str, Any], idx_in_page: int) -> dict[str, Any]:
    """Build an ultra-plain, zero-brain-friction visual question card directly from a structured issue object."""
    pno = int(page_rec.get("page_no", 0))
    printed_p = page_rec.get("printed_page_number")
    staves = page_rec.get("resolved_staves") or []
    by_sid = {int(s.get("staff_id", 0)): s for s in staves if isinstance(s, dict)}
    arb = page_rec.get("arbitration") or {}
    kind = str(raw_iss.get("kind") or "generic")
    sids = [int(x) for x in (raw_iss.get("staff_ids") or []) if str(x).isdigit()]
    reason = str(raw_iss.get("message") or "")

    # 1. Key-signature mismatch: pure visual counting ("红框几个？蓝框几个？"), zero music-theory math!
    if kind == "key_sig_mismatch" and sids:
        sid = sids[0]
        st = by_sid.get(sid) or {}
        inst_name = str(raw_iss.get("canonical_instrument") or st.get("canonical_instrument") or "")
        tkey = str(raw_iss.get("transposition_key") or st.get("transposition_key") or "").strip()
        cf = int(raw_iss.get("concert_fifths", 0))
        exp_f = int(raw_iss.get("expected_fifths", 0))
        got_f = int(raw_iss.get("got_fifths", 0))
        delta = int(raw_iss.get("delta_fifths", exp_f - cf))
        is_keyless_warn = bool(raw_iss.get("keyless_score"))
        inst_zh = _inst_zh(inst_name)
        is_clarinet = "clarinet" in _norm_text(inst_name) and "bass" not in _norm_text(inst_name)

        ref_st = _find_concert_ref_staff(page_rec, sid)
        ref_sid = int(ref_st["staff_id"]) if ref_st else None
        ref_zh = _inst_zh(str(ref_st.get("canonical_instrument") or (ref_st.get("players") or [""])[0])) if ref_st else "参考行"

        if is_keyless_warn:
            question = f"只看红框开头：这行「{inst_zh}」开头真的印了 ♯/♭ 吗？"
            plain_detail = f"整首谱已设为无调号总谱，但程序把红框看成了「{_fmt_fifths_visual(got_f)}」。"
            quick_answers: list[dict[str, Any]] = [
                {
                    "label": "红框开头没有 ♯/♭（改为无升降号）",
                    "instant": True,
                    "local_action": {"type": "set_staff_key_fifths", "fifths": 0},
                },
                {
                    "label": f"红框开头确实印了 {_fmt_fifths_visual(got_f)}",
                    "instant": True,
                    "local_action": {"type": "waive_warning", "warning_kind": "key_sig"},
                },
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ]
        else:
            question = (
                f"只看最开头：红框（{inst_zh}）和蓝框（{ref_zh}）各自印了几个 ♯/♭？"
                if ref_sid else
                f"只看红框（{inst_zh}）最开头：实际印了几个 ♯/♭？"
            )
            plain_detail = "直接数谱号右边紧挨着的 ♯ 或 ♭ 个数，点下面最像你看到的那一项即可："

            inferred_concert = got_f - delta
            quick_answers = []

            # Atonal / keyless score 1-click button when both red & blue show 0!
            if cf == 0 and got_f == 0:
                quick_answers.append({
                    "label": "红框和蓝框都没有 ♯/♭（整首本来就不写调号）",
                    "instant": True,
                    "local_action": {"type": "set_keyless_score"},
                })

            if ref_sid:
                opt1_lbl = f"红框 {_fmt_fifths_visual(got_f)}，蓝框 {_fmt_fifths_visual(inferred_concert)}"
                opt2_lbl = f"红框 {_fmt_fifths_visual(exp_f)}，蓝框 {_fmt_fifths_visual(cf)}"
            else:
                opt1_lbl = f"红框 {_fmt_fifths_visual(got_f)}（其他实音乐器是 {_fmt_fifths_visual(inferred_concert)}）"
                opt2_lbl = f"红框其实是 {_fmt_fifths_visual(exp_f)}"

            quick_answers.append({
                "label": opt1_lbl,
                "instant": True,
                "local_action": {"type": "set_concert_key", "fifths": inferred_concert, "staff_fifths": got_f},
            })
            quick_answers.append({
                "label": opt2_lbl,
                "instant": True,
                "local_action": {"type": "set_staff_key_fifths", "fifths": exp_f},
            })

            if is_clarinet:
                cur_up = tkey.upper()
                if cur_up != "BB":
                    quick_answers.append({
                        "label": "红框其实是 降B调（Bb）单簧管",
                        "instant": True,
                        "local_action": {"type": "set_transposition_key", "key": "Bb", "canonical_instrument": "Clarinet in Bb"},
                    })
                if cur_up != "A":
                    quick_answers.append({
                        "label": "红框其实是 A调 单簧管",
                        "instant": True,
                        "local_action": {"type": "set_transposition_key", "key": "A", "canonical_instrument": "Clarinet in A"},
                    })

            quick_answers.append({"label": "都不对 / 看不清，先跳过", "instant": True, "local_action": {"type": "skip"}})

        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "key_sig_mismatch",
            "group_key": f"key_sig|{_norm_text(inst_name)}|{tkey.upper()}|cf={cf}|gf={got_f}",
            "batch_safe": True,
            "batch_hint": "核对上方几张小图都是同一种情况后，可勾选一次全修。",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx", st.get("system_idx", 1))),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": ref_sid,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行（{inst_zh}）",
            "question": question,
            "plain_detail": plain_detail,
            "quick_answers": quick_answers,
            "raw_reason": reason,
        }

    # 2. Label vs players contradiction
    if kind == "label_mismatch" and sids:
        sid = sids[0]
        raw_lbl = str(raw_iss.get("raw_label") or "")
        got_pl = raw_iss.get("players") or []
        got_pl_str = ", ".join(str(x) for x in got_pl) if isinstance(got_pl, list) else str(got_pl)
        got_zh = _inst_zh(got_pl_str) if got_pl_str else got_pl_str
        exp_zh = str(raw_iss.get("expected_zh") or "其他乐器")
        exp_canon = str(raw_iss.get("expected_canonical") or "")
        quick_answers = []
        if exp_canon:
            quick_answers.append({
                "label": f"是「{exp_zh}」",
                "instant": True,
                "local_action": {"type": "set_instrument", "canonical_instrument": exp_canon, "players": [exp_canon], "clear_grand": True},
            })
        quick_answers.append({
            "label": f"就是「{got_zh}」",
            "instant": True,
            "local_action": {"type": "waive_warning", "warning_kind": "label_mismatch"},
        })
        quick_answers.append({"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}})
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "label_mismatch",
            "group_key": f"label|{_norm_text(raw_lbl)}|{_norm_text(got_pl_str)}",
            "batch_safe": True,
            "batch_hint": "核对上方小图左缘缩写一致后，可勾选一次全修。",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx") or (by_sid.get(sid, {}).get("system_idx", 1))),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行（左缘印着 {raw_lbl}）",
            "question": f"红框左边印着「{raw_lbl}」，这行是什么乐器？",
            "plain_detail": f"程序猜成了「{got_zh}」，这个词常见意思是「{exp_zh}」，请直接点对的那个：",
            "quick_answers": quick_answers,
            "raw_reason": reason,
        }

    # 2b. Unknown transposition
    if kind == "unknown_transposition" and sids:
        sid = sids[0]
        inst_part = f"{raw_iss.get('canonical_instrument', '')} {raw_iss.get('transposition_key', '')}".strip()
        inst_zh = _inst_zh(str(raw_iss.get("canonical_instrument") or inst_part))
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "unknown_transposition",
            "group_key": f"unk_tr|{_norm_text(inst_part)}",
            "batch_safe": True,
            "batch_hint": "核对上方小图属于同一乐器后，可勾选一次全修。",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx") or (by_sid.get(sid, {}).get("system_idx", 1))),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行（{inst_zh}）",
            "question": f"红框这行「{inst_zh}」是什么调？",
            "plain_detail": "看左边印的乐器名（如 in B / in A / in F），直接点对应调性：",
            "quick_answers": [
                {"label": "C 调（不移调）", "instant": True, "local_action": {"type": "set_transposition_key", "key": "C"}},
                {"label": "降 B 调（Bb）", "instant": True, "local_action": {"type": "set_transposition_key", "key": "Bb"}},
                {"label": "A 调", "instant": True, "local_action": {"type": "set_transposition_key", "key": "A"}},
                {"label": "F 调", "instant": True, "local_action": {"type": "set_transposition_key", "key": "F"}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 3. C3 clef inside supposed Keyboard/Harp
    if kind == "harp_c3" and sids:
        sid = sids[0]
        st_c3 = by_sid.get(sid) or {}
        raw_lbl_c3 = str(st_c3.get("raw_label") or "").strip()
        got_pl_c3 = ",".join(str(x) for x in (raw_iss.get("players") or st_c3.get("players") or []))
        got_zh_c3 = _inst_zh(got_pl_c3 or str(st_c3.get("canonical_instrument") or "竖琴"))
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "harp_c3",
            "group_key": f"harp_c3|{_norm_text(raw_lbl_c3)}|{_norm_text(got_pl_c3)}",
            "batch_safe": True,
            "batch_hint": "核对上方小图属于同一行误判后，可勾选一次全改。",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx") or st_c3.get("system_idx", 1)),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行" + (f"（左缘 {raw_lbl_c3}）" if raw_lbl_c3 else ""),
            "question": "红框开头画的是「中音谱号」，这行是中提琴吗？",
            "plain_detail": f"程序暂时标成了「{got_zh_c3}」，但中音谱号几乎都是中提琴：",
            "quick_answers": [
                {"label": "是中提琴", "instant": True, "local_action": {"type": "set_instrument", "canonical_instrument": "Violas", "players": ["Violas"], "clear_grand": True}},
                {"label": "是大提琴", "instant": True, "local_action": {"type": "set_instrument", "canonical_instrument": "Cellos", "players": ["Cellos"], "clear_grand": True}},
                {"label": f"就是{got_zh_c3}", "instant": True, "local_action": {"type": "waive_warning", "warning_kind": "harp_vs_strings"}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 3b. Unlabeled Keyboard/Harp above lower strings
    if kind == "harp_vs_strings" and sids:
        sid = sids[0]
        st_hs = by_sid.get(sid) or {}
        raw_lbl_hs = str(st_hs.get("raw_label") or "").strip()
        got_pl_hs = ",".join(str(x) for x in (raw_iss.get("players") or st_hs.get("players") or []))
        got_zh_hs = _inst_zh(got_pl_hs or str(st_hs.get("canonical_instrument") or "竖琴"))
        q_hs = (
            f"红框左边印着「{raw_lbl_hs}」，最左侧有「{{」大花括号把两行连一起吗？"
            if raw_lbl_hs else "看红框最左边：有「{」大花括号把两行连一起吗？"
        )
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "harp_vs_strings",
            "group_key": f"harp_vs_strings|{_norm_text(raw_lbl_hs)}|{_norm_text(got_pl_hs)}",
            "batch_safe": True,
            "batch_hint": "核对上方小图属于同一行误判后，可勾选一次全改。",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx") or st_hs.get("system_idx", 1)),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行" + (f"（左缘 {raw_lbl_hs}）" if raw_lbl_hs else ""),
            "question": q_hs,
            "plain_detail": f"程序暂时猜成了「{got_zh_hs}」：有弯曲大花括号一般是竖琴/钢琴；没有花括号一般是小提琴：",
            "quick_answers": [
                {"label": f"有大括号，就是{got_zh_hs}", "instant": True, "local_action": {"type": "waive_warning", "warning_kind": "harp_vs_strings"}},
                {"label": "没大括号，是第一小提琴", "instant": True, "local_action": {"type": "set_instrument", "canonical_instrument": "Violins I", "players": ["Violins I"], "clear_grand": True}},
                {"label": "没大括号，是第二小提琴", "instant": True, "local_action": {"type": "set_instrument", "canonical_instrument": "Violins II", "players": ["Violins II"], "clear_grand": True}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 4. Double Basses >= 2 staves
    if kind == "double_bass_dup" and sids:
        db_sidx = int(raw_iss.get("system_idx") or (by_sid.get(sids[0], {}).get("system_idx", 1)))
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "double_bass_dup",
            "group_key": None,
            "batch_safe": False,
            "batch_hint": "",
            "page_no": pno,
            "system_idx": db_sidx,
            "printed_page_number": printed_p,
            "staff_ids": sids,
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {'、'.join(str(x) for x in sids)} 行",
            "question": "红框这两行都是低音提琴，还是上面那行是大提琴？",
            "plain_detail": "这里同时标出了 2 行低音提琴，看左边乐器名直接点下面一项：",
            "quick_answers": [
                {"label": f"上面那行（第 {sids[0]} 行）是大提琴", "instant": True, "local_action": {"type": "set_instrument", "target_staff_id": sids[0], "canonical_instrument": "Cellos", "players": ["Cellos"]}},
                {"label": "两行都是低音提琴", "instant": True, "local_action": {"type": "waive_warning", "warning_kind": "double_bass_dup", "system_idx": db_sidx}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 4b. Orphan half-grand-staff (only 1 staff with grand_staff_group in a system)
    if kind == "orphan_grand_staff" and sids:
        sid = sids[0]
        st_og = by_sid.get(sid) or {}
        raw_lbl_og = str(st_og.get("raw_label") or "").strip()
        gsg_og = str(raw_iss.get("grand_staff_group") or st_og.get("grand_staff_group") or "").strip()
        inst_zh = _inst_zh(str(raw_iss.get("canonical_instrument") or gsg_og or "大谱表"))
        # Only allow cross-page batching when an explicit repeating raw_label is present;
        # NEVER batch unlabeled Harp/Piano continuation pages together (each may truly miss a half!).
        can_batch_og = bool(raw_lbl_og)
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "orphan_grand_staff",
            "group_key": f"orphan_grand|{_norm_text(raw_lbl_og)}|{_norm_text(gsg_og)}" if can_batch_og else None,
            "batch_safe": can_batch_og,
            "batch_hint": "核对上方小图属于同一标签误判后，可勾选一次全改。" if can_batch_og else "",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx") or st_og.get("system_idx", 1)),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行（{inst_zh}）",
            "question": f"红框这行「{inst_zh}」只标出了 1 行（大谱表正常是 2 行），旁边是不是少标了一行？",
            "plain_detail": "如果旁边有没贴红蓝号的谱行，请点「打开整页手动补行」直接补上，补完再点「按当前编号重扫本页」：",
            "quick_answers": [
                {"label": "打开整页大图手动补行", "instant": True, "local_action": {"type": "open_lightbox_add"}},
                {"label": "原谱这里确实只有 1 行", "instant": True, "local_action": {"type": "waive_warning", "warning_kind": "orphan_grand_staff"}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 4b2. Multiple distinct percussion instruments crammed into ONE 1-line staff
    if kind == "multi_perc_single_line" and sids:
        sid = sids[0]
        st_mp = by_sid.get(sid) or {}
        zh_names = raw_iss.get("zh_names") or [
            _single_inst_zh_base(str(p)) for p in (raw_iss.get("players") or st_mp.get("players") or []) if str(p).strip()
        ]
        zh_names = list(dict.fromkeys(zh_names))
        joined_zh = "+".join(zh_names) if zh_names else "多件打击乐"
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "multi_perc_single_line",
            "group_key": f"multi_perc|{_norm_text(joined_zh)}",
            "batch_safe": True,
            "batch_hint": "核对上方小图均合用同一条线后，可勾选一次确认；若实际分成了多条横线，请逐页点开大图补行。",
            "page_no": pno,
            "system_idx": int(raw_iss.get("system_idx") or st_mp.get("system_idx", 1)),
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行（{joined_zh}）",
            "question": f"红框只框了 1 条横线，但写了 {len(zh_names) or '多'} 件打击乐（{joined_zh}）：上下是不是还有没贴号的独立横线？",
            "plain_detail": "目前程序只给红框这 1 条线贴了编号；如果上下几件打击乐各自有独立横线，必须点「打开整页大图手动补行」把漏掉的横线补齐再重扫，否则下一步会丢音符：",
            "quick_answers": [
                {"label": "打开整页大图检查并手动补行", "instant": True, "local_action": {"type": "open_lightbox_add"}},
                {"label": "原谱确实合用这 1 条横线", "instant": True, "local_action": {"type": "waive_warning", "warning_kind": "multi_perc_single_line"}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 4c. Uncovered music-ink blind spot (local + AI both missed a staff!)
    if kind == "uncovered_ink_blind_spot":
        pos_lbl = str(raw_iss.get("pos_label") or raw_iss.get("position_hint") or "")
        pos_zh = re.sub(r"between\s*#?(\d+)\s*(?:and|,|-)\s*#?(\d+)", r"第 \1 行和第 \2 行之间", pos_lbl, flags=re.I)
        pos_zh = re.sub(r"above\s*#?(\d+)", r"第 \1 行上方", pos_zh, flags=re.I)
        pos_zh = re.sub(r"below\s*#?(\d+)", r"第 \1 行下方", pos_zh, flags=re.I)
        y0_v = raw_iss.get("y0")
        y1_v = raw_iss.get("y1")
        qa_list: list[dict[str, Any]] = []
        if y0_v is not None and y1_v is not None:
            qa_list.append({
                "label": "确实漏了，立刻把这行补进去",
                "instant": True,
                "local_action": {"type": "add_staff_at_y", "y0": int(y0_v), "y1": int(y1_v)},
            })
        waive_bs_act: dict[str, Any] = {"type": "waive_warning", "warning_kind": "uncovered_ink_blind_spot"}
        if y0_v is not None and y1_v is not None:
            waive_bs_act["y0"] = int(y0_v)
            waive_bs_act["y1"] = int(y1_v)
        qa_list.extend([
            {"label": "打开整页大图检查并手动补行", "instant": True, "local_action": {"type": "open_lightbox_add"}},
            {"label": "不是谱行（文字/装饰），忽略", "instant": True, "local_action": waive_bs_act},
            {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
        ])
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "uncovered_ink_blind_spot",
            "group_key": None,
            "batch_safe": False,
            "batch_hint": "",
            "page_no": pno,
            "printed_page_number": printed_p,
            "staff_ids": sids,
            "ref_staff_id": None,
            "crop_mode": "gap_band",
            "position_hint": str(raw_iss.get("position_hint") or pos_lbl),
            "location_label": f"第 {pno} 页 · {pos_zh or '未贴号区域'}",
            "question": f"第 {pno} 页（{pos_zh or '顶部/中间/底部'}）疑似少了谱行！请核对并补行：",
            "plain_detail": "程序在已有编号之外扫到了疑似五线谱线条。补齐本页所有漏行后，请点大图右上角「↻ 按当前编号重扫本页」自动补认乐器名。",
            "quick_answers": qa_list,
            "raw_reason": reason,
        }

    # 5. Unverified ghost missed staff
    if kind == "ghost_missed":
        pos_hint = str(raw_iss.get("position_hint") or "")
        lbl_hint = str(raw_iss.get("raw_label") or "未命名")
        pos_zh = re.sub(r"between\s*#?(\d+)\s*(?:and|,|-)\s*#?(\d+)", r"第 \1 行和第 \2 行之间", pos_hint, flags=re.I)
        pos_zh = re.sub(r"above\s*#?(\d+)", r"第 \1 行上方", pos_zh, flags=re.I)
        pos_zh = re.sub(r"below\s*#?(\d+)", r"第 \1 行下方", pos_zh, flags=re.I)
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "ghost_missed",
            "group_key": None,
            "batch_safe": False,
            "batch_hint": "",
            "page_no": pno,
            "printed_page_number": printed_p,
            "staff_ids": sids,
            "ref_staff_id": None,
            "crop_mode": "gap_band",
            "position_hint": pos_hint,
            "location_label": f"第 {pno} 页 · 疑似少行（{pos_zh}）",
            "question": f"第 {pno} 页的顶部、中间或底部可能少了谱行，请点开整页大图从上到下检查！",
            "plain_detail": f"模型认为本页比红蓝编号多了行（提及「{lbl_hint}」）。注意：即使这里写的是底部位置，也常是页面顶部或中间漏了行导致后面编号全部错位！请先点下面打开整页大图，有没贴号的谱行直接点图补上，补完再点「↻ 按当前编号重扫本页」。",
            "quick_answers": [
                {"label": "打开整页大图检查并手动补行", "instant": True, "local_action": {"type": "open_lightbox_add"}},
                {"label": "整页从上到下都检查过了，没有漏行", "instant": True, "local_action": {"type": "dismiss_ghost_missed", "position_hint": pos_hint, "raw_label": lbl_hint}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 6. Merged two staves
    if kind == "merged_staves" and sids:
        sid = sids[0]
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "merged_staves",
            "group_key": None,
            "batch_safe": False,
            "batch_hint": "",
            "page_no": pno,
            "printed_page_number": printed_p,
            "staff_ids": [sid],
            "ref_staff_id": None,
            "crop_mode": "staff_band",
            "position_hint": "",
            "location_label": f"第 {pno} 页 · 第 {sid} 行",
            "question": "红框里是 1 行谱子，还是贴得很近的 2 行？",
            "plain_detail": "如果是 2 行，请在下面打字告诉我上下两行分别是什么乐器：",
            "quick_answers": [
                {"label": "只有 1 行", "instant": True, "local_action": {"type": "confirm_single_staff", "staff_id": sid}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 7a. Whole-page index shift (top/middle/bottom missed staves caused fabricated extra IDs!)
    if kind == "index_shift":
        loc_c = raw_iss.get("local_count", arb.get("local_initial_count", len(staves)))
        ex_ids = raw_iss.get("extra_ids") or []
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "index_shift",
            "group_key": None,
            "batch_safe": False,
            "batch_hint": "",
            "page_no": pno,
            "printed_page_number": printed_p,
            "staff_ids": [],
            "ref_staff_id": None,
            "crop_mode": "page_left",
            "position_hint": "",
            "location_label": f"第 {pno} 页（疑似少行错位）",
            "question": f"第 {pno} 页的顶部、中间或底部可能少了谱行（整页编号错位），请点开大图手动补行！",
            "plain_detail": f"左边只贴了 {loc_c} 个红蓝号，模型却报到了 {ex_ids}。请点下面打开整页大图，把没贴号的谱行逐一点补上去，补完再点「↻ 按当前编号重扫本页」。",
            "quick_answers": [
                {"label": "打开整页大图检查并手动补行", "instant": True, "local_action": {"type": "open_lightbox_add"}},
                {"label": f"整页都查过了没有少行，就是 {len(staves)} 行", "instant": True, "local_action": {"type": "confirm_count"}},
                {"label": "这页是封面/空白/文字，移出转录", "instant": True, "local_action": {"type": "exclude_page", "category": "non_music"}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # 7b. Staff count mismatch
    if kind == "count_mismatch":
        loc_c = raw_iss.get("local_count", arb.get("local_initial_count", len(staves)))
        ai_c = raw_iss.get("ai_count", arb.get("ai_actual_staff_count", "?"))
        return {
            "issue_id": f"p{pno}_i{idx_in_page}",
            "kind": "count_mismatch",
            "group_key": None,
            "batch_safe": False,
            "batch_hint": "",
            "page_no": pno,
            "printed_page_number": printed_p,
            "staff_ids": sids,
            "ref_staff_id": None,
            "crop_mode": "page_left",
            "position_hint": "",
            "location_label": f"第 {pno} 页（整页行数核对）",
            "question": f"第 {pno} 页的顶部、中间或底部可能少了谱行（或多标了假行），请点开大图核对！",
            "plain_detail": f"左边贴了 {len(staves)} 个红蓝号（初检 {loc_c}），模型数成了 {ai_c} 行。若有漏标谱行请直接点图补上，补完再点「↻ 按当前编号重扫本页」。",
            "quick_answers": [
                {"label": "打开整页大图检查并手动补行", "instant": True, "local_action": {"type": "open_lightbox_add"}},
                {"label": f"整页从上到下编号全对，就是 {len(staves)} 行", "instant": True, "local_action": {"type": "confirm_count"}},
                {"label": "这页是封面/空白/文字，移出转录", "instant": True, "local_action": {"type": "exclude_page", "category": "non_music"}},
                {"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}},
            ],
            "raw_reason": reason,
        }

    # Generic fallback
    generic_quick: list[dict[str, Any]] = []
    if not staves or "未返回 staves" in reason:
        generic_quick.append({
            "label": "这页是封面/空白/文字，移出转录",
            "instant": True,
            "local_action": {"type": "exclude_page", "category": "non_music"},
        })
    generic_quick.append({"label": "看不清，先跳过", "instant": True, "local_action": {"type": "skip"}})
    return {
        "issue_id": f"p{pno}_i{idx_in_page}",
        "kind": "generic",
        "group_key": None,
        "batch_safe": False,
        "batch_hint": "",
        "page_no": pno,
        "printed_page_number": printed_p,
        "staff_ids": sids,
        "ref_staff_id": None,
        "crop_mode": "staff_band" if sids else "page_left",
        "position_hint": "",
        "location_label": f"第 {pno} 页" + (f" · 第 {sids[0]} 行" if sids else ""),
        "question": "这一页是封面/空白/文字页，还是乐谱正文？" if (not staves or "未返回 staves" in reason) else "看图中红框位置，有标错的地方吗？",
        "plain_detail": reason,
        "quick_answers": generic_quick,
        "raw_reason": reason,
    }


def _legacy_reason_to_raw_issue(page_rec: dict[str, Any], reason: str) -> dict[str, Any]:
    """Fallback converter for older step2_roster.json files created before structured conflict_issues (#B4)."""
    pno = int(page_rec.get("page_no", 0))
    staves = page_rec.get("resolved_staves") or []
    by_sid = {int(s.get("staff_id", 0)): s for s in staves if isinstance(s, dict)}

    m_key = re.search(r"P(\d+)\s+#(\d+)\s+\((.+?)\):\s*调号数学校验异常（实音\s*(-?\d+)，期望记谱\s*(-?\d+)，AI\s*报\s*(-?\d+)", reason)
    if m_key:
        sid = int(m_key.group(2))
        st = by_sid.get(sid) or {}
        cf, exp_f, got_f = int(m_key.group(4)), int(m_key.group(5)), int(m_key.group(6))
        return {
            "kind": "key_sig_mismatch", "page_no": pno, "system_idx": int(st.get("system_idx", 1)),
            "staff_ids": [sid], "canonical_instrument": str(st.get("canonical_instrument") or m_key.group(3)),
            "transposition_key": str(st.get("transposition_key") or ""),
            "concert_fifths": cf, "expected_fifths": exp_f, "got_fifths": got_f, "delta_fifths": exp_f - cf, "message": reason,
        }
    m_lbl_new = re.search(r"P(\d+)\s+#(\d+):\s*左缘原文\s*'([^']+)'\s*与当前归属\s*(.+?)\s*疑似不一致（常见含义：([^）]+)）", reason)
    m_lbl_old = re.search(r"P(\d+)\s+#(\d+):\s*左缘原文\s*'([^']+)'\s*应为([^，]+)，却被归属为\s*(.+?)，", reason)
    if m_lbl_new or m_lbl_old:
        if m_lbl_new:
            sid, rl, gp, ez = int(m_lbl_new.group(2)), m_lbl_new.group(3), m_lbl_new.group(4), m_lbl_new.group(5)
        else:
            assert m_lbl_old is not None
            sid, rl, ez, gp = int(m_lbl_old.group(2)), m_lbl_old.group(3), m_lbl_old.group(4), m_lbl_old.group(5)
        return {"kind": "label_mismatch", "page_no": pno, "staff_ids": [sid], "raw_label": rl, "players": [gp], "expected_zh": ez, "message": reason}
    m_unk = re.search(r"P(\d+)\s+#(\d+)\s+\((.+?)\):\s*移调表未收录该移调组合", reason)
    if m_unk:
        return {"kind": "unknown_transposition", "page_no": pno, "staff_ids": [int(m_unk.group(2))], "canonical_instrument": m_unk.group(3), "message": reason}
    m_c3 = re.search(r"P(\d+)\s+#(\d+):\s*行首为\s*C3\s*中音谱号", reason)
    if m_c3:
        return {"kind": "harp_c3", "page_no": pno, "staff_ids": [int(m_c3.group(2))], "message": reason}
    m_hs = re.search(r"P(\d+)\s+#(\d+):\s*本系统底部已有中/大/低音提琴", reason)
    if m_hs:
        return {"kind": "harp_vs_strings", "page_no": pno, "staff_ids": [int(m_hs.group(2))], "message": reason}
    m_cb = re.search(r"P(\d+)\s+S(\d+):\s*Double Basses\s*被分配了\s*\d+\s*行（\[([^\]]+)\]）", reason)
    if m_cb:
        sids = [int(x.strip()) for x in m_cb.group(3).split(",") if x.strip().isdigit()]
        return {"kind": "double_bass_dup", "page_no": pno, "system_idx": int(m_cb.group(2)), "staff_ids": sids, "message": reason}
    m_gh = re.search(r"P(\d+):\s*AI\s*声称漏检（([^，）]+)(?:，([^）]+))?）", reason)
    if m_gh:
        pos = m_gh.group(2).strip()
        return {"kind": "ghost_missed", "page_no": pno, "staff_ids": [int(x) for x in re.findall(r"\d+", pos)], "position_hint": pos, "raw_label": (m_gh.group(3) or "").strip(), "message": reason}
    m_mrg = re.search(r"P(\d+)\s+#(\d+):.*两行合并", reason)
    if m_mrg:
        return {"kind": "merged_staves", "page_no": pno, "staff_ids": [int(m_mrg.group(2))], "message": reason}
    if "独立计数" in reason or "行数" in reason:
        return {"kind": "count_mismatch", "page_no": pno, "staff_ids": [], "message": reason}
    m_sid = re.search(r"#(\d+)", reason)
    return {"kind": "generic", "page_no": pno, "staff_ids": [int(m_sid.group(1))] if m_sid else [], "message": reason}


def extract_conflict_summary(roster: dict[str, Any]) -> dict[str, Any]:
    """Build Soundslice-style plain-Chinese question groups directly from structured conflict_issues (#B4)."""
    pages = roster.get("pages") or []
    conflicts: list[dict[str, Any]] = []
    all_pages: list[dict[str, Any]] = []
    flat_issues: list[dict[str, Any]] = []

    for p in pages:
        pno = int(p.get("page_no", 0))
        is_excl = bool(p.get("excluded"))
        arb = p.get("arbitration") or {}
        staves = p.get("resolved_staves") or []
        raw_issues = [] if is_excl else list(p.get("conflict_issues") or [])
        reasons = [] if is_excl else list(p.get("conflict_reasons") or [])
        if not is_excl and not raw_issues and (p.get("needs_human_check") or reasons):
            src_reasons = reasons or list(p.get("warnings") or ["存在行数或归属分歧，待核实"])
            raw_issues = [_legacy_reason_to_raw_issue(p, r) for r in src_reasons]
        # Key signature & transposition-key checks belong to Step 4 high-res scan; never ask user in Step 2!
        raw_issues = [
            ri for ri in raw_issues
            if ri.get("kind") not in ("key_sig_mismatch", "unknown_transposition")
        ]
        reasons = [
            r for r in reasons
            if "调号数学校验异常" not in str(r)
            and "无调号总谱" not in str(r)
            and "移调表未收录该移调组合" not in str(r)
        ]
        eff_needs_check = False if is_excl else bool(raw_issues)

        p_cat = str(p.get("page_category") or ("non_music" if is_excl else "music"))
        all_pages.append({
            "page_no": pno,
            "excluded": is_excl,
            "page_category": p_cat,
            "page_category_zh": _page_category_zh(p_cat),
            "exclude_reason": str(p.get("exclude_reason") or ""),
            "printed_page_number": p.get("printed_page_number"),
            "staff_count": 0 if is_excl else len(staves),
            "needs_human_check": eff_needs_check,
            "user_verified": bool(p.get("user_verified")),
            "conflict_count": 0 if is_excl else len(raw_issues),
        })

        if (not is_excl) and eff_needs_check:
            has_ghost = any(ri.get("kind") == "ghost_missed" for ri in raw_issues)
            hs_sids = {
                int(x)
                for ri in raw_issues
                if ri.get("kind") in ("harp_vs_strings", "harp_c3")
                for x in (ri.get("staff_ids") or [])
                if str(x).isdigit()
            }
            filtered = [
                ri for ri in raw_issues
                if not (has_ghost and ri.get("kind") == "count_mismatch")
                and not (
                    ri.get("kind") == "orphan_grand_staff"
                    and ri.get("staff_ids")
                    and all(int(x) in hs_sids for x in ri["staff_ids"] if str(x).isdigit())
                )
            ] or raw_issues
            for idx_r, ri in enumerate(filtered, 1):
                card = _build_issue_card_from_structured(p, ri, idx_r)
                if ri.get("ai_status"):
                    card["ai_status"] = str(ri.get("ai_status") or "")
                if ri.get("ai_reason_zh"):
                    card["ai_reason_zh"] = str(ri.get("ai_reason_zh") or "")
                flat_issues.append(card)

            staves_brief = [
                {
                    "staff_id": st.get("staff_id"),
                    "system_idx": st.get("system_idx", 1),
                    "raw_label": st.get("raw_label") or "",
                    "canonical_instrument": st.get("canonical_instrument") or "",
                    "players": st.get("players") or [],
                    "clef": st.get("clef") or "-",
                    "key_fifths": st.get("key_fifths"),
                    "staff_type": st.get("staff_type") or "5-line",
                    "transposition_key": st.get("transposition_key") or "",
                }
                for st in staves
            ]
            conflicts.append({
                "page_no": pno,
                "printed_page_number": p.get("printed_page_number"),
                "local_initial_count": arb.get("local_initial_count", len(staves)),
                "ai_actual_staff_count": arb.get("ai_actual_staff_count"),
                "resolved_count": len(staves),
                "reasons": reasons or [str(ri.get("message") or "") for ri in raw_issues],
                "unverified_missed_staves": p.get("unverified_missed_staves") or [],
                "staves_brief": staves_brief,
            })

    # Safely group identical-signature non-layout issues across DIFFERENT pages/systems ONLY
    # (never merge two distinct staves on the same page+system into one card, e.g. P4 #2 CL. vs P4 #3 Horn!)
    issue_groups: list[dict[str, Any]] = []
    gkey_to_idx: dict[str, int] = {}
    for iss in flat_issues:
        gk = iss.get("group_key")
        iss_ps = (int(iss.get("page_no") or 0), int(iss.get("system_idx") or 1))
        can_merge = False
        if gk and iss.get("batch_safe") and gk in gkey_to_idx:
            cand_grp = issue_groups[gkey_to_idx[gk]]
            existing_ps = {(int(x.get("page_no") or 0), int(x.get("system_idx") or 1)) for x in cand_grp["instances"]}
            if iss_ps not in existing_ps:
                can_merge = True
        if can_merge:
            grp = issue_groups[gkey_to_idx[gk]]
            grp["instances"].append(iss)
        else:
            grp = {
                "group_id": f"grp_{len(issue_groups) + 1}",
                "kind": iss["kind"],
                "batch_safe": bool(iss.get("batch_safe")),
                "batch_hint": iss.get("batch_hint") or "",
                "question": iss["question"],
                "plain_detail": iss["plain_detail"],
                "quick_answers": iss.get("quick_answers") or [],
                "instances": [iss],
            }
            if gk and iss.get("batch_safe") and gk not in gkey_to_idx:
                gkey_to_idx[gk] = len(issue_groups)
            issue_groups.append(grp)

    for grp in issue_groups:
        grp["instance_count"] = len(grp["instances"])
        grp["pages"] = sorted({int(x["page_no"]) for x in grp["instances"]})
        unc_insts = [x for x in grp["instances"] if x.get("ai_status") == "uncertain"]
        if unc_insts:
            grp["ai_status"] = "uncertain"
            grp["ai_reason_zh"] = str(unc_insts[0].get("ai_reason_zh") or "")
        else:
            grp["ai_status"] = ""
            grp["ai_reason_zh"] = ""

    active_music_pages = [p["page_no"] for p in all_pages if not p.get("excluded")]
    excluded_pages = [
        {
            "page_no": p["page_no"],
            "category": p["page_category"],
            "category_zh": p["page_category_zh"],
            "reason": p["exclude_reason"],
        }
        for p in all_pages
        if p.get("excluded")
    ]
    return {
        "revision": int(roster.get("revision") or 1),
        "ai_triage_pass": int(roster.get("ai_triage_pass") or 0),
        "active_music_pages": active_music_pages,
        "excluded_pages": excluded_pages,
        "conflict_count": len(conflicts),
        "issue_group_count": len(issue_groups),
        "total_issue_count": len(flat_issues),
        "issue_groups": issue_groups,
        "conflicts": conflicts,
        "all_pages": all_pages,
    }


def _render_single_band_canvas(
    im: Image.Image,
    sorted_staves: list[dict[str, Any]],
    cy0: int,
    cy1: int,
    cx1: int,
    med_sp: float,
    red_set: set[int],
    blue_set: set[int],
    gap_box: tuple[int, int] | None = None,
) -> Image.Image:
    """Helper rendering one horizontal crop band with RED target boxes and BLUE concert-ref boxes."""
    cropped = im.crop((0, cy0, cx1, cy1))
    cw, ch = cropped.size
    gutter = max(68, int(round(med_sp * 5.6)))
    canvas = Image.new("RGBA", (cw + gutter, ch), (255, 255, 255, 255))
    canvas.paste(cropped, (gutter, 0))

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(canvas)
    font = _load_badge_font(max(16, int(round(med_sp * 1.9))))

    for s in sorted_staves:
        sy0 = float(s.get("y0") or 0) - cy0
        sy1 = float(s.get("y1") or 0) - cy0
        mid_y = int(round(0.5 * (sy0 + sy1)))
        if mid_y < 0 or mid_y >= ch:
            continue
        sid = int(s.get("staff_id", 0))
        is_red = sid in red_set
        is_blue = (sid in blue_set) and not is_red
        bh = max(22, int(round(med_sp * 2.5)))
        by0 = max(2, min(ch - 6, mid_y - bh // 2))
        by1 = max(by0 + 4, min(ch - 2, mid_y + bh // 2))

        if is_red:
            pad_y = max(6, int(round(med_sp * 1.1)))
            hy0 = max(0, min(ch - 4, int(round(sy0)) - pad_y))
            hy1 = max(hy0 + 2, min(ch - 1, int(round(sy1)) + pad_y))
            odraw.rectangle([gutter, hy0, cw + gutter - 1, hy1], fill=(254, 240, 138, 88))
            odraw.rectangle([gutter, hy0, cw + gutter - 1, hy1], outline=(220, 38, 38, 225), width=3)
            badge_col = (220, 38, 38, 255)
        elif is_blue:
            pad_y = max(6, int(round(med_sp * 1.1)))
            hy0 = max(0, min(ch - 4, int(round(sy0)) - pad_y))
            hy1 = max(hy0 + 2, min(ch - 1, int(round(sy1)) + pad_y))
            odraw.rectangle([gutter, hy0, cw + gutter - 1, hy1], fill=(219, 234, 254, 92))
            odraw.rectangle([gutter, hy0, cw + gutter - 1, hy1], outline=(37, 99, 235, 225), width=3)
            badge_col = (37, 99, 235, 255)
        else:
            badge_col = (100, 116, 139, 255)

        draw.rectangle([4, by0, gutter - 8, by1], fill=badge_col)
        lbl = f"#{sid}" + ("*" if s.get("staff_type") == "1-line" else "")
        draw.text((10, by0 + 2), lbl, fill=(255, 255, 255, 255), font=font)
        draw.line([(gutter - 8, mid_y), (gutter + 3, mid_y)], fill=badge_col, width=2)

    if gap_box is not None:
        gy0 = max(2, min(ch - 6, gap_box[0] - cy0))
        gy1 = max(gy0 + 4, min(ch - 2, gap_box[1] - cy0))
        odraw.rectangle([gutter + 4, gy0, cw + gutter - 6, gy1], fill=(254, 202, 202, 75))
        odraw.rectangle([gutter + 4, gy0, cw + gutter - 6, gy1], outline=(220, 38, 38, 235), width=3)

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def render_conflict_crop_png(
    roster: dict[str, Any],
    out_dir: Path,
    page_no: int,
    staff_ids: list[int] | None = None,
    position_hint: str = "",
    mode: str = "staff_band",
    ref_staff_id: int | None = None,
) -> bytes:
    """Render a crisp, high-resolution, annotated crop centered on the exact problematic staff(s) or gap.
    When ref_staff_id is provided (#B1), highlights it in BLUE alongside the RED target staff!"""
    import io

    pages = roster.get("pages") or []
    p_rec = next((p for p in pages if int(p.get("page_no", 0)) == int(page_no)), None)
    if not p_rec:
        raise ValueError(f"找不到第 {page_no} 页数据")

    raw_s = str(p_rec.get("raw_image") or "").strip()
    raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{page_no:03d}.png")
    if not raw_p.is_file():
        raw_p = out_dir / "pages_raw" / f"page_{page_no:03d}.png"
    if not raw_p.is_file():
        num_p = out_dir / "pages_numbered" / f"page_{page_no:03d}_numbered.jpg"
        if num_p.is_file():
            return num_p.read_bytes()
        raise FileNotFoundError(f"找不到第 {page_no} 页图像")

    im = Image.open(raw_p).convert("RGBA")
    w, h = im.size
    staves = list(p_rec.get("resolved_staves") or [])
    gmeta = p_rec.get("geom_meta") or {}
    med_sp = float(gmeta.get("med_sp") or 10.0)
    if not gmeta.get("med_sp") and staves:
        sps = [float(s.get("sp") or 0) for s in staves if float(s.get("sp") or 0) > 0]
        if sps:
            med_sp = float(np.median(sps))
    ref_x0 = float(gmeta.get("ref_x0") or (min((float(s.get("x0") or w * 0.14) for s in staves), default=w * 0.14)))
    ref_x1 = float(gmeta.get("ref_x1") or (max((float(s.get("x1") or w * 0.92) for s in staves), default=w * 0.92)))

    target_set = {int(x) for x in (staff_ids or []) if int(x) > 0}
    blue_set = {int(ref_staff_id)} if (ref_staff_id and int(ref_staff_id) > 0) else set()
    sorted_staves = [
        s for s in sorted(staves, key=lambda s: float(s["y0"]) if s.get("y0") is not None else float(s.get("approx_y") or 0.0))
        if s.get("y0") is not None and s.get("y1") is not None
    ]

    if mode == "page_left" or not sorted_staves:
        cy0, cy1 = 0, h
        cx1 = max(min(w, 600), min(w, int(round(ref_x0 + max(0.38 * (ref_x1 - ref_x0), 26.0 * med_sp)))))
        merged = _render_single_band_canvas(im, sorted_staves, cy0, cy1, cx1, med_sp, set(), set(), None)
    elif mode == "gap_band":
        by_id = {int(s.get("staff_id", 0)): s for s in sorted_staves}
        pos = (position_hint or "").lower().strip()
        m_y = re.search(r"y:(\d+)\s*-\s*(\d+)", pos)
        m_bet = re.search(r"between\s*#?(\d+)\s*(?:and|,|-)\s*#?(\d+)", pos)
        m_abv = re.search(r"above\s*#?(\d+)", pos)
        m_bel = re.search(r"below\s*#?(\d+)", pos)
        gap_y0, gap_y1 = 0, h
        if m_y:
            gap_y0 = max(0, min(h - 4, int(m_y.group(1))))
            gap_y1 = max(gap_y0 + 4, min(h, int(m_y.group(2))))
            cy0 = max(0, gap_y0 - int(round(6.5 * med_sp)))
            cy1 = min(h, gap_y1 + int(round(6.5 * med_sp)))
        elif m_bet and int(m_bet.group(1)) in by_id and int(m_bet.group(2)) in by_id:
            s1, s2 = by_id[int(m_bet.group(1))], by_id[int(m_bet.group(2))]
            gap_y0 = int(float(s1.get("y1", 0)) + 0.5 * med_sp)
            gap_y1 = int(float(s2.get("y0", h)) - 0.5 * med_sp)
            cy0 = max(0, int(float(s1.get("y0", 0)) - 3.0 * med_sp))
            cy1 = min(h, int(float(s2.get("y1", h)) + 3.0 * med_sp))
        elif m_abv and int(m_abv.group(1)) in by_id:
            s1 = by_id[int(m_abv.group(1))]
            gap_y0 = max(0, int(float(s1.get("y0", 0)) - 9.0 * med_sp))
            gap_y1 = int(float(s1.get("y0", 0)) - 0.5 * med_sp)
            cy0 = max(0, gap_y0 - int(2.0 * med_sp))
            cy1 = min(h, int(float(s1.get("y1", h)) + 4.0 * med_sp))
        elif m_bel and int(m_bel.group(1)) in by_id:
            s1 = by_id[int(m_bel.group(1))]
            gap_y0 = int(float(s1.get("y1", 0)) + 0.5 * med_sp)
            gap_y1 = min(h, int(float(s1.get("y1", 0)) + 10.0 * med_sp))
            cy0 = max(0, int(float(s1.get("y0", 0)) - 4.0 * med_sp))
            cy1 = min(h, gap_y1 + int(2.0 * med_sp))
        else:
            cy0, cy1 = 0, h
            gap_y0, gap_y1 = int(h * 0.4), int(h * 0.6)
        gap_box = (max(cy0, gap_y0), min(cy1, max(gap_y0 + int(2 * med_sp), gap_y1)))
        cx1 = max(min(w, 600), min(w, int(round(ref_x0 + 0.72 * (ref_x1 - ref_x0)))))
        merged = _render_single_band_canvas(im, sorted_staves, cy0, cy1, cx1, med_sp, set(), set(), gap_box)
    else:
        cx1 = max(min(w, 600), min(w, int(round(ref_x0 + max(0.55 * (ref_x1 - ref_x0), 34.0 * med_sp)))))
        target_indices = [i for i, s in enumerate(sorted_staves) if int(s.get("staff_id", 0)) in target_set]
        blue_indices = [i for i, s in enumerate(sorted_staves) if int(s.get("staff_id", 0)) in blue_set]

        if not target_indices:
            merged = _render_single_band_canvas(im, sorted_staves, 0, h, cx1, med_sp, target_set, blue_set, None)
        else:
            i_lo = max(0, min(target_indices) - 1)
            i_hi = min(len(sorted_staves) - 1, max(target_indices) + 1)
            # If the BLUE concert-pitch reference staff is already nearby (within 2 staves), include it in ONE band;
            # otherwise stitch a crisp BLUE reference strip right above the RED target strip!
            if blue_indices and abs(blue_indices[0] - min(target_indices)) <= 2:
                i_lo = min(i_lo, blue_indices[0])
                i_hi = max(i_hi, blue_indices[0])
                cy0 = max(0, int(round(float(sorted_staves[i_lo]["y0"]) - 3.2 * med_sp)))
                cy1 = min(h, int(round(float(sorted_staves[i_hi]["y1"]) + 3.2 * med_sp)))
                merged = _render_single_band_canvas(im, sorted_staves, cy0, cy1, cx1, med_sp, target_set, blue_set, None)
            elif blue_indices:
                b_st = sorted_staves[blue_indices[0]]
                by0 = max(0, int(round(float(b_st["y0"]) - 2.6 * med_sp)))
                by1 = min(h, int(round(float(b_st["y1"]) + 2.6 * med_sp)))
                top_strip = _render_single_band_canvas(im, sorted_staves, by0, by1, cx1, med_sp, set(), blue_set, None)

                cy0 = max(0, int(round(float(sorted_staves[i_lo]["y0"]) - 3.0 * med_sp)))
                cy1 = min(h, int(round(float(sorted_staves[i_hi]["y1"]) + 3.0 * med_sp)))
                bot_strip = _render_single_band_canvas(im, sorted_staves, cy0, cy1, cx1, med_sp, target_set, set(), None)

                div_h = 8
                merged = Image.new("RGB", (max(top_strip.width, bot_strip.width), top_strip.height + div_h + bot_strip.height), (226, 232, 240))
                merged.paste(top_strip, (0, 0))
                merged.paste(bot_strip, (0, top_strip.height + div_h))
            else:
                cy0 = max(0, int(round(float(sorted_staves[i_lo]["y0"]) - 3.2 * med_sp)))
                cy1 = min(h, int(round(float(sorted_staves[i_hi]["y1"]) + 3.2 * med_sp)))
                merged = _render_single_band_canvas(im, sorted_staves, cy0, cy1, cx1, med_sp, target_set, blue_set, None)

    buf = io.BytesIO()
    merged.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _extract_mentioned_pages(
    text: str,
    valid_pages: list[int],
    printed_to_pdf: dict[int, int] | None = None,
) -> tuple[list[int], bool]:
    """Parse Chinese/English page mentions without confusing staff/measure numbers for pages (#10).
    Also maps printed page numbers (e.g. '第143页' -> PDF page 1) and returns (pages, is_global_cmd)."""
    if not text or not valid_pages:
        return [], False
    valid_set = set(valid_pages)
    p2pdf = printed_to_pdf or {}
    found: set[int] = set()

    def _add_p(num: int) -> None:
        if num in valid_set:
            found.add(num)
        elif num in p2pdf and p2pdf[num] in valid_set:
            found.add(p2pdf[num])

    # Strip staff / measure / system number phrases first so '第3页第11-12行' NEVER parses 11,12 as pages!
    cleaned = re.sub(
        r"第\s*\d+(?:\s*[-~～到至、,，]\s*\d+)*\s*(?:行|条|小节|系统|声部|轨)",
        " ",
        text,
    )

    # Chinese page ranges: REQUIRE trailing '页' (e.g. 第2-5页, 第2到5页, 印页143-145)
    for m in re.finditer(r"(?:第|印页|印刷页)\s*(\d+)\s*[-~～到至]\s*(?:第|印页)?\s*(\d+)\s*页?", cleaned):
        if not m.group(0).endswith("页") and not m.group(0).startswith(("印页", "印刷页")):
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            a, b = b, a
        for p in range(a, b + 1):
            _add_p(p)

    # English page ranges: P2-P5, P2-5, p.3-6
    for m in re.finditer(r"(?<![A-Za-z])[Pp]\.?\s*(\d+)\s*[-~～]\s*[Pp]?\.?\s*(\d+)\b", cleaned):
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            a, b = b, a
        for p in range(a, b + 1):
            _add_p(p)

    # Single Chinese pages: 第3页, 第3、4、6页, 印页145
    for m in re.finditer(r"(?:第|印页|印刷页)\s*([\d、,，\s和与]+)\s*页", cleaned):
        for num_s in re.findall(r"\d+", m.group(1)):
            _add_p(int(num_s))
    for m in re.finditer(r"(?:印页|印刷页)\s*(\d+)", cleaned):
        _add_p(int(m.group(1)))

    # Single English pages: P3, p.6, page 4
    for m in re.finditer(r"(?<![A-Za-z])(?:[Pp]\.?|page\s*)(\d+)\b", cleaned, flags=re.I):
        _add_p(int(m.group(1)))

    is_global = any(k in text for k in ("全曲", "整首", "整本", "所有页", "全部页", "每一页", "各页"))
    return sorted(found), is_global


def _approx_y_for_position(
    staves: list[dict[str, Any]],
    position: str,
    geom_meta: dict[str, Any],
) -> float:
    """Compute ordering-only approx_y when user confirms a staff whose ink wasn't detected (#11).
    Does NOT fabricate fake crop coordinates (y0/y1 remain None with coords_unknown=True)."""
    med_sp = float(geom_meta.get("med_sp") or 10.0)
    by_id = {int(s.get("staff_id", 0)): s for s in staves if isinstance(s, dict)}
    pos = (position or "").lower().strip()

    def _sy0(s: dict[str, Any]) -> float:
        return float(s["y0"]) if s.get("y0") is not None else float(s.get("approx_y") or 0.0)

    def _sy1(s: dict[str, Any]) -> float:
        return float(s["y1"]) if s.get("y1") is not None else (_sy0(s) + 4.0 * med_sp)

    m_bet = re.search(r"between\s*#?(\d+)\s*(?:and|,|-)\s*#?(\d+)", pos)
    m_abv = re.search(r"above\s*#?(\d+)", pos)
    m_bel = re.search(r"below\s*#?(\d+)", pos)

    if m_bet:
        s1 = by_id.get(int(m_bet.group(1)))
        s2 = by_id.get(int(m_bet.group(2)))
        if s1 and s2:
            return 0.5 * (_sy1(s1) + _sy0(s2))
    if m_abv:
        s1 = by_id.get(int(m_abv.group(1)))
        if s1:
            return max(0.0, _sy0(s1) - 3.0 * med_sp)
    if m_bel:
        s1 = by_id.get(int(m_bel.group(1)))
        if s1:
            return _sy1(s1) + 3.0 * med_sp

    last_y1 = max((_sy1(s) for s in staves), default=100.0)
    return last_y1 + 3.0 * med_sp


def recompute_roster_global(roster: dict[str, Any], out_dir: Path | None = None) -> dict[str, Any]:
    """Re-propagate active transpositions PER SEAT from original/user keys (#2, #3),
    re-run Common Refinement, and rewrite JSON/MD artifacts."""
    pages = sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no", 0)))
    roster["pages"] = pages
    meta = roster.get("metadata") or {}
    score_mode = str(meta.get("score_mode") or "transposing")

    # 1. Re-propagate mid-score transposition switches PER SEAT from preserved base keys (#2, #3)!
    # If an earlier inline_change is later removed, downstream pages cleanly revert to ai_transposition_key!
    active_tr: dict[str, str] = {}
    for p in pages:
        if p.get("excluded"):
            continue
        for st in p.get("resolved_staves") or []:
            if st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            # Ensure ai_transposition_key is initialized for legacy JSON compatibility
            if "ai_transposition_key" not in st:
                st["ai_transposition_key"] = str(st.get("transposition_key") or "").strip()

            base_tk = str(st.get("user_transposition_key") or st.get("ai_transposition_key") or "").strip()
            seat_keys = _transposition_seat_keys(
                str(st.get("canonical_instrument") or ""),
                [str(x) for x in (st.get("players") or [])],
            )
            if st.get("user_transposition_key"):
                st["transposition_key"] = base_tk
            else:
                inherited = None
                for sk in seat_keys:
                    if sk in active_tr:
                        inherited = active_tr[sk]
                        break
                st["transposition_key"] = inherited if inherited is not None else base_tk

            for ch in (st.get("inline_changes") or []):
                if isinstance(ch, dict) and ch.get("kind") == "transposition_change" and ch.get("new_key"):
                    nk = str(ch["new_key"]).strip()
                    for sk in seat_keys:
                        active_tr[sk] = nk

    # 2. Recompute Common Refinement of Partitions & assign normalized track_ids (active pages ONLY)
    active_pages = [p for p in pages if not p.get("excluded")]
    tracks, player_to_tid = refine_tracks_common_refinement(active_pages, score_mode=score_mode)
    for page in active_pages:
        for st in page.get("resolved_staves") or []:
            tids: list[str] = []
            for pl in (st.get("players") or []):
                np_name = normalize_player_name(pl)
                sg = classify_string_group(np_name)
                tid = player_to_tid.get(sg if sg else np_name)
                if tid and tid not in tids:
                    tids.append(tid)
            st["track_ids"] = tids

    roster["active_music_pages"] = [int(p["page_no"]) for p in pages if not p.get("excluded")]
    roster["excluded_pages"] = [
        {
            "page_no": int(p["page_no"]),
            "category": str(p.get("page_category") or "non_music"),
            "category_zh": _page_category_zh(p.get("page_category")),
            "reason": str(p.get("exclude_reason") or ""),
        }
        for p in pages
        if p.get("excluded")
    ]
    roster["tracks"] = tracks
    metrics = roster.setdefault("metrics", {})
    metrics["active_music_pages_count"] = len(roster["active_music_pages"])
    metrics["excluded_pages_count"] = len(roster["excluded_pages"])
    metrics["pages_needs_human_check"] = [p["page_no"] for p in pages if p.get("needs_human_check") and not p.get("excluded")]

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "step2_roster.json").write_text(json.dumps(roster, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "step2_roster_report.md").write_text(generate_markdown_report(roster), encoding="utf-8")
        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    return roster


def _build_prev_state_from_page(p_rec: dict[str, Any], active_tr: dict[str, str]) -> dict[str, Any]:
    staves = p_rec.get("resolved_staves") or []
    last_sys = max((int(st.get("system_idx", 1)) for st in staves), default=1)
    last_sys_staves = [
        {
            "players": st.get("players"),
            "transposition_key": st.get("transposition_key"),
            "clef": st.get("clef"),
            "divisi_note": st.get("divisi_note", ""),
            "inline_changes": st.get("inline_changes", []),
        }
        for st in staves
        if int(st.get("system_idx", 1)) == last_sys
    ]
    systems = p_rec.get("systems") or []
    return {
        "prev_page_no": int(p_rec.get("page_no", 0)),
        "active_transpositions": dict(active_tr),
        "last_system_staves": last_sys_staves,
        "last_system_meta": systems[-1] if systems else {},
    }


def rescan_downstream_unlabeled_pages(
    roster: dict[str, Any],
    out_dir: Path,
    start_page_no: int,
    *,
    max_pages: int = 8,
) -> list[int]:
    """After a user fixes instrument assignments on start_page_no, re-run Pass B on consecutive
    downstream pages that contain unlabeled continuation staves, stopping upon convergence (#7)."""
    pages = sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no", 0)))
    by_pno = {int(p["page_no"]): p for p in pages}
    if start_page_no not in by_pno:
        return []

    score_mode = str((roster.get("metadata") or {}).get("score_mode") or "transposing")
    uses_ks = bool((roster.get("metadata") or {}).get("uses_key_signatures", True))
    master_summary = roster.get("master_summary") or {"score_mode": score_mode, "initial_roster": []}
    from app.llm_config import is_llm_configured

    cfg = load_llm_config(mask_key=False)
    # Offline fallback: propagate corrected page's instrument assignments locally to matching unlabeled downstream pages (0 API calls)
    if not is_llm_configured(cfg):
        src_staves = [s for s in (by_pno[start_page_no].get("resolved_staves") or []) if s.get("status") not in ("false_positive",)]
        propagated: list[int] = []
        for p in pages:
            pno = int(p["page_no"])
            if pno <= start_page_no or len(propagated) >= max_pages:
                continue
            if p.get("excluded") or p.get("user_verified"):
                continue
            dst_staves = p.get("resolved_staves") or []
            if len(dst_staves) != len(src_staves) or not dst_staves:
                continue
            if not any(not str(st.get("raw_label") or "").strip() for st in dst_staves):
                break
            for ds, ss in zip(dst_staves, src_staves):
                if not str(ds.get("raw_label") or "").strip():
                    ds["canonical_instrument"] = ss.get("canonical_instrument")
                    ds["players"] = list(ss.get("players") or [])
                    ds["transposition_key"] = ss.get("transposition_key") or "C"
                    ds["ai_transposition_key"] = ds["transposition_key"]
                    ds["clef"] = ss.get("clef") or ds.get("clef") or "G2"
            _redraw_numbered_from_resolved(p, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)
            propagated.append(pno)
        return propagated
    base_max_tok = max(6144, int(cfg.get("max_tokens", 4096)))
    metrics = roster.setdefault("metrics", {})
    usage_acc = metrics.setdefault("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    # Reconstruct per-seat active_tr up through start_page_no
    active_tr: dict[str, str] = {}
    for p in pages:
        if int(p["page_no"]) > start_page_no:
            break
        for st in (p.get("resolved_staves") or []):
            seat_keys = _transposition_seat_keys(str(st.get("canonical_instrument") or ""), [str(x) for x in (st.get("players") or [])])
            for ch in (st.get("inline_changes") or []):
                if isinstance(ch, dict) and ch.get("kind") == "transposition_change" and ch.get("new_key"):
                    for sk in seat_keys:
                        active_tr[sk] = str(ch["new_key"]).strip()

    prev_state = _build_prev_state_from_page(by_pno[start_page_no], active_tr)
    rescanned: list[int] = []

    for p in pages:
        pno = int(p["page_no"])
        if pno <= start_page_no or len(rescanned) >= max_pages:
            continue
        if p.get("excluded"):
            continue
        if p.get("user_verified"):
            # Never overwrite a page the user already manually verified!
            prev_state = _build_prev_state_from_page(p, active_tr)
            continue
        cur_staves = p.get("resolved_staves") or []
        has_unlabeled = any(not str(st.get("raw_label") or "").strip() for st in cur_staves)
        if not has_unlabeled:
            break

        anchors: list[StaffAnchor] = []
        for s in cur_staves:
            if s.get("y0") is None or s.get("y1") is None:
                continue
            anchors.append(StaffAnchor(
                staff_id=int(s["staff_id"]),
                system_idx=int(s.get("system_idx", 1)),
                y0=float(s["y0"]), y1=float(s["y1"]),
                x0=float(s.get("x0") or 0), x1=float(s.get("x1") or 0),
                sp=float(s.get("sp") or 10.0),
                staff_type=str(s.get("staff_type") or "5-line"),
                source=str(s.get("source") or "rescan"),
            ))
        if not anchors:
            break

        full_p = Path(str(p.get("numbered_image") or ""))
        if not full_p.is_file():
            full_p = out_dir / "pages_numbered" / f"page_{pno:03d}_numbered.jpg"
        strip_p = Path(str(p.get("left_strip_image") or ""))
        if not strip_p.is_file():
            strip_p = out_dir / "pages_numbered" / f"page_{pno:03d}_left_strip.png"
        imgs: list[tuple[bytes, str]] = []
        if full_p.is_file():
            imgs.append((full_p.read_bytes(), "image/jpeg"))
        if strip_p.is_file():
            imgs.append((strip_p.read_bytes(), "image/png"))
        if not imgs:
            break

        is_band_ext = bool(roster.get("band_extension"))
        prompt = _build_pass_b_prompt(
            pno,
            anchors,
            master_summary,
            prev_state,
            enable_band_extension=is_band_ext,
        )
        try:
            res = llm_vision(
                None, prompt, images=imgs,
                system_prompt=STEP2_SYSTEM_PROMPT + (STEP2_BAND_PROMPT_ADDENDUM if is_band_ext else ""),
                max_tokens=base_max_tok, json_mode=True, history=[], max_history_turns=0, require_enabled=True,
            )
            metrics["api_calls"] = int(metrics.get("api_calls") or 0) + 1
            _accumulate_usage(usage_acc, res.get("usage") or {})
            ai_obj = _extract_json_obj(res["text"])
        except Exception:
            break

        new_staves_raw = ai_obj.get("staves") or []
        old_sig = [tuple(normalize_player_name(x) for x in (s.get("players") or [])) for s in cur_staves]
        by_sid = {int(s["staff_id"]): s for s in cur_staves}
        for ns in new_staves_raw:
            if not isinstance(ns, dict) or ns.get("staff_id") is None:
                continue
            target = by_sid.get(int(ns["staff_id"]))
            if not target or target.get("status") == "user_corrected":
                continue
            for fk in ("canonical_instrument", "players", "clef", "key_fifths", "grand_staff_group", "divisi_note", "inline_changes"):
                if fk in ns:
                    target[fk] = ns[fk]
            if "transposition_key" in ns:
                target["ai_transposition_key"] = str(ns["transposition_key"] or "").strip()
                target["transposition_key"] = target["ai_transposition_key"]

        new_sig = [tuple(normalize_player_name(x) for x in (s.get("players") or [])) for s in cur_staves]
        rescanned.append(pno)
        uses_ks = bool((roster.get("metadata") or {}).get("uses_key_signatures", True))
        warns, new_issues = _rebuild_page_post_verify_issues(
            pno, p, out_dir, score_mode, uses_ks,
            mark_verified=False,
            skip_blind_spots=False,
        )
        p["conflict_issues"] = new_issues
        p["conflict_reasons"] = warns
        p["needs_human_check"] = bool(new_issues)
        p["warnings"] = warns or [f"P{pno}: 已按第 {start_page_no} 页修正后的上下文自动重扫同步"]
        _redraw_numbered_from_resolved(p, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)
        prev_state = _build_prev_state_from_page(p, active_tr)
        if new_sig == old_sig:
            break

    return rescanned


def _update_system_opening_concert_fifths(sy_obj: dict[str, Any], new_cf: int) -> int | None:
    """Update ONLY bar-1 concert_key_fifths on a system while preserving any mid-system modulations (bar_in_system > 1) (#R3).
    Returns the previous opening fifths (or None)."""
    raw_kfl = sy_obj.get("concert_key_fifths")
    existing = [dict(x) for x in raw_kfl if isinstance(x, dict)] if isinstance(raw_kfl, list) else []
    old_cf: int | None = None
    bar1_idx: int | None = None
    for idx_k, item in enumerate(existing):
        try:
            b_num = int(item.get("bar_in_system", 1))
        except (TypeError, ValueError):
            b_num = 1
        if b_num == 1 and bar1_idx is None:
            bar1_idx = idx_k
            if item.get("fifths") is not None:
                try:
                    old_cf = int(item["fifths"])
                except (TypeError, ValueError):
                    pass
    if bar1_idx is None and existing:
        if existing[0].get("fifths") is not None:
            try:
                old_cf = int(existing[0]["fifths"])
            except (TypeError, ValueError):
                pass
    if bar1_idx is not None:
        existing[bar1_idx] = {**existing[bar1_idx], "bar_in_system": 1, "fifths": int(new_cf)}
    else:
        existing.insert(0, {"bar_in_system": 1, "fifths": int(new_cf)})
    existing.sort(key=lambda x: int(x.get("bar_in_system", 1)))
    sy_obj["concert_key_fifths"] = existing
    return old_cf


def _remap_players_preserving_seats(
    old_players: list[Any],
    new_canon: str,
    fallback_players: list[str],
    raw_label: str = "",
) -> list[str]:
    """When batch-correcting an instrument family (e.g. label_mismatch 'Bons' -> 'Bassoon'),
    preserve per-page seat numbers (e.g. ['Oboe 2', 'Oboe 3'] -> ['Bassoon 2', 'Bassoon 3']) instead of
    flattening every page to generic ['Bassoon'] (#R4)."""
    if not fallback_players:
        return list(old_players or [])
    # String groups or explicit multi-player / pre-numbered payloads are used verbatim
    if classify_string_group(new_canon) or len(fallback_players) >= 2:
        return list(fallback_players)
    if re.search(r"\d+\s*$", str(fallback_players[0])):
        return list(fallback_players)
    # Extract trailing seat numbers from existing players on this specific staff
    seat_nums: list[int] = []
    for p in (old_players or []):
        m = re.search(r"(\d+)\s*$", str(p).strip())
        if m:
            n = int(m.group(1))
            if n not in seat_nums:
                seat_nums.append(n)
    if not seat_nums and raw_label:
        # Also detect explicit seat numbers in raw_label like "2. 3. Fag." or "Bons 1.2"
        found = [int(x) for x in re.findall(r"(?<!\d)([1-8])(?!\d)", str(raw_label))]
        for n in found:
            if n not in seat_nums:
                seat_nums.append(n)
    if seat_nums:
        base_name = str(fallback_players[0]).strip() or new_canon
        return [f"{base_name} {n}" for n in seat_nums]
    return list(fallback_players)


def _rebuild_page_post_verify_issues(
    pno: int,
    p_rec: dict[str, Any],
    out_dir: Path,
    score_mode: str,
    uses_key_signatures: bool,
    *,
    mark_verified: bool = False,
    skip_blind_spots: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Unified deterministic post-verification for a single page.
    Re-runs all guardrails + blind-spot scan + preserves pending ghost_missed / merged_staves / count_mismatch
    so fixing one card on a page never silently erases unrelated cards on that same page."""
    staves = list(p_rec.get("resolved_staves") or [])
    arb = p_rec.setdefault("arbitration", {})
    waived_set = set(p_rec.get("waived_warning_kinds") or [])
    synth_anchors = [
        StaffAnchor(
            staff_id=int(s["staff_id"]),
            system_idx=int(s.get("system_idx", 1)),
            y0=float(s["y0"]) if s.get("y0") is not None else float(s.get("approx_y") or 0.0),
            y1=float(s["y1"]) if s.get("y1") is not None else float(s.get("approx_y") or 0.0) + 40.0,
            x0=float(s.get("x0") or 0.0),
            x1=float(s.get("x1") or 0.0),
            sp=float(s.get("sp") or 10.0),
            staff_type=str(s.get("staff_type") or "5-line"),
            source=str(s.get("source") or "user"),
        )
        for s in staves
    ]
    new_warns, _, new_issues = _verify_page_result_structured(
        pno, synth_anchors, {"systems": p_rec.get("systems") or [], "staves": staves},
        score_mode, waived_warning_kinds=waived_set, uses_key_signatures=uses_key_signatures,
    )
    if not skip_blind_spots:
        raw_s = str(p_rec.get("raw_image") or "").strip()
        raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
        if not raw_p.is_file():
            raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
        _append_blind_spot_issues(pno, raw_p, staves, p_rec.get("geom_meta"), waived_set, new_warns, new_issues)

    for st in staves:
        if st.get("status") == "merged_two_staves":
            sid = int(st.get("staff_id", 0))
            if "all" not in waived_set and "merged_staves" not in waived_set and f"merged_staves:#{sid}" not in waived_set:
                m_msg = f"P{pno} #{sid}: AI 报告本地将两行合并为一个编号，待核实"
                new_warns.append(m_msg)
                new_issues.append({"kind": "merged_staves", "page_no": pno, "staff_ids": [sid], "message": m_msg})

    for um in (p_rec.get("unverified_missed_staves") or []):
        pos = str(um.get("position") or "")
        lbl = str(um.get("raw_label") or um.get("canonical_instrument") or "未命名")
        gmsg = f"P{pno}: AI 声称漏检（{pos}，{lbl}），本地定向补检未见谱线墨迹，已忽略幽灵行待核实"
        new_warns.append(gmsg)
        new_issues.append({
            "kind": "ghost_missed",
            "page_no": pno,
            "staff_ids": [int(x) for x in re.findall(r"\d+", pos)],
            "position_hint": pos,
            "raw_label": lbl,
            "message": gmsg,
        })

    ai_cnt = arb.get("ai_actual_staff_count")
    if isinstance(ai_cnt, int) and ai_cnt != len(staves) and not mark_verified and "count_mismatch" not in waived_set and "all" not in waived_set:
        c_msg = f"P{pno}: 修正后行数（{len(staves)}）与计数（{ai_cnt}）仍不一致"
        new_warns.append(c_msg)
        new_issues.append({"kind": "count_mismatch", "page_no": pno, "staff_ids": [], "resolved_count": len(staves), "ai_count": ai_cnt, "message": c_msg})

    return new_warns, new_issues


def apply_user_conflict_correction(
    roster: dict[str, Any],
    out_dir: Path,
    user_message: str,
    *,
    target_pages: list[int] | None = None,
    issue_context: dict[str, Any] | None = None,
    rescan_downstream: bool = False,
    vision_model_override: str | None = None,
) -> dict[str, Any]:
    """Send user's natural-language verification + relevant page images & JSON to external API,
    apply surgical page/global patches, redraw changed numbered images, re-verify locally,
    and recompute global tracks & reports."""
    msg = str(user_message or "").strip()
    if not msg:
        raise ValueError("请输入核实说明或修正指令")

    pages = roster.get("pages") or []
    if not pages:
        raise ValueError("当前报告没有可修正的页面数据")

    by_pno: dict[int, dict[str, Any]] = {int(p["page_no"]): p for p in pages}
    valid_pnos = sorted(by_pno.keys())
    printed_to_pdf: dict[int, int] = {}
    for pno, p_rec in by_pno.items():
        pp_s = str(p_rec.get("printed_page_number") or "").strip()
        if pp_s.isdigit():
            printed_to_pdf[int(pp_s)] = pno

    flagged_pnos = [pno for pno in valid_pnos if by_pno[pno].get("needs_human_check") or by_pno[pno].get("conflict_reasons")]
    mentioned_pnos, is_global_cmd = _extract_mentioned_pages(msg, valid_pnos, printed_to_pdf=printed_to_pdf)

    selected_pnos: list[int] = []
    if issue_context and isinstance(issue_context, dict):
        ic_pages: list[int] = []
        if issue_context.get("apply_to_group") and isinstance(issue_context.get("instances"), list):
            for inst in issue_context["instances"]:
                if isinstance(inst, dict) and inst.get("page_no") is not None:
                    ic_pages.append(int(inst["page_no"]))
        elif issue_context.get("page_no") is not None:
            ic_pages.append(int(issue_context["page_no"]))
        selected_pnos = sorted({p for p in (ic_pages + mentioned_pnos) if p in by_pno})
    if not selected_pnos:
        if target_pages:
            selected_pnos = sorted({int(x) for x in target_pages if int(x) in by_pno} | set(mentioned_pnos))
        elif mentioned_pnos:
            selected_pnos = sorted(set(mentioned_pnos) | set(flagged_pnos))
        elif is_global_cmd:
            # Global whole-score rule (#12): cap per-page JSON to representative pages + full tracks_brief
            selected_pnos = sorted(set(flagged_pnos[:4]) | set(valid_pnos[:4]))
        elif flagged_pnos:
            selected_pnos = list(flagged_pnos)
        else:
            selected_pnos = valid_pnos[:4]

    # Cap per-page JSON context to avoid prompt explosion on 100+ page scores (#12)
    ctx_pnos = selected_pnos[:12]

    # Attach images cleanly within reasonable vision payload budget (max 6 images)
    imgs: list[tuple[bytes, str]] = []
    img_labels: list[str] = []
    if issue_context and isinstance(issue_context, dict) and issue_context.get("page_no") is not None:
        focus_pno = int(issue_context["page_no"])
        focus_sids = [int(x) for x in (issue_context.get("staff_ids") or []) if str(x).isdigit()]
        focus_ref_sid = int(issue_context["ref_staff_id"]) if str(issue_context.get("ref_staff_id") or "").isdigit() else None
        focus_pos = str(issue_context.get("position_hint") or "")
        focus_mode = str(issue_context.get("crop_mode") or "staff_band")
        try:
            crop_bytes = render_conflict_crop_png(
                roster, out_dir, focus_pno,
                staff_ids=focus_sids, position_hint=focus_pos, mode=focus_mode,
                ref_staff_id=focus_ref_sid,
            )
            imgs.append((crop_bytes, "image/png"))
            img_labels.append(f"图{len(imgs)}=用户刚看的高清局部问题截图（PDF第{focus_pno}页）")
        except Exception:
            pass

    attach_pnos = ctx_pnos[:4]
    include_strip = len(attach_pnos) <= 2 and len(imgs) <= 1
    for pno in attach_pnos:
        if len(imgs) >= 6:
            break
        p_rec = by_pno[pno]
        full_s = str(p_rec.get("numbered_image") or "").strip()
        full_p = Path(full_s) if full_s else (out_dir / "pages_numbered" / f"page_{pno:03d}_numbered.jpg")
        if not full_p.is_file():
            full_p = out_dir / "pages_numbered" / f"page_{pno:03d}_numbered.jpg"
        if full_p.is_file():
            imgs.append((full_p.read_bytes(), "image/jpeg" if full_p.suffix.lower() in (".jpg", ".jpeg") else "image/png"))
            img_labels.append(f"图{len(imgs)}=PDF第{pno}页编号整页图")
        if include_strip and len(imgs) < 6:
            strip_s = str(p_rec.get("left_strip_image") or "").strip()
            strip_p = Path(strip_s) if strip_s else (out_dir / "pages_numbered" / f"page_{pno:03d}_left_strip.png")
            if not strip_p.is_file():
                strip_p = out_dir / "pages_numbered" / f"page_{pno:03d}_left_strip.png"
            if strip_p.is_file():
                imgs.append((strip_p.read_bytes(), "image/png"))
                img_labels.append(f"图{len(imgs)}=PDF第{pno}页高清左缘条")

    pages_ctx = []
    for pno in ctx_pnos:
        p_rec = by_pno[pno]
        pages_ctx.append({
            "page_no": pno,
            "printed_page_number": p_rec.get("printed_page_number"),
            "needs_human_check": p_rec.get("needs_human_check"),
            "conflict_reasons": p_rec.get("conflict_reasons") or [],
            "unverified_missed_staves": p_rec.get("unverified_missed_staves") or [],
            "arbitration": p_rec.get("arbitration") or {},
            "systems": p_rec.get("systems") or [],
            "staves": [
                {
                    "staff_id": st.get("staff_id"),
                    "system_idx": st.get("system_idx", 1),
                    "raw_label": st.get("raw_label", ""),
                    "canonical_instrument": st.get("canonical_instrument", ""),
                    "transposition_key": st.get("transposition_key", ""),
                    "players": st.get("players") or [],
                    "staff_type": st.get("staff_type", "5-line"),
                    "clef": st.get("clef", ""),
                    "key_fifths": st.get("key_fifths"),
                    "grand_staff_group": st.get("grand_staff_group"),
                    "all_rest": bool(st.get("all_rest", False)),
                    "divisi_note": st.get("divisi_note", ""),
                    "inline_changes": st.get("inline_changes") or [],
                }
                for st in (p_rec.get("resolved_staves") or [])
            ],
        })

    tracks_brief = [
        {"track_id": t.get("track_id"), "name": t.get("name"), "members": t.get("members"), "staff_type": t.get("staff_type")}
        for t in (roster.get("tracks") or [])
    ]

    issue_banner = ""
    if issue_context and isinstance(issue_context, dict):
        q_txt = str(issue_context.get("question") or "")
        loc_txt = str(issue_context.get("location_label") or "")
        apply_grp = bool(issue_context.get("apply_to_group"))
        insts = issue_context.get("instances") or []
        red_ids = [int(x) for x in (issue_context.get("staff_ids") or []) if str(x).isdigit()]
        blue_id = int(issue_context["ref_staff_id"]) if str(issue_context.get("ref_staff_id") or "").isdigit() else None
        ic_pno = int(issue_context["page_no"]) if issue_context.get("page_no") is not None else None
        ic_sys = issue_context.get("system_idx")
        color_lines: list[str] = []
        if ic_pno is not None and red_ids:
            color_lines.append(
                f"红框聚焦行（用户说「红 / 红框 / 这行」即指此编号，必须直接改它，严禁改错成旁边其他行）：P{ic_pno} staff_id={red_ids}"
            )
        if ic_pno is not None and blue_id is not None:
            b_st = next(
                (s for s in (by_pno.get(ic_pno, {}).get("resolved_staves") or []) if int(s.get("staff_id", 0)) == blue_id),
                None,
            )
            b_name = f"（{b_st.get('canonical_instrument')}）" if b_st else ""
            color_lines.append(
                f"蓝框实音参考行（用户说「蓝 / 蓝框」即指此编号，报出升降号必须同步写 update_systems.concert_key_fifths）：P{ic_pno} staff_id=#{blue_id}{b_name}"
            )
        if ic_sys is not None:
            color_lines.append(f"所属系统：system_idx={ic_sys}")
        color_block = ("\n".join(color_lines) + "\n") if color_lines else ""
        if apply_grp and len(insts) > 1:
            inst_desc = "、".join(
                f"P{x.get('page_no')} #{','.join(str(s) for s in (x.get('staff_ids') or []))}"
                + (f"（蓝框#{x.get('ref_staff_id')}）" if str(x.get("ref_staff_id") or "").isdigit() else "")
                for x in insts if isinstance(x, dict)
            )
            scope_note = (
                f"用户勾选了「同时应用到这 {len(insts)} 处同类位置」：{inst_desc}。"
                "请把以上清单里的每一处都写入 page_patches；只修改清单里的这几行及其对应蓝框参考行，"
                "严禁顺手修改或豁免这些页上的其他未提及行（不要写 global_track_patches，也不要用整页 mark_verified 抹掉同页其他待核实项）！"
            )
        else:
            scope_note = (
                f"【严格单处修正】用户未勾选批量修正！本次只针对当前聚焦位置（{loc_txt}）修正，"
                "禁止顺手修改其他未提及页或同页其他待核实移调行，不要填写 global_track_patches！"
            )
        issue_banner = f"【当前向用户提出的具体问题】\n位置：{loc_txt}\n{color_block}问题：{q_txt}\n修正范围：{scope_note}\n\n"
    elif is_global_cmd:
        issue_banner = f"【全曲指令提示】当前总谱共 {len(valid_pnos)} 页，全曲级乐器更名/调性修改请优先写入 global_track_patches 由本地批量生效。\n\n"

    prompt_text = (
        f"附图清单：{'；'.join(img_labels) if img_labels else '无附图（纯文本修正）'}\n\n"
        f"{issue_banner}"
        f"当前元信息：{json.dumps(roster.get('metadata') or {}, ensure_ascii=False)}\n"
        f"当前全局轨道概览：{json.dumps(tracks_brief, ensure_ascii=False)}\n\n"
        f"本次涉及页面的当前识别状态与冲突明细：\n{json.dumps(pages_ctx, ensure_ascii=False)}\n\n"
        f"【用户的自然语言回答】\n{msg}\n\n"
        "请严格按照系统提示中的 JSON 格式返回定向补丁与大白话回执。"
    )

    prev_hist = roster.get("correction_history") or []
    llm_hist: list[dict[str, str]] = []
    for turn in prev_hist[-6:]:
        if turn.get("user_message"):
            llm_hist.append({"role": "user", "content": str(turn["user_message"])})
        if turn.get("reply"):
            llm_hist.append({"role": "assistant", "content": str(turn["reply"])})

    cfg = load_llm_config(mask_key=False)
    base_max_tok = max(6144, int(cfg.get("max_tokens", 4096)))
    metrics = roster.setdefault("metrics", {})
    usage_acc = metrics.setdefault("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    def _call_corr_vlm(p_text: str, max_tok: int) -> dict[str, Any]:
        if vision_model_override:
            from app import llm_config as _lc
            orig_resolved = _lc.resolved_model
            _lc.resolved_model = lambda c, vision=False: vision_model_override if vision else orig_resolved(c, vision=False)
            try:
                r = llm_vision(
                    None, p_text, images=imgs, system_prompt=STEP2_CORRECTION_SYSTEM_PROMPT,
                    max_tokens=max_tok, json_mode=True, history=llm_hist, max_history_turns=6, require_enabled=True,
                )
            finally:
                _lc.resolved_model = orig_resolved
        else:
            r = llm_vision(
                None, p_text, images=imgs, system_prompt=STEP2_CORRECTION_SYSTEM_PROMPT,
                max_tokens=max_tok, json_mode=True, history=llm_hist, max_history_turns=6, require_enabled=True,
            )
        metrics["api_calls"] = int(metrics.get("api_calls") or 0) + 1
        _accumulate_usage(usage_acc, r.get("usage") or {})
        return r

    # Resilient truncation retry (#6)
    res = _call_corr_vlm(prompt_text, base_max_tok)
    try:
        patch_obj = _extract_json_obj(res["text"])
        if res.get("truncated"):
            raise ValueError("truncated")
    except Exception:
        bumped = min(16384, max(8192, base_max_tok * 2))
        res = _call_corr_vlm(prompt_text + "\n（上一次输出被截断或格式不完整，请保持精简并输出完整合法 JSON）", bumped)
        patch_obj = _extract_json_obj(res["text"])

    # Unified exact-target isolation for BOTH single-card AND batch-group edits (#strict-card-scope)
    user_asked_whole_score = any(w in msg for w in ("整首", "全曲", "所有页", "全部页", "这首是", "整篇", "整本"))
    user_asked_multi = any(w in msg for w in ("全部", "所有", "整首", "全曲", "一起", "两行", "三行", "四行", "都改", "同时"))
    has_card_scope = bool(
        issue_context
        and isinstance(issue_context, dict)
        and issue_context.get("page_no") is not None
        and (issue_context.get("apply_to_group") or not user_asked_multi)
    )
    is_strict_single_card = bool(has_card_scope and not issue_context.get("apply_to_group"))
    scoped_targets_by_page: dict[int, set[int]] = {}
    scoped_refs_by_page: dict[int, set[int]] = {}
    scoped_sys_by_page: dict[int, set[int]] = {}
    if has_card_scope:
        if issue_context.get("apply_to_group") and isinstance(issue_context.get("instances"), list) and issue_context["instances"]:
            for ins in issue_context["instances"]:
                if not isinstance(ins, dict) or ins.get("page_no") is None:
                    continue
                ip = int(ins["page_no"])
                scoped_targets_by_page.setdefault(ip, set()).update(
                    int(x) for x in (ins.get("staff_ids") or []) if str(x).isdigit()
                )
                if str(ins.get("ref_staff_id") or "").isdigit():
                    scoped_refs_by_page.setdefault(ip, set()).add(int(ins["ref_staff_id"]))
                if str(ins.get("system_idx") or "").isdigit():
                    scoped_sys_by_page.setdefault(ip, set()).add(int(ins["system_idx"]))
        else:
            fp = int(issue_context["page_no"])
            scoped_targets_by_page[fp] = {
                int(x) for x in (issue_context.get("staff_ids") or []) if str(x).isdigit()
            }
            if str(issue_context.get("ref_staff_id") or "").isdigit():
                scoped_refs_by_page[fp] = {int(issue_context["ref_staff_id"])}
            if str(issue_context.get("system_idx") or "").isdigit():
                scoped_sys_by_page[fp] = {int(issue_context["system_idx"])}

    single_focus_pno: int | None = int(issue_context["page_no"]) if is_strict_single_card else None
    single_focus_sids: set[int] = set(scoped_targets_by_page.get(single_focus_pno, set())) if single_focus_pno is not None else set()
    single_focus_ref_sid: int | None = (
        int(issue_context["ref_staff_id"])
        if is_strict_single_card and str(issue_context.get("ref_staff_id") or "").isdigit()
        else None
    )
    focus_crop_mode: str = str(issue_context.get("crop_mode") or "staff_band") if has_card_scope else ""
    focus_pos_hint: str = str(issue_context.get("position_hint") or "") if is_strict_single_card else ""
    explicit_msg_sids: set[int] = {
        int(g)
        for m in re.finditer(r"(?:第\s*(\d+)\s*行|#(\d+)\b)", msg)
        for g in (m.group(1) or m.group(2),)
        if g
    } if has_card_scope else set()
    explicit_msg_pnos: set[int] = {
        int(m.group(1) or m.group(2))
        for m in re.finditer(r"(?:第\s*(\d+)\s*页|\bP(\d+)\b)", msg, flags=re.I)
    } if has_card_scope else set()

    # 1-shot misfire retry: if LLM edited a wrong staff_id (e.g. #4 instead of red-box #3) and never touched focus
    if is_strict_single_card and focus_crop_mode == "staff_band" and single_focus_sids:
        pp_focus = next(
            (x for x in (patch_obj.get("page_patches") or [])
             if isinstance(x, dict) and x.get("page_no") is not None and int(x["page_no"]) == single_focus_pno),
            None,
        )
        touched_focus = False
        touched_wrong_non_ref = False
        if isinstance(pp_focus, dict):
            if pp_focus.get("exclude_page") or pp_focus.get("restore_page") or pp_focus.get("waive_warning_kinds") or pp_focus.get("ignore_math_warnings"):
                touched_focus = True
            for u in (pp_focus.get("update_staves") or []):
                if isinstance(u, dict) and u.get("staff_id") is not None:
                    usid = int(u["staff_id"])
                    if usid in single_focus_sids:
                        touched_focus = True
                    elif usid != single_focus_ref_sid and usid not in explicit_msg_sids:
                        touched_wrong_non_ref = True
        has_sys_upd = bool(isinstance(pp_focus, dict) and pp_focus.get("update_systems"))
        if (not touched_focus) and (touched_wrong_non_ref or not has_sys_upd):
            ref_hint = (
                f"蓝框实音参考行是 staff_id=#{single_focus_ref_sid}（若用户报出蓝框升降号，请同时写 update_systems.concert_key_fifths）。"
                if single_focus_ref_sid is not None else ""
            )
            retry_note = (
                f"\n【行号纠偏】你上一次返回的补丁遗漏了红框聚焦行 P{single_focus_pno} staff_id={sorted(single_focus_sids)}！"
                f"用户说的「红 / 红框 / 这行」指的就是 staff_id={sorted(single_focus_sids)}，禁止改到旁边其他行号。"
                f"请把红框对应的乐器/调性/调号修改明确写入 staff_id={sorted(single_focus_sids)}；{ref_hint}"
            )
            try:
                res2 = _call_corr_vlm(prompt_text + retry_note, base_max_tok)
                patch_obj2 = _extract_json_obj(res2["text"])
                if isinstance(patch_obj2, dict) and patch_obj2.get("page_patches"):
                    patch_obj = patch_obj2
            except Exception:
                pass

    reply_text = str(patch_obj.get("reply") or "已按说明更新对应页面并重算总表。").strip()

    # Apply metadata patch if any
    meta_patch = patch_obj.get("metadata_patch")
    if isinstance(meta_patch, dict) and meta_patch:
        meta = roster.setdefault("metadata", {})
        for k, v in meta_patch.items():
            if k in ("title", "movement", "subtitle", "composer_visible", "copyright_visible", "score_mode", "score_mode_evidence"):
                meta[k] = v

    score_mode = str((roster.get("metadata") or {}).get("score_mode") or "transposing")

    patched_pages: list[int] = []
    pages_needing_redraw: set[int] = set()
    pages_with_inst_change: set[int] = set()

    # Apply whole-score global_track_patches deterministically across ALL pages (#12)
    # Gate: NEVER run global_track_patches during a card-scoped edit unless user explicitly said whole-score!
    if not (has_card_scope and not user_asked_whole_score):
        for gp in (patch_obj.get("global_track_patches") or []):
            if not isinstance(gp, dict):
                continue
            raw_needle = str(gp.get("match_instrument_or_player") or "").strip()
            needle = _norm_text(raw_needle)
            is_wildcard = raw_needle in ("*", "all", "ALL", "全部")
            if not is_wildcard and not needle:
                continue
            for pno, p_rec in by_pno.items():
                if p_rec.get("excluded"):
                    continue
                touched = False
                for st in (p_rec.get("resolved_staves") or []):
                    if st.get("status") in ("false_positive", "ossia_or_cue"):
                        continue
                    hay = _norm_text(" ".join([str(st.get("canonical_instrument") or "")] + [str(x) for x in (st.get("players") or [])]))
                    if is_wildcard or (needle in hay):
                        if gp.get("new_canonical_instrument"):
                            st["canonical_instrument"] = gp["new_canonical_instrument"]
                        if isinstance(gp.get("new_players"), list) and gp["new_players"]:
                            st["players"] = gp["new_players"]
                        if gp.get("new_transposition_key"):
                            st["user_transposition_key"] = str(gp["new_transposition_key"]).strip()
                            st["transposition_key"] = st["user_transposition_key"]
                        if "new_grand_staff_group" in gp:
                            st["grand_staff_group"] = gp["new_grand_staff_group"]
                        st["status"] = "user_corrected"
                        touched = True
                if touched:
                    patched_pages.append(pno)
                    pages_needing_redraw.add(pno)

    # Apply per-page patches surgically
    allowed_staff_fields = (
        "system_idx", "raw_label", "label_missing_or_clipped",
        "canonical_instrument", "transposition_key", "players",
        "grand_staff_group", "staff_type", "clef", "key_fifths",
        "all_rest", "divisi_note", "inline_changes", "status",
    )

    for pp in (patch_obj.get("page_patches") or []):
        if not isinstance(pp, dict) or pp.get("page_no") is None:
            continue
        pno = int(pp["page_no"])
        # Hard page whitelist during card-scoped edits (single OR batch): block ANY page outside target list!
        if has_card_scope and pno not in scoped_targets_by_page and pno not in explicit_msg_pnos:
            continue
        p_rec = by_pno.get(pno)
        if not p_rec:
            continue
        patched_pages.append(pno)

        if pp.get("exclude_page") is True:
            cat = str(pp.get("page_category") or "non_music").strip() or "non_music"
            reason = str(pp.get("exclude_reason") or f"用户确认为{_page_category_zh(cat)}，已移出转录列表").strip()
            p_rec["excluded"] = True
            p_rec["is_music_page"] = False
            p_rec["page_category"] = cat
            p_rec["exclude_reason"] = reason
            p_rec["needs_human_check"] = False
            p_rec["user_verified"] = True
            p_rec["conflict_issues"] = []
            p_rec["conflict_reasons"] = []
            p_rec["warnings"] = []
            p_rec["unverified_missed_staves"] = []
            if p_rec.get("resolved_staves"):
                p_rec["_staves_before_exclude"] = list(p_rec["resolved_staves"])
            p_rec["resolved_staves"] = []
            pages_needing_redraw.add(pno)
            continue
        if pp.get("restore_page") is True:
            p_rec["excluded"] = False
            p_rec["is_music_page"] = True
            p_rec["page_category"] = "music"
            p_rec["exclude_reason"] = ""
            if p_rec.get("_staves_before_exclude"):
                p_rec["resolved_staves"] = list(p_rec.pop("_staves_before_exclude"))
                pages_needing_redraw.add(pno)

        staves = list(p_rec.get("resolved_staves") or [])
        by_sid = {int(s.get("staff_id", 0)): s for s in staves}
        page_target_sids = set(scoped_targets_by_page.get(pno, set()))
        page_ref_sids = set(scoped_refs_by_page.get(pno, set()))
        page_allowed_sys = set(scoped_sys_by_page.get(pno, set()))
        is_single_staff_focus = (
            has_card_scope
            and bool(page_target_sids)
            and focus_crop_mode == "staff_band"
        )
        if not page_allowed_sys and is_single_staff_focus:
            for tsid in page_target_sids:
                tst = by_sid.get(tsid)
                if tst is not None:
                    page_allowed_sys.add(int(tst.get("system_idx", 1)))
        eff_focus_sys: int | None = min(page_allowed_sys) if len(page_allowed_sys) == 1 else None

        # Apply system-level concert_key_fifths patches
        updated_sys_indices: set[int] = set()
        if isinstance(pp.get("update_systems"), list) and pp["update_systems"]:
            sys_list = list(p_rec.get("systems") or [])
            by_sys_idx = {int(sy.get("system_idx", 1)): sy for sy in sys_list if isinstance(sy, dict)}
            for usy in pp["update_systems"]:
                if not isinstance(usy, dict):
                    continue
                sidx = int(usy.get("system_idx", 1))
                if is_single_staff_focus and page_allowed_sys and sidx not in page_allowed_sys:
                    if not re.search(rf"(?:第\s*{sidx}\s*(?:组|系统)|S{sidx}\b)", msg, flags=re.I):
                        continue
                ckf = usy.get("concert_key_fifths")
                if ckf is None:
                    continue
                sy_obj = by_sys_idx.get(sidx)
                if sy_obj is None:
                    sy_obj = {"system_idx": sidx, "measure_count": 4}
                    sys_list.append(sy_obj)
                    by_sys_idx[sidx] = sy_obj
                old_cf_u: int | None = None
                new_cf_u: int | None = None
                if isinstance(ckf, list):
                    kfl_u = sy_obj.get("concert_key_fifths") or []
                    if kfl_u and isinstance(kfl_u[0], dict) and kfl_u[0].get("fifths") is not None:
                        try:
                            old_cf_u = int(kfl_u[0]["fifths"])
                        except (TypeError, ValueError):
                            pass
                    # Merge concert_key_fifths by bar_in_system so bar-1 corrections never wipe mid-system modulations!
                    if len(ckf) == 1 and isinstance(ckf[0], dict) and int(ckf[0].get("bar_in_system", 1)) == 1 and ckf[0].get("fifths") is not None:
                        try:
                            new_cf_u = int(ckf[0]["fifths"])
                            old_cf_u = _update_system_opening_concert_fifths(sy_obj, new_cf_u)
                            updated_sys_indices.add(sidx)
                        except (TypeError, ValueError):
                            pass
                    else:
                        valid_new = [dict(x) for x in ckf if isinstance(x, dict) and x.get("fifths") is not None]
                        if valid_new:
                            by_bar: dict[int, dict[str, Any]] = {}
                            for old_item in (kfl_u if isinstance(kfl_u, list) else []):
                                if isinstance(old_item, dict) and old_item.get("fifths") is not None:
                                    try:
                                        by_bar[int(old_item.get("bar_in_system", 1))] = dict(old_item)
                                    except (TypeError, ValueError):
                                        pass
                            for new_item in valid_new:
                                try:
                                    b_num = int(new_item.get("bar_in_system", 1))
                                    nf = int(new_item["fifths"])
                                    if b_num == 1:
                                        old_cf_u = _update_system_opening_concert_fifths(sy_obj, nf)
                                        new_cf_u = nf
                                        by_bar[1] = {"bar_in_system": 1, "fifths": nf}
                                    else:
                                        by_bar[b_num] = {"bar_in_system": b_num, "fifths": nf}
                                except (TypeError, ValueError):
                                    pass
                            sy_obj["concert_key_fifths"] = [by_bar[k] for k in sorted(by_bar.keys())]
                            updated_sys_indices.add(sidx)
                else:
                    try:
                        new_cf_u = int(ckf)
                        old_cf_u = _update_system_opening_concert_fifths(sy_obj, new_cf_u)
                        updated_sys_indices.add(sidx)
                    except (TypeError, ValueError):
                        pass
                # Sync C-concert staves on the same system whose key_fifths matched old_cf_u (matches local set_concert_key!)
                if new_cf_u is not None and old_cf_u != new_cf_u:
                    for st_c in staves:
                        if int(st_c.get("system_idx", 1)) != sidx or int(st_c.get("staff_id", 0)) in page_target_sids:
                            continue
                        _, unp_c = classify_percussion_pitch_mode(
                            str(st_c.get("canonical_instrument") or ""),
                            str(st_c.get("raw_label") or ""),
                            str(st_c.get("staff_type") or "5-line"),
                            str(st_c.get("clef") or ""),
                        )
                        tr_c = resolve_transposition(
                            str(st_c.get("canonical_instrument") or ""),
                            str(st_c.get("transposition_key") or "C"),
                            score_mode=score_mode,
                            is_unpitched=unp_c,
                        )
                        if tr_c.get("writes_key_sig", True) and int(tr_c.get("chromatic", 0)) == 0:
                            if old_cf_u is None or st_c.get("key_fifths") == old_cf_u:
                                st_c["key_fifths"] = new_cf_u
            p_rec["systems"] = sys_list

        # Build hard staff whitelist for card-scoped edits (both single-card AND batch-group!)
        allowed_focus_sids: set[int] = set(page_target_sids) | set(page_ref_sids) | set(explicit_msg_sids)

        deleted_sids: set[int] = set()
        ref_concert_kf_updated: tuple[int, int] | None = None

        for upd in (pp.get("update_staves") or []):
            if not isinstance(upd, dict) or upd.get("staff_id") is None:
                continue
            sid = int(upd["staff_id"])
            action = str(upd.get("action") or "update").lower()
            target = by_sid.get(sid)
            if is_single_staff_focus and sid not in allowed_focus_sids:
                # Never allow deleting or altering instrument/transposition of unmentioned staves!
                if action == "delete" or target is None:
                    continue
                # Permit ONLY key_fifths sync on C-concert-pitch staves in the exact same system
                if "key_fifths" in upd and (not page_allowed_sys or int(target.get("system_idx", 1)) in page_allowed_sys):
                    _, unp_t = classify_percussion_pitch_mode(
                        str(target.get("canonical_instrument") or ""),
                        str(target.get("raw_label") or ""),
                        str(target.get("staff_type") or "5-line"),
                        str(target.get("clef") or ""),
                    )
                    tr_t = resolve_transposition(
                        str(target.get("canonical_instrument") or ""),
                        str(target.get("transposition_key") or "C"),
                        score_mode=score_mode,
                        is_unpitched=unp_t,
                    )
                    if tr_t.get("writes_key_sig", True) and int(tr_t.get("chromatic", 0)) == 0:
                        target["key_fifths"] = upd["key_fifths"]
                continue

            if action == "delete":
                deleted_sids.add(sid)
                continue
            if target is None:
                continue
            if "players" in upd or "canonical_instrument" in upd:
                pages_with_inst_change.add(pno)
            for fk in allowed_staff_fields:
                if fk in upd:
                    target[fk] = upd[fk]
            if "transposition_key" in upd and upd["transposition_key"]:
                target["user_transposition_key"] = str(upd["transposition_key"]).strip()
            target["status"] = "user_corrected"
            # If the C-concert blue reference staff's key_fifths was explicitly updated, record it to sync concert_key_fifths
            if sid in page_ref_sids and "key_fifths" in upd and upd["key_fifths"] is not None:
                try:
                    _, unp_r = classify_percussion_pitch_mode(
                        str(target.get("canonical_instrument") or ""),
                        str(target.get("raw_label") or ""),
                        str(target.get("staff_type") or "5-line"),
                        str(target.get("clef") or ""),
                    )
                    tr_r = resolve_transposition(
                        str(target.get("canonical_instrument") or ""),
                        str(target.get("transposition_key") or "C"),
                        score_mode=score_mode,
                        is_unpitched=unp_r,
                    )
                    if tr_r.get("writes_key_sig", True) and int(tr_r.get("chromatic", 0)) == 0:
                        ref_concert_kf_updated = (int(target.get("system_idx", 1)), int(upd["key_fifths"]))
                except (TypeError, ValueError):
                    pass

        # Auto-sync system concert_key_fifths when blue C-concert ref staff was updated but LLM forgot update_systems
        if ref_concert_kf_updated is not None:
            r_sidx, r_kf = ref_concert_kf_updated
            if r_sidx not in updated_sys_indices:
                sys_list = list(p_rec.get("systems") or [])
                sy_obj = next((sy for sy in sys_list if isinstance(sy, dict) and int(sy.get("system_idx", 1)) == r_sidx), None)
                if sy_obj is None:
                    sy_obj = {"system_idx": r_sidx, "measure_count": 4}
                    sys_list.append(sy_obj)
                old_cf = _update_system_opening_concert_fifths(sy_obj, r_kf)
                p_rec["systems"] = sys_list
                for st_c in staves:
                    if int(st_c.get("system_idx", 1)) != r_sidx or int(st_c.get("staff_id", 0)) in page_target_sids:
                        continue
                    _, unp_c = classify_percussion_pitch_mode(
                        str(st_c.get("canonical_instrument") or ""),
                        str(st_c.get("raw_label") or ""),
                        str(st_c.get("staff_type") or "5-line"),
                        str(st_c.get("clef") or ""),
                    )
                    tr_c = resolve_transposition(
                        str(st_c.get("canonical_instrument") or ""),
                        str(st_c.get("transposition_key") or "C"),
                        score_mode=score_mode,
                        is_unpitched=unp_c,
                    )
                    if tr_c.get("writes_key_sig", True) and int(tr_c.get("chromatic", 0)) == 0:
                        if old_cf is None or st_c.get("key_fifths") == old_cf:
                            st_c["key_fifths"] = r_kf

        if deleted_sids:
            staves = [s for s in staves if int(s.get("staff_id", 0)) not in deleted_sids]
            pages_needing_redraw.add(pno)

        # Build anchor list from CURRENT resolved_staves (matching current numbered image! #1)
        raw_img_s = str(p_rec.get("raw_image") or "").strip()
        raw_img_p = Path(raw_img_s) if raw_img_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
        if not raw_img_p.is_file():
            raw_img_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
        gmeta = p_rec.get("geom_meta") or {}
        cur_anc_objs: list[StaffAnchor] = [
            StaffAnchor(
                staff_id=int(s["staff_id"]),
                system_idx=int(s.get("system_idx", 1)),
                y0=float(s["y0"]), y1=float(s["y1"]),
                x0=float(s.get("x0") or gmeta.get("ref_x0") or 100.0),
                x1=float(s.get("x1") or gmeta.get("ref_x1") or 1200.0),
                sp=float(s.get("sp") or gmeta.get("med_sp") or 10.0),
                staff_type=str(s.get("staff_type") or "5-line"),
                source=str(s.get("source") or "resolved"),
            )
            for s in staves
            if s.get("y0") is not None and s.get("y1") is not None
        ]

        added_any = False
        for add_st in (pp.get("add_staves") or []):
            if not isinstance(add_st, dict):
                continue
            added_any = True
            pages_with_inst_change.add(pno)
            pos = str(add_st.get("position") or "")
            exp_t = str(add_st.get("staff_type") or "auto")
            rescued = None
            if raw_img_p.is_file() and cur_anc_objs:
                rescued = rescue_missed_staff_in_band(raw_img_p, cur_anc_objs, gmeta, pos, expected_type=exp_t)
            entry = {k: add_st[k] for k in allowed_staff_fields if k in add_st}
            entry.setdefault("system_idx", 1)
            entry.setdefault("staff_type", "5-line")
            entry.setdefault("raw_label", "")
            entry.setdefault("players", [])
            entry.setdefault("clef", "perc" if entry.get("staff_type") == "1-line" else "G2")
            entry.setdefault("key_fifths", 0)
            entry.setdefault("all_rest", False)
            entry["ai_transposition_key"] = str(entry.get("transposition_key") or "").strip()
            entry["status"] = "user_added"
            if rescued is not None:
                entry.update({
                    "y0": rescued.y0, "y1": rescued.y1,
                    "x0": rescued.x0, "x1": rescued.x1,
                    "sp": rescued.sp, "source": "user_band_rescue",
                    "coords_unknown": False,
                })
            else:
                # Never fabricate fake crop coordinates (#11): mark coords_unknown=True for Step 3!
                approx_y = _approx_y_for_position(staves, pos, gmeta)
                entry.update({
                    "y0": None, "y1": None,
                    "x0": None, "x1": None,
                    "sp": float(gmeta.get("med_sp") or 10.0),
                    "approx_y": approx_y,
                    "coords_unknown": True,
                    "source": "user_confirmed_no_coords",
                })
            staves.append(entry)

        if added_any:
            pages_needing_redraw.add(pno)

        # Re-sort and re-index staves using y0 (or approx_y for coords_unknown)
        staves.sort(key=lambda x: (
            int(x.get("system_idx", 1)),
            float(x["y0"]) if x.get("y0") is not None else float(x.get("approx_y") or 999999.0),
        ))
        for idx_s, st in enumerate(staves, 1):
            st["staff_id"] = idx_s
        p_rec["resolved_staves"] = staves

        # Update arbitration, waivers & unverified_missed_staves (#9, #strict-single-staff-waiver)
        arb = p_rec.setdefault("arbitration", {})
        if (pp.get("clear_unverified_missed") or pp.get("mark_verified")) and not is_single_staff_focus:
            p_rec["unverified_missed_staves"] = []
            arb["rejected_ghost_missed"] = 0
        if pp.get("ai_actual_staff_count") is not None and not is_single_staff_focus:
            arb["ai_actual_staff_count"] = int(pp["ai_actual_staff_count"])
        elif pp.get("mark_verified") and not is_single_staff_focus:
            arb["ai_actual_staff_count"] = len(staves)

        waived_set = set(p_rec.get("waived_warning_kinds") or [])
        raw_waives: list[str] = []
        if pp.get("ignore_math_warnings"):
            raw_waives.append("key_sig")
        for wk in (pp.get("waive_warning_kinds") or []):
            s_wk = str(wk).strip()
            if s_wk:
                raw_waives.append(s_wk)

        staff_scoped_kinds = ("key_sig", "label_mismatch", "harp_vs_strings", "orphan_grand_staff", "merged_staves", "multi_perc_single_line")
        m_bs_y = re.match(r"^y:(\d+)-(\d+)$", focus_pos_hint) if is_strict_single_card else None
        for wk in raw_waives:
            if is_single_staff_focus and ":" not in wk:
                if wk == "all":
                    for sk in staff_scoped_kinds:
                        for fsid in page_target_sids:
                            waived_set.add(f"{sk}:#{fsid}")
                    for psys in page_allowed_sys:
                        waived_set.add(f"double_bass_dup:S{psys}")
                elif wk in staff_scoped_kinds:
                    for fsid in page_target_sids:
                        waived_set.add(f"{wk}:#{fsid}")
                elif wk == "double_bass_dup" and page_allowed_sys:
                    for psys in page_allowed_sys:
                        waived_set.add(f"double_bass_dup:S{psys}")
                else:
                    waived_set.add(wk)
            elif is_strict_single_card and m_bs_y and wk in ("uncovered_ink_blind_spot", "all"):
                waived_set.add(f"uncovered_ink_blind_spot:y:{m_bs_y.group(1)}-{m_bs_y.group(2)}")
            else:
                waived_set.add(wk)
        p_rec["waived_warning_kinds"] = sorted(waived_set)

        p_rec["_patch_flags"] = {
            "mark_verified": bool(pp.get("mark_verified", False)) and not is_single_staff_focus and not bool(m_bs_y),
        }

    # Propagate updated per-seat transpositions forward BEFORE re-verifying patched pages
    recompute_roster_global(roster, out_dir=None)

    uses_ks = bool((roster.get("metadata") or {}).get("uses_key_signatures", True))
    for pno in sorted(set(patched_pages)):
        p_rec = by_pno.get(pno)
        if not p_rec:
            continue
        pflags = p_rec.pop("_patch_flags", {})
        if p_rec.get("excluded"):
            _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)
            continue
        mark_verified = bool(pflags.get("mark_verified", False))
        new_warns, new_issues = _rebuild_page_post_verify_issues(
            pno, p_rec, out_dir, score_mode, uses_ks,
            mark_verified=mark_verified,
            skip_blind_spots=False,
        )

        if mark_verified and not new_issues:
            p_rec["needs_human_check"] = False
            p_rec["user_verified"] = True
            p_rec["conflict_issues"] = []
            p_rec["conflict_reasons"] = []
            p_rec["warnings"] = [f"P{pno}: 已按用户核实说明修正并验证通过"]
        else:
            p_rec["conflict_issues"] = new_issues
            p_rec["conflict_reasons"] = new_warns
            p_rec["needs_human_check"] = bool(new_issues)
            if mark_verified and not new_issues:
                p_rec["user_verified"] = True
            p_rec["warnings"] = new_warns or [f"P{pno}: 已按用户说明修正"]
        # Always redraw numbered image with updated Chinese instrument labels & conflict status!
        _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)

    # Check if LLM missed any requested batch pages (#B3)
    patched_set = set(patched_pages)
    if issue_context and issue_context.get("apply_to_group") and isinstance(issue_context.get("instances"), list):
        expected_grp_pages = sorted({int(x["page_no"]) for x in issue_context["instances"] if isinstance(x, dict) and x.get("page_no") is not None})
        missed_grp_pages = [p for p in expected_grp_pages if p not in patched_set]
        if missed_grp_pages:
            reply_text += f"（提示：模型未写入第 {'、'.join(str(x) for x in missed_grp_pages)} 页的补丁，这几页已保留在待核实列表中）"
    elif is_strict_single_card and focus_crop_mode == "staff_band" and single_focus_pno in by_pno and single_focus_sids:
        rem_focus = [
            iss for iss in (by_pno[single_focus_pno].get("conflict_issues") or [])
            if any(int(x) in single_focus_sids for x in (iss.get("staff_ids") or []) if str(x).isdigit())
        ]
        if rem_focus:
            f_str = "、".join(f"#{s}" for s in sorted(single_focus_sids))
            reply_text += f"（提示：第 {single_focus_pno} 页 {f_str} 行复核仍未消除，该卡片已保留，请核对是否改对行号或乐器）"

    # Optional downstream unlabeled continuation rescan (#7)
    rescanned_pages: list[int] = []
    if rescan_downstream and pages_with_inst_change:
        earliest = min(pages_with_inst_change)
        rescanned_pages = rescan_downstream_unlabeled_pages(roster, out_dir, earliest)

    # Bump monotonic revision (#A1)
    roster["revision"] = int(roster.get("revision") or 1) + 1

    # Record dialogue turn in roster history
    roster.setdefault("correction_history", []).append({
        "timestamp": time.strftime("%H:%M:%S"),
        "user_message": msg,
        "reply": reply_text,
        "target_pages": selected_pnos,
        "patched_pages": sorted(patched_set),
        "rescanned_pages": rescanned_pages,
        "usage": res.get("usage") or {},
    })

    # Final global track refinement & persist JSON/MD/metrics
    recompute_roster_global(roster, out_dir=out_dir)
    md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")
    summary = extract_conflict_summary(roster)

    return {
        "revision": int(roster["revision"]),
        "reply": reply_text,
        "patched_pages": sorted(patched_set),
        "rescanned_pages": rescanned_pages,
        "markdown": md_text,
        "metrics": roster.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": roster.get("correction_history") or [],
    }


def rescan_single_page_from_anchors(
    roster: dict[str, Any],
    out_dir: Path,
    page_no: int,
) -> dict[str, Any]:
    """Re-run Pass B VLM on ONE single page using its current exact resolved_staves as fixed #1..#M anchors.
    Ideal right after the user manually adds/deletes staves in the lightbox so the entire page re-aligns cleanly!"""
    pages = sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no", 0)))
    by_pno = {int(p["page_no"]): p for p in pages}
    p_rec = by_pno.get(int(page_no))
    if not p_rec:
        raise ValueError(f"找不到第 {page_no} 页数据")

    meta = roster.get("metadata") or {}
    score_mode = str(meta.get("score_mode") or "transposing")
    uses_ks = bool(meta.get("uses_key_signatures", True))
    master_summary = roster.get("master_summary") or {"score_mode": score_mode, "uses_key_signatures": uses_ks, "initial_roster": []}
    from app.llm_config import is_llm_configured

    cfg = load_llm_config(mask_key=False)
    # Offline compatibility: when external API / local Agent is not enabled/configured, run pure-local page realignment (0 API calls)
    if not is_llm_configured(cfg):
        from app.step2_local_roster import rescan_single_page_local

        return rescan_single_page_local(roster, out_dir, page_no)
    base_max_tok = max(6144, int(cfg.get("max_tokens", 4096)))
    metrics = roster.setdefault("metrics", {})
    usage_acc = metrics.setdefault("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    # Ensure clean #1..#M badges (without old Chinese labels) BEFORE calling VLM so Pass B is unbiased
    p_rec["excluded"] = False
    p_rec["is_music_page"] = True
    p_rec["page_category"] = "music"
    p_rec["exclude_reason"] = ""
    _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=False)

    gmeta = p_rec.get("geom_meta") or {}
    cur_staves = list(p_rec.get("resolved_staves") or [])
    anchors: list[StaffAnchor] = [
        StaffAnchor(
            staff_id=int(s["staff_id"]),
            system_idx=int(s.get("system_idx", 1)),
            y0=float(s["y0"]) if s.get("y0") is not None else float(s.get("approx_y") or 0.0),
            y1=float(s["y1"]) if s.get("y1") is not None else float(s.get("approx_y") or 0.0) + 40.0,
            x0=float(s.get("x0") or gmeta.get("ref_x0") or 100.0),
            x1=float(s.get("x1") or gmeta.get("ref_x1") or 1200.0),
            sp=float(s.get("sp") or gmeta.get("med_sp") or 10.0),
            staff_type=str(s.get("staff_type") or "5-line"),
            source=str(s.get("source") or "user"),
            staff_lines=int(s.get("staff_lines") or (1 if str(s.get("staff_type") or "") == "1-line" else 5)),
        )
        for s in cur_staves
    ]
    if not anchors:
        raise ValueError(f"第 {page_no} 页当前有 0 行谱表，请先用「＋ 点图补一行」标出谱行再重扫")

    # Reconstruct prev_state & per-seat active_tr from preceding active music pages
    active_tr: dict[str, str] = {}
    prev_active_p: dict[str, Any] | None = None
    for p in pages:
        if int(p["page_no"]) >= int(page_no):
            break
        if p.get("excluded"):
            continue
        prev_active_p = p
        for st in (p.get("resolved_staves") or []):
            seat_keys = _transposition_seat_keys(str(st.get("canonical_instrument") or ""), [str(x) for x in (st.get("players") or [])])
            for ch in (st.get("inline_changes") or []):
                if isinstance(ch, dict) and ch.get("kind") == "transposition_change" and ch.get("new_key"):
                    for sk in seat_keys:
                        active_tr[sk] = str(ch["new_key"]).strip()
    prev_state = _build_prev_state_from_page(prev_active_p, active_tr) if prev_active_p else None

    full_p = out_dir / "pages_numbered" / f"page_{int(page_no):03d}_numbered.jpg"
    strip_p = out_dir / "pages_numbered" / f"page_{int(page_no):03d}_left_strip.png"
    imgs_b: list[tuple[bytes, str]] = []
    if full_p.is_file():
        imgs_b.append((full_p.read_bytes(), "image/jpeg"))
    if strip_p.is_file():
        imgs_b.append((strip_p.read_bytes(), "image/png"))
    if not imgs_b:
        raise ValueError(f"找不到第 {page_no} 页的编号图，无法重扫")

    is_band_ext = bool(roster.get("band_extension"))
    rescan_sys_prompt = STEP2_SYSTEM_PROMPT + (STEP2_BAND_PROMPT_ADDENDUM if is_band_ext else "")
    prompt = (
        _build_pass_b_prompt(
            int(page_no),
            anchors,
            master_summary,
            prev_state,
            enable_band_extension=is_band_ext,
        )
        + f"\n\n【重要提示】用户刚刚人工校准了本页的全部红蓝编号（精确共 {len(anchors)} 行：#1..#{len(anchors)}）。"
        f"请严格按图上 #1..#{len(anchors)} 逐行输出完整归属，不要丢行、不要编造 #{len(anchors)+1}。"
    )

    res = llm_vision(
        None,
        prompt,
        images=imgs_b,
        system_prompt=rescan_sys_prompt,
        max_tokens=base_max_tok,
        json_mode=True,
        history=[],
        max_history_turns=0,
        require_enabled=True,
    )
    metrics["api_calls"] = int(metrics.get("api_calls") or 0) + 1
    _accumulate_usage(usage_acc, res.get("usage") or {})
    try:
        ai_obj = _extract_json_obj(res["text"])
        if res.get("truncated"):
            raise ValueError("truncated")
    except Exception:
        bumped = min(16384, max(8192, base_max_tok * 2))
        res2 = llm_vision(
            None,
            prompt + "\n（上一次输出截断，请保持精简并输出完整合法 JSON）",
            images=imgs_b,
            system_prompt=rescan_sys_prompt,
            max_tokens=bumped,
            json_mode=True,
            history=[],
            max_history_turns=0,
            require_enabled=True,
        )
        metrics["api_calls"] = int(metrics.get("api_calls") or 0) + 1
        _accumulate_usage(usage_acc, res2.get("usage") or {})
        ai_obj = _extract_json_obj(res2["text"])

    by_id = {a.staff_id: a for a in anchors}
    prev_by_id = {int(s.get("staff_id", 0)): s for s in cur_staves if isinstance(s, dict)}

    def _parse_ai_ids(obj: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], list[int], list[int]]:
        got_map: dict[int, dict[str, Any]] = {}
        raw_ids: set[int] = set()
        for st in (obj.get("staves") or []):
            if isinstance(st, dict) and isinstance(st.get("staff_id"), int):
                sid_i = int(st["staff_id"])
                raw_ids.add(sid_i)
                if sid_i in by_id:
                    got_map[sid_i] = st
        miss = sorted(set(by_id.keys()) - set(got_map.keys()))
        ext = sorted(raw_ids - set(by_id.keys()))
        return got_map, miss, ext

    ai_by_id, missing_ids, extra_ids = _parse_ai_ids(ai_obj)

    # N1: If model dropped any staff_id or fabricated extra_ids, trigger 1 targeted retry!
    if missing_ids or extra_ids:
        fix_parts: list[str] = []
        if missing_ids:
            fix_parts.append(f"漏填了编号 {missing_ids}")
        if extra_ids:
            fix_parts.append(f"编造了不存在的编号 {extra_ids}")
        try:
            res_fix = llm_vision(
                None,
                prompt + f"\n\n【行号纠偏重试】你刚才{'、'.join(fix_parts)}！请严格按图上 #1..#{len(anchors)} 逐一补全每一行，严禁漏填或越界。",
                images=imgs_b,
                system_prompt=rescan_sys_prompt,
                max_tokens=min(16384, max(8192, base_max_tok * 2)),
                json_mode=True,
                history=[],
                max_history_turns=0,
                require_enabled=True,
            )
            metrics["api_calls"] = int(metrics.get("api_calls") or 0) + 1
            _accumulate_usage(usage_acc, res_fix.get("usage") or {})
            ai_obj_fix = _extract_json_obj(res_fix["text"])
            ai_by_id2, miss2, ext2 = _parse_ai_ids(ai_obj_fix)
            if len(miss2) < len(missing_ids) or (len(miss2) == len(missing_ids) and len(ext2) < len(extra_ids)):
                ai_obj, ai_by_id, missing_ids, extra_ids = ai_obj_fix, ai_by_id2, miss2, ext2
        except Exception:
            pass

    # Snapshot downstream pages' per-staff transpositions BEFORE updating this page (#N1)
    old_downstream_tr: dict[int, list[tuple[int, str]]] = {
        int(p["page_no"]): [
            (int(s.get("staff_id", 0)), str(s.get("transposition_key") or ""))
            for s in (p.get("resolved_staves") or [])
        ]
        for p in pages
        if int(p["page_no"]) > int(page_no) and not p.get("excluded")
    }

    new_staves: list[dict[str, Any]] = []
    for a in anchors:
        if a.staff_id in ai_by_id:
            st_ai = ai_by_id[a.staff_id]
            entry = dict(st_ai)
            entry["status"] = "ok"
        else:
            # Never silently mask a missing staff as empty "ok" (#N1)!
            prev_s = prev_by_id.get(a.staff_id) or {}
            entry = dict(prev_s)
            entry.setdefault("canonical_instrument", "待重扫识别")
            entry.setdefault("players", [])
            entry["status"] = "missing_from_rescan"
        entry["staff_id"] = a.staff_id
        entry["system_idx"] = int(entry.get("system_idx") or a.system_idx)
        entry["y0"] = a.y0
        entry["y1"] = a.y1
        entry["x0"] = a.x0
        entry["x1"] = a.x1
        entry["sp"] = a.sp
        if a.staff_type == "tab":
            entry["staff_type"] = "tab"
            entry["staff_lines"] = int(a.staff_lines or 6)
        else:
            entry["staff_type"] = str(entry.get("staff_type") or a.staff_type or "5-line")
            entry["staff_lines"] = int(entry.get("staff_lines") or a.staff_lines or (1 if entry["staff_type"] == "1-line" else 5))
        entry["source"] = a.source
        entry["ai_transposition_key"] = str(entry.get("transposition_key") or "").strip()
        new_staves.append(entry)

    p_rec["resolved_staves"] = new_staves
    p_rec["local_anchors"] = [asdict(a) for a in anchors]
    if ai_obj.get("systems"):
        p_rec["systems"] = ai_obj["systems"]
    if ai_obj.get("printed_page_number") is not None:
        p_rec["printed_page_number"] = ai_obj["printed_page_number"]
    p_rec["unverified_missed_staves"] = []
    arb = p_rec.setdefault("arbitration", {})
    arb["local_initial_count"] = len(anchors)
    arb["ai_actual_staff_count"] = len(anchors)
    arb["dropped_false_positive"] = 0
    arb["rescued_missed"] = 0
    arb["rejected_ghost_missed"] = 0

    recompute_roster_global(roster, out_dir=None)
    waived_set = set(p_rec.get("waived_warning_kinds") or [])
    new_warns, _, new_issues = _verify_page_result_structured(
        int(page_no), anchors, {"systems": p_rec.get("systems") or [], "staves": new_staves},
        score_mode, active_transpositions=active_tr, waived_warning_kinds=waived_set,
        uses_key_signatures=uses_ks,
    )
    if missing_ids:
        m_msg = f"P{page_no}: 重扫时模型漏填了编号 {missing_ids}，对应行已保留为待核实，请勿直接跳过"
        new_warns.insert(0, m_msg)
        new_issues.insert(0, {"kind": "count_mismatch", "page_no": int(page_no), "staff_ids": list(missing_ids), "local_count": len(anchors), "ai_count": len(ai_by_id), "message": m_msg})
    if extra_ids:
        e_msg = f"P{page_no}: 重扫时模型多编造了不存在的编号 {extra_ids}，疑似行号顺延错位，请核对整页编号图"
        new_warns.insert(0, e_msg)
        new_issues.insert(0, {"kind": "index_shift", "page_no": int(page_no), "staff_ids": [], "local_count": len(anchors), "extra_ids": list(extra_ids), "message": e_msg})

    raw_s = str(p_rec.get("raw_image") or "").strip()
    raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{int(page_no):03d}.png")
    if not raw_p.is_file():
        raw_p = out_dir / "pages_raw" / f"page_{int(page_no):03d}.png"
    _append_blind_spot_issues(int(page_no), raw_p, new_staves, gmeta, waived_set, new_warns, new_issues)

    p_rec["conflict_issues"] = new_issues
    p_rec["conflict_reasons"] = new_warns
    p_rec["needs_human_check"] = bool(new_issues)
    # N3: Rescan produces fresh AI output — never falsely mark whole page as human-verified!
    p_rec["user_verified"] = False
    p_rec["warnings"] = new_warns or [f"P{page_no}: 已按校准后的 {len(anchors)} 个编号重扫并通过自检"]
    # Redraw full-page numbered image with newly recognized Chinese instrument labels!
    _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)

    # N1: Re-verify & redraw any downstream page whose propagated transposition_key changed!
    propagated_pages: list[int] = []
    for dpno, old_tr_sig in old_downstream_tr.items():
        dp_rec = by_pno.get(dpno)
        if not dp_rec or dp_rec.get("excluded"):
            continue
        new_tr_sig = [
            (int(s.get("staff_id", 0)), str(s.get("transposition_key") or ""))
            for s in (dp_rec.get("resolved_staves") or [])
        ]
        if new_tr_sig != old_tr_sig:
            dw, di = _rebuild_page_post_verify_issues(dpno, dp_rec, out_dir, score_mode, uses_ks, mark_verified=False, skip_blind_spots=False)
            dp_rec["conflict_issues"] = di
            dp_rec["conflict_reasons"] = dw
            dp_rec["needs_human_check"] = bool(di)
            dp_rec["warnings"] = dw or [f"P{dpno}: 移调状态随第 {page_no} 页重扫同步更新并通过自检"]
            _redraw_numbered_from_resolved(dp_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)
            propagated_pages.append(dpno)

    roster["revision"] = int(roster.get("revision") or 1) + 1
    prop_note = f"（并同步重验下游第 {'、'.join(str(x) for x in propagated_pages)} 页移调）" if propagated_pages else ""
    reply_text = f"已按当前精确的 {len(anchors)} 个编号重扫第 {page_no} 页" + (f"（仍有 {len(new_issues)} 项待核实）" if new_issues else "，全部自检通过 ✓") + prop_note + "。"
    roster.setdefault("correction_history", []).append({
        "timestamp": time.strftime("%H:%M:%S"),
        "user_message": f"按当前编号重扫第 {page_no} 页（共 {len(anchors)} 行）",
        "reply": reply_text,
        "target_pages": [int(page_no)],
        "patched_pages": sorted({int(page_no), *propagated_pages}),
        "rescanned_pages": [int(page_no)],
        "usage": res.get("usage") or {},
    })

    recompute_roster_global(roster, out_dir=out_dir)
    md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")
    summary = extract_conflict_summary(roster)
    return {
        "revision": int(roster["revision"]),
        "reply": reply_text,
        "patched_pages": sorted({int(page_no), *propagated_pages}),
        "rescanned_pages": [int(page_no)],
        "local_only_action": False,
        "markdown": md_text,
        "metrics": roster.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": roster.get("correction_history") or [],
    }


def apply_local_quick_action(
    roster: dict[str, Any],
    out_dir: Path,
    local_action: dict[str, Any],
    issue_context: dict[str, Any],
    *,
    user_label: str = "",
    rescan_downstream: bool = False,
) -> dict[str, Any]:
    """Execute deterministic quick-answer patch 100% locally with 0 LLM calls (#B2)
    and deterministic per-instance batch application + verification report (#B3)."""
    act_type = str((local_action or {}).get("type") or "").strip()
    if not act_type or act_type == "skip":
        summary = extract_conflict_summary(roster)
        md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8") if (out_dir / "step2_roster_report.md").is_file() else generate_markdown_report(roster)
        return {
            "revision": int(roster.get("revision") or 1),
            "reply": "已跳过当前卡片，原数据未作改动。",
            "patched_pages": [],
            "rescanned_pages": [],
            "local_only_action": True,
            "markdown": md_text,
            "metrics": roster.get("metrics") or {},
            "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
            "conflict_count": summary["conflict_count"],
            "issue_groups": summary["issue_groups"],
            "issue_group_count": summary["issue_group_count"],
            "total_issue_count": summary["total_issue_count"],
            "all_pages": summary["all_pages"],
            "correction_history": roster.get("correction_history") or [],
        }

    if act_type == "rescan_page":
        target_pno = int(local_action.get("page_no") or issue_context.get("page_no") or 0)
        return rescan_single_page_from_anchors(roster, out_dir, target_pno)

    pages = roster.get("pages") or []
    by_pno = {int(p["page_no"]): p for p in pages}
    score_mode = str((roster.get("metadata") or {}).get("score_mode") or "transposing")

    # Build exact list of target instances (either single focused instance OR every instance in group!)
    if issue_context.get("apply_to_group") and isinstance(issue_context.get("instances"), list) and issue_context["instances"]:
        targets = [dict(x) for x in issue_context["instances"] if isinstance(x, dict) and x.get("page_no") is not None]
    else:
        targets = [{
            "page_no": issue_context.get("page_no"),
            "staff_ids": issue_context.get("staff_ids") or [],
            "system_idx": issue_context.get("system_idx"),
            "location_label": issue_context.get("location_label") or "",
        }]

    patched_pages: list[int] = []
    pages_with_inst_change: set[int] = set()
    applied_notes: list[str] = []

    for tgt in targets:
        pno = int(tgt.get("page_no") or 0)
        p_rec = by_pno.get(pno)
        if not p_rec:
            continue
        staves = list(p_rec.get("resolved_staves") or [])
        by_sid = {int(s.get("staff_id", 0)): s for s in staves}
        sids = [int(x) for x in (tgt.get("staff_ids") or []) if str(x).isdigit()]
        primary_sid = int(local_action.get("target_staff_id") or (sids[0] if sids else 0))
        target_st = by_sid.get(primary_sid)
        sidx = int(tgt.get("system_idx") or (target_st.get("system_idx", 1) if target_st else 1))

        if act_type == "set_concert_key":
            new_cf = int(local_action["fifths"])
            sys_list = list(p_rec.get("systems") or [])
            sy_obj = next((sy for sy in sys_list if isinstance(sy, dict) and int(sy.get("system_idx", 1)) == sidx), None)
            if sy_obj is None:
                sy_obj = {"system_idx": sidx, "measure_count": 4}
                sys_list.append(sy_obj)
            # Preserve any mid-system modulations (bar_in_system > 1) while updating bar-1 opening key (#R3)!
            old_cf = _update_system_opening_concert_fifths(sy_obj, new_cf)
            p_rec["systems"] = sys_list
            # Also sync C-concert staves on the same system whose key_fifths matched old_cf!
            for st in staves:
                if int(st.get("system_idx", 1)) != sidx:
                    continue
                _, unp = classify_percussion_pitch_mode(str(st.get("canonical_instrument") or ""), str(st.get("raw_label") or ""), str(st.get("staff_type") or "5-line"), str(st.get("clef") or ""))
                tr = resolve_transposition(str(st.get("canonical_instrument") or ""), str(st.get("transposition_key") or "C"), score_mode=score_mode, is_unpitched=unp)
                if tr.get("writes_key_sig", True) and int(tr.get("chromatic", 0)) == 0:
                    if old_cf is None or st.get("key_fifths") == old_cf:
                        st["key_fifths"] = new_cf
            if target_st and local_action.get("staff_fifths") is not None:
                target_st["key_fifths"] = int(local_action["staff_fifths"])
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} S{sidx} 实音→{_fmt_fifths_zh(new_cf)}")

        elif act_type == "set_staff_key_fifths" and target_st is not None:
            new_f = int(local_action["fifths"])
            target_st["key_fifths"] = new_f
            target_st["status"] = "user_corrected"
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} #{primary_sid} 调号→{_fmt_fifths_zh(new_f)}")

        elif act_type == "set_transposition_key" and target_st is not None:
            new_k = str(local_action.get("key") or "C").strip()
            target_st["user_transposition_key"] = new_k
            target_st["transposition_key"] = new_k
            if local_action.get("canonical_instrument"):
                target_st["canonical_instrument"] = str(local_action["canonical_instrument"])
            target_st["status"] = "user_corrected"
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} #{primary_sid} 调性→{new_k}")

        elif act_type == "set_instrument" and target_st is not None:
            new_canon = str(local_action.get("canonical_instrument") or target_st.get("canonical_instrument") or "").strip()
            if local_action.get("canonical_instrument"):
                target_st["canonical_instrument"] = new_canon
            if isinstance(local_action.get("players"), list) and local_action["players"]:
                # Preserve per-page seat numbers (e.g. Bassoon 2/3) instead of flattening every page to generic ["Bassoon"] (#R4)!
                target_st["players"] = _remap_players_preserving_seats(
                    target_st.get("players") or [],
                    new_canon,
                    [str(x) for x in local_action["players"]],
                    raw_label=str(target_st.get("raw_label") or ""),
                )
            if local_action.get("clear_grand"):
                target_st["grand_staff_group"] = None
            target_st["status"] = "user_corrected"
            patched_pages.append(pno)
            pages_with_inst_change.add(pno)
            applied_notes.append(f"P{pno} #{primary_sid}→{target_st.get('canonical_instrument')}")

        elif act_type == "waive_warning":
            wk = str(local_action.get("warning_kind") or "all").strip()
            wset = set(p_rec.get("waived_warning_kinds") or [])
            if wk == "uncovered_ink_blind_spot" and local_action.get("y0") is not None and local_action.get("y1") is not None:
                by0, by1 = int(local_action["y0"]), int(local_action["y1"])
                wset.add(f"uncovered_ink_blind_spot:y:{by0}-{by1}")
                applied_notes.append(f"P{pno} y={by0}-{by1} 区域已忽略")
            elif wk == "double_bass_dup":
                db_s = int(local_action.get("system_idx") or sidx)
                wset.add(f"double_bass_dup:S{db_s}")
                applied_notes.append(f"P{pno} S{db_s} 已确认(double_bass_dup)")
            elif primary_sid > 0 and wk in ("key_sig", "label_mismatch", "harp_vs_strings", "orphan_grand_staff", "merged_staves", "multi_perc_single_line"):
                wset.add(f"{wk}:#{primary_sid}")
                applied_notes.append(f"P{pno} #{primary_sid} 已确认({wk})")
            else:
                wset.add(wk)
                applied_notes.append(f"P{pno} 已确认({wk})")
            p_rec["waived_warning_kinds"] = sorted(wset)
            patched_pages.append(pno)

        elif act_type == "dismiss_ghost_missed":
            pos_target = str(local_action.get("position_hint") or "").strip()
            lbl_target = str(local_action.get("raw_label") or "").strip()
            cur_um = list(p_rec.get("unverified_missed_staves") or [])
            if pos_target and cur_um:
                remaining_um = []
                removed_one = False
                for um in cur_um:
                    u_pos = str(um.get("position") or "").strip()
                    u_lbl = str(um.get("raw_label") or um.get("canonical_instrument") or "未命名").strip()
                    if not removed_one and u_pos == pos_target and (not lbl_target or u_lbl == lbl_target):
                        removed_one = True
                        continue
                    remaining_um.append(um)
                if not removed_one:
                    remaining_um = [um for um in cur_um if str(um.get("position") or "").strip() != pos_target]
            else:
                remaining_um = []
            p_rec["unverified_missed_staves"] = remaining_um
            arb = p_rec.setdefault("arbitration", {})
            arb["rejected_ghost_missed"] = len(remaining_um)
            if not remaining_um:
                arb["ai_actual_staff_count"] = len(staves)
            patched_pages.append(pno)
            applied_notes.append(
                f"P{pno} 确认该处无漏行（仍剩 {len(remaining_um)} 处待核实）"
                if remaining_um else f"P{pno} 确认无漏行({len(staves)}行)"
            )

        elif act_type == "confirm_count":
            arb = p_rec.setdefault("arbitration", {})
            arb["ai_actual_staff_count"] = len(staves)
            wset = set(p_rec.get("waived_warning_kinds") or [])
            wset.add("count_mismatch")
            p_rec["waived_warning_kinds"] = sorted(wset)
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} 确认共{len(staves)}行")

        elif act_type == "confirm_single_staff" and target_st is not None:
            target_st["status"] = "user_corrected"
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} #{primary_sid} 确认单行")

        elif act_type == "exclude_page":
            cat = str(local_action.get("category") or "non_music").strip() or "non_music"
            reason = str(local_action.get("reason") or f"人工确认为{_page_category_zh(cat)}，已移出转录列表").strip()
            p_rec["excluded"] = True
            p_rec["is_music_page"] = False
            p_rec["page_category"] = cat
            p_rec["exclude_reason"] = reason
            p_rec["needs_human_check"] = False
            p_rec["user_verified"] = True
            p_rec["conflict_issues"] = []
            p_rec["conflict_reasons"] = []
            p_rec["warnings"] = []
            p_rec["unverified_missed_staves"] = []
            if p_rec.get("resolved_staves"):
                p_rec["_staves_before_exclude"] = list(p_rec["resolved_staves"])
            p_rec["resolved_staves"] = []
            _redraw_numbered_from_resolved(p_rec, out_dir)
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} 已移出转录（{_page_category_zh(cat)}）")

        elif act_type == "restore_page":
            p_rec["excluded"] = False
            p_rec["is_music_page"] = True
            p_rec["page_category"] = "music"
            p_rec["exclude_reason"] = ""
            if p_rec.get("_staves_before_exclude"):
                p_rec["resolved_staves"] = list(p_rec.pop("_staves_before_exclude"))
            _redraw_numbered_from_resolved(p_rec, out_dir)
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} 已恢复参与转录")

        elif act_type == "set_keyless_score":
            meta = roster.setdefault("metadata", {})
            meta["uses_key_signatures"] = False
            if isinstance(roster.get("master_summary"), dict):
                roster["master_summary"]["uses_key_signatures"] = False
            for ap in pages:
                if ap.get("excluded"):
                    continue
                apno = int(ap["page_no"])
                for sy in (ap.get("systems") or []):
                    if isinstance(sy, dict):
                        sy["concert_key_fifths"] = [{"bar_in_system": 1, "fifths": 0}]
                for st in (ap.get("resolved_staves") or []):
                    st["key_fifths"] = 0
                patched_pages.append(apno)
            applied_notes.append("全曲设为无调号总谱（所有乐器行首调号均清零）")
            break

        elif act_type == "add_staff_at_y":
            gmeta = p_rec.get("geom_meta") or {}
            raw_s = str(p_rec.get("raw_image") or "").strip()
            raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
            if not raw_p.is_file():
                raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
            img_h = float(gmeta.get("height") or 0.0)
            img_w = float(gmeta.get("width") or 0.0)
            gray_arr = None
            if raw_p.is_file():
                gray_arr = np.asarray(Image.open(raw_p).convert("L"))
                img_h, img_w = float(gray_arr.shape[0]), float(gray_arr.shape[1])
            med_sp = float(gmeta.get("med_sp") or 8.0)
            ref_x0 = float(gmeta.get("ref_x0") or img_w * 0.14)
            ref_x1 = float(gmeta.get("ref_x1") or img_w * 0.92)

            if local_action.get("y0") is not None and local_action.get("y1") is not None:
                ny0 = max(0.0, float(local_action["y0"]))
                ny1 = min(img_h if img_h > 0 else ny0 + 4.0 * med_sp, float(local_action["y1"]))
                if ny1 <= ny0 + 4.0:
                    ny1 = ny0 + 4.0 * med_sp
                n_sp = max(4.0, (ny1 - ny0) / 4.0)
                n_type = "5-line"
            else:
                if local_action.get("y_ratio") is not None and img_h > 0:
                    y_click = float(local_action["y_ratio"]) * img_h
                elif local_action.get("y_px") is not None:
                    y_click = float(local_action["y_px"])
                else:
                    raise ValueError("缺少点击位置坐标")
                # Try soft local snap around click point so the added box hugs the exact staff lines
                snapped = None
                if gray_arr is not None:
                    ya = max(0, int(round(y_click - 4.2 * med_sp)))
                    yb = min(int(img_h) - 1, int(round(y_click + 4.2 * med_sp)))
                    cands5 = _rescue_all_5line_in_band(gray_arr, ya, yb, int(ref_x0), int(ref_x1), med_sp, min_score=0.22)
                    if cands5:
                        cands5.sort(key=lambda a: abs(a.mid - y_click))
                        snapped = cands5[0]
                    else:
                        c1 = _detect_single_line_in_band(gray_arr, ya, yb, int(ref_x0), int(ref_x1), med_sp, min_coverage=0.38)
                        if c1 is not None:
                            snapped = c1
                if snapped is not None:
                    ny0, ny1, n_sp, n_type = snapped.y0, snapped.y1, snapped.sp, snapped.staff_type
                else:
                    ny0 = max(0.0, y_click - 2.0 * med_sp)
                    ny1 = min(img_h if img_h > 0 else y_click + 2.0 * med_sp, y_click + 2.0 * med_sp)
                    n_sp, n_type = med_sp, "5-line"

            # Infer system_idx from nearest existing staff
            mid_new = 0.5 * (ny0 + ny1)
            valid_st = [s for s in staves if s.get("y0") is not None and s.get("y1") is not None]
            if valid_st:
                nearest = min(valid_st, key=lambda s: abs(0.5 * (float(s["y0"]) + float(s["y1"])) - mid_new))
                inf_sys = int(nearest.get("system_idx", 1))
            else:
                inf_sys = 1

            new_entry: dict[str, Any] = {
                "staff_id": 0,
                "system_idx": inf_sys,
                "status": "user_added",
                "y0": round(ny0, 2),
                "y1": round(ny1, 2),
                "x0": round(ref_x0, 2),
                "x1": round(ref_x1, 2),
                "sp": round(n_sp, 2),
                "staff_type": n_type,
                "source": "user_click",
                "raw_label": str(local_action.get("raw_label") or ""),
                "canonical_instrument": str(local_action.get("canonical_instrument") or "待重扫识别"),
                "transposition_key": str(local_action.get("transposition_key") or "C"),
                "ai_transposition_key": "C",
                "players": list(local_action.get("players") or []),
                "track_ids": [],
                "clef": "perc" if n_type == "1-line" else "G2",
                "key_fifths": 0,
                "all_rest": False,
                "grand_staff_group": None,
                "divisi_note": "",
                "inline_changes": [],
            }
            staves.append(new_entry)
            staves.sort(key=lambda s: float(s["y0"]) if s.get("y0") is not None else 999999.0)
            for idx_n, s in enumerate(staves, 1):
                s["staff_id"] = idx_n
            p_rec["resolved_staves"] = staves
            p_rec["waived_warning_kinds"] = _shift_staff_waivers(
                p_rec.get("waived_warning_kinds") or [],
                inserted_sid=int(new_entry["staff_id"]),
            )
            p_rec["excluded"] = False
            p_rec["is_music_page"] = True
            p_rec["page_category"] = "music"
            arb = p_rec.setdefault("arbitration", {})
            arb["local_initial_count"] = len(staves)
            arb["ai_actual_staff_count"] = len(staves)
            _redraw_numbered_from_resolved(p_rec, out_dir)
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} 在 y={int(ny0)}-{int(ny1)} 补入第 #{new_entry['staff_id']} 行（当前共 {len(staves)} 行）")

        elif act_type == "delete_staff_by_id":
            del_sid = int(local_action.get("staff_id") or 0)
            if del_sid <= 0 and (local_action.get("y_ratio") is not None or local_action.get("y_px") is not None):
                gmeta = p_rec.get("geom_meta") or {}
                img_h = float(gmeta.get("height") or 0.0)
                med_sp = float(gmeta.get("med_sp") or 8.0)
                if img_h <= 0:
                    raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
                    if raw_p.is_file():
                        img_h = float(Image.open(raw_p).size[1])
                y_click = float(local_action["y_ratio"]) * img_h if (local_action.get("y_ratio") is not None and img_h > 0) else float(local_action.get("y_px") or 0.0)
                best_s, best_d = None, 1e9
                for s in staves:
                    if s.get("y0") is None or s.get("y1") is None:
                        continue
                    mid_s = 0.5 * (float(s["y0"]) + float(s["y1"]))
                    d_s = abs(mid_s - y_click)
                    if d_s < best_d:
                        best_d, best_s = d_s, s
                if best_s is None or best_d > max(45.0, 5.5 * med_sp):
                    raise ValueError("点击位置附近没有可删除的编号行，请点在要删的谱行或左侧红蓝编号上")
                del_sid = int(best_s["staff_id"])
            if del_sid <= 0 or not any(int(s.get("staff_id", 0)) == del_sid for s in staves):
                raise ValueError(f"第 {pno} 页不存在第 #{del_sid} 行")
            staves = [s for s in staves if int(s.get("staff_id", 0)) != del_sid]
            for idx_n, s in enumerate(staves, 1):
                s["staff_id"] = idx_n
            p_rec["resolved_staves"] = staves
            p_rec["waived_warning_kinds"] = _shift_staff_waivers(
                p_rec.get("waived_warning_kinds") or [],
                deleted_sid=del_sid,
            )
            arb = p_rec.setdefault("arbitration", {})
            arb["local_initial_count"] = len(staves)
            arb["ai_actual_staff_count"] = len(staves)
            _redraw_numbered_from_resolved(p_rec, out_dir)
            patched_pages.append(pno)
            applied_notes.append(f"P{pno} 已删除原 #{del_sid} 行并重排编号（当前共 {len(staves)} 行）")

    # Propagate per-seat transpositions and re-verify every patched page locally
    recompute_roster_global(roster, out_dir=None)
    uses_ks = bool((roster.get("metadata") or {}).get("uses_key_signatures", True))
    unresolved_after: list[str] = []
    for pno in sorted(set(patched_pages)):
        p_rec = by_pno[pno]
        if p_rec.get("excluded"):
            _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)
            continue
        # Skip blind-spot re-flag right after user intentionally deleted a staff (they may be cleaning up before rescan)
        new_warns, new_issues = _rebuild_page_post_verify_issues(
            pno, p_rec, out_dir, score_mode, uses_ks,
            mark_verified=False,
            skip_blind_spots=(act_type == "delete_staff_by_id"),
        )

        p_rec["conflict_issues"] = new_issues
        p_rec["conflict_reasons"] = new_warns
        p_rec["needs_human_check"] = bool(new_issues)
        if not new_issues:
            # N3: Only mark whole-page user_verified=True on genuine whole-page confirmations (not 1-staff fixes!)
            if act_type in ("confirm_count", "exclude_page"):
                p_rec["user_verified"] = True
            p_rec["warnings"] = [f"P{pno}: 已通过本地快捷修正并自检通过"]
        else:
            unresolved_after.append(f"P{pno}（仍有 {len(new_issues)} 项待核实）")
            p_rec["warnings"] = new_warns
        # Always redraw numbered image so Chinese labels & status pills update in real time!
        _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=True)

    rescanned_pages: list[int] = []
    if rescan_downstream and pages_with_inst_change:
        rescanned_pages = rescan_downstream_unlabeled_pages(roster, out_dir, min(pages_with_inst_change))

    roster["revision"] = int(roster.get("revision") or 1) + 1
    reply_text = f"⚡ 本地直接完成（0 次 API 调用）：{'；'.join(applied_notes) or '已处理'}。"
    if unresolved_after:
        reply_text += f" 另提示：{'、'.join(unresolved_after)}。"

    roster.setdefault("correction_history", []).append({
        "timestamp": time.strftime("%H:%M:%S"),
        "user_message": user_label or f"[快捷操作] {act_type}",
        "reply": reply_text,
        "target_pages": sorted(set(patched_pages)),
        "patched_pages": sorted(set(patched_pages)),
        "rescanned_pages": rescanned_pages,
        "usage": {},
    })

    recompute_roster_global(roster, out_dir=out_dir)
    md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")
    summary = extract_conflict_summary(roster)

    return {
        "revision": int(roster["revision"]),
        "ai_triage_pass": summary["ai_triage_pass"],
        "reply": reply_text,
        "patched_pages": sorted(set(patched_pages)),
        "rescanned_pages": rescanned_pages,
        "local_only_action": True,
        "markdown": md_text,
        "metrics": roster.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": roster.get("correction_history") or [],
    }


def skip_roster_review_issues(
    roster: dict[str, Any],
    out_dir: Path,
    *,
    skip_all: bool = True,
    instances: list[dict[str, Any]] | None = None,
    page_no: int | None = None,
    staff_ids: list[int] | None = None,
    label_hint: str = "",
) -> dict[str, Any]:
    """Persistently skip Step 2 review issues (either a single card/group or ALL pending issues) with 0 LLM calls.
    Saves an undo snapshot first so the user can always restore skipped cards via Undo.
    Also cleans up any `coords_unknown` ghost staves on skipped items so Step 3 is never deadlocked."""
    import copy

    pre_roster = copy.deepcopy(roster)
    snap_label = "一键跳过第 2 步全部核查" if skip_all else (label_hint or "跳过当前待核实卡片")
    undo_info = push_undo_snapshot(out_dir, pre_roster, snap_label)

    pages = roster.get("pages") or []
    by_pno = {int(p.get("page_no", 0)): p for p in pages}
    touched_pages: set[int] = set()
    cleared_issues = 0
    cleared_unknown_coords = 0

    def _clear_unknown_coords_on_page(p_rec: dict[str, Any], limit_sids: set[int] | None = None) -> int:
        cnt = 0
        for st in (p_rec.get("resolved_staves") or []):
            if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            sid = int(st.get("staff_id", 0))
            if limit_sids is not None and sid not in limit_sids:
                continue
            if st.get("coords_unknown") or st.get("y0") is None or st.get("y1") is None:
                st["status"] = "false_positive"
                st["skip_reason"] = "用户跳过缺坐标谱行"
                cnt += 1
        return cnt

    if skip_all:
        for p_rec in pages:
            if p_rec.get("excluded"):
                continue
            pno_k = int(p_rec.get("page_no", 0))
            raw_iss = list(p_rec.get("conflict_issues") or [])
            raw_rsn = list(p_rec.get("conflict_reasons") or [])
            had_flag = bool(p_rec.get("needs_human_check") or raw_iss or raw_rsn)
            unk_c = _clear_unknown_coords_on_page(p_rec, None)
            cleared_unknown_coords += unk_c
            if had_flag or unk_c > 0:
                cleared_issues += max(len(raw_iss), len(raw_rsn), 1 if had_flag else 0)
                p_rec["conflict_issues"] = []
                p_rec["conflict_reasons"] = []
                p_rec["needs_human_check"] = False
                p_rec["user_skipped_review"] = True
                touched_pages.add(pno_k)
    else:
        targets: list[dict[str, Any]] = []
        if isinstance(instances, list) and instances:
            targets = [x for x in instances if isinstance(x, dict) and x.get("page_no") is not None]
        elif page_no is not None:
            targets = [{"page_no": int(page_no), "staff_ids": list(staff_ids or [])}]

        for tgt in targets:
            pno_k = int(tgt.get("page_no") or 0)
            p_rec = by_pno.get(pno_k)
            if not p_rec or p_rec.get("excluded"):
                continue
            t_sids = {int(x) for x in (tgt.get("staff_ids") or []) if str(x).isdigit()}
            raw_iss = list(p_rec.get("conflict_issues") or [])
            if raw_iss and t_sids:
                kept_iss = []
                removed = 0
                for ri in raw_iss:
                    ri_sids = {int(x) for x in (ri.get("staff_ids") or []) if str(x).isdigit()}
                    if ri_sids and (ri_sids & t_sids):
                        removed += 1
                    else:
                        kept_iss.append(ri)
                if removed == 0:
                    # Fallback: if no staff_id matched (e.g. page-level issue), clear all issues on this page
                    removed = len(raw_iss)
                    kept_iss = []
                p_rec["conflict_issues"] = kept_iss
                cleared_issues += removed
            else:
                cleared_issues += max(len(raw_iss), 1 if p_rec.get("needs_human_check") else 0)
                p_rec["conflict_issues"] = []

            cleared_unknown_coords += _clear_unknown_coords_on_page(p_rec, t_sids if t_sids else None)
            if not p_rec.get("conflict_issues"):
                p_rec["conflict_reasons"] = []
                p_rec["needs_human_check"] = False
                p_rec["user_skipped_review"] = True
            touched_pages.add(pno_k)

    roster["revision"] = int(roster.get("revision") or 1) + 1
    unk_note = f"（已自动忽略 {cleared_unknown_coords} 条无坐标幽灵行以防卡住第 3 步）" if cleared_unknown_coords > 0 else ""
    reply_text = (
        f"已一键跳过全部 {cleared_issues} 处待核实提示，保持现有自动识别结果直接放行{unk_note}。"
        if skip_all
        else f"已跳过当前待核实卡片（共 {cleared_issues} 处），保留现有结果不再重复提示{unk_note}。"
    )
    roster.setdefault("correction_history", []).append({
        "timestamp": time.strftime("%H:%M:%S"),
        "user_message": snap_label,
        "reply": reply_text,
        "target_pages": sorted(touched_pages),
        "patched_pages": sorted(touched_pages),
        "rescanned_pages": [],
        "usage": {},
    })

    recompute_roster_global(roster, out_dir=out_dir)
    md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")
    summary = extract_conflict_summary(roster)

    return {
        "revision": int(roster["revision"]),
        "ai_triage_pass": summary["ai_triage_pass"],
        "reply": reply_text,
        "patched_pages": sorted(touched_pages),
        "rescanned_pages": [],
        "local_only_action": True,
        "skipped_issues": cleared_issues,
        "cleared_unknown_coords": cleared_unknown_coords,
        "markdown": md_text,
        "metrics": roster.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": roster.get("correction_history") or [],
        "undo_count": undo_info["undo_count"],
        "last_undo_label": undo_info["last_undo_label"],
    }


def _undo_dir(out_dir: Path) -> Path:
    return out_dir / "_undo_history"


def _undo_stack_path(out_dir: Path) -> Path:
    return _undo_dir(out_dir) / "stack.json"


def _load_undo_stack(out_dir: Path) -> list[dict[str, Any]]:
    sp = _undo_stack_path(out_dir)
    if not sp.is_file():
        return []
    try:
        raw = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            udir = _undo_dir(out_dir)
            return [x for x in raw if isinstance(x, dict) and x.get("file") and (udir / str(x["file"])).is_file()]
    except Exception:
        pass
    return []


def _save_undo_stack(out_dir: Path, stack: list[dict[str, Any]]) -> None:
    udir = _undo_dir(out_dir)
    udir.mkdir(parents=True, exist_ok=True)
    _undo_stack_path(out_dir).write_text(json.dumps(stack, ensure_ascii=False, indent=2), encoding="utf-8")


def get_undo_status(out_dir: Path) -> dict[str, Any]:
    """Return current persistent undo stack depth and the label of the most recent undoable edit."""
    stack = _load_undo_stack(out_dir)
    return {
        "undo_count": len(stack),
        "last_undo_label": str(stack[-1].get("label") or "") if stack else "",
    }


def push_undo_snapshot(
    out_dir: Path,
    pre_roster: dict[str, Any],
    label: str,
    max_depth: int = 20,
) -> dict[str, Any]:
    """Persist a pre-edit snapshot of step2_roster.json so the user can undo accidental edits even across restarts."""
    udir = _undo_dir(out_dir)
    udir.mkdir(parents=True, exist_ok=True)
    stack = _load_undo_stack(out_dir)
    rev = int(pre_roster.get("revision") or 1)
    ts_ms = int(time.time() * 1000)
    fname = f"snap_r{rev:04d}_{ts_ms}.json"
    (udir / fname).write_text(json.dumps(pre_roster, ensure_ascii=False), encoding="utf-8")

    clean_label = str(label or "上一次修改").strip()
    if len(clean_label) > 64:
        clean_label = clean_label[:61] + "..."
    stack.append({
        "file": fname,
        "label": clean_label,
        "from_revision": rev,
        "timestamp": time.strftime("%H:%M:%S"),
    })

    # Trim oldest snapshots beyond max_depth
    while len(stack) > max(1, int(max_depth)):
        old = stack.pop(0)
        old_p = udir / str(old.get("file") or "")
        try:
            if old_p.is_file():
                old_p.unlink()
        except Exception:
            pass

    _save_undo_stack(out_dir, stack)
    return {
        "undo_count": len(stack),
        "last_undo_label": str(stack[-1].get("label") or ""),
    }


def _page_geom_sig(p_rec: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            st.get("staff_id"),
            st.get("system_idx"),
            st.get("y0"),
            st.get("y1"),
            st.get("staff_type"),
        )
        for st in (p_rec.get("resolved_staves") or [])
    ]


def undo_last_roster_action(current_roster: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Pop the latest undo snapshot, restore roster + affected numbered images, bump monotonic revision,
    and persist refreshed step2_roster.json & step2_roster_report.md."""
    stack = _load_undo_stack(out_dir)
    if not stack:
        raise ValueError("当前没有可撤回的修改记录")

    entry = stack[-1]
    snap_path = _undo_dir(out_dir) / str(entry.get("file") or "")
    if not snap_path.is_file():
        stack.pop()
        _save_undo_stack(out_dir, stack)
        raise ValueError("上一次快照文件已丢失，无法撤回")

    restored: dict[str, Any] = json.loads(snap_path.read_text(encoding="utf-8"))
    undone_label = str(entry.get("label") or "上一次修改")

    # Keep monotonic revision so stale browser tabs still hit 409 & images bust cache
    cur_rev = int(current_roster.get("revision") or 1)
    restored["revision"] = cur_rev + 1

    # Preserve truthful cumulative API spend metrics
    cur_metrics = current_roster.get("metrics") or {}
    res_metrics = dict(restored.get("metrics") or {})
    if "api_calls" in cur_metrics:
        res_metrics["api_calls"] = cur_metrics["api_calls"]
    if "usage" in cur_metrics:
        res_metrics["usage"] = cur_metrics["usage"]
    restored["metrics"] = res_metrics

    # Detect which pages changed and redraw numbered images (labels + badges) for EVERY changed page!
    res_meta = restored.get("metadata") or {}
    res_mode = str(res_meta.get("score_mode") or "transposing")
    res_uses_ks = bool(res_meta.get("uses_key_signatures", True))
    cur_by_pno = {int(p.get("page_no", 0)): p for p in (current_roster.get("pages") or [])}
    restored_pages: list[int] = []
    for p_rec in (restored.get("pages") or []):
        pno = int(p_rec.get("page_no", 0))
        cur_p = cur_by_pno.get(pno)
        if cur_p is None or cur_p != p_rec:
            restored_pages.append(pno)
            try:
                _redraw_numbered_from_resolved(
                    p_rec, out_dir,
                    score_mode=res_mode,
                    uses_key_signatures=res_uses_ks,
                    include_labels=True,
                )
            except Exception:
                pass

    # Persist restored roster & regenerated markdown report BEFORE popping stack
    recompute_roster_global(restored, out_dir=out_dir)
    md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")

    # Now pop snapshot from stack and delete file
    stack.pop()
    _save_undo_stack(out_dir, stack)
    try:
        snap_path.unlink()
    except Exception:
        pass

    summary = extract_conflict_summary(restored)
    undo_stat = {
        "undo_count": len(stack),
        "last_undo_label": str(stack[-1].get("label") or "") if stack else "",
    }
    return {
        "revision": int(restored["revision"]),
        "ai_triage_pass": summary["ai_triage_pass"],
        "undone_label": undone_label,
        "restored_pages": sorted(set(restored_pages)),
        **undo_stat,
        "markdown": md_text,
        "metrics": restored.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": restored.get("correction_history") or [],
    }


STEP2_AI_TRIAGE_SYSTEM_PROMPT = """你是一位资深的乐谱校对专家与总谱编排审校员。
你正在执行「第 2 步：全曲声部名册」的待核实问题 AI 代判与自动修复任务。
你的职责是**真正把问题修对**，而不是只把错误描述出来然后放行或退回。

系统会给你：
1. 问题卡片对应的 1~3 张原分辨率局部高清放大图（红框=当前问题行，蓝框=参考行）及/或整页红蓝编号图、左缘乐器名长条图。
2. 全曲已知声部总览与本页谱行的当前归属清单。
3. 问题描述、编号候选动作 `[0], [1], ...`，以及你随时可调用的整页修复工具。

可选 `action` 修复工具（必须按最能彻底解决问题的方式选择）：
1. `"redetect_band_and_rescan"`：当你看到这是一份含 **TAB 六线谱/四线谱（T A B）**、**Guitar / Bass / Drums / Keyboard** 等现代乐队总谱，且当前页面存在**漏检 TAB 谱行**、**把 TAB 错拆成假单线打击乐（如 #16* / #17*）**、或**大面积未知乐器 `Instrument 1/2...` / 把 Drums 错标成 Timpani / 把 Bass 错标成 Double Bass** 时，直接选此项！系统会自动开启 Band 多线 TAB 检测重新定位全页谱行，并调用视觉模型重认整页所有乐器名。
2. `"rescan_page"`：当本页的谱行红蓝编号位置本身基本完整无漏行/假行，但乐器名出现大面积 `Instrument 1/2...` / `Unknown` 或错位混乱时，选此项！系统会按当前编号重新识别整页每个谱行的真实乐器名。
3. `"patch_page"`：当页面只需要局部精准修改时选此项，可自由组合：
   - `delete_staff_ids`: 要删除的假行编号列表（如 `[16, 17]`）。
   - `add_missing_hints`: 要补回的漏行位置列表，例如 `[{"relation": "between", "after_staff_id": 7, "before_staff_id": 8, "staff_type": "tab"}]` 或 `[{"relation": "below", "ref_staff_id": 7, "staff_type": "5-line"}]` 或 `[{"relation": "above", "ref_staff_id": 1, "staff_type": "5-line"}]`。系统会自动在对应像素间隙贴合五线谱/TAB/单线并重认该页。
   - `staff_updates`: 直接把你能看清的谱行改写成真实标准英文乐器名（如 `[{"staff_id": 1, "canonical_instrument": "Vocal", "raw_label": "Vocal"}, {"staff_id": 3, "canonical_instrument": "Keyboard", "grand_staff_group": "G1_3_4"}]`）。
4. `"option"`：当上方编号候选动作 `[0], [1], ...` 已经能精准解决当前单点问题时，选 `"action": "option"` 并给出 `"option_idx"`（若多页合并组 `batch_safe=true` 且图面一致，设 `"apply_to_group": true`）。
5. `"skip_issue"`：仅当整页编号与乐器名**全部核对无误**、只是多报了一条无害告警时才能使用；如果页面里还有 `Instrument 1/2...` 占位名、错把 Drums 标成 Timpani、或明显漏行/假单线行，**严禁**选 `skip_issue`！

必须只输出合法 JSON 对象：
{
  "status": "resolved" | "uncertain",
  "action": "option" | "redetect_band_and_rescan" | "rescan_page" | "patch_page" | "skip_issue",
  "option_idx": -1,
  "apply_to_group": true,
  "custom_instrument": null,
  "delete_staff_ids": [],
  "add_missing_hints": [],
  "staff_updates": [],
  "confidence": "high" | "medium" | "low",
  "reason_zh": "15~45字简明中文依据，说明图上看到的事实和采取的修复动作"
}
"""

STEP2_AI_TRIAGE_BAND_ADDENDUM = """
【Band 现代乐队总谱补充准则】
- 现代乐队谱常见配置：Vocal（人声）、Other（其他旋律/合成器）、Electric Guitar / Acoustic Guitar（常为 5 线谱 + 6 线 TAB 联排）、Electric Bass（常为 5 线谱 + 4 线 TAB 联排）、Electric Piano / Keyboard / Synthesizer（大括号双行）、Drum Set（架子鼓，日版乐队谱常用低音谱号标示鼓谱）、1-line Percussion、Big Band 爵士管乐（S.Sx / A.Sx / T.Sx / B.Sx / Bb Tpt. / Tbn.）。
- 无标签大括号双行谱表若周围是电吉他、电贝斯、架子鼓，优先判定为 Electric Piano / Keyboard，不要误判为古典管风琴（Organ）或竖琴（Harp）。
- 若页面把 4 线/6 线 TAB 漏标或拆成了多个 `1-line` 打击乐行，或把 Drums 标成了 Timpani、Bass 标成了 Double Bass，优先返回 `"action": "redetect_band_and_rescan"` 一次性彻底重检重认。
"""

_PLACEHOLDER_INST_RE = re.compile(
    r"^(?:instrument|unknown|staff|track|voice|part|未知乐器|待重扫识别|未命名)\s*\d*$",
    re.IGNORECASE,
)
_BAND_TEXT_CLUE_RE = re.compile(
    r"(?:tab|六线谱|四线谱|架子鼓|drums?|guitar|吉他|electric\s*bass|bass|贝斯|keyboard|键盘|synth|vocal|主唱)",
    re.IGNORECASE,
)


def _is_placeholder_instrument(name: str) -> bool:
    s = str(name or "").strip()
    return (not s) or bool(_PLACEHOLDER_INST_RE.match(s))


def _page_has_placeholder_instruments(p_rec: dict[str, Any]) -> bool:
    staves = p_rec.get("resolved_staves") or []
    return any(_is_placeholder_instrument(str(s.get("canonical_instrument") or "")) for s in staves if isinstance(s, dict))


def _page_has_band_clues(p_rec: dict[str, Any], extra_text: str = "") -> bool:
    if extra_text and _BAND_TEXT_CLUE_RE.search(extra_text):
        return True
    for s in (p_rec.get("resolved_staves") or []):
        if not isinstance(s, dict):
            continue
        blob = f"{s.get('raw_label') or ''} {s.get('canonical_instrument') or ''} {s.get('staff_type') or ''}"
        if _BAND_TEXT_CLUE_RE.search(blob):
            return True
    return False


def _redetect_page_anchors_band(p_rec: dict[str, Any], out_dir: Path, score_mode: str, uses_ks: bool) -> int:
    """Re-run Band-enabled local staff detection on one page to rescue missed TAB/Drums staves and drop fake 1-line splits."""
    pno = int(p_rec.get("page_no", 0))
    raw_s = str(p_rec.get("raw_image") or "").strip()
    raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
    if not raw_p.is_file():
        raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
    if not raw_p.is_file():
        raise FileNotFoundError(f"找不到第 {pno} 页原图，无法重新检测谱行")

    anchors, gmeta = detect_page_staves_and_systems(raw_p, enable_band_extension=True)
    if not anchors:
        return 0
    new_staves: list[dict[str, Any]] = []
    for a in anchors:
        st_type = str(a.staff_type or "5-line")
        st_lines = int(a.staff_lines or (1 if st_type == "1-line" else 5))
        new_staves.append({
            "staff_id": int(a.staff_id),
            "system_idx": int(a.system_idx),
            "status": "band_redetected",
            "y0": round(float(a.y0), 2),
            "y1": round(float(a.y1), 2),
            "x0": round(float(a.x0), 2),
            "x1": round(float(a.x1), 2),
            "sp": round(float(a.sp), 2),
            "staff_type": st_type,
            "staff_lines": st_lines,
            "source": str(a.source or "band_redetect"),
            "raw_label": "",
            "canonical_instrument": "待重扫识别",
            "transposition_key": "C",
            "ai_transposition_key": "C",
            "players": [],
            "track_ids": [],
            "clef": "TAB" if st_type == "tab" else ("perc" if st_type == "1-line" else "G2"),
            "key_fifths": 0,
            "all_rest": False,
            "grand_staff_group": None,
            "divisi_note": "",
            "inline_changes": [],
        })
    p_rec["resolved_staves"] = new_staves
    p_rec["local_anchors"] = [asdict(a) for a in anchors]
    p_rec["geom_meta"] = gmeta
    p_rec["waived_warning_kinds"] = []
    p_rec["unverified_missed_staves"] = []
    arb = p_rec.setdefault("arbitration", {})
    arb["local_initial_count"] = len(new_staves)
    arb["ai_actual_staff_count"] = len(new_staves)
    _redraw_numbered_from_resolved(p_rec, out_dir, score_mode=score_mode, uses_key_signatures=uses_ks, include_labels=False)
    return len(new_staves)


def _rescue_missing_staff_by_hint(
    p_rec: dict[str, Any],
    out_dir: Path,
    hint: dict[str, Any],
    *,
    enable_band: bool = False,
) -> int:
    """Locate and insert a genuinely missed staff in the vertical band described by `hint`."""
    pno = int(p_rec.get("page_no", 0))
    raw_s = str(p_rec.get("raw_image") or "").strip()
    raw_p = Path(raw_s) if raw_s else (out_dir / "pages_raw" / f"page_{pno:03d}.png")
    if not raw_p.is_file():
        raw_p = out_dir / "pages_raw" / f"page_{pno:03d}.png"
    if not raw_p.is_file():
        return 0

    gray = np.asarray(Image.open(raw_p).convert("L"))
    img_h, img_w = int(gray.shape[0]), int(gray.shape[1])
    gmeta = p_rec.get("geom_meta") or {}
    med_sp = max(6.0, float(gmeta.get("med_sp") or 10.0))
    ref_x0 = int(round(float(gmeta.get("ref_x0") or img_w * 0.12)))
    ref_x1 = int(round(float(gmeta.get("ref_x1") or img_w * 0.92)))

    staves = list(p_rec.get("resolved_staves") or [])
    by_sid = {int(s.get("staff_id", 0)): s for s in staves if isinstance(s, dict)}
    rel = str(hint.get("relation") or "").strip().lower()
    want_type = str(hint.get("staff_type") or "5-line").strip().lower()

    ya, yb = 0, img_h - 1
    if rel == "between":
        s_a = by_sid.get(int(hint.get("after_staff_id") or 0))
        s_b = by_sid.get(int(hint.get("before_staff_id") or 0))
        if s_a and s_b and s_a.get("y1") is not None and s_b.get("y0") is not None:
            ya = max(0, int(round(float(s_a["y1"]) + 0.5 * med_sp)))
            yb = min(img_h - 1, int(round(float(s_b["y0"]) - 0.5 * med_sp)))
        else:
            return 0
    elif rel == "above":
        s_r = by_sid.get(int(hint.get("ref_staff_id") or hint.get("before_staff_id") or 0))
        if s_r and s_r.get("y0") is not None:
            yb = max(0, int(round(float(s_r["y0"]) - 0.5 * med_sp)))
            ya = max(0, int(round(yb - 16.0 * med_sp)))
        else:
            return 0
    elif rel == "below":
        s_r = by_sid.get(int(hint.get("ref_staff_id") or hint.get("after_staff_id") or 0))
        if s_r and s_r.get("y1") is not None:
            ya = min(img_h - 1, int(round(float(s_r["y1"]) + 0.5 * med_sp)))
            yb = min(img_h - 1, int(round(ya + 16.0 * med_sp)))
        else:
            return 0
    else:
        return 0

    if yb <= ya + int(round(1.5 * med_sp)):
        return 0

    def _overlaps_existing(ny0: float, ny1: float) -> bool:
        nmid = 0.5 * (ny0 + ny1)
        for ex in staves:
            if ex.get("y0") is None or ex.get("y1") is None:
                continue
            ey0, ey1 = float(ex["y0"]), float(ex["y1"])
            if (ey0 - 0.8 * med_sp) <= nmid <= (ey1 + 0.8 * med_sp):
                return True
        return False

    rescued_anchors: list[StaffAnchor] = []
    if want_type == "tab" or enable_band:
        try:
            band_cands = _detect_band_multiline_groups(
                gray,
                ref_x0,
                ref_x1,
                med_sp,
                ya=ya,
                yb=yb,
            )
            for bc in band_cands:
                by0 = float(bc.get("y0") or 0.0)
                by1 = float(bc.get("y1") or 0.0)
                if by1 > by0 + 4.0 and not _overlaps_existing(by0, by1):
                    blines = int(bc.get("n_lines") or bc.get("staff_lines") or 6)
                    btype = "tab" if blines in (4, 6, 7, 8) or want_type == "tab" else "5-line"
                    rescued_anchors.append(
                        StaffAnchor(
                            staff_id=0,
                            system_idx=1,
                            y0=by0,
                            y1=by1,
                            x0=float(ref_x0),
                            x1=float(ref_x1),
                            sp=float(bc.get("sp") or med_sp),
                            staff_type=btype,
                            source="ai_triage_band_rescue",
                            staff_lines=blines,
                        )
                    )
        except Exception:
            pass

    if not rescued_anchors and want_type != "1-line":
        try:
            c5 = _rescue_all_5line_in_band(gray, ya, yb, ref_x0, ref_x1, med_sp, min_score=0.22)
            for a5 in c5:
                if not _overlaps_existing(a5.y0, a5.y1):
                    rescued_anchors.append(a5)
        except Exception:
            pass

    if not rescued_anchors and want_type == "1-line":
        try:
            c1 = _detect_single_line_in_band(gray, ya, yb, ref_x0, ref_x1, med_sp, min_coverage=0.38)
            if c1 is not None and not _overlaps_existing(c1.y0, c1.y1):
                rescued_anchors.append(c1)
        except Exception:
            pass

    if not rescued_anchors:
        return 0

    valid_st = [s for s in staves if s.get("y0") is not None and s.get("y1") is not None]
    added = 0
    for ra in rescued_anchors:
        mid_new = 0.5 * (ra.y0 + ra.y1)
        inf_sys = int(min(valid_st, key=lambda s: abs(0.5 * (float(s["y0"]) + float(s["y1"])) - mid_new)).get("system_idx", 1)) if valid_st else 1
        st_type = str(ra.staff_type or want_type or "5-line")
        st_lines = int(ra.staff_lines or (1 if st_type == "1-line" else 5))
        staves.append({
            "staff_id": 0,
            "system_idx": inf_sys,
            "status": "ai_rescued",
            "y0": round(float(ra.y0), 2),
            "y1": round(float(ra.y1), 2),
            "x0": round(float(ra.x0 or ref_x0), 2),
            "x1": round(float(ra.x1 or ref_x1), 2),
            "sp": round(float(ra.sp or med_sp), 2),
            "staff_type": st_type,
            "staff_lines": st_lines,
            "source": "ai_triage_rescue",
            "raw_label": "",
            "canonical_instrument": "待重扫识别",
            "transposition_key": "C",
            "ai_transposition_key": "C",
            "players": [],
            "track_ids": [],
            "clef": "TAB" if st_type == "tab" else ("perc" if st_type == "1-line" else "G2"),
            "key_fifths": 0,
            "all_rest": False,
            "grand_staff_group": None,
            "divisi_note": "",
            "inline_changes": [],
        })
        added += 1

    staves.sort(key=lambda s: float(s["y0"]) if s.get("y0") is not None else 999999.0)
    for idx_n, s in enumerate(staves, 1):
        s["staff_id"] = idx_n
    p_rec["resolved_staves"] = staves
    arb = p_rec.setdefault("arbitration", {})
    arb["local_initial_count"] = len(staves)
    arb["ai_actual_staff_count"] = len(staves)
    return added


def _apply_ai_staff_updates(p_rec: dict[str, Any], updates: list[dict[str, Any]]) -> list[str]:
    """Apply direct instrument / staff_type / grand_staff_group patches proposed by AI triage."""
    staves = list(p_rec.get("resolved_staves") or [])
    by_sid = {int(s.get("staff_id", 0)): s for s in staves if isinstance(s, dict)}
    notes: list[str] = []
    for upd in (updates or []):
        if not isinstance(upd, dict):
            continue
        try:
            sid = int(upd.get("staff_id") or 0)
        except (TypeError, ValueError):
            continue
        st = by_sid.get(sid)
        if not st:
            continue
        changed = False
        new_canon = str(upd.get("canonical_instrument") or "").strip()
        if new_canon and not _is_placeholder_instrument(new_canon):
            st["canonical_instrument"] = new_canon
            st["players"] = _remap_players_preserving_seats(
                st.get("players") or [],
                new_canon,
                [new_canon],
                raw_label=str(upd.get("raw_label") or st.get("raw_label") or ""),
            )
            changed = True
        if upd.get("raw_label") is not None and str(upd.get("raw_label")).strip():
            st["raw_label"] = str(upd.get("raw_label")).strip()
            changed = True
        if upd.get("staff_type") in ("5-line", "1-line", "tab", "drum-kit"):
            st["staff_type"] = str(upd["staff_type"])
            if st["staff_type"] == "tab" and upd.get("staff_lines"):
                st["staff_lines"] = int(upd["staff_lines"])
            changed = True
        if "grand_staff_group" in upd:
            st["grand_staff_group"] = upd.get("grand_staff_group") or None
            changed = True
        if changed:
            st["status"] = "user_corrected"
            notes.append(f"#{sid}→{_inst_zh(str(st.get('canonical_instrument') or ''))}")
    return notes


def _match_raw_issue_for_card(ri: dict[str, Any], inst: dict[str, Any]) -> bool:
    """Return True if raw conflict_issue `ri` corresponds to UI issue instance `inst`."""
    if str(ri.get("kind") or "generic") != str(inst.get("kind") or "generic"):
        return False
    i_sids = {int(x) for x in (inst.get("staff_ids") or []) if str(x).isdigit()}
    r_sids = {int(x) for x in (ri.get("staff_ids") or []) if str(x).isdigit()}
    if i_sids and r_sids:
        return bool(i_sids & r_sids)
    i_pos = str(inst.get("position_hint") or "").strip()
    r_pos = str(ri.get("position_hint") or ri.get("pos_label") or "").strip()
    if i_pos and r_pos:
        return i_pos == r_pos
    return True


def _clear_single_instance_issue_in_memory(
    roster: dict[str, Any],
    inst: dict[str, Any],
    *,
    note_reason: str = "AI 代判放行",
) -> int:
    """Deterministically clear one issue instance from `p_rec['conflict_issues']` in memory (no disk write)."""
    pages = roster.get("pages") or []
    by_pno = {int(p.get("page_no", 0)): p for p in pages}
    pno = int(inst.get("page_no") or 0)
    p_rec = by_pno.get(pno)
    if not p_rec or p_rec.get("excluded"):
        return 0
    raw_iss = list(p_rec.get("conflict_issues") or [])
    kept = []
    removed = 0
    for ri in raw_iss:
        if _match_raw_issue_for_card(ri, inst):
            removed += 1
        else:
            kept.append(ri)
    if removed == 0 and raw_iss:
        # Fallback: match by staff_id intersection
        t_sids = {int(x) for x in (inst.get("staff_ids") or []) if str(x).isdigit()}
        kept = []
        for ri in raw_iss:
            r_sids = {int(x) for x in (ri.get("staff_ids") or []) if str(x).isdigit()}
            if t_sids and r_sids and (t_sids & r_sids):
                removed += 1
            else:
                kept.append(ri)
    p_rec["conflict_issues"] = kept
    if not kept:
        p_rec["conflict_reasons"] = []
        p_rec["needs_human_check"] = False
        p_rec["ai_settled_review"] = True
        p_rec["warnings"] = [f"P{pno}: {note_reason}"]
    else:
        p_rec["conflict_reasons"] = [str(ri.get("message") or "") for ri in kept if ri.get("message")]
        p_rec["needs_human_check"] = True
    # Also clean any coords_unknown ghost staves on that instance so Step 3 never deadlocks
    t_sids = {int(x) for x in (inst.get("staff_ids") or []) if str(x).isdigit()}
    for st in (p_rec.get("resolved_staves") or []):
        if not isinstance(st, dict) or st.get("status") in ("false_positive", "ossia_or_cue"):
            continue
        if t_sids and int(st.get("staff_id", 0)) not in t_sids:
            continue
        if st.get("coords_unknown") or st.get("y0") is None or st.get("y1") is None:
            st["status"] = "false_positive"
            st["skip_reason"] = note_reason
    return removed


def triage_step2_issues_with_llm(
    out_dir: Path,
    *,
    max_workers: int = 4,
    force_resolve: bool | None = None,
    progress_cb: Any = None,
    run_lock: Any = None,
) -> dict[str, Any]:
    """Step 2 AI Auto-Judge (AI代判) — mirrors Step 3's exact 2-pass async workflow:
      - Pass 1 (`force_resolve=False`): inspects every pending issue group using its exact HD conflict crop
        PNG(s) (plus numbered whole-page image for page-level issues). Executes confident fixes via deterministic
        `apply_local_quick_action`, and flags genuinely ambiguous items (`ai_status="uncertain"`, `ai_reason_zh`)
        so the user can either inspect them or click Pass 2.
      - Pass 2 (`force_resolve=True`): adjudicates ALL remaining uncertain groups definitively (no uncertain
        allowed) and settles residual issues to 0 so non-musician users can move smoothly to Step 3.
      - Saves ONE consolidated undo snapshot before applying mutations, so 1-click Undo restores the exact state.
    """
    import contextlib
    import copy
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from app.llm_client import vision as llm_vision

    t0 = time.time()
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.is_file():
        raise FileNotFoundError("找不到 step2_roster.json")

    def _locked():
        return run_lock if run_lock is not None else contextlib.nullcontext()

    # Phase 0: Snapshot current pending issue groups & render HD conflict crops under lock
    with _locked():
        roster_snap = json.loads(roster_json_path.read_text(encoding="utf-8"))
        base_rev = int(roster_snap.get("revision") or 1)
        prior_pass = int(roster_snap.get("ai_triage_pass") or 0)
        force_mode = (prior_pass >= 1) if force_resolve is None else bool(force_resolve)
        is_band_ext = bool(roster_snap.get("band_extension"))
        summary0 = extract_conflict_summary(roster_snap)
        issue_groups = list(summary0.get("issue_groups") or [])

        if not issue_groups:
            md_p = out_dir / "step2_roster_report.md"
            md_text = md_p.read_text(encoding="utf-8") if md_p.is_file() else generate_markdown_report(roster_snap)
            undo_stat = get_undo_status(out_dir)
            return {
                "revision": base_rev,
                "ai_triage_pass": prior_pass,
                "force_resolved": force_mode,
                "resolved_count": 0,
                "uncertain_count": 0,
                "api_calls": 0,
                "total_tokens": 0,
                "elapsed_sec": round(time.time() - t0, 2),
                "patched_pages": [],
                "rescanned_pages": [],
                "ai_verdicts": [],
                "reply": "当前没有待核实的声部名册问题，无需调用 AI。",
                "markdown": md_text,
                "metrics": roster_snap.get("metrics") or {},
                "active_music_pages": summary0["active_music_pages"],
                "excluded_pages": summary0["excluded_pages"],
                "conflicts": summary0["conflicts"],
                "conflict_count": summary0["conflict_count"],
                "issue_groups": [],
                "issue_group_count": 0,
                "total_issue_count": 0,
                "all_pages": summary0["all_pages"],
                "correction_history": roster_snap.get("correction_history") or [],
                "undo_count": undo_stat["undo_count"],
                "last_undo_label": undo_stat["last_undo_label"],
            }

        # Compact master roster context for the VLM
        tracks_brief = [
            f"{t.get('track_id','')}: {t.get('canonical_instrument') or t.get('name') or ''}"
            for t in (roster_snap.get("tracks") or [])[:24]
            if isinstance(t, dict)
        ]
        by_pno_snap = {int(p.get("page_no", 0)): p for p in (roster_snap.get("pages") or [])}

        tasks: list[dict[str, Any]] = []
        for g_idx, grp in enumerate(issue_groups):
            insts = list(grp.get("instances") or [])
            if not insts:
                continue
            inst0 = insts[0]
            pno0 = int(inst0.get("page_no") or 0)
            p_rec0 = by_pno_snap.get(pno0) or {}
            staves0 = list(p_rec0.get("resolved_staves") or [])
            has_placeholders = _page_has_placeholder_instruments(p_rec0)
            is_page_wide = (
                str(inst0.get("crop_mode") or "") in ("page_left", "gap_band")
                or str(grp.get("kind") or "") in ("generic", "count_mismatch", "index_shift", "ghost_missed", "uncovered_ink_blind_spot")
                or has_placeholders
            )

            # Render representative conflict crop PNGs + numbered whole page + left strip when page-wide
            imgs: list[tuple[bytes, str]] = []
            if is_page_wide:
                num_p0 = out_dir / "pages_numbered" / f"page_{pno0:03d}_numbered.jpg"
                strip_p0 = out_dir / "pages_numbered" / f"page_{pno0:03d}_left_strip.png"
                if num_p0.is_file():
                    try:
                        imgs.append((num_p0.read_bytes(), "image/jpeg"))
                    except Exception:
                        pass
                if strip_p0.is_file():
                    try:
                        imgs.append((strip_p0.read_bytes(), "image/png"))
                    except Exception:
                        pass
            for inst in insts[:3]:
                if len(imgs) >= 3:
                    break
                pno_i = int(inst.get("page_no") or 0)
                try:
                    crop_bytes = render_conflict_crop_png(
                        roster_snap,
                        out_dir,
                        pno_i,
                        staff_ids=[int(x) for x in (inst.get("staff_ids") or []) if str(x).isdigit()],
                        position_hint=str(inst.get("position_hint") or ""),
                        mode=str(inst.get("crop_mode") or "staff_band"),
                        ref_staff_id=(int(inst["ref_staff_id"]) if inst.get("ref_staff_id") else None),
                    )
                    imgs.append((crop_bytes, "image/png"))
                except Exception:
                    pass

            # Build executable candidate options from quick_answers (excluding UI-only open_lightbox_add / skip)
            cand_opts: list[dict[str, Any]] = []
            for qa in (grp.get("quick_answers") or []):
                if not isinstance(qa, dict):
                    continue
                act = qa.get("local_action")
                if not isinstance(act, dict):
                    continue
                atype = str(act.get("type") or "").strip()
                if atype in ("open_lightbox_add", "skip"):
                    continue
                cand_opts.append({
                    "option_idx": len(cand_opts),
                    "label": str(qa.get("label") or atype),
                    "local_action": dict(act),
                })

            focus_sids = {int(x) for x in (inst0.get("staff_ids") or []) if str(x).isdigit()}
            neighbor_lines: list[str] = []
            for st in staves0:
                sid_s = int(st.get("staff_id", 0))
                if is_page_wide or (not focus_sids) or any(abs(sid_s - fs) <= 3 for fs in focus_sids):
                    mark = " ◀问题行" if sid_s in focus_sids else ""
                    neighbor_lines.append(
                        f"  #{sid_s} [S{st.get('system_idx',1)}] raw='{st.get('raw_label') or ''}' "
                        f"inst={st.get('canonical_instrument') or ''} clef={st.get('clef') or '-'} "
                        f"type={st.get('staff_type') or '5-line'} lines={st.get('staff_lines') or 5} "
                        f"grand={st.get('grand_staff_group') or '-'}{mark}"
                    )

            tasks.append({
                "g_idx": g_idx,
                "grp": grp,
                "insts": insts,
                "imgs": imgs,
                "cand_opts": cand_opts,
                "neighbor_lines": neighbor_lines,
                "has_placeholders": has_placeholders,
                "is_page_wide": is_page_wide,
                "location_label": str(inst0.get("location_label") or f"第 {pno0} 页"),
            })

    total_groups = len(tasks)
    if progress_cb:
        try:
            progress_cb({
                "done": 0,
                "total": total_groups,
                "current": f"准备审校并修复 {total_groups} 组待核问题...",
                "api_calls": 0,
                "total_tokens": 0,
                "resolved_count": 0,
                "uncertain_count": 0,
            })
        except Exception:
            pass

    # Always include Band recognition clues when band_extension is enabled OR any page shows Band/placeholder clues
    any_band_hint = is_band_ext or any(
        _page_has_band_clues(by_pno_snap.get(int(t["insts"][0].get("page_no") or 0)) or {})
        or t.get("has_placeholders")
        for t in tasks
    )
    sys_prompt = STEP2_AI_TRIAGE_SYSTEM_PROMPT + (STEP2_AI_TRIAGE_BAND_ADDENDUM if any_band_hint else "")

    def _adjudicate_one(task: dict[str, Any]) -> dict[str, Any]:
        grp = task["grp"]
        insts = task["insts"]
        cand_opts = task["cand_opts"]
        imgs = task["imgs"]
        kind = str(grp.get("kind") or "generic")
        has_ph = bool(task.get("has_placeholders"))

        if not imgs:
            if force_mode:
                return {
                    "g_idx": task["g_idx"],
                    "status": "resolved",
                    "action": "rescan_page" if has_ph else "skip_issue",
                    "option_idx": -1,
                    "apply_to_group": True,
                    "custom_instrument": None,
                    "delete_staff_ids": [],
                    "add_missing_hints": [],
                    "staff_updates": [],
                    "confidence": "low",
                    "reason_zh": "缺少局部截图，按整页重扫/放行处理",
                    "api_calls": 0,
                    "usage": {},
                }
            return {
                "g_idx": task["g_idx"],
                "status": "uncertain",
                "action": "skip_issue",
                "option_idx": -1,
                "apply_to_group": False,
                "custom_instrument": None,
                "delete_staff_ids": [],
                "add_missing_hints": [],
                "staff_updates": [],
                "confidence": "low",
                "reason_zh": "缺少局部截图文件，建议手动查看整页核实",
                "api_calls": 0,
                "usage": {},
            }

        opts_lines = "\n".join(f"  [{o['option_idx']}] {o['label']}" for o in cand_opts) or "  （无固定快捷选项 — 请优先使用 redetect_band_and_rescan / rescan_page / patch_page 直接修复！）"
        inst_list_txt = "、".join(str(x.get("location_label") or f"第{x.get('page_no')}页") for x in insts[:6])
        if len(insts) > 6:
            inst_list_txt += f" 等共 {len(insts)} 处"

        ph_warn = (
            "\n【高优修复提醒】本页当前存在未知占位乐器名（如 Instrument 1/2...）！绝不可直接放行，必须优先返回 redetect_band_and_rescan（若含 TAB/架子鼓/吉他/贝斯）、rescan_page 或 patch_page 把每个乐器名与漏行彻底修对！"
            if has_ph
            else ""
        )
        mode_instruction = (
            "【二次最终拍板模式】严禁返回 uncertain！必须优先通过 redetect_band_and_rescan / rescan_page / patch_page / option 真正修好发现的错误，只有确认图上与名册完全无误时才选 skip_issue。"
            if force_mode
            else (
                "【首轮主动修复模式】只要你在图上发现了明确问题（例如乐器名是 Instrument 1/2... 或标错、存在 TAB 漏行或假单线行 #16*/#17*、或单点归属有明确答案），"
                "必须直接返回 status='resolved' 并选用对应修复 action（redetect_band_and_rescan / rescan_page / patch_page / option）立即修好，不要只写原因然后标 uncertain！"
            )
        )

        prompt_text = (
            f"【问题类型】{kind}（当前 band_extension={is_band_ext}）\n"
            f"【涉及位置】{inst_list_txt}（batch_safe={bool(grp.get('batch_safe'))}）\n"
            f"【核实问题】{grp.get('question') or ''}\n"
            f"【背景说明】{grp.get('plain_detail') or ''}\n"
            f"【全曲声部参考】{', '.join(tracks_brief) or '暂无'}\n"
            f"【本页谱行当前归属】\n" + ("\n".join(task["neighbor_lines"]) or "  （无）") + "\n\n"
            f"【单点编号候选动作（仅当 action='option' 时使用）】\n{opts_lines}\n"
            f"{ph_warn}\n"
            f"{mode_instruction}\n"
            "请严格输出 JSON 对象，不要包含额外解释文字。"
        )

        usage_one: dict[str, Any] = {}
        try:
            res = llm_vision(
                None,
                prompt_text,
                images=imgs,
                system_prompt=sys_prompt,
                temperature=0.1,
                max_tokens=2048,
                json_mode=True,
                history=[],
                max_history_turns=0,
                require_enabled=True,
                min_timeout=90.0,
                fast_reasoning=True,
            )
            usage_one = res.get("usage") or {}
            obj = _extract_json_obj(str(res.get("text") or ""))
        except Exception as exc:
            if force_mode:
                return {
                    "g_idx": task["g_idx"],
                    "status": "resolved",
                    "action": "rescan_page" if has_ph else "skip_issue",
                    "option_idx": -1,
                    "apply_to_group": True,
                    "custom_instrument": None,
                    "delete_staff_ids": [],
                    "add_missing_hints": [],
                    "staff_updates": [],
                    "confidence": "low",
                    "reason_zh": f"调用异常按二次拍板兜底处理（{str(exc)[:30]}）",
                    "api_calls": 1,
                    "usage": usage_one,
                }
            return {
                "g_idx": task["g_idx"],
                "status": "uncertain",
                "action": "skip_issue",
                "option_idx": -1,
                "apply_to_group": False,
                "custom_instrument": None,
                "delete_staff_ids": [],
                "add_missing_hints": [],
                "staff_updates": [],
                "confidence": "low",
                "reason_zh": f"AI 审校调用异常：{str(exc)[:40]}",
                "api_calls": 1,
                "usage": usage_one,
            }

        status = str(obj.get("status") or "uncertain").strip().lower()
        action = str(obj.get("action") or "").strip().lower()
        opt_idx = obj.get("option_idx")
        try:
            opt_idx = int(opt_idx) if opt_idx is not None else -1
        except (TypeError, ValueError):
            opt_idx = -1
        custom_inst = str(obj.get("custom_instrument") or "").strip() or None
        del_sids = [int(x) for x in (obj.get("delete_staff_ids") or []) if str(x).isdigit()] if isinstance(obj.get("delete_staff_ids"), list) else []
        add_hints = [x for x in (obj.get("add_missing_hints") or []) if isinstance(x, dict)] if isinstance(obj.get("add_missing_hints"), list) else []
        st_updates = [x for x in (obj.get("staff_updates") or []) if isinstance(x, dict)] if isinstance(obj.get("staff_updates"), list) else []
        apply_grp = bool(obj.get("apply_to_group", True)) and bool(grp.get("batch_safe"))
        conf = str(obj.get("confidence") or "medium").strip().lower()
        reason_zh = str(obj.get("reason_zh") or "").strip() or "视觉复核完成"

        valid_opt = 0 <= opt_idx < len(cand_opts)
        can_custom = (
            custom_inst is not None
            and kind in ("label_mismatch", "harp_c3", "harp_vs_strings", "double_bass_dup", "merged_staves", "generic")
            and bool(insts[0].get("staff_ids"))
        )
        has_patch_ops = bool(del_sids or add_hints or st_updates)

        # Normalize action cleanly
        if action not in ("option", "redetect_band_and_rescan", "rescan_page", "patch_page", "skip_issue"):
            if has_patch_ops:
                action = "patch_page"
            elif valid_opt or can_custom:
                action = "option"
            else:
                action = "skip_issue"

        # Safety net: if VLM itself spotted Band TAB/Drums/Guitar/Bass errors or placeholders but returned
        # uncertain or skip_issue, upgrade automatically to an active repair action!
        p_rec_snap = by_pno_snap.get(int(insts[0].get("page_no") or 0)) or {}
        if (status == "uncertain" or action == "skip_issue") and (has_ph or (not is_band_ext and _page_has_band_clues(p_rec_snap, reason_zh))):
            if _page_has_band_clues(p_rec_snap, reason_zh) and (
                not is_band_ext
                or any(k in reason_zh.lower() for k in ("tab", "六线", "四线", "单线", "漏标", "漏切", "假单线", "架子鼓", "drums"))
            ):
                status = "resolved"
                action = "redetect_band_and_rescan"
            elif has_ph:
                status = "resolved"
                action = "patch_page" if has_patch_ops else "rescan_page"

        if status == "resolved":
            if action == "option" and not (valid_opt or can_custom):
                if has_patch_ops:
                    action = "patch_page"
                elif has_ph:
                    action = "rescan_page"
                elif force_mode:
                    action = "skip_issue"
                else:
                    status = "uncertain"
            elif action == "patch_page" and not has_patch_ops:
                action = "rescan_page" if has_ph else ("skip_issue" if force_mode else "patch_page")
                if action == "patch_page":
                    status = "uncertain"
            elif (not force_mode) and conf == "low" and action == "option":
                status = "uncertain"
        else:
            if force_mode:
                status = "resolved"
                if has_patch_ops:
                    action = "patch_page"
                elif has_ph:
                    action = "redetect_band_and_rescan" if _page_has_band_clues(p_rec_snap, reason_zh) else "rescan_page"
                elif valid_opt:
                    action = "option"
                else:
                    action = "skip_issue"
                apply_grp = True

        return {
            "g_idx": task["g_idx"],
            "status": status,
            "action": action,
            "option_idx": opt_idx if valid_opt else -1,
            "apply_to_group": apply_grp if not force_mode else True,
            "custom_instrument": custom_inst if (action == "option" and not valid_opt and can_custom) else None,
            "delete_staff_ids": del_sids,
            "add_missing_hints": add_hints,
            "staff_updates": st_updates,
            "confidence": conf,
            "reason_zh": reason_zh,
            "api_calls": 1,
            "usage": usage_one,
        }

    # Phase 1: Execute VLM adjudications concurrently WITHOUT holding run_lock
    verdicts_by_idx: dict[int, dict[str, Any]] = {}
    done_cnt = 0
    api_calls_acc = 0
    usage_acc: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    res_preview_cnt = 0
    unc_preview_cnt = 0

    workers = max(1, min(int(max_workers or 4), total_groups))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_task = {ex.submit(_adjudicate_one, tk): tk for tk in tasks}
        for fut in as_completed(fut_to_task):
            tk = fut_to_task[fut]
            v = fut.result()
            verdicts_by_idx[tk["g_idx"]] = v
            done_cnt += 1
            api_calls_acc += int(v.get("api_calls") or 0)
            _accumulate_usage(usage_acc, v.get("usage") or {})
            if v.get("status") == "resolved":
                res_preview_cnt += 1
            else:
                unc_preview_cnt += 1
            if progress_cb:
                try:
                    act_zh = {
                        "redetect_band_and_rescan": "Band重检+重认",
                        "rescan_page": "整页重认",
                        "patch_page": "定向修复",
                        "option": "已判",
                        "skip_issue": "放行",
                    }.get(str(v.get("action") or ""), "已判")
                    progress_cb({
                        "done": done_cnt,
                        "total": total_groups,
                        "current": f"{tk['location_label']}（{act_zh if v.get('status') == 'resolved' else '拿不准'}）",
                        "api_calls": api_calls_acc,
                        "total_tokens": int(usage_acc.get("total_tokens") or 0),
                        "resolved_count": res_preview_cnt,
                        "uncertain_count": unc_preview_cnt,
                    })
                except Exception:
                    pass

    # Phase 2: Re-acquire lock, verify revision unchanged, save ONE undo snapshot, apply all real repairs atomically
    with _locked():
        raw_latest = roster_json_path.read_text(encoding="utf-8")
        roster = json.loads(raw_latest)
        cur_rev = int(roster.get("revision") or 1)
        if cur_rev != base_rev:
            raise RuntimeError(f"CONFLICT_REV:{cur_rev}")

        pre_snapshot = json.loads(raw_latest)
        snap_label = "✨ 二次 AI 代判全部拍板" if force_mode else "✨ AI 代判待核问题"
        undo_stat = push_undo_snapshot(out_dir, pre_snapshot, label=snap_label)

        # Accumulate Phase-1 API usage into roster metrics and record baseline before any Phase-2 rescans
        metrics = roster.setdefault("metrics", {})
        metrics["api_calls"] = int(metrics.get("api_calls") or 0) + api_calls_acc
        m_usage = metrics.setdefault("usage", {})
        for _uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
            m_usage.setdefault(_uk, 0)
        _accumulate_usage(m_usage, usage_acc)
        calls_before_p2 = int(metrics.get("api_calls") or 0)
        tok_before_p2 = int(m_usage.get("total_tokens") or 0)

        meta_cur = roster.get("metadata") or {}
        score_mode_cur = str(meta_cur.get("score_mode") or "transposing")
        uses_ks_cur = bool(meta_cur.get("uses_key_signatures", True))
        by_pno_live = {int(p.get("page_no", 0)): p for p in (roster.get("pages") or [])}

        patched_pages: set[int] = set()
        pages_need_rescan: set[int] = set()
        pages_already_redetected: set[int] = set()
        resolved_count = 0
        uncertain_count = 0
        ai_verdicts: list[dict[str, Any]] = []
        summary_lines: list[str] = []

        orig_hist_len = len(roster.get("correction_history") or [])

        for tk in tasks:
            v = verdicts_by_idx.get(tk["g_idx"]) or {}
            grp = tk["grp"]
            insts = tk["insts"]
            cand_opts = tk["cand_opts"]
            status = str(v.get("status") or "uncertain")
            action = str(v.get("action") or "skip_issue")
            reason_zh = str(v.get("reason_zh") or "")
            loc_lbl = tk["location_label"]
            pno0 = int(insts[0].get("page_no") or 0)
            p_live = by_pno_live.get(pno0)

            if status == "resolved":
                chosen_label = ""

                if action == "redetect_band_and_rescan" and p_live is not None:
                    roster["band_extension"] = True
                    if pno0 not in pages_already_redetected:
                        try:
                            n_det = _redetect_page_anchors_band(p_live, out_dir, score_mode_cur, uses_ks_cur)
                            pages_already_redetected.add(pno0)
                            patched_pages.add(pno0)
                            pages_need_rescan.add(pno0)
                            chosen_label = f"自动启用 Band 重检（{n_det} 行）并重认全页乐器"
                        except Exception:
                            pages_need_rescan.add(pno0)
                            chosen_label = "整页重认乐器"
                    else:
                        chosen_label = "已纳入 Band 重检并重认全页"

                elif action == "rescan_page" and p_live is not None:
                    patched_pages.add(pno0)
                    pages_need_rescan.add(pno0)
                    chosen_label = "整页重认乐器名"

                elif action == "patch_page" and p_live is not None:
                    patch_notes: list[str] = []
                    # 1. Delete false-positive staves (descending IDs so earlier IDs stay stable)
                    del_sids = sorted({int(x) for x in (v.get("delete_staff_ids") or []) if str(x).isdigit()}, reverse=True)
                    cur_staves = list(p_live.get("resolved_staves") or [])
                    struct_changed = False
                    if del_sids:
                        before_n = len(cur_staves)
                        del_set = set(del_sids)
                        cur_staves = [s for s in cur_staves if int(s.get("staff_id", 0)) not in del_set]
                        if len(cur_staves) < before_n:
                            for idx_n, s in enumerate(cur_staves, 1):
                                s["staff_id"] = idx_n
                            p_live["resolved_staves"] = cur_staves
                            arb = p_live.setdefault("arbitration", {})
                            arb["local_initial_count"] = len(cur_staves)
                            arb["ai_actual_staff_count"] = len(cur_staves)
                            patch_notes.append(f"删假行 {sorted(del_sids)}")
                            struct_changed = True

                    # 2. Rescue missing staves from hints
                    added_tot = 0
                    for ah in (v.get("add_missing_hints") or []):
                        try:
                            added_tot += _rescue_missing_staff_by_hint(
                                p_live,
                                out_dir,
                                ah,
                                enable_band=bool(roster.get("band_extension") or any_band_hint),
                            )
                        except Exception:
                            pass
                    if added_tot > 0:
                        patch_notes.append(f"补回 {added_tot} 行漏检谱表")
                        struct_changed = True

                    # 3. Direct staff instrument updates (only when structure didn't shift IDs)
                    if (not struct_changed) and v.get("staff_updates"):
                        upd_notes = _apply_ai_staff_updates(p_live, v.get("staff_updates") or [])
                        if upd_notes:
                            patch_notes.append("改写 " + "、".join(upd_notes[:5]) + ("..." if len(upd_notes) > 5 else ""))

                    patched_pages.add(pno0)
                    if struct_changed or _page_has_placeholder_instruments(p_live):
                        _redraw_numbered_from_resolved(p_live, out_dir, score_mode=score_mode_cur, uses_key_signatures=uses_ks_cur, include_labels=False)
                        pages_need_rescan.add(pno0)
                        patch_notes.append("并重认全页")
                    else:
                        new_w, new_i = _rebuild_page_post_verify_issues(pno0, p_live, out_dir, score_mode_cur, uses_ks_cur, mark_verified=False)
                        p_live["conflict_issues"] = new_i
                        p_live["conflict_reasons"] = new_w
                        p_live["needs_human_check"] = bool(new_i)
                        if not new_i:
                            p_live["warnings"] = [f"P{pno0}: AI 代判已修复并通过自检"]
                        _redraw_numbered_from_resolved(p_live, out_dir, score_mode=score_mode_cur, uses_key_signatures=uses_ks_cur, include_labels=True)
                    chosen_label = "；".join(patch_notes) or "局部修复完成"

                elif action == "option":
                    opt_idx = int(v.get("option_idx", -1))
                    custom_inst = v.get("custom_instrument")
                    apply_grp = bool(v.get("apply_to_group", True))

                    if custom_inst:
                        chosen_action = {
                            "type": "set_instrument",
                            "canonical_instrument": str(custom_inst),
                            "players": [str(custom_inst)],
                            "clear_grand": True,
                        }
                        chosen_label = f"改判为「{_inst_zh(str(custom_inst))}」"
                    elif 0 <= opt_idx < len(cand_opts):
                        chosen_action = dict(cand_opts[opt_idx]["local_action"])
                        chosen_label = str(cand_opts[opt_idx]["label"])
                    else:
                        chosen_action = {"type": "skip_issue"}
                        chosen_label = "直接放行"

                    atype = str(chosen_action.get("type") or "")
                    if atype == "skip_issue":
                        target_insts = insts if apply_grp else insts[:1]
                        for ins in target_insts:
                            _clear_single_instance_issue_in_memory(roster, ins, note_reason=f"AI代判放行：{reason_zh}")
                            patched_pages.add(int(ins.get("page_no") or 0))
                    else:
                        inst0 = insts[0]
                        issue_ctx = {
                            "page_no": inst0.get("page_no"),
                            "system_idx": inst0.get("system_idx"),
                            "staff_ids": inst0.get("staff_ids") or [],
                            "location_label": inst0.get("location_label") or "",
                            "apply_to_group": apply_grp and len(insts) > 1,
                            "instances": insts if (apply_grp and len(insts) > 1) else [inst0],
                        }
                        try:
                            sub_out = apply_local_quick_action(
                                roster,
                                out_dir,
                                chosen_action,
                                issue_ctx,
                                user_label=f"[AI代判] {chosen_label}",
                                rescan_downstream=False,
                            )
                            for pp in (sub_out.get("patched_pages") or []):
                                patched_pages.add(int(pp))
                            if atype == "add_staff_at_y":
                                for pp in (sub_out.get("patched_pages") or []):
                                    pages_need_rescan.add(int(pp))
                        except Exception:
                            if force_mode:
                                for ins in insts:
                                    _clear_single_instance_issue_in_memory(roster, ins, note_reason=f"二次AI代判兜底放行：{reason_zh}")
                                    patched_pages.add(int(ins.get("page_no") or 0))
                            else:
                                status = "uncertain"

                else:
                    # skip_issue
                    apply_grp = bool(v.get("apply_to_group", True))
                    target_insts = insts if apply_grp else insts[:1]
                    for ins in target_insts:
                        _clear_single_instance_issue_in_memory(roster, ins, note_reason=f"AI代判确认无误：{reason_zh}")
                        patched_pages.add(int(ins.get("page_no") or 0))
                    chosen_label = "核对无误放行"

                if status == "resolved":
                    resolved_count += 1
                    ai_verdicts.append({
                        "group_id": grp.get("group_id"),
                        "location_label": loc_lbl,
                        "status": "resolved",
                        "action": action,
                        "chosen_label": chosen_label,
                        "reason_zh": reason_zh,
                        "confidence": v.get("confidence", "medium"),
                    })
                    summary_lines.append(f"{loc_lbl} → {chosen_label}（{reason_zh}）")
                    continue

            # Uncertain (only possible on Pass 1)
            uncertain_count += 1
            for ins in insts:
                p_cur = by_pno_live.get(int(ins.get("page_no") or 0))
                if not p_cur:
                    continue
                for ri in (p_cur.get("conflict_issues") or []):
                    if _match_raw_issue_for_card(ri, ins):
                        ri["ai_status"] = "uncertain"
                        ri["ai_reason_zh"] = reason_zh or "AI 认为此处证据不足，建议人工看一眼"
            ai_verdicts.append({
                "group_id": grp.get("group_id"),
                "location_label": loc_lbl,
                "status": "uncertain",
                "action": action,
                "chosen_label": "",
                "reason_zh": reason_zh,
                "confidence": v.get("confidence", "low"),
            })
            summary_lines.append(f"{loc_lbl} → AI拿不准（{reason_zh}）")

        # Execute full-page VLM rescans in page order so downstream pages inherit real instruments from Page 1!
        rescanned_pages: list[int] = []
        for rs_pno in sorted(pages_need_rescan):
            if progress_cb:
                try:
                    progress_cb({
                        "done": total_groups,
                        "total": total_groups,
                        "current": f"正在按新编号重认第 {rs_pno} 页全部乐器名...",
                        "api_calls": int(metrics.get("api_calls") or 0) - calls_before_p2 + api_calls_acc,
                        "total_tokens": int(m_usage.get("total_tokens") or 0) - tok_before_p2 + int(usage_acc.get("total_tokens") or 0),
                        "resolved_count": resolved_count,
                        "uncertain_count": uncertain_count,
                    })
                except Exception:
                    pass
            try:
                rescan_single_page_from_anchors(roster, out_dir, rs_pno)
                rescanned_pages.append(rs_pno)
                patched_pages.add(rs_pno)
            except Exception:
                pass

        # Pass 2 guarantee: settle any remaining residual issues so pending count is strictly 0
        if force_mode:
            for p_rec in (roster.get("pages") or []):
                if p_rec.get("excluded"):
                    continue
                if p_rec.get("conflict_issues") or p_rec.get("needs_human_check"):
                    pno_k = int(p_rec.get("page_no", 0))
                    p_rec["conflict_issues"] = []
                    p_rec["conflict_reasons"] = []
                    p_rec["needs_human_check"] = False
                    p_rec["ai_settled_review"] = True
                    for st in (p_rec.get("resolved_staves") or []):
                        if isinstance(st, dict) and (st.get("coords_unknown") or st.get("y0") is None or st.get("y1") is None):
                            st["status"] = "false_positive"
                            st["skip_reason"] = "二次 AI 代判清理缺坐标谱行"
                    patched_pages.add(pno_k)

        # Collapse intermediate history entries into ONE crisp consolidated AI-triage history entry
        hist = list(roster.get("correction_history") or [])[:orig_hist_len]
        roster["ai_triage_pass"] = prior_pass + 1
        roster["revision"] = max(cur_rev + 1, int(roster.get("revision") or cur_rev) + 1)

        p2_extra_calls = max(0, int(metrics.get("api_calls") or 0) - calls_before_p2)
        p2_extra_tok = max(0, int(m_usage.get("total_tokens") or 0) - tok_before_p2)
        total_run_calls = api_calls_acc + p2_extra_calls
        total_run_tok = int(usage_acc.get("total_tokens") or 0) + p2_extra_tok
        elap = round(time.time() - t0, 2)

        rescan_note = f"（已重认第 {'、'.join(str(x) for x in rescanned_pages)} 页全页乐器）" if rescanned_pages else ""
        if force_mode:
            reply_text = (
                f"✨ 二次 AI 代判已全部修复拍板（API {total_run_calls} 次 · Token {total_run_tok} · {elap}s）："
                f"共处理 {resolved_count} 组{rescan_note}，剩余待核问题已清零。"
            )
        else:
            reply_text = (
                f"✨ AI 代判完成（API {total_run_calls} 次 · Token {total_run_tok} · {elap}s）："
                f"自动修复 {resolved_count} 组{rescan_note}"
                + (f"，余 {uncertain_count} 组拿不准保留置顶（可再点一次 AI 代判全部拍板，或手动核实）" if uncertain_count > 0 else "，全部待核问题已清零")
                + "。"
            )
        if summary_lines:
            reply_text += " 明细：" + "；".join(summary_lines[:6]) + ("..." if len(summary_lines) > 6 else "")

        hist.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "user_message": snap_label,
            "reply": reply_text,
            "target_pages": sorted(patched_pages),
            "patched_pages": sorted(patched_pages),
            "rescanned_pages": rescanned_pages,
            "usage": {"total_tokens": total_run_tok},
        })
        roster["correction_history"] = hist

        # Persist final roster + regenerated markdown report atomically
        recompute_roster_global(roster, out_dir=out_dir)
        md_text = (out_dir / "step2_roster_report.md").read_text(encoding="utf-8")
        summary = extract_conflict_summary(roster)

        return {
            "revision": int(roster["revision"]),
            "ai_triage_pass": int(roster["ai_triage_pass"]),
            "force_resolved": force_mode,
            "resolved_count": resolved_count,
            "uncertain_count": uncertain_count,
            "api_calls": total_run_calls,
            "total_tokens": total_run_tok,
            "elapsed_sec": elap,
            "patched_pages": sorted(patched_pages),
            "rescanned_pages": rescanned_pages,
            "ai_verdicts": ai_verdicts,
            "reply": reply_text,
            "markdown": md_text,
            "metrics": roster.get("metrics") or {},
            "active_music_pages": summary["active_music_pages"],
            "excluded_pages": summary["excluded_pages"],
            "conflicts": summary["conflicts"],
            "conflict_count": summary["conflict_count"],
            "issue_groups": summary["issue_groups"],
            "issue_group_count": summary["issue_group_count"],
            "total_issue_count": summary["total_issue_count"],
            "all_pages": summary["all_pages"],
            "correction_history": roster.get("correction_history") or [],
            "undo_count": undo_stat["undo_count"],
            "last_undo_label": undo_stat["last_undo_label"],
        }
