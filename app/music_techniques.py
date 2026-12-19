"""5-language (IT/DE/FR/EN/RU) musical playback-term normalization for MusicXML compilation.

Converts non-playable or non-Italian performance/dynamic/tempo text into clean,
Sibelius/Dorico/MuseScore-triggerable MusicXML structures (<dynamics>, <sound dynamics>,
<sound pizzicato>, <sound tempo>, <metronome>, and canonical Italian playing-technique words),
while preserving ordinary non-playback text (div., a 2, I., Solo, dolce, espress., etc.) untouched.
"""

from __future__ import annotations

import copy
import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

# Standard MusicXML <dynamics> element names (excluding extended marks that use <other-dynamics>)
STANDARD_MUSICXML_DYNAMICS: frozenset[str] = frozenset({
    "p", "pp", "ppp", "pppp", "ppppp", "pppppp",
    "f", "ff", "fff", "ffff", "fffff", "ffffff",
    "mp", "mf", "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz", "n", "pf", "sfzp",
})

# Extended dynamic markings printed in classical/romantic scores -> emitted via <dynamics><other-dynamics>
EXTENDED_DYNAMICS_MIDI: dict[str, int] = {
    "ffz": 116,
    "fffz": 126,
    "rffz": 114,
    "sfffz": 126,
    "sff": 114,
    "sfz": 112,
    "sffz": 120,
    "rfz": 106,
    "rf": 102,
    "sf": 104,
    "fz": 104,
    "fp": 96,
    "sfp": 98,
    "sfpp": 94,
    "sfzp": 104,
    "pf": 72,
    "n": 10,
}

# Standard dynamic -> MusicXML <sound dynamics="..."/> (percent of mf=90 velocity -> 0..140 range)
DYNAMICS_SOUND_LEVEL: dict[str, int] = {
    "pppppp": 12,
    "ppppp": 16,
    "pppp": 20,
    "ppp": 26,
    "pp": 36,
    "p": 49,
    "mp": 64,
    "mf": 80,
    "f": 96,
    "ff": 112,
    "fff": 124,
    "ffff": 132,
    "fffff": 136,
    "ffffff": 140,
    **EXTENDED_DYNAMICS_MIDI,
}

# Ordinary expression / seat / division words that MUST remain untouched plain text
_PROTECTED_PLAIN_WORDS: frozenset[str] = frozenset({
    "div", "div.", "unis", "unis.", "tutti", "solo", "soli", "segue",
    "a 2", "a 2.", "à 2", "a 3", "a 4", "zu 2", "zu 3",
    "i", "i.", "ii", "ii.", "iii", "iii.", "iv", "iv.", "1.", "2.", "3.", "4.",
    "dolce", "sempre dolce", "espress", "espress.", "espressivo", "grazioso",
    "cantabile", "legato", "staccato", "tenuto", "sonore", "sonoro",
    "lugubre", "patetico", "e patetico", "affettuoso", "sotto voce", "mezza voce",
    "maestoso", "tranquillo", "pesante", "leggiero", "leggero", "agitato",
    "appassionato", "con fuoco", "con brio", "con moto", "risoluto", "giocoso",
    "scherzando", "misterioso", "dolente", "mesto", "nobile", "semplice",
    "sul g", "sul d", "sul a", "sul e", "sul c",
    "poco", "piu", "più", "meno", "molto", "sempre", "subito", "mezzo",
    "poco a poco", "ma poco", "un poco piu", "un poco più", "poco meno",
    "a", "al", "poco a", "un pochett. al",
})

# Note-symbol lookup for metric modulation parsing (e.g., "(♩. = 𝅗𝅥.)")
_NOTE_SYM_TO_UNIT: dict[str, tuple[str, Fraction]] = {
    "𝅝": ("whole", Fraction(4, 1)),
    "𝅗𝅥": ("half", Fraction(2, 1)),
    "𝅘𝅥": ("quarter", Fraction(1, 1)),
    "♩": ("quarter", Fraction(1, 1)),
    "𝅘𝅥𝅮": ("eighth", Fraction(1, 2)),
    "♪": ("eighth", Fraction(1, 2)),
    "𝅘𝅥𝅯": ("16th", Fraction(1, 4)),
    "♬": ("eighth", Fraction(1, 2)),
}

_METRIC_MOD_RE = re.compile(
    r"^\s*(\()?\s*([𝅝𝅗𝅥𝅘𝅥♩𝅘𝅥𝅮♪𝅘𝅥𝅯])\s*(\.)?\s*=\s*([𝅝𝅗𝅥𝅘𝅥♩𝅘𝅥𝅮♪𝅘𝅥𝅯])\s*(\.)?\s*(\))?\s*$"
)


def _strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _norm_key(s: str) -> str:
    """Fold case, accents, punctuation spacing for reliable 5-language matching."""
    t = _strip_accents(str(s or "")).lower()
    t = t.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _norm_alpha(s: str) -> str:
    t = _norm_key(s)
    t = t.strip("()[] .,:;!?-–—")
    t = re.sub(r"\s+", " ", t).strip()
    return t


@dataclass
class TempoState:
    """Tracks initial and steady-state tempo across measures so 'a tempo' / 'Tempo I' restore accurately."""

    initial_bpm: int | None = None
    prev_steady_bpm: int | None = None
    current_bpm: int | None = None

    def set_steady(self, bpm: int) -> None:
        if bpm <= 0:
            return
        if self.initial_bpm is None:
            self.initial_bpm = bpm
        self.prev_steady_bpm = bpm
        self.current_bpm = bpm

    def set_transient(self, bpm: int) -> None:
        if bpm <= 0:
            return
        if self.initial_bpm is None:
            self.initial_bpm = bpm
        self.current_bpm = bpm

    def return_a_tempo(self) -> int | None:
        target = self.prev_steady_bpm or self.initial_bpm
        if target is not None:
            self.current_bpm = target
        return target

    def return_tempo_primo(self) -> int | None:
        target = self.initial_bpm or self.prev_steady_bpm
        if target is not None:
            self.prev_steady_bpm = target
            self.current_bpm = target
        return target


# ---------------------------------------------------------------------------
# 5-Language Playing-Technique Tables (IT / DE / FR / EN / RU -> Canonical IT)
# ---------------------------------------------------------------------------
# Each entry: (pattern_or_exact_norm, canonical_text, extra_props, category)
_TECHNIQUE_EXACT: dict[str, tuple[str, dict[str, Any], str]] = {
    # Pizzicato
    "pizz": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "pizz.": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "pizzicato": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "gezupft": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "zupfen": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "pince": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "pinces": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "plucked": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "pluck": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "щипком": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),
    "пиццикато": ("pizz.", {"sound_pizzicato": "yes"}, "technique:pizz"),

    # Arco
    "arco": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "coll'arco": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "col arco": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "gestrichen": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "mit bogen": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "mit dem bogen": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "bogen": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "avec l'archet": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "archet": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "bowed": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "with bow": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "with the bow": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "смычком": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),
    "арко": ("arco", {"sound_pizzicato": "no"}, "technique:arco"),

    # Con sordino (mute on)
    "con sord": ("con sord.", {}, "technique:mute_on"),
    "con sord.": ("con sord.", {}, "technique:mute_on"),
    "con sordino": ("con sord.", {}, "technique:mute_on"),
    "con sordini": ("con sord.", {}, "technique:mute_on"),
    "sord": ("con sord.", {}, "technique:mute_on"),
    "sord.": ("con sord.", {}, "technique:mute_on"),
    "sordino": ("con sord.", {}, "technique:mute_on"),
    "c.s": ("con sord.", {}, "technique:mute_on"),
    "c.s.": ("con sord.", {}, "technique:mute_on"),
    "mit dampfer": ("con sord.", {}, "technique:mute_on"),
    "mit dampfern": ("con sord.", {}, "technique:mute_on"),
    "gedampft": ("con sord.", {}, "technique:mute_on"),
    "dampfer": ("con sord.", {}, "technique:mute_on"),
    "dampfer aufsetzen": ("con sord.", {}, "technique:mute_on"),
    "avec sourdine": ("con sord.", {}, "technique:mute_on"),
    "avec sourdines": ("con sord.", {}, "technique:mute_on"),
    "mettez la sourdine": ("con sord.", {}, "technique:mute_on"),
    "mettez les sourdines": ("con sord.", {}, "technique:mute_on"),
    "sourdine": ("con sord.", {}, "technique:mute_on"),
    "sourdines": ("con sord.", {}, "technique:mute_on"),
    "muted": ("con sord.", {}, "technique:mute_on"),
    "mute": ("con sord.", {}, "technique:mute_on"),
    "with mute": ("con sord.", {}, "technique:mute_on"),
    "with mutes": ("con sord.", {}, "technique:mute_on"),
    "put on mute": ("con sord.", {}, "technique:mute_on"),
    "mute on": ("con sord.", {}, "technique:mute_on"),
    "с сурдинои": ("con sord.", {}, "technique:mute_on"),
    "с сурдинами": ("con sord.", {}, "technique:mute_on"),
    "сурдина": ("con sord.", {}, "technique:mute_on"),
    "сурдины": ("con sord.", {}, "technique:mute_on"),
    "засурдинено": ("con sord.", {}, "technique:mute_on"),

    # Senza sordino (mute off)
    "senza sord": ("senza sord.", {}, "technique:mute_off"),
    "senza sord.": ("senza sord.", {}, "technique:mute_off"),
    "senza sordino": ("senza sord.", {}, "technique:mute_off"),
    "senza sordini": ("senza sord.", {}, "technique:mute_off"),
    "via sord": ("senza sord.", {}, "technique:mute_off"),
    "via sord.": ("senza sord.", {}, "technique:mute_off"),
    "via i sordini": ("senza sord.", {}, "technique:mute_off"),
    "via la sordina": ("senza sord.", {}, "technique:mute_off"),
    "s.s": ("senza sord.", {}, "technique:mute_off"),
    "s.s.": ("senza sord.", {}, "technique:mute_off"),
    "ohne dampfer": ("senza sord.", {}, "technique:mute_off"),
    "dampfer ab": ("senza sord.", {}, "technique:mute_off"),
    "dampfer weg": ("senza sord.", {}, "technique:mute_off"),
    "dampfer abnehmen": ("senza sord.", {}, "technique:mute_off"),
    "sans sourdine": ("senza sord.", {}, "technique:mute_off"),
    "sans sourdines": ("senza sord.", {}, "technique:mute_off"),
    "otez la sourdine": ("senza sord.", {}, "technique:mute_off"),
    "otez les sourdines": ("senza sord.", {}, "technique:mute_off"),
    "enlevez la sourdine": ("senza sord.", {}, "technique:mute_off"),
    "enlevez les sourdines": ("senza sord.", {}, "technique:mute_off"),
    "without mute": ("senza sord.", {}, "technique:mute_off"),
    "without mutes": ("senza sord.", {}, "technique:mute_off"),
    "remove mute": ("senza sord.", {}, "technique:mute_off"),
    "remove mutes": ("senza sord.", {}, "technique:mute_off"),
    "take off mute": ("senza sord.", {}, "technique:mute_off"),
    "mute off": ("senza sord.", {}, "technique:mute_off"),
    "unmuted": ("senza sord.", {}, "technique:mute_off"),
    "без сурдины": ("senza sord.", {}, "technique:mute_off"),
    "без сурдин": ("senza sord.", {}, "technique:mute_off"),
    "снять сурдину": ("senza sord.", {}, "technique:mute_off"),
    "снять сурдины": ("senza sord.", {}, "technique:mute_off"),

    # Sul ponticello
    "sul pont": ("sul pont.", {}, "technique:bow_pos"),
    "sul pont.": ("sul pont.", {}, "technique:bow_pos"),
    "sul ponticello": ("sul pont.", {}, "technique:bow_pos"),
    "al ponticello": ("sul pont.", {}, "technique:bow_pos"),
    "s.p": ("sul pont.", {}, "technique:bow_pos"),
    "s.p.": ("sul pont.", {}, "technique:bow_pos"),
    "am steg": ("sul pont.", {}, "technique:bow_pos"),
    "nahe am steg": ("sul pont.", {}, "technique:bow_pos"),
    "sur le chevalet": ("sul pont.", {}, "technique:bow_pos"),
    "pres du chevalet": ("sul pont.", {}, "technique:bow_pos"),
    "on the bridge": ("sul pont.", {}, "technique:bow_pos"),
    "near the bridge": ("sul pont.", {}, "technique:bow_pos"),
    "у подставки": ("sul pont.", {}, "technique:bow_pos"),
    "около подставки": ("sul pont.", {}, "technique:bow_pos"),

    # Sul tasto / flautando
    "sul tasto": ("sul tasto", {}, "technique:bow_pos"),
    "sulla tastiera": ("sul tasto", {}, "technique:bow_pos"),
    "flautato": ("sul tasto", {}, "technique:bow_pos"),
    "poco flautato": ("sul tasto", {}, "technique:bow_pos"),
    "flautando": ("sul tasto", {}, "technique:bow_pos"),
    "am griffbrett": ("sul tasto", {}, "technique:bow_pos"),
    "uber dem griffbrett": ("sul tasto", {}, "technique:bow_pos"),
    "auf dem griffbrett": ("sul tasto", {}, "technique:bow_pos"),
    "sur la touche": ("sul tasto", {}, "technique:bow_pos"),
    "pres de la touche": ("sul tasto", {}, "technique:bow_pos"),
    "over the fingerboard": ("sul tasto", {}, "technique:bow_pos"),
    "on the fingerboard": ("sul tasto", {}, "technique:bow_pos"),
    "у грифа": ("sul tasto", {}, "technique:bow_pos"),
    "на грифе": ("sul tasto", {}, "technique:bow_pos"),
    "над грифом": ("sul tasto", {}, "technique:bow_pos"),

    # Col legno
    "col legno": ("col legno", {}, "technique:bow_style"),
    "col legno battuto": ("col legno", {}, "technique:bow_style"),
    "col legno tratto": ("col legno", {}, "technique:bow_style"),
    "mit dem holz": ("col legno", {}, "technique:bow_style"),
    "mit dem bogenholz": ("col legno", {}, "technique:bow_style"),
    "avec le bois": ("col legno", {}, "technique:bow_style"),
    "du bois": ("col legno", {}, "technique:bow_style"),
    "with the wood": ("col legno", {}, "technique:bow_style"),
    "wood of the bow": ("col legno", {}, "technique:bow_style"),
    "древком": ("col legno", {}, "technique:bow_style"),
    "древком смычка": ("col legno", {}, "technique:bow_style"),

    # Normal / ordinario
    "ord": ("ord.", {}, "technique:normal"),
    "ord.": ("ord.", {}, "technique:normal"),
    "ordinario": ("ord.", {}, "technique:normal"),
    "modo ordinario": ("ord.", {}, "technique:normal"),
    "naturale": ("ord.", {}, "technique:normal"),
    "nat": ("ord.", {}, "technique:normal"),
    "nat.": ("ord.", {}, "technique:normal"),
    "gewohnlich": ("ord.", {}, "technique:normal"),
    "normal": ("ord.", {}, "technique:normal"),
    "naturel": ("ord.", {}, "technique:normal"),
    "ordinaire": ("ord.", {}, "technique:normal"),
    "ordinary": ("ord.", {}, "technique:normal"),
    "natural": ("ord.", {}, "technique:normal"),
    "обыкновенно": ("ord.", {}, "technique:normal"),
    "обычно": ("ord.", {}, "technique:normal"),

    # Brass stopped / open
    "stopped": ("stopped", {}, "technique:brass"),
    "gestopft": ("stopped", {}, "technique:brass"),
    "bouche": ("stopped", {}, "technique:brass"),
    "bouches": ("stopped", {}, "technique:brass"),
    "закрыто": ("stopped", {}, "technique:brass"),
    "open": ("open", {}, "technique:brass"),
    "offen": ("open", {}, "technique:brass"),
    "ouvert": ("open", {}, "technique:brass"),
    "ouverts": ("open", {}, "technique:brass"),
    "открыто": ("open", {}, "technique:brass"),

    # Flutter-tongue
    "frull": ("flutter-tongue", {}, "technique:wind"),
    "frull.": ("flutter-tongue", {}, "technique:wind"),
    "frullato": ("flutter-tongue", {}, "technique:wind"),
    "flatterzunge": ("flutter-tongue", {}, "technique:wind"),
    "flz": ("flutter-tongue", {}, "technique:wind"),
    "flz.": ("flutter-tongue", {}, "technique:wind"),
    "flutter-tongue": ("flutter-tongue", {}, "technique:wind"),
    "flutter tongue": ("flutter-tongue", {}, "technique:wind"),
    "flutter": ("flutter-tongue", {}, "technique:wind"),
    "фруллато": ("flutter-tongue", {}, "technique:wind"),

    # Marcato
    "marc": ("marc.", {}, "technique:marcato"),
    "marc.": ("marc.", {}, "technique:marcato"),
    "poco marc": ("marc.", {}, "technique:marcato"),
    "poco marc.": ("marc.", {}, "technique:marcato"),
    "marcato": ("marcato", {}, "technique:marcato"),
    "marcatissimo": ("marcatissimo", {}, "technique:marcato"),
    "markiert": ("marcato", {}, "technique:marcato"),
    "betont": ("marcato", {}, "technique:marcato"),
    "sehr betont": ("marcato", {}, "technique:marcato"),
    "stark betont": ("marcato", {}, "technique:marcato"),
    "marque": ("marcato", {}, "technique:marcato"),
    "bien marque": ("marcato", {}, "technique:marcato"),
    "tres marque": ("marcato", {}, "technique:marcato"),
    "marked": ("marcato", {}, "technique:marcato"),
    "accented": ("marcato", {}, "technique:marcato"),
    "heavily accented": ("marcato", {}, "technique:marcato"),
    "подчеркнуто": ("marcato", {}, "technique:marcato"),
    "маркато": ("marcato", {}, "technique:marcato"),

    # Non-vibrato / vibrato
    "senza vib": ("senza vib.", {}, "technique:vibrato"),
    "senza vib.": ("senza vib.", {}, "technique:vibrato"),
    "senza vibrato": ("senza vib.", {}, "technique:vibrato"),
    "non vib": ("senza vib.", {}, "technique:vibrato"),
    "non vib.": ("senza vib.", {}, "technique:vibrato"),
    "non vibrato": ("senza vib.", {}, "technique:vibrato"),
    "ohne vibrato": ("senza vib.", {}, "technique:vibrato"),
    "sans vibrato": ("senza vib.", {}, "technique:vibrato"),
    "no vibrato": ("senza vib.", {}, "technique:vibrato"),
    "без вибрато": ("senza vib.", {}, "technique:vibrato"),
    "molto vib": ("molto vib.", {}, "technique:vibrato"),
    "molto vib.": ("molto vib.", {}, "technique:vibrato"),
    "molto vibrato": ("molto vib.", {}, "technique:vibrato"),
}

# Crescendo / Diminuendo exact + stem patterns across IT/DE/FR/EN/RU
_CRESC_DIM_EXACT: dict[str, tuple[str, str]] = {
    "cresc": ("cresc.", "dynamic_ramp:cresc"),
    "cresc.": ("cresc.", "dynamic_ramp:cresc"),
    "crescendo": ("cresc.", "dynamic_ramp:cresc"),
    "poco cresc": ("poco cresc.", "dynamic_ramp:cresc"),
    "poco cresc.": ("poco cresc.", "dynamic_ramp:cresc"),
    "poco crescendo": ("poco cresc.", "dynamic_ramp:cresc"),
    "cresc molto": ("cresc. molto", "dynamic_ramp:cresc"),
    "cresc. molto": ("cresc. molto", "dynamic_ramp:cresc"),
    "molto cresc": ("cresc. molto", "dynamic_ramp:cresc"),
    "molto cresc.": ("cresc. molto", "dynamic_ramp:cresc"),
    "poco a poco cresc": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "poco a poco cresc.": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "crescendo poco a poco": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "un pochettino cresc": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "un pochettino cresc.": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "cresc. un pochett. al": ("poco cresc.", "dynamic_ramp:cresc"),
    "allmahlich starker": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "allmahlich lauter": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "nach und nach lauter": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "wachsend": ("cresc.", "dynamic_ramp:cresc"),
    "anschwellend": ("cresc.", "dynamic_ramp:cresc"),
    "starker": ("cresc.", "dynamic_ramp:cresc"),
    "en augmentant": ("cresc.", "dynamic_ramp:cresc"),
    "en croissant": ("cresc.", "dynamic_ramp:cresc"),
    "de plus en plus fort": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "peu a peu plus fort": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "getting louder": ("cresc.", "dynamic_ramp:cresc"),
    "gradually louder": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "growing louder": ("cresc.", "dynamic_ramp:cresc"),
    "swelling": ("cresc.", "dynamic_ramp:cresc"),
    "усиливая": ("cresc.", "dynamic_ramp:cresc"),
    "громче": ("cresc.", "dynamic_ramp:cresc"),
    "постепенно усиливая": ("poco a poco cresc.", "dynamic_ramp:cresc"),
    "крещендо": ("cresc.", "dynamic_ramp:cresc"),

    "dim": ("dim.", "dynamic_ramp:dim"),
    "dim.": ("dim.", "dynamic_ramp:dim"),
    "dimin": ("dim.", "dynamic_ramp:dim"),
    "dimin.": ("dim.", "dynamic_ramp:dim"),
    "diminuendo": ("dim.", "dynamic_ramp:dim"),
    "decresc": ("dim.", "dynamic_ramp:dim"),
    "decresc.": ("dim.", "dynamic_ramp:dim"),
    "decrescendo": ("dim.", "dynamic_ramp:dim"),
    "poco dim": ("poco dim.", "dynamic_ramp:dim"),
    "poco dim.": ("poco dim.", "dynamic_ramp:dim"),
    "dim molto": ("dim. molto", "dynamic_ramp:dim"),
    "dim. molto": ("dim. molto", "dynamic_ramp:dim"),
    "dim. molto al": ("dim. molto", "dynamic_ramp:dim"),
    "molto dim": ("dim. molto", "dynamic_ramp:dim"),
    "molto dim.": ("dim. molto", "dynamic_ramp:dim"),
    "morendo": ("morendo", "dynamic_ramp:dim"),
    "smorzando": ("dim.", "dynamic_ramp:dim"),
    "smorz": ("dim.", "dynamic_ramp:dim"),
    "smorz.": ("dim.", "dynamic_ramp:dim"),
    "perdendosi": ("morendo", "dynamic_ramp:dim"),
    "calando": ("dim.", "dynamic_ramp:dim"),
    "allmahlich schwacher": ("poco a poco dim.", "dynamic_ramp:dim"),
    "allmahlich leiser": ("poco a poco dim.", "dynamic_ramp:dim"),
    "nach und nach leiser": ("poco a poco dim.", "dynamic_ramp:dim"),
    "abnehmend": ("dim.", "dynamic_ramp:dim"),
    "verhallend": ("morendo", "dynamic_ramp:dim"),
    "verklingend": ("morendo", "dynamic_ramp:dim"),
    "sterbend": ("morendo", "dynamic_ramp:dim"),
    "en diminuant": ("dim.", "dynamic_ramp:dim"),
    "en s'affaiblissant": ("dim.", "dynamic_ramp:dim"),
    "en mourant": ("morendo", "dynamic_ramp:dim"),
    "en s'eteignant": ("morendo", "dynamic_ramp:dim"),
    "en se perdant": ("morendo", "dynamic_ramp:dim"),
    "plus doux": ("dim.", "dynamic_ramp:dim"),
    "getting softer": ("dim.", "dynamic_ramp:dim"),
    "gradually softer": ("poco a poco dim.", "dynamic_ramp:dim"),
    "fading": ("dim.", "dynamic_ramp:dim"),
    "fading away": ("morendo", "dynamic_ramp:dim"),
    "dying away": ("morendo", "dynamic_ramp:dim"),
    "затихая": ("dim.", "dynamic_ramp:dim"),
    "тише": ("dim.", "dynamic_ramp:dim"),
    "постепенно затихая": ("poco a poco dim.", "dynamic_ramp:dim"),
    "замирая": ("morendo", "dynamic_ramp:dim"),
    "диминуэндо": ("dim.", "dynamic_ramp:dim"),
}

# Pure word-form dynamics across IT/DE/FR/EN/RU -> (dyn_val, optional_prefix, sound_level)
_WORD_DYNAMICS_EXACT: dict[str, tuple[str, str | None, int]] = {
    "pianississimo": ("ppp", None, 26),
    "pianissimo": ("pp", None, 36),
    "sehr leise": ("pp", None, 36),
    "tres doux": ("pp", None, 36),
    "tres faible": ("pp", None, 36),
    "very soft": ("pp", None, 36),
    "very quiet": ("pp", None, 36),
    "очень тихо": ("pp", None, 36),
    "piano": ("p", None, 49),
    "leise": ("p", None, 49),
    "soft": ("p", None, 49),
    "softly": ("p", None, 49),
    "тихо": ("p", None, 49),
    "mezzo piano": ("mp", None, 64),
    "halbleise": ("mp", None, 64),
    "moderately soft": ("mp", None, 64),
    "mezzo forte": ("mf", None, 80),
    "halblaut": ("mf", None, 80),
    "moderately loud": ("mf", None, 80),
    "forte": ("f", None, 96),
    "poco forte": ("f", "poco", 88),
    "laut": ("f", None, 96),
    "stark": ("f", None, 96),
    "loud": ("f", None, 96),
    "loudly": ("f", None, 96),
    "громко": ("f", None, 96),
    "fortissimo": ("ff", None, 112),
    "sehr laut": ("ff", None, 112),
    "sehr stark": ("ff", None, 112),
    "tres fort": ("ff", None, 112),
    "very loud": ("ff", None, 112),
    "очень громко": ("ff", None, 112),
    "fortississimo": ("fff", None, 124),
    # Extended accent dynamics
    "ffz": ("ffz", None, 116),
    "fffz": ("fffz", None, 126),
    "rffz": ("rffz", None, 114),
    "sfffz": ("sfffz", None, 126),
    "sff": ("sff", None, 114),
    "sffz": ("sffz", None, 120),
    "sfz": ("sfz", None, 112),
    "rfz": ("rfz", None, 106),
    "sf": ("sf", None, 104),
    "fz": ("fz", None, 104),
    "fp": ("fp", None, 96),
}

# Build fuzzy lookup dictionary ONLY for entries with len >= 5 (protects short tokens like dim/div/p/f/mf/mp)
_FUZZY_POOL: dict[str, tuple[str, str]] = {}
for _k in _TECHNIQUE_EXACT:
    if len(_k) >= 5:
        _FUZZY_POOL[_k] = ("technique", _k)
for _k in _CRESC_DIM_EXACT:
    if len(_k) >= 5:
        _FUZZY_POOL[_k] = ("cresc_dim", _k)
for _k in _WORD_DYNAMICS_EXACT:
    if len(_k) >= 5:
        _FUZZY_POOL[_k] = ("word_dyn", _k)

# Compound modifier + dynamic token pattern: e.g. 'poco f', 'meno f', 'più ff', 'sempre pp', 'poco a poco meno piano'
_COMPOUND_DYN_RE = re.compile(
    r"^(?P<mod>(?:poco\s+a\s+poco\s+meno|un\s+poco\s+pi[uù]|poco\s+meno|molto\s+meno|molto\s+pi[uù]|poco|meno|pi[uù]|sempre|molto|subito|sub\.?|ma))\s+"
    r"(?P<dyn>ppp|pp|p|mp|mf|f|ff|fff|ffz|fffz|rffz|sfz|sffz|fp|piano|forte|pianissimo|fortissimo)$",
    re.I,
)

# Parenthesized single dynamic like '(mf)', '(p)', '(f)'
_PAREN_DYN_RE = re.compile(
    r"^\(\s*(ppp|pp|p|mp|mf|f|ff|fff|sfz|fp)\s*\)$",
    re.I,
)

# Leading seat / voice cue prefix to peel off before technique matching (e.g. 'I. marc.', '1. con sord.')
_SEAT_PREFIX_RE = re.compile(
    r"^(?P<seat>(?:I{1,3}V?|IV|[1-4])\.|a\s*[234]\.?|à\s*[234]\.?|div\.|unis\.|Solo\.?)\s+(?P<rest>.+)$",
    re.I,
)

# Trailing seat / division suffix to peel off (e.g. 'pizz. div.', 'arco div.')
_SEAT_SUFFIX_RE = re.compile(
    r"^(?P<head>.+?)\s+(?P<seat>div\.|unis\.|a\s*[234]\.?|à\s*[234]\.?|Solo\.?)$",
    re.I,
)

# Conjunction splitter for compound playable clauses (e.g. 'poco f e marcato', 'marc. ma piano', 'muted and soft')
_CONJ_SPLIT_RE = re.compile(
    r"\s+(?:e|ma|ed|und|et|and|и)\s+",
    re.I,
)


def _adjust_dynamic_sound_level(base_dyn: str, mod: str | None) -> int:
    lvl = DYNAMICS_SOUND_LEVEL.get(base_dyn.lower(), 80)
    if not mod:
        return lvl
    ml = _norm_alpha(mod)
    if "meno" in ml:
        # 'meno piano' = slightly louder than p; 'meno f' = slightly softer than f
        if base_dyn.lower() in ("p", "pp", "ppp"):
            return min(136, lvl + 12)
        return max(16, lvl - 12)
    if "piu" in ml:
        if base_dyn.lower() in ("p", "pp", "ppp"):
            return max(16, lvl - 8)
        return min(136, lvl + 10)
    if "poco" in ml:
        if base_dyn.lower() in ("f", "ff", "fff"):
            return max(16, lvl - 8)
        if base_dyn.lower() in ("p", "pp"):
            return min(136, lvl + 6)
    return lvl


# ---------------------------------------------------------------------------
# 5-Language Tempo Detection & Translation (IT / DE / FR / EN / RU)
# ---------------------------------------------------------------------------
def _infer_5lang_tempo(
    txt: str,
    active_ts: str | None = None,
    tempo_state: TempoState | None = None,
) -> tuple[str | None, int | None, bool, str | None]:
    """Classify a 5-language tempo marking.

    Returns (canonical_display_text_or_None_to_keep, quarter_bpm, is_primary_bold, category_or_None).
    If category is None, `txt` is NOT a tempo marking.
    """
    raw = (txt or "").strip()
    if not raw:
        return None, None, False, None
    clean = _norm_alpha(raw)
    if not clean:
        return None, None, False, None

    # Protect dynamic-only strings ('poco a poco meno piano', 'meno f', 'poco forte')
    if re.search(r"\b(?:piano|pianissimo|forte|fortissimo|pp|ppp|mp|mf|ff|fff|f|p)\b", clean) and not re.search(
        r"\b(?:tempo|allegro|allegretto|andante|andantino|adagio|largo|lento|grave|presto|prestissimo|vivace|moderato|largamente|allargando|stringendo|accelerando|accel|ritardando|rallentando|mosso|rasch|langsam|schnell|lebhaft|massig|bewegt|ruhig|vite|lent|vif|anime|cedez|retenu|slow|fast|lively|broadly|медленно|быстро|умеренно|живо|подвижно|замедляя|ускоряя|сдержанно)\b",
        clean,
    ):
        return None, None, False, None

    is_triple_fast = str(active_ts or "").strip() in ("3/4", "3/8")
    cur_bpm = tempo_state.current_bpm if tempo_state is not None else None

    # 1. Return to Tempo I / Original Tempo (IT / DE / FR / EN / RU)
    if re.search(
        r"^(?:tempo\s*(?:i|1|primo)|wieder\s+im\s+hauptzeitmass|im\s+hauptzeitmass|premier\s+mouvement|1er\s+mouvement|original\s+tempo|first\s+tempo|первоначальныи\s+темп|в\s+первоначальном\s+темпе)$",
        clean,
    ):
        bpm = tempo_state.return_tempo_primo() if tempo_state is not None else None
        keep_txt = raw if re.match(r"^tempo\s*(?:i|1|primo)", clean) else "Tempo I"
        return keep_txt, bpm, True, "tempo:return_first"

    # 2. Return to a tempo (IT / DE / FR / EN / RU)
    if re.search(
        r"^(?:a\s+tempo|im\s+zeitmass|im\s+vorigen\s+zeitmass|au\s+mouvement|mouvement|in\s+time|в\s+темпе|в\s+прежнем\s+темпе)$",
        clean,
    ):
        bpm = tempo_state.return_a_tempo() if tempo_state is not None else None
        keep_txt = raw if clean == "a tempo" else "a tempo"
        return keep_txt, bpm, True, "tempo:a_tempo"

    # 3. Primary tempo headings (IT kept verbatim; DE/FR/EN/RU translated to canonical Italian when replacing)
    # Tuple: (regex, bpm, italian_replacement_or_None_if_already_italian)
    primary_rules: list[tuple[str, int, str | None]] = [
        # Italian (keep authentic wording)
        (r"\b(?:piu)\s+presto\b|\bprestissimo\b", 264 if is_triple_fast else 208, None),
        (r"\bpresto\b", 232 if is_triple_fast else 184, None),
        (r"\b(?:vivace\s+molto|molto\s+vivace|vivacissimo)\b", 204 if is_triple_fast else 168, None),
        (r"\bvivace\b", 168 if is_triple_fast else 152, None),
        (r"\ballegro\s+moderato\b", 156 if ("stretto" in clean or is_triple_fast) else 116, None),
        (r"\ballegro\s+(?:molto|assai|vivace|con\s+fuoco|con\s+brio)\b", 152, None),
        (r"\ballegro\b", 132, None),
        (r"\ballegretto\b", 108, None),
        (r"\b(?:tempo\s+)?molto\s+moderato\b", 78 if str(active_ts or "").strip() == "12/8" else 84, None),
        (r"\bmoderato\b(?!\s+al\b)", 96, None),
        (r"\bandantino\b", 84, None),
        (r"\bandante\b", 76, None),
        (r"\blargamente\b", 60, None),
        (r"\badagio\b", 58, None),
        (r"\blento\b", 54, None),
        (r"\b(?:largo|grave)\b", 48, None),

        # German -> Italian
        (r"\b(?:sehr\s+rasch|sehr\s+schnell|ausserst\s+rasch)\b", 156, "Allegro molto"),
        (r"\b(?:rasch|schnell|lebhaft|feurig)\b", 132, "Allegro"),
        (r"\b(?:massig\s+bewegt|etwas\s+bewegt)\b", 104, "Allegretto"),
        (r"\b(?:massig|gemachlich)\b", 96, "Moderato"),
        (r"\b(?:gehend|bewegt)\b", 82, "Andante"),
        (r"\b(?:sehr\s+langsam|ausserst\s+langsam)\b", 48, "Largo"),
        (r"\b(?:langsam|ruhig|getragen)\b", 58, "Adagio"),

        # French -> Italian (do not hijack relative 'plus animé / plus vite / plus lent' handled below)
        (r"\b(?:tres\s+vif|tres\s+vite)\b", 164, "Vivace"),
        (r"(?<!plus\s)\b(?:vif|anime|vite)\b", 132, "Allegro"),
        (r"\b(?:modere|moderement)\b", 96, "Moderato"),
        (r"\b(?:tres\s+lent)\b", 48, "Largo"),
        (r"(?<!plus\s)\b(?:lent|lentement)\b", 54, "Lento"),

        # English -> Italian
        (r"^(?:very\s+fast|as\s+fast\s+as\s+possible)$", 184, "Presto"),
        (r"^(?:fast|quick|quickly|lively|brisk|briskly)$", 136, "Allegro"),
        (r"^(?:moderately\s+fast|fairly\s+fast)$", 116, "Allegro moderato"),
        (r"^(?:moderately|moderate)$", 96, "Moderato"),
        (r"^(?:walking\s+pace|leisurely)$", 76, "Andante"),
        (r"^(?:broadly|broad)$", 60, "Largamente"),
        (r"^(?:very\s+slow|very\s+slowly)$", 48, "Largo"),
        (r"^(?:slow|slowly)$", 58, "Adagio"),

        # Russian -> Italian
        (r"^(?:очень\s+быстро|очень\s+скоро)$", 184, "Presto"),
        (r"^(?:быстро|скоро|живо)$", 136, "Allegro"),
        (r"^(?:оживленно|подвижно)$", 116, "Allegretto"),
        (r"^(?:умеренно|спокоино)$", 96, "Moderato"),
        (r"^(?:не\s+спеша|неторопливо)$", 76, "Andante"),
        (r"^(?:широко)$", 60, "Largamente"),
        (r"^(?:очень\s+медленно)$", 48, "Largo"),
        (r"^(?:медленно|протяжно)$", 58, "Adagio"),
    ]
    for pat, bpm, it_rep in primary_rules:
        if re.search(pat, clean):
            if tempo_state is not None:
                tempo_state.set_steady(bpm)
            return (it_rep if it_rep is not None else raw), bpm, True, "tempo:primary"

    # 4. Gradual / relative tempo changes -> standard Italian short term for Sibelius interpolation
    # Slower / broadening
    if re.search(
        r"\b(?:ritardando|ritard|rit|rallentando|rall|ritenuto|riten|slargando)\b"
        r"|\b(?:zuruckhaltend|nachlassend|langsamer\s+werdend|etwas\s+langsamer|langsamer)\b"
        r"|\b(?:cedez|en\s+retenant|un\s+peu\s+retenu|retenu|ralentir|ralentissez|plus\s+lent)\b"
        r"|\b(?:gradually\s+slower|slowing\s+down|holding\s+back|slower)\b"
        r"|\b(?:замедляя|сдержанно|сдерживая|медленнее)\b",
        clean,
    ):
        bpm = max(40, int(round((cur_bpm or 88) * 0.85)))
        if tempo_state is not None:
            tempo_state.set_transient(bpm)
        if re.search(r"\b(?:rall|rallentando)\b", clean):
            out_txt = "rall."
        else:
            out_txt = "rit."
        return out_txt, bpm, False, "tempo:rit"

    if re.search(
        r"\b(?:allargando|allarg)\b|\b(?:verbreiternd|breiter)\b|\b(?:en\s+elargissant)\b|\b(?:broadening)\b|\b(?:шире|расширяя)\b",
        clean,
    ):
        bpm = max(44, int(round((cur_bpm or 78) * 0.87)))
        if tempo_state is not None:
            tempo_state.set_transient(bpm)
        out_txt = raw if "allarg" in clean else "allarg."
        return out_txt, bpm, False, "tempo:allarg"

    # Faster / pressing forward
    if re.search(
        r"\b(?:accelerando|accel|stringendo|string|affrettando|piu\s+mosso)\b"
        r"|\b(?:drangend|vorwarts|schneller\s+werdend|etwas\s+bewegter|bewegter|schneller)\b"
        r"|\b(?:en\s+pressant|pressez|en\s+animant|animez|plus\s+vite|plus\s+anime)\b"
        r"|\b(?:gradually\s+faster|speeding\s+up|pressing\s+forward|moving\s+forward|faster)\b"
        r"|\b(?:ускоряя|быстрее|подвижнее|оживляя)\b",
        clean,
    ):
        bpm = min(280, int(round((cur_bpm or 100) * 1.15)))
        if tempo_state is not None:
            tempo_state.set_transient(bpm)
        if re.search(r"\b(?:stringendo|string)\b", clean):
            out_txt = "stringendo"
        elif re.search(r"\bpiu\s+mosso\b", clean):
            out_txt = "più mosso"
        else:
            out_txt = "accel."
        return out_txt, bpm, False, "tempo:accel"

    if re.search(r"\bmeno\s+mosso\b", clean):
        bpm = max(44, int(round((cur_bpm or 92) * 0.85)))
        if tempo_state is not None:
            tempo_state.set_steady(bpm)
        return "meno mosso", bpm, False, "tempo:meno_mosso"

    # Sibelius-style transitional tempo connectors ('poco a poco meno' / 'moderato al')
    if clean == "poco a poco meno":
        bpm = max(44, int(round((cur_bpm or 60) * 1.20))) if (cur_bpm and cur_bpm <= 65) else 72
        if tempo_state is not None:
            tempo_state.set_transient(bpm)
        return raw, bpm, False, "tempo:transition"
    if re.search(r"\bmoderato\s+al\b", clean):
        bpm = 88
        if tempo_state is not None:
            tempo_state.set_transient(bpm)
        return raw, bpm, False, "tempo:transition"

    return None, None, False, None


def _fuzzy_lookup(clean: str) -> tuple[str, str] | None:
    """Guarded fuzzy match ONLY for tokens >= 5 chars (ratio >= 0.85). Never touches short words."""
    if len(clean) < 5 or clean in _PROTECTED_PLAIN_WORDS:
        return None
    best_key: str | None = None
    best_kind: str | None = None
    best_ratio = 0.0
    for cand, (kind, key) in _FUZZY_POOL.items():
        if abs(len(cand) - len(clean)) > 2:
            continue
        r = difflib.SequenceMatcher(None, clean, cand).ratio()
        if r >= 0.85 and r > best_ratio:
            best_ratio = r
            best_key = key
            best_kind = kind
    if best_key is not None and best_kind is not None:
        return best_kind, best_key
    return None


def _match_single_fragment(
    frag: str,
    base_dir: dict[str, Any],
    *,
    active_ts: str | None,
    tempo_state: TempoState | None,
    force_emit_on_match: bool = False,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Try to convert one atomic text fragment into a playable direction dict.

    Returns (new_dir_or_None_if_unchanged, category, match_mode).
    """
    raw = frag.strip()
    if not raw:
        return None, None, None
    clean = _norm_alpha(raw)
    if not clean:
        return None, None, None

    # Never alter protected plain-text words (div., a 2, I., dolce, espress., etc.)
    if clean in _PROTECTED_PLAIN_WORDS:
        return None, None, None

    staff_prop = {"staff": base_dir["staff"]} if base_dir.get("staff") is not None else {}

    # 1. Metric modulation: '(♩. = 𝅗𝅥.)' -> standard <metronome> beat-unit equivalence
    m_mm = _METRIC_MOD_RE.match(raw)
    if m_mm:
        l_sym, l_dot, r_sym, r_dot = m_mm.group(2), bool(m_mm.group(3)), m_mm.group(4), bool(m_mm.group(5))
        l_unit, l_q = _NOTE_SYM_TO_UNIT[l_sym]
        r_unit, r_q = _NOTE_SYM_TO_UNIT[r_sym]
        l_eff = l_q * (Fraction(3, 2) if l_dot else Fraction(1, 1))
        r_eff = r_q * (Fraction(3, 2) if r_dot else Fraction(1, 1))
        new_bpm: int | None = None
        if tempo_state is not None and tempo_state.current_bpm:
            cand_bpm = int(round(float(tempo_state.current_bpm * r_eff / l_eff)))
            if 30 <= cand_bpm <= 320:
                new_bpm = cand_bpm
                tempo_state.set_steady(cand_bpm)
        met_dir: dict[str, Any] = {
            "type": "metronome",
            "beat_unit": l_unit,
            "beat_unit_dot": l_dot,
            "beat_unit_2": r_unit,
            "beat_unit_dot_2": r_dot,
            "parentheses": bool(m_mm.group(1) or m_mm.group(6)),
            "placement": "above",
            **staff_prop,
        }
        if new_bpm is not None:
            met_dir["tempo_bpm"] = new_bpm
        return met_dir, "tempo:metric_modulation", "exact"

    # 2. Parenthesized single dynamic: '(mf)' -> <dynamics><mf/></dynamics> + <sound dynamics>
    m_pd = _PAREN_DYN_RE.match(raw)
    if m_pd:
        dv = m_pd.group(1).lower()
        return (
            {
                "type": "dynamics",
                "val": dv,
                "sound_dynamics": DYNAMICS_SOUND_LEVEL.get(dv, 80),
                "placement": "below",
                **staff_prop,
            },
            "dynamics:paren",
            "exact",
        )

    # 3. Pure word / extended dynamic: 'ffz', 'fffz', 'rffz', 'pianissimo', 'poco forte', 'sehr leise', ...
    if clean in _WORD_DYNAMICS_EXACT:
        dv, pref, snd_lvl = _WORD_DYNAMICS_EXACT[clean]
        out: dict[str, Any] = {
            "type": "dynamics",
            "val": dv,
            "sound_dynamics": snd_lvl,
            "placement": "below",
            **staff_prop,
        }
        if pref:
            out["prefix"] = pref
        return out, "dynamics:word", "exact"

    # 4. Compound modifier + dynamic: 'poco f', 'meno f', 'più f', 'poco ff', 'sempre pp', 'poco a poco meno piano'
    m_cd = _COMPOUND_DYN_RE.match(clean)
    if m_cd:
        mod_raw = m_cd.group("mod").strip()
        dyn_raw = m_cd.group("dyn").strip().lower()
        dyn_map = {"piano": "p", "forte": "f", "pianissimo": "pp", "fortissimo": "ff"}
        dv = dyn_map.get(dyn_raw, dyn_raw)
        snd_lvl = _adjust_dynamic_sound_level(dv, mod_raw)
        # Preserve original accent on 'più' for display cleanliness
        disp_mod = mod_raw.replace("piu", "più")
        return (
            {
                "type": "dynamics",
                "val": dv,
                "prefix": disp_mod,
                "sound_dynamics": snd_lvl,
                "placement": "below",
                **staff_prop,
            },
            "dynamics:compound",
            "stem",
        )

    # 5. Playing techniques (IT/DE/FR/EN/RU -> canonical Italian)
    if clean in _TECHNIQUE_EXACT:
        canon_txt, extra, cat = _TECHNIQUE_EXACT[clean]
        # Only log/replace if text changed, if we inject <sound pizzicato>, or if split out of a mixed phrase
        changed = force_emit_on_match or (raw != canon_txt) or bool(extra)
        if not changed:
            return None, None, None
        return (
            {
                "type": "words",
                "text": canon_txt,
                "placement": "above" if cat.startswith(("technique:pizz", "technique:arco", "technique:mute", "technique:bow", "technique:brass", "technique:normal", "technique:wind")) else str(base_dir.get("placement") or "below"),
                **extra,
                **staff_prop,
            },
            cat,
            "exact",
        )

    # 6. Exact crescendo / diminuendo text spans across 5 languages
    if clean in _CRESC_DIM_EXACT:
        canon_txt, cat = _CRESC_DIM_EXACT[clean]
        if (not force_emit_on_match) and raw == canon_txt:
            return None, None, None
        return (
            {
                "type": "words",
                "text": canon_txt,
                "italic": True,
                "placement": str(base_dir.get("placement") or "below"),
                **staff_prop,
            },
            cat,
            "exact",
        )

    # 7. Stem / regex patterns for long Italian/DE/FR/EN/RU cresc/dim phrases & inflected Russian/German mutes
    if re.search(r"\b(?:cresc|crescendo)\b", clean) and not re.search(r"\b(?:decresc|non|senza)\b", clean):
        canon_txt = "poco a poco cresc." if ("poco a poco" in clean or "pochett" in clean or "comminciando" in clean or "cominciando" in clean) else (
            "cresc. molto" if "molto" in clean else ("poco cresc." if "poco" in clean else "cresc.")
        )
        if raw != canon_txt:
            return (
                {"type": "words", "text": canon_txt, "italic": True, "placement": str(base_dir.get("placement") or "below"), **staff_prop},
                "dynamic_ramp:cresc",
                "stem",
            )
        return None, None, None

    if re.search(r"\b(?:dim|dimin|diminuendo|decresc|decrescendo)\b", clean):
        canon_txt = "dim. molto" if "molto" in clean else ("poco dim." if "poco" in clean else "dim.")
        if raw != canon_txt:
            return (
                {"type": "words", "text": canon_txt, "italic": True, "placement": str(base_dir.get("placement") or "below"), **staff_prop},
                "dynamic_ramp:dim",
                "stem",
            )
        return None, None, None

    # Russian inflected mute stems
    if re.search(r"(?:без\s+сурдин|снять\s+сурдин)", clean):
        return ({"type": "words", "text": "senza sord.", "placement": "above", **staff_prop}, "technique:mute_off", "stem")
    if re.search(r"(?:с\s+сурдин|сурдин[аыуо])", clean):
        return ({"type": "words", "text": "con sord.", "placement": "above", **staff_prop}, "technique:mute_on", "stem")

    # 8. 5-language Tempo headings, gradual tempo changes, and return-to-tempo
    t_txt, t_bpm, t_bold, t_cat = _infer_5lang_tempo(raw, active_ts=active_ts, tempo_state=tempo_state)
    if t_cat is not None:
        out_t: dict[str, Any] = {
            "type": "words",
            "text": t_txt or raw,
            "placement": "above",
            "directive": True,
            **staff_prop,
        }
        if t_bold:
            out_t["bold"] = True
        else:
            out_t["italic"] = True
        if t_bpm is not None:
            out_t["tempo_bpm"] = t_bpm
        return out_t, t_cat, "stem" if (t_txt and t_txt != raw) else "exact"

    # 9. Guarded fuzzy typo tolerance (ONLY len >= 5, ratio >= 0.85)
    f_hit = _fuzzy_lookup(clean)
    if f_hit is not None:
        f_kind, f_key = f_hit
        if f_kind == "technique":
            canon_txt, extra, cat = _TECHNIQUE_EXACT[f_key]
            return (
                {
                    "type": "words",
                    "text": canon_txt,
                    "placement": "above" if cat.startswith(("technique:pizz", "technique:arco", "technique:mute", "technique:bow", "technique:brass", "technique:normal", "technique:wind")) else str(base_dir.get("placement") or "below"),
                    **extra,
                    **staff_prop,
                },
                cat,
                "fuzzy",
            )
        if f_kind == "cresc_dim":
            canon_txt, cat = _CRESC_DIM_EXACT[f_key]
            return (
                {"type": "words", "text": canon_txt, "italic": True, "placement": str(base_dir.get("placement") or "below"), **staff_prop},
                cat,
                "fuzzy",
            )
        if f_kind == "word_dyn":
            dv, pref, snd_lvl = _WORD_DYNAMICS_EXACT[f_key]
            out_d: dict[str, Any] = {"type": "dynamics", "val": dv, "sound_dynamics": snd_lvl, "placement": "below", **staff_prop}
            if pref:
                out_d["prefix"] = pref
            return out_d, "dynamics:word", "fuzzy"

    return None, None, None


def normalize_direction_for_playback(
    d: dict[str, Any],
    *,
    active_ts: str | None = None,
    tempo_state: TempoState | None = None,
    measure_num: int = 0,
    part_id: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize a single normalized direction dict into 1+ playable directions + replacement log entries.

    Ordinary plain text (dolce, div., a 2, I., espress., etc.) is returned unchanged with an empty log.
    """
    if not isinstance(d, dict):
        return [d], []
    dtype = str(d.get("type") or "").strip().lower()

    # Keep track of explicit metronome BPM in tempo_state
    if dtype == "metronome":
        if tempo_state is not None:
            if d.get("tempo_bpm"):
                try:
                    tempo_state.set_steady(int(round(float(d["tempo_bpm"]))))
                except Exception:
                    pass
            elif d.get("per_minute"):
                m_pm = re.search(r"\d+(?:\.\d+)?", str(d["per_minute"]))
                if m_pm:
                    bu = str(d.get("beat_unit") or "quarter").lower()
                    mult = {"whole": 4.0, "half": 2.0, "quarter": 1.0, "eighth": 0.5, "16th": 0.25}.get(bu, 1.0)
                    if d.get("beat_unit_dot"):
                        mult *= 1.5
                    tempo_state.set_steady(int(round(float(m_pm.group(0)) * mult)))
        return [d], []

    # Enrich already-structured dynamics with <sound dynamics> for extended marks if absent
    if dtype == "dynamics":
        val = str(d.get("val") or d.get("text") or "").strip().lower()
        if val in EXTENDED_DYNAMICS_MIDI and d.get("sound_dynamics") is None:
            dc = copy.deepcopy(d)
            dc["sound_dynamics"] = EXTENDED_DYNAMICS_MIDI[val]
            return [dc], []
        return [d], []

    if dtype != "words":
        return [d], []

    raw_txt = str(d.get("text") or "").strip()
    if not raw_txt:
        return [d], []

    # Skip pedal glyphs handled directly by xml_compiler
    low_compact = raw_txt.lower().replace(" ", "")
    if low_compact in ("ped.", "ped", "2ped.", "2ped", "les2ped.", "deuxped.") or raw_txt in ("*", "✳", "✽", "✱"):
        return [d], []

    # 1. Try whole-string match first (preserves phrases like 'Allegro moderato (ma poco a poco stretto)', 'poco f', etc.)
    whole_res, whole_cat, whole_mode = _match_single_fragment(
        raw_txt, d, active_ts=active_ts, tempo_state=tempo_state
    )
    if whole_res is not None and whole_cat is not None:
        rep_desc = (
            f"<dynamics:{whole_res.get('prefix') + ' ' if whole_res.get('prefix') else ''}{whole_res.get('val')}>"
            if whole_res.get("type") == "dynamics"
            else (
                f"<metronome:{whole_res.get('beat_unit')}={whole_res.get('beat_unit_2')}>"
                if whole_res.get("type") == "metronome"
                else str(whole_res.get("text") or "")
            )
        )
        if whole_res.get("sound_pizzicato"):
            rep_desc += f" [pizzicato={whole_res['sound_pizzicato']}]"
        if whole_res.get("tempo_bpm"):
            rep_desc += f" [tempo={whole_res['tempo_bpm']}]"
        return [whole_res], [{
            "measure": measure_num,
            "part_id": part_id,
            "original": raw_txt,
            "replacement": rep_desc,
            "category": whole_cat,
            "match_mode": whole_mode or "exact",
        }]

    staff_prop = {"staff": d["staff"]} if d.get("staff") is not None else {}

    # 2. Try peeling off leading/trailing seat or divisi cue (e.g. 'I. marc.', 'pizz. div.')
    m_pre = _SEAT_PREFIX_RE.match(raw_txt)
    if m_pre:
        seat_txt = m_pre.group("seat").strip()
        rest_txt = m_pre.group("rest").strip()
        rest_res, rest_cat, rest_mode = _match_single_fragment(
            rest_txt, d, active_ts=active_ts, tempo_state=tempo_state, force_emit_on_match=True
        )
        if rest_res is not None and rest_cat is not None:
            seat_dir = {"type": "words", "text": seat_txt, "placement": "above", **staff_prop}
            return [seat_dir, rest_res], [{
                "measure": measure_num,
                "part_id": part_id,
                "original": raw_txt,
                "replacement": f"{seat_txt} + {rest_res.get('text') or rest_res.get('val')}",
                "category": rest_cat,
                "match_mode": f"split+{rest_mode}",
            }]

    m_suf = _SEAT_SUFFIX_RE.match(raw_txt)
    if m_suf:
        head_txt = m_suf.group("head").strip()
        seat_txt = m_suf.group("seat").strip()
        head_res, head_cat, head_mode = _match_single_fragment(
            head_txt, d, active_ts=active_ts, tempo_state=tempo_state, force_emit_on_match=True
        )
        if head_res is not None and head_cat is not None:
            seat_dir = {"type": "words", "text": seat_txt, "placement": "above", **staff_prop}
            return [head_res, seat_dir], [{
                "measure": measure_num,
                "part_id": part_id,
                "original": raw_txt,
                "replacement": f"{head_res.get('text') or head_res.get('val')} + {seat_txt}",
                "category": head_cat,
                "match_mode": f"split+{head_mode}",
            }]

    # 3. Try splitting compound clauses on conjunctions (e.g. 'poco f e marcato', 'marc. ma piano')
    parts = [p.strip(" ,;") for p in _CONJ_SPLIT_RE.split(raw_txt) if p.strip(" ,;")]
    if len(parts) >= 2:
        out_dirs: list[dict[str, Any]] = []
        any_converted = False
        descs: list[str] = []
        cats: list[str] = []
        for seg in parts:
            s_res, s_cat, _ = _match_single_fragment(
                seg, d, active_ts=active_ts, tempo_state=tempo_state, force_emit_on_match=True
            )
            if s_res is not None and s_cat is not None:
                out_dirs.append(s_res)
                any_converted = True
                cats.append(s_cat)
                if s_res.get("type") == "dynamics":
                    descs.append(f"<dynamics:{s_res.get('prefix') + ' ' if s_res.get('prefix') else ''}{s_res.get('val')}>")
                else:
                    descs.append(str(s_res.get("text") or seg))
            else:
                out_dirs.append({"type": "words", "text": seg, "placement": str(d.get("placement") or "below"), **staff_prop})
                descs.append(seg)
        if any_converted:
            return out_dirs, [{
                "measure": measure_num,
                "part_id": part_id,
                "original": raw_txt,
                "replacement": " + ".join(descs),
                "category": "+".join(sorted(set(cats))),
                "match_mode": "split",
            }]

    # Unchanged ordinary plain text
    return [d], []


# ---------------------------------------------------------------------------
# Universal Band / Pop / Rock / Jazz MusicXML 4.0 semantic translators
# ---------------------------------------------------------------------------

_CHORD_ROOT_RE = re.compile(r"^\s*([A-Ga-g])\s*([#♯b♭x]|##|bb)?(.*)$")

_BAND_JAZZ_MUTE_MAP: dict[str, str] = {
    "harmon mute": "harmon-no-stem",
    "harmon": "harmon-no-stem",
    "harmon stem out": "harmon-no-stem",
    "harmon no stem": "harmon-no-stem",
    "harmon stem in": "harmon-stem",
    "harmon with stem": "harmon-stem",
    "cup mute": "cup",
    "in cup": "cup",
    "straight mute": "straight",
    "bucket mute": "bucket",
    "in bucket": "bucket",
    "plunger": "plunger",
    "plunger mute": "plunger",
    "in hat": "hat",
    "hat": "hat",
    "derby": "hat",
    "open": "off",
    "senza sord": "off",
    "senza sordino": "off",
}

# GM 1-based program numbers for Band timbre / tone switching words
_BAND_TIMBRE_SWITCH_MAP: dict[str, tuple[str, int, str]] = {
    # normalized text -> (timbre_key, gm_program_1based, canonical_display)
    "dist": ("distortion", 31, "Dist."),
    "distortion": ("distortion", 31, "Dist."),
    "heavy dist": ("distortion", 31, "Dist."),
    "overdrive": ("overdrive", 30, "Overdrive"),
    "od": ("overdrive", 30, "Overdrive"),
    "crunch": ("overdrive", 30, "Crunch"),
    "drive": ("overdrive", 30, "Overdrive"),
    "clean": ("clean", 28, "Clean"),
    "clean tone": ("clean", 28, "Clean"),
    "clean guitar": ("clean", 28, "Clean"),
    "jazz guitar": ("jazz", 27, "Jazz"),
    "muted": ("muted", 29, "Muted"),
    "acoustic": ("acoustic", 26, "Acoustic"),
    "nylon": ("nylon", 25, "Nylon"),
    "slap": ("slap", 37, "Slap"),
    "slap bass": ("slap", 37, "Slap"),
    "pick": ("pick", 35, "Pick"),
    "finger": ("finger", 34, "Finger"),
    "fretless": ("fretless", 36, "Fretless"),
    "strings": ("strings", 49, "Strings"),
    "synth strings": ("strings", 51, "Synth Strings"),
    "brass": ("brass", 62, "Brass"),
    "synth brass": ("brass", 63, "Synth Brass"),
    "organ": ("organ", 19, "Organ"),
    "rock organ": ("organ", 19, "Organ"),
    "hammond": ("organ", 17, "Organ"),
    "synth lead": ("synth_lead", 81, "Synth Lead"),
    "synth": ("synth_lead", 81, "Synth"),
    "synth pad": ("synth_pad", 90, "Synth Pad"),
    "pad": ("synth_pad", 90, "Pad"),
    "e.p": ("electric_piano", 5, "E.P."),
    "ep": ("electric_piano", 5, "E.P."),
    "electric piano": ("electric_piano", 5, "Electric Piano"),
    "rhodes": ("electric_piano", 5, "Electric Piano"),
    "clavinet": ("clavinet", 8, "Clavinet"),
    "piano": ("piano", 1, "Piano"),
}

_PALM_MUTE_RE = re.compile(
    r"^(?:p\.?\s*m\.?|palm\s*mute|bridge\s*mute|m\.|ブリッジ[・\s]?ミュート|ミュート)$",
    re.IGNORECASE,
)
_SWING_ON_RE = re.compile(
    r"\b(?:medium\s+swing|fast\s+swing|slow\s+swing|swing(?:\s+8ths|\s+feel)?|shuffle(?:\s+feel)?|bounce)\b",
    re.IGNORECASE,
)
_SWING_OFF_RE = re.compile(
    r"\b(?:straight(?:\s+8ths|\s+eighths|\s+feel)?|even\s+8ths|even\s+eighths)\b",
    re.IGNORECASE,
)
_TIME_ONLY_LIST_RE = re.compile(r"^([1-9](?:\s*,\s*[1-9])+)\s*[x×]$", re.IGNORECASE)
_TIME_ONLY_SINGLE_RE = re.compile(r"^(?:play\s+)?([1-9])(?:st|nd|rd|th)?\s*(?:time|x)\s*(?:only)?$", re.IGNORECASE)
_TACET_FIRST_RE = re.compile(r"^(?:1\s*[x×]\s*tacet|tacet\s*1(?:st)?\s*(?:time|x)|first\s+time\s+tacet)$", re.IGNORECASE)


def parse_chord_symbol(raw: str) -> dict[str, Any] | None:
    """Parse standard / Rock / Jazz / Japanese Band chord symbols into a MusicXML 4.0 <harmony> dict.

    Supports: C, Cm, Em6, Em-6 (Japanese minor-6th), E7+9, Cm7-5, F△7, FM7, Gadd9, D7sus4,
    F#dim7, Gaug, G+, E5 (power), D/F#, Em7/B, N.C. (no chord).
    """
    txt = str(raw or "").strip()
    if not txt:
        return None
    # Strip surrounding whitespace and matching outer brackets/parens (never chew trailing ')' of 'Gm(onBb)' or 'C7(#9)')
    txt_clean = txt.strip()
    while len(txt_clean) >= 2 and ((txt_clean[0] == "[" and txt_clean[-1] == "]") or (txt_clean[0] == "(" and txt_clean[-1] == ")")):
        txt_clean = txt_clean[1:-1].strip()
    txt_clean = txt_clean.replace("♯", "#").replace("♭", "b").replace("−", "-").replace("–", "-")
    if not txt_clean:
        return None
    if re.match(r"^n\.?\s*c\.?$", txt_clean, re.IGNORECASE):
        return {
            "is_nc": True,
            "root_step": "C",
            "root_alter": 0,
            "kind": "none",
            "kind_text": "N.C.",
            "bass_step": None,
            "bass_alter": 0,
            "degrees": [],
            "raw_text": "N.C.",
        }

    # Split optional slash bass (e.g. D7/F#, Em7/B, or Japanese Gm(onBb) / D7(onF#) / Gm on Bb)
    bass_step: str | None = None
    bass_alter: int = 0
    main_part = txt_clean
    m_on = re.search(r"(?:\(\s*on\s*([A-Ga-g])([#b]{1,2})?\s*\)|\bon\s+([A-Ga-g])([#b]{1,2})?)\s*$", txt_clean, re.IGNORECASE)
    if m_on and txt_clean[: m_on.start()].strip():
        main_part = txt_clean[: m_on.start()].strip()
        bass_step = (m_on.group(1) or m_on.group(3)).upper()
        ba = (m_on.group(2) or m_on.group(4) or "")
        bass_alter = {"": 0, "#": 1, "b": -1, "##": 2, "bb": -2}.get(ba, 0)
    elif "/" in txt_clean:
        left, right = txt_clean.rsplit("/", 1)
        mb = re.match(r"^\s*([A-Ga-g])([#b]{1,2})?\s*$", right)
        if mb and left.strip():
            main_part = left.strip()
            bass_step = mb.group(1).upper()
            ba = mb.group(2) or ""
            bass_alter = {"": 0, "#": 1, "b": -1, "##": 2, "bb": -2}.get(ba, 0)

    mr = _CHORD_ROOT_RE.match(main_part)
    if not mr:
        return None
    root_step = mr.group(1).upper()
    ra = mr.group(2) or ""
    root_alter = {"": 0, "#": 1, "b": -1, "##": 2, "x": 2, "bb": -2}.get(ra, 0)
    qual = (mr.group(3) or "").strip()

    degrees: list[dict[str, Any]] = []
    # Extract parenthesized/appended alterations first (e.g. (+9), (b5), (#11), (add9), -5, +9)
    # Handle Japanese minor-6th 'm-6' or 'm(b6)' specially before generic stripping
    q_work = qual
    kind = "major"

    # Normalize Unicode symbols: △/Δ -> maj, ø -> m7b5, °/o -> dim
    q_work = q_work.replace("△", "maj").replace("Δ", "maj").replace("°", "dim").replace("ø", "m7b5")

    # Detect Japanese Em-6 -> minor + add b6 (or minor-sixth when Em6)
    if re.match(r"^m\s*-\s*6$", q_work):
        kind = "minor"
        degrees.append({"value": 6, "alter": -1, "type": "add"})
        q_work = ""
    elif re.match(r"^m\s*\(?\s*b6\s*\)?$", q_work):
        kind = "minor"
        degrees.append({"value": 6, "alter": -1, "type": "add"})
        q_work = ""
    else:
        # Extract explicit alterations like (#9), (+9), (b5), (-5), (add9), (add11), (#11), (b13)
        def _consume_alt(m: re.Match[str]) -> str:
            tok = (m.group(1) or "").strip()
            if tok.lower().startswith("add"):
                num = int(re.sub(r"\D+", "", tok) or 9)
                alt_v = 1 if ("#" in tok or "+" in tok) else (-1 if ("b" in tok or "-" in tok) else 0)
                degrees.append({"value": num, "alter": alt_v, "type": "add"})
            else:
                alt_v = 1 if (tok.startswith("#") or tok.startswith("+")) else -1
                num = int(re.sub(r"\D+", "", tok) or 9)
                dtype = "alter" if num in (5, 9, 11, 13) else "add"
                degrees.append({"value": num, "alter": alt_v, "type": dtype})
            return ""

        q_work = re.sub(r"\(\s*(add\s*[#b+-]?\d+|[#b+-]\d+)\s*\)", _consume_alt, q_work, flags=re.IGNORECASE)
        # Trailing unparenthesized alterations (e.g. E7+9, Cm7-5, G7b9, C7#9, Gadd9, Em7b5)
        while True:
            m_tail = re.search(r"(add\s*[#b+-]?\d+|[#b+-](?:5|9|11|13))\s*$", q_work, flags=re.IGNORECASE)
            if not m_tail:
                break
            # Avoid stripping '-6' or standalone '+' (augmented)
            tok_t = m_tail.group(1)
            q_before = q_work[: m_tail.start()].strip()
            if not q_before and tok_t.startswith("-"):
                break
            _consume_alt(m_tail)
            q_work = q_before

        q_clean = re.sub(r"[\s()]+", "", q_work)
        # Exact MusicXML <kind> mapping table
        q_low = q_clean.lower()
        if q_clean in ("", "maj", "M"):
            kind = "major"
        elif q_clean == "5":
            kind = "power"
        elif q_clean in ("m", "-", "min"):
            kind = "minor"
        elif q_clean in ("7", "dom7"):
            kind = "dominant"
        elif q_clean in ("M7", "maj7", "Maj7"):
            kind = "major-seventh"
        elif q_clean in ("m7", "-7", "min7"):
            kind = "minor-seventh"
        elif q_clean in ("mM7", "mMaj7", "minMaj7", "-M7"):
            kind = "major-minor"
        elif q_clean in ("6", "M6", "maj6"):
            kind = "major-sixth"
        elif q_clean in ("m6", "-6", "min6"):
            kind = "minor-sixth"
        elif q_low in ("dim", "o"):
            kind = "diminished"
        elif q_low in ("dim7", "o7"):
            kind = "diminished-seventh"
        elif q_low in ("m7b5", "min7b5", "halfdim", "half-diminished"):
            kind = "half-diminished"
        elif q_low in ("aug", "+"):
            kind = "augmented"
        elif q_low in ("aug7", "+7", "7+"):
            kind = "augmented-seventh"
        elif q_low in ("sus4", "sus"):
            kind = "suspended-fourth"
        elif q_low == "sus2":
            kind = "suspended-second"
        elif q_low in ("7sus4", "7sus"):
            kind = "dominant"
            degrees.append({"value": 4, "alter": 0, "type": "add"})
            degrees.append({"value": 3, "alter": 0, "type": "subtract"})
        elif q_clean in ("9", "dom9"):
            kind = "dominant-ninth"
        elif q_clean in ("M9", "maj9", "Maj9"):
            kind = "major-ninth"
        elif q_clean in ("m9", "-9", "min9"):
            kind = "minor-ninth"
        elif q_clean in ("11", "dom11"):
            kind = "dominant-11th"
        elif q_clean in ("m11", "-11", "min11"):
            kind = "minor-11th"
        elif q_clean in ("M11", "maj11"):
            kind = "major-11th"
        elif q_clean in ("13", "dom13"):
            kind = "dominant-13th"
        elif q_clean in ("m13", "-13", "min13"):
            kind = "minor-13th"
        elif q_clean in ("M13", "maj13"):
            kind = "major-13th"
        elif q_low == "6/9" or q_low == "69":
            kind = "major-sixth"
            degrees.append({"value": 9, "alter": 0, "type": "add"})
        else:
            # Unknown suffix -> reject false positives (e.g. German words 'Aber', 'Mit', 'Espressivo')
            return None

    # Combine m7 + alter b5 into canonical half-diminished
    if kind == "minor-seventh" and any(dg["value"] == 5 and dg["alter"] == -1 for dg in degrees):
        kind = "half-diminished"
        degrees = [dg for dg in degrees if not (dg["value"] == 5 and dg["alter"] == -1)]

    return {
        "is_nc": False,
        "root_step": root_step,
        "root_alter": root_alter,
        "kind": kind,
        "kind_text": qual,
        "bass_step": bass_step,
        "bass_alter": bass_alter,
        "degrees": degrees,
        "raw_text": txt_clean,
    }


def normalize_band_direction(d: dict[str, Any], *, instrument_family: str = "") -> dict[str, Any]:
    """Enrich a Band/Jazz <words> direction dict with playable MusicXML 4.0 semantics:
    - Swing / Straight feel -> `sound_swing`
    - Jazz brass mutes -> `play_mute`
    - Palm Mute (P.M. / ブリッジ・ミュート) -> normalized `text="P.M."` + `play_mute="palm"`
    - Timbre switches (Dist./Clean/Overdrive/Slap/Strings/Organ) -> `gm_program` + `timbre_key`
    - Repeat pass conditions (1x tacet / 2,4,6x) -> `time_only`
    - Navigation markers (D.S. / Coda / Fine) -> `nav_kind`
    Returns a shallow copy (never mutates caller dict in place)."""
    if not isinstance(d, dict) or str(d.get("type") or "words").lower() != "words":
        return dict(d) if isinstance(d, dict) else {}
    out = dict(d)
    raw_txt = str(out.get("text") or "").strip()
    if not raw_txt:
        return out
    low_alpha = _norm_alpha(raw_txt)

    # 1. Palm Mute (English + Japanese)
    if _PALM_MUTE_RE.match(raw_txt):
        out["text"] = "P.M."
        out["play_mute"] = "palm"
        out.setdefault("dashes_hint", True)
        return out

    # 2. Swing / Straight feel
    if _SWING_OFF_RE.search(raw_txt):
        out["sound_swing"] = {"straight": True}
    elif _SWING_ON_RE.search(raw_txt):
        out["sound_swing"] = {"first": 2, "second": 1, "swing_type": "eighth"}

    # 3. Jazz brass / wind mutes -> MusicXML 4.0 <play><mute>
    mute_clean = re.sub(r"\s+", " ", re.sub(r"[()\[\].,]+", " ", low_alpha)).strip()
    mute_probe = mute_clean[3:].strip() if mute_clean.startswith("in ") else mute_clean
    if mute_clean in _BAND_JAZZ_MUTE_MAP:
        out["play_mute"] = _BAND_JAZZ_MUTE_MAP[mute_clean]
    elif mute_probe in _BAND_JAZZ_MUTE_MAP:
        out["play_mute"] = _BAND_JAZZ_MUTE_MAP[mute_probe]

    # 4. Timbre / distortion switches -> GM program switch metadata
    if low_alpha in _BAND_TIMBRE_SWITCH_MAP:
        t_key, gm_prog, disp = _BAND_TIMBRE_SWITCH_MAP[low_alpha]
        out["timbre_key"] = t_key
        out["gm_program"] = gm_prog
        out["text"] = disp

    # 5. Repeat pass conditions -> MusicXML `time-only` attribute
    if _TACET_FIRST_RE.match(raw_txt):
        out["time_only"] = "2"
    else:
        m_list = _TIME_ONLY_LIST_RE.match(raw_txt)
        if m_list:
            out["time_only"] = re.sub(r"\s+", "", m_list.group(1))
        else:
            m_one = _TIME_ONLY_SINGLE_RE.match(raw_txt)
            if m_one:
                out["time_only"] = m_one.group(1)

    # 6. Navigation keywords
    if re.search(r"\bd\.?\s*s\.?\b", raw_txt, re.IGNORECASE):
        out["nav_kind"] = "dalsegno"
    elif re.search(r"\bd\.?\s*c\.?\b", raw_txt, re.IGNORECASE):
        out["nav_kind"] = "dacapo"
    elif re.search(r"\bto\s*(?:coda|⊕|𝄌)", raw_txt, re.IGNORECASE):
        out["nav_kind"] = "tocoda"
    elif re.match(r"^(?:coda|⊕|𝄌)", raw_txt, re.IGNORECASE):
        out["nav_kind"] = "coda"
    elif re.match(r"^fine\.?$", raw_txt, re.IGNORECASE):
        out["nav_kind"] = "fine"

    return out


def normalize_band_note_technique(raw_tech: Any) -> list[dict[str, Any]]:
    """Translate Japanese / Rock / Guitar note-level shorthand (C/Cho./H.C./H/P/S/T/N.H./ブラッシング/vib.)
    into canonical MusicXML 4.0 note-level operations."""
    if raw_tech is None:
        return []
    if isinstance(raw_tech, dict):
        return [raw_tech]
    s = str(raw_tech).strip()
    if not s:
        return []
    sl = s.lower().strip(". ")

    # Japanese Choking / Bend aliases
    if sl in ("c", "cho", "choking", "チョーキング", "b", "bend", "full", "full bend", "full c"):
        return [{"kind": "bend", "bend_alter": 2.0}]
    if sl in ("h.c", "hc", "half c", "1/2", "1/2 c", "1/2 bend", "half bend", "ハーフチョーキング"):
        return [{"kind": "bend", "bend_alter": 1.0}]
    if sl in ("1/4", "1/4 c", "quarter bend"):
        return [{"kind": "bend", "bend_alter": 0.5}]
    if sl in ("c.u", "cu", "pre-bend", "prebend", "pb"):
        return [{"kind": "bend", "bend_alter": 2.0, "pre_bend": True}]
    if sl in ("c.d", "cd", "release", "bend-release", "cho.down"):
        return [{"kind": "bend", "bend_alter": 2.0, "release": True}]
    # Hammer-on / Pull-off / Slide / Tap / Harmonic / Brushing / Vibrato
    if sl in ("h", "h.o", "ho", "hammer", "hammer-on", "hammer_on", "ハンマリング"):
        return [{"kind": "hammer-on", "text": "H"}]
    if sl in ("p", "p.o", "po", "pull", "pull-off", "pull_off", "プリング"):
        return [{"kind": "pull-off", "text": "P"}]
    if sl in ("s", "sl", "slide", "g", "gliss", "スライド"):
        return [{"kind": "slide"}]
    if sl in ("t", "tap", "tapping", "r.h", "ライトハンド", "タッピング"):
        return [{"kind": "tap", "text": "T"}]
    if sl in ("n.h", "nh", "nat. harm", "natural harmonic", "ハーモニクス"):
        return [{"kind": "harmonic", "harmonic_type": "natural", "notehead": "diamond"}]
    if sl in ("a.h", "ah", "art. harm", "artificial harmonic", "pinch harmonic", "p.h"):
        return [{"kind": "harmonic", "harmonic_type": "artificial", "notehead": "diamond"}]
    if sl in ("brushing", "dead", "dead-note", "ghost-x", "mute-x", "ブラッシング"):
        return [{"kind": "notehead", "value": "x"}]
    if sl in ("vib", "vibrato", "~~~", "ビブラート"):
        return [{"kind": "wavy-line"}]
    if sl in ("p.m", "pm", "palm-mute", "palm_mute", "ブリッジ・ミュート"):
        return [{"kind": "play_mute", "value": "palm"}]
    return []
