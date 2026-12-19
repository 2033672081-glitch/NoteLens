"""Canonical harmony notation schema and normalizer for NoteLens Step 6.

All pipelines (local BACHI, theory postprocessing, external Agent CLI, Web LLM batches,
and benchmark importers) normalize chord symbols, Roman numerals, and quality enums
through this module so storage is 100% uniform while UI layers handle display styling.
"""

from __future__ import annotations

import re
from typing import Any

# Canonical quality enum shared across BACHI, postprocessing, external Agent, and UI
CANONICAL_QUALITIES: tuple[str, ...] = (
    "",       # Major triad (incl. add6 / add9 / major without 7th)
    "m",      # Minor triad (incl. m6 / madd9)
    "dim",    # Diminished triad
    "aug",    # Augmented triad / aug7
    "sus4",   # Suspended 4th (sus4 / 7sus4 / 9sus4)
    "sus2",   # Suspended 2nd
    "5",      # Open fifth / power chord
    "7",      # Dominant 7th / 9th / 11th / 13th / altered dominant
    "maj7",   # Major 7th / maj9 / maj13
    "m7",     # Minor 7th / m9 / m11 / m13
    "m7b5",   # Half-diminished 7th / m7(b5) / m9(b5)
    "dim7",   # Diminished 7th
    "mMaj7",  # Minor-major 7th
)

PC_MAP: dict[str, int] = {
    "C": 0, "B#": 0, "Dbb": 0,
    "C#": 1, "Db": 1,
    "D": 2, "C##": 2, "Ebb": 2,
    "D#": 3, "Eb": 3, "Fbb": 3,
    "E": 4, "Fb": 4, "D##": 4,
    "F": 5, "E#": 5, "Gbb": 5,
    "F#": 6, "Gb": 6,
    "G": 7, "F##": 7, "Abb": 7,
    "G#": 8, "Ab": 8,
    "A": 9, "G##": 9, "Bbb": 9,
    "A#": 10, "Bb": 10, "Cbb": 10,
    "B": 11, "Cb": 11, "A##": 11,
}

_SCALE_COLOR_HINT_RE = re.compile(
    r"(pentatonic|whole[-\s]?tone|octatonic|hexatonic|lydian|dorian|phrygian|mixolydian|"
    r"aeolian|locrian|tetratone|scale|mode|音阶|五声|全音|八声|色彩|\[.+\])",
    re.I,
)

CANONICAL_FORMAT_PROMPT_SPEC = """
【NoteLens 统一和声格式规范（必须严格遵守）】
1. `chord_symbol`（和弦符号，统一国际标准 ASCII 记法，由前端统一渲染升降号美化）：
   - 根音与升降号用 ASCII：`A-G` + `#` 或 `b`（禁止使用 `-`、`Δ`、`°`、`ø`、`◇` 等自造简写）。
   - 性质固定写法：大三省略（`F`）、小三 `m`（`Am`）、大七/九 `maj7`/`maj9`（`Fmaj7`、`Bbmaj9`）、属七/九/十三 `7`/`9`/`13`（`G7`、`C#7(b9,#11)`）、小七/九 `m7`/`m9`（`Dm7`）、半减七 `m7(b5)`（`F#m7(b5)`）、减三/减七 `dim`/`dim7`（`F#dim7`）、增三/增七 `aug`/`aug7`（`Ebaug`）、挂留 `sus4`/`sus2`/`7sus4`（`Csus4`、`G7sus4`）、开放五度 `5`（`C#5`）、无三音 `(no3)`（`C7(no3)/G`）。
   - 转位低音统一用 `/低音`（如 `Am/C`、`F/A`、`Dm7(b5)/Ab`），原位不写斜杠。
   - 色彩音阶段落保留标准音阶名（如 `F# major pentatonic`、`Whole-tone`）。
2. `roman`（罗马数字功能记法）：
   - 大写表示大三/属/增，小写表示小三/减/半减；转位统一用数字低音 `6 / 64 / 7 / 65 / 43 / 42`（如 `iii6`、`iii65`、`V43`、`vi42`）。
   - 副属/副导用 `V7/ii`、`viio7/V`；终止四六统一写 `Cad64`；增六和弦写 `It+6` / `Fr+6` / `Ger+6`；那不勒斯写 `bII6`。
   - 不要把声部进行数字（如 `7—8`、`4—3`）或自造符号（如 `◇`、`Δ`）塞进 `roman`，声部解决说明请写入中文解说字段。
""".strip()


def _is_scale_or_non_chord(text: str) -> bool:
    if not text:
        return True
    if text.upper() in ("N.C.", "NC", "NONE", "N/A"):
        return True
    if _SCALE_COLOR_HINT_RE.search(text):
        return True
    if re.search(r"[\u4e00-\u9fff]", text):
        return True
    return False


def normalize_chord_symbol(raw_sym: str) -> str:
    """Normalize any chord symbol variant to NoteLens canonical ASCII notation."""
    if not raw_sym:
        return ""
    s = str(raw_sym).strip()
    if _is_scale_or_non_chord(s):
        return s

    # Replace unicode accidentals and common non-ASCII jazz/theory shorthands
    s = (
        s.replace("♯", "#")
        .replace("♭", "b")
        .replace("𝄪", "##")
        .replace("𝄫", "bb")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace(" ", "")
    )

    # Split slash bass carefully (ignore 6/9 or 4/2 inside chord quality)
    main = s
    bass_clean = ""
    if "/" in s:
        left, right = s.rsplit("/", 1)
        m_bass = re.match(r"^([A-Ga-g][#b]{0,2})(?:◇|\(no3\))?$", right)
        if m_bass:
            main = left
            b_txt = m_bass.group(1)
            bass_clean = b_txt[0].upper() + b_txt[1:]

    m_root = re.match(r"^([A-Ga-g][#b]{0,2})(.*)$", main)
    if not m_root:
        return s
    root = m_root.group(1)[0].upper() + m_root.group(1)[1:]
    rest = m_root.group(2)

    # Handle thirdless / custom video shorthands first
    rest = rest.replace("◇7_4", "7sus4").replace("◇74", "7sus4")
    rest = rest.replace("◇4/2", "sus4(add2)").replace("◇4_2", "sus4(add2)").replace("42(no3)", "sus4(add2)")
    rest = rest.replace("4(no3)", "sus4")
    if rest.startswith("◇"):
        tail = rest[1:]
        if not tail:
            rest = "5"
        elif re.match(r"^\d+", tail):
            rest = f"{tail}(no3)"
        else:
            rest = tail

    # Standardize Δ / - / ø / ° / + / dom / min / maj
    rest = rest.replace("Δ", "maj")
    if rest.startswith("-"):
        rest = "m" + rest[1:]
    elif rest.startswith("min"):
        rest = "m" + rest[3:]
    elif rest.startswith("dom"):
        rest = "7" + rest[3:] if len(rest) == 3 else rest[3:]

    # Half-diminished ø -> m7(b5) / m9(b5)
    if rest.startswith("ø"):
        tail = rest[1:]
        if not tail or tail == "7":
            rest = "m7(b5)"
        elif tail == "9":
            rest = "m9(b5)"
        else:
            rest = f"m7(b5){tail}"

    # Diminished ° / o
    if rest.startswith("°"):
        rest = "dim" + rest[1:]
    elif re.match(r"^o(7|$|\()", rest):
        rest = "dim" + rest[1:]

    # Augmented +
    if rest.startswith("+"):
        rest = "aug" + rest[1:]

    # Bare "maj" with no 7/9/11/13 -> plain major triad ""
    if rest == "maj":
        rest = ""
    # Bare "4" or "add4" shorthand like G4 -> Gsus4 (keep add4 if explicit)
    elif rest == "4":
        rest = "sus4"

    # Normalize m7b5 / m9b5 -> m7(b5) / m9(b5)
    rest = re.sub(r"^(m(?:7|9|11|13))b5\b", r"\1(b5)", rest)
    # Normalize bare 7b9 / 7b5 / 7#11 -> 7(b9) / 7(b5) / 7(#11)
    rest = re.sub(r"^(7|9|11|13)((?:[#b](?:5|9|11|13))+)$", lambda m: f"{m.group(1)}({','.join(re.findall(r'[#b](?:5|9|11|13)', m.group(2)))})", rest)
    # Collapse redundant double parens if any
    rest = rest.replace("((", "(").replace("))", ")")

    out = f"{root}{rest}"
    if bass_clean and PC_MAP.get(bass_clean) != PC_MAP.get(root):
        out = f"{out}/{bass_clean}"
    elif bass_clean and bass_clean != root:
        # Enharmonic same-PC bass (rare): omit slash
        pass
    return out


def infer_quality_from_symbol(symbol: str) -> str:
    """Infer canonical quality enum from a normalized chord symbol."""
    s = normalize_chord_symbol(symbol)
    if not s or _is_scale_or_non_chord(s):
        return ""
    main = s.split("/", 1)[0]
    m = re.match(r"^[A-G][#b]{0,2}(.*)$", main)
    if not m:
        return ""
    rest = m.group(1)
    rl = rest.lower()

    if "m(maj7)" in rl or "mmaj7" in rl or "m(maj9)" in rl:
        return "mMaj7"
    if "m7(b5)" in rl or "m9(b5)" in rl or "m11(b5)" in rl or "m7b5" in rl or "ø" in rl:
        return "m7b5"
    if "dim7" in rl:
        return "dim7"
    if "dim" in rl:
        return "dim"
    if "aug" in rl or "+" in rl:
        return "aug"
    if "sus4" in rl or "sus" in rl and "sus2" not in rl:
        return "sus4"
    if "sus2" in rl:
        return "sus2"
    if rl == "5":
        return "5"
    if rl.startswith("maj7") or rl.startswith("maj9") or rl.startswith("maj11") or rl.startswith("maj13"):
        return "maj7"
    if re.match(r"^m(7|9|11|13)", rl):
        return "m7"
    if rl.startswith("m"):
        return "m"
    if re.match(r"^(7|9|11|13)", rl):
        return "7"
    return ""


def normalize_quality(raw_q: str, symbol: str = "") -> str:
    """Map any quality alias into CANONICAL_QUALITIES (symbol takes precedence when non-empty and parseable)."""
    if symbol and not _is_scale_or_non_chord(symbol):
        return infer_quality_from_symbol(symbol)

    q = str(raw_q or "").strip()
    if q in CANONICAL_QUALITIES:
        return q

    # Case-sensitive exact aliases (M vs m, M7 vs m7, D7)
    cs_map = {
        "M": "",
        "M7": "maj7",
        "D7": "7",
        "m": "m",
        "m7": "m7",
        "o": "dim",
        "o7": "dim7",
        "+": "aug",
    }
    if q in cs_map:
        return cs_map[q]

    ql = q.lower().replace(" ", "")
    alias_map = {
        "maj": "",
        "major": "",
        "triad": "",
        "min": "m",
        "minor": "m",
        "-": "m",
        "dom": "7",
        "dom7": "7",
        "dominant": "7",
        "dominant7": "7",
        "hdim": "m7b5",
        "hdim7": "m7b5",
        "half-dim": "m7b5",
        "halfdim": "m7b5",
        "ø": "m7b5",
        "ø7": "m7b5",
        "m7(b5)": "m7b5",
        "°": "dim",
        "°7": "dim7",
        "aug7": "aug",
        "sus": "sus4",
        "7sus4": "sus4",
        "maj9": "maj7",
        "maj13": "maj7",
        "m9": "m7",
        "m11": "m7",
        "mmaj7": "mMaj7",
        "m(maj7)": "mMaj7",
        "power": "5",
    }
    if ql in alias_map:
        return alias_map[ql]
    if symbol:
        return infer_quality_from_symbol(symbol)
    return ""


def normalize_roman(raw_roman: str) -> str:
    """Normalize Roman numeral to NoteLens canonical functional figured-bass notation."""
    if not raw_roman:
        return ""
    r = str(raw_roman).strip()
    if _is_scale_or_non_chord(r):
        return r

    r = r.replace("♯", "#").replace("♭", "b").replace("Δ", "maj").replace("◇", "")
    # Normalize K64 / K6/4 -> Cad64
    r = re.sub(r"^K\s*6/?4$", "Cad64", r)
    # Strip trailing voice-leading resolution dashes like "—8", "-8", "4—3", "9—8"
    r = re.sub(r"[—–\-]\s*\d+$", "", r)
    r = re.sub(r"\s*\(\d+\)\s*$", "", r)
    # Merge figured-bass inversion slashes ONLY between inversion digits (6/5, 4/3, 4/2, 6/4), preserving /ii, /V, /IV
    r = re.sub(r"6/5(?=$|/|[^0-9])", "65", r)
    r = re.sub(r"4/3(?=$|/|[^0-9])", "43", r)
    r = re.sub(r"4/2(?=$|/|[^0-9])", "42", r)
    r = re.sub(r"6/4(?=$|/|[^0-9])", "64", r)
    # Clean underscores carefully: 6_4 -> 64 (NOT sus4!), 7_4 -> 7sus4
    r = r.replace("6_4", "64").replace("6_5", "65").replace("4_3", "43").replace("4_2", "42")
    r = r.replace("7_4", "7sus4").replace("_", "")
    # Clean trailing orphaned slash or whitespace
    r = re.sub(r"\s+", "", r).rstrip("/")
    return r


_STRICT_ROMAN_RE = re.compile(
    r"^(Cad64|It\+6|Fr\+6|Ger\+6|[#b]?[IViv]+[°oø+]?(?:maj7|maj9|maj65|maj43|maj42|sus4|sus2|7sus4|7|6|64|65|43|42|9)?(?:/[#b]?[IViv]+)?)$"
)


def is_canonical_roman(roman: str) -> bool:
    return bool(roman) and bool(_STRICT_ROMAN_RE.match(roman.strip()))


def derive_canonical_roman(
    root_pc: int,
    quality: str,
    bass_pc: int,
    key_pc: int,
    key_mode: str = "major",
    hint_roman: str = "",
) -> str:
    """Derive a guaranteed clean canonical Roman numeral from pitch/key when raw roman is non-standard."""
    cleaned = normalize_roman(hint_roman)
    if is_canonical_roman(cleaned):
        return cleaned

    # Check if hint explicitly indicates Cad64 / Ger+6 / Fr+6 / It+6 / secondary dominant
    hl = str(hint_roman or "")
    if re.search(r"Cad\s*6|K\s*6", hl, re.I):
        return "Cad64"
    for aug6 in ("Ger+6", "Fr+6", "It+6"):
        if aug6.lower() in hl.lower():
            return aug6

    rel = (int(root_pc) - int(key_pc)) % 12
    is_min_key = str(key_mode or "major").lower().startswith("min")
    deg_maj = {
        0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV",
        6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII",
    }
    deg_min = {
        0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV",
        6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII",
    }
    base = (deg_min if is_min_key else deg_maj).get(rel, "I")
    q = normalize_quality(quality)

    if q in ("m", "m7", "mMaj7", "dim", "dim7", "m7b5"):
        base = base.lower()

    # Quality marker
    q_mark = ""
    if q == "dim":
        q_mark = "°"
    elif q == "dim7":
        q_mark = "°"
    elif q == "m7b5":
        q_mark = "ø"
    elif q == "aug":
        q_mark = "+"
    elif q == "maj7":
        q_mark = "maj"
    elif q == "sus4":
        q_mark = "sus4"
    elif q == "sus2":
        q_mark = "sus2"

    # Figured-bass inversion suffix from bass interval above root
    iv = (int(bass_pc) - int(root_pc)) % 12
    is_sev = q in ("7", "maj7", "m7", "m7b5", "dim7", "mMaj7")
    if is_sev:
        if iv == 0:
            fig = "7"
        elif iv in (3, 4):
            fig = "65"
        elif iv in (6, 7, 8):
            fig = "43"
        elif iv in (9, 10, 11):
            fig = "42"
        else:
            fig = "7"
    else:
        if iv == 0:
            fig = ""
        elif iv in (3, 4):
            fig = "6"
        elif iv in (6, 7, 8):
            fig = "64"
        else:
            fig = ""

    # Preserve valid secondary-target suffix like /V, /ii, /iii if present in hint
    m_sec = re.search(r"/([#b]?[IViv]+)\b", hl)
    sec = f"/{m_sec.group(1)}" if (m_sec and m_sec.group(1) not in ("I", "i") and q in ("7", "dim7", "m7b5", "dim")) else ""

    out = f"{base}{q_mark}{fig}{sec}"
    return out if is_canonical_roman(out) else f"{base}{q_mark}{fig}"


def normalize_harmony_event(ev: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a harmony event with canonical chord_symbol, roman, quality, root_pc, bass_pc."""
    out = dict(ev)
    raw_sym = str(out.get("chord_symbol") or out.get("symbol") or "").strip()
    norm_sym = normalize_chord_symbol(raw_sym)
    if norm_sym:
        out["chord_symbol"] = norm_sym
        if "symbol" in out:
            out["symbol"] = norm_sym

    raw_rom = str(out.get("roman") or "").strip()
    norm_rom = normalize_roman(raw_rom)

    out["quality"] = normalize_quality(str(out.get("quality") or ""), norm_sym)

    # Sync root_pc / bass_pc / inversion when parseable from canonical symbol
    if norm_sym and not _is_scale_or_non_chord(norm_sym):
        parts = norm_sym.split("/", 1)
        m_r = re.match(r"^([A-G][#b]{0,2})", parts[0])
        if m_r and m_r.group(1) in PC_MAP:
            rpc = PC_MAP[m_r.group(1)]
            out["root_pc"] = rpc
            if len(parts) == 2 and parts[1] in PC_MAP:
                bpc = PC_MAP[parts[1]]
            else:
                bpc = rpc
            out["bass_pc"] = bpc
            if bpc == rpc:
                out["inversion"] = 0
            elif out.get("inversion", 0) == 0:
                out["inversion"] = 1

    # Enforce canonical Roman numeral (deriving cleanly from root/quality/bass/key if raw roman had custom notation)
    if norm_sym and not _is_scale_or_non_chord(norm_sym):
        if is_canonical_roman(norm_rom):
            final_rom = norm_rom
        elif "root_pc" in out and "key_pc" in out:
            final_rom = derive_canonical_roman(
                int(out["root_pc"]),
                str(out["quality"]),
                int(out.get("bass_pc", out["root_pc"])),
                int(out["key_pc"]),
                str(out.get("key_mode") or "major"),
                hint_roman=raw_rom,
            )
        else:
            final_rom = norm_rom
        if final_rom:
            out["roman"] = final_rom
            out["degree"] = final_rom
    elif norm_rom:
        out["roman"] = norm_rom
        if "degree" in out and (not out["degree"] or out["degree"] == raw_rom):
            out["degree"] = norm_rom

    return out
