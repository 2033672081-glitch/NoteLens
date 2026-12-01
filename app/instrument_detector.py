"""Smart instrument auto-detection using left-margin OCR, multilingual/abbreviation dictionary,
clef constraints, popularity ranking, and first-page-to-fullest-page sequence alignment."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz

from app.gm_instruments import INSTRUMENT_PRESETS

_PRESET_BY_KEY: dict[str, dict[str, Any]] = {p["key"]: p for p in INSTRUMENT_PRESETS}

_SINGLE_TO_GRAND_MAP: dict[str, str] = {
    "gm_001_piano": "piano",
    "gm_002_bright_piano": "piano",
    "gm_003_elec_grand": "mx_ep_grand",
    "gm_005_ep1": "mx_ep_grand",
    "gm_006_ep2": "mx_ep_grand",
    "mx_harp_single": "harp",
    "mx_harp_1staff": "harp",
    "mx_double_action_harp": "harp",
    "gm_047_harp": "harp",
    "gm_009_celesta": "celesta",
    "gm_007_harpsichord": "harpsichord",
    "gm_017_drawbar_organ": "organ",
    "gm_018_perc_organ": "organ",
    "gm_019_rock_organ": "organ",
    "gm_020_church_organ": "organ",
    "mx_positiv_organ": "organ",
    "gm_021_reed_organ": "mx_harmonium_grand",
    "gm_022_accordion": "mx_accordion_grand",
    "gm_024_tango_accordion": "mx_accordion_grand",
    "gm_013_marimba": "marimba",
    "mx_marimbaphone": "marimba",
    "mx_bass_marimba": "marimba",
}

# Popularity tier: lower number = more common orchestral/band workhorse.
_TIER1_KEYS = {
    "piano", "gm_001_piano", "harp", "mx_harp_single", "celesta", "gm_009_celesta",
    "gm_074_flute", "mx_flute_1", "gm_073_piccolo", "gm_069_oboe", "mx_oboe_1",
    "gm_070_english_horn", "gm_072_clarinet_bb", "mx_clarinet_1", "mx_bass_clarinet_bb",
    "gm_071_bassoon", "mx_bassoon_1", "mx_contrabassoon",
    "horn_f", "gm_061_french_horn", "mx_horn_1_f",
    "trumpet_bb", "gm_057_trumpet", "mx_trumpet_1",
    "gm_058_trombone", "mx_tenor_trombone", "mx_bass_trombone", "gm_059_tuba",
    "gm_048_timpani", "mx_timpani_solo", "percussion_unpitched",
    "gm_041_violin", "mx_violin_1", "mx_violin_2", "gm_042_viola", "gm_043_cello", "gm_044_contrabass",
    "gm_065_soprano_sax", "gm_066_alto_sax", "gm_067_tenor_sax", "gm_068_baritone_sax",
}
_TIER2_KEYS = {
    "clarinet_a", "mx_clarinet_eb", "mx_alto_flute", "mx_cornet_bb", "mx_euphonium",
    "mx_trumpet_c", "gm_010_glockenspiel", "gm_014_xylophone", "gm_012_vibraphone",
    "gm_013_marimba", "gm_015_tubular_bells", "harpsichord", "organ", "gm_020_church_organ",
    "mx_snare_drum", "mx_bass_drum", "mx_crash_cymbals", "mx_triangle", "mx_tambourine",
    "mx_soprano_voice", "mx_alto_voice", "mx_tenor_voice", "mx_bass_voice", "mx_satb_choir",
}


def _popularity_rank(key: str) -> int:
    if key in _TIER1_KEYS:
        return 1
    if key in _TIER2_KEYS:
        return 2
    if key.startswith("gm_"):
        return 4
    return 3


# Multilingual & abbreviation synonym table:
# (pattern_tokens, default_1staff_key, default_2staff_key, family, expected_clefs)
# Ordered from more specific phrases to shorter/generic aliases.
_ALIAS_RULES: list[tuple[tuple[str, ...], str, str | None, str, set[str]]] = [
    # Woodwinds - Flutes
    (("piccolo in db", "piccolo db", "kleine flote in des"), "mx_piccolo_db", None, "ww", {"G2"}),
    (("piccolo", "ottavino", "picc", "kleine flote", "petite flute", "flautin", "短笛"), "gm_073_piccolo", None, "ww", {"G2"}),
    (("alto flute", "flauto contralto", "altflote", "flute en sol", "flute alto", "中音长笛"), "mx_alto_flute", None, "ww", {"G2"}),
    (("bass flute", "flauto basso", "bassflote", "flute basse", "低音长笛"), "mx_bass_flute", None, "ww", {"G2", "F4"}),
    (("contrabass flute", "倍低音长笛"), "mx_contrabass_flute", None, "ww", {"F4", "G2"}),
    (("flute", "flutes", "flauto", "flauti", "flote", "floten", "flauta", "fl", "fls", "flt", "fi 1", "fi i", "fi l", "长笛"), "gm_074_flute", None, "ww", {"G2"}),
    # Woodwinds - Oboes
    (("english horn", "cor anglais", "corno inglese", "englisch horn", "englischhorn", "englishhorn", "eh", "c i", "cor angl", "英国管"), "gm_070_english_horn", None, "ww", {"G2"}),
    (("oboe d amore", "oboe damore", "hautbois d amour", "爱双簧管"), "mx_oboe_damore", None, "ww", {"G2"}),
    (("heckelphone", "黑克尔管"), "mx_heckelphone", None, "ww", {"G2", "F4"}),
    (("oboe", "oboes", "oboi", "hautbois", "hoboe", "hoboen", "ob", "obs", "hb", "双簧管"), "gm_069_oboe", None, "ww", {"G2"}),
    # Woodwinds - Clarinets
    (("contrabass clarinet", "kontrabassklarinette", "clarinette contrebasse", "倍低音单簧管"), "mx_contrabass_clarinet", None, "ww", {"G2", "F4"}),
    (("bass clarinet", "clarinetto basso", "bassklarinette", "clarinette basse", "b cl", "bcl", "b kl", "低音单簧管"), "mx_bass_clarinet_bb", None, "ww", {"G2", "F4"}),
    (("alto clarinet", "altklarinette", "clarinette alto", "中音单簧管"), "mx_alto_clarinet", None, "ww", {"G2"}),
    (("basset horn", "corno di bassetto", "bassetthorn", "巴塞管"), "mx_basset_horn", None, "ww", {"G2", "F4"}),
    (("clarinet in eb", "clarinet eb", "clarinetto in eb", "clarinetti in eb", "klarinette in es", "clarinetto in mib", "petite clarinette", "eb clarinet", "es klarinette"), "mx_clarinet_eb", None, "ww", {"G2"}),
    (("clarinet in a", "clarinet a", "clarinetto in a", "clarinetti in a", "clarinetto in la", "clarinetti in la", "klarinette in a", "clarinette en la", "a clarinet"), "clarinet_a", None, "ww", {"G2"}),
    (("clarinet in c", "clarinet c", "clarinetto in c", "clarinetti in c", "klarinette in c", "clarinetto in do"), "mx_clarinet_c", None, "ww", {"G2"}),
    (("clarinet", "clarinets", "clarinetto", "clarinetti", "klarinette", "klarinetten", "clarinette", "clarinettes", "cl", "cls", "clar", "kl", "单簧管", "黑管"), "gm_072_clarinet_bb", None, "ww", {"G2"}),
    # Woodwinds - Bassoons
    (("contrabassoon", "double bassoon", "controfagotto", "kontrafagott", "contrebasson", "cfg", "kfg", "cbsn", "低音大管", "倍低音大管"), "mx_contrabassoon", None, "ww", {"F4"}),
    (("bassoon", "bassoons", "fagotto", "fagotti", "fagott", "fagotte", "basson", "bassons", "fg", "fag", "bsn", "bn", "大管", "巴松"), "gm_071_bassoon", None, "ww", {"F4", "C4"}),
    # Woodwinds - Saxophones
    (("soprano sax", "sopranosax", "saxofono soprano", "高音萨克斯"), "gm_065_soprano_sax", None, "ww", {"G2"}),
    (("alto sax", "altosax", "altsaxophon", "saxophone alto", "中音萨克斯"), "gm_066_alto_sax", None, "ww", {"G2"}),
    (("tenor sax", "tenorsax", "tenorsaxophon", "saxophone tenor", "次中音萨克斯"), "gm_067_tenor_sax", None, "ww", {"G2"}),
    (("baritone sax", "baritonesax", "baritonsaxophon", "saxophone baryton", "上低音萨克斯"), "gm_068_baritone_sax", None, "ww", {"G2"}),
    (("saxophone", "sax", "萨克斯"), "gm_066_alto_sax", None, "ww", {"G2"}),
    # Brass - Horns
    (("wagner tuba", "wagnertuba", "瓦格纳大号"), "mx_wagner_tuba_f", None, "br", {"G2", "F4"}),
    (("horn in eb", "horn eb", "corno in mib", "horn in es"), "mx_horn_eb", None, "br", {"G2", "F4"}),
    (("horn in d", "horn d", "corno in re"), "mx_horn_d", None, "br", {"G2", "F4"}),
    (("horn in c", "horn c", "corno in do"), "mx_horn_c", None, "br", {"G2", "F4"}),
    (("horn in bb", "horn bb", "horn in b", "corno in sib"), "mx_horn_bb", None, "br", {"G2", "F4"}),
    (("horn", "horns", "french horn", "corno", "corni", "horner", "waldhorn", "cor", "cors", "trompa", "hn", "hns", "hr", "圆号", "法国号"), "horn_f", None, "br", {"G2", "F4"}),
    # Brass - Trumpets & Cornets
    (("piccolo trumpet", "高音小号"), "mx_piccolo_trumpet_bb", None, "br", {"G2"}),
    (("bass trumpet", "低音小号"), "mx_bass_trumpet", None, "br", {"G2", "F4"}),
    (("cornet", "cornetto", "kornett", "短号"), "mx_cornet_bb", None, "br", {"G2"}),
    (("flugelhorn", "flugel horn", "flicorno", "粗管短号"), "mx_flugelhorn", None, "br", {"G2"}),
    (("trumpet in c", "trumpet c", "tromba in do", "trompete in c"), "mx_trumpet_c", None, "br", {"G2"}),
    (("trumpet in d", "trumpet d", "tromba in re", "trompete in d"), "mx_trumpet_d", None, "br", {"G2"}),
    (("trumpet in eb", "trumpet eb", "tromba in mib"), "mx_trumpet_eb", None, "br", {"G2"}),
    (("trumpet", "trumpets", "tromba", "trombe", "trompete", "trompeten", "trompette", "trompettes", "trp", "tpt", "tpts", "tr", "小号"), "trumpet_bb", None, "br", {"G2"}),
    # Brass - Trombones & Tubas
    (("bass trombone", "trombone basso", "bassposaune", "trombone basse", "b trb", "b tb", "低音长号"), "mx_bass_trombone", None, "br", {"F4"}),
    (("alto trombone", "altposaune", "中音长号"), "mx_alto_trombone", None, "br", {"C3", "C4"}),
    (("trombone", "trombones", "tromboni", "posaune", "posaunen", "trb", "tb", "tbs", "pos", "长号"), "gm_058_trombone", None, "br", {"F4", "C4", "C3"}),
    (("euphonium", "上低音号"), "mx_euphonium", None, "br", {"F4", "G2"}),
    (("tuba", "tubas", "basstuba", "kontrabasstuba", "tba", "tu", "大号"), "gm_059_tuba", None, "br", {"F4"}),
    # Percussion
    (("timpani", "timpano", "pauken", "pauke", "timbales", "timb", "timp", "pk", "定音鼓"), "gm_048_timpani", None, "pc", {"F4", "percussion"}),
    (("glockenspiel", "campanelli", "jeu de timbres", "钟琴"), "gm_010_glockenspiel", None, "pc", {"G2"}),
    (("xylophone", "xilofono", "xylophon", "木琴"), "gm_014_xylophone", None, "pc", {"G2"}),
    (("vibraphone", "vibrafono", "颤音琴"), "gm_012_vibraphone", None, "pc", {"G2"}),
    (("marimba", "马林巴"), "gm_013_marimba", "marimba", "pc", {"G2", "F4"}),
    (("tubular bells", "chimes", "campane", "glocken", "cloches", "管钟"), "gm_015_tubular_bells", None, "pc", {"G2"}),
    (("snare drum", "tamburo", "kleine trommel", "caisse claire", "小军鼓"), "mx_snare_drum", None, "pc", {"percussion", "G2"}),
    (("bass drum", "gran cassa", "grosse trommel", "grosse caisse", "大鼓"), "mx_bass_drum", None, "pc", {"percussion", "F4"}),
    (("cymbals", "piatti", "becken", "cymbales", "镲"), "mx_crash_cymbals", None, "pc", {"percussion"}),
    (("triangle", "triangolo", "triangel", "三角铁"), "mx_triangle", None, "pc", {"percussion"}),
    (("tambourine", "tamburello", "schellentrommel", "铃鼓"), "mx_tambourine", None, "pc", {"percussion"}),
    (("percussion", "percussioni", "schlagzeug", "schlagwerk", "batterie", "perc", "打击乐"), "percussion_unpitched", None, "pc", {"percussion", "G2", "F4"}),
    # Keyboard & Harp
    (("celesta", "celeste", "cel", "钢片琴"), "gm_009_celesta", "celesta", "kb", {"G2", "F4"}),
    (("harpsichord", "cembalo", "clavicembalo", "clavecin", "羽管键琴"), "gm_007_harpsichord", "harpsichord", "kb", {"G2", "F4"}),
    (("organ", "organo", "orgel", "orgue", "管风琴"), "gm_020_church_organ", "organ", "kb", {"G2", "F4"}),
    (("piano", "pianoforte", "klavier", "pno", "pf", "钢琴"), "gm_001_piano", "piano", "kb", {"G2", "F4"}),
    (("harp", "arpa", "harfe", "harpe", "hp", "hf", "竖琴"), "gm_047_harp", "harp", "st", {"G2", "F4"}),
    # Strings
    (("violin i", "violino i", "violino 1", "violine 1", "1st violin", "vln i", "vl i", "vl 1", "vin i", "vin 1", "第一小提琴"), "mx_violin_1", None, "st", {"G2"}),
    (("violin ii", "violino ii", "violino 2", "violine 2", "2nd violin", "vln ii", "vl ii", "vl 2", "vin ii", "vin 2", "第二小提琴"), "mx_violin_2", None, "st", {"G2"}),
    (("violin", "violins", "violino", "violini", "violine", "violinen", "geige", "violon", "violons", "vln", "vlns", "vl", "vls", "vin", "小提琴"), "gm_041_violin", None, "st", {"G2"}),
    (("viola", "violas", "viole", "bratsche", "bratschen", "vla", "va", "br", "中提琴"), "gm_042_viola", None, "st", {"C3", "G2"}),
    (("violoncello", "cello", "cellos", "celli", "violoncelli", "violoncelle", "vc", "vlc", "vcl", "大提琴"), "gm_043_cello", None, "st", {"F4", "C4", "G2"}),
    (("contrabass", "double bass", "contrabbasso", "contrabbassi", "kontrabass", "kontrabasse", "contrebasse", "bass", "bassi", "cb", "kb", "db", "低音提琴", "倍大提琴"), "gm_044_contrabass", None, "st", {"F4"}),
    # Vocal
    (("soprano", "sopran", "sopr", "女高音"), "mx_soprano_voice", None, "vo", {"G2"}),
    (("mezzo soprano", "mezzosopran", "女中音"), "mx_mezzo_soprano", None, "vo", {"G2"}),
    (("alto", "alt", "女低音"), "mx_alto_voice", None, "vo", {"G2", "C3"}),
    (("tenor", "tenore", "男高音"), "mx_tenor_voice", None, "vo", {"G2", "C4"}),
    (("baritone", "baritono", "bariton", "男中音"), "mx_baritone_voice", None, "vo", {"F4"}),
    (("choir", "chorus", "coro", "chor", "choeur", "合唱"), "mx_satb_choir", None, "vo", {"G2", "F4"}),
]

_NON_INSTRUMENT_NOISE = {
    "allegro", "andante", "adagio", "largo", "presto", "moderato", "allegretto",
    "vivace", "lento", "grave", "maestoso", "score", "partitura", "tempo",
}


def _normalize_text(raw: str) -> str:
    s = unicodedata.normalize("NFKD", raw or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("♭", "b").replace("♯", "#").replace("'", " ")
    s = re.sub(r"[^\w\u4e00-\u9fff]+", " ", s)
    # Separate CJK characters from adjacent digits/letters (e.g. "长笛1" -> "长笛 1", "F调圆号12" -> "f 调圆号 12")
    s = re.sub(r"([\u4e00-\u9fff])([a-z0-9])", r"\1 \2", s)
    s = re.sub(r"([a-z0-9])([\u4e00-\u9fff])", r"\1 \2", s)
    return " ".join(s.split())


def _is_clef_compatible(preset_key: str, clefs: list[str], expected_clefs: set[str] | None = None) -> bool:
    if not clefs:
        return True
    c_set = set(clefs)
    if expected_clefs and (c_set & expected_clefs):
        return True
    if "percussion" in c_set:
        p = _PRESET_BY_KEY.get(preset_key)
        return bool(p and p["group"] == "percussion")
    return False


def match_instrument_text(
    raw_text: str,
    staves: int,
    clefs: list[str],
    local_abbr_map: dict[str, str] | None = None,
) -> tuple[str | None, float, str]:
    """Match OCR text against local score map, multilingual/abbreviation rules, and 412 presets.

    Returns (preset_key, confidence_0_to_1, match_reason).
    """
    norm = _normalize_text(raw_text)
    if not norm or norm in _NON_INSTRUMENT_NOISE:
        return None, 0.0, ""

    # 1. Check local score abbreviation/full-name inheritance map first
    if local_abbr_map and norm in local_abbr_map:
        k = local_abbr_map[norm]
        p = _PRESET_BY_KEY.get(k)
        if p and p["staves"] == staves:
            return k, 0.96, f"继承首页名称 ({raw_text.strip()})"

    # Remove trailing Roman/Arabic numbers (including "12", "3 4") for base lookup
    norm_no_num = re.sub(r"\b(i{1,3}|iv|i+l+|1l|li|[1-4]+|l)\b", "", norm).strip()
    norm_no_num = " ".join(norm_no_num.split())
    candidates_txt = [norm]
    if norm_no_num and norm_no_num != norm:
        candidates_txt.append(norm_no_num)
    # Also strip Chinese key prefix like "bb 调 " / "f 调 " for base instrument lookup
    norm_no_key = re.sub(r"^(?:[a-g][b#]?\s*)?调\s*", "", norm_no_num).strip()
    if norm_no_key and norm_no_key not in candidates_txt:
        candidates_txt.append(norm_no_key)

    best_key: str | None = None
    best_score = 0.0
    best_reason = ""

    for aliases, k1, k2, _fam, exp_clefs in _ALIAS_RULES:
        target_k = (k2 if (staves == 2 and k2) else k1)
        p = _PRESET_BY_KEY.get(target_k)
        if not p or p["staves"] != staves:
            continue

        # Special disambiguation: "alto" alone with C3 clef is Viola, not Alto voice
        if aliases == ("alto", "alt", "女低音") and "C3" in clefs:
            continue

        alias_best = 0.0
        for txt in candidates_txt:
            for al in aliases:
                if txt == al:
                    alias_best = max(alias_best, 1.0)
                elif len(al) >= 3 and re.search(rf"\b{re.escape(al)}\b", txt):
                    alias_best = max(alias_best, 0.93)
                elif len(txt) >= 3 and len(al) >= 3:
                    ratio = fuzz.ratio(txt, al) / 100.0
                    if ratio >= 0.80:
                        alias_best = max(alias_best, ratio * 0.90)

        if alias_best <= 0.0:
            continue

        clef_ok = _is_clef_compatible(target_k, clefs, exp_clefs)
        score = alias_best + (0.08 if clef_ok else -0.18)
        score -= (_popularity_rank(target_k) - 1) * 0.03
        if score > best_score:
            best_score = score
            best_key = target_k
            best_reason = f"词典匹配 \"{raw_text.strip()}\""

    # 2. Fallback: fuzzy match directly against the 412 preset labels & part_names
    if best_score < 0.72 and len(norm) >= 3:
        for p in INSTRUMENT_PRESETS:
            if p["staves"] != staves:
                continue
            pname = _normalize_text(p["part_name"])
            pabbr = _normalize_text(p["abbr"])
            r_name = fuzz.token_set_ratio(norm, pname) / 100.0
            r_abbr = 1.0 if (pabbr and norm == pabbr) else 0.0
            base = max(r_name * 0.88, r_abbr * 0.86)
            if base < 0.72:
                continue
            score = base - (_popularity_rank(p["key"]) - 1) * 0.04
            if score > best_score:
                best_score = score
                best_key = p["key"]
                best_reason = f"预设匹配 \"{raw_text.strip()}\""

    if best_key and best_score >= 0.65:
        return best_key, min(1.0, round(best_score, 3)), best_reason
    return None, 0.0, ""


def _get_left_margin_ocr_boxes(
    png_path: Path,
    opts: Any,
    page_no: int,
    use_first_system: bool,
    min_expected_parts: int = 0,
) -> list[dict[str, Any]]:
    """Run RapidOCR on the left margin using lightweight staff-row extraction (skipping full note/bar assignment)."""
    from copisteria import front, pipeline as cop_pipe
    from app.percussion_decoder import detect_percussion_bands
    from app.score_text_ocr import _get_ocr

    dets, _, _ = cop_pipe.inputs(png_path)
    im = Image.open(png_path).convert("L")
    arr = np.asarray(im)
    syms = front.merge(dets)
    staves = front._ink_staves(front.unframe(arr), syms)
    if not staves:
        staves = front._staves(syms)
    if not staves:
        return []

    raw_pbands = opts.percussion_bands.get(page_no) or opts.percussion_bands.get(str(page_no)) or []
    manual_pbands = [
        (
            float(b.get("x0", 0.0)) * im.width,
            float(b["y0"]) * im.height,
            float(b.get("x1", 1.0)) * im.width,
            float(b["y1"]) * im.height,
        )
        for b in raw_pbands
    ]

    sps = sorted(st.sp for st in staves)
    med_sp = sps[len(sps) // 2] if sps else 12.0

    # If the page clearly has multiple separate systems (e.g. 2 systems of 9 staves while min_expected_parts=9),
    # split by unusually large vertical gaps and pick the first/largest system.
    sel_staves = list(staves)
    if min_expected_parts > 0 and len(staves) > min_expected_parts + 3 and len(staves) >= 4:
        gaps = [staves[i + 1].y0 - staves[i].y1 for i in range(len(staves) - 1)]
        sorted_gaps = sorted(gaps)
        med_gap = sorted_gaps[len(sorted_gaps) // 2] if sorted_gaps else 0.0
        split_thresh = max(med_gap * 1.85, med_sp * 6.0)
        groups: list[list[Any]] = [[staves[0]]]
        for i, g in enumerate(gaps):
            if g > split_thresh:
                groups.append([staves[i + 1]])
            else:
                groups[-1].append(staves[i + 1])
        if len(groups) > 1:
            sel_staves = groups[0] if use_first_system else max(groups, key=len)

    # Group braced grand-staff pairs when force_split_grand_staves is False
    braces = [s for s in syms if str(s.cls) == "grpSym_brace" and getattr(s, "box", None) is not None]
    entries: list[dict[str, Any]] = []
    brace_seq = 0
    used_idx: set[int] = set()
    for i, st in enumerate(sel_staves):
        if i in used_idx:
            continue
        if i + 1 < len(sel_staves) and (i + 1) not in used_idx:
            st2 = sel_staves[i + 1]
            has_brace = any(
                b.box[1] <= st.mid + st.sp and b.box[3] >= st2.mid - st2.sp
                for b in braces
            )
            if has_brace:
                used_idx.add(i)
                used_idx.add(i + 1)
                if opts.force_split_grand_staves:
                    brace_seq += 1
                    for s_item in (st, st2):
                        entries.append({
                            "y_mid": s_item.mid, "y0": s_item.y0, "y1": s_item.y1, "sp": s_item.sp,
                            "x0": s_item.x0, "staves": 1, "texts": [], "brace_group": brace_seq,
                        })
                else:
                    entries.append({
                        "y_mid": 0.5 * (st.mid + st2.mid),
                        "y0": st.y0,
                        "y1": st2.y1,
                        "sp": st.sp,
                        "x0": min(st.x0, st2.x0),
                        "staves": 2,
                        "texts": [],
                        "brace_group": None,
                    })
                continue
        used_idx.add(i)
        entries.append({
            "y_mid": st.mid, "y0": st.y0, "y1": st.y1, "sp": st.sp,
            "x0": st.x0, "staves": 1, "texts": [], "brace_group": None,
        })

    if opts.enable_percussion or manual_pbands:
        pbands = detect_percussion_bands(dets, staves, im.height, manual_bands=manual_pbands or None)
        for pb in pbands:
            sp_p = pb.get("sp", med_sp)
            pb_yc = pb["y_center"]
            # Deduplicate if lay.staves already captured this same percussion line (e.g. y=2497 vs pb=2495)
            dup_idx = next(
                (i for i, e in enumerate(entries) if abs(e["y_mid"] - pb_yc) <= max(1.8 * sp_p, 0.5 * (pb["y1"] - pb["y0"]))),
                None,
            )
            new_entry = {
                "y_mid": pb_yc, "y0": pb["y0"], "y1": pb["y1"], "sp": sp_p,
                "x0": min((e["x0"] for e in entries), default=im.width * 0.12),
                "staves": 1, "texts": [],
            }
            if dup_idx is not None:
                entries[dup_idx] = new_entry
            else:
                entries.append(new_entry)

    entries.sort(key=lambda e: e["y_mid"])
    if not entries:
        return []

    sp_ref = entries[0]["sp"] or 12.0
    crop_y0 = max(0, int(entries[0]["y0"] - 4.0 * sp_ref))
    crop_y1 = min(im.height, int(entries[-1]["y1"] + 4.0 * sp_ref))
    if crop_y1 <= crop_y0:
        return entries

    # Use median staff x0 (immune to single-staff outliers) and extend up to the leftmost clefs
    x0_sorted = sorted(float(e["x0"]) for e in entries)
    median_x0 = x0_sorted[len(x0_sorted) // 2]
    clef_xs = [
        float(s.box[0])
        for s in syms
        if "clef" in str(s.cls).lower()
        and getattr(s, "box", None) is not None
        and crop_y0 <= 0.5 * (s.box[1] + s.box[3]) <= crop_y1
    ]
    if clef_xs:
        clef_xs.sort()
        median_clef_x0 = clef_xs[len(clef_xs) // 2]
        x_right = int(max(median_x0, min(median_clef_x0 - 6.0, im.width * 0.28)))
    else:
        x_right = int(median_x0 + 2.0 * sp_ref)
    x_right = max(0, min(im.width, x_right))
    if x_right < 24:
        return entries

    gray_full = np.array(im)[crop_y0:crop_y1, 0:x_right]
    # Process in overlapping vertical bands so tall narrow margins don't hit RapidOCR aspect-ratio downscaling
    scale = 1.5 if x_right < 260 else 1.0
    band_h = 1200
    overlap = 180
    ocr = _get_ocr()
    raw_detections: list[tuple[float, str, float]] = []
    gh = gray_full.shape[0]
    y_start = 0
    while y_start < gh:
        y_end = min(gh, y_start + band_h)
        band = gray_full[y_start:y_end, :]
        if scale != 1.0:
            band = cv2.resize(band, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(band, cv2.COLOR_GRAY2RGB)
        res, _ = ocr(rgb)
        if res:
            for box, txt, conf in res:
                if not txt or float(conf) < 0.35:
                    continue
                yc = crop_y0 + y_start + (sum(pt[1] for pt in box) / 4.0) / scale
                t_clean = txt.strip()
                # Deduplicate detections in overlap zones
                if any(t_clean == prev_t and abs(yc - prev_y) <= sp_ref * 1.2 for prev_y, prev_t, _ in raw_detections):
                    continue
                raw_detections.append((yc, t_clean, float(conf)))
        if y_end >= gh:
            break
        y_start = y_end - overlap

    if not raw_detections:
        return entries

    for yc, t_clean, _conf in raw_detections:
        # Attach to closest entry within generous vertical tolerance
        best_e = min(entries, key=lambda e: abs(yc - e["y_mid"]))
        tol = max(2.8 * best_e["sp"], 0.5 * (best_e["y1"] - best_e["y0"]) + 2.5 * best_e["sp"])
        if abs(yc - best_e["y_mid"]) <= tol:
            best_e["texts"].append(t_clean)

        # Also handle shared group label sitting in the gap between two adjacent entries
        for i in range(len(entries) - 1):
            a, b = entries[i], entries[i + 1]
            if a["y1"] - a["sp"] <= yc <= b["y0"] + b["sp"]:
                gap_mid = 0.5 * (a["y1"] + b["y0"])
                if abs(yc - gap_mid) <= 2.2 * max(a["sp"], b["sp"]):
                    if t_clean not in a["texts"]:
                        a["texts"].append(t_clean)
                    if t_clean not in b["texts"]:
                        b["texts"].append(t_clean)

    return entries


def _clef_family(clefs: list[str]) -> str:
    if not clefs:
        return "G"
    c = clefs[0]
    if c == "percussion":
        return "P"
    if c.startswith("F"):
        return "F"
    if c == "C3":
        return "C3"
    if c == "C4":
        return "C4"
    return "G"


def _align_first_to_fullest(
    first_rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
) -> dict[int, int]:
    """Monotonic DP alignment from matched first-page rows to fullest-page rows."""
    anchors = [i for i, r in enumerate(first_rows) if r.get("preset")]
    if not anchors or not full_rows:
        return {}

    m, n = len(anchors), len(full_rows)
    dp = [[-1e9] * (n + 1) for _ in range(m + 1)]
    back: dict[tuple[int, int], tuple[int, int, bool]] = {}
    for j in range(n + 1):
        dp[0][j] = 0.0

    for i in range(1, m + 1):
        fr = first_rows[anchors[i - 1]]
        f_fam = _clef_family(fr.get("clefs") or [])
        for j in range(1, n + 1):
            # Option 1: skip full_rows[j-1]
            if dp[i][j - 1] > dp[i][j]:
                dp[i][j] = dp[i][j - 1]
                back[(i, j)] = (i, j - 1, False)
            # Option 2: match anchors[i-1] with full_rows[j-1]
            tr = full_rows[j - 1]
            if fr["staves"] == tr["staves"]:
                t_fam = _clef_family(tr.get("clefs") or [])
                compat = 1.0 if f_fam == t_fam else (-1.5 if {f_fam, t_fam} == {"G", "F"} else 0.1)
                if tr.get("preset") == fr["preset"]:
                    compat += 2.0
                elif tr.get("preset") and tr.get("conf", 0.0) >= 0.68:
                    compat -= 3.0
                cand = dp[i - 1][j - 1] + compat
                if cand > dp[i][j]:
                    dp[i][j] = cand
                    back[(i, j)] = (i - 1, j - 1, True)

    mapping: dict[int, int] = {}
    i, j = m, n
    while i > 0 and j > 0:
        prev = back.get((i, j))
        if not prev:
            break
        pi, pj, matched = prev
        if matched:
            mapping[pj] = anchors[i - 1]
        i, j = pi, pj
    return mapping


def _infer_between_anchors(
    full_rows: list[dict[str, Any]],
    suggestions: dict[str, dict[str, Any]],
    raw_parts: list[dict[str, Any]],
) -> None:
    """Fill unmatched rows sandwiched between confident anchors using orchestral order + clef."""
    n = len(raw_parts)
    for idx, p in enumerate(raw_parts):
        pid = p["id"]
        if pid in suggestions or p["staves"] != 1:
            continue
        clefs = p.get("clefs") or ["G2"]
        fam = _clef_family(clefs)

        prev_key = next((suggestions[raw_parts[k]["id"]]["preset"] for k in range(idx - 1, -1, -1) if raw_parts[k]["id"] in suggestions), None)
        next_key = next((suggestions[raw_parts[k]["id"]]["preset"] for k in range(idx + 1, n) if raw_parts[k]["id"] in suggestions), None)

        inferred: str | None = None
        if prev_key and next_key:
            p_grp = _PRESET_BY_KEY.get(prev_key, {}).get("group", "")
            n_grp = _PRESET_BY_KEY.get(next_key, {}).get("group", "")
            if p_grp == "woodwinds" and n_grp in ("woodwinds", "brass"):
                inferred = "gm_071_bassoon" if fam == "F" else ("gm_072_clarinet_bb" if fam == "G" else None)
            elif p_grp == "brass" and n_grp in ("brass", "strings"):
                if fam == "P":
                    inferred = "gm_048_timpani"
                elif fam in ("F", "C4"):
                    inferred = "gm_058_trombone"
                elif fam == "G":
                    inferred = "trumpet_bb"
            elif p_grp == "strings" and n_grp == "strings" and fam == "C3":
                inferred = "gm_042_viola"

        if inferred:
            suggestions[pid] = {
                "preset": inferred,
                "confidence": 0.68,
                "reason": "按上下声部顺序与谱号推断",
                "ocr_text": "",
            }


def _detect_grand_staff_merges(
    raw_parts: list[dict[str, Any]],
    full_ocr_rows: list[dict[str, Any]],
    suggestions: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    """Actively search upward/downward to pair 1-staff grand-staff parts into 2-staff instruments."""
    n = len(raw_parts)
    merges: list[dict[str, str]] = []
    used: set[int] = set()

    def _pair_score(top_i: int, bot_i: int, grand_preset: str) -> tuple[float, str]:
        if top_i < 0 or bot_i >= n or top_i in used or bot_i in used:
            return -1.0, ""
        p_top, p_bot = raw_parts[top_i], raw_parts[bot_i]
        if p_top.get("staves") != 1 or p_bot.get("staves") != 1:
            return -1.0, ""

        s_top = suggestions.get(p_top["id"]) or {}
        s_bot = suggestions.get(p_bot["id"]) or {}
        k_top = s_top.get("preset")
        k_bot = s_bot.get("preset")
        g_top = _SINGLE_TO_GRAND_MAP.get(k_top or "")
        g_bot = _SINGLE_TO_GRAND_MAP.get(k_bot or "")

        # Protect 5% single-staff exceptions: never merge into a neighbor locked by a different instrument's OCR
        top_locked_other = bool(s_top.get("ocr_text") and float(s_top.get("confidence", 0.0)) >= 0.70 and g_top != grand_preset)
        bot_locked_other = bool(s_bot.get("ocr_text") and float(s_bot.get("confidence", 0.0)) >= 0.70 and g_bot != grand_preset)
        if top_locked_other or bot_locked_other:
            return -1.0, ""

        f_top = _clef_family(p_top.get("clefs") or [])
        f_bot = _clef_family(p_bot.get("clefs") or [])
        if (f_top, f_bot) not in {("G", "F"), ("G", "G"), ("F", "F")}:
            return -1.0, ""

        b_top = full_ocr_rows[top_i].get("brace_group") if top_i < len(full_ocr_rows) else None
        b_bot = full_ocr_rows[bot_i].get("brace_group") if bot_i < len(full_ocr_rows) else None
        same_brace = (b_top is not None and b_top == b_bot)

        score = 0.0
        if same_brace:
            score += 10.0
        if g_top == grand_preset and g_bot == grand_preset:
            score += 5.0
        if (f_top, f_bot) == ("G", "F"):
            score += 3.0
        else:
            score += 1.0
        reason = "花括号/同组双行大谱表自动合并" if same_brace else "上下谱号搜寻双行大谱表合并"
        return score, reason

    for i in range(n):
        if i in used or raw_parts[i].get("staves") != 1:
            continue
        k_i = (suggestions.get(raw_parts[i]["id"]) or {}).get("preset")
        grand_preset = _SINGLE_TO_GRAND_MAP.get(k_i or "")
        if not grand_preset or grand_preset not in _PRESET_BY_KEY:
            continue

        # Prefer downward (i, i+1) over upward (i-1, i) on ties
        s_down, r_down = _pair_score(i, i + 1, grand_preset)
        s_up, r_up = _pair_score(i - 1, i, grand_preset)

        if s_down >= s_up and s_down > 0:
            used.add(i)
            used.add(i + 1)
            merges.append({
                "right": raw_parts[i]["id"],
                "left": raw_parts[i + 1]["id"],
                "preset": grand_preset,
                "reason": r_down,
            })
        elif s_up > 0:
            used.add(i - 1)
            used.add(i)
            merges.append({
                "right": raw_parts[i - 1]["id"],
                "left": raw_parts[i]["id"],
                "preset": grand_preset,
                "reason": r_up,
            })

    merges.sort(key=lambda m: next((idx for idx, p in enumerate(raw_parts) if p["id"] == m["right"]), 0))
    return merges


def detect_instruments_for_job(
    png_paths: list[Path],
    page_summary: list[dict[str, Any]],
    raw_parts: list[dict[str, Any]],
    opts: Any,
) -> dict[str, Any]:
    """Detect instruments for Section B parts by combining first music page and fullest page."""
    if not png_paths or not page_summary or not raw_parts:
        return {"first_page_no": None, "fullest_page_no": None, "suggestions": {}}

    valid_pages = [p for p in page_summary if p.get("part_count", 0) > 0]
    if not valid_pages:
        return {"first_page_no": None, "fullest_page_no": None, "suggestions": {}}

    from app.musicxml_merger import pick_template_page_entry

    first_entry = valid_pages[0]
    full_entry = pick_template_page_entry(valid_pages)
    first_pno = int(first_entry["page_no"])
    full_pno = int(full_entry["page_no"])

    first_ocr_rows = _get_left_margin_ocr_boxes(
        png_paths[first_pno - 1],
        opts,
        first_pno,
        use_first_system=True,
        min_expected_parts=int(first_entry.get("part_count", 0)),
    )
    first_rows: list[dict[str, Any]] = []
    local_abbr_map: dict[str, str] = {}

    for idx, p_meta in enumerate(first_entry.get("parts") or []):
        txts = first_ocr_rows[idx]["texts"] if idx < len(first_ocr_rows) else []
        joined = " ".join(txts)
        clefs = p_meta.get("clefs") or ["G2"]
        staves = int(p_meta.get("staves", 1))
        k, conf, reason = match_instrument_text(joined, staves, clefs)
        if k and joined:
            # Record short token -> exact first-page instrument key for this score
            for tok in _normalize_text(joined).split():
                if len(tok) >= 2:
                    local_abbr_map.setdefault(tok, k)
            local_abbr_map.setdefault(_normalize_text(joined), k)
        first_rows.append({
            "staves": staves, "clefs": clefs, "text": joined,
            "preset": k, "conf": conf, "reason": reason,
        })

    if full_pno == first_pno:
        full_ocr_rows = first_ocr_rows
    else:
        full_ocr_rows = _get_left_margin_ocr_boxes(
            png_paths[full_pno - 1],
            opts,
            full_pno,
            use_first_system=False,
            min_expected_parts=int(full_entry.get("part_count", 0)),
        )

    # Guard against row-count mismatch between OCR-detected layout rows and raw_parts
    # (e.g. an extra empty percussion band or omitted rest staff on full_pno).
    if len(full_ocr_rows) > len(raw_parts):
        non_empty = [r for r in full_ocr_rows if r.get("texts")]
        if len(non_empty) >= len(raw_parts):
            full_ocr_rows = non_empty[:len(raw_parts)]

    full_entry_parts = full_entry.get("parts") or []
    full_rows: list[dict[str, Any]] = [
        {
            "id": p_meta["id"],
            "staves": int(p_meta.get("staves", 1)),
            "clefs": p_meta.get("clefs") or ["G2"],
            "text": "",
            "preset": None,
            "conf": 0.0,
            "reason": "",
        }
        for p_meta in raw_parts
    ]

    if len(full_ocr_rows) == len(raw_parts):
        for idx, tr in enumerate(full_rows):
            joined = " ".join(full_ocr_rows[idx]["texts"])
            k, conf, reason = match_instrument_text(joined, tr["staves"], tr["clefs"], local_abbr_map=local_abbr_map)
            tr["text"] = joined
            tr["preset"] = k
            tr["conf"] = conf
            tr["reason"] = reason
    else:
        # Match OCR rows against full_entry_parts first, then align monotonically to raw_parts
        ocr_matched: list[dict[str, Any]] = []
        for idx, r in enumerate(full_ocr_rows):
            joined = " ".join(r.get("texts") or [])
            st = int(r.get("staves", 1))
            cl = (full_entry_parts[idx].get("clefs") if idx < len(full_entry_parts) else None) or ["G2"]
            k, conf, reason = match_instrument_text(joined, st, cl, local_abbr_map=local_abbr_map)
            ocr_matched.append({
                "staves": st, "clefs": cl, "text": joined,
                "preset": k, "conf": conf, "reason": reason,
            })
        aligned_full = _align_first_to_fullest(ocr_matched, full_rows)
        for raw_idx, ocr_idx in aligned_full.items():
            om = ocr_matched[ocr_idx]
            tr = full_rows[raw_idx]
            tr["text"] = om["text"]
            tr["preset"] = om["preset"]
            tr["conf"] = om["conf"]
            tr["reason"] = om["reason"]

    suggestions: dict[str, dict[str, Any]] = {}
    if full_pno != first_pno:
        aligned = _align_first_to_fullest(first_rows, full_rows)
        for full_idx, first_idx in aligned.items():
            fr = first_rows[first_idx]
            tr = full_rows[full_idx]
            tr_locked = bool(tr["preset"] and tr["conf"] >= 0.70)
            same_group = bool(
                tr["preset"]
                and fr["preset"]
                and _PRESET_BY_KEY.get(tr["preset"], {}).get("group") == _PRESET_BY_KEY.get(fr["preset"], {}).get("group")
            )
            # Current fullest page has higher weight; first page only fills empty/low-conf rows or refines key within same group
            if (not tr_locked) or (same_group and fr["conf"] > tr["conf"]):
                tr["preset"] = fr["preset"]
                tr["conf"] = fr["conf"]
                tr["reason"] = f"第 {first_pno} 页 \"{fr['text']}\" 补充匹配"

    for tr in full_rows:
        if tr["preset"]:
            suggestions[tr["id"]] = {
                "preset": tr["preset"],
                "confidence": tr["conf"],
                "reason": tr["reason"],
                "ocr_text": tr["text"],
            }

    _infer_between_anchors(full_rows, suggestions, raw_parts)
    suggested_merges = _detect_grand_staff_merges(raw_parts, full_ocr_rows, suggestions)

    return {
        "first_page_no": first_pno,
        "fullest_page_no": full_pno,
        "suggestions": suggestions,
        "suggested_merges": suggested_merges,
    }


def _dp_align_strips_to_slots(
    page_strips: list[dict[str, Any]],
    target_slots: list[dict[str, Any]],
) -> list[int]:
    """Monotonic 1-to-1 DP aligning a page's strips to configured output target slots."""
    k = len(page_strips)
    m = len(target_slots)
    if k == 0:
        return []
    if m == 0:
        return [-1] * k

    # When k <= m (standard case since target_slots comes from fullest page),
    # never produce -1 (unassigned). Only allow -1 if k > m (user manually deleted slots).
    skip_strip_cost = -2.5 if k > m else -1e6
    skip_target_cost = -4.5 if k > m else -0.2

    dp = [[-1e9] * (m + 1) for _ in range(k + 1)]
    back: dict[tuple[int, int], tuple[int, int, bool]] = {}
    for j in range(m + 1):
        dp[0][j] = j * skip_target_cost

    for i in range(1, k + 1):
        st_info = page_strips[i - 1]
        for j in range(m + 1):
            cand_skip = dp[i - 1][j] + skip_strip_cost
            if cand_skip > dp[i][j]:
                dp[i][j] = cand_skip
                back[(i, j)] = (i - 1, j, False)

        for j in range(1, m + 1):
            # Skip target j-1
            cand_skip_tgt = dp[i][j - 1] + skip_target_cost
            if cand_skip_tgt > dp[i][j]:
                dp[i][j] = cand_skip_tgt
                back[(i, j)] = (i, j - 1, False)

            tgt = target_slots[j - 1]
            score = 1.0
            if int(st_info["staves"]) != int(tgt.get("staves", 1)):
                score -= 2.5
            s_key = st_info.get("preset")
            t_key = tgt.get("preset")
            if s_key and t_key:
                sp_meta = _PRESET_BY_KEY.get(s_key, {})
                tp_meta = _PRESET_BY_KEY.get(t_key, {})
                same_prog_cat = (
                    sp_meta.get("midi_program") is not None
                    and sp_meta.get("midi_program") == tp_meta.get("midi_program")
                    and sp_meta.get("category") == tp_meta.get("category")
                )
                if s_key == t_key or same_prog_cat:
                    score += 12.0 * float(st_info.get("conf", 0.8))
                else:
                    s_grp = sp_meta.get("group")
                    t_grp = tp_meta.get("group")
                    if s_grp and s_grp == t_grp:
                        score += 1.5
                    else:
                        score -= 3.0

            s_fam = _clef_family(st_info.get("clefs") or [])
            t_fam = _clef_family(tgt.get("clefs") or [])
            if s_fam == t_fam:
                score += 1.5
            elif {s_fam, t_fam} == {"G", "F"}:
                score -= 1.5

            # Mild relative vertical position tie-breaker
            pos_diff = abs((i - 1) / max(1, k - 1) - (j - 1) / max(1, m - 1))
            score -= 0.25 * pos_diff
            score = max(-3.5, score)

            cand = dp[i - 1][j - 1] + score
            if cand > dp[i][j]:
                dp[i][j] = cand
                back[(i, j)] = (i - 1, j - 1, True)

    assigned = [-1] * k
    i, j = k, m
    while i > 0 and j >= 0:
        prev = back.get((i, j))
        if not prev:
            break
        pi, pj, matched = prev
        if matched and pj == j - 1 and pi == i - 1:
            assigned[i - 1] = j - 1
        i, j = pi, pj
    return assigned


def auto_align_pages_to_targets(
    png_paths: list[Path],
    page_summary: list[dict[str, Any]],
    target_slots: list[dict[str, Any]],
    target_page_nos: list[int],
    opts: Any,
) -> dict[int, list[int]]:
    """Use left-margin OCR + clef + target instrument presets to assign page strips to output slots."""
    by_pno = {int(p["page_no"]): p for p in page_summary}
    valid_pages = [p for p in page_summary if p.get("part_count", 0) > 0]
    first_pno = int(valid_pages[0]["page_no"]) if valid_pages else 1

    # Build local abbreviation inheritance from first music page
    local_abbr_map: dict[str, str] = {}
    if valid_pages and 1 <= first_pno <= len(png_paths):
        first_parts = valid_pages[0].get("parts") or []
        first_ocr = _get_left_margin_ocr_boxes(
            png_paths[first_pno - 1],
            opts,
            first_pno,
            use_first_system=True,
            min_expected_parts=len(first_parts),
        )
        for idx, p_meta in enumerate(first_parts):
            txts = first_ocr[idx]["texts"] if idx < len(first_ocr) else []
            joined = " ".join(txts)
            k, _, _ = match_instrument_text(joined, int(p_meta.get("staves", 1)), p_meta.get("clefs") or ["G2"])
            if k and joined:
                for tok in _normalize_text(joined).split():
                    if len(tok) >= 2:
                        local_abbr_map.setdefault(tok, k)
                local_abbr_map.setdefault(_normalize_text(joined), k)

    def _process_one_page(pno: int) -> tuple[int, list[int]] | None:
        if pno < 1 or pno > len(png_paths):
            return None
        p_entry = by_pno.get(pno)
        p_parts = (p_entry.get("parts") or []) if p_entry else []
        if not p_parts:
            return None
        ocr_rows = _get_left_margin_ocr_boxes(
            png_paths[pno - 1],
            opts,
            pno,
            use_first_system=(pno == first_pno),
            min_expected_parts=len(p_parts),
        )
        strips_info: list[dict[str, Any]] = [
            {
                "staves": int(p_meta.get("staves", 1)),
                "clefs": p_meta.get("clefs") or ["G2"],
                "text": "",
                "preset": None,
                "conf": 0.0,
            }
            for p_meta in p_parts
        ]
        if len(ocr_rows) == len(p_parts):
            for idx, st_info in enumerate(strips_info):
                joined = " ".join(ocr_rows[idx].get("texts") or [])
                k, conf, _ = match_instrument_text(joined, st_info["staves"], st_info["clefs"], local_abbr_map=local_abbr_map)
                st_info["text"] = joined
                st_info["preset"] = k
                st_info["conf"] = conf
        elif ocr_rows:
            # Align OCR rows to p_parts monotonically by clef/staves so a 1-row mismatch doesn't shift all strings
            ocr_matched: list[dict[str, Any]] = []
            for idx, r in enumerate(ocr_rows):
                joined = " ".join(r.get("texts") or [])
                st = int(r.get("staves", 1))
                cl = (p_parts[idx].get("clefs") if idx < len(p_parts) else None) or ["G2"]
                k, conf, _ = match_instrument_text(joined, st, cl, local_abbr_map=local_abbr_map)
                ocr_matched.append({
                    "staves": st, "clefs": cl, "text": joined,
                    "preset": k, "conf": conf,
                })
            aligned_ocr = _align_first_to_fullest(ocr_matched, strips_info)
            for p_idx, o_idx in aligned_ocr.items():
                om = ocr_matched[o_idx]
                strips_info[p_idx]["text"] = om["text"]
                strips_info[p_idx]["preset"] = om["preset"]
                strips_info[p_idx]["conf"] = om["conf"]
        return pno, _dp_align_strips_to_slots(strips_info, target_slots)

    out: dict[int, list[int]] = {}
    if len(target_page_nos) <= 1:
        for pno in target_page_nos:
            res = _process_one_page(pno)
            if res is not None:
                out[res[0]] = res[1]
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(4, len(target_page_nos))) as pool:
            for res in pool.map(_process_one_page, target_page_nos):
                if res is not None:
                    out[res[0]] = res[1]
    return out
