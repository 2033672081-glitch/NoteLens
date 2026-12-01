"""Mask musical symbols and extract score text roles for Copista via RapidOCR."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from PIL import Image


_RAPID_OCR: Any = None

_TEMPO_WORDS = {
    "allegro", "allegretto", "andante", "andantino", "adagio", "largo", "larghetto",
    "lento", "moderato", "presto", "prestissimo", "vivace", "grazioso", "maestoso",
    "scherzo", "tempo", "a tempo", "rit", "ritardando", "rall", "rallentando",
    "accel", "accelerando", "stringendo", "meno", "piu", "mosso", "animato",
}

_EXPR_WORDS = {
    "cresc", "crescendo", "decresc", "decrescendo", "dim", "diminuendo", "dolce",
    "espress", "espressivo", "cantabile", "legato", "staccato", "marcato",
    "molto", "poco", "sempre", "simile", "subito", "tenuto", "sostenuto",
    "tranquillo", "con", "brio", "fuoco", "grazia", "leggiero", "pesante",
}

_MASK_PREFIXES = (
    "note", "rest", "clef", "accid", "barline", "beam", "stem", "flag",
    "wedge", "dyn", "artic", "ornament", "tuplet", "octave",
    "brace", "bracket", "dot", "ledger",
)

_TEMPO_BPM: dict[str, int] = {
    "allegro": 120,
    "allegretto": 108,
    "andante": 80,
    "andantino": 88,
    "adagio": 60,
    "largo": 50,
    "larghetto": 58,
    "lento": 56,
    "moderato": 96,
    "presto": 168,
    "prestissimo": 188,
    "vivace": 140,
    "grazioso": 92,
    "maestoso": 84,
}

_TEMPO_TERMS = [
    "Allegro", "Allegretto", "Andante", "Andantino", "Adagio", "Largo", "Larghetto",
    "Lento", "Moderato", "Presto", "Prestissimo", "Vivace", "Grazioso", "grazioso",
    "Maestoso", "Scherzo", "Tempo I", "a tempo", "più lento", "meno mosso",
    "poco meno mosso", "più mosso", "poco più mosso", "poco rit.", "rit.",
    "ritardando", "rall.", "rallentando", "accel.", "accelerando", "stringendo",
    "string.", "allargando", "calando",
]

_TECHNIQUE_TERMS = [
    "pizz.", "arco", "con sordino", "senza sordino", "sul G", "sul D", "sul A",
    "sul ponticello", "col legno", "harm.", "div.", "unis.", "solo", "tutti",
    "marcato", "legato", "staccato", "tenuto", "una corda", "tre corde", "loco",
]

_EXPRESSION_TERMS = [
    "cresc.", "crescendo", "decresc.", "dim.", "diminuendo", "dolce", "espress.",
    "espressivo", "cantabile", "molto", "poco", "sempre", "simile", "subito",
    "sostenuto", "tranquillo", "perdendosi", "con sentimento", "con passione",
    "con fuoco", "con brio", "con grazia", "leggiero", "pesante",
    "smorzando", "morendo",
]

_TEMPO_SET = {t.lower() for t in _TEMPO_TERMS}
_TECHNIQUE_SET = {t.lower() for t in _TECHNIQUE_TERMS}
_EXPRESSION_SET = {t.lower() for t in _EXPRESSION_TERMS}

_CANONICAL_MUSIC_TERMS = _TEMPO_TERMS + _TECHNIQUE_TERMS + _EXPRESSION_TERMS


def classify_direction_style(text: str) -> tuple[str, dict[str, str] | None]:
    """Strictly dictionary-based classification into tempo / technique / expression / plain."""
    low = re.sub(r"\s+", " ", text).strip().lower()
    if not low:
        return "plain", None

    tokens = set(re.findall(r"[a-zA-ZÀ-ÿ]+", low))
    if low in _TEMPO_SET or low.startswith("tempo ") or (tokens & {w.lower().rstrip(".") for w in _TEMPO_TERMS if " " not in w}):
        for k, bpm in _TEMPO_BPM.items():
            if k in tokens:
                return "tempo", {"tempo": str(bpm)}
        return "tempo", None

    if low in _TECHNIQUE_SET or (tokens & {w.lower().rstrip(".") for w in _TECHNIQUE_TERMS if " " not in w}):
        if "pizz" in tokens:
            return "technique", {"pizzicato": "yes"}
        if "arco" in tokens:
            return "technique", {"pizzicato": "no"}
        return "technique", None

    if low in _EXPRESSION_SET or (tokens & {w.lower().rstrip(".") for w in _EXPRESSION_TERMS if " " not in w}):
        return "expression", None

    return "plain", None


def _correct_music_term(text: str, extra_terms: list[str] | None = None) -> str:
    """Fuzzy-correct italic OCR slips against canonical musical terms."""
    from rapidfuzz import fuzz, process

    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 4 or '"' in cleaned or "[" in cleaned:
        return cleaned

    # Try exact/substring-insensitive match or strip stray leading 'p'/'f' glued from dynamics
    candidates = [cleaned]
    if len(cleaned) > 5 and cleaned[0] in ("p", "f", "i") and cleaned[1:4].lower() in ("con", "men", "oco", "iu"):
        candidates.append(cleaned[1:].lstrip())

    terms = _CANONICAL_MUSIC_TERMS + [t.strip() for t in (extra_terms or []) if t.strip()]
    best_term = cleaned
    best_score = 0.0
    lower_map = {t.lower(): t for t in terms}
    lower_keys = list(lower_map.keys())

    for cand in candidates:
        res = process.extractOne(cand.lower(), lower_keys, scorer=fuzz.ratio)
        if res and res[1] > best_score:
            best_score = res[1]
            best_term = lower_map[res[0]]

    if best_score >= 76.0:
        # Preserve original capitalization style when matching lowercase/titlecase
        if cleaned[0].isupper() and best_term[0].islower():
            return best_term[0].upper() + best_term[1:]
        return best_term
    return cleaned


def _get_ocr():
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def _mask_music_regions(img_rgb: np.ndarray, rd: Any, dets: list[dict]) -> np.ndarray:
    """Paint staff bands and detected musical symbols white so OCR reads only text."""
    masked = img_rgb.copy()
    h, w = masked.shape[:2]

    for st in rd.layout.staves:
        pad_y = max(2, int(0.45 * st.sp))
        pad_x = max(2, int(0.3 * st.sp))
        y0 = max(0, int(st.y0) - pad_y)
        y1 = min(h, int(st.y1) + pad_y)
        x0 = max(0, int(st.x0) - pad_x)
        x1 = min(w, int(st.x1) + pad_x)
        masked[y0:y1, x0:x1] = 255

    for d in dets:
        cls_low = d.get("cls", "").lower()
        if not cls_low.startswith(_MASK_PREFIXES):
            continue
        x0, y0, x1, y1 = d["xyxy"]
        x0_i, y0_i = max(0, int(x0) - 2), max(0, int(y0) - 2)
        x1_i, y1_i = min(w, int(x1) + 2), min(h, int(y1) + 2)
        masked[y0_i:y1_i, x0_i:x1_i] = 255

    return masked


def _letter_ratio(text: str) -> float:
    letters = sum(1 for ch in text if ch.isalpha())
    non_space = sum(1 for ch in text if not ch.isspace())
    return letters / max(1, non_space)


def _classify_direction_role(text: str) -> str:
    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if tokens & _TEMPO_WORDS:
        return "tempo"
    if tokens & _EXPR_WORDS:
        return "expression"
    return "words"


def _merge_syllable_directions(
    dir_items: list[dict],
    sp_med: float,
    extra_terms: list[str] | None = None,
) -> list[dict]:
    """Merge horizontally aligned split-syllable words (e.g. cre - scen - do -> crescendo)."""
    if len(dir_items) <= 1:
        return dir_items

    _SPLIT_SYLLABLES = {
        "cre", "cres", "scen", "scend", "do", "du", "cen",
        "di", "mi", "nu", "en", "rit", "ar", "dan", "ral", "len", "tan",
        "ac", "cel", "e", "ran", "string", "per", "den", "si",
    }

    sorted_items = sorted(dir_items, key=lambda d: (round(d["xyxy"][1] / max(1.0, sp_med)), d["xyxy"][0]))
    used = [False] * len(sorted_items)
    merged: list[dict] = []

    for i, item in enumerate(sorted_items):
        if used[i]:
            continue
        used[i] = True
        chain = [item]
        cur = item
        for j in range(i + 1, len(sorted_items)):
            if used[j]:
                continue
            nxt = sorted_items[j]
            cy_cur = (cur["xyxy"][1] + cur["xyxy"][3]) / 2.0
            cy_nxt = (nxt["xyxy"][1] + nxt["xyxy"][3]) / 2.0
            gap_x = nxt["xyxy"][0] - cur["xyxy"][2]
            if abs(cy_cur - cy_nxt) <= 1.2 * sp_med and -0.5 * sp_med <= gap_x <= 22.0 * sp_med:
                cur_low = cur["text"].lower().rstrip(".")
                nxt_low = nxt["text"].lower().rstrip(".")
                if cur_low in _SPLIT_SYLLABLES or nxt_low in _SPLIT_SYLLABLES:
                    chain.append(nxt)
                    used[j] = True
                    cur = nxt

        if len(chain) == 1:
            merged.append(item)
        else:
            joined = "".join(c["text"].strip("-") for c in chain)
            fixed = _correct_music_term(joined, extra_terms=extra_terms)
            role = _classify_direction_role(fixed)
            x0 = min(c["xyxy"][0] for c in chain)
            y0 = min(c["xyxy"][1] for c in chain)
            x1 = max(c["xyxy"][2] for c in chain)
            y1 = max(c["xyxy"][3] for c in chain)
            merged.append({"text": fixed, "xyxy": [x0, y0, x1, y1], "role": role})

    return merged


_STRONG_FRAGMENT_MAP: dict[str, str] = {
    "ate": "a tempo",
    "a,ten": "a tempo",
    "aten": "a tempo",
    "poc": "poco",
    "ten": "ten.",
    "piz": "pizz.",
    "arc": "arco",
    "ral": "rall.",
}

_CRESC_HIGH = {"cre", "cres", "scen", "cen", "scend", "cresc"}
_CRESC_TAIL = {"do", "du"}
_CRESC_ORDER = {"cre": 0, "cres": 0, "cresc": 0, "cen": 1, "scen": 1, "scend": 1, "do": 2, "du": 2}

_DIM_HIGH = {"dimi", "minu", "nu", "enu", "dim"}
_DIM_TAIL = {"di", "mi", "en"}
_DIM_ORDER = {"dim": 0, "dimi": 0, "di": 0, "mi": 1, "minu": 1, "nu": 2, "en": 3, "enu": 3}

_ISOLATED_NOISE = {"an", "st", "do", "du", "di", "mi", "en"}


def _locate_staff_bar(cx: float, cy: float, rd: Any) -> tuple[int, int, int]:
    """Return (system_idx, staff_idx, bar_idx) for a box center."""
    staves = rd.layout.staves
    if not staves:
        return 0, 0, 0
    staff_idx = min(
        range(len(staves)),
        key=lambda i: max(0.0, staves[i].y0 - cy, cy - staves[i].y1) / max(1.0, staves[i].sp),
    )
    sys_idx = 0
    for s_i, sys_obj in enumerate(rd.layout.systems):
        if staff_idx in sys_obj.staves:
            sys_idx = s_i
            break
    bar_idx = 0
    st = staves[staff_idx]
    for b_i, sym_idx in enumerate(st.bars):
        bx0, _, bx1, _ = rd.layout.syms[sym_idx].box
        if bx0 <= cx <= bx1:
            bar_idx = b_i
            break
        if cx > bx1:
            bar_idx = b_i
    return sys_idx, staff_idx, bar_idx


def _collect_dyn_x_by_staff(rd: Any, dets: list[dict]) -> dict[int, list[float]]:
    """Collect x-centers of detected dynamics (f/p/fz/etc.) per staff."""
    staves = rd.layout.staves
    dyn_x: dict[int, list[float]] = {}
    if not staves:
        return dyn_x
    for d in dets:
        if not d.get("cls", "").lower().startswith("dyn"):
            continue
        x0, y0, x1, y1 = d["xyxy"]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        st_idx = min(
            range(len(staves)),
            key=lambda i: max(0.0, staves[i].y0 - cy, cy - staves[i].y1) / max(1.0, staves[i].sp),
        )
        dyn_x.setdefault(st_idx, []).append(cx)
    return dyn_x


def _apply_strong_term_detection(
    dir_items: list[dict],
    rd: Any,
    dets: list[dict],
    max_bars: int = 5,
) -> list[dict]:
    """Strong term mapping + progressive syllable absorption (<= 5 bars, stops at dynamics) + cross-staff alignment."""
    if not dir_items:
        return []

    dyn_x_map = _collect_dyn_x_by_staff(rd, dets)

    annotated: list[dict] = []
    for item in dir_items:
        x0, y0, x1, y1 = item["xyxy"]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        sys_idx, staff_idx, bar_idx = _locate_staff_bar(cx, cy, rd)
        raw_low = item["text"].strip().rstrip(".").lower()

        # Check family membership
        fam = None
        order = -1
        is_high = False
        if raw_low in _CRESC_HIGH or raw_low in _CRESC_TAIL:
            fam = "cresc."
            order = _CRESC_ORDER.get(raw_low, 1)
            is_high = raw_low in _CRESC_HIGH
        elif raw_low in _DIM_HIGH or raw_low in _DIM_TAIL:
            fam = "dim."
            order = _DIM_ORDER.get(raw_low, 1)
            is_high = raw_low in _DIM_HIGH

        annotated.append({
            **item,
            "sys_idx": sys_idx,
            "staff_idx": staff_idx,
            "bar_idx": bar_idx,
            "cx": cx,
            "raw_low": raw_low,
            "fam": fam,
            "order": order,
            "is_high": is_high,
        })

    # Group by (sys_idx, staff_idx) and sort left-to-right
    annotated.sort(key=lambda d: (d["sys_idx"], d["staff_idx"], d["xyxy"][0]))
    used = [False] * len(annotated)
    sys_cresc_x: dict[int, float] = {}
    kept: list[dict] = []

    for i, cur in enumerate(annotated):
        if used[i]:
            continue
        used[i] = True

        # Non-syllable explicit fragment mapping
        if cur["fam"] is None:
            mapped = _STRONG_FRAGMENT_MAP.get(cur["raw_low"])
            if mapped:
                kept.append({
                    "text": mapped,
                    "xyxy": cur["xyxy"],
                    "role": _classify_direction_role(mapped),
                    "sys_idx": cur["sys_idx"],
                    "fam": None,
                    "is_start": False,
                })
                continue
            if cur["raw_low"] in _ISOLATED_NOISE:
                continue
            kept.append({
                "text": cur["text"],
                "xyxy": cur["xyxy"],
                "role": cur["role"],
                "sys_idx": cur["sys_idx"],
                "fam": None,
                "is_start": False,
            })
            continue

        # Syllable family chain absorption
        fam = cur["fam"]
        chain = [cur]
        last = cur
        staff_dyns = dyn_x_map.get(cur["staff_idx"], [])

        for j in range(i + 1, len(annotated)):
            if used[j]:
                continue
            nxt = annotated[j]
            if nxt["sys_idx"] != cur["sys_idx"] or nxt["staff_idx"] != cur["staff_idx"]:
                continue
            if nxt["fam"] != fam:
                continue
            if nxt["bar_idx"] - cur["bar_idx"] > max_bars:
                break
            # Stop if syllable order restarts (e.g. a new 'cre' after 'scen')
            if nxt["order"] <= last["order"] and nxt["order"] == 0:
                break
            # Stop if a dynamic symbol sits between last and nxt
            if any(last["cx"] < dx < nxt["cx"] for dx in staff_dyns):
                break
            chain.append(nxt)
            used[j] = True
            last = nxt

        has_high = any(c["is_high"] for c in chain)
        if not has_high:
            # Isolated low-signal tail like standalone 'du' / 'mi' -> drop
            continue

        is_true_start = any(c["order"] == 0 for c in chain)
        if fam == "cresc." and is_true_start:
            prev_x = sys_cresc_x.get(cur["sys_idx"])
            if prev_x is None or cur["xyxy"][0] < prev_x:
                sys_cresc_x[cur["sys_idx"]] = cur["xyxy"][0]

        kept.append({
            "text": fam,
            "xyxy": cur["xyxy"],
            "role": "expression",
            "sys_idx": cur["sys_idx"],
            "fam": fam,
            "is_start": is_true_start,
        })

    # Cross-staff alignment: if a staff missed 'cre' and only caught 'scen'/'cen', align x0 to system's 'cre' x0
    result: list[dict] = []
    for item in kept:
        xyxy = list(item["xyxy"])
        if item["fam"] == "cresc." and not item["is_start"]:
            anchor_x = sys_cresc_x.get(item["sys_idx"])
            if anchor_x is not None and anchor_x < xyxy[0]:
                w_box = xyxy[2] - xyxy[0]
                xyxy[0] = anchor_x
                xyxy[2] = anchor_x + w_box
        result.append({"text": item["text"], "xyxy": xyxy, "role": item["role"]})

    return result


def extract_page_texts(
    image: Image.Image,
    rd: Any,
    dets: list[dict],
    page_no: int = 1,
    extra_terms: list[str] | None = None,
    merge_hyphenated_syllables: bool = False,
    strong_term_detection: bool = False,
) -> list[dict]:
    """Run masked RapidOCR and assign Copista text roles (pgHead_*, label, tempo, words)."""
    rgb = np.asarray(image.convert("RGB"))
    masked = _mask_music_regions(rgb, rd, dets)

    ocr = _get_ocr()
    result, _ = ocr(masked)
    if not result:
        return []

    staves = rd.layout.staves
    if not staves:
        return []

    h, w = rgb.shape[:2]
    first_st = min(staves, key=lambda s: s.y0)
    last_st = max(staves, key=lambda s: s.y1)
    sp_med = float(np.median([s.sp for s in staves]))
    sys0_idx = rd.layout.systems[0].staves[0] if rd.layout.systems else 0
    sys0_last_idx = rd.layout.systems[0].staves[-1] if rd.layout.systems else len(staves) - 1

    header_cands: list[dict] = []
    dir_cands: list[dict] = []
    texts: list[dict] = []

    for box_pts, raw_text, conf in result:
        txt = str(raw_text).strip()
        if len(txt) < 2:
            continue
        xs = [p[0] for p in box_pts]
        ys = [p[1] for p in box_pts]
        x0, y0, x1, y1 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        # Footer (page numbers, publisher lines)
        if y0 > last_st.y1 + 3.0 * sp_med:
            texts.append({"text": txt, "xyxy": [x0, y0, x1, y1], "role": "pgFoot"})
            continue

        # Header above first staff
        if y1 < first_st.y0 - 1.5 * sp_med:
            if _letter_ratio(txt) >= 0.4:
                header_cands.append({
                    "text": txt,
                    "xyxy": [x0, y0, x1, y1],
                    "height": y1 - y0,
                    "cx": cx,
                    "x1": x1,
                })
            continue

        # Part labels to the left of staves
        if x1 <= first_st.x0 + 2.0 * sp_med:
            if _letter_ratio(txt) >= 0.5:
                in_first_sys = staves[sys0_idx].y0 - sp_med <= cy <= staves[sys0_last_idx].y1 + sp_med
                role = "label" if (page_no == 1 and in_first_sys) else "labelAbbr"
                texts.append({"text": txt, "xyxy": [x0, y0, x1, y1], "role": role})
            continue

        # In-score directions / tempo / expression
        if _letter_ratio(txt) < 0.6:
            continue

        near_staff = min(
            staves,
            key=lambda s: max(0.0, s.y0 - cy, cy - s.y1) / max(1.0, s.sp),
        )
        dist_sp = max(0.0, near_staff.y0 - cy, cy - near_staff.y1) / max(1.0, near_staff.sp)
        if dist_sp <= 6.0 and near_staff.x0 - 2 * near_staff.sp <= cx <= near_staff.x1 + 2 * near_staff.sp:
            fixed_txt = _correct_music_term(txt, extra_terms=extra_terms)
            role = _classify_direction_role(fixed_txt)
            dir_cands.append({"text": fixed_txt, "xyxy": [x0, y0, x1, y1], "role": role})

    if strong_term_detection:
        dir_cands = _apply_strong_term_detection(dir_cands, rd, dets, max_bars=5)
    elif merge_hyphenated_syllables:
        dir_cands = _merge_syllable_directions(dir_cands, sp_med, extra_terms=extra_terms)
    texts.extend(dir_cands)

    # Assign pgHead_* roles among top header candidates
    if header_cands:
        header_cands.sort(key=lambda c: c["xyxy"][1])
        # Largest centered item -> pgHead_title (only on page 1 or if tall title like movement header)
        centered = [c for c in header_cands if abs(c["cx"] - w / 2.0) < w * 0.25]
        title_cand = max(centered, key=lambda c: c["height"]) if centered else None

        for c in header_cands:
            if c is title_cand and (page_no == 1 or c["height"] >= 2.0 * sp_med):
                role = "pgHead_title"
            elif c["x1"] > w * 0.72 and c["cx"] > w * 0.65:
                role = "pgHead_composer"
            elif title_cand is not None and c["xyxy"][1] > title_cand["xyxy"][1]:
                role = "pgHead_subtitle"
            else:
                role = "pgHead_title" if page_no == 1 else "words"
            texts.append({"text": c["text"], "xyxy": c["xyxy"], "role": role})

    return texts
