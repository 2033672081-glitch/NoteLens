"""Centralized 10-language i18n engine for NoteLens workbench (UI + backend + external outputs).

Supported languages:
  zh-CN (Simplified Chinese), zh-TW (Traditional Chinese), en (English),
  ja (Japanese), ko (Korean), fr (French), es (Spanish), ru (Russian),
  it (Italian), ar (Arabic, RTL).

Design invariant:
  - MusicXML internal `<part-name>` strictly preserves original score / canonical English names.
  - Web UI, backend progress/error messages, Step 2 Markdown roster reports, Step 4/5 exported
    filename tags, instrument display labels, and Agent final-reply language follow the user's
    selected language (`ui_lang`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCALES_DIR = Path(__file__).resolve().parent / "locales"
DEFAULT_LANG = "zh-CN"

SUPPORTED_LANGUAGES: tuple[dict[str, str], ...] = (
    {"code": "zh-CN", "native_name": "简体中文", "english_name": "Simplified Chinese", "dir": "ltr"},
    {"code": "zh-TW", "native_name": "繁體中文", "english_name": "Traditional Chinese", "dir": "ltr"},
    {"code": "en", "native_name": "English", "english_name": "English", "dir": "ltr"},
    {"code": "ja", "native_name": "日本語", "english_name": "Japanese", "dir": "ltr"},
    {"code": "ko", "native_name": "한국어", "english_name": "Korean", "dir": "ltr"},
    {"code": "fr", "native_name": "Français", "english_name": "French", "dir": "ltr"},
    {"code": "es", "native_name": "Español", "english_name": "Spanish", "dir": "ltr"},
    {"code": "ru", "native_name": "Русский", "english_name": "Russian", "dir": "ltr"},
    {"code": "it", "native_name": "Italiano", "english_name": "Italian", "dir": "ltr"},
    {"code": "ar", "native_name": "العربية", "english_name": "Arabic", "dir": "rtl"},
)

LANG_META: dict[str, dict[str, str]] = {item["code"]: item for item in SUPPORTED_LANGUAGES}

_LANG_ALIASES: dict[str, str] = {
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh_cn": "zh-CN",
    "zh-hans": "zh-CN",
    "zh_hans": "zh-CN",
    "cn": "zh-CN",
    "zh-tw": "zh-TW",
    "zh_tw": "zh-TW",
    "zh-hk": "zh-TW",
    "zh-hant": "zh-TW",
    "zh_hant": "zh-TW",
    "tw": "zh-TW",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "ja": "ja",
    "jp": "ja",
    "ja-jp": "ja",
    "ko": "ko",
    "kr": "ko",
    "ko-kr": "ko",
    "fr": "fr",
    "fr-fr": "fr",
    "es": "es",
    "es-es": "es",
    "ru": "ru",
    "ru-ru": "ru",
    "it": "it",
    "it-it": "it",
    "ar": "ar",
    "ar-sa": "ar",
    "ar-eg": "ar",
}

EXPORT_FILENAME_TAGS: dict[str, dict[str, str]] = {
    "zh-CN": {
        "full_score": "完整总谱",
        "transposing_score": "移调总谱",
        "concert_score": "实音总谱",
        "all_parts": "全部分谱",
        "step4_draft": "第4步初稿",
        "step4_draft_full": "第4步初稿总谱",
        "step4_prefix": "第4步",
        "playback_normalized": "已转回放记号",
        "original_text": "保留原文本",
        "roster_report": "编制名册报告",
    },
    "zh-TW": {
        "full_score": "完整總譜",
        "transposing_score": "移調總譜",
        "concert_score": "實音總譜",
        "all_parts": "全部分譜",
        "step4_draft": "第4步初稿",
        "step4_draft_full": "第4步初稿總譜",
        "step4_prefix": "第4步",
        "playback_normalized": "已轉回放記號",
        "original_text": "保留原文字",
        "roster_report": "編制名冊報告",
    },
    "en": {
        "full_score": "Full_Score",
        "transposing_score": "Transposing_Score",
        "concert_score": "Concert_Score",
        "all_parts": "All_Parts",
        "step4_draft": "Step4_Draft",
        "step4_draft_full": "Step4_Full_Draft",
        "step4_prefix": "Step4",
        "playback_normalized": "Playback_Normalized",
        "original_text": "Original_Text",
        "roster_report": "Score_Roster_Report",
    },
    "ja": {
        "full_score": "フルスコア",
        "transposing_score": "移調スコア",
        "concert_score": "実音スコア",
        "all_parts": "全パート譜",
        "step4_draft": "Step4下書き",
        "step4_draft_full": "Step4総譜下書き",
        "step4_prefix": "Step4",
        "playback_normalized": "再生記号変換済",
        "original_text": "原表記保持",
        "roster_report": "編成表レポート",
    },
    "ko": {
        "full_score": "총보",
        "transposing_score": "이조_총보",
        "concert_score": "실음_총보",
        "all_parts": "전체_파트보",
        "step4_draft": "Step4_초안",
        "step4_draft_full": "Step4_총보초안",
        "step4_prefix": "Step4",
        "playback_normalized": "재생기호변환",
        "original_text": "원문유지",
        "roster_report": "편성표_보고서",
    },
    "fr": {
        "full_score": "Partition_Complete",
        "transposing_score": "Partition_Transpositrice",
        "concert_score": "Partition_En_Ut",
        "all_parts": "Toutes_Les_Parties",
        "step4_draft": "Etape4_Brouillon",
        "step4_draft_full": "Etape4_Conducteur",
        "step4_prefix": "Etape4",
        "playback_normalized": "Lecture_Normalisee",
        "original_text": "Texte_Original",
        "roster_report": "Rapport_Nomenclature",
    },
    "es": {
        "full_score": "Partitura_Completa",
        "transposing_score": "Partitura_Transpositora",
        "concert_score": "Partitura_En_Do",
        "all_parts": "Todas_Las_Particellas",
        "step4_draft": "Paso4_Borrador",
        "step4_draft_full": "Paso4_Partitura_Borrador",
        "step4_prefix": "Paso4",
        "playback_normalized": "Reproduccion_Normalizada",
        "original_text": "Texto_Original",
        "roster_report": "Informe_Instrumentacion",
    },
    "ru": {
        "full_score": "Полная_партитура",
        "transposing_score": "Транспонирующая_партитура",
        "concert_score": "Партитура_in_C",
        "all_parts": "Все_партии",
        "step4_draft": "Шаг4_черновик",
        "step4_draft_full": "Шаг4_партитура",
        "step4_prefix": "Шаг4",
        "playback_normalized": "Воспроизведение_норм",
        "original_text": "Исходный_текст",
        "roster_report": "Отчет_состава",
    },
    "it": {
        "full_score": "Partitura_Completa",
        "transposing_score": "Partitura_Traspositrice",
        "concert_score": "Partitura_In_Do",
        "all_parts": "Tutte_Le_Parti",
        "step4_draft": "Fase4_Bozza",
        "step4_draft_full": "Fase4_Partitura_Bozza",
        "step4_prefix": "Fase4",
        "playback_normalized": "Riproduzione_Norm",
        "original_text": "Testo_Originale",
        "roster_report": "Rapporto_Organico",
    },
    "ar": {
        "full_score": "المدونة_الكاملة",
        "transposing_score": "المدونة_المنقولة",
        "concert_score": "المدونة_بالطبقة_الأصلية",
        "all_parts": "جميع_الأجزاء",
        "step4_draft": "مسودة_المرحلة4",
        "step4_draft_full": "مسودة_المدونة_المرحلة4",
        "step4_prefix": "المرحلة4",
        "playback_normalized": "مع_رموز_التشغيل",
        "original_text": "النص_الأصلي",
        "roster_report": "تقرير_توزيع_الآلات",
    },
}

_CACHE_LOCALES: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_INSTRUMENTS: tuple[float, dict[str, Any]] | None = None


def normalize_lang(lang: str | None, *, fallback_to_config: bool = True) -> str:
    raw = str(lang or "").strip()
    if raw:
        if raw in LANG_META:
            return raw
        low = raw.lower().replace("_", "-")
        if low in _LANG_ALIASES:
            return _LANG_ALIASES[low]
        prefix = low.split("-", 1)[0]
        if prefix in _LANG_ALIASES:
            return _LANG_ALIASES[prefix]
    if fallback_to_config:
        return get_ui_lang()
    return DEFAULT_LANG


def get_lang_meta(lang: str | None = None) -> dict[str, str]:
    code = normalize_lang(lang)
    return dict(LANG_META.get(code, LANG_META[DEFAULT_LANG]))


def get_ui_lang() -> str:
    try:
        from app.llm_config import load_config

        cfg = load_config(mask_key=True)
        raw = str(cfg.get("ui_lang") or "").strip()
        if raw:
            return normalize_lang(raw, fallback_to_config=False)
    except Exception:
        pass
    return DEFAULT_LANG


def set_ui_lang(lang: str) -> str:
    code = normalize_lang(lang, fallback_to_config=False)
    try:
        from app.llm_config import save_config

        save_config({"ui_lang": code})
    except Exception:
        pass
    return code


def _read_json_cached(path: Path, cache: dict[str, tuple[float, dict[str, Any]]]) -> dict[str, Any]:
    if not path.is_file():
        return {}
    mtime = path.stat().st_mtime
    key = str(path)
    hit = cache.get(key)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    cache[key] = (mtime, data)
    return data


def load_locale_bundle(lang: str | None = None) -> dict[str, Any]:
    """Return merged locale bundle for `lang` with fallback chain: lang -> en -> zh-CN."""
    code = normalize_lang(lang)
    base_zh = _read_json_cached(LOCALES_DIR / "zh-CN.json", _CACHE_LOCALES)
    base_en = _read_json_cached(LOCALES_DIR / "en.json", _CACHE_LOCALES)
    cur = _read_json_cached(LOCALES_DIR / f"{code}.json", _CACHE_LOCALES) if code not in ("zh-CN", "en") else (base_zh if code == "zh-CN" else base_en)

    def _merge_dict(section: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for src in (base_zh, base_en, cur):
            sec = src.get(section)
            if isinstance(sec, dict):
                for k, v in sec.items():
                    if isinstance(v, str) and v:
                        out[str(k)] = v
        return out

    patterns: list[list[str]] = []
    seen_pat: set[str] = set()
    for src in (cur, base_en, base_zh):
        ps = src.get("patterns")
        if isinstance(ps, list):
            for item in ps:
                if isinstance(item, list) and len(item) == 2 and item[0] not in seen_pat:
                    seen_pat.add(item[0])
                    patterns.append([str(item[0]), str(item[1])])

    # Auto-append localized instrument & family name patterns (longest zh-CN name first)
    # so dynamic Step 2/3/4/5 unit chips (e.g. "U1 单簧管一声部", "U2 低音单簧管") translate cleanly in all 10 languages.
    if code != "zh-CN":
        inst_data = _load_instruments_dict()
        inst_pairs: list[tuple[str, str]] = []
        skip_generic = {"其他", "其他/杂项", "主唱/人声"}
        for sec_name in ("instruments", "families"):
            sec_map = inst_data.get(sec_name)
            if not isinstance(sec_map, dict):
                continue
            for entry in sec_map.values():
                if not isinstance(entry, dict):
                    continue
                zh_lbl = str(entry.get("zh-CN") or "").strip()
                loc_lbl = str(entry.get(code) or entry.get("en") or "").strip()
                if not zh_lbl or not loc_lbl or zh_lbl in skip_generic or zh_lbl == loc_lbl:
                    continue
                inst_pairs.append((zh_lbl, loc_lbl))
        inst_pairs.sort(key=lambda kv: len(kv[0]), reverse=True)
        for zh_lbl, loc_lbl in inst_pairs:
            pat = re.escape(zh_lbl)
            if pat not in seen_pat:
                seen_pat.add(pat)
                patterns.append([pat, loc_lbl])
        # Seat-number suffixes commonly attached to Chinese instrument labels (e.g. 单簧管一声部 -> Clarinet 1)
        seat_map = (
            [("一声部", "一聲部"), ("二声部", "二聲部"), ("三声部", "三聲部"), ("四声部", "四聲部"), ("五声部", "五聲部"), ("六声部", "六聲部")]
            if code == "zh-TW"
            else [("一声部", " 1"), ("二声部", " 2"), ("三声部", " 3"), ("四声部", " 4"), ("五声部", " 5"), ("六声部", " 6")]
        )
        for zh_s, loc_s in seat_map:
            if zh_s not in seen_pat:
                seen_pat.add(zh_s)
                patterns.append([zh_s, loc_s])

    return {
        "lang": code,
        "meta": get_lang_meta(code),
        "ui": _merge_dict("ui"),
        "phrases": _merge_dict("phrases"),
        "patterns": patterns,
        "backend": _merge_dict("backend"),
        "roster": _merge_dict("roster"),
        "export_tags": export_filename_tags(code),
    }


def _load_instruments_dict() -> dict[str, Any]:
    global _CACHE_INSTRUMENTS
    p = LOCALES_DIR / "instruments.json"
    if not p.is_file():
        return {"instruments": {}, "families": {}}
    mtime = p.stat().st_mtime
    if _CACHE_INSTRUMENTS is not None and _CACHE_INSTRUMENTS[0] == mtime:
        return _CACHE_INSTRUMENTS[1]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {"instruments": {}, "families": {}}
    except Exception:
        data = {"instruments": {}, "families": {}}
    _CACHE_INSTRUMENTS = (mtime, data)
    return data


def tr(key: str, lang: str | None = None, *, section: str = "backend", default: str | None = None, **kwargs: Any) -> str:
    bundle = load_locale_bundle(lang)
    sec = bundle.get(section) if isinstance(bundle.get(section), dict) else {}
    tmpl = sec.get(key)
    if tmpl is None:
        # Also search ui/roster as fallback
        for alt in ("roster", "ui", "backend"):
            asec = bundle.get(alt)
            if isinstance(asec, dict) and key in asec:
                tmpl = asec[key]
                break
    if tmpl is None:
        tmpl = default if default is not None else key
    if kwargs:
        try:
            return str(tmpl).format(**kwargs)
        except Exception:
            return str(tmpl)
    return str(tmpl)


def export_filename_tags(lang: str | None = None) -> dict[str, str]:
    code = normalize_lang(lang)
    return dict(EXPORT_FILENAME_TAGS.get(code, EXPORT_FILENAME_TAGS["en"]))


def translate_family(family: str | None, lang: str | None = None) -> str:
    code = normalize_lang(lang)
    fam = str(family or "other").strip().lower()
    data = _load_instruments_dict()
    fams = data.get("families") or {}
    entry = fams.get(fam) or fams.get("other") or {}
    return str(entry.get(code) or entry.get("en") or fam)


def translate_instrument(name_or_canonical: str | None, lang: str | None = None, *, fallback_zh: str = "") -> str:
    """Translate an instrument name into the user's selected UI/report language.

    Note: NEVER use this to overwrite MusicXML `<part-name>` — MusicXML `<part-name>` stays
    in the original engraved / standard English canonical name.
    """
    raw = str(name_or_canonical or "").strip()
    code = normalize_lang(lang)
    if not raw and not fallback_zh:
        return ""
    data = _load_instruments_dict()
    inst_map = data.get("instruments") or {}

    canonical = ""
    if raw in inst_map:
        canonical = raw
    else:
        try:
            from app.music_instruments import resolve_instrument

            ent = resolve_instrument(raw) or (resolve_instrument(fallback_zh) if fallback_zh else None)
            if ent is not None and ent.canonical_en in inst_map:
                canonical = ent.canonical_en
        except Exception:
            pass

    if canonical:
        entry = inst_map.get(canonical) or {}
        localized = str(entry.get(code) or entry.get("en") or canonical).strip()
        if localized:
            return localized

    if code == "zh-CN" and fallback_zh:
        return fallback_zh
    return raw or fallback_zh


def sanitize_filename_part(s: str) -> str:
    """Keep Unicode letters/digits/underscore/hyphen safe for Windows & cross-platform filenames."""
    out = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(s or "").strip())
    out = re.sub(r"\s+", "_", out).strip("_.")
    return out or "score"


_TRANSPOSE_KEY_LABELS: dict[str, dict[str, str]] = {
    "降B调": {"zh-TW": "降B調", "en": "Bb ", "ja": "B♭ ", "ko": "B♭ ", "fr": "Si♭ ", "es": "Si♭ ", "ru": "in B ", "it": "Si♭ ", "ar": "سي♭ "},
    "降E调": {"zh-TW": "降E調", "en": "Eb ", "ja": "E♭ ", "ko": "E♭ ", "fr": "Mi♭ ", "es": "Mi♭ ", "ru": "in Es ", "it": "Mi♭ ", "ar": "مي♭ "},
    "降A调": {"zh-TW": "降A調", "en": "Ab ", "ja": "A♭ ", "ko": "A♭ ", "fr": "La♭ ", "es": "La♭ ", "ru": "in As ", "it": "La♭ ", "ar": "لا♭ "},
    "降D调": {"zh-TW": "降D調", "en": "Db ", "ja": "D♭ ", "ko": "D♭ ", "fr": "Ré♭ ", "es": "Re♭ ", "ru": "in Des ", "it": "Re♭ ", "ar": "ري♭ "},
    "降G调": {"zh-TW": "降G調", "en": "Gb ", "ja": "G♭ ", "ko": "G♭ ", "fr": "Sol♭ ", "es": "Sol♭ ", "ru": "in Ges ", "it": "Sol♭ ", "ar": "صول♭ "},
    "升F调": {"zh-TW": "升F調", "en": "F# ", "ja": "F♯ ", "ko": "F♯ ", "fr": "Fa♯ ", "es": "Fa♯ ", "ru": "in Fis ", "it": "Fa♯ ", "ar": "فا♯ "},
}

_ROLE_TAG_LABELS: dict[str, dict[str, str]] = {
    "待重扫识别": {"zh-TW": "待重掃辨識", "en": "Pending Rescan", "ja": "再スキャン待ち", "ko": "재스캔 대기", "fr": "À rescanner", "es": "Pendiente", "ru": "На перескан", "it": "Da riscansionare", "ar": "بانتظار إعادة المسح"},
    "未识别": {"zh-TW": "未辨識", "en": "Unidentified", "ja": "未識別", "ko": "미식별", "fr": "Non identifié", "es": "Sin identificar", "ru": "Не определено", "it": "Non identificato", "ar": "غير محدد"},
    "大谱表": {"zh-TW": "大譜表", "en": "Grand", "ja": "大譜表", "ko": "큰보표", "fr": "Grande portée", "es": "Gran pentagrama", "ru": "Акколада", "it": "Doppio rigo", "ar": "مدرج كبير"},
    "上键盘": {"zh-TW": "上鍵盤", "en": "Upper", "ja": "上鍵盤", "ko": "상건반", "fr": "Clavier sup.", "es": "Teclado sup.", "ru": "Верх. ман.", "it": "Tast. sup.", "ar": "لوحة عليا"},
    "下键盘": {"zh-TW": "下鍵盤", "en": "Lower", "ja": "下鍵盤", "ko": "하건반", "fr": "Clavier inf.", "es": "Teclado inf.", "ru": "Нижн. ман.", "it": "Tast. inf.", "ar": "لوحة سفلى"},
    "脚键盘": {"zh-TW": "腳鍵盤", "en": "Pedal", "ja": "ペダル", "ko": "페달", "fr": "Pédalier", "es": "Pedalero", "ru": "Педаль", "it": "Pedaliera", "ar": "دواسة"},
    "手键盘": {"zh-TW": "手鍵盤", "en": "Manual ", "ja": "手鍵盤", "ko": "건반 ", "fr": "Clavier ", "es": "Teclado ", "ru": "Мануал ", "it": "Manuale ", "ar": "لوحة "},
    "右手": {"zh-TW": "右手", "en": "RH", "ja": "右手", "ko": "오른손", "fr": "M.D.", "es": "M.D.", "ru": "Пр.р.", "it": "M.D.", "ar": "يد يمنى"},
    "左手": {"zh-TW": "左手", "en": "LH", "ja": "左手", "ko": "왼손", "fr": "M.G.", "es": "M.I.", "ru": "Лев.р.", "it": "M.S.", "ar": "يد يسرى"},
    "五线": {"zh-TW": "五線", "en": "Staff", "ja": "五線", "ko": "오선", "fr": "Portée", "es": "Pentagrama", "ru": "Нот.стан", "it": "Rigo", "ar": "مدرج"},
    "全休": {"zh-TW": "全休", "en": "Tacet", "ja": "全休", "ko": "전쉼표", "fr": "Tacet", "es": "Tacet", "ru": "Пауза", "it": "Tacet", "ar": "صمت"},
}


def localize_staff_label(label_zh: str, lang: str | None = None) -> str:
    """Translate a Chinese staff/unit label (e.g. `单簧管一声部`, `降B调小号1-2声部`, `钢琴（右手）`)
    into the user's selected UI language for raster overlays (Step 2 numbered pages, Step 3 grid/ghost).

    NEVER use this for MusicXML `<part-name>`.
    """
    raw = str(label_zh or "").strip()
    if not raw:
        return ""
    code = normalize_lang(lang)
    if code == "zh-CN":
        return raw

    out = raw
    # 1. Exact instrument match first (longest zh-CN key first)
    inst_data = _load_instruments_dict()
    inst_pairs: list[tuple[str, str]] = []
    skip_generic = {"其他", "其他/杂项", "主唱/人声"}
    for entry in (inst_data.get("instruments") or {}).values():
        if not isinstance(entry, dict):
            continue
        zh_lbl = str(entry.get("zh-CN") or "").strip()
        loc_lbl = str(entry.get(code) or entry.get("en") or "").strip()
        if zh_lbl and loc_lbl and zh_lbl not in skip_generic:
            inst_pairs.append((zh_lbl, loc_lbl))
    inst_pairs.sort(key=lambda kv: len(kv[0]), reverse=True)
    for zh_lbl, loc_lbl in inst_pairs:
        if zh_lbl in out:
            out = out.replace(zh_lbl, loc_lbl)

    # 2. Transposition key prefixes
    for zh_k, tmap in _TRANSPOSE_KEY_LABELS.items():
        if zh_k in out:
            out = out.replace(zh_k, tmap.get(code, tmap["en"]))
    if code != "zh-TW":
        out = re.sub(r"\b([A-G][b#]?)调", r"\1 ", out)
    else:
        out = re.sub(r"\b([A-G][b#]?)调", r"\1調", out)

    # 3. Seat / voice numbers (一声部..八声部, 1-2声部, 1·2声部)
    if code == "zh-TW":
        out = out.replace("声部", "聲部")
    else:
        cn_seats = [
            ("一声部", " 1"), ("二声部", " 2"), ("三声部", " 3"), ("四声部", " 4"),
            ("五声部", " 5"), ("六声部", " 6"), ("七声部", " 7"), ("八声部", " 8"),
        ]
        for zhs, repl in cn_seats:
            if zhs in out:
                out = out.replace(zhs, repl)
        out = re.sub(r"([0-9][0-9\-·]*)声部", r" \1", out)
        out = out.replace("声部", "")

    # 4. Role tags (RH/LH, Grand, Staff, etc.)
    for zh_r, tmap in _ROLE_TAG_LABELS.items():
        if zh_r in out:
            rep = tmap.get(code, tmap["en"])
            out = out.replace(zh_r, rep)

    # 5. Punctuation spacing cleanup for non-CJK scripts
    if code not in ("zh-TW", "ja"):
        out = (
            out.replace("（", " (")
            .replace("）", ")")
            .replace("·", "·")
        )
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


# Arabic Presentation Forms-B table: char -> (isolated, final, initial, medial)
_AR_FORMS: dict[str, tuple[str, str, str | None, str | None]] = {
    "\u0621": ("\uFE80", "\uFE80", None, None),
    "\u0622": ("\uFE81", "\uFE82", None, None),
    "\u0623": ("\uFE83", "\uFE84", None, None),
    "\u0624": ("\uFE85", "\uFE86", None, None),
    "\u0625": ("\uFE87", "\uFE88", None, None),
    "\u0626": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),
    "\u0627": ("\uFE8D", "\uFE8E", None, None),
    "\u0628": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),
    "\u0629": ("\uFE93", "\uFE94", None, None),
    "\u062A": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),
    "\u062B": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),
    "\u062C": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),
    "\u062D": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),
    "\u062E": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),
    "\u062F": ("\uFEA9", "\uFEAA", None, None),
    "\u0630": ("\uFEAB", "\uFEAC", None, None),
    "\u0631": ("\uFEAD", "\uFEAE", None, None),
    "\u0632": ("\uFEAF", "\uFEB0", None, None),
    "\u0633": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),
    "\u0634": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),
    "\u0635": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),
    "\u0636": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),
    "\u0637": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),
    "\u0638": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),
    "\u0639": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),
    "\u063A": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),
    "\u0640": ("\u0640", "\u0640", "\u0640", "\u0640"),
    "\u0641": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),
    "\u0642": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),
    "\u0643": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),
    "\u0644": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),
    "\u0645": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),
    "\u0646": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),
    "\u0647": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),
    "\u0648": ("\uFEED", "\uFEEE", None, None),
    "\u0649": ("\uFEEF", "\uFEF0", None, None),
    "\u064A": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),
}
_AR_LAM_ALEF: dict[str, tuple[str, str]] = {
    "\u0622": ("\uFEF5", "\uFEF6"),
    "\u0623": ("\uFEF7", "\uFEF8"),
    "\u0625": ("\uFEF9", "\uFEFA"),
    "\u0627": ("\uFEFB", "\uFEFC"),
}
_AR_RE = re.compile(r"[\u0600-\u06FF]")
_AR_TASHKEEL = set("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670")


def _shape_arabic_word(word: str) -> str:
    clean = [ch for ch in word if ch not in _AR_TASHKEEL]
    shaped: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch not in _AR_FORMS:
            shaped.append(ch)
            i += 1
            continue
        prev_joins = False
        if i > 0 and clean[i - 1] in _AR_FORMS:
            prev_joins = _AR_FORMS[clean[i - 1]][2] is not None
        # Lam-Alef ligature
        if ch == "\u0644" and i + 1 < n and clean[i + 1] in _AR_LAM_ALEF:
            lig = _AR_LAM_ALEF[clean[i + 1]]
            shaped.append(lig[1] if prev_joins else lig[0])
            i += 2
            continue
        next_joins = (i + 1 < n) and (clean[i + 1] in _AR_FORMS)
        forms = _AR_FORMS[ch]
        if prev_joins and next_joins and forms[3] is not None:
            shaped.append(forms[3])
        elif prev_joins:
            shaped.append(forms[1])
        elif next_joins and forms[2] is not None:
            shaped.append(forms[2])
        else:
            shaped.append(forms[0])
        i += 1
    return "".join(reversed(shaped))


def shape_pil_text(text: str, lang: str | None = None) -> str:
    """Shape Arabic text for Pillow when libraqm is unavailable, preserving LTR tokens (U1, #1, numbers)."""
    s = str(text or "")
    if not s or not _AR_RE.search(s):
        return s
    try:
        from PIL import features

        if features.check("raqm"):
            return s
    except Exception:
        pass
    # Shape each contiguous Arabic-script segment visually RTL while keeping LTR prefix badges intact
    def _rep_run(m: re.Match) -> str:
        run = m.group(0)
        parts = run.split(" ")
        shaped_parts = [_shape_arabic_word(p) for p in reversed(parts)]
        return " ".join(shaped_parts)

    return re.sub(r"[\u0600-\u06FF]+(?:\s+[\u0600-\u06FF]+)*", _rep_run, s)


def load_pil_font(size: int, lang: str | None = None, *, bold: bool = True):
    """Load an installed system TrueType font matching the script of `lang` for Pillow overlays (Windows / macOS / Linux)."""
    from PIL import ImageFont

    code = normalize_lang(lang)
    sz = max(10, int(size))
    if code == "ja":
        cands = (
            (
                r"C:\Windows\Fonts\YuGothB.ttc",
                r"C:\Windows\Fonts\meiryob.ttc",
                r"C:\Windows\Fonts\msgothic.ttc",
                r"C:\Windows\Fonts\msyhbd.ttc",
                "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/System/Library/Fonts/PingFang.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            )
            if bold
            else (
                r"C:\Windows\Fonts\YuGothM.ttc",
                r"C:\Windows\Fonts\meiryo.ttc",
                r"C:\Windows\Fonts\msgothic.ttc",
                r"C:\Windows\Fonts\msyh.ttc",
                "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/System/Library/Fonts/PingFang.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            )
        )
    elif code == "ko":
        cands = (
            (
                r"C:\Windows\Fonts\malgunbd.ttf",
                r"C:\Windows\Fonts\malgun.ttf",
                r"C:\Windows\Fonts\msyhbd.ttc",
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
                "/System/Library/Fonts/PingFang.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            )
            if bold
            else (
                r"C:\Windows\Fonts\malgun.ttf",
                r"C:\Windows\Fonts\malgunbd.ttf",
                r"C:\Windows\Fonts\msyh.ttc",
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
                "/System/Library/Fonts/PingFang.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            )
        )
    elif code == "ar":
        cands = (
            (
                r"C:\Windows\Fonts\tahomabd.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\tahoma.ttf",
                r"C:\Windows\Fonts\segoeui.ttf",
                "/System/Library/Fonts/GeezaPro.ttc",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            )
            if bold
            else (
                r"C:\Windows\Fonts\tahoma.ttf",
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\segoeui.ttf",
                "/System/Library/Fonts/GeezaPro.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            )
        )
    elif code in ("en", "fr", "es", "ru", "it"):
        cands = (
            (
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\msyhbd.ttc",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            )
            if bold
            else (
                r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\msyh.ttc",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            )
        )
    elif code == "zh-TW":
        cands = (
            (
                r"C:\Windows\Fonts\msjhbd.ttc",
                r"C:\Windows\Fonts\msyhbd.ttc",
                r"C:\Windows\Fonts\simhei.ttf",
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            )
            if bold
            else (
                r"C:\Windows\Fonts\msjh.ttc",
                r"C:\Windows\Fonts\msyh.ttc",
                r"C:\Windows\Fonts\simhei.ttf",
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            )
        )
    else:
        cands = (
            (
                r"C:\Windows\Fonts\msyhbd.ttc",
                r"C:\Windows\Fonts\simhei.ttf",
                r"C:\Windows\Fonts\Dengb.ttf",
                r"C:\Windows\Fonts\msyh.ttc",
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
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/STHeiti Light.ttc",
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/Library/Fonts/Arial Unicode.ttf",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            )
        )
    for fp in cands:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=sz, index=0)
            except Exception:
                try:
                    return ImageFont.truetype(fp, size=sz)
                except Exception:
                    pass
    return ImageFont.load_default()
