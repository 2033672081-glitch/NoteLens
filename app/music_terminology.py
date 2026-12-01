"""Comprehensive 5-language (IT / DE / FR / EN / RU) orchestral & chamber music terminology reference
for Step 3 corridor ownership adjudication and downstream notation understanding.

Strict two-gate policy for `EXCLUSIVE_FAMILY_TERMS`:
  Gate 1 (Musical exclusivity): Used ONLY by one instrument family in standard orchestral/chamber notation.
  Gate 2 (Visual distinctiveness): Multi-letter unmistakable text or complex graphic — NEVER single-char
          glyphs easily confused with accents/staccato/noise (e.g., up-bow ∨, down-bow ⊓, *, +, ○).
"""

from __future__ import annotations

from typing import Iterable

# ---------------------------------------------------------------------------
# 1. STRICT SINGLE-FAMILY EXCLUSIVE TERMS (5 languages: IT / DE / FR / EN / RU)
# ---------------------------------------------------------------------------
EXCLUSIVE_FAMILY_TERMS: dict[str, dict[str, tuple[str, ...]]] = {
    "strings": {
        "zh_name": ("弓弦乐器（小/中/大/低音提琴）",),
        "it": (
            "pizz.", "pizzicato", "arco", "col legno", "col legno battuto", "col legno tratto",
            "al tallone", "alla punta", "a mezza arcata", "spicc.", "spiccato", "flautando",
            "flautato", "martellato", "gettato", "sul G", "sul D", "sul A", "sul E", "sul C",
            "corda vuota", "sulla corda", "staccato volante", "louré", "portato", "bariolage",
        ),
        "de": (
            "gezupft", "gestrichen", "mit Bogen", "mit Holz", "mit dem Holz", "mit der Bogenstange",
            "am Frosch", "an der Spitze", "Mitte des Bogens", "ganzer Bogen", "halber Bogen",
            "spring.", "springend", "Springbogen", "flötend", "Bogenwechsel",
            "G-Saite", "D-Saite", "A-Saite", "E-Saite", "C-Saite", "auf derselben Saite",
            "knallendes Pizz.",
        ),
        "fr": (
            "pincé", "archet", "avec l'archet", "avec le bois", "du bois de l'archet",
            "au talon", "à la pointe", "au milieu", "sautillé", "jeté", "ricochet",
            "détaché", "martelé", "collé", "flûté", "coup d'archet",
            "sur la corde de sol", "sur la corde de ré", "sur la corde de la", "sur la corde de mi",
        ),
        "en": (
            "with the bow", "with the wood", "at the frog", "at the heel", "at the tip",
            "at the point", "middle of bow", "whole bow", "snap pizz.", "Bartók pizz.",
            "on the G string", "on the D string", "on the A string", "on the E string",
        ),
        "ru": (
            "пиццикато", "щипком", "смычком", "древком", "тростью", "древком смычка",
            "у колодки", "у колодочки", "концом смычка", "серединой смычка", "целым смычком",
            "прыгающим смычком", "бросковым штрихом", "на струне соль", "на струне ре",
            "на струне ля", "на струне ми", "на струне до",
        ),
    },
    "brass": {
        "zh_name": ("铜管乐器（圆号/小号/长号/大号）",),
        "it": (
            "chiuso", "campane in aria", "suoni chiusi", "sordina metallica",
            "gliss. con coulisse",
        ),
        "de": (
            "gestopft", "stark gestopft", "halbgestopft", "schmetternd", "blechern",
            "Schalltrichter auf", "Schalltrichter in die Höhe", "Stürze hoch",
            "Holzdämpfer", "Metalldämpfer", "mit Zug",
        ),
        "fr": (
            "bouché", "sons bouchés", "cuivré", "bouché-cuivré", "pavillons en l'air",
            "sourdine sèche", "sourdine bol", "sourdine wah-wah",
        ),
        "en": (
            "stopped", "hand-stopped", "half-stopped", "brassy", "bells up",
            "straight mute", "cup mute", "harmon mute", "bucket mute", "plunger", "wah-wah",
            "slide gliss.",
        ),
        "ru": (
            "закрыто", "закрытым звуком", "раструбы вверх", "металлическим звуком",
            "медный звук", "кулисой",
        ),
    },
    "woodwinds": {
        "zh_name": ("木管乐器（长笛/双簧管/单簧管/巴松）",),
        "it": (
            "colpo di chiave", "suono d'aria", "suono eolico",
        ),
        "de": (
            "Klappengeräusch", "Klappenschlag", "Luftgeräusch", "Blasgeräusch",
        ),
        "fr": (
            "bruit de clés", "claquement de clés", "son éolien", "son d'air",
        ),
        "en": (
            "key clicks", "jet whistle", "air sound", "breath tone", "slap tongue", "reed only",
        ),
        "ru": (
            "стук клапанов", "шум воздуха", "слэп",
        ),
    },
    "keyboard": {
        "zh_name": ("键盘乐器（钢琴/钢片琴/管风琴）",),
        "it": (
            "Ped.", "con Ped.", "senza Ped.", "una corda", "u.c.", "tre corde", "t.c.",
            "tutte le corde", "m.d.", "m.s.", "mano destra", "mano sinistra",
        ),
        "de": (
            "mit Pedal", "ohne Pedal", "mit Verschiebung", "ohne Verschiebung",
            "r.H.", "l.H.", "rechte Hand", "linke Hand",
            "Hauptwerk", "Oberwerk", "Schwellwerk", "Positiv", "Manual",
        ),
        "fr": (
            "avec pédale", "sans pédale", "pédale douce", "m.d.", "m.g.",
            "main droite", "main gauche", "Grand-Orgue", "Récit", "Positif",
        ),
        "en": (
            "sustain ped.", "sostenuto ped.", "soft pedal", "R.H.", "L.H.",
            "Great", "Swell", "Choir", "Full Organ", "踏板长折线└────∧────┘",
        ),
        "ru": (
            "педаль", "с педалью", "без педали", "левая педаль", "правая педаль",
            "п.р.", "л.р.", "правой рукой", "левой рукой", "мануал",
        ),
    },
    "harp": {
        "zh_name": ("竖琴",),
        "it": (
            "bisbigliando", "bisb.", "vicino alla tavola", "suoni soffocati", "pedali",
        ),
        "de": (
            "nahe am Resonanzboden", "flüsternd", "Pedalwechsel", "abdämpfen",
        ),
        "fr": (
            "près de la table", "p.d.l.t.", "sons étouffés", "étouffez", "effleurez",
            "en harmoniques", "pédales",
        ),
        "en": (
            "near the soundboard", "near the board", "harp pedal diagram (D C B | E F G A)",
        ),
        "ru": (
            "у деки", "у самой деки", "бисбильяндо", "заглушить струны",
        ),
    },
    "guitar": {
        "zh_name": ("吉他/拨弦（曼陀林/鲁特琴）",),
        "it": (
            "rasgueado", "rasg.", "apoyando", "tirando", "tambora", "golpe", "capotasto",
        ),
        "de": (
            "Kapodaster", "mit Plektrum", "Stegnah",
        ),
        "fr": (
            "capodastre", "au médiator",
        ),
        "en": (
            "capo", "with pick", "plectrum", "palm mute", "barre",
        ),
        "ru": (
            "каподастр", "медиатором", "расгеадо", "тамбора",
        ),
    },
    "percussion": {
        "zh_name": ("打击乐器（定音鼓/鼓/锣/木琴/马林巴）",),
        "it": (
            "bacchette dure", "bacchette morbide", "bacchette di legno", "bacchette di feltro",
            "bacchette di spugna", "muta in", "senza corda", "con corda", "sul bordo",
        ),
        "de": (
            "harte Schlägel", "weiche Schlägel", "Filzschlägel", "Holzschlägel",
            "Schwammschlägel", "Paukenschlägel", "Drahtbesen", "umstimmen nach",
            "mit Schnarrsaiten", "ohne Schnarrsaiten", "am Rand", "Fellmitte",
        ),
        "fr": (
            "baguettes dures", "baguettes douces", "baguettes en bois", "baguettes de feutre",
            "baguettes d'éponge", "balais métalliques", "changez en", "avec timbre",
            "sans timbre", "sur le bord", "au centre",
        ),
        "en": (
            "hard mallets", "soft mallets", "medium mallets", "yarn mallets", "felt sticks",
            "wood sticks", "wire brushes", "rimshot", "on the rim", "snares on", "snares off",
            "change to", "choke",
        ),
        "ru": (
            "твердыми палочками", "мягкими палочками", "деревянными палочками",
            "войлочными палочками", "губчатыми палочками", "щетками", "по ободу",
            "со струнами", "без струн", "перестроить на",
        ),
    },
    "vocal": {
        "zh_name": ("人声/合唱",),
        "it": (
            "bocca chiusa", "parlato", "recitando", "quasi parlato", "mormorando",
        ),
        "de": (
            "mit geschlossenem Mund", "gesummt", "Sprechgesang", "Sprechstimme", "gesprochen",
        ),
        "fr": (
            "bouche fermée", "parlé", "mi-parlé", "murmuré",
        ),
        "en": (
            "hummed", "closed mouth", "spoken", "speech-song", "连续歌词文本（谱表下方）",
        ),
        "ru": (
            "с закрытым ртом", "говорком", "речитативом", "шепотом",
        ),
    },
}

# ---------------------------------------------------------------------------
# 2. SHARED MULTI-FAMILY TERMS (5 languages) — NEVER hard-lock to one family!
# ---------------------------------------------------------------------------
SHARED_MULTIFAMILY_TERMS: dict[str, tuple[str, ...]] = {
    "mutes": (
        "con sord.", "con sordino", "senza sord.", "senza sordino", "sord.",
        "mit Dämpfer", "ohne Dämpfer", "gedämpft",
        "avec sourdine", "sans sourdine", "sourd.",
        "muted", "with mute", "mute off", "open",
        "с сурдиной", "без сурдины", "засурдиненно",
    ),
    "division_players": (
        "div.", "divisi", "unis.", "unisono", "a 2", "a 3", "a 4", "1.", "2.", "Solo", "Tutti",
        "geteilt", "get.", "zusammen", "zus.", "zu 2", "zu 3", "alle",
        "divisés", "à l'unisson", "à 2", "à 3", "tous",
        "делится", "в унисон", "все", "соло", "тутти",
    ),
    "shared_techniques": (
        "flz.", "Flatterzunge", "frullato", "flutter-tongue", "фруллато",
        "trem.", "tremolo", "тремоло",
        "gliss.", "glissando", "глиссандо",
        "l.v.", "L.V.", "laissez vibrer", "klingen lassen", "let ring", "не глушить",
        "ord.", "ordinario", "nat.", "naturale", "gewöhnlich", "gew.", "normal", "обычно",
        "sul pont.", "sul ponticello", "sul tasto", "am Steg", "am Griffbrett",
        "sur le chevalet", "sur la touche", "у подставки", "у грифа",
        "harm.", "flageolet", "флажолет",
        "vibrato", "non vibr.", "senza vibr.", "ohne Vibrato", "sans vibrato", "без вибрато",
        "secco", "sec", "trocken", "dry", "сухо",
        "subito", "sub.", "plötzlich", "soudain", "вдруг",
    ),
}

# ---------------------------------------------------------------------------
# 3. DYNAMICS TERMS (5 languages) — Soft weight: instrumental default BELOW,
#    vocal default ABOVE; crowded staves may flip to the opposite side!
# ---------------------------------------------------------------------------
DYNAMICS_TERMS: dict[str, tuple[str, ...]] = {
    "symbols": (
        "pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff",
        "fp", "pf", "sf", "sfz", "sffz", "fz", "rf", "rfz", "rinforzando", "sforzando",
    ),
    "it": (
        "cresc.", "crescendo", "decresc.", "dim.", "diminuendo", "morendo", "calando",
        "smorzando", "perdendosi", "mancando", "estinto", "al niente", "dal niente",
        "meno f", "più f", "più p", "meno p", "sotto voce", "mezza voce",
    ),
    "de": (
        "stärker", "allmählich stärker", "anschwellend", "abschwellend", "leiser",
        "immer leiser", "verklingend", "verlöschend", "sehr leise", "sehr laut",
        "laut", "leise", "schwach", "stark", "kaum hörbar", "abnehmend", "zunehmend",
    ),
    "fr": (
        "en augmentant", "en enflant", "en diminuant", "en s'éloignant", "en mourant",
        "plus doux", "très doux", "moins fort", "plus fort", "perdez", "presque rien",
    ),
    "en": (
        "louder", "softer", "fading", "dying away", "to nothing", "from nothing",
    ),
    "ru": (
        "усиливая", "затихая", "замирая", "тише", "громче", "исчезая", "едва слышно",
    ),
}

# ---------------------------------------------------------------------------
# 4. TEMPO / AGOGIC / EXPRESSION TERMS (5 languages) — Default ABOVE staff
# ---------------------------------------------------------------------------
TEMPO_EXPRESSION_ABOVE_TERMS: dict[str, tuple[str, ...]] = {
    "it": (
        "Largo", "Larghetto", "Lento", "Adagio", "Andante", "Andantino", "Moderato",
        "Allegretto", "Allegro", "Vivace", "Presto", "Prestissimo", "Grave", "Maestoso",
        "rit.", "ritardando", "rall.", "rallentando", "allarg.", "allargando",
        "riten.", "ritenuto", "accel.", "accelerando", "string.", "stringendo",
        "a tempo", "Tempo I", "rubato", "lunga", "G.P.", "attacca", "tacet",
        "espress.", "espressivo", "dolce", "cantabile", "legato", "staccato", "marcato",
        "pesante", "grazioso", "scherzando", "giocoso", "agitato", "appassionato",
        "con fuoco", "con brio", "con moto", "misterioso", "tranquillo", "sostenuto",
        "tenuto", "semplice", "nobile", "furioso", "dolente", "brillante", "leggiero",
    ),
    "de": (
        "Langsam", "Sehr langsam", "Mäßig", "Gemächlich", "Gehend", "Bewegt", "Lebhaft",
        "Rasch", "Schnell", "Sehr schnell", "Durchaus", "Ruhig", "Etwas ruhiger",
        "Etwas breiter", "Breit", "Zurückhaltend", "Langsamer", "Drängend", "Vorwärts",
        "Fließend", "Im Zeitmaß", "Wieder ruhig", "Nicht schleppen", "Nicht eilen",
        "ausdrucksvoll", "innig", "zart", "weich", "gesangvoll", "kräftig", "bestimmt",
        "schwer", "wuchtig", "leicht", "anmutig", "leidenschaftlich", "geheimnisvoll",
        "hervortretend", "hervorhebend", "Hauptstimme", "Nebenstimme", "klagend", "wild", "feurig",
    ),
    "fr": (
        "Lent", "Très lent", "Moins lent", "Plus lent", "Modéré", "Animé",
        "Un peu plus vif", "Vif", "Vite", "Pressez", "En pressant", "En animant",
        "Cédez", "Retenu", "Un peu retenu", "Ralentir", "Sans ralentir", "Au mouvement",
        "Mouvement", "Très calme", "expressif", "très expressif", "doux", "chanté",
        "bien chanté", "marqué", "bien marqué", "lourd", "léger", "gracieux",
        "mystérieux", "calme", "soutenu", "en dehors", "très en dehors", "sans nuances",
        "passionné", "sombre", "brillant", "très rythmé", "libre", "flottant",
    ),
    "en": (
        "Slowly", "Broadly", "Briskly", "Faster", "Slower", "Holding back", "Pushing forward",
        "expressively", "sweetly", "warmly", "boldly", "lightly", "heavily", "mysteriously", "freely",
    ),
    "ru": (
        "Медленно", "Умеренно", "Скоро", "Быстро", "Живо", "Спокойно", "Сдержанно",
        "Замедляя", "Ускоряя", "Оживляя", "В темпе", "Как прежде", "Широко", "Не затягивая",
        "выразительно", "нежно", "певуче", "напевно", "тяжело", "легко", "грациозно",
        "взволнованно", "страстно", "таинственно", "мрачно", "блестяще", "отчетливо",
        "подчеркнуто", "свободно",
    ),
}

# ---------------------------------------------------------------------------
# 5. VISUALLY CONFUSABLE SINGLE GLYPHS — NEVER family-lock!
# ---------------------------------------------------------------------------
CONFUSABLE_SINGLE_GLYPHS_ZH = (
    "上弓 ∨（极易与倒强重音 v / 重音 > 混淆）、下弓 ⊓（易与短括号/断线混淆）、"
    "孤立 *（易与噪点混淆）、+（圆号塞音/弦乐左手拨奏/打击乐闷音共用）、"
    "○（泛音/空弦/圆号开放音共用）、孤立罗马数字（I/II/V）"
)


def _refine_terminology_keys(staff_names: Iterable[str], base_families: Iterable[str]) -> list[str]:
    """Map the actual instruments in a 3-staff window to exact terminology keys
    (splitting `plucked` cleanly into `harp` vs `guitar` so harp terms never fire on guitar!)."""
    keys: list[str] = []
    seen: set[str] = set()

    def _add(k: str) -> None:
        if k in EXCLUSIVE_FAMILY_TERMS and k not in seen:
            seen.add(k)
            keys.append(k)

    for nm in staff_names:
        low = str(nm or "").lower()
        if any(w in low for w in ("harp", "harfe", "harpe", "arpa", "арфа", "竖琴")):
            _add("harp")
        if any(w in low for w in ("guitar", "gitarre", "guitare", "chitarra", "гитара", "mandolin", "mandoline", "lute", "吉他", "曼陀林")):
            _add("guitar")
    for fam in base_families:
        if fam == "plucked":
            # Only add harp/guitar if explicitly matched above; if generic plucked, include both
            if "harp" not in seen and "guitar" not in seen:
                _add("harp")
                _add("guitar")
        else:
            _add(fam)
    return keys


def build_terminology_prompt_block(
    staff_names: Iterable[str],
    base_families: Iterable[str],
) -> str:
    """Build a compact, 5-language (IT/DE/FR/EN/RU) terminology reference block tailored
    ONLY to the instrument families actually present in the current 3-staff window!
    Zero wasted tokens on irrelevant families, full 5-language coverage on relevant ones."""
    keys = _refine_terminology_keys(staff_names, base_families)
    lines: list[str] = []

    if keys:
        lines.append("   - 严格乐器独占术语库（仅覆盖当前三行涉及的乐器族，含意/德/法/英/俄五语；仅当完整拼出才按乐器族锁定）：")
        for k in keys:
            entry = EXCLUSIVE_FAMILY_TERMS[k]
            zh_title = entry["zh_name"][0]
            all_terms: list[str] = []
            for lang in ("it", "de", "fr", "en", "ru"):
                all_terms.extend(entry.get(lang, ()))
            lines.append(f"     * {zh_title}独占：{' / '.join(all_terms)}")

    # Compact 5-language shared-terms guard so VLM never locks cross-family words in DE/FR/RU either!
    shared_mutes = " / ".join(SHARED_MULTIFAMILY_TERMS["mutes"][:12])
    shared_div = " / ".join(SHARED_MULTIFAMILY_TERMS["division_players"][:16])
    shared_tech = " / ".join(SHARED_MULTIFAMILY_TERMS["shared_techniques"][:20])
    lines.append(
        "   - 【严禁按乐器族硬锁的五语共用词与易混单符】（必须靠休止排除、垂直对位与上下文判断）：\n"
        f"     * 跨族共用词：弱音({shared_mutes})；分部({shared_div})；共用技法({shared_tech})。\n"
        f"     * 易混单符：{CONFUSABLE_SINGLE_GLYPHS_ZH}。"
    )
    return "\n".join(lines)


def build_dynamics_and_tempo_multilang_hint() -> str:
    """Compact 5-language recognition hint for dynamics (soft-weight) and tempo/expression (above-staff)."""
    dyn_words = (
        "意:cresc./dim./morendo/calando/smorzando/perdendosi；"
        "德:stärker/leiser/immer leiser/verklingend/anschwellend/schwach/stark；"
        "法:en augmentant/en diminuant/plus doux/moins fort/en mourant；"
        "俄:усиливая/затихая/замирая/тише/громче"
    )
    above_words = (
        "意:Allegro/Andante/rit./accel./a tempo/espress./dolce/cantabile/marcato；"
        "德:Langsam/Mäßig/Lebhaft/Bewegt/Ruhig/Durchaus/Zurückhaltend/Breit/ausdrucksvoll/innig/zart/hervortretend/Hauptstimme；"
        "法:Lent/Moins lent/Modéré/Animé/Cédez/Retenu/En animant/expressif/doux/chanté/marqué/en dehors；"
        "俄:Медленно/Спокойно/Сдержанно/Замедляя/Оживляя/В темпе/выразительно/нежно/певуче"
    )
    return (
        f"   - 力度记号（含字母 pp~ff/sf/fp 及五语渐强渐弱词：{dyn_words}）与叉号（< >）："
        "单行器乐谱常规在谱表下方，但下方太挤时可能改写到上方；人声谱因下方写歌词常规在谱表上方，但上方太挤时可能改写到下方。"
        "因此默认位置作为软权重，先看休止排除、水平起始音对齐与默认侧拥挤程度，再综合默认倾向与纠错经验拍板。\n"
        f"   - 演奏技法/表情/速度/排练文字（含五语常用词：{above_words}）、颤音（tr）、指法、换气号（,）、排练号常规写在对应谱表上方。"
    )


def get_lexicon_stats() -> dict[str, int]:
    """Return total unique term counts across the 5-language built-in lexicon."""
    excl = sum(
        len(v)
        for fam in EXCLUSIVE_FAMILY_TERMS.values()
        for lang, v in fam.items()
        if lang != "zh_name"
    )
    shared = sum(len(v) for v in SHARED_MULTIFAMILY_TERMS.values())
    dyn = sum(len(v) for v in DYNAMICS_TERMS.values())
    above = sum(len(v) for v in TEMPO_EXPRESSION_ABOVE_TERMS.values())
    return {
        "exclusive_family_terms": excl,
        "shared_multifamily_terms": shared,
        "dynamics_terms": dyn,
        "tempo_expression_above_terms": above,
        "total_terms": excl + shared + dyn + above,
    }
