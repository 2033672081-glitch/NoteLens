"""Comprehensive 6-language (EN / DE / FR / IT / RU / ZH) orchestral, chamber, band & vocal
instrument name and score-abbreviation master database.

Powers:
  1. Step 2 (`score_roster.py`): VLM left-margin abbreviation recognition (DE/FR/IT/EN/RU),
     player/seat canonicalization, string-group detection, Chinese display naming, and grand-staff pairing.
  2. Step 3 (`score_cropper.py`): Exact instrument-family classification for 5-language terminology injection
     and silent correction memory generalization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentEntry:
    canonical_en: str
    zh: str
    family: str  # woodwinds | brass | percussion | keyboard | harp | guitar | vocal | strings
    names: tuple[str, ...] = ()
    abbrevs: tuple[str, ...] = ()
    is_grand_candidate: bool = False
    string_group: str | None = None


def norm_inst_text(s: str) -> str:
    """Normalize instrument text across Latin (EN/DE/FR/IT), Cyrillic (RU), and CJK (ZH)."""
    t = str(s or "").lower().strip()
    t = (
        t.replace("û", "u")
        .replace("ù", "u")
        .replace("ü", "u")
        .replace("ö", "o")
        .replace("ä", "a")
        .replace("ß", "ss")
        .replace("é", "e")
        .replace("è", "e")
        .replace("ê", "e")
        .replace("à", "a")
        .replace("â", "a")
        .replace("î", "i")
        .replace("ï", "i")
        .replace("ô", "o")
        .replace("ç", "c")
        .replace("ё", "е")
        .replace("♭", "b")
        .replace("♯", "#")
    )
    t = re.sub(r"[^a-z0-9\u0400-\u04ff\u4e00-\u9fff.#+\- ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# Ordered from MOST SPECIFIC (compound names like Contrabass Clarinet, Bass Drum, English Horn)
# to BASE names (Clarinet, Drum, Horn) so substring/phrase matching NEVER collides!
INSTRUMENT_CATALOG: tuple[InstrumentEntry, ...] = (
    # ==================== WOODWINDS ====================
    InstrumentEntry(
        canonical_en="Piccolo",
        zh="短笛",
        family="woodwinds",
        names=(
            "piccolo", "piccolo flute", "kleine flote", "kleine floten", "pikkolo", "piccoloflote",
            "petite flute", "petites flutes", "ottavino", "flauto piccolo",
            "флейта-пикколо", "флейта пикколо", "малая флейта", "пикколо", "短笛",
        ),
        abbrevs=("picc.", "picc", "kl. fl.", "kl.fl.", "kl. fl", "kl.fl", "pet. fl.", "p. fl.", "ott.", "ott", "фл. пикк.", "фл.-пикк.", "пикк."),
    ),
    InstrumentEntry(
        canonical_en="Alto Flute",
        zh="中音长笛",
        family="woodwinds",
        names=(
            "alto flute", "altflote", "flute en sol", "flute alto", "flauto contralto",
            "альтовая флейта", "中音长笛",
        ),
        abbrevs=("a. fl.", "altfl.", "fl. alto", "альт. фл."),
    ),
    InstrumentEntry(
        canonical_en="Bass Flute",
        zh="低音长笛",
        family="woodwinds",
        names=("bass flute", "bassflote", "flute basse", "flauto basso", "басовая флейта", "低音长笛"),
        abbrevs=("b. fl.", "bassfl.", "fl. b."),
    ),
    InstrumentEntry(
        canonical_en="Flute",
        zh="长笛",
        family="woodwinds",
        names=(
            "flute", "flutes", "flote", "floten", "grosse flote", "grosse floten",
            "flauto", "flauti", "grande flute", "флейта", "флейты", "长笛",
        ),
        abbrevs=("fl.", "fl", "gr. fl.", "gr.fl.", "фл.", "фл"),
    ),
    InstrumentEntry(
        canonical_en="Oboe d'amore",
        zh="柔音双簧管",
        family="woodwinds",
        names=("oboe d'amore", "oboe damore", "hautbois d'amour", "hautbois damour", "liebesoboe", "гобой д'амур", "柔音双簧管"),
        abbrevs=("ob. d'am.", "ob. d'a."),
    ),
    InstrumentEntry(
        canonical_en="English Horn",
        zh="英国管",
        family="woodwinds",
        names=(
            "english horn", "cor anglais", "englischhorn", "englisches horn", "englisch horn",
            "corno inglese", "английский рожок", "英国管",
        ),
        abbrevs=("e.h.", "eh.", "eh", "eng. hn.", "engl. hr.", "engl. h.", "c.a.", "cor a.", "cor angl.", "c.i.", "c. ing.", "англ. р.", "англ. рож."),
    ),
    InstrumentEntry(
        canonical_en="Heckelphone",
        zh="赫克尔管",
        family="woodwinds",
        names=("heckelphone", "heckelphon", "baritone oboe", "bass oboe", "геккельфон", "赫克尔管"),
        abbrevs=("heck.", "hklph."),
    ),
    InstrumentEntry(
        canonical_en="Oboe",
        zh="双簧管",
        family="woodwinds",
        names=("oboe", "oboes", "oboen", "hoboe", "hoboen", "hautbois", "oboi", "гобой", "гобои", "双簧管"),
        abbrevs=("ob.", "ob", "hb.", "hb", "htb.", "htb", "hob.", "гоб.", "гоб"),
    ),
    InstrumentEntry(
        canonical_en="Contrabass Clarinet",
        zh="倍低音单簧管",
        family="woodwinds",
        names=(
            "contrabass clarinet", "kontrabassklarinette", "clarinette contrebasse",
            "clarinetto contrabbasso", "контрабас-кларнет", "倍低音单簧管",
        ),
        abbrevs=("cb. cl.", "cbcl.", "kbkl.", "cl. cb."),
    ),
    InstrumentEntry(
        canonical_en="Bass Clarinet",
        zh="低音单簧管",
        family="woodwinds",
        names=(
            "bass clarinet", "bassklarinette", "clarinette basse", "clarinetto basso",
            "бас-кларнет", "басовый кларнет", "低音单簧管",
        ),
        abbrevs=("b. cl.", "b.cl.", "bcl.", "bcl", "bkl.", "bkl", "b.-kl.", "cl. b.", "cl.b.", "cl. basse", "бас-кл.", "б.-кл."),
    ),
    InstrumentEntry(
        canonical_en="Basset Horn",
        zh="巴塞管",
        family="woodwinds",
        names=("basset horn", "bassetthorn", "cor de basset", "corno di bassetto", "бассетгорн", "巴塞管"),
        abbrevs=("bst. hn.", "bthn."),
    ),
    InstrumentEntry(
        canonical_en="Eb Clarinet",
        zh="降E调高音单簧管",
        family="woodwinds",
        names=(
            "eb clarinet", "e-flat clarinet", "clarinet in eb", "clarinet in e-flat", "piccolo clarinet",
            "es-klarinette", "kleine klarinette", "petite clarinette", "clarinetto piccolo",
            "малый кларнет", "高音单簧管", "降e调单簧管",
        ),
        abbrevs=("eb cl.", "es-kl.", "kl. kl.", "pet. cl.", "мал. кл."),
    ),
    InstrumentEntry(
        canonical_en="Clarinet",
        zh="单簧管",
        family="woodwinds",
        names=(
            "clarinet", "clarinets", "klarinette", "klarinetten", "clarinette", "clarinettes",
            "clarinetto", "clarinetti", "кларнет", "кларнеты", "单簧管", "黑管",
        ),
        abbrevs=("cl.", "cl", "clar.", "clar", "kl.", "kl", "klar.", "кл.", "кл"),
    ),
    InstrumentEntry(
        canonical_en="Contrabassoon",
        zh="倍低音巴松",
        family="woodwinds",
        names=(
            "contrabassoon", "double bassoon", "kontrafagott", "contrebasson", "controfagotto",
            "контрафагот", "倍低音巴松", "低音大管",
        ),
        abbrevs=("cbsn.", "c.bsn.", "c. bsn.", "kfg.", "k.-fg.", "kfag.", "c.bn.", "c.fg.", "cfg.", "контрафаг.", "к.-фаг."),
    ),
    InstrumentEntry(
        canonical_en="Bassoon",
        zh="巴松",
        family="woodwinds",
        names=("bassoon", "bassoons", "fagott", "fagotte", "basson", "bassons", "fagotto", "fagotti", "фагот", "фаготы", "巴松", "大管"),
        abbrevs=("bsn.", "bsn", "bn.", "bon.", "bons.", "bons", "fg.", "fg", "fag.", "fag", "фаг.", "фаг"),
    ),
    InstrumentEntry(
        canonical_en="Soprano Saxophone",
        zh="高音萨克斯",
        family="woodwinds",
        names=("soprano saxophone", "soprano sax", "sopransaxophon", "saxophone soprano", "sassofono soprano", "саксофон сопрано", "高音萨克斯"),
        abbrevs=("s. sax.", "s. sx.", "sop. sax."),
    ),
    InstrumentEntry(
        canonical_en="Alto Saxophone",
        zh="中音萨克斯",
        family="woodwinds",
        names=("alto saxophone", "alto sax", "altsaxophon", "saxophone alto", "sassofono contralto", "саксофон альт", "中音萨克斯"),
        abbrevs=("a. sax.", "a. sx.", "alt. sax."),
    ),
    InstrumentEntry(
        canonical_en="Tenor Saxophone",
        zh="次中音萨克斯",
        family="woodwinds",
        names=("tenor saxophone", "tenor sax", "tenorsaxophon", "saxophone tenor", "sassofono tenore", "саксофон тенор", "次中音萨克斯"),
        abbrevs=("t. sax.", "t. sx.", "ten. sax."),
    ),
    InstrumentEntry(
        canonical_en="Baritone Saxophone",
        zh="上低音萨克斯",
        family="woodwinds",
        names=("baritone saxophone", "baritone sax", "baritonsaxophon", "saxophone baryton", "sassofono baritono", "саксофон баритон", "上低音萨克斯"),
        abbrevs=("bar. sax.", "bari. sax.", "b. sx."),
    ),
    InstrumentEntry(
        canonical_en="Saxophone",
        zh="萨克斯",
        family="woodwinds",
        names=("saxophone", "saxophones", "saxophon", "sassofono", "саксофон", "萨克斯"),
        abbrevs=("sax.", "sax", "сакс."),
    ),
    InstrumentEntry(
        canonical_en="Recorder",
        zh="竖笛",
        family="woodwinds",
        names=("recorder", "recorders", "blockflote", "blockfloten", "flute a bec", "flauto dolce", "блокфлейта", "竖笛", "直笛"),
        abbrevs=("rec.", "blfl."),
    ),
    # ==================== BRASS ====================
    InstrumentEntry(
        canonical_en="Wagner Tuba",
        zh="瓦格纳大号",
        family="brass",
        names=("wagner tuba", "wagnertuba", "tenortuba", "tuba wagnerien", "вагнеровская туба", "瓦格纳大号"),
        abbrevs=("w. tba.", "wagnertb."),
    ),
    InstrumentEntry(
        canonical_en="Horn",
        zh="圆号",
        family="brass",
        names=(
            "horn", "horns", "french horn", "waldhorn", "waldhorner", "horner",
            "cor", "cors", "corno", "corni", "валторна", "валторны", "圆号", "法国号",
        ),
        abbrevs=("hn.", "hn", "hrn.", "hrn", "hr.", "hr", "h.", "cor.", "cr.", "cr", "валт.", "валт", "влт."),
    ),
    InstrumentEntry(
        canonical_en="Piccolo Trumpet",
        zh="高音小号",
        family="brass",
        names=("piccolo trumpet", "piccolotrompete", "trompette piccolo", "tromba piccola", "малая труба", "高音小号"),
        abbrevs=("picc. tpt.", "kl. trp."),
    ),
    InstrumentEntry(
        canonical_en="Bass Trumpet",
        zh="低音小号",
        family="brass",
        names=("bass trumpet", "basstrompete", "trompette basse", "tromba bassa", "басовая труба", "低音小号"),
        abbrevs=("b. tpt.", "btrp."),
    ),
    InstrumentEntry(
        canonical_en="Cornet",
        zh="短号",
        family="brass",
        names=("cornet", "cornets", "kornett", "cornet a pistons", "cornetto", "корнет", "корнеты", "短号"),
        abbrevs=("cnt.", "cnt", "cornet.", "к-т."),
    ),
    InstrumentEntry(
        canonical_en="Flugelhorn",
        zh="富鲁格号",
        family="brass",
        names=("flugelhorn", "flugelhorner", "bugle", "flicorno", "флюгельгорн", "富鲁格号"),
        abbrevs=("flgh.", "flh."),
    ),
    InstrumentEntry(
        canonical_en="Trumpet",
        zh="小号",
        family="brass",
        names=("trumpet", "trumpets", "trompete", "trompeten", "trompette", "trompettes", "tromba", "trombe", "труба", "трубы", "小号"),
        abbrevs=("tpt.", "tpt", "trp.", "trp", "tromp.", "tr.", "trbe.", "тр.", "тр"),
    ),
    InstrumentEntry(
        canonical_en="Bass Trombone",
        zh="低音长号",
        family="brass",
        names=("bass trombone", "bassposaune", "trombone basse", "trombone basso", "басовый тромбон", "低音长号"),
        abbrevs=("b. tbn.", "b. trb.", "bpos.", "trb. b."),
    ),
    InstrumentEntry(
        canonical_en="Trombone",
        zh="长号",
        family="brass",
        names=("trombone", "trombones", "posaune", "posaunen", "tromboni", "тромбон", "тромбоны", "长号"),
        abbrevs=("tbn.", "tbn", "trb.", "trb", "trbn.", "pos.", "pos", "тромб.", "трб."),
    ),
    InstrumentEntry(
        canonical_en="Euphonium",
        zh="次中音号",
        family="brass",
        names=("euphonium", "baritone horn", "tenorhorn", "baryton", "eufonio", "эуфониум", "次中音号", "上低音号"),
        abbrevs=("euph.", "eup."),
    ),
    InstrumentEntry(
        canonical_en="Tuba",
        zh="大号",
        family="brass",
        names=("tuba", "tubas", "basstuba", "kontrabasstuba", "tuba basse", "basso tuba", "туба", "大号"),
        abbrevs=("tba.", "tba", "tb.", "btb.", "kbtb.", "туб."),
    ),
    # ==================== PERCUSSION ====================
    InstrumentEntry(
        canonical_en="Timpani",
        zh="定音鼓",
        family="percussion",
        names=("timpani", "kettledrums", "pauken", "pauke", "timbales", "timpano", "литавры", "定音鼓"),
        abbrevs=("timp.", "timp", "pk.", "pk", "timb.", "лит.", "лит"),
    ),
    InstrumentEntry(
        canonical_en="Glockenspiel",
        zh="钟琴",
        family="percussion",
        names=("glockenspiel", "orchestra bells", "jeu de timbres", "carillon", "campanelli", "колокольчики", "钟琴", "钢片钟琴"),
        abbrevs=("glock.", "glsp.", "glk.", "колок."),
    ),
    InstrumentEntry(
        canonical_en="Xylophone",
        zh="木琴",
        family="percussion",
        names=("xylophone", "xylophon", "silofono", "xilofono", "ксилофон", "木琴"),
        abbrevs=("xyl.", "xylo.", "ксил."),
    ),
    InstrumentEntry(
        canonical_en="Marimba",
        zh="马林巴",
        family="percussion",
        names=("marimba", "marimbaphone", "marimbaphon", "маримба", "马林巴"),
        abbrevs=("mar.", "mba."),
    ),
    InstrumentEntry(
        canonical_en="Vibraphone",
        zh="颤音琴",
        family="percussion",
        names=("vibraphone", "vibraphon", "vibrafono", "вибрафон", "颤音琴"),
        abbrevs=("vib.", "vibes", "вибр."),
    ),
    InstrumentEntry(
        canonical_en="Tubular Bells",
        zh="管钟",
        family="percussion",
        names=("tubular bells", "chimes", "rohrenglocken", "glocken", "cloches", "campane", "колокола", "管钟"),
        abbrevs=("t. bells", "chm.", "gl.", "camp."),
    ),
    InstrumentEntry(
        canonical_en="Crotales",
        zh="古钹",
        family="percussion",
        names=("crotales", "antique cymbals", "cymbales antiques", "zimbeln", "crotali", "кротали", "古钹", "碰铃"),
        abbrevs=("crot.", "cymb. ant."),
    ),
    InstrumentEntry(
        canonical_en="Triangle",
        zh="三角铁",
        family="percussion",
        names=("triangle", "triangel", "triangolo", "треугольник", "三角铁"),
        abbrevs=("tri.", "trgl.", "треуг."),
    ),
    InstrumentEntry(
        canonical_en="Tambourine",
        zh="铃鼓",
        family="percussion",
        names=("tambourine", "schellentrommel", "tamburin", "tambour de basque", "tamburino", "бубен", "铃鼓"),
        abbrevs=("tamb.", "tmbn.", "t. de b."),
    ),
    InstrumentEntry(
        canonical_en="Drum Set",
        zh="架子鼓",
        family="percussion",
        names=("drum set", "drum kit", "drums", "drumset", "drumkit", "schlagzeug", "batterie", "batteria", "ударная установка", "架子鼓", "爵士鼓"),
        abbrevs=("dr.", "drs.", "d.s.", "d.k."),
    ),
    InstrumentEntry(
        canonical_en="Snare Drum",
        zh="小军鼓",
        family="percussion",
        names=(
            "snare drum", "side drum", "kleine trommel", "caisse claire", "tambour militaire",
            "tamburo", "tamburo piccolo", "малый барабан", "小军鼓", "军鼓",
        ),
        abbrevs=("s.d.", "sd", "kl. tr.", "kl.tr.", "c. cl.", "c.cl.", "м. б.", "м.б."),
    ),
    InstrumentEntry(
        canonical_en="Bass Drum",
        zh="大鼓",
        family="percussion",
        names=("bass drum", "grosse trommel", "grosse caisse", "gran cassa", "большой барабан", "大鼓", "低音大鼓"),
        abbrevs=("b.d.", "bd", "gr. tr.", "gr.tr.", "g.c.", "gr. c.", "б. б.", "б.б."),
    ),
    InstrumentEntry(
        canonical_en="Cymbals",
        zh="大镲",
        family="percussion",
        names=("cymbals", "cymbal", "crash cymbals", "suspended cymbal", "becken", "cymbales", "piatti", "тарелки", "тарелка", "大镲", "钹", "吊镲"),
        abbrevs=("cym.", "cymb.", "bck.", "ptti.", "тар."),
    ),
    InstrumentEntry(
        canonical_en="Tam-Tam",
        zh="大锣",
        family="percussion",
        names=("tam-tam", "tamtam", "gong", "тамтам", "там-там", "гонг", "大锣", "锣"),
        abbrevs=("t.-t.", "tam."),
    ),
    InstrumentEntry(
        canonical_en="Woodblock",
        zh="木鱼",
        family="percussion",
        names=("woodblock", "wood block", "holzblock", "bloc de bois", "blocco di legno", "коробочка", "木鱼"),
        abbrevs=("w.b.", "wbl."),
    ),
    InstrumentEntry(
        canonical_en="Castanets",
        zh="响板",
        family="percussion",
        names=("castanets", "kastagnetten", "castagnettes", "castagnette", "кастаньеты", "响板"),
        abbrevs=("cast.", "cast"),
    ),
    InstrumentEntry(
        canonical_en="Guiro",
        zh="刮瓜",
        family="percussion",
        names=("guiro", "гуиро", "刮瓜"),
        abbrevs=("gro.", "gro", "gui."),
    ),
    InstrumentEntry(
        canonical_en="Maracas",
        zh="沙锤",
        family="percussion",
        names=("maracas", "maraca", "маракасы", "沙锤"),
        abbrevs=("mrcs.", "mrcs", "mrc."),
    ),
    InstrumentEntry(
        canonical_en="Cowbell",
        zh="牛铃",
        family="percussion",
        names=("cowbell", "cowbells", "kuhglocke", "herdenglocken", "cloche de vache", "campanaccio", "牛铃"),
        abbrevs=("c.b.ell",),
    ),
    InstrumentEntry(
        canonical_en="Claves",
        zh="响棒",
        family="percussion",
        names=("claves", "клавесы", "响棒"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Whip",
        zh="鞭响器",
        family="percussion",
        names=("whip", "slapstick", "peitsche", "fouet", "frusta", "鞭响器"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Sleigh Bells",
        zh="串铃",
        family="percussion",
        names=("sleigh bells", "schellen", "grelots", "sonagli", "бубенцы", "串铃"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Tom-Tom",
        zh="通通鼓",
        family="percussion",
        names=("tom-tom", "tom-toms", "tomtom", "tomtoms", "том-том", "通通鼓"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Bongo",
        zh="邦戈鼓",
        family="percussion",
        names=("bongo", "bongos", "бонго", "邦戈鼓"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Conga",
        zh="康加鼓",
        family="percussion",
        names=("conga", "congas", "конга", "康加鼓"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Hi-Hat",
        zh="踩镲",
        family="percussion",
        names=("hi-hat", "hihat", "charleston", "хай-хэт", "踩镲"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Anvil",
        zh="铁砧",
        family="percussion",
        names=("anvil", "amboss", "enclume", "incudine", "наковальня", "铁砧"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Percussion",
        zh="打击乐",
        family="percussion",
        names=("percussion", "schlagzeug", "schlagwerk", "percussioni", "ударные", "打击乐"),
        abbrevs=("perc.", "schlgz.", "ударн."),
    ),
    # ==================== KEYBOARD & HARP & PLUCKED ====================
    InstrumentEntry(
        canonical_en="Harp",
        zh="竖琴",
        family="harp",
        names=("harp", "harps", "harfe", "harfen", "harpe", "harpes", "arpa", "arpe", "арфа", "арфы", "竖琴"),
        abbrevs=("hp.", "hp", "hrp.", "hfe.", "hfe", "hpe.", "hpe", "ar.", "арф."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Piano",
        zh="钢琴",
        family="keyboard",
        names=("piano", "pianoforte", "klavier", "фортепиано", "рояль", "钢琴"),
        abbrevs=("pf.", "pf", "pno.", "pno", "klav.", "klav", "klv.", "ф-п.", "фп.", "ф-но"),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Celesta",
        zh="钢片琴",
        family="keyboard",
        names=("celesta", "celeste", "челеста", "钢片琴"),
        abbrevs=("cel.", "chel.", "чел."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Harpsichord",
        zh="羽管键琴",
        family="keyboard",
        names=("harpsichord", "cembalo", "clavecin", "clavicembalo", "клавесин", "羽管键琴", "大键琴"),
        abbrevs=("hpsd.", "cemb.", "clav."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Harmonium",
        zh="簧风琴",
        family="keyboard",
        names=("harmonium", "reed organ", "фисгармония", "簧风琴"),
        abbrevs=("harm.",),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Organ",
        zh="管风琴",
        family="keyboard",
        names=(
            "organ", "pipe organ", "orgel", "orgue", "grand orgue", "grand-orgue",
            "organo", "орган", "管风琴", "大管风琴",
        ),
        abbrevs=("org.", "орг."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Electone",
        zh="双排键",
        family="keyboard",
        names=(
            "electone", "electronic organ", "stagea", "エレクトーン",
            "双排键", "双排键电子琴", "电子管风琴", "电子风琴", "双排琴",
        ),
        abbrevs=("elec.", "els"),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Accordion",
        zh="手风琴",
        family="keyboard",
        names=("accordion", "akkordeon", "accordeon", "fisarmonica", "аккордеон", "баян", "手风琴"),
        abbrevs=("acc.", "akk."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Electric Piano",
        zh="电钢琴",
        family="keyboard",
        names=("electric piano", "e.piano", "e-piano", "rhodes", "wurlitzer", "电钢琴"),
        abbrevs=("e.p.", "ep", "el. pno."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Synthesizer",
        zh="合成器",
        family="keyboard",
        names=("synthesizer", "synth", "keyboard", "keyboards", "synth lead", "synth pad", "合成器", "键盘"),
        abbrevs=("syn.", "synth.", "key.", "keys", "kb.", "kbd."),
        is_grand_candidate=True,
    ),
    InstrumentEntry(
        canonical_en="Other",
        zh="其他/杂项",
        family="keyboard",
        names=("other", "others", "se", "sound effect", "sound effects", "其他", "杂项"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Electric Guitar",
        zh="电吉他",
        family="guitar",
        names=("electric guitar", "e.guitar", "e-guitar", "e. guitar", "lead guitar", "rhythm guitar", "dist. guitar", "overdrive guitar", "电吉他"),
        abbrevs=("e.gt.", "e.gt", "e.gtr.", "el. gt."),
    ),
    InstrumentEntry(
        canonical_en="Electric Bass",
        zh="电贝斯",
        family="guitar",
        names=("electric bass", "e.bass", "e-bass", "e. bass", "bass guitar", "电贝斯", "贝斯"),
        abbrevs=("e.ba.", "e.ba", "el. b."),
    ),
    InstrumentEntry(
        canonical_en="Guitar",
        zh="吉他",
        family="guitar",
        names=("guitar", "gitarre", "guitare", "chitarra", "гитара", "吉他", "古典吉他"),
        abbrevs=("gt.", "gt", "gtr.", "git.", "guit.", "chit.", "гит."),
    ),
    InstrumentEntry(
        canonical_en="Mandolin",
        zh="曼陀林",
        family="guitar",
        names=("mandolin", "mandoline", "mandolino", "мандолина", "曼陀林"),
        abbrevs=("md.", "md", "mand.", "mnd.", "манд."),
    ),
    InstrumentEntry(
        canonical_en="Lute",
        zh="鲁特琴",
        family="guitar",
        names=("lute", "laute", "luth", "liuto", "лютня", "鲁特琴"),
        abbrevs=("lt.",),
    ),
    InstrumentEntry(
        canonical_en="Banjo",
        zh="班卓琴",
        family="guitar",
        names=("banjo", "банджо", "班卓琴"),
        abbrevs=(),
    ),
    InstrumentEntry(
        canonical_en="Ukulele",
        zh="尤克里里",
        family="guitar",
        names=("ukulele", "укулеле", "尤克里里"),
        abbrevs=("uke.",),
    ),
    # ==================== VOCAL / CHOIR ====================
    InstrumentEntry(
        canonical_en="Mezzo-Soprano",
        zh="女中音",
        family="vocal",
        names=("mezzo-soprano", "mezzo soprano", "mezzosopran", "меццо-сопрано", "女中音"),
        abbrevs=("m.-s.", "m.s.", "mezzo", "m-s", "м.-с."),
    ),
    InstrumentEntry(
        canonical_en="Soprano",
        zh="女高音",
        family="vocal",
        names=("soprano", "sopran", "soprani", "сопрано", "女高音"),
        abbrevs=("sopr.", "sop.", "сопр."),
    ),
    InstrumentEntry(
        canonical_en="Alto Voice",
        zh="女低音",
        family="vocal",
        names=("alto voice", "alto voices", "alto choir", "alto solo", "contralto", "contraltos", "kontraalt", "altstimme", "altstimmen", "alti", "контральто", "女低音"),
        abbrevs=("c-alto", "altst."),
    ),
    InstrumentEntry(
        canonical_en="Tenor",
        zh="男高音",
        family="vocal",
        names=("tenor", "tenors", "tenore", "tenori", "тенор", "тенора", "男高音"),
        abbrevs=("ten.", "тен."),
    ),
    InstrumentEntry(
        canonical_en="Baritone",
        zh="男中音",
        family="vocal",
        names=("baritone", "baritones", "bariton", "baryton", "baritono", "баритон", "男中音"),
        abbrevs=("bar.", "barit.", "бар."),
    ),
    InstrumentEntry(
        canonical_en="Bass Voice",
        zh="男低音",
        family="vocal",
        names=("bass voice", "bass voices", "bass choir", "bass solo", "basso", "bassi", "basse chantante", "бас", "басы", "男低音"),
        abbrevs=("бас.",),
    ),
    InstrumentEntry(
        canonical_en="Vocal",
        zh="主唱/人声",
        family="vocal",
        names=("vocal", "vocals", "lead vocal", "main vocal", "voice", "主唱", "人声"),
        abbrevs=("vo.", "voc.", "vcl."),
    ),
    InstrumentEntry(
        canonical_en="Chorus",
        zh="合唱",
        family="vocal",
        names=(
            "chorus", "choir", "chor", "choeur", "coro", "хор",
            "frauen", "frauenchor", "damenchor", "manner", "mannerchor", "herrenchor",
            "kinderchor", "knabenchor", "women", "men", "female choir", "male choir", "mixed choir",
            "voice", "vocal", "gesang", "chant", "canto", "голос", "声乐", "人声", "合唱", "女声合唱", "男声合唱",
        ),
        abbrevs=("ch.", "chor.", "хор."),
    ),
    # ==================== STRINGS ====================
    InstrumentEntry(
        canonical_en="Violins II",
        zh="第二小提琴",
        family="strings",
        names=(
            "violins ii", "violin ii", "violin 2", "violins 2", "2nd violin", "2nd violins",
            "2. violine", "2. violinen", "2. geige", "2. geigen", "zweite violine",
            "2ds violons", "2es violons", "2ds vons", "violons 2", "violons ii",
            "violini ii", "violini secondi", "2-е скрипки", "вторые скрипки", "скрипки ii", "第二小提琴",
        ),
        abbrevs=("vln 2", "vln ii", "vln. ii", "vl. ii", "vl. 2", "vn. ii", "gg. ii", "gg. 2", "скр. ii", "скр. 2"),
        string_group="Violins II",
    ),
    InstrumentEntry(
        canonical_en="Violins I",
        zh="第一小提琴",
        family="strings",
        names=(
            "violins i", "violin i", "violin 1", "violins 1", "1st violin", "1st violins",
            "1. violine", "1. violinen", "1. geige", "1. geigen", "erste violine",
            "1ers violons", "1rs violons", "1rs vons", "violons 1", "violons i",
            "violini i", "violini primi", "1-е скрипки", "первые скрипки", "скрипки i", "第一小提琴",
        ),
        abbrevs=("vln 1", "vln i", "vln. i", "vl. i", "vl. 1", "vn. i", "gg. i", "gg. 1", "скр. i", "скр. 1"),
        string_group="Violins I",
    ),
    InstrumentEntry(
        canonical_en="Violin",
        zh="小提琴",
        family="strings",
        names=("violin", "violins", "violine", "violinen", "geige", "geigen", "violon", "violons", "violino", "violini", "скрипка", "скрипки", "小提琴"),
        abbrevs=("vln.", "vln", "vl.", "vl", "vn.", "vn", "vons.", "vns.", "gg.", "gg", "скр.", "скр"),
        string_group="Violins I",
    ),
    InstrumentEntry(
        canonical_en="Violas",
        zh="中提琴",
        family="strings",
        names=("viola", "violas", "bratsche", "bratschen", "viole", "altos", "альт", "альты", "中提琴"),
        abbrevs=("vla.", "vla", "va.", "va", "vle.", "vle", "br.", "br", "альт."),
        string_group="Violas",
    ),
    InstrumentEntry(
        canonical_en="Cellos",
        zh="大提琴",
        family="strings",
        names=(
            "cello", "cellos", "violoncello", "violoncellos", "violoncelli",
            "violoncelle", "violoncelles", "виолончель", "виолончели", "大提琴",
        ),
        abbrevs=("vc.", "vc", "vcl.", "vcl", "vlc.", "vlc", "vlles.", "vlles", "velles.", "velles", "velle", "в-ч.", "вч.", "виол."),
        string_group="Cellos",
    ),
    InstrumentEntry(
        canonical_en="Double Basses",
        zh="低音提琴",
        family="strings",
        names=(
            "double bass", "double basses", "contrabass", "contrabasses", "string bass",
            "kontrabass", "kontrabasse", "contrebasse", "contrebasses", "contrabbasso", "contrabbassi",
            "контрабас", "контрабасы", "低音提琴", "倍大提琴",
        ),
        abbrevs=("cb.", "cb", "c.b.", "c. b.", "kb.", "kb", "k.-b.", "k.b.", "d.b.", "db.", "к-б.", "кб.", "контраб."),
        string_group="Double Basses",
    ),
)

# Pre-compile fast normalized lookup tables
_EXACT_TOKEN_MAP: dict[str, InstrumentEntry] = {}
_PHRASE_ENTRIES: list[tuple[str, InstrumentEntry]] = []

for _entry in INSTRUMENT_CATALOG:
    for _tok in (_entry.canonical_en, *_entry.names, *_entry.abbrevs):
        _nt = norm_inst_text(_tok)
        if not _nt:
            continue
        _nt_nodot = _nt.rstrip(".")
        if _nt not in _EXACT_TOKEN_MAP:
            _EXACT_TOKEN_MAP[_nt] = _entry
        if _nt_nodot and _nt_nodot not in _EXACT_TOKEN_MAP:
            _EXACT_TOKEN_MAP[_nt_nodot] = _entry
        # Only add multi-char names (>= 3 chars or CJK/Cyrillic >= 2 chars) to phrase search to avoid false substring hits
        if len(_nt) >= 3 or any(ord(ch) > 127 for ch in _nt):
            _PHRASE_ENTRIES.append((_nt, _entry))

# Sort phrases longest-first so compound instruments ("bass clarinet", "english horn") ALWAYS beat base names ("clarinet", "horn")
_PHRASE_ENTRIES.sort(key=lambda pair: len(pair[0]), reverse=True)


def _phrase_matches(haystack: str, needle: str) -> bool:
    """Boundary-safe match for Latin, Cyrillic, and CJK tokens."""
    if not needle or needle not in haystack:
        return False
    # CJK characters don't use spaces as word boundaries
    if any("\u4e00" <= c <= "\u9fff" for c in needle):
        return True
    # Escape needle and enforce non-alphanumeric boundaries on both sides
    esc = re.escape(needle)
    pat = rf"(?<![a-z0-9\u0400-\u04ff]){esc}(?![a-z0-9\u0400-\u04ff])"
    return bool(re.search(pat, haystack))


def resolve_instrument(raw: str) -> InstrumentEntry | None:
    """Resolve any instrument name or score abbreviation (EN/DE/FR/IT/RU/ZH) to its canonical entry."""
    n = norm_inst_text(raw)
    if not n:
        return None
    # 1. Exact full match (handles short 2-letter abbreviations like 'Kl', 'Bkl', 'Gg', 'Br', 'Gt', 'Md', 'Hr', 'Pk', 'Vc', 'Kb', 'Фл')
    if n in _EXACT_TOKEN_MAP:
        return _EXACT_TOKEN_MAP[n]
    n_nodot = n.rstrip(".")
    if n_nodot in _EXACT_TOKEN_MAP:
        return _EXACT_TOKEN_MAP[n_nodot]

    # 2. Strip trailing seat numbers / Roman numerals / key phrases (e.g. 'Kl. 1', 'Pos. III', 'Валт. 1-2', 'Bkl in B')
    m_head = re.match(
        r"^(.+?)(?:\s+(?:in|en|в)\s+\S+|\s+(?:[1-8](?:\s*[-,&/]\s*[1-8])*|viii|vii|vi|iv|iii|ii|i|v)\.?|\s+solo|\s+div\.?)$",
        n,
    )
    if m_head:
        head = m_head.group(1).strip()
        if head in _EXACT_TOKEN_MAP:
            return _EXACT_TOKEN_MAP[head]
        if head.rstrip(".") in _EXACT_TOKEN_MAP:
            return _EXACT_TOKEN_MAP[head.rstrip(".")]

    # 3. Longest-first boundary-safe phrase match across all 6 languages
    for phrase, entry in _PHRASE_ENTRIES:
        if _phrase_matches(n, phrase):
            return entry
    return None


def expand_instrument_abbrev(raw: str) -> str | None:
    """Expand a score abbreviation with optional seat number (e.g., 'Kl 1' -> 'Clarinet 1',
    'Pos. III' -> 'Trombone III', 'Валт. 1' -> 'Horn 1', 'Gg' -> 'Violin'). Returns None if no match."""
    s = str(raw or "").strip()
    if not s:
        return None
    n = norm_inst_text(s)
    # Try exact whole-string resolution first
    exact = _EXACT_TOKEN_MAP.get(n) or _EXACT_TOKEN_MAP.get(n.rstrip("."))
    if exact is not None:
        return exact.canonical_en
    # Try prefix + trailing seat/key suffix (1 or 2 leading words)
    parts = s.split()
    for split_k in (2, 1):
        if len(parts) > split_k:
            head = norm_inst_text(" ".join(parts[:split_k]))
            ent = _EXACT_TOKEN_MAP.get(head) or _EXACT_TOKEN_MAP.get(head.rstrip("."))
            if ent is not None:
                rest = " ".join(parts[split_k:]).strip()
                return f"{ent.canonical_en} {rest}".strip()
    return None


# Complete GM 1-based MIDI program + MusicXML 4.0 <instrument-sound> registry keyed by canonical_en.
# Covers EVERY entry in INSTRUMENT_CATALOG so Step 4 MusicXML export shares Step 2's 6-language lexicon.
CANONICAL_TIMBRE_MAP: dict[str, tuple[int, str]] = {
    # Woodwinds
    "Piccolo": (73, "wind.flutes.flute.piccolo"),
    "Alto Flute": (74, "wind.flutes.flute.alto"),
    "Bass Flute": (74, "wind.flutes.flute.bass"),
    "Flute": (74, "wind.flutes.flute"),
    "Oboe d'amore": (69, "wind.reed.oboe.oboe-damore"),
    "English Horn": (70, "wind.reed.english-horn"),
    "Heckelphone": (70, "wind.reed.oboe.bass"),
    "Oboe": (69, "wind.reed.oboe"),
    "Contrabass Clarinet": (72, "wind.reed.clarinet.contrabass"),
    "Bass Clarinet": (72, "wind.reed.clarinet.bass"),
    "Basset Horn": (72, "wind.reed.clarinet.basset-horn"),
    "Eb Clarinet": (72, "wind.reed.clarinet.eflat"),
    "Clarinet": (72, "wind.reed.clarinet"),
    "Contrabassoon": (71, "wind.reed.contrabassoon"),
    "Bassoon": (71, "wind.reed.bassoon"),
    "Soprano Saxophone": (65, "wind.reed.saxophone.soprano"),
    "Alto Saxophone": (66, "wind.reed.saxophone.alto"),
    "Tenor Saxophone": (67, "wind.reed.saxophone.tenor"),
    "Baritone Saxophone": (68, "wind.reed.saxophone.baritone"),
    "Saxophone": (66, "wind.reed.saxophone.alto"),
    "Recorder": (75, "wind.flutes.recorder"),
    # Brass
    "Wagner Tuba": (61, "brass.wagner-tuba"),
    "Horn": (61, "brass.french-horn"),
    "Piccolo Trumpet": (57, "brass.trumpet.piccolo"),
    "Bass Trumpet": (57, "brass.trumpet.bass"),
    "Cornet": (57, "brass.cornet"),
    "Flugelhorn": (57, "brass.flugelhorn"),
    "Trumpet": (57, "brass.trumpet"),
    "Bass Trombone": (58, "brass.trombone.bass"),
    "Trombone": (58, "brass.trombone"),
    "Euphonium": (59, "brass.euphonium"),
    "Tuba": (59, "brass.tuba"),
    # Pitched & unpitched percussion
    "Timpani": (48, "drum.timpani"),
    "Glockenspiel": (10, "pitched-percussion.glockenspiel"),
    "Xylophone": (14, "pitched-percussion.xylophone"),
    "Marimba": (13, "pitched-percussion.marimba"),
    "Vibraphone": (12, "pitched-percussion.vibraphone"),
    "Tubular Bells": (15, "pitched-percussion.tubular-bells"),
    "Crotales": (10, "pitched-percussion.crotales"),
    "Triangle": (1, "metal.triangle"),
    "Tambourine": (1, "drum.tambourine"),
    "Drum Set": (1, "drum.group"),
    "Snare Drum": (1, "drum.snare-drum"),
    "Bass Drum": (1, "drum.bass-drum"),
    "Cymbals": (1, "metal.cymbal.crash"),
    "Tam-Tam": (1, "metal.gong"),
    "Woodblock": (1, "wood.wood-block"),
    "Castanets": (1, "wood.castanets"),
    "Guiro": (1, "wood.guiro"),
    "Maracas": (1, "rattle.maraca"),
    "Cowbell": (1, "metal.bells.cowbell"),
    "Claves": (1, "wood.claves"),
    "Whip": (1, "wood.whip"),
    "Sleigh Bells": (1, "metal.bells.sleigh-bells"),
    "Tom-Tom": (1, "drum.tom-tom"),
    "Bongo": (1, "drum.bongo"),
    "Conga": (1, "drum.conga"),
    "Hi-Hat": (1, "metal.hi-hat"),
    "Anvil": (1, "metal.anvil"),
    "Percussion": (1, "drum.group"),
    # Keyboard, harp & plucked strings
    "Harp": (47, "pluck.harp"),
    "Piano": (1, "keyboard.piano"),
    "Celesta": (9, "keyboard.celesta"),
    "Harpsichord": (7, "keyboard.harpsichord"),
    "Harmonium": (21, "keyboard.harmonium"),
    "Organ": (20, "keyboard.organ"),
    "Electone": (19, "keyboard.organ.drawbar"),
    "Accordion": (22, "keyboard.accordion"),
    "Electric Piano": (5, "keyboard.piano.electric"),
    "Synthesizer": (82, "synth.tone.sawtooth"),
    "Other": (66, "wind.reed.saxophone.alto"),
    "Electric Guitar": (30, "pluck.guitar.electric"),
    "Electric Bass": (34, "pluck.bass.electric"),
    "Guitar": (25, "pluck.guitar"),
    "Vocal": (53, "voice.vocals"),
    "Mandolin": (26, "pluck.mandolin"),
    "Lute": (25, "pluck.lute"),
    "Banjo": (106, "pluck.banjo"),
    "Ukulele": (25, "pluck.ukulele"),
    # Vocal / Choir
    "Mezzo-Soprano": (53, "voice.mezzo-soprano"),
    "Soprano": (53, "voice.soprano"),
    "Alto Voice": (53, "voice.alto"),
    "Tenor": (53, "voice.tenor"),
    "Baritone": (53, "voice.baritone"),
    "Bass Voice": (53, "voice.bass"),
    "Chorus": (53, "voice.vocals"),
    # Strings
    "Violins II": (41, "strings.violin"),
    "Violins I": (41, "strings.violin"),
    "Violin": (41, "strings.violin"),
    "Violas": (42, "strings.viola"),
    "Cellos": (43, "strings.cello"),
    "Double Basses": (44, "strings.contrabass"),
}


def lookup_instrument_timbre(
    raw: str,
    *,
    canonical: str = "",
    label_zh: str = "",
    family: str = "",
    is_unpitched: bool = False,
) -> tuple[int, str]:
    """Resolve (midi_program_1based, musicxml_instrument_sound) using Step 2's 6-language lexicon + family disambiguation."""
    fam = str(family or "").strip().lower()
    raw_low = norm_inst_text(raw)

    # Explicit non-vocal instrument nouns override a misclassified family='vocal' (e.g. Soprano/Tenor/Baritone Saxophone)
    _explicit_non_vocal = bool(re.search(
        r"(?<![a-z])(sax(?:ophone|ophon)?|trombone|horn|trumpet|cornet|tuba|euphonium|"
        r"clarinet|flute|oboe|bassoon|recorder|guitar|banjo|ukulele|drum|percussion|"
        r"violin|viola|cello|piano|organ)(?![a-z])|"
        r"(?:萨克斯|长号|圆号|小号|大号|单簧管|双簧管|长笛|竖笛|巴松|吉他|鼓|提琴|钢琴)",
        raw_low,
    ))

    # 1. Try Step 2 canonical name first, then display part_name, then Chinese label
    for cand in (canonical, raw, label_zh):
        if not cand or not str(cand).strip():
            continue
        ent = resolve_instrument(str(cand))
        if ent is not None:
            # Guard: if Step 2 explicitly tagged family='vocal' or 'strings', reject cross-family ambiguous hits
            # (only for genuinely ambiguous bare labels like 'Alto'/'Bass', never when an explicit instrument noun is present)
            if fam == "vocal" and ent.family != "vocal" and not _explicit_non_vocal:
                continue
            if fam == "strings" and ent.family != "strings":
                continue
            if ent.canonical_en in CANONICAL_TIMBRE_MAP:
                return CANONICAL_TIMBRE_MAP[ent.canonical_en]

    # 2. Family-guided disambiguation for bare ambiguous names (Alto/Altos, Bass/Basses)
    if fam == "vocal":
        if re.search(r"(?<![a-z])(altos?|alt)(?![a-z])", raw_low) and not re.search(r"(sax|flute|clarinet|trombone|viola)", raw_low):
            return (53, "voice.alto")
        if re.search(r"(?<![a-z])(bass|basses)(?![a-z])", raw_low) and not re.search(r"(bassoon|clarinet|flute|trombone|trumpet|drum|double|contra)", raw_low):
            return (53, "voice.bass")
        return (53, "voice.vocals")
    if fam == "strings":
        if re.search(r"(?<![a-z])altos?(?![a-z])", raw_low):
            return (42, "strings.viola")
        if re.search(r"(?<![a-z])(bass|basses)(?![a-z])", raw_low):
            return (44, "strings.contrabass")
        return (49, "strings.group")

    # 3. Fallback by Step 2 family / unpitched flag
    if is_unpitched or fam == "percussion":
        return (1, "drum.group")
    if fam == "harp":
        return (47, "pluck.harp")
    if fam == "guitar":
        return (25, "pluck.guitar")
    return (1, "")


def lookup_instrument_zh(raw: str) -> str | None:
    """Return canonical Chinese display name for any instrument in EN/DE/FR/IT/RU/ZH."""
    ent = resolve_instrument(raw)
    return ent.zh if ent is not None else None


def lookup_instrument_family(raw: str) -> str:
    """Return canonical instrument family ('strings', 'woodwinds', 'brass', 'keyboard',
    'harp', 'guitar', 'percussion', 'vocal', or 'other')."""
    ent = resolve_instrument(raw)
    if ent is not None:
        return ent.family
    return "other"


def is_grand_staff_instrument(raw: str) -> bool:
    ent = resolve_instrument(raw)
    return bool(ent and ent.is_grand_candidate)


def is_multi_grand_3_4_instrument(raw: str) -> bool:
    """Only Organ (管风琴) and Electone / Electronic Organ (双排键/电子管风琴) are eligible for 3- or 4-staff
    multi-manual + pedal grand-staff grouping."""
    ent = resolve_instrument(raw)
    if ent is not None and ent.canonical_en in ("Organ", "Electone"):
        return True
    s = str(raw or "").lower()
    return any(
        k in s
        for k in (
            "organ", "orgel", "orgue", "organo", "орган", "管风琴",
            "electone", "electronic organ", "stagea", "エレクトーン",
            "双排键", "电子管风琴", "电子风琴",
        )
    )


def build_step2_instrument_abbrev_prompt() -> str:
    """Compact 5-language (DE/FR/IT/EN/RU) left-margin abbreviation cheat-sheet for Step 2 VLM."""
    return (
        "常见五语总谱左缘缩写速查（防止看错乐器）：\n"
        "- 德语：Kl.Fl.=短笛, Gr.Fl.=长笛, Ob.=双簧管, Engl.Hr.=英国管, Kl.=单簧管, Bkl.=低音单簧管, Fg.=巴松, Kfg.=倍低音巴松, "
        "Hr.=圆号, Trp.=小号, Pos.=长号, Btb./Tb.=大号, Pk.=定音鼓, Gr.Tr.=大鼓, Kl.Tr.=小军鼓, Bck.=大镲, Hfe.=竖琴, Klav.=钢琴, "
        "Md.=曼陀林, Gt.=吉他, Gg./Vl.=小提琴, Br./Va.=中提琴, Vcl./Vc.=大提琴, Kb.=低音提琴。\n"
        "- 法语：Pet.Fl.=短笛, Hb./Htb.=双簧管, Cor angl.=英国管, Clar.=单簧管, Bon./Bons.=巴松, Cors=圆号, Tromp.=小号, "
        "Timb.=定音鼓, G.C.=大鼓, C.cl.=小军鼓, Hpe.=竖琴, Vons./Vns.=小提琴, Altos(配C3中音谱号)=中提琴, Vlles.=大提琴, C.B.=低音提琴。\n"
        "- 意语：Ott.=短笛, C.i.=英国管, Cl.b.=低音单簧管, Fg.=巴松, Cr.=圆号, Tr./Trbe.=小号, Trb./Trbn.=长号, "
        "G.C.=大鼓, Ptti.=大镲, Arpa=竖琴, Pf.=钢琴, Vl.=小提琴, Vle.=中提琴, Vc.=大提琴, Cb.=低音提琴。\n"
        "- 俄语：Фл.пикк.=短笛, Фл.=长笛, Гоб.=双簧管, Англ.р.=英国管, Кл.=单簧管, Бас-кл.=低音单簧管, Фаг.=巴松, "
        "Валт.=圆号, Тр.=小号, Тромб.=长号, Лит.=定音鼓, М.б.=小军鼓, Б.б.=大鼓, Тар.=大镲, Ф-п./Фп.=钢琴, "
        "Скр.=小提琴, Альт.=中提琴, В-ч.=大提琴, К-б.=低音提琴。\n"
        "- 声乐/合唱重名消歧：凡含 Frauen/Männer/Chor/Choir/Chorus/Chœur/Coro/Soprano/Tenor/歌词，或高音谱号(G2)下的 Alt/Alto，"
        "一律识别为女低音（Alto Voice，严禁写成 Viola 中提琴）；合唱中的 Bass/Basso/Basse 一律识别为男低音（Bass Voice，严禁写成 Double Bass 低音提琴）。\n"
        "- 管风琴/双排键三谱表与四谱表识别：若左缘或标题出现 Organ/Orgel/Orgue/管风琴，或 Electone/STAGEA/エレクトーン/双排键/电子管风琴，"
        "以及三行或四行键盘标注（Upper/Lower/Pedal、U.K./L.K./P.K.、Man.I/II/III/Ped.、Récit/Grand-Orgue/Pédale、Hauptwerk/Schwellwerk/Pedal），"
        "将同系统的 3 行或 4 行统一标为 Organ 或 Electone 并填入相同的 grand_staff_group。"
    )


def get_instrument_lexicon_stats() -> dict[str, int]:
    total_names = sum(len(e.names) for e in INSTRUMENT_CATALOG)
    total_abbrevs = sum(len(e.abbrevs) for e in INSTRUMENT_CATALOG)
    return {
        "canonical_instruments": len(INSTRUMENT_CATALOG),
        "full_names_6lang": total_names,
        "abbreviations_5lang": total_abbrevs,
        "total_aliases": total_names + total_abbrevs,
    }
