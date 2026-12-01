"""Regression tests for the 10-language i18n system (UI bundles, 92 instruments, roster reports, exports, RTL)."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from app.agent_step4_cli import build_agent_handoff_prompt
from app.i18n import (
    LOCALES_DIR,
    SUPPORTED_LANGUAGES,
    export_filename_tags,
    get_lang_meta,
    load_locale_bundle,
    normalize_lang,
    sanitize_filename_part,
    translate_family,
    translate_instrument,
)
from app.music_instruments import INSTRUMENT_CATALOG
from app.score_roster import generate_markdown_report

ALL_CODES = [item["code"] for item in SUPPORTED_LANGUAGES]
PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z0-9_]+\}")


class TestI18nSystem(unittest.TestCase):
    def test_ten_languages_and_rtl_flag(self):
        self.assertEqual(
            ALL_CODES,
            ["zh-CN", "zh-TW", "en", "ja", "ko", "fr", "es", "ru", "it", "ar"],
        )
        for code in ALL_CODES:
            meta = get_lang_meta(code)
            self.assertEqual(meta["dir"], "rtl" if code == "ar" else "ltr")
        self.assertEqual(normalize_lang("zh_hans"), "zh-CN")
        self.assertEqual(normalize_lang("zh-HK"), "zh-TW")
        self.assertEqual(normalize_lang("en-US"), "en")

    def test_locale_files_roster_keys_and_placeholders_aligned(self):
        base = json.loads((LOCALES_DIR / "zh-CN.json").read_text(encoding="utf-8"))
        base_roster = base["roster"]
        for code in ALL_CODES:
            p = LOCALES_DIR / f"{code}.json"
            self.assertTrue(p.is_file(), f"Missing locale file {p}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(set(data["roster"].keys()), set(base_roster.keys()), f"Roster key mismatch in {code}")
            for k, v_base in base_roster.items():
                v_cur = data["roster"][k]
                self.assertTrue(v_cur.strip(), f"Empty roster value {code}.{k}")
                self.assertEqual(
                    set(PLACEHOLDER_RE.findall(v_base)),
                    set(PLACEHOLDER_RE.findall(v_cur)),
                    f"Placeholder mismatch in {code}.roster.{k}: {v_base!r} vs {v_cur!r}",
                )
            # Validate all regex patterns compile cleanly
            for pair in data.get("patterns") or []:
                self.assertEqual(len(pair), 2)
                re.compile(pair[0])

    def test_all_92_instruments_and_families_in_10_languages(self):
        for ent in INSTRUMENT_CATALOG:
            for code in ALL_CODES:
                lbl = translate_instrument(ent.canonical_en, code)
                self.assertTrue(lbl, f"Missing translation for {ent.canonical_en} in {code}")
        for fam in ("woodwinds", "brass", "percussion", "harp", "keyboard", "guitar", "vocal", "strings", "other"):
            for code in ALL_CODES:
                self.assertTrue(translate_family(fam, code), f"Missing family {fam} in {code}")
        # Musicological accuracy spot-checks
        self.assertEqual(translate_instrument("Violas", "fr"), "Altos")
        self.assertEqual(translate_instrument("Piano", "ja"), "ピアノ")
        self.assertEqual(translate_instrument("Horn", "ru"), "Валторна")
        self.assertEqual(translate_instrument("Violin", "ar"), "كمان")

    def test_export_filename_tags_windows_safe(self):
        bad = set('<>:"/\\|?*')
        for code in ALL_CODES:
            tags = export_filename_tags(code)
            for k, v in tags.items():
                safe = sanitize_filename_part(v)
                self.assertTrue(safe, f"Empty safe filename tag for {code}.{k}")
                self.assertFalse(any(ch in bad for ch in safe), f"Unsafe char in {code}.{k}: {safe}")

    def test_generate_markdown_report_all_10_languages(self):
        sample = {
            "pdf_path": "score.pdf",
            "pages_spec": "1-2",
            "run_mode": "local",
            "metadata": {"title": "Jeux d'eau", "score_mode": "concert", "score_mode_evidence": "piano"},
            "metrics": {"vision_model": "local-only", "elapsed_sec": 1.2, "local_geom_sec": 1.2, "api_calls": 0, "usage": {"total_tokens": 0}},
            "tracks": [
                {"track_id": "P01", "name": "钢琴", "canonical_instrument": "Piano", "members": ["P01"], "staff_type": "5-line", "max_staves": 2, "transposition_segments": [{"from_page": 1, "key": "C", "diatonic": 0, "chromatic": 0, "octave_change": 0}], "raw_labels": ["Piano"]}
            ],
            "pages": [
                {"page_no": 1, "excluded": True, "page_category": "cover"},
                {"page_no": 2, "excluded": False, "printed_page_number": "1", "user_verified": True, "arbitration": {"local_initial_count": 2, "ai_actual_staff_count": 2}, "resolved_staves": [{"staff_id": 1, "system_idx": 1, "y0": 100, "y1": 150, "staff_type": "5-line", "source": "local", "raw_label": "Piano", "track_ids": ["P01"], "players": ["P01"], "clef": "G2", "key_fifths": 4, "all_rest": False}]},
            ],
        }
        for code in ALL_CODES:
            md = generate_markdown_report(sample, lang=code)
            self.assertIn("Jeux d'eau", md)
            self.assertNotRegex(md, r"\{[a-z_]+\}", f"Unformatted placeholder in {code} markdown report")

    def test_agent_prompt_stays_english_with_user_reply_lang(self):
        for code in ALL_CODES:
            meta = get_lang_meta(code)
            for prof in ("standard", "precision"):
                p = build_agent_handoff_prompt(Path("G:/dummy/run"), pages="1", profile=prof, lang=code)
                self.assertIn("[STRICTLY FORBIDDEN", p)
                self.assertIn("[ONLY ALLOWED 4 STEPS]", p)
                self.assertIn(meta["english_name"], p)
                self.assertIn(meta["native_name"], p)

    def test_bundle_fallback_chain(self):
        b = load_locale_bundle("ar")
        self.assertEqual(b["lang"], "ar")
        self.assertEqual(b["meta"]["dir"], "rtl")
        self.assertIn("NoteLens 乐谱识别工作台", b["phrases"])
        # Keys present in en.json fallback cleanly even if not overridden in ar.json
        self.assertIn("当前没有次要提示、网格警告或 AI 代判记录。", b["phrases"])

    def test_dynamic_ui_samples_and_instrument_chips_all_locales(self):
        zh_re = re.compile(r"[\u4e00-\u9fff]")
        file_re = re.compile(
            r"(?:[A-Za-z]:\\[^\n]+|[^\s\"'「」『』()（）\[\]【】<>]+\.(?:pdf|musicxml|xml|mxl|zip|png|jpe?g|json|md|txt|svg)(?![A-Za-z0-9_]))",
            re.I,
        )

        def sim_translate(raw: str, bundle: dict) -> str:
            pm: dict[str, str] = {}
            for sec in ("phrases", "ui", "backend", "roster"):
                pm.update(bundle.get(sec) or {})
            pats = [
                (re.compile(p), r.replace("$1", r"\1").replace("$2", r"\2"))
                for p, r in (bundle.get("patterns") or [])
            ]
            core = raw.strip()
            if core in pm:
                return pm[core]
            tokens: list[str] = []

            def _mask(m: re.Match) -> str:
                tokens.append(m.group(0))
                return f"\uE000T{len(tokens) - 1}\uE001"

            masked = file_re.sub(_mask, core)
            if not zh_re.search(masked):
                return raw
            cur = masked
            for rgx, rep in pats:
                if not zh_re.search(cur):
                    break
                if rgx.search(cur):
                    cur = rgx.sub(rep, cur)
            if zh_re.search(cur):
                segs = re.split(r"(\s*·\s*| —— | — |；|：|: |，|（|）|\(|\)|\n)", cur)
                out_segs = []
                for s in segs:
                    if not s or not zh_re.search(s):
                        out_segs.append(s)
                        continue
                    sc = s.strip()
                    if sc in pm:
                        out_segs.append(s.replace(sc, pm[sc]))
                        continue
                    sub = sc
                    for rgx, rep in pats:
                        if not zh_re.search(sub):
                            break
                        if rgx.search(sub):
                            sub = rgx.sub(rep, sub)
                    out_segs.append(s.replace(sc, sub))
                cur = "".join(out_segs)
            return re.sub(r"\uE000T(\d+)\uE001", lambda m: tokens[int(m.group(1))], cur)

        samples = [
            "Copista-28m 权重已就绪（共 118.4 MB）",
            "官方接口就绪（33 个工具）",
            "提醒：白底页仅通过程序自检，未经过人工逐行核实；建议点下方任意页码抽查，或在自由对话框里补充修改。",
            "查看整页编号图（灰标=已筛除非乐谱页，绿勾=已人工核实，白底=仅程序自检可抽查）：",
            "已读取历史记录「6_七声部室内乐_勋伯格小夜曲.pdf」（版本 v1 · 历史累计 API 4 次 · Token 29821） · 无待核实冲突",
            "共 3 页",
            "全局小节 M1–M45",
            "裁切单元 63 个",
            "大谱表合切 0",
            "分声部独立 0",
            "重叠窗口 126 张",
            "AI 已代判 7",
            "✓ 无主要存疑",
            "次要自动切缝 7",
            "基于总表 v1",
            "📋 网格对齐与次要存疑（切缝抽查 7 · AI已判 7）",
            "：5 小节（M1–M5）· 与第 2 步完全一致",
            "U1 单簧管一声部 (单行)",
            "U2 低音单簧管 (单行)",
            "U3 曼陀林 (单行)",
            "U4 吉他 (单行) ✨",
            "U5 第一小提琴 (单行)",
            "U6 中提琴 (单行)",
            "U7 大提琴 (单行)",
            "单行独立裁切",
            "大谱表合切（上下手不拆开）",
            "分声部独立裁切（不合并）",
            "原谱行 #1 · 系统 S1 · M1–M5",
            "🖌️ 人工微调裁切（画笔 / 框选 / 拖上下边）",
            "Clean 版（给 28m 识谱：邻居墨迹已无缝擦净）",
            "Ghost 版（给 VLM：含全局小节号 + 邻居 18% 淡灰幽灵参考）",
            "原图 ↗",
            "重叠小节窗口（共 2 段，相邻段重叠 1 小节，中段左侧已自动拼回谱号与调号）",
            "行首自带谱号+调号",
            "左侧已补拼谱号+调号",
            "✓ 已完成第 5 步整曲对齐与终合",
            "（7 轨 × 45 小节，可直接看谱试听或下载总谱 / 分谱）",
            "各档调用次数预估（共 63 条谱行）",
            "档位",
            "免调用",
            "说明",
            "纯本地",
            "0 费用，离线 Copista-28m + 第 5 步终合",
            "极速草稿，省时省费",
            "推荐，质量与费用平衡",
            "费用与耗时明显增加，谨慎使用",
            "整曲终合对齐 7 轨 × 45 小节",
            "节拍核验通过 105/105 (100.0%)",
            "本次调用 0 次",
            "🎼 实时看谱与试听",
            "下载统计 JSON",
            "独立分谱 MusicXML（7 份，已全局对齐）",
            "回放术语替换记录（共 1 处，展示前 1 条）",
            "已载入 任务 s4_bc5342c4 (merged.musicxml)（7 声部 · 45 小节），连续卷轴已就绪。",
        ]
        for lang in ("en", "ko", "fr", "es", "ru", "it", "ar"):
            b = load_locale_bundle(lang)
            for s in samples:
                out = sim_translate(s, b)
                chk = file_re.sub("", out)
                self.assertIsNone(
                    zh_re.search(chk),
                    f"Leftover Chinese in [{lang}] for {s!r} => {out!r}",
                )
        # Filename integrity check
        b_en = load_locale_bundle("en")
        hist = sim_translate(
            "已读取历史记录「6_七声部室内乐_勋伯格小夜曲.pdf」（版本 v1 · 历史累计 API 4 次 · Token 29821） · 无待核实冲突",
            b_en,
        )
        self.assertIn("6_七声部室内乐_勋伯格小夜曲.pdf", hist)
        self.assertIn("Loaded history", hist)
        # Instrument chip check
        self.assertIn("Clarinet 1", sim_translate("U1 单簧管一声部 (单行)", b_en))
        self.assertIn("Bass Clarinet", sim_translate("U2 低音单簧管 (单行)", b_en))
        self.assertIn("Violins I", sim_translate("U5 第一小提琴 (单行)", b_en))

    def test_raster_staff_label_and_pil_font_10_languages(self):
        from app.i18n import load_pil_font, localize_staff_label, shape_pil_text

        samples = [
            "单簧管一声部",
            "低音单簧管",
            "曼陀林",
            "吉他",
            "第一小提琴",
            "中提琴",
            "大提琴",
            "降B调小号1-2声部",
            "钢琴（右手）",
        ]
        zh_re = re.compile(r"[\u4e00-\u9fff]")
        for code in ALL_CODES:
            fnt = load_pil_font(20, lang=code, bold=True)
            self.assertIsNotNone(fnt)
            for s in samples:
                loc = localize_staff_label(s, code)
                self.assertTrue(loc)
                if code not in ("zh-CN", "zh-TW", "ja"):
                    self.assertIsNone(zh_re.search(loc), f"Leftover Chinese in [{code}] for {s!r} => {loc!r}")
                shaped = shape_pil_text(f"U1 {loc}", code)
                self.assertTrue(shaped)
        self.assertEqual(localize_staff_label("单簧管一声部", "en"), "Clarinet 1")
        self.assertEqual(localize_staff_label("低音单簧管", "fr"), "Clarinette basse")
        self.assertEqual(localize_staff_label("第一小提琴", "ja"), "第1ヴァイオリン")
        self.assertEqual(localize_staff_label("中提琴", "ko"), "비올라")
        self.assertEqual(localize_staff_label("大提琴", "ru"), "Виолончели")
        self.assertEqual(localize_staff_label("钢琴（右手）", "en"), "Piano (RH)")


if __name__ == "__main__":
    unittest.main()
