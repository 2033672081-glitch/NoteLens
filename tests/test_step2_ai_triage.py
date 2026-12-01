"""Unit tests for Step 2 Roster AI Auto-Judge (AI代判) mirroring Step 3's 2-pass triage flow."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.score_roster import (
    extract_conflict_summary,
    triage_step2_issues_with_llm,
    undo_last_roster_action,
)


def _make_synthetic_roster_dir(root: Path, *, band_extension: bool = True) -> dict:
    raw_dir = root / "pages_raw"
    num_dir = root / "pages_numbered"
    raw_dir.mkdir(parents=True, exist_ok=True)
    num_dir.mkdir(parents=True, exist_ok=True)

    # Create a simple 600x400 white score page image
    img = Image.fromarray(np.full((400, 600, 3), 255, dtype=np.uint8))
    raw_p = raw_dir / "page_001.png"
    num_p = num_dir / "page_001_numbered.jpg"
    img.save(raw_p)
    img.save(num_p)

    roster = {
        "pdf_path": "band_demo.pdf",
        "pages_spec": "1",
        "revision": 1,
        "band_extension": band_extension,
        "metadata": {
            "title": "Demo Band Score",
            "score_mode": "transposing",
            "uses_key_signatures": True,
        },
        "metrics": {"api_calls": 0, "usage": {}},
        "tracks": [
            {"track_id": "P01", "canonical_instrument": "Electric Guitar", "players": ["Electric Guitar"]},
            {"track_id": "P02", "canonical_instrument": "Organ", "players": ["Organ"]},
        ],
        "correction_history": [],
        "pages": [
            {
                "page_no": 1,
                "excluded": False,
                "is_music_page": True,
                "page_category": "music",
                "raw_image": str(raw_p),
                "numbered_image": str(num_p),
                "geom_meta": {"width": 600, "height": 400, "med_sp": 10.0, "ref_x0": 80.0, "ref_x1": 560.0},
                "systems": [{"system_idx": 1, "measure_count": 4, "concert_key_fifths": [{"bar_in_system": 1, "fifths": 0}]}],
                "arbitration": {"local_initial_count": 2, "ai_actual_staff_count": 2},
                "needs_human_check": True,
                "conflict_reasons": [
                    "P1 #1: 左缘原文 'Gt.' 与当前归属 Bassoon 疑似不一致（常见含义：吉他）",
                    "P1 #2 (Organ): 仅标出 1 行大谱表",
                ],
                "conflict_issues": [
                    {
                        "kind": "label_mismatch",
                        "page_no": 1,
                        "system_idx": 1,
                        "staff_ids": [1],
                        "raw_label": "Gt.",
                        "players": ["Bassoon"],
                        "expected_zh": "电吉他",
                        "expected_canonical": "Electric Guitar",
                        "message": "P1 #1: 左缘原文 'Gt.' 与当前归属 Bassoon 疑似不一致（常见含义：电吉他）",
                    },
                    {
                        "kind": "orphan_grand_staff",
                        "page_no": 1,
                        "system_idx": 1,
                        "staff_ids": [2],
                        "canonical_instrument": "Organ",
                        "grand_staff_group": "G1_1_2",
                        "message": "P1 #2 (Organ): 仅标出 1 行大谱表",
                    },
                ],
                "resolved_staves": [
                    {
                        "staff_id": 1,
                        "system_idx": 1,
                        "y0": 60.0,
                        "y1": 100.0,
                        "x0": 80.0,
                        "x1": 560.0,
                        "sp": 10.0,
                        "staff_type": "5-line",
                        "staff_lines": 5,
                        "raw_label": "Gt.",
                        "canonical_instrument": "Bassoon",
                        "players": ["Bassoon"],
                        "clef": "G2",
                        "key_fifths": 0,
                        "transposition_key": "C",
                        "grand_staff_group": None,
                    },
                    {
                        "staff_id": 2,
                        "system_idx": 1,
                        "y0": 200.0,
                        "y1": 240.0,
                        "x0": 80.0,
                        "x1": 560.0,
                        "sp": 10.0,
                        "staff_type": "5-line",
                        "staff_lines": 5,
                        "raw_label": "Keyb.",
                        "canonical_instrument": "Organ",
                        "players": ["Organ"],
                        "clef": "G2",
                        "key_fifths": 0,
                        "transposition_key": "C",
                        "grand_staff_group": "G1_1_2",
                    },
                ],
            }
        ],
    }
    (root / "step2_roster.json").write_text(json.dumps(roster, ensure_ascii=False, indent=2), encoding="utf-8")
    return roster


class TestStep2AiTriage(unittest.TestCase):
    def test_two_pass_ai_triage_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            _make_synthetic_roster_dir(out_dir, band_extension=True)

            captured_sys_prompts: list[str] = []

            def _mock_vision(_cfg, prompt_text, images=None, system_prompt="", **kwargs):
                captured_sys_prompts.append(system_prompt)
                if "label_mismatch" in prompt_text:
                    # Confidently resolve label_mismatch via option 0 ("是「电吉他」")
                    return {
                        "text": json.dumps({
                            "status": "resolved",
                            "option_idx": 0,
                            "apply_to_group": True,
                            "custom_instrument": None,
                            "confidence": "high",
                            "reason_zh": "左缘清楚印有 Gt.，确为电吉他",
                        }, ensure_ascii=False),
                        "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
                    }
                # Pass 1: return uncertain for orphan_grand_staff; Pass 2: return option 0 (waive_warning)
                if "二次最终拍板模式" in prompt_text:
                    return {
                        "text": json.dumps({
                            "status": "resolved",
                            "option_idx": 0,
                            "apply_to_group": True,
                            "custom_instrument": None,
                            "confidence": "medium",
                            "reason_zh": "二次拍板确认该页键盘仅单行记谱",
                        }, ensure_ascii=False),
                        "usage": {"prompt_tokens": 110, "completion_tokens": 35, "total_tokens": 145},
                    }
                return {
                    "text": json.dumps({
                        "status": "uncertain",
                        "option_idx": -1,
                        "apply_to_group": False,
                        "custom_instrument": None,
                        "confidence": "low",
                        "reason_zh": "下方空白处疑似还有左手谱行，建议人工核对",
                    }, ensure_ascii=False),
                    "usage": {"prompt_tokens": 110, "completion_tokens": 35, "total_tokens": 145},
                }

            progress_events: list[dict] = []
            with patch("app.llm_client.vision", side_effect=_mock_vision):
                # Pass 1: resolves 1 group, escalates 1 uncertain group
                res1 = triage_step2_issues_with_llm(
                    out_dir,
                    max_workers=2,
                    force_resolve=False,
                    progress_cb=progress_events.append,
                )

            self.assertEqual(res1["ai_triage_pass"], 1)
            self.assertFalse(res1["force_resolved"])
            self.assertEqual(res1["resolved_count"], 1)
            self.assertEqual(res1["uncertain_count"], 1)
            self.assertEqual(res1["api_calls"], 2)
            self.assertEqual(res1["total_tokens"], 305)
            self.assertEqual(res1["undo_count"], 1)
            self.assertTrue(any("Band 现代乐队总谱补充准则" in sp for sp in captured_sys_prompts))
            self.assertTrue(len(progress_events) >= 2)

            # Verify staff #1 was updated to Electric Guitar and orphan_grand_staff carries ai_status='uncertain'
            roster_after1 = json.loads((out_dir / "step2_roster.json").read_text(encoding="utf-8"))
            self.assertEqual(roster_after1["pages"][0]["resolved_staves"][0]["canonical_instrument"], "Electric Guitar")
            self.assertEqual(res1["issue_group_count"], 1)
            self.assertEqual(res1["issue_groups"][0]["ai_status"], "uncertain")
            self.assertIn("左手谱行", res1["issue_groups"][0]["ai_reason_zh"])

            # Pass 2 (auto force_resolve=None -> True since prior_pass >= 1): settles remaining to 0
            with patch("app.llm_client.vision", side_effect=_mock_vision):
                res2 = triage_step2_issues_with_llm(out_dir, max_workers=2, force_resolve=None)

            self.assertEqual(res2["ai_triage_pass"], 2)
            self.assertTrue(res2["force_resolved"])
            self.assertEqual(res2["issue_group_count"], 0)
            self.assertEqual(res2["conflict_count"], 0)
            self.assertEqual(res2["undo_count"], 2)

            # Undo Pass 2 -> restores Pass 1 state cleanly (1 uncertain group)
            roster_after2 = json.loads((out_dir / "step2_roster.json").read_text(encoding="utf-8"))
            undone = undo_last_roster_action(roster_after2, out_dir)
            self.assertEqual(undone["ai_triage_pass"], 1)
            self.assertEqual(undone["issue_group_count"], 1)
            self.assertEqual(undone["undo_count"], 1)

    def test_ai_triage_actively_repairs_band_placeholders_and_false_staves(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            roster = _make_synthetic_roster_dir(out_dir, band_extension=False)
            # Mimic pure-local non-Band failure: placeholder 'Instrument 1/2' + fake 1-line '#3' + generic page issue
            roster["pages"][0]["conflict_issues"] = [
                {
                    "kind": "generic",
                    "page_no": 1,
                    "staff_ids": [],
                    "message": "P1: 纯本地识别存在未命名声部与疑似单线错拆",
                }
            ]
            roster["pages"][0]["resolved_staves"] = [
                {
                    "staff_id": 1, "system_idx": 1, "y0": 50.0, "y1": 90.0, "x0": 80.0, "x1": 560.0, "sp": 10.0,
                    "staff_type": "5-line", "staff_lines": 5, "raw_label": "Vocal",
                    "canonical_instrument": "Instrument 1", "players": ["Instrument 1"],
                    "clef": "G2", "key_fifths": 0, "transposition_key": "C", "grand_staff_group": None,
                },
                {
                    "staff_id": 2, "system_idx": 1, "y0": 150.0, "y1": 190.0, "x0": 80.0, "x1": 560.0, "sp": 10.0,
                    "staff_type": "5-line", "staff_lines": 5, "raw_label": "Bass",
                    "canonical_instrument": "Double Bass", "players": ["Double Bass"],
                    "clef": "F4", "key_fifths": 0, "transposition_key": "C", "grand_staff_group": None,
                },
                {
                    "staff_id": 3, "system_idx": 1, "y0": 260.0, "y1": 262.0, "x0": 80.0, "x1": 560.0, "sp": 10.0,
                    "staff_type": "1-line", "staff_lines": 1, "raw_label": "",
                    "canonical_instrument": "Percussion", "players": ["Percussion"],
                    "clef": "perc", "key_fifths": 0, "transposition_key": "C", "grand_staff_group": None,
                },
            ]
            (out_dir / "step2_roster.json").write_text(json.dumps(roster, ensure_ascii=False, indent=2), encoding="utf-8")

            from app.score_roster import StaffAnchor

            def _mock_band_detect(_png, *, enable_band_extension=False):
                self.assertTrue(enable_band_extension)
                return (
                    [
                        StaffAnchor(1, 1, 50.0, 90.0, 80.0, 560.0, 10.0, "5-line", "find_staves", 5),
                        StaffAnchor(2, 1, 150.0, 190.0, 80.0, 560.0, 10.0, "5-line", "find_staves", 5),
                        StaffAnchor(3, 1, 210.0, 250.0, 80.0, 560.0, 13.0, "tab", "band_tab_rescue", 4),
                    ],
                    {"width": 600, "height": 400, "med_sp": 10.0, "ref_x0": 80.0, "ref_x1": 560.0},
                )

            def _mock_rescan(r_doc, _od, pno):
                p0 = r_doc["pages"][0]
                p0["resolved_staves"][0]["canonical_instrument"] = "Vocal"
                p0["resolved_staves"][0]["players"] = ["Vocal"]
                p0["resolved_staves"][1]["canonical_instrument"] = "Electric Bass"
                p0["resolved_staves"][1]["players"] = ["Electric Bass"]
                p0["resolved_staves"][2]["canonical_instrument"] = "Electric Bass"
                p0["resolved_staves"][2]["players"] = ["Electric Bass"]
                p0["resolved_staves"][2]["staff_type"] = "tab"
                p0["resolved_staves"][2]["staff_lines"] = 4
                p0["conflict_issues"] = []
                p0["conflict_reasons"] = []
                p0["needs_human_check"] = False
                r_doc["metrics"]["api_calls"] = int(r_doc["metrics"].get("api_calls") or 0) + 1
                return {}

            # Even if VLM carelessly returns 'uncertain' while describing TAB/Bass errors, safety net MUST actively repair!
            def _mock_vision_passive(_cfg, _prompt, **kwargs):
                return {
                    "text": json.dumps({
                        "status": "uncertain",
                        "action": "skip_issue",
                        "reason_zh": "图中左缘为Vocal和Bass含四线谱TAB，第3行错拆为假单线打击乐",
                        "confidence": "medium",
                    }, ensure_ascii=False),
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                }

            with (
                patch("app.llm_client.vision", side_effect=_mock_vision_passive),
                patch("app.score_roster.detect_page_staves_and_systems", side_effect=_mock_band_detect),
                patch("app.score_roster.rescan_single_page_from_anchors", side_effect=_mock_rescan),
            ):
                res = triage_step2_issues_with_llm(out_dir, max_workers=1, force_resolve=False)

            self.assertEqual(res["resolved_count"], 1)
            self.assertEqual(res["uncertain_count"], 0)
            self.assertEqual(res["issue_group_count"], 0)
            self.assertEqual(res["rescanned_pages"], [1])
            final_r = json.loads((out_dir / "step2_roster.json").read_text(encoding="utf-8"))
            self.assertTrue(final_r["band_extension"])
            insts = [(s["canonical_instrument"], s["staff_type"], s["staff_lines"]) for s in final_r["pages"][0]["resolved_staves"]]
            self.assertEqual(insts, [("Vocal", "5-line", 5), ("Electric Bass", "5-line", 5), ("Electric Bass", "tab", 4)])

    def test_server_exposes_step2_ai_triage_routes(self) -> None:
        from app.server import app

        paths = {getattr(r, "path", "") for r in app.routes}
        self.assertIn("/api/llm/roster/{run_id}/ai_triage_start", paths)
        self.assertIn("/api/llm/roster/{run_id}/ai_triage_status/{job_id}", paths)
        self.assertIn("/api/llm/roster/{run_id}/ai_triage", paths)


if __name__ == "__main__":
    unittest.main()
